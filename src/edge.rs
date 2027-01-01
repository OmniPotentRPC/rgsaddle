//! One edge of a network of stationary points.
//!
//! [`edge`] takes a saddle, or two minima that [`crate::connect()`] joins
//! through one. It certifies that the saddle has one negative curvature,
//! follows the reaction path down on both sides with [`IrcSession`],
//! relaxes both ends, certifies that they have none, and returns one
//! [`EdgeRecord`]: the stationary points, the barriers, what each end is,
//! and the surface evaluations of each stage.
//!
//! A search that finds no edge has a record too. It says that a stage
//! failed and keeps the error with the place where it arose, that an end
//! is no minimum, or that both ends are one minimum. Only an error that
//! arises before the surface is evaluated, an error of the request, is
//! returned as an error.
//!
//! [`edge`] relaxes the ends with L-BFGS under a [`rgmin::Control`].
//! [`edge_with_quench`] takes the relaxation as a function, and a caller
//! that runs the stages itself builds the same record with
//! [`EdgeRecord::new`].

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use rgmin::{
    Control, LowestCurvature, Method, NegativeSpectrum, Solver, SolverIdentity, StationaryError,
    StationaryPoint, StopNorm, StopReason,
};

use crate::art::{ArtConfig, euclidean, structure_distance};
use crate::connect::{ConnectConfig, connect};
use crate::eigensolve::exact_eigh;
use crate::error::SaddleError;
use crate::irc::{IrcConfig, IrcDirection, IrcSession};
use crate::mass_metric::{MassMetric, MetricTangent};
use crate::minmode::{FiniteDifference, PointSurface};
use crate::relax::{DEFAULT_FORCE_TOL, DEFAULT_MAX_STEPS};
use crate::saddle_index::{Certificate, SaddleIndexCheck, certify_free};

/// Layout stored in [`EdgeRecord::format`].
///
/// A reader that does not know this value refuses the record. A later layout
/// stores a larger value and keeps every field this layout has. Layout 2
/// has [`EdgeRecord::saddle_hessian`] and [`EdgeRecord::end_hessians`].
pub const EDGE_FORMAT: u32 = 2;

/// Default of [`EdgeRequest::path_steps`].
pub const DEFAULT_PATH_STEPS: usize = 500;

/// The branches of the path in the order of [`EdgeRecord::minima`].
const BRANCHES: [IrcDirection; 2] = [IrcDirection::Reverse, IrcDirection::Forward];

/// Largest moment of inertia about an axis on which a structure stands, in
/// units of its largest moment.
///
/// A turn around that axis is the second half of the bend of a straight
/// structure and no rigid motion. The bound is a distance from the axis of
/// one percent of the length. Below it the angular velocity of a bend
/// multiplies the error of the gradient by more than 100 per length unit.
const STRAIGHT: f64 = 1e-4;

/// How a search ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EdgeStatus {
    /// A converged saddle with one negative curvature, and two different
    /// converged minima at the ends of its path.
    Joined,
    /// A stage stopped with the error in [`EdgeRecord::failure`].
    Failed,
    /// No stage failed, but the saddle is not one of first order or did not
    /// converge, or an end is no minimum.
    Disconnected,
    /// Both ends are the same minimum.
    Duplicate,
}

/// What one end of the edge is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EndRole {
    /// A minimum of [`EdgeRequest::known`].
    Known {
        /// [`KnownMinimum::index`] of that minimum.
        index: usize,
    },
    /// A converged minimum that is not in [`EdgeRequest::known`].
    New,
    /// No minimum: the relaxation did not converge or did not run, or the
    /// count of its negative curvatures failed.
    NotConverged,
    /// Both ends are the same minimum, which is not in
    /// [`EdgeRequest::known`].
    SameBasin,
    /// No minimum: the relaxation converged on a point with a negative
    /// curvature. A path that starts on a symmetric ridge ends there.
    NegativeCurvature,
}

impl EndRole {
    fn is_minimum(self) -> bool {
        matches!(self, Self::Known { .. } | Self::New | Self::SameBasin)
    }
}

/// Where the Hessian came from that gave a lowest mode and a count of
/// negative curvatures.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum HessianSource {
    /// Second derivatives of the surface itself.
    Analytic,
    /// Differences of gradients.
    Difference {
        /// The formula. After a check with
        /// [`FiniteDifference::Forward`] the curvatures that decide the count
        /// have a central difference where [`SaddleIndexCheck::difference`]
        /// asks for one.
        scheme: FiniteDifference,
        /// Displacement along a unit vector, in the length unit of the
        /// surface.
        dr: f64,
    },
}

/// A minimum the caller already holds.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct KnownMinimum {
    /// The caller's index, copied into [`EndRole::Known`].
    pub index: usize,
    /// The minimum.
    pub point: StationaryPoint,
}

impl KnownMinimum {
    /// The minimum `point` under the caller's `index`.
    pub fn new(index: usize, point: StationaryPoint) -> Self {
        Self { index, point }
    }
}

/// The points of the reaction path that the search accepted.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ReactionCoordinate {
    /// Points from the reverse end through the saddle to the forward end. A
    /// step of the path that stayed where it was adds none.
    pub points: Vec<Array1<f64>>,
    /// Energy at each point.
    pub energy: Vec<f64>,
    /// Length of the straight pieces between the points, from the saddle to
    /// each point, in the metric of the path: sqrt(amu) times the length
    /// unit with masses, the length unit without. Points of the reverse
    /// branch have a negative one.
    pub arc: Vec<f64>,
}

impl ReactionCoordinate {
    /// The path through `points`, with one energy and one arc length each.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when the three lists differ in length.
    pub fn new(
        points: Vec<Array1<f64>>,
        energy: Vec<f64>,
        arc: Vec<f64>,
    ) -> Result<Self, SaddleError> {
        if points.len() != energy.len() || points.len() != arc.len() {
            return Err(SaddleError::Shape(format!(
                "a path of {} points has {} energies and {} arc lengths",
                points.len(),
                energy.len(),
                arc.len()
            )));
        }
        Ok(Self {
            points,
            energy,
            arc,
        })
    }
}

/// Surface evaluations of the three stages of a search.
///
/// One evaluation is one energy with its gradient. An action of the
/// surface's own [`PointSurface::hessian_vector`] is not counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChargedEvaluations {
    /// Finding the saddle and counting its negative curvatures.
    pub search: usize,
    /// Both branches of the reaction path.
    pub path: usize,
    /// The relaxation of both ends and the count of their negative
    /// curvatures.
    pub quench: usize,
}

impl ChargedEvaluations {
    /// The evaluations of each stage.
    pub const fn new(search: usize, path: usize, quench: usize) -> Self {
        Self {
            search,
            path,
            quench,
        }
    }

    /// The evaluations of all stages.
    pub const fn total(&self) -> usize {
        self.search + self.path + self.quench
    }
}

/// A stage of a search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EdgeStage {
    /// Finding the saddle and counting its negative curvatures.
    Search,
    /// Following the reaction path down from the saddle.
    Path,
    /// Relaxing an end of the path and counting its negative curvatures.
    Quench,
}

/// The error that stopped a search, and where it arose.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EdgeFailure {
    /// The stage that stopped.
    pub stage: EdgeStage,
    /// The side of the saddle, `None` for [`EdgeStage::Search`].
    pub direction: Option<IrcDirection>,
    /// The step of the path that failed, counted from one with those that
    /// stayed where they were. `None` for the other stages.
    pub step: Option<usize>,
    /// The error.
    pub error: SaddleError,
}

impl EdgeFailure {
    /// An error of the saddle search.
    pub fn search(error: SaddleError) -> Self {
        Self {
            stage: EdgeStage::Search,
            direction: None,
            step: None,
            error,
        }
    }

    /// An error of the path towards `direction` at `step`, counted from one.
    pub fn path(direction: IrcDirection, step: usize, error: SaddleError) -> Self {
        Self {
            stage: EdgeStage::Path,
            direction: Some(direction),
            step: Some(step),
            error,
        }
    }

    /// An error of the relaxation of the end towards `direction`, or of the
    /// count of its negative curvatures.
    pub fn quench(direction: IrcDirection, error: SaddleError) -> Self {
        Self {
            stage: EdgeStage::Quench,
            direction: Some(direction),
            step: None,
            error,
        }
    }
}

impl fmt::Display for EdgeFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let side = match self.direction {
            Some(IrcDirection::Forward) => "forward ",
            Some(IrcDirection::Reverse) => "reverse ",
            None => "",
        };
        let stage = match self.stage {
            EdgeStage::Search => "saddle search",
            EdgeStage::Path => "path",
            EdgeStage::Quench => "relaxation",
        };
        write!(f, "{side}{stage}")?;
        if let Some(step) = self.step {
            write!(f, ", step {step}")?;
        }
        write!(f, ": {}", self.error)
    }
}

impl std::error::Error for EdgeFailure {}

/// Where a search starts.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum EdgeStart {
    /// A saddle.
    Saddle(Box<StationaryPoint>),
    /// Two minima of a free structure.
    ///
    /// The saddle is the one [`crate::connect()`] returns. The ends of the
    /// record are the minima on both sides of that saddle, which need not
    /// be these two: put them into [`EdgeRequest::known`] to see which end
    /// is which.
    Minima {
        /// First minimum.
        left: Box<StationaryPoint>,
        /// Second minimum.
        right: Box<StationaryPoint>,
        /// [`StationaryPoint::solver`] of the saddle that the search finds.
        saddle_solver: Box<SolverIdentity>,
    },
}

/// What [`edge`] does, and with which settings.
///
/// Non-exhaustive: start from [`EdgeRequest::saddle`] or
/// [`EdgeRequest::minima`] and chain the `with_*` setters.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EdgeRequest {
    /// The saddle, or the two minima.
    pub start: EdgeStart,
    /// Minima the caller already holds. Both ends are looked up here in the
    /// order of the list. Empty by default.
    pub known: Vec<KnownMinimum>,
    /// Settings of [`crate::connect()`]. A start from a saddle does not read
    /// them. Default [`ConnectConfig::default`].
    pub connect: ConnectConfig,
    /// How the negative curvatures of the saddle and of both ends are
    /// counted. At an end only the lowest curvature is resolved. The escape
    /// is not read. Default [`SaddleIndexCheck::default`].
    pub saddle_check: SaddleIndexCheck,
    /// Source of the lowest mode and of the count that the saddle carries.
    /// With it both are used as they are. Without it they are computed, and
    /// a mode that the saddle carries starts the search for the lowest
    /// curvatures. Default `None`.
    pub saddle_hessian: Option<HessianSource>,
    /// Settings of the reaction path. Default [`IrcConfig::default`].
    pub irc: IrcConfig,
    /// Most steps of the path on each side. 0 still takes one step, as
    /// [`IrcSession::run`] does. Default [`DEFAULT_PATH_STEPS`].
    pub path_steps: usize,
    /// Atomic masses in amu, one per atom. With masses the path is the
    /// steepest descent in mass-weighted coordinates, the intrinsic reaction
    /// coordinate of [`IrcSession::new`]. Without them every coordinate has
    /// unit weight ([`IrcSession::new_euclidean`]). The two paths can end in
    /// different minima. Default `None`.
    pub masses: Option<Array1<f64>>,
    /// Stop, cap and step settings of the L-BFGS relaxation of both ends in
    /// [`edge`]. [`edge_with_quench`] does not read them. The default stops
    /// at a largest force on one atom of [`crate::relax::DEFAULT_FORCE_TOL`]
    /// and takes at most [`crate::relax::DEFAULT_MAX_STEPS`] steps.
    pub quench: Control,
    /// One byte per coordinate, nonzero for one that does not move. The
    /// index of the saddle, the path and the relaxation of [`edge`] hold it.
    /// A start from two minima refuses it, since [`crate::connect()`]
    /// removes rigid motion. Default `None`.
    pub frozen: Option<Vec<u8>>,
    /// Periodic axes. [`edge`] keeps them with both ends, in the settings of
    /// [`StationaryPoint::solver`]. A start from two minima refuses them, for
    /// the same reason. Default none.
    pub pbc: [bool; 3],
}

with_setters!(EdgeRequest {
    with_known => known: val Vec<KnownMinimum>,
    with_connect => connect: val ConnectConfig,
    with_saddle_check => saddle_check: val SaddleIndexCheck,
    with_saddle_hessian => saddle_hessian: opt HessianSource,
    with_irc => irc: val IrcConfig,
    with_path_steps => path_steps: val usize,
    with_masses => masses: opt Array1<f64>,
    with_quench => quench: val Control,
    with_frozen => frozen: opt Vec<u8>,
    with_pbc => pbc: val [bool; 3],
});

impl EdgeRequest {
    /// Descend from `saddle`.
    ///
    /// A lowest mode in `saddle` starts the search for the lowest
    /// curvatures. With [`Self::saddle_hessian`] the mode and the count in
    /// `saddle` replace that search.
    pub fn saddle(saddle: StationaryPoint) -> Self {
        Self::new(EdgeStart::Saddle(Box::new(saddle)))
    }

    /// Find the saddle between `left` and `right`, then descend from it.
    ///
    /// `saddle_solver` is the caller's description of the search with
    /// [`EdgeRequest::connect`], which the record keeps with the saddle.
    pub fn minima(
        left: StationaryPoint,
        right: StationaryPoint,
        saddle_solver: SolverIdentity,
    ) -> Self {
        Self::new(EdgeStart::Minima {
            left: Box::new(left),
            right: Box::new(right),
            saddle_solver: Box::new(saddle_solver),
        })
    }

    fn new(start: EdgeStart) -> Self {
        Self {
            start,
            known: Vec::new(),
            connect: ConnectConfig::default(),
            saddle_check: SaddleIndexCheck::default(),
            saddle_hessian: None,
            irc: IrcConfig::default(),
            path_steps: DEFAULT_PATH_STEPS,
            masses: None,
            quench: Control::default()
                .with_gtol(DEFAULT_FORCE_TOL)
                .with_stop_norm(StopNorm::MaxAtom)
                .with_maxiter(DEFAULT_MAX_STEPS),
            frozen: None,
            pbc: [false; 3],
        }
    }

    /// One entry per coordinate, true for a frozen one. Empty for none.
    fn held(&self) -> Vec<bool> {
        match &self.frozen {
            Some(mask) if mask.iter().any(|&byte| byte != 0) => {
                mask.iter().map(|&byte| byte != 0).collect()
            }
            _ => Vec::new(),
        }
    }

    /// Whether the structure can turn as a whole.
    fn turns(&self, n: usize) -> bool {
        n.is_multiple_of(3) && self.held().is_empty() && !self.pbc.contains(&true)
    }

    /// Every error of the request that does not need the surface, apart from
    /// those of the connect settings, which [`connect`] checks itself.
    fn check(&self) -> Result<(), SaddleError> {
        let start = match &self.start {
            EdgeStart::Saddle(saddle) => &saddle.point,
            EdgeStart::Minima { left, right, .. } => {
                if left.point.len() != right.point.len() {
                    return Err(SaddleError::Shape(format!(
                        "the two minima have {} and {} coordinates",
                        left.point.len(),
                        right.point.len()
                    )));
                }
                if !self.held().is_empty() || self.pbc.contains(&true) {
                    return Err(SaddleError::Invalid(
                        "a search between two minima removes rigid motion, so it takes no frozen \
                         coordinate and no periodic axis; start from a saddle"
                            .into(),
                    ));
                }
                &left.point
            }
        };
        let n = start.len();
        if self.frozen.as_ref().is_some_and(|mask| mask.len() != n) {
            return Err(SaddleError::Shape(
                "the freeze mask needs one byte per coordinate".into(),
            ));
        }
        if self.known.iter().any(|known| known.point.point.len() != n) {
            return Err(SaddleError::Shape(
                "a known minimum differs in length from the start".into(),
            ));
        }
        if let EdgeStart::Saddle(saddle) = &self.start
            && let LowestCurvature::Computed { mode, .. } = &saddle.lowest
        {
            let held = self.held();
            let moves = |(k, &component): (usize, &f64)| {
                component != 0.0 && !held.get(k).copied().unwrap_or(false)
            };
            if !mode.iter().enumerate().any(moves) {
                return Err(SaddleError::Invalid(
                    "the lowest mode of the saddle moves no free coordinate".into(),
                ));
            }
        }
        if let Some(source) = self.saddle_hessian {
            let carried = matches!(&self.start, EdgeStart::Saddle(saddle)
                if matches!(saddle.lowest, LowestCurvature::Computed { .. })
                    && matches!(saddle.negative, NegativeSpectrum::Computed { .. }));
            if !carried {
                return Err(SaddleError::Invalid(
                    "a named Hessian needs a saddle that carries its lowest mode and its count \
                     of negative curvatures"
                        .into(),
                ));
            }
            if let HessianSource::Difference { dr, .. } = source
                && !(dr.is_finite() && dr > 0.0)
            {
                return Err(SaddleError::Invalid(format!(
                    "the displacement of a difference must be positive and finite, got {dr}"
                )));
            }
        }
        self.saddle_check.validate()?;
        // The session refuses an empty start, wrong masses and wrong
        // settings of the path. The mode comes from the saddle later.
        self.launch(start, &Array1::ones(n), IrcDirection::Forward)?;
        Ok(())
    }

    /// The metric in which the path is the steepest descent.
    fn metric(&self, n: usize) -> Result<MassMetric, SaddleError> {
        match &self.masses {
            Some(masses) => MassMetric::atoms(masses.view(), n),
            None => MassMetric::unit(n),
        }
    }

    fn launch(
        &self,
        saddle: &Array1<f64>,
        mode: &Array1<f64>,
        direction: IrcDirection,
    ) -> Result<IrcSession, SaddleError> {
        let (config, saddle, mode) = (self.irc.clone(), saddle.clone(), mode.clone());
        match &self.masses {
            Some(masses) => IrcSession::new(config, saddle, masses.clone(), mode, direction),
            None => IrcSession::new_euclidean(config, saddle, mode, direction),
        }
    }
}

/// The edge that one search found, or how far the search came.
///
/// Both ends stand in one order everywhere: the reverse end first, then the
/// forward end of [`IrcDirection`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EdgeRecord {
    /// [`EDGE_FORMAT`] for this layout.
    pub format: u32,
    /// How the search ended.
    pub status: EdgeStatus,
    /// The saddle. When the search between two minima did not converge, the
    /// point where it stopped, whose [`StationaryPoint::stop`] says so.
    pub saddle: Option<StationaryPoint>,
    /// Source of the lowest mode and of the count in [`Self::saddle`].
    /// `None` when they were not computed or the caller did not name it.
    pub saddle_hessian: Option<HessianSource>,
    /// The two ends. [`StationaryPoint::evals`] of an end has the
    /// evaluations of its relaxation and those of its count of negative
    /// curvatures. A search between two minima that found no saddle of first
    /// order keeps those two here.
    pub minima: [Option<StationaryPoint>; 2],
    /// Source of the lowest mode and of the count in each end. `None` for an
    /// end that has none.
    pub end_hessians: [Option<HessianSource>; 2],
    /// Value of the saddle less the value of each end. `None` without a
    /// converged saddle of first order and for an end that is no minimum.
    pub barriers: [Option<f64>; 2],
    /// What each end is.
    pub ends: [EndRole; 2],
    /// Whether each branch of the path reached a minimum within
    /// [`EdgeRequest::path_steps`] ([`crate::irc::IrcReport::at_minimum`]).
    /// Where it did not, the relaxation started from the last point of an
    /// unfinished path, and the end is the minimum that the relaxation chose.
    pub at_minimum: [bool; 2],
    /// The reaction path. After a failure it holds the points accepted until
    /// then. `None` when no path was followed.
    pub path: Option<ReactionCoordinate>,
    /// Evaluations of each stage.
    pub evals: ChargedEvaluations,
    /// The error that stopped the search, for [`EdgeStatus::Failed`].
    pub failure: Option<EdgeFailure>,
}

impl EdgeRecord {
    /// The record of a search whose stages the caller ran itself.
    ///
    /// The barriers and the status follow from the arguments.
    /// [`EdgeStatus::Duplicate`] is two ends of [`EndRole::SameBasin`] or of
    /// one known index. [`EdgeStatus::Joined`] needs a saddle whose stop
    /// held and whose [`StationaryPoint::negative`] counts one curvature,
    /// and two ends that are minima. Every other combination is
    /// [`EdgeStatus::Disconnected`]. A stop held when it is not
    /// [`StopReason::Iterating`] and not [`StopReason::is_unmet`].
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when the points are empty or differ in length.
    /// [`SaddleError::Invalid`] when an end that is a minimum by its role
    /// has no point, one whose stop did not hold or one that counts a
    /// negative curvature, when an end of [`EndRole::NegativeCurvature`]
    /// counts none, or when only one end is [`EndRole::SameBasin`].
    /// [`SaddleError::NonFinite`] when a barrier overflows.
    ///
    /// An end without a count is a minimum on the caller's word.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::array;
    /// use rgmin::{Control, Method, PathSettings, SolverIdentity, StationaryPoint, StopReason};
    /// use rgsaddle::{ChargedEvaluations, EdgeRecord, EdgeStatus, EndRole};
    ///
    /// let solver = SolverIdentity::new(Method::lbfgs(), PathSettings::from_control(Control::default()));
    /// let point = |value, x| {
    ///     let (at, zero) = (array![x, 0.0, 0.0], array![0.0, 0.0, 0.0]);
    ///     StationaryPoint::new(value, at, zero, StopReason::Converged, 10, solver.clone())
    /// };
    /// let saddle = point(1.0, 0.0)?.with_negative_count(1, 1e-3)?;
    /// let record = EdgeRecord::new(
    ///     Some(saddle),
    ///     [Some(point(0.0, -1.0)?), Some(point(0.25, 1.0)?)],
    ///     [EndRole::Known { index: 4 }, EndRole::New],
    ///     ChargedEvaluations::new(30, 20, 20),
    /// )?;
    /// assert_eq!(record.status, EdgeStatus::Joined);
    /// assert_eq!(record.barriers, [Some(1.0), Some(0.75)]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        saddle: Option<StationaryPoint>,
        minima: [Option<StationaryPoint>; 2],
        ends: [EndRole; 2],
        evals: ChargedEvaluations,
    ) -> Result<Self, SaddleError> {
        let mut lengths = saddle
            .iter()
            .chain(minima.iter().flatten())
            .map(|point| point.point.len());
        if let Some(n) = lengths.next()
            && (n == 0 || lengths.any(|other| other != n))
        {
            return Err(SaddleError::Shape(
                "the points of an edge need one nonzero length".into(),
            ));
        }
        for (end, role) in minima.iter().zip(ends) {
            let end = end.as_ref().filter(|end| settled(end));
            let (fits, curvature) = match role {
                EndRole::NotConverged => continue,
                EndRole::NegativeCurvature => (end.is_some_and(unstable), "with"),
                _ => (end.is_some_and(|end| !unstable(end)), "without"),
            };
            if !fits {
                return Err(SaddleError::Invalid(format!(
                    "an end with the role {role:?} needs a converged point {curvature} a \
                     negative curvature"
                )));
            }
        }
        if (ends[0] == EndRole::SameBasin) != (ends[1] == EndRole::SameBasin) {
            return Err(SaddleError::Invalid(
                "either both ends are the same minimum or none is".into(),
            ));
        }
        let top = saddle.as_ref().filter(|saddle| first_order(saddle));
        let barriers: [_; 2] = std::array::from_fn(|side| {
            let end = minima[side].as_ref().filter(|_| ends[side].is_minimum())?;
            Some(top?.value - end.value)
        });
        if barriers.iter().flatten().any(|height| !height.is_finite()) {
            return Err(SaddleError::NonFinite("edge barrier"));
        }
        let status = match ends {
            [EndRole::SameBasin, _] => EdgeStatus::Duplicate,
            [
                EndRole::Known { index: one },
                EndRole::Known { index: other },
            ] if one == other => EdgeStatus::Duplicate,
            _ if top.is_some() && ends.iter().all(|end| end.is_minimum()) => EdgeStatus::Joined,
            _ => EdgeStatus::Disconnected,
        };
        Ok(Self {
            format: EDGE_FORMAT,
            status,
            saddle,
            saddle_hessian: None,
            minima,
            end_hessians: [None; 2],
            barriers,
            ends,
            at_minimum: [false; 2],
            path: None,
            evals,
            failure: None,
        })
    }

    /// Store the reaction path and whether each branch reached a minimum.
    #[must_use]
    pub fn with_path(mut self, path: ReactionCoordinate, at_minimum: [bool; 2]) -> Self {
        self.path = Some(path);
        self.at_minimum = at_minimum;
        self
    }

    /// Store the sources of the modes and of the counts that the saddle and
    /// both ends carry.
    #[must_use]
    pub fn with_hessians(
        mut self,
        saddle: Option<HessianSource>,
        ends: [Option<HessianSource>; 2],
    ) -> Self {
        self.saddle_hessian = saddle;
        self.end_hessians = ends;
        self
    }

    /// Store the error that stopped the search. The status becomes
    /// [`EdgeStatus::Failed`].
    #[must_use]
    pub fn with_failure(mut self, failure: EdgeFailure) -> Self {
        self.failure = Some(failure);
        self.status = EdgeStatus::Failed;
        self
    }
}

/// Whether the run that produced `point` ended on a stop test that held.
fn settled(point: &StationaryPoint) -> bool {
    point.stop != StopReason::Iterating && !point.stop.is_unmet()
}

/// Whether `point` is a converged saddle with one negative curvature.
fn first_order(point: &StationaryPoint) -> bool {
    settled(point) && matches!(point.negative, NegativeSpectrum::Computed { count: 1, .. })
}

/// Whether `point` counts a negative curvature.
fn unstable(point: &StationaryPoint) -> bool {
    matches!(
        point.negative,
        NegativeSpectrum::Computed { count: 1.., .. }
    )
}

/// The comparison of two minima with the distance and the tolerance of the
/// ART search.
///
/// Coordinates of atoms are compared with [`structure_distance`] and other
/// lengths with the Euclidean norm of the difference. Two minima are the
/// same up to the basin distance of [`ArtConfig::default`]. The distance is
/// a root mean square over all atoms after a rigid fit: one atom that moves
/// by `d` in a structure of `N` atoms counts as about `d / sqrt(N)`. Pass a
/// comparison of your own to [`edge`] for a local event in a large cell, for
/// a periodic or partly frozen structure, and where atoms of one element are
/// exchangeable.
pub fn default_same_minimum(left: &StationaryPoint, right: &StationaryPoint) -> bool {
    let (left, right) = (left.point.view(), right.point.view());
    if left.len() != right.len() {
        return false;
    }
    let distance = if left.len().is_multiple_of(3) {
        structure_distance(left, right, false)
    } else {
        Ok(euclidean(left, right))
    };
    distance.is_ok_and(|distance| distance <= ArtConfig::default().basin_rmsd)
}

/// Search one edge and relax its ends with L-BFGS.
///
/// The search has three stages. The first finds the saddle, for a start from
/// two minima, and counts its negative curvatures. The second follows the
/// path from a saddle of first order down on both sides. The third relaxes
/// both ends under [`EdgeRequest::quench`] and counts their negative
/// curvatures: an end that has one is no minimum.
///
/// `same` decides whether two points are one minimum;
/// [`default_same_minimum`] is a comparison for small structures. The ends
/// are looked up in [`EdgeRequest::known`] first. When at most one of them
/// is there, they are compared with each other.
///
/// Lengths, energies and masses are in the units of the surface, Angstrom,
/// eV and amu for the defaults.
///
/// # Cost
///
/// [`EdgeRequest::saddle_check`] resolves the lowest curvatures for a count,
/// four at the saddle by default and one at an end. Each action of the
/// Hessian takes one gradient with its forward differences, and a curvature
/// in doubt two more. A surface with its own
/// [`PointSurface::hessian_vector`] needs none. A slab with 84 free
/// coordinates took 72 gradients for the count at the saddle with the
/// default settings, 196 for both branches of the path, 95 for both
/// relaxations, and 40 and 42 for the counts at the ends. Four atoms in
/// vacuum took 17, 40, 176 and 12 for each end with central differences.
///
/// # Errors
///
/// An error that arises before the first evaluation of the surface. A later
/// one is in [`EdgeRecord::failure`].
///
/// [`SaddleError::Shape`] when the minima, the known minima, the freeze mask
/// or the masses do not fit the start, when two minima have no `3N`
/// coordinates, and for a step length or a force tolerance of
/// [`EdgeRequest::irc`] out of its range. [`SaddleError::Invalid`] or
/// [`SaddleError::NonFinite`] for another setting out of its range, for a
/// lowest mode that moves no free coordinate, and for two minima with frozen
/// coordinates or periodic axes.
///
/// # Examples
///
/// ```
/// use ndarray::{Array1, ArrayView1, array};
/// use rgmin::{Control, Method, PathSettings, SolverIdentity, StationaryPoint, StopReason};
/// use rgsaddle::{EdgeRequest, EdgeStatus, PointSurface, SaddleError, default_same_minimum, edge};
///
/// /// `(x^2 - 1)^2 + y^2 + z^2`: a saddle of height 1 between `x = -1` and `x = 1`.
/// struct DoubleWell;
///
/// impl PointSurface for DoubleWell {
///     fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
///         let (x, y, z) = (r[0], r[1], r[2]);
///         let energy = (x * x - 1.0).powi(2) + y * y + z * z;
///         Ok((energy, array![4.0 * x * (x * x - 1.0), 2.0 * y, 2.0 * z]))
///     }
/// }
///
/// let saddle = StationaryPoint::new(
///     1.0,
///     Array1::zeros(3),
///     Array1::zeros(3),
///     StopReason::Converged,
///     1,
///     SolverIdentity::new(Method::lbfgs(), PathSettings::from_control(Control::default())),
/// )?;
/// let record = edge(&DoubleWell, &EdgeRequest::saddle(saddle), default_same_minimum)?;
/// assert_eq!(record.status, EdgeStatus::Joined);
/// assert_eq!(record.at_minimum, [true, true]);
/// for barrier in record.barriers {
///     assert!(barrier.is_some_and(|height| (height - 1.0).abs() < 1e-6));
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn edge<S, F>(surface: &S, request: &EdgeRequest, same: F) -> Result<EdgeRecord, SaddleError>
where
    S: PointSurface + ?Sized,
    F: Fn(&StationaryPoint, &StationaryPoint) -> bool,
{
    search(surface, request, &same, &mut |surface, end| {
        relax(surface, request, end)
    })
}

/// Search one edge and relax its ends with the caller's function.
///
/// The search is that of [`edge`]. `quench` gets the caller's surface and
/// the last point of a branch, the reverse branch first, and returns the
/// point it relaxed to. It decides the method, the memory, the cap and what
/// it accepts: an end converged when the [`StationaryPoint::stop`] it
/// returns held, as in [`EdgeRecord::new`]. It holds the frozen coordinates
/// itself.
///
/// The negative curvatures of a converged end are counted here, whatever
/// count the returned point carries. That count takes
/// [`StationaryPoint::gradient`] for the gradient of the surface at the
/// point, and starts from a lowest mode that the point carries.
///
/// The record charges [`StationaryPoint::evals`] of the returned point and
/// the evaluations of the count. An error of `quench` becomes
/// [`EdgeRecord::failure`] and charges nothing, because its count is not
/// known.
///
/// # Errors
///
/// Those of [`edge`].
pub fn edge_with_quench<S, F, Q>(
    surface: &S,
    request: &EdgeRequest,
    same: F,
    mut quench: Q,
) -> Result<EdgeRecord, SaddleError>
where
    S: PointSurface + ?Sized,
    F: Fn(&StationaryPoint, &StationaryPoint) -> bool,
    Q: FnMut(&S, ArrayView1<f64>) -> Result<StationaryPoint, SaddleError>,
{
    search(surface, request, &same, &mut |surface, end| {
        let found = quench(surface, end);
        (found.as_ref().map_or(0, |point| point.evals), found)
    })
}

/// The evaluations of one relaxation, and what it found.
type Quenched = (usize, Result<StationaryPoint, SaddleError>);

/// The surface of one search. It counts the evaluations and gives a frozen
/// coordinate no force.
pub(crate) struct Metered<'a, S: ?Sized> {
    surface: &'a S,
    /// One entry per coordinate, or empty for none.
    held: Vec<bool>,
    calls: AtomicUsize,
}

impl<'a, S: PointSurface + ?Sized> Metered<'a, S> {
    pub(crate) fn new(surface: &'a S, held: Vec<bool>) -> Self {
        Self {
            surface,
            held,
            calls: AtomicUsize::new(0),
        }
    }

    pub(crate) fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }

    fn hold(&self, vector: &mut Array1<f64>) {
        for (component, &held) in vector.iter_mut().zip(&self.held) {
            if held {
                *component = 0.0;
            }
        }
    }
}

impl<S: PointSurface + ?Sized> PointSurface for Metered<'_, S> {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let (energy, mut gradient) = self.surface.eval(x)?;
        self.hold(&mut gradient);
        Ok((energy, gradient))
    }

    fn batches_eval(&self) -> bool {
        self.surface.batches_eval()
    }

    fn eval_batch(&self, points: ArrayView2<f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        if !self.surface.batches_eval() {
            return points
                .rows()
                .into_iter()
                .map(|row| self.eval(row))
                .collect();
        }
        self.calls.fetch_add(points.nrows(), Ordering::Relaxed);
        let mut batch = self.surface.eval_batch(points)?;
        for (_, gradient) in &mut batch {
            self.hold(gradient);
        }
        Ok(batch)
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let mut action = self.surface.hessian_vector(x, v)?;
        if let Some(action) = &mut action {
            self.hold(action);
        }
        Ok(action)
    }

    fn hessian_vectors_batch(
        &self,
        x: ArrayView1<f64>,
        directions: ArrayView2<f64>,
    ) -> Result<Option<Array2<f64>>, SaddleError> {
        let mut actions = self.surface.hessian_vectors_batch(x, directions)?;
        if let Some(actions) = &mut actions {
            for mut row in actions.rows_mut() {
                for (component, &held) in row.iter_mut().zip(&self.held) {
                    if held {
                        *component = 0.0;
                    }
                }
            }
        }
        Ok(actions)
    }

    fn excluded_modes(&self, x: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        self.surface.excluded_modes(x)
    }

    fn eval_in_cell(
        &self,
        x: ArrayView1<f64>,
        cell: &[f64; 9],
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let (energy, mut gradient) = self.surface.eval_in_cell(x, cell)?;
        self.hold(&mut gradient);
        Ok((energy, gradient))
    }

    fn cell_grad(
        &self,
        x: ArrayView1<f64>,
        cell: &[f64; 9],
    ) -> Result<Option<[f64; 9]>, SaddleError> {
        self.surface.cell_grad(x, cell)
    }

    fn cauchy_stress(
        &self,
        x: ArrayView1<f64>,
        cell: &[f64; 9],
    ) -> Result<Option<[f64; 9]>, SaddleError> {
        self.surface.cauchy_stress(x, cell)
    }
}

/// One branch of the path, without the saddle where it starts.
struct Branch<'a> {
    saddle: &'a StationaryPoint,
    points: Vec<Array1<f64>>,
    energy: Vec<f64>,
    arc: Vec<f64>,
    at_minimum: bool,
}

impl<'a> Branch<'a> {
    fn at(saddle: &'a StationaryPoint) -> Self {
        Self {
            saddle,
            points: Vec::new(),
            energy: Vec::new(),
            arc: Vec::new(),
            at_minimum: false,
        }
    }

    /// The last point, the saddle for a branch without a step.
    fn end(&self) -> &Array1<f64> {
        self.points.last().unwrap_or(&self.saddle.point)
    }

    /// Step until the branch reaches a minimum or the steps are spent.
    fn follow<S: PointSurface + ?Sized>(
        &mut self,
        metered: &Metered<'_, S>,
        request: &EdgeRequest,
        mode: &Array1<f64>,
        direction: IrcDirection,
    ) -> Result<(), EdgeFailure> {
        let saddle = &self.saddle.point;
        let stopped = |step| move |error| EdgeFailure::path(direction, step, error);
        let metric = request.metric(saddle.len()).map_err(stopped(1))?;
        let mut session = request
            .launch(saddle, mode, direction)
            .map_err(stopped(1))?;
        let mut arc = 0.0;
        for step in 1..=request.path_steps.max(1) {
            let report = session.step(metered).map_err(stopped(step))?;
            let mut point = session.position().to_owned();
            for ((x, &start), &held) in point.iter_mut().zip(saddle).zip(&metered.held) {
                if held {
                    *x = start;
                }
            }
            let moved = &point - self.end();
            let length = metric
                .norm(MetricTangent::new(moved.view()))
                .map_err(stopped(step))?;
            // A step whose trials were all rejected stays where it was.
            if length > 0.0 {
                arc += length;
                self.points.push(point);
                self.energy.push(report.energy);
                self.arc.push(arc);
            }
            if report.at_minimum {
                self.at_minimum = true;
                break;
            }
        }
        Ok(())
    }
}

/// The path from the end of `reverse` through the saddle to that of `forward`.
fn joined(saddle: &StationaryPoint, [reverse, forward]: [Branch<'_>; 2]) -> ReactionCoordinate {
    fn join<T>(mut reverse: Vec<T>, saddle: T, forward: Vec<T>) -> Vec<T> {
        reverse.reverse();
        reverse.push(saddle);
        reverse.extend(forward);
        reverse
    }
    let behind = reverse.arc.into_iter().map(|arc| -arc).collect();
    ReactionCoordinate {
        points: join(reverse.points, saddle.point.clone(), forward.points),
        energy: join(reverse.energy, saddle.value, forward.energy),
        arc: join(behind, 0.0, forward.arc),
    }
}

/// What a search has found so far.
#[derive(Default)]
struct Progress {
    saddle: Option<StationaryPoint>,
    saddle_hessian: Option<HessianSource>,
    minima: [Option<StationaryPoint>; 2],
    end_hessians: [Option<HessianSource>; 2],
    path: Option<(ReactionCoordinate, [bool; 2])>,
    evals: ChargedEvaluations,
}

fn search<S, F>(
    surface: &S,
    request: &EdgeRequest,
    same: &F,
    quench: &mut dyn FnMut(&S, ArrayView1<f64>) -> Quenched,
) -> Result<EdgeRecord, SaddleError>
where
    S: PointSurface + ?Sized,
    F: Fn(&StationaryPoint, &StationaryPoint) -> bool,
{
    request.check()?;
    let metered = Metered::new(surface, request.held());
    let mut progress = Progress::default();
    let stopped = match progress.run(&metered, request, same, quench) {
        Err(failure) if metered.calls() == 0 => return Err(failure.error),
        stopped => stopped,
    };
    let mut ends = progress.minima.each_ref().map(Option::as_ref);
    if let Err(failure) = &stopped
        && failure.stage == EdgeStage::Quench
    {
        // An end whose count failed stays in the record without a role.
        for (end, direction) in ends.iter_mut().zip(BRANCHES) {
            if failure.direction == Some(direction) {
                *end = None;
            }
        }
    }
    let ends = roles(ends, &request.known, same);
    let mut record = EdgeRecord::new(progress.saddle, progress.minima, ends, progress.evals)?
        .with_hessians(progress.saddle_hessian, progress.end_hessians);
    if let Some((path, at_minimum)) = progress.path {
        record = record.with_path(path, at_minimum);
    }
    Ok(match stopped {
        Ok(()) => record,
        Err(failure) => record.with_failure(failure),
    })
}

impl Progress {
    fn run<S, F>(
        &mut self,
        metered: &Metered<'_, S>,
        request: &EdgeRequest,
        same: &F,
        quench: &mut dyn FnMut(&S, ArrayView1<f64>) -> Quenched,
    ) -> Result<(), EdgeFailure>
    where
        S: PointSurface + ?Sized,
        F: Fn(&StationaryPoint, &StationaryPoint) -> bool,
    {
        let found = self.find_saddle(metered, request, same);
        self.evals.search = metered.calls();
        found.map_err(EdgeFailure::search)?;
        let Some((saddle, mode)) = self.saddle.as_ref().and_then(descent_start) else {
            return Ok(());
        };
        let mut mode = mode.clone();
        metered.hold(&mut mode);

        self.minima = [None, None];
        let mut branches = [Branch::at(saddle), Branch::at(saddle)];
        let followed = branches
            .iter_mut()
            .zip(BRANCHES)
            .try_for_each(|(branch, direction)| branch.follow(metered, request, &mode, direction));
        self.evals.path = metered.calls() - self.evals.search;
        let at_minimum = branches.each_ref().map(|branch| branch.at_minimum);
        let ends = branches.each_ref().map(|branch| branch.end().clone());
        self.path = Some((joined(saddle, branches), at_minimum));
        followed?;

        let check = request.saddle_check.with_lowest(1);
        for (side, (end, direction)) in ends.iter().zip(BRANCHES).enumerate() {
            let stopped = |error| EdgeFailure::quench(direction, error);
            let (evals, found) = quench(metered.surface, end.view());
            self.evals.quench += evals;
            let found = found.map_err(stopped)?;
            if found.point.len() != end.len() {
                return Err(stopped(SaddleError::Shape(format!(
                    "the relaxation returned {} coordinates for {}",
                    found.point.len(),
                    end.len()
                ))));
            }
            // Kept as found when the count fails.
            let minimum = self.minima[side].insert(found);
            if settled(minimum) {
                let before = metered.calls();
                let counted = certified(metered, request, &check, minimum);
                let evals = metered.calls() - before;
                self.evals.quench += evals;
                let source = counted.map(|(counted, source)| {
                    *minimum = counted;
                    source
                });
                minimum.evals += evals;
                self.end_hessians[side] = Some(source.map_err(stopped)?);
            }
        }
        Ok(())
    }

    /// Store the saddle with its lowest mode and its count of negative
    /// curvatures. Two minima that are the same leave none.
    fn find_saddle<S, F>(
        &mut self,
        metered: &Metered<'_, S>,
        request: &EdgeRequest,
        same: &F,
    ) -> Result<(), SaddleError>
    where
        S: PointSurface + ?Sized,
        F: Fn(&StationaryPoint, &StationaryPoint) -> bool,
    {
        let found = match &request.start {
            EdgeStart::Saddle(saddle) => StationaryPoint::clone(saddle),
            EdgeStart::Minima {
                left,
                right,
                saddle_solver,
            } => {
                self.minima = [left, right].map(|minimum| Some(StationaryPoint::clone(minimum)));
                if same(left, right) {
                    return Ok(());
                }
                between(metered, &request.connect, left, right, saddle_solver)?
            }
        };
        // Kept as found when the check fails.
        let saddle = self.saddle.insert(found);
        self.saddle_hessian = request.saddle_hessian;
        if settled(saddle) && self.saddle_hessian.is_none() {
            let (counted, source) = certified(metered, request, &request.saddle_check, saddle)?;
            *saddle = counted;
            self.saddle_hessian = Some(source);
        }
        Ok(())
    }
}

/// The saddle and the mode of a descent, for a saddle of first order.
fn descent_start(saddle: &StationaryPoint) -> Option<(&StationaryPoint, &Array1<f64>)> {
    match &saddle.lowest {
        LowestCurvature::Computed { mode, .. } if first_order(saddle) => Some((saddle, mode)),
        _ => None,
    }
}

/// The point [`connect`] returns for two minima. Its stop held when the
/// search met its force tolerance there.
fn between<S: PointSurface + ?Sized>(
    metered: &Metered<'_, S>,
    config: &ConnectConfig,
    left: &StationaryPoint,
    right: &StationaryPoint,
    solver: &SolverIdentity,
) -> Result<StationaryPoint, SaddleError> {
    let report = connect(
        |x| {
            let (energy, gradient) = metered.eval(ArrayView1::from(x))?;
            Ok((energy, gradient.to_vec()))
        },
        &left.point.to_vec(),
        &right.point.to_vec(),
        config,
    )?;
    let stop = if report.kind == 's' && report.force_norm <= config.forcetol {
        StopReason::Converged
    } else {
        StopReason::MaxIter
    };
    let point = Array1::from_vec(report.position);
    // The report of the search has no gradient.
    let (energy, gradient) = metered.eval(point.view())?;
    StationaryPoint::new(
        energy,
        point,
        gradient,
        stop,
        metered.calls(),
        solver.clone(),
    )
    .map_err(stationary_error)
}

/// `point` with its lowest mode and its count of negative curvatures, and the
/// source of both. The mode that `point` carries is a start vector.
fn certified<S: PointSurface + ?Sized>(
    metered: &Metered<'_, S>,
    request: &EdgeRequest,
    check: &SaddleIndexCheck,
    point: &StationaryPoint,
) -> Result<(StationaryPoint, HessianSource), SaddleError> {
    let hint = match &point.lowest {
        LowestCurvature::Computed { mode, .. } => Some(mode.view()),
        _ => None,
    };
    let found = certify_free(
        check,
        metered,
        point.point.view(),
        point.gradient.clone(),
        hint,
        metered.held.clone(),
    )?;
    if !found.index.converged {
        return Err(SaddleError::Solver(format!(
            "{} Hessian actions do not resolve the lowest curvatures to {:e}",
            check.max_actions, check.residual_tol
        )));
    }
    let Some((&curvature, mode)) = found.index.curvatures.first().zip(found.vectors.first()) else {
        return Err(SaddleError::Invalid(
            "the point has no coordinate that can move".into(),
        ));
    };
    let (count, sign_bound) = if request.turns(point.point.len()) {
        without_turns(&found, point, check.negative_tol)?
    } else {
        (found.index.index, check.negative_tol)
    };
    let source = if found.index.evaluations == 0 {
        HessianSource::Analytic
    } else {
        HessianSource::Difference {
            scheme: check.difference,
            dr: check.dr,
        }
    };
    let counted = point
        .clone()
        .with_lowest(curvature, mode.clone())
        .and_then(|point| point.with_negative_count(count, sign_bound))
        .map_err(stationary_error)?;
    Ok((counted, source))
}

/// The count of the negative curvatures of a free structure without those
/// that a turn of the structure explains, and the bound that decides their
/// sign.
///
/// The energy does not change when the structure turns, so its Hessian takes
/// the turn `t = w x r` to `w x g`. A turn has no curvature where the
/// gradient `g` vanishes, but a relaxation leaves a force `f`, and at the
/// distance `r` from the centre that makes a curvature of the size `f / r`.
/// With `t` the turn closest to the mode `u` of the curvature `theta`, the
/// curvature along the rest `u - t` is `theta - (2 u - t) . (w x g)`. A turn
/// explains `theta` when that rest is not negative.
///
/// A turn leaves the count when it and every negative curvature closer to
/// zero is explained, and the next one is more than twice as large. The
/// bound is twice the largest curvature that leaves. The two halves of the
/// bend of a nearly straight structure have almost the same curvature, and
/// one of them is a turn: both stay, and the smaller turns still leave.
fn without_turns(
    found: &Certificate,
    point: &StationaryPoint,
    negative_tol: f64,
) -> Result<(usize, f64), SaddleError> {
    let atoms = point.point.len() / 3;
    let mut arms = point.point.clone();
    for axis in 0..3 {
        let mut along = arms.slice_mut(s![axis..;3]);
        let centre = along.sum() / atoms as f64;
        along -= centre;
    }
    let (arms, pulls) = (turned(arms.view()), turned(point.gradient.view()));
    let (moments, axes) = exact_eigh(arms.dot(&arms.t()).view())?;
    let straight = STRAIGHT * moments[2];

    let mut kept = (found.index.index, negative_tol);
    let curvatures = &found.index.curvatures;
    // Ascending, so the last negative curvature is the closest to zero.
    for i in (0..found.index.index).rev() {
        let (theta, mode) = (curvatures[i], &found.vectors[i]);
        let mut spin = Array1::zeros(3);
        for (&moment, axis) in moments.iter().zip(axes.columns()) {
            if moment > straight {
                spin.scaled_add(axis.dot(&arms.dot(mode)) / moment, &axis);
            }
        }
        let turn = spin.dot(&arms);
        let rest = theta - (2.0 * mode - turn).dot(&spin.dot(&pulls));
        if rest < -negative_tol {
            break;
        }
        let sign_bound = negative_tol.max(-2.0 * theta);
        if i == 0 || curvatures[i - 1] < -sign_bound {
            kept = (i, sign_bound);
        }
    }
    Ok(kept)
}

/// `e x v` for every atom of `v`, one row for each axis `e`.
fn turned(v: ArrayView1<f64>) -> Array2<f64> {
    let mut rows = Array2::zeros((3, v.len()));
    for atom in (0..v.len()).step_by(3) {
        for axis in 0..3 {
            let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
            rows[(axis, atom + next)] = -v[atom + last];
            rows[(axis, atom + last)] = v[atom + next];
        }
    }
    rows
}

/// L-BFGS from `start` under [`EdgeRequest::quench`].
fn relax<S: PointSurface + ?Sized>(
    surface: &S,
    request: &EdgeRequest,
    start: ArrayView1<f64>,
) -> Quenched {
    let metered = Metered::new(surface, request.held());
    let mut solver = Solver::new(Method::lbfgs(), request.quench.clone(), start.len());
    if let Some(mask) = &request.frozen {
        solver.set_frozen(mask);
    }
    let [x, y, z] = request.pbc;
    solver.set_pbc_axes(x, y, z);
    // The record keeps the mask and the axes, and no rigid motion leaves a
    // step. A step is a combination of gradients and of earlier steps: a
    // coordinate without a force keeps its bits, and forces without a net
    // part do not move the cell.
    solver.set_project_rigid(false);
    // A failed evaluation is NaN to the solver, which stops there or goes on
    // with another step. The error is the cause of a stop that did not hold
    // only when no later evaluation succeeded.
    let last: Mutex<Option<SaddleError>> = Mutex::new(None);
    let note = |error| *last.lock().unwrap_or_else(PoisonError::into_inner) = error;
    let eval = |x: ArrayView1<f64>| match metered.eval(x) {
        Ok(found) => {
            note(None);
            found
        }
        Err(error) => {
            note(Some(error));
            (f64::NAN, Array1::from_elem(x.len(), f64::NAN))
        }
    };
    let mut point = start.to_owned();
    let found = match crate::solver_run_dyn(&mut solver, start.len(), &mut point, &eval) {
        Ok(report) => solver.stationary_point(&report).map_err(stationary_error),
        Err(error) => Err(SaddleError::Solver(error.to_string())),
    };
    let found = match last.into_inner().unwrap_or_else(PoisonError::into_inner) {
        Some(error) if !found.as_ref().is_ok_and(settled) => Err(error),
        _ => found,
    };
    (metered.calls(), found)
}

fn stationary_error(error: StationaryError) -> SaddleError {
    match error {
        StationaryError::NonFinite { what } => SaddleError::NonFinite(what),
        StationaryError::Shape { .. } | StationaryError::ModeShape { .. } => {
            SaddleError::Shape(error.to_string())
        }
        other => SaddleError::Invalid(other.to_string()),
    }
}

/// What each end is.
fn roles<F>(ends: [Option<&StationaryPoint>; 2], known: &[KnownMinimum], same: &F) -> [EndRole; 2]
where
    F: Fn(&StationaryPoint, &StationaryPoint) -> bool,
{
    let ends = ends.map(|end| end.filter(|end| settled(end)));
    let own = ends.map(|end| match end {
        None => EndRole::NotConverged,
        Some(end) if unstable(end) => EndRole::NegativeCurvature,
        Some(end) => known
            .iter()
            .find(|known| same(end, &known.point))
            .map_or(EndRole::New, |known| EndRole::Known { index: known.index }),
    });
    let one_minimum = |ends: [Option<&StationaryPoint>; 2]| match ends {
        [Some(left), Some(right)] => same(left, right),
        _ => false,
    };
    match own {
        [EndRole::New, EndRole::New] if one_minimum(ends) => [EndRole::SameBasin; 2],
        [known @ EndRole::Known { .. }, EndRole::New]
        | [EndRole::New, known @ EndRole::Known { .. }]
            if one_minimum(ends) =>
        {
            [known; 2]
        }
        own => own,
    }
}
