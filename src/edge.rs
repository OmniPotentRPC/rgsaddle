//! One edge of a network of stationary points.
//!
//! [`edge`] takes a saddle, or two minima that [`crate::connect()`] joins
//! through one. It certifies that the saddle has one negative curvature,
//! follows the reaction path down on both sides with [`IrcSession`],
//! relaxes both ends, and returns one [`EdgeRecord`]: the stationary
//! points, the barriers, what each end is, and the surface evaluations of
//! each stage.
//!
//! A search that finds no edge has a record too. It says that a stage
//! failed and keeps the error with the place where it arose, that an end
//! did not converge, or that both ends are one minimum. Only an error that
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

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgmin::{
    Control, LowestCurvature, Method, NegativeSpectrum, Solver, SolverIdentity, StationaryError,
    StationaryPoint, StopNorm, StopReason,
};

use crate::art::{ArtConfig, euclidean, structure_distance};
use crate::connect::{ConnectConfig, connect};
use crate::error::SaddleError;
use crate::irc::{IrcConfig, IrcDirection, IrcSession};
use crate::mass_metric::{MassMetric, MetricTangent};
use crate::minmode::PointSurface;
use crate::relax::{DEFAULT_FORCE_TOL, DEFAULT_MAX_STEPS};
use crate::saddle_index::{SaddleIndexCheck, certify_free};

/// Layout stored in [`EdgeRecord::format`].
///
/// A reader that does not know this value refuses the record. A later layout
/// stores a larger value and keeps every field this layout has.
pub const EDGE_FORMAT: u32 = 1;

/// Default of [`EdgeRequest::path_steps`].
pub const DEFAULT_PATH_STEPS: usize = 500;

/// The branches of the path in the order of [`EdgeRecord::minima`].
const BRANCHES: [IrcDirection; 2] = [IrcDirection::Reverse, IrcDirection::Forward];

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
    /// converge, or an end did not converge.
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
    /// No minimum: the relaxation did not converge or did not run.
    NotConverged,
    /// Both ends are the same minimum, which is not in
    /// [`EdgeRequest::known`].
    SameBasin,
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
    /// The relaxation of both ends.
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
    /// Relaxing an end of the path.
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

    /// An error of the relaxation of the end towards `direction`.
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
    /// How the negative curvatures of the saddle are counted. A saddle that
    /// carries its lowest mode and its count is not checked again. The
    /// escape is not read. Default [`SaddleIndexCheck::default`].
    pub saddle_check: SaddleIndexCheck,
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
    /// curvatures, and with a count of the negative ones it replaces that
    /// search.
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
    /// The two ends. A search between two minima that found no saddle of
    /// first order keeps those two here.
    pub minima: [Option<StationaryPoint>; 2],
    /// Value of the saddle less the value of each end. `None` without a
    /// converged saddle of first order or without a converged end.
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
    /// has no point or one whose stop did not hold, or when only one end is
    /// [`EndRole::SameBasin`]. [`SaddleError::NonFinite`] when a barrier
    /// overflows.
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
            if role != EndRole::NotConverged && !end.as_ref().is_some_and(settled) {
                return Err(SaddleError::Invalid(format!(
                    "an end with the role {role:?} needs a converged point"
                )));
            }
        }
        if (ends[0] == EndRole::SameBasin) != (ends[1] == EndRole::SameBasin) {
            return Err(SaddleError::Invalid(
                "either both ends are the same minimum or none is".into(),
            ));
        }
        let top = saddle.as_ref().filter(|saddle| first_order(saddle));
        let barriers = minima.each_ref().map(|end| {
            let end = end.as_ref().filter(|end| settled(end))?;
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
            [EndRole::NotConverged, _] | [_, EndRole::NotConverged] => EdgeStatus::Disconnected,
            _ if top.is_some() => EdgeStatus::Joined,
            _ => EdgeStatus::Disconnected,
        };
        Ok(Self {
            format: EDGE_FORMAT,
            status,
            saddle,
            minima,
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
/// both ends under [`EdgeRequest::quench`].
///
/// `same` decides whether two points are one minimum;
/// [`default_same_minimum`] is a comparison for small structures. The ends
/// are looked up in [`EdgeRequest::known`] first. When at most one of them
/// is there, they are compared with each other.
///
/// Lengths, energies and masses are in the units of the surface, Angstrom,
/// eV and amu for the defaults.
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
/// it accepts: an end is a minimum when the [`StationaryPoint::stop`] it
/// returns held, as in [`EdgeRecord::new`]. It holds the frozen coordinates
/// itself.
///
/// The record charges [`StationaryPoint::evals`] of the returned point. An
/// error of `quench` becomes [`EdgeRecord::failure`] and charges nothing,
/// because its count is not known.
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
struct Metered<'a, S: ?Sized> {
    surface: &'a S,
    /// One entry per coordinate, or empty for none.
    held: Vec<bool>,
    calls: AtomicUsize,
}

impl<'a, S: PointSurface + ?Sized> Metered<'a, S> {
    fn new(surface: &'a S, held: Vec<bool>) -> Self {
        Self {
            surface,
            held,
            calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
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

    fn eval_batch(&self, points: ArrayView2<f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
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

    fn excluded_modes(&self, x: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        self.surface.excluded_modes(x)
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
    minima: [Option<StationaryPoint>; 2],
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
    let ends = roles(&progress.minima, &request.known, same);
    let mut record = EdgeRecord::new(progress.saddle, progress.minima, ends, progress.evals)?;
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

        for ((minimum, end), direction) in self.minima.iter_mut().zip(&ends).zip(BRANCHES) {
            let (evals, found) = quench(metered.surface, end.view());
            self.evals.quench += evals;
            let found = found.map_err(|error| EdgeFailure::quench(direction, error))?;
            if found.point.len() != end.len() {
                let error = SaddleError::Shape(format!(
                    "the relaxation returned {} coordinates for {}",
                    found.point.len(),
                    end.len()
                ));
                return Err(EdgeFailure::quench(direction, error));
            }
            *minimum = Some(found);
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
        self.saddle = Some(found.clone());
        if settled(&found) {
            self.saddle = Some(certified(metered, &request.saddle_check, found)?);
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

/// `saddle` with its lowest mode and its count of negative curvatures.
fn certified<S: PointSurface + ?Sized>(
    metered: &Metered<'_, S>,
    check: &SaddleIndexCheck,
    saddle: StationaryPoint,
) -> Result<StationaryPoint, SaddleError> {
    let hint = match (&saddle.lowest, &saddle.negative) {
        (LowestCurvature::Computed { .. }, NegativeSpectrum::Computed { .. }) => {
            return Ok(saddle);
        }
        (LowestCurvature::Computed { mode, .. }, _) => Some(mode.view()),
        _ => None,
    };
    let found = certify_free(
        check,
        metered,
        saddle.point.view(),
        saddle.gradient.clone(),
        hint,
        metered.held.clone(),
    )?;
    if !found.index.converged {
        return Err(SaddleError::Solver(format!(
            "{} Hessian actions do not resolve the lowest curvatures of the saddle to {:e}",
            check.max_actions, check.residual_tol
        )));
    }
    let Some((&curvature, mode)) = found.index.curvatures.first().zip(found.vectors.first()) else {
        return Err(SaddleError::Invalid(
            "the saddle has no coordinate that can move".into(),
        ));
    };
    saddle
        .with_lowest(curvature, mode.clone())
        .and_then(|saddle| saddle.with_negative_count(found.index.index, check.negative_tol))
        .map_err(stationary_error)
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
fn roles<F>(minima: &[Option<StationaryPoint>; 2], known: &[KnownMinimum], same: &F) -> [EndRole; 2]
where
    F: Fn(&StationaryPoint, &StationaryPoint) -> bool,
{
    let ends = minima
        .each_ref()
        .map(|end| end.as_ref().filter(|end| settled(end)));
    let own = ends.map(|end| match end {
        None => EndRole::NotConverged,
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
