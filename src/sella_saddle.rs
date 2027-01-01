//! Sella order-1 session: P-RFO + TrustRegion over a Cartesian or internals PES.
//!
//! `sella.optimize.optimize.Sella` with `order=1`, `method=prfo`.
//! Distinct from [`crate::minmode::MinModeSession`] (dimer / Lanczos
//! force inversion). Default geometry is the rigid quotient; pass a
//! [`Constraints`] chart through [`SellaSaddleSession::with_chart`],
//! or [`SellaSaddleSession::on_internal`] for Sella `InternalPES`,
//! or [`SellaSaddleSession::on_cell_internal`] for `CellInternalPES`.
//! Hosts own the loop.

use crate::prfo::prfo_trust_region;
use ndarray::{Array1, Array2, ArrayView1, s};
use rgmin::Manifold;
use rgmin::vecops::{Vector, axpy, dot, vdot, vnrm2};

use crate::cell_log::CellState;
use crate::climbed_mode::ClimbedModes;
use crate::constraints::Constraints;
use crate::edge::Metered;
use crate::error::SaddleError;
use crate::geom::{SellaGeom, TrustSchedule, accepted_trust};
use crate::minmode::PointSurface;
use crate::pes::CartesianPes;
use crate::pes_internal::{
    CellCartesianPes, CellInternalPes, InternalPes, SellaPes, chart_cell_grad,
};
use crate::search_end::{EndCheck, Ground, Place, Rigid, SearchEnd, settle_end};
use crate::topology::Wilson;

/// Trust-region, eigensolver, and P-RFO controls for [`SellaSaddleSession`].
///
/// Non-exhaustive: start from [`SellaSaddleConfig::default`] and chain
/// the `with_*` setters.
#[non_exhaustive]
pub struct SellaSaddleConfig {
    /// Trust radius, in the host's length unit.
    pub delta: f64,
    /// Factor by which a good step grows the trust radius.
    pub sigma_inc: f64,
    /// Factor by which a poor step shrinks the trust radius.
    pub sigma_dec: f64,
    /// A ratio above this grows the trust radius.
    pub rho_inc: f64,
    /// A ratio below this shrinks the trust radius.
    pub rho_dec: f64,
    /// Smallest trust radius the schedule will use.
    pub delta_min: f64,
    /// The search stops when the largest absolute force component falls under this value, in the host's force units.
    pub force_tol: f64,
    /// Which norm of the force is compared with the tolerance.
    pub force_gate: crate::ForceGate,
    /// Number of modes the step maximizes. One is a first-order saddle.
    pub order: usize,
    /// Sella `eig=true`: periodic Rayleigh-Ritz on the free Hessian.
    pub eig: bool,
    /// Sella `nsteps_per_diag`.
    pub nsteps_per_diag: usize,
    /// Sella `gamma` residual scale. `<= 0` is exact eigh.
    pub gamma: f64,
    /// Where a dense symmetric eigenproblem is solved.
    pub eigen_device: crate::EigenDevice,
    /// Sella `rayleigh_ritz(..., method=)`.
    pub expand: crate::ExpandKind,
    /// Restricted step: TrustRegion, RestrictedAtomicStep (Cartesian),
    /// MaxInternalStep (internals). RAS refuses internals.
    pub restricted: crate::RestrictedKind,
    /// Take the Ritz pairs of each finite-difference diagonalization
    /// from the symmetrized products its residual test reads, as Sella
    /// does. Off by default: the mean of `V^T AV` and its transpose.
    pub symmetrized_ritz: bool,
    /// Bound only the largest atom move, from the first step, when the
    /// Euclidean radius `delta * n_free` starts at one distance unit or
    /// less: ten free coordinates or fewer at the default `delta`.
    /// This is Sella's Cartesian restricted atomic step, whose radius
    /// is `delta0` and is not scaled by the free dimension. The ceiling
    /// is `max(delta, 0.1)`, never above that Euclidean radius, and
    /// moves with rho. Larger searches cap the atom move either way.
    /// Applies to Cartesian `TrustRegion` sessions with `eig`. On by
    /// default; off keeps the Euclidean radius alone for these searches.
    pub small_system_atom_ceiling: bool,
    /// Look at the surface where the force is gone, and do not report a
    /// minimum as a saddle. `None` stops at the force alone.
    pub end_check: Option<EndCheck>,
}

with_setters!(SellaSaddleConfig {
    with_delta => delta: val f64,
    with_sigma_inc => sigma_inc: val f64,
    with_sigma_dec => sigma_dec: val f64,
    with_rho_inc => rho_inc: val f64,
    with_rho_dec => rho_dec: val f64,
    with_delta_min => delta_min: val f64,
    with_force_tol => force_tol: val f64,
    with_force_gate => force_gate: val crate::ForceGate,
    with_order => order: val usize,
    with_eig => eig: val bool,
    with_nsteps_per_diag => nsteps_per_diag: val usize,
    with_gamma => gamma: val f64,
    with_eigen_device => eigen_device: val crate::EigenDevice,
    with_expand => expand: val crate::ExpandKind,
    with_restricted => restricted: val crate::RestrictedKind,
    with_symmetrized_ritz => symmetrized_ritz: val bool,
    with_small_system_atom_ceiling => small_system_atom_ceiling: val bool,
    with_end_check => end_check: opt EndCheck,
});

impl SellaSaddleConfig {
    fn schedule(&self) -> TrustSchedule {
        TrustSchedule::default()
            .with_sigma_inc(self.sigma_inc)
            .with_sigma_dec(self.sigma_dec)
            .with_rho_inc(self.rho_inc)
            .with_rho_dec(self.rho_dec)
            .with_delta_min(self.delta_min)
    }
}

impl Default for SellaSaddleConfig {
    fn default() -> Self {
        let sch = TrustSchedule::saddle();
        Self {
            delta: 0.1,
            sigma_inc: sch.sigma_inc,
            sigma_dec: sch.sigma_dec,
            rho_inc: sch.rho_inc,
            rho_dec: sch.rho_dec,
            delta_min: sch.delta_min,
            force_tol: 1e-3,
            force_gate: crate::ForceGate::MaxForceOnAtom,
            order: 1,
            eig: true,
            nsteps_per_diag: 3,
            gamma: 0.1,
            eigen_device: crate::EigenDevice::Host,
            expand: crate::ExpandKind::Jd0,
            restricted: crate::RestrictedKind::TrustRegion,
            symmetrized_ritz: false,
            small_system_atom_ceiling: true,
            end_check: Some(EndCheck::default()),
        }
    }
}

/// Model state a rejected trial puts back. The Hessian product and the
/// free diagonalization both write this before the prediction is known.
struct TrialModel {
    hessian: Option<Array2<f64>>,
    update: Option<crate::HessUpdate>,
    hvp_started: bool,
    hvp_since: i32,
    steps_since_diag: usize,
    ritz_v: Option<Array2<f64>>,
    climbed: ClimbedModes,
}

/// Which per-atom bound a Cartesian step carries.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AtomCeiling {
    /// The Euclidean trust radius alone.
    Off,
    /// The Euclidean radius, then the atom ceiling when one atom passes it.
    OverEuclidean,
    /// Sella's restricted atomic step: the atom ceiling alone.
    Alone,
}

/// Diagnostics returned by [`SellaSaddleSession::step`] and [`SellaSaddleSession::run`].
#[derive(Clone, Debug)]
pub struct SellaSaddleReport {
    /// Potential energy in the host's energy unit.
    pub energy: f64,
    /// Convergence force norm selected by [`SellaSaddleConfig::force_gate`], in the host's force units.
    pub max_force: f64,
    /// `true` once `max_force` is at or below [`SellaSaddleConfig::force_tol`]
    /// and the point is not known to be a minimum. A search that ends at a
    /// minimum keeps this `false` and no longer moves, so a loop on it needs a
    /// limit or [`SellaSaddleSession::end`], which tells the two apart.
    pub at_saddle: bool,
    /// Ratio of the actual energy change to the model's prediction.
    pub rho: f64,
    /// Trust radius, in the host's length unit.
    pub delta: f64,
}

/// Step-by-step Sella P-RFO saddle search over Cartesian, internal, or cell charts.
///
/// Where the force is gone the search looks at the surface once more, for a
/// direction of negative curvature: see [`SellaSaddleConfig::end_check`].
/// [`SellaSaddleSession::end`] has what it found. That takes one or two forces
/// at a saddle as a rule. A search that has ended stays where it is.
pub struct SellaSaddleSession {
    pes: SellaPes,
    config: SellaSaddleConfig,
    geom: SellaGeom,
    delta: f64,
    rho: f64,
    steps_since_diag: usize,
    ritz_v: Option<ndarray::Array2<f64>>,
    /// Sella `first_diag`: the Cartesian model has seen one true
    /// Hessian diagonalization.
    hvp_started: bool,
    /// Steps since that diagonalization. Sella waits `nsteps_per_diag`
    /// before it looks at the curvature sign again.
    hvp_since: i32,
    /// Largest atomic displacement allowed when the Euclidean radius
    /// was scaled by `n_free` past one distance unit, or in its place
    /// for a small search. Grows and shrinks with the rho schedule.
    /// Unused while [`Self::atom_ceiling`] is off.
    atom_delta: f64,
    /// Rebuilds of an automatic internals chart so far.
    restarts: usize,
    /// The most recent of them.
    last_rebuild: Option<crate::RebuildReport>,
    climbed: ClimbedModes,
    /// Gradient of the atoms where the session stands.
    gradient: Array1<f64>,
    /// The last place that still had a force.
    before: Option<Place>,
    end: SearchEnd,
    /// What the step that ended the search has reported.
    last: Option<SellaSaddleReport>,
    evaluations: usize,
}

/// The coordinates of a [`SellaSaddleSession`] on `surface`.
struct SellaGround<'a, S> {
    session: &'a SellaSaddleSession,
    surface: &'a Metered<'a, S>,
}

impl<S: PointSurface> SellaGround<'_, S> {
    fn gradient(
        &self,
        x: &Array1<f64>,
        g: &Array1<f64>,
        cell: Option<&CellState>,
    ) -> Result<Array1<f64>, SaddleError> {
        if g.len() != x.len() {
            return Err(SaddleError::Shape("surface gradient length changed".into()));
        }
        Ok(match (&self.session.pes, cell) {
            (SellaPes::Cartesian(_), _) => self.session.geom.egrad2rgrad(x, g),
            (SellaPes::Internal(pes), _) => pes.mask_gradient(g.view()),
            (_, None) => g.clone(),
            (_, Some(cell)) => {
                let of_cell = chart_cell_grad(self.surface, x.view(), cell)?;
                ndarray::concatenate![ndarray::Axis(0), *g, of_cell]
            }
        })
    }
}

impl<S: PointSurface> Ground for SellaGround<'_, S> {
    fn open(&self, place: &Place) -> Result<Array2<f64>, SaddleError> {
        let (jacobian, tolerance) = match &self.session.pes {
            SellaPes::Cartesian(_) => return Ok(self.session.geom.ufree(&place.x)),
            SellaPes::Cell(_) => return Ok(Array2::eye(place.gradient.len())),
            SellaPes::Internal(pes) => (pes.real_jacobian_at(place.x.view())?, pes.sv_tol()),
            SellaPes::CellInternal(pes) => {
                let pes = pes.internals();
                (pes.real_jacobian_at(place.x.view())?, pes.sv_tol())
            }
        };
        let wilson = Wilson::new(&jacobian, tolerance)?;
        let atoms = wilson.right_basis();
        let cell = place.gradient.len() - atoms.nrows();
        let mut open = Array2::zeros((atoms.nrows() + cell, atoms.ncols() + cell));
        open.slice_mut(s![..atoms.nrows(), ..atoms.ncols()])
            .assign(atoms);
        for k in 0..cell {
            open[(atoms.nrows() + k, atoms.ncols() + k)] = 1.0;
        }
        Ok(open)
    }

    fn go(&self, displacement: Array1<f64>) -> Result<Place, SaddleError> {
        let pes = &self.session.pes;
        let here = pes.position();
        let of_atoms = displacement.slice(s![..here.len()]);
        let x = match pes {
            SellaPes::Cartesian(_) => self
                .session
                .geom
                .retract(&here.to_owned(), &of_atoms.to_owned()),
            _ => &here + &of_atoms,
        };
        let mut cell = self.session.cell_state().cloned();
        let (energy, g) = match &mut cell {
            Some(cell) => {
                cell.kick_params(&displacement.slice(s![here.len()..]).to_owned())?;
                self.surface.eval_in_cell(x.view(), &cell.cell9())?
            }
            None => self.surface.eval(x.view())?,
        };
        Ok(Place {
            energy,
            gradient: self.gradient(&x, &g, cell.as_ref())?,
            x,
            cell,
        })
    }

    fn action(&self, direction: ArrayView1<f64>) -> Result<Option<Array1<f64>>, SaddleError> {
        let session = self.session;
        // The force of a held equality bends the surface that it holds to,
        // and a product with the Hessian of the energy has no part of that.
        let flat = match &session.pes {
            SellaPes::Cartesian(_) => matches!(session.geom, SellaGeom::Kind(_)),
            SellaPes::Internal(_) => true,
            SellaPes::Cell(_) | SellaPes::CellInternal(_) => false,
        };
        if !flat {
            return Ok(None);
        }
        let image = self
            .surface
            .hessian_vector(session.pes.position(), direction)?;
        Ok(image.map(|image| match &session.pes {
            SellaPes::Internal(pes) => pes.mask_gradient(image.view()),
            _ => image,
        }))
    }

    fn spent(&self) -> usize {
        self.surface.calls()
    }
}

impl SellaSaddleSession {
    /// Build a Cartesian saddle session on `x` (`3N`) with per-atom `masses` (`N`), using the rigid quotient for `N >= 3`.
    pub fn new(
        config: SellaSaddleConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
    ) -> Result<Self, SaddleError> {
        let geom = SellaGeom::cartesian(x.len());
        Self::on(config, x, masses, geom)
    }

    /// Retract on a live equality chart instead of the rigid quotient.
    pub fn with_chart(
        config: SellaSaddleConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        chart: Constraints,
    ) -> Result<Self, SaddleError> {
        Self::on(config, x, masses, SellaGeom::Chart(chart))
    }

    /// Build a Cartesian saddle session on `x` (`3N`) with explicit manifold geometry `geom`.
    pub fn on(
        config: SellaSaddleConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        geom: SellaGeom,
    ) -> Result<Self, SaddleError> {
        let n_free = geom.n_free(x.len());
        let delta = config.delta * n_free as f64;
        let atom_delta = atomic_ceiling(config.delta);
        Ok(Self {
            pes: SellaPes::Cartesian(CartesianPes::new(x, masses)?),
            config,
            geom,
            delta,
            rho: 1.0,
            steps_since_diag: 0,
            ritz_v: None,
            hvp_started: false,
            hvp_since: 0,
            atom_delta,
            restarts: 0,
            last_rebuild: None,
            climbed: ClimbedModes::default(),
            gradient: Array1::zeros(0),
            before: None,
            end: SearchEnd::default(),
            last: None,
            evaluations: 0,
        })
    }

    /// P-RFO in the internals chart (Sella `InternalPES`).
    pub fn on_internal(
        config: SellaSaddleConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        chart: Constraints,
    ) -> Result<Self, SaddleError> {
        let pes = InternalPes::new(x, masses, chart)?;
        let n_free = pes.n_int().max(1);
        let geom = SellaGeom::Chart(pes.chart().clone());
        let delta = config.delta * n_free as f64;
        let atom_delta = atomic_ceiling(config.delta);
        Ok(Self {
            pes: SellaPes::Internal(pes),
            config,
            geom,
            delta,
            rho: 1.0,
            steps_since_diag: 0,
            ritz_v: None,
            hvp_started: false,
            hvp_since: 0,
            atom_delta,
            restarts: 0,
            last_rebuild: None,
            climbed: ClimbedModes::default(),
            gradient: Array1::zeros(0),
            before: None,
            end: SearchEnd::default(),
            last: None,
            evaluations: 0,
        })
    }

    /// P-RFO in the internals chart (Sella `InternalPES`) with frozen real
    /// atoms held fixed in every Jacobian, force gate, and Cartesian move.
    pub fn on_internal_frozen(
        config: SellaSaddleConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        chart: Constraints,
        frozen: &[bool],
    ) -> Result<Self, SaddleError> {
        let pes = InternalPes::new(x, masses, chart)?.with_frozen(frozen)?;
        let n_free = pes.n_int().max(1);
        let geom = SellaGeom::Chart(pes.chart().clone());
        let delta = config.delta * n_free as f64;
        let atom_delta = atomic_ceiling(config.delta);
        Ok(Self {
            pes: SellaPes::Internal(pes),
            config,
            geom,
            delta,
            rho: 1.0,
            steps_since_diag: 0,
            ritz_v: None,
            hvp_started: false,
            hvp_since: 0,
            atom_delta,
            restarts: 0,
            last_rebuild: None,
            climbed: ClimbedModes::default(),
            gradient: Array1::zeros(0),
            before: None,
            end: SearchEnd::default(),
            last: None,
            evaluations: 0,
        })
    }

    /// P-RFO in automatic internals: bonds, angles, dihedrals and
    /// dummy atoms found from the geometry (see
    /// [`crate::InternalTopology`]).
    ///
    /// The chart is rebuilt at the accepted geometry when it goes
    /// singular or a bend nears linear; the Hessian is carried across and
    /// the trust history restarts. [`Self::on_internal`] and a
    /// [`crate::VocnFound`] chart keep their charts as given.
    pub fn on_auto_internal(
        config: SellaSaddleConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        elements: &[u8],
        cell: Option<&crate::mic::Cell>,
        topology: &crate::TopologyConfig,
    ) -> Result<Self, SaddleError> {
        Self::on_auto_internal_frozen(config, x, masses, elements, cell, &[], topology)
    }

    /// P-RFO in automatic active-region internals with frozen real atoms held
    /// fixed in topology construction, Jacobians, force gate, and moves.
    pub fn on_auto_internal_frozen(
        config: SellaSaddleConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        elements: &[u8],
        cell: Option<&crate::mic::Cell>,
        frozen: &[bool],
        topology: &crate::TopologyConfig,
    ) -> Result<Self, SaddleError> {
        let pes = InternalPes::auto_frozen(x, masses, elements, cell, frozen, topology)?;
        let n_free = pes.n_int().max(1);
        let geom = SellaGeom::Chart(pes.chart().clone());
        let delta = config.delta * n_free as f64;
        let atom_delta = atomic_ceiling(config.delta);
        Ok(Self {
            pes: SellaPes::Internal(pes),
            config,
            geom,
            delta,
            rho: 1.0,
            steps_since_diag: 0,
            ritz_v: None,
            hvp_started: false,
            hvp_since: 0,
            atom_delta,
            restarts: 0,
            last_rebuild: None,
            climbed: ClimbedModes::default(),
            gradient: Array1::zeros(0),
            before: None,
            end: SearchEnd::default(),
            last: None,
            evaluations: 0,
        })
    }

    /// How many times an automatic internals chart has been rebuilt.
    pub fn topology_restarts(&self) -> usize {
        self.restarts
    }

    /// The most recent rebuild of an automatic internals chart.
    pub fn last_rebuild(&self) -> Option<&crate::RebuildReport> {
        self.last_rebuild.as_ref()
    }

    /// P-RFO in packed `[x_cart; cell_params]`.
    pub fn on_cell(
        config: SellaSaddleConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        cell: crate::mic::Cell,
        mask: [bool; 9],
    ) -> Result<Self, SaddleError> {
        let mut pes = CellCartesianPes::new(x, masses, cell)?;
        pes.set_mask(mask);
        let n_free = pes.packed_len().max(1);
        let delta = config.delta * n_free as f64;
        let atom_delta = atomic_ceiling(config.delta);
        Ok(Self {
            pes: SellaPes::Cell(pes),
            config,
            geom: SellaGeom::Kind(rgmin::ManifoldKind::Euclidean),
            delta,
            rho: 1.0,
            steps_since_diag: 0,
            ritz_v: None,
            hvp_started: false,
            hvp_since: 0,
            atom_delta,
            restarts: 0,
            last_rebuild: None,
            climbed: ClimbedModes::default(),
            gradient: Array1::zeros(0),
            before: None,
            end: SearchEnd::default(),
            last: None,
            evaluations: 0,
        })
    }

    /// P-RFO in packed `[q_int; cell_params]` (Sella `CellInternalPES`).
    pub fn on_cell_internal(
        config: SellaSaddleConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        chart: Constraints,
        cell: crate::mic::Cell,
        mask: [bool; 9],
    ) -> Result<Self, SaddleError> {
        let mut pes = CellInternalPes::new(x, masses, chart, cell)?;
        pes.set_mask(mask);
        let n_free = pes.packed_len().max(1);
        let geom = SellaGeom::Chart(pes.internals().chart().clone());
        let delta = config.delta * n_free as f64;
        let atom_delta = atomic_ceiling(config.delta);
        Ok(Self {
            pes: SellaPes::CellInternal(pes),
            config,
            geom,
            delta,
            rho: 1.0,
            steps_since_diag: 0,
            ritz_v: None,
            hvp_started: false,
            hvp_since: 0,
            atom_delta,
            restarts: 0,
            last_rebuild: None,
            climbed: ClimbedModes::default(),
            gradient: Array1::zeros(0),
            before: None,
            end: SearchEnd::default(),
            last: None,
            evaluations: 0,
        })
    }

    /// P-RFO on packed `[q_int; L]`.
    pub fn on_cell_internal_log(
        config: SellaSaddleConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        chart: Constraints,
        cell: crate::mic::Cell,
        mask: [bool; 9],
    ) -> Result<Self, SaddleError> {
        let mut pes = CellInternalPes::new(x, masses, chart, cell)?;
        pes.set_mask(mask);
        pes.set_chart(crate::CellChart::LogDeform);
        let n_free = pes.packed_len().max(1);
        let geom = SellaGeom::Chart(pes.internals().chart().clone());
        let delta = config.delta * n_free as f64;
        let atom_delta = atomic_ceiling(config.delta);
        Ok(Self {
            pes: SellaPes::CellInternal(pes),
            config,
            geom,
            delta,
            rho: 1.0,
            steps_since_diag: 0,
            ritz_v: None,
            hvp_started: false,
            hvp_since: 0,
            atom_delta,
            restarts: 0,
            last_rebuild: None,
            climbed: ClimbedModes::default(),
            gradient: Array1::zeros(0),
            before: None,
            end: SearchEnd::default(),
            last: None,
            evaluations: 0,
        })
    }

    /// Cartesian coordinates, length 3N, in the host's length unit.
    pub fn position(&self) -> ndarray::ArrayView1<'_, f64> {
        self.pes.position()
    }

    /// Trust radius, in the host's length unit.
    pub fn delta(&self) -> f64 {
        self.delta
    }

    /// Ratio of the actual energy change to the model's prediction.
    pub fn rho(&self) -> f64 {
        self.rho
    }

    /// Active manifold or equality-constraint geometry of the session.
    pub fn geom(&self) -> &SellaGeom {
        &self.geom
    }

    /// Sella Hessian update (Cartesian or internals, matching the PES).
    pub fn set_update(&mut self, update: crate::HessUpdate) {
        self.pes.set_update(update);
    }

    /// Seed the Cartesian or internals Hessian with a selected Cartesian mode
    /// and curvature.
    ///
    /// A preceding dimer or Lanczos search can hand its unstable direction to
    /// P-RFO without rebuilding the saddle mechanics in the host. On a
    /// Cartesian session the mode is projected onto the live tangent space
    /// before entering the quasi-Newton model. On an internals session the
    /// unit Cartesian mode `u_x` is mapped through the real-atom Wilson
    /// Jacobian `dq = J u_x` with internal curvature `curvature / ||dq||^2`,
    /// preserving orthogonal curvature. Variable-cell sessions reject
    /// Cartesian seeds.
    pub fn seed_mode(
        &mut self,
        mode: ndarray::ArrayView1<f64>,
        curvature: f64,
    ) -> Result<(), SaddleError> {
        if mode.len() != self.pes.position().len() {
            return Err(SaddleError::Shape(
                "seed mode must match the session position".into(),
            ));
        }
        self.go_on();
        match &mut self.pes {
            SellaPes::Cartesian(pes) => {
                let x = pes.position().to_owned();
                let projected = self.geom.project(&x, &mode.to_owned());
                pes.seed_mode(projected.view(), curvature)
            }
            SellaPes::Internal(pes) => pes.seed_cartesian_mode(mode, curvature),
            SellaPes::Cell(_) | SellaPes::CellInternal(_) => Err(SaddleError::Shape(
                "Cartesian mode seed requires a Cartesian or internals session".into(),
            )),
        }
    }

    /// Sella `rayleigh_ritz(..., method=)`.
    pub fn set_expand(&mut self, expand: crate::ExpandKind) {
        self.config.expand = expand;
    }

    /// See [`SellaSaddleConfig::symmetrized_ritz`].
    pub fn set_symmetrized_ritz(&mut self, on: bool) {
        self.config.symmetrized_ritz = on;
    }

    /// See [`SellaSaddleConfig::small_system_atom_ceiling`]. Takes
    /// effect from the next step.
    pub fn set_small_system_atom_ceiling(&mut self, on: bool) {
        self.config.small_system_atom_ceiling = on;
    }

    /// Restricted increment. RAS clips per-atom Cartesian steps.
    /// MaxInternalStep clips internals. TrustRegion is `||s||`.
    pub fn set_restricted(&mut self, kind: crate::RestrictedKind) {
        self.config.restricted = kind;
    }

    /// Internals PES when the session was built with [`Self::on_internal`].
    pub fn internal_pes(&self) -> Option<&InternalPes> {
        self.pes.internal()
    }

    /// Variable-cell Cartesian PES when the session was built with [`Self::on_cell`].
    pub fn cell_pes(&self) -> Option<&CellCartesianPes> {
        self.pes.cell()
    }

    /// Variable-cell internals PES when built with [`Self::on_cell_internal`] or [`Self::on_cell_internal_log`].
    pub fn cell_internal_pes(&self) -> Option<&CellInternalPes> {
        self.pes.cell_internal()
    }

    /// Niggli-reduce a cell session. Cartesian and internals sessions
    /// return `Ok(false)`.
    pub fn maybe_niggli_reduce(&mut self, angle_threshold: f64) -> Result<bool, SaddleError> {
        match &mut self.pes {
            SellaPes::Cell(p) => p.maybe_niggli_reduce(angle_threshold),
            SellaPes::CellInternal(p) => p.maybe_niggli_reduce(angle_threshold),
            SellaPes::Cartesian(_) | SellaPes::Internal(_) => Ok(false),
        }
    }

    /// Reset the quasi-Newton Hessian, Ritz subspace, trust radius, and atom ceiling at a surface-epoch boundary.
    pub fn reset(&mut self) {
        self.pes.reset();
        self.restart_trust();
        self.before = None;
        self.go_on();
    }

    /// Forget what is known of the end.
    fn go_on(&mut self) {
        self.end = SearchEnd::Searching;
        self.last = None;
    }

    /// Change or turn off the check at the end: see
    /// [`SellaSaddleConfig::end_check`]. What is known of an end is forgotten, so the
    /// next step without a force looks again.
    pub fn set_end_check(&mut self, check: impl Into<Option<EndCheck>>) -> Result<(), SaddleError> {
        let check = check.into();
        if let Some(check) = &check {
            check.validate()?;
        }
        self.config.end_check = check;
        self.go_on();
        Ok(())
    }

    /// What is known of the point where the search stands.
    ///
    /// The answer stays until [`Self::reset`], [`Self::seed_mode`] or
    /// [`Self::set_end_check`]. Until then a further step neither moves the search nor evaluates the surface,
    /// unless the check is off.
    #[must_use]
    pub fn end(&self) -> SearchEnd {
        self.end
    }

    /// Evaluations of the surface so far, with those for the Hessian, for the
    /// cell gradient and for the check at the end.
    #[must_use]
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    fn cell_state(&self) -> Option<&CellState> {
        match &self.pes {
            SellaPes::Cartesian(_) | SellaPes::Internal(_) => None,
            SellaPes::Cell(pes) => Some(pes.cell_state()),
            SellaPes::CellInternal(pes) => Some(pes.cell_state()),
        }
    }

    /// Start the trust history over: the radius from `delta0` and the
    /// current number of free coordinates, no memory of past steps.
    fn restart_trust(&mut self) {
        let n_free = match &self.pes {
            SellaPes::Internal(p) => p.n_int().max(1),
            SellaPes::Cell(p) => p.packed_len().max(1),
            SellaPes::CellInternal(p) => p.packed_len().max(1),
            SellaPes::Cartesian(_) => self.geom.n_free(self.pes.position().len()),
        };
        self.delta = self.config.delta * n_free as f64;
        self.rho = 1.0;
        self.steps_since_diag = 0;
        self.ritz_v = None;
        self.hvp_started = false;
        self.hvp_since = 0;
        self.atom_delta = atomic_ceiling(self.config.delta);
        self.climbed.forget();
    }

    /// Rebuild an automatic chart that has gone stale, before the
    /// gradient is read in it.
    fn refresh_topology(&mut self) -> Result<(), SaddleError> {
        let report = match &mut self.pes {
            SellaPes::Internal(p) => p.rebuild_if_stale()?,
            SellaPes::Cartesian(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => None,
        };
        if let Some(report) = report {
            if let SellaPes::Internal(p) = &self.pes {
                self.geom = SellaGeom::Chart(p.chart().clone());
            }
            self.restart_trust();
            self.restarts += 1;
            self.last_rebuild = Some(report);
        }
        Ok(())
    }

    /// Advance one restricted P-RFO step (and iterative Hessian refinement when due) on `surface`.
    ///
    /// Where the force is gone it is the check of the end instead, and after
    /// that nothing: see [`Self::end`].
    pub fn step<S: PointSurface>(&mut self, surface: &S) -> Result<SellaSaddleReport, SaddleError> {
        self.advance(surface, usize::MAX)
    }

    /// One step, with at most `limit` evaluations to look at the end.
    fn advance<S: PointSurface>(
        &mut self,
        surface: &S,
        limit: usize,
    ) -> Result<SellaSaddleReport, SaddleError> {
        if let Some(last) = &self.last {
            return Ok(last.clone());
        }
        self.end = SearchEnd::Searching;
        let metered = Metered::new(surface, Vec::new());
        let report = self.metered_step(&metered, limit);
        self.evaluations += metered.calls();
        report
    }

    fn metered_step<S: PointSurface>(
        &mut self,
        surface: &Metered<'_, S>,
        limit: usize,
    ) -> Result<SellaSaddleReport, SaddleError> {
        let mut report = match &self.pes {
            SellaPes::Internal(_) => self.step_internal(surface),
            SellaPes::Cell(_) => self.step_cell(surface),
            SellaPes::CellInternal(_) => self.step_cell_internal(surface),
            SellaPes::Cartesian(_) => self.step_cartesian(surface),
        }?;
        if report.at_saddle {
            let Some(check) = self.config.end_check else {
                self.end = SearchEnd::Unchecked;
                return Ok(report);
            };
            self.end = self.look_around(surface, &check, limit, report.energy)?;
            report.at_saddle = self.end != SearchEnd::NoSaddle;
            self.last = Some(report.clone());
        }
        Ok(report)
    }

    fn look_around<S: PointSurface>(
        &self,
        surface: &Metered<'_, S>,
        check: &EndCheck,
        limit: usize,
        energy: f64,
    ) -> Result<SearchEnd, SaddleError> {
        check.validate()?;
        let ground = SellaGround {
            session: self,
            surface,
        };
        let spent = surface.calls();
        let x = self.pes.position().to_owned();
        let cell = self.cell_state().cloned();
        let here = Place {
            energy,
            gradient: ground.gradient(&x, &self.gradient, cell.as_ref())?,
            x,
            cell,
        };
        let cost = 1 + surface.calls() - spent;
        // The model of the atoms in internals, for the displacements that
        // the check takes.
        let model = match &self.pes {
            SellaPes::Cartesian(pes) => pes.hessian().hessian().to_owned(),
            SellaPes::Cell(pes) => pes.hessian().hessian().to_owned(),
            SellaPes::Internal(pes) => {
                let j = pes.real_jacobian()?;
                j.t().dot(pes.hessian().hessian()).dot(&j)
            }
            SellaPes::CellInternal(pes) => {
                let j = pes.internals().real_jacobian()?;
                let (rows, columns) = j.dim();
                let mut whole = Array2::zeros((pes.packed_len(), here.gradient.len()));
                whole.slice_mut(s![..rows, ..columns]).assign(&j);
                for k in 0..pes.n_cell_dof() {
                    whole[(rows + k, columns + k)] = 1.0;
                }
                whole.t().dot(pes.hessian().hessian()).dot(&whole)
            }
        };
        settle_end(
            check,
            limit,
            (spent, cost),
            &ground,
            Rigid::Seen,
            &here,
            self.before.as_ref(),
            Some(&model),
        )
    }

    /// Sella `PES.diag`: iterative diagonalization of a finite-difference
    /// Hessian, then a multi-secant TS-BFGS update of the model.
    ///
    /// Each product reuses the centre gradient (one new force call).
    /// The first call always runs. Later calls run only after
    /// `nsteps_per_diag` steps and only when one of the first `order`
    /// model eigenvalues is still positive. Hermes, Sargsyan, Najm,
    /// and Zádor, J. Chem. Theory Comput. (2022),
    /// doi:10.1021/acs.jctc.2c00395. An order-1 search then keeps
    /// TS-BFGS for the step secant: plain BFGS drops a pair with
    /// `y·s <= 0` and cannot hold the negative mode.
    fn maybe_hvp_diag<S: PointSurface>(
        &mut self,
        surface: &S,
        x: &Array1<f64>,
        gradient: ndarray::ArrayView1<f64>,
        u: &Array2<f64>,
        g_free: &Array1<f64>,
        h_free: &Array2<f64>,
    ) -> Result<(), SaddleError> {
        if !self.config.eig || self.config.gamma <= 0.0 || u.ncols() == 0 {
            return Ok(());
        }
        if !self.wants_hvp(h_free)? {
            return Ok(());
        }
        let nfree = u.ncols();
        let eta = 1e-4;
        let mut numerical = crate::NumericalHessian::new(
            x.clone(),
            gradient.to_owned(),
            eta,
            false,
            Some(u.clone()),
        )?;
        let mut columns: Vec<Array1<f64>> = Vec::new();
        // Sella's first call seeds with the projected gradient. A later
        // call seeds with the softest eigenvector of the model, which
        // is the negative mode when it is still negative and the least
        // positive direction when a step update has just lost it.
        // Seeding that later call with the gradient alone rebuilds the
        // Krylov from scratch.
        if self.hvp_started {
            if let Ok((_, vecs)) = crate::eigensolve::exact_eigh(h_free.view())
                && vecs.ncols() > 0
            {
                columns.push(vecs.column(0).to_owned());
            }
        } else if let Ok((lams, vecs)) = crate::eigensolve::exact_eigh(h_free.view())
            && lams.first().copied().unwrap_or(0.0) < 0.0
        {
            columns.push(vecs.column(0).to_owned());
        }
        if !self.hvp_started && g_free.len() == nfree && rgmin::vecops::nrm2(g_free.view()) >= 1e-12
        {
            columns.push(g_free.clone());
        }
        let v0 = if columns.is_empty() {
            let mut eye = Array2::zeros((nfree, 1));
            eye[(0, 0)] = 1.0;
            eye
        } else {
            let mut seed = Array2::zeros((nfree, columns.len()));
            for (j, column) in columns.iter().enumerate() {
                seed.column_mut(j).assign(column);
            }
            crate::modified_gram_schmidt(seed.view(), None, 1e-12)
        };
        let v0 = if v0.ncols() == 0 {
            let mut eye = Array2::zeros((nfree, 1));
            eye[(0, 0)] = 1.0;
            eye
        } else {
            v0
        };
        let preconditioner = h_free.clone();
        // A repeat diagonalization only has to put the lost negative
        // mode back. The first call keeps `gamma`; a later call can
        // stop at a wider residual and still hand P-RFO a usable mode.
        let gamma = if self.hvp_started {
            self.config.gamma.max(0.5)
        } else {
            self.config.gamma
        };
        let expand = self.config.expand;
        let (lams, vecs, actions) = crate::eigensolve::rayleigh_ritz_apply(
            nfree,
            |direction| {
                let lifted = crate::linalg::lift_through(u.view(), direction);
                if rgmin::vecops::nrm2(lifted.view()) < 1e-12 {
                    return Ok(Array1::zeros(nfree));
                }
                if let Some(action) = surface.hessian_vector(x.view(), lifted.view())? {
                    if action.len() != x.len() {
                        return Err(SaddleError::Shape(
                            "Hessian action length must match the 3N Cartesian frame".into(),
                        ));
                    }
                    if !action.iter().all(|v| v.is_finite()) {
                        return Err(SaddleError::NonFinite("Hessian action"));
                    }
                    Ok(crate::linalg::project_through(u.view(), action.view()))
                } else {
                    numerical.matvec(surface, direction)
                }
            },
            v0.view(),
            preconditioner.view(),
            gamma,
            expand,
            // A repeat diagonalization keeps the relative residual.
            // The identity-curvature floor is only for the first build,
            // where one unresolved soft root would otherwise spend a
            // product for every free coordinate.
            if self.hvp_started {
                nfree
            } else {
                self.config.order.max(1)
            },
            self.config.symmetrized_ritz,
        )?;
        if vecs.ncols() == 0 {
            self.hvp_started = true;
            self.hvp_since = 0;
            return Ok(());
        }
        let mut free = if self.hvp_started {
            h_free.clone()
        } else {
            let scale = geometric_curvature(&lams);
            let mut eye = Array2::zeros((nfree, nfree));
            for i in 0..nfree {
                eye[(i, i)] = scale;
            }
            eye
        };
        let kind = if self.config.order >= 1 {
            crate::HessUpdate::TsBfgs
        } else {
            match &self.pes {
                SellaPes::Cartesian(pes) => pes.update_kind(),
                _ => crate::HessUpdate::Bfgs,
            }
        };
        crate::update_h_ms(&mut free, vecs.view(), actions.view(), kind, Some(2));
        if lams.first().copied().unwrap_or(0.0) < 0.0 {
            let lowest = crate::eigensolve::exact_eigh(free.view())
                .ok()
                .and_then(|(values, _)| values.first().copied())
                .unwrap_or(1.0);
            if lowest >= 0.0 {
                plant_rayleigh(&mut free, &vecs.column(0).to_owned(), lams[0]);
            }
        }
        let old = match &self.pes {
            SellaPes::Cartesian(pes) => pes.hessian().hessian().to_owned(),
            SellaPes::Internal(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => {
                return Ok(());
            }
        };
        let installed = embed_free_block(old, u, &free);
        if let SellaPes::Cartesian(pes) = &mut self.pes {
            pes.install_hessian(installed)?;
            if self.config.order >= 1 && pes.update_kind() == crate::HessUpdate::Bfgs {
                pes.set_update(crate::HessUpdate::TsBfgs);
            }
        }
        self.hvp_started = true;
        self.hvp_since = 0;
        Ok(())
    }

    /// Iterative diagonalization of an internal Hessian using an analytic
    /// Cartesian Hessian-vector product, with the geometric Christoffel
    /// correction `K_q dx = d/dt (J(x + t dx)^T g_q)|_{t=0}` evaluated from
    /// the chart Jacobian alone (zero extra surface evaluations).
    ///
    /// Returns `Ok(())` without mutating the model when `surface.hessian_vector`
    /// returns `None`, preserving finite-difference internal trajectories.
    fn maybe_hvp_diag_internal<S: PointSurface>(
        &mut self,
        surface: &S,
        x: &Array1<f64>,
        g_int: &Array1<f64>,
        h_int: &Array2<f64>,
    ) -> Result<(), SaddleError> {
        if !self.config.eig || self.config.gamma <= 0.0 {
            return Ok(());
        }
        let (j, sv_tol) = {
            let pes = match &self.pes {
                SellaPes::Internal(p) => p,
                SellaPes::Cartesian(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => {
                    return Ok(());
                }
            };
            (pes.real_jacobian()?, pes.sv_tol())
        };
        let wilson = crate::topology::Wilson::new(&j, sv_tol)?;
        let nred = wilson.rank();
        if nred == 0 {
            return Ok(());
        }
        let u = wilson.range_basis();
        let c = wilson.pinv_cols();
        let g_red = crate::geom::u_t_vec(&u, g_int);
        let h_red = crate::geom::u_t_h_u(&u, h_int);
        if !self.wants_hvp(&h_red)? {
            return Ok(());
        }
        let mut columns: Vec<Array1<f64>> = Vec::new();
        if self.hvp_started {
            if let Ok((_, vecs)) = crate::eigensolve::exact_eigh(h_red.view())
                && vecs.ncols() > 0
            {
                columns.push(vecs.column(0).to_owned());
            }
        } else if let Ok((lams, vecs)) = crate::eigensolve::exact_eigh(h_red.view())
            && lams.first().copied().unwrap_or(0.0) < 0.0
        {
            columns.push(vecs.column(0).to_owned());
        }
        if !self.hvp_started && g_red.len() == nred && rgmin::vecops::nrm2(g_red.view()) >= 1e-12 {
            columns.push(g_red.clone());
        }
        let v0 = if columns.is_empty() {
            let mut eye = Array2::zeros((nred, 1));
            eye[(0, 0)] = 1.0;
            eye
        } else {
            let mut seed = Array2::zeros((nred, columns.len()));
            for (j_col, column) in columns.iter().enumerate() {
                seed.column_mut(j_col).assign(column);
            }
            crate::modified_gram_schmidt(seed.view(), None, 1e-12)
        };
        let v0 = if v0.ncols() == 0 {
            let mut eye = Array2::zeros((nred, 1));
            eye[(0, 0)] = 1.0;
            eye
        } else {
            v0
        };
        let seed0 = v0.column(0).to_owned();
        let dx0 = c.dot(&seed0);
        let Some(hv0) = surface.hessian_vector(x.view(), dx0.view())? else {
            return Ok(());
        };
        if hv0.len() != x.len() {
            return Err(SaddleError::Shape(
                "Hessian action length must match the 3N Cartesian frame".into(),
            ));
        }
        if !hv0.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("Hessian action"));
        }
        let mut cached_probe: Option<(Array1<f64>, Array1<f64>)> = Some((seed0, hv0));
        let g_int_norm = rgmin::vecops::nrm2(g_int.view());
        let gamma = if self.hvp_started {
            self.config.gamma.max(0.5)
        } else {
            self.config.gamma
        };
        let expand = self.config.expand;
        let strict_negative = if self.hvp_started {
            nred
        } else {
            self.config.order.max(1)
        };
        let symmetrized = self.config.symmetrized_ritz;
        let (lams, vecs, actions) = {
            let pes = match &self.pes {
                SellaPes::Internal(p) => p,
                SellaPes::Cartesian(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => {
                    unreachable!()
                }
            };
            let eta_geom = 1e-5;
            crate::eigensolve::rayleigh_ritz_apply(
                nred,
                |direction| {
                    let dx = c.dot(&direction);
                    let dx_norm = rgmin::vecops::nrm2(dx.view());
                    if !dx_norm.is_finite() || dx_norm < 1e-12 {
                        return Ok(Array1::zeros(nred));
                    }
                    let hv = match cached_probe.take() {
                        Some((cached_dir, cached_hv))
                            if rgmin::vecops::nrm2((&direction - &cached_dir).view()) < 1e-14 =>
                        {
                            cached_hv
                        }
                        other => {
                            cached_probe = other;
                            let Some(action) = surface.hessian_vector(x.view(), dx.view())? else {
                                return Err(SaddleError::Solver(
                                    "surface stopped supplying analytic Hessian products".into(),
                                ));
                            };
                            if action.len() != x.len() {
                                return Err(SaddleError::Shape(
                                    "Hessian action length must match the 3N Cartesian frame"
                                        .into(),
                                ));
                            }
                            if !action.iter().all(|v| v.is_finite()) {
                                return Err(SaddleError::NonFinite("Hessian action"));
                            }
                            action
                        }
                    };
                    let mut hx_eff = hv;
                    if g_int_norm >= 1e-14 {
                        let scale = eta_geom / dx_norm;
                        let mut xp = x.clone();
                        let mut xm = x.clone();
                        axpy(scale, dx.view(), &mut xp);
                        axpy(-scale, dx.view(), &mut xm);
                        if let (Ok(jp), Ok(jm)) = (
                            pes.real_jacobian_at(xp.view()),
                            pes.real_jacobian_at(xm.view()),
                        ) {
                            let kq_dx = (jp.t().dot(g_int) - jm.t().dot(g_int))
                                * (dx_norm / (2.0 * eta_geom));
                            if kq_dx.iter().all(|v| v.is_finite()) {
                                axpy(-1.0, kq_dx.view(), &mut hx_eff);
                            }
                        }
                    }
                    Ok(c.t().dot(&hx_eff))
                },
                v0.view(),
                h_red.view(),
                gamma,
                expand,
                strict_negative,
                symmetrized,
            )?
        };
        if vecs.ncols() == 0 {
            self.hvp_started = true;
            self.hvp_since = 0;
            return Ok(());
        }
        let mut free = h_red.clone();
        let kind = if self.config.order >= 1 {
            crate::HessUpdate::TsBfgs
        } else {
            match &self.pes {
                SellaPes::Internal(pes) => pes.update_kind(),
                _ => crate::HessUpdate::Bfgs,
            }
        };
        crate::update_h_ms(&mut free, vecs.view(), actions.view(), kind, Some(2));
        if lams.first().copied().unwrap_or(0.0) < 0.0 {
            let lowest = crate::eigensolve::exact_eigh(free.view())
                .ok()
                .and_then(|(values, _)| values.first().copied())
                .unwrap_or(1.0);
            if lowest >= 0.0 {
                plant_rayleigh(&mut free, &vecs.column(0).to_owned(), lams[0]);
            }
        }
        if let SellaPes::Internal(pes) = &mut self.pes {
            pes.update_free_block(&u, &free)?;
            if self.config.order >= 1 && pes.update_kind() == crate::HessUpdate::Bfgs {
                pes.set_update(crate::HessUpdate::TsBfgs);
            }
        }
        self.hvp_started = true;
        self.hvp_since = 0;
        self.ritz_v = None;
        Ok(())
    }

    /// Whether this Cartesian step should pay for Hessian products.
    fn wants_hvp(&mut self, h_free: &Array2<f64>) -> Result<bool, SaddleError> {
        if !self.hvp_started {
            return Ok(true);
        }
        let every = self.config.nsteps_per_diag.max(1) as i32;
        if self.hvp_since < every {
            self.hvp_since += 1;
            return Ok(false);
        }
        let order = self.config.order.max(1);
        let negative_missing = match crate::eigensolve::exact_eigh(h_free.view()) {
            Ok((values, _)) => values.iter().take(order).any(|value| *value > 0.0),
            Err(_) => true,
        };
        if negative_missing {
            return Ok(true);
        }
        self.hvp_since += 1;
        Ok(false)
    }

    fn diag_free(
        &mut self,
        h_free: &ndarray::Array2<f64>,
    ) -> Result<(ndarray::Array1<f64>, ndarray::Array2<f64>), SaddleError> {
        if self.config.eig && self.steps_since_diag >= self.config.nsteps_per_diag.max(1) {
            self.steps_since_diag = 0;
            let n = h_free.nrows();
            let v0 = self
                .ritz_v
                .clone()
                .filter(|v| v.nrows() == n)
                .unwrap_or_else(|| ndarray::Array2::eye(n));
            let (lams, vecs, _) = crate::rayleigh_ritz_iter(
                h_free.view(),
                v0.view(),
                self.config.gamma,
                self.config.expand,
            )?;
            self.ritz_v = Some(vecs.clone());
            Ok((lams, vecs))
        } else {
            self.steps_since_diag += 1;
            crate::eigh_on(self.config.eigen_device, h_free.view())
        }
    }

    /// Copy the Hessian product bookkeeping before a trial can change it.
    fn trial_model(&self) -> TrialModel {
        let (hessian, update) = match &self.pes {
            SellaPes::Cartesian(pes) => (
                Some(pes.hessian().hessian().to_owned()),
                Some(pes.update_kind()),
            ),
            SellaPes::Internal(pes) => (
                Some(pes.hessian().hessian().to_owned()),
                Some(pes.update_kind()),
            ),
            SellaPes::Cell(_) | SellaPes::CellInternal(_) => (None, None),
        };
        TrialModel {
            hessian,
            update,
            hvp_started: self.hvp_started,
            hvp_since: self.hvp_since,
            steps_since_diag: self.steps_since_diag,
            ritz_v: self.ritz_v.clone(),
            climbed: self.climbed.clone(),
        }
    }

    /// Put back [`Self::trial_model`] when the trial returns before the kick.
    fn restore_trial(&mut self, saved: &TrialModel) -> Result<(), SaddleError> {
        if let (Some(hessian), Some(update)) = (&saved.hessian, saved.update) {
            match &mut self.pes {
                SellaPes::Cartesian(pes) => {
                    pes.install_hessian(hessian.clone())?;
                    pes.set_update(update);
                }
                SellaPes::Internal(pes) => {
                    pes.install_hessian(hessian.clone())?;
                    pes.set_update(update);
                }
                SellaPes::Cell(_) | SellaPes::CellInternal(_) => {}
            }
        }
        self.hvp_started = saved.hvp_started;
        self.hvp_since = saved.hvp_since;
        self.steps_since_diag = saved.steps_since_diag;
        self.ritz_v = saved.ritz_v.clone();
        self.climbed = saved.climbed.clone();
        Ok(())
    }

    fn step_cartesian<S: PointSurface>(
        &mut self,
        surface: &S,
    ) -> Result<SellaSaddleReport, SaddleError> {
        let x;
        let energy;
        let gradient;
        let g_r;
        let u;
        let g_free;
        let h_free;
        {
            let pes = match &self.pes {
                SellaPes::Cartesian(p) => p,
                SellaPes::Internal(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => {
                    unreachable!()
                }
            };
            x = pes.position().to_owned();
            let (e, g) = surface.eval(x.view())?;
            energy = e;
            if !g.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::NonFinite("sella gradient"));
            }
            g_r = self.geom.egrad2rgrad(&x, &g);
            gradient = g;
            let max_force = self.config.force_gate.value(g_r.view());
            if max_force <= self.config.force_tol {
                self.gradient = gradient;
                return Ok(SellaSaddleReport {
                    energy,
                    max_force,
                    at_saddle: true,
                    rho: self.rho,
                    delta: self.delta,
                });
            }
            u = self.geom.ufree(&x);
            g_free = crate::geom::u_t_vec(&u, &g_r);
            h_free = crate::geom::u_t_h_u(&u, pes.hessian().hessian());
        }
        // The product installs a Hessian and marks `hvp_started` before the
        // prediction is known. A rejected trial puts that model back.
        let saved = self.trial_model();
        if let Err(err) = self.maybe_hvp_diag(surface, &x, gradient.view(), &u, &g_free, &h_free) {
            self.restore_trial(&saved)?;
            return Err(err);
        }
        let h_free = {
            let pes = match &self.pes {
                SellaPes::Cartesian(p) => p,
                SellaPes::Internal(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => {
                    unreachable!()
                }
            };
            crate::geom::u_t_h_u(&u, pes.hessian().hessian())
        };
        let vg = Vector::from_host(g_r.clone());
        let (mut evals, mut evecs) = match crate::eigensolve::exact_eigh(h_free.view()) {
            Ok(pair) => pair,
            Err(err) => {
                self.restore_trial(&saved)?;
                return Err(err);
            }
        };
        let ceiling = self.atom_ceiling();
        let cap_active = ceiling != AtomCeiling::Off;
        let atom_delta = match ceiling {
            AtomCeiling::Alone => self.atom_delta.min(self.delta),
            AtomCeiling::Off | AtomCeiling::OverEuclidean => self.atom_delta,
        };
        let order = self.config.order.max(1);
        self.climbed.lead(&mut evals, &mut evecs, Some(&u), order);
        let basis = CartesianPrfo {
            evals: &evals,
            evecs: &evecs,
            g_free: &g_free,
            order,
            u: &u,
            x: &x,
            geom: &self.geom,
        };
        let s = if ceiling == AtomCeiling::Alone {
            let searched = atomic_prfo_step(&basis, atom_delta);
            if within_ceiling(&searched, atom_delta) {
                searched
            } else {
                rgmin::ras_clip(&searched, atom_delta)
            }
        } else {
            let s_free = if self.config.restricted.wants_unrestricted_ambient() {
                crate::prfo::PartitionedRationalFunctionOptimization::new(order).get_s(
                    &evals,
                    &evecs,
                    &g_free,
                    crate::prfo::PartitionedRationalFunctionOptimization::ALPHA0,
                )
            } else {
                prfo_trust_region(&evals, &evecs, &g_free, order, self.delta)
            };
            let mut s = crate::geom::u_vec(&u, &s_free);
            s = self.geom.project(&x, &s);
            s = match self.config.restricted.clip_cartesian(&s, self.delta) {
                Ok(clipped) => clipped,
                Err(err) => {
                    self.restore_trial(&saved)?;
                    return Err(err);
                }
            };
            if cap_active && crate::restricted::ras_cons(&s) > atom_delta {
                // A uniform scale of the full P-RFO step keeps a bad ratio of
                // uphill to downhill components. Sella's restricted atomic step
                // solves for the alpha whose largest atom move is the ceiling.
                let searched = atomic_prfo_step(&basis, atom_delta);
                if within_ceiling(&searched, atom_delta) {
                    s = searched;
                } else {
                    s = rgmin::ras_clip(&s, atom_delta);
                }
            }
            s
        };
        let vs = Vector::from_host(s.clone());
        let x1 = self.geom.retract(&x, &s);
        let s1 = self.geom.transport(&x, &x1, &s);
        if !s1.iter().all(|v| v.is_finite()) {
            self.restore_trial(&saved)?;
            return Err(SaddleError::NonFinite("sella transport"));
        }
        let mut d = x1;
        axpy(-1.0, x.view(), &mut d);
        let e0 = energy;
        let hs = {
            let pes = match &self.pes {
                SellaPes::Cartesian(p) => p,
                SellaPes::Internal(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => {
                    unreachable!()
                }
            };
            pes.hessian().hessian().dot(&s)
        };
        let pred = vdot(&vg, &vs) + 0.5 * dot(s.view(), hs.view());
        // The transport check above returns before any kick. Reject a
        // non-finite model prediction the same way: `kick_from` would
        // already have moved the point and written the secant pair.
        // Both returns put the Hessian product state back, so the next
        // step matches a session that has not tried this one.
        if !pred.is_finite() {
            self.restore_trial(&saved)?;
            return Err(SaddleError::NonFinite("sella prediction"));
        }
        let pes = match &mut self.pes {
            SellaPes::Cartesian(p) => p,
            SellaPes::Internal(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => unreachable!(),
        };
        let (energy, g1) = pes.kick_from(surface, d.view(), gradient.view())?;
        let x_new = pes.position().to_owned();
        let g1_r = self.geom.egrad2rgrad(&x_new, &g1);
        self.before = Some(Place {
            energy: e0,
            x,
            cell: None,
            gradient: g_r,
        });
        self.gradient = g1;
        let max_force = self.config.force_gate.value(g1_r.view());
        if cap_active {
            // The trial step already used the Alone ceiling. A prediction
            // below 1e-14 makes `accepted_trust` return the radius it was
            // given, so pass the stored atom radius and leave it alone.
            // The ceiling is stored only when that gate passes.
            let trust_radius = if ceiling == AtomCeiling::Alone && pred.abs() < 1e-14 {
                self.atom_delta
            } else {
                atom_delta
            };
            (self.rho, self.atom_delta) = accepted_trust(
                trust_radius,
                pred,
                energy - e0,
                crate::restricted::ras_cons(&s),
                &self.config.schedule(),
            );
            if pred.abs() >= 1e-14 && ceiling == AtomCeiling::Alone {
                self.atom_delta = self.atom_delta.min(self.delta);
            }
        } else {
            (self.rho, self.delta) = accepted_trust(
                self.delta,
                pred,
                energy - e0,
                self.config.restricted.step_magnitude(&s),
                &self.config.schedule(),
            );
        }
        Ok(SellaSaddleReport {
            energy,
            max_force,
            at_saddle: max_force <= self.config.force_tol,
            rho: self.rho,
            delta: if cap_active {
                self.atom_delta
            } else {
                self.delta
            },
        })
    }

    /// The per-atom bound of a Cartesian trust-region step with
    /// iterative diagonalization.
    ///
    /// Sella's Cartesian default is a restricted atomic step at
    /// `delta0`, not `delta0 * n_free`. The scaled radius lets one
    /// atom absorb the whole step and leave the basin. Past one
    /// distance unit the ceiling sits under that radius. At or below
    /// it, [`SellaSaddleConfig::small_system_atom_ceiling`] replaces
    /// the radius with the ceiling; without it the radius is alone,
    /// including a host `delta` small enough that `delta * n_free`
    /// never passes one. `eig: false` keeps the radius alone (those
    /// trajectories are recorded against it). The Euclidean radius
    /// does not move while a ceiling is on, so the choice stays the
    /// same for the whole search.
    fn atom_ceiling(&self) -> AtomCeiling {
        let applies = self.config.eig
            && self.config.restricted == crate::RestrictedKind::TrustRegion
            && matches!(self.pes, SellaPes::Cartesian(_));
        if !applies {
            AtomCeiling::Off
        } else if self.delta > 1.0 {
            AtomCeiling::OverEuclidean
        } else if self.config.small_system_atom_ceiling {
            AtomCeiling::Alone
        } else {
            AtomCeiling::Off
        }
    }

    fn step_internal<S: PointSurface>(
        &mut self,
        surface: &S,
    ) -> Result<SellaSaddleReport, SaddleError> {
        self.refresh_topology()?;
        let x;
        let energy;
        let g;
        let g_int;
        let h;
        {
            let pes = match &self.pes {
                SellaPes::Internal(p) => p,
                SellaPes::Cartesian(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => {
                    unreachable!()
                }
            };
            x = pes.position().to_owned();
            let (e, gg) = surface.eval(x.view())?;
            energy = e;
            g = gg;
            if !g.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::NonFinite("sella gradient"));
            }
            let max_force = self
                .config
                .force_gate
                .value(pes.mask_gradient(g.view()).view());
            if max_force <= self.config.force_tol {
                self.gradient = g;
                return Ok(SellaSaddleReport {
                    energy,
                    max_force,
                    at_saddle: true,
                    rho: self.rho,
                    delta: self.delta,
                });
            }
            g_int = pes.internals_grad(g.view())?;
            h = pes.hessian().hessian().to_owned();
        }
        self.config.restricted.refuse_internal()?;
        let saved = self.trial_model();
        if let Err(err) = self.maybe_hvp_diag_internal(surface, &x, &g_int, &h) {
            self.restore_trial(&saved)?;
            return Err(err);
        }
        let (h, j_act, sv_tol) = {
            let pes = match &self.pes {
                SellaPes::Internal(p) => p,
                SellaPes::Cartesian(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => {
                    unreachable!()
                }
            };
            let j_act = match pes.active_jacobian() {
                Ok(j_act) => j_act,
                Err(err) => {
                    self.restore_trial(&saved)?;
                    return Err(err);
                }
            };
            (pes.hessian().hessian().to_owned(), j_act, pes.sv_tol())
        };
        let wilson = match crate::topology::Wilson::new(&j_act, sv_tol) {
            Ok(w) => w,
            Err(err) => {
                self.restore_trial(&saved)?;
                return Err(err);
            }
        };
        let nred = wilson.rank();
        let vg = Vector::from_host(g_int.clone());
        let weights = if self.config.restricted == crate::RestrictedKind::MaxInternalStep {
            let pes = match &self.pes {
                SellaPes::Internal(p) => p,
                SellaPes::Cartesian(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => {
                    unreachable!()
                }
            };
            Some(crate::restricted::weights_for_equalities(pes.chart()))
        } else {
            None
        };
        let mut s = if nred == 0 {
            Array1::zeros(g_int.len())
        } else if nred < h.nrows() {
            let u = wilson.range_basis();
            let g_red = crate::geom::u_t_vec(&u, &g_int);
            let h_red = crate::geom::u_t_h_u(&u, &h);
            let (mut evals, mut evecs) = match self.diag_free(&h_red) {
                Ok(pair) => pair,
                Err(err) => {
                    self.restore_trial(&saved)?;
                    return Err(err);
                }
            };
            let order = self.config.order.max(1);
            self.climbed.lead(&mut evals, &mut evecs, Some(&u), order);
            let s_red = prfo_trust_region(&evals, &evecs, &g_red, order, self.delta);
            u.dot(&s_red)
        } else {
            let (mut evals, mut evecs) = match self.diag_free(&h) {
                Ok(pair) => pair,
                Err(err) => {
                    self.restore_trial(&saved)?;
                    return Err(err);
                }
            };
            let order = self.config.order.max(1);
            self.climbed.lead(&mut evals, &mut evecs, None, order);
            prfo_trust_region(&evals, &evecs, &g_int, order, self.delta)
        };
        if let Some(w) = weights.as_ref() {
            s = crate::mis_clip(&s, w, self.delta);
        }
        let sn = vnrm2(&Vector::from_host(s.clone()));
        if sn > self.delta && sn > 0.0 {
            s.mapv_inplace(|v| v * (self.delta / sn));
        }
        let vs = Vector::from_host(s.clone());
        let e0 = energy;
        let hs = h.dot(&s);
        let pred = vdot(&vg, &vs) + 0.5 * dot(s.view(), hs.view());
        // Reject a non-finite model prediction before the kick. The kick
        // would already have moved the point and written the secant pair.
        // `diag_free` has already moved the iteration counter and may have
        // stored `ritz_v`; put both back with the rest of the trial.
        if !pred.is_finite() {
            self.restore_trial(&saved)?;
            return Err(SaddleError::NonFinite("sella prediction"));
        }
        let pes = match &mut self.pes {
            SellaPes::Internal(p) => p,
            SellaPes::Cartesian(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => {
                unreachable!()
            }
        };
        let (energy, g1) = pes.kick(surface, s.view())?;
        let max_force = self
            .config
            .force_gate
            .value(pes.mask_gradient(g1.view()).view());
        self.before = Some(Place {
            energy: e0,
            x,
            cell: None,
            gradient: pes.mask_gradient(g.view()),
        });
        self.gradient = g1;
        (self.rho, self.delta) = accepted_trust(
            self.delta,
            pred,
            energy - e0,
            self.config.restricted.step_magnitude(&s),
            &self.config.schedule(),
        );
        Ok(SellaSaddleReport {
            energy,
            max_force,
            at_saddle: max_force <= self.config.force_tol,
            rho: self.rho,
            delta: self.delta,
        })
    }

    fn step_cell<S: PointSurface>(
        &mut self,
        surface: &S,
    ) -> Result<SellaSaddleReport, SaddleError> {
        let x;
        let energy;
        let g;
        let g_p;
        let h;
        {
            let pes = match &self.pes {
                SellaPes::Cell(p) => p,
                SellaPes::Cartesian(_) | SellaPes::Internal(_) | SellaPes::CellInternal(_) => {
                    unreachable!()
                }
            };
            x = pes.position().to_owned();
            let c9 = pes.cell9();
            let (e, gg) = surface.eval_in_cell(x.view(), &c9)?;
            energy = e;
            g = gg;
            if !g.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::NonFinite("sella gradient"));
            }
            let max_force = self.config.force_gate.value(g.view());
            if max_force <= self.config.force_tol {
                self.gradient = g;
                return Ok(SellaSaddleReport {
                    energy,
                    max_force,
                    at_saddle: true,
                    rho: self.rho,
                    delta: self.delta,
                });
            }
            g_p = pes.packed_grad(surface, g.view())?;
            h = pes.hessian().hessian().to_owned();
        }
        let saved = self.trial_model();
        let vg = Vector::from_host(g_p.clone());
        let (mut evals, mut evecs) = match self.diag_free(&h) {
            Ok(pair) => pair,
            Err(err) => {
                self.restore_trial(&saved)?;
                return Err(err);
            }
        };
        let order = self.config.order.max(1);
        self.climbed.lead(&mut evals, &mut evecs, None, order);
        let mut s = if self.config.restricted.wants_unrestricted_ambient() {
            crate::prfo::PartitionedRationalFunctionOptimization::new(order).get_s(
                &evals,
                &evecs,
                &g_p,
                crate::prfo::PartitionedRationalFunctionOptimization::ALPHA0,
            )
        } else {
            prfo_trust_region(&evals, &evecs, &g_p, order, self.delta)
        };
        s = match self.config.restricted.clip_cartesian(&s, self.delta) {
            Ok(clipped) => clipped,
            Err(err) => {
                self.restore_trial(&saved)?;
                return Err(err);
            }
        };
        let vs = Vector::from_host(s.clone());
        let e0 = energy;
        let hs = h.dot(&s);
        let pred = vdot(&vg, &vs) + 0.5 * dot(s.view(), hs.view());
        // A non-finite prediction must not kick. `diag_free` has already
        // advanced its counter; put that state back.
        if !pred.is_finite() {
            self.restore_trial(&saved)?;
            return Err(SaddleError::NonFinite("sella prediction"));
        }
        let pes = match &mut self.pes {
            SellaPes::Cell(p) => p,
            SellaPes::Cartesian(_) | SellaPes::Internal(_) | SellaPes::CellInternal(_) => {
                unreachable!()
            }
        };
        let cell = pes.cell_state().clone();
        let (energy, g1p) = pes.kick_packed(surface, s.view())?;
        let n = x.len();
        let mut g1_cart = Array1::zeros(n);
        for i in 0..n {
            g1_cart[i] = g1p[i];
        }
        let max_force = self.config.force_gate.value(g1_cart.view());
        self.before = Some(Place {
            energy: e0,
            x,
            cell: Some(cell),
            gradient: g_p,
        });
        self.gradient = g1_cart;
        (self.rho, self.delta) = accepted_trust(
            self.delta,
            pred,
            energy - e0,
            self.config.restricted.step_magnitude(&s),
            &self.config.schedule(),
        );
        Ok(SellaSaddleReport {
            energy,
            max_force,
            at_saddle: max_force <= self.config.force_tol,
            rho: self.rho,
            delta: self.delta,
        })
    }

    fn step_cell_internal<S: PointSurface>(
        &mut self,
        surface: &S,
    ) -> Result<SellaSaddleReport, SaddleError> {
        let x;
        let energy;
        let g;
        let g_p;
        let h;
        let nint;
        {
            let pes = match &self.pes {
                SellaPes::CellInternal(p) => p,
                _ => unreachable!(),
            };
            x = pes.position().to_owned();
            let c9 = pes.cell9();
            let (e, gg) = surface.eval_in_cell(x.view(), &c9)?;
            energy = e;
            g = gg;
            if !g.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::NonFinite("sella gradient"));
            }
            let max_force = self.config.force_gate.value(g.view());
            if max_force <= self.config.force_tol {
                self.gradient = g;
                return Ok(SellaSaddleReport {
                    energy,
                    max_force,
                    at_saddle: true,
                    rho: self.rho,
                    delta: self.delta,
                });
            }
            g_p = pes.packed_grad(surface, g.view())?;
            h = pes.hessian().hessian().to_owned();
            nint = pes.internals().n_int();
        }
        self.config.restricted.refuse_internal()?;
        let saved = self.trial_model();
        let vg = Vector::from_host(g_p.clone());
        let (mut evals, mut evecs) = match self.diag_free(&h) {
            Ok(pair) => pair,
            Err(err) => {
                self.restore_trial(&saved)?;
                return Err(err);
            }
        };
        let weights = if self.config.restricted == crate::RestrictedKind::MaxInternalStep {
            let pes = match &self.pes {
                SellaPes::CellInternal(p) => p,
                _ => unreachable!(),
            };
            Some(crate::restricted::weights_for_equalities(
                pes.internals().chart(),
            ))
        } else {
            None
        };
        let order = self.config.order.max(1);
        self.climbed.lead(&mut evals, &mut evecs, None, order);
        let mut s = prfo_trust_region(&evals, &evecs, &g_p, order, self.delta);
        if let Some(w) = weights.as_ref() {
            let dq = s.slice(s![..nint]).to_owned();
            let clipped = crate::mis_clip(&dq, w, self.delta);
            for i in 0..nint {
                s[i] = clipped[i];
            }
        }
        let sn = vnrm2(&Vector::from_host(s.clone()));
        if sn > self.delta && sn > 0.0 {
            s.mapv_inplace(|v| v * (self.delta / sn));
        }
        let vs = Vector::from_host(s.clone());
        let e0 = energy;
        let hs = h.dot(&s);
        let pred = vdot(&vg, &vs) + 0.5 * dot(s.view(), hs.view());
        // A non-finite prediction must not kick. `diag_free` has already
        // advanced its counter; put that state back.
        if !pred.is_finite() {
            self.restore_trial(&saved)?;
            return Err(SaddleError::NonFinite("sella prediction"));
        }
        let pes = match &mut self.pes {
            SellaPes::CellInternal(p) => p,
            _ => unreachable!(),
        };
        let cell = pes.cell_state().clone();
        let (energy, _) = pes.kick_packed(surface, s.view())?;
        let (_, g1) = surface.eval_in_cell(pes.position(), &pes.cell9())?;
        let max_force = self.config.force_gate.value(g1.view());
        self.before = Some(Place {
            energy: e0,
            x,
            cell: Some(cell),
            gradient: ndarray::concatenate![ndarray::Axis(0), g, g_p.slice(s![nint..])],
        });
        self.gradient = g1;
        (self.rho, self.delta) = accepted_trust(
            self.delta,
            pred,
            energy - e0,
            self.config.restricted.step_magnitude(&s),
            &self.config.schedule(),
        );
        Ok(SellaSaddleReport {
            energy,
            max_force,
            at_saddle: max_force <= self.config.force_tol,
            rho: self.rho,
            delta: self.delta,
        })
    }

    /// Step up to `max_steps` iterations, stopping early once the search has ended.
    ///
    /// An evaluation of the check at the end counts as an iteration here.
    /// Where they run out, the end is [`SearchEnd::Unfinished`].
    pub fn run<S: PointSurface>(
        &mut self,
        surface: &S,
        max_steps: usize,
    ) -> Result<SellaSaddleReport, SaddleError> {
        let mut n = 1;
        loop {
            let report = self.advance(surface, max_steps.saturating_sub(n))?;
            if self.end.has_ended() || n >= max_steps {
                return Ok(report);
            }
            n += 1;
        }
    }
}

/// Free-space P-RFO data for one atomic alpha search.
struct CartesianPrfo<'a> {
    evals: &'a Array1<f64>,
    evecs: &'a Array2<f64>,
    g_free: &'a Array1<f64>,
    order: usize,
    u: &'a Array2<f64>,
    x: &'a Array1<f64>,
    geom: &'a SellaGeom,
}

/// Order-1 P-RFO step whose largest atomic move meets `delta`.
///
/// The alpha loop is Sella `BaseRestrictedStep.get_s`: Newton on the
/// active-atom constraint, with a bisection whenever the Newton alpha
/// leaves the bracket. An interior alpha of 1 is returned unchanged.
fn atomic_prfo_step(basis: &CartesianPrfo<'_>, delta: f64) -> Array1<f64> {
    let newton_safe = basis.order <= 1;
    let tol = if newton_safe { 1e-10 } else { 1e-15 };
    let mut alpha = 1.0;
    let (mut step, mut value, mut slope) = cartesian_prfo_atom(basis, alpha);
    if value < delta {
        return step;
    }
    let mut err = value - delta;
    let mut lower = 0.0_f64;
    let mut upper = 1.0_f64;
    for niter in 0..64 {
        if err.abs() <= tol {
            break;
        }
        let bracket_open = matches!(lower.partial_cmp(&upper), Some(std::cmp::Ordering::Less));
        if !bracket_open || upper - lower <= 4.0 * f64::EPSILON {
            break;
        }
        if err > 0.0 {
            upper = alpha;
        } else {
            lower = alpha;
        }
        let newton = alpha - err / slope;
        let force_bisection = (!newton_safe && niter > 4) || (newton_safe && niter % 12 == 11);
        if !newton.is_finite() || newton <= lower || newton >= upper || force_bisection {
            let midpoint = 0.5 * (lower + upper);
            alpha = if midpoint.is_finite() {
                midpoint
            } else {
                alpha + alpha.abs().max(1.0) * 0.5 * midpoint.signum()
            };
        } else {
            alpha = newton;
        }
        let next = cartesian_prfo_atom(basis, alpha);
        step = next.0;
        value = next.1;
        slope = next.2;
        err = value - delta;
    }
    step
}

/// Whether an alpha search met its ceiling, up to its tolerance.
fn within_ceiling(step: &Array1<f64>, delta: f64) -> bool {
    crate::restricted::ras_cons(step) <= delta * (1.0 + 1e-6)
}

fn cartesian_prfo_atom(basis: &CartesianPrfo<'_>, alpha: f64) -> (Array1<f64>, f64, f64) {
    let (s_free, ds_free) = crate::prfo::prfo_step_and_derivative(
        basis.evals,
        basis.evecs,
        basis.g_free,
        basis.order,
        alpha,
    );
    let step = basis
        .geom
        .project(basis.x, &crate::geom::u_vec(basis.u, &s_free));
    let deriv = basis
        .geom
        .project(basis.x, &crate::geom::u_vec(basis.u, &ds_free));
    let (value, slope) = atomic_constraint(&step, &deriv);
    (step, value, slope)
}

/// Largest atomic displacement and its derivative along the active atom.
fn atomic_constraint(step: &Array1<f64>, deriv: &Array1<f64>) -> (f64, f64) {
    let atoms = step.len() / 3;
    if atoms == 0 || deriv.len() != step.len() {
        return (crate::restricted::ras_cons(step), 0.0);
    }
    let mut index = 0usize;
    let mut value = 0.0;
    for atom in 0..atoms {
        let mut length_sq = 0.0;
        for axis in 0..3 {
            let component = step[3 * atom + axis];
            length_sq += component * component;
        }
        let length = length_sq.sqrt();
        if length > value {
            value = length;
            index = atom;
        }
    }
    let mut slope = 0.0;
    if value > 0.0 {
        for axis in 0..3 {
            slope += deriv[3 * index + axis] * step[3 * index + axis];
        }
        slope /= value.max(1e-12);
    }
    (value, slope)
}

/// Per-atom ceiling. A host `delta` below Sella's default is a
/// Euclidean scale factor (`delta * n_free`), not a tighter atomic limit.
fn atomic_ceiling(delta: f64) -> f64 {
    delta.max(SellaSaddleConfig::default().delta)
}

/// Geometric mean of absolute Ritz values. Sella's first Hessian is
/// this scale times the identity before the multi-secant correction.
fn geometric_curvature(lams: &Array1<f64>) -> f64 {
    let mut acc = rgsafemath_core::Sum2::new();
    let mut count = 0.0;
    for lam in lams.iter() {
        acc.add(rgsafemath_core::ln_certified(lam.abs().max(1e-12)));
        count += 1.0;
    }
    if count == 0.0 {
        1.0
    } else {
        rgsafemath_core::exp_certified(acc.value() / count)
    }
}

/// Set the Rayleigh quotient of `u` to `lam`.
fn plant_rayleigh(h: &mut Array2<f64>, u: &Array1<f64>, lam: f64) {
    let n = h.nrows().min(u.len());
    let mut norm_sq = 0.0;
    for i in 0..n {
        norm_sq += u[i] * u[i];
    }
    if norm_sq <= 1e-24 {
        return;
    }
    let mut rayleigh = 0.0;
    for i in 0..n {
        let mut acc = 0.0;
        for j in 0..n {
            acc += h[(i, j)] * u[j];
        }
        rayleigh += u[i] * acc;
    }
    let scale = (lam - rayleigh / norm_sq) / norm_sq;
    for i in 0..n {
        for j in 0..n {
            h[(i, j)] += scale * u[i] * u[j];
        }
    }
}

/// Replace the free block of `h` with `h_free`, leaving the complement.
fn embed_free_block(mut h: Array2<f64>, u: &Array2<f64>, h_free: &Array2<f64>) -> Array2<f64> {
    let old_free = crate::geom::u_t_h_u(u, &h);
    let delta = h_free - &old_free;
    let lifted = u.dot(&delta).dot(&u.t());
    h = &h + &lifted;
    let n = h.nrows();
    for i in 0..n {
        for j in (i + 1)..n {
            let value = 0.5 * (h[(i, j)] + h[(j, i)]);
            h[(i, j)] = value;
            h[(j, i)] = value;
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::constraints::Constraints;
    use crate::minmode::PointSurface;
    use ndarray::{Array1, ArrayView1};

    struct Well;
    impl PointSurface for Well {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let t = x[0];
            let mut g = Array1::zeros(x.len());
            g[0] = 4.0 * t * (t * t - 1.0);
            Ok(((t * t - 1.0).powi(2), g))
        }
    }

    struct CountingWell {
        evaluations: AtomicUsize,
    }

    impl PointSurface for CountingWell {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.evaluations.fetch_add(1, Ordering::Relaxed);
            Well.eval(x)
        }
    }

    struct RotatedSaddle;

    impl PointSurface for RotatedSaddle {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let inv_sqrt_two = 2.0_f64.sqrt().recip();
            let mode_coordinate = (x[0] + x[1]) * inv_sqrt_two;
            let transverse_coordinate = (x[0] - x[1]) * inv_sqrt_two;
            let mut gradient = x.to_owned();
            gradient[0] = (-mode_coordinate + transverse_coordinate) * inv_sqrt_two;
            gradient[1] = (-mode_coordinate - transverse_coordinate) * inv_sqrt_two;
            let energy = -0.5 * mode_coordinate * mode_coordinate
                + 0.5 * transverse_coordinate * transverse_coordinate
                + 0.5 * x.slice(s![2..]).dot(&x.slice(s![2..]));
            Ok((energy, gradient))
        }
    }

    fn com(x: ArrayView1<f64>) -> [f64; 3] {
        let nat = x.len() / 3;
        let mut c = [0.0; 3];
        for i in 0..nat {
            c[0] += x[3 * i];
            c[1] += x[3 * i + 1];
            c[2] += x[3 * i + 2];
        }
        let n = nat as f64;
        [c[0] / n, c[1] / n, c[2] / n]
    }

    #[test]
    fn eig_rayleigh_ritz_step_is_finite() {
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let mut sess = SellaSaddleSession::new(
            SellaSaddleConfig::default()
                .with_eig(true)
                .with_nsteps_per_diag(1)
                .with_gamma(0.1),
            x,
            Array1::from(vec![1.0, 1.0]),
        )
        .unwrap();
        let report = sess.step(&Well).unwrap();
        assert!(report.energy.is_finite());
        assert!(sess.position().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn prfo_step_is_finite() {
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let mut sess = SellaSaddleSession::new(
            SellaSaddleConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0]),
        )
        .unwrap();
        let report = sess.step(&Well).unwrap();
        assert!(report.energy.is_finite());
        assert!(sess.position().iter().all(|v| v.is_finite()));
        assert!(report.delta > 0.0);
    }

    #[test]
    fn prfo_step_evaluates_each_endpoint_once() {
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let surface = CountingWell {
            evaluations: AtomicUsize::new(0),
        };
        let mut session = SellaSaddleSession::new(
            SellaSaddleConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0]),
        )
        .unwrap();

        session.step(&surface).unwrap();

        // Centre gradient, one finite-difference product for the
        // negative mode, and the accepted point. A later step, with
        // that mode already negative, does not diagonalize again.
        let first = surface.evaluations.load(Ordering::Relaxed);
        assert!(first >= 3, "first step calls {first}");
        surface.evaluations.store(0, Ordering::Relaxed);
        session.step(&surface).unwrap();
        assert_eq!(surface.evaluations.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn seeded_mode_hands_the_selected_unstable_direction_to_prfo() {
        let inv_sqrt_two = 2.0_f64.sqrt().recip();
        let mode = Array1::from(vec![inv_sqrt_two, inv_sqrt_two, 0.0, 0.0, 0.0, 0.0]);
        let x = &mode * 0.2;
        let mut sess = SellaSaddleSession::new(
            SellaSaddleConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0]),
        )
        .unwrap();

        sess.seed_mode(mode.view(), -1.0).unwrap();
        let before = sess.position().dot(&mode).abs();
        sess.step(&RotatedSaddle).unwrap();
        let after = sess.position().dot(&mode).abs();

        assert!(
            after < before,
            "unstable coordinate did not contract: {before} -> {after}"
        );
    }

    struct SpreadSaddle;

    impl PointSurface for SpreadSaddle {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let mut energy = -0.5 * x[0] * x[0];
            let mut gradient = x.to_owned();
            gradient[0] = -x[0];
            for i in 1..x.len() {
                energy += 0.5 * x[i] * x[i];
            }
            Ok((energy, gradient))
        }
    }

    #[test]
    fn scaled_trust_radius_still_caps_one_atom() {
        let mut x = Array1::zeros(18);
        for atom in 0..6 {
            x[3 * atom + 1] = atom as f64;
        }
        x[0] = 1.5;
        let mut sess =
            SellaSaddleSession::new(SellaSaddleConfig::default(), x.clone(), Array1::ones(6))
                .unwrap();
        assert!(
            sess.delta() > 1.0,
            "the Euclidean radius should be delta0 * n_free, got {}",
            sess.delta()
        );
        let report = sess.step(&SpreadSaddle).unwrap();
        let step = &sess.position().to_owned() - &x;
        let largest = crate::restricted::ras_cons(&step);
        assert!(
            largest <= 0.1 + 1e-8,
            "one atom moved {largest}, past the Cartesian ceiling"
        );
        assert!(
            report.delta < 0.5,
            "rho updated the Euclidean radius {} instead of the atomic ceiling",
            report.delta
        );
        assert!(
            sess.position()[4] > 0.5,
            "the far atom was pulled to the origin in one step"
        );
    }

    #[test]
    fn trust_radius_starts_at_delta0_times_n_free() {
        let x = Array1::zeros(9);
        let sess = SellaSaddleSession::new(
            SellaSaddleConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0, 1.0]),
        )
        .unwrap();
        assert!((sess.delta() - 0.3).abs() < 1e-14, "delta={}", sess.delta());
    }

    #[test]
    fn prfo_step_stays_on_the_rigid_quotient() {
        use rgmin::ManifoldKind;
        use rgmin::vecops::nrm2;
        let mut x = Array1::zeros(9);
        x[0] = 0.2;
        x[4] = 1.0;
        x[8] = 1.0;
        let mut sess = SellaSaddleSession::new(
            SellaSaddleConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0, 1.0]),
        )
        .unwrap();
        let x0 = sess.position().to_owned();
        let c0 = com(x0.view());
        let report = sess.step(&Well).unwrap();
        assert!(report.energy.is_finite());
        let x1 = sess.position().to_owned();
        let c1 = com(x1.view());
        assert!(
            (c0[0] - c1[0]).abs() < 1e-10
                && (c0[1] - c1[1]).abs() < 1e-10
                && (c0[2] - c1[2]).abs() < 1e-10,
            "COM drifted {c0:?} -> {c1:?}"
        );
        let d = &x1 - &x0;
        let d_h = ManifoldKind::RigidQuotient.project(&x0, &d);
        let err = nrm2((&d - &d_h).view());
        assert!(err < 1e-10, "step left the horizontal space: {err}");
    }

    #[test]
    fn cell_prfo_step_is_finite() {
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let cell = crate::mic::Cell::ortho(3.0, 3.0, 3.0).unwrap();
        let mut mask = [false; 9];
        mask[0] = true;
        let mut sess = SellaSaddleSession::on_cell(
            SellaSaddleConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0]),
            cell,
            mask,
        )
        .unwrap();
        let report = sess.step(&Well).unwrap();
        assert!(report.energy.is_finite());
        assert!(sess.position().iter().all(|v| v.is_finite()));
        assert!(sess.cell_pes().is_some());
    }

    #[test]
    fn cell_internal_prfo_step_is_finite() {
        use crate::internal::{CartAxis, Translation};
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let mut chart = Constraints::new(2).unwrap();
        chart
            .fix_translation(
                Translation::all(2, CartAxis::X).unwrap(),
                x.view(),
                Some(0.0),
            )
            .unwrap();
        let cell = crate::mic::Cell::ortho(3.0, 3.0, 3.0).unwrap();
        let mut mask = [false; 9];
        mask[0] = true;
        let mut sess = SellaSaddleSession::on_cell_internal(
            SellaSaddleConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0]),
            chart,
            cell,
            mask,
        )
        .unwrap();
        assert!(sess.cell_internal_pes().is_some());
        let report = sess.step(&Well).unwrap();
        assert!(report.energy.is_finite());
        assert!(sess.position().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn cell_internal_log_prfo_step_is_finite() {
        use crate::internal::{CartAxis, Translation};
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let mut chart = Constraints::new(2).unwrap();
        chart
            .fix_translation(
                Translation::all(2, CartAxis::X).unwrap(),
                x.view(),
                Some(0.0),
            )
            .unwrap();
        let cell = crate::mic::Cell::ortho(3.0, 3.0, 3.0).unwrap();
        let mut mask = [false; 9];
        mask[0] = true;
        let mut sess = SellaSaddleSession::on_cell_internal_log(
            SellaSaddleConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0]),
            chart,
            cell,
            mask,
        )
        .unwrap();
        assert_eq!(
            sess.cell_internal_pes().unwrap().chart(),
            crate::CellChart::LogDeform
        );
        let report = sess.step(&Well).unwrap();
        assert!(report.energy.is_finite());
    }

    #[test]
    fn internals_prfo_step_is_finite() {
        use crate::internal::{CartAxis, Translation};
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let mut chart = Constraints::new(2).unwrap();
        chart
            .fix_translation(
                Translation::all(2, CartAxis::X).unwrap(),
                x.view(),
                Some(0.0),
            )
            .unwrap();
        let mut sess = SellaSaddleSession::on_internal(
            SellaSaddleConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0]),
            chart,
        )
        .unwrap();
        assert!(sess.internal_pes().is_some());
        let report = sess.step(&Well).unwrap();
        assert!(report.energy.is_finite());
        assert!(sess.position().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn chart_step_keeps_a_fixed_com() {
        let mut x = Array1::zeros(9);
        x[0] = 0.2;
        x[4] = 1.0;
        x[8] = 1.0;
        let mut chart = Constraints::new(3).unwrap();
        chart.fix_com(x.view()).unwrap();
        let mut sess = SellaSaddleSession::with_chart(
            SellaSaddleConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0, 1.0]),
            chart,
        )
        .unwrap();
        let x0 = sess.position().to_owned();
        let c0 = com(x0.view());
        let _ = sess.step(&Well).unwrap();
        let c1 = com(sess.position());
        assert!(
            (c0[0] - c1[0]).abs() < 1e-8
                && (c0[1] - c1[1]).abs() < 1e-8
                && (c0[2] - c1[2]).abs() < 1e-8,
            "COM drifted {c0:?} -> {c1:?}"
        );
    }

    struct AnalyticRotatedSaddle {
        evals: AtomicUsize,
        hvps: AtomicUsize,
    }

    impl PointSurface for AnalyticRotatedSaddle {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.evals.fetch_add(1, Ordering::Relaxed);
            RotatedSaddle.eval(x)
        }

        fn hessian_vector(
            &self,
            _x: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            self.hvps.fetch_add(1, Ordering::Relaxed);
            let inv_sqrt_two = 2.0_f64.sqrt().recip();
            let vm = (v[0] + v[1]) * inv_sqrt_two;
            let vt = (v[0] - v[1]) * inv_sqrt_two;
            let mut hv = v.to_owned();
            hv[0] = (-vm + vt) * inv_sqrt_two;
            hv[1] = (-vm - vt) * inv_sqrt_two;
            Ok(Some(hv))
        }
    }

    #[test]
    fn cartesian_analytic_hvp_avoids_finite_difference_evaluations() {
        let x = Array1::from(vec![0.25, 0.10, 0.0, 0.0, 0.0, 0.0]);
        let masses = Array1::from(vec![1.0, 1.0]);
        let make_cfg = || {
            SellaSaddleConfig::default()
                .with_eig(true)
                .with_nsteps_per_diag(1)
                .with_gamma(0.1)
        };
        let analytic = AnalyticRotatedSaddle {
            evals: AtomicUsize::new(0),
            hvps: AtomicUsize::new(0),
        };
        let mut s_an = SellaSaddleSession::new(make_cfg(), x.clone(), masses.clone()).unwrap();
        let mut s_fd = SellaSaddleSession::new(make_cfg(), x, masses).unwrap();
        s_an.step(&analytic).unwrap();
        s_fd.step(&RotatedSaddle).unwrap();
        assert_eq!(analytic.evals.load(Ordering::Relaxed), 2);
        assert!(analytic.hvps.load(Ordering::Relaxed) >= 1);
        let diff = (&s_an.position().to_owned() - &s_fd.position().to_owned())
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(diff < 1e-4, "analytic vs FD step gap {diff}");
    }

    #[test]
    fn internal_seed_mode_maps_cartesian_curvature_and_rejects_rigid_motions() {
        let x = Array1::from(vec![
            0.0, 0.0, 0.0, // O
            0.96, 0.0, 0.0, // H1
            -0.24, 0.93, 0.0, // H2
        ]);
        let masses = Array1::from(vec![16.0, 1.0, 1.0]);
        let elements = [8_u8, 1, 1];
        let mut sess = SellaSaddleSession::on_auto_internal(
            SellaSaddleConfig::default(),
            x,
            masses,
            &elements,
            None,
            &crate::TopologyConfig::default(),
        )
        .unwrap();

        let rigid = Array1::from(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert!(matches!(
            sess.seed_mode(rigid.view(), -1.0),
            Err(SaddleError::Shape(_))
        ));

        let mut stretch: Array1<f64> =
            Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.24, -0.93, 0.0]);
        let norm = stretch.dot(&stretch).sqrt();
        stretch /= norm;
        sess.seed_mode(stretch.view(), -1.5).unwrap();

        let pes = sess.internal_pes().unwrap();
        let j = pes.real_jacobian().unwrap();
        let h = pes.hessian().hessian();
        let dq = j.dot(&stretch);
        let rayleigh = dq.dot(&h.dot(&dq));
        assert!(
            (rayleigh + 1.5).abs() < 1e-10,
            "mapped Rayleigh quotient {rayleigh} != -1.5"
        );
        let (evals, _) = crate::eigensolve::exact_eigh(h.view()).unwrap();
        let neg = evals.iter().filter(|&&v| v < 0.0).count();
        assert_eq!(neg, 1, "expected one negative internal mode, got {evals:?}");
    }

    struct TriatomicInternalSaddle {
        evals: AtomicUsize,
        hvps: AtomicUsize,
    }

    impl TriatomicInternalSaddle {
        fn energy_and_grad(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            let o = [x[0], x[1], x[2]];
            let h1 = [x[3], x[4], x[5]];
            let h2 = [x[6], x[7], x[8]];
            let d1 = [h1[0] - o[0], h1[1] - o[1], h1[2] - o[2]];
            let d2 = [h2[0] - o[0], h2[1] - o[1], h2[2] - o[2]];
            let r1 = (d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2]).sqrt();
            let r2 = (d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2]).sqrt();
            let u1 = [d1[0] / r1, d1[1] / r1, d1[2] / r1];
            let u2 = [d2[0] / r2, d2[1] / r2, d2[2] / r2];
            let cos_t = (u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2]).clamp(-1.0, 1.0);

            // Saddle at r1 = r2 = 1.0, cos(theta) = -0.25:
            // antisymmetric stretch (r1 - r2) is unstable, symmetric stretch
            // (r1 + r2 - 2) and bend (cos_t + 0.25) are stable.
            let asym = r1 - r2;
            let sym = r1 + r2 - 2.0;
            let bend = cos_t + 0.25;
            let e = -(asym * asym) + 0.5 * asym.powi(4) + 2.0 * sym * sym + 1.5 * bend * bend;
            let de_dr1 = (-2.0 * asym + 2.0 * asym.powi(3)) + 4.0 * sym;
            let de_dr2 = -(-2.0 * asym + 2.0 * asym.powi(3)) + 4.0 * sym;
            let de_dc = 3.0 * bend;

            let mut g = Array1::zeros(9);
            for k in 0..3 {
                let dcos_dd1 = (u2[k] - cos_t * u1[k]) / r1;
                let dcos_dd2 = (u1[k] - cos_t * u2[k]) / r2;
                let g1 = de_dr1 * u1[k] + de_dc * dcos_dd1;
                let g2 = de_dr2 * u2[k] + de_dc * dcos_dd2;
                g[3 + k] = g1;
                g[6 + k] = g2;
                g[k] = -(g1 + g2);
            }
            (e, g)
        }
    }

    impl PointSurface for TriatomicInternalSaddle {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.evals.fetch_add(1, Ordering::Relaxed);
            Ok(Self::energy_and_grad(x))
        }

        fn hessian_vector(
            &self,
            x: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            self.hvps.fetch_add(1, Ordering::Relaxed);
            let nrm = v.dot(&v).sqrt();
            if nrm < 1e-14 {
                return Ok(Some(Array1::zeros(x.len())));
            }
            let eps = 1e-6;
            let dir = &v.to_owned() * (eps / nrm);
            let (_, gp) = Self::energy_and_grad((&x.to_owned() + &dir).view());
            let (_, gm) = Self::energy_and_grad((&x.to_owned() - &dir).view());
            Ok(Some((gp - gm) * (nrm / (2.0 * eps))))
        }
    }

    #[test]
    fn auto_internal_analytic_hvp_converges_on_curved_internal_saddle() {
        // Displaced off the saddle (r1 = 1.08, r2 = 0.94, bend slightly off)
        // so both the gradient and the geometric Christoffel term are nonzero.
        let x = Array1::from(vec![
            0.0, 0.0, 0.0, // O
            1.08, 0.0, 0.0, // H1
            -0.20, 0.92, 0.0, // H2
        ]);
        let masses = Array1::from(vec![16.0, 1.0, 1.0]);
        let elements = [8_u8, 1, 1];
        let surface = TriatomicInternalSaddle {
            evals: AtomicUsize::new(0),
            hvps: AtomicUsize::new(0),
        };
        let mut sess = SellaSaddleSession::on_auto_internal(
            SellaSaddleConfig::default()
                .with_eig(true)
                .with_nsteps_per_diag(1)
                .with_gamma(0.1)
                .with_force_tol(1e-4),
            x,
            masses,
            &elements,
            None,
            &crate::TopologyConfig::default(),
        )
        .unwrap();

        let first = sess.step(&surface).unwrap();
        assert!(first.energy.is_finite());
        assert_eq!(
            surface.evals.load(Ordering::Relaxed),
            3, // step_internal eval + kick_auto eval(x0) + kick_from eval(x1)
        );
        assert!(surface.hvps.load(Ordering::Relaxed) >= 1);
        assert_eq!(
            sess.internal_pes().unwrap().update_kind(),
            crate::HessUpdate::TsBfgs
        );

        let report = sess.run(&surface, 40).unwrap();
        assert!(
            report.at_saddle,
            "auto-internal analytic HVP did not converge: max_force={}",
            report.max_force
        );
        let p = sess.position();
        let r1 = ((p[3] - p[0]).powi(2) + (p[4] - p[1]).powi(2) + (p[5] - p[2]).powi(2)).sqrt();
        let r2 = ((p[6] - p[0]).powi(2) + (p[7] - p[1]).powi(2) + (p[8] - p[2]).powi(2)).sqrt();
        assert!(
            (r1 - 1.0).abs() < 1e-3 && (r2 - 1.0).abs() < 1e-3,
            "r1={r1}, r2={r2}"
        );
    }
}
