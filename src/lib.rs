//! Band, minimum-mode, and index-1 Newton saddle mechanics.
//!
//! The band and the minimum-mode search take one [`rgmin::Solver`]
//! step on a force this crate assembled. The host owns the loop.
//! [`band::BandSession::run`] and [`minmode::MinModeSession::run`]
//! are convenience loops over `step`.
//! A climbing band refines its climbing image by the lowest mode once
//! that image is stable (OCI-NEB: Goswami, Gunde, and Jónsson, Front.
//! Chem. 14 (2026), doi:10.3389/fchem.2026.1807063);
//! [`ocineb::OcinebSession`] is that band with the published controls.
//! [`autoneb::AutoNeb`] inserts
//! images where the energy gap or the segment length is worst,
//! relaxes that window, and climbs. The full band runs only when
//! requested.
//! Image blocks are stored by image index after every rank finishes,
//! so the band does not depend on which block finished first.
//!
//! [`landscape::LandscapeSession`] builds a pathway map by pushing a
//! certified saddle along each unstable eigenvector and following
//! index-(k-1) minimum-mode dynamics down to minima.
//!
//! [`nichols::Index1Session`] is the index-1 search on a dense
//! Hessian: Baker's restricted-step partitioned RFO (maximize the
//! lowest mode, minimize the rest, with the step inside a Euclidean
//! trust sphere) and a Powell or Bofill update. Where the force is gone
//! it tells a saddle from a minimum ([`SearchEnd`]). The i-PI Nichols
//! shift remains [`nichols::nichols_step`] for a host that already
//! holds a spectrum.
//!
//! Force assembly is pure: tangents (Mills–Jonsson–Schenter simple,
//! Henkelman–Jonsson improved), springs (uniform, energy-weighted,
//! Onsager–Machlup), projections (plain elastic band, NEB,
//! doubly-nudged), and the climbing-image force, ported from eOn's
//! NEBTangent / NEBSpringForce / NEBForceProjection with identical
//! branch structure.
//!
//! Positions are unwrapped Cartesian. [`BandConfig::cell`] makes the
//! band mechanics take minimum-image differences; the host surface still
//! receives the unwrapped positions and owns its potential's periodicity.
//!
//! [`sparse_hessian::sparse_hessian`] recovers a cutoff Hessian by a
//! direct Curtis-Powell-Reid partition: a smallest-last distance-2
//! colouring and one batched gradient difference per colour and
//! Cartesian axis.
//!
//! Each entry point opens with a runnable example on a small analytic
//! surface: [`ArtSession`], [`BandSession`], [`AutoNeb`], [`OcinebSession`],
//! [`MinModeSession`], [`Index1Session`], [`SolidDimer`], [`SolidNeb`],
//! [`Stencil`]. With the `capi` feature the C
//! band, min-mode and stencil handles have the same examples in `capi`.
//! The guides and tutorials are at
//! <https://rgsaddle.rgoswami.me/>.

#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

#[macro_use]
mod config;

/// Which mode of the Hessian an index-1 search climbs.
mod climbed_mode;

mod vec3;

pub mod arc_path;
pub mod art;
pub mod autoneb;
pub mod band;
#[cfg(feature = "capi")]
pub mod capi;
#[cfg(feature = "capi")]
pub mod capi_hyperplane;
#[cfg(feature = "conf")]
pub mod conf;
pub mod connect;
#[cfg(feature = "descriptor-core")]
pub mod descriptor_band;
#[cfg(feature = "descriptor-core")]
pub mod descriptor_ocineb;
pub mod direction_cover;
pub mod edge;
pub mod elastic_dipole;
pub mod error;
pub mod geodesic;
pub mod idpp;
pub mod indexk;
pub mod isotope_profile;
pub mod json;
#[cfg(feature = "lammps")]
pub mod lammps;
pub mod mass_metric;
pub mod minmode;
pub mod nichols;
pub mod npt;
pub mod occupancy;
pub mod ocineb;
pub mod placement;
pub mod prfo;
pub mod projection;
pub mod projector;
pub mod region;
pub mod relax;
pub mod saddle_index;
pub mod solid_dimer;
pub mod solid_prefactor;
pub mod solid_state;
pub mod spring;
pub mod ssneb;
pub mod stencil;
pub mod strain_rate;
pub mod tangent;
pub mod trics;

// `translated_gradient` is crate-private, so the golden-bit test lives in
// this module under `cfg(test)`. The Kani harnesses are the same module
// under `cfg(kani)`, which `cargo test` does not set, so the default
// build does not name the Kani crate.
#[cfg(any(test, kani))]
mod kani_proofs;

#[cfg(all(test, feature = "verify"))]
mod differential;

mod dimer;
pub mod spline;
pub mod stats;
pub use arc_path::{ArcPath, PathFrame, PathGeometry};
pub use art::{
    ArtBatch, ArtConfig, ArtDuplicate, ArtForceCall, ArtOutcome, ArtPhase, ArtReport,
    ArtReversibility, ArtSeed, ArtSession, ArtStatus, atom_mask, connection_verdict, full_mask,
    masked_direction, run_events, structure_distance,
};
pub use autoneb::{
    AutoNeb, AutoNebInterpolant, AutoNebReport, AutoNebTuning, EnergyWeightedDensity,
};
pub use band::{
    BandConfig, BandEvaluation, BandReport, BandSession, BandStatus, BandSurface, Cell, CiConfig,
    DynamicNeb, ExpBandPrecon, FeaNebReport, FeaNebSession, FreeEndConfig, FreeEndReport,
    FreeEndSide, GrowingStringConfig, GrowingStringPhase, GrowingStringReport,
    GrowingStringSession, MinModeRefine, SolidState, StepRefine, StringConfig, StringSession,
    ZoomConfig, climbing_image,
};
pub use connect::{ConnectConfig, ConnectProfile, ConnectReport, connect};
pub use dimer::{
    DimerLbfgsPair, DimerNewtonStep, dimer_modified_newton_step, dimer_rotational_force,
    dimer_trial_angle,
};
pub use direction_cover::{
    ArmFailure, ArmId, ArmOutcome, ArmPolicy, ArmRecord, ArmSuggestion, ArmTrial, AtomCoverage,
    CoverBudget, CoverageReport, DirectionCover, DirectionCoverConfig, ProductState, SaddleEntry,
    covering_radius_s2, sphere_cover,
};
pub use edge::{
    ChargedEvaluations, DEFAULT_PATH_STEPS, EDGE_FORMAT, EdgeFailure, EdgeRecord, EdgeRequest,
    EdgeStage, EdgeStart, EdgeStatus, EndRole, HessianSource, KnownMinimum, ReactionCoordinate,
    default_same_minimum, edge, edge_with_quench,
};
pub use elastic::{
    ElasticMultipole, LocalField, Octupole, Quadrupole, StrainGradient, quadrupole_energy,
};
pub use elastic_dipole::{
    AnisotropicGreen, AnisotropicGreenConfig, CorrectedEnergy, CorrectedRate, DefectDipole,
    ElasticConstants, ElasticCorrection, ElasticPairState, ElasticRate, GreenSecondDerivative,
    InteractionEstimate, PeriodicElastic, PeriodicElasticConfig, Tensor4,
};
pub use error::SaddleError;
pub use field::{DefectSource, DirectSolver, FieldSolver, FmmSolver, Kelvin};
pub use geodesic::{
    GeodesicChart, GeodesicConfig, GeodesicLengths, GeodesicReport, MORSE_ALPHA, MORSE_BETA,
    MorsePairChart, geodesic_interpolate, geodesic_lengths, geodesic_path,
};
pub use idpp::{
    IdppConfig, IdppWeight, PathInitializer, SidppAlternatingConfig, SidppConfig, TricsSeed,
    TricsStartConfig, idpp_path, idpp_path_fixed, idpp_path_fixed_image, initialize_path,
    linear_path, linear_path_image, sidpp_alternating_inverse_distance_path,
    sidpp_alternating_inverse_distance_path_image, sidpp_alternating_path,
    sidpp_alternating_path_image, sidpp_path,
};
pub use indexk::{
    BlockEigenKind, HessianProduct, IndexKConfig, IndexKReport, IndexKSession, WithHessian,
    indexk_step, reflect_force, translated_force,
};
pub use isotope_profile::{
    CertifiedIsotopeProfile, IsotopeSubstitutionCert, LiftedLogDetCert, NegativeModeCert,
    anchored_action_bound, anchored_model_hessian, certify_lifted_logdet, certify_negative_mode,
    certify_negative_mode_from_action,
};
#[cfg(feature = "lammps")]
pub use lammps::{
    LammpsHyperplaneSampler, LammpsSamplerConfig, LammpsSystem, LammpsThermodynamicReference,
    LammpsThermostatKind, LammpsThermostatRecord,
};
pub use mass_metric::{MassMetric, MetricCovector, MetricPoint, MetricTangent};
pub use mass_weighted::{FixedCell, MassWeighted, mass_weighted_rigid_translations};
pub use minmode::{
    ArtNConfig, FiniteDifference, MinModeConfig, MinModeKind, MinModeReport, MinModeSession,
    MinModeStatus, ModeEstimate, PointSurface, RaisedStep, halve_raised_energy,
    rotation_force_error,
};
pub use nichols::{
    HessianUpdate, Index1Config, Index1Report, Index1Session, Index1Status, NicholsMode,
    bofill_update, cap_max_abs, nichols_displacement, nichols_step, powell_update,
};
pub use npt::{NptBarostat, NptConfig, NptReport, npt_lattice};
pub use occupancy::{SiteOccupancy, site_occupancy};
pub use ocineb::{
    MIN_ALIGNMENT, OcinebConfig, OcinebPhase, OcinebReport, OcinebSession, OcinebStatus,
    backoff_threshold, initial_threshold, mode_alignment, should_trigger, success_threshold,
    walk_helped,
};
pub use placement::{SitePlacement, push_past, translate_onto_sites};
pub use prfo::{PrfoKind, partitioned_rfo_eigen, restricted_prfo_displacement};
pub use projection::ProjectionKind;
pub use projector::flux_mass;
pub use projector::{
    Hyperplane, HyperplaneCoordinates, HyperplaneEnsemble, HyperplaneModes, HyperplaneObservation,
    HyperplaneSampleBudget, HyperplaneSampler, ManifoldTangent, ProjectedConstraint,
    THERMODYNAMIC_DERIVATIVE, TangentProjector, UnitNormal,
};
pub use region::{
    AffineSymmetry, BoundaryViolation, CrystalSymmetryConfig, CrystalSymmetryOperation,
    CrystalSymmetryRegion, PathSlab, PeriodicSymmetryOperations, PlanarBoundary, Region,
    RegionIntersection, SymmetryOperations, SymmetrySource, SymmetryUniqueRegion, reflect_velocity,
};
pub use relax::{
    DEFAULT_FORCE_TOL, DEFAULT_MAX_STEPS, RelaxConfig, Relaxation, max_atom_force,
    relax_to_tolerance,
};
pub use saddle_index::{
    NEGATIVE_CURVATURE_TOL, SaddleEscape, SaddleIndex, SaddleIndexCheck, saddle_index,
};
pub use solid_dimer::{
    BerendsenIsotropic, CellMask, IndexCheck, IndexReport, JointChart, STRAIN_VOIGT, SolidDimer,
    SolidDimerConfig, SolidDimerReport, StressCheck, VineyardIndexError, VineyardIndexReport,
    berendsen_isotropic_scale, certify_vineyard_pair, check_cauchy_stress,
    finite_difference_cauchy_stress, index_at, virial,
};
pub use solid_prefactor::{
    JointHessian, JointHessianConfig, JointVineyard, JointVineyardConfig, joint_hessian,
    joint_vineyard_prefactor,
};
pub use spring::{EnergyEnds, EnergyReference, SpringKind};
pub use ssneb::{SolidImage, SolidNeb, joint_coordinate};
pub use stats::EquilibrationReport;
pub use stencil::{
    BAND_PRESET_SEAM, BandBuilder, Chain, Climb, EvalPool, Mesh, MeshEvent, PointBuilder, Preset,
    Role, Stencil, StencilReport, StencilStatus,
};
pub use strain_rate::{
    BOLTZMANN_EV_PER_K, CurvatureBound, ElasticDipole, Estimate, HopVariant, LINEAR_FOLD_EV,
    NEGATIVE_CURVATURE, SaddleSeed, SearchReason, Strain, StrainResponse, TranslationalSplit,
    Trust, TrustPolicy, VineyardConfig, VineyardReport, activation_volume, angular_scale_rad_s,
    arrhenius, compliance_from_stiffness, cubic_rotations, dense_hessian, double_dot,
    elastic_dipole, mass_weight_atom_hessian, mass_weight_hessian, rotation_x,
    split_translational_modes, symmetrize, transform_tensor, vineyard_prefactor,
    vineyard_prefactor_dense, vineyard_prefactor_dense_matrices, vineyard_prefactor_from_spectra,
    vineyard_prefactor_lanczos, vineyard_prefactor_slq, vineyard_prefactor_weighted,
};
pub use tangent::TangentKind;
pub use trics::{
    TRICS_SPLICE_TOLERANCE_ANGSTROM, TricConfig, TricInversionConfig, TricPrimitive, TricSystem,
    TricsConfig, TricsReport, TricsSegment, diagnostic_matrix as tric_diagnostic_matrix,
    interpolate_tric_segment, tric_segments, tric_systems, trics_path,
};

#[cfg(feature = "faer")]
pub mod block_cyclic;
pub mod cell_log;
pub mod constraints;
pub mod covalent;
pub mod eigensolve;
pub mod elastic;
pub mod field;
pub mod force;
pub mod force_match;
pub mod geom;
pub mod hessian_free;
pub mod internal;
pub mod kabsch;
pub mod kappa;
pub mod linalg;
pub mod mass_weighted;
pub mod mic;
pub mod pes;
pub mod pes_internal;
pub mod prfo_restricted;
pub mod qn;
pub mod restricted;
pub mod rfo;
pub mod samd;
pub mod search_end;
pub mod seed_direction;
pub mod sella_min;
pub mod sella_saddle;
pub mod topology;
pub mod vocn;

pub use cell_log::{CellChart, expm_3x3, logm_3x3};

pub use constraints::{Constraints, Equality, InternalCounts};

pub use eigensolve::{
    EigenDevice, ExpandKind, FeastSpectrum, Inertia, SignedLogDet, dense_logabsdet,
    dense_signed_logdet, eigh_on, exact_eigh, exact_eigvalsh, expand, faer_eigh, feast_symmetric,
    lowest_on, pencil_inertia, rayleigh_ritz, rayleigh_ritz_iter, relative_zero_tolerance,
    solve_dense, solve_dense_matrix, spd_logdet,
};

pub use hessian_free::{
    DeflatedAction, FdHessianAction, HessianAction, LanczosSpectrum, SlqLogDetRatio,
    fd_hessian_from_forces, fd_hessian_from_surface, lanczos_lowest_modes, orthonormal_basis,
    slq_logdet_ratio,
};

pub use force::ForceGate;

pub use force_match::{covalent_pairs, force_match_hessian};

pub use geom::{SellaGeom, TrustSchedule, trust_update, update_trust};

pub use internal::{CartAxis, Displacement, InternalSlot, Rotation, Translation};

pub mod sparse_hessian;
pub use sparse_hessian::{
    Colouring, LowestEigenpairs, SparseHessian, SparseHessianOpts, SparsityPattern,
    action_pair_blocks, distance2_colouring, eval_displacements, one_atom_hessian,
    prefactor_hessian, sparse_hessian,
};

pub use linalg::{
    NumericalHessian, modified_gram_schmidt, numerical_hvp, numerical_hvp_on, numerical_hvp_proj,
    project_hvp, retract_hvp, transport_hvp,
};

pub use pes::CartesianPes;

pub use pes_internal::{
    CellCartesianPes, CellInternalPes, HessianCarry, InternalPes, RebuildReason, RebuildReport,
    SellaPes, niggli_reduce_cell, niggli_reduce_vectors, place_perp_dummy,
};

pub use covalent::{
    ATOMIC_MASSES_AMU, atomic_mass, atomic_mass_by_symbol, atomic_number, covalent_radius,
    element_symbol,
};
pub use topology::{
    AtomMap, DummyHost, InternalTopology, LinearBend, PlanarWatch, TopologyCheck, TopologyConfig,
    check_chart, check_chart_frozen,
};

pub use qn::{
    HessUpdate, QuasiNewton, StepperKind, get_stepper, retract_qn, symmetrize_y, symmetrize_y_cols,
    symmetrize_y_pair, update_h, update_h_ms, update_hessian, update_hessian_cols,
};

pub use restricted::{
    InternalWeights, MaxInternalStep, RAS_SYNONYMS, RestrictedAtomicStep, RestrictedKind,
    TRUST_SYNONYMS, TrustRegion, mis_clip, ras_cons, weights_for_equalities,
};

pub use rfo::{RationalFunctionOptimization, rfo_stepper};

pub use samd::{
    SamdConfig, SamdReport, SamdSession, VelocitySofteningConfig, VelocitySofteningReport,
    project_velocity, retract_samd, soften_velocity_on, transport_velocity, verlet_increment,
};
pub use seed_direction::{
    ModeSweepDirectionPlan, SoftModeDirectionPlan, hessian_mode_sweep_directions,
    mode_sweep_schedule, soft_mode_then_full_directions, spectral_gap_rank,
};

pub use search_end::{EndCheck, SearchEnd};

pub use sella_min::{SellaMinConfig, SellaMinReport, SellaMinSession};

pub use sella_saddle::{SellaSaddleConfig, SellaSaddleReport, SellaSaddleSession};

pub use vocn::{Found as VocnFound, Primitive as VocnPrimitive};

pub use prfo::{
    PartitionedRationalFunctionOptimization, prfo_get_s, prfo_stepper, prfo_trust_region,
};

pub mod irc;
pub mod landscape;
pub use irc::{IrcConfig, IrcDirection, IrcKind, IrcReport, IrcSession};
pub use landscape::{
    CriticalPoint, DEFAULT_DUPLICATE_DISTANCE, DEFAULT_LANDSCAPE_MAX_EVALUATIONS,
    DEFAULT_LANDSCAPE_MAX_NODES, DEFAULT_LANDSCAPE_MAX_STEPS, DEFAULT_LANDSCAPE_PUSH,
    LandscapeBoundKind, LandscapeConfig, LandscapeEdge, LandscapeSession, PathwayMap,
};

#[cfg(feature = "capi")]
pub mod capi_kappa;

pub mod afir;
pub use afir::{afir_force, try_afir_force};

pub mod reparam;
pub use reparam::{Reparametrization, Spline, SplineEnds, SplineSample, reparametrize};

pub mod rtr;
pub use rtr::{
    BandForces, BandRtr, RtrConfig, RtrRadius, RtrReport, TcgResult, TcgStop, band_forces,
    reparametrize_equal_arc, truncated_cg,
};

#[cfg(feature = "readcon")]
pub mod io;
#[cfg(feature = "readcon-db")]
pub use io::store_band;
#[cfg(feature = "readcon")]
pub use io::{
    ConImage, ConSpecies, MolecularFrame, frame_from_con, frame_from_con_nth, frames_from_con,
    write_band, write_restart,
};

pub mod gpu;
pub use gpu::{
    DEFAULT_MIN_DIM, GPU_MIN_DIM, GpuPolicy, clear_oom_floor, cuda_available, cuda_device,
    fail_next_cuda_claim, gpu_eigh, gpu_eigh_env, gpu_eigh_t, gpu_eigh_with, gpu_ok, gpu_ok_env,
    gpu_project, gpu_project_env, gpu_project_with, gpu_qr, gpu_qr_env, gpu_qr_with,
    lock_oom_for_test, oom_floor, record_oom, to_gpu, to_gpu_matrix, to_gpu_view,
};

pub mod trust;

/// Erased objective callback for [`solver_step_dyn`] and [`solver_run_dyn`].
pub(crate) type DynOracleFn<'a> =
    dyn Fn(ndarray::ArrayView1<'_, f64>) -> (f64, ndarray::Array1<f64>) + Send + Sync + 'a;

/// Single monomorphization point for `rgmin::Solver::step`.
///
/// `rgmin::Solver::step` is generic over the objective type and `rgmin::Oracle`
/// is generic over its closure. Calling `solver.step(&Oracle::unbounded(...))`
/// from methods generic over `BandSurface`, `PointSurface`, `SolidSurface`, or
/// `GeodesicChart` instantiates the full solver and Wolfe line-search state
/// machine once per `(callsite, surface)` pair across unit tests, inflating
/// codegen units and `rustc` peak RSS. Erasing the closure to `&dyn Fn` keeps a
/// single instantiation for the entire crate.
pub(crate) fn solver_step_dyn(
    solver: &mut rgmin::Solver,
    dim: usize,
    x: &mut ndarray::Array1<f64>,
    eval: &DynOracleFn<'_>,
) -> std::result::Result<rgmin::Report, rgmin::Error> {
    let oracle = rgmin::Oracle::unbounded(dim, |q| eval(q));
    solver.step(&oracle, x)
}

/// Single monomorphization point for `rgmin::Solver::run`.
pub(crate) fn solver_run_dyn(
    solver: &mut rgmin::Solver,
    dim: usize,
    x: &mut ndarray::Array1<f64>,
    eval: &DynOracleFn<'_>,
) -> std::result::Result<rgmin::Report, rgmin::Error> {
    let oracle = rgmin::Oracle::unbounded(dim, |q| eval(q));
    solver.run(&oracle, x)
}
