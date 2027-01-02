//! Three-point stencil shared by a band image and a minimum-mode centre.
//!
//! Goswami, Gunde, and Jónsson, Front. Chem. (2026),
//! doi:10.3389/fchem.2026.1807063, Eq. 9: the dimer translation and the
//! climbing image are one Householder reflection of the true force.
//! Goswami (2026), arXiv:2603.10992, Eqs. 2.14-2.16: CI-NEB and dimer
//! translation share that reflection, using the path tangent and minimum
//! mode, respectively, as the distinguished direction.

mod builder;
mod chain;
mod control;
mod surface;
mod triad;

pub use builder::{
    BAND_PRESET_SEAM, BandBuilder, Climb, PointBuilder, Preset, Stencil, StencilReport,
    StencilStatus,
};
pub use chain::{Chain, EVAL_BLOCK, EvalPool, Mesh, MeshEvent};
pub use control::{Action, ArtControl, Controller, Fixed, Report, Role, StencilView};
pub use surface::{FromBand, FromPoint, ImageId, Surface};
pub use triad::{
    Coupling, CouplingForces, Delta, Euclidean, Metric, Point, Sides, TangentFallback, TangentRule,
    Triad, ascend, coupling_forces, coupling_forces_into, curvature_along, perp, perp_into,
    reflect, reflect_into, unit_tangent, unit_tangent_into, unit_tangent_scale_free,
    unit_tangent_scale_free_with,
};
