//! C ABI over the stepping sessions. See `include/rgsaddle.h`.
//!
//! The host owns the loop here exactly as it does in Rust: create,
//! step until the report says converged, reset at a surface-epoch
//! boundary, free. No run-to-completion entry exists.
//!
//! [`rgsaddle_band_create`], [`rgsaddle_minmode_create`] and
//! [`rgsaddle_stencil_new`] each open with that loop written in Rust
//! against these exports.

use std::ffi::c_void;
use std::os::raw::c_char;
use std::slice;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgmin::{FireKind, Method};

#[cfg(feature = "conf")]
use crate::band::MinModeRefine;
use crate::band::{BandConfig, BandSession, BandStatus, BandSurface, Cell, CiConfig, SolidState};
use crate::connect::{ConnectConfig, connect};
use crate::error::SaddleError;
use crate::geom::{TrustSchedule, trust_update};
use crate::minmode::{
    ArtNConfig, FiniteDifference, MinModeConfig, MinModeKind, MinModeSession, MinModeStatus,
    PointSurface, halve_raised_energy,
};
use crate::nichols::{
    HessianUpdate, Index1Config, Index1Session, Index1Status, NicholsMode, bofill_update,
    cap_max_abs, nichols_step, powell_update,
};
use crate::prfo::{PrfoKind, restricted_prfo_displacement};
use crate::projection::ProjectionKind;
use crate::saddle_index::SaddleIndexCheck;
use crate::search_end::{EndCheck, SearchEnd};
use crate::spring::SpringKind;
use crate::tangent::TangentKind;

/// The RGSADDLE ABI MAJOR.
pub const RGSADDLE_ABI_MAJOR: u32 = 2;
/// The RGSADDLE ABI MINOR.
pub const RGSADDLE_ABI_MINOR: u32 = 90;

/// A band, min-mode or OCI-NEB config of this minor or newer certifies
/// the saddle index at convergence by default.
pub(crate) const SADDLE_INDEX_MINOR: u32 = 40;

/// IRC config bit 0, ABI minor 74. After a Morokuma corrector the next
/// length grows by 1.2 only when the model ratio is above 0.75 and halves
/// only when the ratio is below 0.25. A ratio in between leaves the length
/// unchanged. The kick length is a separate field.
pub const RGSADDLE_IRC_ADAPTIVE: u64 = 1;

/// Band config bit 0. The C step calls the surface once per image
/// carried by the evaluation: every image on the first evaluation
/// after create or set_positions, the interior images afterwards.
pub const RGSADDLE_BAND_PER_IMAGE: u64 = 1;
/// Band config bit 1. The projected force keeps its mean Cartesian
/// part, as eOn does when any atom is fixed. From ABI minor 39 a band
/// with a fixed-atom mask keeps it whether or not the bit is set.
pub const RGSADDLE_BAND_KEEP_TRANSLATION: u64 = 2;
/// Band config bit 2 (ABI minor 17). Climbing is on with the arming
/// rule as given: it arms once the force is under `ci_trigger_force` or
/// under `ci_trigger_factor` times the first force, either of which may
/// be 0. Without the bit, climbing is on only when `ci_trigger_factor`
/// is positive.
pub const RGSADDLE_BAND_CI_AFTER: u64 = 4;
/// Band config bit 3 (ABI minor 21). No min-mode refinement of the
/// climbing image: the plain CI-NEB of minor 20 and earlier.
pub const RGSADDLE_BAND_NO_MIN_MODE: u64 = 8;
/// Band config bit 4 (ABI minor 38). The trust-region stepper
/// (`RGSADDLE_METHOD_RTR`) places its trial images at equal arc length
/// on the not-a-knot cubic spline instead of the polyline. Read only
/// when the config minor is 38 or newer.
pub const RGSADDLE_BAND_SPLINE_REPARAM: u64 = 16;
/// Band config bit 5 (ABI minor 44). Simplified string method: evolve
/// interior images under the full potential force and reparametrize to
/// equal arc length after each step (`RGSADDLE_BAND_SPLINE_REPARAM`
/// selects the not-a-knot spline, else the polyline).
pub const RGSADDLE_BAND_STRING: u64 = 32;
pub(crate) const BAND_STRING_MINOR: u32 = 44;
/// Min-mode config bit 0 (ABI minor 63). `rotation_angle_tol` was set
/// explicitly by the caller and must be read even when it is zero.
pub const RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL: u64 = 1;
pub(crate) const MINMODE_EXPLICIT_ROTATION_ANGLE_TOL_MINOR: u32 = 63;
/// `RGSADDLE_TANGENT_SPLINE` is read from a band config of this minor or newer.
pub(crate) const SPLINE_TANGENT_MINOR: u32 = 70;

/// The trust-region reparametrization a band config asks for.
pub(crate) fn rtr_reparametrization(cfg: &RgsaddleBandConfig) -> crate::Reparametrization {
    if cfg.version.minor >= 38 && cfg.flags & RGSADDLE_BAND_SPLINE_REPARAM != 0 {
        crate::Reparametrization::NotAKnot
    } else {
        crate::Reparametrization::Linear
    }
}

/// The simplified string configuration a band config asks for.
pub(crate) fn string_config(cfg: &RgsaddleBandConfig) -> Option<crate::StringConfig> {
    if cfg.version.minor >= BAND_STRING_MINOR && cfg.flags & RGSADDLE_BAND_STRING != 0 {
        Some(crate::StringConfig::default().with_reparametrization(rtr_reparametrization(cfg)))
    } else {
        None
    }
}

/// Request bit 0. Positions and gradients are one image.
pub const RGSADDLE_REQ_ONE_IMAGE: u64 = 1;
/// Request bit 1 (ABI minor 23). The request carries the band's
/// climbing image alone, for the min-mode refinement, and `image` is
/// its band index in the batched mode too. Set only for a band whose
/// config minor is 23 or newer.
pub const RGSADDLE_REQ_CLIMBING_IMAGE: u64 = 2;

/// The call completed successfully.
pub const RGSADDLE_OK: i32 = 0;
/// A required non-band session pointer was null.
pub const RGSADDLE_NULL_SESSION: i32 = -1;
/// A required band session pointer was null.
pub const RGSADDLE_NULL_BAND: i32 = -2;
/// A required surface callback was null.
pub const RGSADDLE_NULL_SURFACE: i32 = -3;
/// A required report output pointer was null.
pub const RGSADDLE_NULL_REPORT: i32 = -4;
/// Array dimensions or geometry sizes are incompatible.
pub const RGSADDLE_SHAPE: i32 = -5;
/// The host surface callback failed or returned an invalid result.
pub const RGSADDLE_SURFACE_FAILED: i32 = -6;
/// An input or computed quantity was NaN or infinite.
pub const RGSADDLE_NON_FINITE: i32 = -7;
/// The optimizer could not produce a valid step.
pub const RGSADDLE_SOLVER: i32 = -8;
/// A wire struct's ABI major is not supported by this library.
pub const RGSADDLE_ABI_MISMATCH: i32 = -9;
/// Memory allocation failed.
pub const RGSADDLE_ALLOC: i32 = -10;
/// A pointer, enum ordinal, or scalar parameter is invalid.
pub const RGSADDLE_INVALID_PARAMETER: i32 = -11;
/// No cached band evaluation exists at the current positions.
pub const RGSADDLE_NO_EVALUATION: i32 = -12;
/// A solver left the state unchanged above the force tolerance.
pub const RGSADDLE_STALLED: i32 = -13;
/// The constrained-ensemble tail still drifts after equilibration.
pub const RGSADDLE_NOT_EQUILIBRATED: i32 = -14;
/// The constrained-ensemble tail has too few effective samples.
pub const RGSADDLE_INSUFFICIENT_EFFECTIVE_SAMPLES: i32 = -15;
/// A geodesic interpolation ended before its path was stationary.
pub const RGSADDLE_NOT_CONVERGED: i32 = -16;
/// A solution-landscape search met `max_nodes` or `max_evaluations`.
/// The report carries the counts; the pathway is not returned.
pub const RGSADDLE_LANDSCAPE_BOUND: i32 = -17;

#[repr(C)]
#[derive(Clone, Copy)]
/// The RgsaddleVersion.
pub struct RgsaddleVersion {
    /// The major.
    pub major: u32,
    /// The minor.
    pub minor: u32,
}

#[repr(C)]
/// Borrowed input and output buffers for one host surface callback.
///
/// Every pointer is valid only for the duration of the callback. The host
/// reads `positions` and fills every entry of `energies` and `gradients`.
pub struct RgsaddleSurfaceRequest {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// [`RGSADDLE_REQ_ONE_IMAGE`] and
    /// [`RGSADDLE_REQ_CLIMBING_IMAGE`], or zero.
    pub flags: u64,
    /// Number of images, endpoints included.
    pub n_images: i64,
    /// Number of atoms in one image.
    pub n_atoms: i64,
    /// Borrowed positions, `n_images` rows of `3 * n_atoms`, row-major.
    pub positions: *const f64,
    /// Borrowed output of `n_images` energies, written by the host.
    pub energies: *mut f64,
    /// Borrowed output of `n_images * 3 * n_atoms` energy-gradient
    /// entries, in the same row-major order as `positions`.
    pub gradients: *mut f64,
    /// Band index of a one-image request, or -1 for a batched request.
    ///
    /// A batched climbing-image request from ABI minor 23 is the exception:
    /// it has `n_images == 1` and carries the climbing image's band index.
    pub image: i64,
}

/// The RgsaddleSurfaceFn.
pub type RgsaddleSurfaceFn = extern "C" fn(*mut c_void, *mut RgsaddleSurfaceRequest) -> i32;

#[repr(C)]
/// The RgsaddleBandConfig.
pub struct RgsaddleBandConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// How the path direction at an interior image is chosen.
    pub tangent: i32,
    /// How the springs between images are chosen.
    pub spring: i32,
    /// How the true force and the spring are combined.
    pub projection: i32,
    /// Which rgmin stepper advances the assembled force.
    pub method: i32,
    /// Spring constant of the uniform and Onsager-Machlup springs.
    pub spring_k: f64,
    /// Weighted springs: `n_images - 1` constants, else NULL.
    pub spring_ks: *const f64,
    /// Climbing arms once the largest force component is under this
    /// factor times the first evaluation's. Climbing is off when it is
    /// not positive, unless [`RGSADDLE_BAND_CI_AFTER`] is set.
    pub ci_trigger_factor: f64,
    /// With [`RGSADDLE_BAND_CI_AFTER`], climbing also arms once the
    /// largest force component is under this value.
    pub ci_trigger_force: f64,
    /// Row-major 3x3 cell for minimum-image differences; NULL for none.
    pub cell: *const f64,
    /// The search stops when the largest absolute force component falls under this value, in the host's force units.
    pub force_tol: f64,
    /// Largest per-atom displacement, in the host's length unit.
    pub max_move: f64,
    /// Number of vector pairs a limited-memory stepper stores.
    pub memory: i64,
}

#[repr(C)]
/// The RgsaddleMinModeConfig.
pub struct RgsaddleMinModeConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// Which estimator produces the lowest mode.
    pub kind: i32,
    /// Which rgmin stepper advances the assembled force.
    pub method: i32,
    /// Finite-difference displacement, in the host's length unit.
    pub dr: f64,
    /// Rotation stop. A dimer reads this as the rotational force in the
    /// host's curvature units. Lanczos reads it as a dimensionless
    /// tolerance: the lowest Ritz residual divided by the absolute Ritz
    /// value, and, with no host relative tolerance, the relative change
    /// of that value. A Ritz value whose magnitude is at most 1e-14 of
    /// the curvature scale, the largest Hessian action norm the estimate
    /// has formed, divides the residual by that scale.
    pub rotation_tol: f64,
    /// Most dimer rotations, or Lanczos actions, in one estimate.
    pub max_rotations: i64,
    /// Largest Krylov subspace used for one Lanczos estimate.
    pub krylov_dim: i64,
    /// The search stops when the largest absolute force component falls under this value, in the host's force units.
    pub force_tol: f64,
    /// Largest per-atom displacement, in the host's length unit.
    pub max_move: f64,
    /// ABI minor 5: dimer rotation angle tolerance in radians. For
    /// config minors 5 through 62 this value is read as given, including
    /// zero, which disables the angle stop. From minor 63 a zero value
    /// keeps the Rust default (five degrees) unless
    /// [`RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL`] is set; with that
    /// bit, zero disables the angle stop. Read only when the minor is 5
    /// or more.
    pub rotation_angle_tol: f64,
    /// ABI minor 5: 0 forward difference, 1 central.
    pub difference: i32,
    /// The reserved.
    pub reserved: i32,
}

#[repr(C)]
/// ART nouveau controls added in ABI minor 43.
pub struct RgsaddleArtNConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Reserved flags; set to zero.
    pub flags: u64,
    /// Start Lanczos after this many basin pushes.
    pub lanczos_start: i64,
    /// Enter activation below this lowest eigenvalue.
    pub eigenvalue_threshold: f64,
    /// Length of each basin push.
    pub basin_push: f64,
    /// Perpendicular relaxation steps after a basin push.
    pub basin_relaxations: i64,
    /// Perpendicular relaxation steps after an activation push.
    pub activation_relaxations: i64,
    /// Scale multiplying the projected gradient.
    pub relaxation_step: f64,
    /// Most Lanczos Hessian actions at one geometry.
    pub lanczos_actions: i64,
    /// Lower bound on the activation step's curvature magnitude.
    pub curvature_floor: f64,
}

#[repr(C)]
/// Result of one band, minimum-mode, or index-1 step.
pub struct RgsaddleReport {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Reserved for future report flags; currently zero.
    pub flags: u64,
    /// `RGSADDLE_STATUS_RUNNING` (0), `RGSADDLE_STATUS_CONVERGED` (1) or,
    /// from an index-1 or a Sella saddle session that has ended at a minimum,
    /// `RGSADDLE_STATUS_NO_SADDLE` (2).
    pub status: i32,
    /// Geometries the surface evaluated during the step (band image
    /// rows, or single points for the min-mode and index-1 sessions).
    pub evaluations: i32,
    /// Largest absolute force component, in the host's force units.
    pub max_force: f64,
    /// Index of the climbing image, or -1 when no image climbs.
    pub ci_index: i64,
    /// Number of steps taken.
    pub iteration: i64,
    /// Curvature along the mode, in energy per length squared; zero on
    /// an ordinary band step.
    pub curvature: f64,
    /// Dimer rotations or Lanczos actions in the step's mode estimate;
    /// 0 on a band step.
    pub rotations: i64,
}

/// Host surface behind the C callback. The pointers live only for the
/// duration of one call, which is exactly the request's lifetime.
struct CSurface {
    f: RgsaddleSurfaceFn,
    user: *mut c_void,
    n_atoms: i64,
    /// Length of the band (1 for a min-mode session). Maps the rows of
    /// an interior-only evaluation back to band image indices.
    n_images: i64,
    per_image: bool,
    /// Mark the refinement's requests with `RGSADDLE_REQ_CLIMBING_IMAGE`.
    climbing_request: bool,
    rows: std::sync::atomic::AtomicUsize,
}

// The C host is responsible for its own thread safety; the sessions
// call the surface only from the thread that called step.
unsafe impl Sync for CSurface {}
unsafe impl Send for CSurface {}

/// Write `values` into `out` in order.
///
/// # Safety
/// `out` must point at `n` writable doubles. A longer iterator panics,
/// the same as indexing that slice.
unsafe fn write_doubles(out: *mut f64, n: usize, values: impl Iterator<Item = f64>) {
    let dst = unsafe { slice::from_raw_parts_mut(out, n) };
    for (i, value) in values.enumerate() {
        dst[i] = value;
    }
}

impl CSurface {
    fn evaluation_rows_checked(&self) -> Option<i32> {
        i32::try_from(self.rows.load(std::sync::atomic::Ordering::Relaxed)).ok()
    }

    /// One geometry, with no per-image or climbing request flags.
    fn point(f: RgsaddleSurfaceFn, user: *mut c_void, n_atoms: i64) -> Self {
        Self {
            f,
            user,
            n_atoms,
            n_images: 1,
            per_image: false,
            climbing_request: false,
            rows: Default::default(),
        }
    }

    fn evaluation_rows(&self) -> i32 {
        i32::try_from(self.rows.load(std::sync::atomic::Ordering::Relaxed)).unwrap_or(i32::MAX)
    }

    fn eval_point_batch(
        &self,
        points: ArrayView2<f64>,
    ) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        let n_rows = points.nrows();
        let dof = points.ncols();
        if n_rows == 0 {
            return Ok(Vec::new());
        }
        let expected_dof = usize::try_from(self.n_atoms)
            .ok()
            .and_then(|n| n.checked_mul(3));
        if expected_dof != Some(dof) {
            return Err(SaddleError::Shape(
                "batched point surface width must be 3 * n_atoms".into(),
            ));
        }
        let mut flat = Vec::with_capacity(n_rows * dof);
        for row in points.rows() {
            flat.extend(row.iter().copied());
        }
        let mut e = vec![f64::NAN; n_rows];
        let mut g = vec![f64::NAN; n_rows * dof];
        self.call(n_rows as i64, -1, &flat, &mut e, &mut g)?;
        let mut out = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            out.push((e[i], Array1::from(g[i * dof..(i + 1) * dof].to_vec())));
        }
        Ok(out)
    }

    fn call(
        &self,
        n_images: i64,
        image: i64,
        positions: &[f64],
        energies: &mut [f64],
        gradients: &mut [f64],
    ) -> Result<(), SaddleError> {
        let flags = if image >= 0 {
            RGSADDLE_REQ_ONE_IMAGE
        } else {
            0
        };
        self.request(flags, n_images, image, positions, energies, gradients)
    }

    fn request(
        &self,
        flags: u64,
        n_images: i64,
        image: i64,
        positions: &[f64],
        energies: &mut [f64],
        gradients: &mut [f64],
    ) -> Result<(), SaddleError> {
        let mut req = RgsaddleSurfaceRequest {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags,
            n_images,
            n_atoms: self.n_atoms,
            positions: positions.as_ptr(),
            energies: energies.as_mut_ptr(),
            gradients: gradients.as_mut_ptr(),
            image,
        };
        self.rows
            .fetch_add(energies.len(), std::sync::atomic::Ordering::Relaxed);
        let rc = (self.f)(self.user, &mut req);
        if rc != 0 {
            return Err(SaddleError::Surface(format!("host callback rc={rc}")));
        }
        Ok(())
    }
}

impl BandSurface for CSurface {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let n_rows = positions.nrows() as i64;
        let dof = gradients.ncols();
        // Row r is band image r on a whole-band evaluation and image
        // r + 1 on an interior-only one (see BandSurface).
        let first_image: i64 = if n_rows == self.n_images { 0 } else { 1 };
        if self.per_image {
            for i in 0..positions.nrows() {
                let flat: Vec<f64> = positions.row(i).iter().copied().collect();
                let mut e = [0.0];
                let mut g = vec![0.0; dof];
                self.call(self.n_images, first_image + i as i64, &flat, &mut e, &mut g)?;
                energies[i] = e[0];
                for c in 0..dof {
                    gradients[(i, c)] = g[c];
                }
            }
            return Ok(());
        }
        // Batched: n_images in the request counts the rows carried.
        let flat: Vec<f64> = positions.iter().copied().collect();
        let mut e = vec![0.0; energies.len()];
        let mut g = vec![0.0; gradients.len()];
        self.call(n_rows, -1, &flat, &mut e, &mut g)?;
        for (i, v) in e.iter().enumerate() {
            energies[i] = *v;
        }
        let dof = gradients.ncols();
        for i in 0..gradients.nrows() {
            for c in 0..dof {
                gradients[(i, c)] = g[i * dof + c];
            }
        }
        Ok(())
    }

    fn eval_image(
        &self,
        image: usize,
        position: ndarray::ArrayView1<f64>,
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        let flat: Vec<f64> = position.iter().copied().collect();
        let mut e = [0.0];
        let mut g = vec![0.0; flat.len()];
        let image = image as i64;
        match (self.per_image, self.climbing_request) {
            (true, false) => self.call(self.n_images, image, &flat, &mut e, &mut g)?,
            (false, false) => self.call(1, -1, &flat, &mut e, &mut g)?,
            (true, true) => self.request(
                RGSADDLE_REQ_ONE_IMAGE | RGSADDLE_REQ_CLIMBING_IMAGE,
                self.n_images,
                image,
                &flat,
                &mut e,
                &mut g,
            )?,
            (false, true) => {
                self.request(RGSADDLE_REQ_CLIMBING_IMAGE, 1, image, &flat, &mut e, &mut g)?
            }
        }
        Ok((e[0], Array1::from(g)))
    }

    fn eval_indexed(
        &self,
        image: usize,
        position: ndarray::ArrayView1<f64>,
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        let flat: Vec<f64> = position.iter().copied().collect();
        let mut e = [0.0];
        let mut g = vec![0.0; flat.len()];
        let image = image as i64;
        // One interior image, named by its band index. Not the
        // climbing-image request: a dynamic step refreshes whichever
        // image the spring pulled back over the threshold. n_images
        // stays the band length, as RGSADDLE_REQ_ONE_IMAGE requires;
        // the buffers hold the one image.
        self.request(
            RGSADDLE_REQ_ONE_IMAGE,
            self.n_images,
            image,
            &flat,
            &mut e,
            &mut g,
        )?;
        Ok((e[0], Array1::from(g)))
    }
}

impl PointSurface for CSurface {
    fn eval(&self, x: ndarray::ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let packed;
        let flat = match x.as_slice() {
            Some(values) => values,
            None => {
                packed = x.to_vec();
                &packed
            }
        };
        // A successful callback must fill every component. An unwritten
        // component must not masquerade as a zero force.
        let mut e = [f64::NAN];
        let mut g = vec![f64::NAN; flat.len()];
        self.call(1, -1, flat, &mut e, &mut g)?;
        Ok((e[0], Array1::from(g)))
    }
}

/// Analytic Cartesian Hessian action for one band image.
///
/// `image` counts from the first endpoint. `position`, `vector` and
/// `action` each hold `n_dof` values. Return 0, or [`RGSADDLE_SHAPE`]
/// when `n_dof` is not the session length.
pub type RgsaddleBandHvpFn =
    extern "C" fn(*mut c_void, i64, i64, *const f64, *const f64, *mut f64) -> i32;

/// Analytic Cartesian Hessian action for one minimum mode point.
///
/// `position`, `vector` and `action` each hold `n_dof` values. Return
/// 0, or [`RGSADDLE_SHAPE`] when `n_dof` is not the session length.
pub type RgsaddleMinmodeHvpFn =
    extern "C" fn(*mut c_void, i64, *const f64, *const f64, *mut f64) -> i32;

/// Batched analytic Cartesian Hessian actions at one point (ABI minor 88).
///
/// `position` holds `n_dof` coordinates; `directions` and `actions` each hold
/// `n_dirs` row-major vectors of length `n_dof`. Return 0, or [`RGSADDLE_SHAPE`]
/// when `n_dirs` or `n_dof` is refused.
pub type RgsaddleMinmodeHvpBatchFn =
    extern "C" fn(*mut c_void, i64, i64, *const f64, *const f64, *mut f64) -> i32;

struct BandHvp<'a, S: ?Sized> {
    inner: &'a S,
    hvp: RgsaddleBandHvpFn,
    user: *mut c_void,
}

// The host owns the callback's thread safety. Sessions call it only
// from the thread that entered the step.
unsafe impl<S: ?Sized + Sync> Sync for BandHvp<'_, S> {}
unsafe impl<S: ?Sized + Sync> Send for BandHvp<'_, S> {}

fn callback_status(rc: i32, what: &str) -> Result<(), SaddleError> {
    if rc == 0 {
        Ok(())
    } else if rc == RGSADDLE_SHAPE {
        Err(SaddleError::Shape(format!("{what} length was refused")))
    } else {
        Err(SaddleError::Surface(format!("{what} callback rc={rc}")))
    }
}

fn finite_action(action: &[f64], what: &'static str) -> Result<(), SaddleError> {
    if action.iter().any(|value| !value.is_finite()) {
        Err(SaddleError::NonFinite(what))
    } else {
        Ok(())
    }
}

impl<S: BandSurface + ?Sized> BandSurface for BandHvp<'_, S> {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        self.inner.eval(positions, energies, gradients)
    }

    fn eval_with_ids(
        &self,
        ids: &[crate::stencil::ImageId],
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        self.inner
            .eval_with_ids(ids, positions, energies, gradients)
    }

    fn eval_cells(
        &self,
        positions: ArrayView2<f64>,
        cells: &[Cell],
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
        stresses: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        self.inner
            .eval_cells(positions, cells, energies, gradients, stresses)
    }

    fn eval_image(
        &self,
        image: usize,
        position: ArrayView1<f64>,
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        self.inner.eval_image(image, position)
    }

    fn eval_indexed(
        &self,
        image: usize,
        position: ArrayView1<f64>,
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        self.inner.eval_indexed(image, position)
    }

    fn hessian_vector(
        &self,
        positions: ArrayView2<f64>,
        direction: ArrayView2<f64>,
    ) -> Result<Option<Array2<f64>>, SaddleError> {
        let n_int = direction.nrows();
        let dof = direction.ncols();
        if positions.nrows() != n_int + 2 || positions.ncols() != dof {
            return Err(SaddleError::Shape(
                "band Hessian product length was refused".into(),
            ));
        }
        let mut out = Array2::zeros((n_int, dof));
        for row in 0..n_int {
            let pos = positions.row(row + 1).to_vec();
            let dir = direction.row(row).to_vec();
            if pos.len() != dir.len() {
                return Err(SaddleError::Shape(
                    "band Hessian product length was refused".into(),
                ));
            }
            let mut action = vec![0.0; dof];
            let rc = (self.hvp)(
                self.user,
                (row + 1) as i64,
                dof as i64,
                pos.as_ptr(),
                dir.as_ptr(),
                action.as_mut_ptr(),
            );
            callback_status(rc, "band Hessian product")?;
            finite_action(&action, "band Hessian product")?;
            out.row_mut(row).assign(&ArrayView1::from(&action));
        }
        Ok(Some(out))
    }
}

struct PointHvp<'a, S: ?Sized> {
    inner: &'a S,
    hvp: RgsaddleMinmodeHvpFn,
    user: *mut c_void,
}

// The host owns the callback's thread safety. Sessions call it only
// from the thread that entered the step.
unsafe impl<S: ?Sized + Sync> Sync for PointHvp<'_, S> {}
unsafe impl<S: ?Sized + Sync> Send for PointHvp<'_, S> {}

impl<S: PointSurface + ?Sized> PointSurface for PointHvp<'_, S> {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.inner.eval(x)
    }

    fn batches_eval(&self) -> bool {
        self.inner.batches_eval()
    }

    fn eval_batch(&self, points: ArrayView2<f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        self.inner.eval_batch(points)
    }

    fn excluded_modes(&self, x: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        self.inner.excluded_modes(x)
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        if x.len() != v.len() {
            return Err(SaddleError::Shape(
                "minimum mode Hessian product length was refused".into(),
            ));
        }
        let pos = x.to_vec();
        let dir = v.to_vec();
        let mut action = vec![0.0; pos.len()];
        let rc = (self.hvp)(
            self.user,
            pos.len() as i64,
            pos.as_ptr(),
            dir.as_ptr(),
            action.as_mut_ptr(),
        );
        callback_status(rc, "minimum mode Hessian product")?;
        finite_action(&action, "minimum mode Hessian product")?;
        Ok(Some(Array1::from(action)))
    }
}

/// A callback that a handle keeps between calls, with the host's pointer.
struct StoredHvp<F> {
    hvp: F,
    user: *mut c_void,
}

// SAFETY: the host owns the thread safety of its pointer. The handle hands it
// to the callback only on the thread that entered the call.
unsafe impl<F: Send> Send for StoredHvp<F> {}
unsafe impl<F: Sync> Sync for StoredHvp<F> {}

fn store_hvp<F>(
    slot: &mut Option<StoredHvp<F>>,
    hvp: Option<F>,
    user: *mut c_void,
    n_dof: i64,
    n_atoms: i64,
) -> i32 {
    let Some(hvp) = hvp else {
        *slot = None;
        return RGSADDLE_OK;
    };
    let Some(expected) = n_atoms.checked_mul(3) else {
        return RGSADDLE_SHAPE;
    };
    if n_dof != expected {
        return RGSADDLE_SHAPE;
    }
    *slot = Some(StoredHvp { hvp, user });
    RGSADDLE_OK
}

/// The RgsaddleBand.
pub struct RgsaddleBand {
    session: BandSession,
    n_images: i64,
    n_atoms: i64,
    per_image: bool,
    climbing_request: bool,
    hvp: Option<StoredHvp<RgsaddleBandHvpFn>>,
}

/// The RgsaddleMinMode.
pub struct RgsaddleMinMode {
    session: MinModeSession,
    n_atoms: i64,
    hvp: Option<StoredHvp<RgsaddleMinmodeHvpFn>>,
}

fn method_of(v: i32, memory: i64) -> Method {
    match v {
        1 => Method::lbfgs_with_memory(if memory > 0 {
            usize::try_from(memory).unwrap_or(usize::MAX)
        } else {
            20
        }),
        4 => Method::Ode12r,
        _ => Method::fire(FireKind::V2),
    }
}

fn minmode_config_from(cfg: &RgsaddleMinModeConfig) -> Option<MinModeConfig> {
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return None;
    }
    let max_rotations = usize::try_from(cfg.max_rotations).ok()?;
    let krylov_dim = usize::try_from(cfg.krylov_dim).ok()?;
    let default_rotation_angle_tol = MinModeConfig::default().rotation_angle_tol;
    let explicit_rotation_angle = cfg.version.minor >= MINMODE_EXPLICIT_ROTATION_ANGLE_TOL_MINOR
        && (cfg.flags & RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL != 0
            || cfg.rotation_angle_tol != 0.0);
    Some(
        MinModeConfig::default()
            .with_kind(if cfg.kind == 1 {
                MinModeKind::Lanczos
            } else {
                MinModeKind::Dimer
            })
            .with_dr(cfg.dr)
            .with_rotation_tol(cfg.rotation_tol)
            .with_rotation_angle_tol(if cfg.version.minor < 5 {
                0.0
            } else if cfg.version.minor < MINMODE_EXPLICIT_ROTATION_ANGLE_TOL_MINOR
                || explicit_rotation_angle
            {
                cfg.rotation_angle_tol
            } else {
                default_rotation_angle_tol
            })
            .with_difference(if cfg.version.minor >= 5 && cfg.difference == 1 {
                FiniteDifference::Central
            } else {
                FiniteDifference::Forward
            })
            .with_max_rotations(max_rotations)
            .with_krylov_dim(krylov_dim)
            .with_force_tol(cfg.force_tol)
            .with_max_move(cfg.max_move)
            .with_method(method_of(cfg.method, 0))
            .with_seed_curvature(false)
            .with_saddle_check(
                (cfg.version.minor >= SADDLE_INDEX_MINOR).then(SaddleIndexCheck::default),
            ),
    )
}

/// The product of `factors` as a count of doubles. `None` when a factor
/// is negative or does not fit a `usize`, when the product overflows, or
/// when that many doubles pass the `isize::MAX` bytes a slice may span.
pub(crate) fn f64_len(factors: &[i64]) -> Option<usize> {
    let len = factors.iter().try_fold(1usize, |len, &factor| {
        len.checked_mul(usize::try_from(factor).ok()?)
    })?;
    let bytes = len.checked_mul(std::mem::size_of::<f64>())?;
    (bytes <= isize::MAX.unsigned_abs()).then_some(len)
}

fn stamp_report(out: &mut RgsaddleReport) {
    out.version = RgsaddleVersion {
        major: RGSADDLE_ABI_MAJOR,
        minor: RGSADDLE_ABI_MINOR,
    };
    out.flags = 0;
}

pub(crate) fn status_of(err: &SaddleError) -> i32 {
    match err {
        SaddleError::Shape(_) => RGSADDLE_SHAPE,
        SaddleError::Surface(_) => RGSADDLE_SURFACE_FAILED,
        SaddleError::NonFinite(_) => RGSADDLE_NON_FINITE,
        SaddleError::Solver(_) | SaddleError::Singular(_) => RGSADDLE_SOLVER,
        SaddleError::Invalid(_) => RGSADDLE_INVALID_PARAMETER,
        SaddleError::ArtIndexOneLost { .. } => RGSADDLE_SOLVER,
        SaddleError::Stalled(_) => RGSADDLE_STALLED,
        SaddleError::NotEquilibrated { .. } => RGSADDLE_NOT_EQUILIBRATED,
        SaddleError::InsufficientEffectiveSamples { .. } => RGSADDLE_INSUFFICIENT_EFFECTIVE_SAMPLES,
        SaddleError::LandscapeBound { .. } => RGSADDLE_LANDSCAPE_BOUND,
    }
}

#[unsafe(no_mangle)]
/// Packed `(RGSADDLE_ABI_MAJOR << 16) | RGSADDLE_ABI_MINOR` of the linked library.
pub extern "C" fn rgsaddle_abi_version() -> i32 {
    ((RGSADDLE_ABI_MAJOR << 16) | RGSADDLE_ABI_MINOR) as i32
}

/// # Safety
/// `out` must be a valid pointer to an `rgsaddle_version_t` or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_abi_stamp(out: *mut RgsaddleVersion) -> i32 {
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    unsafe {
        (*out).major = RGSADDLE_ABI_MAJOR;
        (*out).minor = RGSADDLE_ABI_MINOR;
    }
    RGSADDLE_OK
}

#[unsafe(no_mangle)]
/// Static NUL-terminated symbolic name for an `rgsaddle_status_t` code (`"UNKNOWN"` if unrecognised).
pub extern "C" fn rgsaddle_status_name(status: i32) -> *const c_char {
    let s: &'static str = match status {
        RGSADDLE_OK => "OK\0",
        RGSADDLE_NULL_SESSION => "NULL_SESSION\0",
        RGSADDLE_NULL_BAND => "NULL_BAND\0",
        RGSADDLE_NULL_SURFACE => "NULL_SURFACE\0",
        RGSADDLE_NULL_REPORT => "NULL_REPORT\0",
        RGSADDLE_SHAPE => "SHAPE\0",
        RGSADDLE_SURFACE_FAILED => "SURFACE_FAILED\0",
        RGSADDLE_NON_FINITE => "NON_FINITE\0",
        RGSADDLE_SOLVER => "SOLVER\0",
        RGSADDLE_ABI_MISMATCH => "ABI_MISMATCH\0",
        RGSADDLE_ALLOC => "ALLOC\0",
        RGSADDLE_INVALID_PARAMETER => "INVALID_PARAMETER\0",
        RGSADDLE_NO_EVALUATION => "NO_EVALUATION\0",
        RGSADDLE_STALLED => "STALLED\0",
        RGSADDLE_NOT_EQUILIBRATED => "NOT_EQUILIBRATED\0",
        RGSADDLE_INSUFFICIENT_EFFECTIVE_SAMPLES => "INSUFFICIENT_EFFECTIVE_SAMPLES\0",
        RGSADDLE_NOT_CONVERGED => "NOT_CONVERGED\0",
        RGSADDLE_LANDSCAPE_BOUND => "LANDSCAPE_BOUND\0",
        _ => "UNKNOWN\0",
    };
    s.as_ptr() as *const c_char
}

/// Open a band over `n_images` rows of `3 * n_atoms` positions.
/// NULL when the config or the shape is refused.
///
/// # Safety
/// `config` and `positions` must be valid for the declared shape.
///
/// # Examples
///
/// The C loop from Rust: a nudged elastic band on the double well
/// `(x² − 1)² + 2y² + 2z²`, one atom, seven images bowed off the axis.
/// The callback fills every row the request carries.
///
/// ```
/// use std::ffi::c_void;
/// use rgsaddle::capi::*;
///
/// extern "C" fn double_well(_user: *mut c_void, req: *mut RgsaddleSurfaceRequest) -> i32 {
///     let req = unsafe { &mut *req };
///     let n_images = if req.flags & RGSADDLE_REQ_ONE_IMAGE != 0 { 1 } else { req.n_images };
///     let rows = usize::try_from(n_images).ok();
///     let dof = usize::try_from(req.n_atoms).ok().and_then(|n| n.checked_mul(3));
///     let (Some(rows), Some(dof)) = (rows, dof) else {
///         return RGSADDLE_SHAPE;
///     };
///     let x = unsafe { std::slice::from_raw_parts(req.positions, rows * dof) };
///     let e = unsafe { std::slice::from_raw_parts_mut(req.energies, rows) };
///     let g = unsafe { std::slice::from_raw_parts_mut(req.gradients, rows * dof) };
///     for i in 0..rows {
///         let r = &x[i * dof..(i + 1) * dof];
///         e[i] = (r[0] * r[0] - 1.0).powi(2) + 2.0 * r[1] * r[1] + 2.0 * r[2] * r[2];
///         g[i * dof..(i + 1) * dof]
///             .copy_from_slice(&[4.0 * r[0] * (r[0] * r[0] - 1.0), 4.0 * r[1], 4.0 * r[2]]);
///     }
///     0
/// }
///
/// let config = RgsaddleBandConfig {
///     version: RgsaddleVersion { major: RGSADDLE_ABI_MAJOR, minor: RGSADDLE_ABI_MINOR },
///     flags: 0,
///     tangent: 1,    // RGSADDLE_TANGENT_IMPROVED
///     spring: 0,     // RGSADDLE_SPRING_UNIFORM
///     projection: 1, // RGSADDLE_PROJECTION_NEB
///     method: 0,     // RGSADDLE_METHOD_FIRE
///     spring_k: 5.0,
///     spring_ks: std::ptr::null(),
///     ci_trigger_factor: 0.5,
///     ci_trigger_force: 0.0,
///     cell: std::ptr::null(),
///     force_tol: 1e-3,
///     max_move: 0.1,
///     memory: 0,
/// };
/// let mut positions = Vec::new();
/// for i in 0..7 {
///     let t = i as f64 / 6.0;
///     positions.extend([2.0 * t - 1.0, 0.3 * (std::f64::consts::PI * t).sin(), 0.0]);
/// }
/// let band = unsafe { rgsaddle_band_create(&config, 7, 1, positions.as_ptr()) };
/// assert!(!band.is_null());
/// let mut out = std::mem::MaybeUninit::<RgsaddleReport>::uninit();
/// let report = loop {
///     let user = std::ptr::null_mut();
///     let rc = unsafe { rgsaddle_band_step(band, Some(double_well), user, out.as_mut_ptr()) };
///     assert_eq!(rc, RGSADDLE_OK);
///     let report = unsafe { out.assume_init_ref() };
///     if report.status == 1 || report.iteration >= 2000 {
///         break report;
///     }
/// };
/// assert_eq!(report.status, 1);
/// unsafe { rgsaddle_band_positions(band, positions.as_mut_ptr()) };
/// let ci = usize::try_from(report.ci_index).unwrap();
/// assert!(positions[3 * ci..3 * ci + 3].iter().all(|c| c.abs() < 1e-2));
/// unsafe { rgsaddle_band_free(band) };
/// ```
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_create(
    config: *const RgsaddleBandConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
) -> *mut RgsaddleBand {
    unsafe { band_from_parts(config, n_images, n_atoms, positions, None) }
}

/// # Safety
/// `cells` holds `n_images * 9` row-major lattice entries. The other
/// pointers follow [`rgsaddle_band_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_create_solid(
    config: *const RgsaddleBandConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    cells: *const f64,
    pressure: f64,
    weight: f64,
) -> *mut RgsaddleBand {
    if cells.is_null() || n_images < 3 {
        return std::ptr::null_mut();
    }
    let Some(cell_len) = f64_len(&[n_images, 9]) else {
        return std::ptr::null_mut();
    };
    let raw = unsafe { slice::from_raw_parts(cells, cell_len) };
    let mut parsed = Vec::with_capacity(cell_len / 9);
    for image in 0..cell_len / 9 {
        let c = &raw[image * 9..image * 9 + 9];
        parsed.push(Cell([
            [c[0], c[1], c[2]],
            [c[3], c[4], c[5]],
            [c[6], c[7], c[8]],
        ]));
    }
    unsafe {
        band_from_parts(
            config,
            n_images,
            n_atoms,
            positions,
            Some(
                SolidState::new(parsed)
                    .with_pressure(pressure)
                    .with_weight(weight),
            ),
        )
    }
}

pub(super) struct ParsedBand {
    pub config: BandConfig,
    pub per_image: bool,
    pub method: i32,
}

/// # Safety
/// `spring_ks` and `cell`, when non-null, must point at the lengths
/// the band config documents.
pub(super) unsafe fn parse_band_config(
    cfg: &RgsaddleBandConfig,
    n_images: i64,
    dof: usize,
    solid: Option<SolidState>,
) -> Option<ParsedBand> {
    if cfg.version.major != RGSADDLE_ABI_MAJOR || n_images < 3 || dof == 0 {
        return None;
    }
    let spring = match cfg.spring {
        1 => {
            if cfg.spring_ks.is_null() {
                return None;
            }
            let ks_len = f64_len(&[n_images - 1])?;
            let ks = unsafe { slice::from_raw_parts(cfg.spring_ks, ks_len) };
            SpringKind::Weighted { ks: ks.to_vec() }
        }
        2 => SpringKind::OnsagerMachlupLive { k: cfg.spring_k },
        _ => SpringKind::Uniform { k: cfg.spring_k },
    };
    let cell = if cfg.cell.is_null() {
        None
    } else {
        let c = unsafe { slice::from_raw_parts(cfg.cell, 9) };
        Some(Cell([
            [c[0], c[1], c[2]],
            [c[3], c[4], c[5]],
            [c[6], c[7], c[8]],
        ]))
    };
    Some(ParsedBand {
        config: BandConfig::default()
            .with_tangent(match cfg.tangent {
                0 => TangentKind::Simple,
                2 if cfg.version.minor >= SPLINE_TANGENT_MINOR => TangentKind::Spline,
                _ => TangentKind::Improved,
            })
            .with_spring(spring)
            .with_projection(match cfg.projection {
                0 => ProjectionKind::PlainElasticBand,
                2 => ProjectionKind::DoublyNudged,
                _ => ProjectionKind::Neb,
            })
            .with_climbing(
                (cfg.ci_trigger_factor > 0.0 || cfg.flags & RGSADDLE_BAND_CI_AFTER != 0).then_some(
                    CiConfig::default()
                        .with_trigger_factor(cfg.ci_trigger_factor)
                        .with_trigger_force(cfg.ci_trigger_force),
                ),
            )
            .with_cell(cell)
            .with_force_tol(cfg.force_tol)
            .with_max_move(cfg.max_move)
            .with_remove_translation(cfg.flags & RGSADDLE_BAND_KEEP_TRANSLATION == 0)
            .with_method(method_of(cfg.method, cfg.memory))
            .with_solid(solid)
            .with_quickmin(cfg.method == 3)
            .with_quickmin_options(rgmin::QuickMinOptions::rgmin())
            .with_time_step(1.0)
            .with_autoneb(None)
            .with_min_mode(
                (cfg.flags & RGSADDLE_BAND_NO_MIN_MODE == 0)
                    .then(crate::band::MinModeRefine::default),
            )
            // Installed after creation through rgsaddle_band_set_exp_precon.
            .with_exp_precon(None)
            .with_zoom(None)
            .with_saddle_check(
                (cfg.version.minor >= SADDLE_INDEX_MINOR).then(SaddleIndexCheck::default),
            )
            .with_string(string_config(cfg)),
        per_image: cfg.flags & RGSADDLE_BAND_PER_IMAGE != 0,
        method: cfg.method,
    })
}

unsafe fn band_from_parts(
    config: *const RgsaddleBandConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    solid: Option<SolidState>,
) -> *mut RgsaddleBand {
    if config.is_null() || positions.is_null() || n_images < 3 || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let (Some(dof), Some(total)) = (f64_len(&[3, n_atoms]), f64_len(&[n_images, 3, n_atoms]))
    else {
        return std::ptr::null_mut();
    };
    let flat = unsafe { slice::from_raw_parts(positions, total) };
    let initial = match Array2::from_shape_vec((total / dof, dof), flat.to_vec()) {
        Ok(a) => a,
        Err(_) => return std::ptr::null_mut(),
    };
    let Some(parsed) = (unsafe { parse_band_config(cfg, n_images, dof, solid) }) else {
        return std::ptr::null_mut();
    };
    open_band(cfg, n_images, n_atoms, parsed, initial)
}

/// Build the session after the checks in [`band_from_parts`].
#[cfg(not(kani))]
fn open_band(
    cfg: &RgsaddleBandConfig,
    n_images: i64,
    n_atoms: i64,
    parsed: ParsedBand,
    initial: Array2<f64>,
) -> *mut RgsaddleBand {
    let per_image = parsed.per_image;
    let climbing_request = cfg.version.minor >= 22;
    let method = parsed.method;
    match BandSession::new(parsed.config, initial) {
        Ok(mut session) => {
            if method == 2
                && session
                    .set_rtr(Some(
                        crate::rtr::RtrConfig::default()
                            .with_radius_max(cfg.max_move * ((n_images - 2) as f64).sqrt())
                            .with_reparametrization(rtr_reparametrization(cfg)),
                    ))
                    .is_err()
            {
                return std::ptr::null_mut();
            }
            Box::into_raw(Box::new(RgsaddleBand {
                session,
                n_images,
                n_atoms,
                per_image,
                climbing_request,
                hvp: None,
            }))
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// The checks in [`band_from_parts`] are the Kani contract. The session
/// reads thread locals with a destructor in `minimage` and `linkcell`.
/// The standard library reaches `catch_unwind` for them, which this
/// verifier cannot lower. The panic makes the proof fail if a rejected
/// input gets this far.
#[cfg(kani)]
fn open_band(
    _cfg: &RgsaddleBandConfig,
    _n_images: i64,
    _n_atoms: i64,
    _parsed: ParsedBand,
    _initial: Array2<f64>,
) -> *mut RgsaddleBand {
    unreachable!("a rejected input reached the band session")
}

struct GivenBand {
    energies: Array1<f64>,
    gradients: Array2<f64>,
}

impl BandSurface for GivenBand {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        if positions.nrows() != self.energies.len() || gradients.dim() != self.gradients.dim() {
            return Err(SaddleError::Shape(
                "projection storage does not match the band".into(),
            ));
        }
        energies.assign(&self.energies);
        gradients.assign(&self.gradients);
        Ok(())
    }
}

/// A C fixed-atom mask, one byte per atom, as booleans; `None` when
/// a byte is neither 0 nor 1.
///
/// # Safety
/// `mask` addresses `n_atoms` bytes and `n_atoms` is positive.
pub(super) unsafe fn fixed_mask(mask: *const u8, n_atoms: i64) -> Option<Vec<bool>> {
    let len = usize::try_from(n_atoms)
        .ok()
        .filter(|&len| len <= isize::MAX.unsigned_abs())?;
    let raw = unsafe { slice::from_raw_parts(mask, len) };
    raw.iter()
        .map(|&v| match v {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        })
        .collect()
}

/// # Safety
/// `config`, the input pointers and `forces` must address the lengths
/// the header documents. `ci_index` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_project(
    config: *const RgsaddleBandConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    energies: *const f64,
    gradients: *const f64,
    forces: *mut f64,
    ci_index: *mut i64,
) -> i32 {
    unsafe {
        project_band(
            config, n_images, n_atoms, positions, energies, gradients, None, forces, ci_index,
        )
    }
}

/// [`rgsaddle_band_project`] with a per-atom fixed mask (ABI minor
/// 39): `fixed` is null or `n_atoms` bytes, 1 for a fixed atom.
///
/// # Safety
/// As [`rgsaddle_band_project`]; `fixed` is null or addresses
/// `n_atoms` bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsaddle_band_project_fixed(
    config: *const RgsaddleBandConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    energies: *const f64,
    gradients: *const f64,
    fixed: *const u8,
    forces: *mut f64,
    ci_index: *mut i64,
) -> i32 {
    let mask = (!fixed.is_null()).then_some(fixed);
    unsafe {
        project_band(
            config, n_images, n_atoms, positions, energies, gradients, mask, forces, ci_index,
        )
    }
}

/// # Safety
/// As [`rgsaddle_band_project_fixed`].
#[allow(clippy::too_many_arguments)]
unsafe fn project_band(
    config: *const RgsaddleBandConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    energies: *const f64,
    gradients: *const f64,
    fixed: Option<*const u8>,
    forces: *mut f64,
    ci_index: *mut i64,
) -> i32 {
    if config.is_null()
        || positions.is_null()
        || energies.is_null()
        || gradients.is_null()
        || forces.is_null()
        || n_images < 3
        || n_atoms < 1
    {
        return RGSADDLE_SHAPE;
    }
    let cfg = unsafe { &*config };
    let (Some(dof), Some(total)) = (f64_len(&[3, n_atoms]), f64_len(&[n_images, 3, n_atoms]))
    else {
        return RGSADDLE_SHAPE;
    };
    let rows = total / dof;
    let Some(mut parsed) = (unsafe { parse_band_config(cfg, n_images, dof, None) }) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    if let Some(fixed) = fixed {
        let Some(mask) = (unsafe { fixed_mask(fixed, n_atoms) }) else {
            return RGSADDLE_INVALID_PARAMETER;
        };
        parsed.config.fixed_atoms = mask;
    }
    let pos = match Array2::from_shape_vec(
        (rows, dof),
        unsafe { slice::from_raw_parts(positions, total) }.to_vec(),
    ) {
        Ok(a) => a,
        Err(_) => return RGSADDLE_SHAPE,
    };
    let energy = Array1::from(unsafe { slice::from_raw_parts(energies, rows) }.to_vec());
    let gradient = match Array2::from_shape_vec(
        (rows, dof),
        unsafe { slice::from_raw_parts(gradients, total) }.to_vec(),
    ) {
        Ok(a) => a,
        Err(_) => return RGSADDLE_SHAPE,
    };
    let ci = if parsed.config.climbing.is_some() {
        match crate::climbing_image(&parsed.config, pos.view(), energy.view(), gradient.view()) {
            Ok(index) => index,
            Err(err) => return status_of(&err),
        }
    } else {
        None
    };
    let given = GivenBand {
        energies: energy,
        gradients: gradient,
    };
    match crate::band_forces(&parsed.config, &given, pos.view(), ci) {
        Ok(projected) => {
            let out = unsafe { slice::from_raw_parts_mut(forces, total) };
            out.fill(0.0);
            for i in 1..rows - 1 {
                let start = (i - 1) * dof;
                for c in 0..dof {
                    out[i * dof + c] = projected.force[start + c];
                }
            }
            if !ci_index.is_null() {
                unsafe {
                    *ci_index = ci.map(|i| i as i64).unwrap_or(-1);
                }
            }
            RGSADDLE_OK
        }
        Err(err) => status_of(&err),
    }
}

/// ASE 3.29 DyNEB mask. See [`rgsaddle_dyneb_mask`] in the C header.
/// A non-finite position, energy, force, `fmax` or `scale_fmax` is
/// [`RGSADDLE_NON_FINITE`].
///
/// # Safety
/// `positions`, `energies` and `forces` address `n_images * 3 * n_atoms`
/// doubles. `frozen`, when non-null, addresses `n_images` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_dyneb_mask(
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    energies: *const f64,
    forces: *mut f64,
    fmax: f64,
    scale_fmax: f64,
    frozen: *mut u8,
) -> i32 {
    if positions.is_null() || energies.is_null() || forces.is_null() || n_images < 3 || n_atoms < 1
    {
        return RGSADDLE_SHAPE;
    }
    let (Some(dof), Some(total)) = (f64_len(&[3, n_atoms]), f64_len(&[n_images, 3, n_atoms]))
    else {
        return RGSADDLE_SHAPE;
    };
    let rows = total / dof;
    let pos = unsafe { slice::from_raw_parts(positions, total) };
    let energy = unsafe { slice::from_raw_parts(energies, rows) };
    let force = unsafe { slice::from_raw_parts_mut(forces, total) };
    if !pos.iter().all(|v| v.is_finite())
        || !energy.iter().all(|v| v.is_finite())
        || !force.iter().all(|v| v.is_finite())
    {
        return RGSADDLE_NON_FINITE;
    }
    let Ok(interior_pos) = Array2::from_shape_vec((rows - 2, dof), pos[dof..total - dof].to_vec())
    else {
        return RGSADDLE_SHAPE;
    };
    let Ok(mut force_rows) =
        Array2::from_shape_vec((rows - 2, dof), force[dof..total - dof].to_vec())
    else {
        return RGSADDLE_SHAPE;
    };
    let interior_e = Array1::from(energy[1..rows - 1].to_vec());
    let spec = crate::DynamicNeb::default()
        .with_fmax(fmax)
        .with_scale_fmax(scale_fmax);
    let mask = match crate::band::dynamic_mask(
        interior_pos.view(),
        interior_e.view(),
        &mut force_rows,
        spec,
    ) {
        Ok(mask) => mask,
        Err(err) => return status_of(&err),
    };
    for (i, row) in force_rows.outer_iter().enumerate() {
        let start = (i + 1) * dof;
        for (c, value) in row.iter().enumerate() {
            force[start + c] = *value;
        }
    }
    if !frozen.is_null() {
        let flags = unsafe { slice::from_raw_parts_mut(frozen, rows) };
        flags[0] = 1;
        flags[rows - 1] = 1;
        for (i, image) in mask.iter().enumerate() {
            flags[i + 1] = u8::from(image.frozen);
        }
    }
    RGSADDLE_OK
}

/// # Safety
/// `band` and `out` must be valid; `surface` is called with `user`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_step(
    band: *mut RgsaddleBand,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let band = unsafe { &mut *band };
    let cs = CSurface {
        f,
        user,
        n_atoms: band.n_atoms,
        n_images: band.n_images,
        per_image: band.per_image,
        climbing_request: band.climbing_request,
        rows: Default::default(),
    };
    let stepped = if let Some(stored) = &band.hvp {
        let wrapped = BandHvp {
            inner: &cs,
            hvp: stored.hvp,
            user: stored.user,
        };
        band.session.step(&wrapped)
    } else {
        band.session.step(&cs)
    };
    match stepped {
        Ok(report) => {
            let out = unsafe { &mut *out };
            stamp_report(out);
            out.status = if report.status == BandStatus::Converged {
                1
            } else {
                0
            };
            out.evaluations = i32::try_from(report.surface_rows).unwrap_or(i32::MAX);
            out.max_force = report.max_force;
            out.ci_index = report.ci_index.map(|i| i as i64).unwrap_or(-1);
            out.iteration = report.iteration as i64;
            out.curvature = report.curvature.unwrap_or(0.0);
            out.rotations = 0;
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// xtsci name of [`rgsaddle_band_step`].
///
/// # Safety
/// Same contract as [`rgsaddle_band_step`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xts_band_step(
    band: *mut RgsaddleBand,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    unsafe { rgsaddle_band_step(band, surface, user, out) }
}

/// # Safety
/// `out` must hold `n_images * 3 * n_atoms` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_positions(band: *const RgsaddleBand, out: *mut f64) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let band = unsafe { &*band };
    let pos = band.session.positions();
    let Some(total) = f64_len(&[band.n_images, 3, band.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    unsafe { write_doubles(out, total, pos.iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `positions` must hold `n_images * 3 * n_atoms` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_positions(
    band: *mut RgsaddleBand,
    positions: *const f64,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    if positions.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let band = unsafe { &mut *band };
    let (Some(dof), Some(total)) = (
        f64_len(&[3, band.n_atoms]),
        f64_len(&[band.n_images, 3, band.n_atoms]),
    ) else {
        return RGSADDLE_SHAPE;
    };
    let flat = unsafe { slice::from_raw_parts(positions, total) };
    let arr = match Array2::from_shape_vec((total / dof, dof), flat.to_vec()) {
        Ok(a) => a,
        Err(_) => return RGSADDLE_SHAPE,
    };
    match band.session.set_positions(arr) {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `band` must be a live session pointer or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_reset(band: *mut RgsaddleBand) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    unsafe { (*band).session.reset() };
    RGSADDLE_OK
}

/// # Safety
/// `band` must be a live session pointer or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_restart(band: *mut RgsaddleBand) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    unsafe { (*band).session.restart() };
    RGSADDLE_OK
}

/// # Safety
/// Each non-NULL output must hold its documented length:
/// `energies` n_images, `gradients` n_images * 3 * n_atoms,
/// `projected` (n_images - 2) * 3 * n_atoms.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_evaluation(
    band: *const RgsaddleBand,
    energies: *mut f64,
    gradients: *mut f64,
    projected: *mut f64,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let band = unsafe { &*band };
    let Some(eval) = band.session.evaluation() else {
        return RGSADDLE_NO_EVALUATION;
    };
    let copy = |dst: *mut f64, src: &mut dyn Iterator<Item = f64>, len: usize| {
        if !dst.is_null() {
            let out = unsafe { slice::from_raw_parts_mut(dst, len) };
            for (o, v) in out.iter_mut().zip(src) {
                *o = v;
            }
        }
    };
    copy(
        energies,
        &mut eval.energies.iter().copied(),
        eval.energies.len(),
    );
    copy(
        gradients,
        &mut eval.gradients.iter().copied(),
        eval.gradients.len(),
    );
    copy(
        projected,
        &mut eval.projected.iter().copied(),
        eval.projected.len(),
    );
    RGSADDLE_OK
}

/// Register an optional analytic Hessian vector product on a band.
///
/// `n_dof` is `3 * n_atoms`. A null `hvp` clears the callback and
/// restores finite differences. A different length returns
/// [`RGSADDLE_SHAPE`] and leaves the stored callback unchanged.
///
/// # Safety
/// `band` is a live session or null. `hvp` and `user` stay valid until
/// replaced, cleared, or the session is freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_hvp(
    band: *mut RgsaddleBand,
    hvp: Option<RgsaddleBandHvpFn>,
    user: *mut c_void,
    n_dof: i64,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let band = unsafe { &mut *band };
    store_hvp(&mut band.hvp, hvp, user, n_dof, band.n_atoms)
}

/// # Safety
/// `band` must come from [`rgsaddle_band_create`] and be freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_free(band: *mut RgsaddleBand) {
    if !band.is_null() {
        drop(unsafe { Box::from_raw(band) });
    }
}

/// Open a minimum-mode search at `position` with the mode guess
/// `mode`. NULL when the config or the shape is refused.
///
/// # Safety
/// `config`, `position`, and `mode` must be valid for `3 * n_atoms`.
///
/// # Examples
///
/// A dimer search from C, written in Rust: the double well
/// `(x² − 1)² + 2y² + 2z²`, one atom, started off the saddle at the
/// origin. The callback gets one geometry per request.
///
/// ```
/// use std::ffi::c_void;
/// use rgsaddle::capi::*;
///
/// extern "C" fn double_well(_user: *mut c_void, req: *mut RgsaddleSurfaceRequest) -> i32 {
///     let req = unsafe { &mut *req };
///     let r = unsafe { std::slice::from_raw_parts(req.positions, 3) };
///     unsafe {
///         *req.energies = (r[0] * r[0] - 1.0).powi(2) + 2.0 * r[1] * r[1] + 2.0 * r[2] * r[2];
///         std::slice::from_raw_parts_mut(req.gradients, 3)
///             .copy_from_slice(&[4.0 * r[0] * (r[0] * r[0] - 1.0), 4.0 * r[1], 4.0 * r[2]]);
///     }
///     0
/// }
///
/// let config = RgsaddleMinModeConfig {
///     version: RgsaddleVersion { major: RGSADDLE_ABI_MAJOR, minor: RGSADDLE_ABI_MINOR },
///     flags: 0,
///     kind: 0,   // RGSADDLE_MINMODE_DIMER
///     method: 0, // RGSADDLE_METHOD_FIRE
///     dr: 1e-3,
///     rotation_tol: 1e-4,
///     max_rotations: 20,
///     krylov_dim: 12,
///     force_tol: 1e-4,
///     max_move: 0.1,
///     rotation_angle_tol: 5f64.to_radians(),
///     difference: 0, // forward
///     reserved: 0,
/// };
/// let (start, guess) = ([0.3, 0.1, 0.0], [1.0, 0.5, 0.0]);
/// let session = unsafe { rgsaddle_minmode_create(&config, 1, start.as_ptr(), guess.as_ptr()) };
/// assert!(!session.is_null());
/// let mut out = std::mem::MaybeUninit::<RgsaddleReport>::uninit();
/// let report = loop {
///     let user = std::ptr::null_mut();
///     let rc = unsafe { rgsaddle_minmode_step(session, Some(double_well), user, out.as_mut_ptr()) };
///     assert_eq!(rc, RGSADDLE_OK);
///     let report = unsafe { out.assume_init_ref() };
///     if report.status == 1 || report.iteration >= 500 {
///         break report;
///     }
/// };
/// assert_eq!(report.status, 1);
/// assert!(report.curvature < 0.0);
/// let mut saddle = [0.0; 3];
/// unsafe { rgsaddle_minmode_position(session, saddle.as_mut_ptr()) };
/// assert!(saddle.iter().all(|c| c.abs() < 1e-3));
/// unsafe { rgsaddle_minmode_free(session) };
/// ```
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_create(
    config: *const RgsaddleMinModeConfig,
    n_atoms: i64,
    position: *const f64,
    mode: *const f64,
) -> *mut RgsaddleMinMode {
    if config.is_null() || position.is_null() || mode.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(mode, dof) }.to_vec());
    if cfg.method == 3 || cfg.method == 4 {
        return std::ptr::null_mut();
    }
    let Some(mm_config) = minmode_config_from(cfg) else {
        return std::ptr::null_mut();
    };
    match MinModeSession::new(mm_config, x, m) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleMinMode {
            session,
            n_atoms,
            hvp: None,
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `session` and `out` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_step(
    session: *mut RgsaddleMinMode,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let session = unsafe { &mut *session };
    let cs = CSurface::point(f, user, session.n_atoms);
    let stepped = if let Some(stored) = &session.hvp {
        let wrapped = PointHvp {
            inner: &cs,
            hvp: stored.hvp,
            user: stored.user,
        };
        session.session.step(&wrapped)
    } else {
        session.session.step(&cs)
    };
    match stepped {
        Ok(report) => {
            let out = unsafe { &mut *out };
            stamp_report(out);
            out.status = if report.status == MinModeStatus::Converged {
                1
            } else {
                0
            };
            out.evaluations = i32::try_from(report.evaluations).unwrap_or(i32::MAX);
            out.max_force = report.max_force;
            out.ci_index = -1;
            out.iteration = report.iteration as i64;
            out.curvature = report.curvature;
            out.rotations = report.rotations as i64;
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `session` and `out` must be valid; `surface` is called with `user`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_estimate(
    session: *mut RgsaddleMinMode,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let session = unsafe { &mut *session };
    let cs = CSurface::point(f, user, session.n_atoms);
    let estimated = if let Some(stored) = &session.hvp {
        let wrapped = PointHvp {
            inner: &cs,
            hvp: stored.hvp,
            user: stored.user,
        };
        session.session.push_estimate(&wrapped)
    } else {
        session.session.push_estimate(&cs)
    };
    match estimated {
        Ok(est) => {
            let out = unsafe { &mut *out };
            stamp_report(out);
            out.status = 0;
            out.evaluations = i32::try_from(est.evaluations).unwrap_or(i32::MAX);
            out.max_force = f64::NAN;
            out.ci_index = -1;
            out.iteration = 0;
            out.curvature = est.curvature;
            out.rotations = est.rotations as i64;
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// Register an optional analytic Hessian vector product on a minimum mode session.
///
/// `n_dof` is `3 * n_atoms`. A null `hvp` clears the callback and
/// restores gradient finite differences. A different length returns
/// [`RGSADDLE_SHAPE`] and leaves the stored callback unchanged.
///
/// # Safety
/// `session` is a live session or null. `hvp` and `user` stay valid
/// until replaced, cleared, or the session is freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_set_hvp(
    session: *mut RgsaddleMinMode,
    hvp: Option<RgsaddleMinmodeHvpFn>,
    user: *mut c_void,
    n_dof: i64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let session = unsafe { &mut *session };
    store_hvp(&mut session.hvp, hvp, user, n_dof, session.n_atoms)
}

/// xtsci name of [`rgsaddle_minmode_estimate`].
///
/// # Safety
/// Same contract as [`rgsaddle_minmode_estimate`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xts_minmode_estimate(
    session: *mut RgsaddleMinMode,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    unsafe { rgsaddle_minmode_estimate(session, surface, user, out) }
}

/// # Safety
/// `position` must hold `3 * n_atoms` doubles; `gradient` is NULL or
/// holds `3 * n_atoms` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_set_position(
    session: *mut RgsaddleMinMode,
    position: *const f64,
    gradient: *const f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if position.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &mut *session };
    let Some(dof) = f64_len(&[3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let g = (!gradient.is_null())
        .then(|| Array1::from(unsafe { slice::from_raw_parts(gradient, dof) }.to_vec()));
    match session.session.set_position(x, g) {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `mode` must hold `3 * n_atoms` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_set_mode(
    session: *mut RgsaddleMinMode,
    mode: *const f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if mode.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &mut *session };
    let Some(dof) = f64_len(&[3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let m = Array1::from(unsafe { slice::from_raw_parts(mode, dof) }.to_vec());
    match session.session.set_mode(m) {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `out` must hold `3 * n_atoms` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_position(
    session: *const RgsaddleMinMode,
    out: *mut f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &*session };
    let Some(dof) = f64_len(&[3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    unsafe { write_doubles(out, dof, session.session.position().iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `out` must hold `3 * n_atoms` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_mode(
    session: *const RgsaddleMinMode,
    out: *mut f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &*session };
    let Some(dof) = f64_len(&[3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    unsafe { write_doubles(out, dof, session.session.mode().iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `session` must be a live pointer or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_reset(session: *mut RgsaddleMinMode) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    unsafe { (*session).session.reset() };
    RGSADDLE_OK
}

/// # Safety
/// `session` must come from [`rgsaddle_minmode_create`], freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_free(session: *mut RgsaddleMinMode) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}

#[repr(C)]
/// The RgsaddleIndex1Config.
pub struct RgsaddleIndex1Config {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// The update.
    pub update: i32,
    /// Estimated lowest-curvature direction. A stored mode is normalized.
    pub mode: i32,
    /// The trust radius.
    pub trust_radius: f64,
    /// The search stops when the largest absolute force component falls under this value, in the host's force units.
    pub force_tol: f64,
    /// The fd dr.
    pub fd_dr: f64,
}

/// The RgsaddleIndex1.
pub struct RgsaddleIndex1 {
    session: Index1Session,
    n_atoms: i64,
}

fn nichols_mode(mode: i32) -> Option<NicholsMode> {
    match mode {
        0 => Some(NicholsMode::Minimize),
        1 => Some(NicholsMode::Index1),
        _ => None,
    }
}

/// # Safety
/// `gradient`, `evals`, and `evecs` are readable. `evecs` holds
/// `n * nmode` doubles, row-major, eigenvector `k` in column `k`.
/// `masses` is `n` doubles or NULL for unit mass. `displacement`
/// holds `n` doubles.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_nichols_step(
    n: i64,
    nmode: i64,
    gradient: *const f64,
    evals: *const f64,
    evecs: *const f64,
    masses: *const f64,
    trust_radius: f64,
    mode: i32,
    displacement: *mut f64,
) -> i32 {
    if n < 1
        || nmode < 1
        || gradient.is_null()
        || evals.is_null()
        || evecs.is_null()
        || displacement.is_null()
    {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Some(mode) = nichols_mode(mode) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let (Some(n), Some(nmode), Some(_)) = (f64_len(&[n]), f64_len(&[nmode]), f64_len(&[n, nmode]))
    else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let g = Array1::from(unsafe { slice::from_raw_parts(gradient, n) }.to_vec());
    let ev = Array1::from(unsafe { slice::from_raw_parts(evals, nmode) }.to_vec());
    let vectors = unsafe { slice::from_raw_parts(evecs, n * nmode) }.to_vec();
    let vectors = match Array2::from_shape_vec((n, nmode), vectors) {
        Ok(m) => m,
        Err(_) => return RGSADDLE_SHAPE,
    };
    let mass = if masses.is_null() {
        None
    } else {
        Some(Array1::from(
            unsafe { slice::from_raw_parts(masses, n) }.to_vec(),
        ))
    };
    match nichols_step(
        g.view(),
        ev.view(),
        vectors.view(),
        mass.as_ref().map(|m| m.view()),
        trust_radius,
        mode,
    ) {
        Ok(dx) => {
            unsafe { write_doubles(displacement, n, dx.iter().copied()) };
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `gradient` holds `n` doubles. `hessian` holds `n * n` row-major
/// doubles, the Cartesian energy Hessian. `masses` holds `n` doubles
/// or is NULL for unit mass. `displacement` holds `n` doubles.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_prfo_step(
    n: i64,
    gradient: *const f64,
    hessian: *const f64,
    masses: *const f64,
    trust_radius: f64,
    mode: i32,
    displacement: *mut f64,
) -> i32 {
    if n < 1 || gradient.is_null() || hessian.is_null() || displacement.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let kind = match mode {
        0 => PrfoKind::Minimize,
        1 => PrfoKind::Index1,
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    let (Some(len), Some(n)) = (f64_len(&[n, n]), f64_len(&[n])) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let g = Array1::from(unsafe { slice::from_raw_parts(gradient, n) }.to_vec());
    let raw = unsafe { slice::from_raw_parts(hessian, len) }.to_vec();
    let h = match Array2::from_shape_vec((n, n), raw) {
        Ok(m) => m,
        Err(_) => return RGSADDLE_SHAPE,
    };
    let mass = if masses.is_null() {
        None
    } else {
        Some(Array1::from(
            unsafe { slice::from_raw_parts(masses, n) }.to_vec(),
        ))
    };
    match restricted_prfo_displacement(
        h.view(),
        g.view(),
        mass.as_ref().map(|m| m.view()),
        trust_radius,
        kind,
    ) {
        Ok(dx) => {
            unsafe { write_doubles(displacement, n, dx.iter().copied()) };
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `step` and `dgradient` hold `n` doubles. `hessian` holds `n * n`
/// row-major doubles and is updated in place.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_hessian_powell(
    n: i64,
    step: *const f64,
    dgradient: *const f64,
    hessian: *mut f64,
) -> i32 {
    hessian_update(n, step, dgradient, hessian, true)
}

/// # Safety
/// Same layout as [`rgsaddle_hessian_powell`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_hessian_bofill(
    n: i64,
    step: *const f64,
    dgradient: *const f64,
    hessian: *mut f64,
) -> i32 {
    hessian_update(n, step, dgradient, hessian, false)
}

fn hessian_update(
    n: i64,
    step: *const f64,
    dgradient: *const f64,
    hessian: *mut f64,
    powell: bool,
) -> i32 {
    if n < 1 || step.is_null() || dgradient.is_null() || hessian.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let (Some(len), Some(n)) = (f64_len(&[n, n]), f64_len(&[n])) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let s = Array1::from(unsafe { slice::from_raw_parts(step, n) }.to_vec());
    let y = Array1::from(unsafe { slice::from_raw_parts(dgradient, n) }.to_vec());
    let raw = unsafe { slice::from_raw_parts(hessian, len) }.to_vec();
    let mut h = match Array2::from_shape_vec((n, n), raw) {
        Ok(m) => m,
        Err(_) => return RGSADDLE_SHAPE,
    };
    let result = if powell {
        powell_update(&mut h, s.view(), y.view())
    } else {
        bofill_update(&mut h, s.view(), y.view())
    };
    match result {
        Ok(()) => {
            unsafe { write_doubles(hessian, n * n, h.iter().copied()) };
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `raised` and `new_step` are writable. Neither pointer is read as a surface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_halve_raised_energy(
    previous: f64,
    trial: f64,
    step: f64,
    raised: *mut i32,
    new_step: *mut f64,
) -> i32 {
    if raised.is_null() || new_step.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let decision = halve_raised_energy(previous, trial, step);
    unsafe {
        *raised = i32::from(decision.raised);
        *new_step = decision.step;
    }
    RGSADDLE_OK
}

/// # Safety
/// `radius_out` is writable. The call does not evaluate a surface.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_trust_update(
    radius: f64,
    predicted: f64,
    actual: f64,
    step_norm: f64,
    sigma_inc: f64,
    sigma_dec: f64,
    rho_inc: f64,
    rho_dec: f64,
    delta_min: f64,
    radius_out: *mut f64,
) -> i32 {
    if radius_out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let schedule = TrustSchedule::default()
        .with_sigma_inc(sigma_inc)
        .with_sigma_dec(sigma_dec)
        .with_rho_inc(rho_inc)
        .with_rho_dec(rho_dec)
        .with_delta_min(delta_min);
    unsafe {
        *radius_out = trust_update(radius, predicted, actual, step_norm, &schedule);
    }
    RGSADDLE_OK
}

/// # Safety
/// `positions` holds `n_images * 3 * n_atoms` doubles and is rewritten
/// in place. `cell`, when not null, holds nine doubles. The call does
/// not evaluate a surface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_reparametrize(
    n_images: i64,
    n_atoms: i64,
    positions: *mut f64,
    anchor: i64,
    cell: *const f64,
    scheme: i32,
) -> i32 {
    if positions.is_null() || n_images < 2 || n_atoms < 1 {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Some(scheme) = crate::Reparametrization::from_abi(scheme) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let (Ok(rows), Ok(atoms)) = (usize::try_from(n_images), usize::try_from(n_atoms)) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let Some(total) = atoms.checked_mul(3).and_then(|dof| dof.checked_mul(rows)) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let flat = unsafe { slice::from_raw_parts_mut(positions, total) };
    if !flat.iter().all(|v| v.is_finite()) {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let cell = if cell.is_null() {
        None
    } else {
        let c = unsafe { slice::from_raw_parts(cell, 9) };
        if !c.iter().all(|v| v.is_finite()) {
            return RGSADDLE_INVALID_PARAMETER;
        }
        Some(Cell([
            [c[0], c[1], c[2]],
            [c[3], c[4], c[5]],
            [c[6], c[7], c[8]],
        ]))
    };
    let anchor = usize::try_from(anchor).ok();
    let Ok(mut band) = Array2::from_shape_vec((rows, 3 * atoms), flat.to_vec()) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    crate::reparametrize(&mut band, anchor, cell.as_ref(), scheme);
    for (slot, value) in flat.iter_mut().zip(band.iter()) {
        *slot = *value;
    }
    RGSADDLE_OK
}

/// # Safety
/// `positions` holds `n_images * 3 * n_atoms` doubles and is rewritten
/// in place. `cell`, when not null, holds nine doubles. The call does
/// not evaluate a surface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_spline_resample(
    n_images: i64,
    n_atoms: i64,
    positions: *mut f64,
    cell: *const f64,
) -> i32 {
    if positions.is_null() || n_images < 3 || n_atoms < 1 {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let (Ok(rows), Ok(atoms)) = (usize::try_from(n_images), usize::try_from(n_atoms)) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let Some(total) = atoms.checked_mul(3).and_then(|dof| dof.checked_mul(rows)) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let flat = unsafe { slice::from_raw_parts_mut(positions, total) };
    if !flat.iter().all(|value| value.is_finite()) {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let cell = if cell.is_null() {
        None
    } else {
        let c = unsafe { slice::from_raw_parts(cell, 9) };
        if !c.iter().all(|value| value.is_finite()) {
            return RGSADDLE_INVALID_PARAMETER;
        }
        Some(Cell([
            [c[0], c[1], c[2]],
            [c[3], c[4], c[5]],
            [c[6], c[7], c[8]],
        ]))
    };
    let Ok(band) = Array2::from_shape_vec((rows, 3 * atoms), flat.to_vec()) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    match crate::tangent::spline_resample(band.view(), cell.as_ref()) {
        Ok(moved) => {
            for (slot, value) in flat.iter_mut().zip(moved.iter()) {
                *slot = *value;
            }
            RGSADDLE_OK
        }
        Err(err) => status_of(&err),
    }
}

/// # Safety
/// `step` holds `n` doubles and is scaled in place.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_cap_max_abs(n: i64, step: *mut f64, trust_radius: f64) -> i32 {
    if n < 1 || step.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Some(n) = f64_len(&[n]) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let mut dx = Array1::from(unsafe { slice::from_raw_parts(step, n) }.to_vec());
    match cap_max_abs(&mut dx, trust_radius) {
        Ok(()) => {
            unsafe { write_doubles(step, n, dx.iter().copied()) };
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `config` and `position` are readable. `position` holds
/// `3 * n_atoms` doubles. `hessian` is `dof * dof` row-major or NULL
/// to build it by finite differences. `masses` is `dof` doubles or
/// NULL for unit mass.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_index1_create(
    config: *const RgsaddleIndex1Config,
    n_atoms: i64,
    position: *const f64,
    hessian: *const f64,
    masses: *const f64,
) -> *mut RgsaddleIndex1 {
    if config.is_null() || position.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let hess = if hessian.is_null() {
        None
    } else {
        let Some(hessian_len) = f64_len(&[3, n_atoms, 3, n_atoms]) else {
            return std::ptr::null_mut();
        };
        let raw = unsafe { slice::from_raw_parts(hessian, hessian_len) }.to_vec();
        match Array2::from_shape_vec((dof, dof), raw) {
            Ok(m) => Some(m),
            Err(_) => return std::ptr::null_mut(),
        }
    };
    let mass = if masses.is_null() {
        None
    } else {
        Some(Array1::from(
            unsafe { slice::from_raw_parts(masses, dof) }.to_vec(),
        ))
    };
    let Some(mode) = nichols_mode(cfg.mode) else {
        return std::ptr::null_mut();
    };
    let update = match cfg.update {
        0 => HessianUpdate::Powell,
        1 => HessianUpdate::Bofill,
        _ => return std::ptr::null_mut(),
    };
    let session_config = Index1Config::default()
        .with_update(update)
        .with_mode(mode)
        .with_trust_radius(cfg.trust_radius)
        .with_force_tol(cfg.force_tol)
        .with_fd_dr(cfg.fd_dr);
    match Index1Session::new(session_config, x, hess, mass) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleIndex1 { session, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `session` and `out` are valid. `surface` is called with `user`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_index1_step(
    session: *mut RgsaddleIndex1,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let session = unsafe { &mut *session };
    let cs = CSurface::point(f, user, session.n_atoms);
    match session.session.step(&cs) {
        Ok(report) => {
            let out = unsafe { &mut *out };
            stamp_report(out);
            out.status = saddle_status(
                session.session.end(),
                report.status == Index1Status::Converged,
            );
            out.evaluations = cs.evaluation_rows();
            out.max_force = report.max_force;
            out.ci_index = -1;
            out.iteration = report.iteration as i64;
            out.curvature = report.curvature;
            out.rotations = 0;
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// The run status of a saddle search.
fn saddle_status(end: SearchEnd, converged: bool) -> i32 {
    match (end, converged) {
        (SearchEnd::NoSaddle, _) => 2,
        (_, true) => 1,
        (_, false) => 0,
    }
}

/// `rgsaddle_search_end_t` of `end`.
fn end_code(end: SearchEnd) -> i32 {
    match end {
        SearchEnd::Searching => 0,
        SearchEnd::Saddle => 1,
        SearchEnd::NoSaddle => 2,
        SearchEnd::Unsettled => 3,
        SearchEnd::Unfinished => 4,
        SearchEnd::Unchecked => 5,
    }
}

/// The check of `max_calls` and `dr` as a host gives them: no calls turn it
/// off, and `dr` at zero takes the default.
fn end_check(max_calls: i64, dr: f64) -> Result<Option<EndCheck>, i32> {
    let Ok(max_calls) = usize::try_from(max_calls) else {
        return Err(RGSADDLE_INVALID_PARAMETER);
    };
    if max_calls == 0 {
        return Ok(None);
    }
    let check = EndCheck::default().with_max_calls(max_calls);
    Ok(Some(if dr == 0.0 { check } else { check.with_dr(dr) }))
}

/// What is known of the point where the session stands (ABI minor 90).
///
/// # Safety
/// `session` is a live pointer or NULL. `out` holds one `int32_t` or is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_index1_end(session: *const RgsaddleIndex1, out: *mut i32) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    unsafe { *out = end_code((*session).session.end()) };
    RGSADDLE_OK
}

/// Change or turn off the check at the end of an index-1 search (ABI minor 90).
///
/// # Safety
/// `session` is a live pointer or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_index1_set_end_check(
    session: *mut RgsaddleIndex1,
    max_calls: i64,
    dr: f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let check = match end_check(max_calls, dr) {
        Ok(check) => check,
        Err(code) => return code,
    };
    match unsafe { (*session).session.set_end_check(check) } {
        Ok(()) => RGSADDLE_OK,
        Err(_) => RGSADDLE_INVALID_PARAMETER,
    }
}

/// # Safety
/// `out` holds `3 * n_atoms` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_index1_position(
    session: *const RgsaddleIndex1,
    out: *mut f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &*session };
    let Some(dof) = f64_len(&[3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    unsafe { write_doubles(out, dof, session.session.position().iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `out` holds `dof * dof` doubles. Fails with `RGSADDLE_SHAPE` when
/// the Hessian has not been built yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_index1_hessian(
    session: *const RgsaddleIndex1,
    out: *mut f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &*session };
    let Some(h) = session.session.hessian() else {
        return RGSADDLE_SHAPE;
    };
    let Some(len) = f64_len(&[3, session.n_atoms, 3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    unsafe { write_doubles(out, len, h.iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `session` is a live pointer or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_index1_reset(session: *mut RgsaddleIndex1) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    unsafe { (*session).session.reset() };
    RGSADDLE_OK
}

/// # Safety
/// `session` comes from [`rgsaddle_index1_create`] and is freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_index1_free(session: *mut RgsaddleIndex1) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}

mod ocineb;
#[repr(C)]
/// The RgsaddleConnectConfig.
pub struct RgsaddleConnectConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// The search stops when the largest absolute force component falls under this value, in the host's force units.
    pub force_tol: f64,
    /// The max calls.
    pub max_calls: i64,
    /// The quench nodes.
    pub quench_nodes: i32,
}

#[repr(C)]
/// The RgsaddleConnectReport.
pub struct RgsaddleConnectReport {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// Potential energy in the host's energy unit.
    pub energy: f64,
    /// The force norm.
    pub force_norm: f64,
    /// Which estimator produces the lowest mode.
    pub kind: i32,
    /// The hessian index.
    pub hessian_index: i32,
    /// Surface evaluations performed by this call.
    pub evaluations: i32,
}

/// # Safety
/// `left` and `right` each hold `3 * n_atoms` positions. `position`
/// has room for the same number. `surface` is called with one image
/// and must write the energy and the Cartesian gradient.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_connect(
    config: *const RgsaddleConnectConfig,
    n_atoms: i64,
    left: *const f64,
    right: *const f64,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    position: *mut f64,
    report: *mut RgsaddleConnectReport,
) -> i32 {
    if config.is_null() || report.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    if left.is_null() || right.is_null() || position.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Some(surface) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    if n_atoms <= 0 {
        return RGSADDLE_SHAPE;
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return RGSADDLE_ABI_MISMATCH;
    }
    if cfg.max_calls <= 0 || !(cfg.force_tol.is_finite() && cfg.force_tol > 0.0) {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let Ok(max_calls) = usize::try_from(cfg.max_calls) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let left = unsafe { slice::from_raw_parts(left, dof) };
    let right = unsafe { slice::from_raw_parts(right, dof) };
    let settings = ConnectConfig::optbench(max_calls)
        .with_forcetol(cfg.force_tol)
        .with_quench_nodes(cfg.quench_nodes != 0);
    let result = connect(
        |x| {
            let mut energy = 0.0;
            let mut gradient = vec![0.0; x.len()];
            let mut request = RgsaddleSurfaceRequest {
                version: RgsaddleVersion {
                    major: RGSADDLE_ABI_MAJOR,
                    minor: RGSADDLE_ABI_MINOR,
                },
                flags: 0,
                n_images: 1,
                n_atoms,
                positions: x.as_ptr(),
                energies: &mut energy,
                gradients: gradient.as_mut_ptr(),
                image: 0,
            };
            let status = surface(user, &mut request);
            if status != RGSADDLE_OK {
                return Err(SaddleError::Surface(format!(
                    "connect surface status {status}"
                )));
            }
            Ok((energy, gradient))
        },
        left,
        right,
        &settings,
    );
    match result {
        Ok(found) => {
            let dst = unsafe { slice::from_raw_parts_mut(position, dof) };
            dst.copy_from_slice(&found.position);
            unsafe {
                *report = RgsaddleConnectReport {
                    version: RgsaddleVersion {
                        major: RGSADDLE_ABI_MAJOR,
                        minor: RGSADDLE_ABI_MINOR,
                    },
                    flags: 0,
                    energy: found.energy,
                    force_norm: found.force_norm,
                    kind: found.kind as i32,
                    hessian_index: found.hessian_index,
                    evaluations: i32::try_from(found.evaluations).unwrap_or(i32::MAX),
                };
            }
            RGSADDLE_OK
        }
        Err(err) => status_of(&err),
    }
}

/// # Safety
/// `reactant` and `product` each hold `3 * n_atoms` doubles. `out`
/// holds `n_images * 3 * n_atoms` doubles. `cell` is 9 row-major
/// lattice entries or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_idpp_path(
    n_images: i64,
    n_atoms: i64,
    reactant: *const f64,
    product: *const f64,
    cell: *const f64,
    max_iterations: i64,
    grad_tol: f64,
    max_move: f64,
    out: *mut f64,
) -> i32 {
    if reactant.is_null() || product.is_null() || out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    if n_images < 3 || n_atoms < 1 {
        return RGSADDLE_SHAPE;
    }
    let (Some(dof), Some(total)) = (f64_len(&[3, n_atoms]), f64_len(&[n_images, 3, n_atoms]))
    else {
        return RGSADDLE_SHAPE;
    };
    let images = total / dof;
    let reactant = unsafe { slice::from_raw_parts(reactant, dof) };
    let product = unsafe { slice::from_raw_parts(product, dof) };
    let out = unsafe { slice::from_raw_parts_mut(out, total) };
    let parsed = if cell.is_null() {
        None
    } else {
        let raw = unsafe { slice::from_raw_parts(cell, 9) };
        match crate::mic::Cell::from_vectors(
            [raw[0], raw[1], raw[2]],
            [raw[3], raw[4], raw[5]],
            [raw[6], raw[7], raw[8]],
            [0.0, 0.0, 0.0],
        ) {
            Ok(cell) => Some(cell),
            Err(_) => return RGSADDLE_INVALID_PARAMETER,
        }
    };
    let config = crate::idpp::IdppConfig::default()
        .with_max_iterations(usize::try_from(max_iterations).unwrap_or(0))
        .with_grad_tol(grad_tol)
        .with_max_move(max_move);
    let reactant = match Array1::from_shape_vec(dof, reactant.to_vec()) {
        Ok(v) => v,
        Err(_) => return RGSADDLE_SHAPE,
    };
    let product = match Array1::from_shape_vec(dof, product.to_vec()) {
        Ok(v) => v,
        Err(_) => return RGSADDLE_SHAPE,
    };
    match crate::idpp_path(
        reactant.view(),
        product.view(),
        images,
        parsed.as_ref(),
        &config,
    ) {
        Ok(path) => {
            for (i, v) in path.iter().enumerate() {
                out[i] = *v;
            }
            RGSADDLE_OK
        }
        Err(err) => status_of(&err),
    }
}

/// Configuration for mass-weighted finite-difference Vineyard prefactors.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgsaddleVineyardConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Reserved flags; must be 0.
    pub flags: u64,
    /// Finite-difference step in length units.
    pub step: f64,
    /// Finite-difference scheme (`0` for forward, `1` for central).
    pub difference: i32,
    /// Reserved alignment padding; must be 0.
    pub reserved: i32,
    /// Positive-mode threshold on mass-weighted eigenvalues in eV/(u A^2).
    pub positive_tol: f64,
    /// Unstable-mode threshold magnitude on mass-weighted eigenvalues in eV/(u A^2).
    pub negative_tol: f64,
}

/// Summary report from a mass-weighted Vineyard prefactor evaluation.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgsaddleVineyardReport {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Reserved flags.
    pub flags: u64,
    /// Harmonic transition-state prefactor in s^-1 (Hz).
    pub prefactor_hz: f64,
    /// Harmonic transition-state prefactor in THz.
    pub nu0_thz: f64,
    /// Single unstable mass-weighted eigenvalue at the saddle in eV/(u A^2).
    pub unstable_eigenvalue: f64,
    /// Number of positive modes retained at the minimum.
    pub n_min_modes: i64,
    /// Number of positive modes retained at the saddle.
    pub n_saddle_modes: i64,
    /// Total point-surface gradient evaluations consumed.
    pub evaluations: i64,
}

/// Look up standard atomic mass in amu by atomic number (`1..=118`).
///
/// # Safety
/// `out` must point to one writable `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_atomic_mass(z: i32, out: *mut f64) -> i32 {
    if out.is_null() || !(1..=118).contains(&z) {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Some(mass) = crate::atomic_mass(z as u8) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe {
        *out = mass;
    }
    RGSADDLE_OK
}

/// Look up standard atomic mass in amu by IUPAC element symbol.
///
/// # Safety
/// `symbol` must be a valid null-terminated UTF-8 string and `out` must point
/// to one writable `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_atomic_mass_by_symbol(
    symbol: *const std::ffi::c_char,
    out: *mut f64,
) -> i32 {
    if symbol.is_null() || out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Ok(sym) = unsafe { std::ffi::CStr::from_ptr(symbol) }.to_str() else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let Some(mass) = crate::atomic_mass_by_symbol(sym) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe {
        *out = mass;
    }
    RGSADDLE_OK
}

/// Fill `out` with default mass-weighted Vineyard finite-difference controls.
///
/// # Safety
/// `out` must point to one writable `RgsaddleVineyardConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_vineyard_config_default(out: *mut RgsaddleVineyardConfig) -> i32 {
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let cfg = crate::VineyardConfig::default();
    unsafe {
        *out = RgsaddleVineyardConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            step: cfg.step,
            difference: match cfg.difference {
                crate::FiniteDifference::Forward => 0,
                crate::FiniteDifference::Central => 1,
            },
            reserved: 0,
            positive_tol: cfg.positive_tol,
            negative_tol: cfg.negative_tol,
        };
    }
    RGSADDLE_OK
}

/// Evaluate the harmonic Vineyard prefactor from dense finite-difference
/// Hessians on `surface` at `x_min` and `x_saddle`.
///
/// # Safety
/// `x_min` and `x_saddle` must each hold `3 * n_atoms` doubles; `atom_masses`
/// must hold `n_atoms` positive masses in amu; `report` must point to one
/// writable `RgsaddleVineyardReport`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_vineyard_fd(
    config: *const RgsaddleVineyardConfig,
    n_atoms: i64,
    x_min: *const f64,
    x_saddle: *const f64,
    atom_masses: *const f64,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    report: *mut RgsaddleVineyardReport,
) -> i32 {
    if x_min.is_null() || x_saddle.is_null() || atom_masses.is_null() || report.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    if n_atoms < 1 {
        return RGSADDLE_SHAPE;
    }
    let Some(surface_fn) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let cfg = if config.is_null() {
        crate::VineyardConfig::default()
    } else {
        let raw = unsafe { &*config };
        if raw.version.major != RGSADDLE_ABI_MAJOR {
            return RGSADDLE_ABI_MISMATCH;
        }
        if raw.flags != 0 || raw.reserved != 0 {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let diff = match raw.difference {
            0 => crate::FiniteDifference::Forward,
            1 => crate::FiniteDifference::Central,
            _ => return RGSADDLE_INVALID_PARAMETER,
        };
        crate::VineyardConfig::default()
            .with_step(raw.step)
            .with_difference(diff)
            .with_positive_tol(raw.positive_tol)
            .with_negative_tol(raw.negative_tol)
    };
    let n = n_atoms as usize;
    let Some(dof) = n.checked_mul(3) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let x_min_slice = unsafe { slice::from_raw_parts(x_min, dof) };
    let x_sad_slice = unsafe { slice::from_raw_parts(x_saddle, dof) };
    let masses_slice = unsafe { slice::from_raw_parts(atom_masses, n) };
    let mut dof_masses = Vec::with_capacity(dof);
    for &m in masses_slice {
        dof_masses.extend_from_slice(&[m, m, m]);
    }
    let csurf = CSurface {
        f: surface_fn,
        user,
        n_atoms,
        n_images: 1,
        per_image: false,
        climbing_request: false,
        rows: std::sync::atomic::AtomicUsize::new(0),
    };
    let x_min_arr = Array1::from_vec(x_min_slice.to_vec());
    let x_sad_arr = Array1::from_vec(x_sad_slice.to_vec());
    match crate::vineyard_prefactor_dense(
        &csurf,
        x_min_arr.view(),
        &csurf,
        x_sad_arr.view(),
        &dof_masses,
        &cfg,
    ) {
        Ok(res) => {
            unsafe {
                *report = RgsaddleVineyardReport {
                    version: RgsaddleVersion {
                        major: RGSADDLE_ABI_MAJOR,
                        minor: RGSADDLE_ABI_MINOR,
                    },
                    flags: 0,
                    prefactor_hz: res.prefactor_hz,
                    nu0_thz: res.prefactor_hz / 1e12,
                    unstable_eigenvalue: res.unstable_eigenvalue,
                    n_min_modes: res.n_min_modes as i64,
                    n_saddle_modes: res.n_saddle_modes as i64,
                    evaluations: res.evaluations as i64,
                };
            }
            RGSADDLE_OK
        }
        Err(err) => status_of(&err),
    }
}

mod geodesic;
pub use geodesic::*;

/// AutoNEB flag bit 0. The climb stage reflects the climbing image.
pub const RGSADDLE_AUTONEB_CLIMB: u64 = 1;
/// AutoNEB flag bit 1. Insertions use the image-dependent pair potential.
pub const RGSADDLE_AUTONEB_IDPP: u64 = 1 << 1;
/// AutoNEB flag bit 2. The window keeps the mean Cartesian force.
pub const RGSADDLE_AUTONEB_KEEP_TRANSLATION: u64 = 1 << 2;

#[repr(C)]
/// The RgsaddleAutonebConfig.
pub struct RgsaddleAutonebConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// Which band projection assembles the relaxed force.
    pub projection: i32,
    /// How the path direction at an interior image is chosen.
    pub tangent: i32,
    /// Free images in a local window.
    pub n_simul: i64,
    /// Images at the end, endpoints included.
    pub n_max: i64,
    /// Step cap for every window before the climb.
    pub local_max_steps: i64,
    /// Step cap for the climbing window.
    pub climb_max_steps: i64,
    /// Uniform spring constant, in the host's energy per length squared.
    pub k: f64,
    /// Force stop for the climbing window, in the host's force units.
    pub force_tol: f64,
    /// Force stop for every window before the climb.
    pub local_force_tol: f64,
    /// Largest per-atom displacement of one step.
    pub max_move: f64,
    /// See [`crate::autoneb::worst_segment`].
    pub space_energy_ratio: f64,
}

#[repr(C)]
/// The RgsaddleAutonebReport.
pub struct RgsaddleAutonebReport {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// 1 when the last stage converged, otherwise 0.
    pub status: i32,
    /// The reserved.
    pub reserved: i32,
    /// Largest absolute force component of the last stage.
    pub max_force: f64,
    /// Climbing image, or -1.
    pub ci_index: i64,
    /// Rows passed to the surface. One row is one force call.
    pub surface_rows: i64,
    /// Number of images, endpoints included.
    pub n_images: i64,
    /// Steps of the last stage.
    pub iteration: i64,
}

struct AutonebHost {
    function: RgsaddleSurfaceFn,
    user: *mut c_void,
    n_atoms: i64,
}

// SAFETY: `rgsaddle_autoneb_run` keeps the image pool at one thread, so
// `eval` runs on the calling thread. The host pointer is not shared.
unsafe impl Sync for AutonebHost {}

impl BandSurface for AutonebHost {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let rows = positions.nrows();
        let dof = positions.ncols();
        if energies.len() != rows || gradients.dim() != (rows, dof) {
            return Err(SaddleError::Shape(
                "AutoNEB surface storage does not match the request".into(),
            ));
        }
        let flat = positions.as_standard_layout();
        let Some(position_slice) = flat.as_slice() else {
            return Err(SaddleError::Shape(
                "AutoNEB positions are not contiguous".into(),
            ));
        };
        let Some(energy_slice) = energies.as_slice_mut() else {
            return Err(SaddleError::Shape(
                "AutoNEB energies are not contiguous".into(),
            ));
        };
        let Some(gradient_slice) = gradients.as_slice_mut() else {
            return Err(SaddleError::Shape(
                "AutoNEB gradients are not contiguous".into(),
            ));
        };
        let Ok(n_images) = i64::try_from(rows) else {
            return Err(SaddleError::Shape(
                "AutoNEB request does not fit the surface row count".into(),
            ));
        };
        let mut request = RgsaddleSurfaceRequest {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            n_images,
            n_atoms: self.n_atoms,
            positions: position_slice.as_ptr(),
            energies: energy_slice.as_mut_ptr(),
            gradients: gradient_slice.as_mut_ptr(),
            image: -1,
        };
        let status = (self.function)(self.user, &mut request);
        if status != RGSADDLE_OK {
            return Err(SaddleError::Surface(format!(
                "AutoNEB surface status {status}"
            )));
        }
        Ok(())
    }
}

/// # Safety
/// `positions` holds `n_init * 3 * n_atoms` doubles. `out_positions`
/// holds `n_max * 3 * n_atoms` doubles. `cell` is 9 row-major lattice
/// entries or NULL. `fixed` is NULL or `n_atoms` bytes. `surface` is
/// called with one or more images and must write energies and Cartesian
/// gradients. The callback is not entered from another thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_autoneb_run(
    config: *const RgsaddleAutonebConfig,
    n_init: i64,
    n_atoms: i64,
    positions: *const f64,
    cell: *const f64,
    fixed: *const u8,
    out_positions: *mut f64,
    report: *mut RgsaddleAutonebReport,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
) -> i32 {
    if config.is_null() || report.is_null() || positions.is_null() || out_positions.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Some(surface) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    if n_init < 2 || n_atoms < 1 {
        return RGSADDLE_SHAPE;
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return RGSADDLE_ABI_MISMATCH;
    }
    let Ok(n_init_us) = usize::try_from(n_init) else {
        return RGSADDLE_SHAPE;
    };
    let Ok(n_max) = usize::try_from(cfg.n_max) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let Ok(n_simul) = usize::try_from(cfg.n_simul) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let Ok(local_steps) = usize::try_from(cfg.local_max_steps) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let Ok(climb_steps) = usize::try_from(cfg.climb_max_steps) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let (Some(dof), Some(init_len), Some(out_len)) = (
        f64_len(&[3, n_atoms]),
        f64_len(&[n_init, 3, n_atoms]),
        f64_len(&[cfg.n_max, 3, n_atoms]),
    ) else {
        return RGSADDLE_SHAPE;
    };
    let projection = match cfg.projection {
        0 => ProjectionKind::PlainElasticBand,
        1 => ProjectionKind::Neb,
        2 => ProjectionKind::DoublyNudged,
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    let tangent = match cfg.tangent {
        0 => TangentKind::Simple,
        1 => TangentKind::Improved,
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    let parsed_cell = if cell.is_null() {
        None
    } else {
        let raw = unsafe { slice::from_raw_parts(cell, 9) };
        if !raw.iter().all(|v| v.is_finite()) {
            return RGSADDLE_NON_FINITE;
        }
        Some(Cell([
            [raw[0], raw[1], raw[2]],
            [raw[3], raw[4], raw[5]],
            [raw[6], raw[7], raw[8]],
        ]))
    };
    let fixed_atoms = if fixed.is_null() {
        Vec::new()
    } else {
        match unsafe { fixed_mask(fixed, n_atoms) } {
            Some(mask) => mask,
            None => return RGSADDLE_INVALID_PARAMETER,
        }
    };
    let climb = cfg.flags & RGSADDLE_AUTONEB_CLIMB != 0;
    let interpolant = if cfg.flags & RGSADDLE_AUTONEB_IDPP != 0 {
        crate::autoneb::AutoNebInterpolant::Idpp(crate::idpp::IdppConfig::default())
    } else {
        crate::autoneb::AutoNebInterpolant::Linear
    };
    let tuning = crate::autoneb::AutoNebTuning::default()
        .with_n_simul(n_simul)
        .with_n_max(n_max)
        .with_local_force_tol(cfg.local_force_tol)
        .with_local_max_steps(local_steps)
        .with_climb_max_steps(climb_steps)
        .with_space_energy_ratio(cfg.space_energy_ratio)
        .with_climb(climb)
        .with_threads(1)
        .with_interpolant(interpolant);
    let band = BandConfig::default()
        .with_tangent(tangent)
        .with_spring(SpringKind::Uniform { k: cfg.k })
        .with_projection(projection)
        .with_climbing(climb.then(CiConfig::always))
        .with_cell(parsed_cell)
        .with_force_tol(cfg.force_tol)
        .with_max_move(cfg.max_move)
        .with_remove_translation(cfg.flags & RGSADDLE_AUTONEB_KEEP_TRANSLATION == 0)
        .with_autoneb(Some(tuning))
        .with_fixed_atoms(fixed_atoms);
    let raw = unsafe { slice::from_raw_parts(positions, init_len) };
    let initial = match Array2::from_shape_vec((n_init_us, dof), raw.to_vec()) {
        Ok(initial) => initial,
        Err(_) => return RGSADDLE_SHAPE,
    };
    let host = AutonebHost {
        function: surface,
        user,
        n_atoms,
    };
    let result = crate::autoneb::AutoNeb::new(band, initial).and_then(|mut search| {
        let report = search.run(&host)?;
        Ok((report, search.positions().to_owned()))
    });
    match result {
        Ok((found, path)) => {
            let dst = unsafe { slice::from_raw_parts_mut(out_positions, out_len) };
            dst.fill(0.0);
            let rows = path.nrows();
            let written = rows.saturating_mul(dof).min(out_len);
            let standard = path.as_standard_layout();
            let Some(slice) = standard.as_slice() else {
                return RGSADDLE_SHAPE;
            };
            dst[..written].copy_from_slice(&slice[..written]);
            let status = match found.status {
                crate::band::BandStatus::Converged => 1,
                crate::band::BandStatus::Running => 0,
            };
            let ci_index = match found.ci_index {
                Some(index) => match i64::try_from(index) {
                    Ok(index) => index,
                    Err(_) => return RGSADDLE_SHAPE,
                },
                None => -1,
            };
            let Ok(surface_rows) = i64::try_from(found.surface_rows) else {
                return RGSADDLE_SHAPE;
            };
            let Ok(n_images) = i64::try_from(found.n_images) else {
                return RGSADDLE_SHAPE;
            };
            let Ok(iteration) = i64::try_from(found.iteration) else {
                return RGSADDLE_SHAPE;
            };
            unsafe {
                *report = RgsaddleAutonebReport {
                    version: RgsaddleVersion {
                        major: RGSADDLE_ABI_MAJOR,
                        minor: RGSADDLE_ABI_MINOR,
                    },
                    flags: 0,
                    status,
                    reserved: 0,
                    max_force: found.max_force,
                    ci_index,
                    surface_rows,
                    n_images,
                    iteration,
                };
            }
            RGSADDLE_OK
        }
        Err(err) => status_of(&err),
    }
}

/// Refine an initial free-space path in translation rotation internal
/// coordinates with endpoint splicing.
///
/// Every length control is in angstrom and `length_per_angstrom` is the
/// length of one angstrom in the caller's coordinates; `out` is returned in
/// the caller's coordinates.
///
/// # Safety
/// `initial` and `out` must be non-null, aligned pointers to buffers of
/// `n_images * 3 * n_atoms` doubles owned by the caller. `initial` and `out`
/// may be identical for in-place refinement or completely disjoint; partial
/// buffer overlap is rejected.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_trics_path(
    n_images: i64,
    n_atoms: i64,
    initial: *const f64,
    max_inversion_iterations: i64,
    inversion_tolerance: f64,
    max_move: f64,
    diagnostic_threshold: i32,
    splice_tolerance: f64,
    max_splice_iterations: i64,
    length_per_angstrom: f64,
    out: *mut f64,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if initial.is_null() || out.is_null() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        if n_images < 2 || n_atoms < 1 {
            return RGSADDLE_SHAPE;
        }
        if max_inversion_iterations < 1
            || max_splice_iterations < 1
            || !(0..=6).contains(&diagnostic_threshold)
        {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let Ok(images) = usize::try_from(n_images) else {
            return RGSADDLE_SHAPE;
        };
        let Some(dof) = usize::try_from(n_atoms)
            .ok()
            .and_then(|atoms| atoms.checked_mul(3))
        else {
            return RGSADDLE_SHAPE;
        };
        let Some(total) = dof.checked_mul(images) else {
            return RGSADDLE_SHAPE;
        };
        let Some(bytes) = total.checked_mul(std::mem::size_of::<f64>()) else {
            return RGSADDLE_SHAPE;
        };
        if bytes > isize::MAX as usize {
            return RGSADDLE_SHAPE;
        }
        let Ok(max_inversion_iterations) = usize::try_from(max_inversion_iterations) else {
            return RGSADDLE_INVALID_PARAMETER;
        };
        let Ok(max_splice_iterations) = usize::try_from(max_splice_iterations) else {
            return RGSADDLE_INVALID_PARAMETER;
        };
        let initial_addr = initial as usize;
        let out_addr = out as usize;
        let Some(initial_end) = initial_addr.checked_add(bytes) else {
            return RGSADDLE_INVALID_PARAMETER;
        };
        let Some(out_end) = out_addr.checked_add(bytes) else {
            return RGSADDLE_INVALID_PARAMETER;
        };
        if initial_addr != out_addr && initial_addr < out_end && out_addr < initial_end {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let initial_vec = unsafe { slice::from_raw_parts(initial, total).to_vec() };
        let config = crate::TricsConfig::default()
            .with_inversion(
                crate::TricInversionConfig::default()
                    .with_max_iterations(max_inversion_iterations)
                    .with_tolerance(inversion_tolerance)
                    .with_max_atom_move(max_move),
            )
            .with_diagnostic_threshold(diagnostic_threshold as u8)
            .with_splice_tolerance(splice_tolerance)
            .with_max_splice_iterations(max_splice_iterations)
            .with_length_per_angstrom(length_per_angstrom);
        if let Err(err) = crate::trics::check_trics_config(&config) {
            return status_of(&err);
        }
        if initial_vec.iter().any(|value| !value.is_finite()) {
            return RGSADDLE_NON_FINITE;
        }
        if images == 2 {
            return RGSADDLE_SOLVER;
        }
        let initial = match Array2::from_shape_vec((images, dof), initial_vec) {
            Ok(path) => path,
            Err(_) => return RGSADDLE_SHAPE,
        };
        match crate::trics_path(initial.view(), &config) {
            Ok(report) => {
                let out = unsafe { slice::from_raw_parts_mut(out, total) };
                for (slot, value) in out.iter_mut().zip(&report.path) {
                    *slot = *value;
                }
                RGSADDLE_OK
            }
            Err(err) => status_of(&err),
        }
    }))
    .unwrap_or(RGSADDLE_SOLVER)
}

#[cfg(all(feature = "capi", feature = "conf"))]
mod capnp_conf {
    use super::{
        BandConfig, CiConfig, FiniteDifference, FireKind, Method, MinModeConfig, MinModeKind,
        MinModeRefine, ProjectionKind, RGSADDLE_ABI_MAJOR, RGSADDLE_BAND_CI_AFTER,
        RGSADDLE_BAND_KEEP_TRANSLATION, RGSADDLE_BAND_NO_MIN_MODE, RGSADDLE_INVALID_PARAMETER,
        RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL, RGSADDLE_OK, RgsaddleBandConfig,
        RgsaddleMinModeConfig, SPLINE_TANGENT_MINOR, SpringKind, TangentKind, method_of,
        minmode_config_from,
    };

    fn same_f64(left: f64, right: f64) -> bool {
        left.to_bits() == right.to_bits()
    }

    fn set_bit(flags: &mut u64, bit: u64, on: bool) {
        if on {
            *flags |= bit;
        } else {
            *flags &= !bit;
        }
    }

    fn band_from_c(cfg: &RgsaddleBandConfig) -> BandConfig {
        let climbing_on = cfg.ci_trigger_factor > 0.0 || cfg.flags & RGSADDLE_BAND_CI_AFTER != 0;
        BandConfig {
            tangent: match cfg.tangent {
                0 => TangentKind::Simple,
                2 if cfg.version.minor >= SPLINE_TANGENT_MINOR => TangentKind::Spline,
                _ => TangentKind::Improved,
            },
            projection: match cfg.projection {
                0 => ProjectionKind::PlainElasticBand,
                2 => ProjectionKind::DoublyNudged,
                _ => ProjectionKind::Neb,
            },
            spring: match cfg.spring {
                2 => SpringKind::OnsagerMachlupLive { k: cfg.spring_k },
                _ => SpringKind::Uniform { k: cfg.spring_k },
            },
            climbing: climbing_on.then_some(CiConfig {
                trigger_factor: cfg.ci_trigger_factor,
                trigger_force: cfg.ci_trigger_force,
            }),
            force_tol: cfg.force_tol,
            max_move: cfg.max_move,
            remove_translation: cfg.flags & RGSADDLE_BAND_KEEP_TRANSLATION == 0,
            quickmin: cfg.method == 3,
            method: if cfg.method == 3 {
                Method::QuickMin
            } else {
                method_of(cfg.method, cfg.memory)
            },
            min_mode: (cfg.flags & RGSADDLE_BAND_NO_MIN_MODE == 0).then(MinModeRefine::default),
            ..BandConfig::default()
        }
    }

    fn springs_equal(left: &SpringKind, right: &SpringKind) -> bool {
        match (left, right) {
            (SpringKind::Uniform { k: left }, SpringKind::Uniform { k: right })
            | (
                SpringKind::OnsagerMachlupLive { k: left },
                SpringKind::OnsagerMachlupLive { k: right },
            ) => same_f64(*left, *right),
            (
                SpringKind::EnergyWeighted {
                    k_min,
                    k_max,
                    reference,
                    ends,
                },
                SpringKind::EnergyWeighted {
                    k_min: other_min,
                    k_max: other_max,
                    reference: other_ref,
                    ends: other_ends,
                },
            ) => {
                same_f64(*k_min, *other_min)
                    && same_f64(*k_max, *other_max)
                    && reference == other_ref
                    && ends == other_ends
            }
            (SpringKind::Weighted { ks }, SpringKind::Weighted { ks: other }) => ks == other,
            _ => false,
        }
    }

    fn min_mode_equal(left: &MinModeRefine, right: &MinModeRefine) -> bool {
        same_f64(left.trigger_factor, right.trigger_factor)
            && same_f64(left.trigger_force, right.trigger_force)
            && same_f64(left.alignment_tol, right.alignment_tol)
            && left.climb_alignment == right.climb_alignment
            && match (left.retry_factor, right.retry_factor) {
                (None, None) => true,
                (Some(left), Some(right)) => same_f64(left, right),
                _ => false,
            }
            && left.stable_steps == right.stable_steps
            && left.max_steps == right.max_steps
            && left.restore_unhelpful == right.restore_unhelpful
            && left.kind == right.kind
            && left.krylov_dim == right.krylov_dim
            && same_f64(left.lanczos_rel_tol, right.lanczos_rel_tol)
            && same_f64(left.dr, right.dr)
            && left.difference == right.difference
            && same_f64(left.rotation_tol, right.rotation_tol)
            && same_f64(left.rotation_angle_tol, right.rotation_angle_tol)
            && left.max_rotations == right.max_rotations
            && same_f64(left.curvature_retained, right.curvature_retained)
            && same_f64(left.min_overlap, right.min_overlap)
            && left.refresh_interval == right.refresh_interval
    }

    fn min_mode_presence_ok(before: &Option<MinModeRefine>, after: &Option<MinModeRefine>) -> bool {
        match (before, after) {
            (None, None) => true,
            (Some(left), Some(right)) => min_mode_equal(left, right),
            (Some(left), None) => min_mode_equal(left, &MinModeRefine::default()),
            (None, Some(right)) => min_mode_equal(right, &MinModeRefine::default()),
        }
    }

    fn stayed_none<T>(before: &Option<T>, after: &Option<T>) -> bool {
        before.is_none() && after.is_none()
    }

    fn encode_method(method: &Method, quickmin: bool) -> Result<i32, ()> {
        match method {
            Method::QuickMin => Ok(3),
            Method::Fire {
                kind: FireKind::V2, ..
            } if !quickmin => Ok(0),
            Method::Lbfgs { .. } if !quickmin => Ok(1),
            Method::Ode12r if !quickmin => Ok(4),
            _ => Err(()),
        }
    }

    fn commit_band(
        cfg: &mut RgsaddleBandConfig,
        before: &BandConfig,
        after: &BandConfig,
        method_explicit: bool,
    ) -> Result<(), ()> {
        if !same_f64(before.time_step, after.time_step)
            || before.remove_rotation_and_translation != after.remove_rotation_and_translation
            || !stayed_none(&before.cell, &after.cell)
            || !stayed_none(&before.refine, &after.refine)
            || !stayed_none(&before.solid, &after.solid)
            || !stayed_none(&before.autoneb, &after.autoneb)
            || !stayed_none(&before.exp_precon, &after.exp_precon)
            || !stayed_none(&before.zoom, &after.zoom)
            || !stayed_none(&before.string, &after.string)
            || !stayed_none(&before.free_end, &after.free_end)
            || !stayed_none(&before.dynamic, &after.dynamic)
            || before.fixed_atoms != after.fixed_atoms
            || before.saddle_check != after.saddle_check
            || before.quickmin_options != after.quickmin_options
            || !min_mode_presence_ok(&before.min_mode, &after.min_mode)
        {
            return Err(());
        }
        if matches!(after.tangent, TangentKind::Spline) && cfg.version.minor < SPLINE_TANGENT_MINOR
        {
            return Err(());
        }
        let spring_changed = !springs_equal(&before.spring, &after.spring);
        let spring_code = if spring_changed {
            Some(match &after.spring {
                SpringKind::Uniform { k } => (0, *k),
                SpringKind::OnsagerMachlupLive { k } => (2, *k),
                _ => return Err(()),
            })
        } else {
            None
        };
        let method_changed = after.method != before.method || after.quickmin != before.quickmin;
        let method_code = if method_explicit || method_changed {
            Some(encode_method(&after.method, after.quickmin)?)
        } else {
            None
        };
        let memory = if let Method::Lbfgs { memory, .. } = &after.method {
            if method_code.is_some()
                || !matches!(
                    (&before.method, &after.method),
                    (
                        Method::Lbfgs {
                            memory: before_memory,
                            ..
                        },
                        Method::Lbfgs { memory: after_memory, .. }
                    ) if before_memory == after_memory
                )
            {
                Some(i64::try_from(*memory).map_err(|_| ())?)
            } else {
                None
            }
        } else {
            None
        };

        if before.tangent != after.tangent {
            cfg.tangent = match after.tangent {
                TangentKind::Simple => 0,
                TangentKind::Improved => 1,
                TangentKind::Spline => 2,
            };
        }
        if before.projection != after.projection {
            cfg.projection = match after.projection {
                ProjectionKind::PlainElasticBand => 0,
                ProjectionKind::Neb => 1,
                ProjectionKind::DoublyNudged => 2,
            };
        }
        if let Some((code, k)) = spring_code {
            cfg.spring = code;
            cfg.spring_k = k;
        }
        if climbing_changed(&before.climbing, &after.climbing) {
            match &after.climbing {
                None => {
                    cfg.ci_trigger_factor = 0.0;
                    set_bit(&mut cfg.flags, RGSADDLE_BAND_CI_AFTER, false);
                }
                Some(ci) => {
                    cfg.ci_trigger_factor = ci.trigger_factor;
                    cfg.ci_trigger_force = ci.trigger_force;
                    if ci.trigger_factor <= 0.0 {
                        set_bit(&mut cfg.flags, RGSADDLE_BAND_CI_AFTER, true);
                    }
                }
            }
        }
        if !same_f64(before.force_tol, after.force_tol) {
            cfg.force_tol = after.force_tol;
        }
        if !same_f64(before.max_move, after.max_move) {
            cfg.max_move = after.max_move;
        }
        if before.remove_translation != after.remove_translation {
            set_bit(
                &mut cfg.flags,
                RGSADDLE_BAND_KEEP_TRANSLATION,
                !after.remove_translation,
            );
        }
        if before.min_mode.is_some() != after.min_mode.is_some() {
            set_bit(
                &mut cfg.flags,
                RGSADDLE_BAND_NO_MIN_MODE,
                after.min_mode.is_none(),
            );
        }
        if let Some(code) = method_code {
            cfg.method = code;
        }
        if let Some(memory) = memory {
            cfg.memory = memory;
        }
        Ok(())
    }

    fn climbing_changed(before: &Option<CiConfig>, after: &Option<CiConfig>) -> bool {
        match (before, after) {
            (None, None) => false,
            (Some(left), Some(right)) => {
                !same_f64(left.trigger_factor, right.trigger_factor)
                    || !same_f64(left.trigger_force, right.trigger_force)
            }
            _ => true,
        }
    }

    fn commit_minmode(
        cfg: &mut RgsaddleMinModeConfig,
        before: &MinModeConfig,
        after: &MinModeConfig,
        method_explicit: bool,
    ) -> Result<(), ()> {
        if !same_f64(before.time_step, after.time_step)
            || before.seed_curvature != after.seed_curvature
            || before.saddle_check != after.saddle_check
            || before.artn.is_some()
            || after.artn.is_some()
        {
            return Err(());
        }
        if let Method::Lbfgs { memory, .. } = &after.method
            && *memory != 20
        {
            return Err(());
        }
        let method_changed = after.method != before.method;
        let method_code = if method_explicit || method_changed {
            Some(encode_method(&after.method, false)?)
        } else {
            None
        };

        if before.kind != after.kind {
            cfg.kind = match after.kind {
                MinModeKind::Dimer => 0,
                MinModeKind::Lanczos => 1,
            };
        }
        if !same_f64(before.dr, after.dr) {
            cfg.dr = after.dr;
        }
        if before.difference != after.difference {
            cfg.difference = match after.difference {
                FiniteDifference::Forward => 0,
                FiniteDifference::Central => 1,
            };
        }
        if !same_f64(before.rotation_tol, after.rotation_tol) {
            cfg.rotation_tol = after.rotation_tol;
        }
        if !same_f64(before.rotation_angle_tol, after.rotation_angle_tol) {
            cfg.rotation_angle_tol = after.rotation_angle_tol;
            set_bit(
                &mut cfg.flags,
                RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL,
                true,
            );
        }
        if before.max_rotations != after.max_rotations {
            cfg.max_rotations = i64::try_from(after.max_rotations).map_err(|_| ())?;
        }
        if before.krylov_dim != after.krylov_dim {
            cfg.krylov_dim = i64::try_from(after.krylov_dim).map_err(|_| ())?;
        }
        if !same_f64(before.force_tol, after.force_tol) {
            cfg.force_tol = after.force_tol;
        }
        if !same_f64(before.max_move, after.max_move) {
            cfg.max_move = after.max_move;
        }
        if let Some(code) = method_code {
            cfg.method = code;
        }
        Ok(())
    }

    pub unsafe fn apply_band(config: *mut RgsaddleBandConfig, bytes: *const u8, len: usize) -> i32 {
        if config.is_null() || bytes.is_null() || len == 0 {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let cfg = unsafe { &mut *config };
        if cfg.version.major != RGSADDLE_ABI_MAJOR {
            return super::RGSADDLE_ABI_MISMATCH;
        }
        let bytes = unsafe { std::slice::from_raw_parts(bytes, len) };
        let message = match crate::conf::read_framed(bytes) {
            Ok(message) => message,
            Err(_) => return RGSADDLE_INVALID_PARAMETER,
        };
        let patch = match message.get_root::<crate::conf::band_capnp::band_patch::Reader<'_>>() {
            Ok(patch) => patch,
            Err(_) => return RGSADDLE_INVALID_PARAMETER,
        };
        let method_explicit = match crate::conf::band_patch_method_is_set(patch) {
            Ok(set) => set,
            Err(_) => return RGSADDLE_INVALID_PARAMETER,
        };
        let mut rust = band_from_c(cfg);
        let before = rust.clone();
        if crate::conf::apply_band_patch(&mut rust, patch).is_err() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        if commit_band(cfg, &before, &rust, method_explicit).is_err() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        RGSADDLE_OK
    }

    pub unsafe fn apply_minmode(
        config: *mut RgsaddleMinModeConfig,
        bytes: *const u8,
        len: usize,
    ) -> i32 {
        if config.is_null() || bytes.is_null() || len == 0 {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let cfg = unsafe { &mut *config };
        if cfg.version.major != RGSADDLE_ABI_MAJOR {
            return super::RGSADDLE_ABI_MISMATCH;
        }
        let bytes = unsafe { std::slice::from_raw_parts(bytes, len) };
        let message = match crate::conf::read_framed(bytes) {
            Ok(message) => message,
            Err(_) => return RGSADDLE_INVALID_PARAMETER,
        };
        let patch = match message
            .get_root::<crate::conf::minmode_capnp::saddle_search_patch::Reader<'_>>()
        {
            Ok(patch) => patch,
            Err(_) => return RGSADDLE_INVALID_PARAMETER,
        };
        let method_explicit = match crate::conf::saddle_patch_method_is_set(patch) {
            Ok(set) => set,
            Err(_) => return RGSADDLE_INVALID_PARAMETER,
        };
        let Some(mut rust) = minmode_config_from(cfg) else {
            return RGSADDLE_INVALID_PARAMETER;
        };
        let before = rust.clone();
        if crate::conf::apply_minmode_patch(&mut rust, patch).is_err() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        if commit_minmode(cfg, &before, &rust, method_explicit).is_err() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        RGSADDLE_OK
    }
}

/// Overlay a framed `rgconf` `BandPatch` onto a flat band config.
///
/// Fields the patch leaves unset stay as they are. A set field the flat
/// struct cannot store leaves `config` unchanged and returns
/// [`RGSADDLE_INVALID_PARAMETER`].
///
/// # Safety
///
/// `config` must point at a writable [`RgsaddleBandConfig`]. `bytes` must
/// point at `len` initialized bytes, one framed Cap'n Proto message.
///
/// # Errors
///
/// Returns [`RGSADDLE_INVALID_PARAMETER`] for a null pointer, an empty
/// buffer, or a patch that does not fit the flat struct, and
/// [`RGSADDLE_ABI_MISMATCH`] when `config.version.major` is not
/// [`RGSADDLE_ABI_MAJOR`].
#[cfg(all(feature = "capi", feature = "conf"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_config_apply_capnp(
    config: *mut RgsaddleBandConfig,
    bytes: *const u8,
    len: usize,
) -> i32 {
    unsafe { capnp_conf::apply_band(config, bytes, len) }
}

/// Overlay a framed `rgconf` `SaddleSearchPatch` onto a flat min-mode config.
///
/// Fields the patch leaves unset stay as they are. A set field the flat
/// struct cannot store leaves `config` unchanged and returns
/// [`RGSADDLE_INVALID_PARAMETER`]. L-BFGS memory other than 20 does not fit
/// this struct.
///
/// # Safety
///
/// `config` must point at a writable [`RgsaddleMinModeConfig`]. `bytes`
/// must point at `len` initialized bytes, one framed Cap'n Proto message.
///
/// # Errors
///
/// Returns [`RGSADDLE_INVALID_PARAMETER`] for a null pointer, an empty
/// buffer, or a patch that does not fit the flat struct, and
/// [`RGSADDLE_ABI_MISMATCH`] when `config.version.major` is not
/// [`RGSADDLE_ABI_MAJOR`].
#[cfg(all(feature = "capi", feature = "conf"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_config_apply_capnp(
    config: *mut RgsaddleMinModeConfig,
    bytes: *const u8,
    len: usize,
) -> i32 {
    unsafe { capnp_conf::apply_minmode(config, bytes, len) }
}

mod path_seed;
pub use path_seed::*;
mod indexk;
pub use indexk::*;
mod landscape;
pub use landscape::*;
mod pafi_ohtst;
pub use pafi_ohtst::*;
pub(crate) mod rgflux;
mod sessions;
pub use sessions::*;
mod design;
pub use design::*;
mod irc_endpoints;
pub use irc_endpoints::*;
mod irc_launch;
pub use irc_launch::*;
mod irc_relax;
pub use irc_relax::*;
mod quickmin;
pub use quickmin::*;
mod fire;
pub use fire::*;
mod saddle_index;
pub use saddle_index::*;
mod solid;
pub use solid::*;
mod stencil;
pub use stencil::*;
mod dimer;
pub use dimer::*;
mod dlpack;
pub use dlpack::*;
#[cfg(feature = "descriptor-core")]
mod descriptor_band;
#[cfg(feature = "descriptor-core")]
pub use descriptor_band::*;

#[cfg(test)]
mod lengths {
    use super::f64_len;

    #[test]
    fn a_length_is_the_product_of_its_factors() {
        assert_eq!(f64_len(&[]), Some(1));
        assert_eq!(f64_len(&[3, 4]), Some(12));
        assert_eq!(f64_len(&[7, 3, 0]), Some(0));
    }

    #[test]
    fn a_negative_factor_has_no_length() {
        assert_eq!(f64_len(&[-1]), None);
        assert_eq!(f64_len(&[3, -2]), None);
    }

    #[test]
    fn a_length_past_a_slice_has_no_length() {
        assert_eq!(f64_len(&[3, i64::MAX]), None);
        let doubles = isize::MAX.unsigned_abs() / std::mem::size_of::<f64>();
        let fits = i64::try_from(doubles).unwrap();
        assert_eq!(f64_len(&[fits]), Some(doubles));
        assert_eq!(f64_len(&[fits + 1]), None);
    }
}

#[cfg(test)]
mod spline_c_abi {
    use super::{
        RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR, RGSADDLE_INVALID_PARAMETER, RGSADDLE_NON_FINITE,
        RGSADDLE_OK, RgsaddleBandConfig, RgsaddleVersion, SPLINE_TANGENT_MINOR, parse_band_config,
        rgsaddle_spline_resample,
    };
    use crate::tangent::TangentKind;

    fn config(minor: u32, tangent: i32) -> RgsaddleBandConfig {
        RgsaddleBandConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor,
            },
            flags: 0,
            tangent,
            spring: 0,
            projection: 1,
            method: 0,
            spring_k: 0.1,
            spring_ks: std::ptr::null(),
            ci_trigger_factor: 0.0,
            ci_trigger_force: 0.0,
            cell: std::ptr::null(),
            force_tol: 1e-3,
            max_move: 0.2,
            memory: 0,
        }
    }

    fn parsed_tangent(minor: u32, tangent: i32) -> TangentKind {
        let cfg = config(minor, tangent);
        let parsed = unsafe { parse_band_config(&cfg, 3, 3, None) }.expect("band config parses");
        parsed.config.tangent
    }

    #[test]
    fn a_minor_before_the_spline_field_keeps_the_improved_tangent() {
        const { assert!(SPLINE_TANGENT_MINOR == 70) };
        const { assert!(RGSADDLE_ABI_MINOR >= SPLINE_TANGENT_MINOR) };
        assert_eq!(
            parsed_tangent(SPLINE_TANGENT_MINOR - 1, 2),
            TangentKind::Improved
        );
        assert_eq!(parsed_tangent(SPLINE_TANGENT_MINOR, 2), TangentKind::Spline);
        assert_eq!(parsed_tangent(RGSADDLE_ABI_MINOR, 2), TangentKind::Spline);
        assert_eq!(parsed_tangent(RGSADDLE_ABI_MINOR, 1), TangentKind::Improved);
        assert_eq!(parsed_tangent(RGSADDLE_ABI_MINOR, 0), TangentKind::Simple);
    }

    unsafe fn resample(n_images: i64, n_atoms: i64, positions: *mut f64, cell: *const f64) -> i32 {
        unsafe { rgsaddle_spline_resample(n_images, n_atoms, positions, cell) }
    }

    #[test]
    fn spline_resample_returns_the_documented_errors() {
        unsafe {
            let mut band = vec![0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 1.0, 0.0, 0.0];
            assert_eq!(
                resample(3, 1, band.as_mut_ptr(), std::ptr::null()),
                RGSADDLE_OK
            );
            assert!((band[3] - 0.5).abs() < 1e-12);
            assert_eq!(band[0], 0.0);
            assert_eq!(band[6], 1.0);

            let mut kept = vec![0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 1.0, 0.0, 0.0];
            let invalid = [
                resample(3, 1, std::ptr::null_mut(), std::ptr::null()),
                resample(2, 1, kept.as_mut_ptr(), std::ptr::null()),
                resample(3, 0, kept.as_mut_ptr(), std::ptr::null()),
                resample(-1, 1, kept.as_mut_ptr(), std::ptr::null()),
                resample(i64::MAX, i64::MAX, kept.as_mut_ptr(), std::ptr::null()),
            ];
            assert!(invalid.iter().all(|rc| *rc == RGSADDLE_INVALID_PARAMETER));
            assert_eq!(kept, [0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 1.0, 0.0, 0.0]);

            kept[4] = f64::NAN;
            let nan_bits = kept.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                resample(3, 1, kept.as_mut_ptr(), std::ptr::null()),
                RGSADDLE_INVALID_PARAMETER
            );
            assert_eq!(
                kept.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                nan_bits
            );

            let mut flat = vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
            assert_eq!(
                resample(3, 1, flat.as_mut_ptr(), std::ptr::null()),
                RGSADDLE_INVALID_PARAMETER
            );
            assert_eq!(flat, [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);

            let mut repeated = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
            assert_eq!(
                resample(3, 1, repeated.as_mut_ptr(), std::ptr::null()),
                RGSADDLE_INVALID_PARAMETER
            );
            assert_eq!(repeated, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

            let cell = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, f64::INFINITY];
            let mut finite = vec![0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 1.0, 0.0, 0.0];
            assert_eq!(
                resample(3, 1, finite.as_mut_ptr(), cell.as_ptr()),
                RGSADDLE_INVALID_PARAMETER
            );
            assert_eq!(finite, [0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 1.0, 0.0, 0.0]);

            let mut huge = vec![0.0, 0.0, 0.0, 1e308, 0.0, 0.0, -1e308, 0.0, 0.0];
            let huge_before = huge.clone();
            assert_eq!(
                resample(3, 1, huge.as_mut_ptr(), std::ptr::null()),
                RGSADDLE_NON_FINITE
            );
            assert_eq!(huge, huge_before);
        }
    }
}
