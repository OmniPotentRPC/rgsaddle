//! C entry points for the saddle-index certification (ABI minor 40).

use super::*;
use crate::saddle_index::{SaddleEscape, SaddleIndex, saddle_index, saddle_index_certificate};

#[repr(C)]
/// The RgsaddleSaddleCheck.
pub struct RgsaddleSaddleCheck {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// Vectors that enter the Krylov space per expansion.
    pub block: i32,
    /// Lowest curvatures resolved.
    pub lowest: i32,
    /// Hessian actions one certification may spend.
    pub max_actions: i32,
    /// 0 forward differences, 1 central.
    pub difference: i32,
    /// Finite-difference displacement of the actions.
    pub dr: f64,
    /// Ritz residual each resolved pair meets.
    pub residual_tol: f64,
    /// A curvature under `-negative_tol` counts as negative.
    pub negative_tol: f64,
    /// Seed of the pseudo-random start vectors.
    pub seed: u64,
    /// Pushes off a saddle of index two or more; 0 for none.
    pub escape_attempts: i32,
    /// The reserved.
    pub reserved: i32,
    /// Largest per-atom displacement of the first push.
    pub escape_push: f64,
}

#[repr(C)]
/// The RgsaddleSaddleIndex.
pub struct RgsaddleSaddleIndex {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// 1 when a certificate holds for the current point.
    pub certified: i32,
    /// Curvatures under `-negative_tol`.
    pub index: i32,
    /// The index is settled. 0 when `max_actions` ran out first, and then the
    /// index is a lower bound.
    pub converged: i32,
    /// Curvatures resolved.
    pub n_curvatures: i32,
    /// Surface evaluations of this certificate.
    pub evaluations: i64,
    /// Surface evaluations of every certificate and push of the session.
    pub total_evaluations: i64,
    /// Escape pushes of the session.
    pub escapes: i64,
}

fn stamp() -> RgsaddleVersion {
    RgsaddleVersion {
        major: RGSADDLE_ABI_MAJOR,
        minor: RGSADDLE_ABI_MINOR,
    }
}

/// The check a C config asks for, or the status that refuses it.
fn check_from(cfg: &RgsaddleSaddleCheck) -> Result<SaddleIndexCheck, i32> {
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return Err(RGSADDLE_ABI_MISMATCH);
    }
    let count = |v: i32| usize::try_from(v).map_err(|_| RGSADDLE_INVALID_PARAMETER);
    let difference = match cfg.difference {
        0 => FiniteDifference::Forward,
        1 => FiniteDifference::Central,
        _ => return Err(RGSADDLE_INVALID_PARAMETER),
    };
    let attempts = count(cfg.escape_attempts)?;
    let escape = (attempts > 0).then(|| {
        SaddleEscape::default()
            .with_push(cfg.escape_push)
            .with_max_attempts(attempts)
    });
    let check = SaddleIndexCheck::default()
        .with_block(count(cfg.block)?)
        .with_lowest(count(cfg.lowest)?)
        .with_max_actions(count(cfg.max_actions)?)
        .with_difference(difference)
        .with_dr(cfg.dr)
        .with_residual_tol(cfg.residual_tol)
        .with_negative_tol(cfg.negative_tol)
        .with_seed(cfg.seed)
        .with_escape(escape);
    check.validate().map_err(|_| RGSADDLE_INVALID_PARAMETER)?;
    Ok(check)
}

/// # Safety
/// `check` is null or a live config.
pub(super) unsafe fn optional_check(
    check: *const RgsaddleSaddleCheck,
) -> Result<Option<SaddleIndexCheck>, i32> {
    if check.is_null() {
        return Ok(None);
    }
    check_from(unsafe { &*check }).map(Some)
}

/// # Safety
/// `out` is null or writable; `curvatures` addresses `capacity` doubles
/// when `capacity` is positive.
pub(super) unsafe fn write_index(
    index: Option<&SaddleIndex>,
    total: usize,
    escapes: usize,
    out: *mut RgsaddleSaddleIndex,
    curvatures: *mut f64,
    capacity: i64,
) -> i32 {
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    if capacity < 0 || (capacity > 0 && curvatures.is_null()) {
        return RGSADDLE_SHAPE;
    }
    let clamp = |v: usize| i32::try_from(v).unwrap_or(i32::MAX);
    let wide = |v: usize| i64::try_from(v).unwrap_or(i64::MAX);
    let report = RgsaddleSaddleIndex {
        version: stamp(),
        flags: 0,
        certified: i32::from(index.is_some()),
        index: index.map_or(0, |i| clamp(i.index)),
        converged: index.map_or(0, |i| i32::from(i.converged)),
        n_curvatures: index.map_or(0, |i| clamp(i.curvatures.len())),
        evaluations: index.map_or(0, |i| wide(i.evaluations)),
        total_evaluations: wide(total),
        escapes: wide(escapes),
    };
    unsafe { out.write(report) };
    if let Some(index) = index {
        let n = index.curvatures.len().min(capacity as usize);
        if n > 0 {
            unsafe { slice::from_raw_parts_mut(curvatures, n) }
                .copy_from_slice(&index.curvatures[..n]);
        }
    }
    RGSADDLE_OK
}

/// The default check, stamped, with the escape off.
///
/// # Safety
/// `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_saddle_check_default(out: *mut RgsaddleSaddleCheck) -> i32 {
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let check = SaddleIndexCheck::default();
    let escape = SaddleEscape::default();
    let value = RgsaddleSaddleCheck {
        version: stamp(),
        flags: 0,
        block: check.block as i32,
        lowest: check.lowest as i32,
        max_actions: check.max_actions as i32,
        difference: 0,
        dr: check.dr,
        residual_tol: check.residual_tol,
        negative_tol: check.negative_tol,
        seed: check.seed,
        escape_attempts: 0,
        reserved: 0,
        escape_push: escape.push,
    };
    unsafe { out.write(value) };
    RGSADDLE_OK
}

/// Replace the band's saddle check; null turns it off.
///
/// # Safety
/// `band` is a live session or null; `check` is null or a live config.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_saddle_check(
    band: *mut RgsaddleBand,
    check: *const RgsaddleSaddleCheck,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let check = match unsafe { optional_check(check) } {
        Ok(check) => check,
        Err(rc) => return rc,
    };
    match unsafe { &mut *band }.session.set_saddle_check(check) {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// The certificate of the band's climbing image.
///
/// # Safety
/// `band` is a live session or null; `out` is null or writable and
/// `curvatures` addresses `capacity` doubles when `capacity` is positive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_saddle_index(
    band: *const RgsaddleBand,
    out: *mut RgsaddleSaddleIndex,
    curvatures: *mut f64,
    capacity: i64,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let session = &unsafe { &*band }.session;
    unsafe {
        write_index(
            session.saddle_index(),
            session.saddle_evaluations(),
            session.saddle_escapes(),
            out,
            curvatures,
            capacity,
        )
    }
}

/// Replace the min-mode session's saddle check; null turns it off.
///
/// # Safety
/// `session` is a live session or null; `check` is null or a live config.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_set_saddle_check(
    session: *mut RgsaddleMinMode,
    check: *const RgsaddleSaddleCheck,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let check = match unsafe { optional_check(check) } {
        Ok(check) => check,
        Err(rc) => return rc,
    };
    match unsafe { &mut *session }.session.set_saddle_check(check) {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// The certificate of the min-mode session's position.
///
/// # Safety
/// `session` is a live session or null; `out` is null or writable and
/// `curvatures` addresses `capacity` doubles when `capacity` is positive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_saddle_index(
    session: *const RgsaddleMinMode,
    out: *mut RgsaddleSaddleIndex,
    curvatures: *mut f64,
    capacity: i64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let session = &unsafe { &*session }.session;
    unsafe {
        write_index(
            session.saddle_index(),
            session.saddle_evaluations(),
            session.saddle_escapes(),
            out,
            curvatures,
            capacity,
        )
    }
}

/// Certify one point.
///
/// # Safety
/// `position` and, when non-null, `gradient` and `mode` address
/// `3 * n_atoms` doubles, `fixed` `n_atoms` bytes; `check` is null or a
/// live config; `out` is null or writable and `curvatures` addresses
/// `capacity` doubles when `capacity` is positive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_saddle_index(
    check: *const RgsaddleSaddleCheck,
    n_atoms: i64,
    position: *const f64,
    gradient: *const f64,
    mode: *const f64,
    fixed: *const u8,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    out: *mut RgsaddleSaddleIndex,
    curvatures: *mut f64,
    capacity: i64,
) -> i32 {
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    if capacity < 0 || (capacity > 0 && curvatures.is_null()) {
        return RGSADDLE_SHAPE;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    if position.is_null() || n_atoms < 1 {
        return RGSADDLE_SHAPE;
    }
    let check = match unsafe { optional_check(check) } {
        Ok(check) => check.unwrap_or_default(),
        Err(rc) => return rc,
    };
    let Some(dof) = super::f64_len(&[3, n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let read = |p: *const f64| {
        (!p.is_null()).then(|| Array1::from(unsafe { slice::from_raw_parts(p, dof) }.to_vec()))
    };
    let Some(x) = read(position) else {
        return RGSADDLE_SHAPE;
    };
    let g = read(gradient);
    let m = read(mode);
    let mask = if fixed.is_null() {
        Vec::new()
    } else {
        match unsafe { fixed_mask(fixed, n_atoms) } {
            Some(mask) => mask,
            None => return RGSADDLE_INVALID_PARAMETER,
        }
    };
    let cs = CSurface::point(f, user, n_atoms);
    match saddle_index(
        &check,
        &cs,
        x.view(),
        g.as_ref().map(|g| g.view()),
        m.as_ref().map(|m| m.view()),
        &mask,
    ) {
        Ok(index) => unsafe {
            write_index(
                Some(&index),
                index.evaluations,
                0,
                out,
                curvatures,
                capacity,
            )
        },
        Err(e) => status_of(&e),
    }
}

struct HvpOnlySurface {
    hvp: RgsaddleMinmodeHvpFn,
    user: *mut c_void,
}

// SAFETY: the host owns the thread safety of its user pointer and callback.
// Certification invokes the callback only on the thread that entered the call.
unsafe impl Sync for HvpOnlySurface {}
unsafe impl Send for HvpOnlySurface {}

impl PointSurface for HvpOnlySurface {
    fn eval(&self, _x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Err(SaddleError::Invalid(
            "surface callback is required when gradient or finite-difference actions are needed"
                .into(),
        ))
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        if x.len() != v.len() {
            return Err(SaddleError::Shape(
                "saddle index Hessian product length was refused".into(),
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
        callback_status(rc, "saddle index Hessian product")?;
        finite_action(&action, "saddle index Hessian product")?;
        Ok(Some(Array1::from(action)))
    }
}

/// Certify one point, returning optional Ritz mode vectors and accepting an
/// optional analytic Hessian-vector product callback (ABI minor 86).
///
/// # Safety
/// `position` and, when non-null, `gradient` and `mode` address `3 * n_atoms`
/// doubles; `fixed` addresses `n_atoms` bytes when non-null; `check` is null
/// or a live config; `out` is null or writable; `curvatures` addresses
/// `capacity` doubles when `capacity` is positive; `modes` addresses
/// `mode_capacity * 3 * n_atoms` doubles when `mode_capacity` is positive.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsaddle_saddle_index_with_modes(
    check: *const RgsaddleSaddleCheck,
    n_atoms: i64,
    position: *const f64,
    gradient: *const f64,
    mode: *const f64,
    fixed: *const u8,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    hvp: Option<RgsaddleMinmodeHvpFn>,
    hvp_user: *mut c_void,
    out: *mut RgsaddleSaddleIndex,
    curvatures: *mut f64,
    capacity: i64,
    modes: *mut f64,
    mode_capacity: i64,
) -> i32 {
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    if capacity < 0
        || (capacity > 0 && curvatures.is_null())
        || mode_capacity < 0
        || (mode_capacity > 0 && modes.is_null())
    {
        return RGSADDLE_SHAPE;
    }
    if position.is_null() || n_atoms < 1 {
        return RGSADDLE_SHAPE;
    }
    if surface.is_none() && (hvp.is_none() || gradient.is_null()) {
        return RGSADDLE_NULL_SURFACE;
    }
    let check = match unsafe { optional_check(check) } {
        Ok(check) => check.unwrap_or_default(),
        Err(rc) => return rc,
    };
    let Some(dof) = super::f64_len(&[3, n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let read = |p: *const f64| {
        (!p.is_null()).then(|| Array1::from(unsafe { slice::from_raw_parts(p, dof) }.to_vec()))
    };
    let Some(x) = read(position) else {
        return RGSADDLE_SHAPE;
    };
    let g = read(gradient);
    let m = read(mode);
    let mask = if fixed.is_null() {
        Vec::new()
    } else {
        match unsafe { fixed_mask(fixed, n_atoms) } {
            Some(mask) => mask,
            None => return RGSADDLE_INVALID_PARAMETER,
        }
    };
    let cert = match (surface, hvp) {
        (Some(f), Some(h)) => {
            let cs = CSurface::point(f, user, n_atoms);
            let wrapped = PointHvp {
                inner: &cs,
                hvp: h,
                user: hvp_user,
            };
            saddle_index_certificate(
                &check,
                &wrapped,
                x.view(),
                g.as_ref().map(|g| g.view()),
                m.as_ref().map(|m| m.view()),
                &mask,
            )
        }
        (Some(f), None) => {
            let cs = CSurface::point(f, user, n_atoms);
            saddle_index_certificate(
                &check,
                &cs,
                x.view(),
                g.as_ref().map(|g| g.view()),
                m.as_ref().map(|m| m.view()),
                &mask,
            )
        }
        (None, Some(h)) => {
            let wrapped = HvpOnlySurface {
                hvp: h,
                user: hvp_user,
            };
            saddle_index_certificate(
                &check,
                &wrapped,
                x.view(),
                g.as_ref().map(|g| g.view()),
                m.as_ref().map(|m| m.view()),
                &mask,
            )
        }
        (None, None) => return RGSADDLE_NULL_SURFACE,
    };
    match cert {
        Ok(cert) => {
            let rc = unsafe {
                write_index(
                    Some(&cert.index),
                    cert.index.evaluations,
                    0,
                    out,
                    curvatures,
                    capacity,
                )
            };
            if rc != RGSADDLE_OK {
                return rc;
            }
            if mode_capacity > 0 {
                let take = usize::try_from(mode_capacity)
                    .unwrap_or(usize::MAX)
                    .min(cert.vectors.len());
                for (row, vec) in cert.vectors.iter().take(take).enumerate() {
                    let dst = unsafe { modes.add(row * dof) };
                    unsafe { write_doubles(dst, dof, vec.iter().copied()) };
                }
            }
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

struct BatchedPointCSurface(CSurface);

impl PointSurface for BatchedPointCSurface {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        crate::minmode::PointSurface::eval(&self.0, x)
    }

    fn batches_eval(&self) -> bool {
        true
    }

    fn eval_batch(&self, points: ArrayView2<f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        self.0.eval_point_batch(points)
    }
}

fn call_hvp_batch(
    hvp: RgsaddleMinmodeHvpBatchFn,
    user: *mut c_void,
    x: ArrayView1<f64>,
    directions: ArrayView2<f64>,
) -> Result<Option<Array2<f64>>, SaddleError> {
    let n_dirs = directions.nrows();
    let dof = x.len();
    if directions.ncols() != dof {
        return Err(SaddleError::Shape(
            "saddle index batched Hessian product width was refused".into(),
        ));
    }
    if n_dirs == 0 {
        return Ok(None);
    }
    let pos = x.to_vec();
    let mut dirs = Vec::with_capacity(n_dirs * dof);
    for row in directions.rows() {
        dirs.extend(row.iter().copied());
    }
    let mut actions = vec![f64::NAN; n_dirs * dof];
    let rc = hvp(
        user,
        n_dirs as i64,
        dof as i64,
        pos.as_ptr(),
        dirs.as_ptr(),
        actions.as_mut_ptr(),
    );
    callback_status(rc, "saddle index batched Hessian product")?;
    finite_action(&actions, "saddle index batched Hessian product")?;
    Array2::from_shape_vec((n_dirs, dof), actions)
        .map(Some)
        .map_err(|_| SaddleError::Shape("saddle index batched Hessian product shape".into()))
}

struct PointHvpBatch<'a, S: ?Sized> {
    inner: &'a S,
    hvp_batch: RgsaddleMinmodeHvpBatchFn,
    user: *mut c_void,
}

// SAFETY: the host owns the thread safety of its user pointer and callback.
// Certification invokes the callback only on the thread that entered the call.
unsafe impl<S: ?Sized + Sync> Sync for PointHvpBatch<'_, S> {}
unsafe impl<S: ?Sized + Sync> Send for PointHvpBatch<'_, S> {}

impl<S: PointSurface + ?Sized> PointSurface for PointHvpBatch<'_, S> {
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
        let mut mat = Array2::zeros((1, v.len()));
        mat.row_mut(0).assign(&v);
        Ok(call_hvp_batch(self.hvp_batch, self.user, x, mat.view())?.map(|m| m.row(0).to_owned()))
    }

    fn hessian_vectors_batch(
        &self,
        x: ArrayView1<f64>,
        directions: ArrayView2<f64>,
    ) -> Result<Option<Array2<f64>>, SaddleError> {
        call_hvp_batch(self.hvp_batch, self.user, x, directions)
    }
}

struct HvpBatchOnlySurface {
    hvp_batch: RgsaddleMinmodeHvpBatchFn,
    user: *mut c_void,
}

// SAFETY: the host owns the thread safety of its user pointer and callback.
// Certification invokes the callback only on the thread that entered the call.
unsafe impl Sync for HvpBatchOnlySurface {}
unsafe impl Send for HvpBatchOnlySurface {}

impl PointSurface for HvpBatchOnlySurface {
    fn eval(&self, _x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Err(SaddleError::Invalid(
            "surface callback is required when gradient or finite-difference actions are needed"
                .into(),
        ))
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let mut mat = Array2::zeros((1, v.len()));
        mat.row_mut(0).assign(&v);
        Ok(call_hvp_batch(self.hvp_batch, self.user, x, mat.view())?.map(|m| m.row(0).to_owned()))
    }

    fn hessian_vectors_batch(
        &self,
        x: ArrayView1<f64>,
        directions: ArrayView2<f64>,
    ) -> Result<Option<Array2<f64>>, SaddleError> {
        call_hvp_batch(self.hvp_batch, self.user, x, directions)
    }
}

/// Certify one point with optional Ritz mode vectors using batched surface
/// requests (`n_images >= 1`, `image == -1`) and/or a batched analytic
/// Hessian-vector product callback (ABI minor 88).
///
/// # Safety
/// `position` and, when non-null, `gradient` and `mode` address `3 * n_atoms`
/// doubles; `fixed` addresses `n_atoms` bytes when non-null; `check` is null
/// or a live config; `out` is null or writable; `curvatures` addresses
/// `capacity` doubles when `capacity` is positive; `modes` addresses
/// `mode_capacity * 3 * n_atoms` doubles when `mode_capacity` is positive.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsaddle_saddle_index_with_modes_batched(
    check: *const RgsaddleSaddleCheck,
    n_atoms: i64,
    position: *const f64,
    gradient: *const f64,
    mode: *const f64,
    fixed: *const u8,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    hvp_batch: Option<RgsaddleMinmodeHvpBatchFn>,
    hvp_user: *mut c_void,
    out: *mut RgsaddleSaddleIndex,
    curvatures: *mut f64,
    capacity: i64,
    modes: *mut f64,
    mode_capacity: i64,
) -> i32 {
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    if capacity < 0
        || (capacity > 0 && curvatures.is_null())
        || mode_capacity < 0
        || (mode_capacity > 0 && modes.is_null())
    {
        return RGSADDLE_SHAPE;
    }
    if position.is_null() || n_atoms < 1 {
        return RGSADDLE_SHAPE;
    }
    if surface.is_none() && (hvp_batch.is_none() || gradient.is_null()) {
        return RGSADDLE_NULL_SURFACE;
    }
    let check = match unsafe { optional_check(check) } {
        Ok(check) => check.unwrap_or_default(),
        Err(rc) => return rc,
    };
    let Some(dof) = super::f64_len(&[3, n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let read = |p: *const f64| {
        (!p.is_null()).then(|| Array1::from(unsafe { slice::from_raw_parts(p, dof) }.to_vec()))
    };
    let Some(x) = read(position) else {
        return RGSADDLE_SHAPE;
    };
    let g = read(gradient);
    let m = read(mode);
    let mask = if fixed.is_null() {
        Vec::new()
    } else {
        match unsafe { fixed_mask(fixed, n_atoms) } {
            Some(mask) => mask,
            None => return RGSADDLE_INVALID_PARAMETER,
        }
    };
    let cert = match (surface, hvp_batch) {
        (Some(f), Some(h)) => {
            let cs = BatchedPointCSurface(CSurface::point(f, user, n_atoms));
            let wrapped = PointHvpBatch {
                inner: &cs,
                hvp_batch: h,
                user: hvp_user,
            };
            saddle_index_certificate(
                &check,
                &wrapped,
                x.view(),
                g.as_ref().map(|g| g.view()),
                m.as_ref().map(|m| m.view()),
                &mask,
            )
        }
        (Some(f), None) => {
            let cs = BatchedPointCSurface(CSurface::point(f, user, n_atoms));
            saddle_index_certificate(
                &check,
                &cs,
                x.view(),
                g.as_ref().map(|g| g.view()),
                m.as_ref().map(|m| m.view()),
                &mask,
            )
        }
        (None, Some(h)) => {
            let wrapped = HvpBatchOnlySurface {
                hvp_batch: h,
                user: hvp_user,
            };
            saddle_index_certificate(
                &check,
                &wrapped,
                x.view(),
                g.as_ref().map(|g| g.view()),
                m.as_ref().map(|m| m.view()),
                &mask,
            )
        }
        (None, None) => return RGSADDLE_NULL_SURFACE,
    };
    match cert {
        Ok(cert) => {
            let rc = unsafe {
                write_index(
                    Some(&cert.index),
                    cert.index.evaluations,
                    0,
                    out,
                    curvatures,
                    capacity,
                )
            };
            if rc != RGSADDLE_OK {
                return rc;
            }
            if mode_capacity > 0 {
                let take = usize::try_from(mode_capacity)
                    .unwrap_or(usize::MAX)
                    .min(cert.vectors.len());
                for (row, vec) in cert.vectors.iter().take(take).enumerate() {
                    let dst = unsafe { modes.add(row * dof) };
                    unsafe { write_doubles(dst, dof, vec.iter().copied()) };
                }
            }
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}
