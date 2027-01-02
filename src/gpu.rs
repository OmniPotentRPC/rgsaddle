//! Sella `_gpu.py`: optional GPU eigh / QR / project.
//!
//! The device waist is an rgmin [`rgmin::vecops::Vector`] tagged with a
//! dlpk CUDA device. This crate does not grow a second GPU stack
//! (no torch). A CUDA tag without a kernel backend is refused and
//! the host Jacobi / Gram-Schmidt path runs, matching `_gpu.py`
//! CPU fallback. Opt-out is `RGSADDLE_DISABLE_GPU` /
//! `SELLA_DISABLE_GPU`. The size floor is `RGSADDLE_GPU_MIN_DIM` /
//! `SELLA_GPU_MIN_DIM` (default 200). A failed CUDA claim records
//! a process-global OOM floor so later calls of that size stay on
//! the host. A failed matrix claim records `A.shape[0]` (`nrows`),
//! not the flattened length. `to_gpu` itself returns `None` when
//! `SELLA_DISABLE_GPU=1`. A missing dlpk kernel is not an OOM.
//!
//! A disable flag is on for the values `1`, `true` or `yes`, in any case,
//! and an unparsable `*_GPU_MIN_DIM` falls back to the default. Matrices
//! are `n x n` or `n x k` `f64` arrays (in practice a Hessian in
//! eV/Angstrom^2) and every function returns the same numbers on the host
//! and on a device. Errors are [`SaddleError::Shape`] for incompatible
//! shapes and [`SaddleError::Solver`] for a failed factorisation.

use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use dlpk::sys::{DLDataType, DLDataTypeCode, DLDevice, DLDeviceType, DLTensor};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgmin::vecops::{Vector, dot};

use crate::eigensolve::exact_eigh;
use crate::error::SaddleError;
use crate::linalg::modified_gram_schmidt;
use crate::minmode::PointSurface;

/// Sella `SELLA_GPU_MIN_DIM` default: matrices with fewer than 200 rows stay on
/// the host.
pub const GPU_MIN_DIM: usize = 200;
/// Alias of [`GPU_MIN_DIM`] (200).
pub const DEFAULT_MIN_DIM: usize = GPU_MIN_DIM;

static OOM_FLOOR: Mutex<Option<usize>> = Mutex::new(None);
static OOM_TEST_LOCK: Mutex<()> = Mutex::new(());

static FAIL_NEXT_CLAIM: AtomicBool = AtomicBool::new(false);

/// Opt-out / size policy from `_gpu.py`. The OOM floor is
/// process-global ([`oom_floor`]), matching Sella `_oom_floor`.
///
/// Non-exhaustive: start from [`GpuPolicy::from_env`] (also the
/// default), [`GpuPolicy::disabled`] or [`GpuPolicy::host`] and chain
/// the `with_*` setters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuPolicy {
    /// False when `RGSADDLE_DISABLE_GPU` or `SELLA_DISABLE_GPU` is set to a true
    /// value (see the module docs). When false the host path always runs.
    pub enabled: bool,
    /// Smallest matrix row count that may be offloaded, from `RGSADDLE_GPU_MIN_DIM`
    /// or `SELLA_GPU_MIN_DIM`; the default is [`GPU_MIN_DIM`].
    pub min_dim: usize,
}

with_setters!(GpuPolicy {
    with_enabled => enabled: val bool,
    with_min_dim => min_dim: val usize,
});

impl Default for GpuPolicy {
    fn default() -> Self {
        Self::from_env()
    }
}

impl GpuPolicy {
    /// Read the Sella / rgsaddle environment gate: `enabled` and `min_dim` from the
    /// variables named in the module docs.
    pub fn from_env() -> Self {
        Self {
            enabled: !env_disabled(),
            min_dim: env_min_dim(),
        }
    }

    /// Disabled policy (as `SELLA_DISABLE_GPU=1`): `enabled` is false and `min_dim`
    /// is [`GPU_MIN_DIM`].
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            min_dim: GPU_MIN_DIM,
        }
    }

    /// A policy restricted to host kernels; the same as [`GpuPolicy::disabled`].
    pub fn host() -> Self {
        Self::disabled()
    }

    /// Whether the size and device policy permit an upload for an `n`-row matrix;
    /// see [`gpu_ok`].
    pub fn ok(self, n: usize) -> bool {
        gpu_ok(&self, n)
    }

    /// Symmetric eigendecomposition under this policy; see [`gpu_eigh`].
    ///
    /// # Errors
    ///
    /// The errors of [`gpu_eigh`].
    pub fn eigh(mut self, a: ArrayView2<f64>) -> Result<(Array1<f64>, Array2<f64>), SaddleError> {
        gpu_eigh(a, &mut self)
    }

    /// Economy QR under this policy; see [`gpu_qr`].
    ///
    /// # Errors
    ///
    /// The errors of [`gpu_qr`].
    pub fn qr(mut self, a: ArrayView2<f64>) -> Result<(Array2<f64>, Array2<f64>), SaddleError> {
        gpu_qr(a, &mut self)
    }

    /// Projection `U^T H U` under this policy; see [`gpu_project`].
    ///
    /// # Errors
    ///
    /// The errors of [`gpu_project`].
    pub fn project(
        mut self,
        h: ArrayView2<f64>,
        u: ArrayView2<f64>,
    ) -> Result<Array2<f64>, SaddleError> {
        gpu_project(h, u, &mut self)
    }

    /// Sella `_gpu_ok(n)`; the method form of [`gpu_ok()`].
    pub fn gpu_ok(&self, n: usize) -> bool {
        gpu_ok(self, n)
    }

    /// Sella `_record_oom(n)`: writes the process-global floor. The policy itself
    /// is not changed.
    pub fn record_oom(&mut self, n: usize) {
        record_oom(n);
    }
}

/// Sella `_gpu_ok(n)`: true when the policy is enabled, a CUDA kernel backend is
/// present ([`cuda_available`]), `n >= policy.min_dim` and `n` is below the
/// process-global OOM floor ([`oom_floor`]) if one is set.
pub fn gpu_ok(policy: &GpuPolicy, n: usize) -> bool {
    policy.enabled
        && cuda_available()
        && n >= policy.min_dim
        && oom_floor().is_none_or(|floor| n < floor)
}

fn flag_disables_gpu(raw: &str) -> bool {
    matches!(raw.to_ascii_lowercase().as_str(), "1" | "true" | "yes")
}

fn min_dim_from_raw(raw: &str) -> Option<usize> {
    raw.parse().ok()
}

fn env_disabled() -> bool {
    for key in ["RGSADDLE_DISABLE_GPU", "SELLA_DISABLE_GPU"] {
        if let Ok(v) = std::env::var(key)
            && flag_disables_gpu(&v)
        {
            return true;
        }
    }
    false
}

fn env_min_dim() -> usize {
    for key in ["RGSADDLE_GPU_MIN_DIM", "SELLA_GPU_MIN_DIM"] {
        if let Ok(v) = std::env::var(key)
            && let Some(n) = min_dim_from_raw(&v)
        {
            return n;
        }
    }
    GPU_MIN_DIM
}

/// Current Sella `_oom_floor`, if any: the smallest row count whose offload failed.
pub fn oom_floor() -> Option<usize> {
    OOM_FLOOR.lock().ok().and_then(|g| *g)
}

/// Sella `_record_oom(n)`: refuse later offload for shapes `>= n`. The floor only
/// ever moves down, so a larger `n` after a smaller one is ignored.
pub fn record_oom(n: usize) {
    if let Ok(mut g) = OOM_FLOOR.lock()
        && g.is_none_or(|floor| n < floor)
    {
        *g = Some(n);
    }
}

/// Drop the process-wide OOM floor (tests).
pub fn clear_oom_floor() {
    if let Ok(mut g) = OOM_FLOOR.lock() {
        *g = None;
    }
}

/// Hold while a test mutates process-wide GPU state (OOM floor or env). The guard
/// releases the lock on drop.
pub fn lock_oom_for_test() -> std::sync::MutexGuard<'static, ()> {
    OOM_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// dlpk CUDA device 0. The only GPU tag this crate will name.
pub fn cuda_device() -> DLDevice {
    DLDevice {
        device_type: DLDeviceType::kDLCUDA,
        device_id: 0,
    }
}

/// True when `Vector::try_on(kDLCUDA)` has a kernel backend. A build without one
/// returns false and all work runs on the host.
pub fn cuda_available() -> bool {
    Vector::try_on(cuda_device(), Array1::zeros(1)).is_ok()
}

/// Next [`to_gpu`] / [`to_gpu_matrix`] claim fails as a CUDA OOM.
///
/// Exercises Sella `_record_oom(A.shape[0])` without a device. The flag is
/// cleared by that next claim, even when the GPU is disabled.
pub fn fail_next_cuda_claim() {
    FAIL_NEXT_CLAIM.store(true, Ordering::SeqCst);
}

/// Sella `to_gpu`: claim host storage for dlpk CUDA.
///
/// `SELLA_DISABLE_GPU=1` (or `RGSADDLE_DISABLE_GPU`) returns `None`
/// and does not upload (`sella/_gpu.py:24-25,61`). A missing CUDA
/// backend is not an OOM. A failed claim after the backend is
/// present records [`record_oom`] with `A.shape[0]`.
///
/// `data` is a flat `f64` array. Returns the uploaded vector, or `None` when the
/// GPU is disabled, no CUDA backend exists, or the claim failed.
pub fn to_gpu(data: Array1<f64>) -> Option<Vector> {
    let n = data.len();
    try_cuda(data, n)
}

/// Flatten `a` and try the CUDA tag.
///
/// A failed claim records [`record_oom`] with `a.nrows()` (Sella
/// `A.shape[0]`), never the flattened `n * n`.
///
/// Returns `None` in the same cases as [`to_gpu`]. The matrix is flattened in row
/// order.
pub fn to_gpu_matrix(a: ArrayView2<f64>) -> Option<Vector> {
    let n = a.nrows();
    let flat = Array1::from_iter(a.iter().copied());
    try_cuda(flat, n)
}

fn try_cuda(data: Array1<f64>, oom_n: usize) -> Option<Vector> {
    if env_disabled() {
        let _ = FAIL_NEXT_CLAIM.swap(false, Ordering::SeqCst);
        return None;
    }
    if FAIL_NEXT_CLAIM.swap(false, Ordering::SeqCst) {
        record_oom(oom_n);
        return None;
    }
    if !cuda_available() {
        return None;
    }
    match Vector::try_on(cuda_device(), data) {
        Ok(v) => Some(v),
        Err(_) => {
            record_oom(oom_n);
            None
        }
    }
}

/// Sella `gpu_eigh_t`: stay on device. No kernel in this build, so the result is
/// always `None`.
///
/// A missing kernel is not a Sella OOM (`RuntimeError`/`MemoryError`).
pub fn gpu_eigh_t(_uploaded: &Vector) -> Option<(Array1<f64>, Array2<f64>)> {
    None
}

/// Sella `gpu_eigh` with the process env policy and global `_oom_floor`. As
/// [`gpu_eigh`] with [`GpuPolicy::from_env`].
///
/// # Errors
///
/// The errors of [`gpu_eigh`].
pub fn gpu_eigh_env(a: ArrayView2<f64>) -> Result<(Array1<f64>, Array2<f64>), SaddleError> {
    gpu_eigh(a, &mut GpuPolicy::from_env())
}

/// Symmetric eigendecomposition of `a`, offloaded when `policy` allows it and the
/// device has a kernel, otherwise [`exact_eigh`] on the host.
///
/// Returns the ascending eigenvalues (length `n`) and the eigenvectors as columns
/// (`n x n`).
///
/// # Errors
///
/// [`SaddleError::Shape`] when `a` is not square, and the errors of
/// [`exact_eigh`].
pub fn gpu_eigh(
    a: ArrayView2<f64>,
    policy: &mut GpuPolicy,
) -> Result<(Array1<f64>, Array2<f64>), SaddleError> {
    if a.nrows() != a.ncols() {
        return Err(SaddleError::Shape("gpu_eigh needs a square matrix".into()));
    }
    let n = a.nrows();
    if policy.gpu_ok(n)
        && let Some(dev) = to_gpu_matrix(a)
        && let Some(pair) = gpu_eigh_t(&dev)
    {
        return Ok(pair);
    }
    exact_eigh(a)
}

/// Economy QR through the host Gram-Schmidt kernel.
///
/// `a` is `n x m`. `Q` is `n x k` with orthonormal columns (Stiefel) and `R = Q^T A`
/// is `k x m`, where `k <= m` is the number of independent columns of `a`.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `a` is empty; [`SaddleError::Solver`] when every
/// column of `a` is numerically zero.
pub fn gpu_qr(
    a: ArrayView2<f64>,
    policy: &mut GpuPolicy,
) -> Result<(Array2<f64>, Array2<f64>), SaddleError> {
    let n = a.nrows();
    if policy.gpu_ok(n) {
        let _ = to_gpu_matrix(a);
    }
    host_qr(a)
}

/// Sella `gpu_project`: `U^T H U` via rgmin vecops reductions.
///
/// `h` is a symmetric `n x n` matrix and `u` an `n x k` basis. Returns the
/// `k x k` projection.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `h` is not square or `u` has a different row count.
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rgsaddle::gpu::{GpuPolicy, gpu_project};
///
/// let hessian = array![[2.0, 0.0], [0.0, -1.0]];
/// let basis = array![[0.0], [1.0]];
/// let mut policy = GpuPolicy::host();
/// let projected = gpu_project(hessian.view(), basis.view(), &mut policy)?;
/// assert_eq!(projected, array![[-1.0]]);
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
pub fn gpu_project(
    h: ArrayView2<f64>,
    u: ArrayView2<f64>,
    policy: &mut GpuPolicy,
) -> Result<Array2<f64>, SaddleError> {
    if h.nrows() != h.ncols() || u.nrows() != h.nrows() {
        return Err(SaddleError::Shape(
            "gpu_project needs square H and matching U rows".into(),
        ));
    }
    let n = h.nrows();
    if policy.gpu_ok(n) {
        let _ = to_gpu_matrix(h);
        let _ = to_gpu_matrix(u);
    }
    Ok(host_project(h, u))
}

/// [`gpu_ok()`] with the environment policy ([`GpuPolicy::from_env`]).
pub fn gpu_ok_env(n: usize) -> bool {
    gpu_ok(&GpuPolicy::from_env(), n)
}

/// [`gpu_qr`] with the environment policy.
///
/// # Errors
///
/// The errors of [`gpu_qr`].
pub fn gpu_qr_env(a: ArrayView2<f64>) -> Result<(Array2<f64>, Array2<f64>), SaddleError> {
    gpu_qr(a, &mut GpuPolicy::from_env())
}

/// [`gpu_project`] with the environment policy.
///
/// # Errors
///
/// The errors of [`gpu_project`].
pub fn gpu_project_env(h: ArrayView2<f64>, u: ArrayView2<f64>) -> Result<Array2<f64>, SaddleError> {
    gpu_project(h, u, &mut GpuPolicy::from_env())
}

/// [`to_gpu`] of a copy of `data`.
pub fn to_gpu_view(data: ndarray::ArrayView1<f64>) -> Option<Vector> {
    to_gpu(data.to_owned())
}

/// [`gpu_eigh`] with an explicit `policy`.
///
/// # Errors
///
/// The errors of [`gpu_eigh`].
pub fn gpu_eigh_with(
    a: ArrayView2<f64>,
    policy: GpuPolicy,
) -> Result<(Array1<f64>, Array2<f64>), SaddleError> {
    policy.eigh(a)
}
/// [`gpu_qr`] with an explicit `policy`.
///
/// # Errors
///
/// The errors of [`gpu_qr`].
pub fn gpu_qr_with(
    a: ArrayView2<f64>,
    policy: GpuPolicy,
) -> Result<(Array2<f64>, Array2<f64>), SaddleError> {
    policy.qr(a)
}
/// [`gpu_project`] with an explicit `policy`.
///
/// # Errors
///
/// The errors of [`gpu_project`].
pub fn gpu_project_with(
    h: ArrayView2<f64>,
    u: ArrayView2<f64>,
    policy: GpuPolicy,
) -> Result<Array2<f64>, SaddleError> {
    policy.project(h, u)
}

fn host_qr(a: ArrayView2<f64>) -> Result<(Array2<f64>, Array2<f64>), SaddleError> {
    if a.ncols() == 0 || a.nrows() == 0 {
        return Err(SaddleError::Shape("gpu_qr needs a nonempty matrix".into()));
    }
    let q = modified_gram_schmidt(a, None, 1e-14);
    if q.ncols() == 0 {
        return Err(SaddleError::Solver("gpu_qr empty range".into()));
    }
    let k = q.ncols();
    let n = a.ncols();
    let mut r = Array2::<f64>::zeros((k, n));
    for i in 0..k {
        for j in 0..n {
            r[(i, j)] = dot(q.column(i), a.column(j));
        }
    }
    Ok((q, r))
}

fn host_project(h: ArrayView2<f64>, u: ArrayView2<f64>) -> Array2<f64> {
    let n = h.nrows();
    let k = u.ncols();
    let mut hu = Array2::<f64>::zeros((n, k));
    for j in 0..k {
        for i in 0..n {
            hu[(i, j)] = dot(h.row(i), u.column(j));
        }
    }
    let mut out = Array2::<f64>::zeros((k, k));
    for i in 0..k {
        for j in 0..k {
            out[(i, j)] = dot(u.column(i), hu.column(j));
        }
    }
    out
}

/// Whether a DLPack device tag can be read and written directly from host
/// memory without an explicit device transfer callback.
///
/// True for `kDLCPU`, `kDLCUDAHost`, `kDLCUDAManaged`, and `kDLROCMHost`.
/// Discrete device tags such as `kDLCUDA` and `kDLROCM` return false so callers
/// never dereference device pointers on the host.
pub fn device_is_host_accessible(device: DLDevice) -> bool {
    rgweave_ir::DlDeviceType::from_raw(device.device_type as i32)
        .is_some_and(rgweave_ir::DlDeviceType::is_host_accessible)
}

/// Validate that `tensor` describes a contiguous `f64` buffer of exactly
/// `expected_len` elements and return its validated `byte_offset`.
///
/// Accepts any positive dimension count whose checked product equals
/// `expected_len` (for example `[3 * n_atoms]` or `[n_atoms, 3]`) with either
/// `strides == NULL` or non-negative C-contiguous strides.
///
/// # Safety
///
/// When `tensor.ndim > 0`, `tensor.shape` must be readable for `tensor.ndim`
/// `i64` elements, and when `tensor.strides` is non-null it must also be
/// readable for `tensor.ndim` `i64` elements.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `expected_len == 0`, `data` or `shape` is null,
/// `dtype` is not 64-bit IEEE float with one lane, `ndim < 1`, any dimension is
/// non-positive, the product overflows or differs from `expected_len`, strides
/// are negative or not C-contiguous, `byte_offset` is unaligned or overflows,
/// or a host-accessible pointer is not `align_of::<f64>()`-aligned.
pub unsafe fn validate_f64_dlpack_tensor(
    tensor: &DLTensor,
    expected_len: usize,
) -> Result<usize, SaddleError> {
    if expected_len == 0 {
        return Err(SaddleError::Shape(
            "DLPack tensor length must be positive".into(),
        ));
    }
    let byte_len = expected_len
        .checked_mul(size_of::<f64>())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| SaddleError::Shape("DLPack tensor byte length overflows".into()))?;
    if tensor.data.is_null() {
        return Err(SaddleError::Shape(
            "DLPack tensor data pointer is null".into(),
        ));
    }
    if tensor.dtype.code != DLDataTypeCode::kDLFloat
        || tensor.dtype.bits != 64
        || tensor.dtype.lanes != 1
    {
        return Err(SaddleError::Shape(
            "DLPack tensor dtype must be contiguous float64 with one lane".into(),
        ));
    }
    if tensor.ndim < 1 {
        return Err(SaddleError::Shape(
            "DLPack tensor ndim must be positive".into(),
        ));
    }
    if tensor.shape.is_null() {
        return Err(SaddleError::Shape(
            "DLPack tensor shape pointer is null".into(),
        ));
    }
    let ndim = usize::try_from(tensor.ndim)
        .map_err(|_| SaddleError::Shape("DLPack tensor ndim is invalid".into()))?;
    // SAFETY: Caller guarantees shape has `ndim` readable `i64` entries.
    let shape = unsafe { std::slice::from_raw_parts(tensor.shape, ndim) };
    if shape.iter().any(|&dim| dim <= 0) {
        return Err(SaddleError::Shape(
            "DLPack tensor shape dimensions must be positive".into(),
        ));
    }
    let strides = if tensor.strides.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees non-null strides has `ndim` readable `i64` entries.
        Some(unsafe { std::slice::from_raw_parts(tensor.strides, ndim) })
    };
    let align = align_of::<f64>();
    if !tensor.byte_offset.is_multiple_of(align as u64) {
        return Err(SaddleError::Shape(
            "DLPack tensor byte_offset is not float64-aligned".into(),
        ));
    }
    let byte_offset = usize::try_from(tensor.byte_offset)
        .map_err(|_| SaddleError::Shape("DLPack tensor byte_offset overflows usize".into()))?;
    if byte_offset > isize::MAX as usize {
        return Err(SaddleError::Shape(
            "DLPack tensor byte_offset exceeds isize::MAX".into(),
        ));
    }

    let dl_device_type = rgweave_ir::DlDeviceType::from_raw(tensor.device.device_type as i32)
        .unwrap_or(rgweave_ir::DlDeviceType::Cuda);
    // SAFETY: Caller upholds DLPack tensor pointer validity across this validation scope.
    let view = unsafe {
        rgweave_ir::DlTensorView::from_raw_parts(
            tensor.data,
            rgweave_ir::DlDevice {
                device_type: dl_device_type,
                device_id: tensor.device.device_id,
            },
            rgweave_ir::DlDataType::F64,
            shape,
            strides,
            tensor.byte_offset,
            None,
            false,
        )
    };
    view.validate()
        .map_err(|e| SaddleError::Shape(format!("DLPack tensor view invalid: {e}")))?;
    let total = view
        .element_count()
        .map_err(|e| SaddleError::Shape(format!("DLPack tensor element count invalid: {e}")))?;
    if total != expected_len {
        return Err(SaddleError::Shape(format!(
            "DLPack tensor has {total} elements, expected {expected_len}"
        )));
    }
    if !matches!(view.layout(), rgweave_ir::LayoutKind::Contiguous) {
        return Err(SaddleError::Shape(
            "DLPack tensor must be C-contiguous".into(),
        ));
    }
    if device_is_host_accessible(tensor.device) {
        let base = tensor.data as usize;
        let addr = base
            .checked_add(byte_offset)
            .ok_or_else(|| SaddleError::Shape("DLPack host tensor address overflows".into()))?;
        if addr.checked_add(byte_len).is_none() {
            return Err(SaddleError::Shape(
                "DLPack host tensor extent overflows address space".into(),
            ));
        }
        if !addr.is_multiple_of(align) {
            return Err(SaddleError::Shape(
                "DLPack host tensor data pointer is not float64-aligned".into(),
            ));
        }
    }
    Ok(byte_offset)
}

/// Stream-ordered transfer bridge between two validated contiguous `f64`
/// DLPack tensors of identical length.
///
/// Host-accessible tensors (`kDLCPU`, `kDLCUDAHost`, `kDLCUDAManaged`,
/// `kDLROCMHost`) are accessed directly in place without calling this trait.
/// Discrete device tensors (`kDLCUDA`, `kDLROCM`, and similar) delegate
/// host-to-device and device-to-host copies through this trait so `rgsaddle`
/// stays independent of vendor GPU runtimes.
pub trait DlpackTransfer: Sync {
    /// Copy all elements from `src` into `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Surface`] or [`SaddleError::Solver`] when the
    /// underlying device copy fails.
    fn copy(&self, dst: &mut DLTensor, src: &DLTensor) -> Result<(), SaddleError>;
}

fn host_f64_tensor(ptr: *mut f64, shape: &mut [i64; 1], strides: &mut [i64; 1]) -> DLTensor {
    DLTensor {
        data: ptr.cast::<c_void>(),
        device: DLDevice {
            device_type: DLDeviceType::kDLCPU,
            device_id: 0,
        },
        ndim: 1,
        dtype: DLDataType {
            code: DLDataTypeCode::kDLFloat,
            bits: 64,
            lanes: 1,
        },
        shape: shape.as_mut_ptr(),
        strides: strides.as_mut_ptr(),
        byte_offset: 0,
    }
}

/// Write `src` into a validated contiguous `f64` DLPack tensor `dst`.
///
/// Host-accessible tensors are written directly in place with zero staging
/// copy; discrete device tensors copy through `transfer`.
///
/// # Safety
///
/// `dst` must describe a valid writable buffer of `src.len()` `f64` elements on
/// `dst.device` with valid `shape` (and `strides` when non-null) metadata.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `dst` fails [`validate_f64_dlpack_tensor`],
/// [`SaddleError::Solver`] when `dst` is on a discrete device and `transfer` is
/// `None`, or the error returned by `transfer`.
pub unsafe fn write_f64_dlpack_tensor(
    dst: &mut DLTensor,
    src: &[f64],
    transfer: Option<&dyn DlpackTransfer>,
) -> Result<(), SaddleError> {
    let offset = unsafe { validate_f64_dlpack_tensor(dst, src.len())? };
    if device_is_host_accessible(dst.device) {
        // SAFETY: `validate_f64_dlpack_tensor` checked non-null, alignment,
        // offset, and length; caller guarantees writable backing memory.
        let ptr = unsafe { dst.data.cast::<u8>().add(offset).cast::<f64>() };
        let out = unsafe { std::slice::from_raw_parts_mut(ptr, src.len()) };
        out.copy_from_slice(src);
        return Ok(());
    }
    let Some(xfer) = transfer else {
        return Err(SaddleError::Solver(
            "discrete DLPack tensor write requires a transfer callback".into(),
        ));
    };
    let len_i64 = i64::try_from(src.len())
        .map_err(|_| SaddleError::Shape("DLPack tensor length exceeds i64::MAX".into()))?;
    let mut shape = [len_i64];
    let mut strides = [1_i64];
    let host_src = host_f64_tensor(src.as_ptr().cast_mut(), &mut shape, &mut strides);
    xfer.copy(dst, &host_src)
}

/// Read a validated contiguous `f64` DLPack tensor `src` into `dst`.
///
/// Host-accessible tensors are read directly in place with zero staging copy;
/// discrete device tensors copy through `transfer`.
///
/// # Safety
///
/// `src` must describe a valid readable buffer of `dst.len()` `f64` elements on
/// `src.device` with valid `shape` (and `strides` when non-null) metadata.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `src` fails [`validate_f64_dlpack_tensor`],
/// [`SaddleError::Solver`] when `src` is on a discrete device and `transfer` is
/// `None`, or the error returned by `transfer`.
pub unsafe fn read_f64_dlpack_tensor(
    src: &DLTensor,
    dst: &mut [f64],
    transfer: Option<&dyn DlpackTransfer>,
) -> Result<(), SaddleError> {
    let offset = unsafe { validate_f64_dlpack_tensor(src, dst.len())? };
    if device_is_host_accessible(src.device) {
        // SAFETY: `validate_f64_dlpack_tensor` checked non-null, alignment,
        // offset, and length; caller guarantees readable backing memory.
        let ptr = unsafe { src.data.cast::<u8>().add(offset).cast::<f64>() };
        let input = unsafe { std::slice::from_raw_parts(ptr, dst.len()) };
        dst.copy_from_slice(input);
        return Ok(());
    }
    let Some(xfer) = transfer else {
        return Err(SaddleError::Solver(
            "discrete DLPack tensor read requires a transfer callback".into(),
        ));
    };
    let len_i64 = i64::try_from(dst.len())
        .map_err(|_| SaddleError::Shape("DLPack tensor length exceeds i64::MAX".into()))?;
    let mut shape = [len_i64];
    let mut strides = [1_i64];
    let mut host_dst = host_f64_tensor(dst.as_mut_ptr(), &mut shape, &mut strides);
    xfer.copy(&mut host_dst, src)
}

struct SendDlTensor(DLTensor);

// SAFETY: The caller guarantees the DLPack descriptors and their backing
// device allocations stay alive for the lifetime of `DlpackDeviceWorkspace`
// and are accessed only through the workspace mutex.
unsafe impl Send for SendDlTensor {}

struct DlpackSlots {
    position: SendDlTensor,
    gradient: SendDlTensor,
    vector: Option<SendDlTensor>,
    action: Option<SendDlTensor>,
}

/// Reusable caller-owned DLPack device-buffer workspace for stepping
/// [`crate::sella_saddle::SellaSaddleSession`] and
/// [`crate::minmode::MinModeSession`] without per-step device allocations.
pub struct DlpackDeviceWorkspace {
    n_atoms: usize,
    dof: usize,
    slots: Mutex<DlpackSlots>,
}

impl DlpackDeviceWorkspace {
    /// Validate and bind reusable `position` and `gradient` DLPack tensors for
    /// `n_atoms` atoms (`3 * n_atoms` contiguous `f64` entries each).
    ///
    /// # Safety
    ///
    /// The backing allocations and `shape`/`strides` pointers inside `position`
    /// and `gradient` must remain valid and unaliased for the lifetime of this
    /// workspace.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `n_atoms == 0`, `3 * n_atoms` overflows, or
    /// either tensor fails [`validate_f64_dlpack_tensor`].
    pub unsafe fn new(
        n_atoms: usize,
        position: DLTensor,
        gradient: DLTensor,
    ) -> Result<Self, SaddleError> {
        if n_atoms == 0 {
            return Err(SaddleError::Shape(
                "DLPack workspace requires at least one atom".into(),
            ));
        }
        let dof = n_atoms
            .checked_mul(3)
            .ok_or_else(|| SaddleError::Shape("DLPack workspace dof overflows".into()))?;
        unsafe {
            validate_f64_dlpack_tensor(&position, dof)?;
            validate_f64_dlpack_tensor(&gradient, dof)?;
        }
        Ok(Self {
            n_atoms,
            dof,
            slots: Mutex::new(DlpackSlots {
                position: SendDlTensor(position),
                gradient: SendDlTensor(gradient),
                vector: None,
                action: None,
            }),
        })
    }

    /// Validate and attach reusable `vector` and `action` DLPack tensors for
    /// analytic Hessian-vector product evaluations (`3 * n_atoms` contiguous
    /// `f64` entries each).
    ///
    /// # Safety
    ///
    /// The backing allocations and `shape`/`strides` pointers inside `vector`
    /// and `action` must remain valid for the lifetime of this workspace.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when either tensor fails
    /// [`validate_f64_dlpack_tensor`].
    pub unsafe fn set_hvp_buffers(
        &mut self,
        vector: DLTensor,
        action: DLTensor,
    ) -> Result<(), SaddleError> {
        unsafe {
            validate_f64_dlpack_tensor(&vector, self.dof)?;
            validate_f64_dlpack_tensor(&action, self.dof)?;
        }
        let slots = self
            .slots
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner());
        slots.vector = Some(SendDlTensor(vector));
        slots.action = Some(SendDlTensor(action));
        Ok(())
    }

    /// Number of atoms bound to this workspace.
    pub fn n_atoms(&self) -> usize {
        self.n_atoms
    }

    /// Number of Cartesian degrees of freedom (`3 * n_atoms`).
    pub fn dof(&self) -> usize {
        self.dof
    }

    /// Whether both `vector` and `action` HVP tensors are attached.
    pub fn has_hvp_buffers(&self) -> bool {
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        slots.vector.is_some() && slots.action.is_some()
    }

    /// Whether every bound tensor (including HVP buffers when `include_hvp` is
    /// true) lives on a host-accessible device.
    pub fn all_host_accessible(&self, include_hvp: bool) -> bool {
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let base_ok = device_is_host_accessible(slots.position.0.device)
            && device_is_host_accessible(slots.gradient.0.device);
        if !include_hvp {
            return base_ok;
        }
        base_ok
            && slots
                .vector
                .as_ref()
                .is_some_and(|t| device_is_host_accessible(t.0.device))
            && slots
                .action
                .as_ref()
                .is_some_and(|t| device_is_host_accessible(t.0.device))
    }
}

/// [`PointSurface`] adapter over a reusable [`DlpackDeviceWorkspace`].
///
/// Writes trial Cartesian coordinates into the workspace `position` tensor,
/// invokes the caller's device surface callback to populate scalar energy and
/// the `gradient` tensor, and optionally evaluates analytic Hessian-vector
/// products through the `vector` and `action` tensors.
pub struct DlpackPointSurface<'a, F, H> {
    workspace: &'a DlpackDeviceWorkspace,
    transfer: Option<&'a dyn DlpackTransfer>,
    surface: F,
    hvp: Option<H>,
    evaluations: AtomicUsize,
}

impl<'a, F>
    DlpackPointSurface<'a, F, fn(&DLTensor, &DLTensor, &mut DLTensor) -> Result<(), SaddleError>>
where
    F: Fn(&DLTensor, &mut DLTensor) -> Result<f64, SaddleError> + Sync,
{
    /// Build a DLPack point surface without an analytic HVP callback.
    pub fn new(workspace: &'a DlpackDeviceWorkspace, surface: F) -> Self {
        Self {
            workspace,
            transfer: None,
            surface,
            hvp: None,
            evaluations: AtomicUsize::new(0),
        }
    }
}

impl<'a, F, H> DlpackPointSurface<'a, F, H>
where
    F: Fn(&DLTensor, &mut DLTensor) -> Result<f64, SaddleError> + Sync,
    H: Fn(&DLTensor, &DLTensor, &mut DLTensor) -> Result<(), SaddleError> + Sync,
{
    /// Build a DLPack point surface with an analytic device HVP callback.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `workspace` does not have HVP buffers
    /// attached via [`DlpackDeviceWorkspace::set_hvp_buffers`].
    pub fn new_with_hvp(
        workspace: &'a DlpackDeviceWorkspace,
        surface: F,
        hvp: H,
    ) -> Result<Self, SaddleError> {
        if !workspace.has_hvp_buffers() {
            return Err(SaddleError::Shape(
                "DLPack analytic HVP requires workspace vector and action tensors".into(),
            ));
        }
        Ok(Self {
            workspace,
            transfer: None,
            surface,
            hvp: Some(hvp),
            evaluations: AtomicUsize::new(0),
        })
    }

    /// Attach a stream-ordered transfer bridge for discrete device tensors.
    pub fn set_transfer(&mut self, transfer: &'a dyn DlpackTransfer) {
        self.transfer = Some(transfer);
    }

    /// Number of surface evaluations executed through this adapter.
    pub fn evaluations(&self) -> usize {
        self.evaluations.load(Ordering::Relaxed)
    }
}

impl<F, H> PointSurface for DlpackPointSurface<'_, F, H>
where
    F: Fn(&DLTensor, &mut DLTensor) -> Result<f64, SaddleError> + Sync,
    H: Fn(&DLTensor, &DLTensor, &mut DLTensor) -> Result<(), SaddleError> + Sync,
{
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let dof = self.workspace.dof();
        if x.len() != dof {
            return Err(SaddleError::Shape(format!(
                "DLPack surface expected {dof} coordinates, got {}",
                x.len()
            )));
        }
        let mut slots = self
            .workspace
            .slots
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let owned;
        let x_slice = match x.as_slice() {
            Some(s) => s,
            None => {
                owned = x.to_vec();
                &owned
            }
        };
        let DlpackSlots {
            position, gradient, ..
        } = &mut *slots;
        unsafe { write_f64_dlpack_tensor(&mut position.0, x_slice, self.transfer)? };
        let energy = (self.surface)(&position.0, &mut gradient.0)?;
        self.evaluations.fetch_add(1, Ordering::Relaxed);
        if !energy.is_finite() {
            return Err(SaddleError::NonFinite("dlpack surface energy"));
        }
        let mut grad = vec![0.0; dof];
        unsafe { read_f64_dlpack_tensor(&gradient.0, &mut grad, self.transfer)? };
        if grad.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("dlpack surface gradient"));
        }
        Ok((energy, Array1::from(grad)))
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let Some(hvp) = &self.hvp else {
            return Ok(None);
        };
        let dof = self.workspace.dof();
        if x.len() != dof || v.len() != dof {
            return Err(SaddleError::Shape(format!(
                "DLPack HVP expected {dof} entries, got {} and {}",
                x.len(),
                v.len()
            )));
        }
        let mut slots = self
            .workspace
            .slots
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let DlpackSlots {
            position,
            vector: Some(vector),
            action: Some(action),
            ..
        } = &mut *slots
        else {
            return Err(SaddleError::Shape(
                "DLPack analytic HVP requires workspace vector and action tensors".into(),
            ));
        };
        let owned_x;
        let x_slice = match x.as_slice() {
            Some(s) => s,
            None => {
                owned_x = x.to_vec();
                &owned_x
            }
        };
        let owned_v;
        let v_slice = match v.as_slice() {
            Some(s) => s,
            None => {
                owned_v = v.to_vec();
                &owned_v
            }
        };
        unsafe {
            write_f64_dlpack_tensor(&mut position.0, x_slice, self.transfer)?;
            write_f64_dlpack_tensor(&mut vector.0, v_slice, self.transfer)?;
        }
        hvp(&position.0, &vector.0, &mut action.0)?;
        let mut out = vec![0.0; dof];
        unsafe { read_f64_dlpack_tensor(&action.0, &mut out, self.transfer)? };
        if out.iter().any(|val| !val.is_finite()) {
            return Err(SaddleError::NonFinite("dlpack Hessian product"));
        }
        Ok(Some(Array1::from(out)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use rgmin::manifold::{Manifold, Sphere};
    use rgmin::vecops::nrm2;

    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/common/gpu_environment.rs"
    ));

    #[test]
    fn default_policy_gates_at_two_hundred() {
        if isolated_gpu_test("gpu::tests::default_policy_gates_at_two_hundred", false) {
            return;
        }
        let p = GpuPolicy::default()
            .with_enabled(true)
            .with_min_dim(GPU_MIN_DIM);
        assert!(!p.gpu_ok(199));
        if cuda_available() {
            assert!(p.gpu_ok(200));
        } else {
            assert!(!p.gpu_ok(200));
        }
        assert!(!GpuPolicy::disabled().gpu_ok(1000));
    }

    #[test]
    fn default_reads_sella_env_keys() {
        if isolated_gpu_test("gpu::tests::default_reads_sella_env_keys", false) {
            return;
        }
        let _guard = lock_oom_for_test();
        assert_eq!(GpuPolicy::default(), GpuPolicy::from_env());
        assert!(flag_disables_gpu("1"));
        assert!(flag_disables_gpu("TRUE"));
        assert!(flag_disables_gpu("yes"));
        assert!(!flag_disables_gpu("0"));
        assert!(!flag_disables_gpu("false"));
        assert_eq!(min_dim_from_raw("64"), Some(64));
        assert_eq!(min_dim_from_raw("nope"), None);
    }

    #[test]
    fn cuda_tag_is_refused() {
        if isolated_gpu_test("gpu::tests::cuda_tag_is_refused", false) {
            return;
        }
        if !cuda_available() {
            assert!(to_gpu(Array1::zeros(3)).is_none());
        }
        assert_eq!(cuda_device().device_type, DLDeviceType::kDLCUDA);
    }

    #[test]
    fn missing_kernel_after_upload_is_not_oom() {
        if isolated_gpu_test("gpu::tests::missing_kernel_after_upload_is_not_oom", false) {
            return;
        }
        let _guard = lock_oom_for_test();
        clear_oom_floor();
        let mut policy = GpuPolicy::default().with_enabled(true).with_min_dim(1);
        let a = Array2::<f64>::eye(2);
        let _ = gpu_eigh(a.view(), &mut policy).unwrap();
        let _ = gpu_qr(a.view(), &mut policy).unwrap();
        let _ = gpu_project(a.view(), a.view(), &mut policy).unwrap();
        assert_eq!(oom_floor(), None);
        clear_oom_floor();
    }

    #[test]
    fn to_gpu_returns_none_when_sella_disable_gpu() {
        if isolated_gpu_test(
            "gpu::tests::to_gpu_returns_none_when_sella_disable_gpu",
            true,
        ) {
            return;
        }
        let _guard = lock_oom_for_test();
        clear_oom_floor();
        fail_next_cuda_claim();
        assert!(
            to_gpu(Array1::zeros(4)).is_none(),
            "SELLA_DISABLE_GPU=1 must make to_gpu return None"
        );
        assert!(to_gpu_matrix(Array2::<f64>::zeros((4, 4)).view()).is_none());
        assert_eq!(
            oom_floor(),
            None,
            "disabled to_gpu must not upload or record OOM"
        );
        clear_oom_floor();
    }

    #[test]
    fn to_gpu_matrix_oom_floor_is_n_not_n_squared() {
        if isolated_gpu_test(
            "gpu::tests::to_gpu_matrix_oom_floor_is_n_not_n_squared",
            false,
        ) {
            return;
        }
        let _guard = lock_oom_for_test();
        clear_oom_floor();
        let n = 8;
        fail_next_cuda_claim();
        let a = Array2::<f64>::zeros((n, n));
        assert!(to_gpu_matrix(a.view()).is_none());
        assert_eq!(oom_floor(), Some(n), "Sella to_gpu records A.shape[0]");
        assert_ne!(oom_floor(), Some(n * n));
        let p = GpuPolicy::default().with_enabled(true).with_min_dim(1);
        assert!(!gpu_ok(&p, n));
        clear_oom_floor();
    }

    #[test]
    fn oom_floor_is_process_global() {
        if isolated_gpu_test("gpu::tests::oom_floor_is_process_global", false) {
            return;
        }
        let _guard = lock_oom_for_test();
        clear_oom_floor();
        record_oom(128);
        assert_eq!(oom_floor(), Some(128));
        record_oom(256);
        assert_eq!(oom_floor(), Some(128));
        record_oom(64);
        assert_eq!(oom_floor(), Some(64));
        let p = GpuPolicy::from_env();
        assert!(!gpu_ok(&p, 64));
        clear_oom_floor();
        assert_eq!(oom_floor(), None);
    }

    #[test]
    fn gpu_eigh_recovers_a_known_spectrum() {
        if isolated_gpu_test("gpu::tests::gpu_eigh_recovers_a_known_spectrum", false) {
            return;
        }
        let mut a = Array2::<f64>::zeros((2, 2));
        a[(0, 0)] = 2.0;
        a[(1, 1)] = 8.0;
        let mut policy = GpuPolicy::default().with_enabled(true).with_min_dim(1);
        let (lams, vecs) = gpu_eigh(a.view(), &mut policy).unwrap();
        assert!((lams[0] - 2.0).abs() < 1e-10);
        assert!((lams[1] - 8.0).abs() < 1e-10);
        let x = vecs.column(0).to_owned();
        let y = Sphere.retract(&x, &Sphere.project(&x, &Array1::from(vec![0.1, -0.2])));
        assert!((nrm2(y.view()) - 1.0).abs() < 1e-12);
    }

    fn make_tensor(
        buf: &mut [f64],
        device_type: DLDeviceType,
        shape: &mut [i64],
        strides: Option<&mut [i64]>,
        byte_offset: u64,
    ) -> DLTensor {
        DLTensor {
            data: buf.as_mut_ptr().cast::<c_void>(),
            device: DLDevice {
                device_type,
                device_id: 0,
            },
            ndim: shape.len() as i32,
            dtype: DLDataType {
                code: DLDataTypeCode::kDLFloat,
                bits: 64,
                lanes: 1,
            },
            shape: shape.as_mut_ptr(),
            strides: strides.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
            byte_offset,
        }
    }

    #[test]
    fn dlpack_device_host_accessibility_classifies_devices() {
        for ty in [
            DLDeviceType::kDLCPU,
            DLDeviceType::kDLCUDAHost,
            DLDeviceType::kDLCUDAManaged,
            DLDeviceType::kDLROCMHost,
        ] {
            assert!(device_is_host_accessible(DLDevice {
                device_type: ty,
                device_id: 0,
            }));
        }
        for ty in [
            DLDeviceType::kDLCUDA,
            DLDeviceType::kDLROCM,
            DLDeviceType::kDLOpenCL,
            DLDeviceType::kDLVulkan,
            DLDeviceType::kDLMetal,
        ] {
            assert!(!device_is_host_accessible(DLDevice {
                device_type: ty,
                device_id: 0,
            }));
        }
    }

    #[test]
    fn dlpack_validation_accepts_contiguous_and_rejects_invalid_tensors() {
        let mut buf = [0.0_f64; 8];
        let mut shape2d = [2_i64, 3];
        let mut strides2d = [3_i64, 1];
        let t_ok = make_tensor(
            &mut buf,
            DLDeviceType::kDLCPU,
            &mut shape2d,
            Some(&mut strides2d),
            16,
        );
        assert_eq!(unsafe { validate_f64_dlpack_tensor(&t_ok, 6).unwrap() }, 16);

        let t_null_strides = make_tensor(&mut buf, DLDeviceType::kDLCPU, &mut shape2d, None, 0);
        assert_eq!(
            unsafe { validate_f64_dlpack_tensor(&t_null_strides, 6).unwrap() },
            0
        );

        let mut bad_strides = [4_i64, 1];
        let t_noncontig = make_tensor(
            &mut buf,
            DLDeviceType::kDLCPU,
            &mut shape2d,
            Some(&mut bad_strides),
            0,
        );
        assert!(unsafe { validate_f64_dlpack_tensor(&t_noncontig, 6).is_err() });

        let mut t_f32 = make_tensor(&mut buf, DLDeviceType::kDLCPU, &mut shape2d, None, 0);
        t_f32.dtype.bits = 32;
        assert!(unsafe { validate_f64_dlpack_tensor(&t_f32, 6).is_err() });

        let mut t_unaligned = make_tensor(&mut buf, DLDeviceType::kDLCPU, &mut shape2d, None, 4);
        assert!(unsafe { validate_f64_dlpack_tensor(&t_unaligned, 6).is_err() });
        t_unaligned.byte_offset = 0;
        t_unaligned.data = std::ptr::null_mut();
        assert!(unsafe { validate_f64_dlpack_tensor(&t_unaligned, 6).is_err() });
    }

    struct QuadraticSaddle;

    impl PointSurface for QuadraticSaddle {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let e = -0.5 * x[0] * x[0] + 1.5 * x[1] * x[1] + 2.0 * x[2] * x[2];
            let g = Array1::from(vec![-x[0], 3.0 * x[1], 4.0 * x[2]]);
            Ok((e, g))
        }

        fn hessian_vector(
            &self,
            _x: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            Ok(Some(Array1::from(vec![-v[0], 3.0 * v[1], 4.0 * v[2]])))
        }
    }

    struct SimulatedDeviceTransfer {
        copies: AtomicUsize,
    }

    impl DlpackTransfer for SimulatedDeviceTransfer {
        fn copy(&self, dst: &mut DLTensor, src: &DLTensor) -> Result<(), SaddleError> {
            self.copies.fetch_add(1, Ordering::Relaxed);
            // Both buffers are host memory in this simulation, tagged as kDLCUDA.
            let ndim = usize::try_from(src.ndim).unwrap();
            let shape = unsafe { std::slice::from_raw_parts(src.shape, ndim) };
            let len: usize = shape.iter().map(|&d| d as usize).product();
            let src_ptr = unsafe {
                src.data
                    .cast::<u8>()
                    .add(src.byte_offset as usize)
                    .cast::<f64>()
            };
            let dst_ptr = unsafe {
                dst.data
                    .cast::<u8>()
                    .add(dst.byte_offset as usize)
                    .cast::<f64>()
            };
            let src_s = unsafe { std::slice::from_raw_parts(src_ptr, len) };
            let dst_s = unsafe { std::slice::from_raw_parts_mut(dst_ptr, len) };
            dst_s.copy_from_slice(src_s);
            Ok(())
        }
    }

    #[test]
    fn dlpack_host_accessible_stepping_matches_direct_sessions_with_zero_transfers() {
        use crate::minmode::{MinModeConfig, MinModeKind, MinModeSession};
        use crate::sella_saddle::{SellaSaddleConfig, SellaSaddleSession};

        let x0 = Array1::from(vec![0.18, -0.22, 0.14]);
        let mode0 = Array1::from(vec![0.9, 0.3, -0.2]);

        let mut pos_buf = [0.0_f64; 3];
        let mut grad_buf = [0.0_f64; 3];
        let mut vec_buf = [0.0_f64; 3];
        let mut act_buf = [0.0_f64; 3];
        let mut shape = [1_i64, 3];
        let mut strides = [3_i64, 1];

        let mut ws = unsafe {
            DlpackDeviceWorkspace::new(
                1,
                make_tensor(
                    &mut pos_buf,
                    DLDeviceType::kDLCUDAManaged,
                    &mut shape,
                    Some(&mut strides),
                    0,
                ),
                make_tensor(
                    &mut grad_buf,
                    DLDeviceType::kDLCUDAManaged,
                    &mut shape,
                    Some(&mut strides),
                    0,
                ),
            )
            .unwrap()
        };
        unsafe {
            ws.set_hvp_buffers(
                make_tensor(
                    &mut vec_buf,
                    DLDeviceType::kDLCUDAManaged,
                    &mut shape,
                    Some(&mut strides),
                    0,
                ),
                make_tensor(
                    &mut act_buf,
                    DLDeviceType::kDLCUDAManaged,
                    &mut shape,
                    Some(&mut strides),
                    0,
                ),
            )
            .unwrap();
        }
        assert!(ws.all_host_accessible(true));

        let xfer = SimulatedDeviceTransfer {
            copies: AtomicUsize::new(0),
        };
        let mut dl_surface = DlpackPointSurface::new_with_hvp(
            &ws,
            |pos, grad| {
                let x = unsafe { std::slice::from_raw_parts(pos.data.cast::<f64>(), 3) };
                let g = unsafe { std::slice::from_raw_parts_mut(grad.data.cast::<f64>(), 3) };
                g[0] = -x[0];
                g[1] = 3.0 * x[1];
                g[2] = 4.0 * x[2];
                Ok(-0.5 * x[0] * x[0] + 1.5 * x[1] * x[1] + 2.0 * x[2] * x[2])
            },
            |_pos, vec_t, act_t| {
                let v = unsafe { std::slice::from_raw_parts(vec_t.data.cast::<f64>(), 3) };
                let a = unsafe { std::slice::from_raw_parts_mut(act_t.data.cast::<f64>(), 3) };
                a[0] = -v[0];
                a[1] = 3.0 * v[1];
                a[2] = 4.0 * v[2];
                Ok(())
            },
        )
        .unwrap();
        dl_surface.set_transfer(&xfer);

        // SellaSaddleSession parity.
        let masses = Array1::from(vec![1.0]);
        let mut sella_ref =
            SellaSaddleSession::new(SellaSaddleConfig::default(), x0.clone(), masses.clone())
                .unwrap();
        let mut sella_dl =
            SellaSaddleSession::new(SellaSaddleConfig::default(), x0.clone(), masses).unwrap();
        for _ in 0..8 {
            let r_ref = sella_ref.step(&QuadraticSaddle).unwrap();
            let r_dl = sella_dl.step(&dl_surface).unwrap();
            assert_eq!(r_ref.at_saddle, r_dl.at_saddle);
            assert_eq!(
                sella_ref.position().as_slice(),
                sella_dl.position().as_slice()
            );
            if r_ref.at_saddle {
                break;
            }
        }
        assert!(sella_dl.position().iter().all(|v| v.abs() < 1e-4));

        // MinModeSession parity.
        let cfg = MinModeConfig::default()
            .with_kind(MinModeKind::Lanczos)
            .with_force_tol(1e-6);
        let mut mm_ref = MinModeSession::new(cfg.clone(), x0.clone(), mode0.clone()).unwrap();
        let mut mm_dl = MinModeSession::new(cfg, x0, mode0).unwrap();
        for _ in 0..8 {
            let r_ref = mm_ref.step(&QuadraticSaddle).unwrap();
            let r_dl = mm_dl.step(&dl_surface).unwrap();
            assert_eq!(r_ref.status, r_dl.status);
            assert_eq!(mm_ref.position().as_slice(), mm_dl.position().as_slice());
            assert_eq!(mm_ref.mode().as_slice(), mm_dl.mode().as_slice());
        }
        assert_eq!(
            xfer.copies.load(Ordering::Relaxed),
            0,
            "host-accessible managed buffers must step zero-copy without transfer callbacks"
        );
        assert!(dl_surface.evaluations() > 0);
    }

    #[test]
    fn dlpack_discrete_device_requires_transfer_and_steps_bit_exact() {
        use crate::sella_saddle::{SellaSaddleConfig, SellaSaddleSession};

        let x0 = Array1::from(vec![0.12, -0.19, 0.08]);
        let mut pos_buf = [0.0_f64; 3];
        let mut grad_buf = [0.0_f64; 3];
        let mut shape = [3_i64];
        let mut strides = [1_i64];

        let ws = unsafe {
            DlpackDeviceWorkspace::new(
                1,
                make_tensor(
                    &mut pos_buf,
                    DLDeviceType::kDLCUDA,
                    &mut shape,
                    Some(&mut strides),
                    0,
                ),
                make_tensor(
                    &mut grad_buf,
                    DLDeviceType::kDLCUDA,
                    &mut shape,
                    Some(&mut strides),
                    0,
                ),
            )
            .unwrap()
        };
        assert!(!ws.all_host_accessible(false));

        let eval_fn = |pos: &DLTensor, grad: &mut DLTensor| {
            let x = unsafe { std::slice::from_raw_parts(pos.data.cast::<f64>(), 3) };
            let g = unsafe { std::slice::from_raw_parts_mut(grad.data.cast::<f64>(), 3) };
            g[0] = -x[0];
            g[1] = 3.0 * x[1];
            g[2] = 4.0 * x[2];
            Ok(-0.5 * x[0] * x[0] + 1.5 * x[1] * x[1] + 2.0 * x[2] * x[2])
        };

        // Without transfer callback, discrete kDLCUDA must refuse cleanly.
        let dl_no_xfer = DlpackPointSurface::new(&ws, eval_fn);
        assert!(dl_no_xfer.eval(x0.view()).is_err());

        // With transfer callback, discrete stepping matches direct stepping bit-for-bit.
        let xfer = SimulatedDeviceTransfer {
            copies: AtomicUsize::new(0),
        };
        let mut dl_xfer = DlpackPointSurface::new(&ws, eval_fn);
        dl_xfer.set_transfer(&xfer);

        struct FdQuadratic;
        impl PointSurface for FdQuadratic {
            fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                QuadraticSaddle.eval(x)
            }
        }

        let masses = Array1::from(vec![1.0]);
        let mut sella_ref =
            SellaSaddleSession::new(SellaSaddleConfig::default(), x0.clone(), masses.clone())
                .unwrap();
        let mut sella_dl =
            SellaSaddleSession::new(SellaSaddleConfig::default(), x0, masses).unwrap();
        for _ in 0..4 {
            let _ = sella_ref.step(&FdQuadratic).unwrap();
            let _ = sella_dl.step(&dl_xfer).unwrap();
            assert_eq!(
                sella_ref.position().as_slice(),
                sella_dl.position().as_slice()
            );
        }
        assert!(xfer.copies.load(Ordering::Relaxed) >= 2 * dl_xfer.evaluations());
    }
}
