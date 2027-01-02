//! C ABI for zero-copy DLPack device-buffer stepping (ABI minor 87).

use std::ffi::c_void;
use std::mem::{align_of, size_of};

use dlpk::sys::{DLDataType, DLDataTypeCode, DLDevice, DLDeviceType, DLTensor};

use super::*;
use crate::gpu::{
    DlpackDeviceWorkspace, DlpackPointSurface, DlpackTransfer, device_is_host_accessible,
    validate_f64_dlpack_tensor, write_f64_dlpack_tensor,
};

/// FFI-safe mirror of C `DLDevice` using plain integers so invalid enum
/// discriminants from C callers never cause undefined behaviour.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RgsaddleDlDevice {
    /// DLPack device type code (`kDLCPU`, `kDLCUDA`, `kDLCUDAManaged`, etc.).
    pub device_type: i32,
    /// Zero-based device index.
    pub device_id: i32,
}

/// FFI-safe mirror of C `DLDataType`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RgsaddleDlDataType {
    /// DLPack type code (`kDLFloat == 2`).
    pub code: u8,
    /// Bit width of one scalar lane (`64` for `double`).
    pub bits: u8,
    /// Number of SIMD lanes (`1` for scalar `double`).
    pub lanes: u16,
}

/// FFI-safe mirror of C `DLTensor`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RgsaddleDlTensor {
    /// Opaque data pointer on `device`.
    pub data: *mut c_void,
    /// Target device descriptor.
    pub device: RgsaddleDlDevice,
    /// Tensor rank (`>= 1`).
    pub ndim: i32,
    /// Element data type descriptor.
    pub dtype: RgsaddleDlDataType,
    /// Pointer to `ndim` positive dimension lengths.
    pub shape: *mut i64,
    /// Optional pointer to `ndim` element strides (`NULL` means C-contiguous).
    pub strides: *mut i64,
    /// Byte offset from `data` to the first element.
    pub byte_offset: u64,
}

const _: () = {
    assert!(size_of::<RgsaddleDlDevice>() == size_of::<DLDevice>());
    assert!(align_of::<RgsaddleDlDevice>() == align_of::<DLDevice>());
    assert!(size_of::<RgsaddleDlDataType>() == size_of::<DLDataType>());
    assert!(align_of::<RgsaddleDlDataType>() == align_of::<DLDataType>());
    assert!(size_of::<RgsaddleDlTensor>() == size_of::<DLTensor>());
    assert!(align_of::<RgsaddleDlTensor>() == align_of::<DLTensor>());
};

/// Stream-ordered transfer callback between two contiguous `f64` DLPack
/// tensors of identical element count.
pub type RgsaddleDlpackCopyFn = unsafe extern "C" fn(
    user: *mut c_void,
    dst: *mut RgsaddleDlTensor,
    src: *const RgsaddleDlTensor,
    stream: *mut c_void,
) -> i32;

/// Single-geometry DLPack surface evaluation request (ABI minor 87).
#[repr(C)]
pub struct RgsaddleDlpackSurfaceRequest {
    /// ABI version stamped by the library.
    pub version: RgsaddleVersion,
    /// Bit flags (zero in ABI minor 87).
    pub flags: u64,
    /// Number of atoms (`3 * n_atoms` coordinates and gradients).
    pub n_atoms: i64,
    /// Device tensor holding the trial coordinates.
    pub position: *const RgsaddleDlTensor,
    /// Device tensor receiving the Cartesian gradient.
    pub gradient: *mut RgsaddleDlTensor,
    /// Host pointer receiving the scalar potential energy.
    pub energy: *mut f64,
    /// Caller stream handle forwarded from [`RgsaddleDlpackWorkspace::stream`].
    pub stream: *mut c_void,
}

/// Single-geometry DLPack surface evaluation callback (ABI minor 87).
pub type RgsaddleDlpackSurfaceFn =
    unsafe extern "C" fn(user: *mut c_void, request: *mut RgsaddleDlpackSurfaceRequest) -> i32;

/// Single-geometry DLPack analytic Cartesian Hessian-vector product request
/// (ABI minor 87).
#[repr(C)]
pub struct RgsaddleDlpackHvpRequest {
    /// ABI version stamped by the library.
    pub version: RgsaddleVersion,
    /// Bit flags (zero in ABI minor 87).
    pub flags: u64,
    /// Number of atoms (`3 * n_atoms` coordinates, direction, and action).
    pub n_atoms: i64,
    /// Device tensor holding the evaluation coordinates.
    pub position: *const RgsaddleDlTensor,
    /// Device tensor holding the input direction vector.
    pub vector: *const RgsaddleDlTensor,
    /// Device tensor receiving the Hessian-vector product.
    pub action: *mut RgsaddleDlTensor,
    /// Caller stream handle forwarded from [`RgsaddleDlpackWorkspace::stream`].
    pub stream: *mut c_void,
}

/// Single-geometry DLPack analytic Hessian-vector product callback (ABI minor 87).
pub type RgsaddleDlpackHvpFn =
    unsafe extern "C" fn(user: *mut c_void, request: *mut RgsaddleDlpackHvpRequest) -> i32;

/// Reusable caller-owned DLPack device-buffer workspace for stepping
/// [`RgsaddleSellaSaddle`] and [`RgsaddleMinMode`] sessions (ABI minor 87).
#[repr(C)]
pub struct RgsaddleDlpackWorkspace {
    /// ABI version this struct was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. Must be zero in ABI minor 87.
    pub flags: u64,
    /// Number of atoms (`3 * n_atoms` elements per tensor).
    pub n_atoms: i64,
    /// Reusable device tensor for coordinates.
    pub position: *mut RgsaddleDlTensor,
    /// Reusable device tensor for gradients.
    pub gradient: *mut RgsaddleDlTensor,
    /// Optional reusable device tensor for HVP direction vectors.
    pub vector: *mut RgsaddleDlTensor,
    /// Optional reusable device tensor for HVP outputs.
    pub action: *mut RgsaddleDlTensor,
    /// Optional opaque device stream handle passed through to callbacks.
    pub stream: *mut c_void,
    /// Optional stream-ordered transfer callback for discrete device tensors.
    pub copy: Option<RgsaddleDlpackCopyFn>,
    /// Opaque context pointer passed to `copy`.
    pub copy_user: *mut c_void,
}

fn try_dl_device(raw: RgsaddleDlDevice) -> Option<DLDevice> {
    let device_type = match raw.device_type {
        1 => DLDeviceType::kDLCPU,
        2 => DLDeviceType::kDLCUDA,
        3 => DLDeviceType::kDLCUDAHost,
        4 => DLDeviceType::kDLOpenCL,
        7 => DLDeviceType::kDLVulkan,
        8 => DLDeviceType::kDLMetal,
        9 => DLDeviceType::kDLVPI,
        10 => DLDeviceType::kDLROCM,
        11 => DLDeviceType::kDLROCMHost,
        12 => DLDeviceType::kDLExtDev,
        13 => DLDeviceType::kDLCUDAManaged,
        14 => DLDeviceType::kDLOneAPI,
        15 => DLDeviceType::kDLWebGPU,
        16 => DLDeviceType::kDLHexagon,
        17 => DLDeviceType::kDLMAIA,
        18 => DLDeviceType::kDLTrn,
        _ => return None,
    };
    Some(DLDevice {
        device_type,
        device_id: raw.device_id,
    })
}

fn raw_from_dl_tensor(t: &DLTensor) -> RgsaddleDlTensor {
    RgsaddleDlTensor {
        data: t.data,
        device: RgsaddleDlDevice {
            device_type: t.device.device_type as i32,
            device_id: t.device.device_id,
        },
        ndim: t.ndim,
        dtype: RgsaddleDlDataType {
            code: t.dtype.code as u8,
            bits: t.dtype.bits,
            lanes: t.dtype.lanes,
        },
        shape: t.shape,
        strides: t.strides,
        byte_offset: t.byte_offset,
    }
}

fn try_dl_tensor(raw: &RgsaddleDlTensor) -> Result<DLTensor, i32> {
    let Some(device) = try_dl_device(raw.device) else {
        return Err(RGSADDLE_INVALID_PARAMETER);
    };
    if raw.dtype.code != DLDataTypeCode::kDLFloat as u8 {
        return Err(RGSADDLE_SHAPE);
    }
    Ok(DLTensor {
        data: raw.data,
        device,
        ndim: raw.ndim,
        dtype: DLDataType {
            code: DLDataTypeCode::kDLFloat,
            bits: raw.dtype.bits,
            lanes: raw.dtype.lanes,
        },
        shape: raw.shape,
        strides: raw.strides,
        byte_offset: raw.byte_offset,
    })
}

struct CTransfer {
    copy: RgsaddleDlpackCopyFn,
    user: *mut c_void,
    stream: *mut c_void,
}

// SAFETY: The caller owns thread safety of `copy`, `user`, and `stream`; the
// stepping session invokes them only on the thread that entered the step call.
unsafe impl Sync for CTransfer {}
unsafe impl Send for CTransfer {}

impl DlpackTransfer for CTransfer {
    fn copy(&self, dst: &mut DLTensor, src: &DLTensor) -> Result<(), SaddleError> {
        let mut dst_raw = raw_from_dl_tensor(dst);
        let src_raw = raw_from_dl_tensor(src);
        let rc = unsafe { (self.copy)(self.user, &mut dst_raw, &src_raw, self.stream) };
        callback_status(rc, "dlpack copy")
    }
}

#[derive(Clone, Copy)]
struct CPtr(*mut c_void);

impl CPtr {
    #[inline]
    fn get(self) -> *mut c_void {
        self.0
    }
}

// SAFETY: Forwarded solely to the caller's C callback on the entering thread.
unsafe impl Sync for CPtr {}
unsafe impl Send for CPtr {}

unsafe fn bind_workspace(
    ws: *mut RgsaddleDlpackWorkspace,
    expected_n_atoms: i64,
    need_hvp: bool,
) -> Result<(DlpackDeviceWorkspace, Option<CTransfer>, *mut c_void), i32> {
    if ws.is_null() {
        return Err(RGSADDLE_INVALID_PARAMETER);
    }
    let ws = unsafe { &*ws };
    if ws.version.major != RGSADDLE_ABI_MAJOR {
        return Err(RGSADDLE_ABI_MISMATCH);
    }
    if ws.flags != 0 {
        return Err(RGSADDLE_INVALID_PARAMETER);
    }
    if ws.n_atoms != expected_n_atoms || ws.n_atoms < 1 {
        return Err(RGSADDLE_SHAPE);
    }
    if ws.position.is_null() || ws.gradient.is_null() {
        return Err(RGSADDLE_INVALID_PARAMETER);
    }
    let n_atoms_u = usize::try_from(ws.n_atoms).map_err(|_| RGSADDLE_SHAPE)?;
    let pos = try_dl_tensor(unsafe { &*ws.position })?;
    let grad = try_dl_tensor(unsafe { &*ws.gradient })?;
    let mut workspace =
        unsafe { DlpackDeviceWorkspace::new(n_atoms_u, pos, grad) }.map_err(|e| status_of(&e))?;
    if need_hvp {
        if ws.vector.is_null() || ws.action.is_null() {
            return Err(RGSADDLE_INVALID_PARAMETER);
        }
        let vec_t = try_dl_tensor(unsafe { &*ws.vector })?;
        let act_t = try_dl_tensor(unsafe { &*ws.action })?;
        unsafe { workspace.set_hvp_buffers(vec_t, act_t) }.map_err(|e| status_of(&e))?;
    }
    let transfer = ws.copy.map(|copy| CTransfer {
        copy,
        user: ws.copy_user,
        stream: ws.stream,
    });
    if !workspace.all_host_accessible(need_hvp) && transfer.is_none() {
        return Err(RGSADDLE_INVALID_PARAMETER);
    }
    Ok((workspace, transfer, ws.stream))
}

/// Return 1 when `device` is directly host-accessible (`kDLCPU`,
/// `kDLCUDAHost`, `kDLCUDAManaged`, `kDLROCMHost`) and 0 otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn rgsaddle_dlpack_device_is_host_accessible(device: RgsaddleDlDevice) -> i32 {
    i32::from(try_dl_device(device).is_some_and(device_is_host_accessible))
}

/// Validate that `tensor` describes a contiguous `f64` DLPack tensor of
/// `expected_len` elements.
///
/// # Safety
///
/// When `tensor` is non-null, its `shape` (and `strides` if non-null) pointers
/// must be readable for `tensor->ndim` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_dlpack_validate_f64_tensor(
    tensor: *const RgsaddleDlTensor,
    expected_len: i64,
) -> i32 {
    if tensor.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Ok(expected) = usize::try_from(expected_len) else {
        return RGSADDLE_SHAPE;
    };
    let dl = match try_dl_tensor(unsafe { &*tensor }) {
        Ok(t) => t,
        Err(rc) => return rc,
    };
    match unsafe { validate_f64_dlpack_tensor(&dl, expected) } {
        Ok(_) => RGSADDLE_OK,
        Err(err) => status_of(&err),
    }
}

/// Take one Sella saddle step through reusable caller-owned DLPack device
/// buffers (ABI minor 87).
///
/// # Safety
///
/// `session`, `workspace`, and `out` must be valid pointers; the tensors in
/// `workspace` must remain live for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_step_dlpack(
    session: *mut RgsaddleSellaSaddle,
    workspace: *mut RgsaddleDlpackWorkspace,
    surface: Option<RgsaddleDlpackSurfaceFn>,
    user: *mut c_void,
    hvp: Option<RgsaddleDlpackHvpFn>,
    hvp_user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Some(surface_fn) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let session = unsafe { &mut *session };
    let n_atoms = session.n_atoms;
    let (dl_ws, transfer, stream) =
        match unsafe { bind_workspace(workspace, n_atoms, hvp.is_some()) } {
            Ok(parts) => parts,
            Err(rc) => return rc,
        };
    let user_ptr = CPtr(user);
    let stream_ptr = CPtr(stream);
    let eval_cb = |pos: &DLTensor, grad: &mut DLTensor| -> Result<f64, SaddleError> {
        let pos_raw = raw_from_dl_tensor(pos);
        let mut grad_raw = raw_from_dl_tensor(grad);
        let mut energy = 0.0_f64;
        let mut req = RgsaddleDlpackSurfaceRequest {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            n_atoms,
            position: &pos_raw,
            gradient: &mut grad_raw,
            energy: &mut energy,
            stream: stream_ptr.get(),
        };
        let rc = unsafe { surface_fn(user_ptr.get(), &mut req) };
        callback_status(rc, "dlpack surface")?;
        Ok(energy)
    };

    let (stepped, evals) = if let Some(hvp_fn) = hvp {
        let hvp_user_ptr = CPtr(hvp_user);
        let hvp_cb =
            |pos: &DLTensor, vec_t: &DLTensor, act_t: &mut DLTensor| -> Result<(), SaddleError> {
                let pos_raw = raw_from_dl_tensor(pos);
                let vec_raw = raw_from_dl_tensor(vec_t);
                let mut act_raw = raw_from_dl_tensor(act_t);
                let mut req = RgsaddleDlpackHvpRequest {
                    version: RgsaddleVersion {
                        major: RGSADDLE_ABI_MAJOR,
                        minor: RGSADDLE_ABI_MINOR,
                    },
                    flags: 0,
                    n_atoms,
                    position: &pos_raw,
                    vector: &vec_raw,
                    action: &mut act_raw,
                    stream: stream_ptr.get(),
                };
                let rc = unsafe { hvp_fn(hvp_user_ptr.get(), &mut req) };
                callback_status(rc, "dlpack Hessian product")
            };
        let mut dl_surface = match DlpackPointSurface::new_with_hvp(&dl_ws, eval_cb, hvp_cb) {
            Ok(s) => s,
            Err(err) => return status_of(&err),
        };
        if let Some(xfer) = transfer.as_ref() {
            dl_surface.set_transfer(xfer);
        }
        let res = session.session.step(&dl_surface);
        (res, dl_surface.evaluations())
    } else {
        let mut dl_surface = DlpackPointSurface::new(&dl_ws, eval_cb);
        if let Some(xfer) = transfer.as_ref() {
            dl_surface.set_transfer(xfer);
        }
        let res = match &session.hvp {
            Some(stored) => {
                let wrapped = PointHvp {
                    inner: &dl_surface,
                    hvp: stored.hvp,
                    user: stored.user,
                };
                session.session.step(&wrapped)
            }
            None => session.session.step(&dl_surface),
        };
        (res, dl_surface.evaluations())
    };

    match stepped {
        Ok(report) => {
            let out = unsafe { &mut *out };
            stamp_report(out);
            out.status = super::saddle_status(session.session.end(), report.at_saddle);
            out.evaluations = i32::try_from(evals).unwrap_or(i32::MAX);
            out.max_force = report.max_force;
            out.ci_index = -1;
            out.iteration = 0;
            out.curvature = report.rho;
            out.rotations = 0;
            RGSADDLE_OK
        }
        Err(err) => status_of(&err),
    }
}

/// Take one minimum-mode step through reusable caller-owned DLPack device
/// buffers (ABI minor 87).
///
/// # Safety
///
/// `session`, `workspace`, and `out` must be valid pointers; the tensors in
/// `workspace` must remain live for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_step_dlpack(
    session: *mut RgsaddleMinMode,
    workspace: *mut RgsaddleDlpackWorkspace,
    surface: Option<RgsaddleDlpackSurfaceFn>,
    user: *mut c_void,
    hvp: Option<RgsaddleDlpackHvpFn>,
    hvp_user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Some(surface_fn) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let session = unsafe { &mut *session };
    let n_atoms = session.n_atoms;
    let (dl_ws, transfer, stream) =
        match unsafe { bind_workspace(workspace, n_atoms, hvp.is_some()) } {
            Ok(parts) => parts,
            Err(rc) => return rc,
        };
    let user_ptr = CPtr(user);
    let stream_ptr = CPtr(stream);
    let eval_cb = |pos: &DLTensor, grad: &mut DLTensor| -> Result<f64, SaddleError> {
        let pos_raw = raw_from_dl_tensor(pos);
        let mut grad_raw = raw_from_dl_tensor(grad);
        let mut energy = 0.0_f64;
        let mut req = RgsaddleDlpackSurfaceRequest {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            n_atoms,
            position: &pos_raw,
            gradient: &mut grad_raw,
            energy: &mut energy,
            stream: stream_ptr.get(),
        };
        let rc = unsafe { surface_fn(user_ptr.get(), &mut req) };
        callback_status(rc, "dlpack surface")?;
        Ok(energy)
    };

    let stepped = if let Some(hvp_fn) = hvp {
        let hvp_user_ptr = CPtr(hvp_user);
        let hvp_cb =
            |pos: &DLTensor, vec_t: &DLTensor, act_t: &mut DLTensor| -> Result<(), SaddleError> {
                let pos_raw = raw_from_dl_tensor(pos);
                let vec_raw = raw_from_dl_tensor(vec_t);
                let mut act_raw = raw_from_dl_tensor(act_t);
                let mut req = RgsaddleDlpackHvpRequest {
                    version: RgsaddleVersion {
                        major: RGSADDLE_ABI_MAJOR,
                        minor: RGSADDLE_ABI_MINOR,
                    },
                    flags: 0,
                    n_atoms,
                    position: &pos_raw,
                    vector: &vec_raw,
                    action: &mut act_raw,
                    stream: stream_ptr.get(),
                };
                let rc = unsafe { hvp_fn(hvp_user_ptr.get(), &mut req) };
                callback_status(rc, "dlpack Hessian product")
            };
        let mut dl_surface = match DlpackPointSurface::new_with_hvp(&dl_ws, eval_cb, hvp_cb) {
            Ok(s) => s,
            Err(err) => return status_of(&err),
        };
        if let Some(xfer) = transfer.as_ref() {
            dl_surface.set_transfer(xfer);
        }
        session.session.step(&dl_surface)
    } else {
        let mut dl_surface = DlpackPointSurface::new(&dl_ws, eval_cb);
        if let Some(xfer) = transfer.as_ref() {
            dl_surface.set_transfer(xfer);
        }
        match &session.hvp {
            Some(stored) => {
                let wrapped = PointHvp {
                    inner: &dl_surface,
                    hvp: stored.hvp,
                    user: stored.user,
                };
                session.session.step(&wrapped)
            }
            None => session.session.step(&dl_surface),
        }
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
        Err(err) => status_of(&err),
    }
}

unsafe fn export_vector_dlpack(
    values: ArrayView1<f64>,
    n_atoms: i64,
    out: *mut RgsaddleDlTensor,
    copy: Option<RgsaddleDlpackCopyFn>,
    copy_user: *mut c_void,
    stream: *mut c_void,
) -> i32 {
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    if values.len() != dof {
        return RGSADDLE_SHAPE;
    }
    let mut dl = match try_dl_tensor(unsafe { &*out }) {
        Ok(t) => t,
        Err(rc) => return rc,
    };
    let transfer = copy.map(|f| CTransfer {
        copy: f,
        user: copy_user,
        stream,
    });
    if !device_is_host_accessible(dl.device) && transfer.is_none() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let owned;
    let slice = match values.as_slice() {
        Some(s) => s,
        None => {
            owned = values.to_vec();
            &owned
        }
    };
    let xfer_ref: Option<&dyn DlpackTransfer> = transfer.as_ref().map(|t| t as &dyn DlpackTransfer);
    match unsafe { write_f64_dlpack_tensor(&mut dl, slice, xfer_ref) } {
        Ok(()) => RGSADDLE_OK,
        Err(err) => status_of(&err),
    }
}

/// Write the current Cartesian position of a Sella saddle session into a
/// contiguous `f64` DLPack tensor (ABI minor 87).
///
/// # Safety
///
/// `session` must be a live handle and `out` must describe a valid writable
/// tensor of `3 * n_atoms` `f64` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_position_dlpack(
    session: *const RgsaddleSellaSaddle,
    out: *mut RgsaddleDlTensor,
    copy: Option<RgsaddleDlpackCopyFn>,
    copy_user: *mut c_void,
    stream: *mut c_void,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let session = unsafe { &*session };
    unsafe {
        export_vector_dlpack(
            session.session.position(),
            session.n_atoms,
            out,
            copy,
            copy_user,
            stream,
        )
    }
}

/// Write the current Cartesian position of a minimum-mode session into a
/// contiguous `f64` DLPack tensor (ABI minor 87).
///
/// # Safety
///
/// `session` must be a live handle and `out` must describe a valid writable
/// tensor of `3 * n_atoms` `f64` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_position_dlpack(
    session: *const RgsaddleMinMode,
    out: *mut RgsaddleDlTensor,
    copy: Option<RgsaddleDlpackCopyFn>,
    copy_user: *mut c_void,
    stream: *mut c_void,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let session = unsafe { &*session };
    unsafe {
        export_vector_dlpack(
            session.session.position(),
            session.n_atoms,
            out,
            copy,
            copy_user,
            stream,
        )
    }
}

/// Write the current unit mode estimate of a minimum-mode session into a
/// contiguous `f64` DLPack tensor (ABI minor 87).
///
/// # Safety
///
/// `session` must be a live handle and `out` must describe a valid writable
/// tensor of `3 * n_atoms` `f64` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_mode_dlpack(
    session: *const RgsaddleMinMode,
    out: *mut RgsaddleDlTensor,
    copy: Option<RgsaddleDlpackCopyFn>,
    copy_user: *mut c_void,
    stream: *mut c_void,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let session = unsafe { &*session };
    unsafe {
        export_vector_dlpack(
            session.session.mode(),
            session.n_atoms,
            out,
            copy,
            copy_user,
            stream,
        )
    }
}
