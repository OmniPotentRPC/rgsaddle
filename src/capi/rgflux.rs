//! The rgflux library behind the PAFI, OH-TST and lambda integration calls.
//!
//! rgflux owns those methods and depends on this crate, so this crate
//! reaches them at run time. The first call loads the library, checks it
//! against the ABI of `third_party/rgflux/rgflux.h`, and keeps it for the
//! life of the process. A load that fails is tried again by the next call.
//!
//! `RGFLUX_LIBRARY` names the file. Without it the loader of the platform
//! searches for `librgflux.so`, `librgflux.dylib` or `rgflux.dll`. A named
//! file that cannot be used is an error, and no other library replaces it.
//! With `RGSADDLE_RGFLUX_REPORT` set, one line on the standard error names
//! the library that was loaded, or says why there is none.
//!
//! Both libraries give the wire structs and the callbacks one layout, so
//! pointers pass through. Only the version at the start of each struct
//! differs: [`ForRgflux`] translates it on the way in, and an entry that
//! hands a struct to the host stamps [`OWN_VERSION`] on it.

use std::env;
use std::error::Error;
use std::ffi::{CStr, OsStr, OsString, c_char, c_void};
use std::fmt;
use std::io::{self, Write};
use std::marker::{PhantomData, PhantomPinned};
use std::mem::{size_of, zeroed};
use std::ptr;
use std::sync::{Mutex, OnceLock, PoisonError};

use libloading::{Library, library_filename};

use super::stencil::{clear_last_error, set_last_error};
use super::{
    RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR, RGSADDLE_INVALID_PARAMETER, RGSADDLE_OK, RgsaddleOhtst,
    RgsaddleOhtstConfig, RgsaddleOhtstResult, RgsaddlePafi, RgsaddlePafiConfig, RgsaddlePafiResult,
    RgsaddlePointSurfaceFn, RgsaddleVersion,
};
use crate::capi_hyperplane::{
    RgsaddleHyperplaneBudget, RgsaddleHyperplaneObservation, RgsaddleHyperplaneTiConfig,
    RgsaddleHyperplaneTiResult, RgsaddleSampleHyperplaneFn,
};

/// Names the library file.
const LIBRARY_VARIABLE: &str = "RGFLUX_LIBRARY";
/// Any value asks for the report line.
const REPORT_VARIABLE: &str = "RGSADDLE_RGFLUX_REPORT";

/// The rgflux ABI this crate is compiled against.
const RGFLUX_VERSION: RgsaddleVersion = RgsaddleVersion { major: 1, minor: 2 };

/// The version on every struct this library hands to its host.
pub(crate) const OWN_VERSION: RgsaddleVersion = RgsaddleVersion {
    major: RGSADDLE_ABI_MAJOR,
    minor: RGSADDLE_ABI_MINOR,
};

/// What a handle of rgflux points to. This crate only passes it back.
#[repr(C)]
pub(crate) struct Opaque {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// A hyperplane sampler of rgflux.
#[repr(transparent)]
pub(crate) struct Sampler(Opaque);

/// An `rgflux_*_abi_stamp_t`: the ABI version, then the size of each wire
/// struct of one method.
#[repr(C)]
#[derive(Clone, Copy)]
struct Stamp<const N: usize> {
    version: RgsaddleVersion,
    sizes: [u64; N],
}

/// Sizes in `rgflux_abi_stamp_t`.
const PAFI_SIZES: [u64; 3] = [
    size_of::<RgsaddleVersion>() as u64,
    size_of::<RgsaddlePafiConfig>() as u64,
    size_of::<RgsaddlePafiResult>() as u64,
];

/// Sizes in `rgflux_ohtst_abi_stamp_t`.
const OHTST_SIZES: [u64; 2] = [
    size_of::<RgsaddleOhtstConfig>() as u64,
    size_of::<RgsaddleOhtstResult>() as u64,
];

/// Sizes in `rgflux_hyperplane_abi_stamp_t`.
const HYPERPLANE_SIZES: [u64; 4] = [
    size_of::<RgsaddleHyperplaneBudget>() as u64,
    size_of::<RgsaddleHyperplaneObservation>() as u64,
    size_of::<RgsaddleHyperplaneTiConfig>() as u64,
    size_of::<RgsaddleHyperplaneTiResult>() as u64,
];

impl<const N: usize> Stamp<N> {
    /// The stamp a library writes, or `None` when it reports a failure.
    fn of(write: unsafe extern "C" fn(*mut Self) -> i32) -> Option<Self> {
        let mut stamp = Self {
            version: RgsaddleVersion { major: 0, minor: 0 },
            sizes: [0; N],
        };
        // SAFETY: `stamp` is writable and has the layout the entry fills.
        (unsafe { write(&mut stamp) } == RGSADDLE_OK).then_some(stamp)
    }
}

impl<const N: usize> fmt::Display for Stamp<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let RgsaddleVersion { major, minor } = self.version;
        write!(f, "{major}.{minor} with struct sizes {:?}", self.sizes)
    }
}

/// `rgflux_caps_t` up to the last capability this crate needs.
#[repr(C)]
struct Capabilities {
    size: u32,
    pafi: u32,
    ohtst: u32,
    hyperplane_ti: u32,
}

/// Declares `rgflux_ops_t` up to the last entry this crate calls, twice:
/// [`Table`] as the library fills it, with null for an entry it lacks, and
/// [`Operations`] with every entry present. The name between the two groups
/// is an entry this crate does not call and does not ask for.
macro_rules! operations {
    (
        { $($head:ident: $head_type:ty,)* }
        $unused:ident
        { $($tail:ident: $tail_type:ty,)* }
    ) => {
        #[repr(C)]
        struct Table {
            size: u32,
            reserved: u32,
            $($head: Option<$head_type>,)*
            $unused: Option<unsafe extern "C" fn()>,
            $($tail: Option<$tail_type>,)*
        }

        /// The entries of a loaded rgflux.
        pub(crate) struct Operations {
            $($head: $head_type,)*
            $(pub(crate) $tail: $tail_type,)*
        }

        impl Table {
            fn complete(&self) -> Result<Operations, String> {
                Ok(Operations {
                    $($head: self.$head.ok_or(concat!("has no ", stringify!($head), " operation"))?,)*
                    $($tail: self.$tail.ok_or(concat!("has no ", stringify!($tail), " operation"))?,)*
                })
            }
        }
    };
}

operations! {
    {
        last_error: extern "C" fn() -> *const c_char,
        version: extern "C" fn() -> *const c_char,
        capabilities: unsafe extern "C" fn(*mut Capabilities) -> i32,
        ohtst_abi_stamp: unsafe extern "C" fn(*mut Stamp<2>) -> i32,
        hyperplane_abi_stamp: unsafe extern "C" fn(*mut Stamp<4>) -> i32,
    }
    bennett_chandler_abi_stamp
    {
        pafi_create: unsafe extern "C" fn(
            *const RgsaddlePafiConfig,
            i64,
            i64,
            *const f64,
            *const f64,
            i64,
        ) -> *mut RgsaddlePafi,
        pafi_set_config: unsafe extern "C" fn(*mut RgsaddlePafi, *const RgsaddlePafiConfig) -> i32,
        pafi_run: unsafe extern "C" fn(
            *mut RgsaddlePafi,
            Option<RgsaddlePointSurfaceFn>,
            *mut c_void,
        ) -> i32,
        pafi_result: unsafe extern "C" fn(*const RgsaddlePafi, *mut RgsaddlePafiResult) -> i32,
        pafi_profile: unsafe extern "C" fn(
            *const RgsaddlePafi,
            *mut f64,
            *mut f64,
            *mut f64,
            *mut f64,
            *mut f64,
            i64,
            *mut i64,
        ) -> i32,
        pafi_free: unsafe extern "C" fn(*mut RgsaddlePafi),
        ohtst_create: unsafe extern "C" fn(
            *const RgsaddleOhtstConfig,
            i64,
            *const f64,
            *const f64,
        ) -> *mut RgsaddleOhtst,
        ohtst_set_config: unsafe extern "C" fn(
            *mut RgsaddleOhtst,
            *const RgsaddleOhtstConfig,
        ) -> i32,
        ohtst_run: unsafe extern "C" fn(
            *mut RgsaddleOhtst,
            Option<RgsaddlePointSurfaceFn>,
            *mut c_void,
        ) -> i32,
        ohtst_result: unsafe extern "C" fn(*const RgsaddleOhtst, *mut RgsaddleOhtstResult) -> i32,
        ohtst_curve: unsafe extern "C" fn(
            *const RgsaddleOhtst,
            *mut f64,
            *mut f64,
            i64,
            *mut i64,
        ) -> i32,
        ohtst_free: unsafe extern "C" fn(*mut RgsaddleOhtst),
        hyperplane_sampler_create: extern "C" fn(
            *mut c_void,
            Option<RgsaddleSampleHyperplaneFn>,
        ) -> *mut Sampler,
        hyperplane_sampler_free: unsafe extern "C" fn(*mut Sampler),
        hyperplane_thermodynamic_integration: unsafe extern "C" fn(
            *mut Sampler,
            *const f64,
            *const f64,
            usize,
            *const RgsaddleHyperplaneTiConfig,
            *mut RgsaddleHyperplaneTiResult,
        ) -> i32,
    }
}

/// A NUL-terminated string of the library, or `otherwise` for null and for
/// the empty string.
fn text(pointer: *const c_char, otherwise: &str) -> String {
    if pointer.is_null() {
        return otherwise.into();
    }
    // SAFETY: rgflux returns NUL-terminated strings that live at least until
    // the next call on this thread.
    let found = unsafe { CStr::from_ptr(pointer) }.to_string_lossy();
    if found.is_empty() {
        otherwise.into()
    } else {
        found.into_owned()
    }
}

/// A library that passed every check of [`open`].
struct Rgflux {
    operations: Operations,
    version: RgsaddleVersion,
    /// Never closed: the worker threads of rgflux outlive the call that
    /// started them.
    _library: Library,
}

/// Load `candidate` and check it. The error says what is wrong with it.
fn open(candidate: &OsStr) -> Result<Rgflux, String> {
    type Fill<T> = unsafe extern "C" fn(*mut T) -> i32;
    type Compatible = unsafe extern "C" fn(*const Stamp<3>) -> i32;

    // SAFETY: the user named this file or installed it as rgflux, so its
    // initialisers may run.
    let library = unsafe { Library::new(candidate) }.map_err(|error| match error.source() {
        Some(source) => format!("{error}: {source}"),
        None => error.to_string(),
    })?;
    // SAFETY: the three entries have these types in every ABI major.
    let (abi_stamp, abi_compatible, ops_get) = unsafe {
        let (Ok(abi_stamp), Ok(abi_compatible), Ok(ops_get)) = (
            library.get::<Fill<Stamp<3>>>(b"rgflux_abi_stamp\0"),
            library.get::<Compatible>(b"rgflux_abi_compatible\0"),
            library.get::<Fill<Table>>(b"rgflux_ops_get\0"),
        ) else {
            return Err(
                "has no rgflux_abi_stamp, rgflux_abi_compatible or rgflux_ops_get (an rgflux \
                 without the loadable C interface)"
                    .into(),
            );
        };
        (*abi_stamp, *abi_compatible, *ops_get)
    };
    let served = Stamp::of(abi_stamp).ok_or("wrote no ABI stamp")?;
    let compiled = Stamp {
        version: RGFLUX_VERSION,
        sizes: PAFI_SIZES,
    };
    // SAFETY: `compiled` is one readable stamp.
    if unsafe { abi_compatible(&compiled) } != RGSADDLE_OK {
        return Err(format!(
            "serves ABI {served}, and rgsaddle was compiled against {compiled}"
        ));
    }

    // SAFETY: integers and nullable function pointers may be zero.
    let mut table: Table = unsafe { zeroed() };
    table.size = size_of::<Table>() as u32;
    // SAFETY: the table is writable for the size it declares.
    if unsafe { ops_get(&mut table) } != RGSADDLE_OK {
        return Err("rgflux_ops_get failed".into());
    }
    let operations = table.complete()?;
    same_sizes("OH-TST", operations.ohtst_abi_stamp, OHTST_SIZES)?;
    same_sizes(
        "hyperplane",
        operations.hyperplane_abi_stamp,
        HYPERPLANE_SIZES,
    )?;

    let mut capabilities = Capabilities {
        size: size_of::<Capabilities>() as u32,
        pafi: 0,
        ohtst: 0,
        hyperplane_ti: 0,
    };
    // SAFETY: the struct is writable for the size it declares.
    if unsafe { (operations.capabilities)(&mut capabilities) } != RGSADDLE_OK {
        return Err("the capabilities operation failed".into());
    }
    for (name, supported) in [
        ("pafi", capabilities.pafi),
        ("ohtst", capabilities.ohtst),
        ("hyperplane_ti", capabilities.hyperplane_ti),
    ] {
        if supported == 0 {
            return Err(format!("lacks the capability {name}"));
        }
    }
    Ok(Rgflux {
        operations,
        version: served.version,
        _library: library,
    })
}

/// Refuse a library whose structs of one method have other sizes.
fn same_sizes<const N: usize>(
    method: &str,
    stamp: unsafe extern "C" fn(*mut Stamp<N>) -> i32,
    compiled: [u64; N],
) -> Result<(), String> {
    let served = Stamp::of(stamp).ok_or_else(|| format!("wrote no {method} ABI stamp"))?;
    if served.sizes == compiled {
        return Ok(());
    }
    Err(format!(
        "has {method} structs of {:?} bytes, and rgsaddle was compiled against {compiled:?}",
        served.sizes
    ))
}

/// The one library to try, and how it was chosen.
fn candidate(named: Option<OsString>) -> (OsString, &'static str) {
    match named.filter(|name| !name.is_empty()) {
        Some(name) => (name, "named by RGFLUX_LIBRARY"),
        None => (library_filename("rgflux"), "RGFLUX_LIBRARY is not set"),
    }
}

/// Print one line when the environment asks for it.
fn report(line: fmt::Arguments<'_>) {
    if env::var_os(REPORT_VARIABLE).is_some_and(|value| !value.is_empty()) {
        // The report is optional, and a closed stream is not an error.
        let _ = writeln!(io::stderr(), "{line}");
    }
}

static LOADED: OnceLock<Rgflux> = OnceLock::new();
static LOADING: Mutex<()> = Mutex::new(());

/// The loaded library, loading it on the first call.
fn load() -> Result<&'static Operations, String> {
    if let Some(rgflux) = LOADED.get() {
        return Ok(&rgflux.operations);
    }
    let _loading = LOADING.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(rgflux) = LOADED.get() {
        return Ok(&rgflux.operations);
    }
    let (path, chosen) = candidate(env::var_os(LIBRARY_VARIABLE));
    let path_text = path.display();
    match open(&path) {
        Ok(rgflux) => {
            report(format_args!(
                "abi library=rgflux header={}.{} loaded={}.{} version={} path={path_text} \
                 status=verified",
                RGFLUX_VERSION.major,
                RGFLUX_VERSION.minor,
                rgflux.version.major,
                rgflux.version.minor,
                text((rgflux.operations.version)(), "unknown"),
            ));
            Ok(&LOADED.get_or_init(|| rgflux).operations)
        }
        Err(why) => {
            let why = format!("no rgflux library: {path_text} ({chosen}): {why}");
            report(format_args!("rgsaddle: {why}"));
            Err(why)
        }
    }
}

/// The library when a call has loaded it. A handle to free exists only then,
/// so freeing never loads anything.
pub(crate) fn loaded() -> Option<&'static Operations> {
    LOADED.get().map(|rgflux| &rgflux.operations)
}

/// What a forwarded entry returns: a status or a handle.
pub(crate) trait Outcome {
    /// Returned when no rgflux can be loaded.
    const UNAVAILABLE: Self;
    /// Whether the call failed.
    fn failed(&self) -> bool;
}

impl Outcome for i32 {
    const UNAVAILABLE: Self = RGSADDLE_INVALID_PARAMETER;

    fn failed(&self) -> bool {
        *self != RGSADDLE_OK
    }
}

impl<T> Outcome for *mut T {
    const UNAVAILABLE: Self = ptr::null_mut();

    fn failed(&self) -> bool {
        self.is_null()
    }
}

/// Make one call to rgflux. Afterwards `rgsaddle_last_error` has the reason
/// of a call that failed, or why no library could be loaded, and is empty
/// for a call that succeeded.
///
/// The library comes before the arguments: without it no session exists, so
/// a check of the handle would hide that it is missing.
pub(crate) fn forward<T: Outcome>(call: impl FnOnce(&Operations) -> T) -> T {
    let operations = match load() {
        Ok(operations) => operations,
        Err(why) => {
            set_last_error(&why);
            return T::UNAVAILABLE;
        }
    };
    let outcome = call(operations);
    if outcome.failed() {
        set_last_error(&text((operations.last_error)(), "rgflux gave no reason"));
    } else {
        clear_last_error();
    }
    outcome
}

/// A config that starts with the ABI version of the side that built it.
///
/// # Safety
///
/// The type is `repr(C)`, starts with an [`RgsaddleVersion`], and has numbers
/// for members, so that zero bytes are a value of it.
pub(crate) unsafe trait Versioned: Copy {}

// SAFETY: declared `repr(C)` with the version first and numbers after it.
unsafe impl Versioned for RgsaddlePafiConfig {}
// SAFETY: as above.
unsafe impl Versioned for RgsaddleOhtstConfig {}
// SAFETY: as above.
unsafe impl Versioned for RgsaddleHyperplaneTiConfig {}

/// The config of a host with the version rgflux checks.
///
/// A config of another rgsaddle major becomes version 0.0, which no rgflux
/// serves, so rgflux refuses it with the status it has for a foreign major.
pub(crate) struct ForRgflux<T>(Option<T>);

impl<T: Versioned> ForRgflux<T> {
    /// # Safety
    ///
    /// `config` is null, or readable for a version, and for all of `T` when
    /// that version has the major of this library.
    pub(crate) unsafe fn new(config: *const T) -> Self {
        if config.is_null() {
            return Self(None);
        }
        // SAFETY: the version comes first in every major.
        let major = unsafe { config.cast::<RgsaddleVersion>().read() }.major;
        if major != RGSADDLE_ABI_MAJOR {
            // SAFETY: zero bytes are a `Versioned` value.
            return Self(Some(unsafe { zeroed() }));
        }
        // SAFETY: a config of this major is a readable `T`.
        let mut copy = unsafe { config.read() };
        // SAFETY: a `Versioned` value starts with its version.
        unsafe {
            ptr::from_mut(&mut copy)
                .cast::<RgsaddleVersion>()
                .write(RGFLUX_VERSION);
        }
        Self(Some(copy))
    }

    /// The translated config, or null when the host passed null.
    pub(crate) fn as_ptr(&self) -> *const T {
        self.0.as_ref().map_or(ptr::null(), ptr::from_ref)
    }
}

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;

    #[test]
    fn a_named_library_is_the_only_candidate() {
        let (path, chosen) = candidate(Some("/usr/lib/rgflux-test.so".into()));
        assert_eq!(path, "/usr/lib/rgflux-test.so");
        assert_eq!(chosen, "named by RGFLUX_LIBRARY");
        for unset in [None, Some(OsString::new())] {
            let (path, chosen) = candidate(unset);
            assert_eq!(path, library_filename("rgflux"));
            assert_eq!(chosen, "RGFLUX_LIBRARY is not set");
        }
    }

    #[test]
    fn a_file_that_is_not_there_is_named_in_the_reason() {
        let why = open(OsStr::new("/nonexistent/librgflux.so")).err().unwrap();
        assert!(why.contains("/nonexistent/librgflux.so"), "{why}");
    }

    #[test]
    fn the_version_of_a_config_is_translated() {
        // SAFETY: zero bytes are a `Versioned` value.
        let mut config: RgsaddleHyperplaneTiConfig = unsafe { zeroed() };
        config.nodes = 7;
        config.version = RgsaddleVersion {
            major: RGSADDLE_ABI_MAJOR,
            minor: 3,
        };
        // SAFETY: `config` is a readable config of this major.
        let translated = unsafe { ForRgflux::new(&config) };
        // SAFETY: a config that is not null translates to one that is not.
        let seen = unsafe { &*translated.as_ptr() };
        assert_eq!((seen.version.major, seen.version.minor), (1, 2));
        assert_eq!(seen.nodes, 7);
        // The host's own copy keeps its stamp.
        assert_eq!(config.version.minor, 3);

        // The major of rgflux itself is a foreign one here.
        config.version.major = RGFLUX_VERSION.major;
        // SAFETY: `config` is readable.
        let translated = unsafe { ForRgflux::new(&config) };
        // SAFETY: as above.
        let seen = unsafe { &*translated.as_ptr() };
        assert_eq!((seen.version.major, seen.version.minor), (0, 0));

        // SAFETY: null is allowed.
        let translated = unsafe { ForRgflux::<RgsaddleHyperplaneTiConfig>::new(ptr::null()) };
        assert!(translated.as_ptr().is_null());
    }

    #[test]
    fn versioned_structs_start_with_the_version() {
        assert_eq!(offset_of!(RgsaddlePafiConfig, version), 0);
        assert_eq!(offset_of!(RgsaddleOhtstConfig, version), 0);
        assert_eq!(offset_of!(RgsaddleHyperplaneTiConfig, version), 0);
    }
}
