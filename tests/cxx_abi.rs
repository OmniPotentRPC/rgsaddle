#![cfg(feature = "capi")]

use std::path::{Path, PathBuf};
use std::process::Command;

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/common/cdylib.rs"
));

/// Compiles `tests/c/<name>.cpp` with warnings as errors against
/// `librgsaddle.so` in `libdir` and returns the program.
fn compile_cxx(name: &str, libdir: &Path) -> PathBuf {
    let compiler = std::env::var("CXX").unwrap_or_else(|_| "c++".into());
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let program = std::env::temp_dir().join(format!("rgsaddle_cxx_{name}_{}", std::process::id()));
    let build = Command::new(compiler)
        .args(["-std=c++17", "-Wall", "-Wextra", "-Werror"])
        .arg(root.join(format!("tests/c/{name}.cpp")))
        .arg("-I")
        .arg(root.join("include"))
        .arg("-L")
        .arg(libdir)
        .arg("-lrgsaddle")
        .arg("-o")
        .arg(&program)
        .output()
        .expect("run the C++ compiler");
    assert!(
        build.status.success(),
        "{name}.cpp failed to build: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    program
}

/// Runs `command` against the library in `libdir`. It has to succeed and to
/// print `mark`.
fn run_cxx(command: &mut Command, libdir: &Path, mark: &str) {
    let run = command
        .env("LD_LIBRARY_PATH", libdir)
        .output()
        .expect("run the C++ program");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success() && stdout.contains(mark),
        "{command:?} failed: {}\nstdout: {stdout}\nstderr: {stderr}",
        run.status
    );
}

#[test]
fn cxx_session_wrapper_uses_the_official_abi() {
    let libdir = cdylib_dir();
    let program = compile_cxx("wrap_smoke", &libdir);
    run_cxx(&mut Command::new(&program), &libdir, "RGSADDLE_CXX_WRAP_OK");
    std::fs::remove_file(program).expect("remove the C++ program");
}

#[test]
fn cxx_landscape_limit_is_an_error_and_hessian_sees_x() {
    let libdir = cdylib_dir();
    let program = compile_cxx("landscape_host", &libdir);
    run_cxx(
        &mut Command::new(&program),
        &libdir,
        "RGSADDLE_LANDSCAPE_HOST_OK",
    );
    std::fs::remove_file(program).expect("remove the C++ program");
}

#[test]
fn cxx_landscape_guard_matches_the_symbol_minor() {
    let cc = std::env::var("CC").unwrap_or_else(|_| "gcc".into());
    let mock_c = std::env::temp_dir().join(format!("rgsaddle_mock_abi65_{}.c", std::process::id()));
    let mock_so =
        std::env::temp_dir().join(format!("rgsaddle_mock_abi65_{}.so", std::process::id()));
    let libdir = cdylib_dir();
    let program = compile_cxx("landscape_guard", &libdir);
    run_cxx(
        &mut Command::new(&program),
        &libdir,
        "RGSADDLE_LANDSCAPE_GUARD_OK",
    );

    // Also verify that rgsaddle::Landscape refuses a library reporting ABI 2.65.
    std::fs::write(
        &mock_c,
        "#include <stdint.h>\ntypedef struct { uint32_t major; uint32_t minor; } v_t;\nint32_t rgsaddle_abi_stamp(v_t *out) { if (!out) return -1; out->major = 2u; out->minor = 65u; return 0; }\n",
    )
    .expect("write mock ABI 2.65 C shim");
    let mock_build = Command::new(&cc)
        .arg("-shared")
        .arg("-fPIC")
        .arg(&mock_c)
        .arg("-o")
        .arg(&mock_so)
        .output()
        .expect("compile mock ABI 2.65 shim");
    assert!(
        mock_build.status.success(),
        "mock shim compile failed: {}",
        String::from_utf8_lossy(&mock_build.stderr)
    );
    run_cxx(
        Command::new(&program)
            .arg("--expect-refused")
            .env("LD_PRELOAD", &mock_so),
        &libdir,
        "RGSADDLE_LANDSCAPE_GUARD_REFUSED_OK",
    );

    let _ = std::fs::remove_file(mock_c);
    let _ = std::fs::remove_file(mock_so);
    std::fs::remove_file(program).expect("remove the C++ program");
}

/// The descriptor band needs the feature `descriptor-core`. A test binary
/// without it links a library of its own.
#[test]
fn cxx_descriptor_band_wrapper_steps_the_hcn_model() {
    let mut features = active_features();
    let own_target = if cfg!(feature = "descriptor-core") {
        None
    } else {
        features.push("descriptor-core");
        Some("with-descriptor")
    };
    let libdir = build_fresh_cdylib(&features, own_target);
    let program = compile_cxx("descriptor_band_wrap", &libdir);
    run_cxx(
        &mut Command::new(&program),
        &libdir,
        "RGSADDLE_DESCRIPTOR_BAND_WRAP_OK",
    );
    std::fs::remove_file(program).expect("remove the C++ program");
}

/// The constructor from a framed `RgDescConfig` message needs the feature
/// `descriptor`, which compiles the Cap'n Proto schema.
#[cfg(feature = "descriptor")]
#[test]
fn cxx_descriptor_band_from_a_plan_steps_like_the_specification() {
    let plan = rgdesc_conf::ResolvedDescriptorConf {
        family: rgdesc_conf::DescriptorFamily::MorsePair,
        morse: rgdesc_core::MorsePairConfig {
            alpha: 1.5,
            ..Default::default()
        },
        ..Default::default()
    };
    let message = rgdesc_conf::to_capnp_bytes(&plan).expect("encode the plan");
    let plan_file =
        std::env::temp_dir().join(format!("rgsaddle_descriptor_plan_{}", std::process::id()));
    std::fs::write(&plan_file, message).expect("write the plan");
    let libdir = cdylib_dir();
    let program = compile_cxx("descriptor_band_message", &libdir);
    run_cxx(
        Command::new(&program).arg(&plan_file),
        &libdir,
        "RGSADDLE_DESCRIPTOR_BAND_MESSAGE_OK",
    );
    std::fs::remove_file(plan_file).expect("remove the plan");
    std::fs::remove_file(program).expect("remove the C++ program");
}
