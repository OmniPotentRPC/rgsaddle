include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/common/c_host.rs"
));

/// Run `tests/c/<name>.c` with the rgflux library that `RGFLUX_LIBRARY`
/// names, and check that it prints `mark`.
///
/// Without that library or a C compiler the test is skipped.
/// `RGSADDLE_REQUIRE_RGFLUX=1` turns the skip into a failure.
fn run_with_rgflux(name: &str, mark: &str) {
    let skip = |reason: &str| {
        assert!(
            std::env::var("RGSADDLE_REQUIRE_RGFLUX").as_deref() != Ok("1"),
            "{reason}"
        );
        eprintln!("{reason}; skipping");
    };
    if std::env::var_os("RGFLUX_LIBRARY").is_none_or(|path| path.is_empty()) {
        return skip("RGFLUX_LIBRARY names no library");
    }
    let Some(cc) = cc() else {
        return skip("no C compiler");
    };
    let program = std::env::temp_dir().join(format!("rgsaddle_{name}_{}", std::process::id()));
    compile_host(&cc, name, &program);
    let run = std::process::Command::new(&program)
        .env("LD_LIBRARY_PATH", cdylib_dir())
        .output()
        .expect("run the C program");
    let _ = std::fs::remove_file(&program);
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success() && stdout.contains(mark),
        "{name}.c failed: {}\nstdout: {stdout}\nstderr: {stderr}",
        run.status
    );
}
