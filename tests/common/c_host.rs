include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/common/cdylib.rs"
));

/// The first C compiler that answers.
fn cc() -> Option<String> {
    [
        std::env::var("CC").ok(),
        Some("cc".into()),
        Some("gcc".into()),
    ]
    .into_iter()
    .flatten()
    .find(|name| {
        std::process::Command::new(name)
            .arg("--version")
            .output()
            .is_ok()
    })
}

/// Compile `tests/c/<name>.c` with warnings as errors.
fn compile(cc: &str, name: &str, output: &std::path::Path, arguments: &[&std::ffi::OsStr]) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = std::process::Command::new(cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
        .arg(root.join(format!("tests/c/{name}.c")))
        .args(arguments)
        .arg("-o")
        .arg(output)
        .output()
        .expect("run the C compiler");
    assert!(
        build.status.success(),
        "{name}.c failed to build: {}",
        String::from_utf8_lossy(&build.stderr)
    );
}

/// Compile `tests/c/<name>.c` as a program that links a freshly built
/// `librgsaddle.so`.
fn compile_host(cc: &str, name: &str, output: &std::path::Path) {
    let include = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("include");
    let libraries = cdylib_dir();
    compile(
        cc,
        name,
        output,
        &[
            "-I".as_ref(),
            include.as_ref(),
            "-L".as_ref(),
            libraries.as_ref(),
            "-lrgsaddle".as_ref(),
            "-lm".as_ref(),
            "-pthread".as_ref(),
        ],
    );
}
