//! The PAFI, OH-TST and lambda integration calls of the C ABI without an
//! rgflux library, with one that has to be refused, and with one that
//! answers.
//!
//! The library is tests/c/rgflux_stand_in.c, which prints what it is handed
//! and holds no method, so these tests need only a C compiler.
//! tests/hyperplane_abi.rs and tests/pafi_ohtst_abi.rs check the numbers of
//! the methods against an installed rgflux.

#![cfg(feature = "capi")]

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/common/c_host.rs"
));

/// The host and the stand-in, in a directory that goes with this value.
struct Fixture {
    directory: PathBuf,
}

impl Fixture {
    /// `None` without a C compiler.
    fn new(test: &str) -> Option<Self> {
        let Some(cc) = cc() else {
            eprintln!("no C compiler; skipping");
            return None;
        };
        let fixture = Self {
            directory: std::env::temp_dir()
                .join(format!("rgsaddle_forwarding_{test}_{}", std::process::id())),
        };
        fs::create_dir_all(fixture.path("installed")).unwrap();
        compile_host(&cc, "rgflux_forwarding", &fixture.path("host"));
        let header = Path::new(env!("CARGO_MANIFEST_DIR")).join("third_party/rgflux");
        compile(
            &cc,
            "rgflux_stand_in",
            &fixture.stand_in(),
            &[
                "-shared".as_ref(),
                "-fPIC".as_ref(),
                "-I".as_ref(),
                header.as_ref(),
            ],
        );
        Some(fixture)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.directory.join(name)
    }

    /// The stand-in under the name the loader of the platform searches for.
    fn stand_in(&self) -> PathBuf {
        self.path("installed/librgflux.so")
    }

    /// The host in one state. No variable that rgsaddle reads comes from the
    /// environment of the test run.
    fn host(&self, state: &str) -> Command {
        let mut host = Command::new(self.path("host"));
        host.arg(state)
            .env("LD_LIBRARY_PATH", cdylib_dir())
            .env_remove("RGFLUX_LIBRARY")
            .env_remove("RGFLUX_STAND_IN")
            .env_remove("RGSADDLE_RGFLUX_REPORT");
        host
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.directory);
    }
}

/// The standard output of a host that found nothing wrong.
fn stdout_of(host: &mut Command) -> String {
    let Output {
        status,
        stdout,
        stderr,
    } = host.output().expect("run the host");
    let stdout = String::from_utf8(stdout).unwrap();
    let stderr = String::from_utf8(stderr).unwrap();
    assert!(
        status.success() && stderr.is_empty(),
        "{status}\nstdout: {stdout}\nstderr: {stderr}"
    );
    stdout
}

/// Compare line by line, so that a failure shows one call.
fn assert_lines(actual: &str, expected: &str) {
    for (actual, expected) in actual.lines().zip(expected.lines()) {
        assert_eq!(actual, expected);
    }
    assert_eq!(actual.lines().count(), expected.lines().count());
}

/// The search path of the loader with `first` before the rgsaddle library.
fn search(first: &Path) -> std::ffi::OsString {
    std::env::join_paths([first, &cdylib_dir()]).unwrap()
}

/// What the host and the stand-in print when every call goes through: each
/// argument, config, request, record and result with the values the other
/// side gave it, the version of the reader on every struct, and the reason
/// of each refusal.
const FORWARDED: &str = "\
no config
  NULL, the stand-in needs a config
a config of another major
  NULL, the stand-in serves another major
pafi_create: flags 1 thermal 2 mobility 3 time_step 4 thermalize 5 stride 6 samples 7 blocks 8 \
seed 9 fix_com 10 retain 11 target_error 12 max_rounds 13
  2 frames of 3 from 1, 4 arcs from 5
  a handle, none
pafi_set_config: flags 1 thermal 2 mobility 3 time_step 4 thermalize 5 stride 6 samples 7 \
blocks 8 seed 9 fix_com 10 retain 11 target_error 12 max_rounds 13
  0, none
a config of another major
  -11, the stand-in serves another major
pafi_run: surface: user PAFI, 2 coordinates 1 2, energy 3 gradient 4 5
  0, none
pafi_run: energy 0 gradient 0 0
  -6, rgflux gave no reason
pafi_result:
  0, none
  version of rgsaddle.h flags 1 barrier 2 barrier_error 3 dividing 4 samples 5 evaluations 6
pafi_profile: capacity 7
  0, none
  arcs 1 gradients 2 gradient_errors 3 free_energy 4 free_energy_errors 5 written 6
pafi_free:
a config of another major
  NULL, the stand-in serves another major
ohtst_create: flags 1 thermal 2 sample_time_step 3 sample_friction 4 sample_burn_in 5 \
sample_stride 6 sample_records 7 sample_blocks 8 sample_seed 9 sample_retain 10 \
sample_integrator 11 shooting_friction 12 shooting_time_step 13 shooting_steps 14 \
shooting_check_every 15 shooting_commit 16 shooting_shots 17 shooting_blocks 18 \
shooting_seed 19 counting 20
  2 coordinates, point 7 normal 9
  a handle, none
ohtst_set_config: flags 1 thermal 2 sample_time_step 3 sample_friction 4 sample_burn_in 5 \
sample_stride 6 sample_records 7 sample_blocks 8 sample_seed 9 sample_retain 10 \
sample_integrator 11 shooting_friction 12 shooting_time_step 13 shooting_steps 14 \
shooting_check_every 15 shooting_commit 16 shooting_shots 17 shooting_blocks 18 \
shooting_seed 19 counting 20
  0, none
a config of another major
  -11, the stand-in serves another major
ohtst_run: surface: user OH-TST, 2 coordinates 1 2, energy 3 gradient 4 5
  0, none
ohtst_result:
  0, none
  version of rgsaddle.h flags 1 kappa 2 error 3 shots 4 unassigned 5 reactive 6 recrossed 7 \
evaluations 8
ohtst_curve: capacity 4
  0, none
  times 1 kappa_of_t 2 written 3
ohtst_free:
no callback
  NULL, the stand-in needs a callback
no sampler
  -1, the stand-in needs a sampler
hyperplane_sampler_create:
  a handle, none
a config of another major
  -9, the stand-in serves another major
hyperplane_thermodynamic_integration: flags 1 thermal 2 nodes 3 thermalize 4 stride 5 samples 6 \
blocks 7 seed 8
  sample: context lambda, point 7 8 normal 9 10 dimension 2
  budget: version of rgsaddle.h flags 1 thermal 2 seed 3 thermalize 4 stride 5 samples 6 \
lambda 7 positions 8
  emit: constraint_force 1 position 2 3 projected_force 4 5 thermodynamic_derivative 6
  0, none
  free_energy 1 error 2 evaluations 3
hyperplane_sampler_free:
hyperplane_sampler_create:
  a handle, none
hyperplane_thermodynamic_integration: flags 1 thermal 2 nodes 3 thermalize 4 stride 5 samples 6 \
blocks 7 seed 8
  -6, rgflux gave no reason
hyperplane_sampler_free:
";

#[test]
fn every_argument_and_result_passes_through() {
    let Some(fixture) = Fixture::new("through") else {
        return;
    };
    let named = stdout_of(
        fixture
            .host("forwarded")
            .env("RGFLUX_LIBRARY", fixture.stand_in()),
    );
    assert_lines(&named, FORWARDED);

    // The minor of the library is informational.
    let newer = stdout_of(
        fixture
            .host("forwarded")
            .env("RGFLUX_LIBRARY", fixture.stand_in())
            .env("RGFLUX_STAND_IN", "minor"),
    );
    assert_lines(&newer, FORWARDED);

    // Without the variable, and with an empty one, the loader searches.
    for unset in [None, Some("")] {
        let mut host = fixture.host("forwarded");
        host.env("LD_LIBRARY_PATH", search(&fixture.path("installed")));
        if let Some(value) = unset {
            host.env("RGFLUX_LIBRARY", value);
        }
        assert_lines(&stdout_of(&mut host), FORWARDED);
    }
}

#[test]
fn every_call_reports_a_missing_library() {
    let Some(fixture) = Fixture::new("missing") else {
        return;
    };

    // A name replaces the search, so the stand-in on the search path stays
    // unused.
    let absent = fixture.path("absent.so");
    let reason = stdout_of(
        fixture
            .host("unavailable")
            .env("RGFLUX_LIBRARY", &absent)
            .env("LD_LIBRARY_PATH", search(&fixture.path("installed"))),
    );
    let named = format!(
        "no rgflux library: {} (named by RGFLUX_LIBRARY): ",
        absent.display()
    );
    assert!(
        reason.starts_with(&named) && reason.len() > named.len() + 1,
        "{reason}"
    );

    // An empty file comes first in the search, whatever is installed.
    fs::create_dir(fixture.path("empty")).unwrap();
    fs::write(fixture.path("empty/librgflux.so"), "").unwrap();
    let reason = stdout_of(
        fixture
            .host("unavailable")
            .env("LD_LIBRARY_PATH", search(&fixture.path("empty"))),
    );
    let searched = "no rgflux library: librgflux.so (RGFLUX_LIBRARY is not set): ";
    assert!(
        reason.starts_with(searched) && reason.len() > searched.len() + 1,
        "{reason}"
    );
}

#[test]
fn a_library_that_does_not_fit_is_refused() {
    let Some(fixture) = Fixture::new("refused") else {
        return;
    };
    let compiled = "and rgsaddle was compiled against";
    for (property, why) in [
        (
            "major",
            format!(
                "serves ABI 2.2 with struct sizes [8, 112, 56], {compiled} 1.2 with struct sizes \
                 [8, 112, 56]"
            ),
        ),
        (
            "PAFI size",
            format!(
                "serves ABI 1.2 with struct sizes [8, 120, 56], {compiled} 1.2 with struct sizes \
                 [8, 112, 56]"
            ),
        ),
        ("no stamp", "wrote no ABI stamp".into()),
        ("no table", "rgflux_ops_get failed".into()),
        ("no pafi_run", "has no pafi_run operation".into()),
        (
            "short table",
            "has no hyperplane_sampler_create operation".into(),
        ),
        ("no OH-TST stamp", "wrote no OH-TST ABI stamp".into()),
        (
            "OH-TST size",
            format!("has OH-TST structs of [176, 72] bytes, {compiled} [168, 72]"),
        ),
        (
            "hyperplane size",
            format!(
                "has hyperplane structs of [72, 40, 72, 24] bytes, {compiled} [72, 32, 72, 24]"
            ),
        ),
        (
            "no capabilities",
            "the capabilities operation failed".into(),
        ),
        (
            "no lambda integration",
            "lacks the capability hyperplane_ti".into(),
        ),
    ] {
        let reason = stdout_of(
            fixture
                .host("unavailable")
                .env("RGFLUX_LIBRARY", fixture.stand_in())
                .env("RGFLUX_STAND_IN", property),
        );
        let expected = format!(
            "no rgflux library: {} (named by RGFLUX_LIBRARY): {why}\n",
            fixture.stand_in().display()
        );
        assert_eq!(reason, expected, "{property}");
    }

    // A library with none of the three entries.
    let other = cdylib_dir().join("librgsaddle.so");
    let reason = stdout_of(fixture.host("unavailable").env("RGFLUX_LIBRARY", &other));
    assert_eq!(
        reason,
        format!(
            "no rgflux library: {} (named by RGFLUX_LIBRARY): has no rgflux_abi_stamp, \
             rgflux_abi_compatible or rgflux_ops_get (an rgflux without the loadable C \
             interface)\n",
            other.display()
        )
    );
}

#[test]
fn a_library_that_appears_later_is_loaded() {
    let Some(fixture) = Fixture::new("later") else {
        return;
    };
    let absent = fixture.path("absent.so");
    let stdout = stdout_of(
        fixture
            .host("late")
            .arg(fixture.stand_in())
            .env("RGFLUX_LIBRARY", &absent),
    );
    let (reason, forwarded) = stdout.split_once('\n').unwrap();
    assert!(reason.contains("absent.so"), "{reason}");
    assert_lines(forwarded, FORWARDED);
}

#[test]
fn the_report_names_the_library_once() {
    let Some(fixture) = Fixture::new("report") else {
        return;
    };
    let report = |state: &str, library: &Path, requested: &OsStr| {
        let output = fixture
            .host(state)
            .env("RGFLUX_LIBRARY", library)
            .env("RGSADDLE_RGFLUX_REPORT", requested)
            .output()
            .expect("run the host");
        assert!(output.status.success(), "{}", output.status);
        String::from_utf8(output.stderr).unwrap()
    };

    // Eight threads make the first call at the same time.
    let library = fixture.stand_in();
    assert_eq!(
        report("together", &library, "1".as_ref()),
        format!(
            "abi library=rgflux header=1.2 loaded=1.2 version=stand-in path={} status=verified\n",
            library.display()
        )
    );
    assert_eq!(report("together", &library, "".as_ref()), "");

    // Every call tries again, and every attempt is reported.
    let absent = fixture.path("absent.so");
    let failed = report("unavailable", &absent, "1".as_ref());
    let start = format!("rgsaddle: no rgflux library: {} (", absent.display());
    assert!(failed.lines().count() > 1, "{failed}");
    assert!(
        failed.lines().all(|line| line.starts_with(&start)),
        "{failed}"
    );
}
