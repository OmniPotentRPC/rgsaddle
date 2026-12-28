//! The Fortran module ABI minor matches the C header.

use std::fs;

fn header_minor() -> u32 {
    let header = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/include/rgsaddle.h"))
        .expect("header");
    header
        .lines()
        .find_map(|line| {
            let rest = line.trim().strip_prefix("#define RGSADDLE_ABI_MINOR ")?;
            rest.strip_suffix('u')?.parse().ok()
        })
        .expect("RGSADDLE_ABI_MINOR")
}

fn module_minor() -> u32 {
    let source = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/fortran/rgsaddle.f90"))
        .expect("fortran module");
    source
        .lines()
        .find_map(|line| {
            let rest = line
                .trim()
                .strip_prefix("integer(c_int), parameter, public :: RGSADDLE_ABI_MINOR = ")?;
            let digits = rest.split('_').next()?;
            digits.parse().ok()
        })
        .expect("fortran RGSADDLE_ABI_MINOR")
}

#[test]
fn fortran_module_minor_matches_the_header() {
    assert_eq!(
        module_minor(),
        header_minor(),
        "fortran/rgsaddle.f90 hardcodes a minor that is not the header"
    );
}
