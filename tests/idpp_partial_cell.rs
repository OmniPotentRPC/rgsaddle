//! Slab and wire cells on the IDPP and sequential IDPP path seeds.
//!
//! Fully periodic and null-cell interiors are compared by `f64::to_bits`
//! against the outputs recorded on develop before this change.

use ndarray::{Array1, Array2, array};
use rgsaddle::mic::ImageCell;
use rgsaddle::{
    IdppConfig, SaddleError, SidppAlternatingConfig, idpp_path_fixed_image, linear_path_image,
    sidpp_alternating_inverse_distance_path_image, sidpp_alternating_path_image,
};

fn lattice(rows: [[f64; 3]; 3]) -> (ImageCell, [f64; 9]) {
    let cell = ImageCell::from_rows(rows).unwrap_or_else(|err| panic!("{err}"));
    let flat = [
        rows[0][0], rows[0][1], rows[0][2], rows[1][0], rows[1][1], rows[1][2], rows[2][0],
        rows[2][1], rows[2][2],
    ];
    (cell, flat)
}

fn slab() -> (ImageCell, [f64; 9]) {
    lattice([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]])
}

fn wire() -> (ImageCell, [f64; 9]) {
    lattice([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
}

fn partial(cell: &ImageCell) -> minimage::PartialCell {
    match *cell {
        ImageCell::Partial(cell) => cell,
        ImageCell::Full(_) => panic!("expected a slab or a wire"),
    }
}

fn idpp_stop() -> IdppConfig {
    IdppConfig::default()
        .with_max_iterations(800)
        .with_grad_tol(1e-8)
        .with_max_move(0.2)
}

fn sidpp_stop(short: usize, final_iterations: usize) -> SidppAlternatingConfig {
    SidppAlternatingConfig::default()
        .with_short_iterations(short)
        .with_final_iterations(final_iterations)
        .with_force_tol(1e-6)
        .with_max_move(0.2)
        .with_pull(idpp_stop())
}

fn seeds(
    reactant: &Array1<f64>,
    product: &Array1<f64>,
    cell: &ImageCell,
) -> Vec<(&'static str, Array2<f64>)> {
    let idpp = idpp_path_fixed_image(
        reactant.view(),
        product.view(),
        3,
        Some(cell),
        &[],
        &idpp_stop(),
    )
    .expect("idpp");
    let sequential = sidpp_alternating_path_image(
        reactant.view(),
        product.view(),
        3,
        Some(cell),
        &[],
        &sidpp_stop(40, 80),
    )
    .expect("sequential");
    let inverse = sidpp_alternating_inverse_distance_path_image(
        reactant.view(),
        product.view(),
        3,
        Some(cell),
        &[],
        &sidpp_stop(40, 80),
    )
    .expect("inverse");
    vec![
        ("idpp", idpp),
        ("sequential", sequential),
        ("inverse", inverse),
    ]
}

fn norm3(d: [f64; 3]) -> f64 {
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

fn pair(cell: &minimage::PartialCell, pos: &[f64], i: usize, j: usize) -> f64 {
    let p = [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]];
    let q = [pos[3 * j], pos[3 * j + 1], pos[3 * j + 2]];
    norm3(cell.displacement_euclidean(p, q))
}

fn cartesian_pair(pos: &[f64], i: usize, j: usize) -> f64 {
    let mut acc = 0.0;
    for c in 0..3 {
        let d = pos[3 * i + c] - pos[3 * j + c];
        acc += d * d;
    }
    acc.sqrt()
}

fn mic_midpoint(cell: &minimage::PartialCell, reactant: &[f64], product: &[f64]) -> Vec<f64> {
    let mut out = reactant.to_vec();
    for a in 0..reactant.len() / 3 {
        let p = [reactant[3 * a], reactant[3 * a + 1], reactant[3 * a + 2]];
        let q = [product[3 * a], product[3 * a + 1], product[3 * a + 2]];
        let d = cell.displacement_euclidean(p, q);
        for c in 0..3 {
            out[3 * a + c] = p[c] + 0.5 * d[c];
        }
    }
    out
}

fn assert_close(got: &[f64], want: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}");
    let mut worst = 0.0_f64;
    for (g, w) in got.iter().zip(want) {
        worst = worst.max((g - w).abs());
    }
    assert!(
        worst <= tol,
        "{label} worst {worst}: got {got:?} want {want:?}"
    );
}

#[test]
fn slab_bond_follows_the_partial_image_and_keeps_z() {
    let (cell, _) = slab();
    let mic = partial(&cell);
    let reactant = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let product = array![0.0, 0.0, 0.0, 9.2, 0.0, 0.2];
    let partial_mean = 0.5
        * (pair(&mic, reactant.as_slice().unwrap(), 0, 1)
            + pair(&mic, product.as_slice().unwrap(), 0, 1));
    let cartesian_mean = 0.5
        * (cartesian_pair(reactant.as_slice().unwrap(), 0, 1)
            + cartesian_pair(product.as_slice().unwrap(), 0, 1));
    assert!(
        (partial_mean - cartesian_mean).abs() > 2.0,
        "means {partial_mean} {cartesian_mean}"
    );
    for (label, path) in seeds(&reactant, &product, &cell) {
        let row = path.row(1);
        let bond = pair(&mic, row.as_slice().unwrap(), 0, 1);
        assert!(
            (bond - partial_mean).abs() < 0.05,
            "{label} bond {bond} partial mean {partial_mean}"
        );
        assert!(
            (bond - cartesian_mean).abs() > 2.0,
            "{label} bond {bond} cartesian mean {cartesian_mean}"
        );
        let z0 = row[2];
        let z1 = row[5];
        // Relaxation stretches the short image along its bond, so z can
        // leave the linear segment by a fraction of an angstrom. It does
        // not pick up a lattice shift: the open component is unchanged.
        assert!(
            z0.abs() < 1.0,
            "{label} atom 0 z {z0} left the open segment"
        );
        assert!(
            (-1.0..=1.2).contains(&z1),
            "{label} atom 1 z {z1} left the unwrapped segment"
        );
        let gap = mic.displacement_euclidean([row[0], row[1], row[2]], [row[3], row[4], row[5]]);
        assert!(
            (gap[2] - (z1 - z0)).abs() < 1e-12,
            "{label} wrapped the open axis"
        );
    }
}

#[test]
fn a_pure_open_shift_stays_at_the_straight_midpoint() {
    let (cell, _) = slab();
    let reactant = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    for shift in [100.0_f64, 5000.0] {
        let product = array![0.0, 0.0, shift, 1.0, 0.0, shift];
        let want = array![0.0, 0.0, shift / 2.0, 1.0, 0.0, shift / 2.0];
        for (label, path) in seeds(&reactant, &product, &cell) {
            assert_close(
                path.row(1).as_slice().unwrap(),
                want.as_slice().unwrap(),
                1e-6,
                label,
            );
        }
    }
}

#[test]
fn a_tilted_slab_uses_the_partial_displacement() {
    let rows = [[10.0, 0.0, 20.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]];
    let (cell, _) = lattice(rows);
    let mic = partial(&cell);
    let reactant = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let product = array![0.0, 0.0, 0.0, 80.0, 0.0, 0.0];
    let want = mic_midpoint(
        &mic,
        reactant.as_slice().unwrap(),
        product.as_slice().unwrap(),
    );
    let cartesian = [0.0, 0.0, 0.0, 40.5, 0.0, 0.0];
    let wrapped_x = 1.0 + 0.5 * (79.0 - 10.0 * (79.0_f64 / 10.0).round());
    assert!((want[3] - cartesian[3]).abs() > 5.0, "mic x {}", want[3]);
    assert!(
        (want[3] - wrapped_x).abs() > 5.0,
        "axis-aligned x {wrapped_x}"
    );
    let straight = linear_path_image(reactant.view(), product.view(), 3, Some(&cell)).unwrap();
    assert_close(straight.row(1).as_slice().unwrap(), &want, 1e-12, "linear");
    let idpp = idpp_path_fixed_image(
        reactant.view(),
        product.view(),
        3,
        Some(&cell),
        &[],
        &idpp_stop(),
    )
    .unwrap();
    // L-BFGS steps along the bond before it tests the gradient. The
    // half-step length is not the mean endpoint distance, so the image
    // moves a few hundredths of an angstrom and stays on that bond.
    assert_close(idpp.row(1).as_slice().unwrap(), &want, 0.05, "idpp");
    let sequential = sidpp_alternating_path_image(
        reactant.view(),
        product.view(),
        3,
        Some(&cell),
        &[],
        &sidpp_stop(0, 0),
    )
    .unwrap();
    assert_close(
        sequential.row(1).as_slice().unwrap(),
        &want,
        1e-12,
        "sequential",
    );
    // A long pull walks into another lattice image of the same pair
    // distance. One step stays on the partial-cell bond, a few hundredths
    // of an angstrom from the half step, and off the Cartesian midpoint.
    let inverse = sidpp_alternating_inverse_distance_path_image(
        reactant.view(),
        product.view(),
        3,
        Some(&cell),
        &[],
        &SidppAlternatingConfig::default()
            .with_short_iterations(0)
            .with_final_iterations(0)
            .with_pull(
                IdppConfig::default()
                    .with_max_iterations(1)
                    .with_grad_tol(1e-8)
                    .with_max_move(0.05),
            ),
    )
    .unwrap();
    let row = inverse.row(1);
    assert_close(row.as_slice().unwrap(), &want, 0.05, "inverse");
    assert!(
        (row[3] - cartesian[3]).abs() > 5.0,
        "inverse x {} fell on the Cartesian midpoint",
        row[3]
    );
    assert!(
        (row[3] - wrapped_x).abs() > 5.0,
        "inverse x {} is an axis-aligned wrap",
        row[3]
    );
}

#[test]
fn a_wire_wraps_only_the_periodic_component() {
    let (cell, _) = wire();
    let mic = partial(&cell);
    let reactant = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let product = array![0.0, 0.0, 0.0, 9.2, 3.0, -4.0];
    let mid = mic_midpoint(
        &mic,
        reactant.as_slice().unwrap(),
        product.as_slice().unwrap(),
    );
    for (label, path) in seeds(&reactant, &product, &cell) {
        let row = path.row(1);
        let bond = mic.displacement_euclidean([row[0], row[1], row[2]], [row[3], row[4], row[5]]);
        assert!(bond[0].abs() < 2.0, "{label} bond x {}", bond[0]);
        assert!(
            (row[4] - mid[4]).abs() < 1.0 && (row[5] - mid[5]).abs() < 1.0,
            "{label} open components {:?} left the partial midpoint {mid:?}",
            row.as_slice().unwrap()
        );
        assert!(
            (row[4] - 1.5).abs() < 5.0,
            "{label} y {} looks wrapped",
            row[4]
        );
    }
}

#[test]
fn a_wire_keeps_the_three_minimum_image_pair_distances() {
    let (cell, _) = wire();
    let mic = partial(&cell);
    let ends = array![0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 8.0, 0.0, 0.0];
    let free = cartesian_pair(ends.as_slice().unwrap(), 0, 2);
    assert!((free - 8.0).abs() < 1e-12, "free-space 0-2 is {free}");
    for (label, path) in seeds(&ends, &ends, &cell) {
        let row = path.row(1);
        assert_close(
            row.as_slice().unwrap(),
            ends.as_slice().unwrap(),
            1e-9,
            label,
        );
        let d01 = pair(&mic, row.as_slice().unwrap(), 0, 1);
        let d02 = pair(&mic, row.as_slice().unwrap(), 0, 2);
        let d12 = pair(&mic, row.as_slice().unwrap(), 1, 2);
        assert!((d01 - 4.0).abs() < 1e-9, "{label} 0-1 {d01}");
        assert!((d02 - 2.0).abs() < 1e-9, "{label} 0-2 {d02}");
        assert!((d12 - 4.0).abs() < 1e-9, "{label} 1-2 {d12}");
    }
}

fn recorded_ends() -> (Array1<f64>, Array1<f64>) {
    (
        array![0.2, -0.4, 0.1, 1.5, 0.3, -0.2],
        array![0.2, -0.4, 0.1, 8.7, -0.5, 0.6],
    )
}

fn bits(path: &Array2<f64>) -> [u64; 6] {
    let row = path.row(1);
    std::array::from_fn(|i| row[i].to_bits())
}

fn assert_recorded(path: &Array2<f64>, want: [u64; 6], label: &str) {
    let got = bits(path);
    assert_eq!(got, want, "{label} bits {got:x?} want {want:x?}");
}

#[test]
fn fully_periodic_and_null_interiors_match_the_recorded_bits() {
    let (reactant, product) = recorded_ends();
    let (ortho, _) = lattice([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
    assert!(matches!(ortho, ImageCell::Full(_)));
    let idpp = IdppConfig::default()
        .with_max_iterations(25)
        .with_grad_tol(1e-6)
        .with_max_move(0.1);
    let sidpp = SidppAlternatingConfig::default()
        .with_short_iterations(3)
        .with_final_iterations(3)
        .with_alpha(0.33)
        .with_force_tol(1e-3)
        .with_max_move(0.1)
        .with_spring(5.0);
    let inverse = SidppAlternatingConfig::default()
        .with_short_iterations(2)
        .with_final_iterations(2)
        .with_alpha(0.33)
        .with_force_tol(1e-3)
        .with_max_move(0.1)
        .with_spring(5.0)
        .with_pull(
            IdppConfig::default()
                .with_max_iterations(2)
                .with_grad_tol(1e-3)
                .with_max_move(0.1),
        );
    let collective = SidppAlternatingConfig::default()
        .with_short_iterations(0)
        .with_final_iterations(3)
        .with_alpha(0.33)
        .with_force_tol(1e-3)
        .with_max_move(0.1)
        .with_spring(5.0);

    for (label, cell, idpp_bits, sidpp_bits, inverse_bits, collective_bits) in [
        (
            "ortho",
            Some(&ortho),
            [
                0x3fd882e4b23c0813,
                0xbfee5df0a4f3a5ac,
                0xbfb53ec5fc2353ef,
                0xbfb53ec5fc2353c2,
                0x3fdcbbe149e74b72,
                0x3fd882e4b23c0835,
            ],
            [
                0x3faed0a0184651a4,
                0xbfec11d9deedfb4a,
                0x3fa6fcaee2caf1e4,
                0x3f9035cb24abb58a,
                0x3fd40b33079c0e19,
                0x3fd46c1e0d19bd6d,
            ],
            [
                0x3fbe36cb13fa3cf7,
                0xbfea4518705f4ea9,
                0x3fa2f2748a685db0,
                0x3fa6e9ecd00173c3,
                0x3fd207d4a41d5733,
                0x3fd35740de876d9e,
            ],
            [
                0x3fd240d5edd09480,
                0xbfe58d08f61993e0,
                0x3f8659d4401d793e,
                0x3fa5e3f67477c96e,
                0x3fc739eddda43a13,
                0x3fd1fd7f8e93521e,
            ],
        ),
        (
            "null",
            None,
            [
                0x3fc32a2b2113191e,
                0xbfd9cc081573ebe6,
                0x3fb9565b9f212bde,
                0x401499e1da2a9a6a,
                0xbfb8cfdfaa305068,
                0x3fc9bb3896d5d078,
            ],
            [
                0x3fc9930cd71c41b1,
                0xbfd999f887201686,
                0x3fb999b0f271a4d2,
                0x40146668582e0c9d,
                0xbfb996b71a44db00,
                0x3fc998da88902e8a,
            ],
            [
                0x3fc99a8951f4837e,
                0xbfd9998bbcf1fded,
                0x3fb99995a693271f,
                0x401466661e6b807a,
                0xbfb99a0451c5d943,
                0x3fc999b535e3bb52,
            ],
            [
                0x3fc999999999999a,
                0xbfd999999999999a,
                0x3fb999999999999a,
                0x4014666666666666,
                0xbfb999999999999a,
                0x3fc9999999999999,
            ],
        ),
    ] {
        let idpp_path = idpp_path_fixed_image(reactant.view(), product.view(), 3, cell, &[], &idpp)
            .expect(label);
        let sidpp_path =
            sidpp_alternating_path_image(reactant.view(), product.view(), 3, cell, &[], &sidpp)
                .expect(label);
        let inverse_path = sidpp_alternating_inverse_distance_path_image(
            reactant.view(),
            product.view(),
            3,
            cell,
            &[],
            &inverse,
        )
        .expect(label);
        let collective_path = sidpp_alternating_path_image(
            reactant.view(),
            product.view(),
            3,
            cell,
            &[],
            &collective,
        )
        .expect(label);
        assert_recorded(&idpp_path, idpp_bits, &format!("{label} idpp"));
        assert_recorded(&sidpp_path, sidpp_bits, &format!("{label} sidpp"));
        assert_recorded(&inverse_path, inverse_bits, &format!("{label} inverse"));
        assert_recorded(
            &collective_path,
            collective_bits,
            &format!("{label} collective"),
        );
    }
}

#[test]
fn a_bad_partial_cell_is_refused_and_free_space_is_not_the_zero_matrix() {
    assert!(matches!(
        ImageCell::from_rows([[0.0; 3]; 3]),
        Err(SaddleError::Invalid(_))
    ));
    let mut open_nan = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]];
    open_nan[2][2] = f64::NAN;
    assert!(ImageCell::from_rows(open_nan).is_err());
    assert!(ImageCell::from_rows([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]]).is_err());
    assert!(ImageCell::from_rows([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).is_err());
    assert!(
        ImageCell::from_rows([[f64::MIN, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]).is_err()
    );
    let reactant = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let product = array![0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    assert!(
        idpp_path_fixed_image(
            reactant.view(),
            product.view(),
            3,
            None,
            &[],
            &IdppConfig::default().with_max_iterations(1),
        )
        .is_ok()
    );
}

#[cfg(feature = "capi")]
mod c_api {
    use super::*;
    use rgsaddle::capi::{
        RGSADDLE_INVALID_PARAMETER, RGSADDLE_OK, rgsaddle_idpp_fixed_path, rgsaddle_idpp_path,
        rgsaddle_sidpp_alternating_inverse_distance_path, rgsaddle_sidpp_alternating_path,
    };

    fn call_idpp(
        reactant: &[f64],
        product: &[f64],
        cell: *const f64,
        iters: i64,
        tol: f64,
        max_move: f64,
    ) -> (i32, Vec<f64>) {
        let mut out = vec![0.0; reactant.len() * 3];
        let rc = unsafe {
            rgsaddle_idpp_fixed_path(
                3,
                (reactant.len() / 3) as i64,
                reactant.as_ptr(),
                product.as_ptr(),
                cell,
                std::ptr::null(),
                iters,
                tol,
                max_move,
                out.as_mut_ptr(),
            )
        };
        (rc, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn call_sidpp(
        reactant: &[f64],
        product: &[f64],
        cell: *const f64,
        short: i64,
        final_iterations: i64,
        force_tol: f64,
        max_move: f64,
        inverse: bool,
    ) -> (i32, Vec<f64>) {
        let mut out = vec![0.0; reactant.len() * 3];
        let n_atoms = (reactant.len() / 3) as i64;
        let rc = unsafe {
            if inverse {
                rgsaddle_sidpp_alternating_inverse_distance_path(
                    3,
                    n_atoms,
                    reactant.as_ptr(),
                    product.as_ptr(),
                    cell,
                    std::ptr::null(),
                    0.33,
                    short,
                    final_iterations,
                    force_tol,
                    max_move,
                    5.0,
                    out.as_mut_ptr(),
                )
            } else {
                rgsaddle_sidpp_alternating_path(
                    3,
                    n_atoms,
                    reactant.as_ptr(),
                    product.as_ptr(),
                    cell,
                    std::ptr::null(),
                    0.33,
                    short,
                    final_iterations,
                    force_tol,
                    max_move,
                    5.0,
                    out.as_mut_ptr(),
                )
            }
        };
        (rc, out)
    }

    fn interior_bits(flat: &[f64]) -> [u64; 6] {
        std::array::from_fn(|i| flat[6 + i].to_bits())
    }

    #[test]
    fn c_slab_matches_the_rust_seed() {
        let (cell, flat) = slab();
        let reactant = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let product = [0.0, 0.0, 0.0, 9.2, 0.0, 0.2];
        let rust = idpp_path_fixed_image(
            Array1::from(reactant.to_vec()).view(),
            Array1::from(product.to_vec()).view(),
            3,
            Some(&cell),
            &[],
            &IdppConfig::default()
                .with_max_iterations(800)
                .with_grad_tol(1e-8)
                .with_max_move(0.2),
        )
        .unwrap();
        let (rc, out) = call_idpp(&reactant, &product, flat.as_ptr(), 800, 1e-8, 0.2);
        assert_eq!(rc, RGSADDLE_OK);
        assert_eq!(interior_bits(&out), bits(&rust));

        let seq_cfg = SidppAlternatingConfig::default()
            .with_short_iterations(40)
            .with_final_iterations(80)
            .with_force_tol(1e-6)
            .with_max_move(0.2)
            .with_spring(5.0);
        let (rc, seq) = call_sidpp(&reactant, &product, flat.as_ptr(), 40, 80, 1e-6, 0.2, false);
        assert_eq!(rc, RGSADDLE_OK);
        let rust_seq = sidpp_alternating_path_image(
            Array1::from(reactant.to_vec()).view(),
            Array1::from(product.to_vec()).view(),
            3,
            Some(&cell),
            &[],
            &seq_cfg,
        )
        .unwrap();
        assert_eq!(interior_bits(&seq), bits(&rust_seq));

        let (rc, geo) = call_sidpp(&reactant, &product, flat.as_ptr(), 40, 80, 1e-6, 0.2, true);
        assert_eq!(rc, RGSADDLE_OK);
        let rust_geo = sidpp_alternating_inverse_distance_path_image(
            Array1::from(reactant.to_vec()).view(),
            Array1::from(product.to_vec()).view(),
            3,
            Some(&cell),
            &[],
            &seq_cfg.with_pull(
                IdppConfig::default()
                    .with_max_iterations(80)
                    .with_grad_tol(1e-6)
                    .with_max_move(0.2),
            ),
        )
        .unwrap();
        assert_eq!(interior_bits(&geo), bits(&rust_geo));
    }

    #[test]
    fn c_recorded_bits_and_refusals() {
        let reactant = [0.2, -0.4, 0.1, 1.5, 0.3, -0.2];
        let product = [0.2, -0.4, 0.1, 8.7, -0.5, 0.6];
        let ortho = [10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0];
        let (rc, out) = call_idpp(&reactant, &product, ortho.as_ptr(), 25, 1e-6, 0.1);
        assert_eq!(rc, RGSADDLE_OK);
        assert_eq!(
            interior_bits(&out),
            [
                0x3fd882e4b23c0813,
                0xbfee5df0a4f3a5ac,
                0xbfb53ec5fc2353ef,
                0xbfb53ec5fc2353c2,
                0x3fdcbbe149e74b72,
                0x3fd882e4b23c0835,
            ]
        );
        let (rc, null_out) = call_idpp(&reactant, &product, std::ptr::null(), 25, 1e-6, 0.1);
        assert_eq!(rc, RGSADDLE_OK);
        assert_eq!(
            interior_bits(&null_out),
            [
                0x3fc32a2b2113191e,
                0xbfd9cc081573ebe6,
                0x3fb9565b9f212bde,
                0x401499e1da2a9a6a,
                0xbfb8cfdfaa305068,
                0x3fc9bb3896d5d078,
            ]
        );
        let (rc, seq) = call_sidpp(&reactant, &product, ortho.as_ptr(), 3, 3, 1e-3, 0.1, false);
        assert_eq!(rc, RGSADDLE_OK);
        assert_eq!(
            interior_bits(&seq),
            [
                0x3faed0a0184651a4,
                0xbfec11d9deedfb4a,
                0x3fa6fcaee2caf1e4,
                0x3f9035cb24abb58a,
                0x3fd40b33079c0e19,
                0x3fd46c1e0d19bd6d,
            ]
        );
        let (rc, geo) = call_sidpp(&reactant, &product, std::ptr::null(), 2, 2, 1e-3, 0.1, true);
        assert_eq!(rc, RGSADDLE_OK);
        assert_eq!(
            interior_bits(&geo),
            [
                0x3fc99a8951f4837e,
                0xbfd9998bbcf1fded,
                0x3fb99995a693271f,
                0x401466661e6b807a,
                0xbfb99a0451c5d943,
                0x3fc999b535e3bb52,
            ]
        );
        let (rc, sidpp_null) = call_sidpp(
            &reactant,
            &product,
            std::ptr::null(),
            3,
            3,
            1e-3,
            0.1,
            false,
        );
        assert_eq!(rc, RGSADDLE_OK);
        assert_eq!(
            interior_bits(&sidpp_null),
            [
                0x3fc9930cd71c41b1,
                0xbfd999f887201686,
                0x3fb999b0f271a4d2,
                0x40146668582e0c9d,
                0xbfb996b71a44db00,
                0x3fc998da88902e8a,
            ]
        );
        let (rc, inverse_ortho) =
            call_sidpp(&reactant, &product, ortho.as_ptr(), 2, 2, 1e-3, 0.1, true);
        assert_eq!(rc, RGSADDLE_OK);
        assert_eq!(
            interior_bits(&inverse_ortho),
            [
                0x3fbe36cb13fa3cf7,
                0xbfea4518705f4ea9,
                0x3fa2f2748a685db0,
                0x3fa6e9ecd00173c3,
                0x3fd207d4a41d5733,
                0x3fd35740de876d9e,
            ]
        );
        let (rc, collective) =
            call_sidpp(&reactant, &product, ortho.as_ptr(), 0, 3, 1e-3, 0.1, false);
        assert_eq!(rc, RGSADDLE_OK);
        assert_eq!(
            interior_bits(&collective),
            [
                0x3fd240d5edd09480,
                0xbfe58d08f61993e0,
                0x3f8659d4401d793e,
                0x3fa5e3f67477c96e,
                0x3fc739eddda43a13,
                0x3fd1fd7f8e93521e,
            ]
        );
        let (rc, collective_null) = call_sidpp(
            &reactant,
            &product,
            std::ptr::null(),
            0,
            3,
            1e-3,
            0.1,
            false,
        );
        assert_eq!(rc, RGSADDLE_OK);
        assert_eq!(
            interior_bits(&collective_null),
            [
                0x3fc999999999999a,
                0xbfd999999999999a,
                0x3fb999999999999a,
                0x4014666666666666,
                0xbfb999999999999a,
                0x3fc9999999999999,
            ]
        );

        let mut sink = vec![0.0; 18];
        let nan_cell = [10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, f64::NAN];
        let twin = [10.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let zero = [0.0; 9];
        for cell in [nan_cell.as_ptr(), twin.as_ptr(), zero.as_ptr()] {
            let rc = unsafe {
                rgsaddle_idpp_fixed_path(
                    3,
                    2,
                    reactant.as_ptr(),
                    product.as_ptr(),
                    cell,
                    std::ptr::null(),
                    5,
                    1e-3,
                    0.1,
                    sink.as_mut_ptr(),
                )
            };
            assert_eq!(rc, RGSADDLE_INVALID_PARAMETER);
            let rc = unsafe {
                rgsaddle_sidpp_alternating_path(
                    3,
                    2,
                    reactant.as_ptr(),
                    product.as_ptr(),
                    cell,
                    std::ptr::null(),
                    0.33,
                    1,
                    1,
                    1e-3,
                    0.1,
                    5.0,
                    sink.as_mut_ptr(),
                )
            };
            assert_eq!(rc, RGSADDLE_INVALID_PARAMETER);
            let rc = unsafe {
                rgsaddle_sidpp_alternating_inverse_distance_path(
                    3,
                    2,
                    reactant.as_ptr(),
                    product.as_ptr(),
                    cell,
                    std::ptr::null(),
                    0.33,
                    1,
                    1,
                    1e-3,
                    0.1,
                    5.0,
                    sink.as_mut_ptr(),
                )
            };
            assert_eq!(rc, RGSADDLE_INVALID_PARAMETER);
        }
        let slab_rows = [6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0];
        let rc = unsafe {
            rgsaddle_idpp_path(
                3,
                2,
                reactant.as_ptr(),
                product.as_ptr(),
                slab_rows.as_ptr(),
                5,
                1e-3,
                0.1,
                sink.as_mut_ptr(),
            )
        };
        assert_eq!(rc, RGSADDLE_INVALID_PARAMETER);
    }
}
