//! AutoNEB insertion with the opt-in IDPP interpolant.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rgsaddle::band::Cell;
use rgsaddle::mic::ImageCell;
use rgsaddle::{
    AutoNeb, AutoNebInterpolant, AutoNebTuning, BandConfig, BandSurface, IdppConfig, SaddleError,
    idpp_path, idpp_path_fixed_image,
};

/// Default-path digest of [`crossing`] on one and two image-evaluation
/// threads: the path the band took before the interpolant existed, on
/// rgmin 0.6.0's FIRE 2.0 (Guénolé 2020 integration order).
const BASE_DIGEST: u64 = 0xf225_bed2_2612_2a93;

/// Harmonic pair term on squared distances plus a flat-plane term on z.
struct Pairs;

impl BandSurface for Pairs {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (i, row) in positions.outer_iter().enumerate() {
            let atoms = row.len() / 3;
            let mut energy = 0.0;
            gradients.row_mut(i).fill(0.0);
            for a in 0..atoms {
                let z = row[3 * a + 2];
                energy += z * z;
                gradients[(i, 3 * a + 2)] += 2.0 * z;
                for b in (a + 1)..atoms {
                    let d = [
                        row[3 * a] - row[3 * b],
                        row[3 * a + 1] - row[3 * b + 1],
                        row[3 * a + 2] - row[3 * b + 2],
                    ];
                    let excess = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - 1.0;
                    energy += 0.25 * excess * excess;
                    for c in 0..3 {
                        gradients[(i, 3 * a + c)] += excess * d[c];
                        gradients[(i, 3 * b + c)] -= excess * d[c];
                    }
                }
            }
            energies[i] = energy;
        }
        Ok(())
    }
}

/// Two atoms cross with a 0.02 impact parameter; a third stays put.
fn crossing() -> Array2<f64> {
    array![
        [0.0, 0.0, 0.0, 2.0, 0.02, 0.0, 1.0, 3.0, 0.0],
        [2.0, 1.0, 0.0, 0.0, 1.02, 0.0, 1.0, 3.0, 0.0],
    ]
}

fn tuning(threads: usize) -> AutoNebTuning {
    AutoNebTuning::default()
        .with_n_simul(1)
        .with_n_max(4)
        .with_local_max_steps(3)
        .with_climb_max_steps(3)
        .with_threads(threads)
}

fn digest(search: &AutoNeb) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    let mut feed = |word: u64| {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
    };
    for value in search.positions() {
        feed(value.to_bits());
    }
    for energy in search.energies() {
        feed(energy.unwrap_or(f64::NAN).to_bits());
    }
    feed(search.surface_rows() as u64);
    hash
}

fn run(tuning: AutoNebTuning, initial: Array2<f64>) -> AutoNeb {
    let config = BandConfig::default().with_autoneb(tuning);
    let mut search = AutoNeb::new(config, initial).unwrap();
    search.run(&Pairs).unwrap();
    search
}

fn idpp(threads: usize) -> AutoNebTuning {
    tuning(threads).with_interpolant(AutoNebInterpolant::Idpp(IdppConfig::default()))
}

fn pair(row: ArrayView1<f64>, a: usize, b: usize) -> f64 {
    (0..3)
        .map(|c| (row[3 * a + c] - row[3 * b + c]).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn same_bits(left: ArrayView1<f64>, right: ArrayView1<f64>) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

#[test]
fn the_default_path_keeps_the_base_digest_on_one_and_two_threads() {
    for threads in [1, 2] {
        let default = digest(&run(tuning(threads), crossing()));
        assert_eq!(default, BASE_DIGEST, "threads={threads} {default:#018x}");
        let explicit = tuning(threads).with_interpolant(AutoNebInterpolant::Linear);
        assert_eq!(digest(&run(explicit, crossing())), BASE_DIGEST);
    }
}

#[test]
fn an_idpp_fill_is_the_three_image_idpp_path_and_keeps_the_atoms_apart() {
    let ends = crossing();
    let config = BandConfig::default().with_autoneb(idpp(1));
    let search = AutoNeb::new(config, ends.clone()).unwrap();
    let path = idpp_path(ends.row(0), ends.row(1), 3, None, &IdppConfig::default()).unwrap();
    assert_eq!(search.positions().nrows(), 3);
    assert!(same_bits(search.positions().row(1), path.row(1)));

    let config = BandConfig::default().with_autoneb(tuning(1));
    let linear = AutoNeb::new(config, ends.clone()).unwrap();
    let target = 0.5 * (pair(ends.row(0), 0, 1) + pair(ends.row(1), 0, 1));
    assert!(pair(linear.positions().row(1), 0, 1) < 0.05 * target);
    let kept = pair(search.positions().row(1), 0, 1);
    assert!(kept > 0.5 * target, "{kept} against target {target}");
}

#[test]
fn an_idpp_run_differs_from_linear_and_two_threads_match_one() {
    let serial = run(idpp(1), crossing());
    let parallel = run(idpp(2), crossing());
    assert_eq!(digest(&serial), digest(&parallel));
    assert_ne!(digest(&serial), BASE_DIGEST);
    let linear = run(tuning(1), crossing());
    assert_eq!(serial.insertions().len(), linear.insertions().len());
    assert!(!same_bits(
        serial.positions().row(1),
        linear.positions().row(1)
    ));
}

#[test]
fn one_atom_has_no_pairs_so_idpp_places_the_linear_midpoint() {
    let ends = array![[0.0, 0.0, 0.0], [1.5, 0.5, 0.25]];
    for threads in [1, 2] {
        assert_eq!(
            digest(&run(idpp(threads), ends.clone())),
            digest(&run(tuning(threads), ends.clone())),
            "threads={threads}"
        );
    }
}

#[test]
fn a_bad_idpp_stop_is_refused_and_a_slab_cell_is_accepted() {
    let stop = tuning(1).with_interpolant(AutoNebInterpolant::Idpp(
        IdppConfig::default().with_max_iterations(0),
    ));
    let config = BandConfig::default().with_autoneb(stop);
    assert!(matches!(
        AutoNeb::new(config, crossing()),
        Err(SaddleError::Invalid(_))
    ));
    let slab = Cell([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 0.0]]);
    let config = BandConfig::default().with_autoneb(idpp(1)).with_cell(slab);
    assert!(AutoNeb::new(config, crossing()).is_ok());
    let zero = Cell([[0.0; 3]; 3]);
    let config = BandConfig::default().with_autoneb(idpp(1)).with_cell(zero);
    assert!(matches!(
        AutoNeb::new(config, crossing()),
        Err(SaddleError::Invalid(_))
    ));
    let config = BandConfig::default()
        .with_autoneb(tuning(1))
        .with_cell(slab);
    assert!(AutoNeb::new(config, crossing()).is_ok());
}

#[test]
fn idpp_insertion_wraps_tilted_and_hexagonal_slabs_like_idpp_path_fixed_image() {
    let stop = IdppConfig::default()
        .with_max_iterations(800)
        .with_grad_tol(1e-8)
        .with_max_move(0.2);

    // Tilted slab: non-axis-aligned periodic row 0.
    let tilted_rows = [[10.0, 0.0, 20.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]];
    let tilted_ends = array![
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 80.0, 0.0, 0.0]
    ];
    let tilted_image = ImageCell::from_rows(tilted_rows).unwrap();
    let expected_tilted = idpp_path_fixed_image(
        tilted_ends.row(0),
        tilted_ends.row(1),
        3,
        Some(&tilted_image),
        &[],
        &stop,
    )
    .unwrap();
    let config = BandConfig::default()
        .with_cell(Cell(tilted_rows))
        .with_autoneb(tuning(1).with_interpolant(AutoNebInterpolant::Idpp(stop.clone())));
    let search = AutoNeb::new(config, tilted_ends).unwrap();
    assert!(same_bits(search.positions().row(1), expected_tilted.row(1)));
    assert!((search.positions()[(1, 3)] - 40.5).abs() > 5.0);

    // Hexagonal (111) slab: atom 1 crosses the periodic b boundary.
    let hex_rows = [
        [10.0, 0.0, 0.0],
        [5.0, 8.660_254_037_844_386, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let hex_ends = array![
        [0.0, 0.0, 0.0, 0.5, 0.866_025_403_784_439, 0.0],
        [0.0, 0.0, 0.0, 4.7, 7.794_228_634_059_947, 0.0],
    ];
    let hex_image = ImageCell::from_rows(hex_rows).unwrap();
    let expected_hex = idpp_path_fixed_image(
        hex_ends.row(0),
        hex_ends.row(1),
        3,
        Some(&hex_image),
        &[],
        &stop,
    )
    .unwrap();
    let config = BandConfig::default()
        .with_cell(Cell(hex_rows))
        .with_autoneb(tuning(1).with_interpolant(AutoNebInterpolant::Idpp(stop)));
    let search = AutoNeb::new(config, hex_ends).unwrap();
    assert!(same_bits(search.positions().row(1), expected_hex.row(1)));
    assert!(
        search.positions()[(1, 4)].abs() < 1.5,
        "hexagonal b boundary left unwrapped: y = {}",
        search.positions()[(1, 4)]
    );
}
