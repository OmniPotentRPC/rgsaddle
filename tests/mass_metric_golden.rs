//! Stored path values at atom masses 1.008 and 15.999.
//!
//! The figures were read from the metric maps before those maps required
//! equal lengths. A matched length uses the same arithmetic, and each
//! stored value is compared at a relative tolerance of 1e-9, or one ulp of
//! a unit coordinate when that residual is smaller. Compensated sums move a
//! null component of size ~1e-17 by far less than that ulp; a pure relative
//! gate on it would demand agreement near 1e-26.

#![cfg(feature = "ohtst")]

use std::collections::BTreeMap;

use ndarray::{Array1, ArrayView1, array};
use rgsaddle::{
    Hyperplane, IrcConfig, IrcDirection, IrcKind, IrcSession, MassMetric, MassWeighted,
    MetricCovector, MetricPoint, MetricTangent, PointSurface, SaddleError,
    mass_weighted_rigid_translations,
};

const LIGHT: f64 = 1.008;
const HEAVY: f64 = 15.999;

fn atom_masses() -> Array1<f64> {
    array![LIGHT, HEAVY]
}

fn energy_gradient(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let x0 = x[0];
    let well = 0.25 * (x0 * x0 - 1.0).powi(2);
    let mut transverse = 0.0;
    let mut gradient = Array1::zeros(x.len());
    gradient[0] = x0 * x0 * x0 - x0;
    for index in 1..x.len() {
        transverse += 0.5 * x[index] * x[index];
        gradient[index] = x[index];
    }
    (well + transverse, gradient)
}

struct SaddleWell;

impl PointSurface for SaddleWell {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok(energy_gradient(x))
    }
}

/// Coupled bowl so a shot along a mixed normal feels both masses.
fn stored() -> BTreeMap<&'static str, Vec<f64>> {
    let mut map: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    let mut name: Option<&'static str> = None;
    let text = include_str!("data/mass_metric_golden.txt");
    let names = [
        "irc_gs2",
        "irc_morokuma",
        "irc_sella",
        "irc_launch",
        "line_action",
        "line_force",
        "line_session",
        "line_seed",
        "tunnel",
        "ohtst_surface",
        "plane_maps",
    ];
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("ITEM ") {
            let key = rest.split_whitespace().next().expect("item name");
            let key = names
                .into_iter()
                .find(|candidate| *candidate == key)
                .unwrap_or_else(|| panic!("unknown item {key}"));
            name = Some(key);
            map.insert(key, Vec::new());
        } else if let Some(key) = name {
            map.get_mut(key)
                .expect("item")
                .push(line.parse().unwrap_or_else(|_| panic!("float {line}")));
        }
    }
    map
}

fn expect_close(stored: &BTreeMap<&'static str, Vec<f64>>, name: &str, got: &[f64]) {
    let expected = stored
        .get(name)
        .unwrap_or_else(|| panic!("missing stored {name}"));
    assert_eq!(got.len(), expected.len(), "{name}");
    // One ulp of a unit coordinate. The launch stores null components near
    // 5e-17; their absolute gap under compensated reduction is ~1e-21, while
    // 1e-9 times that residual is ~1e-26. Components of size 1e-2 and larger
    // stay on the relative gate, which is wider than this floor.
    let floor = f64::EPSILON;
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        let gap = (got - expected).abs();
        let tolerance = (1.0e-9 * expected.abs()).max(floor);
        assert!(
            gap <= tolerance,
            "{name}[{index}] got {got:.17e} stored {expected:.17e} gap {gap:.3e}"
        );
    }
}

fn irc_config(kind: IrcKind) -> IrcConfig {
    IrcConfig::default()
        .with_dx(0.07)
        .with_force_tol(1.0e-12)
        .with_max_inner(8)
        .with_kind(kind)
}

fn launch_mode() -> Array1<f64> {
    let mut mode = Array1::zeros(6);
    mode[0] = 1.0;
    mode
}

fn irc_kind(kind: IrcKind, steps: usize) -> Result<Vec<f64>, SaddleError> {
    let mut session = IrcSession::new(
        irc_config(kind),
        Array1::zeros(6),
        atom_masses(),
        launch_mode(),
        IrcDirection::Forward,
    )?;
    let mut out = Vec::new();
    for _ in 0..steps {
        let report = session.step(&SaddleWell)?;
        out.extend(session.position().iter().copied());
        out.push(report.energy);
        out.push(report.max_force);
        out.push(report.arc);
        out.push(report.inner_steps as f64);
        out.push(if report.at_minimum { 1.0 } else { 0.0 });
    }
    Ok(out)
}

fn irc_launch() -> Result<Vec<f64>, SaddleError> {
    let seed = array![0.4, 0.2, -0.1, 0.05, 0.0, 0.3];
    let mut session = IrcSession::from_surface(
        irc_config(IrcKind::SellaSphere)
            .with_dr(1.0e-4)
            .with_krylov_dim(8),
        Array1::zeros(6),
        atom_masses(),
        seed,
        IrcDirection::Forward,
        &SaddleWell,
    )?;
    let report = session.step(&SaddleWell)?;
    let mut out: Vec<f64> = session.position().to_vec();
    out.push(report.energy);
    out.push(report.max_force);
    out.push(report.arc);
    out.push(report.inner_steps as f64);
    Ok(out)
}

fn ohtst_surface() -> Result<Vec<f64>, SaddleError> {
    let surface = MassWeighted::per_atom(&SaddleWell, &[LIGHT, HEAVY])?;
    let cartesian = array![0.2, -0.1, 0.05, 0.15, 0.0, -0.08];
    let weighted = surface.to_mass_weighted(cartesian.view())?;
    let back = surface.to_cartesian(weighted.view())?;
    let (energy, gradient) = surface.eval(weighted.view())?;
    let mut out = weighted.to_vec();
    out.extend(back.iter().copied());
    out.push(energy);
    out.extend(gradient.iter().copied());
    Ok(out)
}

fn plane_maps() -> Result<Vec<f64>, SaddleError> {
    let masses = [LIGHT, HEAVY];
    let rows = mass_weighted_rigid_translations(&masses, 2)?;
    let mut out = Vec::new();
    out.extend(rows.iter().copied());
    let plane = Hyperplane::new(
        array![0.1, 0.0, 0.0, -0.2, 0.0, 0.0],
        array![1.0, 0.2, -0.1, 0.5, 0.0, 0.3],
    )?;
    let orthogonal = plane.orthogonal_to_mass_weighted_translations(&masses, 2)?;
    out.extend(orthogonal.normal().iter().copied());
    out.extend(orthogonal.point().iter().copied());
    Ok(out)
}

#[test]
fn irc_kinds_match_stored_values() {
    let stored = stored();
    for (name, kind) in [
        ("irc_gs2", IrcKind::Gs2),
        ("irc_morokuma", IrcKind::Morokuma),
        ("irc_sella", IrcKind::SellaSphere),
    ] {
        expect_close(&stored, name, &irc_kind(kind, 4).expect(name));
    }
}

#[test]
fn irc_minimum_mode_launch_matches_stored_values() {
    let stored = stored();
    expect_close(
        &stored,
        "irc_launch",
        &irc_launch().expect("minimum-mode launch"),
    );
}

#[test]
fn ohtst_surface_and_plane_maps_match_stored_values() {
    let stored = stored();
    expect_close(
        &stored,
        "ohtst_surface",
        &ohtst_surface().expect("mass-weighted surface"),
    );
    expect_close(&stored, "plane_maps", &plane_maps().expect("plane maps"));
}

/// Cartesian Hessian of two atoms. Only the x coordinates couple:
/// `H_00 = 4`, `H_03 = H_30 = 2`, `H_33 = 8`.
fn two_atom_hessian(v: ArrayView1<f64>) -> Array1<f64> {
    let mut out = Array1::zeros(v.len());
    out[0] = 4.0 * v[0] + 2.0 * v[3];
    out[3] = 2.0 * v[0] + 8.0 * v[3];
    out
}

struct TwoAtomXCoupling;

impl PointSurface for TwoAtomXCoupling {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok((0.0, two_atom_hessian(x)))
    }

    fn hessian_vector(
        &self,
        _x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        Ok(Some(two_atom_hessian(v)))
    }
}

/// One diagonal entry, `H_33 = 4`, on the middle atom of three.
fn three_atom_hessian(v: ArrayView1<f64>) -> Array1<f64> {
    let mut out = Array1::zeros(v.len());
    out[3] = 4.0 * v[3];
    out
}

struct ThreeAtomDiagonal;

impl PointSurface for ThreeAtomDiagonal {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok((0.0, three_atom_hessian(x)))
    }

    fn hessian_vector(
        &self,
        _x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        Ok(Some(three_atom_hessian(v)))
    }
}

fn weighted_column(
    surface: &MassWeighted<'_, impl PointSurface>,
    index: usize,
    n: usize,
) -> Array1<f64> {
    let mut basis = Array1::zeros(n);
    basis[index] = 1.0;
    surface
        .hessian_vector(Array1::zeros(n).view(), basis.view())
        .expect("hessian")
        .expect("action")
}

#[test]
fn hand_derived_mass_weighted_hessian_matches_the_explicit_product() {
    // Atom masses 4 and 1. Square roots are 2 and 1.
    // `W_ij = H_ij / (sqrt(m_i) sqrt(m_j))`, so
    // `W_00 = 4 / 4 = 1`, `W_03 = 2 / 2 = 1`, `W_33 = 8`.
    let two_atom = TwoAtomXCoupling;
    let two = MassWeighted::per_atom(&two_atom, &[4.0, 1.0]).unwrap();
    let column0 = weighted_column(&two, 0, 6);
    let column3 = weighted_column(&two, 3, 6);
    assert_eq!(
        column0.as_slice(),
        Some(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0][..])
    );
    assert_eq!(
        column3.as_slice(),
        Some(&[1.0, 0.0, 0.0, 8.0, 0.0, 0.0][..])
    );
    for index in [1, 2, 4, 5] {
        assert_eq!(
            weighted_column(&two, index, 6).as_slice(),
            Some(&[0.0; 6][..])
        );
    }

    // Atom masses 1, 4, and 1. The middle x coordinate has square root 2,
    // so `W_33 = 4 / 4 = 1` and every other entry is zero.
    let three_atom = ThreeAtomDiagonal;
    let three = MassWeighted::per_atom(&three_atom, &[1.0, 4.0, 1.0]).unwrap();
    let mut expected = [0.0; 9];
    expected[3] = 1.0;
    assert_eq!(
        weighted_column(&three, 3, 9).as_slice(),
        Some(&expected[..])
    );
    for index in [0, 1, 2, 4, 5, 6, 7, 8] {
        assert_eq!(
            weighted_column(&three, index, 9).as_slice(),
            Some(&[0.0; 9][..])
        );
    }
}

#[test]
fn mass_maps_round_trip_and_the_weighted_hessian_is_symmetric() {
    let metric = MassMetric::atoms(array![4.0, 1.0].view(), 6).unwrap();
    let point = array![0.5, -1.25, 0.125, 3.0, -0.5, 2.0];
    let weighted = metric.weight_point(MetricPoint::new(point.view())).unwrap();
    assert_eq!(
        weighted.as_slice(),
        Some(&[1.0, -2.5, 0.25, 3.0, -0.5, 2.0][..])
    );
    let back = metric
        .unweight_point(MetricPoint::new(weighted.view()))
        .unwrap();
    assert_eq!(back.as_slice(), point.as_slice());

    let tangent = metric
        .weight_tangent(MetricTangent::new(point.view()))
        .unwrap();
    assert_eq!(tangent.as_slice(), weighted.as_slice());
    let tangent_back = metric
        .unweight_tangent(MetricTangent::new(tangent.view()))
        .unwrap();
    assert_eq!(tangent_back.as_slice(), point.as_slice());

    let covector = array![2.0, -2.5, 0.25, 3.0, -0.5, 2.0];
    let weighted_covector = metric
        .weight_covector(MetricCovector::new(covector.view()))
        .unwrap();
    assert_eq!(
        weighted_covector.as_slice(),
        Some(&[1.0, -1.25, 0.125, 3.0, -0.5, 2.0][..])
    );
    let covector_back = metric
        .unweight_covector(MetricCovector::new(weighted_covector.view()))
        .unwrap();
    assert_eq!(covector_back.as_slice(), covector.as_slice());

    let two_atom = TwoAtomXCoupling;
    let surface = MassWeighted::per_atom(&two_atom, &[4.0, 1.0]).unwrap();
    let mut columns = Vec::new();
    for index in 0..6 {
        columns.push(weighted_column(&surface, index, 6));
    }
    for (row, of_row) in columns.iter().enumerate() {
        for (column, of_column) in columns.iter().enumerate() {
            assert_eq!(of_column[row], of_row[column]);
        }
    }
    assert_eq!(columns[0][3], columns[3][0]);
    assert_eq!(columns[0][3], 1.0);
    assert_eq!(columns[3][3], 8.0);
}
