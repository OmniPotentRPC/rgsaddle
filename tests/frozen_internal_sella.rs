//! Frozen-atom and hybrid active-region internal coordinate tests for Sella.

use ndarray::{Array1, ArrayView1};
use rgsaddle::mic::Cell;
use rgsaddle::{
    CartAxis, Constraints, ForceGate, HessUpdate, InternalTopology, PointSurface, SaddleError,
    SellaMinConfig, SellaMinSession, SellaSaddleConfig, SellaSaddleSession, TopologyConfig,
    Translation,
};

struct SlabAdsorbateSurface {
    frozen: Vec<bool>,
    target: Array1<f64>,
    saddle_atom: usize,
    saddle_mode: bool,
}

impl PointSurface for SlabAdsorbateSurface {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let n_atoms = self.frozen.len();
        let mut e = 0.0;
        let mut g = Array1::zeros(3 * n_atoms);
        for atom in 0..n_atoms {
            let base = 3 * atom;
            if self.frozen[atom] {
                // Large nonzero constraint forces on frozen atoms must not block convergence
                // or cause frozen atoms to drift.
                g[base] = 25.0;
                g[base + 1] = -18.0;
                g[base + 2] = 42.0;
                continue;
            }
            if self.saddle_mode && atom == self.saddle_atom {
                let u = x[base] - self.target[base];
                let v = x[base + 1] - self.target[base + 1];
                let w = x[base + 2] - self.target[base + 2];
                // Double-well saddle at (u, v, w) = (0, 0, 0) with negative curvature -1 along x.
                e += 0.25 * (u * u * u * u - 2.0 * u * u) + 1.5 * v * v + 2.0 * w * w;
                g[base] = u * u * u - u;
                g[base + 1] = 3.0 * v;
                g[base + 2] = 4.0 * w;
            } else {
                for c in 0..3 {
                    let d = x[base + c] - self.target[base + c];
                    let k = 1.5 + 0.5 * (c as f64);
                    e += 0.5 * k * d * d;
                    g[base + c] = k * d;
                }
            }
        }
        Ok((e, g))
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let n_atoms = self.frozen.len();
        let mut hv = Array1::zeros(3 * n_atoms);
        for atom in 0..n_atoms {
            let base = 3 * atom;
            if self.frozen[atom] {
                // Arbitrary frozen entries; active projection must ignore them.
                hv[base] = 100.0 * v[base] + 7.0;
                hv[base + 1] = 100.0 * v[base + 1] - 3.0;
                hv[base + 2] = 100.0 * v[base + 2] + 5.0;
                continue;
            }
            if self.saddle_mode && atom == self.saddle_atom {
                let u = x[base] - self.target[base];
                hv[base] = (3.0 * u * u - 1.0) * v[base];
                hv[base + 1] = 3.0 * v[base + 1];
                hv[base + 2] = 4.0 * v[base + 2];
            } else {
                for c in 0..3 {
                    let k = 1.5 + 0.5 * (c as f64);
                    hv[base + c] = k * v[base + c];
                }
            }
        }
        Ok(Some(hv))
    }
}

fn pt_slab_fixture() -> (Cell, Vec<u8>, Vec<bool>, Array1<f64>, Array1<f64>) {
    let a = 2.77;
    let dz = 2.26;
    let cell = Cell::from_vectors(
        [2.0 * a, 0.0, 0.0],
        [a, a * (3.0_f64).sqrt(), 0.0],
        [0.0, 0.0, 15.0],
        [0.0, 0.0, 0.0],
    )
    .unwrap();
    let mut coords = Vec::new();
    let mut elements = Vec::new();
    let mut frozen = Vec::new();
    // 2 frozen bottom layers (8 atoms)
    for layer in 0..2 {
        let sx = if layer == 1 { 0.5 * a } else { 0.0 };
        let sy = if layer == 1 {
            a / (2.0 * (3.0_f64).sqrt())
        } else {
            0.0
        };
        for ix in 0..2 {
            for iy in 0..2 {
                coords.extend_from_slice(&[
                    (ix as f64) * a + 0.5 * (iy as f64) * a + sx,
                    (iy as f64) * 0.5 * a * (3.0_f64).sqrt() + sy,
                    (layer as f64) * dz,
                ]);
                elements.push(78u8);
                frozen.push(true);
            }
        }
    }
    // 1 mobile top layer (4 atoms) + 1 mobile Pt adatom (atom 12)
    for ix in 0..2 {
        for iy in 0..2 {
            coords.extend_from_slice(&[
                (ix as f64) * a + 0.5 * (iy as f64) * a,
                (iy as f64) * 0.5 * a * (3.0_f64).sqrt(),
                2.0 * dz,
            ]);
            elements.push(78u8);
            frozen.push(false);
        }
    }
    coords.extend_from_slice(&[0.5 * a, a / (2.0 * (3.0_f64).sqrt()), 3.0 * dz]);
    elements.push(78u8);
    frozen.push(false);

    let target = Array1::from(coords);
    let mut start = target.clone();
    // Displace only the mobile adatom (atom 12) and one top-layer atom (atom 8).
    start[3 * 8 + 2] += 0.08;
    start[3 * 12] += 0.18;
    start[3 * 12 + 1] -= 0.10;
    start[3 * 12 + 2] += 0.06;
    (cell, elements, frozen, start, target)
}

#[test]
fn periodic_frozen_slab_auto_internal_min_and_saddle_keep_substrate_fixed() {
    let (cell, elements, frozen, start, target) = pt_slab_fixture();
    let n_atoms = elements.len();
    let masses = Array1::from_elem(n_atoms, 195.084);
    let topo = TopologyConfig::default();

    // Active-region topology must stay compact on close-packed frozen slabs
    // without losing completeness over the 15 mobile degrees of freedom.
    let active_topo = InternalTopology::from_geometry_frozen(
        &elements,
        start.view(),
        Some(&cell),
        &frozen,
        &topo,
    )
    .unwrap();
    assert!(active_topo.check().complete);
    assert_eq!(active_topo.check().rank, 15);
    assert!(
        active_topo.n_int() < 400,
        "frozen periodic slab generated {} redundant internals",
        active_topo.n_int()
    );

    // 1. Minimization in automatic active-region internals.
    let min_surface = SlabAdsorbateSurface {
        frozen: frozen.clone(),
        target: target.clone(),
        saddle_atom: 12,
        saddle_mode: false,
    };
    let min_cfg = SellaMinConfig::default()
        .with_force_tol(1e-5)
        .with_force_gate(ForceGate::MaxForceOnAtom);
    let mut min_sess = SellaMinSession::on_auto_internal_frozen(
        min_cfg,
        start.clone(),
        masses.clone(),
        &elements,
        Some(&cell),
        &frozen,
        &topo,
    )
    .unwrap();
    let mut converged = false;
    for _ in 0..80 {
        let rep = min_sess.step(&min_surface).unwrap();
        let pos = min_sess.position();
        for atom in 0..n_atoms {
            if frozen[atom] {
                for c in 0..3 {
                    assert_eq!(pos[3 * atom + c], start[3 * atom + c]);
                }
            }
        }
        if rep.at_minimum {
            converged = true;
            break;
        }
    }
    assert!(converged, "frozen periodic slab SellaMin did not converge");
    for c in 0..3 {
        assert!((min_sess.position()[3 * 12 + c] - target[3 * 12 + c]).abs() < 1e-4);
    }

    // 2. Saddle search in automatic active-region internals with analytic HVP.
    let sad_surface = SlabAdsorbateSurface {
        frozen: frozen.clone(),
        target: target.clone(),
        saddle_atom: 12,
        saddle_mode: true,
    };
    let sad_cfg = SellaSaddleConfig::default()
        .with_force_tol(1e-5)
        .with_force_gate(ForceGate::MaxForceOnAtom);
    let mut sad_sess = SellaSaddleSession::on_auto_internal_frozen(
        sad_cfg,
        start.clone(),
        masses,
        &elements,
        Some(&cell),
        &frozen,
        &topo,
    )
    .unwrap();
    sad_sess.set_update(HessUpdate::TsBfgs);
    let mut sad_converged = false;
    for _ in 0..80 {
        let rep = sad_sess.step(&sad_surface).unwrap();
        let pos = sad_sess.position();
        for atom in 0..n_atoms {
            if frozen[atom] {
                for c in 0..3 {
                    assert_eq!(pos[3 * atom + c], start[3 * atom + c]);
                }
            }
        }
        if rep.at_saddle {
            sad_converged = true;
            break;
        }
    }
    assert!(
        sad_converged,
        "frozen periodic slab SellaSaddle did not converge"
    );
    for c in 0..3 {
        assert!((sad_sess.position()[3 * 12 + c] - target[3 * 12 + c]).abs() < 1e-4);
    }
}

#[test]
fn hand_specified_frozen_internal_sessions_keep_frozen_atoms_fixed() {
    let target = Array1::from(vec![0.0, 0.0, 0.0, 1.8, 0.0, 0.0]);
    let start = Array1::from(vec![0.0, 0.0, 0.0, 1.98, 0.12, -0.09]);
    let masses = Array1::from(vec![195.0, 12.0]);
    let frozen = vec![true, false];

    let mut chart = Constraints::new(2).unwrap();
    chart.fix_bond([0, 1], start.view(), None).unwrap();
    chart
        .fix_translation(
            Translation::new(vec![1], CartAxis::Y).unwrap(),
            start.view(),
            None,
        )
        .unwrap();
    chart
        .fix_translation(
            Translation::new(vec![1], CartAxis::Z).unwrap(),
            start.view(),
            None,
        )
        .unwrap();

    let min_surface = SlabAdsorbateSurface {
        frozen: frozen.clone(),
        target: target.clone(),
        saddle_atom: 1,
        saddle_mode: false,
    };
    let mut min_sess = SellaMinSession::on_internal_frozen(
        SellaMinConfig::default().with_force_tol(1e-5),
        start.clone(),
        masses.clone(),
        chart.clone(),
        &frozen,
    )
    .unwrap();
    let mut min_ok = false;
    for _ in 0..40 {
        let rep = min_sess.step(&min_surface).unwrap();
        for c in 0..3 {
            assert_eq!(min_sess.position()[c], start[c]);
        }
        if rep.at_minimum {
            min_ok = true;
            break;
        }
    }
    assert!(min_ok);

    let sad_surface = SlabAdsorbateSurface {
        frozen: frozen.clone(),
        target: target.clone(),
        saddle_atom: 1,
        saddle_mode: true,
    };
    let mut sad_sess = SellaSaddleSession::on_internal_frozen(
        SellaSaddleConfig::default().with_force_tol(1e-5),
        start.clone(),
        masses,
        chart,
        &frozen,
    )
    .unwrap();
    sad_sess.set_update(HessUpdate::TsBfgs);
    let mut sad_ok = false;
    for _ in 0..40 {
        let rep = sad_sess.step(&sad_surface).unwrap();
        for c in 0..3 {
            assert_eq!(sad_sess.position()[c], start[c]);
        }
        if rep.at_saddle {
            sad_ok = true;
            break;
        }
    }
    assert!(sad_ok);
}
