// Copyright (c) rgsaddle developers
//! Host proposals for inner IRC trials.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1, array};
use rgsaddle::SaddleError;
use rgsaddle::irc::{IrcConfig, IrcDirection, IrcKind, IrcProposal, IrcSession, IrcTrial};
use rgsaddle::minmode::PointSurface;

/// Double well along x in a bent valley.
struct Valley {
    calls: AtomicUsize,
}

impl PointSurface for Valley {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let bend = x[1] - 0.8 * x[0] * x[0];
        let energy = (x[0] * x[0] - 1.0).powi(2) + 10.0 * bend * bend + 5.0 * x[2] * x[2];
        Ok((
            energy,
            array![
                4.0 * x[0] * (x[0] * x[0] - 1.0) - 32.0 * x[0] * bend,
                20.0 * bend,
                10.0 * x[2]
            ],
        ))
    }
}

fn valley() -> Valley {
    Valley {
        calls: AtomicUsize::new(0),
    }
}

fn session(kind: IrcKind) -> IrcSession {
    IrcSession::new(
        IrcConfig::default()
            .with_kind(kind)
            .with_dx(0.15)
            .with_force_tol(1e-2),
        Array1::zeros(3),
        array![2.0],
        array![1.0, 0.0, 0.0],
        IrcDirection::Forward,
    )
    .unwrap()
}

fn exact_hessian(x: ArrayView1<f64>) -> Array2<f64> {
    let bend = x[1] - 0.8 * x[0] * x[0];
    let cross = -32.0 * x[0];
    array![
        [
            12.0 * x[0] * x[0] - 4.0 - 32.0 * bend + 51.2 * x[0] * x[0],
            cross,
            0.0
        ],
        [cross, 20.0, 0.0],
        [0.0, 0.0, 10.0]
    ]
}

fn path(s: &mut IrcSession, surface: &Valley) -> Vec<Array1<f64>> {
    let mut out = Vec::new();
    let report = s
        .trace(surface, 400, |x, _| {
            out.push(x.to_owned());
            Ok(())
        })
        .unwrap();
    assert!(report.at_minimum);
    out
}

#[test]
fn keeping_every_step_repeats_the_plain_path() {
    for kind in [IrcKind::SellaSphere, IrcKind::Gs2] {
        let (a, b) = (valley(), valley());
        let plain = path(&mut session(kind), &a);
        let mut kept = Vec::new();
        let mut keep = |_: &IrcTrial<'_>| Ok(IrcProposal::Keep);
        session(kind)
            .trace_with(&b, 400, &mut keep, |x, _| {
                kept.push(x.to_owned());
                Ok(())
            })
            .unwrap();
        assert_eq!(plain, kept);
        assert_eq!(
            a.calls.load(Ordering::Relaxed),
            b.calls.load(Ordering::Relaxed)
        );
    }
}

#[test]
fn an_exact_model_reaches_the_minimum_in_fewer_calls() {
    let (a, b) = (valley(), valley());
    path(&mut session(IrcKind::SellaSphere), &a);
    let mut exact = |t: &IrcTrial<'_>| {
        Ok(IrcProposal::Model {
            gradient: &t.gradient / &t.sqrt_masses,
            hessian: exact_hessian(t.position) / 2.0,
        })
    };
    let mut s = session(IrcKind::SellaSphere);
    let report = s.trace_with(&b, 400, &mut exact, |_, _| Ok(())).unwrap();
    assert!(report.at_minimum);
    assert!((s.position()[0] - 1.0).abs() < 0.05);
    assert!(b.calls.load(Ordering::Relaxed) < a.calls.load(Ordering::Relaxed));
}

#[test]
fn uphill_and_invalid_proposals_give_way_to_the_plain_step() {
    let plain = path(&mut session(IrcKind::SellaSphere), &valley());
    let mut bad = |t: &IrcTrial<'_>| {
        Ok(if t.inner.is_multiple_of(2) {
            IrcProposal::Step(Array1::from_elem(3, f64::NAN))
        } else {
            IrcProposal::Step(Array1::zeros(2))
        })
    };
    let mut seen = Vec::new();
    session(IrcKind::SellaSphere)
        .trace_with(&valley(), 400, &mut bad, |x, _| {
            seen.push(x.to_owned());
            Ok(())
        })
        .unwrap();
    assert_eq!(plain, seen);

    let mut uphill = |t: &IrcTrial<'_>| Ok(IrcProposal::Step(t.gradient.mapv(|g| 10.0 * g)));
    let mut last = f64::INFINITY;
    let mut s = session(IrcKind::SellaSphere);
    let report = s
        .trace_with(&valley(), 400, &mut uphill, |_, r| {
            assert!(r.energy <= last + 1e-6);
            last = r.energy;
            Ok(())
        })
        .unwrap();
    assert!(report.at_minimum);
    assert!((s.position()[0] - 1.0).abs() < 0.05);
}

#[test]
fn a_long_proposal_stays_inside_the_sphere() {
    let mut long = |t: &IrcTrial<'_>| {
        let mut step = t.step.mapv(|v| 5.0 * v);
        step[2] += 0.01;
        Ok(IrcProposal::Step(step))
    };
    let mut previous = Array1::<f64>::zeros(3);
    session(IrcKind::SellaSphere)
        .trace_with(&valley(), 20, &mut long, |x, _| {
            let d = (&x - &previous) * 2.0_f64.sqrt();
            assert!(d.dot(&d).sqrt() <= 0.15 + 1e-8);
            previous = x.to_owned();
            Ok(())
        })
        .unwrap();
}

#[test]
fn a_supplied_hessian_seeds_every_branch() {
    let mut s = session(IrcKind::SellaSphere);
    assert!(s.set_hessian(Array2::eye(2).view()).is_err());
    assert!(
        s.set_hessian(Array2::from_elem((3, 3), f64::NAN).view())
            .is_err()
    );
    s.set_hessian(exact_hessian(array![0.0, 0.0, 0.0].view()).view())
        .unwrap();
    for direction in [IrcDirection::Forward, IrcDirection::Reverse] {
        s.set_direction(direction);
        let mut first = true;
        let mut check = |t: &IrcTrial<'_>| {
            if first {
                assert!((t.model[(0, 0)] + 2.0).abs() < 1e-12);
                first = false;
            }
            Ok(IrcProposal::Keep)
        };
        let report = s
            .trace_with(&valley(), 400, &mut check, |_, _| Ok(()))
            .unwrap();
        assert!(report.at_minimum && !first);
    }
}

#[test]
fn a_proposer_error_keeps_the_last_point() {
    let mut s = session(IrcKind::SellaSphere);
    let mut fail = |_: &IrcTrial<'_>| Err(SaddleError::Invalid("no".into()));
    assert!(
        s.trace_with(&valley(), 5, &mut fail, |_, _| Ok(()))
            .is_err()
    );
    assert_eq!(s.position(), array![0.0, 0.0, 0.0]);
}
