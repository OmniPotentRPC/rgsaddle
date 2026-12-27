// Copyright (c) rgsaddle developers
use rgsaddle::irc::endpoints::{IrcAssignment, match_irc_endpoints};

const R: [f64; 9] = [0., 0., 0., 1., 0., 0., 4., 0., 0.];
const P: [f64; 9] = [0., 0., 0., 3., 0., 0., 4., 0., 0.];
const R_TURNED: [f64; 9] = [3., 4., 5., 3., 5., 5., 3., 8., 5.];

#[test]
fn keep_labels_and_accept_either_direction() {
    use IrcAssignment::{ForwardProduct, ForwardReactant, Unassigned};
    for (a, b, expected) in [
        (&R_TURNED, &P, ForwardReactant),
        (&P, &R_TURNED, ForwardProduct),
        (&R, &R_TURNED, Unassigned),
        (&P, &P, Unassigned),
        (&R, &[0., 0., 0., 2., 0., 0., 4., 0., 0.], Unassigned),
    ] {
        let result = match_irc_endpoints([&R, &P, a, b], &[0.5; 3], 1., 0.01, [0.; 2]).unwrap();
        assert_eq!(result.bonds[0], [[0, 1]]);
        assert_eq!(result.bonds[1], [[1, 2]]);
        assert!(result.graph_applicable);
        assert!(!result.balls_applicable);
        assert_eq!(result.assignment(), expected);
    }
}

#[test]
fn identical_graphs_require_resolved_disjoint_balls() {
    let compare = |a: &[f64], curvature| {
        match_irc_endpoints([&R, &P, a, &P], &[0.1; 3], 1., 0.01, curvature).unwrap()
    };
    let matched = compare(&R_TURNED, [1., 0.5]);
    assert!(!matched.graph_applicable);
    assert!(matched.balls_applicable);
    assert_eq!(matched.radii, [0.02, 0.04]);
    assert!(matched.rmsd[0][0] < 1e-14);
    assert_eq!(matched.assignment(), IrcAssignment::ForwardReactant);
    for k in [[0., 1.], [1., 0.001]] {
        let unresolved = compare(&R, k);
        assert!(!unresolved.balls_applicable);
        assert_eq!(unresolved.assignment(), IrcAssignment::Unassigned);
    }
    let far = [0., 0., 0., 1.5, 0., 0., 4., 0., 0.];
    assert_eq!(
        compare(&far, [1.; 2]).assignment(),
        IrcAssignment::Unassigned
    );
    let duplicate = match_irc_endpoints([&R; 4], &[0.1; 3], 1., 0.01, [1.; 2]).unwrap();
    assert_eq!(duplicate.assignment(), IrcAssignment::Unassigned);
}

#[test]
fn refuse_invalid_coordinates_and_scales() {
    let compare = |x: &[f64], radii: &[f64], scale, tol, k| {
        match_irc_endpoints([&R, &P, x, &P], radii, scale, tol, [k, 1.])
    };
    let z = [0.5; 3];
    assert!(compare(&R[..8], &z, 1., 1., 1.).is_err());
    assert!(compare(&[f64::NAN; 9], &z, 1., 1., 1.).is_err());
    assert!(compare(&R, &[], 1., 1., 1.).is_err());
    for v in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(compare(&R, &[v; 3], 1., 1., 1.).is_err());
        assert!(compare(&R, &z, v, 1., 1.).is_err());
        assert!(compare(&R, &z, 1., v, 1.).is_err());
        if v != 0. {
            assert!(compare(&R, &z, 1., 1., v).is_err());
        }
    }
}

#[test]
fn zero_distance_is_a_contact_but_has_no_spring_direction() {
    use ndarray::ArrayView1;
    use rgsaddle::force_match::covalent_pairs;

    let mut coincident = R;
    coincident[3] = 0.0;
    let springs = covalent_pairs(ArrayView1::from(&coincident[..]), &[1; 3], 1.2).unwrap();
    assert!(springs.is_empty());
    let endpoints =
        match_irc_endpoints([&coincident, &P, &R, &P], &[0.5; 3], 1., 0.01, [0.; 2]).unwrap();
    assert_eq!(endpoints.bonds[0], vec![[0, 1]]);
    assert_eq!(endpoints.bonds[0], endpoints.bonds[2]);
    assert_eq!(endpoints.assignment(), IrcAssignment::ForwardReactant);
    let rotamer =
        match_irc_endpoints([&coincident, &R, &P, &R], &[0.5; 3], 1., 0.01, [1.; 2]).unwrap();
    assert!(!rotamer.graph_applicable);
    assert_eq!(rotamer.assignment(), IrcAssignment::Unassigned);
}
