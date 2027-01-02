# Drive an IRC session

`IrcSession` traces the intrinsic reaction coordinate (IRC) on either side of a supplied saddle. The saddle and the mode it leaves along can come from the climbing image aligned with the Hessian eigenmode (Goswami, Gunde, and Jonsson, Front. Chem. 14 (2026), <doi:10.3389/fchem.2026.1807063>), and two-dimensional root-mean-square deviation (RMSD) projections compare a branch with a band (Goswami, MethodsX 16, 103851 (2026), <doi:10.1016/j.mex.2026.103851>). Each call to `step` performs one outer IRC move, of one of three kinds.

- `IrcKind::SellaSphere`, the default, takes the energy minimum on the mass-weighted sphere of radius `dx` about the last point, the first about the saddle. Mueller and Brown constrain the step to that sphere (Theor. Chim. Acta 53, 75 (1979), <doi:10.1007/BF00547608>). Sella's `IRCTrustRegion` takes the same step (Hermes, Sargsyan, Najm, and Zador, J. Chem. Theory Comput. 18, 6974 (2022), <doi:10.1021/acs.jctc.2c00395>). Its path error is first order in `dx`.
- `IrcKind::Gs2` is the step of Gonzalez and Schlegel, J. Chem. Phys. 90, 2154 (1989), <doi:10.1063/1.456010>. Its pivot sits `dx/2` down the mass-weighted gradient from the last point, or `dx/2` along the launch mode from the saddle for the first step. The next point is the energy minimum on the sphere of radius `dx/2` about that pivot. Both points lie on one circular arc tangent to the gradient at each of them. The path error is therefore second order in `dx`. Radial projection maps a model minimum between the last point and the pivot back onto the last point. Until the model is positive definite and the arc exceeds eight radii, a model minimum inside the sphere therefore carries the step on along its line to the far side. The report's `arc` adds the mass-weighted chord of each step.
- `IrcKind::Morokuma` selects the predictor-corrector path.

`tests/irc_mueller_brown.rs` fits both orders on the Mueller-Brown surface.

`new` accepts a molecular Cartesian packing and atom masses. `new_euclidean` accepts an arbitrary nonzero dimension with unit coordinate weights. Those weights are a `MassMetric`. A `MetricPoint` and a `MetricTangent` are multiplied by the square root of the mass, and a `MetricCovector` (a force or a gradient) is divided by it. `from_surface` estimates the launch mode through Hessian actions as the lowest eigenvector of the mass-weighted Hessian. A host can instead pass a measured mode to `new`.

## Choose one origin for both branches

The gradient at a converged saddle can still tilt the first step of a path. Let `f` be the projection of the force divided by the square root of the mass onto the negative mode, and let `k` be its negative curvature. For kicks of opposite sign the larger predicted energy change is `abs(f) dx + k dx^2 / 2`. A positive value puts one kick above the saddle.

Pass the measured spectrum to `irc::launch_shift`. For a nonlinear three-atom molecule, the three masses correspond to the three triples `(Fx, Fy, Fz)` of Cartesian forces. Each of the three vibrational modes has nine mass-weighted components in that same order. Use one mode per row and put the negative curvature and its mode first. Exclude the three translations and three rotations.

The function returns a Cartesian correction when a kick would rise and the full vibrational Newton step fits within one kick. With `dx = 0.1`, `k = -0.5` and `f = -0.03`, the unstable component of that step is `0.06` in mass-weighted coordinates. A perpendicular component of `0.09` would take the total length past `0.1`, so the function would return `None`.

Keep the input saddle. Measure the force and index again at a displaced origin before starting either branch. Record these evaluations along with the new coordinates. Start both branches at the same verified point.

## Collect every accepted point

Use `IrcSession::trace` to visit the coordinates and report of each accepted step. Copy the coordinates inside the visitor when keeping a trajectory. The report includes the energy there. Keep the same surface and parameters throughout the call so the next sphere step can reuse the force. Calling `step` separately allows the surface to change between steps.

## Propose trials from a host model

`IrcSession::set_hessian` starts the model of each branch from a Cartesian Hessian at the saddle. `IrcSession::trace_with` asks an `IrcProposer` before each inner trial of a sphere step. The proposer reads an `IrcTrial` and answers with an `IrcProposal`: keep the step, solve the sphere problem on another quadratic model, or try a given increment. The session holds every proposal to its sphere and measures it on the surface. Acceptance and stopping use measured values only. A proposal whose measured energy rises gives way to the step of the session.

## Runnable example: forward and reverse IRC branches

``` rust
use ndarray::{Array1, ArrayView1, array};
use rgsaddle::{IrcConfig, IrcDirection, IrcKind, IrcSession, PointSurface, SaddleError};

struct DoubleWell;

impl PointSurface for DoubleWell {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let t = x[0];
        let e = (t * t - 1.0).powi(2);
        let mut g = Array1::zeros(x.len());
        g[0] = 4.0 * t * (t * t - 1.0);
        Ok((e, g))
    }
}

fn main() -> Result<(), SaddleError> {
    let saddle = Array1::zeros(6);
    let masses = array![1.0, 1.0];
    let mode = array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let config = IrcConfig::default()
        .with_dx(0.2)
        .with_kind(IrcKind::SellaSphere);
    let mut irc = IrcSession::new(config, saddle, masses, mode, IrcDirection::Forward)?;
    let fwd = irc.step(&DoubleWell)?;
    assert!(fwd.arc > 0.0);
    irc.set_direction(IrcDirection::Reverse);
    let rev = irc.step(&DoubleWell)?;
    assert!(rev.arc > 0.0);
    Ok(())
}
```

`set_direction` restores the saddle and reverses the launch. `reset` clears the approximation at a surface change. A sphere step rejects an energy increase above its specified numerical threshold and reduces the radius. The report's `arc` grows by the displacement that a step keeps, so a step whose trials were all refused leaves it as it is. Each later step without a rejection doubles the radius back up to the requested one. `set_direction` starts each branch at the requested radius.

Step until the report sets `at_minimum`. A sphere-step report sets it once the step is past the kick and the largest force is at or below `force_tol`. One Hessian action at that point must also give positive curvature along the launch mode. That action is the only extra surface call, and it is made only once the force is at or below `force_tol`. The sphere radius does not enter, so a branch whose radius was halved still stops on its force. A point beside the saddle, where the curvature along the mode is still negative, does not stop. Through the C interface, `rgsaddle_irc_step` writes `RGSADDLE_STATUS_CONVERGED` to the report's `status` on that step.

`tests/irc_termination.rs` checks that stop on both branches from two saddles that eOn hands over. These are the 13-atom Lennard-Jones cluster (LJ13) and the Morse Pt adatom. The default run checks the LJ13 reverse branch at `force_tol` 0.005 and eight Pt adatom branches. The full LJ13 set, both branches at 0.05, 0.01 and 0.005, is ignored in a debug build:

``` bash
cargo test --release --test irc_termination -- --include-ignored
```

``` example
test pt_adatom_point_beside_the_saddle_is_not_a_minimum ... ok
test lj13_reverse_branch_under_the_force_threshold_reports_a_minimum ... ok
test lj13_branches_under_the_force_threshold_report_a_minimum ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.72s
```

Select `L2Norm` or `LinfNorm` for a generic vector packing. `MaxForceOnAtom` groups Cartesian triples. The C interface exposes construction, stepping, position access, direction changes, reset and destruction; `tests/c/irc_abi.c` exercises both directions of both sphere kinds and the Morokuma path. `RGSADDLE_IRC_SELLA_SPHERE` needs ABI minor 35. A config whose version minor is 34 or older runs the Sella sphere for every kind but `RGSADDLE_IRC_MOROKUMA`, and from minor 35 an unknown kind makes create return NULL. Minor 34 is the curvature probe and leaves IRC kinds unchanged.

## Keep the edge of a saddle in one record

`edge` runs the whole descent from a saddle. It counts the negative curvatures, follows both branches, relaxes both ends with L-BFGS, counts the negative curvatures of the ends and returns one `EdgeRecord`. The record stores the stationary points with the settings of the solver that found them, the two barriers, the path with its arc length, and the surface evaluations of the search, the path and the relaxation. It also says what each end is: a minimum the caller knows, a new one, the same minimum twice, or no minimum. An end is no minimum when its relaxation did not converge, `EndRole::NotConverged`, or when it converged on a point with a negative curvature, `EndRole::NegativeCurvature`. A path along a symmetric ridge ends on such a point, and a relaxation stays on the saddle where its forces already meet the tolerance.

``` rust
use ndarray::{Array1, ArrayView1, array};
use rgmin::{Control, Method, PathSettings, SolverIdentity, StationaryPoint, StopReason};
use rgsaddle::{
    EdgeRequest, EdgeStatus, EndRole, KnownMinimum, PointSurface, SaddleError,
    default_same_minimum, edge,
};

struct DoubleWell;

impl PointSurface for DoubleWell {
    fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (x, y, z) = (r[0], r[1], r[2]);
        let energy = (x * x - 1.0).powi(2) + y * y + z * z;
        Ok((energy, array![4.0 * x * (x * x - 1.0), 2.0 * y, 2.0 * z]))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let settings = PathSettings::from_control(Control::default());
    let solver = SolverIdentity::new(Method::lbfgs(), settings);
    let converged = |energy, x| {
        let (point, gradient) = (array![x, 0.0, 0.0], Array1::zeros(3));
        StationaryPoint::new(energy, point, gradient, StopReason::Converged, 1, solver.clone())
    };
    let request = EdgeRequest::saddle(converged(1.0, 0.0)?)
        .with_masses(array![15.999])
        .with_known(vec![KnownMinimum::new(7, converged(0.0, -1.0)?)]);
    let record = edge(&DoubleWell, &request, default_same_minimum)?;
    assert_eq!(record.status, EdgeStatus::Joined);
    assert_eq!(record.ends, [EndRole::Known { index: 7 }, EndRole::New]);
    println!("barriers {:?}, {} evaluations", record.barriers, record.evals.total());
    Ok(())
}
```

An `EdgeRequest` starts from a saddle, or from two minima between which `connect` finds the saddle. With `with_masses` the path is the steepest descent in mass-weighted coordinates, and without masses every coordinate has unit weight. The two paths can end in different minima, so a search over atoms needs the masses. `with_frozen` keeps coordinates fixed in every stage.

`with_saddle_check` sets how the curvatures are counted, with a `SaddleIndexCheck` as for a band. An action of the Hessian takes one gradient with forward differences and two with central ones, and none when the surface has its own `hessian_vector`. On a slab with 84 free coordinates the default settings took 72 gradients for the count at the saddle, 196 for both branches, 95 for both relaxations, and 40 and 42 for the counts at the ends. Four atoms in vacuum with central differences took 17, 40, 176, and 12 for each end.

The count of a saddle that brings one along is made again. `with_saddle_hessian` keeps the one it has and says where it came from, `HessianSource::Analytic` for second derivatives or `HessianSource::Difference` with the formula and the displacement. The record has the source of every count in `saddle_hessian` and `end_hessians`.

Where a relaxation leaves a force, the turns of a free structure have a curvature of that force over the distance from the centre. A negative one that a turn explains is not counted, and the `sign_bound` of the count is then twice its size. A turn whose curvature is more than half that of a negative mode that stays is counted, as one of the two bends of a nearly straight chain is.

`edge_with_quench` takes the relaxation as a function that returns a `StationaryPoint`, for another method or another stop. `EdgeRecord::new` builds the record of stages that the caller ran itself.

A stage that stops with an error leaves a record as well. Its `failure` names the stage, the side of the saddle, the step and the error, and the evaluations made until then stay counted. `at_minimum` tells for each branch whether the path reached a minimum or used up its `path_steps` before the relaxation took over.
