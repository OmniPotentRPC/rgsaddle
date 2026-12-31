//! Sella `samd.py`: Bussi-Donadio-Parrinello thermostat on a surface.
//!
//! One host-owned step: velocity-Verlet then the BDP kinetic rescale.
//! The host supplies the Gaussian draw `r` so the session stays
//! deterministic under test. Temperature schedules are the Sella
//! linear and exponential ramps.
//!
//! [`SamdSession::step`] is the Euclidean Sella loop. A host that
//! needs the point on a set calls [`SamdSession::step_on`]: project
//! the Verlet increment, retract, transport the velocity, then the
//! BDP rescale. Ambient reductions go through [`rgmin::vecops`].
//!
//! The thermostat is the stochastic velocity rescaling of Bussi, Donadio,
//! and Parrinello, J. Chem. Phys. 126, 014101 (2007),
//! doi:10.1063/1.2408420, as written in Sella's `samd.py` (Hermes,
//! Sargsyan, Najm, and Zádor, J. Chem. Theory Comput. 18, 6974 (2022),
//! doi:10.1021/acs.jctc.2c00395).
//!
//! Units: positions in Angstrom, potential energy in eV, gradients in
//! eV/Angstrom. Every coordinate has unit mass (Sella's convention), so a
//! velocity is in Angstrom per time unit with the time unit
//! `sqrt(amu Angstrom^2 / eV)` = 10.18 fs, and the temperature `t` of a
//! schedule is `kT` in eV per degree of freedom: the target kinetic energy is
//! `3N t / 2`. LAMMPS `fix temp/csvr` and ASE's `ase.md.bussi.Bussi` apply
//! the same thermostat; this one differs by the unit mass and by the
//! host-supplied random draw.

use ndarray::{Array1, ArrayView1};
use rgmin::Manifold;
use rgmin::vecops::{axpy, dot};

use crate::constraints::Constraints;
use crate::error::SaddleError;
use crate::geom::SellaGeom;
use crate::minmode::PointSurface;
use rgmin::ManifoldKind;

/// Fixed-cost modified-dimer softening for an MD launch direction.
///
/// Each iteration probes the surface at `center + displacement * direction`,
/// removes the force component parallel to the direction, mixes the remaining
/// force into the direction, and renormalizes it. The finite iteration count
/// retains the stochastic component of the seed instead of converging every
/// launch to one deterministic minimum mode.
///
/// Non-exhaustive: start from [`VelocitySofteningConfig::default`] and
/// chain the `with_*` setters.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct VelocitySofteningConfig {
    /// Number of force probes. Each iteration costs one surface evaluation.
    /// The default is `0`, which only projects and normalizes the seed.
    pub steps: usize,
    /// Distance from the minimum at which the force is evaluated, in
    /// Angstrom (the position unit of the surface). Positive and finite;
    /// the default is `0.1`.
    pub displacement: f64,
    /// Perpendicular-force mixing factor `alpha`, in Angstrom/eV: the
    /// direction is a dimensionless unit vector and the force is in
    /// eV/Angstrom. Positive and finite; the default is `0.15`.
    pub mixing: f64,
}

with_setters!(VelocitySofteningConfig {
    with_steps => steps: val usize,
    with_displacement => displacement: val f64,
    with_mixing => mixing: val f64,
});

impl Default for VelocitySofteningConfig {
    fn default() -> Self {
        Self {
            steps: 0,
            displacement: 0.1,
            mixing: 0.15,
        }
    }
}

/// Softened unit direction and its exact force-evaluation cost.
#[derive(Clone, Debug)]
pub struct VelocitySofteningReport {
    /// Softened unit direction in the free (tangent) coordinates, length
    /// `3N`, dimensionless.
    pub direction: Array1<f64>,
    /// Surface evaluations performed by this call.
    pub evaluations: usize,
}

/// Bias a stochastic MD direction toward low curvature on `man`.
///
/// This is the modified iterative dimer used by minima hopping: for unit
/// direction `N`, probe `y = x + delta N`, form
/// `F_perp = F(y) - (F(y) . N) N`, and update
/// `N = normalize(N + alpha F_perp)`. Projection before and after every update
/// keeps constrained or quotient-space launches in their physical tangent.
///
/// `center` is the minimum, a flat `3N` position vector in Angstrom, and
/// `seed` the starting direction of the same length (only its direction
/// matters). The surface returns gradients in eV/Angstrom. `man` fixes the
/// tangent space; pass a Euclidean manifold for no constraint.
///
/// # Errors
///
/// - [`SaddleError::Shape`] when `center` is empty, `seed` has another length,
///   `man` rejects the length, `displacement` or `mixing` is not positive and
///   finite, or the surface returns a gradient of another length.
/// - [`SaddleError::Solver`] when the projected seed, or an updated
///   direction, has a norm of at most `1e-14`.
/// - [`SaddleError::NonFinite`] when a probed gradient is not finite.
/// - Any error of the surface.
///
/// # Examples
///
/// ```
/// use ndarray::{Array1, ArrayView1, array};
/// use rgsaddle::SaddleError;
/// use rgsaddle::geom::SellaGeom;
/// use rgsaddle::minmode::PointSurface;
/// use rgsaddle::samd::{VelocitySofteningConfig, soften_velocity_on};
///
/// /// E = (x^2 - y^2) / 2 in eV and Angstrom: the y direction is soft.
/// struct Saddle;
/// impl PointSurface for Saddle {
///     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
///         Ok((0.5 * (x[0] * x[0] - x[1] * x[1]), array![x[0], -x[1], 0.0]))
///     }
/// }
///
/// // Three coordinates select the Euclidean manifold.
/// let man = SellaGeom::cartesian(3);
/// let seed = array![1.0, 1.0, 0.0];
/// let config = VelocitySofteningConfig::default().with_steps(5);
/// let out = soften_velocity_on(&man, Array1::<f64>::zeros(3).view(), seed.view(), &Saddle, config)?;
/// assert_eq!(out.evaluations, 5);
/// assert!(out.direction[1] > out.direction[0]);
/// # Ok::<(), SaddleError>(())
/// ```
pub fn soften_velocity_on<M, S>(
    man: &M,
    center: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    surface: &S,
    config: VelocitySofteningConfig,
) -> Result<VelocitySofteningReport, SaddleError>
where
    M: Manifold + ?Sized,
    S: PointSurface + ?Sized,
{
    if center.is_empty() || center.len() != seed.len() || man.required_dim(center.len()).is_err() {
        return Err(SaddleError::Shape(
            "velocity softening needs equal nonempty legal position and direction packings".into(),
        ));
    }
    if !config.displacement.is_finite()
        || config.displacement <= 0.0
        || !config.mixing.is_finite()
        || config.mixing <= 0.0
    {
        return Err(SaddleError::Shape(
            "velocity softening needs positive finite displacement and mixing".into(),
        ));
    }

    let center = center.to_owned();
    let mut direction = man.project(&center, &seed.to_owned());
    let mut norm = dot(direction.view(), direction.view()).sqrt();
    if !norm.is_finite() || norm <= 1e-14 {
        return Err(SaddleError::Solver(
            "velocity-softening seed has no component in the free coordinates".into(),
        ));
    }
    direction /= norm;

    for _ in 0..config.steps {
        let displacement = &direction * config.displacement;
        let probe = man.retract(&center, &displacement);
        let (_, gradient) = surface.eval(probe.view())?;
        if gradient.len() != center.len() {
            return Err(SaddleError::Shape(
                "velocity-softening gradient must match the position packing".into(),
            ));
        }
        if gradient.iter().any(|value| !value.is_finite()) {
            return Err(SaddleError::NonFinite("velocity-softening gradient"));
        }

        let force = gradient.mapv(|value| -value);
        let mut perpendicular = man.project(&center, &force);
        let parallel = dot(perpendicular.view(), direction.view());
        axpy(-parallel, direction.view(), &mut perpendicular);
        axpy(config.mixing, perpendicular.view(), &mut direction);
        direction = man.project(&center, &direction);
        norm = dot(direction.view(), direction.view()).sqrt();
        if !norm.is_finite() || norm <= 1e-14 {
            return Err(SaddleError::Solver(
                "velocity softening produced a zero direction".into(),
            ));
        }
        direction /= norm;
    }

    Ok(VelocitySofteningReport {
        direction,
        evaluations: config.steps,
    })
}

/// Linear ramp `T0 + i (Tf - T0) / (n - 1)`.
///
/// `t0` and `tf` are `kT` in eV, `i` the step index and `n` the number of
/// steps in the schedule. It returns `tf` when `n <= 1`. It does not clamp:
/// an `i` beyond `n - 1` continues the line past `tf` (and below zero when
/// `tf < t0`), so stop the schedule at `n` steps.
pub fn t_linear(i: usize, t0: f64, tf: f64, n: usize) -> f64 {
    if n <= 1 {
        return tf;
    }
    t0 + (i as f64) * (tf - t0) / ((n - 1) as f64)
}

/// Exponential ramp `T0 (Tf / T0)^{i / n}`.
///
/// `t0` and `tf` are `kT` in eV and `n` the length of the schedule. It
/// returns `t0` unchanged when either temperature is not positive. As for
/// [`t_linear`], an `i` beyond `n` continues the curve.
pub fn t_exp(i: usize, t0: f64, tf: f64, n: usize) -> f64 {
    if t0 <= 0.0 || tf <= 0.0 {
        return t0;
    }
    t0 * rgsafemath_core::pow_certified(tf / t0, (i as f64) / (n.max(1) as f64))
}

/// Controls of [`SamdSession`]: the Verlet step, the thermostat coupling
/// and the temperature schedule.
///
/// The defaults are `dt = 0.1`, `tau = 1.0`, `t0 = 1.0`, `tf = 0.1`,
/// `ngen = 8` and a linear ramp.
///
/// Non-exhaustive: start from [`SamdConfig::default`] and chain the
/// `with_*` setters.
#[non_exhaustive]
pub struct SamdConfig {
    /// Velocity-Verlet time step in the time unit of the surface with unit
    /// mass (10.18 fs for eV, Angstrom and amu).
    pub dt: f64,
    /// Thermostat relaxation time `tau` of the BDP rescale, in the same
    /// time unit as `dt`.
    pub tau: f64,
    /// Initial temperature of the schedule, `kT` in eV per degree of
    /// freedom.
    pub t0: f64,
    /// Final temperature of the schedule, `kT` in eV per degree of freedom.
    pub tf: f64,
    /// Number of steps over which the schedule goes from `t0` to `tf`.
    pub ngen: usize,
    /// Ramp shape: `true` for the exponential ramp [`t_exp`], `false` for
    /// the linear ramp [`t_linear`].
    pub exponential: bool,
}

with_setters!(SamdConfig {
    with_dt => dt: val f64,
    with_tau => tau: val f64,
    with_t0 => t0: val f64,
    with_tf => tf: val f64,
    with_ngen => ngen: val usize,
    with_exponential => exponential: val bool,
});

impl Default for SamdConfig {
    fn default() -> Self {
        Self {
            dt: 0.1,
            tau: 1.0,
            t0: 1.0,
            tf: 0.1,
            ngen: 8,
            exponential: false,
        }
    }
}

/// State after one thermostatted step.
pub struct SamdReport {
    /// Potential energy in eV at the new position.
    pub energy: f64,
    /// Kinetic energy `|v|^2 / 2` in eV (unit mass) after the rescale.
    pub kinetic: f64,
    /// Target `kT` in eV used by this step, from the schedule.
    pub temperature: f64,
}

/// Sella's surface-adapted MD: velocity Verlet with a BDP thermostat whose
/// temperature follows a schedule.
///
/// The host owns the loop and supplies one standard-normal vector of length
/// `3N` per step. See the module docs for the units.
///
/// # Examples
///
/// ```
/// use ndarray::{Array1, ArrayView1, array};
/// use rgsaddle::SaddleError;
/// use rgsaddle::minmode::PointSurface;
/// use rgsaddle::samd::{SamdConfig, SamdSession};
///
/// /// E = x^2 / 2 per coordinate, in eV and Angstrom.
/// struct Harmonic;
/// impl PointSurface for Harmonic {
///     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
///         Ok((0.5 * x.dot(&x), x.to_owned()))
///     }
/// }
///
/// let mut md = SamdSession::new(SamdConfig::default(), array![1.0, 0.0, 0.0], Array1::zeros(3), &Harmonic)?;
/// // The draws would come from the host's random number generator.
/// let draws = vec![array![0.3, -0.2, 0.1]; 4];
/// let report = md.run(&Harmonic, &draws)?;
/// assert!(report.energy.is_finite() && report.kinetic >= 0.0);
/// # Ok::<(), SaddleError>(())
/// ```
pub struct SamdSession {
    x: Array1<f64>,
    v: Array1<f64>,
    g: Array1<f64>,
    energy: f64,
    config: SamdConfig,
    geom: SellaGeom,
    i: usize,
}

impl SamdSession {
    /// Start a session at `x` with velocity `v0`, evaluating the surface once.
    ///
    /// `x` is a flat `3N` position vector in Angstrom, `v0` the velocity of the
    /// same length in Angstrom per time unit. The frame is unconstrained
    /// ([`SellaGeom`] Euclidean).
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `v0` and `x` differ in length,
    /// [`SaddleError::NonFinite`] when the gradient is not finite, and any
    /// error of the surface.
    pub fn new(
        config: SamdConfig,
        x: Array1<f64>,
        v0: Array1<f64>,
        surface: &impl PointSurface,
    ) -> Result<Self, SaddleError> {
        if x.len() != v0.len() {
            return Err(SaddleError::Shape(
                "SAMD velocity must match the 3N frame".into(),
            ));
        }
        let (energy, g) = surface.eval(x.view())?;
        if !g.iter().all(|a| a.is_finite()) {
            return Err(SaddleError::NonFinite("samd gradient"));
        }
        Ok(Self {
            x,
            v: v0,
            g,
            energy,
            config,
            geom: SellaGeom::Kind(ManifoldKind::Euclidean),
            i: 0,
        })
    }

    /// Retain an equality chart for every Verlet step.
    ///
    /// Arguments and errors as [`SamdSession::new`], and any error from
    /// building the geometry of `chart`.
    pub fn with_chart(
        config: SamdConfig,
        x: Array1<f64>,
        v0: Array1<f64>,
        surface: &impl PointSurface,
        chart: Constraints,
    ) -> Result<Self, SaddleError> {
        Self::on(config, x, v0, surface, SellaGeom::Chart(chart))
    }

    /// Retain a geometry and project the initial velocity onto its tangent.
    ///
    /// Arguments and errors as [`SamdSession::new`], and any error of
    /// `geom` for the frame length.
    pub fn on(
        config: SamdConfig,
        x: Array1<f64>,
        v0: Array1<f64>,
        surface: &impl PointSurface,
        geom: SellaGeom,
    ) -> Result<Self, SaddleError> {
        if geom.required_dim(x.len()).is_err() {
            return Err(SaddleError::Shape(
                "SAMD point is not a legal packing for the geometry".into(),
            ));
        }
        let mut session = Self::new(config, x, v0, surface)?;
        session.v = geom.project(&session.x, &session.v);
        session.geom = geom;
        Ok(session)
    }

    /// Geometry retained by this session.
    pub fn geom(&self) -> &SellaGeom {
        &self.geom
    }

    /// Cartesian coordinates, length 3N, in Angstrom.
    pub fn position(&self) -> ArrayView1<'_, f64> {
        self.x.view()
    }

    /// Velocity, length 3N, in Angstrom per time unit.
    pub fn velocity(&self) -> ArrayView1<'_, f64> {
        self.v.view()
    }

    /// One BDP step. `r` is length `3N` (Sella `np.random.normal`).
    ///
    /// `r` is a vector of independent standard-normal draws, length `3N`; its
    /// first entry gives the thermal noise and its squared norm the
    /// chi-square term. The step is the velocity Verlet update followed by
    /// the rescale of the kinetic energy toward `3N t / 2` at the scheduled
    /// `t`. A kinetic energy at most `1e-12` eV, or a non-positive rescale
    /// factor, leaves the velocity unscaled. Each call advances the schedule
    /// by one step.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `r` is not length `3N`,
    /// [`SaddleError::NonFinite`] when the new gradient is not finite, and
    /// any error of the surface.
    pub fn step(
        &mut self,
        surface: &impl PointSurface,
        r: ArrayView1<f64>,
    ) -> Result<SamdReport, SaddleError> {
        if !matches!(&self.geom, SellaGeom::Kind(ManifoldKind::Euclidean)) {
            let geom = std::mem::replace(&mut self.geom, SellaGeom::Kind(ManifoldKind::Euclidean));
            let report = self.step_on(&geom, surface, r);
            self.geom = geom;
            return report;
        }
        if r.len() != self.x.len() {
            return Err(SaddleError::Shape(
                "SAMD Gaussian draw must match the 3N frame".into(),
            ));
        }
        let dt = self.config.dt;
        let old_g = self.g.clone();
        // x += dt v - 0.5 dt^2 g
        axpy(dt, self.v.view(), &mut self.x);
        axpy(-0.5 * dt * dt, old_g.view(), &mut self.x);
        let (energy, g) = surface.eval(self.x.view())?;
        if !g.iter().all(|a| a.is_finite()) {
            return Err(SaddleError::NonFinite("samd gradient"));
        }
        // v -= 0.5 dt (g + old_g)
        axpy(-0.5 * dt, g.view(), &mut self.v);
        axpy(-0.5 * dt, old_g.view(), &mut self.v);
        self.g = g;
        self.energy = energy;
        self.apply_bdp(r, energy)
    }

    /// Riemannian BDP step: tangent Verlet, retract, transport, rescale.
    ///
    /// As [`SamdSession::step`], with the move projected onto the tangent
    /// space of `man` and retracted onto it. The same errors apply.
    pub fn step_on<M: Manifold>(
        &mut self,
        man: &M,
        surface: &impl PointSurface,
        r: ArrayView1<f64>,
    ) -> Result<SamdReport, SaddleError> {
        if r.len() != self.x.len() {
            return Err(SaddleError::Shape(
                "SAMD Gaussian draw must match the 3N frame".into(),
            ));
        }
        if man.required_dim(self.x.len()).is_err() {
            return Err(SaddleError::Shape(
                "SAMD packing is not a legal manifold dim".into(),
            ));
        }
        let dt = self.config.dt;
        self.v = man.project(&self.x, &self.v);
        let old_g = man.egrad2rgrad(&self.x, &self.g);
        let y = retract_samd(man, &self.x, &self.v, &self.g, dt);
        let (energy, g_amb) = surface.eval(y.view())?;
        if !g_amb.iter().all(|a| a.is_finite()) {
            return Err(SaddleError::NonFinite("samd gradient"));
        }
        let g_r = man.egrad2rgrad(&y, &g_amb);
        self.v = transport_velocity(man, &self.x, &y, &self.v);
        let old_g_y = transport_velocity(man, &self.x, &y, &old_g);
        axpy(-0.5 * dt, g_r.view(), &mut self.v);
        axpy(-0.5 * dt, old_g_y.view(), &mut self.v);
        self.v = man.project(&y, &self.v);
        self.x = y;
        self.g = g_amb;
        self.energy = energy;
        let report = self.apply_bdp(r, energy)?;
        self.v = man.project(&self.x, &self.v);
        Ok(report)
    }

    fn apply_bdp(&mut self, r: ArrayView1<f64>, energy: f64) -> Result<SamdReport, SaddleError> {
        let d = self.x.len() as f64;
        let t = if self.config.exponential {
            t_exp(self.i, self.config.t0, self.config.tf, self.config.ngen)
        } else {
            t_linear(self.i, self.config.t0, self.config.tf, self.config.ngen)
        };
        let k_target = d * t / 2.0;
        let k = dot(self.v.view(), self.v.view()) / 2.0;
        if let Some(s) = bdp_scale(k, k_target, d, self.config.dt, self.config.tau, r) {
            self.v.mapv_inplace(|vi| vi * s);
        }
        self.i += 1;
        let kinetic = dot(self.v.view(), self.v.view()) / 2.0;
        Ok(SamdReport {
            energy,
            kinetic,
            temperature: t,
        })
    }

    /// Take one [`SamdSession::step`] per entry of `draws` and return the
    /// last report.
    ///
    /// Each draw is a standard-normal vector of length `3N`. An empty slice
    /// returns the current state with `temperature = t0` and takes no step.
    ///
    /// # Errors
    ///
    /// The errors of [`SamdSession::step`].
    pub fn run(
        &mut self,
        surface: &impl PointSurface,
        draws: &[Array1<f64>],
    ) -> Result<SamdReport, SaddleError> {
        if draws.is_empty() {
            return Ok(SamdReport {
                energy: self.energy,
                kinetic: dot(self.v.view(), self.v.view()) / 2.0,
                temperature: self.config.t0,
            });
        }
        let mut report = self.step(surface, draws[0].view())?;
        for r in draws.iter().skip(1) {
            report = self.step(surface, r.view())?;
        }
        Ok(report)
    }
}

/// Sella `samd.py` kinetic rescale. `None` leaves the velocity as-is.
fn bdp_scale(k: f64, k_target: f64, d: f64, dt: f64, tau: f64, r: ArrayView1<f64>) -> Option<f64> {
    if k <= 1e-12 {
        return None;
    }
    let edttau = rgsafemath_core::exp_certified(-dt / tau);
    let edttau2 = rgsafemath_core::exp_certified(-dt / (2.0 * tau));
    let r2 = dot(r, r);
    let alpha2 = edttau
        + k * (1.0 - edttau) * r2 / (d * k)
        + 2.0 * edttau2 * (k_target * (1.0 - edttau) / (d * k)).sqrt() * r[0];
    if alpha2 > 0.0 && alpha2.is_finite() {
        Some(alpha2.sqrt())
    } else {
        None
    }
}

/// Ambient Verlet increment `dt v - 0.5 dt^2 g`.
///
/// `v` is the velocity (Angstrom per time unit), `g` the energy gradient
/// (eV/Angstrom, unit mass) and `dt` the step in the time unit. Returns the
/// displacement in Angstrom.
pub fn verlet_increment(v: &Array1<f64>, g: &Array1<f64>, dt: f64) -> Array1<f64> {
    let mut dx = Array1::zeros(v.len());
    axpy(dt, v.view(), &mut dx);
    axpy(-0.5 * dt * dt, g.view(), &mut dx);
    dx
}

/// Project a SAMD increment onto a manifold (Sella waist: stay on set).
///
/// `x` and `v` are flat vectors of the manifold's dimension, `x` in
/// Angstrom; the result keeps the unit of `v`.
pub fn project_velocity<M: Manifold>(m: &M, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
    m.project(x, v)
}

/// Verlet increment, project, retract. The arrival point stays on the set.
///
/// `v` is the velocity, `egrad` the ambient gradient in eV/Angstrom and `dt`
/// the step. Returns the new position in Angstrom.
pub fn retract_samd<M: Manifold>(
    man: &M,
    x: &Array1<f64>,
    v: &Array1<f64>,
    egrad: &Array1<f64>,
    dt: f64,
) -> Array1<f64> {
    let g = man.egrad2rgrad(x, egrad);
    let s = verlet_increment(v, &g, dt);
    let s = man.project(x, &s);
    man.retract(x, &s)
}

/// Vector transport of a SAMD velocity from `x_from` to `x_to`; `v` keeps
/// its unit.
pub fn transport_velocity<M: Manifold>(
    man: &M,
    x_from: &Array1<f64>,
    x_to: &Array1<f64>,
    v: &Array1<f64>,
) -> Array1<f64> {
    man.transport(x_from, x_to, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SaddleError;
    use crate::constraints::Constraints;
    use crate::internal::pack_cart;
    use ndarray::{Array1, ArrayView1};
    use rgmin::vecops::nrm2;
    use rgmin::{Manifold, ManifoldKind};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Well;
    impl PointSurface for Well {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let mut g = Array1::zeros(x.len());
            g[0] = 2.0 * x[0];
            Ok((x[0] * x[0], g))
        }
    }

    struct AnisotropicWell {
        evaluations: AtomicUsize,
    }

    impl PointSurface for AnisotropicWell {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.evaluations.fetch_add(1, Ordering::Relaxed);
            Ok((
                0.5 * (100.0 * x[0] * x[0] + x[1] * x[1]),
                Array1::from(vec![100.0 * x[0], x[1]]),
            ))
        }
    }

    fn water() -> Array1<f64> {
        pack_cart(&[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    }

    #[test]
    fn samd_retract_stays_on_the_sphere() {
        let x = Array1::from(vec![0.0, 1.0, 0.0]);
        let v = Array1::from(vec![0.3, 0.2, -0.1]);
        let g = Array1::from(vec![0.4, 0.0, 0.0]);
        let y = retract_samd(&ManifoldKind::Sphere, &x, &v, &g, 0.1);
        let n = nrm2(y.view());
        assert!(
            (n - 1.0).abs() < 1e-14,
            "retracted point left the sphere: {n}"
        );
        let mut sess = SamdSession::on(
            SamdConfig::default(),
            x,
            v,
            &Well,
            SellaGeom::Kind(ManifoldKind::Sphere),
        )
        .unwrap();
        let r = Array1::from(vec![0.2, 0.1, -0.05]);
        sess.step(&Well, r.view()).unwrap();
        let n = nrm2(sess.position());
        assert!((n - 1.0).abs() < 1e-12, "SAMD step left the sphere: {n}");
        let vt = sess.velocity().to_owned();
        let vh = ManifoldKind::Sphere.project(&sess.position().to_owned(), &vt);
        assert!(nrm2((&vt - &vh).view()) < 1e-12);
    }

    #[test]
    fn samd_step_stays_on_the_com_set() {
        let x = water();
        let mut cons = Constraints::new(3).unwrap();
        cons.fix_com(x.view()).unwrap();
        assert!(cons.residual_norm(x.view()).unwrap() < 1e-14);
        let v0 = Array1::from_elem(9, 0.2);
        let mut sess =
            SamdSession::with_chart(SamdConfig::default(), x, v0, &Well, cons.clone()).unwrap();
        let r = Array1::from_elem(9, 0.1);
        sess.step(&Well, r.view()).unwrap();
        let res = cons.residual_norm(sess.position()).unwrap();
        assert!(res < 1e-10, "SAMD step left the COM set: {res}");
        let vt = sess.velocity().to_owned();
        let y = sess.position().to_owned();
        let vh = cons.project(&y, &vt);
        assert!(nrm2((&vt - &vh).view()) < 1e-12);
        let t = transport_velocity(&cons, &water(), &y, &vt);
        let th = cons.project(&y, &t);
        assert!(nrm2((&t - &th).view()) < 1e-12);
    }

    #[test]
    fn t_exp_is_the_sella_ramp() {
        assert!((t_exp(0, 2.0, 0.5, 4) - 2.0).abs() < 1e-14);
        let mid = 2.0 * (0.5_f64 / 2.0).powf(0.5);
        assert!((t_exp(2, 2.0, 0.5, 4) - mid).abs() < 1e-14);
    }

    #[test]
    fn t_linear_hits_the_endpoints() {
        assert!((t_linear(0, 2.0, 0.5, 5) - 2.0).abs() < 1e-14);
        assert!((t_linear(4, 2.0, 0.5, 5) - 0.5).abs() < 1e-14);
    }

    #[test]
    fn velocity_softening_removes_the_hard_mode_at_one_call_per_step() {
        let surface = AnisotropicWell {
            evaluations: AtomicUsize::new(0),
        };
        let center = Array1::zeros(2);
        let seed = Array1::from(vec![1.0, 1.0]);
        let config = VelocitySofteningConfig::default()
            .with_steps(20)
            .with_displacement(0.1)
            .with_mixing(0.15);

        let report = soften_velocity_on(
            &ManifoldKind::Euclidean,
            center.view(),
            seed.view(),
            &surface,
            config,
        )
        .unwrap();

        assert_eq!(report.evaluations, config.steps);
        assert_eq!(surface.evaluations.load(Ordering::Relaxed), config.steps);
        assert!((report.direction.dot(&report.direction) - 1.0).abs() < 1e-12);
        assert!(report.direction[0].abs() < 1e-5, "{:?}", report.direction);
        assert!(report.direction[1].abs() > 1.0 - 1e-10);
    }

    #[test]
    fn bdp_step_is_finite_and_rescales() {
        let x = Array1::from(vec![0.4, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let v0 = Array1::from(vec![0.3, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let mut sess = SamdSession::new(SamdConfig::default(), x, v0, &Well).unwrap();
        let r = Array1::from(vec![0.2, 0.1, 0.0, 0.0, 0.0, 0.0]);
        let report = sess.step(&Well, r.view()).unwrap();
        assert!(report.energy.is_finite());
        assert!(report.kinetic.is_finite());
        assert!(sess.position().iter().all(|a| a.is_finite()));
        assert!(nrm2(sess.velocity()) > 0.0);
    }

    #[test]
    fn projected_velocity_stays_on_the_rigid_quotient() {
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let v = Array1::from_elem(9, 0.1);
        let vp = project_velocity(&ManifoldKind::RigidQuotient, &x, &v);
        let vh = ManifoldKind::RigidQuotient.project(&x, &vp);
        assert!(nrm2((&vp - &vh).view()) < 1e-12);
    }

    #[test]
    fn retract_samd_stays_on_the_sphere() {
        let x = Array1::from(vec![0.0, 1.0, 0.0]);
        let v = Array1::from(vec![0.3, 0.0, -0.1]);
        let g = Array1::from(vec![0.4, -0.2, 0.3]);
        let y = retract_samd(&ManifoldKind::Sphere, &x, &v, &g, 0.1);
        assert!((nrm2(y.view()) - 1.0).abs() < 1e-12);
        let vt = transport_velocity(&ManifoldKind::Sphere, &x, &y, &v);
        let vh = ManifoldKind::Sphere.project(&y, &vt);
        assert!(nrm2((&vt - &vh).view()) < 1e-12);
    }

    #[test]
    fn step_on_stays_on_the_sphere() {
        let x = Array1::from(vec![0.0, 1.0, 0.0]);
        let v = Array1::from(vec![0.3, 0.2, -0.1]);
        let mut sess = SamdSession::new(SamdConfig::default(), x, v, &Well).unwrap();
        let r = Array1::from(vec![0.2, 0.1, -0.05]);
        let report = sess
            .step_on(&ManifoldKind::Sphere, &Well, r.view())
            .unwrap();
        assert!(report.energy.is_finite());
        assert!(report.kinetic.is_finite());
        let n = nrm2(sess.position());
        assert!((n - 1.0).abs() < 1e-12, "SAMD step left the sphere: {n}");
        let vt = sess.velocity().to_owned();
        let y = sess.position().to_owned();
        let vh = ManifoldKind::Sphere.project(&y, &vt);
        assert!(nrm2((&vt - &vh).view()) < 1e-12);
    }

    #[test]
    fn step_on_stays_on_the_com_set() {
        let x = water();
        let mut cons = Constraints::new(3).unwrap();
        cons.fix_com(x.view()).unwrap();
        assert!(cons.residual_norm(x.view()).unwrap() < 1e-14);
        let v0 = Array1::from_elem(9, 0.2);
        let mut sess = SamdSession::new(SamdConfig::default(), x, v0, &Well).unwrap();
        let r = Array1::from_elem(9, 0.1);
        sess.step_on(&cons, &Well, r.view()).unwrap();
        let res = cons.residual_norm(sess.position()).unwrap();
        assert!(res < 1e-10, "SAMD step left the COM set: {res}");
        let vt = sess.velocity().to_owned();
        let y = sess.position().to_owned();
        let vh = cons.project(&y, &vt);
        assert!(nrm2((&vt - &vh).view()) < 1e-12);
    }
}
