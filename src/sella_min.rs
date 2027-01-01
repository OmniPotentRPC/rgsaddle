//! Sella order-0 session: QN + TrustRegion over a Cartesian or internals PES.
//!
//! `sella.optimize.optimize.Sella` with `order=0`, `method=qn`,
//! `eig=false`. One step is eval, project, the restricted increment
//! (`qn_restricted`, or unrestricted QN then `ras_clip` for RAS), retract,
//! transport, `PES.kick`, then the `delta0` / `sigma` / `rho` trust
//! schedule. Default geometry is [`crate::geom::SellaGeom::cartesian`]
//! (RigidQuotient at N>=3). Pass a [`Constraints`] chart through
//! [`SellaMinSession::with_chart`] to retract on `ker(J)`, or
//! [`SellaMinSession::on_internal`] to QN in the internals chart
//! (Sella `InternalPES`). The host owns the loop. `run` is a convenience.

use ndarray::{Array1, s};
use rgmin::Manifold;
use rgmin::qn_restricted;
use rgmin::vecops::{Vector, axpy, dot, vdot, vnrm2};

use crate::constraints::Constraints;
use crate::error::SaddleError;
use crate::geom::{SellaGeom, TrustSchedule, accepted_trust};
use crate::minmode::PointSurface;
use crate::pes::CartesianPes;
use crate::pes_internal::{CellCartesianPes, CellInternalPes, InternalPes, SellaPes};

/// Sella `_default_kwargs['minimum']` plus a force gate.
///
/// Non-exhaustive: start from [`SellaMinConfig::default`] and chain the
/// `with_*` setters.
#[non_exhaustive]
pub struct SellaMinConfig {
    /// Sella `delta0`. The living trust radius starts here.
    pub delta: f64,
    /// Factor by which a good step grows the trust radius.
    pub sigma_inc: f64,
    /// Factor by which a poor step shrinks the trust radius.
    pub sigma_dec: f64,
    /// A ratio above this grows the trust radius.
    pub rho_inc: f64,
    /// A ratio below this shrinks the trust radius.
    pub rho_dec: f64,
    /// Smallest trust radius the schedule will use.
    pub delta_min: f64,
    /// The search stops when the largest absolute force component falls under this value, in the host's force units.
    pub force_tol: f64,
    /// eOn / gpr_optim `ConvergenceForceNorm`.
    pub force_gate: crate::ForceGate,
    /// Restricted step: TrustRegion, RestrictedAtomicStep (Cartesian),
    /// MaxInternalStep (internals). RAS refuses internals.
    pub restricted: crate::RestrictedKind,
}

with_setters!(SellaMinConfig {
    with_delta => delta: val f64,
    with_sigma_inc => sigma_inc: val f64,
    with_sigma_dec => sigma_dec: val f64,
    with_rho_inc => rho_inc: val f64,
    with_rho_dec => rho_dec: val f64,
    with_delta_min => delta_min: val f64,
    with_force_tol => force_tol: val f64,
    with_force_gate => force_gate: val crate::ForceGate,
    with_restricted => restricted: val crate::RestrictedKind,
});

impl SellaMinConfig {
    fn schedule(&self) -> TrustSchedule {
        TrustSchedule::default()
            .with_sigma_inc(self.sigma_inc)
            .with_sigma_dec(self.sigma_dec)
            .with_rho_inc(self.rho_inc)
            .with_rho_dec(self.rho_dec)
            .with_delta_min(self.delta_min)
    }
}

impl Default for SellaMinConfig {
    fn default() -> Self {
        let sch = TrustSchedule::minimum();
        Self {
            delta: 1e-1,
            sigma_inc: sch.sigma_inc,
            sigma_dec: sch.sigma_dec,
            rho_inc: sch.rho_inc,
            rho_dec: sch.rho_dec,
            delta_min: sch.delta_min,
            force_tol: 1e-3,
            force_gate: crate::ForceGate::MaxForceOnAtom,
            restricted: crate::RestrictedKind::TrustRegion,
        }
    }
}

/// Diagnostics returned by [`SellaMinSession::step`] and [`SellaMinSession::run`].
pub struct SellaMinReport {
    /// Potential energy in the host's energy unit.
    pub energy: f64,
    /// Convergence force norm selected by [`SellaMinConfig::force_gate`], in the host's force units.
    pub max_force: f64,
    /// `true` once `max_force` is at or below [`SellaMinConfig::force_tol`]
    /// and any packed lattice block is within that tolerance too.
    pub at_minimum: bool,
    /// Ratio of the actual energy change to the model's prediction.
    pub rho: f64,
    /// Trust radius, in the host's length unit.
    pub delta: f64,
}

/// Step-by-step Sella order-0 quasi-Newton minimizer over Cartesian, internal, or cell charts.
pub struct SellaMinSession {
    pes: SellaPes,
    config: SellaMinConfig,
    geom: SellaGeom,
    delta: f64,
    rho: f64,
    /// Rebuilds of an automatic internals chart so far.
    restarts: usize,
    /// The most recent of them.
    last_rebuild: Option<crate::RebuildReport>,
}

impl SellaMinSession {
    /// Build a Cartesian session on `x` (`3N`) with per-atom `masses` (`N`), using the rigid quotient for `N >= 3`.
    pub fn new(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
    ) -> Result<Self, SaddleError> {
        let geom = SellaGeom::cartesian(x.len());
        Self::on(config, x, masses, geom)
    }

    /// Retract on a live equality chart instead of the rigid quotient.
    pub fn with_chart(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        chart: Constraints,
    ) -> Result<Self, SaddleError> {
        Self::on(config, x, masses, SellaGeom::Chart(chart))
    }

    /// Build a Cartesian session on `x` (`3N`) with explicit manifold geometry `geom`.
    pub fn on(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        geom: SellaGeom,
    ) -> Result<Self, SaddleError> {
        let n_free = geom.n_free(x.len());
        let delta = config.delta * n_free as f64;
        Ok(Self {
            pes: SellaPes::Cartesian(CartesianPes::new(x, masses)?),
            config,
            geom,
            delta,
            rho: 1.0,
            restarts: 0,
            last_rebuild: None,
        })
    }

    /// QN in the internals chart (Sella `InternalPES`).
    ///
    /// `delta0` is scaled by the number of internals. The force gate
    /// still reads the Cartesian gradient.
    pub fn on_internal(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        chart: Constraints,
    ) -> Result<Self, SaddleError> {
        let pes = InternalPes::new(x, masses, chart)?;
        let n_free = pes.n_int().max(1);
        let geom = SellaGeom::Chart(pes.chart().clone());
        let delta = config.delta * n_free as f64;
        Ok(Self {
            pes: SellaPes::Internal(pes),
            config,
            geom,
            delta,
            rho: 1.0,
            restarts: 0,
            last_rebuild: None,
        })
    }

    /// QN in the internals chart (Sella `InternalPES`) with frozen real atoms
    /// held fixed in every Jacobian, force gate, and Cartesian move.
    pub fn on_internal_frozen(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        chart: Constraints,
        frozen: &[bool],
    ) -> Result<Self, SaddleError> {
        let pes = InternalPes::new(x, masses, chart)?.with_frozen(frozen)?;
        let n_free = pes.n_int().max(1);
        let geom = SellaGeom::Chart(pes.chart().clone());
        let delta = config.delta * n_free as f64;
        Ok(Self {
            pes: SellaPes::Internal(pes),
            config,
            geom,
            delta,
            rho: 1.0,
            restarts: 0,
            last_rebuild: None,
        })
    }

    /// QN in automatic internals: bonds, angles, dihedrals and dummy
    /// atoms found from the geometry (see [`crate::InternalTopology`]).
    ///
    /// The chart is rebuilt at the accepted geometry when it goes
    /// singular or a bend nears linear; the Hessian is carried across and
    /// the trust radius restarts.
    pub fn on_auto_internal(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        elements: &[u8],
        cell: Option<&crate::mic::Cell>,
        topology: &crate::TopologyConfig,
    ) -> Result<Self, SaddleError> {
        Self::on_auto_internal_frozen(config, x, masses, elements, cell, &[], topology)
    }

    /// QN in automatic active-region internals with frozen real atoms held
    /// fixed in topology construction, Jacobians, force gate, and moves.
    pub fn on_auto_internal_frozen(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        elements: &[u8],
        cell: Option<&crate::mic::Cell>,
        frozen: &[bool],
        topology: &crate::TopologyConfig,
    ) -> Result<Self, SaddleError> {
        let pes = InternalPes::auto_frozen(x, masses, elements, cell, frozen, topology)?;
        let n_free = pes.n_int().max(1);
        let geom = SellaGeom::Chart(pes.chart().clone());
        let delta = config.delta * n_free as f64;
        Ok(Self {
            pes: SellaPes::Internal(pes),
            config,
            geom,
            delta,
            rho: 1.0,
            restarts: 0,
            last_rebuild: None,
        })
    }

    /// How many times an automatic internals chart has been rebuilt.
    pub fn topology_restarts(&self) -> usize {
        self.restarts
    }

    /// The most recent rebuild of an automatic internals chart.
    pub fn last_rebuild(&self) -> Option<&crate::RebuildReport> {
        self.last_rebuild.as_ref()
    }

    /// Rebuild an automatic chart that has gone stale, before the
    /// gradient is read in it, and start the trust radius over.
    fn refresh_topology(&mut self) -> Result<(), SaddleError> {
        let report = match &mut self.pes {
            SellaPes::Internal(p) => p.rebuild_if_stale()?,
            SellaPes::Cartesian(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => None,
        };
        if let Some(report) = report {
            if let SellaPes::Internal(p) = &self.pes {
                self.geom = SellaGeom::Chart(p.chart().clone());
                self.delta = self.config.delta * p.n_int().max(1) as f64;
            }
            self.rho = 1.0;
            self.restarts += 1;
            self.last_rebuild = Some(report);
        }
        Ok(())
    }

    /// QN in internals with Sella dummy 3-vectors on the Wilson frame.
    pub fn on_internal_dummies(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        chart: Constraints,
        dummies: Array1<f64>,
    ) -> Result<Self, SaddleError> {
        let pes = crate::InternalPes::with_dummies(x, masses, chart, dummies)?;
        let n_free = pes.n_int().max(1);
        let geom = SellaGeom::Chart(pes.chart().clone());
        let delta = config.delta * n_free as f64;
        Ok(Self {
            pes: SellaPes::Internal(pes),
            config,
            geom,
            delta,
            rho: 1.0,
            restarts: 0,
            last_rebuild: None,
        })
    }

    /// QN in packed `[x_cart; cell_params]` (Sella `CellCartesianPES`).
    ///
    /// Cell DOF are the mask-true lattice entries. The force gate
    /// still reads the Cartesian gradient. `at_minimum` also requires
    /// the packed lattice block to lie inside `force_tol`.
    pub fn on_cell(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        cell: crate::mic::Cell,
        mask: [bool; 9],
    ) -> Result<Self, SaddleError> {
        let mut pes = CellCartesianPes::new(x, masses, cell)?;
        pes.set_mask(mask);
        let n_free = pes.packed_len().max(1);
        let delta = config.delta * n_free as f64;
        Ok(Self {
            pes: SellaPes::Cell(pes),
            config,
            geom: SellaGeom::Kind(rgmin::ManifoldKind::Euclidean),
            delta,
            rho: 1.0,
            restarts: 0,
            last_rebuild: None,
        })
    }

    /// QN on the Sella log-deformation cell chart.
    pub fn on_cell_log(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        cell: crate::mic::Cell,
        mask: [bool; 9],
    ) -> Result<Self, SaddleError> {
        let mut pes = CellCartesianPes::new(x, masses, cell)?;
        pes.set_mask(mask);
        pes.set_chart(crate::CellChart::LogDeform);
        let n_free = pes.packed_len().max(1);
        let delta = config.delta * n_free as f64;
        Ok(Self {
            pes: SellaPes::Cell(pes),
            config,
            geom: SellaGeom::Kind(rgmin::ManifoldKind::Euclidean),
            delta,
            rho: 1.0,
            restarts: 0,
            last_rebuild: None,
        })
    }

    /// QN in packed `[q_int; cell_params]` (Sella `CellInternalPES`).
    pub fn on_cell_internal(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        chart: Constraints,
        cell: crate::mic::Cell,
        mask: [bool; 9],
    ) -> Result<Self, SaddleError> {
        let mut pes = CellInternalPes::new(x, masses, chart, cell)?;
        pes.set_mask(mask);
        let n_free = pes.packed_len().max(1);
        let geom = SellaGeom::Chart(pes.internals().chart().clone());
        let delta = config.delta * n_free as f64;
        Ok(Self {
            pes: SellaPes::CellInternal(pes),
            config,
            geom,
            delta,
            rho: 1.0,
            restarts: 0,
            last_rebuild: None,
        })
    }

    /// QN on packed `[q_int; L]` (Sella `CellInternalPES` log chart).
    pub fn on_cell_internal_log(
        config: SellaMinConfig,
        x: Array1<f64>,
        masses: Array1<f64>,
        chart: Constraints,
        cell: crate::mic::Cell,
        mask: [bool; 9],
    ) -> Result<Self, SaddleError> {
        let mut pes = CellInternalPes::new(x, masses, chart, cell)?;
        pes.set_mask(mask);
        pes.set_chart(crate::CellChart::LogDeform);
        let n_free = pes.packed_len().max(1);
        let geom = SellaGeom::Chart(pes.internals().chart().clone());
        let delta = config.delta * n_free as f64;
        Ok(Self {
            pes: SellaPes::CellInternal(pes),
            config,
            geom,
            delta,
            rho: 1.0,
            restarts: 0,
            last_rebuild: None,
        })
    }

    /// Active manifold or equality-constraint geometry of the session.
    pub fn geom(&self) -> &SellaGeom {
        &self.geom
    }

    /// Sella Hessian update (Cartesian or internals, matching the PES).
    pub fn set_update(&mut self, update: crate::HessUpdate) {
        self.pes.set_update(update);
    }

    /// Restricted increment. RAS clips per-atom Cartesian steps.
    /// MaxInternalStep clips internals. TrustRegion is `||s||`.
    pub fn set_restricted(&mut self, kind: crate::RestrictedKind) {
        self.config.restricted = kind;
    }

    /// Switch the cell chart. No-op on a non-cell session.
    ///
    /// The quasi-Newton Hessian, `rho`, and trust radius restart. The
    /// previous chart's curvature is not a Hessian in the new coordinates.
    pub fn set_cell_chart(&mut self, kind: crate::CellChart) {
        let switched = match &mut self.pes {
            SellaPes::Cell(p) => {
                p.set_chart(kind);
                true
            }
            SellaPes::CellInternal(p) => {
                p.set_chart(kind);
                true
            }
            SellaPes::Cartesian(_) | SellaPes::Internal(_) => false,
        };
        if switched {
            self.restart_qn_state();
        }
    }

    /// Cartesian coordinates, length 3N, in the host's length unit.
    pub fn position(&self) -> ndarray::ArrayView1<'_, f64> {
        self.pes.position()
    }

    /// Internals PES when the session was built with [`Self::on_internal`].
    pub fn internal_pes(&self) -> Option<&InternalPes> {
        self.pes.internal()
    }

    /// Cell PES when the session was built with [`Self::on_cell`].
    pub fn cell_pes(&self) -> Option<&CellCartesianPes> {
        self.pes.cell()
    }

    /// Cell+internals PES when the session was built with [`Self::on_cell_internal`].
    pub fn cell_internal_pes(&self) -> Option<&CellInternalPes> {
        self.pes.cell_internal()
    }

    /// Niggli-reduce a cell session. Cartesian and internals sessions
    /// return `Ok(false)`. A reduction restarts the quasi-Newton state:
    /// the lattice basis under the stored Hessian has changed.
    pub fn maybe_niggli_reduce(&mut self, angle_threshold: f64) -> Result<bool, SaddleError> {
        let reduced = match &mut self.pes {
            SellaPes::Cell(p) => p.maybe_niggli_reduce(angle_threshold)?,
            SellaPes::CellInternal(p) => p.maybe_niggli_reduce(angle_threshold)?,
            SellaPes::Cartesian(_) | SellaPes::Internal(_) => false,
        };
        if reduced {
            self.restart_qn_state();
        }
        Ok(reduced)
    }

    /// Living Sella trust radius.
    pub fn delta(&self) -> f64 {
        self.delta
    }

    /// Last accepted `df_actual / df_pred`. `1` when the model is mute.
    pub fn rho(&self) -> f64 {
        self.rho
    }

    /// Reset the quasi-Newton Hessian, trust radius `delta`, and model ratio `rho` at a surface-epoch boundary.
    pub fn reset(&mut self) {
        self.restart_qn_state();
    }

    fn restart_qn_state(&mut self) {
        self.pes.reset();
        let n_free = match &self.pes {
            SellaPes::Internal(p) => p.n_int().max(1),
            SellaPes::Cell(p) => p.packed_len().max(1),
            SellaPes::CellInternal(p) => p.packed_len().max(1),
            SellaPes::Cartesian(_) => self.geom.n_free(self.pes.position().len()),
        };
        self.delta = self.config.delta * n_free as f64;
        self.rho = 1.0;
    }

    /// Advance one restricted quasi-Newton minimization step on `surface`.
    pub fn step<S: PointSurface>(&mut self, surface: &S) -> Result<SellaMinReport, SaddleError> {
        match &self.pes {
            SellaPes::Internal(_) => self.step_internal(surface),
            SellaPes::Cell(_) => self.step_cell(surface),
            SellaPes::CellInternal(_) => self.step_cell_internal(surface),
            SellaPes::Cartesian(_) => self.step_cartesian(surface),
        }
    }

    fn step_cartesian<S: PointSurface>(
        &mut self,
        surface: &S,
    ) -> Result<SellaMinReport, SaddleError> {
        let pes = match &mut self.pes {
            SellaPes::Cartesian(p) => p,
            SellaPes::Internal(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => unreachable!(),
        };
        let x = pes.position().to_owned();
        let (energy, g) = surface.eval(x.view())?;
        if !g.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("sella gradient"));
        }
        let g_r = self.geom.egrad2rgrad(&x, &g);
        let vg = Vector::from_host(g_r.clone());
        let max_force = self.config.force_gate.value(g_r.view());
        if max_force <= self.config.force_tol {
            return Ok(SellaMinReport {
                energy,
                max_force,
                at_minimum: true,
                rho: self.rho,
                delta: self.delta,
            });
        }
        let u = self.geom.ufree(&x);
        let g_free = crate::geom::u_t_vec(&u, &g_r);
        let h_free = crate::geom::u_t_h_u(&u, pes.hessian().hessian());
        let (evals, evecs) = crate::exact_eigh(h_free.view())?;
        let s_free = self
            .config
            .restricted
            .qn_step(&evals, &evecs, &g_free, 0, self.delta);
        let mut s = crate::geom::u_vec(&u, &s_free);
        s = self.geom.project(&x, &s);
        s = self.config.restricted.clip_cartesian(&s, self.delta)?;
        // Per-atom clipping is not a tangent map. Project back onto
        // ker(J), then restore the RAS cap by a uniform scale (the
        // tangent space is linear, so the scale stays feasible).
        s = self.geom.project(&x, &s);
        if self.config.restricted == crate::RestrictedKind::RestrictedAtomicStep {
            let m = self.config.restricted.step_magnitude(&s);
            if m.is_finite() && m > self.delta && m > 0.0 {
                let scale = self.delta / m;
                s.mapv_inplace(|v| v * scale);
            }
        }
        let vs = Vector::from_host(s.clone());
        let x1 = self.geom.retract(&x, &s);
        let s1 = self.geom.transport(&x, &x1, &s);
        if !s1.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("sella transport"));
        }
        let mut d = x1;
        axpy(-1.0, x.view(), &mut d);
        let e0 = energy;
        let hs = pes.hessian().hessian().dot(&s);
        let pred = vdot(&vg, &vs) + 0.5 * dot(s.view(), hs.view());
        // The transport check above returns before any kick. Reject a
        // non-finite model prediction the same way: the kick would
        // already have moved the point and written the secant pair.
        if !pred.is_finite() {
            return Err(SaddleError::NonFinite("sella prediction"));
        }
        let (energy, g1) = pes.kick(surface, d.view())?;
        if !energy.is_finite() || !g1.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("sella gradient"));
        }
        let x_new = pes.position().to_owned();
        let g1_r = self.geom.egrad2rgrad(&x_new, &g1);
        let max_force = self.config.force_gate.value(g1_r.view());
        (self.rho, self.delta) = accepted_trust(
            self.delta,
            pred,
            energy - e0,
            self.config.restricted.step_magnitude(&s),
            &self.config.schedule(),
        );
        Ok(SellaMinReport {
            energy,
            max_force,
            at_minimum: max_force <= self.config.force_tol,
            rho: self.rho,
            delta: self.delta,
        })
    }

    fn step_internal<S: PointSurface>(
        &mut self,
        surface: &S,
    ) -> Result<SellaMinReport, SaddleError> {
        self.refresh_topology()?;
        let pes = match &mut self.pes {
            SellaPes::Internal(p) => p,
            SellaPes::Cartesian(_) | SellaPes::Cell(_) | SellaPes::CellInternal(_) => {
                unreachable!()
            }
        };
        let x = pes.position().to_owned();
        let (energy, g) = surface.eval(x.view())?;
        if !g.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("sella gradient"));
        }
        let max_force = self
            .config
            .force_gate
            .value(pes.mask_gradient(g.view()).view());
        if max_force <= self.config.force_tol {
            return Ok(SellaMinReport {
                energy,
                max_force,
                at_minimum: true,
                rho: self.rho,
                delta: self.delta,
            });
        }
        self.config.restricted.refuse_internal()?;
        let g_int = pes.internals_grad(g.view())?;
        if !g_int.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("sella prediction"));
        }
        let vg = Vector::from_host(g_int.clone());
        let j_act = pes.active_jacobian()?;
        let wilson = crate::topology::Wilson::new(&j_act, pes.sv_tol())?;
        let nred = wilson.rank();
        let h = pes.hessian().hessian();
        let mut s = if nred == 0 {
            Array1::zeros(g_int.len())
        } else if nred < h.nrows() {
            let u = wilson.range_basis();
            let g_red = crate::geom::u_t_vec(&u, &g_int);
            let h_red = crate::geom::u_t_h_u(&u, h);
            let (evals, evecs) = crate::exact_eigh(h_red.view())?;
            let s_red = qn_restricted(&evals, &evecs, &g_red, 0, self.delta);
            u.dot(&s_red)
        } else {
            let (evals, evecs) = crate::exact_eigh(h.view())?;
            qn_restricted(&evals, &evecs, &g_int, 0, self.delta)
        };
        if self.config.restricted == crate::RestrictedKind::MaxInternalStep {
            let w = crate::restricted::weights_for_equalities(pes.chart());
            s = crate::mis_clip(&s, &w, self.delta);
        }
        let sn = vnrm2(&Vector::from_host(s.clone()));
        if sn > self.delta && sn > 0.0 {
            s.mapv_inplace(|v| v * (self.delta / sn));
        }
        let vs = Vector::from_host(s.clone());
        let e0 = energy;
        let hs = h.dot(&s);
        let pred = vdot(&vg, &vs) + 0.5 * dot(s.view(), hs.view());
        // Reject a non-finite model prediction before the kick. The kick
        // would already have moved the point and written the secant pair.
        if !pred.is_finite() {
            return Err(SaddleError::NonFinite("sella prediction"));
        }
        let (energy, g1) = pes.kick(surface, s.view())?;
        if !energy.is_finite() || !g1.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("sella gradient"));
        }
        let max_force = self
            .config
            .force_gate
            .value(pes.mask_gradient(g1.view()).view());
        (self.rho, self.delta) = accepted_trust(
            self.delta,
            pred,
            energy - e0,
            self.config.restricted.step_magnitude(&s),
            &self.config.schedule(),
        );
        Ok(SellaMinReport {
            energy,
            max_force,
            at_minimum: max_force <= self.config.force_tol,
            rho: self.rho,
            delta: self.delta,
        })
    }

    fn step_cell<S: PointSurface>(&mut self, surface: &S) -> Result<SellaMinReport, SaddleError> {
        let pes = match &mut self.pes {
            SellaPes::Cell(p) => p,
            SellaPes::Cartesian(_) | SellaPes::Internal(_) | SellaPes::CellInternal(_) => {
                unreachable!()
            }
        };
        let x = pes.position().to_owned();
        let n = x.len();
        let c9 = pes.cell9();
        let (energy, g) = surface.eval_in_cell(x.view(), &c9)?;
        if !g.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("sella gradient"));
        }
        let max_force = self.config.force_gate.value(g.view());
        let g_p = pes.packed_grad(surface, g.view())?;
        if !g_p.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("sella prediction"));
        }
        if max_force <= self.config.force_tol && lattice_block_ok(&g_p, n, self.config.force_tol) {
            return Ok(SellaMinReport {
                energy,
                max_force,
                at_minimum: true,
                rho: self.rho,
                delta: self.delta,
            });
        }
        let vg = Vector::from_host(g_p.clone());
        let h = pes.hessian().hessian();
        let (evals, evecs) = crate::exact_eigh(h.view())?;
        let mut s = self
            .config
            .restricted
            .qn_step(&evals, &evecs, &g_p, 0, self.delta);
        if s.len() < n {
            return Err(SaddleError::Shape(
                "packed step shorter than Cartesian positions".into(),
            ));
        }
        if self.config.restricted == crate::RestrictedKind::RestrictedAtomicStep {
            let mut sc = s.slice(s![..n]).to_owned();
            sc = self.config.restricted.clip_cartesian(&sc, self.delta)?;
            for i in 0..n {
                s[i] = sc[i];
            }
            let cn = vnrm2(&Vector::from_host(s.slice(s![n..]).to_owned()));
            if cn > self.delta && cn > 0.0 {
                let scale = self.delta / cn;
                for i in n..s.len() {
                    s[i] *= scale;
                }
            }
        } else {
            s = self.config.restricted.clip_cartesian(&s, self.delta)?;
        }
        let vs = Vector::from_host(s.clone());
        let e0 = energy;
        let hs = h.dot(&s);
        let pred = vdot(&vg, &vs) + 0.5 * dot(s.view(), hs.view());
        // Reject a non-finite model prediction before the kick. The kick
        // would already have moved the point and written the secant pair.
        if !pred.is_finite() {
            return Err(SaddleError::NonFinite("sella prediction"));
        }
        let (energy, g1p) = pes.kick_packed(surface, s.view())?;
        if g1p.len() < n {
            return Err(SaddleError::Shape(
                "packed gradient shorter than Cartesian positions".into(),
            ));
        }
        if !energy.is_finite() || !g1p.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("sella gradient"));
        }
        let g1_cart = g1p.slice(s![..n]).to_owned();
        let max_force = self.config.force_gate.value(g1_cart.view());
        let stationary =
            max_force <= self.config.force_tol && lattice_block_ok(&g1p, n, self.config.force_tol);
        (self.rho, self.delta) = accepted_trust(
            self.delta,
            pred,
            energy - e0,
            self.config.restricted.step_magnitude(&s),
            &self.config.schedule(),
        );
        Ok(SellaMinReport {
            energy,
            max_force,
            at_minimum: stationary,
            rho: self.rho,
            delta: self.delta,
        })
    }

    fn step_cell_internal<S: PointSurface>(
        &mut self,
        surface: &S,
    ) -> Result<SellaMinReport, SaddleError> {
        let pes = match &mut self.pes {
            SellaPes::CellInternal(p) => p,
            _ => unreachable!(),
        };
        let x = pes.position().to_owned();
        let c9 = pes.cell9();
        let (energy, g) = surface.eval_in_cell(x.view(), &c9)?;
        if !g.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("sella gradient"));
        }
        let max_force = self.config.force_gate.value(g.view());
        let nint = pes.internals().n_int();
        let g_p = pes.packed_grad(surface, g.view())?;
        if !g_p.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("sella prediction"));
        }
        if max_force <= self.config.force_tol && lattice_block_ok(&g_p, nint, self.config.force_tol)
        {
            return Ok(SellaMinReport {
                energy,
                max_force,
                at_minimum: true,
                rho: self.rho,
                delta: self.delta,
            });
        }
        self.config.restricted.refuse_internal()?;
        let vg = Vector::from_host(g_p.clone());
        let h = pes.hessian().hessian();
        let (evals, evecs) = crate::exact_eigh(h.view())?;
        let mut s = qn_restricted(&evals, &evecs, &g_p, 0, self.delta);
        if self.config.restricted == crate::RestrictedKind::MaxInternalStep {
            // Clip internals block only.
            let nint = pes.internals().n_int();
            let w = crate::restricted::weights_for_equalities(pes.internals().chart());
            let dq = s.slice(s![..nint]).to_owned();
            let clipped = crate::mis_clip(&dq, &w, self.delta);
            for i in 0..nint {
                s[i] = clipped[i];
            }
        }
        let sn = vnrm2(&Vector::from_host(s.clone()));
        if sn > self.delta && sn > 0.0 {
            s.mapv_inplace(|v| v * (self.delta / sn));
        }
        let vs = Vector::from_host(s.clone());
        let e0 = energy;
        let hs = h.dot(&s);
        let pred = vdot(&vg, &vs) + 0.5 * dot(s.view(), hs.view());
        // Reject a non-finite model prediction before the kick. The kick
        // would already have moved the point and written the secant pair.
        if !pred.is_finite() {
            return Err(SaddleError::NonFinite("sella prediction"));
        }
        let (energy, g1p) = pes.kick_packed(surface, s.view())?;
        let (_, g1) = surface.eval_in_cell(pes.position(), &pes.cell9())?;
        if !energy.is_finite()
            || !g1.iter().all(|v| v.is_finite())
            || !g1p.iter().all(|v| v.is_finite())
        {
            return Err(SaddleError::NonFinite("sella gradient"));
        }
        let max_force = self.config.force_gate.value(g1.view());
        let stationary = max_force <= self.config.force_tol
            && lattice_block_ok(&g1p, nint, self.config.force_tol);
        (self.rho, self.delta) = accepted_trust(
            self.delta,
            pred,
            energy - e0,
            self.config.restricted.step_magnitude(&s),
            &self.config.schedule(),
        );
        Ok(SellaMinReport {
            energy,
            max_force,
            at_minimum: stationary,
            rho: self.rho,
            delta: self.delta,
        })
    }

    /// Step up to `max_steps` iterations, stopping early once [`SellaMinReport::at_minimum`] holds.
    pub fn run<S: PointSurface>(
        &mut self,
        surface: &S,
        max_steps: usize,
    ) -> Result<SellaMinReport, SaddleError> {
        let mut report = self.step(surface)?;
        let mut n = 1;
        while !report.at_minimum && n < max_steps {
            report = self.step(surface)?;
            n += 1;
        }
        Ok(report)
    }
}

/// Packed lattice derivatives (the tail after `prefix`) are stationary.
fn lattice_block_ok(g: &Array1<f64>, prefix: usize, tol: f64) -> bool {
    g.iter().skip(prefix).all(|v| v.abs() <= tol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::update_trust;
    use crate::minmode::PointSurface;
    use ndarray::{Array1, ArrayView1};
    use rgmin::ManifoldKind;
    use rgmin::vecops::nrm2;

    struct Well;
    impl PointSurface for Well {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let t = x[0];
            let mut g = Array1::zeros(x.len());
            g[0] = 4.0 * t * (t * t - 1.0);
            Ok(((t * t - 1.0).powi(2), g))
        }
    }

    fn com(x: ArrayView1<f64>) -> [f64; 3] {
        let nat = x.len() / 3;
        let mut c = [0.0; 3];
        for i in 0..nat {
            c[0] += x[3 * i];
            c[1] += x[3 * i + 1];
            c[2] += x[3 * i + 2];
        }
        let n = nat as f64;
        [c[0] / n, c[1] / n, c[2] / n]
    }

    #[test]
    fn qn_trust_reaches_the_well() {
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let mut sess = SellaMinSession::new(
            SellaMinConfig::default()
                .with_delta(0.2)
                .with_force_tol(0.05),
            x,
            Array1::from(vec![1.0, 1.0]),
        )
        .unwrap();
        let report = sess.run(&Well, 40).unwrap();
        assert!(report.at_minimum, "force {}", report.max_force);
        assert!((sess.position()[0].abs() - 1.0).abs() < 0.25);
        assert!(report.rho.is_finite());
        assert!(report.delta > 0.0);
    }

    #[test]
    fn ras_session_step_differs_from_trust_region() {
        let mut x = Array1::zeros(9);
        x[0] = 0.2;
        x[4] = 1.0;
        x[8] = 1.0;
        let masses = Array1::from(vec![1.0, 1.0, 1.0]);
        let mut tr = SellaMinSession::new(
            SellaMinConfig::default()
                .with_delta(0.01)
                .with_restricted(crate::RestrictedKind::TrustRegion),
            x.clone(),
            masses.clone(),
        )
        .unwrap();
        let mut ras = SellaMinSession::new(
            SellaMinConfig::default()
                .with_delta(0.01)
                .with_restricted(crate::RestrictedKind::RestrictedAtomicStep),
            x,
            masses,
        )
        .unwrap();
        let r_tr = tr.step(&Well).unwrap();
        let r_ras = ras.step(&Well).unwrap();
        assert!(r_tr.energy.is_finite());
        assert!(r_ras.energy.is_finite());
        let dx = nrm2((&ras.position().to_owned() - &tr.position().to_owned()).view());
        assert!(
            dx > 1e-8,
            "RAS session step matched TrustRegion: dx={dx} x_tr={:?} x_ras={:?}",
            tr.position(),
            ras.position()
        );
    }

    struct Flat;
    impl PointSurface for Flat {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let mut g = Array1::zeros(x.len());
            g[0] = 4.0;
            g[3] = -2.0;
            Ok((0.0, g))
        }
    }

    /// Constant energy and a nonzero model decrease give rho = 0.
    struct FlatForce;
    impl PointSurface for FlatForce {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let mut g = Array1::zeros(x.len());
            for i in 0..(x.len() / 3) {
                g[3 * i] = -4.0;
            }
            Ok((1000.0, g))
        }
    }

    #[test]
    fn ras_session_bad_rho_shrinks_from_cons() {
        let mut x = Array1::zeros(9);
        x[0] = 0.2;
        x[4] = 1.0;
        x[8] = 1.0;
        let mut sess = SellaMinSession::new(
            SellaMinConfig::default()
                .with_delta(0.05)
                .with_restricted(crate::RestrictedKind::RestrictedAtomicStep),
            x,
            Array1::from(vec![1.0, 1.0, 1.0]),
        )
        .unwrap();
        let d0 = sess.delta();
        let report = sess.step(&Flat).unwrap();
        assert!(
            report.rho.abs() < 1.0 / 100.0,
            "expected a rejected model: rho={}",
            report.rho
        );
        assert!(
            report.delta < d0,
            "RAS bad-rho must shrink from cons, not grow: d0={d0} d1={} rho={}",
            report.delta,
            report.rho
        );
        assert!(report.delta <= d0 * 0.90 + 1e-12);
    }

    #[test]
    fn ras_session_trust_shrinks_from_cons_not_euclidean() {
        let x = Array1::zeros(9);
        let masses = Array1::from(vec![1.0, 1.0, 1.0]);
        let mut sess = SellaMinSession::on(
            SellaMinConfig::default()
                .with_delta(0.1 / 9.0)
                .with_restricted(crate::RestrictedKind::RestrictedAtomicStep)
                .with_force_tol(1e-12),
            x,
            masses,
            SellaGeom::Kind(ManifoldKind::Euclidean),
        )
        .unwrap();
        let delta0 = sess.delta();
        assert!((delta0 - 0.1).abs() < 1e-14, "delta0={delta0}");
        let report = sess.step(&FlatForce).unwrap();
        assert!(
            report.rho.abs() < 0.1,
            "need a rejected step: rho={}",
            report.rho
        );
        let bound = Array1::from(vec![0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0]);
        let eucl = nrm2(bound.view());
        let sch = sess.config.schedule();
        let grown = update_trust(delta0, report.rho, eucl, &sch);
        assert!(grown > delta0, "euclidean smag must grow: {grown}");
        assert!(
            report.delta < delta0,
            "RAS trust grew from cons: {} from {delta0} rho={}",
            report.delta,
            report.rho
        );
        assert!(
            (report.delta - delta0 * sch.sigma_dec).abs() < 1e-12,
            "delta={} expected {}",
            report.delta,
            delta0 * sch.sigma_dec
        );
    }

    #[test]
    fn ras_step_stays_on_the_rigid_quotient() {
        let mut x = Array1::zeros(9);
        x[0] = 0.2;
        x[4] = 1.0;
        x[8] = 1.0;
        let mut sess = SellaMinSession::new(
            SellaMinConfig::default().with_restricted(crate::RestrictedKind::RestrictedAtomicStep),
            x,
            Array1::from(vec![1.0, 1.0, 1.0]),
        )
        .unwrap();
        let x0 = sess.position().to_owned();
        let c0 = com(x0.view());
        let report = sess.step(&Well).unwrap();
        assert!(report.energy.is_finite());
        let x1 = sess.position().to_owned();
        let c1 = com(x1.view());
        assert!(
            (c0[0] - c1[0]).abs() < 1e-10
                && (c0[1] - c1[1]).abs() < 1e-10
                && (c0[2] - c1[2]).abs() < 1e-10,
            "COM drifted {c0:?} -> {c1:?}"
        );
        let d = &x1 - &x0;
        let d_h = ManifoldKind::RigidQuotient.project(&x0, &d);
        let err = nrm2((&d - &d_h).view());
        assert!(err < 1e-10, "step left the horizontal space: {err}");
    }

    #[test]
    fn qn_step_stays_on_the_rigid_quotient() {
        let mut x = Array1::zeros(9);
        x[0] = 0.2;
        x[4] = 1.0;
        x[8] = 1.0;
        let mut sess = SellaMinSession::new(
            SellaMinConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0, 1.0]),
        )
        .unwrap();
        let x0 = sess.position().to_owned();
        let c0 = com(x0.view());
        let report = sess.step(&Well).unwrap();
        assert!(report.energy.is_finite());
        let x1 = sess.position().to_owned();
        let c1 = com(x1.view());
        assert!(
            (c0[0] - c1[0]).abs() < 1e-10
                && (c0[1] - c1[1]).abs() < 1e-10
                && (c0[2] - c1[2]).abs() < 1e-10,
            "COM drifted {c0:?} -> {c1:?}"
        );
        let d = &x1 - &x0;
        let d_h = ManifoldKind::RigidQuotient.project(&x0, &d);
        let err = nrm2((&d - &d_h).view());
        assert!(err < 1e-10, "step left the horizontal space: {err}");
        let v = ManifoldKind::RigidQuotient.project(&x0, &Array1::from_elem(9, 0.1));
        let vt = ManifoldKind::RigidQuotient.transport(&x0, &x1, &v);
        let vt_h = ManifoldKind::RigidQuotient.project(&x1, &vt);
        assert!(nrm2((&vt - &vt_h).view()) < 1e-10);
    }

    #[test]
    fn qn_trust_reaches_the_well_with_unequal_masses() {
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let mut sess = SellaMinSession::new(
            SellaMinConfig::default()
                .with_delta(0.2)
                .with_force_tol(0.05),
            x,
            Array1::from(vec![1.0, 16.0]),
        )
        .unwrap();
        let report = sess.run(&Well, 40).unwrap();
        assert!(report.at_minimum, "force {}", report.max_force);
        assert!((sess.position()[0].abs() - 1.0).abs() < 0.25);
    }

    #[test]
    fn trust_radius_starts_at_delta0_times_n_free() {
        let x = Array1::zeros(9);
        let sess = SellaMinSession::new(
            SellaMinConfig::default().with_delta(0.1),
            x,
            Array1::from(vec![1.0, 1.0, 1.0]),
        )
        .unwrap();
        assert!((sess.delta() - 0.3).abs() < 1e-14, "delta={}", sess.delta());
    }

    #[test]
    fn atom_fmax_is_the_largest_per_atom_norm() {
        let mut g = Array1::zeros(6);
        g[0] = 0.0008;
        g[1] = 0.0008;
        g[2] = 0.0008;
        let n = crate::ForceGate::MaxForceOnAtom.value(g.view());
        assert!(n > 1e-3, "component inf-norm would pass 1e-3; atom |F|={n}");
        assert!((n - (3.0_f64 * 0.0008 * 0.0008).sqrt()).abs() < 1e-14);
        let linf = crate::ForceGate::LinfNorm.value(g.view());
        assert!(linf < 1e-3);
    }

    #[test]
    fn update_trust_shrinks_on_a_bad_rho() {
        let cfg = SellaMinConfig::default();
        let shrunk = update_trust(0.2, 0.0, 0.2, &cfg.schedule());
        assert!(shrunk < 0.2, "bad rho must shrink: {shrunk}");
        assert!((shrunk - 0.2 * cfg.sigma_dec).abs() < 1e-14);
        let grown = update_trust(0.2, 1.0, 0.2, &cfg.schedule());
        assert!(grown > 0.2, "good rho must grow: {grown}");
        assert!((grown - cfg.sigma_inc * 0.2).abs() < 1e-14);
    }

    #[test]
    fn internals_qn_reaches_the_well() {
        use crate::internal::{CartAxis, Translation};
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let mut chart = Constraints::new(2).unwrap();
        chart
            .fix_translation(
                Translation::all(2, CartAxis::X).unwrap(),
                x.view(),
                Some(0.0),
            )
            .unwrap();
        let mut sess = SellaMinSession::on_internal(
            SellaMinConfig::default()
                .with_delta(0.2)
                .with_force_tol(0.05),
            x,
            Array1::from(vec![1.0, 1.0]),
            chart,
        )
        .unwrap();
        assert!(sess.internal_pes().is_some());
        assert!((sess.delta() - 0.2).abs() < 1e-14);
        let report = sess.run(&Well, 40).unwrap();
        assert!(report.at_minimum, "force {}", report.max_force);
        assert!((sess.position()[0].abs() - 1.0).abs() < 0.35);
    }

    struct CellQuad;
    impl PointSurface for CellQuad {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let mut g = Array1::zeros(x.len());
            g[0] = 2.0 * x[0];
            Ok((x[0] * x[0], g))
        }
        fn eval_in_cell(
            &self,
            x: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<(f64, Array1<f64>), SaddleError> {
            let (e, g) = self.eval(x)?;
            Ok((e + (cell[0] - 2.0) * (cell[0] - 2.0), g))
        }
        fn cell_grad(
            &self,
            _x: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<Option<[f64; 9]>, SaddleError> {
            let mut g = [0.0; 9];
            g[0] = 2.0 * (cell[0] - 2.0);
            Ok(Some(g))
        }
    }

    #[test]
    fn cartesian_niggli_is_a_noop() {
        let mut sess = SellaMinSession::new(
            SellaMinConfig::default(),
            Array1::zeros(6),
            Array1::from(vec![1.0, 1.0]),
        )
        .unwrap();
        assert!(!sess.maybe_niggli_reduce(20.0).unwrap());
    }

    #[test]
    fn cell_qn_moves_the_lattice() {
        let mut x = Array1::zeros(6);
        x[0] = 0.3;
        let cell = crate::mic::Cell::ortho(3.0, 3.0, 3.0).unwrap();
        let mut mask = [false; 9];
        mask[0] = true;
        let mut sess = SellaMinSession::on_cell(
            SellaMinConfig::default()
                .with_delta(0.2)
                .with_force_tol(0.05),
            x,
            Array1::from(vec![1.0, 1.0]),
            cell,
            mask,
        )
        .unwrap();
        assert!(sess.cell_pes().is_some());
        assert_eq!(sess.cell_pes().unwrap().n_cell_dof(), 1);
        let a00 = sess.cell_pes().unwrap().cell9()[0];
        assert!((a00 - 3.0).abs() < 1e-12);
        let _ = sess.run(&CellQuad, 30).unwrap();
        let a00 = sess.cell_pes().unwrap().cell9()[0];
        assert!(
            (a00 - 2.0).abs() < 0.35,
            "lattice a00 should walk toward 2, got {a00}"
        );
    }

    #[test]
    fn cell_qn_relaxes_lattice_when_cartesian_force_is_zero() {
        let x = Array1::zeros(6);
        let cell = crate::mic::Cell::ortho(3.0, 3.0, 3.0).unwrap();
        let mut mask = [false; 9];
        mask[0] = true;
        let mut sess = SellaMinSession::on_cell(
            SellaMinConfig::default()
                .with_delta(0.2)
                .with_force_tol(0.05),
            x,
            Array1::from(vec![1.0, 1.0]),
            cell,
            mask,
        )
        .unwrap();
        let report = sess.step(&CellQuad).unwrap();
        assert!(
            !report.at_minimum,
            "cell stress must keep the step alive, max_force={}",
            report.max_force
        );
        let a00 = sess.cell_pes().unwrap().cell9()[0];
        assert!(
            (a00 - 3.0).abs() > 1e-6,
            "lattice did not move from the Cartesian minimum, a00={a00}"
        );
    }

    #[test]
    fn log_cell_qn_moves_the_lattice() {
        let mut x = Array1::zeros(6);
        x[0] = 0.3;
        let cell = crate::mic::Cell::ortho(3.0, 3.0, 3.0).unwrap();
        let mut mask = [false; 9];
        mask[0] = true;
        let mut sess = SellaMinSession::on_cell_log(
            SellaMinConfig::default()
                .with_delta(0.2)
                .with_force_tol(0.05),
            x,
            Array1::from(vec![1.0, 1.0]),
            cell,
            mask,
        )
        .unwrap();
        assert_eq!(
            sess.cell_pes().unwrap().chart(),
            crate::CellChart::LogDeform
        );
        let _ = sess.run(&CellQuad, 40).unwrap();
        let a00 = sess.cell_pes().unwrap().cell9()[0];
        assert!(
            (a00 - 2.0).abs() < 0.5,
            "log-cell a00 should walk toward 2, got {a00}"
        );
    }

    #[test]
    fn cell_internal_qn_is_finite() {
        use crate::internal::{CartAxis, Translation};
        let mut x = Array1::zeros(6);
        x[0] = 0.3;
        let mut chart = Constraints::new(2).unwrap();
        chart
            .fix_translation(
                Translation::all(2, CartAxis::X).unwrap(),
                x.view(),
                Some(0.0),
            )
            .unwrap();
        let cell = crate::mic::Cell::ortho(3.0, 3.0, 3.0).unwrap();
        let mut mask = [false; 9];
        mask[0] = true;
        let mut sess = SellaMinSession::on_cell_internal(
            SellaMinConfig::default()
                .with_delta(0.2)
                .with_force_tol(0.05),
            x,
            Array1::from(vec![1.0, 1.0]),
            chart,
            cell,
            mask,
        )
        .unwrap();
        assert!(sess.cell_internal_pes().is_some());
        let report = sess.step(&CellQuad).unwrap();
        assert!(report.energy.is_finite());
        assert!(sess.position().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn cell_internal_log_qn_is_finite() {
        use crate::internal::{CartAxis, Translation};
        let mut x = Array1::zeros(6);
        x[0] = 0.3;
        let mut chart = Constraints::new(2).unwrap();
        chart
            .fix_translation(
                Translation::all(2, CartAxis::X).unwrap(),
                x.view(),
                Some(0.0),
            )
            .unwrap();
        let cell = crate::mic::Cell::ortho(3.0, 3.0, 3.0).unwrap();
        let mut mask = [false; 9];
        mask[0] = true;
        let mut sess = SellaMinSession::on_cell_internal_log(
            SellaMinConfig::default()
                .with_delta(0.2)
                .with_force_tol(0.05),
            x,
            Array1::from(vec![1.0, 1.0]),
            chart,
            cell,
            mask,
        )
        .unwrap();
        assert_eq!(
            sess.cell_internal_pes().unwrap().chart(),
            crate::CellChart::LogDeform
        );
        let report = sess.step(&CellQuad).unwrap();
        assert!(report.energy.is_finite());
        assert!(sess.position().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn internals_mis_clip_stays_finite() {
        use crate::internal::{CartAxis, Translation};
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let mut chart = Constraints::new(2).unwrap();
        chart
            .fix_translation(
                Translation::all(2, CartAxis::X).unwrap(),
                x.view(),
                Some(0.0),
            )
            .unwrap();
        let mut sess = SellaMinSession::on_internal(
            SellaMinConfig::default()
                .with_delta(0.05)
                .with_restricted(crate::RestrictedKind::MaxInternalStep),
            x,
            Array1::from(vec![1.0, 1.0]),
            chart,
        )
        .unwrap();
        let report = sess.step(&Well).unwrap();
        assert!(report.energy.is_finite());
        assert!(sess.position().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn internals_ras_is_refused() {
        use crate::internal::{CartAxis, Translation};
        let mut x = Array1::zeros(6);
        x[0] = 0.2;
        let mut chart = Constraints::new(2).unwrap();
        chart
            .fix_translation(
                Translation::all(2, CartAxis::X).unwrap(),
                x.view(),
                Some(0.0),
            )
            .unwrap();
        let mut sess = SellaMinSession::on_internal(
            SellaMinConfig::default()
                .with_delta(0.05)
                .with_restricted(crate::RestrictedKind::RestrictedAtomicStep),
            x,
            Array1::from(vec![1.0, 1.0]),
            chart,
        )
        .unwrap();
        match sess.step(&Well) {
            Err(SaddleError::Shape(msg)) => {
                assert!(msg.contains("Internal coordinates"));
            }
            Ok(_) => panic!("RAS on internals must refuse"),
            Err(other) => panic!("{other}"),
        }
    }

    #[test]
    fn chart_step_keeps_a_fixed_com() {
        let mut x = Array1::zeros(9);
        x[0] = 0.2;
        x[4] = 1.0;
        x[8] = 1.0;
        let mut chart = Constraints::new(3).unwrap();
        chart.fix_com(x.view()).unwrap();
        let mut sess = SellaMinSession::with_chart(
            SellaMinConfig::default(),
            x,
            Array1::from(vec![1.0, 1.0, 1.0]),
            chart,
        )
        .unwrap();
        assert_eq!(sess.geom().n_free(9), 6);
        let x0 = sess.position().to_owned();
        let c0 = com(x0.view());
        let report = sess.step(&Well).unwrap();
        assert!(report.energy.is_finite());
        let x1 = sess.position().to_owned();
        let c1 = com(x1.view());
        assert!(
            (c0[0] - c1[0]).abs() < 1e-8
                && (c0[1] - c1[1]).abs() < 1e-8
                && (c0[2] - c1[2]).abs() < 1e-8,
            "COM drifted {c0:?} -> {c1:?}"
        );
    }
}
