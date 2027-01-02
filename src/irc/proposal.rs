// Copyright (c) rgsaddle developers
//! Trial proposals for the sphere kinds of [`IrcSession`].
//!
//! A host model, such as a surrogate fitted to earlier measurements, may
//! suggest the next inner trial. The session keeps that trial inside its
//! own sphere, measures it on the surface, and decides acceptance and
//! stopping from measured values alone.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgmin::vecops::nrm2;

use super::{Inside, IrcKind, IrcReport, IrcSession, ModelSpectrum, sphere_increment};
use crate::eigensolve::exact_eigh;
use crate::error::SaddleError;
use crate::minmode::PointSurface;

/// The state before one inner trial of a sphere step.
///
/// Vectors have the session dimension. `position`, `gradient`, `offset`
/// and `step` are Cartesian. `model` is the quasi-Newton Hessian in the
/// session metric, `M^{-1/2} H M^{-1/2}`.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct IrcTrial<'a> {
    /// Current accepted point.
    pub position: ArrayView1<'a, f64>,
    /// Measured energy at `position`.
    pub energy: f64,
    /// Measured gradient at `position`.
    pub gradient: ArrayView1<'a, f64>,
    /// `position` less the centre of the sphere.
    pub offset: ArrayView1<'a, f64>,
    /// Square roots of the masses, one per coordinate.
    pub sqrt_masses: ArrayView1<'a, f64>,
    /// Radius of the sphere in the session metric.
    pub radius: f64,
    /// The increment the session takes without a proposal.
    pub step: ArrayView1<'a, f64>,
    /// Quasi-Newton Hessian of the session in its metric.
    pub model: ArrayView2<'a, f64>,
    /// Index of this trial within the outer step, from zero.
    pub inner: usize,
    /// True when the session may end the trial inside the sphere.
    pub interior: bool,
}

/// What a host suggests for one inner trial.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum IrcProposal {
    /// Take the session's own increment.
    Keep,
    /// Solve the session's sphere problem on another quadratic model.
    /// Both are in the session metric and anchored at the current point.
    Model {
        /// Gradient of the model at the current point.
        gradient: Array1<f64>,
        /// Hessian of the model.
        hessian: Array2<f64>,
    },
    /// Try this Cartesian increment. The session moves its end onto the
    /// sphere, or inside it where [`IrcTrial::interior`] holds.
    Step(Array1<f64>),
}

/// Source of proposals for [`IrcSession::trace_with`].
pub trait IrcProposer {
    /// Suggest the next inner trial. An error stops the outer step and
    /// leaves the session at its last accepted outer point.
    fn propose(&mut self, trial: &IrcTrial<'_>) -> Result<IrcProposal, SaddleError>;
}

impl<F> IrcProposer for F
where
    F: FnMut(&IrcTrial<'_>) -> Result<IrcProposal, SaddleError>,
{
    fn propose(&mut self, trial: &IrcTrial<'_>) -> Result<IrcProposal, SaddleError> {
        self(trial)
    }
}

/// Relative floor under which an eigenvalue of a supplied Hessian counts
/// as a rigid or unresolved direction.
const NULL_CURVATURE: f64 = 1e-10;

/// Spectrum of a supplied Hessian. Directions of vanishing curvature, such
/// as rigid motions, do not make the model indefinite.
pub(super) fn supplied_spectrum(
    b: &Array2<f64>,
    pairs: usize,
) -> Result<ModelSpectrum, SaddleError> {
    let (evals, evecs) = exact_eigh(b.view())?;
    if !evals.iter().all(|e| e.is_finite()) || !evecs.iter().all(|e| e.is_finite()) {
        return Err(SaddleError::NonFinite("irc spectrum"));
    }
    let scale = evals.iter().fold(0.0_f64, |a, &e| a.max(e.abs()));
    let floor = NULL_CURVATURE * scale;
    let posdef = pairs > 0 && scale > 0.0 && evals.iter().all(|&e| e >= -floor);
    Ok(ModelSpectrum {
        evals,
        evecs,
        posdef,
    })
}

impl IrcSession {
    /// Start the quasi-Newton model of every branch from a Cartesian
    /// Hessian at the saddle, in place of the identity with the launch
    /// mode. Later pairs update it by the Bofill rule,
    /// which keeps curvature of either sign. [`Self::set_direction`] and
    /// [`Self::reset`] return to this Hessian.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when the matrix is not square of the session
    /// dimension and [`SaddleError::NonFinite`] for a non-finite entry.
    pub fn set_hessian(&mut self, hessian: ArrayView2<'_, f64>) -> Result<(), SaddleError> {
        let n = self.metric.len();
        if hessian.dim() != (n, n) {
            return Err(SaddleError::Shape(
                "irc hessian must be square of the session dimension".into(),
            ));
        }
        let b = Array2::from_shape_fn((n, n), |(i, j)| {
            0.5 * (hessian[(i, j)] + hessian[(j, i)]) / (self.sqrtm[i] * self.sqrtm[j])
        });
        if !b.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("irc hessian"));
        }
        self.seed = Some(b.clone());
        self.dense = Some(b);
        self.hess_pairs = 0;
        Ok(())
    }

    pub(super) fn model_matrix(&self) -> &Array2<f64> {
        self.dense.as_ref().unwrap_or_else(|| self.hess.hessian())
    }

    /// [`Self::trace`] in which `proposer` may suggest each inner trial of
    /// a sphere step. [`IrcKind::Morokuma`] ignores the proposer.
    ///
    /// A proposal that is not finite or has the wrong shape is dropped.
    /// When the measured energy of a proposed trial rises, the session
    /// measures its own increment from the same point.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::trace`] and of the proposer.
    pub fn trace_with<S, P, F>(
        &mut self,
        surface: &S,
        max_steps: usize,
        proposer: &mut P,
        mut visit: F,
    ) -> Result<IrcReport, SaddleError>
    where
        S: PointSurface,
        P: IrcProposer,
        F: FnMut(ArrayView1<'_, f64>, &IrcReport) -> Result<(), SaddleError>,
    {
        let mut accepted = None;
        let mut remaining = max_steps.max(1);
        loop {
            let report = self.advance_with(surface, &mut accepted, Some(proposer))?;
            visit(self.position(), &report)?;
            remaining -= 1;
            if report.at_minimum || remaining == 0 {
                return Ok(report);
            }
        }
    }

    /// The Cartesian increment of a proposal, held to the sphere, or
    /// `None` for the session's own increment.
    pub(super) fn proposed_increment(
        &self,
        proposer: &mut dyn IrcProposer,
        energy: f64,
        g: &Array1<f64>,
        plain: &Array1<f64>,
        inner: usize,
        inside: Inside,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let n = self.metric.len();
        let trial = IrcTrial {
            position: self.x.view(),
            energy,
            gradient: g.view(),
            offset: self.d1.view(),
            sqrt_masses: self.sqrtm.view(),
            radius: self.radius(),
            step: plain.view(),
            model: self.model_matrix().view(),
            inner,
            interior: matches!(inside, Inside::Keep),
        };
        let trust = self.trust();
        let step = match proposer.propose(&trial)? {
            IrcProposal::Keep => return Ok(None),
            IrcProposal::Model { gradient, hessian } => {
                if gradient.len() != n
                    || hessian.dim() != (n, n)
                    || !gradient.iter().all(|v| v.is_finite())
                    || !hessian.iter().all(|v| v.is_finite())
                {
                    return Ok(None);
                }
                let Ok(spectrum) = supplied_spectrum(&hessian, self.hess_pairs) else {
                    return Ok(None);
                };
                let cartesian = self.metric.multiply_sqrt(gradient.view())?;
                match sphere_increment(&trust, &self.metric, &spectrum, &cartesian, inside) {
                    Ok(step) => step,
                    Err(_) => return Ok(None),
                }
            }
            IrcProposal::Step(step) => {
                if step.len() != n || !step.iter().all(|v| v.is_finite()) {
                    return Ok(None);
                }
                let reach = trust.cons(&step);
                if !reach.is_finite() || reach <= 1e-16 {
                    return Ok(None);
                }
                let held = match inside {
                    Inside::Keep if reach <= trust.dx => true,
                    _ => (reach - trust.dx).abs() <= 1e-10 * trust.dx.max(1.0),
                };
                if held { step } else { trust.project(&step) }
            }
        };
        let length = nrm2(self.metric.multiply_sqrt(step.view())?.view());
        if !length.is_finite() || length <= 1e-14 * trust.dx || step == *plain {
            return Ok(None);
        }
        Ok(Some(step))
    }

    pub(super) fn inside_rule(&self, spectrum: &ModelSpectrum) -> Inside {
        if spectrum.posdef && self.arc > 8.0 * self.config.dx {
            Inside::Keep
        } else if self.config.kind == IrcKind::Gs2 {
            Inside::Chord
        } else {
            Inside::Radial
        }
    }
}
