//! Lambda thermodynamic integration on a fixed hyperplane.
//!
//! [`thermodynamic_integration`] integrates the mean of a named observable,
//! `∂V_lambda/∂lambda`, over Gauss--Legendre nodes of the coupling parameter
//! on `[0, 1]`. The records come from a [`HyperplaneSampler`], so the engine
//! that holds the plane and mixes the two potentials is the caller's. The C
//! ABI entry `rgsaddle_hyperplane_thermodynamic_integration` is this
//! function over a callback sampler.

use crate::error::SaddleError;
use crate::projector::{Hyperplane, HyperplaneSampleBudget, HyperplaneSampler};
use crate::stats::{EquilibrationReport, block_mean, equilibrate};

pub use crate::projector::THERMODYNAMIC_DERIVATIVE;

/// Settings for fixed-plane lambda thermodynamic integration.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ThermodynamicIntegrationConfig {
    /// `kT` in the engine's energy unit.
    pub thermal: f64,
    /// Gauss--Legendre nodes on `[0, 1]`.
    pub nodes: usize,
    /// Minimum engine warm-up at every node.
    pub thermalize: usize,
    /// Engine steps between records.
    pub stride: usize,
    /// Records requested at every node.
    pub samples: usize,
    /// Most blocks used for each node's error.
    pub blocks: usize,
    /// First deterministic node seed.
    pub seed: u64,
    /// Named observation containing `∂V_lambda/∂lambda`.
    pub observable: String,
}

impl Default for ThermodynamicIntegrationConfig {
    fn default() -> Self {
        Self {
            thermal: 0.02585,
            nodes: 8,
            thermalize: 500,
            stride: 5,
            samples: 2_000,
            blocks: 20,
            seed: 1,
            observable: THERMODYNAMIC_DERIVATIVE.into(),
        }
    }
}

impl ThermodynamicIntegrationConfig {
    /// Set [`Self::thermal`].
    #[must_use]
    pub fn with_thermal(mut self, thermal: f64) -> Self {
        self.thermal = thermal;
        self
    }

    /// Set [`Self::nodes`].
    #[must_use]
    pub fn with_nodes(mut self, nodes: usize) -> Self {
        self.nodes = nodes;
        self
    }

    /// Set [`Self::thermalize`].
    #[must_use]
    pub fn with_thermalize(mut self, thermalize: usize) -> Self {
        self.thermalize = thermalize;
        self
    }

    /// Set [`Self::stride`].
    #[must_use]
    pub fn with_stride(mut self, stride: usize) -> Self {
        self.stride = stride;
        self
    }

    /// Set [`Self::samples`].
    #[must_use]
    pub fn with_samples(mut self, samples: usize) -> Self {
        self.samples = samples;
        self
    }

    /// Set [`Self::blocks`].
    #[must_use]
    pub fn with_blocks(mut self, blocks: usize) -> Self {
        self.blocks = blocks;
        self
    }

    /// Set [`Self::seed`].
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set [`Self::observable`].
    #[must_use]
    pub fn with_observable(mut self, observable: impl Into<String>) -> Self {
        self.observable = observable.into();
        self
    }

    fn check(&self) -> Result<(), SaddleError> {
        if !(self.thermal.is_finite() && self.thermal > 0.0) {
            return Err(SaddleError::Invalid(
                "thermodynamic integration needs a finite positive temperature".into(),
            ));
        }
        if self.nodes == 0
            || self.stride == 0
            || self.blocks < 2
            || self.samples < 2 * self.blocks
            || self.observable.is_empty()
        {
            return Err(SaddleError::Invalid(
                "thermodynamic integration needs nodes, a stride, two blocks, two records per block, and an observable".into(),
            ));
        }
        Ok(())
    }
}

/// One lambda node and its block estimate.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ThermodynamicIntegrationNode {
    /// Coupling parameter in `[0, 1]`.
    pub lambda: f64,
    /// Gauss--Legendre weight on `[0, 1]`.
    pub weight: f64,
    /// Mean `∂V_lambda/∂lambda`.
    pub derivative: f64,
    /// Block standard error of [`Self::derivative`].
    pub error: f64,
    /// Integrated autocorrelation time in retained records.
    pub tau: f64,
    /// Effective retained records.
    pub effective_samples: f64,
    /// Engine evaluations reported at this node.
    pub evaluations: usize,
    /// Automated equilibration and drift report.
    pub equilibration: EquilibrationReport,
}

/// `F_full - F_harmonic` on one fixed hyperplane.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ThermodynamicIntegrationEstimate {
    /// Gauss--Legendre estimate of the free-energy difference.
    pub free_energy: f64,
    /// Propagated independent-node standard error.
    pub error: f64,
    /// Estimates in ascending lambda order.
    pub nodes: Vec<ThermodynamicIntegrationNode>,
    /// Total engine evaluations.
    pub evaluations: usize,
}

/// Estimate `F_full - F_harmonic` from named sampler observations.
pub fn thermodynamic_integration<E: HyperplaneSampler>(
    sampler: &mut E,
    plane: &Hyperplane,
    config: &ThermodynamicIntegrationConfig,
) -> Result<ThermodynamicIntegrationEstimate, SaddleError> {
    config.check()?;
    let quadrature = gauss_legendre(config.nodes)?;
    let mut nodes = Vec::with_capacity(config.nodes);
    let mut free_energy = 0.0;
    let mut variance = 0.0;
    let mut evaluations = 0;
    for (index, (lambda, weight)) in quadrature.into_iter().enumerate() {
        let budget = HyperplaneSampleBudget::default()
            .with_thermal(config.thermal)
            .with_seed(config.seed.wrapping_add(index as u64))
            .with_thermalize(config.thermalize)
            .with_stride(config.stride)
            .with_samples(config.samples)
            .with_positions(false)
            .with_lambda(lambda)
            .with_observable(config.observable.clone());
        let ensemble = sampler.sample_hyperplane(plane, &budget)?;
        if ensemble.observations.len() != config.samples {
            return Err(SaddleError::Invalid(
                "TI sampler did not return the requested records".into(),
            ));
        }
        let values: Vec<f64> = ensemble
            .observations
            .iter()
            .map(|observation| {
                observation
                    .observables
                    .get(&config.observable)
                    .copied()
                    .ok_or_else(|| {
                        SaddleError::Invalid(format!(
                            "TI sampler omitted observable {}",
                            config.observable
                        ))
                    })
            })
            .collect::<Result<_, _>>()?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(SaddleError::NonFinite("TI observable"));
        }
        let equilibration = equilibrate(&values, config.thermalize, config.stride, config.blocks)?;
        let (derivative, error, tau, effective_samples) =
            block_mean(&values[equilibration.discard..], config.blocks);
        free_energy += weight * derivative;
        variance += (weight * error).powi(2);
        evaluations += ensemble.evaluations;
        nodes.push(ThermodynamicIntegrationNode {
            lambda,
            weight,
            derivative,
            error,
            tau,
            effective_samples,
            evaluations: ensemble.evaluations,
            equilibration,
        });
    }
    Ok(ThermodynamicIntegrationEstimate {
        free_energy,
        error: variance.sqrt(),
        nodes,
        evaluations,
    })
}

/// Amsel-style restricted molecular-dynamics TI on a fixed plane.
///
/// This is the fixed-plane spelling of [`thermodynamic_integration`].
/// The engine samples
/// `V_lambda = (1-lambda) V_harmonic + lambda V_full` while preserving the
/// plane constraint and emits [`THERMODYNAMIC_DERIVATIVE`] (or the
/// configured observable). The estimator deliberately does not move or
/// optimize the plane: callers first choose the dividing plane, then use
/// this operation for its anharmonic free-energy factor.
pub fn restricted_thermodynamic_integration<E: HyperplaneSampler>(
    sampler: &mut E,
    plane: &Hyperplane,
    config: &ThermodynamicIntegrationConfig,
) -> Result<ThermodynamicIntegrationEstimate, SaddleError> {
    thermodynamic_integration(sampler, plane, config)
}

fn gauss_legendre(count: usize) -> Result<Vec<(f64, f64)>, SaddleError> {
    if count == 0 {
        return Err(SaddleError::Invalid(
            "Gauss-Legendre quadrature needs at least one node".into(),
        ));
    }
    let mut nodes = vec![(0.0, 0.0); count];
    let half = count.div_ceil(2);
    for index in 0..half {
        let mut root = (std::f64::consts::PI * (index as f64 + 0.75) / (count as f64 + 0.5)).cos();
        let mut derivative = 0.0;
        for _ in 0..64 {
            let (value, slope) = legendre(count, root);
            derivative = slope;
            let next = root - value / slope;
            if (next - root).abs() <= 4.0 * f64::EPSILON * (1.0 + root.abs()) {
                root = next;
                break;
            }
            root = next;
        }
        let weight = 1.0 / ((1.0 - root * root) * derivative * derivative);
        let low = 0.5 * (1.0 - root);
        let high = 0.5 * (1.0 + root);
        nodes[index] = (low, weight);
        nodes[count - 1 - index] = (high, weight);
    }
    Ok(nodes)
}

fn legendre(order: usize, x: f64) -> (f64, f64) {
    let (mut previous, mut current) = (1.0, x);
    if order == 1 {
        return (current, 1.0);
    }
    for degree in 2..=order {
        let next = ((2 * degree - 1) as f64 * x * current - (degree - 1) as f64 * previous)
            / degree as f64;
        previous = current;
        current = next;
    }
    let derivative = order as f64 * (previous - x * current) / (1.0 - x * x);
    (current, derivative)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_legendre_integrates_polynomials_through_its_exact_degree() {
        let nodes = gauss_legendre(4).unwrap();
        for power in 0_i32..=7 {
            let integral: f64 = nodes
                .iter()
                .map(|(node, weight)| weight * node.powi(power))
                .sum();
            let exact = 1.0 / (power + 1) as f64;
            assert!((integral - exact).abs() < 1.0e-13);
        }
    }
}
