//! Spring forces, ported from eOn NEBSpringForce.cpp.
//!
//! Spring constants are in eV/Angstrom^2, image distances in Angstrom, and
//! the spring forces in eV/Angstrom. Vectors are flat `3N` arrays over one
//! band image, atom-major `[x0, y0, z0, x1, ...]`.

use std::borrow::Cow;

use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::error::SaddleError;

/// Below this `|2 k|` (eV/Angstrom^2) the Onsager-Machlup displacements are
/// zero, the epsilon of eOn's `safemath::safe_recip`.
pub const OM_RECIP_EPS: f64 = 1e-300;

/// Per-image spring result: the tangent-parallel component consumed
/// by the NEB and DNEB projections, and the full spring vector
/// consumed by the plain elastic band and the DNEB correction.
///
/// Both vectors are length `3N`, in eV/Angstrom.
#[derive(Clone, Debug)]
pub struct SpringForces {
    /// Spring force along the tangent, eV/Angstrom, length `3N`.
    pub parallel: Array1<f64>,
    /// Spring force before the tangent projection, eV/Angstrom, length `3N`.
    pub full: Array1<f64>,
}

/// Which spring model the band uses.
///
/// [`SpringKind::at_band`] and [`SpringKind::at_energies`] resolve the two
/// variants that depend on the band state before [`SpringKind::compute`]
/// is called.
#[derive(Clone, Debug)]
pub enum SpringKind {
    /// One constant for every segment.
    Uniform {
        /// Spring constant, eV/Angstrom^2.
        k: f64,
    },
    /// Energy-weighted constants fixed by the host, one per segment
    /// (`ks[i]` couples images `i` and `i+1`; length `n_images - 1`), in
    /// eV/Angstrom^2. [`energy_weighted_constants`] computes such a list from
    /// the band energies.
    Weighted {
        /// One constant per segment, eV/Angstrom^2. `ks[i]` couples images
        /// `i` and `i + 1`.
        ks: Vec<f64>,
    },
    /// Onsager–Machlup springs of Mandelli and Parrinello, J. Chem. Phys.
    /// 155, 074103 (2021), doi:10.1063/5.0059593; `l_vecs` holds one
    /// force-scaled displacement `F / (2 k)` per image, in Angstrom (zero at
    /// the endpoints).
    OnsagerMachlup {
        /// Spring constant, eV/Angstrom^2.
        k: f64,
        /// One displacement per image, each length `3N`, in Angstrom. The
        /// endpoints are zero.
        l_vecs: Vec<Array1<f64>>,
    },
    /// Onsager-Machlup springs whose displacements follow the band:
    /// [`SpringKind::at_band`] sets them from the forces of each
    /// evaluation with [`onsager_machlup_displacements`], as eOn's
    /// `buildSpringStrategy` does on every `updateForces`.
    /// [`SpringKind::compute`] refuses this variant: resolve it with
    /// [`SpringKind::at_band`] first. A solid-state band has no
    /// atomic-only displacement and rejects the variant at construction.
    OnsagerMachlupLive {
        /// Spring constant, eV/Angstrom^2.
        k: f64,
    },
    /// Energy-weighted springs of Henkelman, Uberuaga and Jonsson,
    /// J. Chem. Phys. 113, 9901 (2000), doi:10.1063/1.1329672, with
    /// `E_ref` the higher-energy endpoint, `max(E_0, E_n)`, set again
    /// from the band energies at every evaluation as eOn's
    /// `buildSpringStrategy` does. [`energy_weighted_constants`] is the
    /// rule. [`SpringKind::compute`] refuses this variant: resolve it
    /// with [`SpringKind::at_energies`] or [`SpringKind::at_band`]
    /// first, so a peaked segment is not silently given `k_min`.
    /// Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026),
    /// doi:10.3389/fchem.2026.1807063, use this spring so the chain
    /// stiffens near the saddle, and so do Ásgeirsson et al.,
    /// J. Chem. Theory Comput. 17, 4929 (2021),
    /// doi:10.1021/acs.jctc.1c00462.
    EnergyWeighted {
        /// Softest constant, eV/Angstrom^2. Segments at or below the
        /// reference endpoint energy get this value.
        k_min: f64,
        /// Stiffest constant, eV/Angstrom^2. A segment that touches the
        /// highest image gets this value when that image lies above the
        /// reference energy.
        k_max: f64,
        /// Which of the two endpoint energies is `E_ref`.
        reference: EnergyReference,
        /// Which pair of energies [`EnergyReference`] reads.
        /// [`EnergyEnds::Window`] is the pair on the images being
        /// evaluated. [`EnergyEnds::Path`] carries the reactant and
        /// product when a window or a zoom no longer has those images
        /// at its ends.
        ends: EnergyEnds,
    },
}

/// The endpoint energy that `E_ref` of the energy-weighted rule takes.
///
/// [`EnergyReference::HigherEndpoint`] leaves every segment at or below
/// both endpoints soft. [`EnergyReference::LowerEndpoint`] measures the
/// weighting from the lower endpoint, so a segment between the two
/// endpoint energies is already stiffened; this is the rule gpridge uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub enum EnergyReference {
    /// `E_ref = max(E_0, E_last)`.
    #[default]
    HigherEndpoint = 0,
    /// `E_ref = min(E_0, E_last)`.
    LowerEndpoint = 1,
}

/// Which pair of energies [`EnergyReference`] reads for an
/// energy-weighted spring.
///
/// [`EnergyEnds::Window`] uses the end images of the band being
/// evaluated. An AutoNEB window therefore measures `E_ref` from its
/// own ends, and a band after a zoom measures it from the rebuilt
/// ends. This is the default.
///
/// [`EnergyEnds::Path`] carries the reactant and product of the full
/// path when a window or a zoom no longer has those images at its
/// ends. That pair is the energy-weighted rule of Henkelman, Uberuaga
/// and Jonsson, J. Chem. Phys. 113, 9901 (2000),
/// doi:10.1063/1.1329672, with `E_ref` the higher-energy endpoint,
/// `max(E_0, E_n)`. Goswami, Gunde, and Jónsson, Front. Chem. 14,
/// 1807063 (2026), doi:10.3389/fchem.2026.1807063, use that spring, and
/// so do Ásgeirsson et al., J. Chem. Theory Comput. 17, 4929 (2021),
/// doi:10.1021/acs.jctc.1c00462. AutoNEB copies the chain's endpoint
/// energies onto each window. Zoom copies the reactant and product
/// from before the rebuild.
/// [`EnergyReference`] still takes the higher or the lower of the
/// pair. The highest image, and each segment's higher image, stay
/// images of the band being evaluated, its end images included.
///
/// A path whose reactant and product have not been copied yet reads
/// the evaluated ends, so a band that is still the full path agrees
/// with [`EnergyEnds::Window`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum EnergyEnds {
    /// End images of the energies passed to the resolver.
    #[default]
    Window,
    /// Reactant and product of the full path.
    ///
    /// `None` means that energy has not been carried yet, and the
    /// resolver then uses both evaluated ends. AutoNEB and zoom set
    /// both values when they build a window or rebuild the band.
    Path {
        /// Energy of the reactant, in the host's energy unit.
        reactant: Option<f64>,
        /// Energy of the product, in the host's energy unit.
        product: Option<f64>,
    },
}

impl EnergyEnds {
    /// Path ends whose energies AutoNEB or zoom will copy.
    #[must_use]
    pub const fn path() -> Self {
        Self::Path {
            reactant: None,
            product: None,
        }
    }

    /// Path ends at these two energies.
    ///
    /// AutoNEB copies the chain's reactant and product here. Zoom
    /// copies them once, and a later zoom keeps the stored pair.
    #[must_use]
    pub const fn at_path(reactant: f64, product: f64) -> Self {
        Self::Path {
            reactant: Some(reactant),
            product: Some(product),
        }
    }

    /// The carried reactant and product, when both have been set.
    pub(crate) fn carried(self) -> Option<(f64, f64)> {
        match self {
            Self::Window => None,
            Self::Path { reactant, product } => match (reactant, product) {
                (Some(reactant), Some(product)) => Some((reactant, product)),
                _ => None,
            },
        }
    }
}

/// Segment constants of the energy-weighted rule of Henkelman, Uberuaga
/// and Jonsson, J. Chem. Phys. 113, 9901 (2000), doi:10.1063/1.1329672,
/// Eq. (6), which stiffens the springs near the saddle so the images
/// stay spread over the high-energy part of the path.
///
/// `energies` has one entry per image in eV, endpoints included, and
/// `ks[i]` couples images `i` and `i + 1`. `k_min` and `k_max` are in
/// eV/Angstrom^2 and the result has `energies.len() - 1` constants in the
/// same unit (empty for fewer than two images, all `k_min` for fewer than
/// three). With `E_ref` the higher endpoint ([`energy_weighted_constants_from`]
/// takes the endpoint as an [`EnergyReference`]), `E_i` the higher image
/// of segment `i`, and `E_max` the largest `E_i` of the band, which is
/// its highest image, a segment above `E_ref` gets
/// `k_max - (k_max - k_min) (E_max - E_i) / (E_max - E_ref)` and every
/// other segment gets `k_min`. An end image counts for `E_max` like any
/// other. It can lie above `E_ref` when `E_ref` is the lower endpoint or
/// belongs to a longer path ([`EnergyEnds::Path`]). A band whose highest
/// image is not above `E_ref` keeps `k_min` throughout.
pub fn energy_weighted_constants(energies: ArrayView1<f64>, k_min: f64, k_max: f64) -> Vec<f64> {
    energy_weighted_constants_from(energies, k_min, k_max, EnergyReference::HigherEndpoint)
}

/// [`energy_weighted_constants`] with `E_ref` taken from the endpoint that
/// `reference` names. The two energies are the end images of `energies`.
pub fn energy_weighted_constants_from(
    energies: ArrayView1<f64>,
    k_min: f64,
    k_max: f64,
    reference: EnergyReference,
) -> Vec<f64> {
    energy_weighted_constants_from_ends(energies, k_min, k_max, reference, EnergyEnds::Window)
}

/// [`energy_weighted_constants_from`] with the endpoint pair taken from
/// `ends`.
///
/// [`EnergyEnds::Window`] reads the first and last of `energies`.
/// [`EnergyEnds::Path`] reads the reactant and product when both are
/// set, and the evaluated ends when either is still empty. The highest
/// image and each segment's higher image always come from `energies`,
/// its end images included. [`EnergyReference`] then chooses the higher
/// or the lower of that pair, so the two options compose.
pub fn energy_weighted_constants_from_ends(
    energies: ArrayView1<f64>,
    k_min: f64,
    k_max: f64,
    reference: EnergyReference,
    ends: EnergyEnds,
) -> Vec<f64> {
    let mut ks = Vec::new();
    energy_weighted_constants_into(energies, k_min, k_max, reference, ends, &mut ks);
    ks
}

/// [`energy_weighted_constants`] written into `ks`, which keeps its
/// allocation from one band evaluation to the next.
pub(crate) fn energy_weighted_constants_into(
    energies: ArrayView1<f64>,
    k_min: f64,
    k_max: f64,
    reference: EnergyReference,
    ends: EnergyEnds,
    ks: &mut Vec<f64>,
) {
    let n = energies.len();
    ks.clear();
    if !k_min.is_finite() {
        ks.resize(n.saturating_sub(1), 0.0);
        return;
    }
    ks.resize(n.saturating_sub(1), k_min);
    if !k_max.is_finite() || n < 3 || energies.iter().any(|energy| !energy.is_finite()) {
        return;
    }
    let (left, right) = match ends.carried() {
        Some((left, right)) => {
            // A non-finite carried end would make max and min agree on
            // the finite end, so both references would stiffen the same
            // segments. Leave every segment at k_min instead.
            if !left.is_finite() || !right.is_finite() {
                return;
            }
            (left, right)
        }
        None => (energies[0], energies[n - 1]),
    };
    let reference = match reference {
        EnergyReference::HigherEndpoint => left.max(right),
        EnergyReference::LowerEndpoint => left.min(right),
    };
    // The largest E_i over every segment is the highest of all images.
    let highest = energies.fold(f64::NEG_INFINITY, |m, &e| m.max(e));
    let span = highest - reference;
    if !span.is_finite() || span < 1e-10 {
        return;
    }
    for (i, k) in ks.iter_mut().enumerate() {
        let e = energies[i].max(energies[i + 1]);
        if e > reference {
            let alpha = ((highest - e) / span).clamp(0.0, 1.0);
            let value = (1.0 - alpha) * k_max + alpha * k_min;
            if value.is_finite() {
                *k = value;
            }
        }
    }
}

/// `1 / (2 k)`, or zero when `|2 k|` is under [`OM_RECIP_EPS`]: the
/// scale from a gradient to an Onsager-Machlup displacement.
pub(crate) fn onsager_machlup_scale(k: f64) -> f64 {
    let two_k = 2.0 * k;
    if !two_k.is_finite() || two_k.abs() < OM_RECIP_EPS {
        0.0
    } else {
        1.0 / two_k
    }
}

/// Displacements of the Onsager-Machlup spring, eOn's `L_vecs`.
/// `gradients` has one row per image, endpoints included, each row the flat
/// `3N` energy gradient in eV/Angstrom, and `k` is in eV/Angstrom^2. The
/// result has one displacement of length `3N` per row, in Angstrom. Interior
/// image `j` gets `F_j / (2 k)` with `F_j = -g_j`, and both endpoints
/// get zero. A `|2 k|` below [`OM_RECIP_EPS`] gives zero throughout.
pub fn onsager_machlup_displacements(gradients: ArrayView2<f64>, k: f64) -> Vec<Array1<f64>> {
    let n = gradients.nrows();
    let alpha = onsager_machlup_scale(k);
    (0..n)
        .map(|j| {
            if j == 0 || j + 1 == n {
                Array1::zeros(gradients.ncols())
            } else {
                gradients.row(j).mapv(|g| alpha * -g)
            }
        })
        .collect()
}

impl SpringKind {
    /// The springs at one band evaluation. [`SpringKind::OnsagerMachlupLive`]
    /// takes the displacements of these gradients; every other kind is
    /// [`SpringKind::at_energies`].
    ///
    /// `energies` has one entry per image in eV and `gradients` one row per
    /// image, each the flat `3N` energy gradient in eV/Angstrom, endpoints
    /// included in both. The result borrows `self` unless a variant had to be
    /// resolved. It cannot fail.
    pub fn at_band(
        &self,
        energies: ArrayView1<f64>,
        gradients: ArrayView2<f64>,
    ) -> Cow<'_, SpringKind> {
        match self {
            SpringKind::OnsagerMachlupLive { k } => Cow::Owned(SpringKind::OnsagerMachlup {
                k: *k,
                l_vecs: onsager_machlup_displacements(gradients, *k),
            }),
            _ => self.at_energies(energies),
        }
    }

    /// The springs at these image energies: per-segment constants for
    /// [`SpringKind::EnergyWeighted`], and `self` for every other kind.
    ///
    /// `energies` has one entry per image in eV, endpoints included. It
    /// cannot fail; [`SpringKind::OnsagerMachlupLive`] is returned unresolved
    /// and still needs [`SpringKind::at_band`].
    pub fn at_energies(&self, energies: ArrayView1<f64>) -> Cow<'_, SpringKind> {
        match self {
            SpringKind::EnergyWeighted {
                k_min,
                k_max,
                reference,
                ends,
            } => Cow::Owned(SpringKind::Weighted {
                ks: energy_weighted_constants_from_ends(
                    energies, *k_min, *k_max, *reference, *ends,
                ),
            }),
            _ => Cow::Borrowed(self),
        }
    }

    /// Spring forces at interior image `i` (image indexing over the
    /// whole band, endpoints included). `pos_diff_next` is
    /// `R[i+1] - R[i]` and `pos_diff_prev` is `R[i] - R[i-1]`, both
    /// minimum-imaged by a periodic host.
    ///
    /// `tangent` is the unit tangent of image `i`, `dist_next` and
    /// `dist_prev` are the norms of `pos_diff_next` and `pos_diff_prev` in
    /// Angstrom, and all three vectors are flat `3N` arrays in Angstrom
    /// (the tangent is unitless). The result is in eV/Angstrom.
    ///
    /// # Errors
    ///
    /// - [`SaddleError::Invalid`] when `i == 0`, an endpoint.
    ///   [`SpringKind::EnergyWeighted`] and [`SpringKind::OnsagerMachlupLive`]
    ///   have no segment data until [`SpringKind::at_energies`] or
    ///   [`SpringKind::at_band`] resolves them, and this returns
    ///   [`SaddleError::Invalid`] instead of a spring built from `k_min`
    ///   or from zero displacements.
    /// - [`SaddleError::Shape`] when a [`SpringKind::Weighted`] list has no
    ///   entry for segment `i` (`ks.len() <= i`), when an
    ///   [`SpringKind::OnsagerMachlup`] list has no displacement for image
    ///   `i + 1`, or when an Onsager-Machlup displacement length differs
    ///   from the tangent length.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::array;
    /// use rgsaddle::spring::SpringKind;
    ///
    /// // Image 1 of a collinear band, 1 Angstrom from each neighbour,
    /// // joined by springs of 2 eV/Angstrom^2: the springs cancel.
    /// let t = array![1.0, 0.0, 0.0];
    /// let next = array![1.0, 0.0, 0.0];
    /// let prev = array![1.0, 0.0, 0.0];
    /// let f = SpringKind::Uniform { k: 2.0 }
    ///     .compute(1, t.view(), 1.0, 1.0, next.view(), prev.view())?;
    /// assert_eq!(f.parallel, array![0.0, 0.0, 0.0]);
    /// # Ok::<(), rgsaddle::SaddleError>(())
    /// ```
    pub fn compute(
        &self,
        i: usize,
        tangent: ArrayView1<f64>,
        dist_next: f64,
        dist_prev: f64,
        pos_diff_next: ArrayView1<f64>,
        pos_diff_prev: ArrayView1<f64>,
    ) -> Result<SpringForces, SaddleError> {
        if i == 0 {
            return Err(SaddleError::Invalid("spring image 0 is an endpoint".into()));
        }
        let coupling = match self {
            SpringKind::Uniform { k } => crate::stencil::Coupling::Uniform { k: *k },
            SpringKind::Weighted { ks } => {
                if i >= ks.len() {
                    return Err(SaddleError::Shape(format!(
                        "weighted springs need an entry for segment {i}; got {}",
                        ks.len()
                    )));
                }
                crate::stencil::Coupling::Weighted {
                    k_next: ks[i],
                    k_prev: ks[i - 1],
                }
            }
            SpringKind::OnsagerMachlup { k, l_vecs } => {
                if i + 1 >= l_vecs.len() {
                    return Err(SaddleError::Shape(format!(
                        "Onsager-Machlup springs need a displacement for image {}; got {}",
                        i + 1,
                        l_vecs.len()
                    )));
                }
                let here = l_vecs[i].view();
                let next = l_vecs[i + 1].view();
                if here.len() != tangent.len() || next.len() != tangent.len() {
                    return Err(SaddleError::Shape(
                        "Onsager-Machlup displacement length must match the tangent".into(),
                    ));
                }
                crate::stencil::Coupling::Onsager {
                    k: *k,
                    l_next: next,
                    l_here: here,
                }
            }
            SpringKind::OnsagerMachlupLive { .. } => {
                return Err(SaddleError::Invalid(
                    "resolve live Onsager-Machlup springs with at_band before compute".into(),
                ));
            }
            SpringKind::EnergyWeighted { .. } => {
                return Err(SaddleError::Invalid(
                    "resolve energy-weighted springs with at_energies or at_band before compute"
                        .into(),
                ));
            }
        };
        let forces = crate::stencil::coupling_forces(
            &coupling,
            tangent,
            dist_next,
            dist_prev,
            pos_diff_next,
            pos_diff_prev,
        );
        Ok(SpringForces {
            parallel: forces.parallel,
            full: forces.full,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn uniform_parallel_balances_equal_spacing() {
        let t = array![1.0, 0.0];
        let pdn = array![0.5, 0.0];
        let pdp = array![0.5, 0.0];
        let s = SpringKind::Uniform { k: 2.0 };
        let f = s
            .compute(1, t.view(), 0.5, 0.5, pdn.view(), pdp.view())
            .unwrap();
        assert_abs_diff_eq!(f.parallel[0], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(f.full[0], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn uniform_parallel_pulls_toward_longer_segment() {
        let t = array![1.0, 0.0];
        let pdn = array![0.7, 0.0];
        let pdp = array![0.3, 0.0];
        let s = SpringKind::Uniform { k: 2.0 };
        let f = s
            .compute(1, t.view(), 0.7, 0.3, pdn.view(), pdp.view())
            .unwrap();
        assert_abs_diff_eq!(f.parallel[0], 2.0 * 0.4, epsilon = 1e-12);
        assert_abs_diff_eq!(f.full[0], 2.0 * 0.4, epsilon = 1e-12);
    }

    #[test]
    fn onsager_machlup_reads_only_the_segment_differences() {
        // An image whose neighbours sit across a periodic boundary: the
        // host hands minimum-imaged segments, so the spring is the
        // second difference of the segments, not of raw coordinates.
        let t = array![1.0, 0.0];
        let pdn = array![0.6, 0.0];
        let pdp = array![0.4, 0.0];
        let l = vec![array![0.0, 0.0]; 3];
        let s = SpringKind::OnsagerMachlup { k: 3.0, l_vecs: l };
        let f = s
            .compute(1, t.view(), 0.6, 0.4, pdn.view(), pdp.view())
            .unwrap();
        assert_abs_diff_eq!(f.parallel[0], 3.0 * 0.2, epsilon = 1e-12);
        assert_abs_diff_eq!(f.parallel[1], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn weighted_full_spring_uses_the_segment_constants() {
        let t = array![1.0, 0.0];
        let pdn = array![0.5, 0.1];
        let pdp = array![0.5, -0.1];
        let s = SpringKind::Weighted {
            ks: vec![1.0, 2.0, 4.0],
        };
        let f = s
            .compute(1, t.view(), 0.5, 0.5, pdn.view(), pdp.view())
            .unwrap();
        // k_next = ks[1] = 2, k_prev = ks[0] = 1.
        assert_abs_diff_eq!(f.full[0], 2.0 * 0.5 - 0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(f.full[1], 2.0 * 0.1 + 0.1, epsilon = 1e-12);
        assert_abs_diff_eq!(f.parallel[0], 2.0 * 0.5 - 0.5, epsilon = 1e-12);
    }

    #[test]
    fn energy_weighted_constants_follow_the_segment_rule() {
        // E_ref = 1, E_max = 5. Segment 0 tops at 2, so alpha = 3/4.
        let ks = energy_weighted_constants(array![0.0, 2.0, 5.0, 1.0].view(), 0.97, 9.7);
        assert_eq!(ks.len(), 3);
        assert_abs_diff_eq!(ks[0], 0.25 * 9.7 + 0.75 * 0.97, epsilon = 1e-12);
        assert_abs_diff_eq!(ks[1], 9.7, epsilon = 1e-12);
        assert_abs_diff_eq!(ks[2], 9.7, epsilon = 1e-12);
        // A segment no higher than the higher endpoint stays soft.
        let ks = energy_weighted_constants(array![3.0, 1.0, 4.0, 0.5, 3.0].view(), 1.0, 10.0);
        assert_abs_diff_eq!(ks[0], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(ks[1], 10.0, epsilon = 1e-12);
        assert_abs_diff_eq!(ks[2], 10.0, epsilon = 1e-12);
        assert_abs_diff_eq!(ks[3], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn the_lower_endpoint_reference_stiffens_segments_between_the_endpoints() {
        // Energies 0, 1, 3, 2: E_max = 3. From the lower endpoint E_ref = 0,
        // span 3, so segment 0 (top 1) has alpha = 2/3; from the higher
        // endpoint E_ref = 2 and segment 0 is not above it.
        let e = array![0.0, 1.0, 3.0, 2.0];
        let lower =
            energy_weighted_constants_from(e.view(), 1.0, 10.0, EnergyReference::LowerEndpoint);
        assert_abs_diff_eq!(lower[0], 10.0 / 3.0 + 2.0 / 3.0, epsilon = 1e-12);
        assert_abs_diff_eq!(lower[1], 10.0, epsilon = 1e-12);
        assert_abs_diff_eq!(lower[2], 10.0, epsilon = 1e-12);
        let higher =
            energy_weighted_constants_from(e.view(), 1.0, 10.0, EnergyReference::HigherEndpoint);
        assert_eq!(higher, energy_weighted_constants(e.view(), 1.0, 10.0));
        assert_abs_diff_eq!(higher[0], 1.0, epsilon = 1e-12);
        // Equal endpoints: the two references are the same energy.
        let level = array![0.5, 2.0, 4.0, 1.0, 0.5];
        assert_eq!(
            energy_weighted_constants_from(level.view(), 1.0, 10.0, EnergyReference::LowerEndpoint),
            energy_weighted_constants_from(
                level.view(),
                1.0,
                10.0,
                EnergyReference::HigherEndpoint
            )
        );
    }

    #[test]
    fn energy_weighted_constants_stay_soft_without_an_interior_peak() {
        let monotonic = energy_weighted_constants(array![0.0, 1.0, 2.0, 3.0].view(), 0.5, 5.0);
        assert_eq!(monotonic, vec![0.5; 3]);
        let flat = energy_weighted_constants(array![1.0, 1.0, 1.0].view(), 0.5, 5.0);
        assert_eq!(flat, vec![0.5; 2]);
        let nan = energy_weighted_constants(array![0.0, f64::NAN, 0.0].view(), 0.5, 5.0);
        assert_eq!(nan, vec![0.5; 2]);
    }

    #[test]
    fn energy_weighted_springs_resolve_at_each_energy_set() {
        let s = SpringKind::EnergyWeighted {
            k_min: 1.0,
            k_max: 9.0,
            reference: EnergyReference::HigherEndpoint,
            ends: EnergyEnds::Window,
        };
        let low = s.at_energies(array![0.0, 4.0, 2.0, 0.0].view());
        let high = s.at_energies(array![0.0, 2.0, 4.0, 0.0].view());
        let (SpringKind::Weighted { ks: a }, SpringKind::Weighted { ks: b }) = (&*low, &*high)
        else {
            panic!("energy-weighted springs resolve to segment constants");
        };
        assert_eq!(a, &vec![9.0, 9.0, 5.0]);
        assert_eq!(b, &vec![5.0, 9.0, 9.0]);
        let uniform = SpringKind::Uniform { k: 2.0 };
        assert!(matches!(
            uniform.at_energies(array![0.0, 1.0, 0.0].view()),
            Cow::Borrowed(SpringKind::Uniform { .. })
        ));
    }

    #[test]
    fn live_onsager_machlup_takes_half_the_force_over_k() {
        let e = array![0.0, 1.0, 0.0];
        let g = array![[1.0, 2.0], [4.0, -6.0], [-2.0, 8.0]];
        let live = SpringKind::OnsagerMachlupLive { k: 2.0 };
        let Cow::Owned(SpringKind::OnsagerMachlup { l_vecs, .. }) =
            live.at_band(e.view(), g.view())
        else {
            panic!("live Onsager-Machlup springs resolve to displacements");
        };
        let want = vec![array![0.0, 0.0], array![-1.0, 1.5], array![0.0, 0.0]];
        assert_eq!(l_vecs, want);
        let soft = onsager_machlup_displacements(g.view(), 0.0);
        assert!(soft.iter().flatten().all(|&v| v == 0.0));
        let held = SpringKind::OnsagerMachlup { k: 2.0, l_vecs };
        assert!(matches!(held.at_band(e.view(), g.view()), Cow::Borrowed(_)));
    }

    #[test]
    fn unresolved_springs_do_not_invent_a_constant() {
        let tangent = array![1.0, 0.0];
        let next = array![0.7, 0.0];
        let prev = array![0.3, 0.0];
        let weighted = SpringKind::EnergyWeighted {
            k_min: 1.0,
            k_max: 9.0,
            reference: EnergyReference::HigherEndpoint,
            ends: EnergyEnds::Window,
        };
        let err = weighted
            .compute(1, tangent.view(), 0.7, 0.3, next.view(), prev.view())
            .unwrap_err();
        assert!(matches!(err, SaddleError::Invalid(_)), "{err}");
        let resolved = weighted.at_energies(array![0.0, 5.0, 0.0].view());
        let force = resolved
            .compute(1, tangent.view(), 0.7, 0.3, next.view(), prev.view())
            .unwrap();
        // The interior image is the peak, so both segments use k_max.
        assert_abs_diff_eq!(force.parallel[0], 9.0 * 0.4, epsilon = 1e-12);
        let live = SpringKind::OnsagerMachlupLive { k: 2.0 };
        assert!(matches!(
            live.compute(1, tangent.view(), 0.7, 0.3, next.view(), prev.view()),
            Err(SaddleError::Invalid(_))
        ));
        let short = SpringKind::Weighted { ks: vec![1.0] };
        assert!(matches!(
            short.compute(1, tangent.view(), 0.5, 0.5, next.view(), prev.view()),
            Err(SaddleError::Shape(_))
        ));
    }

    #[test]
    fn path_ends_change_the_constants_on_an_asymmetric_window() {
        // The window ends are 3 and 4, so the higher-endpoint reference
        // is 4 and the last segment (higher image 4) stays at k_min.
        // The path ends are 0 and 0.5, so that segment is above E_ref
        // and takes a stiffer constant. The lower path endpoint moves
        // the constant again.
        let energies = array![3.0, 5.0, 2.5, 4.0];
        let window = energy_weighted_constants_from_ends(
            energies.view(),
            0.5,
            8.0,
            EnergyReference::HigherEndpoint,
            EnergyEnds::Window,
        );
        let path = energy_weighted_constants_from_ends(
            energies.view(),
            0.5,
            8.0,
            EnergyReference::HigherEndpoint,
            EnergyEnds::at_path(0.0, 0.5),
        );
        assert_ne!(window, path);
        assert_eq!(window[2], 0.5);
        // E_ref = 0.5, E_max = 5. Segments 0 and 1 sit on the peak.
        // Segment 2 tops at 4, so alpha = 1/4.5 and k = 57/9.
        assert_abs_diff_eq!(path[0], 8.0, epsilon = 1e-12);
        assert_abs_diff_eq!(path[1], 8.0, epsilon = 1e-12);
        assert_abs_diff_eq!(path[2], 57.0 / 9.0, epsilon = 1e-12);
        let lower = energy_weighted_constants_from_ends(
            energies.view(),
            0.5,
            8.0,
            EnergyReference::LowerEndpoint,
            EnergyEnds::at_path(0.0, 0.5),
        );
        assert_ne!(path, lower);
        let pending = energy_weighted_constants_from_ends(
            energies.view(),
            0.5,
            8.0,
            EnergyReference::HigherEndpoint,
            EnergyEnds::path(),
        );
        assert_eq!(pending, window);
    }

    /// Eq. (6) of Henkelman, Uberuaga and Jonsson (2000), written from
    /// the paper: `E_i` is the higher energy of the two images that
    /// spring `i` connects, and `E_max` the largest `E_i` of the band.
    fn equation_six(energies: &[f64], e_ref: f64, k_min: f64, k_max: f64) -> Vec<f64> {
        let higher: Vec<f64> = energies
            .windows(2)
            .map(|pair| pair[0].max(pair[1]))
            .collect();
        let e_max = higher.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        higher
            .iter()
            .map(|&e_i| {
                if e_i > e_ref {
                    k_max - (k_max - k_min) * (e_max - e_i) / (e_max - e_ref)
                } else {
                    k_min
                }
            })
            .collect()
    }

    #[test]
    fn the_highest_image_of_the_rule_can_be_an_end_image() {
        let rule = |energies: [f64; 4], reference, ends| {
            energy_weighted_constants_from_ends(
                Array1::from(energies.to_vec()).view(),
                1.0,
                5.0,
                reference,
                ends,
            )
        };
        let assert_close = |got: Vec<f64>, want: [f64; 3], what: &str| {
            assert!(
                got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-12),
                "{what}: {got:?} for {want:?}"
            );
        };
        // E_ref = 3 and E_max = 5, the first image. Only the first segment
        // lies above E_ref.
        assert_close(
            rule(
                [5.0, 1.0, 2.0, 3.0],
                EnergyReference::LowerEndpoint,
                EnergyEnds::Window,
            ),
            [5.0, 1.0, 1.0],
            "lower endpoint",
        );
        // E_ref = 0 and E_max = 5: alpha is 0, 3/5 and 1/5.
        assert_close(
            rule(
                [5.0, 1.0, 2.0, 4.0],
                EnergyReference::HigherEndpoint,
                EnergyEnds::at_path(0.0, 0.0),
            ),
            [5.0, 2.6, 4.2],
            "carried ends",
        );
        // Every band of four images with energies 0 to 4, both references,
        // the ends of the band and three carried pairs.
        for code in 0..5_usize.pow(4) {
            let level = |digit: u32| (code / 5_usize.pow(digit) % 5) as f64;
            let energies = [level(0), level(1), level(2), level(3)];
            for ends in [
                EnergyEnds::Window,
                EnergyEnds::at_path(0.0, 0.0),
                EnergyEnds::at_path(1.5, 0.5),
                EnergyEnds::at_path(0.5, 6.0),
            ] {
                let (left, right) = ends.carried().unwrap_or((energies[0], energies[3]));
                for (reference, e_ref) in [
                    (EnergyReference::HigherEndpoint, left.max(right)),
                    (EnergyReference::LowerEndpoint, left.min(right)),
                ] {
                    let want = equation_six(&energies, e_ref, 1.0, 5.0);
                    assert_close(
                        rule(energies, reference, ends),
                        [want[0], want[1], want[2]],
                        &format!("{energies:?} {reference:?} {ends:?}"),
                    );
                }
            }
        }
    }

    #[test]
    fn a_non_finite_carried_end_stays_at_k_min() {
        let energies = array![3.0, 5.0, 2.5, 4.0];
        let finite = energy_weighted_constants_from_ends(
            energies.view(),
            0.5,
            8.0,
            EnergyReference::HigherEndpoint,
            EnergyEnds::at_path(0.0, 0.5),
        );
        assert_ne!(finite, vec![0.5; 3]);
        for (reactant, product) in [(f64::NAN, 0.5), (0.0, f64::NAN), (f64::INFINITY, 1.0)] {
            for reference in [
                EnergyReference::HigherEndpoint,
                EnergyReference::LowerEndpoint,
            ] {
                let ks = energy_weighted_constants_from_ends(
                    energies.view(),
                    0.5,
                    8.0,
                    reference,
                    EnergyEnds::at_path(reactant, product),
                );
                assert_eq!(ks, vec![0.5; 3], "{reference:?} {reactant} {product}");
            }
        }
    }
}
