//! Compare the two relaxed ends of an IRC with a pair of relaxed references.
//!
//! All four structures use the same atom labels. Translation and proper
//! rotation are free. Atom swaps and reflections change the comparison.
//! Test stationarity, the Hessian index and the energy along the path on
//! the surface separately. This module compares geometries only.

use ndarray::ArrayView1;

use crate::error::SaddleError;
use crate::force_match::{PairUse, pairs_by_radius};
use crate::kabsch::{center_cloud, kabsch_rmsd};

/// Orientation of an assignment to two distinct references.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrcAssignment {
    /// The forward end reaches the reactant and the reverse end the product.
    ForwardReactant,
    /// The forward end reaches the product and the reverse end the reactant.
    ForwardProduct,
    /// A tie, a third basin or a return to the same side.
    Unassigned,
}

/// Structural evidence for a pair of traced ends.
#[derive(Clone, Debug)]
pub struct IrcEndpointMatch {
    /// Labelled RMSD of the two references.
    pub separation: f64,
    /// Rows are forward and reverse. Columns are reactant and product.
    pub rmsd: [[f64; 2]; 2],
    /// Harmonic displacements capped at half the reference separation.
    pub radii: [f64; 2],
    /// The references have distinct labelled bond graphs.
    pub graph_applicable: bool,
    /// Assignment by graph identity alone.
    pub graph: IrcAssignment,
    /// Both uncapped harmonic displacements resolve the two references.
    pub balls_applicable: bool,
    /// Assignment by strict nearest reference within its displacement ball.
    pub balls: IrcAssignment,
    /// Pairs in reactant, product, forward and reverse order, with zero based labels.
    pub bonds: [Vec<[usize; 2]>; 4],
}

impl IrcEndpointMatch {
    /// Use bond changes for a reaction, or labelled displacement for a conformer.
    #[must_use]
    pub fn assignment(&self) -> IrcAssignment {
        if self.graph_applicable {
            self.graph
        } else {
            self.balls
        }
    }
}

fn assign(matches: [[bool; 2]; 2]) -> IrcAssignment {
    match matches {
        [[true, false], [false, true]] => IrcAssignment::ForwardReactant,
        [[false, true], [true, false]] => IrcAssignment::ForwardProduct,
        _ => IrcAssignment::Unassigned,
    }
}

/// Match relaxed IRC ends to relaxed reactant and product minima.
///
/// `frames` holds reactant, product, forward and reverse, each with one
/// Cartesian triple per entry of `radii`. A pair is bonded up to and
/// including `scale * (radii[i] + radii[j])`, even at zero distance.
/// Use the same length unit
/// for coordinates, radii and the ratio of `force_tolerance` to each
/// reference curvature. A zero curvature means no resolved positive mode.
///
/// For identical reference graphs, require each reference separation to
/// exceed both harmonic displacements `2 * force_tolerance / curvature`.
/// Cap each radius at half the separation and require each end to lie
/// strictly inside a different ball. For distinct graphs the graph
/// assignment decides, even if the balls give a different answer.
///
/// # Errors
///
/// Returns an error for a malformed frame, a nonfinite input, a nonpositive
/// radius, scale or tolerance, a negative curvature or a failed rigid fit.
pub fn match_irc_endpoints(
    frames: [&[f64]; 4],
    radii: &[f64],
    scale: f64,
    force_tolerance: f64,
    curvature: [f64; 2],
) -> Result<IrcEndpointMatch, SaddleError> {
    if radii.is_empty()
        || radii.iter().any(|r| !r.is_finite() || *r <= 0.0)
        || !scale.is_finite()
        || scale <= 0.0
        || !force_tolerance.is_finite()
        || force_tolerance <= 0.0
        || curvature.iter().any(|k| !k.is_finite() || *k < 0.0)
    {
        return Err(SaddleError::Invalid("IRC endpoint scales".into()));
    }
    let [r, p, f, b] = frames.map(ArrayView1::from);
    let bonds = [
        pairs_by_radius(r, radii, scale, PairUse::Connectivity)?,
        pairs_by_radius(p, radii, scale, PairUse::Connectivity)?,
        pairs_by_radius(f, radii, scale, PairUse::Connectivity)?,
        pairs_by_radius(b, radii, scale, PairUse::Connectivity)?,
    ];
    let graph_applicable = bonds[0] != bonds[1];
    let graph = assign([2, 3].map(|i| [0, 1].map(|j| bonds[i] == bonds[j])));
    let [r, p, f, b] = [r, p, f, b].map(center_cloud);
    let distance = |x: &[f64], y: &[f64]| kabsch_rmsd(x, y, radii.len());
    let separation = distance(&r, &p)?;
    let rmsd = [
        [distance(&r, &f)?, distance(&p, &f)?],
        [distance(&r, &b)?, distance(&p, &b)?],
    ];
    let harmonic = curvature.map(|k| {
        if k > 0.0 {
            2.0 * (force_tolerance / k)
        } else {
            f64::INFINITY
        }
    });
    let balls_applicable = harmonic.iter().all(|&h| h > 0.0 && h < separation);
    let radii = harmonic.map(|h| h.min(0.5 * separation));
    let balls = if balls_applicable {
        assign(rmsd.map(|row| [0, 1].map(|i| row[i] < row[1 - i] && row[i] < radii[i])))
    } else {
        IrcAssignment::Unassigned
    };
    Ok(IrcEndpointMatch {
        separation,
        rmsd,
        radii,
        graph_applicable,
        graph,
        balls_applicable,
        balls,
        bonds,
    })
}
