//! C interface for comparing two relaxed IRC ends with two references.

use crate::irc::endpoints::{IrcAssignment, match_irc_endpoints};

use super::{
    RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR, RGSADDLE_INVALID_PARAMETER, RGSADDLE_OK, RGSADDLE_SHAPE,
    RgsaddleVersion, f64_len, stencil,
};

/// Structural assignment, with forward and reverse rows and reactant and product columns.
#[repr(C)]
pub struct RgsaddleIrcMatch {
    /// ABI of the library writing this report.
    pub version: RgsaddleVersion,
    /// Reserved, always zero.
    pub flags: u64,
    /// Labelled reference separation.
    pub separation: f64,
    /// Row major labelled RMSDs.
    pub rmsd: [[f64; 2]; 2],
    /// Displacement limits for the two references.
    pub radii: [f64; 2],
    /// One for distinct reference graphs.
    pub graph_applicable: i32,
    /// One if the two harmonic regions can be resolved.
    pub balls_applicable: i32,
    /// Graph orientation.
    pub graph: i32,
    /// Displacement orientation.
    pub balls: i32,
    /// Selected orientation.
    pub assignment: i32,
}

fn orientation(a: IrcAssignment) -> i32 {
    match a {
        IrcAssignment::ForwardReactant => 1,
        IrcAssignment::ForwardProduct => -1,
        IrcAssignment::Unassigned => 0,
    }
}

/// Look up the single bond covalent radius in angstrom.
///
/// # Safety
/// `out` must be null or point to one writable double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_covalent_radius(z: i32, out: *mut f64) -> i32 {
    let Some(radius) = u8::try_from(z).ok().and_then(crate::covalent_radius) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    unsafe { out.write(radius) };
    RGSADDLE_OK
}

/// Compare two relaxed IRC ends in fixed atom order. No surface calls.
///
/// # Safety
/// The four coordinates each span `3 * n_atoms` doubles. `radii` spans
/// `n_atoms` doubles. `out` must be writable. If supplied, `bond_masks`
/// spans `n_atoms * (n_atoms - 1) / 2` bytes. The output buffers must
/// be disjoint from one another and from all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_match_endpoints(
    n_atoms: i64,
    radii: *const f64,
    scale: f64,
    reactant: *const f64,
    product: *const f64,
    forward: *const f64,
    reverse: *const f64,
    force_tolerance: f64,
    lambda_reactant: f64,
    lambda_product: f64,
    out: *mut RgsaddleIrcMatch,
    bond_masks: *mut u8,
) -> i32 {
    stencil::guard(|| {
        let Some(dof) = f64_len(&[n_atoms, 3]).filter(|&n| n != 0) else {
            return RGSADDLE_SHAPE;
        };
        let n = dof / 3;
        let frames = [reactant, product, forward, reverse];
        if radii.is_null() || frames.iter().any(|p| p.is_null()) || out.is_null() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let count = if bond_masks.is_null() {
            0
        } else {
            let Some(product) = n.checked_mul(n - 1) else {
                return RGSADDLE_SHAPE;
            };
            product / 2
        };
        let pairs = match match_irc_endpoints(
            frames.map(|p| unsafe { std::slice::from_raw_parts(p, dof) }),
            unsafe { std::slice::from_raw_parts(radii, n) },
            scale,
            force_tolerance,
            [lambda_reactant, lambda_product],
        ) {
            Ok(report) => report,
            Err(err) => return stencil::fail(&err),
        };
        if count != 0 {
            let masks = unsafe { std::slice::from_raw_parts_mut(bond_masks, count) };
            masks.fill(0);
            for (bit, bonds) in pairs.bonds.iter().enumerate() {
                for &[i, j] in bonds {
                    // Skip all pairs from rows before i, then the first j - i - 1 in row i.
                    let start = count - (n - i) * (n - i - 1) / 2;
                    masks[start + (j - i - 1)] |= 1 << bit;
                }
            }
        }
        let report = RgsaddleIrcMatch {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            separation: pairs.separation,
            rmsd: pairs.rmsd,
            radii: pairs.radii,
            graph_applicable: i32::from(pairs.graph_applicable),
            balls_applicable: i32::from(pairs.balls_applicable),
            graph: orientation(pairs.graph),
            balls: orientation(pairs.balls),
            assignment: orientation(pairs.assignment()),
        };
        unsafe { out.write(report) };
        RGSADDLE_OK
    })
}
