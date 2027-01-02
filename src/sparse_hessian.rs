//! Sparse Hessian by a direct Curtis-Powell-Reid partition.
//!
//! The atom graph is the sparsity pattern of the Hessian blocks.
//! [`distance2_colouring`] is a greedy smallest-last colouring of that
//! graph: two atoms share a colour only when they are neither neighbours
//! nor joined by a common neighbour. Displacing every atom of one colour
//! along one Cartesian axis then recovers each affected 3x3 block from a
//! single gradient difference (Curtis, Powell, and Reid, IMA J. Appl.
//! Math. 13, 117 (1974), <https://doi.org/10.1093/imamat/13.1.117>).
//! The blocks are symmetrised as `(H + H^T) / 2`.
//!
//! Powell and Toint, SIAM J. Numer. Anal. 16, 1060 (1979),
//! <https://doi.org/10.1137/0716078>, cover both the symmetric direct
//! read and the substitution. This recovery is the direct read.
//! Star colouring (Coleman and Moré, Math. Program. 28, 243 (1984),
//! <https://doi.org/10.1007/BF02612334>) is the direct method that uses
//! symmetry and stays a later option. The distance-2 rule is the direct
//! partition in Gebremedhin, Manne, and Pothen, SIAM Rev. 47, 629 (2005),
//! <https://doi.org/10.1137/S0036144504444711>.
//!
//! [`sparse_hessian`] packs a block of colours into one
//! [`eval_displacements`] call. Colours in the block are independent and
//! run together. After the batch returns, each colour's blocks are
//! written back in colour index order. The block holds as many colours
//! as [`SparseHessianOpts::memory_budget`] can store, and every colour
//! when the whole problem fits. The budget is not the thread count.
//! Each geometry is its own chunk, independent of the thread count.
//! [`SparseHessian`] implements [`rgmin::ApplyHessian`] and exports the
//! same matrix through [`SparseHessian::to_dense`]. The matrix is frozen
//! at the recovery point.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use rgmin::ApplyHessian;
use rgmin::vecops::axpy;

use crate::eigensolve::{exact_eigh, faer_eigh};
use crate::error::SaddleError;
use crate::linalg::modified_gram_schmidt;
use crate::mic::Cell;
use crate::minmode::{FiniteDifference, PointSurface};
use crate::stats::splitmix64;

/// Geometries per parallel chunk. Independent of the rayon thread count.
/// One geometry writes its own energy and gradient slots, so the bits
/// do not depend on this size.
const GEOM_CHUNK: usize = 1;

/// Inner-product chunk. Partials are summed in this index order.
const DOT_CHUNK: usize = 4096;

/// Serial inner product below this length. At this length and above the
/// reduction is chunked, so a rayon `sum` cannot reorder the addends.
const DOT_SERIAL_BELOW: usize = 65536;

#[cfg(test)]
thread_local! {
    static BATCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PHASES: std::cell::Cell<Option<PhaseRecord>> = const { std::cell::Cell::new(None) };
    static RESTARTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
struct PhaseRecord {
    paint: f64,
    eval: f64,
    write: f64,
    sym: f64,
}

/// Full Lanczos basis at or below this dimension, so an index check on a
/// small Hessian matches a dense eigenpair.
const KRYLOV_FULL_MAX: usize = 96;

/// The full matrix is solved at or below this dimension.
const DENSE_MAX: usize = 768;

/// The full matrix is also solved when the lowest `k` pairs are more than
/// one in this many. The restarted Lanczos search costs more from there.
const DENSE_SHARE: usize = 64;

/// Hessian products of the restarted search before it gives up, and the
/// further ones for each pair.
const MATVEC_CAP_BASE: usize = 2000;
const MATVEC_CAP_PER_PAIR: usize = 500;

/// Default bytes for one colour block's geometry and gradient buffers.
const DEFAULT_MEMORY_BUDGET: usize = 256 * 1024 * 1024;

/// Relative residual `||H y - theta y|| / ||H||_est` that locks a Ritz pair.
const LANCZOS_TOL: f64 = 1e-8;

/// Atom-level symmetric sparsity pattern.
///
/// Off-diagonal only. The diagonal block is always present in the
/// Hessian and is not stored as a loop: a periodic image of an atom is
/// the same atom, so a cell smaller than the cutoff does not add an
/// edge. Column indices in each row are sorted and unique.
///
/// `interaction_range` passed to [`SparsityPattern::from_positions`] is
/// `r_c` for a pair potential (the Hessian block vanishes for `r > r_c`),
/// `2 r_c` for an atom-centred many-body model, and `r_c` times the
/// number of layers for a message-passing model.
#[derive(Clone, Debug)]
pub struct SparsityPattern {
    n_atoms: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
}

impl SparsityPattern {
    /// Number of atoms.
    pub fn n_atoms(&self) -> usize {
        self.n_atoms
    }

    /// CSR row pointers, length `n_atoms + 1`.
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// Column indices of off-diagonal neighbours.
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }

    /// Neighbours of `atom`, in ascending index order.
    pub fn neighbors(&self, atom: usize) -> &[usize] {
        let start = self.row_ptr[atom];
        let end = self.row_ptr[atom + 1];
        &self.col_idx[start..end]
    }

    /// Build a pattern from undirected pairs.
    ///
    /// A pair `(i, i)` is dropped. Each stored edge is written in both
    /// directions. Duplicate pairs are stored once.
    pub fn from_adjacency(n_atoms: usize, pairs: &[(usize, usize)]) -> Result<Self, SaddleError> {
        let mut rows = vec![Vec::new(); n_atoms];
        for &(i, j) in pairs {
            if i == j {
                continue;
            }
            if i >= n_atoms || j >= n_atoms {
                return Err(SaddleError::Invalid(
                    "adjacency endpoint out of range".into(),
                ));
            }
            rows[i].push(j);
            rows[j].push(i);
        }
        Ok(pack_rows(rows))
    }

    /// Pairs within `interaction_range + skin`, including the boundary.
    ///
    /// Periodic systems use [`linkcell::pairs_within`] on [`Cell`], and
    /// open clusters (`cell == None`) use [`linkcell::pairs_open`]. Those
    /// lists keep `dist2` strictly below the cutoff squared, so the query
    /// is widened by a relative `1e-12` and a pair is kept when its
    /// squared distance is positive and at most the requested range
    /// squared. A search that cannot run (a mesh that is too fine, or a
    /// periodic image count past 2^24) is returned instead of an empty
    /// pattern. A thin cell, whose partner stencil would allocate a
    /// multi-gigabyte buffer, is enumerated by an image walk bounded by
    /// the cutoff over each width. A periodic image of an atom is not
    /// stored as a loop.
    /// Coordinates are Cartesian, atom-major.
    ///
    /// `skin` is an extra pad. [`SparseHessianOpts::search_skin`] is
    /// `max(2 * step, skin)`, so a neighbour that is still outside the
    /// interaction range cannot enter it while one atom of a probe moves
    /// by `step` and the other stays put.
    pub fn from_positions(
        positions: ArrayView1<f64>,
        cell: Option<&Cell>,
        interaction_range: f64,
        skin: f64,
    ) -> Result<Self, SaddleError> {
        if !(interaction_range.is_finite() && interaction_range > 0.0) {
            return Err(SaddleError::Invalid(
                "interaction range must be positive and finite".into(),
            ));
        }
        if !(skin.is_finite() && skin >= 0.0) {
            return Err(SaddleError::Invalid(
                "sparsity skin must be non-negative and finite".into(),
            ));
        }
        if !positions.len().is_multiple_of(3) {
            return Err(SaddleError::Shape(
                "positions must hold 3 coordinates per atom".into(),
            ));
        }
        if positions.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("positions"));
        }
        let range = interaction_range + skin;
        let n_atoms = positions.len() / 3;
        let mut rows = vec![Vec::new(); n_atoms];
        let points = coords_of(positions);
        visit_cutoff(&points, cell, range, |i, j, _dr| {
            rows[i].push(j);
            rows[j].push(i);
        })?;
        Ok(pack_rows(rows))
    }
}

fn coords_at(positions: ArrayView1<f64>, atom: usize) -> [f64; 3] {
    [
        positions[3 * atom],
        positions[3 * atom + 1],
        positions[3 * atom + 2],
    ]
}

fn coords_of(positions: ArrayView1<f64>) -> Vec<[f64; 3]> {
    match positions.as_slice() {
        Some(raw) => raw.as_chunks::<3>().0.to_vec(),
        None => (0..positions.len() / 3)
            .map(|atom| coords_at(positions, atom))
            .collect(),
    }
}

/// Every image of an unordered pair whose Cartesian distance is within
/// `range`, including the boundary. `dr` points from `i` to that image
/// of `j`, with `i < j`. A lattice image of one atom is not reported.
fn visit_cutoff(
    points: &[[f64; 3]],
    cell: Option<&Cell>,
    range: f64,
    mut visit: impl FnMut(usize, usize, [f64; 3]),
) -> Result<(), SaddleError> {
    let n = points.len();
    if n < 2 || !(range.is_finite() && range > 0.0) {
        return Ok(());
    }
    // The linked-cell list keeps `dist2 < cutoff^2`. Ask slightly past
    // the requested range, then keep the inclusive predicate the rest of
    // this module uses (`d2 <= range^2`).
    let query = widened_cutoff(range);
    let range2 = range * range;
    if let Some(cell) = cell
        && thin_cell_uses_image_walk(cell, n, query)
        && visit_periodic_images(points, cell, range, &mut visit)
    {
        return Ok(());
    }
    let pairs = match cell {
        None => linkcell::pairs_open(points, query, None),
        Some(cell) => linkcell::pairs_within(points, cell, query, None, None, true),
    }
    .map_err(|err| SaddleError::Invalid(format!("neighbour search: {err}")))?;
    for pair in pairs {
        if pair.i >= pair.j || !(pair.dist2 > 0.0 && pair.dist2 <= range2) {
            continue;
        }
        let dr = match cell {
            None => [
                points[pair.j][0] - points[pair.i][0],
                points[pair.j][1] - points[pair.i][1],
                points[pair.j][2] - points[pair.i][2],
            ],
            Some(cell) => {
                let shift = cell.lattice_shift(pair.shift[0], pair.shift[1], pair.shift[2]);
                [
                    points[pair.j][0] + shift[0] - points[pair.i][0],
                    points[pair.j][1] + shift[1] - points[pair.i][1],
                    points[pair.j][2] + shift[2] - points[pair.i][2],
                ]
            }
        };
        visit(pair.i, pair.j, dr);
    }
    Ok(())
}

/// Cutoff passed to the strict linked-cell list so a pair at `range` is returned.
fn widened_cutoff(range: f64) -> f64 {
    let widened = range * (1.0 + 1.0e-12);
    if widened.is_finite() && widened > range {
        widened
    } else {
        range.next_up()
    }
}

/// Linkcell refuses a periodic image product above this (`2^24`).
const LINKCELL_MAX_IMAGES: i64 = 1 << 24;

/// Linkcell refuses a bin product above this.
const LINKCELL_MAX_CELLS: i64 = 16_777_216;

/// Partner stencil past which a thin cell uses the image walk.
///
/// Linkcell clamps the bin edge to the shortest width when that width
/// times 16 is under the cutoff. The long axes then fill with bins of
/// that width, and the partner count over all bins is past this budget,
/// so the search uses the image walk. A shorter axis that is not that
/// flat keeps a coarser edge. An ordinary cell stays on the linked-cell
/// list.
const LINKCELL_PARTNER_BUDGET: i64 = 1_000_000;

struct LinkcellStencil {
    images: i64,
    bins: i64,
    partners: i64,
}

/// Bin edge of a linkcell 0.10 cutoff search that was given no hint.
///
/// `search_edge` takes [`default_edge`] for an ordinary cell and for a
/// cell whose shortest width times 16 is under the cutoff, and
/// `cutoff / `[`thin_split`] when a width is shorter than the cutoff but
/// not that flat. The edge is then held to the cutoff, or to the shortest
/// width on that flat cell. An axis shorter than the edge is one bin.
fn linkcell_bin_edge(cell: &Cell, n: usize, cutoff: f64) -> f64 {
    const THIN_IMAGES: f64 = 16.0;
    let widths = cell.widths();
    let shortest = widths.into_iter().fold(f64::INFINITY, f64::min);
    let flat = shortest * THIN_IMAGES < cutoff;
    let longest = if flat { shortest } else { shortest.max(cutoff) };
    let edge = if shortest < cutoff && !flat {
        cutoff / thin_split(cell, n, cutoff)
    } else {
        default_edge(cell, n, cutoff)
    };
    edge.min(longest)
}

/// Bin edge when the caller did not pass one, outside the [`thin_split`] band.
///
/// `k = round((atoms_per_cell / (2 * 8))^(1/4))` clamped to `1..=6`, and
/// the edge is `cutoff / k`. `8` is the cell-visit cost in units of one
/// candidate check.
fn default_edge(cell: &Cell, n: usize, cutoff: f64) -> f64 {
    const VISIT_COST: f64 = 8.0;
    let mut per = n as f64;
    for width in cell.widths() {
        let cells = (width / cutoff).floor().clamp(1.0, 1.0e7);
        per /= cells;
    }
    let k = (per / (2.0 * VISIT_COST)).sqrt().sqrt();
    let k = if k.is_finite() {
        k.round().clamp(1.0, 6.0)
    } else {
        1.0
    };
    let edge = cutoff / k;
    if edge.is_finite() && edge > 0.0 {
        edge
    } else {
        cutoff
    }
}

/// `k` in `cutoff / k` for a cell with an axis shorter than the cutoff.
///
/// Half steps from 1 to 6. The cost of each `k` is the bins an atom's bin
/// reaches, times the candidates of one, a visit's overhead, and a visit's
/// fixed cost. A slanted cell uses the larger overhead.
fn thin_split(cell: &Cell, n: usize, cutoff: f64) -> f64 {
    const TILE: f64 = 8.0;
    const VISIT_COST: f64 = 8.0;
    let overhead = if cell.is_ortho() { 4.0 } else { 6.0 };
    let widths = cell.widths();
    let (mut best, mut least) = (1.0, f64::INFINITY);
    for halves in 2..=12u8 {
        let k = 0.5 * f64::from(halves);
        let (mut per, mut reached) = (n as f64, 1.0);
        for width in widths {
            let bins = (width * k / cutoff).floor().max(1.0);
            per /= bins;
            reached *= 2.0 * (cutoff * bins / width).ceil() + 1.0;
        }
        let cost = reached * (per.max(TILE) + overhead + VISIT_COST / per);
        if cost < least {
            (best, least) = (k, cost);
        }
        // Smaller bins only add visits from here on.
        if per <= TILE {
            break;
        }
    }
    best
}

/// Estimated images, bins, and partner entries of `pairs_within`.
///
/// `None` when a count is not finite. The caller then leaves the search
/// to linkcell, which reports that input as an error.
fn linkcell_stencil(cell: &Cell, n: usize, cutoff: f64) -> Option<LinkcellStencil> {
    let widths = cell.widths();
    if widths.iter().any(|w| !(w.is_finite() && *w > 0.0)) || !(cutoff.is_finite() && cutoff > 0.0)
    {
        return None;
    }
    let edge = linkcell_bin_edge(cell, n, cutoff);
    if !(edge.is_finite() && edge > 0.0) {
        return None;
    }
    let mut bins = [1i64; 3];
    let mut reach = [1i64; 3];
    let mut images: i64 = 1;
    for a in 0..3 {
        let nbin = (widths[a] / edge).floor().max(1.0);
        if !nbin.is_finite() || nbin > 1_000_000.0 {
            return None;
        }
        bins[a] = nbin as i64;
        let repeats = (cutoff / widths[a]).ceil();
        if !repeats.is_finite() || repeats > i32::MAX as f64 {
            return None;
        }
        let factor = 2 * (repeats as i64) + 1;
        if factor <= 0 || images > LINKCELL_MAX_IMAGES / factor {
            images = LINKCELL_MAX_IMAGES.saturating_add(1);
        } else {
            images *= factor;
        }
        let bin_w = widths[a] / nbin;
        let r = (cutoff / bin_w).ceil();
        if !r.is_finite() || r < 0.0 {
            return None;
        }
        reach[a] = r.min(i32::MAX as f64) as i64;
    }
    let ncell = bins[0].saturating_mul(bins[1]).saturating_mul(bins[2]);
    let mut cube = 1i64;
    for r in reach {
        cube = cube.saturating_mul(2 * r + 1);
    }
    // `keep_dir` drops the zero shift and one side of each opposite
    // pair, so the kept directions are `(cube - 1) / 2`. This estimate
    // is one direction high per bin: it still counts the zero shift.
    // That extra partner keeps the image-walk decision.
    let partners = ncell.saturating_mul(cube / 2 + 1);
    Some(LinkcellStencil {
        images,
        bins: ncell,
        partners,
    })
}

/// True when the linked-cell partner buffer would be huge and the
/// image walk is still a bounded `O(ceil(cutoff / width))` product.
///
/// A mesh linkcell rejects, or an image count past 2^24, stays on the
/// linkcell call so that refusal is returned instead of an empty pattern.
fn thin_cell_uses_image_walk(cell: &Cell, n: usize, cutoff: f64) -> bool {
    let Some(stencil) = linkcell_stencil(cell, n, cutoff) else {
        return false;
    };
    stencil.partners > LINKCELL_PARTNER_BUDGET
        && stencil.images <= LINKCELL_MAX_IMAGES
        && stencil.bins <= LINKCELL_MAX_CELLS
}

/// Images of each unordered pair inside `range`, including the boundary.
///
/// Each position is wrapped into the primary cell before the walk. The
/// shell is centred on the origin, so a pair whose raw coordinates sit
/// many cells outside would otherwise be missed even when a lattice
/// image lies inside `range`. The shell on each axis is
/// `ceil(range / width)` plus four images, the same pad the brute-force
/// oracle uses for a point that still sits in a neighbouring cell.
/// Returns `false` when that shell does not fit in `i32`, and visits
/// nothing.
fn visit_periodic_images(
    points: &[[f64; 3]],
    cell: &Cell,
    range: f64,
    visit: &mut impl FnMut(usize, usize, [f64; 3]),
) -> bool {
    let range2 = range * range;
    let widths = cell.widths();
    let mut reach = [0i32; 3];
    for axis in 0..3 {
        let images = (range / widths[axis].abs().max(1e-15)).ceil();
        if !images.is_finite() || images > (i32::MAX - 4) as f64 {
            return false;
        }
        reach[axis] = images as i32 + 4;
    }
    let wrapped: Vec<[f64; 3]> = points
        .iter()
        .map(|point| cell.cartesian(cell.fractional(*point)))
        .collect();
    let n = wrapped.len();
    for i in 0..n {
        for j in (i + 1)..n {
            for na in -reach[0]..=reach[0] {
                for nb in -reach[1]..=reach[1] {
                    for nc in -reach[2]..=reach[2] {
                        let shift = cell.lattice_shift(na, nb, nc);
                        let dr = [
                            wrapped[j][0] + shift[0] - wrapped[i][0],
                            wrapped[j][1] + shift[1] - wrapped[i][1],
                            wrapped[j][2] + shift[2] - wrapped[i][2],
                        ];
                        let d2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                        if d2 > 0.0 && d2 <= range2 {
                            visit(i, j, dr);
                        }
                    }
                }
            }
        }
    }
    true
}

fn pack_rows(mut rows: Vec<Vec<usize>>) -> SparsityPattern {
    let n_atoms = rows.len();
    let mut row_ptr = Vec::with_capacity(n_atoms + 1);
    let mut col_idx = Vec::new();
    row_ptr.push(0);
    for row in &mut rows {
        row.sort_unstable();
        row.dedup();
        col_idx.append(row);
        row_ptr.push(col_idx.len());
    }
    SparsityPattern {
        n_atoms,
        row_ptr,
        col_idx,
    }
}

/// Distance-2 colouring of an atom graph.
///
/// `lower_bound` is one plus the maximum number of other atoms at
/// graph distance 1 or 2. A greedy colouring uses at most that many
/// colours. Isolated atoms share colour 0.
#[derive(Clone, Debug)]
pub struct Colouring {
    colour: Vec<usize>,
    groups: Vec<Vec<usize>>,
    max_distance2_degree: usize,
}

impl Colouring {
    /// Number of colours. Empty graphs report 0.
    pub fn n_colours(&self) -> usize {
        self.groups.len()
    }

    /// Colour of each atom, in `0..n_colours`.
    pub fn colours(&self) -> &[usize] {
        &self.colour
    }

    /// Atoms of each colour, ascending, colour 0 first.
    pub fn groups(&self) -> &[Vec<usize>] {
        &self.groups
    }

    /// Maximum number of atoms at graph distance 1 or 2 from one atom.
    pub fn max_distance2_degree(&self) -> usize {
        self.max_distance2_degree
    }

    /// `max_distance2_degree + 1`, or 0 when the graph is empty.
    pub fn lower_bound(&self) -> usize {
        if self.colour.is_empty() {
            0
        } else {
            self.max_distance2_degree + 1
        }
    }
}

/// Greedy distance-2 colouring in smallest-last order.
///
/// The vertex of minimum remaining degree is removed first, ties broken
/// by the smaller index. Colouring runs in the reverse of that removal.
/// Each atom takes the smallest colour not used at distance 1 or 2.
pub fn distance2_colouring(pattern: &SparsityPattern) -> Colouring {
    let n = pattern.n_atoms();
    let max_distance2_degree = max_distance2_degree(pattern);
    if n == 0 {
        return Colouring {
            colour: Vec::new(),
            groups: Vec::new(),
            max_distance2_degree,
        };
    }
    let order = smallest_last_order(pattern);
    let colour = greedy_distance2(pattern, &order);
    let n_colours = colour.iter().copied().max().unwrap_or(0) + 1;
    let mut groups = vec![Vec::new(); n_colours];
    for (atom, &c) in colour.iter().enumerate() {
        groups[c].push(atom);
    }
    Colouring {
        colour,
        groups,
        max_distance2_degree,
    }
}

fn max_distance2_degree(pattern: &SparsityPattern) -> usize {
    let n = pattern.n_atoms();
    if n == 0 {
        return 0;
    }
    let mut stamp = vec![0u32; n];
    let mut mark = 1u32;
    let mut max_deg = 0usize;
    for i in 0..n {
        mark = mark.wrapping_add(1);
        if mark == 0 {
            stamp.fill(0);
            mark = 1;
        }
        stamp[i] = mark;
        let mut deg = 0usize;
        for &u in pattern.neighbors(i) {
            if stamp[u] != mark {
                stamp[u] = mark;
                deg += 1;
            }
            for &w in pattern.neighbors(u) {
                if stamp[w] != mark {
                    stamp[w] = mark;
                    deg += 1;
                }
            }
        }
        max_deg = max_deg.max(deg);
    }
    max_deg
}

fn smallest_last_order(pattern: &SparsityPattern) -> Vec<usize> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let n = pattern.n_atoms();
    let mut degree = vec![0usize; n];
    let mut heap = BinaryHeap::with_capacity(n);
    for (i, deg) in degree.iter_mut().enumerate() {
        *deg = pattern.neighbors(i).len();
        heap.push(Reverse((*deg, i)));
    }
    let mut alive = vec![true; n];
    let mut removed = Vec::with_capacity(n);
    while let Some(Reverse((deg, atom))) = heap.pop() {
        if !alive[atom] || degree[atom] != deg {
            continue;
        }
        alive[atom] = false;
        removed.push(atom);
        for &neighbor in pattern.neighbors(atom) {
            if alive[neighbor] {
                degree[neighbor] -= 1;
                heap.push(Reverse((degree[neighbor], neighbor)));
            }
        }
    }
    removed.reverse();
    removed
}

fn greedy_distance2(pattern: &SparsityPattern, order: &[usize]) -> Vec<usize> {
    let n = pattern.n_atoms();
    let mut colour = vec![usize::MAX; n];
    let mut forbidden = vec![0u32; n];
    let mut stamp = 1u32;
    for &v in order {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            forbidden.fill(0);
            stamp = 1;
        }
        for &u in pattern.neighbors(v) {
            if colour[u] != usize::MAX {
                forbidden[colour[u]] = stamp;
            }
            for &w in pattern.neighbors(u) {
                if w != v && colour[w] != usize::MAX {
                    forbidden[colour[w]] = stamp;
                }
            }
        }
        let mut c = 0usize;
        while forbidden[c] == stamp {
            c += 1;
        }
        colour[v] = c;
    }
    colour
}

/// Finite-difference controls for one recovery.
///
/// `step` is the displacement `h`. A central difference truncates as
/// `O(h^2)`. A gradient known to absolute accuracy `eps_g` adds a
/// roundoff `O(eps_g / h)`. Those terms meet near
/// `(3 eps_g / |g'''|)^(1/3)`. On a shifted-force Lennard-Jones line and
/// on the Gupta cluster, with noise-free f64 gradients, the entry error
/// relative to the largest analytic entry falls by about 100 each time
/// `h` drops by 10, from `1e-2` through `1e-5`, and is smallest at
/// `1e-6`. At `1e-4` that sweep is `9.05e-7` for Lennard-Jones and
/// `8.13e-8` for Gupta. The default `1e-4` matches
/// [`crate::nichols::Index1Config`]'s `fd_dr`. An ECnoise estimate of
/// `h` plugs in through the same field.
///
/// `memory_budget` is the byte cap on one colour block's geometry buffer
/// and gradient buffer together. The number of colours in the block is
/// that budget divided by `probes * n_dof * 16`, at least one, and the
/// whole colouring when the product fits. It does not depend on how many
/// threads the caller has.
///
/// `skin` is the pattern pad. Build the pattern with
/// [`SparsityPattern::from_positions`] at
/// `interaction_range + search_skin()`, where [`Self::search_skin`] is
/// `max(2 * step, skin)`.
///
/// The struct is non-exhaustive. Build it with [`Default`] and the
/// `with_*` setters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct SparseHessianOpts {
    /// Forward or central differences for Hessian actions.
    pub difference: FiniteDifference,
    /// Index of the step inside its stage.
    pub step: f64,
    /// The memory budget.
    pub memory_budget: usize,
    /// The skin.
    pub skin: f64,
}

with_setters!(SparseHessianOpts {
    with_difference => difference: val FiniteDifference,
    with_step => step: val f64,
    with_memory_budget => memory_budget: val usize,
    with_skin => skin: val f64,
});

impl SparseHessianOpts {
    /// `max(2 * step, skin)`, the pad added to an interaction range.
    pub fn search_skin(self) -> f64 {
        (2.0 * self.step).max(self.skin)
    }

    /// Size `memory_budget` from live host memory and cgroup limits via
    /// `rgweave_plan::probe::host` and `rgweave_plan::pack::hard_cap`.
    #[must_use]
    pub fn with_host_memory_budget(mut self) -> Self {
        let host = rgweave_plan::probe::host();
        let cap = rgweave_plan::pack::hard_cap(&host, None);
        self.memory_budget = usize::try_from(cap).unwrap_or(usize::MAX).max(1);
        self
    }
}

impl Default for SparseHessianOpts {
    fn default() -> Self {
        Self {
            difference: FiniteDifference::Central,
            step: 1e-4,
            memory_budget: DEFAULT_MEMORY_BUDGET,
            skin: 0.0,
        }
    }
}

/// Recovered atom-block Hessian.
///
/// Storage is CSR of 3x3 blocks, diagonal included, columns sorted.
/// Block `(i, j)` is row-major and was written by the colour of atom
/// `j` before symmetrisation. [`Self::matvec`] and the Lanczos basis
/// walk rows in index order.
///
/// The matrix is frozen at the geometry where it was recovered.
/// [`ApplyHessian::apply_hessian`] does not rebuild it. A position or a
/// vector whose length is not [`Self::dof`] panics, including
/// [`Self::matvec`].
#[derive(Clone, Debug)]
pub struct SparseHessian {
    n_atoms: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    blocks: Vec<[f64; 9]>,
    evaluations: usize,
    n_colours: usize,
}

impl SparseHessian {
    /// Atoms in the pattern.
    pub fn n_atoms(&self) -> usize {
        self.n_atoms
    }

    /// Cartesian dimension, `3 * n_atoms`.
    pub fn dof(&self) -> usize {
        self.n_atoms * 3
    }

    /// Surface evaluations used to build the matrix.
    ///
    /// Each atom colour is probed once per Cartesian axis. Central
    /// differences use two sides and forward differences use one, plus
    /// a single centre evaluation for the forward formula. The count is
    /// `n_colours * 3 * sides`, plus one when the difference is forward.
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Atom colours in the partition that produced the blocks.
    ///
    /// [`one_atom_hessian`] reports one colour per atom.
    pub fn n_colours(&self) -> usize {
        self.n_colours
    }

    /// CSR row pointers of the 3x3 blocks, including the diagonal.
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// Block column indices.
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }

    /// Row-major 3x3 blocks, one per stored column.
    pub fn blocks(&self) -> &[[f64; 9]] {
        &self.blocks
    }

    /// One Cartesian entry. Missing blocks read as zero.
    pub fn entry(&self, row: usize, col: usize) -> f64 {
        let n = self.dof();
        if row >= n || col >= n {
            return 0.0;
        }
        let i = row / 3;
        let j = col / 3;
        let a = row % 3;
        let c = col % 3;
        for p in self.row_ptr[i]..self.row_ptr[i + 1] {
            if self.col_idx[p] == j {
                return self.blocks[p][a * 3 + c];
            }
        }
        0.0
    }

    /// `y = H v` in row order. No surface evaluation.
    ///
    /// A vector whose length is not [`Self::dof`] panics. The matrix is
    /// frozen at the recovery point.
    pub fn matvec(&self, v: ArrayView1<f64>) -> Array1<f64> {
        let n = self.dof();
        assert_eq!(
            v.len(),
            n,
            "SparseHessian is frozen at the recovery point and the vector length must match"
        );
        let mut y = Array1::zeros(n);
        for i in 0..self.n_atoms {
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col_idx[p];
                let block = &self.blocks[p];
                for a in 0..3 {
                    let mut sum = 0.0;
                    for c in 0..3 {
                        sum += block[a * 3 + c] * v[3 * j + c];
                    }
                    y[3 * i + a] += sum;
                }
            }
        }
        y
    }

    /// Dense export in Cartesian order. Entries outside the pattern are zero.
    pub fn to_dense(&self) -> Array2<f64> {
        let n = self.dof();
        let mut h = Array2::zeros((n, n));
        for i in 0..self.n_atoms {
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col_idx[p];
                let block = &self.blocks[p];
                for a in 0..3 {
                    for c in 0..3 {
                        h[(3 * i + a, 3 * j + c)] = block[a * 3 + c];
                    }
                }
            }
        }
        h
    }

    /// Lowest `k` eigenpairs of the recovered matrix, for any `k` up to
    /// [`Self::dof`]. Eigenvalues ascend and eigenvectors are columns.
    /// Residuals are `||H y - theta y||`. No surface evaluation.
    ///
    /// At dimension 96 or below the Lanczos basis is the whole space. At
    /// dimension 768 or below, or when `k` is more than one in 64 of the
    /// dimension, the full matrix is solved. Otherwise a restarted Lanczos
    /// search uses [`Self::matvec`] only. It accepts a pair when the
    /// residual is at most `1e-8` times an estimate of `||H||` and every
    /// lower pair of the search has been accepted. It returns the `k` pairs
    /// only after another search, from a fresh vector orthogonal to all of
    /// them, has found nothing lower. Shifts and turns of the whole system
    /// are eigenpairs of the matrix like any other and count among the `k`.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `k` is above the dimension, and
    /// [`SaddleError::Solver`] when the search is not certain of the lowest
    /// `k` pairs within its limit of Hessian products.
    pub fn lowest_eigenpairs(&self, k: usize) -> Result<LowestEigenpairs, SaddleError> {
        let n = self.dof();
        if k == 0 || n == 0 {
            return Ok(LowestEigenpairs {
                values: Array1::zeros(0),
                vectors: Array2::zeros((n, 0)),
                residuals: Array1::zeros(0),
            });
        }
        if k > n {
            return Err(SaddleError::Shape(format!(
                "cannot take {k} lowest eigenpairs of a matrix of dimension {n}"
            )));
        }
        let apply = |v: ArrayView1<f64>| self.matvec(v);
        if n <= KRYLOV_FULL_MAX {
            lanczos_full(&apply, n, k)
        } else if n <= DENSE_MAX || k * DENSE_SHARE > n {
            self.dense_lowest(k)
        } else {
            let cap = MATVEC_CAP_BASE + MATVEC_CAP_PER_PAIR * k;
            lanczos_thick(&apply, n, k, cap)
        }
    }

    fn dense_lowest(&self, k: usize) -> Result<LowestEigenpairs, SaddleError> {
        let (values, vectors) = faer_eigh(&self.to_dense())?;
        let values = values.slice(s![..k]).to_owned();
        let vectors = vectors.slice(s![.., ..k]).to_owned();
        let residuals = (0..k)
            .map(|r| residual_length(&|v| self.matvec(v), values[r], vectors.column(r)))
            .collect();
        Ok(LowestEigenpairs {
            values,
            vectors,
            residuals,
        })
    }

    /// Dense Hessian with rigid and excluded directions removed.
    ///
    /// Rows of [`PointSurface::excluded_modes`] are the directions.
    /// They are orthonormalised, then
    /// `H_proj = (I - Q Q^T) H (I - Q Q^T)` is formed in index order.
    /// The product `H Q` is the sparse matvec.
    pub fn project_excluded<S: PointSurface>(
        &self,
        surface: &S,
        x: ArrayView1<f64>,
    ) -> Result<Array2<f64>, SaddleError> {
        let n = self.dof();
        if x.len() != n {
            return Err(SaddleError::Shape(
                "excluded-mode query must match the Hessian".into(),
            ));
        }
        let modes = surface.excluded_modes(x)?;
        if modes.ncols() != n {
            return Err(SaddleError::Shape(
                "excluded modes must have one column per coordinate".into(),
            ));
        }
        if modes.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("excluded modes"));
        }
        if modes.nrows() == 0 {
            return Ok(self.to_dense());
        }
        let q = modified_gram_schmidt(modes.t(), None, 1e-12);
        let nq = q.ncols();
        if nq == 0 {
            return Ok(self.to_dense());
        }
        let mut hq = Array2::zeros((n, nq));
        for k in 0..nq {
            let hv = self.matvec(q.column(k));
            for i in 0..n {
                hq[(i, k)] = hv[i];
            }
        }
        let mut gram = Array2::zeros((nq, nq));
        for a in 0..nq {
            for b in 0..nq {
                gram[(a, b)] = fixed_dot(q.column(a), hq.column(b));
            }
        }
        let mut qm = Array2::zeros((n, nq));
        for i in 0..n {
            for b in 0..nq {
                let mut sum = 0.0;
                for a in 0..nq {
                    sum += q[(i, a)] * gram[(a, b)];
                }
                qm[(i, b)] = sum;
            }
        }
        let mut h = self.to_dense();
        for i in 0..n {
            for j in 0..n {
                let mut corr = 0.0;
                for k in 0..nq {
                    corr +=
                        hq[(i, k)] * q[(j, k)] + q[(i, k)] * hq[(j, k)] - qm[(i, k)] * q[(j, k)];
                }
                h[(i, j)] -= corr;
            }
        }
        Ok(h)
    }
}

impl ApplyHessian for SparseHessian {
    fn apply_hessian(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
        assert_eq!(
            x.len(),
            self.dof(),
            "SparseHessian is frozen at the recovery point and the position length must match"
        );
        assert_eq!(
            v.len(),
            self.dof(),
            "SparseHessian is frozen at the recovery point and the vector length must match"
        );
        self.matvec(v)
    }
}

/// Lowest eigenpairs of a frozen Hessian, with Lanczos residuals.
///
/// Non-exhaustive. Read the fields. A later residual or iteration count
/// can be added without a new constructor.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LowestEigenpairs {
    /// The values.
    pub values: Array1<f64>,
    /// The vectors.
    pub vectors: Array2<f64>,
    /// The residuals.
    pub residuals: Array1<f64>,
}

/// Evaluate packed geometries, `n_geom` rows of `n_dof` coordinates.
///
/// Recovery calls this once per colour block. The rows of one block are
/// the Cartesian probes of several colours and run together. A batch
/// evaluator can replace the body. With the `par` feature the rows run
/// one geometry at a time, combined in index order. Without it the same
/// chunks run in order on the calling thread. The chunk size is not the thread
/// count. Write-back of the blocks is outside this function and follows
/// colour index order.
pub fn eval_displacements<S: PointSurface>(
    surface: &S,
    geometries: &[f64],
    n_dof: usize,
    energies: &mut [f64],
    gradients: &mut [f64],
) -> Result<(), SaddleError> {
    if n_dof == 0 {
        if geometries.is_empty() && energies.is_empty() && gradients.is_empty() {
            return Ok(());
        }
        return Err(SaddleError::Shape(
            "a zero-width displacement batch must be empty".into(),
        ));
    }
    if !geometries.len().is_multiple_of(n_dof) {
        return Err(SaddleError::Shape(
            "displacement batch must be a multiple of the dimension".into(),
        ));
    }
    let n_geom = geometries.len() / n_dof;
    if energies.len() != n_geom || gradients.len() != geometries.len() {
        return Err(SaddleError::Shape(
            "displacement batch buffers do not match".into(),
        ));
    }
    if n_geom == 0 {
        return Ok(());
    }
    #[cfg(test)]
    BATCHES.with(|count| count.set(count.get() + 1));
    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        let results: Vec<Result<(), SaddleError>> = geometries
            .par_chunks(n_dof * GEOM_CHUNK)
            .zip(energies.par_chunks_mut(GEOM_CHUNK))
            .zip(gradients.par_chunks_mut(n_dof * GEOM_CHUNK))
            .map(|((geom, energy), gradient)| {
                eval_geometry_chunk(surface, geom, n_dof, energy, gradient)
            })
            .collect();
        for result in results {
            result?;
        }
        Ok(())
    }
    #[cfg(not(feature = "par"))]
    {
        let mut offset = 0usize;
        let mut row = 0usize;
        while offset < geometries.len() {
            let rows = ((geometries.len() - offset) / n_dof).min(GEOM_CHUNK);
            let geom = &geometries[offset..offset + rows * n_dof];
            let energy = &mut energies[row..row + rows];
            let gradient = &mut gradients[offset..offset + rows * n_dof];
            eval_geometry_chunk(surface, geom, n_dof, energy, gradient)?;
            offset += rows * n_dof;
            row += rows;
        }
        Ok(())
    }
}

fn eval_geometry_chunk<S: PointSurface>(
    surface: &S,
    geom: &[f64],
    n_dof: usize,
    energy: &mut [f64],
    gradient: &mut [f64],
) -> Result<(), SaddleError> {
    let rows = geom.len() / n_dof;
    for r in 0..rows {
        let x = ArrayView1::from(&geom[r * n_dof..(r + 1) * n_dof]);
        let (e, g) = surface.eval(x)?;
        if g.len() != n_dof {
            return Err(SaddleError::Shape("surface gradient length changed".into()));
        }
        if !e.is_finite() || g.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("surface"));
        }
        energy[r] = e;
        let dst = &mut gradient[r * n_dof..(r + 1) * n_dof];
        match g.as_slice() {
            Some(src) => dst.copy_from_slice(src),
            None => {
                for (slot, value) in dst.iter_mut().zip(g.iter()) {
                    *slot = *value;
                }
            }
        }
    }
    Ok(())
}

/// Pair blocks of the Hessian action, one per caller pair.
///
/// Block `(i, j)` stores the three products of atom `i`'s Cartesian
/// axes, restricted to atom `j`:
/// `block[axis * 3 + component] = (H e_{i,axis})[j, component]`.
/// This is not a finite difference. A surface with no
/// [`PointSurface::hessian_vector`] is refused; cutoff recovery stays
/// [`sparse_hessian`].
///
/// Pairs are checked with [`SparsityPattern::from_adjacency`]. A
/// self-pair is still returned, in the caller's order.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `x` is not Cartesian triples or an action
/// has the wrong length. [`SaddleError::Invalid`] when a pair leaves the
/// geometry or the surface has no Hessian action. The errors of
/// [`PointSurface::hessian_vector`].
pub fn action_pair_blocks<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    pairs: &[(usize, usize)],
) -> Result<Vec<[f64; 9]>, SaddleError> {
    if !x.len().is_multiple_of(3) {
        return Err(SaddleError::Shape(
            "hessian points are Cartesian triples".into(),
        ));
    }
    let n_atoms = x.len() / 3;
    let _pattern = SparsityPattern::from_adjacency(n_atoms, pairs)?;
    let mut blocks = Vec::with_capacity(pairs.len());
    for &(i, j) in pairs {
        if i >= n_atoms || j >= n_atoms {
            return Err(SaddleError::Invalid(
                "pair atom is outside the geometry".into(),
            ));
        }
        let mut block = [0.0; 9];
        for axis in 0..3 {
            let mut direction = Array1::zeros(x.len());
            direction[i * 3 + axis] = 1.0;
            let image = surface
                .hessian_vector(x, direction.view())?
                .ok_or_else(|| {
                    SaddleError::Invalid(
                        "pair blocks need a Hessian action; this surface has none".into(),
                    )
                })?;
            if image.len() != x.len() {
                return Err(SaddleError::Shape(
                    "Hessian action length does not match the geometry".into(),
                ));
            }
            for component in 0..3 {
                block[axis * 3 + component] = image[j * 3 + component];
            }
        }
        blocks.push(block);
    }
    Ok(blocks)
}

/// Direct CPR recovery from a distance-2 colouring of `pattern`.
pub fn sparse_hessian<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    pattern: &SparsityPattern,
    opts: SparseHessianOpts,
) -> Result<SparseHessian, SaddleError> {
    let colouring = distance2_colouring(pattern);
    recover(surface, x, pattern, colouring.groups(), opts)
}

/// Seed Hessian for a prefactor or an index-1 start.
///
/// Same recovery as [`sparse_hessian`]. [`crate::nichols::Index1Session`]
/// calls this when [`crate::nichols::Index1Config::sparse_pattern`] is
/// set and no Hessian was supplied.
pub fn prefactor_hessian<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    pattern: &SparsityPattern,
    opts: SparseHessianOpts,
) -> Result<SparseHessian, SaddleError> {
    sparse_hessian(surface, x, pattern, opts)
}

/// Per-atom baseline that eOn uses when a potential has no finite cutoff.
///
/// Each atom is its own colour, so columns are not compressed. eOn
/// colours a finite cutoff itself. The blocks and the symmetrisation
/// match [`sparse_hessian`].
pub fn one_atom_hessian<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    pattern: &SparsityPattern,
    opts: SparseHessianOpts,
) -> Result<SparseHessian, SaddleError> {
    let groups: Vec<Vec<usize>> = (0..pattern.n_atoms()).map(|i| vec![i]).collect();
    recover(surface, x, pattern, &groups, opts)
}

fn recover<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    pattern: &SparsityPattern,
    groups: &[Vec<usize>],
    opts: SparseHessianOpts,
) -> Result<SparseHessian, SaddleError> {
    if !(opts.step.is_finite() && opts.step > 0.0) {
        return Err(SaddleError::Invalid(
            "finite-difference step must be positive and finite".into(),
        ));
    }
    if !x.len().is_multiple_of(3) || x.len() / 3 != pattern.n_atoms() {
        return Err(SaddleError::Shape(
            "position length must be three times the pattern atom count".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("position"));
    }
    let n_atoms = pattern.n_atoms();
    let n_dof = n_atoms * 3;
    let sides = match opts.difference {
        FiniteDifference::Forward => 1usize,
        FiniteDifference::Central => 2usize,
    };
    ensure_direct_partition(pattern, groups)?;
    let (row_ptr, col_idx) = block_csr(pattern);
    let mut blocks = vec![[0.0; 9]; col_idx.len()];
    let x_base: Vec<f64> = x.iter().copied().collect();
    let probes = 3 * sides;
    let per_block = colours_in_block(groups.len(), n_dof, probes, opts.memory_budget);
    let n_geom = per_block.saturating_mul(probes);
    let mut geometries = vec![0.0; n_geom.saturating_mul(n_dof)];
    let mut energies = vec![0.0; n_geom];
    let mut gradients = vec![0.0; n_geom.saturating_mul(n_dof)];
    let mut centre = vec![0.0; n_dof];
    let mut evaluations = 0usize;
    if opts.difference == FiniteDifference::Forward && n_dof > 0 {
        let mut energy = [0.0];
        eval_displacements(surface, &x_base, n_dof, &mut energy, &mut centre)?;
        evaluations += 1;
    }
    #[cfg(test)]
    let mut phases = PhaseRecord::default();
    let mut start = 0usize;
    while start < groups.len() {
        let end = (start + per_block).min(groups.len());
        let slice = &groups[start..end];
        let rows = slice.len() * probes;
        #[cfg(test)]
        let paint_started = std::time::Instant::now();
        paint_block(
            &mut geometries[..rows * n_dof],
            &x_base,
            slice,
            opts.step,
            sides,
        );
        #[cfg(test)]
        {
            phases.paint += paint_started.elapsed().as_secs_f64();
        }
        if n_dof > 0 {
            #[cfg(test)]
            let eval_started = std::time::Instant::now();
            eval_displacements(
                surface,
                &geometries[..rows * n_dof],
                n_dof,
                &mut energies[..rows],
                &mut gradients[..rows * n_dof],
            )?;
            #[cfg(test)]
            {
                phases.eval += eval_started.elapsed().as_secs_f64();
            }
            evaluations += rows;
        }
        #[cfg(test)]
        let write_started = std::time::Instant::now();
        for (local, group) in slice.iter().enumerate() {
            for axis in 0..3 {
                let plus = local * probes + axis * sides;
                let gp = &gradients[plus * n_dof..(plus + 1) * n_dof];
                let gm: &[f64] = if sides == 2 {
                    let minus = plus + 1;
                    &gradients[minus * n_dof..(minus + 1) * n_dof]
                } else {
                    &centre
                };
                let scale = if sides == 2 {
                    2.0 * opts.step
                } else {
                    opts.step
                };
                write_axis(
                    pattern,
                    &mut BlockStore {
                        row_ptr: &row_ptr,
                        col_idx: &col_idx,
                        blocks: &mut blocks,
                    },
                    group,
                    axis,
                    gp,
                    gm,
                    scale,
                )?;
            }
        }
        #[cfg(test)]
        {
            phases.write += write_started.elapsed().as_secs_f64();
        }
        start = end;
    }
    #[cfg(test)]
    let sym_started = std::time::Instant::now();
    symmetrise(n_atoms, &row_ptr, &col_idx, &mut blocks)?;
    #[cfg(test)]
    {
        phases.sym += sym_started.elapsed().as_secs_f64();
        PHASES.with(|slot| {
            if slot.get().is_some() {
                slot.set(Some(phases));
            }
        });
    }
    if blocks.iter().flatten().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("sparse Hessian"));
    }
    Ok(SparseHessian {
        n_atoms,
        row_ptr,
        col_idx,
        blocks,
        evaluations,
        n_colours: groups.len(),
    })
}

fn block_csr(pattern: &SparsityPattern) -> (Vec<usize>, Vec<usize>) {
    let n = pattern.n_atoms();
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::new();
    row_ptr.push(0);
    for i in 0..n {
        let mut placed = false;
        for &j in pattern.neighbors(i) {
            if !placed && i < j {
                col_idx.push(i);
                placed = true;
            }
            col_idx.push(j);
        }
        if !placed {
            col_idx.push(i);
        }
        row_ptr.push(col_idx.len());
    }
    (row_ptr, col_idx)
}

fn colours_in_block(n_colours: usize, n_dof: usize, probes: usize, budget: usize) -> usize {
    if n_colours == 0 {
        return 0;
    }
    let per_colour = probes.saturating_mul(n_dof).saturating_mul(16);
    if per_colour == 0 {
        return n_colours;
    }
    (budget / per_colour).max(1).min(n_colours)
}

fn paint_block(
    geometries: &mut [f64],
    base: &[f64],
    groups: &[Vec<usize>],
    step: f64,
    sides: usize,
) {
    let n_dof = base.len();
    let probes = 3 * sides;
    for (local, group) in groups.iter().enumerate() {
        let start = local * probes * n_dof;
        let end = start + probes * n_dof;
        paint_colour(&mut geometries[start..end], base, group, step, sides);
    }
}

fn paint_colour(geometries: &mut [f64], base: &[f64], group: &[usize], step: f64, sides: usize) {
    let n_dof = base.len();
    for axis in 0..3 {
        for side in 0..sides {
            let sign = if side == 0 { 1.0 } else { -1.0 };
            let index = axis * sides + side;
            let dst = &mut geometries[index * n_dof..(index + 1) * n_dof];
            dst.copy_from_slice(base);
            for &atom in group {
                dst[3 * atom + axis] += sign * step;
            }
        }
    }
}

fn ensure_direct_partition(
    pattern: &SparsityPattern,
    groups: &[Vec<usize>],
) -> Result<(), SaddleError> {
    if is_direct_partition(pattern, groups) {
        Ok(())
    } else {
        Err(SaddleError::Invalid(
            "colour is not a direct Curtis-Powell-Reid partition".into(),
        ))
    }
}

/// True when every colour is a direct Curtis-Powell-Reid partition.
///
/// The closed neighbourhood `{j} ∪ N(j)` of the atoms in one colour is
/// pairwise disjoint. Exposed for a later Kani harness.
pub(crate) fn is_direct_partition(pattern: &SparsityPattern, groups: &[Vec<usize>]) -> bool {
    let n = pattern.n_atoms();
    let mut seen = vec![0u32; n];
    let mut generation = 0u32;
    for group in groups {
        generation = generation.wrapping_add(1);
        if generation == 0 {
            seen.fill(0);
            generation = 1;
        }
        let mark = generation;
        for &j in group {
            if j >= n || seen[j] == mark {
                return false;
            }
            seen[j] = mark;
            for &i in pattern.neighbors(j) {
                if i >= n || seen[i] == mark {
                    return false;
                }
                seen[i] = mark;
            }
        }
    }
    true
}

struct BlockStore<'a> {
    row_ptr: &'a [usize],
    col_idx: &'a [usize],
    blocks: &'a mut [[f64; 9]],
}

fn write_axis(
    pattern: &SparsityPattern,
    store: &mut BlockStore<'_>,
    group: &[usize],
    axis: usize,
    gp: &[f64],
    gm: &[f64],
    scale: f64,
) -> Result<(), SaddleError> {
    for &j in group {
        let diag = block_index(store.row_ptr, store.col_idx, j, j)?;
        for alpha in 0..3 {
            store.blocks[diag][alpha * 3 + axis] = (gp[3 * j + alpha] - gm[3 * j + alpha]) / scale;
        }
        for &i in pattern.neighbors(j) {
            let slot = block_index(store.row_ptr, store.col_idx, i, j)?;
            for alpha in 0..3 {
                store.blocks[slot][alpha * 3 + axis] =
                    (gp[3 * i + alpha] - gm[3 * i + alpha]) / scale;
            }
        }
    }
    Ok(())
}

fn block_index(
    row_ptr: &[usize],
    col_idx: &[usize],
    i: usize,
    j: usize,
) -> Result<usize, SaddleError> {
    let start = row_ptr[i];
    let end = row_ptr[i + 1];
    col_idx[start..end]
        .iter()
        .position(|&col| col == j)
        .map(|offset| start + offset)
        .ok_or_else(|| SaddleError::Shape("missing Hessian block".into()))
}

fn symmetrise(
    n_atoms: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    blocks: &mut [[f64; 9]],
) -> Result<(), SaddleError> {
    for i in 0..n_atoms {
        let p = block_index(row_ptr, col_idx, i, i)?;
        let b = blocks[p];
        let mut s = [0.0; 9];
        for a in 0..3 {
            for c in 0..3 {
                s[a * 3 + c] = 0.5 * (b[a * 3 + c] + b[c * 3 + a]);
            }
        }
        blocks[p] = s;
    }
    for i in 0..n_atoms {
        for p in row_ptr[i]..row_ptr[i + 1] {
            let j = col_idx[p];
            if j <= i {
                continue;
            }
            let q = block_index(row_ptr, col_idx, j, i)?;
            let bij = blocks[p];
            let bji = blocks[q];
            let mut sij = [0.0; 9];
            let mut sji = [0.0; 9];
            for a in 0..3 {
                for c in 0..3 {
                    let v = 0.5 * (bij[a * 3 + c] + bji[c * 3 + a]);
                    sij[a * 3 + c] = v;
                    sji[c * 3 + a] = v;
                }
            }
            blocks[p] = sij;
            blocks[q] = sji;
        }
    }
    Ok(())
}

/// Thread-invariant inner product.
///
/// Below [`DOT_SERIAL_BELOW`] the sum is one serial pass. At that length
/// and above, contiguous vectors use `rgweave_rt::reduce_dot` with
/// [`rgweave_ir::Reduction::Exact`] (bit-exact across thread counts), while
/// strided views fall back to index-ordered [`DOT_CHUNK`] partials.
fn fixed_dot(x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
    let n = x.len();
    if n < DOT_SERIAL_BELOW {
        return serial_dot(x, y);
    }
    if let (Some(xs), Some(ys)) = (x.as_slice(), y.as_slice()) {
        #[cfg(feature = "par")]
        let threads = rayon::current_num_threads().max(1);
        #[cfg(not(feature = "par"))]
        let threads = 1usize;
        if let Ok(val) = rgweave_rt::reduce_dot(
            &rgweave_rt::Local,
            xs,
            ys,
            rgweave_ir::Reduction::Exact,
            threads,
        ) {
            return val;
        }
    }
    let mut sum = 0.0;
    for partial in chunk_partials(x, y) {
        sum += partial;
    }
    sum
}

fn serial_dot(x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
    let mut sum = 0.0;
    for i in 0..x.len() {
        sum += x[i] * y[i];
    }
    sum
}

fn chunk_partials(x: ArrayView1<f64>, y: ArrayView1<f64>) -> Vec<f64> {
    let starts: Vec<usize> = (0..x.len()).step_by(DOT_CHUNK).collect();
    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        starts
            .into_par_iter()
            .map(|start| chunk_dot(x, y, start))
            .collect()
    }
    #[cfg(not(feature = "par"))]
    {
        starts
            .into_iter()
            .map(|start| chunk_dot(x, y, start))
            .collect()
    }
}

fn chunk_dot(x: ArrayView1<f64>, y: ArrayView1<f64>, start: usize) -> f64 {
    let end = (start + DOT_CHUNK).min(x.len());
    let mut sum = 0.0;
    for i in start..end {
        sum += x[i] * y[i];
    }
    sum
}

/// Every eigenvalue of a symmetric operator of size `n`, ascending:
/// a Lanczos projection with full reorthogonalization run
/// for all `n` steps. The callback maps a vector of length `n` to a
/// vector of the same length. Memory is quadratic in `n`.
pub fn lanczos_spectrum(
    apply: impl Fn(ArrayView1<f64>) -> Array1<f64>,
    n: usize,
) -> Result<Array1<f64>, SaddleError> {
    if n == 0 {
        return Err(SaddleError::Invalid(
            "the Lanczos spectrum needs a non-empty operator".into(),
        ));
    }
    let projection = lanczos_projection(&apply, n)?;
    if projection.diagonal.len() != n {
        return Err(SaddleError::Solver("incomplete Lanczos spectrum".into()));
    }
    #[cfg(feature = "faer")]
    {
        use faer::diag::{DiagMut, DiagRef};
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::{evd::tridiagonal_self_adjoint_evd, temp_mat_scratch};

        // The values-only QR iteration needs two real work columns.
        let mut storage = MemBuffer::new(temp_mat_scratch::<f64>(n, 1).array(2));
        let mut values = vec![0.0; n];
        tridiagonal_self_adjoint_evd(
            DiagRef::from_slice(&projection.diagonal),
            DiagRef::from_slice(&projection.off_diagonal),
            DiagMut::from_slice_mut(&mut values),
            None,
            faer::Par::Seq,
            MemStack::new(&mut storage),
            Default::default(),
        )
        .map_err(|_| SaddleError::Solver("tridiagonal spectrum did not converge".into()))?;
        Ok(Array1::from(values))
    }
    #[cfg(not(feature = "faer"))]
    {
        Ok(exact_eigh(projection.matrix().view())?.0)
    }
}

struct LanczosProjection {
    basis: Vec<Array1<f64>>,
    diagonal: Vec<f64>,
    off_diagonal: Vec<f64>,
}

impl LanczosProjection {
    fn matrix(&self) -> Array2<f64> {
        let mut matrix = Array2::from_diag(&ArrayView1::from(self.diagonal.as_slice()));
        for (j, &beta) in self.off_diagonal.iter().enumerate() {
            matrix[(j, j + 1)] = beta;
            matrix[(j + 1, j)] = beta;
        }
        matrix
    }
}

fn lanczos_projection(
    apply: &impl Fn(ArrayView1<f64>) -> Array1<f64>,
    n: usize,
) -> Result<LanczosProjection, SaddleError> {
    let m = n;
    let mut basis: Vec<Array1<f64>> = Vec::with_capacity(m);
    basis.push(lanczos_start(n));
    let mut diagonal = Vec::with_capacity(m);
    let mut off_diagonal = Vec::with_capacity(m - 1);
    for j in 0..m {
        let mut w = apply(basis[j].view());
        if w.len() != n {
            return Err(SaddleError::Shape("Hessian action length changed".into()));
        }
        let alpha = reorthogonalise(&mut w, &basis[..=j]);
        diagonal.push(alpha);
        if j + 1 == m {
            break;
        }
        let beta = fixed_dot(w.view(), w.view()).sqrt();
        if beta <= 1e-12 * (1.0 + alpha.abs()) {
            match orthogonal_direction(&basis[..=j], n) {
                Some(next) => {
                    off_diagonal.push(0.0);
                    basis.push(next);
                }
                None => break,
            }
        } else {
            w.mapv_inplace(|a| a / beta);
            off_diagonal.push(beta);
            basis.push(w);
        }
    }
    Ok(LanczosProjection {
        basis,
        diagonal,
        off_diagonal,
    })
}

fn lanczos_full(
    apply: &impl Fn(ArrayView1<f64>) -> Array1<f64>,
    n: usize,
    k: usize,
) -> Result<LowestEigenpairs, SaddleError> {
    let projection = lanczos_projection(apply, n)?;
    let (vals, vecs) = exact_eigh(projection.matrix().view())?;
    let basis = projection.basis;
    let m = basis.len();
    let take = k.min(m);
    let mut out_vals = Array1::zeros(take);
    let mut out_vecs = Array2::zeros((n, take));
    let mut residuals = Array1::zeros(take);
    for r in 0..take {
        out_vals[r] = vals[r];
        let mut y = Array1::zeros(n);
        for t_i in 0..m {
            axpy(vecs[(t_i, r)], basis[t_i].view(), &mut y);
        }
        let norm = fixed_dot(y.view(), y.view()).sqrt();
        if norm > 0.0 {
            y.mapv_inplace(|a| a / norm);
        }
        let hy = apply(y.view());
        let mut residual = hy;
        axpy(-vals[r], y.view(), &mut residual);
        residuals[r] = fixed_dot(residual.view(), residual.view()).sqrt();
        for i in 0..n {
            out_vecs[(i, r)] = y[i];
        }
    }
    Ok(LowestEigenpairs {
        values: out_vals,
        vectors: out_vecs,
        residuals,
    })
}

fn lanczos_thick(
    apply: &impl Fn(ArrayView1<f64>) -> Array1<f64>,
    n: usize,
    k: usize,
    cap: usize,
) -> Result<LowestEigenpairs, SaddleError> {
    let cycle = k + k.max(32);
    let search = LowestSearch {
        k,
        cap,
        cycle,
        first_test: cycle,
        tol: None,
        random: 0,
    };
    let found = search.run(|v| Ok(apply(v)), lanczos_start(n))?;
    if found.unfinished.is_some() {
        return Err(SaddleError::Solver(format!(
            "the lowest {k} eigenpairs are not certain after {cap} Hessian products"
        )));
    }
    let mut vectors = Array2::zeros((n, k));
    let mut residuals = Array1::zeros(k);
    for (column, (value, y, _)) in found.pairs.iter().enumerate() {
        vectors.column_mut(column).assign(y);
        residuals[column] = residual_length(apply, *value, y.view());
    }
    Ok(LowestEigenpairs {
        values: found.pairs.iter().map(|pair| pair.0).collect(),
        vectors,
        residuals,
    })
}

/// Restarted Lanczos search for the `k` lowest pairs of an operator that is
/// known by its products only.
///
/// A converged pair is not proof that it is among the lowest: the first
/// one to converge can lie at the upper end of the spectrum, and one start
/// vector finds a repeated eigenvalue only once. So a pair is accepted only
/// when every lower one of its search has been. With `k` accepted pairs a
/// new search starts from a fresh vector orthogonal to them. The answer is
/// certain when the lowest pair of that search has converged and does not
/// lie below the highest accepted one. Otherwise it takes that one's place
/// and the next fresh search begins.
pub(crate) struct LowestSearch {
    pub(crate) k: usize,
    /// Products before the search gives up.
    pub(crate) cap: usize,
    /// Vectors held before a restart.
    pub(crate) cycle: usize,
    /// Vectors at the first test of a cycle. The next tests follow after
    /// `k` or an eighth more, whichever is more.
    pub(crate) first_test: usize,
    /// Largest residual of an accepted pair, raised to the accuracy of the
    /// products. `None` is `LANCZOS_TOL` times an estimate of `||H||`.
    pub(crate) tol: Option<f64>,
    /// State of the pseudorandom fresh vectors.
    pub(crate) random: u64,
}

/// Eigenvalue, unit eigenvector and `||H y - theta y||`.
pub(crate) type Pair = (f64, Array1<f64>, f64);

pub(crate) struct LowestFound {
    /// The `k` lowest pairs found, ascending.
    pub(crate) pairs: Vec<Pair>,
    pub(crate) products: usize,
    /// Set when the search gave up. A lower pair can then be missing.
    pub(crate) unfinished: Option<Unfinished>,
}

pub(crate) struct Unfinished {
    /// Largest residual of the `k` pairs and, when one was looked for, of the
    /// lowest candidate below them.
    pub(crate) residual: f64,
    /// All `k` pairs had converged, and the search for a lower one was open.
    pub(crate) checking: bool,
}

impl LowestSearch {
    pub(crate) fn run(
        &self,
        mut apply: impl FnMut(ArrayView1<f64>) -> Result<Array1<f64>, SaddleError>,
        start: Array1<f64>,
    ) -> Result<LowestFound, SaddleError> {
        let (n, k, cap) = (start.len(), self.k, self.cap);
        let cycle = self.cycle.min(n);
        let keep = k + 4;
        let mut products = 0usize;
        let mut norm_est = 0.0f64;
        let mut accepted: Vec<Pair> = Vec::new();
        let mut vectors: Vec<Array1<f64>> = Vec::new();
        let mut random = self.random;
        let mut seed = vec![start];

        while vectors.len() < n {
            let checking = accepted.len() == k;
            let wanted = if checking { 1 } else { k - accepted.len() };
            let longest = cycle.min(n - vectors.len());
            let mut m = self.first_test.max(wanted).min(longest);
            let mut basis: Vec<Array1<f64>> = Vec::new();
            for mut next in seed.drain(..) {
                let before = fixed_dot(next.view(), next.view()).sqrt();
                let norm = orthogonalize_against_both(&mut next, &vectors, &basis);
                if norm > 1e-8 * before && basis.len() < longest {
                    next.mapv_inplace(|value| value / norm);
                    basis.push(next);
                }
            }
            if basis.is_empty() {
                basis.push(fresh_direction(&mut random, &vectors, &basis, n)?);
            }
            m = m.max(basis.len());
            let mut applied: Vec<Array1<f64>> = Vec::with_capacity(m);
            let mut projected = Array2::zeros((m, m));
            let mut projected_to = 0usize;
            loop {
                while applied.len() < m && products < cap {
                    if applied.len() == basis.len() {
                        let mut direction = applied[basis.len() - 1].clone();
                        let beta = orthogonalize_against_both(&mut direction, &vectors, &basis);
                        if beta <= 1e-12 * norm_est {
                            basis.push(fresh_direction(&mut random, &vectors, &basis, n)?);
                        } else {
                            direction.mapv_inplace(|value| value / beta);
                            basis.push(direction);
                        }
                    }
                    let image = apply(basis[applied.len()].view())?;
                    products += 1;
                    if image.len() != n {
                        return Err(SaddleError::Shape("Hessian action length changed".into()));
                    }
                    norm_est = norm_est.max(fixed_dot(image.view(), image.view()).sqrt());
                    applied.push(image);
                }
                m = applied.len();
                if m > projected.nrows() {
                    let size = (2 * m).min(longest);
                    let mut larger = Array2::zeros((size, size));
                    larger
                        .slice_mut(s![..projected_to, ..projected_to])
                        .assign(&projected.slice(s![..projected_to, ..projected_to]));
                    projected = larger;
                }
                for j in 0..m {
                    for i in (if j < projected_to { projected_to } else { 0 })..m {
                        projected[(i, j)] = fixed_dot(basis[i].view(), applied[j].view());
                    }
                }
                projected_to = m;
                let block = projected.slice(s![..m, ..m]);
                let limit = match self.tol {
                    Some(tol) => tol.max(product_accuracy(block, norm_est, n)),
                    None => LANCZOS_TOL * norm_est,
                };
                // `exact_eigh` symmetrises it.
                let vecs = if m == 0 {
                    Array2::zeros((0, 0))
                } else {
                    exact_eigh(block)?.1
                };
                // The pair, and the part of its residual outside `vectors`.
                let ritz = |r: usize| -> (Pair, f64) {
                    let mut y = Array1::zeros(n);
                    let mut hy = Array1::zeros(n);
                    for i in 0..m {
                        axpy(vecs[(i, r)], basis[i].view(), &mut y);
                        axpy(vecs[(i, r)], applied[i].view(), &mut hy);
                    }
                    let norm = fixed_dot(y.view(), y.view()).sqrt();
                    y.mapv_inplace(|value| value / norm);
                    hy.mapv_inplace(|value| value / norm);
                    let value = fixed_dot(y.view(), hy.view());
                    axpy(-value, y.view(), &mut hy);
                    let residual = fixed_dot(hy.view(), hy.view()).sqrt();
                    orthogonalize_against(&mut hy, &vectors);
                    let open = fixed_dot(hy.view(), hy.view()).sqrt();
                    ((value, y, residual), open)
                };
                // With the accepted pairs the basis then spans the space.
                let spans = m == n - vectors.len();
                let mut found: Vec<Pair> = Vec::new();
                for r in 0..m {
                    if found.len() == wanted || seed.len() == keep {
                        break;
                    }
                    let (pair, open) = ritz(r);
                    if seed.is_empty() && (open <= limit || spans) {
                        found.push(pair);
                    } else if m < longest && products < cap {
                        break;
                    } else {
                        seed.push(pair.1);
                    }
                }
                let complete = found.len() == wanted;
                if !complete && m < longest && products < cap {
                    m = (m + k.max(m / 8)).min(longest);
                    continue;
                }
                if checking && complete {
                    let mut highest = 0;
                    for (i, other) in accepted.iter().enumerate() {
                        if other.0 > accepted[highest].0 {
                            highest = i;
                        }
                    }
                    if found[0].0 >= accepted[highest].0 - limit {
                        return Ok(LowestFound::new(accepted, products, None));
                    }
                    accepted.swap_remove(highest);
                    vectors.swap_remove(highest);
                } else if products + seed.len() >= cap && !(complete && spans) {
                    // Too few products are left to test again.
                    let mut residual = accepted.iter().fold(0.0f64, |a, pair| a.max(pair.2));
                    for r in 0..wanted.min(m) {
                        residual = residual.max(ritz(r).0.2);
                    }
                    let unfinished = Unfinished {
                        residual,
                        checking: checking || complete,
                    };
                    accepted.extend((0..k.min(m)).map(|r| ritz(r).0));
                    let mut found = LowestFound::new(accepted, products, Some(unfinished));
                    found.pairs.truncate(k);
                    return Ok(found);
                }
                for pair in found {
                    vectors.push(pair.1.clone());
                    accepted.push(pair);
                }
                if complete {
                    seed.clear();
                    if spans && !checking {
                        return Ok(LowestFound::new(accepted, products, None));
                    }
                }
                if !seed.is_empty() {
                    // The next vector of the finished cycle. The residual of a
                    // kept vector points the same way, but is short once it
                    // converges.
                    let mut next = applied.swap_remove(m - 1);
                    let norm = orthogonalize_against_both(&mut next, &vectors, &basis);
                    if norm > 1e-12 * norm_est {
                        seed.push(next);
                    }
                }
                break;
            }
            #[cfg(test)]
            RESTARTS.with(|count| count.set(count.get() + 1));
        }
        Ok(LowestFound::new(accepted, products, None))
    }
}

impl LowestFound {
    fn new(mut pairs: Vec<Pair>, products: usize, unfinished: Option<Unfinished>) -> Self {
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self {
            pairs,
            products,
            unfinished,
        }
    }
}

/// Residual that more products cannot reduce: rounding, and the error of
/// each product as the asymmetry of `V^T H V` shows it.
fn product_accuracy(projected: ArrayView2<f64>, norm: f64, n: usize) -> f64 {
    let m = projected.nrows();
    let mut sum = 0.0;
    for i in 0..m {
        for j in 0..i {
            sum += (projected[(i, j)] - projected[(j, i)]).powi(2);
        }
    }
    let pairs = (m * m.saturating_sub(1) / 2).max(1) as f64;
    let entry = (sum / pairs).sqrt();
    4.0 * entry * (n as f64).sqrt() + 16.0 * f64::EPSILON * norm
}

/// `||H y - theta y||`.
fn residual_length(
    apply: &impl Fn(ArrayView1<f64>) -> Array1<f64>,
    theta: f64,
    y: ArrayView1<f64>,
) -> f64 {
    let mut residual = apply(y);
    axpy(-theta, y, &mut residual);
    fixed_dot(residual.view(), residual.view()).sqrt()
}

/// Unit vector with pseudorandom entries, orthogonal to `accepted` and
/// `basis`. A coordinate axis would not do: its part in a wanted vector
/// can be zero.
fn fresh_direction(
    state: &mut u64,
    accepted: &[Array1<f64>],
    basis: &[Array1<f64>],
    n: usize,
) -> Result<Array1<f64>, SaddleError> {
    for _ in 0..8 {
        let mut v = Array1::from_shape_fn(n, |_| {
            (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        });
        let norm = orthogonalize_against_both(&mut v, accepted, basis);
        if norm > 1e-6 {
            v.mapv_inplace(|value| value / norm);
            return Ok(v);
        }
    }
    Err(SaddleError::Solver(
        "no start direction is left for the lowest eigenpairs".into(),
    ))
}

fn orthogonalize_against(w: &mut Array1<f64>, basis: &[Array1<f64>]) {
    if basis.is_empty() {
        return;
    }
    for _pass in 0..2 {
        for q in basis {
            let coeff = fixed_dot(w.view(), q.view());
            axpy(-coeff, q.view(), w);
        }
    }
}

/// Takes both sets out of `w` and returns the length left. The second
/// round takes out what cleaning against one set put back of the other,
/// which counts once a short rest is scaled to unit length.
fn orthogonalize_against_both(
    w: &mut Array1<f64>,
    first: &[Array1<f64>],
    second: &[Array1<f64>],
) -> f64 {
    for _round in 0..2 {
        for q in first.iter().chain(second) {
            let coeff = fixed_dot(w.view(), q.view());
            axpy(-coeff, q.view(), w);
        }
    }
    fixed_dot(w.view(), w.view()).sqrt()
}

fn orthogonal_direction(basis: &[Array1<f64>], n: usize) -> Option<Array1<f64>> {
    for seed in 0..n {
        let mut w = Array1::zeros(n);
        w[seed] = 1.0;
        orthogonalize_against(&mut w, basis);
        let norm = fixed_dot(w.view(), w.view()).sqrt();
        if norm > 1e-12 {
            w.mapv_inplace(|value| value / norm);
            return Some(w);
        }
    }
    None
}

fn reorthogonalise(w: &mut Array1<f64>, basis: &[Array1<f64>]) -> f64 {
    let last = basis.len() - 1;
    let mut alpha = 0.0;
    for _pass in 0..2 {
        for (i, q) in basis.iter().enumerate() {
            let c = fixed_dot(w.view(), q.view());
            if i == last {
                alpha += c;
            }
            axpy(-c, q.view(), w);
        }
    }
    alpha
}

fn lanczos_start(n: usize) -> Array1<f64> {
    let mut v = Array1::zeros(n);
    if n == 0 {
        return v;
    }
    for i in 0..n {
        let t = (i as f64) * 0.618_033_988_749_894_9 + 0.125;
        v[i] = rgsafemath_core::sin_certified(t);
    }
    let scale = fixed_dot(v.view(), v.view()).sqrt();
    if scale > 0.0 {
        v.mapv_inplace(|a| a / scale);
    } else {
        v[0] = 1.0;
    }
    v
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ndarray::{Array1, Array2, array};

    use super::*;
    use crate::eigensolve::exact_eigh;
    use crate::minmode::PointSurface;
    use crate::nichols::{Index1Config, Index1Session};

    fn pair_block(d2: f64, dv: f64, r: f64, u: [f64; 3]) -> [f64; 9] {
        let mut block = [0.0; 9];
        let radial = dv / r;
        for a in 0..3 {
            for c in 0..3 {
                let uu = u[a] * u[c];
                let eye = if a == c { 1.0 } else { 0.0 };
                block[a * 3 + c] = d2 * uu + radial * (eye - uu);
            }
        }
        block
    }

    fn lj_derivs(r: f64, sigma: f64) -> (f64, f64) {
        let s = sigma / r;
        let s2 = s * s;
        let s6 = s2 * s2 * s2;
        let s12 = s6 * s6;
        let dv = 24.0 / r * (s6 - 2.0 * s12);
        let d2 = 24.0 * (26.0 * s12 - 7.0 * s6) / (r * r);
        (dv, d2)
    }

    /// Shifted-force Lennard-Jones. Neighbours come from the geometry.
    struct ShiftedForce {
        sigma: f64,
        rc: f64,
        cell: Option<Cell>,
        calls: AtomicUsize,
    }

    impl ShiftedForce {
        fn open(sigma: f64, rc: f64) -> Self {
            Self {
                sigma,
                rc,
                cell: None,
                calls: AtomicUsize::new(0),
            }
        }

        fn periodic(sigma: f64, rc: f64, cell: Cell) -> Self {
            Self {
                sigma,
                rc,
                cell: Some(cell),
                calls: AtomicUsize::new(0),
            }
        }
    }

    fn shifted_force_derivs(r: f64, sigma: f64, rc: f64) -> Option<(f64, f64, f64)> {
        if !(r > 0.0 && r < rc) {
            return None;
        }
        let (dv, d2) = lj_derivs(r, sigma);
        let (dvc, _) = lj_derivs(rc, sigma);
        let sr2 = (sigma / r) * (sigma / r);
        let sr6 = sr2 * sr2 * sr2;
        let sr12 = sr6 * sr6;
        let energy = 4.0 * (sr12 - sr6);
        let src2 = (sigma / rc) * (sigma / rc);
        let src6 = src2 * src2 * src2;
        let src12 = src6 * src6;
        let vc = 4.0 * (src12 - src6);
        let shifted = energy - vc - (r - rc) * dvc;
        Some((shifted, dv - dvc, d2))
    }

    fn lj_energy(r: f64, sigma: f64) -> f64 {
        let s = sigma / r;
        let s2 = s * s;
        let s6 = s2 * s2 * s2;
        4.0 * (s6 * s6 - s6)
    }

    /// Quintic switch. Value and the first two derivatives vanish at `x = 1`
    /// and match the identity at `x = 0`, so `u * S` is C2 across the cutoff.
    fn quintic_switch(x: f64) -> (f64, f64, f64) {
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x2 * x2;
        let s = 1.0 - 10.0 * x3 + 15.0 * x4 - 6.0 * x4 * x;
        let ds = -30.0 * x2 + 60.0 * x3 - 30.0 * x4;
        let d2s = -60.0 * x + 180.0 * x2 - 120.0 * x3;
        (s, ds, d2s)
    }

    /// Lennard-Jones with a C2 switch on `[ron, rc]`.
    fn switched_lj_derivs(r: f64, sigma: f64, ron: f64, rc: f64) -> Option<(f64, f64, f64)> {
        if !(r > 0.0 && r < rc) {
            return None;
        }
        let energy = lj_energy(r, sigma);
        let (dv, d2) = lj_derivs(r, sigma);
        if r <= ron {
            return Some((energy, dv, d2));
        }
        let width = rc - ron;
        let x = (r - ron) / width;
        let (s, ds_dx, d2s_dx2) = quintic_switch(x);
        let ds = ds_dx / width;
        let d2s = d2s_dx2 / (width * width);
        Some((
            energy * s,
            dv * s + energy * ds,
            d2 * s + 2.0 * dv * ds + energy * d2s,
        ))
    }

    /// Pair Lennard-Jones whose value, force, and curvature vanish at `rc`.
    struct SwitchedLj {
        sigma: f64,
        ron: f64,
        rc: f64,
        cell: Option<Cell>,
        calls: AtomicUsize,
    }

    impl SwitchedLj {
        fn open(sigma: f64, ron: f64, rc: f64) -> Self {
            Self {
                sigma,
                ron,
                rc,
                cell: None,
                calls: AtomicUsize::new(0),
            }
        }

        fn periodic(sigma: f64, ron: f64, rc: f64, cell: Cell) -> Self {
            Self {
                sigma,
                ron,
                rc,
                cell: Some(cell),
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl PointSurface for SwitchedLj {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let mut g = Array1::zeros(x.len());
            let mut energy = 0.0;
            let points = coords_of(x);
            visit_cutoff(&points, self.cell.as_ref(), self.rc, |i, j, dr| {
                let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                let r = r2.sqrt();
                let Some((pot, dv, _)) = switched_lj_derivs(r, self.sigma, self.ron, self.rc)
                else {
                    return;
                };
                energy += pot;
                for axis in 0..3 {
                    let u = dr[axis] / r;
                    g[3 * i + axis] -= dv * u;
                    g[3 * j + axis] += dv * u;
                }
            })?;
            Ok((energy, g))
        }
    }

    impl PointSurface for ShiftedForce {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let mut g = Array1::zeros(x.len());
            let mut energy = 0.0;
            let points = coords_of(x);
            visit_cutoff(&points, self.cell.as_ref(), self.rc, |i, j, dr| {
                let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                let r = r2.sqrt();
                let Some((pot, dv, _)) = shifted_force_derivs(r, self.sigma, self.rc) else {
                    return;
                };
                energy += pot;
                for axis in 0..3 {
                    let u = dr[axis] / r;
                    g[3 * i + axis] -= dv * u;
                    g[3 * j + axis] += dv * u;
                }
            })?;
            Ok((energy, g))
        }
    }

    fn lj_analytic_blocks(
        positions: ArrayView1<f64>,
        cell: Option<&Cell>,
        sigma: f64,
        rc: f64,
    ) -> std::collections::HashMap<(usize, usize), [f64; 9]> {
        let mut blocks = std::collections::HashMap::new();
        let points = coords_of(positions);
        visit_cutoff(&points, cell, rc, |i, j, dr| {
            let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            let r = r2.sqrt();
            let Some((_, dv, d2)) = shifted_force_derivs(r, sigma, rc) else {
                return;
            };
            let u = [dr[0] / r, dr[1] / r, dr[2] / r];
            let block = pair_block(d2, dv, r, u);
            add_pair_blocks(&mut blocks, i, j, &block);
        })
        .expect("neighbour search");
        blocks
    }

    fn switched_lj_blocks(
        positions: ArrayView1<f64>,
        cell: Option<&Cell>,
        sigma: f64,
        ron: f64,
        rc: f64,
    ) -> std::collections::HashMap<(usize, usize), [f64; 9]> {
        let mut blocks = std::collections::HashMap::new();
        let points = coords_of(positions);
        visit_cutoff(&points, cell, rc, |i, j, dr| {
            let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            let r = r2.sqrt();
            let Some((_, dv, d2)) = switched_lj_derivs(r, sigma, ron, rc) else {
                return;
            };
            let u = [dr[0] / r, dr[1] / r, dr[2] / r];
            let block = pair_block(d2, dv, r, u);
            add_pair_blocks(&mut blocks, i, j, &block);
        })
        .expect("neighbour search");
        blocks
    }

    fn add_pair_blocks(
        blocks: &mut std::collections::HashMap<(usize, usize), [f64; 9]>,
        i: usize,
        j: usize,
        block: &[f64; 9],
    ) {
        add_block(blocks, i, i, block, 1.0);
        add_block(blocks, j, j, block, 1.0);
        add_block(blocks, i, j, block, -1.0);
        add_block(blocks, j, i, block, -1.0);
    }

    fn add_block(
        blocks: &mut std::collections::HashMap<(usize, usize), [f64; 9]>,
        i: usize,
        j: usize,
        block: &[f64; 9],
        scale: f64,
    ) {
        let slot = blocks.entry((i, j)).or_insert([0.0; 9]);
        for (dst, src) in slot.iter_mut().zip(block.iter()) {
            *dst += scale * src;
        }
    }

    /// Largest entrywise gap, divided by the largest absolute analytic entry.
    fn max_analytic_error(
        got: &SparseHessian,
        analytic: &std::collections::HashMap<(usize, usize), [f64; 9]>,
    ) -> f64 {
        let mut scale = 0.0_f64;
        for block in analytic.values() {
            for value in block {
                scale = scale.max(value.abs());
            }
        }
        let mut worst = 0.0_f64;
        for (&(i, j), reference) in analytic {
            let mut stored = [0.0; 9];
            if let Ok(slot) = block_index(got.row_ptr(), got.col_idx(), i, j) {
                stored = got.blocks()[slot];
            }
            for (got_entry, reference_entry) in stored.iter().zip(reference.iter()) {
                worst = worst.max((got_entry - reference_entry).abs());
            }
        }
        for i in 0..got.n_atoms() {
            for p in got.row_ptr()[i]..got.row_ptr()[i + 1] {
                let j = got.col_idx()[p];
                if analytic.contains_key(&(i, j)) {
                    continue;
                }
                for value in &got.blocks()[p] {
                    worst = worst.max(value.abs());
                }
            }
        }
        worst / scale.max(1e-30)
    }

    struct DoubleWell;

    impl PointSurface for DoubleWell {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (xx, y, z) = (x[0], x[1], x[2]);
            let energy = (xx * xx - 1.0).powi(2) + 2.0 * y * y + 2.0 * z * z;
            let g = array![4.0 * xx * (xx * xx - 1.0), 4.0 * y, 4.0 * z];
            Ok((energy, g))
        }
    }

    struct Quadratic;

    impl PointSurface for Quadratic {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok((0.5 * x.dot(&x), x.to_owned()))
        }
    }

    struct Translations<S> {
        inner: S,
    }

    impl<S: PointSurface> PointSurface for Translations<S> {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.inner.eval(x)
        }

        fn excluded_modes(&self, x: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
            let n_atoms = x.len() / 3;
            let mut modes = Array2::zeros((3, x.len()));
            for axis in 0..3 {
                for atom in 0..n_atoms {
                    modes[(axis, 3 * atom + axis)] = 1.0;
                }
            }
            Ok(modes)
        }
    }

    fn assert_distance2(pattern: &SparsityPattern, colouring: &Colouring) {
        assert!(colouring.n_colours() <= colouring.lower_bound());
        let colour = colouring.colours();
        for i in 0..pattern.n_atoms() {
            assert!(pattern.neighbors(i).binary_search(&i).is_err());
            for &j in pattern.neighbors(i) {
                assert_ne!(colour[i], colour[j], "edge {i}-{j}");
            }
            let mut seen = vec![false; pattern.n_atoms()];
            seen[i] = true;
            for &u in pattern.neighbors(i) {
                if !seen[u] {
                    seen[u] = true;
                    assert_ne!(colour[i], colour[u]);
                }
                for &w in pattern.neighbors(u) {
                    if !seen[w] {
                        seen[w] = true;
                        assert_ne!(colour[i], colour[w], "distance-2 {i}-{w}");
                    }
                }
            }
        }
    }

    fn u01(seed: u64, index: u64) -> f64 {
        let mut z = seed.wrapping_add(index.wrapping_mul(0x9E3779B97F4A7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        (z >> 11) as f64 / ((1u64 << 53) as f64)
    }

    #[test]
    fn path_is_distance2_coloured_within_the_bound() {
        let edges = [(0, 1), (1, 2), (2, 3)];
        let pattern = SparsityPattern::from_adjacency(4, &edges).unwrap();
        let colouring = distance2_colouring(&pattern);
        assert_distance2(&pattern, &colouring);
        assert!(colouring.n_colours() <= 3);
        assert!(colouring.lower_bound() >= colouring.n_colours());
    }

    #[test]
    fn isolates_share_a_colour_and_a_self_image_is_not_an_edge() {
        let cell = Cell::ortho(1.0, 1.0, 1.0).unwrap();
        let x = array![0.1, 0.2, 0.3];
        let pattern = SparsityPattern::from_positions(x.view(), Some(&cell), 2.0, 0.0).unwrap();
        assert!(pattern.neighbors(0).is_empty());
        let colouring = distance2_colouring(&pattern);
        assert_eq!(colouring.n_colours(), 1);
        assert_eq!(colouring.lower_bound(), 1);

        let wrapped = array![0.0, 0.0, 0.0, 0.9, 0.0, 0.0];
        let pattern =
            SparsityPattern::from_positions(wrapped.view(), Some(&cell), 0.3, 0.0).unwrap();
        assert_eq!(pattern.neighbors(0), &[1]);
        let colouring = distance2_colouring(&pattern);
        assert_eq!(colouring.n_colours(), 2);
        assert_ne!(colouring.colours()[0], colouring.colours()[1]);
    }

    #[test]
    fn random_cells_respect_the_distance2_bound() {
        for seed in 0..24u64 {
            let n = 1 + (seed % 7) as usize;
            let ax = 1.5 + u01(seed, 1);
            let by = 1.5 + u01(seed, 2);
            let cz = 1.5 + u01(seed, 3);
            let shear = 0.25;
            let cell = if seed % 5 == 0 {
                Cell::ortho(0.45, 0.5, 0.55).unwrap()
            } else {
                Cell::from_vectors(
                    [ax, u01(seed, 4) * shear, u01(seed, 5) * shear],
                    [u01(seed, 6) * shear, by, u01(seed, 7) * shear],
                    [u01(seed, 8) * shear, u01(seed, 9) * shear, cz],
                    [0.0, 0.0, 0.0],
                )
                .unwrap()
            };
            let mut coords = Vec::with_capacity(n * 3);
            for atom in 0..n {
                let s = [
                    u01(seed, 10 + 3 * atom as u64),
                    u01(seed, 11 + 3 * atom as u64),
                    u01(seed, 12 + 3 * atom as u64),
                ];
                let p = cell.cartesian(s);
                coords.extend_from_slice(&p);
            }
            let range = if seed % 5 == 0 {
                1.2
            } else {
                0.3 + u01(seed, 90)
            };
            let positions = Array1::from(coords);
            let pattern =
                SparsityPattern::from_positions(positions.view(), Some(&cell), range, 0.0).unwrap();
            let colouring = distance2_colouring(&pattern);
            assert_distance2(&pattern, &colouring);
            if n == 1 {
                assert!(pattern.neighbors(0).is_empty());
                assert_eq!(colouring.n_colours(), 1);
            }
        }
    }

    #[test]
    fn lj_central_blocks_match_the_analytic_hessian() {
        let coords = array![0.0, 0.0, 0.0, 1.3, 0.0, 0.0, 0.5, 1.2, 0.1, 8.0, 0.2, -0.3,];
        let pattern = SparsityPattern::from_positions(coords.view(), None, 3.0, 0.0).unwrap();
        assert!(pattern.neighbors(3).is_empty());
        let surface = ShiftedForce::open(1.0, 2.5);
        let opts = SparseHessianOpts::default()
            .with_difference(FiniteDifference::Central)
            .with_step(1e-6);
        let got = sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap();
        assert_eq!(got.evaluations(), surface.calls.load(Ordering::Relaxed));
        assert_eq!(
            got.evaluations(),
            got.n_colours() * 3 * 2,
            "central differences have no centre evaluation"
        );

        let analytic = lj_analytic_blocks(coords.view(), None, 1.0, 2.5);
        let err = max_analytic_error(&got, &analytic);
        assert!(err < 1e-5, "relative block error {err}");
        let dense = got.to_dense();
        let n = dense.nrows();
        for i in 0..n {
            for j in 0..n {
                assert_eq!(dense[(i, j)], dense[(j, i)]);
            }
        }
        for col in 0..3 {
            for row in 0..9 {
                assert_eq!(got.entry(row, 9 + col), 0.0);
                assert_eq!(got.entry(9 + col, row), 0.0);
            }
        }
    }

    #[test]
    fn forward_count_includes_one_centre_evaluation() {
        let coords = array![0.0, 0.0, 0.0, 1.3, 0.0, 0.0];
        let pattern = SparsityPattern::from_positions(coords.view(), None, 2.0, 0.0).unwrap();
        let surface = ShiftedForce::open(1.0, 2.5);
        let opts = SparseHessianOpts::default()
            .with_difference(FiniteDifference::Forward)
            .with_step(1e-5);
        let got = sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap();
        assert_eq!(got.evaluations(), got.n_colours() * 3 + 1);
        assert_eq!(got.evaluations(), surface.calls.load(Ordering::Relaxed));
    }

    #[test]
    fn quadratic_forward_and_central_recover_identity() {
        let coords = array![0.2, -0.4, 0.1, 1.0, 0.0, -0.2];
        let pattern = SparsityPattern::from_adjacency(2, &[]).unwrap();
        let colouring = distance2_colouring(&pattern);
        assert_eq!(colouring.n_colours(), 1);
        for difference in [FiniteDifference::Forward, FiniteDifference::Central] {
            let got = sparse_hessian(
                &Quadratic,
                coords.view(),
                &pattern,
                SparseHessianOpts::default()
                    .with_difference(difference)
                    .with_step(1e-4),
            )
            .unwrap();
            let dense = got.to_dense();
            for i in 0..6 {
                for j in 0..6 {
                    let expect = if i == j { 1.0 } else { 0.0 };
                    assert!((dense[(i, j)] - expect).abs() < 1e-12);
                }
            }
            let hv = got.apply_hessian(coords.view(), array![1.0, 0.0, 0.0, 0.0, 2.0, 0.0].view());
            assert!((hv[0] - 1.0).abs() < 1e-12);
            assert!((hv[4] - 2.0).abs() < 1e-12);
        }
    }

    fn lowest_overlap(values: &Array1<f64>, vectors: &Array2<f64>, dense: &Array2<f64>) {
        let (evals, evecs) = exact_eigh(dense.view()).unwrap();
        let gap = (values[0] - evals[0]).abs();
        assert!(gap < 1e-6, "eigenvalue gap {gap}");
        let mut overlap = 0.0;
        for i in 0..vectors.nrows() {
            overlap += vectors[(i, 0)] * evecs[(i, 0)];
        }
        assert!(overlap.abs() > 1.0 - 1e-6, "overlap {overlap}");
    }

    #[test]
    fn double_well_lowest_eigenpair_matches_dense_differences() {
        let x = array![0.0, 0.0, 0.0];
        let pattern = SparsityPattern::from_adjacency(1, &[]).unwrap();
        let step = 1e-5;
        let got = sparse_hessian(
            &DoubleWell,
            x.view(),
            &pattern,
            SparseHessianOpts::default()
                .with_difference(FiniteDifference::Central)
                .with_step(step),
        )
        .unwrap();
        let dense = crate::linalg::finite_difference_hessian(&DoubleWell, x.view(), step).unwrap();
        let solved = got.lowest_eigenpairs(1).unwrap();
        let values = &solved.values;
        let vectors = &solved.vectors;
        lowest_overlap(values, vectors, &dense);
        assert!((values[0] + 4.0).abs() < 1e-8);
        assert!(vectors[(0, 0)].abs() > 0.999);
        let before = got.evaluations();
        let _ = got.lowest_eigenpairs(1).unwrap();
        let _ = got.matvec(x.view());
        assert_eq!(got.evaluations(), before);
    }

    #[test]
    fn lj7_saddle_lowest_eigenpair_matches_dense_differences() {
        let coords = array![
            0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0, 6.0, 6.0,
            0.0, 6.0, 0.0, 6.0,
        ];
        let pattern = SparsityPattern::from_positions(coords.view(), None, 2.0, 0.0).unwrap();
        assert_eq!(pattern.neighbors(0), &[1]);
        let surface = ShiftedForce::open(1.0, 2.5);
        let step = 1e-6;
        let opts = SparseHessianOpts::default()
            .with_difference(FiniteDifference::Central)
            .with_step(step);
        let got = sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap();
        let dense = got.to_dense();
        for i in 0..dense.nrows() {
            for j in 0..dense.ncols() {
                assert_eq!(dense[(i, j)], dense[(j, i)]);
            }
        }
        let reference =
            crate::linalg::finite_difference_hessian(&surface, coords.view(), step).unwrap();
        let solved = got.lowest_eigenpairs(1).unwrap();
        let values = &solved.values;
        let vectors = &solved.vectors;
        lowest_overlap(values, vectors, &reference);
        assert!(values[0] < -1e-3, "lowest curvature {}", values[0]);
    }

    #[test]
    fn projected_hessian_removes_a_translation() {
        let coords = array![0.0, 0.0, 0.0, 1.3, 0.0, 0.0];
        let pattern = SparsityPattern::from_positions(coords.view(), None, 2.0, 0.0).unwrap();
        let surface = Translations {
            inner: ShiftedForce::open(1.0, 2.5),
        };
        let got = sparse_hessian(
            &surface,
            coords.view(),
            &pattern,
            SparseHessianOpts::default()
                .with_difference(FiniteDifference::Central)
                .with_step(1e-6),
        )
        .unwrap();
        let projected = got.project_excluded(&surface, coords.view()).unwrap();
        let n = projected.nrows();
        for axis in 0..3 {
            let mut mode = Array1::zeros(n);
            for atom in 0..2 {
                mode[3 * atom + axis] = 1.0 / 2f64.sqrt();
            }
            let mut rayleigh = 0.0;
            for i in 0..n {
                let mut hv = 0.0;
                for j in 0..n {
                    hv += projected[(i, j)] * mode[j];
                }
                rayleigh += mode[i] * hv;
            }
            assert!(rayleigh.abs() < 1e-8, "axis {axis} rayleigh {rayleigh}");
        }
    }

    #[test]
    fn repeated_recovery_is_bit_identical() {
        let mut raw = Vec::new();
        for i in 0..6 {
            raw.extend_from_slice(&[1.3 * i as f64, 0.0, 0.0]);
        }
        let coords = Array1::from(raw);
        let pattern = SparsityPattern::from_positions(coords.view(), None, 2.0, 0.0).unwrap();
        let surface = ShiftedForce::open(1.0, 2.5);
        let opts = SparseHessianOpts::default()
            .with_difference(FiniteDifference::Central)
            .with_step(1e-6);
        let a = sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap();
        let b = sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap();
        assert_eq!(a.blocks(), b.blocks());
        let one = one_atom_hessian(&surface, coords.view(), &pattern, opts).unwrap();
        assert_eq!(a.blocks(), one.blocks());
        assert!(a.n_colours() < one.n_colours());
    }

    #[test]
    fn index1_uses_the_sparse_seed_only_when_asked() {
        let mut coords = Vec::new();
        for i in 0..5 {
            coords.extend_from_slice(&[1.3 * i as f64, 0.0, 0.0]);
        }
        let x = Array1::from(coords);
        let pattern = SparsityPattern::from_positions(x.view(), None, 2.0, 0.0).unwrap();
        let colouring = distance2_colouring(&pattern);
        assert!(colouring.n_colours() < 5);
        let sparse_surface = ShiftedForce::open(1.0, 2.5);
        let dense_surface = ShiftedForce::open(1.0, 2.5);
        let mut sparse = Index1Session::new(
            Index1Config::default()
                .with_sparse_pattern(pattern)
                .with_force_tol(0.0)
                .with_trust_radius(1e-3)
                .with_fd_dr(1e-4),
            x.clone(),
            None,
            None,
        )
        .unwrap();
        sparse.step(&sparse_surface).unwrap();
        let sparse_calls = sparse_surface.calls.load(Ordering::Relaxed);
        assert_eq!(sparse_calls, colouring.n_colours() * 3 * 2 + 2);

        let mut dense = Index1Session::new(
            Index1Config::default()
                .with_force_tol(0.0)
                .with_trust_radius(1e-3)
                .with_fd_dr(1e-4),
            x,
            None,
            None,
        )
        .unwrap();
        dense.step(&dense_surface).unwrap();
        assert_eq!(dense_surface.calls.load(Ordering::Relaxed), 5 * 3 * 2 + 2);
        assert!(sparse_calls < dense_surface.calls.load(Ordering::Relaxed));
    }

    #[cfg(feature = "par")]
    fn fnv1a(words: &[f64]) -> u64 {
        let mut hash = 0xcbf29ce484222325u64;
        for value in words {
            for byte in value.to_ne_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
        hash
    }

    #[cfg(feature = "par")]
    fn csr_words(h: &SparseHessian) -> Vec<f64> {
        h.blocks().iter().flatten().copied().collect()
    }

    #[cfg(feature = "par")]
    fn eigen_words(h: &SparseHessian) -> Vec<f64> {
        let solved = h.lowest_eigenpairs(1).unwrap();
        let mut words = solved.values.to_vec();
        words.extend(solved.vectors.iter().copied());
        words
    }

    #[cfg(feature = "par")]
    fn with_threads<T>(threads: usize, body: impl FnOnce() -> T + Send) -> T
    where
        T: Send,
    {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(body)
    }

    #[test]
    #[cfg(feature = "par")]
    fn rank_invariant_csr_and_eigenpairs_at_1_2_3_and_8_threads() {
        let a = 2f64.powf(1.0 / 6.0) * 2f64.sqrt();
        let coords = Array1::from(fcc_open(2, 2, 2, a));
        let cell = Cell::ortho(2.0 * a, 2.0 * a, 2.0 * a).unwrap();
        let cutoff = 2.5;
        let opts = SparseHessianOpts::default()
            .with_difference(FiniteDifference::Central)
            .with_step(1e-6);
        let pattern =
            SparsityPattern::from_positions(coords.view(), Some(&cell), cutoff, opts.search_skin())
                .unwrap();
        let surface = ShiftedForce::periodic(1.0, cutoff, cell);
        let mut csr_hashes = Vec::new();
        let mut eigen_hashes = Vec::new();
        for threads in [1usize, 2, 3, 8] {
            let recovered = with_threads(threads, || {
                sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap()
            });
            csr_hashes.push(fnv1a(&csr_words(&recovered)));
            eigen_hashes.push(fnv1a(&eigen_words(&recovered)));
        }
        assert!(csr_hashes.iter().all(|h| *h == csr_hashes[0]));
        assert!(eigen_hashes.iter().all(|h| *h == eigen_hashes[0]));
    }

    #[test]
    #[cfg(feature = "par")]
    fn eigenpair_hash_on_the_full_matrix_and_thick_restart_paths() {
        assert_spring_eigenpairs_match(5, KRYLOV_FULL_MAX, 0);
        assert_spring_eigenpairs_match(7, DENSE_MAX, 0);
    }

    #[test]
    #[cfg(feature = "par")]
    fn eigenpair_hash_above_the_dot_threshold() {
        assert_spring_eigenpairs_match(28, 96, 65536);
    }

    #[cfg(feature = "par")]
    fn assert_spring_eigenpairs_match(nside: usize, above: usize, at_least: usize) {
        let (coords, pattern, springs) = cubic_springs(nside);
        assert!(coords.len() > above, "dof {}", coords.len());
        assert!(coords.len() >= at_least, "dof {}", coords.len());
        let opts = SparseHessianOpts::default();
        let mut hashes = Vec::new();
        for threads in [1usize, 2, 3, 8] {
            let hash = with_threads(threads, || {
                let recovered = sparse_hessian(&springs, coords.view(), &pattern, opts).unwrap();
                let solved = recovered.lowest_eigenpairs(1).unwrap();
                let mut words = solved.values.to_vec();
                words.extend(solved.vectors.iter().copied());
                words.extend(solved.residuals.iter().copied());
                let hash = fnv1a(&words);
                eprintln!(
                    "spring nside {nside} threads {threads} dof {} hash {hash:016x} theta {} residual {}",
                    recovered.dof(),
                    solved.values[0],
                    solved.residuals[0]
                );
                hash
            });
            hashes.push(hash);
        }
        assert!(
            hashes.iter().all(|hash| *hash == hashes[0]),
            "nside {nside} hashes {hashes:?}"
        );
    }

    /// One recovery of a 12³ vacancy, on a private pool, after the global
    /// pool exists. The test counts the work, because the time of the same
    /// 846 surface calls depends on the machine and on how the pair search
    /// is compiled: 89 seconds with `linkcell` at `opt-level` 0, 10 at 3.
    #[test]
    #[cfg(feature = "par")]
    fn colour_block_recovery_of_a_small_vacancy_is_bounded() {
        use rayon::prelude::*;
        use std::collections::BTreeSet;

        let _warm: usize = (0..64usize).into_par_iter().sum();
        let (positions, cell) = fcc_vacancy_cell(12);
        let coords = Array1::from(positions);
        let rc = 2.5;
        let opts = SparseHessianOpts::default();
        let pattern =
            SparsityPattern::from_positions(coords.view(), Some(&cell), rc, opts.search_skin())
                .unwrap();
        let surface = ShiftedForce::periodic(1.0, rc, cell);
        let (recovered, batches) = with_threads(1, || {
            BATCHES.with(|count| count.set(0));
            let recovered = sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap();
            (recovered, BATCHES.with(|count| count.get()))
        });
        let calls = surface.calls.load(Ordering::Relaxed);
        let colours = recovered.n_colours();
        eprintln!(
            "12^3 vacancy atoms {} colours {colours} surface calls {calls} batches {batches}",
            coords.len() / 3
        );

        // In half lattice constants the sites of an fcc crystal are the integer
        // triples with an even sum. The cutoff lies between the fourth shell,
        // where the squares of a triple add up to 8, and the fifth, where they
        // add up to 10. `near` is one site with its neighbours, and `reach`
        // adds the neighbours of those.
        let mut near = Vec::new();
        for h in -2i32..=2 {
            for k in -2i32..=2 {
                for l in -2i32..=2 {
                    if (h + k + l) % 2 == 0 && h * h + k * k + l * l <= 8 {
                        near.push([h, k, l]);
                    }
                }
            }
        }
        let reach: BTreeSet<[i32; 3]> = near
            .iter()
            .flat_map(|a| near.iter().map(move |b| [0, 1, 2].map(|i| a[i] + b[i])))
            .collect();
        // The atoms of `near` all need colours of their own. A greedy colouring
        // finds a free one among as many as `reach` has sites, however large
        // the crystal is. The vacancy only takes neighbours away.
        assert!(
            (near.len()..=reach.len()).contains(&colours),
            "{colours} colours, {} to {} expected",
            near.len(),
            reach.len()
        );
        // Two displacements along each axis for a colour.
        assert_eq!(calls, 6 * colours);
        assert_eq!(recovered.evaluations(), calls);
        // A batch takes as many colours as the budget holds geometries and
        // gradients for, 16 bytes a coordinate.
        let fit = opts.memory_budget / (6 * coords.len() * 16);
        assert_eq!(batches, colours.div_ceil(fit));
        // One block for each site of `near` around each of the 12³ cells of
        // four sites, less the row and the column of the vacancy.
        let sites = 4 * 12 * 12 * 12;
        assert_eq!(
            recovered.blocks().len(),
            sites * near.len() - (2 * near.len() - 1)
        );
    }

    #[test]
    #[cfg(feature = "par")]
    #[ignore = "slow strong-scaling sweep over 97555-atom cells; run with --ignored"]
    fn colour_block_strong_scaling_on_vacancy_cells() {
        let systems = [
            (14usize, "fcc_vacancy_10975_shifted_force"),
            (29, "fcc_vacancy_97555_shifted_force"),
        ];
        let max_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let mut counts = vec![1usize, 2, 4, 8, max_threads];
        counts.sort_unstable();
        counts.dedup();
        if let Ok(out) = std::process::Command::new("lscpu").output() {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                if line.starts_with("CPU(s):")
                    || line.starts_with("Thread(s) per core:")
                    || line.starts_with("Core(s) per socket:")
                    || line.starts_with("Socket(s):")
                {
                    eprintln!("{line}");
                }
            }
        }
        for (n, name) in systems {
            let (positions, cell) = fcc_vacancy_cell(n);
            let coords = Array1::from(positions);
            let rc = 2.5;
            let opts = SparseHessianOpts::default();
            let pattern =
                SparsityPattern::from_positions(coords.view(), Some(&cell), rc, opts.search_skin())
                    .unwrap();
            let surface = ShiftedForce::periodic(1.0, rc, cell);
            let clock = EvalClock {
                inner: &surface,
                samples: std::sync::Mutex::new(Vec::new()),
            };
            let colouring = distance2_colouring(&pattern);
            eprintln!(
                "{name} atoms {} colours {} dof {}",
                coords.len() / 3,
                colouring.n_colours(),
                coords.len()
            );
            let mut samples = vec![Vec::new(); counts.len()];
            let mut eval_times = vec![Vec::new(); counts.len()];
            let mut surface_walls = vec![Vec::new(); counts.len()];
            let mut barriers = vec![Vec::new(); counts.len()];
            let mut paints = vec![Vec::new(); counts.len()];
            let mut assemblies = vec![Vec::new(); counts.len()];
            let mut hashes = Vec::new();
            for _rep in 0..5 {
                for (i, &threads) in counts.iter().enumerate() {
                    let (recovered, phases, wall, evals) = with_threads(threads, || {
                        clock.samples.lock().unwrap().clear();
                        PHASES.with(|slot| slot.set(Some(PhaseRecord::default())));
                        let started = std::time::Instant::now();
                        let recovered =
                            recover(&clock, coords.view(), &pattern, colouring.groups(), opts)
                                .unwrap();
                        let wall = started.elapsed().as_secs_f64();
                        let phases = PHASES.with(|slot| slot.get()).unwrap_or_default();
                        let evals = std::mem::take(&mut *clock.samples.lock().unwrap());
                        (recovered, phases, wall, evals)
                    });
                    samples[i].push(wall);
                    let cpu = evals.iter().sum::<f64>();
                    let surface_wall = cpu / threads as f64;
                    surface_walls[i].push(surface_wall);
                    barriers[i].push((phases.eval - surface_wall).max(0.0));
                    paints[i].push(phases.paint);
                    assemblies[i].push(phases.write + phases.sym);
                    eval_times[i].extend(evals);
                    if hashes.len() == i {
                        hashes.push(fnv1a(&csr_words(&recovered)));
                    }
                }
            }
            assert!(hashes.iter().all(|hash| *hash == hashes[0]));
            let t1 = median(&samples[0]);
            eprintln!("{name} threads median_s min_s max_s efficiency");
            for (i, &threads) in counts.iter().enumerate() {
                let med = median(&samples[i]);
                let min = samples[i].iter().copied().fold(f64::MAX, f64::min);
                let max = samples[i].iter().copied().fold(0.0, f64::max);
                let efficiency = t1 / (threads as f64 * med);
                eprintln!("{threads} {med:.6} {min:.6} {max:.6} {efficiency:.3}");
            }
            for threads in [1usize, 8] {
                if let Some(i) = counts.iter().position(|&count| count == threads) {
                    eprintln!(
                        "{name} eval_median_s threads {threads} {:.6e}",
                        median(&eval_times[i])
                    );
                }
            }
            let last = counts.len() - 1;
            let parts = [
                ("surface evaluation", median(&surface_walls[last])),
                ("batch barrier", median(&barriers[last])),
                (
                    "memory bandwidth of the geometry copies",
                    median(&paints[last]),
                ),
                ("serial assembly", median(&assemblies[last])),
            ];
            let (limiter, _) = parts
                .iter()
                .copied()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap();
            eprintln!(
                "{name} limiter at {} threads: {limiter} (surface {:.3}, barrier {:.3}, paint {:.3}, assembly {:.3})",
                counts[last], parts[0].1, parts[1].1, parts[2].1, parts[3].1
            );
        }
    }

    #[cfg(feature = "par")]
    struct EvalClock<'a> {
        inner: &'a ShiftedForce,
        samples: std::sync::Mutex<Vec<f64>>,
    }

    #[cfg(feature = "par")]
    impl PointSurface for EvalClock<'_> {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let started = std::time::Instant::now();
            let out = self.inner.eval(x)?;
            self.samples
                .lock()
                .unwrap()
                .push(started.elapsed().as_secs_f64());
            Ok(out)
        }
    }

    #[cfg(feature = "par")]
    struct HarmonicSprings {
        pairs: Vec<(usize, usize)>,
    }

    #[cfg(feature = "par")]
    impl PointSurface for HarmonicSprings {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let n = x.len() / 3;
            let mut energy = 0.0;
            let mut gradient = Array1::zeros(x.len());
            // Atom 0 is a soft pin, softer along x than y or z. The other
            // atoms share a stiffer pin, so the lowest mode is simple and
            // split from the bulk. Neighbour springs stay weak.
            for i in 0..n {
                for axis in 0..3 {
                    let weight = if i == 0 {
                        0.01 * (axis as f64 + 1.0)
                    } else {
                        1.0
                    };
                    let value = x[3 * i + axis];
                    energy += 0.5 * weight * value * value;
                    gradient[3 * i + axis] += weight * value;
                }
            }
            for &(i, j) in &self.pairs {
                let mut dr = [0.0; 3];
                for axis in 0..3 {
                    dr[axis] = x[3 * j + axis] - x[3 * i + axis];
                }
                let mut r2 = 0.0;
                for axis in 0..3 {
                    r2 += dr[axis] * dr[axis];
                    gradient[3 * i + axis] -= 0.01 * dr[axis];
                    gradient[3 * j + axis] += 0.01 * dr[axis];
                }
                energy += 0.5 * 0.01 * r2;
            }
            Ok((energy, gradient))
        }
    }

    #[cfg(feature = "par")]
    fn cubic_springs(nside: usize) -> (Array1<f64>, SparsityPattern, HarmonicSprings) {
        let n = nside * nside * nside;
        let mut positions = Vec::with_capacity(n * 3);
        let mut pairs = Vec::new();
        let index = |x: usize, y: usize, z: usize| x + nside * (y + nside * z);
        for z in 0..nside {
            for y in 0..nside {
                for x in 0..nside {
                    positions.extend_from_slice(&[x as f64, y as f64, z as f64]);
                    let i = index(x, y, z);
                    if x + 1 < nside {
                        pairs.push((i, index(x + 1, y, z)));
                    }
                    if y + 1 < nside {
                        pairs.push((i, index(x, y + 1, z)));
                    }
                    if z + 1 < nside {
                        pairs.push((i, index(x, y, z + 1)));
                    }
                }
            }
        }
        let pattern = SparsityPattern::from_adjacency(n, &pairs).unwrap();
        (Array1::from(positions), pattern, HarmonicSprings { pairs })
    }

    fn median(values: &[f64]) -> f64 {
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        sorted[sorted.len() / 2]
    }

    fn nn_of(positions: &[f64]) -> f64 {
        let n = positions.len() / 3;
        let mut best = f64::MAX;
        for i in 0..n {
            for j in (i + 1)..n {
                let mut r2 = 0.0;
                for axis in 0..3 {
                    let d = positions[3 * i + axis] - positions[3 * j + axis];
                    r2 += d * d;
                }
                best = best.min(r2);
            }
        }
        best.sqrt()
    }

    fn lj38_positions() -> Vec<f64> {
        let a = 2f64.powf(1.0 / 6.0) * 2f64.sqrt();
        let all = fcc_open(4, 4, 4, a);
        let n = all.len() / 3;
        let mut c = [0.0; 3];
        for atom in all.as_chunks::<3>().0 {
            c[0] += atom[0];
            c[1] += atom[1];
            c[2] += atom[2];
        }
        c[0] /= n as f64;
        c[1] /= n as f64;
        c[2] /= n as f64;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| {
            let mut di = 0.0;
            let mut dj = 0.0;
            for axis in 0..3 {
                let pi = all[3 * i + axis] - c[axis];
                let pj = all[3 * j + axis] - c[axis];
                di += pi * pi;
                dj += pj * pj;
            }
            di.total_cmp(&dj).then(i.cmp(&j))
        });
        let mut out = Vec::with_capacity(38 * 3);
        for &i in order.iter().take(38) {
            out.extend_from_slice(&all[3 * i..3 * i + 3]);
        }
        out
    }

    fn fcc_open(nx: usize, ny: usize, nz: usize, a: f64) -> Vec<f64> {
        let basis = [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ];
        let mut out = Vec::new();
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    for site in basis {
                        out.push((ix as f64 + site[0]) * a);
                        out.push((iy as f64 + site[1]) * a);
                        out.push((iz as f64 + site[2]) * a);
                    }
                }
            }
        }
        out
    }

    fn fcc_vacancy_cell(n: usize) -> (Vec<f64>, Cell) {
        let a = 2f64.powf(1.0 / 6.0) * 2f64.sqrt();
        let mut positions = fcc_open(n, n, n, a);
        positions.drain(0..3);
        let cell = Cell::ortho(n as f64 * a, n as f64 * a, n as f64 * a).unwrap();
        (positions, cell)
    }

    fn line_cluster(n: usize, spacing: f64) -> Vec<f64> {
        let mut raw = Vec::new();
        for i in 0..n {
            raw.extend_from_slice(&[spacing * i as f64, 0.0, 0.0]);
        }
        raw
    }

    #[test]
    fn two_memory_budgets_match_and_a_wide_budget_is_one_batch() {
        let coords = Array1::from(line_cluster(6, 1.3));
        let opts = SparseHessianOpts::default().with_step(1e-6);
        let pattern =
            SparsityPattern::from_positions(coords.view(), None, 2.5, opts.search_skin()).unwrap();
        assert!(distance2_colouring(&pattern).n_colours() > 1);
        let surface = ShiftedForce::open(1.0, 2.5);
        BATCHES.with(|count| count.set(0));
        let wide = sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap();
        let wide_batches = BATCHES.with(|count| count.get());
        let narrow_opts = opts.with_memory_budget(1);
        BATCHES.with(|count| count.set(0));
        let narrow = sparse_hessian(&surface, coords.view(), &pattern, narrow_opts).unwrap();
        let narrow_batches = BATCHES.with(|count| count.get());
        assert_eq!(wide.blocks(), narrow.blocks());
        assert!(wide_batches < narrow_batches);
        assert_eq!(wide_batches, 1);
        let wide_pairs = wide.lowest_eigenpairs(1).unwrap();
        let narrow_pairs = narrow.lowest_eigenpairs(1).unwrap();
        assert_eq!(wide_pairs.values, narrow_pairs.values);
        assert_eq!(wide_pairs.vectors, narrow_pairs.vectors);
    }

    #[test]
    fn direct_partition_rejects_a_neighbouring_pair() {
        let pattern = SparsityPattern::from_adjacency(3, &[(0, 1), (1, 2)]).unwrap();
        let colouring = distance2_colouring(&pattern);
        assert!(is_direct_partition(&pattern, colouring.groups()));
        assert!(!is_direct_partition(&pattern, &[vec![0, 1]]));
    }

    #[test]
    #[should_panic(expected = "frozen at the recovery point")]
    fn apply_hessian_panics_when_the_vector_length_does_not_match() {
        let coords = array![0.0, 0.0, 0.0];
        let pattern = SparsityPattern::from_adjacency(1, &[]).unwrap();
        let got = sparse_hessian(
            &Quadratic,
            coords.view(),
            &pattern,
            SparseHessianOpts::default(),
        )
        .unwrap();
        let _ = got.apply_hessian(coords.view(), array![1.0].view());
    }

    #[test]
    #[should_panic(expected = "frozen at the recovery point and the vector length must match")]
    fn matvec_panics_when_the_vector_length_does_not_match() {
        let coords = array![0.0, 0.0, 0.0];
        let pattern = SparsityPattern::from_adjacency(1, &[]).unwrap();
        let got = sparse_hessian(
            &Quadratic,
            coords.view(),
            &pattern,
            SparseHessianOpts::default(),
        )
        .unwrap();
        let _ = got.matvec(array![1.0].view());
    }

    /// Contract test.
    #[test]
    fn exact_cutoff_pair_is_a_neighbour() {
        let positions = array![0.0, 0.0, 0.0, 2.5, 0.0, 0.0];
        let open = SparsityPattern::from_positions(positions.view(), None, 2.5, 0.0).unwrap();
        assert_eq!(open.neighbors(0), &[1]);

        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let direct =
            SparsityPattern::from_positions(positions.view(), Some(&cell), 2.5, 0.0).unwrap();
        assert_eq!(direct.neighbors(0), &[1]);

        let image = array![0.0, 0.0, 0.0, 7.5, 0.0, 0.0];
        let wrapped = SparsityPattern::from_positions(image.view(), Some(&cell), 2.5, 0.0).unwrap();
        assert_eq!(wrapped.neighbors(0), &[1]);
    }

    #[test]
    fn neighbour_search_errors_are_not_an_empty_pattern() {
        let close = array![0.0, 0.0, 0.0, 0.2, 0.0, 0.0];
        let tiny = Cell::ortho(1.0, 1.0, 1.0).unwrap();
        let images = SparsityPattern::from_positions(close.view(), Some(&tiny), 200.0, 0.0)
            .expect_err("cutoff 200 on a unit box must refuse the image stencil");
        assert!(
            images
                .to_string()
                .contains("periodic image count exceeds 2^24"),
            "{images}"
        );

        let apart = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let wide = Cell::ortho(1000.0, 1000.0, 1000.0).unwrap();
        let mesh = SparsityPattern::from_positions(apart.view(), Some(&wide), 2.5, 0.0)
            .expect_err("a fine mesh must not look like an empty neighbourhood");
        assert!(
            mesh.to_string().contains("linked-cell mesh is too fine"),
            "{mesh}"
        );
    }

    /// Widths 0.38, 2000, 2000 at cutoff 6 sit in linkcell's thin band.
    /// The 0.10 edge keeps the bin count inside the cap and the partner
    /// stencil past the budget, so the search takes the image walk.
    #[test]
    fn wide_thin_slab_takes_the_image_walk() {
        let cutoff = 6.0;
        let cell = Cell::ortho(0.38, 2000.0, 2000.0).unwrap();
        let query = widened_cutoff(cutoff);
        assert!(
            thin_cell_uses_image_walk(&cell, 2, query),
            "the wide thin slab takes the image walk"
        );
        let flat = Cell::ortho(0.2, 10.0, 10.0).unwrap();
        assert!(
            thin_cell_uses_image_walk(&flat, 2, query),
            "a cell flatter than the cutoff over 16 still walks"
        );
        let ordinary = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        assert!(
            !thin_cell_uses_image_walk(&ordinary, 2, query),
            "an ordinary cell stays on the linked-cell list"
        );
        let positions = array![0.0, 0.0, 0.0, 0.1, 3.0, 4.0];
        let points = coords_of(positions.view());
        let pattern =
            SparsityPattern::from_positions(positions.view(), Some(&cell), cutoff, 0.0).unwrap();
        assert_eq!(
            oracle_pairs(&points, Some(&cell), cutoff),
            pattern_pairs(&pattern)
        );
    }

    /// A cell whose shortest width is under the cutoff, and at least the
    /// cutoff over 16, keeps the pairs of the image oracle.
    #[test]
    fn moderate_thin_cell_matches_the_brute_force_oracle() {
        let cutoff = 6.0;
        let cell = Cell::ortho(0.5, 10.0, 10.0).unwrap();
        let n = 6usize;
        assert!(
            !thin_cell_uses_image_walk(&cell, n, widened_cutoff(cutoff)),
            "the 0.10 stencil of this cell stays under the partner budget"
        );
        let mut raw = Vec::new();
        for atom in 0..n as u64 {
            raw.extend_from_slice(&[u01(3, atom) * 0.5, u01(4, atom) * 10.0, u01(5, atom) * 10.0]);
        }
        let positions = Array1::from(raw);
        let points = coords_of(positions.view());
        let pattern =
            SparsityPattern::from_positions(positions.view(), Some(&cell), cutoff, 0.0).unwrap();
        assert_eq!(
            oracle_pairs(&points, Some(&cell), cutoff),
            pattern_pairs(&pattern)
        );
    }

    /// Contract test.
    #[test]
    fn thin_cell_neighbour_search_stays_bounded() {
        let close = array![0.0, 0.0, 0.0, 0.1, 0.0, 0.0];
        let far = array![0.0, 0.0, 0.0, 0.0, 5.0, 5.0];
        for width in [0.2_f64, 0.5, 1.0] {
            let cell = Cell::ortho(width, 10.0, 10.0).unwrap();
            let pattern = SparsityPattern::from_positions(close.view(), Some(&cell), 6.0, 0.0)
                .unwrap_or_else(|err| panic!("width {width} must search: {err}"));
            assert_eq!(pattern.neighbors(0), &[1], "width {width}");
            assert_eq!(pattern.neighbors(1), &[0], "width {width}");
            let points = coords_of(close.view());
            assert_eq!(
                oracle_pairs(&points, Some(&cell), 6.0),
                pattern_pairs(&pattern),
                "width {width}"
            );
        }
        let thin = Cell::ortho(0.2, 10.0, 10.0).unwrap();
        let points = coords_of(close.view());
        let mut images = 0usize;
        visit_cutoff(&points, Some(&thin), 6.0, |_, _, _| images += 1).unwrap();
        // 0.1 + n * 0.2 stays inside 6 for n in -30..=29. The axes of
        // length 10 add no further image.
        assert_eq!(images, 60, "thin-cell images {images}");
        let separated = SparsityPattern::from_positions(far.view(), Some(&thin), 6.0, 0.0).unwrap();
        assert!(
            separated.neighbors(0).is_empty(),
            "a 7 Angstrom pair was kept: {:?}",
            separated.neighbors(0)
        );
    }

    /// Raw positions outside a thin box stay neighbours when the
    /// minimum image lies inside the cutoff. Wrapping into the primary
    /// cell first covers both inputs, 12.9 and 8.05. The raw
    /// coordinates lie outside the origin-centred shell, and both
    /// minimum images lie inside the cutoff.
    #[test]
    fn unwrapped_pair_on_a_thin_cell_is_a_neighbour() {
        let cell = Cell::ortho(0.2, 10.0, 10.0).unwrap();
        for x in [12.9, 8.05] {
            let positions = array![0.0, 0.0, 0.0, x, 0.0, 0.0];
            let dr = cell.displacement([0.0, 0.0, 0.0], [x, 0.0, 0.0]);
            let d2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            assert!(x > 6.0 && d2 > 0.0 && d2 <= 36.0, "{x} {dr:?}");
            let pattern =
                SparsityPattern::from_positions(positions.view(), Some(&cell), 6.0, 0.0).unwrap();
            assert_eq!(pattern.neighbors(0), &[1], "{x}");
            assert_eq!(pattern.neighbors(1), &[0], "{x}");
        }
    }

    #[test]
    fn linkcell_pairs_match_brute_force_images() {
        for seed in 0..8u64 {
            let n = 4 + (seed % 4) as usize;
            let cell = if seed % 2 == 0 {
                Cell::ortho(0.7, 0.85, 1.05).unwrap()
            } else {
                Cell::from_vectors(
                    [1.2, 0.0, 0.0],
                    [0.9, 0.28, 0.0],
                    [0.75, 0.22, 0.31],
                    [0.0, 0.0, 0.0],
                )
                .unwrap()
            };
            let mut raw = Vec::new();
            for atom in 0..n {
                let s = [
                    u01(seed, 3 * atom as u64),
                    u01(seed, 3 * atom as u64 + 1),
                    u01(seed, 3 * atom as u64 + 2),
                ];
                raw.extend_from_slice(&cell.cartesian(s));
            }
            let positions = Array1::from(raw);
            let range = 1.1 + 0.2 * u01(seed, 99);
            let points = coords_of(positions.view());
            let brute = oracle_pairs(&points, Some(&cell), range);
            let mut binned = std::collections::BTreeSet::new();
            visit_cutoff(&points, Some(&cell), range, |i, j, _| {
                binned.insert((i, j));
            })
            .unwrap();
            assert_eq!(brute, binned, "seed {seed}");
            let pattern =
                SparsityPattern::from_positions(positions.view(), Some(&cell), range, 0.0).unwrap();
            assert_eq!(brute, pattern_pairs(&pattern));
        }
        let cell = Cell::ortho(30.0, 28.0, 26.0).unwrap();
        let mut raw = Vec::new();
        for atom in 0..40 {
            raw.extend_from_slice(&[
                u01(7, atom) * 30.0,
                u01(8, atom) * 28.0,
                u01(9, atom) * 26.0,
            ]);
        }
        let positions = Array1::from(raw);
        let points = coords_of(positions.view());
        let range = 2.5;
        let brute = oracle_pairs(&points, Some(&cell), range);
        let mut mic = std::collections::BTreeSet::new();
        visit_cutoff(&points, Some(&cell), range, |i, j, _| {
            mic.insert((i, j));
        })
        .unwrap();
        assert_eq!(brute, mic);
        let open = SparsityPattern::from_positions(positions.view(), None, range, 0.0).unwrap();
        assert_eq!(oracle_pairs(&points, None, range), pattern_pairs(&open));
    }

    #[test]
    fn unwrapped_orthorhombic_positions_find_every_pair() {
        let cell = Cell::ortho(30.0, 28.0, 26.0).unwrap();
        let widths = cell.widths();
        let range = 2.5;
        let mut raw = Vec::new();
        for atom in 0..150u64 {
            for axis in 0..3u64 {
                let image = (u01(11, 3 * atom + axis) * 7.0).floor() - 3.0;
                raw.push((u01(12, 3 * atom + axis) + image) * widths[axis as usize]);
            }
        }
        let positions = Array1::from(raw);
        let points = coords_of(positions.view());
        let brute = oracle_pairs(&points, Some(&cell), range);
        assert!(!brute.is_empty());
        let pattern =
            SparsityPattern::from_positions(positions.view(), Some(&cell), range, 0.0).unwrap();
        assert_eq!(brute, pattern_pairs(&pattern));
    }

    fn pattern_pairs(pattern: &SparsityPattern) -> std::collections::BTreeSet<(usize, usize)> {
        let mut pairs = std::collections::BTreeSet::new();
        for i in 0..pattern.n_atoms() {
            for &j in pattern.neighbors(i) {
                if i < j {
                    pairs.insert((i, j));
                }
            }
        }
        pairs
    }

    fn oracle_pairs(
        points: &[[f64; 3]],
        cell: Option<&Cell>,
        range: f64,
    ) -> std::collections::BTreeSet<(usize, usize)> {
        let mut pairs = std::collections::BTreeSet::new();
        let range2 = range * range;
        match cell {
            None => {
                for i in 0..points.len() {
                    for j in (i + 1)..points.len() {
                        let dr = [
                            points[j][0] - points[i][0],
                            points[j][1] - points[i][1],
                            points[j][2] - points[i][2],
                        ];
                        let d2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                        if d2 > 0.0 && d2 <= range2 {
                            pairs.insert((i, j));
                        }
                    }
                }
            }
            Some(cell) => {
                let widths = cell.widths();
                let reach = [0, 1, 2].map(|axis| {
                    let images = (range / widths[axis].abs().max(1e-15)).ceil() as i32;
                    images + 4
                });
                for i in 0..points.len() {
                    for j in (i + 1)..points.len() {
                        for na in -reach[0]..=reach[0] {
                            for nb in -reach[1]..=reach[1] {
                                for nc in -reach[2]..=reach[2] {
                                    let shift = cell.lattice_shift(na, nb, nc);
                                    let d2 = cell.dist2_shifted(points[i], points[j], shift);
                                    if d2 > 0.0 && d2 <= range2 {
                                        pairs.insert((i, j));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        pairs
    }

    #[test]
    fn periodic_image_sum_matches_the_analytic_hessian() {
        let cell = Cell::ortho(1.2, 8.0, 8.0).unwrap();
        let coords = array![0.1, 0.2, 0.3, 0.8, 0.25, 0.3];
        let rc = 2.5;
        let opts = SparseHessianOpts::default().with_step(1e-6);
        let pattern =
            SparsityPattern::from_positions(coords.view(), Some(&cell), rc, opts.search_skin())
                .unwrap();
        let points = coords_of(coords.view());
        let mut images = 0usize;
        visit_cutoff(&points, Some(&cell), rc, |_, _, _| images += 1).unwrap();
        assert!(images > 1, "images {images}");
        let surface = ShiftedForce::periodic(1.0, rc, cell);
        let got = sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap();
        let analytic = lj_analytic_blocks(coords.view(), Some(&cell), 1.0, rc);
        let err = max_analytic_error(&got, &analytic);
        assert!(err < 1e-5, "relative block error {err}");
    }

    #[test]
    fn a_short_pattern_has_a_large_analytic_error() {
        let coords = Array1::from(line_cluster(4, 1.2));
        let opts = SparseHessianOpts::default().with_step(1e-6);
        let short =
            SparsityPattern::from_positions(coords.view(), None, 0.5, opts.search_skin()).unwrap();
        assert!(short.neighbors(0).is_empty());
        let surface = ShiftedForce::open(1.0, 2.5);
        let got = sparse_hessian(&surface, coords.view(), &short, opts).unwrap();
        let analytic = lj_analytic_blocks(coords.view(), None, 1.0, 2.5);
        let err = max_analytic_error(&got, &analytic);
        assert!(err > 0.1, "short pattern error {err}");
    }

    #[test]
    fn gupta_pattern_at_rc_has_a_large_analytic_error() {
        let coords = Array1::from(line_cluster(4, 1.2));
        let params = GuptaParams::demo();
        let opts = SparseHessianOpts::default().with_step(1e-6);
        let surface = Gupta::new(params, None);
        let analytic = gupta_analytic_blocks(coords.view(), None, params);
        let narrow =
            SparsityPattern::from_positions(coords.view(), None, params.rc, opts.search_skin())
                .unwrap();
        let narrow_got = sparse_hessian(&surface, coords.view(), &narrow, opts).unwrap();
        let narrow_err = max_analytic_error(&narrow_got, &analytic);
        let wide = SparsityPattern::from_positions(
            coords.view(),
            None,
            2.0 * params.rc,
            opts.search_skin(),
        )
        .unwrap();
        let wide_got = sparse_hessian(&surface, coords.view(), &wide, opts).unwrap();
        let wide_err = max_analytic_error(&wide_got, &analytic);
        assert!(narrow_err > 5.0e-2, "gupta rc pattern error {narrow_err}");
        assert!(wide_err < 1e-5, "gupta 2 rc pattern error {wide_err}");
        assert!(narrow_err > 1.0e4 * wide_err);
    }

    #[test]
    fn gupta_vacancy_matches_a_finite_difference_column() {
        let (positions, cell) = fcc_vacancy_cell(5);
        let coords = Array1::from(positions);
        let gupta_rc = 1.5 * 2f64.powf(1.0 / 6.0);
        let params = GuptaParams {
            amplitude: 0.2,
            p: 9.0,
            q: 3.0,
            r0: 2f64.powf(1.0 / 6.0),
            rc: gupta_rc,
        };
        let surface = Gupta::new(params, Some(cell));
        let h = 1e-6;
        let analytic = gupta_analytic_blocks(coords.view(), Some(&cell), params);
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for col in 0..3 {
            let mut plus = coords.clone();
            let mut minus = coords.clone();
            plus[col] += h;
            minus[col] -= h;
            let (_, gp) = surface.eval(plus.view()).unwrap();
            let (_, gm) = surface.eval(minus.view()).unwrap();
            for (&(i, j), block) in &analytic {
                if j != 0 {
                    continue;
                }
                for a in 0..3 {
                    let fd = (gp[3 * i + a] - gm[3 * i + a]) / (2.0 * h);
                    let expect = block[a * 3 + col];
                    let gap = (fd - expect).abs();
                    scale = scale.max(expect.abs());
                    worst = worst.max(gap);
                }
            }
        }
        let opts = SparseHessianOpts::default().with_step(h);
        let pattern = SparsityPattern::from_positions(
            coords.view(),
            Some(&cell),
            2.0 * gupta_rc,
            opts.search_skin(),
        )
        .unwrap();
        let recovered = sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap();
        let cpr_err = max_analytic_error(&recovered, &analytic);
        assert!(
            worst / scale.max(1e-12) < 1e-6,
            "analytic column {}",
            worst / scale.max(1e-12)
        );
        assert!(cpr_err < 1e-6, "cpr analytic error {cpr_err}");
    }

    #[test]
    fn gupta_matches_a_finite_difference_hessian() {
        let coords = array![
            0.0, 0.0, 0.0, 1.15, 0.0, 0.0, 0.4, 1.05, 0.05, 1.05, 0.95, 0.15,
        ];
        let params = GuptaParams::demo();
        let surface = Gupta::new(params, None);
        let (energy, gradient) = surface.eval(coords.view()).unwrap();
        assert!(energy.is_finite());
        let h = 1e-6;
        for i in 0..coords.len() {
            let mut plus = coords.clone();
            let mut minus = coords.clone();
            plus[i] += h;
            minus[i] -= h;
            let (ep, _) = surface.eval(plus.view()).unwrap();
            let (em, _) = surface.eval(minus.view()).unwrap();
            let fd = (ep - em) / (2.0 * h);
            let gap = (fd - gradient[i]).abs();
            assert!(gap < 1e-6, "gradient {i} gap {gap}");
        }
        let dense = crate::linalg::finite_difference_hessian(&surface, coords.view(), h).unwrap();
        let analytic = gupta_analytic_blocks(coords.view(), None, params);
        for i in 0..4 {
            for j in 0..4 {
                let reference = analytic.get(&(i, j)).copied().unwrap_or([0.0; 9]);
                for a in 0..3 {
                    for c in 0..3 {
                        let got = dense[(3 * i + a, 3 * j + c)];
                        let expect = reference[a * 3 + c];
                        let scale = expect.abs().max(1e-6);
                        let gap = (got - expect).abs() / scale;
                        assert!(gap < 1e-4, "block {i},{j} {a}{c} gap {gap}");
                    }
                }
            }
        }
    }

    #[test]
    fn step_sweep_shows_truncation() {
        let lj_coords = Array1::from(line_cluster(4, 1.2));
        let gupta_coords = lj_coords.clone();
        let params = GuptaParams::demo();
        let steps = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7];
        let mut lj_err = Vec::new();
        let mut gupta_err = Vec::new();
        eprintln!("h lj_rel gupta_rel");
        for step in steps {
            let opts = SparseHessianOpts::default().with_step(step);
            let lj_pattern =
                SparsityPattern::from_positions(lj_coords.view(), None, 2.5, opts.search_skin())
                    .unwrap();
            let lj = sparse_hessian(
                &ShiftedForce::open(1.0, 2.5),
                lj_coords.view(),
                &lj_pattern,
                opts,
            )
            .unwrap();
            let lj_ref = lj_analytic_blocks(lj_coords.view(), None, 1.0, 2.5);
            lj_err.push(max_analytic_error(&lj, &lj_ref));
            let gupta_pattern = SparsityPattern::from_positions(
                gupta_coords.view(),
                None,
                2.0 * params.rc,
                opts.search_skin(),
            )
            .unwrap();
            let gupta = sparse_hessian(
                &Gupta::new(params, None),
                gupta_coords.view(),
                &gupta_pattern,
                opts,
            )
            .unwrap();
            let gupta_ref = gupta_analytic_blocks(gupta_coords.view(), None, params);
            gupta_err.push(max_analytic_error(&gupta, &gupta_ref));
            eprintln!(
                "{step:.1e} {} {}",
                lj_err.last().unwrap(),
                gupta_err.last().unwrap()
            );
        }
        assert!(
            lj_err[0] > lj_err[1] * 50.0,
            "LJ truncation branch {lj_err:?}"
        );
        assert!(
            gupta_err[0] > gupta_err[1] * 50.0,
            "Gupta truncation branch {gupta_err:?}"
        );
        assert!(lj_err[5] > lj_err[4], "LJ roundoff branch {lj_err:?}");
        assert!(
            gupta_err[5] > gupta_err[4],
            "Gupta roundoff branch {gupta_err:?}"
        );
        assert!((SparseHessianOpts::default().step - 1e-4).abs() < 1e-15);
        assert!(lj_err[4] <= lj_err[3] && lj_err[4] <= lj_err[5]);
        assert!(gupta_err[4] <= gupta_err[3] && gupta_err[4] <= gupta_err[5]);
    }

    #[test]
    fn full_spectrum_retains_multiplicities_without_ritz_vector_evaluations() {
        let diagonal = ndarray::array![-3., 1., 1., 1., 2., 2., 2., 5.];
        let calls = std::cell::Cell::new(0);
        let values = lanczos_spectrum(
            |v| {
                calls.set(calls.get() + 1);
                &diagonal * &v
            },
            diagonal.len(),
        )
        .unwrap();
        assert_eq!(calls.get(), diagonal.len());
        assert_eq!(values.len(), diagonal.len());
        for (value, expected) in values.iter().zip(diagonal) {
            assert!((value - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn lanczos_matches_exact_eigh_above_96_dof_and_on_500_atoms() {
        check_dimer_saddle(38);
        check_dimer_saddle(498);
    }

    fn check_dimer_saddle(spectators: usize) {
        let mut raw = vec![0.0, 0.0, 0.0, 1.5, 0.0, 0.0];
        let side = (spectators as f64).cbrt().ceil() as usize + 1;
        let mut count = 0usize;
        'place: for ix in 0..side {
            for iy in 0..side {
                for iz in 0..side {
                    if count == spectators {
                        break 'place;
                    }
                    raw.push(20.0 + 6.0 * ix as f64);
                    raw.push(6.0 * iy as f64);
                    raw.push(6.0 * iz as f64);
                    count += 1;
                }
            }
        }
        let coords = Array1::from(raw);
        assert!(coords.len() > 96);
        let rc = 2.5;
        let opts = SparseHessianOpts::default().with_step(1e-6);
        let pattern =
            SparsityPattern::from_positions(coords.view(), None, rc, opts.search_skin()).unwrap();
        let surface = ShiftedForce::open(1.0, rc);
        let got = sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap();
        let solved = got.lowest_eigenpairs(1).unwrap();
        assert!(solved.values[0] < -1e-3, "curvature {}", solved.values[0]);
        let scale = solved.values[0].abs().max(1.0);
        assert!(
            solved.residuals[0] <= 1e-6 * scale,
            "residual {} at dof {}",
            solved.residuals[0],
            got.dof()
        );
        let dense = got.to_dense();
        let (evals, evecs) = exact_eigh(dense.view()).unwrap();
        assert_lowest(&got, &evals, 1);
        let gap = (solved.values[0] - evals[0]).abs();
        assert!(gap < 1e-6, "dof {} gap {gap}", got.dof());
        let mut overlap = 0.0;
        for i in 0..got.dof() {
            overlap += solved.vectors[(i, 0)] * evecs[(i, 0)];
        }
        assert!(overlap.abs() > 1.0 - 1e-5, "overlap {overlap}");
    }

    /// The restarted search and the public function both return the lowest
    /// `k` pairs of the full matrix, orthonormal and with their residuals.
    fn assert_lowest(hessian: &SparseHessian, spectrum: &Array1<f64>, k: usize) {
        let n = hessian.dof();
        let scale = spectrum.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let apply = |v: ArrayView1<f64>| hessian.matvec(v);
        for solved in [
            lanczos_thick(&apply, n, k, 20_000).unwrap(),
            hessian.lowest_eigenpairs(k).unwrap(),
        ] {
            assert_eq!(solved.vectors.dim(), (n, k));
            for r in 0..k {
                let gap = (solved.values[r] - spectrum[r]).abs() / scale;
                assert!(gap < 1e-9, "dof {n} k {k} pair {r} is off by {gap:e}");
                let y = solved.vectors.column(r);
                let rest = hessian.matvec(y) - &y * solved.values[r];
                let residual = rest.dot(&rest).sqrt() / scale;
                assert!(residual < 2e-8, "dof {n} k {k} residual {residual:e}");
            }
            let gram = solved.vectors.t().dot(&solved.vectors) - Array2::<f64>::eye(k);
            assert!(gram.iter().all(|v| v.abs() < 1e-10), "dof {n} k {k}");
        }
    }

    /// The `atoms` sites of an fcc lattice that lie nearest one site, each
    /// coordinate moved by up to `half_width`.
    fn displaced_cluster(atoms: usize, half_width: f64, seed: u64) -> SparseHessian {
        let half = 2f64.powf(1.0 / 6.0) / 2f64.sqrt();
        let mut sites = Vec::new();
        for i in -7..=7_i32 {
            for j in -7..=7_i32 {
                for k in -7..=7_i32 {
                    if (i + j + k).rem_euclid(2) == 0 {
                        sites.push((i * i + j * j + k * k, [i, j, k]));
                    }
                }
            }
        }
        sites.sort();
        let mut state = seed;
        let coords = Array1::from_iter(sites[..atoms].iter().flat_map(|(_, p)| *p).map(|c| {
            let u = (splitmix64(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
            f64::from(c) * half + half_width * (2.0 * u - 1.0)
        }));
        let opts = SparseHessianOpts::default();
        let pattern =
            SparsityPattern::from_positions(coords.view(), None, 2.0, opts.search_skin()).unwrap();
        sparse_hessian(&ShiftedForce::open(1.0, 2.0), coords.view(), &pattern, opts).unwrap()
    }

    #[test]
    fn lowest_pairs_of_clusters_match_the_full_matrix() {
        for (atoms, counts) in [(33, &[1, 3, 6, 47][..]), (40, &[1, 6]), (60, &[1, 3])] {
            for half_width in [0.0, 0.05] {
                let hessian = displaced_cluster(atoms, half_width, atoms as u64);
                let spectrum = exact_eigh(hessian.to_dense().view()).unwrap().0;
                for &k in counts {
                    assert_lowest(&hessian, &spectrum, k);
                }
            }
        }
    }

    #[test]
    fn a_repeated_lowest_value_is_found_as_often_as_it_occurs() {
        let n = 1000;
        let diagonal = Array1::from_shape_fn(n, |i| if i < 5 { -2.0 } else { 1.0 + i as f64 });
        let solved = lanczos_thick(&|v| &diagonal * &v, n, 7, 20_000).unwrap();
        for (value, expected) in solved.values.iter().zip([-2., -2., -2., -2., -2., 6., 7.]) {
            assert!((value - expected).abs() < 1e-9, "{}", solved.values);
        }
    }

    #[test]
    fn every_count_up_to_the_dimension_works_and_one_more_is_an_error() {
        for atoms in [3, 40] {
            let hessian = displaced_cluster(atoms, 0.05, 7);
            let n = hessian.dof();
            let spectrum = exact_eigh(hessian.to_dense().view()).unwrap().0;
            for k in [46, 47, n - 1, n] {
                if k <= n {
                    let solved = hessian.lowest_eigenpairs(k).unwrap();
                    assert_eq!(solved.vectors.dim(), (n, k));
                    let scale = spectrum[n - 1].abs();
                    assert!((solved.values[k - 1] - spectrum[k - 1]).abs() < 1e-9 * scale);
                }
            }
            for k in [n + 1, usize::MAX] {
                let error = hessian.lowest_eigenpairs(k).unwrap_err();
                assert!(matches!(error, SaddleError::Shape(_)), "{error}");
            }
        }
    }

    #[test]
    fn a_search_without_enough_products_is_an_error() {
        let hessian = displaced_cluster(40, 0.05, 7);
        let apply = |v: ArrayView1<f64>| hessian.matvec(v);
        for cap in [0, 33, 34, 66] {
            let error = lanczos_thick(&apply, hessian.dof(), 1, cap).unwrap_err();
            assert!(matches!(error, SaddleError::Solver(_)), "{error}");
        }
    }

    /// Self-adjoint spectrum from faer, eigenvalues in nondecreasing order.
    /// Columns of the second array are the eigenvectors.
    fn dense_sym_eigh(a: ndarray::ArrayView2<f64>) -> (Array1<f64>, Array2<f64>) {
        let n = a.nrows();
        assert_eq!(n, a.ncols());
        let mat = faer::Mat::from_fn(n, n, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]));
        let evd = mat
            .self_adjoint_eigen(faer::Side::Lower)
            .expect("self-adjoint eigendecomposition");
        let values_ref = evd.S();
        let vectors_ref = evd.U();
        let mut values = Array1::zeros(n);
        let mut vectors = Array2::zeros((n, n));
        for column in 0..n {
            values[column] = values_ref[column];
            for row in 0..n {
                vectors[(row, column)] = vectors_ref[(row, column)];
            }
        }
        (values, vectors)
    }

    #[test]
    fn lanczos_on_a_rattled_vacancy_matches_the_dense_spectrum() {
        let (positions, cell) = fcc_vacancy_cell(5);
        let rattled = rattle(&positions, 1, 0.03);
        let coords = Array1::from(rattled);
        let rc = 2.5;
        let opts = SparseHessianOpts::default().with_step(1e-6);
        let pattern =
            SparsityPattern::from_positions(coords.view(), Some(&cell), rc, opts.search_skin())
                .unwrap();
        let surface = ShiftedForce::periodic(1.0, rc, cell);
        let got = sparse_hessian(&surface, coords.view(), &pattern, opts).unwrap();
        assert_eq!(got.dof(), 1497);
        let mut solved_pairs = Vec::new();
        let mut saw_restart = false;
        for k in [1usize, 4] {
            RESTARTS.with(|count| count.set(0));
            let solved = got.lowest_eigenpairs(k).unwrap();
            let restarts = RESTARTS.with(|count| count.get());
            saw_restart |= restarts >= 1;
            eprintln!("vacancy k {k} restarts {restarts}");
            for mode in 0..k {
                eprintln!(
                    "vacancy k {k} mode {mode} theta {} residual {}",
                    solved.values[mode], solved.residuals[mode]
                );
            }
            solved_pairs.push(solved);
        }
        assert!(saw_restart, "thick restart did not run");
        let (evals, evecs) = dense_sym_eigh(got.to_dense().view());
        for (k, solved) in [1usize, 4].into_iter().zip(solved_pairs) {
            for mode in 0..k {
                let gap = (solved.values[mode] - evals[mode]).abs();
                let theta = solved.values[mode];
                let mut projected = 0.0;
                for column in 0..got.dof() {
                    if (evals[column] - theta).abs() > 1e-4 {
                        continue;
                    }
                    let mut dot = 0.0;
                    for row in 0..got.dof() {
                        dot += solved.vectors[(row, mode)] * evecs[(row, column)];
                    }
                    projected += dot * dot;
                }
                let overlap = projected.sqrt();
                eprintln!("vacancy k {k} mode {mode} gap {gap} overlap {overlap}");
                assert!(gap < 1e-5, "k {k} mode {mode} gap {gap}");
                assert!(overlap > 1.0 - 1e-4, "k {k} mode {mode} overlap {overlap}");
            }
        }
    }

    #[derive(Clone, Copy)]
    struct GuptaParams {
        amplitude: f64,
        p: f64,
        q: f64,
        r0: f64,
        rc: f64,
    }

    impl GuptaParams {
        fn demo() -> Self {
            Self {
                amplitude: 0.2,
                p: 9.0,
                q: 3.0,
                r0: 1.15,
                rc: 1.9,
            }
        }
    }

    struct Bond {
        i: usize,
        j: usize,
        r: f64,
        u: [f64; 3],
        phi: f64,
        phip: f64,
        phipp: f64,
        psi: f64,
        psip: f64,
        psipp: f64,
    }

    fn smooth_cutoff(r: f64, rc: f64) -> Option<(f64, f64, f64)> {
        if !(r > 0.0 && r < rc) {
            return None;
        }
        let x = 1.0 - r / rc;
        Some((x * x * x, -3.0 * x * x / rc, 6.0 * x / (rc * rc)))
    }

    fn product(g: f64, gp: f64, gpp: f64, fc: f64, fp: f64, fpp: f64) -> (f64, f64, f64) {
        (g * fc, gp * fc + g * fp, gpp * fc + 2.0 * gp * fp + g * fpp)
    }

    fn gupta_bond(i: usize, j: usize, dr: [f64; 3], params: GuptaParams) -> Option<Bond> {
        let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
        let r = r2.sqrt();
        let (fc, fp, fpp) = smooth_cutoff(r, params.rc)?;
        let reduced = r / params.r0 - 1.0;
        let phi_bare = params.amplitude * (-params.p * reduced).exp();
        let phi_scale = -params.p / params.r0;
        let (phi, phip, phipp) = product(
            phi_bare,
            phi_bare * phi_scale,
            phi_bare * phi_scale * phi_scale,
            fc,
            fp,
            fpp,
        );
        let psi_bare = (-2.0 * params.q * reduced).exp();
        let psi_scale = -2.0 * params.q / params.r0;
        let (psi, psip, psipp) = product(
            psi_bare,
            psi_bare * psi_scale,
            psi_bare * psi_scale * psi_scale,
            fc,
            fp,
            fpp,
        );
        Some(Bond {
            i,
            j,
            r,
            u: [dr[0] / r, dr[1] / r, dr[2] / r],
            phi,
            phip,
            phipp,
            psi,
            psip,
            psipp,
        })
    }

    fn gupta_bonds(
        positions: ArrayView1<f64>,
        cell: Option<&Cell>,
        params: GuptaParams,
    ) -> Vec<Bond> {
        let points = coords_of(positions);
        let mut bonds = Vec::new();
        visit_cutoff(&points, cell, params.rc, |i, j, dr| {
            if let Some(bond) = gupta_bond(i, j, dr, params) {
                bonds.push(bond);
            }
        })
        .expect("neighbour search");
        bonds
    }

    struct Gupta {
        params: GuptaParams,
        cell: Option<Cell>,
        calls: AtomicUsize,
    }

    impl Gupta {
        fn new(params: GuptaParams, cell: Option<Cell>) -> Self {
            Self {
                params,
                cell,
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl PointSurface for Gupta {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let bonds = gupta_bonds(x, self.cell.as_ref(), self.params);
            let n = x.len() / 3;
            let mut rho = vec![0.0; n];
            let mut energy = 0.0;
            for bond in &bonds {
                energy += bond.phi;
                rho[bond.i] += bond.psi;
                rho[bond.j] += bond.psi;
            }
            let mut fp = vec![0.0; n];
            for i in 0..n {
                if rho[i] > 1e-18 {
                    energy -= rho[i].sqrt();
                    fp[i] = -0.5 / rho[i].sqrt();
                }
            }
            let mut gradient = Array1::zeros(x.len());
            for bond in &bonds {
                let weight = bond.phip + (fp[bond.i] + fp[bond.j]) * bond.psip;
                for axis in 0..3 {
                    gradient[3 * bond.i + axis] -= weight * bond.u[axis];
                    gradient[3 * bond.j + axis] += weight * bond.u[axis];
                }
            }
            Ok((energy, gradient))
        }
    }

    fn gupta_analytic_blocks(
        positions: ArrayView1<f64>,
        cell: Option<&Cell>,
        params: GuptaParams,
    ) -> std::collections::HashMap<(usize, usize), [f64; 9]> {
        let bonds = gupta_bonds(positions, cell, params);
        let n = positions.len() / 3;
        let mut rho = vec![0.0; n];
        for bond in &bonds {
            rho[bond.i] += bond.psi;
            rho[bond.j] += bond.psi;
        }
        let mut fp = vec![0.0; n];
        let mut fpp = vec![0.0; n];
        for i in 0..n {
            if rho[i] > 1e-18 {
                let root = rho[i].sqrt();
                fp[i] = -0.5 / root;
                fpp[i] = 0.25 / (rho[i] * root);
            }
        }
        let mut toward = vec![std::collections::HashMap::<usize, [f64; 3]>::new(); n];
        let mut capital = vec![[0.0; 3]; n];
        for bond in &bonds {
            let p = [
                bond.psip * bond.u[0],
                bond.psip * bond.u[1],
                bond.psip * bond.u[2],
            ];
            add_vec(toward[bond.i].entry(bond.j).or_insert([0.0; 3]), p, 1.0);
            add_vec(toward[bond.j].entry(bond.i).or_insert([0.0; 3]), p, -1.0);
            add_vec(&mut capital[bond.i], p, 1.0);
            add_vec(&mut capital[bond.j], p, -1.0);
        }
        let mut blocks = std::collections::HashMap::new();
        for bond in &bonds {
            let weight = bond.phip + (fp[bond.i] + fp[bond.j]) * bond.psip;
            let second = bond.phipp + (fp[bond.i] + fp[bond.j]) * bond.psipp;
            let block = pair_block(second, weight, bond.r, bond.u);
            add_pair_blocks(&mut blocks, bond.i, bond.j, &block);
        }
        for bond in &bonds {
            let p = toward[bond.i][&bond.j];
            let mut atoms = vec![bond.i, bond.j];
            atoms.extend(toward[bond.i].keys().copied());
            atoms.extend(toward[bond.j].keys().copied());
            atoms.sort_unstable();
            atoms.dedup();
            for atom in atoms {
                let di = density_gradient(&toward, &capital, bond.i, atom);
                let dj = density_gradient(&toward, &capital, bond.j, atom);
                let mut outer = [0.0; 9];
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let embed = fpp[bond.i] * di[beta] + fpp[bond.j] * dj[beta];
                        outer[alpha * 3 + beta] = p[alpha] * embed;
                    }
                }
                add_block(&mut blocks, bond.i, atom, &outer, -1.0);
                add_block(&mut blocks, bond.j, atom, &outer, 1.0);
            }
        }
        blocks
    }

    fn add_vec(slot: &mut [f64; 3], value: [f64; 3], scale: f64) {
        for axis in 0..3 {
            slot[axis] += scale * value[axis];
        }
    }

    fn density_gradient(
        toward: &[std::collections::HashMap<usize, [f64; 3]>],
        capital: &[[f64; 3]],
        atom: usize,
        coord: usize,
    ) -> [f64; 3] {
        if atom == coord {
            [-capital[atom][0], -capital[atom][1], -capital[atom][2]]
        } else {
            toward[atom].get(&coord).copied().unwrap_or([0.0; 3])
        }
    }

    struct BenchSystem {
        name: &'static str,
        positions: Vec<f64>,
        cell: Option<Cell>,
        lj_sigma: Option<f64>,
        gupta: Option<GuptaParams>,
        rc: f64,
        pattern_range: f64,
    }

    fn bench_systems() -> Vec<BenchSystem> {
        let lj38 = BenchSystem {
            name: "lj38_shifted_force",
            positions: lj38_positions(),
            cell: None,
            lj_sigma: Some(1.0),
            gupta: None,
            rc: 2.5,
            pattern_range: 2.5,
        };
        let pt_raw = [
            7.494156838,
            7.43185154,
            14.66275315,
            7.491064071,
            12.37096012,
            14.66277188,
            10.34261175,
            7.43185155,
            14.66275313,
            10.3457045,
            12.37096013,
            14.66277186,
            11.76992719,
            9.90404444,
            14.6628811,
            6.066841393,
            9.904044422,
            14.66288113,
            8.918384291,
            9.902301057,
            14.65866693,
        ];
        let pt_nn = nn_of(&pt_raw);
        let pt_sigma = pt_nn / 2f64.powf(1.0 / 6.0);
        let pt = BenchSystem {
            name: "pt_heptamer_shifted_force",
            positions: pt_raw.to_vec(),
            cell: None,
            lj_sigma: Some(pt_sigma),
            gupta: None,
            rc: 2.5 * pt_sigma,
            pattern_range: 2.5 * pt_sigma,
        };
        let (vac_pos, vac_cell) = fcc_vacancy_cell(5);
        let vacancy = BenchSystem {
            name: "fcc_vacancy_499_shifted_force",
            positions: vac_pos.clone(),
            cell: Some(vac_cell),
            lj_sigma: Some(1.0),
            gupta: None,
            rc: 2.5,
            pattern_range: 2.5,
        };
        let gupta_rc = 1.5 * 2f64.powf(1.0 / 6.0);
        let gupta = BenchSystem {
            name: "fcc_vacancy_499_gupta",
            positions: vac_pos,
            cell: Some(vac_cell),
            lj_sigma: None,
            gupta: Some(GuptaParams {
                amplitude: 0.2,
                p: 9.0,
                q: 3.0,
                r0: 2f64.powf(1.0 / 6.0),
                rc: gupta_rc,
            }),
            rc: gupta_rc,
            pattern_range: 2.0 * gupta_rc,
        };
        vec![lj38, pt, vacancy, gupta]
    }

    enum BenchSurface {
        Lj(SwitchedLj),
        Gupta(Gupta),
    }

    impl PointSurface for BenchSurface {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            match self {
                Self::Lj(surface) => surface.eval(x),
                Self::Gupta(surface) => surface.eval(x),
            }
        }
    }

    fn bench_surface(system: &BenchSystem) -> BenchSurface {
        if let Some(params) = system.gupta {
            BenchSurface::Gupta(Gupta::new(params, system.cell))
        } else {
            let sigma = system.lj_sigma.unwrap();
            let ron = 0.8 * system.rc;
            match system.cell {
                Some(cell) => BenchSurface::Lj(SwitchedLj::periodic(sigma, ron, system.rc, cell)),
                None => BenchSurface::Lj(SwitchedLj::open(sigma, ron, system.rc)),
            }
        }
    }

    fn bench_error(system: &BenchSystem, got: &SparseHessian, positions: ArrayView1<f64>) -> f64 {
        if let Some(params) = system.gupta {
            let analytic = gupta_analytic_blocks(positions, system.cell.as_ref(), params);
            max_analytic_error(got, &analytic)
        } else {
            let analytic = switched_lj_blocks(
                positions,
                system.cell.as_ref(),
                system.lj_sigma.unwrap(),
                0.8 * system.rc,
                system.rc,
            );
            max_analytic_error(got, &analytic)
        }
    }

    fn rattle(positions: &[f64], seed: u64, amp: f64) -> Vec<f64> {
        positions
            .iter()
            .enumerate()
            .map(|(i, &p)| p + (u01(seed, i as u64) - 0.5) * 2.0 * amp)
            .collect()
    }

    /// Shifted-force curvature jumps at `rc`. A pair inside the finite-difference
    /// step makes one side leave the cutoff, so the recovered block and the
    /// interior analytic block disagree. A quintic switch is C2 across that
    /// point, and the same geometry stays under 1e-5.
    #[test]
    fn shifted_force_kink_inside_the_step_is_a_limitation() {
        let rc = 2.5;
        let h = 1e-4;
        let ron = 0.8 * rc;
        let coords = Array1::from(vec![
            0.0,
            0.0,
            0.0,
            1.2,
            0.0,
            0.0,
            1.2 + rc - 0.5 * h,
            0.0,
            0.0,
        ]);
        let opts = SparseHessianOpts::default().with_step(h);
        let pattern =
            SparsityPattern::from_positions(coords.view(), None, rc, opts.search_skin()).unwrap();
        let shifted =
            sparse_hessian(&ShiftedForce::open(1.0, rc), coords.view(), &pattern, opts).unwrap();
        let shifted_err =
            max_analytic_error(&shifted, &lj_analytic_blocks(coords.view(), None, 1.0, rc));
        let smooth = sparse_hessian(
            &SwitchedLj::open(1.0, ron, rc),
            coords.view(),
            &pattern,
            opts,
        )
        .unwrap();
        let smooth_err = max_analytic_error(
            &smooth,
            &switched_lj_blocks(coords.view(), None, 1.0, ron, rc),
        );
        eprintln!("kink shifted {shifted_err} switched {smooth_err}");
        assert!(shifted_err > 1e-3, "shifted-force kink error {shifted_err}");
        assert!(smooth_err < 1e-5, "switched cutoff error {smooth_err}");
        assert!(shifted_err > 100.0 * smooth_err);
    }

    #[test]
    fn hessian_bench_interleaves_cpr_and_one_atom() {
        let full = std::env::var("RGSADDLE_HESSIAN_BENCH").ok().as_deref() == Some("1");
        let systems = if full {
            bench_systems()
        } else {
            vec![bench_systems().into_iter().next().unwrap()]
        };
        let rattles = if full { 5 } else { 1 };
        let repeats = if full { 5 } else { 1 };
        let mut lines =
            vec!["system,method,seed,converged,iters,calls,energy,fmax,wall_s".to_string()];
        for system in &systems {
            let sigma = system
                .lj_sigma
                .or_else(|| system.gupta.map(|params| params.r0))
                .unwrap();
            eprintln!(
                "{} atoms {} rc {} pattern {} rattle {}",
                system.name,
                system.positions.len() / 3,
                system.rc,
                system.pattern_range,
                0.03 * sigma
            );
            let mut cpr_walls: Vec<Vec<f64>> = vec![Vec::new(); rattles];
            let mut atom_walls: Vec<Vec<f64>> = vec![Vec::new(); rattles];
            let mut errors = Vec::new();
            for seed in 0..rattles {
                let sigma = system
                    .lj_sigma
                    .or_else(|| system.gupta.map(|params| params.r0))
                    .unwrap();
                let amp = 0.03 * sigma;
                let rattled = rattle(&system.positions, seed as u64, amp);
                let x = Array1::from(rattled);
                let opts = SparseHessianOpts::default();
                let pattern = SparsityPattern::from_positions(
                    x.view(),
                    system.cell.as_ref(),
                    system.pattern_range,
                    opts.search_skin(),
                )
                .unwrap();
                let surface = bench_surface(system);
                let (energy, _) = surface.eval(x.view()).unwrap();
                let mut cpr_calls = 0usize;
                let mut atom_calls = 0usize;
                let mut colours = 0usize;
                let mut fmax = 0.0;
                for rep in 0..repeats {
                    let first_cpr = rep % 2 == 0;
                    let run = |method: &str| -> (f64, SparseHessian, usize) {
                        let started = std::time::Instant::now();
                        let recovered = if method == "cpr" {
                            sparse_hessian(&surface, x.view(), &pattern, opts).unwrap()
                        } else {
                            one_atom_hessian(&surface, x.view(), &pattern, opts).unwrap()
                        };
                        let wall = started.elapsed().as_secs_f64();
                        let calls = recovered.evaluations();
                        (wall, recovered, calls)
                    };
                    let (cpr, atom) = if first_cpr {
                        let cpr = run("cpr");
                        let atom = run("one_atom");
                        (cpr, atom)
                    } else {
                        let atom = run("one_atom");
                        let cpr = run("cpr");
                        (cpr, atom)
                    };
                    cpr_walls[seed].push(cpr.0);
                    atom_walls[seed].push(atom.0);
                    cpr_calls = cpr.2;
                    atom_calls = atom.2;
                    colours = cpr.1.n_colours();
                    if rep + 1 == repeats {
                        fmax = bench_error(system, &cpr.1, x.view()).max(bench_error(
                            system,
                            &atom.1,
                            x.view(),
                        ));
                    }
                }
                errors.push(fmax);
                // The switched cutoff is C2, so this is truncation at the
                // default step. Clusters land near 1e-7 and the rattled
                // vacancy near 1e-6.
                assert!(
                    fmax < 2e-6,
                    "{} seed {seed} analytic error {fmax}",
                    system.name
                );
                let cpr_wall = median(&cpr_walls[seed]);
                let atom_wall = median(&atom_walls[seed]);
                lines.push(format!(
                    "{},cpr,{seed},1,1,{cpr_calls},{energy},{fmax},{cpr_wall}",
                    system.name
                ));
                lines.push(format!(
                    "{},one_atom,{seed},1,1,{atom_calls},{energy},{fmax},{atom_wall}",
                    system.name
                ));
                eprintln!(
                    "{} seed {seed} colours {colours} calls {cpr_calls}/{atom_calls} wall {cpr_wall:.6}/{atom_wall:.6} analytic {fmax}",
                    system.name
                );
            }
            if full {
                let cpr_all: Vec<f64> = cpr_walls.iter().flatten().copied().collect();
                let atom_all: Vec<f64> = atom_walls.iter().flatten().copied().collect();
                eprintln!(
                    "{} median wall cpr {} range {}..{} one_atom {} range {}..{} analytic max {}",
                    system.name,
                    median(&cpr_all),
                    cpr_all.iter().copied().fold(f64::MAX, f64::min),
                    cpr_all.iter().copied().fold(0.0, f64::max),
                    median(&atom_all),
                    atom_all.iter().copied().fold(f64::MAX, f64::min),
                    atom_all.iter().copied().fold(0.0, f64::max),
                    errors.iter().copied().fold(0.0, f64::max)
                );
            }
        }
        if full {
            let path = std::path::Path::new("target/sparse_hessian_bench.csv");
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(path, lines.join("\n") + "\n").unwrap();
        }
    }
}
