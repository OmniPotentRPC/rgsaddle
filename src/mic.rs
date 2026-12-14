//! Minimum-image convention via [linkcell](https://github.com/d-SEAMS/linkcell).
//!
//! IDPP uses [`wrap_difference`] for a fully periodic [`Cell`] and
//! [`wrap_difference_image`] for an [`ImageCell`]. The other periodic
//! algorithms consume the re-exported [`Cell`] directly. Neighbour lists
//! remain the surface's responsibility. A slab or a wire is an
//! [`ImageCell::Partial`]: the open axis is a zero row, and that
//! component is not wrapped.

use ndarray::Array1;

use crate::error::SaddleError;

/// Periodic cell implementation used by the algorithms in this crate.
pub use linkcell::Cell;

/// Minimum-image cell for a pair-distance path.
///
/// [`ImageCell::Full`] is periodic on three axes and wraps with
/// [`Cell::displacement`]. [`ImageCell::Partial`] is a slab or a wire
/// and wraps with [`minimage::PartialCell::displacement_euclidean`],
/// which leaves each open axis unchanged. Free space is the absence of
/// a cell, not an all-zero matrix.
///
/// Non-exhaustive: match with a wildcard arm or construct via
/// [`ImageCell::from_rows`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum ImageCell {
    /// Three nonzero lattice rows.
    Full(Cell),
    /// One or two nonzero lattice rows.
    Partial(minimage::PartialCell),
}

impl ImageCell {
    /// Cell from ASE-style rows `(a, b, c)`.
    ///
    /// A row is periodic when any entry is nonzero. Three periodic rows
    /// use [`Cell::from_vectors`] with origin zero. One or two use
    /// [`minimage::PartialCell::from_ase`]. Rows are in the same length
    /// unit as the positions.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when an entry is not finite, every row is
    /// zero, a periodic row has a non-positive squared norm, two periodic
    /// rows are collinear, or three periodic rows fail [`Cell::from_vectors`].
    ///
    /// # Examples
    ///
    /// ```
    /// use rgsaddle::mic::ImageCell;
    ///
    /// let slab = ImageCell::from_rows([
    ///     [10.0, 0.0, 0.0],
    ///     [0.0, 10.0, 0.0],
    ///     [0.0, 0.0, 0.0],
    /// ])?;
    /// assert!(matches!(slab, ImageCell::Partial(_)));
    /// assert!(ImageCell::from_rows([[0.0; 3]; 3]).is_err());
    /// # Ok::<(), rgsaddle::SaddleError>(())
    /// ```
    pub fn from_rows(rows: [[f64; 3]; 3]) -> Result<Self, SaddleError> {
        if !rows.iter().flatten().all(|v| v.is_finite()) {
            return Err(SaddleError::Invalid(
                "IDPP cell has a non-finite entry".into(),
            ));
        }
        let periodic: [bool; 3] = std::array::from_fn(|i| rows[i].iter().any(|v| *v != 0.0));
        match periodic.iter().filter(|axis| **axis).count() {
            0 => Err(SaddleError::Invalid(
                "IDPP cell is all zero; free space is no cell".into(),
            )),
            3 => Cell::from_vectors(rows[0], rows[1], rows[2], [0.0; 3])
                .map(ImageCell::Full)
                .map_err(|_| SaddleError::Invalid("IDPP cell is singular".into())),
            _ => minimage::PartialCell::from_ase(rows, periodic)
                .map(ImageCell::Partial)
                .map_err(|_| {
                    SaddleError::Invalid(
                        "IDPP cell has a dependent or non-positive periodic row".into(),
                    )
                }),
        }
    }
}

/// Wrap each complete Cartesian 3-vector in `diff` to its minimum image.
///
/// Any trailing one or two entries are left unchanged. A slab or a wire
/// uses [`wrap_difference_image`].
///
/// # Examples
///
/// ```
/// use ndarray::Array1;
/// use rgsaddle::mic::{Cell, wrap_difference};
///
/// let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
/// let mut diff = Array1::from(vec![9.0, 0.0, 0.0]);
/// wrap_difference(&cell, &mut diff);
/// assert!((diff[0] + 1.0).abs() < 1e-12);
/// ```
pub fn wrap_difference(cell: &Cell, diff: &mut Array1<f64>) {
    wrap_difference_image(&ImageCell::Full(*cell), diff);
}

/// Wrap each complete Cartesian 3-vector in `diff` on an [`ImageCell`].
///
/// An [`ImageCell::Full`] value uses [`Cell::displacement`]. An
/// [`ImageCell::Partial`] value uses
/// [`minimage::PartialCell::displacement_euclidean`], so an open axis is
/// left unchanged. Any trailing one or two entries are left unchanged.
/// [`wrap_difference`] is this wrap for a fully periodic [`Cell`].
///
/// # Examples
///
/// ```
/// use ndarray::Array1;
/// use rgsaddle::mic::{ImageCell, wrap_difference_image};
///
/// let slab = ImageCell::from_rows([
///     [10.0, 0.0, 0.0],
///     [0.0, 10.0, 0.0],
///     [0.0, 0.0, 0.0],
/// ])?;
/// let mut diff = Array1::from(vec![12.0, 0.0, 30.0]);
/// wrap_difference_image(&slab, &mut diff);
/// assert!((diff[0] - 2.0).abs() < 1e-12);
/// assert!((diff[2] - 30.0).abs() < 1e-12);
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
pub fn wrap_difference_image(cell: &ImageCell, diff: &mut Array1<f64>) {
    match cell {
        ImageCell::Full(cell) => wrap_full(cell, diff),
        ImageCell::Partial(cell) => wrap_partial(cell, diff),
    }
}

fn wrap_full(cell: &Cell, diff: &mut Array1<f64>) {
    for a in 0..diff.len() / 3 {
        let d = [diff[3 * a], diff[3 * a + 1], diff[3 * a + 2]];
        let wrapped = cell.displacement([0.0; 3], d);
        diff[3 * a] = wrapped[0];
        diff[3 * a + 1] = wrapped[1];
        diff[3 * a + 2] = wrapped[2];
    }
}

fn wrap_partial(cell: &minimage::PartialCell, diff: &mut Array1<f64>) {
    for a in 0..diff.len() / 3 {
        let d = [diff[3 * a], diff[3 * a + 1], diff[3 * a + 2]];
        let wrapped = cell.displacement_euclidean([0.0; 3], d);
        diff[3 * a] = wrapped[0];
        diff[3 * a + 1] = wrapped[1];
        diff[3 * a + 2] = wrapped[2];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ortho_wraps_across_the_box() {
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let mut d = Array1::from(vec![9.0, 0.0, 0.0]);
        wrap_difference(&cell, &mut d);
        assert!((d[0] + 1.0).abs() < 1e-12, "{}", d[0]);
    }
}
