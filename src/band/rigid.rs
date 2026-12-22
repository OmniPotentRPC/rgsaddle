//! Neighbour Kabsch fit for a free, non-periodic band.
//!
//! Image 0 stays. Each later image is translated and rotated onto the
//! previous one. The rotation is proper. See
//! [`super::BandConfig::remove_rotation_and_translation`].

use ndarray::{Array1, Array2, ArrayView2};

use crate::cell_log::m3_eye as identity;
use crate::error::SaddleError;
use crate::kabsch::kabsch_rotation;

use super::BandConfig;

/// Fraction of the band's largest absolute coordinate. A fit that moves
/// every coordinate by at most this fraction is left unwritten. The
/// threshold is relative because the crate does not fix a length unit.
pub(crate) const RIGID_FIT_TOL: f64 = 1e-8;

/// Fraction of the band's largest absolute coordinate. A written fit
/// that moves an interior coordinate by more than this fraction drops
/// quasi-Newton history. The product endpoint is not an interior
/// coordinate: the solver does not step it, and a fit that moves only
/// that image leaves the history. The endpoint cache is cleared for
/// every written fit. The same rule applies to `set_positions` and
/// to the fit at the start of a step.
pub(crate) const RIGID_HISTORY_TOL: f64 = 1e-3;

/// Fitted copy of a band and the proper rotation that placed each image.
pub(crate) struct Placed {
    pub positions: Array2<f64>,
    /// `y - c_y = R (x - c_x)` with `R[row][col]`. Image 0 is the identity.
    pub rotations: Vec<[[f64; 3]; 3]>,
}

/// How far a written fit moved the interior images.
pub(crate) struct RigidShift {
    /// Largest absolute coordinate change on an interior image.
    /// Image 0 and the product endpoint are left out: the solver does
    /// not step either, so a fit that moves only the product does not
    /// drop quasi-Newton history.
    pub max_interior_abs: f64,
    /// History is dropped when `max_interior_abs` exceeds this.
    /// It is [`RIGID_HISTORY_TOL`] times the pre-fit coordinate scale.
    pub history_limit: f64,
}

/// Largest absolute coordinate. Zero when the band is all zeros.
pub(crate) fn coordinate_scale(positions: ArrayView2<f64>) -> f64 {
    positions
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()))
}

/// Absolute coordinate change that [`fit_in_place`] leaves unwritten.
pub(crate) fn fit_abs_tol(positions: ArrayView2<f64>) -> f64 {
    RIGID_FIT_TOL * coordinate_scale(positions)
}

/// Refuse a band the rigid fit does not apply to. A clear flag is allowed.
pub(crate) fn reject(config: &BandConfig, dof: usize) -> Result<(), SaddleError> {
    if !config.remove_rotation_and_translation {
        return Ok(());
    }
    if config.cell.is_some() {
        return Err(SaddleError::Invalid(
            "remove_rotation_and_translation is for a free molecule; a cell keeps the lattice orientation"
                .into(),
        ));
    }
    if config.solid.is_some() {
        return Err(SaddleError::Invalid(
            "remove_rotation_and_translation does not apply to a solid-state band".into(),
        ));
    }
    if config.has_fixed() {
        return Err(SaddleError::Invalid(
            "remove_rotation_and_translation needs every atom free; a fixed atom breaks the rigid fit"
                .into(),
        ));
    }
    if config.free_end.is_some() {
        return Err(SaddleError::Invalid(
            "remove_rotation_and_translation is not combined with a free end".into(),
        ));
    }
    if !dof.is_multiple_of(3) {
        return Err(SaddleError::Invalid(
            "remove_rotation_and_translation needs 3N coordinates".into(),
        ));
    }
    let atoms = dof / 3;
    if atoms < 3 {
        return Err(SaddleError::Invalid(
            "remove_rotation_and_translation needs at least three atoms".into(),
        ));
    }
    Ok(())
}

/// Fit `positions` in place. `None` means no coordinate moved by more than
/// [`fit_abs_tol`], and the stored values are left untouched.
#[must_use = "the shift decides whether solver history is still valid"]
pub(crate) fn fit_in_place(positions: &mut Array2<f64>) -> Result<Option<RigidShift>, SaddleError> {
    let scale = coordinate_scale(positions.view());
    let placed = place(positions.view())?;
    let n = positions.nrows();
    let dof = positions.ncols();
    let mut max_abs = 0.0_f64;
    let mut max_interior_abs = 0.0_f64;
    for image in 0..n {
        for col in 0..dof {
            let delta = (placed.positions[(image, col)] - positions[(image, col)]).abs();
            max_abs = max_abs.max(delta);
            // Image 0 and the product endpoint are not solver
            // coordinates. A fit that moves only the product leaves
            // quasi-Newton history; the endpoint cache is cleared
            // separately when the fit is written.
            if image > 0 && image + 1 < n {
                max_interior_abs = max_interior_abs.max(delta);
            }
        }
    }
    if !(max_abs.is_finite() && max_interior_abs.is_finite()) {
        return Err(SaddleError::NonFinite("rigid fit"));
    }
    if max_abs <= RIGID_FIT_TOL * scale {
        return Ok(None);
    }
    positions.assign(&placed.positions);
    Ok(Some(RigidShift {
        max_interior_abs,
        history_limit: RIGID_HISTORY_TOL * scale,
    }))
}

/// Fit a copy. The caller's array is not written.
pub(crate) fn place(positions: ArrayView2<f64>) -> Result<Placed, SaddleError> {
    let n = positions.nrows();
    let dof = positions.ncols();
    let atoms = atom_count(dof)?;
    if n == 0 {
        return Err(SaddleError::Shape(
            "a rigid fit needs at least one image".into(),
        ));
    }
    let mut out = positions.to_owned();
    let mut rotations = vec![identity(); n];
    for image in 1..n {
        let reference: Vec<f64> = out.row(image - 1).iter().copied().collect();
        let moving: Vec<f64> = positions.row(image).iter().copied().collect();
        let (fitted, rotation) = align_onto(&moving, &reference, atoms)?;
        rotations[image] = rotation;
        for (col, value) in fitted.iter().enumerate() {
            out[(image, col)] = *value;
        }
    }
    Ok(Placed {
        positions: out,
        rotations,
    })
}

/// Express fitted-frame interior forces and tangents in the caller's frame.
pub(crate) fn rotate_forces_back(
    force: &mut Array1<f64>,
    tangents: &mut Array2<f64>,
    rotations: &[[[f64; 3]; 3]],
) -> Result<(), SaddleError> {
    let n_interior = tangents.nrows();
    let dof = tangents.ncols();
    if rotations.len() != n_interior + 2 || force.len() != n_interior * dof {
        return Err(SaddleError::Shape(
            "rigid force rotation does not match the band".into(),
        ));
    }
    let atoms = atom_count(dof)?;
    let slice = force.as_slice_mut().ok_or_else(|| {
        SaddleError::Shape("rigid force rotation needs a contiguous force".into())
    })?;
    for image in 0..n_interior {
        let rotation = &rotations[image + 1];
        let start = image * dof;
        apply_transpose(&mut slice[start..start + dof], rotation, atoms);
        let mut row: Vec<f64> = tangents.row(image).iter().copied().collect();
        apply_transpose(&mut row, rotation, atoms);
        for (col, value) in row.iter().enumerate() {
            tangents[(image, col)] = *value;
        }
    }
    Ok(())
}

fn atom_count(dof: usize) -> Result<usize, SaddleError> {
    if dof == 0 || !dof.is_multiple_of(3) {
        return Err(SaddleError::Shape(format!(
            "a rigid fit needs 3N coordinates; got {dof}"
        )));
    }
    Ok(dof / 3)
}

fn align_onto(
    moving: &[f64],
    reference: &[f64],
    atoms: usize,
) -> Result<(Vec<f64>, [[f64; 3]; 3]), SaddleError> {
    if moving.len() != 3 * atoms || reference.len() != 3 * atoms {
        return Err(SaddleError::Shape(
            "a rigid fit needs one coordinate block per image".into(),
        ));
    }
    if !moving.iter().chain(reference.iter()).all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("rigid fit"));
    }
    let c_moving = centroid(moving, atoms);
    let c_reference = centroid(reference, atoms);
    let src = centered(moving, c_moving, atoms);
    let dst = centered(reference, c_reference, atoms);
    let rotation = kabsch_rotation(&src, &dst, atoms)?;
    let mut fitted = vec![0.0; moving.len()];
    for atom in 0..atoms {
        let p = [src[3 * atom], src[3 * atom + 1], src[3 * atom + 2]];
        for row in 0..3 {
            let mut acc = c_reference[row];
            for (&weight, component) in rotation[row].iter().zip(p) {
                acc += weight * component;
            }
            if !acc.is_finite() {
                return Err(SaddleError::NonFinite("rigid fit"));
            }
            fitted[3 * atom + row] = acc;
        }
    }
    Ok((fitted, rotation))
}

fn centroid(flat: &[f64], atoms: usize) -> [f64; 3] {
    let mut c = [0.0; 3];
    let scale = 1.0 / atoms as f64;
    for atom in 0..atoms {
        for axis in 0..3 {
            c[axis] += flat[3 * atom + axis] * scale;
        }
    }
    c
}

fn centered(flat: &[f64], centre: [f64; 3], atoms: usize) -> Vec<f64> {
    let mut out = vec![0.0; flat.len()];
    for atom in 0..atoms {
        for axis in 0..3 {
            out[3 * atom + axis] = flat[3 * atom + axis] - centre[axis];
        }
    }
    out
}

fn apply_transpose(coords: &mut [f64], rotation: &[[f64; 3]; 3], atoms: usize) {
    for atom in 0..atoms {
        let base = 3 * atom;
        let f = [coords[base], coords[base + 1], coords[base + 2]];
        for row in 0..3 {
            let mut acc = 0.0;
            for col in 0..3 {
                acc += rotation[col][row] * f[col];
            }
            coords[base + row] = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kabsch::{QUATERNION_TIE, ZERO_SPECTRUM_HITS};
    use crate::vec3::cross3;

    fn cloud(atoms: usize) -> Vec<f64> {
        (0..atoms)
            .flat_map(|i| {
                let t = i as f64 + 0.4;
                [0.3 * t, -0.17 * t * t, 0.11 * (t + 0.5)]
            })
            .collect()
    }

    fn spin(source: &[f64], shift: [f64; 3]) -> Vec<f64> {
        source
            .chunks(3)
            .flat_map(|p| {
                let (x, y, z) = (p[0], p[1], p[2]);
                [-y + shift[0], x + shift[1], z + shift[2]]
            })
            .collect()
    }

    #[test]
    fn published_tolerances_match_the_documented_thresholds() {
        assert_eq!(RIGID_FIT_TOL, 1e-8);
        assert_eq!(RIGID_HISTORY_TOL, 1e-3);
        assert_eq!(QUATERNION_TIE, 1e-10);
    }

    #[test]
    fn the_fit_and_history_thresholds_follow_the_coordinate_scale() {
        let mut band = Array2::zeros((2, 3));
        band[(0, 0)] = -4.0;
        band[(1, 1)] = 2.0;
        assert_eq!(coordinate_scale(band.view()), 4.0);
        assert_eq!(fit_abs_tol(band.view()), 4.0e-8);
        let shift = fit_in_place(&mut band)
            .expect("fit")
            .expect("the separated images are written");
        assert_eq!(shift.history_limit, 4.0e-3);
        assert_eq!(fit_abs_tol(Array2::zeros((1, 3)).view()), 0.0);
    }

    #[test]
    fn an_all_zero_spectrum_takes_the_identity_return() {
        ZERO_SPECTRUM_HITS.with(|hits| hits.set(0));
        let placed = place(Array2::zeros((2, 9)).view()).unwrap();
        assert_eq!(ZERO_SPECTRUM_HITS.with(|hits| hits.get()), 1);
        for (row, got_row) in placed.rotations[1].iter().enumerate() {
            for (col, got) in got_row.iter().enumerate() {
                let want = if row == col { 1.0 } else { 0.0 };
                assert!((got - want).abs() < 1.0e-12, "R[{row}][{col}] = {got}");
            }
        }
        for value in placed.positions.row(1) {
            assert_eq!(*value, 0.0);
        }
    }

    #[test]
    fn a_coincident_cloud_returns_the_identity() {
        let mut band = Array2::zeros((2, 9));
        for atom in 0..3 {
            band[(1, 3 * atom)] = 2.0;
            band[(1, 3 * atom + 1)] = -1.0;
            band[(1, 3 * atom + 2)] = 0.5;
        }
        let placed = place(band.view()).unwrap();
        for (row, got_row) in placed.rotations[1].iter().enumerate() {
            for (col, got) in got_row.iter().enumerate() {
                let want = if row == col { 1.0 } else { 0.0 };
                assert!((got - want).abs() < 1e-12, "R[{row}][{col}] = {got}");
            }
        }
        for value in placed.positions.row(1) {
            assert!(value.abs() < 1e-12, "{value}");
        }
    }

    #[test]
    fn quarter_turn_and_translation_land_on_the_reference() {
        let expect = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        for atoms in [3_usize, 5, 7] {
            let source = cloud(atoms);
            let target = spin(&source, [2.0, -3.0, 4.0]);
            let mut band = Array2::zeros((2, 3 * atoms));
            for (col, value) in source.iter().enumerate() {
                band[(0, col)] = *value;
            }
            for (col, value) in target.iter().enumerate() {
                band[(1, col)] = *value;
            }
            let placed = place(band.view()).unwrap();
            for (col, value) in source.iter().enumerate() {
                assert!(
                    (placed.positions[(1, col)] - value).abs() < 1e-9,
                    "atoms {atoms} col {col}"
                );
            }
            for (row, (got_row, want_row)) in placed.rotations[1].iter().zip(expect).enumerate() {
                for (col, (&got, want)) in got_row.iter().zip(want_row).enumerate() {
                    assert!(
                        (got - want).abs() < 1e-9,
                        "atoms {atoms} R[{row}][{col}] {got} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_pure_translation_keeps_the_identity() {
        let source = cloud(5);
        let mut target = source.clone();
        for atom in 0..5 {
            target[3 * atom] += 1.5;
            target[3 * atom + 1] -= 2.5;
            target[3 * atom + 2] += 0.4;
        }
        let mut band = Array2::zeros((2, 15));
        for (col, value) in source.iter().enumerate() {
            band[(0, col)] = *value;
        }
        for (col, value) in target.iter().enumerate() {
            band[(1, col)] = *value;
        }
        let placed = place(band.view()).unwrap();
        for (row, got_row) in placed.rotations[1].iter().enumerate() {
            for (col, got) in got_row.iter().enumerate() {
                let want = if row == col { 1.0 } else { 0.0 };
                assert!((got - want).abs() < 1e-9);
            }
        }
        for (got, want) in placed.positions.row(1).iter().zip(source.iter()) {
            assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        }
    }

    #[test]
    fn rotate_back_undoes_the_placement_rotation() {
        let rotation = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let original = [1.0, 2.0, 3.0, 0.5, -1.0, 4.0, 0.0, 0.25, 1.0];
        let mut fitted = original;
        for atom in 0..3 {
            let base = 3 * atom;
            let v = [original[base], original[base + 1], original[base + 2]];
            for row in 0..3 {
                fitted[base + row] = (0..3).map(|col| rotation[row][col] * v[col]).sum();
            }
        }
        let mut force = Array1::from_vec(fitted.to_vec());
        let mut tangents = Array2::zeros((1, 9));
        for (col, value) in fitted.iter().enumerate() {
            tangents[(0, col)] = *value;
        }
        let rotations = [identity(), rotation, identity()];
        rotate_forces_back(&mut force, &mut tangents, &rotations).unwrap();
        for (got, want) in force.iter().zip(original) {
            assert!((got - want).abs() < 1e-12);
        }
        for (got, want) in tangents.iter().zip(original) {
            assert!((got - want).abs() < 1e-12);
        }
    }

    fn half_turn_z(source: &[f64]) -> Vec<f64> {
        source
            .chunks(3)
            .flat_map(|p| [-p[0], -p[1], p[2]])
            .collect()
    }

    /// A 180 degree alignment has quaternion scalar part 0. The tie window
    /// has to follow the spectrum, or a small cloud keeps the near-identity
    /// quaternion instead of this rotation.
    #[test]
    fn a_half_turn_at_small_scale_matches_the_exact_rotation() {
        let triangle = [0.0, 0.0, 0.05, 1.2, 0.15, 0.0, 0.25, 0.95, 0.2];
        let cloud = [
            0.2, -0.4, 0.15, 1.1, 0.35, -0.25, -0.55, 0.8, 0.45, 0.35, 0.15, 1.25,
        ];
        let mut failures = Vec::new();
        for (atoms, source) in [(3_usize, triangle.as_slice()), (4, cloud.as_slice())] {
            for scale in [1.0_f64, 1e-4, 5e-5, 1e-5] {
                let scaled: Vec<f64> = source.iter().map(|value| value * scale).collect();
                let mut target = half_turn_z(&scaled);
                for atom in 0..atoms {
                    target[3 * atom] += 0.3 * scale;
                    target[3 * atom + 1] -= 0.2 * scale;
                    target[3 * atom + 2] += 0.1 * scale;
                }
                let mut band = Array2::zeros((2, 3 * atoms));
                for (col, value) in scaled.iter().enumerate() {
                    band[(0, col)] = *value;
                }
                for (col, value) in target.iter().enumerate() {
                    band[(1, col)] = *value;
                }
                let placed = place(band.view()).unwrap();
                let mut worst = 0.0_f64;
                for (got, want) in placed.positions.row(1).iter().zip(scaled.iter()) {
                    worst = worst.max((got - want).abs());
                }
                let tol = 1e-9 * scale;
                println!("half_turn atoms {atoms} scale {scale} worst {worst:.6e} tol {tol:.6e}");
                if worst > tol {
                    failures.push(format!(
                        "atoms {atoms} scale {scale}: worst {worst} tol {tol}"
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("; "));
    }

    #[test]
    fn a_second_fit_of_an_aligned_band_writes_nothing() {
        let source = cloud(3);
        let target = spin(&source, [0.2, 0.3, -0.4]);
        let mut band = Array2::zeros((3, 9));
        for (col, value) in source.iter().enumerate() {
            band[(0, col)] = *value;
            band[(2, col)] = target[col] + 0.1;
        }
        for (col, value) in target.iter().enumerate() {
            band[(1, col)] = *value;
        }
        assert!(fit_in_place(&mut band).unwrap().is_some());
        let frozen = band.clone();
        assert!(fit_in_place(&mut band).unwrap().is_none());
        for (a, b) in band.iter().zip(frozen.iter()) {
            assert_eq!(a, b);
        }
    }

    fn scale_rows(rows: &[[f64; 3]], scale: f64) -> Vec<f64> {
        rows.iter()
            .flat_map(|row| [row[0] * scale, row[1] * scale, row[2] * scale])
            .collect()
    }

    /// Flat and near-collinear 180 degree turns sit inside the quaternion
    /// tie window. The reference is an SVD Kabsch rotation with the
    /// determinant corrected back to +1.
    #[test]
    fn a_near_tie_half_turn_matches_the_svd_rotation() {
        // Heights 1e-6 and 1e-8 on a bond of length 1, a bend of 1e-6,
        // and a line of length 4 with the same perpendicular fraction.
        let triangle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0e-6, 0.0]];
        let flatter = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0e-8, 0.0]];
        let bend = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0e-6, 0.0]];
        let line = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.5, 0.0, 1.0e-6],
            [4.0, 0.0, 0.0],
        ];
        let mut failures = Vec::new();
        for (name, source) in [
            ("triangle", triangle.as_slice()),
            ("flatter", flatter.as_slice()),
            ("bend", bend.as_slice()),
            ("line", line.as_slice()),
        ] {
            for scale in [1.0e-5, 1.0, 1.0e5] {
                let scaled = scale_rows(source, scale);
                let mut turned = half_turn_z(&scaled);
                for atom in 0..source.len() {
                    turned[3 * atom] += 0.3 * scale;
                    turned[3 * atom + 1] -= 0.2 * scale;
                    turned[3 * atom + 2] += 0.1 * scale;
                }
                let mut band = Array2::zeros((2, scaled.len()));
                for (col, value) in scaled.iter().enumerate() {
                    band[(0, col)] = *value;
                }
                for (col, value) in turned.iter().enumerate() {
                    band[(1, col)] = *value;
                }
                let placed = place(band.view()).unwrap();
                let svd = svd_rotation(&turned, &scaled);
                let svd_cloud = apply_rigid(&turned, &scaled, svd);
                let mut position = 0.0_f64;
                let mut against_svd = 0.0_f64;
                for ((got, preimage), svd_value) in placed
                    .positions
                    .row(1)
                    .iter()
                    .zip(scaled.iter())
                    .zip(svd_cloud.iter())
                {
                    position = position.max((got - preimage).abs());
                    against_svd = against_svd.max((got - svd_value).abs());
                }
                let tol = 1.0e-8 * scale;
                println!(
                    "near_tie {name} scale {scale} position {position:.6e} svd {against_svd:.6e} tol {tol:.6e}"
                );
                if position > tol || against_svd > tol {
                    failures.push(format!(
                        "{name} scale {scale}: position {position} svd {against_svd} tol {tol}"
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("; "));
    }

    #[test]
    fn a_translated_collinear_line_is_not_twisted() {
        let line = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ];
        let axes: [[f64; 3]; 8] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [2.0, -1.0, 0.5],
        ];
        let mut worst = 0.0_f64;
        let mut position = 0.0_f64;
        for (index, axis) in axes.iter().enumerate() {
            let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
            let axis = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
            for step in 0..3 {
                let angle = (index * 3 + step) as f64 * 0.4;
                let oriented: Vec<f64> = line
                    .iter()
                    .flat_map(|point| rotate_about(*point, axis, angle))
                    .collect();
                let mut shifted = oriented.clone();
                for atom in 0..4 {
                    shifted[3 * atom] += 0.3;
                    shifted[3 * atom + 1] -= 0.7;
                    shifted[3 * atom + 2] += 0.2;
                }
                let mut band = Array2::zeros((2, 12));
                for (col, value) in oriented.iter().enumerate() {
                    band[(0, col)] = *value;
                }
                for (col, value) in shifted.iter().enumerate() {
                    band[(1, col)] = *value;
                }
                let placed = place(band.view()).unwrap();
                for (row, got_row) in placed.rotations[1].iter().enumerate() {
                    for (col, got) in got_row.iter().enumerate() {
                        let want = if row == col { 1.0 } else { 0.0 };
                        worst = worst.max((got - want).abs());
                    }
                }
                for (got, want) in placed.positions.row(1).iter().zip(oriented.iter()) {
                    position = position.max((got - want).abs());
                }
            }
        }
        println!("collinear_translation_twist {worst:.6e} position {position:.6e}");
        assert!(
            worst < 1.0e-8,
            "axial twist of a translated collinear line is {worst}"
        );
        assert!(
            position < 1.0e-8,
            "placed rows of a translated collinear line miss the reference by {position}"
        );
    }

    fn rotate_about(point: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
        let (c, s) = (angle.cos(), angle.sin());
        let dot = axis[0] * point[0] + axis[1] * point[1] + axis[2] * point[2];
        let cross = [
            axis[1] * point[2] - axis[2] * point[1],
            axis[2] * point[0] - axis[0] * point[2],
            axis[0] * point[1] - axis[1] * point[0],
        ];
        [
            point[0] * c + cross[0] * s + axis[0] * dot * (1.0 - c),
            point[1] * c + cross[1] * s + axis[1] * dot * (1.0 - c),
            point[2] * c + cross[2] * s + axis[2] * dot * (1.0 - c),
        ]
    }

    fn apply_rigid(moving: &[f64], reference: &[f64], rotation: [[f64; 3]; 3]) -> Vec<f64> {
        let atoms = moving.len() / 3;
        let mut moving_centre = [0.0; 3];
        let mut reference_centre = [0.0; 3];
        for atom in 0..atoms {
            for axis in 0..3 {
                moving_centre[axis] += moving[3 * atom + axis];
                reference_centre[axis] += reference[3 * atom + axis];
            }
        }
        let scale = 1.0 / atoms as f64;
        for axis in 0..3 {
            moving_centre[axis] *= scale;
            reference_centre[axis] *= scale;
        }
        let mut out = vec![0.0; moving.len()];
        for atom in 0..atoms {
            let p = [
                moving[3 * atom] - moving_centre[0],
                moving[3 * atom + 1] - moving_centre[1],
                moving[3 * atom + 2] - moving_centre[2],
            ];
            for (row, rot_row) in rotation.iter().enumerate() {
                let mut acc = reference_centre[row];
                for (weight, component) in rot_row.iter().zip(p) {
                    acc += weight * component;
                }
                out[3 * atom + row] = acc;
            }
        }
        out
    }

    /// SVD Kabsch with the smallest singular value flipped when the
    /// determinant would be negative. Independent of the quaternion fit.
    #[allow(clippy::needless_range_loop)]
    fn svd_rotation(moving: &[f64], reference: &[f64]) -> [[f64; 3]; 3] {
        let atoms = moving.len() / 3;
        let mut moving_centre = [0.0; 3];
        let mut reference_centre = [0.0; 3];
        for atom in 0..atoms {
            for axis in 0..3 {
                moving_centre[axis] += moving[3 * atom + axis];
                reference_centre[axis] += reference[3 * atom + axis];
            }
        }
        let scale = 1.0 / atoms as f64;
        for axis in 0..3 {
            moving_centre[axis] *= scale;
            reference_centre[axis] *= scale;
        }
        let mut covariance = [[0.0; 3]; 3];
        for atom in 0..atoms {
            for row in 0..3 {
                for col in 0..3 {
                    covariance[row][col] += (reference[3 * atom + row] - reference_centre[row])
                        * (moving[3 * atom + col] - moving_centre[col]);
                }
            }
        }
        // One-sided Jacobi on the covariance itself. Forming the Gram
        // matrix squares the condition number and loses a height of 1e-8.
        let mut work = covariance;
        let mut right = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for _ in 0..16 {
            for p in 0..3 {
                for q in (p + 1)..3 {
                    let mut left_norm = 0.0;
                    let mut right_norm = 0.0;
                    let mut dot = 0.0;
                    for row in 0..3 {
                        left_norm += work[row][p] * work[row][p];
                        right_norm += work[row][q] * work[row][q];
                        dot += work[row][p] * work[row][q];
                    }
                    if dot.abs() <= 1.0e-16 * left_norm.max(right_norm) {
                        continue;
                    }
                    let tau = (right_norm - left_norm) / (2.0 * dot);
                    let sign = if tau >= 0.0 { 1.0 } else { -1.0 };
                    let t = sign / (tau.abs() + (tau * tau + 1.0).sqrt());
                    let cosine = 1.0 / (t * t + 1.0).sqrt();
                    let sine = t * cosine;
                    for row in 0..3 {
                        let work_p = work[row][p];
                        let work_q = work[row][q];
                        work[row][p] = cosine * work_p - sine * work_q;
                        work[row][q] = sine * work_p + cosine * work_q;
                        let right_p = right[row][p];
                        let right_q = right[row][q];
                        right[row][p] = cosine * right_p - sine * right_q;
                        right[row][q] = sine * right_p + cosine * right_q;
                    }
                }
            }
        }
        let mut singular = [0.0; 3];
        for column in 0..3 {
            for row in 0..3 {
                singular[column] += work[row][column] * work[row][column];
            }
            singular[column] = singular[column].sqrt();
        }
        if singular.iter().all(|value| *value == 0.0) {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
        let largest = singular[0].max(singular[1]).max(singular[2]);
        // A very small perpendicular height leaves a singular value many
        // orders below the largest. Keep that column; only a vanished
        // one is completed from the cross product below.
        let mut left = [[0.0; 3]; 3];
        for column in 0..3 {
            if singular[column] <= 1.0e-20 * largest {
                continue;
            }
            for row in 0..3 {
                left[row][column] = work[row][column] / singular[column];
            }
        }
        // A vanished singular value leaves a zero column. Complete that
        // one column from the cross product of the two that remain. A
        // full-rank cloud keeps the three Jacobi columns: replacing one
        // of them would drop the small out-of-line direction.
        let mut missing = [0_usize; 2];
        let mut n_missing = 0;
        for column in 0..3 {
            if singular[column] <= 1.0e-20 * largest {
                missing[n_missing] = column;
                n_missing += 1;
            }
        }
        if n_missing == 1 {
            let vanished = missing[0];
            let mut keep = [0_usize; 2];
            let mut n_keep = 0;
            for column in 0..3 {
                if column != vanished {
                    keep[n_keep] = column;
                    n_keep += 1;
                }
            }
            let left_cross = cross3(
                [left[0][keep[0]], left[1][keep[0]], left[2][keep[0]]],
                [left[0][keep[1]], left[1][keep[1]], left[2][keep[1]]],
            );
            let right_cross = cross3(
                [right[0][keep[0]], right[1][keep[0]], right[2][keep[0]]],
                [right[0][keep[1]], right[1][keep[1]], right[2][keep[1]]],
            );
            for row in 0..3 {
                left[row][vanished] = left_cross[row];
                right[row][vanished] = right_cross[row];
            }
        }
        let mut rotation = matmul_transpose3(left, right);
        if crate::cell_log::m3_det(rotation) < 0.0 {
            let mut flip = 0;
            for column in 1..3 {
                if singular[column] < singular[flip] {
                    flip = column;
                }
            }
            for row in 0..3 {
                left[row][flip] = -left[row][flip];
            }
            rotation = matmul_transpose3(left, right);
        }
        rotation
    }

    fn matmul_transpose3(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let mut out = [[0.0; 3]; 3];
        for (row, left_row) in left.iter().enumerate() {
            for (col, right_row) in right.iter().enumerate() {
                let mut acc = 0.0;
                for (left_k, right_k) in left_row.iter().zip(right_row) {
                    acc += left_k * right_k;
                }
                out[row][col] = acc;
            }
        }
        out
    }
}
