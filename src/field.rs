//! Elastic field of many defects.
//!
//! The isotropic kernel is Kelvin's Green's function. The strain of a
//! dipole is the second derivative of that kernel, and the strain gradient
//! is the third. A [`DirectSolver`] sums every pair. [`FmmSolver`] is the
//! same sum with a dual tree walk: neighboring leaves are direct, and a
//! well-separated cell is translated into a local expansion
//! (multipole-to-local), which is the fast multipole method of Greengard
//! and Rokhlin, J. Comput. Phys. 73, 325 (1987),
//! doi:10.1016/0021-9991(87)90140-9.
//!
//! Units: positions and separations in Angstrom, the shear modulus in
//! eV/Angstrom^3 (1 GPa is 0.00624151 eV/Angstrom^3), dipoles in eV, strain
//! dimensionless and strain gradients in 1/Angstrom.

use crate::cell_log::M3;
use crate::elastic::{LocalField, StrainGradient};
use crate::error::SaddleError;
use crate::strain_rate::{ElasticDipole, Strain, symmetrize};
use crate::vec3::{norm3 as length, sub3 as sub_vec};

const PI: f64 = std::f64::consts::PI;

/// One defect's centre and its elastic dipole.
///
/// Defects are point sources in an unbounded medium; no periodic images are
/// summed.
#[derive(Clone, Copy, Debug)]
pub struct DefectSource {
    /// Cartesian centre `[x, y, z]` in Angstrom.
    pub position: [f64; 3],
    /// Elastic dipole at that centre, in eV.
    pub dipole: ElasticDipole,
}

/// Isotropic Kelvin Green's function.
///
/// `shear_modulus` is μ in eV/Angstrom^3. `poisson` is ν, dimensionless. The
/// displacement due to a unit point force is
///
/// `G_ij = A [(3 - 4ν) δ_ij / R + r_i r_j / R^3]`,
///
/// `A = 1 / (16 π μ (1 - ν))`.
#[derive(Clone, Copy, Debug)]
pub struct Kelvin {
    shear_modulus: f64,
    poisson: f64,
}

impl Kelvin {
    /// μ > 0 and -1 < ν < 1/2.
    ///
    /// `shear_modulus` is in eV/Angstrom^3 and `poisson` is dimensionless.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when `shear_modulus` is not finite and
    /// positive, or `poisson` is not finite and strictly between -1 and 1/2.
    pub fn new(shear_modulus: f64, poisson: f64) -> Result<Self, SaddleError> {
        if !(shear_modulus.is_finite() && shear_modulus > 0.0) {
            return Err(SaddleError::Invalid(
                "shear modulus must be finite and positive".into(),
            ));
        }
        if !(poisson.is_finite() && poisson > -1.0 && poisson < 0.5) {
            return Err(SaddleError::Invalid(
                "Poisson's ratio must lie between -1 and 1/2".into(),
            ));
        }
        let amplitude = 1.0 / (16.0 * PI * shear_modulus * (1.0 - poisson));
        if !(amplitude.is_finite() && amplitude > 0.0) {
            return Err(SaddleError::Invalid(
                "Kelvin prefactor must be finite and positive".into(),
            ));
        }
        Ok(Self {
            shear_modulus,
            poisson,
        })
    }

    fn amplitude(self) -> f64 {
        1.0 / (16.0 * PI * self.shear_modulus * (1.0 - self.poisson))
    }

    /// Symmetric strain at `r` due to a point force at the origin.
    ///
    /// `r` is `[x, y, z]` in Angstrom and `force` is in eV/Angstrom; the
    /// strain is dimensionless.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when `|r|` is under `1e-12` Angstrom, where the
    /// kernel is singular.
    #[allow(clippy::needless_range_loop)]
    pub fn strain_from_force(&self, r: [f64; 3], force: [f64; 3]) -> Result<M3, SaddleError> {
        let distance = length(r);
        if !distance.is_finite() || distance < 1e-12 {
            return Err(SaddleError::Invalid(
                "the Kelvin kernel is singular at the origin".into(),
            ));
        }
        let first = first_derivative(r, 3.0 - 4.0 * self.poisson);
        let mut grad = [[0.0; 3]; 3];
        let scale = self.amplitude();
        for i in 0..3 {
            for m in 0..3 {
                let mut sum = 0.0;
                for j in 0..3 {
                    sum += first[i][j][m] * force[j];
                }
                grad[i][m] = scale * sum;
            }
        }
        Ok(symmetrize(grad))
    }

    /// Symmetric strain at `r` due to a dipole at the origin.
    ///
    /// `u_i = -∂_k G_ij P_jk`.
    ///
    /// `r` is `[x, y, z]` in Angstrom from the dipole to the field point and
    /// the dipole is in eV. The strain is a dimensionless symmetric 3x3
    /// tensor, `M3[i][j]`.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when `|r|` is under `1e-12` Angstrom.
    #[allow(clippy::needless_range_loop)]
    pub fn strain_from_dipole(
        &self,
        r: [f64; 3],
        dipole: ElasticDipole,
    ) -> Result<M3, SaddleError> {
        let distance = length(r);
        if !distance.is_finite() || distance < 1e-12 {
            return Err(SaddleError::Invalid(
                "the Kelvin kernel is singular at the origin".into(),
            ));
        }
        let second = second_derivative(r, 3.0 - 4.0 * self.poisson);
        let p = dipole.tensor();
        let mut grad = [[0.0; 3]; 3];
        let scale = self.amplitude();
        for i in 0..3 {
            for m in 0..3 {
                let mut sum = 0.0;
                for j in 0..3 {
                    for k in 0..3 {
                        sum += second[i][j][k][m] * p[j][k];
                    }
                }
                grad[i][m] = -scale * sum;
            }
        }
        Ok(symmetrize(grad))
    }

    /// Interaction `-P_target : ε_source` at `separation` from the source.
    ///
    /// `ε_source` is the Kelvin strain of `source`. The energy falls as
    /// `1/r^3` and depends on the direction of `separation`.
    ///
    /// `separation` is `[x, y, z]` in Angstrom from the source to the target,
    /// both dipoles are in eV, and the result is in eV.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when `|separation|` is under `1e-12` Angstrom.
    pub fn dipole_interaction(
        &self,
        separation: [f64; 3],
        source: ElasticDipole,
        target: ElasticDipole,
    ) -> Result<f64, SaddleError> {
        let strain = self.strain_from_dipole(separation, source)?;
        Ok(-crate::strain_rate::double_dot(target.tensor(), strain))
    }

    /// `∂_n ε_ij` at `r` due to a dipole at the origin.
    ///
    /// `r` is `[x, y, z]` in Angstrom and the dipole is in eV. The result
    /// is indexed `[i][j][n]` and is in 1/Angstrom.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when `|r|` is under `1e-12` Angstrom.
    #[allow(clippy::needless_range_loop)]
    pub fn strain_gradient_from_dipole(
        &self,
        r: [f64; 3],
        dipole: ElasticDipole,
    ) -> Result<StrainGradient, SaddleError> {
        let distance = length(r);
        if !distance.is_finite() || distance < 1e-12 {
            return Err(SaddleError::Invalid(
                "the Kelvin kernel is singular at the origin".into(),
            ));
        }
        let third = third_derivative(r, 3.0 - 4.0 * self.poisson);
        let p = dipole.tensor();
        let scale = self.amplitude();
        let mut raw = [[[0.0; 3]; 3]; 3];
        for i in 0..3 {
            for m in 0..3 {
                for n in 0..3 {
                    let mut sum = 0.0;
                    for j in 0..3 {
                        for k in 0..3 {
                            sum += third[i][j][k][m][n] * p[j][k];
                        }
                    }
                    raw[i][m][n] = -scale * sum;
                }
            }
        }
        let mut gradient = [[[0.0; 3]; 3]; 3];
        for i in 0..3 {
            for m in 0..3 {
                for n in 0..3 {
                    gradient[i][m][n] = 0.5 * (raw[i][m][n] + raw[m][i][n]);
                }
            }
        }
        Ok(gradient)
    }
}

/// Field of every defect at every other defect.
pub trait FieldSolver {
    /// Strain and its gradient at each defect, from all the others, in input order.
    ///
    /// The result has one [`LocalField`] per entry of `defects`, with the
    /// strain dimensionless and the gradient (always `Some`) in 1/Angstrom.
    /// A defect does not act on itself.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when two defects sit closer than
    /// `1e-12` Angstrom, and, for [`FmmSolver`], when `theta` is not in
    /// `(0, 1)` or `leaf` is zero.
    fn fields(&self, defects: &[DefectSource]) -> Result<Vec<LocalField>, SaddleError>;
}

/// Pair sum. Cost grows as the square of the number of defects.
///
/// # Examples
///
/// ```
/// use rgsaddle::elastic::LocalField;
/// use rgsaddle::field::{DefectSource, DirectSolver, FieldSolver, Kelvin};
/// use rgsaddle::strain_rate::ElasticDipole;
///
/// // Copper-like medium: mu = 0.3 eV/Angstrom^3, nu = 0.34.
/// let green = Kelvin::new(0.3, 0.34)?;
/// // Two isotropic dipoles of 10 eV, 8 Angstrom apart along x.
/// let dipole = ElasticDipole::from_tensor([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])?;
/// let defects = [
///     DefectSource { position: [0.0, 0.0, 0.0], dipole },
///     DefectSource { position: [8.0, 0.0, 0.0], dipole },
/// ];
/// let fields: Vec<LocalField> = DirectSolver { green }.fields(&defects)?;
/// assert_eq!(fields.len(), 2);
/// assert!(fields[0].gradient.is_some());
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct DirectSolver {
    /// Medium the dipoles sit in.
    pub green: Kelvin,
}

impl FieldSolver for DirectSolver {
    fn fields(&self, defects: &[DefectSource]) -> Result<Vec<LocalField>, SaddleError> {
        let mut out = Vec::with_capacity(defects.len());
        for (i, target) in defects.iter().enumerate() {
            out.push(pair_field(&self.green, defects, i, target.position)?);
        }
        Ok(out)
    }
}

/// Dual-tree multipole walk.
///
/// `theta` is the opening angle, dimensionless. A source cell of half-width `s` and a
/// target cell of half-width `t` are well separated when the distance
/// between centres exceeds `(s + t) / theta`. `leaf` is the most particles
/// a cell keeps before it splits.
///
/// Non-exhaustive: build it with [`FmmSolver::new`] and the `with_*`
/// setters.
///
/// # Examples
///
/// ```
/// use rgsaddle::field::{DefectSource, DirectSolver, FieldSolver, FmmSolver, Kelvin};
/// use rgsaddle::strain_rate::ElasticDipole;
///
/// let green = Kelvin::new(0.3, 0.34)?;
/// let dipole = ElasticDipole::from_tensor([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])?;
/// let defects = [
///     DefectSource { position: [0.0, 0.0, 0.0], dipole },
///     DefectSource { position: [8.0, 0.0, 0.0], dipole },
/// ];
/// // With fewer defects than one leaf the walk is the direct sum.
/// let fmm = FmmSolver::new(green).with_theta(0.3).fields(&defects)?;
/// let direct = DirectSolver { green }.fields(&defects)?;
/// assert_eq!(fmm[1].strain.tensor(), direct[1].strain.tensor());
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct FmmSolver {
    /// Medium the dipoles sit in.
    pub green: Kelvin,
    /// Opening angle, dimensionless, in `(0, 1)`. A smaller value is more
    /// accurate and slower; `0.22` is the default.
    pub theta: f64,
    /// Most particles in a leaf cell. At least one; `16` is the default.
    pub leaf: usize,
}

impl FmmSolver {
    /// `theta` 0.22 and leaves of 16, in the medium `green`. The values are
    /// checked when [`FieldSolver::fields`] runs.
    pub fn new(green: Kelvin) -> Self {
        Self {
            green,
            theta: 0.22,
            leaf: 16,
        }
    }
}

with_setters!(FmmSolver {
    with_green => green: val Kelvin,
    with_theta => theta: val f64,
    with_leaf => leaf: val usize,
});

impl FieldSolver for FmmSolver {
    fn fields(&self, defects: &[DefectSource]) -> Result<Vec<LocalField>, SaddleError> {
        if !(self.theta.is_finite() && self.theta > 0.0 && self.theta < 1.0) {
            return Err(SaddleError::Invalid(
                "the opening angle must lie in (0, 1)".into(),
            ));
        }
        if self.leaf == 0 {
            return Err(SaddleError::Invalid(
                "a leaf must hold at least one defect".into(),
            ));
        }
        if defects.is_empty() {
            return Ok(Vec::new());
        }
        let mut order: Vec<usize> = (0..defects.len()).collect();
        let mut nodes = Vec::new();
        let root = build_node(
            defects,
            &mut order,
            0,
            defects.len(),
            0,
            &mut nodes,
            self.leaf,
        );
        accumulate(&mut nodes, root, defects);
        let mut acc = vec![
            LocalField {
                strain: Strain::zero(),
                gradient: Some([[[0.0; 3]; 3]; 3]),
            };
            defects.len()
        ];
        interact(self, &nodes, root, root, defects, &mut acc)?;
        for (field, defect) in acc.iter_mut().zip(defects) {
            let _ = defect;
            field.strain = Strain::from_tensor(field.strain.tensor())?;
        }
        Ok(acc)
    }
}

fn pair_field(
    green: &Kelvin,
    defects: &[DefectSource],
    index: usize,
    position: [f64; 3],
) -> Result<LocalField, SaddleError> {
    let mut strain = [[0.0; 3]; 3];
    let mut gradient = [[[0.0; 3]; 3]; 3];
    for (other, source) in defects.iter().enumerate() {
        if other == index {
            continue;
        }
        let r = sub_vec(position, source.position);
        let piece = green.strain_from_dipole(r, source.dipole)?;
        let slope = green.strain_gradient_from_dipole(r, source.dipole)?;
        for a in 0..3 {
            for b in 0..3 {
                strain[a][b] += piece[a][b];
                for c in 0..3 {
                    gradient[a][b][c] += slope[a][b][c];
                }
            }
        }
    }
    Ok(LocalField {
        strain: Strain::from_tensor(strain)?,
        gradient: Some(gradient),
    })
}

struct Node {
    center: [f64; 3],
    half: f64,
    children: Vec<usize>,
    dipole: M3,
    /// `moment[a][i][j] = Σ P_ij (x_a - centre_a)`.
    arm: [M3; 3],
    ids: Vec<usize>,
}

fn build_node(
    defects: &[DefectSource],
    order: &mut [usize],
    start: usize,
    count: usize,
    depth: usize,
    nodes: &mut Vec<Node>,
    leaf: usize,
) -> usize {
    let mut lo = [f64::MAX; 3];
    let mut hi = [f64::MIN; 3];
    for slot in start..start + count {
        let p = defects[order[slot]].position;
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let mut center = [0.0; 3];
    let mut half = 0.0_f64;
    for k in 0..3 {
        center[k] = 0.5 * (lo[k] + hi[k]);
        half = half.max(0.5 * (hi[k] - lo[k]));
    }
    half = half.max(1e-12);
    let index = nodes.len();
    nodes.push(Node {
        center,
        half,
        children: Vec::new(),
        dipole: [[0.0; 3]; 3],
        arm: [[[0.0; 3]; 3]; 3],
        ids: Vec::new(),
    });
    if count <= leaf || depth >= 16 || half < 1e-9 {
        nodes[index].ids = order[start..start + count].to_vec();
        return index;
    }
    let mut octants: [Vec<usize>; 8] = Default::default();
    for slot in start..start + count {
        let p = defects[order[slot]].position;
        let mut octant = 0;
        for k in 0..3 {
            if p[k] >= center[k] {
                octant |= 1 << k;
            }
        }
        octants[octant].push(order[slot]);
    }
    let mut cursor = start;
    let mut children = Vec::new();
    for bucket in &octants {
        if bucket.is_empty() {
            continue;
        }
        for (offset, id) in bucket.iter().enumerate() {
            order[cursor + offset] = *id;
        }
        let child = build_node(defects, order, cursor, bucket.len(), depth + 1, nodes, leaf);
        children.push(child);
        cursor += bucket.len();
    }
    let mut ids = Vec::with_capacity(count);
    for child in &children {
        ids.extend_from_slice(&nodes[*child].ids);
    }
    nodes[index].ids = ids;
    nodes[index].children = children;
    index
}

#[allow(clippy::needless_range_loop)]
fn accumulate(nodes: &mut [Node], index: usize, defects: &[DefectSource]) {
    let children = nodes[index].children.clone();
    if children.is_empty() {
        let center = nodes[index].center;
        let mut dipole = [[0.0; 3]; 3];
        let mut arm = [[[0.0; 3]; 3]; 3];
        for id in nodes[index].ids.clone() {
            let p = defects[id].dipole.tensor();
            let delta = sub_vec(defects[id].position, center);
            for i in 0..3 {
                for j in 0..3 {
                    dipole[i][j] += p[i][j];
                    for axis in 0..3 {
                        arm[axis][i][j] += p[i][j] * delta[axis];
                    }
                }
            }
        }
        nodes[index].dipole = dipole;
        nodes[index].arm = arm;
        return;
    }
    for child in &children {
        accumulate(nodes, *child, defects);
    }
    let center = nodes[index].center;
    let mut dipole = [[0.0; 3]; 3];
    let mut arm = [[[0.0; 3]; 3]; 3];
    for child in &children {
        let node = &nodes[*child];
        for i in 0..3 {
            for j in 0..3 {
                dipole[i][j] += node.dipole[i][j];
                let offset = node.center[0];
                let _ = offset;
                for axis in 0..3 {
                    arm[axis][i][j] += node.arm[axis][i][j]
                        + node.dipole[i][j] * (node.center[axis] - center[axis]);
                }
            }
        }
    }
    nodes[index].dipole = dipole;
    nodes[index].arm = arm;
}

fn interact(
    solver: &FmmSolver,
    nodes: &[Node],
    source: usize,
    target: usize,
    defects: &[DefectSource],
    acc: &mut [LocalField],
) -> Result<(), SaddleError> {
    if source == target {
        let node = &nodes[source];
        if node.children.is_empty() {
            direct_leaf(solver, node, defects, acc)?;
        } else {
            let children = node.children.clone();
            for i in 0..children.len() {
                for j in i..children.len() {
                    interact(solver, nodes, children[i], children[j], defects, acc)?;
                }
            }
        }
        return Ok(());
    }
    if separated(&nodes[source], &nodes[target], solver.theta) {
        m2l(solver, &nodes[source], &nodes[target], defects, acc)?;
        return Ok(());
    }
    let source_leaf = nodes[source].children.is_empty();
    let target_leaf = nodes[target].children.is_empty();
    if source_leaf && target_leaf {
        direct_between(solver, &nodes[source], &nodes[target], defects, acc)?;
        return Ok(());
    }
    if target_leaf || (!source_leaf && nodes[source].half >= nodes[target].half) {
        for child in nodes[source].children.clone() {
            interact(solver, nodes, child, target, defects, acc)?;
        }
    } else {
        for child in nodes[target].children.clone() {
            interact(solver, nodes, source, child, defects, acc)?;
        }
    }
    Ok(())
}

fn separated(source: &Node, target: &Node, theta: f64) -> bool {
    let distance = length(sub_vec(target.center, source.center));
    distance > (source.half + target.half) / theta
}

#[allow(clippy::needless_range_loop)]
fn m2l(
    solver: &FmmSolver,
    source: &Node,
    target: &Node,
    defects: &[DefectSource],
    acc: &mut [LocalField],
) -> Result<(), SaddleError> {
    let r = sub_vec(target.center, source.center);
    let dipole = ElasticDipole::from_tensor(source.dipole)?;
    let mut strain = solver.green.strain_from_dipole(r, dipole)?;
    let gradient = solver.green.strain_gradient_from_dipole(r, dipole)?;
    for axis in 0..3 {
        let moment = ElasticDipole::from_tensor(source.arm[axis])?;
        let slope = solver.green.strain_gradient_from_dipole(r, moment)?;
        for i in 0..3 {
            for j in 0..3 {
                strain[i][j] -= slope[i][j][axis];
            }
        }
    }
    let order = particle_order(target, defects);
    for id in order {
        let delta = sub_vec(defects[id].position, target.center);
        let mut local = strain;
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    local[i][j] += gradient[i][j][k] * delta[k];
                }
            }
        }
        add_field(&mut acc[id], local, gradient);
    }
    Ok(())
}

fn direct_leaf(
    solver: &FmmSolver,
    node: &Node,
    defects: &[DefectSource],
    acc: &mut [LocalField],
) -> Result<(), SaddleError> {
    let ids = particle_order(node, defects);
    for (a, i) in ids.iter().enumerate() {
        for j in ids.iter().skip(a + 1) {
            add_pair(solver, defects, *i, *j, acc)?;
        }
    }
    Ok(())
}

fn direct_between(
    solver: &FmmSolver,
    source: &Node,
    target: &Node,
    defects: &[DefectSource],
    acc: &mut [LocalField],
) -> Result<(), SaddleError> {
    let left = particle_order(source, defects);
    let right = particle_order(target, defects);
    for i in &left {
        for j in &right {
            add_pair(solver, defects, *i, *j, acc)?;
        }
    }
    Ok(())
}

fn particle_order(node: &Node, defects: &[DefectSource]) -> Vec<usize> {
    let _ = defects;
    node.ids.clone()
}

fn add_pair(
    solver: &FmmSolver,
    defects: &[DefectSource],
    i: usize,
    j: usize,
    acc: &mut [LocalField],
) -> Result<(), SaddleError> {
    let rij = sub_vec(defects[i].position, defects[j].position);
    let strain = solver.green.strain_from_dipole(rij, defects[j].dipole)?;
    let gradient = solver
        .green
        .strain_gradient_from_dipole(rij, defects[j].dipole)?;
    add_field(&mut acc[i], strain, gradient);
    let rji = [-rij[0], -rij[1], -rij[2]];
    let strain = solver.green.strain_from_dipole(rji, defects[i].dipole)?;
    let gradient = solver
        .green
        .strain_gradient_from_dipole(rji, defects[i].dipole)?;
    add_field(&mut acc[j], strain, gradient);
    Ok(())
}

fn add_field(field: &mut LocalField, strain: M3, gradient: StrainGradient) {
    let mut tensor = field.strain.tensor();
    for i in 0..3 {
        for j in 0..3 {
            tensor[i][j] += strain[i][j];
        }
    }
    field.strain = Strain::from_tensor(tensor).unwrap_or(field.strain);
    if let Some(slot) = field.gradient.as_mut() {
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    slot[i][j][k] += gradient[i][j][k];
                }
            }
        }
    }
}

fn first_derivative(r: [f64; 3], lambda: f64) -> [[[f64; 3]; 3]; 3] {
    let (inv_r3, inv_r5, _, _) = powers(r);
    let mut out = [[[0.0; 3]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                let mut value = -lambda * kronecker(i, j) * r[k] * inv_r3;
                if i == k {
                    value += r[j] * inv_r3;
                }
                if j == k {
                    value += r[i] * inv_r3;
                }
                value -= 3.0 * r[i] * r[j] * r[k] * inv_r5;
                out[i][j][k] = value;
            }
        }
    }
    out
}

fn second_derivative(r: [f64; 3], lambda: f64) -> [[[[f64; 3]; 3]; 3]; 3] {
    let (inv_r3, inv_r5, inv_r7, _) = powers(r);
    let mut out = [[[[0.0; 3]; 3]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                for m in 0..3 {
                    let mut value = -lambda * kronecker(i, j) * kronecker(k, m) * inv_r3;
                    value += 3.0 * lambda * kronecker(i, j) * r[k] * r[m] * inv_r5;
                    value += (kronecker(i, k) * kronecker(j, m)
                        + kronecker(j, k) * kronecker(i, m))
                        * inv_r3;
                    value -=
                        3.0 * (kronecker(i, k) * r[j] + kronecker(j, k) * r[i]) * r[m] * inv_r5;
                    value -= 3.0
                        * (kronecker(i, m) * r[j] * r[k]
                            + kronecker(j, m) * r[i] * r[k]
                            + kronecker(k, m) * r[i] * r[j])
                        * inv_r5;
                    value += 15.0 * r[i] * r[j] * r[k] * r[m] * inv_r7;
                    out[i][j][k][m] = value;
                }
            }
        }
    }
    out
}

fn third_derivative(r: [f64; 3], lambda: f64) -> [[[[[f64; 3]; 3]; 3]; 3]; 3] {
    let (inv_r3, inv_r5, inv_r7, inv_r9) = powers(r);
    let _ = inv_r3;
    let mut out = [[[[[0.0; 3]; 3]; 3]; 3]; 3];
    for n in 0..3 {
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for m in 0..3 {
                        let mut value =
                            3.0 * lambda * kronecker(i, j) * kronecker(k, m) * r[n] * inv_r5;
                        value += 3.0
                            * lambda
                            * kronecker(i, j)
                            * (kronecker(n, k) * r[m] + r[k] * kronecker(n, m))
                            * inv_r5;
                        value -= 15.0 * lambda * kronecker(i, j) * r[k] * r[m] * r[n] * inv_r7;
                        value -= 3.0
                            * (kronecker(i, k) * kronecker(j, m)
                                + kronecker(j, k) * kronecker(i, m))
                            * r[n]
                            * inv_r5;
                        let u_n =
                            kronecker(i, k) * kronecker(n, j) + kronecker(j, k) * kronecker(n, i);
                        value -= 3.0 * u_n * r[m] * inv_r5;
                        value -= 3.0
                            * (kronecker(i, k) * r[j] + kronecker(j, k) * r[i])
                            * kronecker(n, m)
                            * inv_r5;
                        value += 15.0
                            * (kronecker(i, k) * r[j] + kronecker(j, k) * r[i])
                            * r[m]
                            * r[n]
                            * inv_r7;
                        let v_n = kronecker(i, m)
                            * (kronecker(n, j) * r[k] + r[j] * kronecker(n, k))
                            + kronecker(j, m) * (kronecker(n, i) * r[k] + r[i] * kronecker(n, k))
                            + kronecker(k, m) * (kronecker(n, i) * r[j] + r[i] * kronecker(n, j));
                        value -= 3.0 * v_n * inv_r5;
                        value += 15.0
                            * (kronecker(i, m) * r[j] * r[k]
                                + kronecker(j, m) * r[i] * r[k]
                                + kronecker(k, m) * r[i] * r[j])
                            * r[n]
                            * inv_r7;
                        value += 15.0
                            * (kronecker(n, i) * r[j] * r[k] * r[m]
                                + r[i] * kronecker(n, j) * r[k] * r[m]
                                + r[i] * r[j] * kronecker(n, k) * r[m]
                                + r[i] * r[j] * r[k] * kronecker(n, m))
                            * inv_r7;
                        value -= 105.0 * r[i] * r[j] * r[k] * r[m] * r[n] * inv_r9;
                        out[i][j][k][m][n] = value;
                    }
                }
            }
        }
    }
    out
}

fn powers(r: [f64; 3]) -> (f64, f64, f64, f64) {
    let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    let inv_r2 = 1.0 / r2;
    let inv_r = inv_r2.sqrt();
    let inv_r3 = inv_r * inv_r2;
    let inv_r5 = inv_r3 * inv_r2;
    let inv_r7 = inv_r5 * inv_r2;
    let inv_r9 = inv_r7 * inv_r2;
    (inv_r3, inv_r5, inv_r7, inv_r9)
}

fn kronecker(i: usize, j: usize) -> f64 {
    if i == j { 1.0 } else { 0.0 }
}
