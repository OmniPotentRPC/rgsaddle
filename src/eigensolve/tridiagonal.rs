//! Dense symmetric spectrum with the same digits on every processor.
//!
//! faer picks its kernels from the instructions of the processor, so its last
//! digits differ between machines. Here every operation is a scalar one in a
//! fixed order, and the QL iteration is [`rgmin::tridiagonal_eig`], which calls
//! no function of the host's math library.

use std::rc::Rc;

use ndarray::{Array1, Array2, ArrayView2};
use rgmin::{TridiagVectors, tridiagonal_eig};

use crate::error::SaddleError;

/// Ascending eigenvalues of the symmetric matrix `a`, and its eigenvectors as
/// columns.
///
/// Parts of `a` that do not couple are solved one by one, so an eigenvector is
/// exactly zero outside its part. A planar molecule, for one, keeps its
/// in-plane and out-of-plane coordinates apart.
///
/// # Errors
///
/// [`SaddleError::NonFinite`] when an entry is not finite or the iteration
/// overflows, [`SaddleError::Solver`] when it does not converge.
pub(super) fn tridiagonal_eigh(
    a: ArrayView2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), SaddleError> {
    let n = a.nrows();
    if !a.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("tridiagonal_eigh"));
    }
    let mut pairs = Vec::with_capacity(n);
    for part in uncoupled_parts(a) {
        let (values, rows) = part_eigh(a, &part)?;
        let rows = Rc::new((part, rows));
        pairs.extend(
            values
                .into_iter()
                .enumerate()
                .map(|(column, value)| (value, column, Rc::clone(&rows))),
        );
    }
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));

    let mut values = Array1::zeros(n);
    let mut vectors = Array2::zeros((n, n));
    for (k, (value, column, rows)) in pairs.iter().enumerate() {
        let (part, rows) = rows.as_ref();
        values[k] = *value;
        for (row, &i) in rows.chunks_exact(part.len()).zip(part) {
            vectors[(i, k)] = row[*column];
        }
    }
    Ok((values, vectors))
}

/// The sets of rows of `a` that no entry couples, each ordered by the size of
/// its diagonal entries.
///
/// An entry of at most `eps sqrt(|a_ii a_jj|)` counts as zero. Without it no
/// eigenvalue moves by more than `n eps` times the largest entry, and an
/// eigenvalue of a positive definite matrix moves by a rounding error of that
/// eigenvalue, however small it is (Demmel and Veselic, SIAM J. Matrix Anal.
/// Appl. 13, 1204 (1992), <doi:10.1137/0613074>).
fn uncoupled_parts(a: ArrayView2<f64>) -> Vec<Vec<usize>> {
    let root: Vec<f64> = a.diag().iter().map(|d| d.abs().sqrt()).collect();
    let mut rest: Vec<usize> = (0..a.nrows()).collect();
    let mut parts = Vec::new();
    while !rest.is_empty() {
        let mut part = vec![rest.remove(0)];
        let mut next = 0;
        while next < part.len() {
            let i = part[next];
            next += 1;
            rest.retain(|&j| {
                let coupled = a[(i, j)].abs() > f64::EPSILON * root[i] * root[j];
                if coupled {
                    part.push(j);
                }
                !coupled
            });
        }
        part.sort_by(|&i, &j| {
            let by_size = a[(i, i)].abs().total_cmp(&a[(j, j)].abs());
            by_size.then(i.cmp(&j))
        });
        parts.push(part);
    }
    parts
}

/// Eigenvalues of the rows and columns `part` of `a`, and their eigenvectors
/// as the columns of a row-major matrix.
///
/// Householder reflections reduce the matrix to tridiagonal form from the last
/// row up (Martin, Reinsch, and Wilkinson, Numer. Math. 11, 181 (1968),
/// <doi:10.1007/BF02161841>), and the implicit QL iteration finds the spectrum
/// of that form. Both steps lose the small eigenvalues of a graded matrix
/// unless its large entries stand last, which is the order of `part`. Rows in
/// two groups of very different size lose them in either order.
fn part_eigh(a: ArrayView2<f64>, part: &[usize]) -> Result<(Vec<f64>, Vec<f64>), SaddleError> {
    let n = part.len();
    let mut work = Vec::with_capacity(n * n);
    for &i in part {
        work.extend(part.iter().map(|&j| a[(i, j)]));
    }
    let (off, weight) = reduce(&mut work, n);
    let diag: Vec<f64> = (0..n).map(|i| work[i * n + i]).collect();
    let tri = tridiagonal_eig(&diag, &off, TridiagVectors::All).map_err(|error| match error {
        rgmin::SmallEigenError::NotFinite => SaddleError::NonFinite("tridiagonal_eigh"),
        other => SaddleError::Solver(other.to_string()),
    })?;
    let mut rows = tri
        .vectors
        .ok_or_else(|| SaddleError::Solver("tridiagonal QL returned no eigenvectors".into()))?;
    reflect_back(&work, &weight, &mut rows, n);
    Ok((tri.values, rows))
}

/// Reduce the row-major symmetric `a` to tridiagonal form.
///
/// The diagonal of the form stays on the diagonal of `a`. Returned are the
/// couplings of rows `i` and `i + 1` and the weight `h = u.u / 2` of the
/// reflection `1 - u u^T / h` of each row, whose `u` is left in the row before
/// the diagonal. A weight of zero means that the row needed no reflection.
fn reduce(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut off = vec![0.0; n - 1];
    let mut weight = vec![0.0; n];
    let mut p = vec![0.0; n];
    for i in (1..n).rev() {
        let (above, rest) = a.split_at_mut(i * n);
        let u = &mut rest[..i];
        let scale = u[..i - 1].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        if scale == 0.0 {
            off[i - 1] = u[i - 1];
            continue;
        }
        let scale = scale.max(u[i - 1].abs());
        for x in u.iter_mut() {
            *x /= scale;
        }
        let square = dot(u, u);
        let last = u[i - 1];
        let g = if last >= 0.0 {
            -square.sqrt()
        } else {
            square.sqrt()
        };
        off[i - 1] = scale * g;
        let h = square - last * g;
        u[i - 1] = last - g;
        weight[i] = h;

        let p = &mut p[..i];
        p.fill(0.0);
        for (row, &x) in above.chunks_exact(n).zip(u.iter()) {
            for (sum, &entry) in p.iter_mut().zip(row) {
                *sum += x * entry;
            }
        }
        let half = dot(p, u) / (h + h);
        for (x, &y) in p.iter_mut().zip(u.iter()) {
            *x = (*x - half * y) / h;
        }
        for (row, (&uj, &pj)) in above.chunks_exact_mut(n).zip(u.iter().zip(p.iter())) {
            for (entry, (&uk, &pk)) in row.iter_mut().zip(u.iter().zip(p.iter())) {
                *entry -= uj * pk + pj * uk;
            }
        }
    }
    (off, weight)
}

/// Apply the reflections of [`reduce`] to the row-major `vectors`, one
/// eigenvector per column, in the reverse of the order in which they were made.
fn reflect_back(a: &[f64], weight: &[f64], vectors: &mut [f64], n: usize) {
    let mut sums = vec![0.0; n];
    for i in 1..n {
        if weight[i] == 0.0 {
            continue;
        }
        let u = &a[i * n..i * n + i];
        sums.fill(0.0);
        for (row, &x) in vectors.chunks_exact(n).zip(u) {
            for (sum, &entry) in sums.iter_mut().zip(row) {
                *sum += x * entry;
            }
        }
        for (row, &x) in vectors.chunks_exact_mut(n).zip(u) {
            let x = x / weight[i];
            for (entry, &sum) in row.iter_mut().zip(&sums) {
                *entry -= x * sum;
            }
        }
    }
}

/// Dot product summed in the order of the entries.
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).fold(0.0, |sum, (a, b)| sum + a * b)
}
