//! A path through frames, parametrized by arc length.
//!
//! [`ArcPath`] is the spline through ordered frames, such as the images of a
//! converged band. [`PathGeometry`] is the point, tangent and curvature at one
//! arc length.

use ndarray::{Array1, Array2};

use crate::error::SaddleError;
use crate::reparam::Spline;

/// One frame of a path, with its parameter.
///
/// The frames given to [`ArcPath::new`] must share one length, be finite,
/// and have strictly increasing [`PathFrame::arc`].
#[derive(Clone, Debug)]
pub struct PathFrame {
    /// Cartesian coordinates of the frame.
    pub positions: Array1<f64>,
    /// Path parameter of the frame. [`ArcPath::from_positions`] uses the
    /// summed chord lengths from the first frame.
    pub arc: f64,
}

/// Cubic-spline path `X(s)` through ordered frames.
///
/// [`ArcPath::geometry`] returns the point, tangent and curvature of the
/// path at any `s`. The PAFI estimators of rgflux
/// (`rgflux::pafi::cartesian::pafi_profile` and `zero_temperature_barrier`)
/// take the path and the values of `s` to sample.
///
/// Every coordinate is the not-a-knot cubic spline of the frames over
/// their [`PathFrame::arc`] values: the spline interpolation of NEB images
/// of Swinburne and Marinica (2018) and the default end condition of
/// scipy's `CubicSpline`, which their reference code uses. Two frames give
/// the straight line and three the parabola through them. `X`, `X'` and
/// `X''` are continuous, so the hyperplanes turn smoothly along the path
/// and the plane through a frame is the same from either side of it.
#[derive(Clone, Debug)]
pub struct ArcPath {
    spline: Spline,
}

/// Position and the first three parameter derivatives of a path, from
/// [`ArcPath::geometry`]. `rgflux::pafi::cartesian::average_hyperplane`
/// takes one of these as the plane it samples.
#[derive(Clone, Debug)]
pub struct PathGeometry {
    /// `X(s)`.
    pub positions: Array1<f64>,
    /// `X' = dX/ds`, the hyperplane normal before any center-of-mass part
    /// is removed.
    pub tangent: Array1<f64>,
    /// `X'' = d²X/ds²`.
    pub curvature: Array1<f64>,
    /// `d³X/ds³`, the third derivative of the cubic spline, constant on
    /// each segment. At an interior knot it is the value of the segment
    /// the spline selects there.
    pub jerk: Array1<f64>,
    /// `s`.
    pub arc: f64,
}

fn finite_tangent(tangent: &Array1<f64>) -> Result<(), SaddleError> {
    if !tangent.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("PAFI tangent"));
    }
    // 1e-10 matches the band tangent cutoff. A turning parabola is far below it.
    let norm2 = tangent.dot(tangent);
    if !(norm2.is_finite() && norm2 > 1e-20) {
        return Err(SaddleError::Invalid("PAFI tangent vanished".into()));
    }
    Ok(())
}

fn finite_row(row: &Array1<f64>) -> bool {
    row.iter().all(|v| v.is_finite())
}

/// Chord length. The plain sum of squares is kept when it is finite so
/// existing arc values stay bit-stable. A separating coordinate past
/// about 1e154 overflows that sum and takes the scaled norm instead.
fn chord_length(left: &Array1<f64>, right: &Array1<f64>) -> f64 {
    let mut scale = 0.0_f64;
    let mut sumsq = 0.0_f64;
    let mut naive = 0.0_f64;
    let mut naive_ok = true;
    for (a, b) in right.iter().zip(left.iter()) {
        let d = a - b;
        if !d.is_finite() {
            return d;
        }
        if naive_ok {
            naive += d * d;
            if !naive.is_finite() {
                naive_ok = false;
            }
        }
        let ax = d.abs();
        if ax == 0.0 {
            continue;
        }
        if ax > scale {
            let ratio = if scale == 0.0 { 0.0 } else { scale / ax };
            sumsq = sumsq * ratio * ratio + 1.0;
            scale = ax;
        } else {
            let ratio = ax / scale;
            sumsq += ratio * ratio;
        }
    }
    if naive_ok {
        naive.sqrt()
    } else {
        scale * sumsq.sqrt()
    }
}

impl ArcPath {
    /// Build the path from ordered frames and their parameters.
    ///
    /// The parameter is the caller's: chord lengths, as
    /// [`ArcPath::from_positions`] takes, or any strictly increasing scale
    /// such as the normalized distance from the first frame. `dF/ds` and the
    /// arcs passed to the rgflux PAFI profile are in that parameter.
    ///
    /// Returns [`SaddleError::Invalid`] for fewer than two frames, for a
    /// parameter that does not strictly increase or is not finite, for
    /// neighboring frames that are equal, or for a singular spline system;
    /// and [`SaddleError::Shape`] for empty frames, frames of unequal length,
    /// or a coordinate that is not finite.
    pub fn new(frames: Vec<PathFrame>) -> Result<Self, SaddleError> {
        if frames.len() < 2 {
            return Err(SaddleError::Invalid(
                "a PAFI path needs at least two frames".into(),
            ));
        }
        let n = frames[0].positions.len();
        if n == 0 {
            return Err(SaddleError::Shape("PAFI path frame is empty".into()));
        }
        for (i, frame) in frames.iter().enumerate() {
            if frame.positions.len() != n || !frame.positions.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::Shape(
                    "PAFI path frames must share one finite length".into(),
                ));
            }
            if !frame.arc.is_finite() || (i > 0 && frame.arc <= frames[i - 1].arc) {
                return Err(SaddleError::Invalid(
                    "PAFI arc length must strictly increase".into(),
                ));
            }
            if i > 0 && frame.positions == frames[i - 1].positions {
                return Err(SaddleError::Invalid(
                    "neighboring PAFI frames must differ".into(),
                ));
            }
        }
        let arcs: Vec<f64> = frames.iter().map(|frame| frame.arc).collect();
        let mut values = Array2::zeros((frames.len(), n));
        for (mut row, frame) in values.outer_iter_mut().zip(&frames) {
            row.assign(&frame.positions);
        }
        let spline = Spline::fit(&arcs, &values)
            .ok_or_else(|| SaddleError::Invalid("the PAFI spline system is singular".into()))?;
        Ok(Self { spline })
    }

    /// The same curve traversed from the last frame, with the parameter
    /// `first + last - s`. Integrating it gives the reversal test of a
    /// profile: its forward barrier starts from the other end.
    pub fn reversed(&self) -> Result<Self, SaddleError> {
        let (first, last) = self.bounds();
        if !(first + last).is_finite() {
            return Err(SaddleError::Invalid(
                "PAFI arc bounds are too large to reverse".into(),
            ));
        }
        let values = self.spline.values();
        Self::new(
            self.spline
                .knots()
                .iter()
                .zip(values.outer_iter())
                .rev()
                .map(|(arc, positions)| PathFrame {
                    positions: positions.to_owned(),
                    arc: first + last - arc,
                })
                .collect(),
        )
    }

    /// Build the path from frames in order, reactant first, such as the
    /// images of a nudged elastic band.
    ///
    /// The parameter of each frame is the summed length of the straight
    /// chords from the first, `|x₁ - x₀|` and so on in the whole coordinate
    /// vector, so `s` has the length unit of the positions and `dF/ds` is an
    /// energy per length. The curve through the frames is the spline of
    /// [`ArcPath`], not the chords. Neighboring frames must be finite and
    /// distinct; otherwise this returns [`SaddleError::Invalid`], and
    /// [`SaddleError::Shape`] for frames of unequal length.
    pub fn from_positions(positions: &[Array1<f64>]) -> Result<Self, SaddleError> {
        if positions.len() < 2 {
            return Err(SaddleError::Invalid(
                "a PAFI path needs at least two frames".into(),
            ));
        }
        let width = positions[0].len();
        if width == 0 || positions.iter().any(|frame| frame.len() != width) {
            return Err(SaddleError::Shape(
                "PAFI path frames must share one nonempty length".into(),
            ));
        }
        let mut arc = 0.0;
        let mut frames = Vec::with_capacity(positions.len());
        frames.push(PathFrame {
            positions: positions[0].clone(),
            arc,
        });
        for pair in positions.windows(2) {
            let step = chord_length(&pair[0], &pair[1]);
            if !(step.is_finite() && step > 0.0) {
                return Err(SaddleError::Invalid(
                    "PAFI frames must be finite and distinct".into(),
                ));
            }
            arc += step;
            frames.push(PathFrame {
                positions: pair[1].clone(),
                arc,
            });
        }
        Self::new(frames)
    }

    /// Parameter of the first frame and of the last. [`ArcPath::geometry`]
    /// accepts this range.
    pub fn bounds(&self) -> (f64, f64) {
        let knots = self.spline.knots();
        (knots[0], knots[knots.len() - 1])
    }

    /// Parameter of every frame, in order. Passed to the rgflux PAFI
    /// profile it samples one hyperplane through each frame.
    pub fn arcs(&self) -> Vec<f64> {
        self.spline.knots().to_vec()
    }

    /// Spline geometry at `arc`, which must lie in [`ArcPath::bounds`]; a
    /// parameter outside it is [`SaddleError::Invalid`], and a `NaN` or
    /// infinite `arc` is [`SaddleError::NonFinite`]. A vanished tangent is
    /// [`SaddleError::Invalid`]. A non-finite derivative is [`SaddleError::NonFinite`].
    pub fn geometry(&self, arc: f64) -> Result<PathGeometry, SaddleError> {
        if !arc.is_finite() {
            return Err(SaddleError::NonFinite("PAFI arc"));
        }
        let (first, last) = self.bounds();
        if arc < first || arc > last {
            return Err(SaddleError::Invalid(format!(
                "PAFI coordinate {arc} is outside [{first}, {last}]"
            )));
        }
        let [positions, tangent, curvature, jerk] = self.spline.derivatives(arc);
        finite_tangent(&tangent)?;
        if !finite_row(&positions) || !finite_row(&curvature) || !finite_row(&jerk) {
            return Err(SaddleError::NonFinite("PAFI path derivative"));
        }
        Ok(PathGeometry {
            positions,
            tangent,
            curvature,
            jerk,
            arc,
        })
    }
}

impl PathGeometry {
    /// Position, tangent, and curvature of `spline` at `arc`.
    ///
    /// The polyline geometry of [`ArcPath`] stays a chord. This reads the
    /// cubic [`Spline`] instead, which is the path a fixed-energy
    /// trajectory integrates.
    ///
    /// # Errors
    ///
    /// The errors of [`Spline::sample`].
    pub fn on_spline(spline: &Spline, arc: f64) -> Result<Self, SaddleError> {
        let sample = spline.sample(arc)?;
        // The third derivative is the one-sided value from `derivatives`,
        // the same segment `ArcPath::geometry` reads.
        let jerk = spline.derivatives(arc)[3].clone();
        finite_tangent(&sample.first)?;
        if !finite_row(&sample.value) || !finite_row(&sample.second) || !finite_row(&jerk) {
            return Err(SaddleError::NonFinite("PAFI path derivative"));
        }
        Ok(Self {
            positions: sample.value,
            tangent: sample.first,
            curvature: sample.second,
            jerk,
            arc,
        })
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::{ArcPath, PathFrame};
    use crate::error::SaddleError;

    #[test]
    fn unequal_frames_are_a_shape_error() {
        let frames = [array![0.0, 0.0, 0.0], array![0.0, 0.0, 0.0, 1.0]];
        let err = ArcPath::from_positions(&frames).unwrap_err();
        assert!(matches!(err, SaddleError::Shape(_)), "{err}");
    }

    #[test]
    fn a_turning_parabola_has_no_tangent_at_the_tip() {
        let frames = vec![
            PathFrame {
                positions: array![0.0, 0.0, 0.0],
                arc: 0.0,
            },
            PathFrame {
                positions: array![1.0, 0.0, 0.0],
                arc: 1.0,
            },
            PathFrame {
                positions: array![0.0, 0.0, 0.0],
                arc: 2.0,
            },
        ];
        let path = ArcPath::new(frames).unwrap();
        let start = path.geometry(0.0).unwrap();
        assert!(start.tangent[0] > 1.0, "{:?}", start.tangent);
        let err = path.geometry(1.0).unwrap_err();
        assert!(matches!(err, SaddleError::Invalid(_)), "{err}");
    }
}
