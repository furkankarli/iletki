//! High-precision `f64` 2D CAD curve tessellation with exact curvature/sagitta flatness bounds.
//!
//! All evaluations anchor coordinates locally in `f64` before reconstructing world positions, so
//! quadratic/cubic Béziers, circular arcs, circles, and rotated elliptical arcs stay exact even at
//! national-grid / UTM coordinates (`10^6..10^9`). Every entry point guards against `NaN`, `Inf`,
//! and extreme tolerance inputs.

use iletki_core::Vec2;

/// Hard upper bound on segments emitted per single curve primitive (guards against hostile tiny
/// tolerances).
pub const MAX_CURVE_SEGMENTS: usize = 2048;

fn sanitize_tolerance(tolerance_world: f64, scale_hint: f64) -> f64 {
    if tolerance_world.is_finite() && tolerance_world > 0.0 {
        tolerance_world
    } else if scale_hint.is_finite() && scale_hint > 0.0 {
        (scale_hint * 1e-3).max(1e-6)
    } else {
        1e-3
    }
}

/// Flattens a quadratic Bézier curve `(p0, p1, p2)` into a polyline whose maximum chord deviation
/// does not exceed `tolerance_world`.
///
/// Appends points (including `p0` and `p2`) into `out`. Ignores non-finite inputs cleanly.
pub fn flatten_quad_bezier(
    p0: Vec2,
    p1: Vec2,
    p2: Vec2,
    tolerance_world: f64,
    out: &mut Vec<Vec2>,
) {
    if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
        return;
    }
    // Anchor at p0 for cancellation-free UTM arithmetic.
    let q1 = p1 - p0;
    let q2 = p2 - p0;
    let scale = q1.length().max(q2.length());
    if scale <= 1e-12 {
        out.push(p0);
        return;
    }
    let tol = sanitize_tolerance(tolerance_world, scale);
    // Exact quadratic Bézier midpoint deviation from chord: ||p0 - 2*p1 + p2|| / 4, bound / 8.
    let dd = (q2 - q1 * 2.0).length();
    let n = if dd <= 1e-12 {
        1usize
    } else {
        let est = (dd / (4.0 * tol)).sqrt().ceil();
        if est.is_finite() {
            (est as usize).clamp(1, MAX_CURVE_SEGMENTS)
        } else {
            MAX_CURVE_SEGMENTS
        }
    };
    out.reserve(n + 1);
    for i in 0..=n {
        let t = (i as f64) / (n as f64);
        let u = 1.0 - t;
        let local = q1 * (2.0 * u * t) + q2 * (t * t);
        out.push(p0 + local);
    }
}

/// Flattens a cubic Bézier curve `(p0, p1, p2, p3)` into a polyline using Wang's exact curvature
/// bound so maximum chord deviation does not exceed `tolerance_world`.
///
/// Appends points (including `p0` and `p3`) into `out`. Ignores non-finite inputs cleanly.
pub fn flatten_cubic_bezier(
    p0: Vec2,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    tolerance_world: f64,
    out: &mut Vec<Vec2>,
) {
    if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() || !p3.is_finite() {
        return;
    }
    let q1 = p1 - p0;
    let q2 = p2 - p0;
    let q3 = p3 - p0;
    let scale = q1.length().max(q2.length()).max(q3.length());
    if scale <= 1e-12 {
        out.push(p0);
        return;
    }
    let tol = sanitize_tolerance(tolerance_world, scale);
    // Wang's formula: max ||B''(t)|| <= 6 * max(||p0 - 2p1 + p2||, ||p1 - 2p2 + p3||),
    // chord deviation <= max ||B''|| / (8 * n^2) = 0.75 * m / n^2.
    let m0 = (q2 - q1 * 2.0).length();
    let m1 = (q3 - q2 * 2.0 + q1).length();
    let m = m0.max(m1);
    let n = if m <= 1e-12 {
        1usize
    } else {
        let est = (0.75 * m / tol).sqrt().ceil();
        if est.is_finite() {
            (est as usize).clamp(1, MAX_CURVE_SEGMENTS)
        } else {
            MAX_CURVE_SEGMENTS
        }
    };
    out.reserve(n + 1);
    for i in 0..=n {
        let t = (i as f64) / (n as f64);
        let u = 1.0 - t;
        let t2 = t * t;
        let u2 = u * u;
        let local = q1 * (3.0 * u2 * t) + q2 * (3.0 * u * t2) + q3 * (t2 * t);
        out.push(p0 + local);
    }
}

/// Flattens a circular arc centered at `center` with `radius`, starting at `start_angle` (radians)
/// and sweeping `sweep_angle` (radians; positive CCW, negative CW) within `tolerance_world`.
pub fn flatten_arc(
    center: Vec2,
    radius: f64,
    start_angle: f64,
    sweep_angle: f64,
    tolerance_world: f64,
    out: &mut Vec<Vec2>,
) {
    flatten_elliptical_arc(
        center,
        Vec2::new(radius, radius),
        0.0,
        start_angle,
        sweep_angle,
        tolerance_world,
        out,
    );
}

/// Flattens a rotated elliptical arc centered at `center` with semi-axes `radii`, rotated by
/// `rotation` radians, spanning `start_angle..start_angle + sweep_angle` within `tolerance_world`.
pub fn flatten_elliptical_arc(
    center: Vec2,
    radii: Vec2,
    rotation: f64,
    start_angle: f64,
    sweep_angle: f64,
    tolerance_world: f64,
    out: &mut Vec<Vec2>,
) {
    if !center.is_finite()
        || !radii.is_finite()
        || !rotation.is_finite()
        || !start_angle.is_finite()
        || !sweep_angle.is_finite()
    {
        return;
    }
    let rx = radii.x.abs();
    let ry = radii.y.abs();
    let r_max = rx.max(ry);
    if r_max <= 1e-12 || sweep_angle.abs() <= 1e-12 {
        return;
    }
    let sweep = sweep_angle.clamp(-std::f64::consts::TAU, std::f64::consts::TAU);
    let tol = sanitize_tolerance(tolerance_world, r_max);
    // Exact sagitta bound on bounding circle r_max: sagitta = r_max * (1 - cos(dtheta / 2)) <= tol.
    let cos_half = (1.0 - tol / r_max).clamp(-1.0, 1.0);
    let max_step = 2.0 * cos_half.acos();
    let n = if max_step.is_finite() && max_step > 1e-6 {
        let min_segs = if sweep.abs() >= std::f64::consts::TAU - 1e-6 {
            8usize
        } else {
            2usize
        };
        ((sweep.abs() / max_step).ceil() as usize).clamp(min_segs, MAX_CURVE_SEGMENTS)
    } else {
        MAX_CURVE_SEGMENTS
    };
    let (sin_rot, cos_rot) = rotation.sin_cos();
    out.reserve(n + 1);
    for i in 0..=n {
        let t = (i as f64) / (n as f64);
        let theta = start_angle + sweep * t;
        let lx = rx * theta.cos();
        let ly = ry * theta.sin();
        let wx = lx * cos_rot - ly * sin_rot;
        let wy = lx * sin_rot + ly * cos_rot;
        out.push(center + Vec2::new(wx, wy));
    }
}

/// Computes a conservative screen-space world tolerance (`px_error / zoom`) for curve flattening
/// under a 2D camera zoom (`points / world_unit`).
#[must_use]
pub fn screen_curve_tolerance(zoom: f64, max_error_pt: f64) -> f64 {
    if !zoom.is_finite() || zoom <= 0.0 || !max_error_pt.is_finite() || max_error_pt <= 0.0 {
        return 1e-2;
    }
    (max_error_pt / zoom).max(1e-9)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bezier_and_arc_flattening_respect_tolerance_at_utm_coordinates() {
        let utm = Vec2::new(661_858.125, 4_491_159.875);
        let tol = 0.005;

        // Quarter circle of radius 10 m: every sampled point lies on exact radius and every chord
        // midpoint error is <= tol!
        let mut arc = Vec::new();
        flatten_arc(utm, 10.0, 0.0, std::f64::consts::FRAC_PI_2, tol, &mut arc);
        assert!(arc.len() >= 10);
        for p in &arc {
            let err = ((*p - utm).length() - 10.0).abs();
            assert!(err < 1e-9, "arc point deviated from circle by {err}");
        }
        for pair in arc.windows(2) {
            let mid = (pair[0] + pair[1]) * 0.5;
            let sagitta = 10.0 - (mid - utm).length();
            assert!(
                sagitta <= tol * 1.01,
                "chord sagitta {sagitta} exceeded tolerance {tol}"
            );
        }

        // Cubic Bézier S-curve at UTM.
        let mut cubic = Vec::new();
        flatten_cubic_bezier(
            utm,
            utm + Vec2::new(4.0, 8.0),
            utm + Vec2::new(8.0, -8.0),
            utm + Vec2::new(12.0, 0.0),
            tol,
            &mut cubic,
        );
        assert!(cubic.len() >= 16);
        assert!(cubic.first().unwrap().approx_eq(utm, 1e-9));
        assert!(
            cubic
                .last()
                .unwrap()
                .approx_eq(utm + Vec2::new(12.0, 0.0), 1e-9)
        );

        // Quadratic Bézier at UTM.
        let mut quad = Vec::new();
        flatten_quad_bezier(
            utm,
            utm + Vec2::new(5.0, 10.0),
            utm + Vec2::new(10.0, 0.0),
            tol,
            &mut quad,
        );
        assert!(quad.len() >= 12);
        assert!(quad.first().unwrap().approx_eq(utm, 1e-9));
        assert!(
            quad.last()
                .unwrap()
                .approx_eq(utm + Vec2::new(10.0, 0.0), 1e-9)
        );
    }

    #[test]
    fn hostile_curve_inputs_never_panic_or_explode() {
        let mut out = Vec::new();
        flatten_quad_bezier(
            Vec2::new(f64::NAN, 0.0),
            Vec2::ZERO,
            Vec2::X,
            0.01,
            &mut out,
        );
        flatten_cubic_bezier(
            Vec2::ZERO,
            Vec2::X,
            Vec2::new(f64::INFINITY, 1.0),
            Vec2::Y,
            0.01,
            &mut out,
        );
        flatten_arc(Vec2::ZERO, -0.0, 0.0, 1.0, 1e-18, &mut out);
        assert!(out.is_empty());

        // Hostile tiny tolerance still caps cleanly at MAX_CURVE_SEGMENTS.
        flatten_arc(
            Vec2::ZERO,
            100.0,
            0.0,
            std::f64::consts::TAU,
            1e-15,
            &mut out,
        );
        assert_eq!(out.len(), MAX_CURVE_SEGMENTS + 1);
    }
}
