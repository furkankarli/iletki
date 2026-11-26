//! Pure-Rust `f64` CAD/BIM engineering measurement math and unit formatting.
//!
//! All computations operate in `f64` relative to anchor points so national-grid / UTM scenes
//! (`10^6..10^7 m`) preserve sub-millimeter accuracy without cancellation. Every entry point
//! guards against `NaN`, `Inf`, and degenerate inputs.

use crate::math::Vec3;

/// Engineering length unit used for formatting distances and areas.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DistanceUnit {
    /// Millimeters (`1 m = 1000 mm`).
    Millimeters,
    /// Centimeters (`1 m = 100 cm`).
    Centimeters,
    /// Meters (SI default, `1 m = 1 m`).
    #[default]
    Meters,
    /// Kilometers (`1 m = 0.001 km`).
    Kilometers,
    /// International inches (`1 in = 0.0254 m`).
    Inches,
    /// International feet (`1 ft = 0.3048 m`).
    Feet,
}

impl DistanceUnit {
    /// Scale factor multiplying meters to obtain this unit.
    #[must_use]
    pub const fn per_meter(self) -> f64 {
        match self {
            Self::Millimeters => 1_000.0,
            Self::Centimeters => 100.0,
            Self::Meters => 1.0,
            Self::Kilometers => 0.001,
            Self::Inches => 1.0 / 0.0254,
            Self::Feet => 1.0 / 0.3048,
        }
    }

    /// Converts a length in meters (world units) to this unit.
    #[must_use]
    pub fn from_meters(self, meters: f64) -> f64 {
        if meters.is_finite() {
            meters * self.per_meter()
        } else {
            0.0
        }
    }

    /// Converts an area in square meters (world units²) to this unit².
    #[must_use]
    pub fn area_from_sq_meters(self, sq_meters: f64) -> f64 {
        if sq_meters.is_finite() {
            let s = self.per_meter();
            sq_meters * s * s
        } else {
            0.0
        }
    }

    /// Short engineering suffix for lengths (`"mm"`, `"m"`, `"ft"`, ...).
    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Millimeters => "mm",
            Self::Centimeters => "cm",
            Self::Meters => "m",
            Self::Kilometers => "km",
            Self::Inches => "in",
            Self::Feet => "ft",
        }
    }

    /// Short engineering suffix for areas (`"mm²"`, `"m²"`, `"ft²"`, ...).
    #[must_use]
    pub const fn area_suffix(self) -> &'static str {
        match self {
            Self::Millimeters => "mm²",
            Self::Centimeters => "cm²",
            Self::Meters => "m²",
            Self::Kilometers => "km²",
            Self::Inches => "in²",
            Self::Feet => "ft²",
        }
    }

    /// Formats a length in meters using `decimals` fractional digits (clamped to `0..=6`).
    #[must_use]
    pub fn format_distance(self, meters: f64, decimals: usize) -> String {
        let d = decimals.min(6);
        let v = self.from_meters(meters);
        format!("{v:.d$} {}", self.suffix())
    }

    /// Formats an area in square meters using `decimals` fractional digits (clamped to `0..=6`).
    #[must_use]
    pub fn format_area(self, sq_meters: f64, decimals: usize) -> String {
        let d = decimals.min(6);
        let v = self.area_from_sq_meters(sq_meters);
        format!("{v:.d$} {}", self.area_suffix())
    }
}

/// Formats an angle in degrees with a degree sign (e.g. `"90.0°"`), clamping `decimals` to `0..=4`.
#[must_use]
pub fn format_angle_deg(degrees: f64, decimals: usize) -> String {
    let d = decimals.min(4);
    let v = if degrees.is_finite() { degrees } else { 0.0 };
    format!("{v:.d$}°")
}

/// Exact `f64` point-to-point linear measurement in 3D world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearMeasurement {
    /// Start point in `f64` world space.
    pub a: Vec3,
    /// End point in `f64` world space.
    pub b: Vec3,
    /// Euclidean 3D distance `|b - a|`.
    pub distance: f64,
    /// Signed displacement `b - a`.
    pub delta: Vec3,
    /// Horizontal XY plan distance `hypot(dx, dy)`.
    pub horizontal: f64,
    /// Signed vertical Z rise `b.z - a.z`.
    pub vertical: f64,
    /// Exact midpoint `(a + b) * 0.5`.
    pub midpoint: Vec3,
}

/// Measures the exact `f64` distance and axis deltas between `a` and `b`.
///
/// Returns `None` if either endpoint is non-finite.
#[must_use]
pub fn measure_distance(a: Vec3, b: Vec3) -> Option<LinearMeasurement> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let delta = b - a;
    let distance = delta.length();
    let horizontal = delta.x.hypot(delta.y);
    if !distance.is_finite() || !horizontal.is_finite() {
        return None;
    }
    Some(LinearMeasurement {
        a,
        b,
        distance,
        delta,
        horizontal,
        vertical: delta.z,
        midpoint: a + delta * 0.5,
    })
}

/// Exact `f64` 3-point angular measurement at `vertex` between rays `vertex -> a` and `vertex -> b`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngleMeasurement {
    /// Corner vertex where the two rays meet.
    pub vertex: Vec3,
    /// First ray reference point.
    pub a: Vec3,
    /// Second ray reference point.
    pub b: Vec3,
    /// Interior angle in radians (`0..=π`).
    pub radians: f64,
    /// Interior angle in degrees (`0..=180`).
    pub degrees: f64,
    /// Unit plane normal oriented from ray `a` toward ray `b`.
    pub normal: Vec3,
    /// Unit interior angle bisector lying in the angle plane.
    pub bisector: Vec3,
}

/// Measures the exact `f64` interior angle at `vertex` between `vertex -> a` and `vertex -> b`.
///
/// Returns `None` if any point is non-finite or either leg has zero length.
#[must_use]
pub fn measure_angle(vertex: Vec3, a: Vec3, b: Vec3) -> Option<AngleMeasurement> {
    if !vertex.is_finite() || !a.is_finite() || !b.is_finite() {
        return None;
    }
    let ua = (a - vertex).normalized()?;
    let ub = (b - vertex).normalized()?;
    let cos_theta = ua.dot(ub).clamp(-1.0, 1.0);
    let cross = ua.cross(ub);
    let sin_theta = cross.length();
    let radians = sin_theta.atan2(cos_theta);
    let degrees = radians.to_degrees();

    let normal = cross.normalized().unwrap_or_else(|| {
        let ref_axis = if ua.dot(Vec3::Z).abs() < 0.9 {
            Vec3::Z
        } else {
            Vec3::X
        };
        ua.cross(ref_axis).normalized().unwrap_or(Vec3::Z)
    });
    let bisector = (ua + ub)
        .normalized()
        .unwrap_or_else(|| normal.cross(ua).normalized().unwrap_or(Vec3::Y));

    Some(AngleMeasurement {
        vertex,
        a,
        b,
        radians,
        degrees,
        normal,
        bisector,
    })
}

/// Exact `f64` area and perimeter measurement of a closed 3D polygon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AreaMeasurement {
    /// Average/area-weighted centroid in `f64` world space.
    pub centroid: Vec3,
    /// Unit best-fit polygon normal computed via Newell's method.
    pub normal: Vec3,
    /// Surface area in world units².
    pub area: f64,
    /// Closed perimeter length in world units.
    pub perimeter: f64,
}

/// Computes the exact `f64` area, perimeter, Newell normal, and centroid of a closed 3D polygon.
///
/// Coordinates are shifted relative to `points[0]` before cross-product summation so national-grid
/// / UTM polygons (`10^6..10^7 m`) keep full `f64` precision. Returns `None` if fewer than 3
/// finite vertices are supplied or the polygon has zero area.
#[must_use]
pub fn measure_polygon(points: &[Vec3]) -> Option<AreaMeasurement> {
    if points.len() < 3 || points.iter().any(|p| !p.is_finite()) {
        return None;
    }
    let origin = *points.first()?;
    let mut normal_sum = Vec3::ZERO;
    let mut perimeter = 0.0_f64;
    let mut sum_rel = Vec3::ZERO;

    let n = points.len();
    for i in 0..n {
        let p0 = *points.get(i)? - origin;
        let p1 = *points.get((i + 1) % n)? - origin;
        sum_rel += p0;
        perimeter += (p1 - p0).length();
        normal_sum += p0.cross(p1);
    }

    let area = 0.5 * normal_sum.length();
    if !area.is_finite() || area <= 1e-18 {
        return None;
    }
    let normal = normal_sum.normalized()?;

    // Compute exact planar area-weighted centroid when projected onto the Newell plane.
    let ref_axis = if normal.dot(Vec3::Z).abs() < 0.9 {
        Vec3::Z
    } else {
        Vec3::X
    };
    let u = normal.cross(ref_axis).normalized()?;
    let v = normal.cross(u);
    let mut signed_2a = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    for i in 0..n {
        let p0 = *points.get(i)? - origin;
        let p1 = *points.get((i + 1) % n)? - origin;
        let x0 = p0.dot(u);
        let y0 = p0.dot(v);
        let x1 = p1.dot(u);
        let y1 = p1.dot(v);
        let w = x0 * y1 - x1 * y0;
        signed_2a += w;
        cx += (x0 + x1) * w;
        cy += (y0 + y1) * w;
        cz += p0.dot(normal);
    }
    let centroid = if signed_2a.abs() > 1e-15 {
        let cu = cx / (3.0 * signed_2a);
        let cv = cy / (3.0 * signed_2a);
        let cn = cz / (n as f64);
        origin + u * cu + v * cv + normal * cn
    } else {
        origin + sum_rel / (n as f64)
    };

    Some(AreaMeasurement {
        centroid,
        normal,
        area,
        perimeter,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_angle_and_polygon_preserve_utm_f64_precision() {
        let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
        let m = measure_distance(utm, utm + Vec3::new(3.0, 4.0, 12.0)).unwrap();
        assert!((m.distance - 13.0).abs() < 1e-12);
        assert!((m.horizontal - 5.0).abs() < 1e-12);
        assert!((m.vertical - 12.0).abs() < 1e-12);
        assert!(m.midpoint.approx_eq(utm + Vec3::new(1.5, 2.0, 6.0), 1e-12));

        assert_eq!(
            DistanceUnit::Meters.format_distance(m.distance, 2),
            "13.00 m"
        );
        assert_eq!(
            DistanceUnit::Millimeters.format_distance(1.25, 0),
            "1250 mm"
        );
        assert_eq!(DistanceUnit::Feet.format_distance(0.3048, 2), "1.00 ft");

        let ang = measure_angle(utm, utm + Vec3::X * 2.0, utm + Vec3::Y * 5.0).unwrap();
        assert!((ang.degrees - 90.0).abs() < 1e-11);
        assert_eq!(format_angle_deg(ang.degrees, 1), "90.0°");
        assert!(ang.normal.approx_eq(Vec3::Z, 1e-12));

        let poly = [
            utm,
            utm + Vec3::new(4.0, 0.0, 0.0),
            utm + Vec3::new(4.0, 3.0, 0.0),
            utm + Vec3::new(0.0, 3.0, 0.0),
        ];
        let area = measure_polygon(&poly).unwrap();
        assert!((area.area - 12.0).abs() < 1e-11);
        assert!((area.perimeter - 14.0).abs() < 1e-11);
        assert!(
            area.centroid
                .approx_eq(utm + Vec3::new(2.0, 1.5, 0.0), 1e-11)
        );
        assert_eq!(DistanceUnit::Meters.format_area(area.area, 2), "12.00 m²");
    }

    #[test]
    fn hostile_and_degenerate_inputs_return_none() {
        assert!(measure_distance(Vec3::new(f64::NAN, 0.0, 0.0), Vec3::ZERO).is_none());
        assert!(measure_angle(Vec3::ZERO, Vec3::ZERO, Vec3::X).is_none());
        assert!(measure_polygon(&[Vec3::ZERO, Vec3::X]).is_none());
        assert!(measure_polygon(&[Vec3::ZERO, Vec3::X, Vec3::X * 2.0]).is_none());
    }
}
