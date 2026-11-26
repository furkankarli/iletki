//! Parametric 2D CAD hatch patterns (`ANSI31`, `ANSI37`, `Brick`, `Dots`, `Grid`, `Custom`)
//! analytically clipped in `f64` to arbitrary polygons with holes.
//!
//! Operates relative to the polygon anchor for exact UTM (`10^6..10^9`) precision and guards
//! against hostile spacings or non-finite inputs cleanly.

use iletki_core::Vec2;

const MAX_HATCH_SCANLINES: usize = 4096;
const MAX_HATCH_SEGMENTS: usize = 65_536;
const EPS: f64 = 1e-11;

/// Single parallel line family inside a CAD hatch pattern (DXF `HATCH` family model).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HatchLineDef {
    /// Line direction angle in radians (counter-clockwise from `+X`).
    pub angle_rad: f64,
    /// Pattern family origin offset in pattern units.
    pub origin: Vec2,
    /// Shift along the line direction applied on each consecutive parallel line (`u` stagger, e.g.
    /// running-bond brick joints or staggered dots).
    pub delta_u: f64,
    /// Perpendicular spacing between consecutive parallel lines (`> 0`).
    pub spacing: f64,
    /// Visible dash length along the line (`0.0` for continuous lines).
    pub dash_len: f64,
    /// Gap length along the line (`0.0` for continuous lines).
    pub gap_len: f64,
}

/// Built-in engineering/architectural CAD hatch patterns and custom DXF-style definitions.
#[derive(Debug, Clone, PartialEq)]
pub enum HatchPattern {
    /// Classic ANSI31 45° parallel diagonal hatch (steel / general section).
    Ansi31,
    /// Classic ANSI37 45° + 135° orthogonal cross-hatch (insulation / lead / bronze).
    Ansi37,
    /// Horizontal parallel lines.
    Horizontal,
    /// Vertical parallel lines.
    Vertical,
    /// Orthogonal horizontal + vertical square grid.
    Grid,
    /// Staggered running-bond masonry courses.
    Brick,
    /// Staggered engineering stipple / concrete dot array.
    Dots,
    /// Caller-supplied multi-family hatch definition.
    Custom(Vec<HatchLineDef>),
}

/// Complete parametric CAD hatch configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct HatchStyle {
    /// Hatch pattern family preset or custom definition.
    pub pattern: HatchPattern,
    /// Uniform world-unit scale factor multiplying pattern spacing and dashes (default `1.0`).
    pub scale: f64,
    /// Additional pattern rotation in radians applied on top of [`Self::pattern`].
    pub rotation_rad: f64,
    /// World-space pattern anchor origin (keeps adjacent polygons' hatch lines aligned!).
    pub origin: Vec2,
    /// Optional wide line width in logical screen points (`None` emits ultra-fast 1 px lines).
    pub line_width_pt: Option<f32>,
    /// Optional solid background fill RGBA color drawn underneath the hatch lines.
    pub background_fill: Option<[u8; 4]>,
}

impl Default for HatchStyle {
    fn default() -> Self {
        Self {
            pattern: HatchPattern::Ansi31,
            scale: 1.0,
            rotation_rad: 0.0,
            origin: Vec2::ZERO,
            line_width_pt: None,
            background_fill: None,
        }
    }
}

impl HatchStyle {
    /// Creates a hatch style for `pattern` with uniform world `scale`.
    #[must_use]
    pub fn new(pattern: HatchPattern, scale: f64) -> Self {
        Self {
            pattern,
            scale,
            ..Self::default()
        }
    }

    /// Builder helper setting world-space pattern anchor `origin`.
    #[must_use]
    pub const fn with_origin(mut self, origin: Vec2) -> Self {
        self.origin = origin;
        self
    }

    /// Builder helper setting extra `rotation_rad`.
    #[must_use]
    pub const fn with_rotation(mut self, rotation_rad: f64) -> Self {
        self.rotation_rad = rotation_rad;
        self
    }

    /// Builder helper rendering hatch strokes as analytic-AA wide lines of `width_pt` points.
    #[must_use]
    pub const fn with_line_width(mut self, width_pt: f32) -> Self {
        self.line_width_pt = Some(width_pt);
        self
    }

    /// Builder helper enabling a solid polygon background fill color under the hatch strokes.
    #[must_use]
    pub const fn with_background_fill(mut self, color: [u8; 4]) -> Self {
        self.background_fill = Some(color);
        self
    }
}

fn resolve_families(pattern: &HatchPattern) -> Vec<HatchLineDef> {
    let d45 = std::f64::consts::FRAC_PI_4;
    let d90 = std::f64::consts::FRAC_PI_2;
    let d135 = 3.0 * std::f64::consts::FRAC_PI_4;
    match pattern {
        HatchPattern::Ansi31 => vec![HatchLineDef {
            angle_rad: d45,
            origin: Vec2::ZERO,
            delta_u: 0.0,
            spacing: 1.0,
            dash_len: 0.0,
            gap_len: 0.0,
        }],
        HatchPattern::Ansi37 => vec![
            HatchLineDef {
                angle_rad: d45,
                origin: Vec2::ZERO,
                delta_u: 0.0,
                spacing: 1.0,
                dash_len: 0.0,
                gap_len: 0.0,
            },
            HatchLineDef {
                angle_rad: d135,
                origin: Vec2::ZERO,
                delta_u: 0.0,
                spacing: 1.0,
                dash_len: 0.0,
                gap_len: 0.0,
            },
        ],
        HatchPattern::Horizontal => vec![HatchLineDef {
            angle_rad: 0.0,
            origin: Vec2::ZERO,
            delta_u: 0.0,
            spacing: 1.0,
            dash_len: 0.0,
            gap_len: 0.0,
        }],
        HatchPattern::Vertical => vec![HatchLineDef {
            angle_rad: d90,
            origin: Vec2::ZERO,
            delta_u: 0.0,
            spacing: 1.0,
            dash_len: 0.0,
            gap_len: 0.0,
        }],
        HatchPattern::Grid => vec![
            HatchLineDef {
                angle_rad: 0.0,
                origin: Vec2::ZERO,
                delta_u: 0.0,
                spacing: 1.0,
                dash_len: 0.0,
                gap_len: 0.0,
            },
            HatchLineDef {
                angle_rad: d90,
                origin: Vec2::ZERO,
                delta_u: 0.0,
                spacing: 1.0,
                dash_len: 0.0,
                gap_len: 0.0,
            },
        ],
        HatchPattern::Brick => vec![
            // Horizontal mortar courses spaced by 0.5 units.
            HatchLineDef {
                angle_rad: 0.0,
                origin: Vec2::ZERO,
                delta_u: 0.0,
                spacing: 0.5,
                dash_len: 0.0,
                gap_len: 0.0,
            },
            // Vertical staggered mortar joints: brick length 1.0, course height 0.5.
            HatchLineDef {
                angle_rad: d90,
                origin: Vec2::ZERO,
                delta_u: 0.5,
                spacing: 0.5,
                dash_len: 0.5,
                gap_len: 0.5,
            },
        ],
        HatchPattern::Dots => vec![HatchLineDef {
            angle_rad: 0.0,
            origin: Vec2::ZERO,
            delta_u: 0.5,
            spacing: 0.5,
            dash_len: 0.10,
            gap_len: 0.90,
        }],
        HatchPattern::Custom(defs) => defs.clone(),
    }
}

/// Analytically clips all hatch line families of `style` to the polygon `(outer, holes)` in `f64`,
/// returning world-space `(start, end)` segments guaranteed to lie strictly inside `outer \ holes`.
#[must_use]
pub fn generate_hatch_segments(
    outer: &[Vec2],
    holes: &[&[Vec2]],
    style: &HatchStyle,
) -> Vec<(Vec2, Vec2)> {
    if outer.len() < 3
        || !style.scale.is_finite()
        || style.scale <= 0.0
        || !style.rotation_rad.is_finite()
        || !style.origin.is_finite()
    {
        return Vec::new();
    }
    let Some(&anchor) = outer.first().filter(|p| p.is_finite()) else {
        return Vec::new();
    };
    let families = resolve_families(&style.pattern);
    if families.is_empty() {
        return Vec::new();
    }

    // Collect all boundary edges translated relative to `anchor` for UTM precision.
    let mut edges: Vec<(Vec2, Vec2)> = Vec::new();
    push_ring_edges(outer, anchor, &mut edges);
    if edges.len() < 3 {
        return Vec::new();
    }
    for hole in holes {
        push_ring_edges(hole, anchor, &mut edges);
    }

    let mut segments = Vec::new();
    let mut u_hits: Vec<f64> = Vec::new();
    let rel_origin = style.origin - anchor;

    for def in families {
        if !def.angle_rad.is_finite()
            || !def.origin.is_finite()
            || !def.delta_u.is_finite()
            || !def.spacing.is_finite()
            || def.spacing <= 0.0
            || !def.dash_len.is_finite()
            || !def.gap_len.is_finite()
        {
            continue;
        }
        let spacing = def.spacing * style.scale;
        if !spacing.is_finite() || spacing <= 1e-9 {
            continue;
        }
        let angle = def.angle_rad + style.rotation_rad;
        let (sin_a, cos_a) = angle.sin_cos();
        let dir = Vec2::new(cos_a, sin_a);
        let perp = Vec2::new(-sin_a, cos_a);

        // Family origin in local (anchor-relative) space.
        let fam_origin = rel_origin + def.origin * style.scale;
        let origin_u = fam_origin.dot(dir);
        let origin_v = fam_origin.dot(perp);

        // Project all boundary edges into family (u, v) space and find [v_min, v_max].
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        let mut uv_edges: Vec<(Vec2, Vec2)> = Vec::with_capacity(edges.len());
        for &(a, b) in &edges {
            let ua = a.dot(dir) - origin_u;
            let va = a.dot(perp) - origin_v;
            let ub = b.dot(dir) - origin_u;
            let vb = b.dot(perp) - origin_v;
            v_min = v_min.min(va).min(vb);
            v_max = v_max.max(va).max(vb);
            uv_edges.push((Vec2::new(ua, va), Vec2::new(ub, vb)));
        }
        if !v_min.is_finite() || !v_max.is_finite() || v_max - v_min <= EPS {
            continue;
        }

        let k_min = (v_min / spacing).floor() as i64;
        let k_max = (v_max / spacing).ceil() as i64;
        let line_count = k_max.saturating_sub(k_min).saturating_add(1);
        if line_count <= 0 || line_count as usize > MAX_HATCH_SCANLINES {
            continue;
        }

        let dash_len = (def.dash_len * style.scale).max(0.0);
        let gap_len = (def.gap_len * style.scale).max(0.0);
        let period = dash_len + gap_len;
        let has_dashes = dash_len > EPS && gap_len > EPS && period.is_finite();
        let delta_u = def.delta_u * style.scale;

        for k in k_min..=k_max {
            if segments.len() >= MAX_HATCH_SEGMENTS {
                return segments;
            }
            let v = (k as f64) * spacing;
            u_hits.clear();

            for &(a, b) in &uv_edges {
                let crosses = (a.y <= v && v < b.y) || (b.y <= v && v < a.y);
                if !crosses {
                    continue;
                }
                let dy = b.y - a.y;
                if dy.abs() <= EPS {
                    continue;
                }
                let t = (v - a.y) / dy;
                let u = a.x + t * (b.x - a.x);
                if u.is_finite() {
                    u_hits.push(u);
                }
            }
            if u_hits.len() < 2 {
                continue;
            }
            u_hits.sort_by(f64::total_cmp);

            let line_u_shift = (k as f64) * delta_u;
            for span in u_hits.as_chunks::<2>().0 {
                let u0 = span[0];
                let u1 = span[1];
                if u1 - u0 <= EPS {
                    continue;
                }
                if !has_dashes {
                    let p0 = anchor + dir * (origin_u + u0) + perp * (origin_v + v);
                    let p1 = anchor + dir * (origin_u + u1) + perp * (origin_v + v);
                    segments.push((p0, p1));
                    if segments.len() >= MAX_HATCH_SEGMENTS {
                        return segments;
                    }
                } else {
                    let s0 = u0 - line_u_shift;
                    let s1 = u1 - line_u_shift;
                    let c_start = (s0 / period).floor() as i64;
                    let c_end = (s1 / period).ceil() as i64;
                    if c_end.saturating_sub(c_start) > MAX_HATCH_SCANLINES as i64 {
                        continue;
                    }
                    for c in c_start..=c_end {
                        let d0 = ((c as f64) * period).max(s0);
                        let d1 = ((c as f64) * period + dash_len).min(s1);
                        if d1 - d0 > EPS {
                            let p0 = anchor
                                + dir * (origin_u + line_u_shift + d0)
                                + perp * (origin_v + v);
                            let p1 = anchor
                                + dir * (origin_u + line_u_shift + d1)
                                + perp * (origin_v + v);
                            segments.push((p0, p1));
                            if segments.len() >= MAX_HATCH_SEGMENTS {
                                return segments;
                            }
                        }
                    }
                }
            }
        }
    }

    segments
}

fn push_ring_edges(ring: &[Vec2], anchor: Vec2, out: &mut Vec<(Vec2, Vec2)>) {
    let n = ring.len();
    if n < 3 {
        return;
    }
    for i in 0..n {
        let (Some(&a), Some(&b)) = (ring.get(i), ring.get((i + 1) % n)) else {
            continue;
        };
        if a.is_finite() && b.is_finite() && (b - a).length_squared() > EPS * EPS {
            out.push((a - anchor, b - anchor));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hatch_clips_strictly_outside_holes_and_preserves_utm_precision() {
        let utm = Vec2::new(661_858.0, 4_491_159.0);
        let outer = vec![
            utm + Vec2::new(0.0, 0.0),
            utm + Vec2::new(10.0, 0.0),
            utm + Vec2::new(10.0, 10.0),
            utm + Vec2::new(0.0, 10.0),
        ];
        let hole = vec![
            utm + Vec2::new(3.0, 3.0),
            utm + Vec2::new(7.0, 3.0),
            utm + Vec2::new(7.0, 7.0),
            utm + Vec2::new(3.0, 7.0),
        ];

        for pattern in [
            HatchPattern::Ansi31,
            HatchPattern::Ansi37,
            HatchPattern::Brick,
            HatchPattern::Dots,
        ] {
            let style = HatchStyle::new(pattern, 1.0).with_origin(utm);
            let segs = generate_hatch_segments(&outer, &[&hole], &style);
            assert!(!segs.is_empty(), "expected non-empty hatch segments");
            for (a, b) in segs {
                let mid = (a + b) * 0.5 - utm;
                assert!(
                    mid.x >= -1e-6
                        && mid.x <= 10.0 + 1e-6
                        && mid.y >= -1e-6
                        && mid.y <= 10.0 + 1e-6,
                    "hatch midpoint {mid:?} escaped outer square"
                );
                let inside_hole = mid.x > 3.0 + 1e-6
                    && mid.x < 7.0 - 1e-6
                    && mid.y > 3.0 + 1e-6
                    && mid.y < 7.0 - 1e-6;
                assert!(
                    !inside_hole,
                    "hatch segment midpoint {mid:?} leaked inside polygon hole"
                );
            }
        }
    }

    #[test]
    fn hostile_hatch_inputs_never_panic() {
        let sq = [
            Vec2::new(0.0, 0.0),
            Vec2::new(5.0, 0.0),
            Vec2::new(5.0, 5.0),
            Vec2::new(0.0, 5.0),
        ];
        assert!(
            generate_hatch_segments(&sq, &[], &HatchStyle::new(HatchPattern::Ansi31, 0.0))
                .is_empty()
        );
        assert!(
            generate_hatch_segments(&sq, &[], &HatchStyle::new(HatchPattern::Ansi31, f64::NAN))
                .is_empty()
        );
        // Hostile tiny spacing exceeding MAX_HATCH_SCANLINES skips cleanly without OOM.
        assert!(
            generate_hatch_segments(&sq, &[], &HatchStyle::new(HatchPattern::Ansi31, 1e-6))
                .is_empty()
        );
    }
}
