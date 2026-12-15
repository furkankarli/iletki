//! Pure-Rust zero-dependency `f64` 2D polygon triangulation with arbitrary holes.
//!
//! Uses local-anchor `f64` translation (preserving full 53-bit precision at UTM coordinates up to
//! `10^9`), Eberly's rightmost-vertex hole bridging, and robust ear clipping with degenerate
//! fallbacks. Never panics on hostile or self-touching polygons.

use iletki_core::Vec2;

const EPS: f64 = 1e-11;

/// Computes the signed area of a closed 2D ring in `f64` relative to its first vertex (`> 0` for
/// CCW winding, `< 0` for CW winding).
#[must_use]
pub fn polygon_signed_area(ring: &[Vec2]) -> f64 {
    let Some(&origin) = ring.first() else {
        return 0.0;
    };
    if ring.len() < 3 || !origin.is_finite() {
        return 0.0;
    }
    let mut twice_area = 0.0_f64;
    let n = ring.len();
    for i in 0..n {
        let (Some(&a), Some(&b)) = (ring.get(i), ring.get((i + 1) % n)) else {
            continue;
        };
        if !a.is_finite() || !b.is_finite() {
            return 0.0;
        }
        let ra = a - origin;
        let rb = b - origin;
        twice_area += ra.x * rb.y - rb.x * ra.y;
    }
    0.5 * twice_area
}

/// Triangulates a simple 2D polygon defined by `outer` and zero or more `holes` into world-space
/// `f64` triangles (`[a, b, c]` in CCW order).
///
/// Automatically normalizes winding (`outer` CCW, `holes` CW), strips consecutive duplicate
/// vertices, anchors math at `outer[0]` for UTM precision, and handles degenerate inputs safely.
#[must_use]
pub fn triangulate_polygon(outer: &[Vec2], holes: &[&[Vec2]]) -> Vec<[Vec2; 3]> {
    let mut clean_outer = sanitize_ring(outer);
    if clean_outer.len() < 3 {
        return Vec::new();
    }
    let Some(&anchor) = clean_outer.first() else {
        return Vec::new();
    };
    let mut poly: Vec<Vec2> = clean_outer.drain(..).map(|p| p - anchor).collect();
    if signed_area_local(&poly) < 0.0 {
        poly.reverse();
    }
    if signed_area_local(&poly).abs() <= EPS {
        return Vec::new();
    }

    // Sanitize and orient holes CW, then sort by descending rightmost X so inner bridges never
    // cross unbridged holes (Eberly's theorem).
    let mut clean_holes: Vec<(f64, usize, Vec<Vec2>)> = Vec::with_capacity(holes.len());
    for hole in holes {
        let mut pts: Vec<Vec2> = sanitize_ring(hole)
            .into_iter()
            .map(|p| p - anchor)
            .collect();
        if pts.len() < 3 {
            continue;
        }
        let area = signed_area_local(&pts);
        if area.abs() <= EPS {
            continue;
        }
        if area > 0.0 {
            pts.reverse();
        }
        let Some((rm_idx, rm_x)) = rightmost_vertex(&pts) else {
            continue;
        };
        clean_holes.push((rm_x, rm_idx, pts));
    }
    clean_holes.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (_rm_x, rm_idx, hole) in clean_holes {
        if let Some(bridge_idx) = find_bridge_vertex(&poly, &hole, rm_idx) {
            poly = splice_hole(poly, bridge_idx, &hole, rm_idx);
        }
    }

    let local_tris = ear_clip(poly);
    local_tris
        .into_iter()
        .map(|[a, b, c]| [anchor + a, anchor + b, anchor + c])
        .collect()
}

fn sanitize_ring(ring: &[Vec2]) -> Vec<Vec2> {
    let mut out = Vec::with_capacity(ring.len());
    for &p in ring {
        if !p.is_finite() {
            continue;
        }
        if out
            .last()
            .is_some_and(|prev: &Vec2| (*prev - p).length_squared() <= EPS * EPS)
        {
            continue;
        }
        out.push(p);
    }
    while out.len() >= 2 {
        let (Some(&first), Some(&last)) = (out.first(), out.last()) else {
            break;
        };
        if (first - last).length_squared() <= EPS * EPS {
            out.pop();
        } else {
            break;
        }
    }
    out
}

fn signed_area_local(ring: &[Vec2]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let (Some(&a), Some(&b)) = (ring.get(i), ring.get((i + 1) % n)) else {
            continue;
        };
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum
}

fn rightmost_vertex(ring: &[Vec2]) -> Option<(usize, f64)> {
    let mut best_idx = 0usize;
    let mut best_x = f64::NEG_INFINITY;
    let mut best_y = f64::NEG_INFINITY;
    for (i, &p) in ring.iter().enumerate() {
        if p.x > best_x + EPS || ((p.x - best_x).abs() <= EPS && p.y > best_y) {
            best_x = p.x;
            best_y = p.y;
            best_idx = i;
        }
    }
    best_x.is_finite().then_some((best_idx, best_x))
}

#[inline]
fn cross2(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

#[inline]
fn point_in_tri(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let c0 = cross2(a, b, p);
    let c1 = cross2(b, c, p);
    let c2 = cross2(c, a, p);
    c0 >= -EPS && c1 >= -EPS && c2 >= -EPS
}

/// Eberly's mutually-visible outer vertex search for bridging a hole from its rightmost vertex `m`.
fn find_bridge_vertex(outer: &[Vec2], hole: &[Vec2], hole_rm_idx: usize) -> Option<usize> {
    let m = *hole.get(hole_rm_idx)?;
    let n = outer.len();
    if n < 3 {
        return None;
    }

    // 1. Cast horizontal ray +X from `m` to find the nearest outer boundary intersection `I`.
    let mut best_ix = f64::INFINITY;
    let mut best_edge_start = None;
    for i in 0..n {
        let (Some(&a), Some(&b)) = (outer.get(i), outer.get((i + 1) % n)) else {
            continue;
        };
        // Only consider edges where the polygon interior lies to the left (downward/upward crossing
        // on the right side of `m` — for CCW outer ring, right boundary edges go upward `a.y <= m.y <= b.y`).
        let crosses = (a.y <= m.y && b.y > m.y) || (b.y <= m.y && a.y > m.y);
        if !crosses {
            continue;
        }
        let dy = b.y - a.y;
        if dy.abs() <= EPS {
            continue;
        }
        let t = (m.y - a.y) / dy;
        let ix = a.x + t * (b.x - a.x);
        if ix >= m.x - EPS && ix < best_ix {
            best_ix = ix;
            best_edge_start = Some(i);
        }
    }

    // If an outer vertex lies directly on the horizontal ray at `best_ix`, pick it; otherwise pick
    // the endpoint of the hit edge with larger X (p_cand).
    let edge_i = best_edge_start?;
    let a = *outer.get(edge_i)?;
    let b = *outer.get((edge_i + 1) % n)?;
    let intersect = Vec2::new(best_ix, m.y);

    if (a - intersect).length_squared() <= EPS * EPS {
        return Some(edge_i);
    }
    if (b - intersect).length_squared() <= EPS * EPS {
        return Some((edge_i + 1) % n);
    }

    let mut p_idx = if a.x >= b.x { edge_i } else { (edge_i + 1) % n };
    let p_cand = *outer.get(p_idx)?;

    // 2. Check whether any reflex outer vertex lies strictly inside triangle (m, intersect, p_cand).
    //    If so, choose the one minimizing angle with +X (breaking ties by closest distance to m).
    let (ta, tb, tc) = if cross2(m, intersect, p_cand) >= 0.0 {
        (m, intersect, p_cand)
    } else {
        (m, p_cand, intersect)
    };
    let mut best_tan = f64::INFINITY;
    let mut best_dist_sq = f64::INFINITY;
    for i in 0..n {
        if i == p_idx {
            continue;
        }
        let (Some(&prev), Some(&curr), Some(&next)) = (
            outer.get((i + n - 1) % n),
            outer.get(i),
            outer.get((i + 1) % n),
        ) else {
            continue;
        };
        // Only reflex vertices (cross < 0 for CCW outer) can obstruct segment (m -> p_cand).
        if cross2(prev, curr, next) > EPS {
            continue;
        }
        if point_in_tri(curr, ta, tb, tc) {
            let d = curr - m;
            let dist_sq = d.length_squared();
            if dist_sq <= EPS * EPS {
                continue;
            }
            let tan_abs = d.y.abs() / d.x.max(EPS);
            if tan_abs < best_tan - EPS
                || ((tan_abs - best_tan).abs() <= EPS && dist_sq < best_dist_sq)
            {
                best_tan = tan_abs;
                best_dist_sq = dist_sq;
                p_idx = i;
            }
        }
    }
    Some(p_idx)
}

fn splice_hole(outer: Vec<Vec2>, outer_idx: usize, hole: &[Vec2], hole_rm_idx: usize) -> Vec<Vec2> {
    let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
    if let Some(prefix) = outer.get(..=outer_idx) {
        merged.extend_from_slice(prefix);
    }
    let hn = hole.len();
    for step in 0..=hn {
        if let Some(&hp) = hole.get((hole_rm_idx + step) % hn) {
            merged.push(hp);
        }
    }
    if let Some(&bridge_pt) = outer.get(outer_idx) {
        merged.push(bridge_pt);
    }
    if let Some(suffix) = outer.get(outer_idx + 1..) {
        merged.extend_from_slice(suffix);
    }
    merged
}

fn ear_clip(mut poly: Vec<Vec2>) -> Vec<[Vec2; 3]> {
    let mut tris = Vec::with_capacity(poly.len().saturating_sub(2));
    let mut guard = poly.len().saturating_mul(poly.len()).saturating_add(16);

    while poly.len() > 3 && guard > 0 {
        guard -= 1;
        let n = poly.len();
        let mut clipped = false;

        for i in 0..n {
            let prev_i = (i + n - 1) % n;
            let next_i = (i + 1) % n;
            let (Some(&a), Some(&b), Some(&c)) = (poly.get(prev_i), poly.get(i), poly.get(next_i))
            else {
                continue;
            };
            let area2 = cross2(a, b, c);
            if area2 <= EPS {
                continue;
            }
            // Verify no other vertex falls inside triangle (a, b, c).
            let mut has_inside = false;
            for (j, &p) in poly.iter().enumerate() {
                if j == prev_i || j == i || j == next_i {
                    continue;
                }
                // Bridge vertices share coordinates with endpoints; skip coincident endpoints.
                if (p - a).length_squared() <= EPS * EPS
                    || (p - b).length_squared() <= EPS * EPS
                    || (p - c).length_squared() <= EPS * EPS
                {
                    continue;
                }
                if point_in_tri(p, a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                tris.push([a, b, c]);
                poly.remove(i);
                clipped = true;
                break;
            }
        }

        if !clipped {
            // Strip collinear/zero-area spikes so degenerate CAD geometry still completes cleanly.
            let mut removed_deg = false;
            for i in 0..n {
                let prev_i = (i + n - 1) % n;
                let next_i = (i + 1) % n;
                let (Some(&a), Some(&b), Some(&c)) =
                    (poly.get(prev_i), poly.get(i), poly.get(next_i))
                else {
                    continue;
                };
                if cross2(a, b, c).abs() <= EPS {
                    poly.remove(i);
                    removed_deg = true;
                    break;
                }
            }
            if !removed_deg {
                // Fallback: clip the smallest-area positive ear if precision jitter blocked strict test.
                let mut best_i = None;
                let mut best_area = f64::INFINITY;
                for i in 0..n {
                    let prev_i = (i + n - 1) % n;
                    let next_i = (i + 1) % n;
                    let (Some(&a), Some(&b), Some(&c)) =
                        (poly.get(prev_i), poly.get(i), poly.get(next_i))
                    else {
                        continue;
                    };
                    let area2 = cross2(a, b, c);
                    if area2 > 0.0 && area2 < best_area {
                        best_area = area2;
                        best_i = Some(i);
                    }
                }
                if let Some(i) = best_i {
                    let prev_i = (i + n - 1) % n;
                    let next_i = (i + 1) % n;
                    if let (Some(&a), Some(&b), Some(&c)) =
                        (poly.get(prev_i), poly.get(i), poly.get(next_i))
                    {
                        tris.push([a, b, c]);
                    }
                    poly.remove(i);
                } else {
                    break;
                }
            }
        }
    }

    if poly.len() == 3
        && let (Some(&a), Some(&b), Some(&c)) = (poly.first(), poly.get(1), poly.get(2))
        && cross2(a, b, c) > EPS
    {
        tris.push([a, b, c]);
    }
    tris
}

#[cfg(test)]
mod tests {
    use super::*;

    fn total_tri_area(tris: &[[Vec2; 3]]) -> f64 {
        tris.iter()
            .map(|&[a, b, c]| 0.5 * cross2(a, b, c).abs())
            .sum()
    }

    #[test]
    fn concave_polygon_with_two_holes_triangulates_to_exact_area_at_utm() {
        let utm = Vec2::new(661_858.0, 4_491_159.0);
        // 10 x 10 outer square with a 2 x 2 notch (concave, area = 96)
        let outer = vec![
            utm + Vec2::new(0.0, 0.0),
            utm + Vec2::new(10.0, 0.0),
            utm + Vec2::new(10.0, 10.0),
            utm + Vec2::new(6.0, 10.0),
            utm + Vec2::new(6.0, 8.0),
            utm + Vec2::new(4.0, 8.0),
            utm + Vec2::new(4.0, 10.0),
            utm + Vec2::new(0.0, 10.0),
        ];
        // Two 2 x 2 holes (total hole area = 8 -> net area = 88)
        let hole1 = vec![
            utm + Vec2::new(1.0, 1.0),
            utm + Vec2::new(3.0, 1.0),
            utm + Vec2::new(3.0, 3.0),
            utm + Vec2::new(1.0, 3.0),
        ];
        let hole2 = vec![
            utm + Vec2::new(6.0, 2.0),
            utm + Vec2::new(8.0, 2.0),
            utm + Vec2::new(8.0, 4.0),
            utm + Vec2::new(6.0, 4.0),
        ];
        let tris = triangulate_polygon(&outer, &[&hole1, &hole2]);
        assert!(!tris.is_empty());
        let area = total_tri_area(&tris);
        assert!(
            (area - 88.0).abs() < 1e-6,
            "expected exact net area 88.0 at UTM, got {area}"
        );
    }

    #[test]
    fn hostile_and_degenerate_polygons_never_panic() {
        assert!(triangulate_polygon(&[], &[]).is_empty());
        assert!(triangulate_polygon(&[Vec2::ZERO, Vec2::X], &[]).is_empty());
        assert!(triangulate_polygon(&[Vec2::ZERO, Vec2::X, Vec2::new(2.0, 0.0)], &[]).is_empty());
        assert!(
            triangulate_polygon(
                &[Vec2::new(f64::NAN, 0.0), Vec2::X, Vec2::Y],
                &[&[Vec2::ZERO; 3]]
            )
            .is_empty()
        );
    }
}
