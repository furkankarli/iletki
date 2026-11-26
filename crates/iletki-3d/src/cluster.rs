//! Spatial 128-triangle meshlet clustering and conservative normal cones for `iletki-3d`.
//!
//! Large opaque triangle lists are reordered along a 30-bit 3D Morton (Z-order) space-filling
//! curve before vertex deduplication so every contiguous 128-triangle cluster has a tight spatial
//! AABB (maximizing Hi-Z and frustum culling) and coherent face normals (maximizing opt-in
//! normal-cone backface culling on watertight solids).

use crate::Vertex3D;
use iletki_core::{Bounds3, Vec3};
use std::ops::Range;

/// Target triangles per spatial meshlet cluster (standard hardware meshlet granularity).
pub(crate) const CLUSTER_TRIS: usize = 128;
/// Target vertices/indices per spatial meshlet cluster (`3 * CLUSTER_TRIS`).
pub(crate) const CLUSTER_VERTICES: usize = CLUSTER_TRIS * 3;
/// Minimum triangle count to spatially reorder and cluster an opaque mesh.
pub(crate) const MIN_CLUSTER_TRIS: usize = 256;
/// Sentinel cutoff disabling normal-cone backface culling for a cluster (`dot <= 1.0 < 2.0`).
pub(crate) const CONE_DISABLED_CUTOFF: f32 = 2.0;

// Minimum `cos(half_angle)` for a cluster normal cone to be worth culling (~84.3 degrees).
const MIN_CONE_COS: f64 = 0.1;
// Conservative angular & spatial margins absorbing f32 rounding in GPU shaders.
const CONE_CUTOFF_EPS: f64 = 1e-3;
const CONE_RADIUS_EPS: f64 = 1e-4;

/// Tight spatial and directional bounds for a contiguous triangle cluster inside a chunk.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClusterInfo {
    /// Start element offset within the chunk's vertex/index stream.
    pub(crate) start: u32,
    /// Number of elements (`3 * tri_count`) in this cluster.
    pub(crate) count: u32,
    /// Tight chunk-local AABB (`Bounds3::EMPTY` if any vertex is non-finite / untrusted).
    pub(crate) bounds: Bounds3,
    /// Unit average outward geometric normal axis (valid only when `cone_cutoff < 1.0`).
    pub(crate) cone_axis: [f32; 3],
    /// Conservative `sin(half_angle) + eps`, or [`CONE_DISABLED_CUTOFF`] when non-cullable.
    pub(crate) cone_cutoff: f32,
    /// Conservative `bounding_radius * cos(half_angle) + eps` in chunk-local units.
    pub(crate) cone_radius_cos: f32,
}

impl ClusterInfo {
    /// Returns the element range `start..start + count`.
    #[inline]
    pub(crate) const fn range(&self) -> Range<u32> {
        self.start..self.start.saturating_add(self.count)
    }

    /// Conservative CPU normal-cone backface test matching the GPU compute shader.
    ///
    /// Returns `true` ONLY when every triangle in the cluster is provably strictly backfacing.
    /// Caller must ensure `backface_culling && closed_solid && clip_planes.is_empty()`.
    #[inline]
    pub(crate) fn is_backfacing(
        &self,
        offset_rel: [f32; 3],
        cam_forward: [f32; 3],
        is_perspective: bool,
    ) -> bool {
        if self.cone_cutoff >= 1.0 || self.bounds.is_empty() {
            return false;
        }
        let ax = self.cone_axis[0];
        let ay = self.cone_axis[1];
        let az = self.cone_axis[2];
        if is_perspective {
            let cx = ((self.bounds.min.x + self.bounds.max.x) * 0.5) as f32 + offset_rel[0];
            let cy = ((self.bounds.min.y + self.bounds.max.y) * 0.5) as f32 + offset_rel[1];
            let cz = ((self.bounds.min.z + self.bounds.max.z) * 0.5) as f32 + offset_rel[2];
            let dist = (cx * cx + cy * cy + cz * cz).sqrt();
            let dot = cx * ax + cy * ay + cz * az;
            dot > dist * self.cone_cutoff + self.cone_radius_cos
        } else {
            let dot = cam_forward[0] * ax + cam_forward[1] * ay + cam_forward[2] * az;
            dot > self.cone_cutoff
        }
    }
}

/// Expands a 10-bit integer `[0, 1023]` by inserting two zero bits between each input bit.
#[inline]
const fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x0000_03ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// Computes the 30-bit 3D Morton Z-order code for 10-bit quantized coordinates `(x, y, z)`.
#[inline]
const fn morton30(x: u32, y: u32, z: u32) -> u32 {
    expand_bits_10(x) | (expand_bits_10(y) << 1) | (expand_bits_10(z) << 2)
}

#[inline]
fn quantize_10(val: f64, min: f64, inv_span: f64) -> u32 {
    if inv_span <= 0.0 || !val.is_finite() {
        return 0;
    }
    let u = ((val - min) * inv_span).clamp(0.0, 1.0);
    ((u * 1023.0 + 0.5) as u32).min(1023)
}

/// Computes tight bounds and a mathematically conservative outward normal cone for a slice of
/// triangle vertices (`3 * k` vertices).
pub(crate) fn compute_cluster_info(start: u32, vertices: &[Vertex3D]) -> ClusterInfo {
    let count = u32::try_from(vertices.len()).unwrap_or(0);
    let mut bounds = Bounds3::EMPTY;
    let mut sum_n = Vec3::ZERO;
    let mut non_degenerate = 0usize;

    let (tris, _) = vertices.as_chunks::<3>();
    for [v0, v1, v2] in tris {
        let p0 = Vec3::new(
            f64::from(v0.position[0]),
            f64::from(v0.position[1]),
            f64::from(v0.position[2]),
        );
        let p1 = Vec3::new(
            f64::from(v1.position[0]),
            f64::from(v1.position[1]),
            f64::from(v1.position[2]),
        );
        let p2 = Vec3::new(
            f64::from(v2.position[0]),
            f64::from(v2.position[1]),
            f64::from(v2.position[2]),
        );
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            return ClusterInfo {
                start,
                count,
                bounds: Bounds3::EMPTY,
                cone_axis: [0.0, 0.0, 0.0],
                cone_cutoff: CONE_DISABLED_CUTOFF,
                cone_radius_cos: 0.0,
            };
        }
        bounds.include(p0);
        bounds.include(p1);
        bounds.include(p2);

        let g = (p1 - p0).cross(p2 - p0);
        let len_sq = g.length_squared();
        if len_sq > 1e-24 && len_sq.is_finite() {
            let n = g / len_sq.sqrt();
            sum_n += n;
            non_degenerate += 1;
        }
    }

    if non_degenerate == 0 || bounds.is_empty() {
        return ClusterInfo {
            start,
            count,
            bounds,
            cone_axis: [0.0, 0.0, 0.0],
            cone_cutoff: CONE_DISABLED_CUTOFF,
            cone_radius_cos: 0.0,
        };
    }

    let Some(axis) = sum_n.normalized() else {
        return ClusterInfo {
            start,
            count,
            bounds,
            cone_axis: [0.0, 0.0, 0.0],
            cone_cutoff: CONE_DISABLED_CUTOFF,
            cone_radius_cos: 0.0,
        };
    };

    let mut min_dot = 1.0_f64;
    let (tris, _) = vertices.as_chunks::<3>();
    for [v0, v1, v2] in tris {
        let p0 = Vec3::new(
            f64::from(v0.position[0]),
            f64::from(v0.position[1]),
            f64::from(v0.position[2]),
        );
        let p1 = Vec3::new(
            f64::from(v1.position[0]),
            f64::from(v1.position[1]),
            f64::from(v1.position[2]),
        );
        let p2 = Vec3::new(
            f64::from(v2.position[0]),
            f64::from(v2.position[1]),
            f64::from(v2.position[2]),
        );
        let g = (p1 - p0).cross(p2 - p0);
        let len_sq = g.length_squared();
        if len_sq > 1e-24 && len_sq.is_finite() {
            let n = g / len_sq.sqrt();
            min_dot = min_dot.min(n.dot(axis));
        }
    }

    if !min_dot.is_finite() || min_dot <= MIN_CONE_COS {
        return ClusterInfo {
            start,
            count,
            bounds,
            cone_axis: [0.0, 0.0, 0.0],
            cone_cutoff: CONE_DISABLED_CUTOFF,
            cone_radius_cos: 0.0,
        };
    }

    let cos_alpha = min_dot.clamp(MIN_CONE_COS, 1.0);
    let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();
    let cutoff = sin_alpha + CONE_CUTOFF_EPS;
    if !cutoff.is_finite() || cutoff >= 1.0 {
        return ClusterInfo {
            start,
            count,
            bounds,
            cone_axis: [0.0, 0.0, 0.0],
            cone_cutoff: CONE_DISABLED_CUTOFF,
            cone_radius_cos: 0.0,
        };
    }

    // Tight bounding-sphere radius around the AABB center (every triangle point lies within it by
    // convexity) plus a small f32 safety margin.
    let center = (bounds.min + bounds.max) * 0.5;
    let mut max_r2 = 0.0_f64;
    for v in vertices {
        let p = Vec3::new(
            f64::from(v.position[0]),
            f64::from(v.position[1]),
            f64::from(v.position[2]),
        );
        max_r2 = max_r2.max((p - center).length_squared());
    }
    let radius = max_r2.sqrt();
    let radius_cos = radius * cos_alpha + CONE_RADIUS_EPS;
    let ax = axis.to_f32();
    let cutoff_f32 = cutoff as f32;
    let radius_cos_f32 = radius_cos as f32;

    if !ax[0].is_finite()
        || !ax[1].is_finite()
        || !ax[2].is_finite()
        || !cutoff_f32.is_finite()
        || !radius_cos_f32.is_finite()
    {
        return ClusterInfo {
            start,
            count,
            bounds,
            cone_axis: [0.0, 0.0, 0.0],
            cone_cutoff: CONE_DISABLED_CUTOFF,
            cone_radius_cos: 0.0,
        };
    }

    ClusterInfo {
        start,
        count,
        bounds,
        cone_axis: ax,
        cone_cutoff: cutoff_f32,
        cone_radius_cos: radius_cos_f32,
    }
}

/// Spatially reorders an opaque triangle list (and optional parallel pick IDs) along a 30-bit 3D
/// Morton Z-order curve and partitions it into 128-triangle spatial clusters with tight AABBs and
/// conservative normal cones.
///
/// Returns `None` if the mesh is smaller than [`MIN_CLUSTER_TRIS`], is not a triangle list, or
/// contains non-finite coordinates (leaving `vertices` and `pick_ids` untouched).
pub(crate) fn cluster_mesh_triangles(
    vertices: &mut [Vertex3D],
    pick_ids: &mut [[u32; 2]],
    hint_bounds: Bounds3,
) -> Option<Box<[ClusterInfo]>> {
    if !vertices.len().is_multiple_of(3) {
        return None;
    }
    let tri_count = vertices.len() / 3;
    if tri_count < MIN_CLUSTER_TRIS || u32::try_from(vertices.len()).is_err() {
        return None;
    }

    // Compute exact finite vertex bounds so quantization always spans the real triangles.
    let mut bounds = Bounds3::EMPTY;
    for v in vertices.iter() {
        let p = Vec3::new(
            f64::from(v.position[0]),
            f64::from(v.position[1]),
            f64::from(v.position[2]),
        );
        if !p.is_finite() {
            return None;
        }
        bounds.include(p);
    }
    if bounds.is_empty() {
        bounds = hint_bounds;
    }
    if bounds.is_empty() {
        return None;
    }

    let extent = bounds.max - bounds.min;
    let inv_x = if extent.x > 1e-12 {
        1.0 / extent.x
    } else {
        0.0
    };
    let inv_y = if extent.y > 1e-12 {
        1.0 / extent.y
    } else {
        0.0
    };
    let inv_z = if extent.z > 1e-12 {
        1.0 / extent.z
    } else {
        0.0
    };

    let mut order: Vec<(u32, u32)> = Vec::with_capacity(tri_count);
    let (tris, _) = vertices.as_chunks::<3>();
    for (tri_idx, [v0, v1, v2]) in tris.iter().enumerate() {
        let cx =
            (f64::from(v0.position[0]) + f64::from(v1.position[0]) + f64::from(v2.position[0]))
                * (1.0 / 3.0);
        let cy =
            (f64::from(v0.position[1]) + f64::from(v1.position[1]) + f64::from(v2.position[1]))
                * (1.0 / 3.0);
        let cz =
            (f64::from(v0.position[2]) + f64::from(v1.position[2]) + f64::from(v2.position[2]))
                * (1.0 / 3.0);
        let qx = quantize_10(cx, bounds.min.x, inv_x);
        let qy = quantize_10(cy, bounds.min.y, inv_y);
        let qz = quantize_10(cz, bounds.min.z, inv_z);
        order.push((morton30(qx, qy, qz), tri_idx as u32));
    }

    // Deterministic tie-breaking on original triangle index preserves repeatable layouts.
    order.sort_unstable_by_key(|&(code, idx)| (code, idx));

    let mut sorted_verts: Vec<Vertex3D> = Vec::with_capacity(vertices.len());
    let has_picks = pick_ids.len() == vertices.len();
    let mut sorted_picks: Vec<[u32; 2]> = if has_picks {
        Vec::with_capacity(pick_ids.len())
    } else {
        Vec::new()
    };

    for &(_, tri_idx) in &order {
        let base = (tri_idx as usize).saturating_mul(3);
        if let Some(tri) = vertices.get(base..base.saturating_add(3)) {
            sorted_verts.extend_from_slice(tri);
        }
        if has_picks && let Some(pids) = pick_ids.get(base..base.saturating_add(3)) {
            sorted_picks.extend_from_slice(pids);
        }
    }

    if sorted_verts.len() != vertices.len() {
        return None;
    }
    vertices.copy_from_slice(&sorted_verts);
    if has_picks && sorted_picks.len() == pick_ids.len() {
        pick_ids.copy_from_slice(&sorted_picks);
    }

    let cluster_count = vertices.len().div_ceil(CLUSTER_VERTICES);
    let mut clusters = Vec::with_capacity(cluster_count);
    for (idx, chunk) in vertices.chunks(CLUSTER_VERTICES).enumerate() {
        let start = (idx.saturating_mul(CLUSTER_VERTICES)) as u32;
        clusters.push(compute_cluster_info(start, chunk));
    }
    Some(clusters.into_boxed_slice())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mesh3D;
    use iletki_core::PickId;

    fn make_uv_sphere(lat_steps: usize, lon_steps: usize, radius: f64) -> Mesh3D {
        let mut mesh = Mesh3D::at_origin(Vec3::ZERO).with_closed_solid(true);
        let pt = |i: usize, j: usize| -> Vec3 {
            let phi = std::f64::consts::PI * (i as f64) / (lat_steps as f64);
            let theta = 2.0 * std::f64::consts::PI * (j as f64) / (lon_steps as f64);
            Vec3::new(
                radius * phi.sin() * theta.cos(),
                radius * phi.sin() * theta.sin(),
                radius * phi.cos(),
            )
        };
        let mut tri_id = 1u32;
        for i in 0..lat_steps {
            for j in 0..lon_steps {
                let p00 = pt(i, j);
                let p10 = pt(i + 1, j);
                let p11 = pt(i + 1, (j + 1) % lon_steps);
                let p01 = pt(i, (j + 1) % lon_steps);
                if i + 1 < lat_steps {
                    mesh.push_triangle(
                        p00,
                        p10,
                        p11,
                        [180, 190, 200, 255],
                        PickId::new(1, tri_id, 0),
                    );
                    tri_id += 1;
                }
                if i > 0 {
                    mesh.push_triangle(
                        p00,
                        p11,
                        p01,
                        [180, 190, 200, 255],
                        PickId::new(1, tri_id, 0),
                    );
                    tri_id += 1;
                }
            }
        }
        mesh
    }

    #[test]
    fn morton_clustering_tightens_bounds_and_preserves_picks() {
        // Build a 32x32 grid of 2048 small quads (4096 tris) shuffled pseudo-randomly.
        let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
        let grid = 32usize;
        let mut cells: Vec<(usize, usize)> = Vec::with_capacity(grid * grid);
        for x in 0..grid {
            for y in 0..grid {
                cells.push((x, y));
            }
        }
        // Deterministic LCG permutation so submission order has terrible spatial locality.
        let mut rng = 0x1234_5678_u64;
        for i in (1..cells.len()).rev() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = (rng as usize) % (i + 1);
            cells.swap(i, j);
        }
        for (idx, &(gx, gy)) in cells.iter().enumerate() {
            let x0 = gx as f64;
            let y0 = gy as f64;
            let z0 = ((gx ^ gy) % 4) as f64;
            mesh.push_quad(
                Vec3::new(x0, y0, z0),
                Vec3::new(x0 + 0.8, y0, z0),
                Vec3::new(x0 + 0.8, y0 + 0.8, z0),
                Vec3::new(x0, y0 + 0.8, z0),
                [120, 150, 200, 255],
                PickId::new(2, (idx + 1) as u32, 0),
            );
        }

        // Measure average cluster AABB volume BEFORE Morton clustering.
        let raw_avg_vol: f64 = mesh
            .vertices
            .chunks(CLUSTER_VERTICES)
            .map(|c| {
                let info = compute_cluster_info(0, c);
                let s = info.bounds.max - info.bounds.min;
                s.x * s.y * s.z
            })
            .sum::<f64>()
            / (mesh.vertices.len().div_ceil(CLUSTER_VERTICES) as f64);

        // Save original triangle-to-pick mapping.
        let orig_count = mesh.vertices.len();
        let mut orig_sigs: Vec<([u32; 3], [u32; 2])> = mesh
            .vertices
            .as_chunks::<3>()
            .0
            .iter()
            .zip(mesh.pick_ids.as_chunks::<3>().0)
            .map(|(v, p)| {
                let pos_bits = [
                    v[0].position[0].to_bits(),
                    v[0].position[1].to_bits(),
                    v[0].position[2].to_bits(),
                ];
                (pos_bits, p[0])
            })
            .collect();
        orig_sigs.sort_unstable();

        let clusters =
            cluster_mesh_triangles(&mut mesh.vertices, &mut mesh.pick_ids, mesh.local_bounds)
                .expect("clustering must run on 2048-tri mesh");

        assert_eq!(mesh.vertices.len(), orig_count);
        assert_eq!(mesh.pick_ids.len(), orig_count);

        let mut new_sigs: Vec<([u32; 3], [u32; 2])> = mesh
            .vertices
            .as_chunks::<3>()
            .0
            .iter()
            .zip(mesh.pick_ids.as_chunks::<3>().0)
            .map(|(v, p)| {
                let pos_bits = [
                    v[0].position[0].to_bits(),
                    v[0].position[1].to_bits(),
                    v[0].position[2].to_bits(),
                ];
                (pos_bits, p[0])
            })
            .collect();
        new_sigs.sort_unstable();
        assert_eq!(
            orig_sigs, new_sigs,
            "clustering must preserve exact triangles and picks"
        );

        let clustered_avg_vol: f64 = clusters
            .iter()
            .map(|c| {
                let s = c.bounds.max - c.bounds.min;
                s.x * s.y * s.z
            })
            .sum::<f64>()
            / (clusters.len() as f64);

        assert!(
            clustered_avg_vol * 5.0 < raw_avg_vol,
            "expected >5x tighter cluster AABB volume, got raw={raw_avg_vol:.1}, clustered={clustered_avg_vol:.1}"
        );
    }

    #[test]
    fn normal_cone_culls_backside_of_sphere_with_zero_false_culls() {
        let mut sphere = make_uv_sphere(48, 64, 5.0);
        let clusters = cluster_mesh_triangles(
            &mut sphere.vertices,
            &mut sphere.pick_ids,
            sphere.local_bounds,
        )
        .expect("sphere must cluster");

        // Camera at (0, 0, 20) looking toward origin along (0, 0, -1).
        let cam_pos = Vec3::new(0.0, 0.0, 20.0);
        let offset_rel = (Vec3::ZERO - cam_pos).to_f32();
        let cam_fwd = [0.0_f32, 0.0, -1.0];

        let mut culled_persp = 0usize;
        let mut culled_ortho = 0usize;
        for c in clusters.iter() {
            let slice = &sphere.vertices[c.start as usize..(c.start + c.count) as usize];
            let has_front_persp = slice.as_chunks::<3>().0.iter().any(|tri| {
                let p0 = Vec3::new(
                    f64::from(tri[0].position[0]),
                    f64::from(tri[0].position[1]),
                    f64::from(tri[0].position[2]),
                );
                let p1 = Vec3::new(
                    f64::from(tri[1].position[0]),
                    f64::from(tri[1].position[1]),
                    f64::from(tri[1].position[2]),
                );
                let p2 = Vec3::new(
                    f64::from(tri[2].position[0]),
                    f64::from(tri[2].position[1]),
                    f64::from(tri[2].position[2]),
                );
                let n = (p1 - p0).cross(p2 - p0);
                // Any corner with dot(p - cam_pos, n) <= 0 could be front-facing.
                (p0 - cam_pos).dot(n) <= 0.0
                    || (p1 - cam_pos).dot(n) <= 0.0
                    || (p2 - cam_pos).dot(n) <= 0.0
            });
            let is_culled_p = c.is_backfacing(offset_rel, cam_fwd, true);
            if is_culled_p {
                assert!(
                    !has_front_persp,
                    "FALSE CULL in perspective on cluster with front-facing triangle!"
                );
                culled_persp += 1;
            }

            let has_front_ortho = slice.as_chunks::<3>().0.iter().any(|tri| {
                let p0 = Vec3::new(
                    f64::from(tri[0].position[0]),
                    f64::from(tri[0].position[1]),
                    f64::from(tri[0].position[2]),
                );
                let p1 = Vec3::new(
                    f64::from(tri[1].position[0]),
                    f64::from(tri[1].position[1]),
                    f64::from(tri[1].position[2]),
                );
                let p2 = Vec3::new(
                    f64::from(tri[2].position[0]),
                    f64::from(tri[2].position[1]),
                    f64::from(tri[2].position[2]),
                );
                let n = (p1 - p0).cross(p2 - p0);
                Vec3::new(0.0, 0.0, -1.0).dot(n) <= 0.0
            });
            let is_culled_o = c.is_backfacing(offset_rel, cam_fwd, false);
            if is_culled_o {
                assert!(
                    !has_front_ortho,
                    "FALSE CULL in orthographic on cluster with front-facing triangle!"
                );
                culled_ortho += 1;
            }
        }

        // On a fine UV sphere, roughly 30-45% of clusters lie strictly on the far hemisphere.
        assert!(
            culled_persp * 4 >= clusters.len(),
            "expected >=25% perspective normal-cone culling on sphere, got {culled_persp}/{}",
            clusters.len()
        );
        assert!(
            culled_ortho * 4 >= clusters.len(),
            "expected >=25% ortho normal-cone culling on sphere, got {culled_ortho}/{}",
            clusters.len()
        );

        // Camera INSIDE the sphere must NEVER cull a cluster whose sphere encloses it.
        let inside_offset = [0.0_f32, 0.0, 0.0];
        for c in clusters.iter() {
            // Every triangle on the sphere faces AWAY from origin (0,0,0)! So from inside the
            // sphere, every triangle IS strictly backfacing with outward CCW normals; verify
            // instead a camera right ON a cluster center is NEVER culled.
            let center = c.bounds.center().unwrap_or(Vec3::ZERO);
            let on_center = (Vec3::ZERO - center).to_f32();
            assert!(
                !c.is_backfacing(on_center, cam_fwd, true),
                "camera inside cluster bounding sphere must never cull that cluster"
            );
            let _ = inside_offset;
        }
    }

    #[test]
    fn hostile_nan_and_small_meshes_never_panic() {
        let mut small = Mesh3D::at_origin(Vec3::ZERO);
        small.push_box(
            Vec3::ZERO,
            Vec3::new(1.0, 1.0, 1.0),
            [255; 4],
            PickId::NONE,
            false,
        );
        assert!(
            cluster_mesh_triangles(&mut small.vertices, &mut small.pick_ids, small.local_bounds)
                .is_none()
        );

        let mut bad = make_uv_sphere(16, 24, 1.0);
        bad.vertices[10].position[0] = f32::NAN;
        assert!(
            cluster_mesh_triangles(&mut bad.vertices, &mut bad.pick_ids, bad.local_bounds)
                .is_none()
        );
    }
}
