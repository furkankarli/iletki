//! Spatial 128-triangle meshlet clustering and conservative normal cones for `iletki-3d`.
//!
//! Large opaque triangle lists are reordered along a 30-bit 3D Morton (Z-order) space-filling
//! curve before vertex deduplication so every contiguous 128-triangle cluster has a tight spatial
//! AABB (maximizing Hi-Z and frustum culling) and coherent face normals (maximizing opt-in
//! normal-cone backface culling on watertight solids).

use crate::Vertex3D;
use iletki_core::Bounds3;

pub(crate) use iletki_wgpu::cull::{CONE_DISABLED_CUTOFF, ClusterInfo, MIN_CLUSTER_TRIS};

/// Spatial triangle ordering strategy evaluated for large paged meshes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClusterOrdering {
    InputOrder,
    Morton30,
    Hilbert30,
    NormalMorton,
}

/// Active cluster triangle count (`64`, `128`, `256`, or `512`).
/// Reads `ILETKI_SWEEP_CLUSTER_TRIS` once on native targets for controlled experiments.
pub(crate) fn active_cluster_tris() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *VAL.get_or_init(
            || match std::env::var("ILETKI_SWEEP_CLUSTER_TRIS").as_deref() {
                Ok("64") => 64,
                Ok("128") => 128,
                Ok("256") => 256,
                Ok("512") => 512,
                _ => iletki_wgpu::cull::CLUSTER_TRIS,
            },
        )
    }
    #[cfg(target_arch = "wasm32")]
    {
        iletki_wgpu::cull::CLUSTER_TRIS
    }
}

/// Active triangle ordering strategy for paged clustering.
///
/// Input order is the default: the depth test keeps the last of several fragments at equal depth,
/// so reordering triangles changes which face shows where surfaces meet.
/// Reads `ILETKI_SWEEP_CLUSTER_ORDER` once on native targets for controlled experiments.
pub(crate) fn active_cluster_ordering() -> ClusterOrdering {
    #[cfg(not(target_arch = "wasm32"))]
    {
        static VAL: std::sync::OnceLock<ClusterOrdering> = std::sync::OnceLock::new();
        *VAL.get_or_init(
            || match std::env::var("ILETKI_SWEEP_CLUSTER_ORDER").as_deref() {
                Ok("morton") => ClusterOrdering::Morton30,
                Ok("hilbert") => ClusterOrdering::Hilbert30,
                Ok("normal_morton") => ClusterOrdering::NormalMorton,
                _ => ClusterOrdering::InputOrder,
            },
        )
    }
    #[cfg(target_arch = "wasm32")]
    {
        ClusterOrdering::InputOrder
    }
}

#[inline]
fn quantize_bits(val: f64, min: f64, inv_span: f64, max_q: u32) -> u32 {
    if inv_span <= 0.0 || !val.is_finite() {
        return 0;
    }
    let u = ((val - min) * inv_span).clamp(0.0, 1.0);
    ((u * f64::from(max_q) + 0.5) as u32).min(max_q)
}

/// Converts 10-bit `(x, y, z)` coordinates into a 30-bit 3D Hilbert curve index (Skilling transpose).
#[inline]
pub(crate) fn hilbert30(x: u32, y: u32, z: u32) -> u32 {
    const BITS: u32 = 10;
    let mut c = [x & 0x3ff, y & 0x3ff, z & 0x3ff];
    let m = 1u32 << (BITS - 1);

    // Inverse undo
    let mut q = m;
    while q > 1 {
        let p = q - 1;
        for i in 0..3 {
            if let Some(ci) = c.get_mut(i)
                && (*ci & q) != 0
            {
                if let Some(c0) = c.get_mut(0) {
                    *c0 ^= p;
                }
            } else if let Some(&ci) = c.get(i)
                && let Some(&c0) = c.first()
            {
                let t = (c0 ^ ci) & p;
                if let Some(c0_m) = c.get_mut(0) {
                    *c0_m ^= t;
                }
                if let Some(ci_m) = c.get_mut(i) {
                    *ci_m ^= t;
                }
            }
        }
        q >>= 1;
    }
    // Gray encode
    for i in 1..3 {
        let prev = c.get(i - 1).copied().unwrap_or(0);
        if let Some(ci) = c.get_mut(i) {
            *ci ^= prev;
        }
    }
    let mut t = 0u32;
    q = m;
    let c2 = c.get(2).copied().unwrap_or(0);
    while q > 1 {
        if (c2 & q) != 0 {
            t ^= q - 1;
        }
        q >>= 1;
    }
    for ci in &mut c {
        *ci ^= t;
    }
    // Interleave transposed bits (c[0], c[1], c[2]) into 30-bit index.
    let mut idx = 0u32;
    for b in (0..BITS).rev() {
        let bit0 = (c.first().copied().unwrap_or(0) >> b) & 1;
        let bit1 = (c.get(1).copied().unwrap_or(0) >> b) & 1;
        let bit2 = (c.get(2).copied().unwrap_or(0) >> b) & 1;
        idx = (idx << 3) | (bit0 << 2) | (bit1 << 1) | bit2;
    }
    idx
}

#[inline]
fn normal_morton27(qx8: u32, qy8: u32, qz8: u32, normal: [f32; 3]) -> u32 {
    let octant = (u32::from(normal[0] < 0.0))
        | (u32::from(normal[1] < 0.0) << 1)
        | (u32::from(normal[2] < 0.0) << 2);
    let m24 = iletki_wgpu::cull::morton30(qx8 & 0xff, qy8 & 0xff, qz8 & 0xff) & 0x00ff_ffff;
    (octant << 24) | m24
}

/// Computes a deterministic triangle permutation `order: Vec<u32>` without copying the vertex soup.
///
/// Within each `cluster_tris`-triangle cluster, original triangle indices are sorted ascending so
/// draw submission order inside every cluster stays deterministic. Returns `None` if `vertices`
/// is not a triangle list or contains non-finite positions.
pub(crate) fn compute_triangle_order(
    vertices: &[Vertex3D],
    hint_bounds: Bounds3,
    ordering: ClusterOrdering,
    cluster_tris: usize,
) -> Option<Vec<u32>> {
    if !vertices.len().is_multiple_of(3) {
        return None;
    }
    let tri_count = vertices.len() / 3;
    if tri_count == 0 || u32::try_from(tri_count).is_err() {
        return None;
    }
    if ordering == ClusterOrdering::InputOrder {
        return Some((0..tri_count as u32).collect());
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for v in vertices {
        let a = v.position;
        if !a[0].is_finite() || !a[1].is_finite() || !a[2].is_finite() {
            return None;
        }
        min_x = min_x.min(a[0]);
        min_y = min_y.min(a[1]);
        min_z = min_z.min(a[2]);
        max_x = max_x.max(a[0]);
        max_y = max_y.max(a[1]);
        max_z = max_z.max(a[2]);
    }
    let mut bounds = if min_x <= max_x {
        Bounds3::from_corners(
            iletki_core::Vec3::new(f64::from(min_x), f64::from(min_y), f64::from(min_z)),
            iletki_core::Vec3::new(f64::from(max_x), f64::from(max_y), f64::from(max_z)),
        )
    } else {
        Bounds3::EMPTY
    };
    if bounds.is_empty() {
        bounds = hint_bounds;
    }
    if bounds.is_empty() {
        return Some((0..tri_count as u32).collect());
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

    let (tris, _) = vertices.as_chunks::<3>();
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(tri_count);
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
        let key = match ordering {
            ClusterOrdering::InputOrder => tri_idx as u32,
            ClusterOrdering::Morton30 => {
                let qx = quantize_bits(cx, bounds.min.x, inv_x, 1023);
                let qy = quantize_bits(cy, bounds.min.y, inv_y, 1023);
                let qz = quantize_bits(cz, bounds.min.z, inv_z, 1023);
                iletki_wgpu::cull::morton30(qx, qy, qz)
            }
            ClusterOrdering::Hilbert30 => {
                let qx = quantize_bits(cx, bounds.min.x, inv_x, 1023);
                let qy = quantize_bits(cy, bounds.min.y, inv_y, 1023);
                let qz = quantize_bits(cz, bounds.min.z, inv_z, 1023);
                hilbert30(qx, qy, qz)
            }
            ClusterOrdering::NormalMorton => {
                let qx = quantize_bits(cx, bounds.min.x, inv_x, 255);
                let qy = quantize_bits(cy, bounds.min.y, inv_y, 255);
                let qz = quantize_bits(cz, bounds.min.z, inv_z, 255);
                normal_morton27(qx, qy, qz, v0.normal)
            }
        };
        pairs.push((key, tri_idx as u32));
    }
    iletki_wgpu::cull::sort_morton30_stable(&mut pairs);
    let mut order: Vec<u32> = pairs.into_iter().map(|(_, idx)| idx).collect();
    if cluster_tris > 1 {
        for chunk in order.chunks_mut(cluster_tris) {
            chunk.sort_unstable();
        }
    }
    Some(order)
}

/// Computes tight bounds and a mathematically conservative outward normal cone for a slice of
/// triangle vertices (`3 * k` vertices).
pub(crate) fn compute_cluster_info(start: u32, vertices: &[Vertex3D]) -> ClusterInfo {
    iletki_wgpu::cull::compute_cluster_info_by(start, vertices, |v| v.position)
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
    iletki_wgpu::cull::cluster_triangles_by(vertices, pick_ids, hint_bounds, |v| v.position)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mesh3D;
    use iletki_core::{PickId, Vec3};
    use iletki_wgpu::cull::CLUSTER_VERTICES;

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

        // Check every discarded triangle directly, independently of the cone math.
        for eye in [
            Vec3::new(0.0, 0.0, 20.0),
            Vec3::new(0.0, 0.0, -20.0),
            Vec3::new(20.0, 0.0, 0.0),
            Vec3::new(-11.0, 15.0, -8.0),
            Vec3::new(8.0, -12.0, 14.0),
        ] {
            let offset = Vec3::ZERO - eye;
            let forward = offset.normalized().expect("nonzero direction");
            for perspective in [true, false] {
                let mut culled = 0;
                for (idx, cluster) in clusters.iter().enumerate() {
                    if !cluster.is_backfacing(offset.to_f32(), forward.to_f32(), perspective) {
                        continue;
                    }
                    culled += 1;
                    let start = cluster.start as usize;
                    let vertices = &sphere.vertices[start..start + cluster.count as usize];
                    let (triangles, tail) = vertices.as_chunks::<3>();
                    assert!(tail.is_empty() && !triangles.is_empty());
                    for (tri, vertices) in triangles.iter().enumerate() {
                        let [a, b, c] = vertices.map(|v| {
                            let [x, y, z] = v.position.map(f64::from);
                            Vec3::new(x, y, z)
                        });
                        let normal = (b - a).cross(c - a);
                        for corner in [a, b, c] {
                            let ray = if perspective { corner - eye } else { forward };
                            assert!(
                                ray.dot(normal) > 0.0,
                                "false cull at {eye:?}, perspective={perspective}, cluster={idx}, triangle={tri}"
                            );
                        }
                    }
                }
                assert!(culled > 0, "no culls at {eye:?}, perspective={perspective}");
                if eye == Vec3::new(0.0, 0.0, 20.0) {
                    assert!(
                        culled * 4 >= clusters.len(),
                        "expected >=25% rejection at {eye:?}, perspective={perspective}, got {culled}/{}",
                        clusters.len()
                    );
                }
            }
        }

        for cluster in clusters.iter() {
            let center = cluster.bounds.center().expect("finite cluster");
            let on_center = (Vec3::ZERO - center).to_f32();
            assert!(
                !cluster.is_backfacing(on_center, [0.0, 0.0, -1.0], true),
                "camera inside cluster bounding sphere must never cull that cluster"
            );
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
