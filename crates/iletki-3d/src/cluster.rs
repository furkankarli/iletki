//! Spatial 128-triangle meshlet clustering and conservative normal cones for `iletki-3d`.
//!
//! Large opaque triangle lists are reordered along a 30-bit 3D Morton (Z-order) space-filling
//! curve before vertex deduplication so every contiguous 128-triangle cluster has a tight spatial
//! AABB (maximizing Hi-Z and frustum culling) and coherent face normals (maximizing opt-in
//! normal-cone backface culling on watertight solids).

use crate::Vertex3D;
use iletki_core::Bounds3;

pub(crate) use iletki_wgpu::cull::{CONE_DISABLED_CUTOFF, ClusterInfo, MIN_CLUSTER_TRIS};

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
