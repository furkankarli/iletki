//! Opt-in `f64` CPU-BVH builders and [`crate::Scene3DLayer`] query result types.
//!
//! Converts chunk-local [`Mesh3D`] geometry into zero-dependency [`TriangleBvh`] BLAS instances
//! suitable for sub-10-microsecond analytical `f64` raycasting, CAD snapping, and hierarchical
//! topological selection.

use std::collections::HashMap;

use iletki_core::{
    BvhEdge, BvhTriangle, PickId, RayHit, SelectionCandidate, SnapResult, TriangleBvh, Vec3,
};

use crate::scene::Chunk3DId;
use crate::vertex::Mesh3D;

/// Maximum triangle count per single chunk for automatic feature-edge derivation when a mesh has
/// no explicit CAD wireframe edges (`mesh.edges.is_empty()`). Larger edge-less meshes still snap
/// cleanly via cone-filtered triangle edges inside `iletki_core::snap_scene`.
const MAX_AUTO_EDGE_TRIS: usize = 200_000;

/// Dihedral cosine threshold (`cos(~31.8°)`) below which an edge shared by two triangles is
/// classified as a sharp CAD crease edge during automatic feature-edge derivation.
const CREASE_COS_THRESHOLD: f64 = 0.85;

/// Result of an analytical `f64` raycast against [`crate::Scene3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneRayHit {
    /// Owning chunk handle inside the [`crate::Scene3DLayer`].
    pub chunk_id: Chunk3DId,
    /// Exact `f64` world-space ray-triangle intersection details.
    pub hit: RayHit,
}

/// Result of a precision `f64` CAD snap query against [`crate::Scene3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneSnapResult {
    /// Owning chunk handle when snapped to scene geometry, or `None` for construction-grid snaps.
    pub chunk_id: Option<Chunk3DId>,
    /// Exact `f64` CAD snap result.
    pub snap: SnapResult,
}

/// Result of a hierarchical topological selection query against [`crate::Scene3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneSelectionHit {
    /// Owning chunk handle when resolved against an indexed scene chunk, or `None` for GPU
    /// fallback hits originating from another layer (e.g. gizmos or instanced clouds).
    pub chunk_id: Option<Chunk3DId>,
    /// Resolved CAD selection candidate (`Vertex > Edge > Face > Part > Assembly`).
    pub candidate: SelectionCandidate,
}

#[derive(Clone, Copy)]
struct DerivedEdgeAccum {
    a: Vec3,
    b: Vec3,
    normal: Vec3,
    pick_id: PickId,
    count: u32,
    sharp: bool,
}

#[inline]
fn quantize_pos(p: Vec3, inv_eps: f64) -> Option<[i64; 3]> {
    let qx = (p.x * inv_eps).round();
    let qy = (p.y * inv_eps).round();
    let qz = (p.z * inv_eps).round();
    if !qx.is_finite() || !qy.is_finite() || !qz.is_finite() {
        return None;
    }
    let limit = (i64::MAX / 4) as f64;
    if qx.abs() > limit || qy.abs() > limit || qz.abs() > limit {
        return None;
    }
    Some([qx as i64, qy as i64, qz as i64])
}

#[inline]
fn canonical_edge_key(k0: [i64; 3], k1: [i64; 3]) -> ([i64; 3], [i64; 3]) {
    if k0 <= k1 { (k0, k1) } else { (k1, k0) }
}

/// Derives a representative [`PickId`] for authored `mesh.edges`, which do not store per-edge
/// pick IDs separately from triangle vertices.
fn representative_edge_pick_id(mesh: &Mesh3D) -> PickId {
    let mut first: Option<PickId> = None;
    let mut uniform_sub = true;
    for &packed in &mesh.pick_ids {
        let pid = PickId::from_rg32u(packed);
        if pid.is_none() {
            continue;
        }
        match first {
            None => first = Some(pid),
            Some(prev) => {
                if prev.layer != pid.layer || prev.object != pid.object {
                    return PickId::new(prev.layer, prev.object, 0);
                }
                if prev.sub != pid.sub {
                    uniform_sub = false;
                }
            }
        }
    }
    match first {
        Some(pid) if uniform_sub => pid,
        Some(pid) => PickId::new(pid.layer, pid.object, 0),
        None => PickId::NONE,
    }
}

/// Builds a chunk-local `f64` [`TriangleBvh`] from a CPU [`Mesh3D`].
///
/// - Triangle geometry is extracted in chunk-local space together with per-triangle 64-bit
///   [`PickId`]s.
/// - When `mesh.edges` is populated, authored CAD wireframe/feature edges are indexed directly
///   into the edge BVH for crisp `Endpoint`/`Midpoint`/`Intersection`/`Perpendicular`/`Center`
///   snapping and `Vertex`/`Edge` selection.
/// - When `mesh.edges` is empty (typical of IFC/BIM/STL meshes), open boundary edges, sharp
///   dihedral crease edges (`> ~32°`), and pick-ID seam edges are automatically derived so CAD
///   snaps land on true geometric features rather than interior coplanar triangulation diagonals.
#[must_use]
pub fn triangle_bvh_from_mesh3d(mesh: &Mesh3D) -> TriangleBvh {
    let tri_count = mesh.vertices.len() / 3;
    let mut triangles = Vec::with_capacity(tri_count);

    for (tri_idx, [v0, v1, v2]) in mesh.vertices.as_chunks::<3>().0.iter().enumerate() {
        let a = Vec3::new(
            f64::from(v0.position[0]),
            f64::from(v0.position[1]),
            f64::from(v0.position[2]),
        );
        let b = Vec3::new(
            f64::from(v1.position[0]),
            f64::from(v1.position[1]),
            f64::from(v1.position[2]),
        );
        let c = Vec3::new(
            f64::from(v2.position[0]),
            f64::from(v2.position[1]),
            f64::from(v2.position[2]),
        );
        let pick_id = mesh
            .pick_ids
            .get(tri_idx.saturating_mul(3))
            .copied()
            .map_or(PickId::NONE, PickId::from_rg32u);
        if let Some(tri) = BvhTriangle::new(a, b, c, pick_id, tri_idx as u32) {
            triangles.push(tri);
        }
    }

    let edges = if !mesh.edges.is_empty() {
        let edge_pick = representative_edge_pick_id(mesh);
        let mut out = Vec::with_capacity(mesh.edges.len() / 2);
        for (edge_idx, [e0, e1]) in mesh.edges.as_chunks::<2>().0.iter().enumerate() {
            let a = Vec3::new(
                f64::from(e0.position[0]),
                f64::from(e0.position[1]),
                f64::from(e0.position[2]),
            );
            let b = Vec3::new(
                f64::from(e1.position[0]),
                f64::from(e1.position[1]),
                f64::from(e1.position[2]),
            );
            if let Some(edge) = BvhEdge::new(a, b, edge_pick, edge_idx as u32) {
                out.push(edge);
            }
        }
        out
    } else if !triangles.is_empty() && triangles.len() <= MAX_AUTO_EDGE_TRIS {
        derive_feature_edges(&triangles, mesh.local_bounds.size().length())
    } else {
        Vec::new()
    };

    TriangleBvh::build(triangles, edges)
}

/// Extracts open boundary edges, sharp dihedral creases, and pick-ID boundary seams from a
/// triangle list without emitting coplanar interior triangulation diagonals.
fn derive_feature_edges(triangles: &[BvhTriangle], extent: f64) -> Vec<BvhEdge> {
    let eps = if extent.is_finite() && extent > 0.0 {
        (extent * 1e-4).clamp(1e-5, 1e-2)
    } else {
        1e-4
    };
    let inv_eps = 1.0 / eps;

    let mut edge_map: HashMap<([i64; 3], [i64; 3]), DerivedEdgeAccum> =
        HashMap::with_capacity(triangles.len().saturating_mul(2));

    for tri in triangles {
        let Some(normal) = tri.normal() else {
            continue;
        };
        let (Some(ka), Some(kb), Some(kc)) = (
            quantize_pos(tri.a, inv_eps),
            quantize_pos(tri.b, inv_eps),
            quantize_pos(tri.c, inv_eps),
        ) else {
            continue;
        };
        for ((p0, k0), (p1, k1)) in [
            ((tri.a, ka), (tri.b, kb)),
            ((tri.b, kb), (tri.c, kc)),
            ((tri.c, kc), (tri.a, ka)),
        ] {
            if k0 == k1 {
                continue;
            }
            let key = canonical_edge_key(k0, k1);
            edge_map
                .entry(key)
                .and_modify(|acc| {
                    acc.count = acc.count.saturating_add(1);
                    if acc.count > 2
                        || acc.normal.dot(normal) < CREASE_COS_THRESHOLD
                        || acc.pick_id != tri.pick_id
                    {
                        acc.sharp = true;
                    }
                })
                .or_insert(DerivedEdgeAccum {
                    a: p0,
                    b: p1,
                    normal,
                    pick_id: tri.pick_id,
                    count: 1,
                    sharp: false,
                });
        }
    }

    let mut out = Vec::new();
    let mut edge_index = 0u32;
    for acc in edge_map.values() {
        if (acc.count == 1 || acc.sharp)
            && let Some(edge) = BvhEdge::new(acc.a, acc.b, acc.pick_id, edge_index)
        {
            out.push(edge);
            edge_index = edge_index.saturating_add(1);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edgeless_box_derives_exact_12_cube_edges_without_face_diagonals() {
        let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
        mesh.push_box(
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 2.0),
            [200, 200, 200, 255],
            PickId::new(1, 5, 0),
            true,
        );
        assert!(mesh.edges.is_empty());
        let bvh = triangle_bvh_from_mesh3d(&mesh);
        assert_eq!(bvh.triangle_count(), 12);
        assert_eq!(
            bvh.edge_count(),
            12,
            "a triangulated cube without authored edges must derive exactly its 12 sharp edges"
        );
    }

    #[test]
    fn authored_edges_take_precedence_over_auto_derivation() {
        let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
        mesh.push_box(
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 2.0),
            [200, 200, 200, 255],
            PickId::new(1, 5, 0),
            true,
        );
        mesh.push_edge_line(
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            [0, 0, 0, 255],
        );
        let bvh = triangle_bvh_from_mesh3d(&mesh);
        assert_eq!(bvh.triangle_count(), 12);
        assert_eq!(bvh.edge_count(), 1);
    }
}
