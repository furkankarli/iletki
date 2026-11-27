//! Opt-in `f64` CPU-BVH builders and [`crate::Scene3DLayer`] analytical raycast result types.
//!
//! Converts chunk-local [`Mesh3D`] geometry into compact zero-dependency [`TriangleBvh`] BLAS
//! instances suitable for sub-10-microsecond analytical `f64` raycasting and scene-agnostic
//! [`iletki_core::SpatialQuery`] consumers (such as `iletki-kit` CAD snapping and measurement
//! plugins).

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

use iletki_core::{PickId, RayHit, TriangleBvh};

use crate::scene::Chunk3DId;
use crate::vertex::Mesh3D;

/// Maximum triangle count per single chunk for automatic feature-edge derivation when a mesh has
/// no explicit CAD wireframe edges (`mesh.edges.is_empty()`).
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

#[derive(Default, Clone, Copy)]
struct FastBuildHasher;

struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let z = self.0;
        (z ^ (z >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.0 = (self.0.rotate_left(5) ^ i.cast_unsigned()).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0)
    }
}

const SHARP_EDGE_BIT: u32 = 1 << 31;
const EDGE_COUNT_MASK: u32 = !SHARP_EDGE_BIT;

#[derive(Clone, Copy)]
struct DerivedEdgeAccum {
    va: u32,
    vb: u32,
    normal: [f32; 3],
    count_sharp: u32,
    pick_id: PickId,
}

#[inline]
fn f32_canon_bits(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

#[inline]
fn pos_is_finite(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

#[inline]
fn tri_unit_normal_f64_as_f32(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<[f32; 3]> {
    let e1x = f64::from(b[0]) - f64::from(a[0]);
    let e1y = f64::from(b[1]) - f64::from(a[1]);
    let e1z = f64::from(b[2]) - f64::from(a[2]);
    let e2x = f64::from(c[0]) - f64::from(a[0]);
    let e2y = f64::from(c[1]) - f64::from(a[1]);
    let e2z = f64::from(c[2]) - f64::from(a[2]);
    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;
    let len2 = nx * nx + ny * ny + nz * nz;
    if !len2.is_finite() || len2 <= 1e-24 {
        return None;
    }
    let inv = len2.sqrt().recip();
    Some([(nx * inv) as f32, (ny * inv) as f32, (nz * inv) as f32])
}

#[inline]
fn quantize_pos_f32(p: [f32; 3], inv_eps: f64) -> Option<[i64; 3]> {
    let qx = (f64::from(p[0]) * inv_eps).round();
    let qy = (f64::from(p[1]) * inv_eps).round();
    let qz = (f64::from(p[2]) * inv_eps).round();
    if !qx.is_finite() || !qy.is_finite() || !qz.is_finite() {
        return None;
    }
    let limit = (i64::MAX / 4) as f64;
    if qx.abs() > limit || qy.abs() > limit || qz.abs() > limit {
        return None;
    }
    Some([qx as i64, qy as i64, qz as i64])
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

/// Builds a compact indexed chunk-local [`TriangleBvh`] from a CPU [`Mesh3D`].
///
/// - Deduplicates chunk-local `[f32; 3]` vertex positions once via bit-exact hashing so triangles
///   and edges share one compact vertex array (cutting BVH RAM ~4-5x while promoting to exact
///   `f64` at intersection time).
/// - When `mesh.edges` is populated, authored CAD wireframe/feature edges are indexed directly
///   into the edge BVH.
/// - When `mesh.edges` is empty (typical of IFC/BIM/STL meshes), open boundary edges, sharp
///   dihedral crease edges (`> ~32°`), and pick-ID seam edges are automatically derived without
///   emitting coplanar interior triangulation diagonals.
#[must_use]
pub fn triangle_bvh_from_mesh3d(mesh: &Mesh3D) -> TriangleBvh {
    let tri_count = mesh.vertices.len() / 3;
    let mut pos_map: HashMap<[u32; 3], u32, FastBuildHasher> = HashMap::with_capacity_and_hasher(
        tri_count.saturating_add(mesh.edges.len() / 2),
        FastBuildHasher,
    );
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity((tri_count / 2).max(8));

    let mut intern = |p: [f32; 3]| -> u32 {
        let key = [
            f32_canon_bits(p[0]),
            f32_canon_bits(p[1]),
            f32_canon_bits(p[2]),
        ];
        if let Some(&idx) = pos_map.get(&key) {
            idx
        } else {
            let idx = positions.len() as u32;
            positions.push(p);
            pos_map.insert(key, idx);
            idx
        }
    };

    let mut tri_indices: Vec<[u32; 3]> = Vec::with_capacity(tri_count);
    let mut first_pick: Option<PickId> = None;
    let mut uniform_pick = true;
    let mut per_tri_picks: Vec<PickId> = Vec::new();
    let has_pick_slice = !mesh.pick_ids.is_empty();

    for (tri_idx, [v0, v1, v2]) in mesh.vertices.as_chunks::<3>().0.iter().enumerate() {
        if !(pos_is_finite(v0.position) && pos_is_finite(v1.position) && pos_is_finite(v2.position))
        {
            continue;
        }
        let ia = intern(v0.position);
        let ib = intern(v1.position);
        let ic = intern(v2.position);
        let pid = if has_pick_slice {
            mesh.pick_ids
                .get(tri_idx.saturating_mul(3))
                .copied()
                .map_or(PickId::NONE, PickId::from_rg32u)
        } else {
            PickId::NONE
        };
        if uniform_pick {
            match first_pick {
                None => first_pick = Some(pid),
                Some(prev) if prev == pid => {}
                Some(prev) => {
                    uniform_pick = false;
                    per_tri_picks.resize(tri_indices.len(), prev);
                    per_tri_picks.push(pid);
                }
            }
        } else {
            per_tri_picks.push(pid);
        }
        tri_indices.push([ia, ib, ic]);
    }
    let uniform_tri_pick = first_pick.unwrap_or(PickId::NONE);
    let tri_picks_opt = (!uniform_pick).then_some(per_tri_picks);

    let (edge_indices, edge_picks_opt, uniform_edge_pick) = if !mesh.edges.is_empty() {
        let edge_pick = representative_edge_pick_id(mesh);
        let mut out = Vec::with_capacity(mesh.edges.len() / 2);
        for [e0, e1] in mesh.edges.as_chunks::<2>().0 {
            if !(pos_is_finite(e0.position) && pos_is_finite(e1.position)) {
                continue;
            }
            let dx = f64::from(e1.position[0]) - f64::from(e0.position[0]);
            let dy = f64::from(e1.position[1]) - f64::from(e0.position[1]);
            let dz = f64::from(e1.position[2]) - f64::from(e0.position[2]);
            if dx * dx + dy * dy + dz * dz <= 1e-24 {
                continue;
            }
            let ia = intern(e0.position);
            let ib = intern(e1.position);
            out.push([ia, ib]);
        }
        (out, None, edge_pick)
    } else if !tri_indices.is_empty() && tri_indices.len() <= MAX_AUTO_EDGE_TRIS {
        derive_indexed_feature_edges(
            &positions,
            &tri_indices,
            tri_picks_opt.as_deref(),
            uniform_tri_pick,
            mesh.local_bounds.size().length(),
        )
    } else {
        (Vec::new(), None, PickId::NONE)
    };

    TriangleBvh::build_indexed_f32(
        positions,
        tri_indices,
        tri_picks_opt,
        uniform_tri_pick,
        edge_indices,
        edge_picks_opt,
        uniform_edge_pick,
    )
}

/// Extracts open boundary edges, sharp dihedral creases, and pick-ID boundary seams directly as
/// indexed vertex pairs sharing `positions`, using a fast non-cryptographic hasher.
fn derive_indexed_feature_edges(
    positions: &[[f32; 3]],
    tri_indices: &[[u32; 3]],
    tri_picks: Option<&[PickId]>,
    uniform_tri_pick: PickId,
    extent: f64,
) -> (Vec<[u32; 2]>, Option<Vec<PickId>>, PickId) {
    let eps = if extent.is_finite() && extent > 0.0 {
        (extent * 1e-4).clamp(1e-5, 1e-2)
    } else {
        1e-4
    };
    let inv_eps = 1.0 / eps;

    // Canonicalize quantized vertices once over `positions` (~6x fewer map inserts than edges)
    // so the main edge table hashes compact 8-byte `u64` vertex-index pairs instead of 48-byte
    // quantized coordinate tuples.
    let mut qmap: HashMap<[i64; 3], u32, FastBuildHasher> =
        HashMap::with_capacity_and_hasher(positions.len(), FastBuildHasher);
    let mut canon_vid: Vec<u32> = Vec::with_capacity(positions.len());
    for (vi, &p) in positions.iter().enumerate() {
        if let Some(q) = quantize_pos_f32(p, inv_eps) {
            let cid = *qmap.entry(q).or_insert(vi as u32);
            canon_vid.push(cid);
        } else {
            canon_vid.push(u32::MAX);
        }
    }
    drop(qmap);

    let mut edge_map: HashMap<u64, DerivedEdgeAccum, FastBuildHasher> =
        HashMap::with_capacity_and_hasher(
            tri_indices.len().saturating_mul(3) / 2 + 4,
            FastBuildHasher,
        );

    for (ti, &[ia, ib, ic]) in tri_indices.iter().enumerate() {
        let (Some(&pa), Some(&pb), Some(&pc)) = (
            positions.get(ia as usize),
            positions.get(ib as usize),
            positions.get(ic as usize),
        ) else {
            continue;
        };
        let Some(normal) = tri_unit_normal_f64_as_f32(pa, pb, pc) else {
            continue;
        };
        let (Some(&ka), Some(&kb), Some(&kc)) = (
            canon_vid.get(ia as usize),
            canon_vid.get(ib as usize),
            canon_vid.get(ic as usize),
        ) else {
            continue;
        };
        if ka == u32::MAX || kb == u32::MAX || kc == u32::MAX {
            continue;
        }
        let pid = tri_picks
            .and_then(|v| v.get(ti).copied())
            .unwrap_or(uniform_tri_pick);

        for ((va, k0), (vb, k1)) in [
            ((ia, ka), (ib, kb)),
            ((ib, kb), (ic, kc)),
            ((ic, kc), (ia, ka)),
        ] {
            if k0 == k1 {
                continue;
            }
            let (lo, hi) = if k0 < k1 { (k0, k1) } else { (k1, k0) };
            let key = (u64::from(lo) << 32) | u64::from(hi);
            edge_map
                .entry(key)
                .and_modify(|acc| {
                    let count = (acc.count_sharp & EDGE_COUNT_MASK).saturating_add(1);
                    let mut sharp = (acc.count_sharp & SHARP_EDGE_BIT) != 0;
                    if !sharp {
                        let dot = f64::from(acc.normal[0]) * f64::from(normal[0])
                            + f64::from(acc.normal[1]) * f64::from(normal[1])
                            + f64::from(acc.normal[2]) * f64::from(normal[2]);
                        if count > 2 || dot < CREASE_COS_THRESHOLD || acc.pick_id != pid {
                            sharp = true;
                        }
                    }
                    acc.count_sharp =
                        (count & EDGE_COUNT_MASK) | if sharp { SHARP_EDGE_BIT } else { 0 };
                })
                .or_insert(DerivedEdgeAccum {
                    va,
                    vb,
                    normal,
                    count_sharp: 1,
                    pick_id: pid,
                });
        }
    }

    let mut out_edges = Vec::new();
    let mut out_picks = Vec::new();
    let mut first_pick: Option<PickId> = None;
    let mut uniform = true;
    for acc in edge_map.values() {
        let count = acc.count_sharp & EDGE_COUNT_MASK;
        let sharp = (acc.count_sharp & SHARP_EDGE_BIT) != 0;
        if count == 1 || sharp {
            let (Some(&pa), Some(&pb)) = (
                positions.get(acc.va as usize),
                positions.get(acc.vb as usize),
            ) else {
                continue;
            };
            let dx = f64::from(pb[0]) - f64::from(pa[0]);
            let dy = f64::from(pb[1]) - f64::from(pa[1]);
            let dz = f64::from(pb[2]) - f64::from(pa[2]);
            if dx * dx + dy * dy + dz * dz <= 1e-24 {
                continue;
            }
            if uniform {
                match first_pick {
                    None => first_pick = Some(acc.pick_id),
                    Some(prev) if prev == acc.pick_id => {}
                    Some(prev) => {
                        uniform = false;
                        out_picks.resize(out_edges.len(), prev);
                        out_picks.push(acc.pick_id);
                    }
                }
            } else {
                out_picks.push(acc.pick_id);
            }
            out_edges.push([acc.va, acc.vb]);
        }
    }
    let uniform_edge_pick = first_pick.unwrap_or(uniform_tri_pick);
    (
        out_edges,
        (!uniform).then_some(out_picks),
        uniform_edge_pick,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use iletki_core::Vec3;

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
