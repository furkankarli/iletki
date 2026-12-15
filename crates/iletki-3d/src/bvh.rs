//! Opt-in `f64` CPU-BVH builders and [`crate::Scene3DLayer`] analytical raycast result types.
//!
//! Converts chunk-local [`Mesh3D`] geometry into compact zero-dependency [`TriangleBvh`] BLAS
//! instances suitable for sub-10-microsecond analytical `f64` raycasting and scene-agnostic
//! [`iletki_core::SpatialQuery`] consumers (such as `iletki-kit` CAD snapping and measurement
//! plugins).

use std::cell::RefCell;

use iletki_core::{PickId, RayHit, TriangleBvh};

use crate::scene::Chunk3DId;
use crate::vertex::Mesh3D;

/// Maximum triangle count per single chunk for automatic feature-edge derivation when a mesh has
/// no explicit CAD wireframe edges (`mesh.edges.is_empty()`).
const MAX_AUTO_EDGE_TRIS: usize = 200_000;

/// Dihedral cosine threshold (`cos(~31.8°)`) below which an edge shared by two triangles is
/// classified as a sharp CAD crease edge during automatic feature-edge derivation.
const CREASE_COS_THRESHOLD: f64 = 0.85;

/// Upper bound on retained thread-local scratch table length so one-off huge meshes do not pin
/// tens of megabytes in worker TLS.
const MAX_RETAINED_TABLE_LEN: usize = 131_072;

/// Result of an analytical `f64` raycast against [`crate::Scene3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneRayHit {
    /// Owning chunk handle inside the [`crate::Scene3DLayer`].
    pub chunk_id: Chunk3DId,
    /// Exact `f64` world-space ray-triangle intersection details.
    pub hit: RayHit,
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

#[derive(Clone, Copy, Default)]
struct PosBucket {
    stamp: u32,
    vid: u32,
}

#[derive(Clone, Copy, Default)]
struct QuantBucket {
    stamp: u32,
    cid: u32,
    key: [i64; 3],
}

#[derive(Clone, Copy, Default)]
struct EdgeBucket {
    stamp: u32,
    accum_idx: u32,
    key: u64,
}

#[inline]
fn hash_pos_bits(k: [u32; 3]) -> usize {
    let mut h = u64::from(k[0]).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ u64::from(k[1])).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ u64::from(k[2])).wrapping_mul(0x94d0_49bb_1331_11eb);
    (h ^ (h >> 31)) as usize
}

#[inline]
fn hash_quant_key(k: [i64; 3]) -> usize {
    let mut h = k[0].cast_unsigned().wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ k[1].cast_unsigned()).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ k[2].cast_unsigned()).wrapping_mul(0x94d0_49bb_1331_11eb);
    (h ^ (h >> 31)) as usize
}

#[inline]
fn hash_u64_key(k: u64) -> usize {
    let h = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (h ^ (h >> 31)) as usize
}

#[inline]
fn canon_pos_f32(p: [f32; 3]) -> ([f32; 3], [u32; 3]) {
    let x = if p[0] == 0.0 { 0.0 } else { p[0] };
    let y = if p[1] == 0.0 { 0.0 } else { p[1] };
    let z = if p[2] == 0.0 { 0.0 } else { p[2] };
    ([x, y, z], [x.to_bits(), y.to_bits(), z.to_bits()])
}

/// Reusable generation-stamped hash scratch eliminating per-chunk `HashMap` allocations when
/// building thousands of CAD BLASes in parallel.
#[derive(Default)]
struct BvhBuildScratch {
    pos_table: Vec<PosBucket>,
    pos_mask: usize,
    pos_stamp: u32,
    q_table: Vec<QuantBucket>,
    q_mask: usize,
    q_stamp: u32,
    q_count: usize,
    canon_vid: Vec<u32>,
    edge_table: Vec<EdgeBucket>,
    edge_mask: usize,
    edge_stamp: u32,
    edge_accums: Vec<DerivedEdgeAccum>,
}

impl BvhBuildScratch {
    fn reset_pos(&mut self, est_unique: usize) {
        let needed = est_unique.saturating_mul(2).max(32).next_power_of_two();
        if self.pos_table.len() < needed {
            self.pos_table.resize(needed, PosBucket::default());
        }
        self.pos_mask = needed - 1;
        self.pos_stamp = self.pos_stamp.wrapping_add(1);
        if self.pos_stamp == 0 {
            self.pos_table.fill(PosBucket::default());
            self.pos_stamp = 1;
        }
    }

    fn grow_pos(&mut self, positions: &[[f32; 3]]) {
        let new_len = (self.pos_mask + 1).saturating_mul(2).max(64);
        if self.pos_table.len() < new_len {
            self.pos_table.resize(new_len, PosBucket::default());
        }
        self.pos_mask = new_len - 1;
        self.pos_stamp = self.pos_stamp.wrapping_add(1);
        if self.pos_stamp == 0 {
            self.pos_table.fill(PosBucket::default());
            self.pos_stamp = 1;
        }
        let stamp = self.pos_stamp;
        let mask = self.pos_mask;
        for (vid, &p) in positions.iter().enumerate() {
            let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
            let mut idx = hash_pos_bits(key) & mask;
            while let Some(slot) = self.pos_table.get_mut(idx) {
                if slot.stamp != stamp {
                    *slot = PosBucket {
                        stamp,
                        vid: vid as u32,
                    };
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    #[inline]
    fn intern_pos(&mut self, p: [f32; 3], positions: &mut Vec<[f32; 3]>) -> u32 {
        if positions.len().saturating_mul(2) > self.pos_mask {
            self.grow_pos(positions);
        }
        let (cp, key) = canon_pos_f32(p);
        let stamp = self.pos_stamp;
        let mask = self.pos_mask;
        let mut idx = hash_pos_bits(key) & mask;
        loop {
            let Some(&bucket) = self.pos_table.get(idx) else {
                let vid = positions.len() as u32;
                positions.push(cp);
                return vid;
            };
            if bucket.stamp != stamp {
                let vid = positions.len() as u32;
                positions.push(cp);
                if let Some(slot) = self.pos_table.get_mut(idx) {
                    *slot = PosBucket { stamp, vid };
                }
                return vid;
            }
            if let Some(&existing) = positions.get(bucket.vid as usize)
                && [
                    existing[0].to_bits(),
                    existing[1].to_bits(),
                    existing[2].to_bits(),
                ] == key
            {
                return bucket.vid;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn reset_quant(&mut self, max_keys: usize) {
        let needed = max_keys.saturating_mul(2).max(32).next_power_of_two();
        if self.q_table.len() < needed {
            self.q_table.resize(needed, QuantBucket::default());
        }
        self.q_mask = needed - 1;
        self.q_count = 0;
        self.q_stamp = self.q_stamp.wrapping_add(1);
        if self.q_stamp == 0 {
            self.q_table.fill(QuantBucket::default());
            self.q_stamp = 1;
        }
    }

    #[inline]
    fn intern_quant(&mut self, key: [i64; 3], vid: u32) -> u32 {
        let stamp = self.q_stamp;
        let mask = self.q_mask;
        let mut idx = hash_quant_key(key) & mask;
        loop {
            let Some(&bucket) = self.q_table.get(idx) else {
                return vid;
            };
            if bucket.stamp != stamp {
                if let Some(slot) = self.q_table.get_mut(idx) {
                    *slot = QuantBucket {
                        stamp,
                        cid: vid,
                        key,
                    };
                }
                self.q_count += 1;
                return vid;
            }
            if bucket.key == key {
                return bucket.cid;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn reset_edges(&mut self, est_edges: usize) {
        let needed = est_edges.saturating_mul(2).max(64).next_power_of_two();
        if self.edge_table.len() < needed {
            self.edge_table.resize(needed, EdgeBucket::default());
        }
        self.edge_mask = needed - 1;
        self.edge_accums.clear();
        self.edge_stamp = self.edge_stamp.wrapping_add(1);
        if self.edge_stamp == 0 {
            self.edge_table.fill(EdgeBucket::default());
            self.edge_stamp = 1;
        }
    }

    fn grow_edges(&mut self) {
        let old_len = self.edge_mask + 1;
        let old_stamp = self.edge_stamp;
        let new_len = old_len.saturating_mul(2).max(64);
        let mut keys: Vec<(u64, u32)> = Vec::with_capacity(self.edge_accums.len());
        if let Some(prefix) = self.edge_table.get(..old_len) {
            for b in prefix {
                if b.stamp == old_stamp {
                    keys.push((b.key, b.accum_idx));
                }
            }
        }
        if self.edge_table.len() < new_len {
            self.edge_table.resize(new_len, EdgeBucket::default());
        }
        self.edge_mask = new_len - 1;
        self.edge_stamp = self.edge_stamp.wrapping_add(1);
        if self.edge_stamp == 0 {
            self.edge_table.fill(EdgeBucket::default());
            self.edge_stamp = 1;
        }
        let stamp = self.edge_stamp;
        let mask = self.edge_mask;
        for (key, accum_idx) in keys {
            let mut idx = hash_u64_key(key) & mask;
            while let Some(slot) = self.edge_table.get_mut(idx) {
                if slot.stamp != stamp {
                    *slot = EdgeBucket {
                        stamp,
                        accum_idx,
                        key,
                    };
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    #[inline]
    fn upsert_edge(&mut self, key: u64, va: u32, vb: u32, normal: [f32; 3], pid: PickId) {
        if self.edge_accums.len().saturating_mul(2) > self.edge_mask {
            self.grow_edges();
        }
        let stamp = self.edge_stamp;
        let mask = self.edge_mask;
        let mut idx = hash_u64_key(key) & mask;
        loop {
            let Some(&bucket) = self.edge_table.get(idx) else {
                return;
            };
            if bucket.stamp != stamp {
                let accum_idx = self.edge_accums.len() as u32;
                self.edge_accums.push(DerivedEdgeAccum {
                    va,
                    vb,
                    normal,
                    count_sharp: 1,
                    pick_id: pid,
                });
                if let Some(slot) = self.edge_table.get_mut(idx) {
                    *slot = EdgeBucket {
                        stamp,
                        accum_idx,
                        key,
                    };
                }
                return;
            }
            if bucket.key == key {
                if let Some(acc) = self.edge_accums.get_mut(bucket.accum_idx as usize) {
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
                }
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn trim_if_oversized(&mut self) {
        if self.pos_table.len() > MAX_RETAINED_TABLE_LEN {
            self.pos_table = Vec::new();
            self.pos_stamp = 0;
        }
        if self.q_table.len() > MAX_RETAINED_TABLE_LEN {
            self.q_table = Vec::new();
            self.q_stamp = 0;
        }
        if self.canon_vid.capacity() > MAX_RETAINED_TABLE_LEN {
            self.canon_vid = Vec::new();
        }
        if self.edge_table.len() > MAX_RETAINED_TABLE_LEN {
            self.edge_table = Vec::new();
            self.edge_stamp = 0;
        }
        if self.edge_accums.capacity() > MAX_RETAINED_TABLE_LEN {
            self.edge_accums = Vec::new();
        }
    }
}

thread_local! {
    static BVH_BUILD_SCRATCH: RefCell<BvhBuildScratch> = RefCell::new(BvhBuildScratch::default());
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
    BVH_BUILD_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            let bvh = triangle_bvh_from_mesh3d_with_scratch(mesh, &mut scratch);
            scratch.trim_if_oversized();
            bvh
        } else {
            let mut scratch = BvhBuildScratch::default();
            triangle_bvh_from_mesh3d_with_scratch(mesh, &mut scratch)
        }
    })
}

fn triangle_bvh_from_mesh3d_with_scratch(
    mesh: &Mesh3D,
    scratch: &mut BvhBuildScratch,
) -> TriangleBvh {
    let tri_count = mesh.vertices.len() / 3;
    let est_unique = (tri_count / 2 + mesh.edges.len() / 4).max(16);
    scratch.reset_pos(est_unique);
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity((tri_count / 2).max(8));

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
        let ia = scratch.intern_pos(v0.position, &mut positions);
        let ib = scratch.intern_pos(v1.position, &mut positions);
        let ic = scratch.intern_pos(v2.position, &mut positions);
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
            let ia = scratch.intern_pos(e0.position, &mut positions);
            let ib = scratch.intern_pos(e1.position, &mut positions);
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
            scratch,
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
/// indexed vertex pairs sharing `positions`, using reusable generation-stamped open-addressing
/// scratch tables.
fn derive_indexed_feature_edges(
    positions: &[[f32; 3]],
    tri_indices: &[[u32; 3]],
    tri_picks: Option<&[PickId]>,
    uniform_tri_pick: PickId,
    extent: f64,
    scratch: &mut BvhBuildScratch,
) -> (Vec<[u32; 2]>, Option<Vec<PickId>>, PickId) {
    let eps = if extent.is_finite() && extent > 0.0 {
        (extent * 1e-4).clamp(1e-5, 1e-2)
    } else {
        1e-4
    };
    let inv_eps = 1.0 / eps;

    // Canonicalize quantized vertices once over `positions` (~6x fewer table inserts than edges)
    // so the main edge table hashes compact 8-byte `u64` vertex-index pairs instead of 48-byte
    // quantized coordinate tuples.
    scratch.reset_quant(positions.len());
    scratch.canon_vid.clear();
    scratch.canon_vid.reserve(positions.len());
    for (vi, &p) in positions.iter().enumerate() {
        if let Some(q) = quantize_pos_f32(p, inv_eps) {
            let cid = scratch.intern_quant(q, vi as u32);
            scratch.canon_vid.push(cid);
        } else {
            scratch.canon_vid.push(u32::MAX);
        }
    }

    scratch.reset_edges(tri_indices.len().saturating_mul(3) / 2 + 4);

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
            scratch.canon_vid.get(ia as usize),
            scratch.canon_vid.get(ib as usize),
            scratch.canon_vid.get(ic as usize),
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
            scratch.upsert_edge(key, va, vb, normal, pid);
        }
    }

    let mut out_edges = Vec::new();
    let mut out_picks = Vec::new();
    let mut first_pick: Option<PickId> = None;
    let mut uniform = true;
    for acc in &scratch.edge_accums {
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

    #[test]
    fn bvh_build_scratch_handles_growth_rehash_neg_zero_and_repeated_builds() {
        let pid = PickId::new(1, 42, 0);
        // Build a mesh with > 5000 unique quantized vertices and > 10000 unique edges to trigger
        // open-addressing table growth & rehash in `BvhBuildScratch`, including `-0.0` vs `+0.0`.
        let mut big = Mesh3D::at_origin(Vec3::ZERO);
        let nx = 75usize;
        let ny = 75usize;
        let z_at = |ix: usize, iy: usize| ((ix + iy) & 1) as f64 * 0.5;
        for iy in 0..ny {
            for ix in 0..nx {
                let x0 = if ix == 0 { -0.0_f64 } else { ix as f64 };
                let y0 = if iy == 0 { -0.0_f64 } else { iy as f64 };
                let x1 = (ix + 1) as f64;
                let y1 = (iy + 1) as f64;
                let p00 = Vec3::new(x0, y0, z_at(ix, iy));
                let p10 = Vec3::new(x1, y0, z_at(ix + 1, iy));
                let p11 = Vec3::new(x1, y1, z_at(ix + 1, iy + 1));
                let p01 = Vec3::new(x0, y1, z_at(ix, iy + 1));
                big.push_triangle(p00, p10, p11, [200, 200, 200, 255], pid);
                big.push_triangle(p00, p11, p01, [200, 200, 200, 255], pid);
            }
        }
        let bvh1 = triangle_bvh_from_mesh3d(&big);
        assert_eq!(bvh1.triangle_count(), nx * ny * 2);
        assert_eq!(bvh1.vertex_count(), (nx + 1) * (ny + 1));
        assert!(bvh1.edge_count() > 0);

        // Interleave a tiny mesh build to exercise stamp advance and scratch reuse.
        let mut tiny = Mesh3D::at_origin(Vec3::ZERO);
        tiny.push_box(
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, 1.0),
            [180, 180, 180, 255],
            pid,
            false,
        );
        let tiny_bvh = triangle_bvh_from_mesh3d(&tiny);
        assert_eq!(tiny_bvh.triangle_count(), 12);
        assert_eq!(tiny_bvh.edge_count(), 12);

        // Rebuild the big mesh on the same thread; results must be identical.
        let bvh2 = triangle_bvh_from_mesh3d(&big);
        assert_eq!(bvh1.triangle_count(), bvh2.triangle_count());
        assert_eq!(bvh1.vertex_count(), bvh2.vertex_count());
        assert_eq!(bvh1.edge_count(), bvh2.edge_count());
        assert_eq!(bvh1.bounds(), bvh2.bounds());
    }
}
