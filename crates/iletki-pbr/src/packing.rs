//! Compact 32-byte GPU PBR vertex encoding, 128-triangle Morton spatial clustering, and
//! per-block provoking-vertex flat deduplication / smooth exact-record indexing.

use crate::mesh::{PbrMesh, PbrVertex};
use bytemuck::{Pod, Zeroable};
use iletki_core::{Bounds3, Vec3};
use iletki_wgpu::cull::{
    CLUSTER_TRIS, ClusterInfo, MIN_CLUSTER_TRIS, compute_cluster_info_by, morton30,
    sort_morton30_stable,
};
use iletki_wgpu::provoking::{FlatSupport, ProvokingCorner};

/// Maximum triangles per `u16`-indexed geometry block (`128` clusters of `128` tris = `49,152`
/// worst-case corners <= `u16::MAX` = `65,535`).
pub(crate) const BLOCK_MAX_TRIS: usize = CLUSTER_TRIS * 128;

/// Avoid hash probing on tiny meshes (boxes, plates, struts).
const LINEAR_DEDUP_MAX_VERTS: usize = 128;
const NONE_EXTRA: u32 = u32::MAX;

/// Compact 20-byte per-vertex shading payload paired with a separate 12-byte `[f32; 3]` position
/// stream (`12 + 20 = 32` bytes total per GPU vertex, down from 52 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub(crate) struct PbrShadeAttrsGpu {
    /// Octahedral unit normal in `[-32767, 32767]` (`VertexFormat::Snorm16x2`).
    pub(crate) normal_oct: [i16; 2],
    /// Packed octahedral unit tangent + handedness sign bit (`VertexFormat::Uint32`):
    /// - bit `0`: handedness (`0` => `+1.0`, `1` => `-1.0`)
    /// - bits `1..=15`: 15-bit `ox` (`q = round(ox * 16383 + 16383)` in `[0, 32766]`)
    /// - bits `16..=31`: 16-bit `oy` (`q = round(oy * 32767 + 32767)` in `[0, 65534]`)
    pub(crate) tangent_packed: u32,
    /// Texture coordinates `(u, v)`.
    pub(crate) uv: [f32; 2],
    /// Per-vertex sRGB RGBA8 tint (`VertexFormat::Unorm8x4`).
    pub(crate) color: [u8; 4],
}

impl Default for PbrShadeAttrsGpu {
    fn default() -> Self {
        Self {
            normal_oct: [0, 0],
            tangent_packed: encode_oct_tangent([1.0, 0.0, 0.0, 1.0]),
            uv: [0.0, 0.0],
            color: [255, 255, 255, 255],
        }
    }
}

/// Encodes a unit 3D vector onto the unit octahedron `[-1.0, 1.0]^2` matching `pbr3d.wgsl`.
#[inline]
fn oct_encode(v: [f32; 3]) -> [f32; 2] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= 1e-24 {
        return [0.0, 0.0];
    }
    let inv_len = 1.0 / len_sq.sqrt();
    let nx = v[0] * inv_len;
    let ny = v[1] * inv_len;
    let nz = v[2] * inv_len;
    let l1 = nx.abs() + ny.abs() + nz.abs();
    if !l1.is_finite() || l1 <= 1e-12 {
        return [0.0, 0.0];
    }
    let inv_l1 = 1.0 / l1;
    let mut ox = nx * inv_l1;
    let mut oy = ny * inv_l1;
    if nz < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let fx = (1.0 - oy.abs()) * sx;
        let fy = (1.0 - ox.abs()) * sy;
        ox = fx;
        oy = fy;
    }
    [ox.clamp(-1.0, 1.0), oy.clamp(-1.0, 1.0)]
}

/// Encodes a unit normal into `Snorm16x2` (`[-32767, 32767]`) with `< 0.003 deg` error.
#[inline]
pub(crate) fn encode_oct_normal(n: [f32; 3]) -> [i16; 2] {
    let [ox, oy] = oct_encode(n);
    let qx = (ox * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
    let qy = (oy * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
    [qx, qy]
}

/// Encodes a tangent `(tx, ty, tz, handedness)` into 32 bits (15-bit `ox`, 1-bit sign, 16-bit `oy`).
#[inline]
pub(crate) fn encode_oct_tangent(t: [f32; 4]) -> u32 {
    let [ox, oy] = oct_encode([t[0], t[1], t[2]]);
    let qx = (ox * 16383.0 + 16383.0).round().clamp(0.0, 32766.0) as u32;
    let qy = (oy * 32767.0 + 32767.0).round().clamp(0.0, 65534.0) as u32;
    let sign_bit = u32::from(t[3].is_finite() && t[3] < 0.0);
    (qy << 16) | (qx << 1) | sign_bit
}

/// Converts a CPU [`PbrVertex`] into its compact 20-byte [`PbrShadeAttrsGpu`] shading payload.
#[inline]
pub(crate) fn pack_shade_attrs(v: &PbrVertex) -> PbrShadeAttrsGpu {
    PbrShadeAttrsGpu {
        normal_oct: encode_oct_normal(v.normal),
        tangent_packed: encode_oct_tangent(v.tangent),
        uv: [
            if v.uv[0].is_finite() { v.uv[0] } else { 0.0 },
            if v.uv[1].is_finite() { v.uv[1] } else { 0.0 },
        ],
        color: v.color,
    }
}

#[inline]
fn f32_canonical_bits(x: f32) -> u32 {
    if x == 0.0 { 0 } else { x.to_bits() }
}

#[inline]
fn vec3_bits(v: [f32; 3]) -> [u32; 3] {
    [
        f32_canonical_bits(v[0]),
        f32_canonical_bits(v[1]),
        f32_canonical_bits(v[2]),
    ]
}

#[inline]
fn vec2_bits(v: [f32; 2]) -> [u32; 2] {
    [f32_canonical_bits(v[0]), f32_canonical_bits(v[1])]
}

#[inline]
fn vec4_bits(v: [f32; 4]) -> [u32; 4] {
    [
        f32_canonical_bits(v[0]),
        f32_canonical_bits(v[1]),
        f32_canonical_bits(v[2]),
        f32_canonical_bits(v[3]),
    ]
}

type PosKey = [u32; 3];
type FlatAttrKey = ([i16; 2], u32, [u32; 2], [u8; 4], [u32; 2]);
type ExactKey = (PosKey, FlatAttrKey);

#[inline]
fn hash_pos(k: PosKey) -> usize {
    let mut h = u64::from(k[0]).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ u64::from(k[1])).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ u64::from(k[2])).wrapping_mul(0x94d0_49bb_1331_11eb);
    (h ^ (h >> 31)) as usize
}

#[inline]
fn hash_exact(k: ExactKey) -> usize {
    let (p, (no, tp, uv, col, pid)) = k;
    let no_u32 = (u32::from(no[0] as u16)) | (u32::from(no[1] as u16) << 16);
    let mut h = u64::from(p[0]).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ u64::from(p[1])).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ u64::from(p[2])).wrapping_mul(0x94d0_49bb_1331_11eb);
    h = (h ^ u64::from(no_u32)).wrapping_mul(0x517c_c1b7_2722_0a95);
    h = (h ^ u64::from(tp)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ u64::from(uv[0]) ^ (u64::from(uv[1]) << 32)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ u64::from(u32::from_ne_bytes(col))).wrapping_mul(0x94d0_49bb_1331_11eb);
    h = (h ^ u64::from(pid[0]) ^ (u64::from(pid[1]) << 32)).wrapping_mul(0x517c_c1b7_2722_0a95);
    (h ^ (h >> 31)) as usize
}

#[derive(Clone, Copy, Default)]
struct PosBucket {
    stamp: u32,
    key: PosKey,
    slot_idx: u32,
}

#[derive(Clone, Copy, Default)]
struct ExactBucket {
    stamp: u32,
    key: ExactKey,
    vid: u16,
}

#[derive(Clone, Copy)]
struct PosSlot {
    pk: PosKey,
    base_vid: u16,
    assigned: Option<FlatAttrKey>,
    extra_head: u32,
}

/// Reusable CPU scratch allocations across blocks and mesh uploads (`O(1)` stamped resets).
#[derive(Default)]
pub(crate) struct PbrPackScratch {
    pos_table: Vec<PosBucket>,
    pos_mask: usize,
    pos_stamp: u32,
    exact_table: Vec<ExactBucket>,
    exact_mask: usize,
    exact_stamp: u32,
    slots_vec: Vec<PosSlot>,
    extras: Vec<(FlatAttrKey, u16, u32)>,
    cluster_pos: Vec<[f32; 3]>,
}

impl PbrPackScratch {
    fn reset_pos_table(&mut self, max_keys: usize) {
        let needed = max_keys.saturating_mul(2).max(64).next_power_of_two();
        if self.pos_table.len() < needed {
            self.pos_table.resize(needed, PosBucket::default());
        }
        self.pos_mask = needed.saturating_sub(1);
        self.pos_stamp = self.pos_stamp.wrapping_add(1);
        if self.pos_stamp == 0 {
            self.pos_table.fill(PosBucket::default());
            self.pos_stamp = 1;
        }
    }

    fn reset_exact_table(&mut self, max_keys: usize) {
        let needed = max_keys.saturating_mul(2).max(64).next_power_of_two();
        if self.exact_table.len() < needed {
            self.exact_table.resize(needed, ExactBucket::default());
        }
        self.exact_mask = needed.saturating_sub(1);
        self.exact_stamp = self.exact_stamp.wrapping_add(1);
        if self.exact_stamp == 0 {
            self.exact_table.fill(ExactBucket::default());
            self.exact_stamp = 1;
        }
    }

    #[inline]
    fn find_or_insert_pos(
        &mut self,
        pk: PosKey,
        make_slot: impl FnOnce(&mut Vec<PosSlot>) -> usize,
    ) -> usize {
        let mask = self.pos_mask;
        let stamp = self.pos_stamp;
        let mut idx = hash_pos(pk) & mask;
        loop {
            let Some(bucket) = self.pos_table.get(idx) else {
                return 0;
            };
            if bucket.stamp != stamp {
                let si = make_slot(&mut self.slots_vec);
                if let Some(slot) = self.pos_table.get_mut(idx) {
                    *slot = PosBucket {
                        stamp,
                        key: pk,
                        slot_idx: si as u32,
                    };
                }
                return si;
            }
            if bucket.key == pk {
                return bucket.slot_idx as usize;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn find_or_insert_exact(&mut self, key: ExactKey, make_vert: impl FnOnce() -> u16) -> u16 {
        let mask = self.exact_mask;
        let stamp = self.exact_stamp;
        let mut idx = hash_exact(key) & mask;
        loop {
            let Some(bucket) = self.exact_table.get(idx) else {
                return 0;
            };
            if bucket.stamp != stamp {
                let vid = make_vert();
                if let Some(slot) = self.exact_table.get_mut(idx) {
                    *slot = ExactBucket { stamp, key, vid };
                }
                return vid;
            }
            if bucket.key == key {
                return bucket.vid;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// One packed `u16`-indexed block (up to `16,384` triangles / `128` spatial clusters).
pub(crate) struct PbrPackedBlock {
    pub(crate) positions: Vec<[f32; 3]>,
    pub(crate) shade: Vec<PbrShadeAttrsGpu>,
    pub(crate) picks: Vec<[u32; 2]>,
    pub(crate) indices: Vec<u16>,
    pub(crate) flat: bool,
    pub(crate) clusters: Vec<ClusterInfo>,
}

/// Full packed representation of a [`PbrMesh`] ready for mega-page staging.
pub(crate) struct PbrPackedMesh {
    pub(crate) blocks: Vec<PbrPackedBlock>,
    pub(crate) uniform_pick_id: Option<[u32; 2]>,
    pub(crate) has_picks: bool,
    pub(crate) has_varying_picks: bool,
    pub(crate) total_triangles: usize,
    pub(crate) flat_triangles: usize,
    pub(crate) gpu_vertices: usize,
}

#[inline]
fn quantize_10(val: f64, min: f64, inv_span: f64) -> u32 {
    if inv_span <= 0.0 || !val.is_finite() {
        return 0;
    }
    let u = ((val - min) * inv_span).clamp(0.0, 1.0);
    ((u * 1023.0 + 0.5) as u32).min(1023)
}

#[inline]
fn tri_indices_of(mesh: &PbrMesh, tri_idx: usize) -> Option<[usize; 3]> {
    if !mesh.indices.is_empty() {
        let base = tri_idx.checked_mul(3)?;
        let a = *mesh.indices.get(base)? as usize;
        let b = *mesh.indices.get(base + 1)? as usize;
        let c = *mesh.indices.get(base + 2)? as usize;
        if a < mesh.vertices.len() && b < mesh.vertices.len() && c < mesh.vertices.len() {
            Some([a, b, c])
        } else {
            None
        }
    } else {
        let base = tri_idx.checked_mul(3)?;
        if base + 2 < mesh.vertices.len() {
            Some([base, base + 1, base + 2])
        } else {
            None
        }
    }
}

fn block_is_flat_eligible(mesh: &PbrMesh, tri_order: &[u32], has_varying_picks: bool) -> bool {
    if tri_order.is_empty() {
        return false;
    }
    for &t in tri_order {
        let Some([i0, i1, i2]) = tri_indices_of(mesh, t as usize) else {
            return false;
        };
        let (Some(v0), Some(v1), Some(v2)) = (
            mesh.vertices.get(i0),
            mesh.vertices.get(i1),
            mesh.vertices.get(i2),
        ) else {
            return false;
        };
        let n0 = vec3_bits(v0.normal);
        if vec3_bits(v1.normal) != n0
            || vec3_bits(v2.normal) != n0
            || v1.color != v0.color
            || v2.color != v0.color
        {
            return false;
        }
        let uv0 = vec2_bits(v0.uv);
        if vec2_bits(v1.uv) != uv0 || vec2_bits(v2.uv) != uv0 {
            return false;
        }
        let t0 = vec4_bits(v0.tangent);
        if vec4_bits(v1.tangent) != t0 || vec4_bits(v2.tangent) != t0 {
            return false;
        }
        if has_varying_picks {
            let (Some(p0), Some(p1), Some(p2)) = (
                mesh.pick_ids.get(i0),
                mesh.pick_ids.get(i1),
                mesh.pick_ids.get(i2),
            ) else {
                return false;
            };
            if p1 != p0 || p2 != p0 {
                return false;
            }
        }
    }
    true
}

fn pack_block_provoking(
    mesh: &PbrMesh,
    tri_order: &[u32],
    has_varying_picks: bool,
    corner: ProvokingCorner,
    scratch: &mut PbrPackScratch,
) -> PbrPackedBlock {
    let corner_count = tri_order.len().saturating_mul(3);
    let use_linear = corner_count <= LINEAR_DEDUP_MAX_VERTS;
    if !use_linear {
        scratch.reset_pos_table(corner_count);
    }
    scratch.slots_vec.clear();
    scratch.extras.clear();

    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(tri_order.len());
    let mut shade: Vec<PbrShadeAttrsGpu> = Vec::with_capacity(tri_order.len());
    let mut picks: Vec<[u32; 2]> = if has_varying_picks {
        Vec::with_capacity(tri_order.len())
    } else {
        Vec::new()
    };
    let mut indices: Vec<u16> = Vec::with_capacity(corner_count);

    // Small flat solids (e.g. 12-tri boxes): pre-match each flat attribute group to a unique
    // shared corner via Kuhn bipartite augmenting paths so a box packs to exact 8 vertices.
    if use_linear && tri_order.len() <= 64 {
        struct FlatGroup {
            attr: FlatAttrKey,
            shade: PbrShadeAttrsGpu,
            pick: [u32; 2],
            shared_corners: Vec<usize>,
        }
        let mut unique_attrs: Vec<FlatGroup> = Vec::new();
        for &t in tri_order {
            let Some([i0, i1, i2]) = tri_indices_of(mesh, t as usize) else {
                continue;
            };
            let (Some(v0), Some(v1), Some(v2)) = (
                mesh.vertices.get(i0),
                mesh.vertices.get(i1),
                mesh.vertices.get(i2),
            ) else {
                continue;
            };
            let sh = pack_shade_attrs(v0);
            let pick = if has_varying_picks {
                mesh.pick_ids.get(i0).copied().unwrap_or([0, 0])
            } else {
                [0, 0]
            };
            let attr: FlatAttrKey = (
                sh.normal_oct,
                sh.tangent_packed,
                vec2_bits(sh.uv),
                sh.color,
                pick,
            );
            let mut s = [0usize; 3];
            for (dst, pos) in s.iter_mut().zip([v0.position, v1.position, v2.position]) {
                let pk = vec3_bits(pos);
                *dst = match scratch.slots_vec.iter().position(|slot| slot.pk == pk) {
                    Some(si) => si,
                    None => {
                        let vid = positions.len() as u16;
                        positions.push(pos);
                        shade.push(PbrShadeAttrsGpu::default());
                        if has_varying_picks {
                            picks.push([0, 0]);
                        }
                        let si = scratch.slots_vec.len();
                        scratch.slots_vec.push(PosSlot {
                            pk,
                            base_vid: vid,
                            assigned: None,
                            extra_head: NONE_EXTRA,
                        });
                        si
                    }
                };
            }
            if let Some(entry) = unique_attrs.iter_mut().find(|e| e.attr == attr) {
                entry
                    .shared_corners
                    .retain(|c| *c == s[0] || *c == s[1] || *c == s[2]);
            } else {
                unique_attrs.push(FlatGroup {
                    attr,
                    shade: sh,
                    pick,
                    shared_corners: s.to_vec(),
                });
            }
        }
        let n_slots = scratch.slots_vec.len();
        let mut match_slot: Vec<Option<usize>> = vec![None; n_slots];
        fn try_kuhn(
            gi: usize,
            groups: &[FlatGroup],
            match_slot: &mut [Option<usize>],
            visited: &mut [bool],
        ) -> bool {
            let Some(group) = groups.get(gi) else {
                return false;
            };
            for &si in &group.shared_corners {
                if visited.get(si).copied().unwrap_or(true) {
                    continue;
                }
                if let Some(v) = visited.get_mut(si) {
                    *v = true;
                }
                let prev = match_slot.get(si).copied().flatten();
                if prev.is_none()
                    || prev.is_some_and(|owner| try_kuhn(owner, groups, match_slot, visited))
                {
                    if let Some(slot) = match_slot.get_mut(si) {
                        *slot = Some(gi);
                    }
                    return true;
                }
            }
            false
        }
        for gi in 0..unique_attrs.len() {
            let mut visited = vec![false; n_slots];
            let _ = try_kuhn(gi, &unique_attrs, &mut match_slot, &mut visited);
        }
        for (si, owner) in match_slot.into_iter().enumerate() {
            if let Some(gi) = owner
                && let Some(group) = unique_attrs.get(gi)
                && let Some(slot) = scratch.slots_vec.get_mut(si)
            {
                slot.assigned = Some(group.attr);
                let vid = slot.base_vid as usize;
                if let Some(dst) = shade.get_mut(vid) {
                    *dst = group.shade;
                }
                if has_varying_picks && let Some(dst) = picks.get_mut(vid) {
                    *dst = group.pick;
                }
            }
        }
    }

    for &t in tri_order {
        let Some([i0, i1, i2]) = tri_indices_of(mesh, t as usize) else {
            continue;
        };
        let (Some(v0), Some(v1), Some(v2)) = (
            mesh.vertices.get(i0),
            mesh.vertices.get(i1),
            mesh.vertices.get(i2),
        ) else {
            continue;
        };
        let sh = pack_shade_attrs(v0);
        let pick = if has_varying_picks {
            mesh.pick_ids.get(i0).copied().unwrap_or([0, 0])
        } else {
            [0, 0]
        };
        let attr: FlatAttrKey = (
            sh.normal_oct,
            sh.tangent_packed,
            vec2_bits(sh.uv),
            sh.color,
            pick,
        );

        let mut slot_indices = [0usize; 3];
        for (dst, pos) in slot_indices
            .iter_mut()
            .zip([v0.position, v1.position, v2.position])
        {
            let pk = vec3_bits(pos);
            *dst = if use_linear {
                match scratch.slots_vec.iter().position(|s| s.pk == pk) {
                    Some(si) => si,
                    None => {
                        let vid = positions.len() as u16;
                        positions.push(pos);
                        shade.push(PbrShadeAttrsGpu::default());
                        if has_varying_picks {
                            picks.push([0, 0]);
                        }
                        let si = scratch.slots_vec.len();
                        scratch.slots_vec.push(PosSlot {
                            pk,
                            base_vid: vid,
                            assigned: None,
                            extra_head: NONE_EXTRA,
                        });
                        si
                    }
                }
            } else {
                scratch.find_or_insert_pos(pk, |slots_vec| {
                    let vid = positions.len() as u16;
                    positions.push(pos);
                    shade.push(PbrShadeAttrsGpu::default());
                    if has_varying_picks {
                        picks.push([0, 0]);
                    }
                    let si = slots_vec.len();
                    slots_vec.push(PosSlot {
                        pk,
                        base_vid: vid,
                        assigned: None,
                        extra_head: NONE_EXTRA,
                    });
                    si
                })
            };
        }

        // Try matching an already-assigned corner, then an unassigned corner, else extra provoking vert.
        let mut chosen: Option<(usize, u16)> = None;
        for (k, &si) in slot_indices.iter().enumerate() {
            if let Some(slot) = scratch.slots_vec.get(si)
                && slot.assigned == Some(attr)
            {
                chosen = Some((k, slot.base_vid));
                break;
            }
        }
        if chosen.is_none() {
            for (k, &si) in slot_indices.iter().enumerate() {
                if let Some(slot) = scratch.slots_vec.get_mut(si)
                    && slot.assigned.is_none()
                {
                    slot.assigned = Some(attr);
                    let vid = slot.base_vid;
                    if let Some(dst) = shade.get_mut(vid as usize) {
                        *dst = sh;
                    }
                    if has_varying_picks && let Some(dst) = picks.get_mut(vid as usize) {
                        *dst = pick;
                    }
                    chosen = Some((k, vid));
                    break;
                }
            }
        }
        if chosen.is_none() {
            'search_extras: for (k, &si) in slot_indices.iter().enumerate() {
                let mut cur = scratch
                    .slots_vec
                    .get(si)
                    .map_or(NONE_EXTRA, |s| s.extra_head);
                while cur != NONE_EXTRA {
                    let Some(&(extra_attr, extra_vid, next)) = scratch.extras.get(cur as usize)
                    else {
                        break;
                    };
                    if extra_attr == attr {
                        chosen = Some((k, extra_vid));
                        break 'search_extras;
                    }
                    cur = next;
                }
            }
        }

        let (prov_k, prov_vid) = match chosen {
            Some(pair) => pair,
            None => {
                let si = slot_indices[0];
                let vid = positions.len() as u16;
                positions.push(v0.position);
                shade.push(sh);
                if has_varying_picks {
                    picks.push(pick);
                }
                let prev_head = scratch
                    .slots_vec
                    .get(si)
                    .map_or(NONE_EXTRA, |s| s.extra_head);
                let new_node = scratch.extras.len() as u32;
                scratch.extras.push((attr, vid, prev_head));
                if let Some(slot) = scratch.slots_vec.get_mut(si) {
                    slot.extra_head = new_node;
                }
                (0, vid)
            }
        };

        let base_vids = [
            scratch
                .slots_vec
                .get(slot_indices[0])
                .map_or(0, |s| s.base_vid),
            scratch
                .slots_vec
                .get(slot_indices[1])
                .map_or(0, |s| s.base_vid),
            scratch
                .slots_vec
                .get(slot_indices[2])
                .map_or(0, |s| s.base_vid),
        ];
        // Rotate triangle indices cyclically (preserving CCW winding!) so `prov_vid` lands on `corner`.
        let rot = match prov_k {
            0 => [prov_vid, base_vids[1], base_vids[2]],
            1 => [prov_vid, base_vids[2], base_vids[0]],
            _ => [prov_vid, base_vids[0], base_vids[1]],
        };
        match corner {
            ProvokingCorner::First => indices.extend_from_slice(&rot),
            ProvokingCorner::Last => indices.extend_from_slice(&[rot[1], rot[2], rot[0]]),
        }
    }

    let clusters = build_block_clusters(&positions, &indices, &mut scratch.cluster_pos);
    PbrPackedBlock {
        positions,
        shade,
        picks,
        indices,
        flat: true,
        clusters,
    }
}

fn pack_block_smooth(
    mesh: &PbrMesh,
    tri_order: &[u32],
    has_varying_picks: bool,
    scratch: &mut PbrPackScratch,
) -> PbrPackedBlock {
    let corner_count = tri_order.len().saturating_mul(3);
    scratch.reset_exact_table(corner_count);

    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(tri_order.len());
    let mut shade: Vec<PbrShadeAttrsGpu> = Vec::with_capacity(tri_order.len());
    let mut picks: Vec<[u32; 2]> = if has_varying_picks {
        Vec::with_capacity(tri_order.len())
    } else {
        Vec::new()
    };
    let mut indices: Vec<u16> = Vec::with_capacity(corner_count);

    for &t in tri_order {
        let Some([i0, i1, i2]) = tri_indices_of(mesh, t as usize) else {
            continue;
        };
        for vi in [i0, i1, i2] {
            let Some(v) = mesh.vertices.get(vi) else {
                continue;
            };
            let sh = pack_shade_attrs(v);
            let pick = if has_varying_picks {
                mesh.pick_ids.get(vi).copied().unwrap_or([0, 0])
            } else {
                [0, 0]
            };
            let key: ExactKey = (
                vec3_bits(v.position),
                (
                    sh.normal_oct,
                    sh.tangent_packed,
                    vec2_bits(sh.uv),
                    sh.color,
                    pick,
                ),
            );
            let vid = scratch.find_or_insert_exact(key, || {
                let id = positions.len() as u16;
                positions.push(v.position);
                shade.push(sh);
                if has_varying_picks {
                    picks.push(pick);
                }
                id
            });
            indices.push(vid);
        }
    }

    let clusters = build_block_clusters(&positions, &indices, &mut scratch.cluster_pos);
    PbrPackedBlock {
        positions,
        shade,
        picks,
        indices,
        flat: false,
        clusters,
    }
}

fn build_block_clusters(
    positions: &[[f32; 3]],
    indices: &[u16],
    cluster_pos_scratch: &mut Vec<[f32; 3]>,
) -> Vec<ClusterInfo> {
    let cluster_indices = CLUSTER_TRIS * 3;
    let count = indices.len().div_ceil(cluster_indices);
    let mut clusters = Vec::with_capacity(count);
    for (ci, chunk) in indices.chunks(cluster_indices).enumerate() {
        cluster_pos_scratch.clear();
        cluster_pos_scratch.reserve(chunk.len());
        for &idx in chunk {
            let p = positions.get(idx as usize).copied().unwrap_or([0.0; 3]);
            cluster_pos_scratch.push(p);
        }
        let start = (ci.saturating_mul(cluster_indices)) as u32;
        clusters.push(compute_cluster_info_by(start, cluster_pos_scratch, |p| *p));
    }
    clusters
}

/// Spatially clusters `mesh` into 128-triangle clusters, splits into cache-hot `u16`-indexed
/// blocks (`<= 16,384` tris each), applies bit-exact flat provoking-vertex deduplication where
/// eligible and smooth exact-record deduplication otherwise, and compacts uniform pick IDs.
pub(crate) fn pack_pbr_mesh(
    mesh: &PbrMesh,
    flat_support: Option<FlatSupport>,
    scratch: &mut PbrPackScratch,
) -> PbrPackedMesh {
    pack_pbr_mesh_inner(mesh, flat_support, scratch, true)
}

/// Serial variant of [`pack_pbr_mesh`] used when callers already parallelize across meshes.
#[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
pub(crate) fn pack_pbr_mesh_serial(
    mesh: &PbrMesh,
    flat_support: Option<FlatSupport>,
    scratch: &mut PbrPackScratch,
) -> PbrPackedMesh {
    pack_pbr_mesh_inner(mesh, flat_support, scratch, false)
}

fn pack_pbr_mesh_inner(
    mesh: &PbrMesh,
    flat_support: Option<FlatSupport>,
    scratch: &mut PbrPackScratch,
    #[cfg_attr(
        not(all(feature = "threaded", not(target_arch = "wasm32"))),
        allow(unused_variables)
    )]
    allow_parallel: bool,
) -> PbrPackedMesh {
    let raw_tris = if !mesh.indices.is_empty() {
        mesh.indices.len() / 3
    } else {
        mesh.vertices.len() / 3
    };
    if raw_tris == 0 || mesh.vertices.is_empty() {
        return PbrPackedMesh {
            blocks: Vec::new(),
            uniform_pick_id: None,
            has_picks: false,
            has_varying_picks: false,
            total_triangles: 0,
            flat_triangles: 0,
            gpu_vertices: 0,
        };
    }

    let has_picks = !mesh.pick_ids.is_empty() && mesh.pick_ids.len() == mesh.vertices.len();
    let uniform_pick_id = if has_picks {
        let first = mesh.pick_ids.first().copied().unwrap_or([0, 0]);
        mesh.pick_ids.iter().all(|&p| p == first).then_some(first)
    } else {
        None
    };
    let has_varying_picks = has_picks && uniform_pick_id.is_none();

    // Build deterministic triangle order: 30-bit Morton Z-order when large enough to cluster.
    let mut tri_order: Vec<u32> = Vec::with_capacity(raw_tris);
    if raw_tris >= MIN_CLUSTER_TRIS {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        let mut all_finite = true;
        for v in &mesh.vertices {
            let p = v.position;
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                all_finite = false;
                break;
            }
            min_x = min_x.min(p[0]);
            min_y = min_y.min(p[1]);
            min_z = min_z.min(p[2]);
            max_x = max_x.max(p[0]);
            max_y = max_y.max(p[1]);
            max_z = max_z.max(p[2]);
        }
        let bounds = if all_finite && min_x <= max_x {
            Bounds3::from_corners(
                Vec3::new(f64::from(min_x), f64::from(min_y), f64::from(min_z)),
                Vec3::new(f64::from(max_x), f64::from(max_y), f64::from(max_z)),
            )
        } else {
            Bounds3::EMPTY
        };
        if all_finite && !bounds.is_empty() {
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
            let mut keyed: Vec<(u32, u32)> = Vec::with_capacity(raw_tris);
            for t in 0..raw_tris {
                let Some([i0, i1, i2]) = tri_indices_of(mesh, t) else {
                    continue;
                };
                let (Some(v0), Some(v1), Some(v2)) = (
                    mesh.vertices.get(i0),
                    mesh.vertices.get(i1),
                    mesh.vertices.get(i2),
                ) else {
                    continue;
                };
                let cx = (f64::from(v0.position[0])
                    + f64::from(v1.position[0])
                    + f64::from(v2.position[0]))
                    * (1.0 / 3.0);
                let cy = (f64::from(v0.position[1])
                    + f64::from(v1.position[1])
                    + f64::from(v2.position[1]))
                    * (1.0 / 3.0);
                let cz = (f64::from(v0.position[2])
                    + f64::from(v1.position[2])
                    + f64::from(v2.position[2]))
                    * (1.0 / 3.0);
                let code = morton30(
                    quantize_10(cx, bounds.min.x, inv_x),
                    quantize_10(cy, bounds.min.y, inv_y),
                    quantize_10(cz, bounds.min.z, inv_z),
                );
                keyed.push((code, t as u32));
            }
            sort_morton30_stable(&mut keyed);
            tri_order.extend(keyed.into_iter().map(|(_, idx)| idx));
        }
    }
    if tri_order.is_empty() {
        for t in 0..raw_tris {
            if tri_indices_of(mesh, t).is_some() {
                tri_order.push(t as u32);
            }
        }
    }

    let block_count = tri_order.len().div_ceil(BLOCK_MAX_TRIS);
    let mut blocks = Vec::with_capacity(block_count);
    let mut total_triangles = 0usize;
    let mut flat_triangles = 0usize;
    let mut gpu_vertices = 0usize;

    let pack_one_block = |chunk: &[u32], local_scratch: &mut PbrPackScratch| -> PbrPackedBlock {
        if let Some(support) = flat_support
            && block_is_flat_eligible(mesh, chunk, has_varying_picks)
        {
            pack_block_provoking(
                mesh,
                chunk,
                has_varying_picks,
                support.corner,
                local_scratch,
            )
        } else {
            pack_block_smooth(mesh, chunk, has_varying_picks, local_scratch)
        }
    };

    #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
    let packed_blocks: Option<Vec<PbrPackedBlock>> = {
        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(block_count);
        if allow_parallel && block_count >= 2 && workers > 1 {
            let chunks: Vec<&[u32]> = tri_order.chunks(BLOCK_MAX_TRIS).collect();
            let slots: Vec<std::sync::Mutex<Option<PbrPackedBlock>>> = (0..chunks.len())
                .map(|_| std::sync::Mutex::new(None))
                .collect();
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            let run_worker = || {
                let mut local_scratch = PbrPackScratch::default();
                loop {
                    let bi = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&chunk) = chunks.get(bi) else {
                        break;
                    };
                    let block = pack_one_block(chunk, &mut local_scratch);
                    if let Some(slot) = slots.get(bi)
                        && let Ok(mut guard) = slot.lock()
                    {
                        *guard = Some(block);
                    }
                }
            };
            std::thread::scope(|scope| {
                // Spawn `workers - 1` helpers and participate on the calling thread too.
                for _ in 1..workers {
                    let _ = std::thread::Builder::new().spawn_scoped(scope, run_worker);
                }
                run_worker();
            });
            Some(
                slots
                    .into_iter()
                    .filter_map(|m| m.into_inner().ok().flatten())
                    .collect(),
            )
        } else {
            None
        }
    };
    #[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
    let packed_blocks: Option<Vec<PbrPackedBlock>> = None;

    if let Some(done_blocks) = packed_blocks {
        for block in done_blocks {
            let tris = block.indices.len() / 3;
            total_triangles = total_triangles.saturating_add(tris);
            if block.flat {
                flat_triangles = flat_triangles.saturating_add(tris);
            }
            gpu_vertices = gpu_vertices.saturating_add(block.positions.len());
            if tris > 0 {
                blocks.push(block);
            }
        }
    } else {
        for chunk in tri_order.chunks(BLOCK_MAX_TRIS) {
            let block = pack_one_block(chunk, scratch);
            let tris = block.indices.len() / 3;
            total_triangles = total_triangles.saturating_add(tris);
            if block.flat {
                flat_triangles = flat_triangles.saturating_add(tris);
            }
            gpu_vertices = gpu_vertices.saturating_add(block.positions.len());
            if tris > 0 {
                blocks.push(block);
            }
        }
    }

    PbrPackedMesh {
        blocks,
        uniform_pick_id,
        has_picks,
        has_varying_picks,
        total_triangles,
        flat_triangles,
        gpu_vertices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iletki_core::PickId;

    fn decode_oct_normal_cpu(q: [i16; 2]) -> [f32; 3] {
        let ex = (f32::from(q[0]) / 32767.0).clamp(-1.0, 1.0);
        let ey = (f32::from(q[1]) / 32767.0).clamp(-1.0, 1.0);
        let mut vx = ex;
        let mut vy = ey;
        let vz = 1.0 - ex.abs() - ey.abs();
        let t = (-vz).max(0.0);
        vx += if vx >= 0.0 { -t } else { t };
        vy += if vy >= 0.0 { -t } else { t };
        let len = (vx * vx + vy * vy + vz * vz).sqrt();
        [vx / len, vy / len, vz / len]
    }

    fn decode_oct_tangent_cpu(packed: u32) -> [f32; 4] {
        let sign = if (packed & 1) != 0 { -1.0 } else { 1.0 };
        let ex = (((packed & 0xffff) >> 1) as f32 / 16383.0 - 1.0).clamp(-1.0, 1.0);
        let ey = ((packed >> 16) as f32 / 32767.0 - 1.0).clamp(-1.0, 1.0);
        let mut vx = ex;
        let mut vy = ey;
        let vz = 1.0 - ex.abs() - ey.abs();
        let t = (-vz).max(0.0);
        vx += if vx >= 0.0 { -t } else { t };
        vy += if vy >= 0.0 { -t } else { t };
        let len = (vx * vx + vy * vy + vz * vz).sqrt();
        [vx / len, vy / len, vz / len, sign]
    }

    #[test]
    fn gpu_vertex_streams_total_32_bytes_and_octahedral_roundtrip_is_high_precision() {
        assert_eq!(size_of::<[f32; 3]>() + size_of::<PbrShadeAttrsGpu>(), 32);

        // All 6 cardinal axes must round-trip exactly.
        let cardinals = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for n in cardinals {
            let dec = decode_oct_normal_cpu(encode_oct_normal(n));
            let err = ((dec[0] - n[0]).powi(2) + (dec[1] - n[1]).powi(2) + (dec[2] - n[2]).powi(2))
                .sqrt();
            assert!(err < 1e-6, "cardinal {n:?} decoded to {dec:?} (err={err})");
            for sign in [1.0, -1.0] {
                let dt = decode_oct_tangent_cpu(encode_oct_tangent([n[0], n[1], n[2], sign]));
                let terr =
                    ((dt[0] - n[0]).powi(2) + (dt[1] - n[1]).powi(2) + (dt[2] - n[2]).powi(2))
                        .sqrt();
                assert!(terr < 1e-6 && dt[3].total_cmp(&sign).is_eq());
            }
        }

        // Dense spherical grid check (< 0.0002 max vector error).
        let mut max_n_err = 0.0_f32;
        let mut max_t_err = 0.0_f32;
        for i in 0..=64 {
            let phi = std::f32::consts::PI * (i as f32) / 64.0;
            for j in 0..64 {
                let theta = std::f32::consts::TAU * (j as f32) / 64.0;
                let n = [phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos()];
                let dn = decode_oct_normal_cpu(encode_oct_normal(n));
                let ne = ((dn[0] - n[0]).powi(2) + (dn[1] - n[1]).powi(2) + (dn[2] - n[2]).powi(2))
                    .sqrt();
                max_n_err = max_n_err.max(ne);

                let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                let dt = decode_oct_tangent_cpu(encode_oct_tangent([n[0], n[1], n[2], sign]));
                assert_eq!(dt[3], sign);
                let te = ((dt[0] - n[0]).powi(2) + (dt[1] - n[1]).powi(2) + (dt[2] - n[2]).powi(2))
                    .sqrt();
                max_t_err = max_t_err.max(te);
            }
        }
        assert!(max_n_err < 1.5e-4, "max normal oct error {max_n_err}");
        assert!(max_t_err < 2.5e-4, "max tangent oct error {max_t_err}");

        // Hostile NaN/Inf/zero inputs never panic.
        let _ = encode_oct_normal([f32::NAN, f32::INFINITY, 0.0]);
        let _ = encode_oct_tangent([0.0, 0.0, 0.0, f32::NAN]);
    }

    #[test]
    fn flat_untextured_box_packs_to_exact_8_provoking_vertices_while_uv_box_stays_smooth() {
        let mut flat_box = PbrMesh::at_origin(Vec3::ZERO);
        flat_box.push_box(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0), PickId::new(1, 7, 0));
        // Zero UVs and unify tangents to simulate flat untextured BIM geometry.
        for v in &mut flat_box.vertices {
            v.uv = [0.0, 0.0];
            v.tangent = [1.0, 0.0, 0.0, 1.0];
        }
        let mut scratch = PbrPackScratch::default();
        let support = FlatSupport {
            corner: ProvokingCorner::First,
            use_either: false,
        };
        let packed = pack_pbr_mesh(&flat_box, Some(support), &mut scratch);
        assert_eq!(packed.total_triangles, 12);
        assert_eq!(packed.flat_triangles, 12);
        assert_eq!(packed.gpu_vertices, 8);
        assert_eq!(
            packed.uniform_pick_id,
            Some(PickId::new(1, 7, 0).to_rg32u())
        );
        assert!(!packed.has_varying_picks);

        // Textured box with varying UVs must stay smooth (24 vertices, 0 flat triangles).
        let mut uv_box = PbrMesh::at_origin(Vec3::ZERO);
        uv_box.push_box(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0), PickId::new(1, 8, 0));
        let packed_uv = pack_pbr_mesh(&uv_box, Some(support), &mut scratch);
        assert_eq!(packed_uv.total_triangles, 12);
        assert_eq!(packed_uv.flat_triangles, 0);
        assert_eq!(packed_uv.gpu_vertices, 24);
    }
}
