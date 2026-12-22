//! Clean-room provoking-vertex and exact-record mesh indexing for `iletki-3d`.
//!
//! Flat-shaded chunks store face normal, color and 64-bit pick ID on each triangle's provoking
//! corner and deduplicate shared positions per chunk. Smooth chunks fall back to exact-record
//! indexing when vertex reuse is substantial, or remain unindexed otherwise.

use crate::Vertex3D;

pub(crate) use iletki_wgpu::provoking::{
    FlatSupport, ProvokingCorner, adapt_flat_sampling, detect_flat_support_with_cache,
};

/// Transforms inter-stage color output structs in `mesh3d` WGSL to use flat normal and color
/// interpolation without touching vertex shader inputs (`VertIn`).
pub(crate) fn make_flat_color_wgsl(wgsl: &str, use_either: bool) -> String {
    let interp = if use_either {
        "@interpolate(flat, either)"
    } else {
        "@interpolate(flat)"
    };
    // Normalize CRLF checkouts (Windows `core.autocrlf=true`) before matching multi-line struct fields.
    let adapted = adapt_flat_sampling(wgsl, use_either).replace("\r\n", "\n");
    adapted
        .replace(
            "@location(0) pos_rel: vec3<f32>,\n    @location(1) normal: vec3<f32>,\n    @location(2) color: vec4<f32>,",
            &format!(
                "@location(0) pos_rel: vec3<f32>,\n    @location(1) {interp} normal: vec3<f32>,\n    @location(2) {interp} color: vec4<f32>,"
            ),
        )
        .replace(
            "@location(0) @interpolate(perspective, sample) pos_rel: vec3<f32>,\n    @location(1) normal: vec3<f32>,\n    @location(2) color: vec4<f32>,",
            &format!(
                "@location(0) @interpolate(perspective, sample) pos_rel: vec3<f32>,\n    @location(1) {interp} normal: vec3<f32>,\n    @location(2) {interp} color: vec4<f32>,"
            ),
        )
}

type PosKey = [u32; 3];
type AttrKey = ([u32; 3], [u8; 4], [u32; 2]);
type ExactKey = (PosKey, [u32; 3], [u8; 4], [u32; 2]);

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
fn hash_pos(k: PosKey) -> usize {
    let mut h = u64::from(k[0]).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ u64::from(k[1])).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ u64::from(k[2])).wrapping_mul(0x94d0_49bb_1331_11eb);
    (h ^ (h >> 31)) as usize
}

#[inline]
fn hash_exact(k: ExactKey) -> usize {
    let (p, n, c, pid) = k;
    let mut h = u64::from(p[0]).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ u64::from(p[1])).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ u64::from(p[2])).wrapping_mul(0x94d0_49bb_1331_11eb);
    h = (h ^ u64::from(n[0])).wrapping_mul(0x517c_c1b7_2722_0a95);
    h = (h ^ u64::from(n[1])).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ u64::from(n[2])).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ u64::from(u32::from_ne_bytes(c))).wrapping_mul(0x94d0_49bb_1331_11eb);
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
    vid: u32,
}

#[derive(Clone, Copy)]
struct PosSlot {
    pk: PosKey,
    base_vid: u32,
    assigned: Option<AttrKey>,
    extra_head: u32,
}

const NONE_EXTRA: u32 = u32::MAX;
// Avoid hash probing on tiny meshes (boxes, plates, beams).
const LINEAR_DEDUP_MAX_VERTS: usize = 128;

/// Reusable scratch allocations for per-chunk indexing with O(1) generation-stamped clears.
#[derive(Default)]
pub(crate) struct DedupScratch {
    pos_table: Vec<PosBucket>,
    pos_mask: usize,
    pos_stamp: u32,
    exact_table: Vec<ExactBucket>,
    exact_mask: usize,
    exact_stamp: u32,
    slots_vec: Vec<PosSlot>,
    extras: Vec<(AttrKey, u32, u32)>,
    pub(crate) vertices: Vec<Vertex3D>,
    pub(crate) picks: Vec<[u32; 2]>,
    pub(crate) indices: Vec<u32>,
}

impl DedupScratch {
    /// Frees the output buffers, keeping the hash tables.
    pub(crate) fn release_outputs(&mut self) {
        self.vertices = Vec::new();
        self.picks = Vec::new();
        self.indices = Vec::new();
    }

    fn reset_pos_table(&mut self, max_keys: usize) {
        // Keep active probes inside the smallest power-of-two prefix so medium chunks stay L1/L2-hot.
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
        make_slot: impl FnOnce(&mut Vec<Vertex3D>, &mut Vec<[u32; 2]>, &mut Vec<PosSlot>) -> usize,
    ) -> usize {
        let mask = self.pos_mask;
        let stamp = self.pos_stamp;
        let mut idx = hash_pos(pk) & mask;
        loop {
            let Some(bucket) = self.pos_table.get(idx) else {
                return 0;
            };
            if bucket.stamp != stamp {
                let si = make_slot(&mut self.vertices, &mut self.picks, &mut self.slots_vec);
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
    fn find_or_insert_exact(
        &mut self,
        key: ExactKey,
        make_vert: impl FnOnce(&mut Vec<Vertex3D>, &mut Vec<[u32; 2]>) -> u32,
    ) -> u32 {
        let mask = self.exact_mask;
        let stamp = self.exact_stamp;
        let mut idx = hash_exact(key) & mask;
        loop {
            let Some(bucket) = self.exact_table.get(idx) else {
                return 0;
            };
            if bucket.stamp != stamp {
                let vid = make_vert(&mut self.vertices, &mut self.picks);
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

/// Fast O(1) hint checking only the first triangle for upload-budget estimation.
pub(crate) fn first_triangle_is_flat(vertices: &[Vertex3D], picks: Option<&[[u32; 2]]>) -> bool {
    let Some([v0, v1, v2]) = vertices.first_chunk::<3>() else {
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
    if let Some(picks) = picks {
        let Some([p0, p1, p2]) = picks.first_chunk::<3>() else {
            return false;
        };
        if p1 != p0 || p2 != p0 {
            return false;
        }
    }
    true
}

/// Single-pass mesh vertex analysis combining bounds coverage, alpha translucency check, and
/// flat-triangle eligibility so upload workers touch vertex memory once instead of three times.
pub(crate) fn analyze_vertices_single_pass(
    bounds: iletki_core::Bounds3,
    vertices: &[Vertex3D],
    picks: Option<&[[u32; 2]]>,
    palette_translucent: Option<bool>,
    check_flat: bool,
) -> (bool, bool, bool) {
    let bounds_empty = bounds.is_empty();
    let (min, max) = if bounds_empty {
        ([0.0f32; 3], [0.0f32; 3])
    } else {
        (bounds.min.to_f32(), bounds.max.to_f32())
    };
    let mut face_bounds = !bounds_empty;
    let check_alpha = palette_translucent.is_none();
    let mut has_translucent = palette_translucent.unwrap_or(false);
    let mut flat_eligible = check_flat
        && !vertices.is_empty()
        && vertices.len().is_multiple_of(3)
        && picks.is_none_or(|p| p.len() == vertices.len());

    #[inline]
    fn in_bounds(p: [f32; 3], min: [f32; 3], max: [f32; 3]) -> bool {
        p[0] >= min[0]
            && p[0] <= max[0]
            && p[1] >= min[1]
            && p[1] <= max[1]
            && p[2] >= min[2]
            && p[2] <= max[2]
    }

    if vertices.len().is_multiple_of(3) {
        let (v_tris, _) = vertices.as_chunks::<3>();
        if let Some(picks) = picks.filter(|p| p.len() == vertices.len()) {
            let (p_tris, _) = picks.as_chunks::<3>();
            for ([v0, v1, v2], [p0, p1, p2]) in v_tris.iter().zip(p_tris) {
                if face_bounds
                    && (!in_bounds(v0.position, min, max)
                        || !in_bounds(v1.position, min, max)
                        || !in_bounds(v2.position, min, max))
                {
                    face_bounds = false;
                }
                if check_alpha
                    && !has_translucent
                    && (v0.color[3] < 255 || v1.color[3] < 255 || v2.color[3] < 255)
                {
                    has_translucent = true;
                }
                if flat_eligible {
                    let n0 = vec3_bits(v0.normal);
                    if vec3_bits(v1.normal) != n0
                        || vec3_bits(v2.normal) != n0
                        || v1.color != v0.color
                        || v2.color != v0.color
                        || p1 != p0
                        || p2 != p0
                    {
                        flat_eligible = false;
                    }
                }
                if !face_bounds && (!check_alpha || has_translucent) && !flat_eligible {
                    break;
                }
            }
        } else {
            for [v0, v1, v2] in v_tris {
                if face_bounds
                    && (!in_bounds(v0.position, min, max)
                        || !in_bounds(v1.position, min, max)
                        || !in_bounds(v2.position, min, max))
                {
                    face_bounds = false;
                }
                if check_alpha
                    && !has_translucent
                    && (v0.color[3] < 255 || v1.color[3] < 255 || v2.color[3] < 255)
                {
                    has_translucent = true;
                }
                if flat_eligible {
                    let n0 = vec3_bits(v0.normal);
                    if vec3_bits(v1.normal) != n0
                        || vec3_bits(v2.normal) != n0
                        || v1.color != v0.color
                        || v2.color != v0.color
                    {
                        flat_eligible = false;
                    }
                }
                if !face_bounds && (!check_alpha || has_translucent) && !flat_eligible {
                    break;
                }
            }
        }
    } else {
        for v in vertices {
            if face_bounds && !in_bounds(v.position, min, max) {
                face_bounds = false;
            }
            if check_alpha && !has_translucent && v.color[3] < 255 {
                has_translucent = true;
            }
            if !face_bounds && (!check_alpha || has_translucent) {
                break;
            }
        }
    }

    (face_bounds, has_translucent, flat_eligible)
}

/// Returns `true` iff every triangle in `vertices` has bit-identical normal, color and pick ID
/// across all three corners.
pub(crate) fn is_flat_eligible(vertices: &[Vertex3D], picks: Option<&[[u32; 2]]>) -> bool {
    if vertices.is_empty() || !vertices.len().is_multiple_of(3) {
        return false;
    }
    if let Some(picks) = picks {
        if picks.len() != vertices.len() {
            return false;
        }
        let (v_tris, _) = vertices.as_chunks::<3>();
        let (p_tris, _) = picks.as_chunks::<3>();
        v_tris
            .iter()
            .zip(p_tris)
            .all(|([v0, v1, v2], [p0, p1, p2])| {
                let n0 = vec3_bits(v0.normal);
                vec3_bits(v1.normal) == n0
                    && vec3_bits(v2.normal) == n0
                    && v1.color == v0.color
                    && v2.color == v0.color
                    && p1 == p0
                    && p2 == p0
            })
    } else {
        let (v_tris, _) = vertices.as_chunks::<3>();
        v_tris.iter().all(|[v0, v1, v2]| {
            let n0 = vec3_bits(v0.normal);
            vec3_bits(v1.normal) == n0
                && vec3_bits(v2.normal) == n0
                && v1.color == v0.color
                && v2.color == v0.color
        })
    }
}

/// Builds provoking-vertex indexed geometry in `scratch` for a verified flat-eligible chunk.
///
/// Returns `true` iff the resulting indexed geometry is strictly smaller than unindexed storage.
pub(crate) fn build_provoking_indexed(
    vertices: &[Vertex3D],
    picks: Option<&[[u32; 2]]>,
    corner: ProvokingCorner,
    scratch: &mut DedupScratch,
) -> bool {
    let use_linear = vertices.len() <= LINEAR_DEDUP_MAX_VERTS;
    if !use_linear {
        // Upper bound on unique positions is vertices.len().
        scratch.reset_pos_table(vertices.len());
    }
    scratch.slots_vec.clear();
    scratch.extras.clear();
    scratch.vertices.clear();
    scratch.picks.clear();
    scratch.indices.clear();

    let has_picks = picks.is_some();
    scratch.indices.reserve(vertices.len());
    let (v_tris, _) = vertices.as_chunks::<3>();

    // For small flat prototypes (e.g. boxes, bolts, beams), pre-match each flat face group
    // (same AttrKey across all its triangles) to a unique shared corner via bipartite augmenting
    // paths so a 12-triangle box packs into the exact 8-vertex minimum instead of 10 vertices.
    if use_linear && v_tris.len() <= 64 {
        struct FlatGroup {
            attr: AttrKey,
            normal: [f32; 3],
            color: [u8; 4],
            pick_id: [u32; 2],
            shared_corners: Vec<usize>,
        }
        let mut unique_attrs: Vec<FlatGroup> = Vec::new();
        for (tri_idx, [v0, v1, v2]) in v_tris.iter().enumerate() {
            let pick_id = picks
                .and_then(|p| p.get(tri_idx * 3).copied())
                .unwrap_or([0, 0]);
            let attr: AttrKey = (vec3_bits(v0.normal), v0.color, pick_id);
            let mut s = [0usize; 3];
            for (dst, pos) in s.iter_mut().zip([v0.position, v1.position, v2.position]) {
                let pk = vec3_bits(pos);
                *dst = match scratch.slots_vec.iter().position(|slot| slot.pk == pk) {
                    Some(si) => si,
                    None => {
                        let vid = scratch.vertices.len() as u32;
                        scratch
                            .vertices
                            .push(Vertex3D::new(pos, [0.0, 0.0, 1.0], [0, 0, 0, 255]));
                        if has_picks {
                            scratch.picks.push([0, 0]);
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
                    normal: v0.normal,
                    color: v0.color,
                    pick_id,
                    shared_corners: vec![s[0], s[1], s[2]],
                });
            }
        }
        let num_slots = scratch.slots_vec.len();
        let mut slot_owner: Vec<Option<usize>> = vec![None; num_slots];
        fn try_kuhn(
            a_idx: usize,
            groups: &[FlatGroup],
            visited: &mut [bool],
            slot_owner: &mut [Option<usize>],
        ) -> bool {
            let Some(group) = groups.get(a_idx) else {
                return false;
            };
            for &si in &group.shared_corners {
                let Some(vis) = visited.get_mut(si) else {
                    continue;
                };
                if *vis {
                    continue;
                }
                *vis = true;
                let owner = slot_owner.get(si).copied().flatten();
                if owner.is_none()
                    || owner.is_some_and(|prev| try_kuhn(prev, groups, visited, slot_owner))
                {
                    if let Some(dst) = slot_owner.get_mut(si) {
                        *dst = Some(a_idx);
                    }
                    return true;
                }
            }
            false
        }
        let mut visited = vec![false; num_slots];
        for a_idx in 0..unique_attrs.len() {
            visited.fill(false);
            let _ = try_kuhn(a_idx, &unique_attrs, &mut visited, &mut slot_owner);
        }
        for (si, owner) in slot_owner.into_iter().enumerate() {
            if let Some(a_idx) = owner
                && let Some(group) = unique_attrs.get(a_idx)
                && let Some(slot) = scratch.slots_vec.get_mut(si)
            {
                let vid = slot.base_vid;
                if let Some(vert) = scratch.vertices.get_mut(vid as usize) {
                    vert.normal = group.normal;
                    vert.color = group.color;
                }
                if has_picks && let Some(pid) = scratch.picks.get_mut(vid as usize) {
                    *pid = group.pick_id;
                }
                slot.assigned = Some(group.attr);
            }
        }
    }

    for (tri_idx, [v0, v1, v2]) in v_tris.iter().enumerate() {
        let pick_id = picks
            .and_then(|p| p.get(tri_idx * 3).copied())
            .unwrap_or([0, 0]);
        let normal = v0.normal;
        let color = v0.color;
        let attr: AttrKey = (vec3_bits(normal), color, pick_id);
        let positions = [v0.position, v1.position, v2.position];

        let mut slot_indices = [0usize; 3];
        for (dst, pos) in slot_indices.iter_mut().zip(positions) {
            let pk = vec3_bits(pos);
            *dst = if use_linear {
                match scratch.slots_vec.iter().position(|slot| slot.pk == pk) {
                    Some(si) => si,
                    None => {
                        let vid = scratch.vertices.len() as u32;
                        scratch
                            .vertices
                            .push(Vertex3D::new(pos, [0.0, 0.0, 1.0], [0, 0, 0, 255]));
                        if has_picks {
                            scratch.picks.push([0, 0]);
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
                scratch.find_or_insert_pos(pk, |verts, pids, slots| {
                    let vid = verts.len() as u32;
                    verts.push(Vertex3D::new(pos, [0.0, 0.0, 1.0], [0, 0, 0, 255]));
                    if has_picks {
                        pids.push([0, 0]);
                    }
                    let si = slots.len();
                    slots.push(PosSlot {
                        pk,
                        base_vid: vid,
                        assigned: None,
                        extra_head: NONE_EXTRA,
                    });
                    si
                })
            };
        }

        // 1. Prefer an existing (pos, attr) match so unassigned corners remain free.
        let mut chosen: Option<(usize, u32)> = None;
        for (k, &si) in slot_indices.iter().enumerate() {
            let Some(&slot) = scratch.slots_vec.get(si) else {
                continue;
            };
            if slot.assigned == Some(attr) {
                chosen = Some((k, slot.base_vid));
                break;
            }
            let mut cur = slot.extra_head;
            while cur != NONE_EXTRA {
                let Some(&(ea, evid, next)) = scratch.extras.get(cur as usize) else {
                    break;
                };
                if ea == attr {
                    chosen = Some((k, evid));
                    break;
                }
                cur = next;
            }
            if chosen.is_some() {
                break;
            }
        }

        // 2. Otherwise claim an unassigned base vertex at one of the three corners.
        if chosen.is_none() {
            for (k, &si) in slot_indices.iter().enumerate() {
                if let Some(slot) = scratch.slots_vec.get_mut(si)
                    && slot.assigned.is_none()
                {
                    let vid = slot.base_vid;
                    if let Some(vert) = scratch.vertices.get_mut(vid as usize) {
                        vert.normal = normal;
                        vert.color = color;
                    }
                    if has_picks && let Some(pid) = scratch.picks.get_mut(vid as usize) {
                        *pid = pick_id;
                    }
                    slot.assigned = Some(attr);
                    chosen = Some((k, vid));
                    break;
                }
            }
        }

        // 3. Otherwise duplicate only corner 0 with this face's attributes.
        let (prov_k, prov_vid) = match chosen {
            Some(c) => c,
            None => {
                let vid = scratch.vertices.len() as u32;
                scratch
                    .vertices
                    .push(Vertex3D::new(positions[0], normal, color));
                if has_picks {
                    scratch.picks.push(pick_id);
                }
                if let Some(slot) = scratch.slots_vec.get_mut(slot_indices[0]) {
                    let new_extra = scratch.extras.len() as u32;
                    scratch.extras.push((attr, vid, slot.extra_head));
                    slot.extra_head = new_extra;
                }
                (0, vid)
            }
        };

        let next_idx = (prov_k + 1) % 3;
        let next2_idx = (prov_k + 2) % 3;
        let v_next = slot_indices
            .get(next_idx)
            .and_then(|&si| scratch.slots_vec.get(si))
            .map_or(prov_vid, |s| s.base_vid);
        let v_next2 = slot_indices
            .get(next2_idx)
            .and_then(|&si| scratch.slots_vec.get(si))
            .map_or(prov_vid, |s| s.base_vid);

        // Cyclic rotation strictly preserves CCW/CW triangle winding.
        match corner {
            ProvokingCorner::First => {
                scratch.indices.push(prov_vid);
                scratch.indices.push(v_next);
                scratch.indices.push(v_next2);
            }
            ProvokingCorner::Last => {
                scratch.indices.push(v_next);
                scratch.indices.push(v_next2);
                scratch.indices.push(prov_vid);
            }
        }
    }

    // Require strict total byte reduction (out_verts * 32 + in_verts * 2 < in_verts * 32).
    scratch.vertices.len().saturating_mul(16) < vertices.len().saturating_mul(15)
}

/// Builds bit-exact deduplicated indexed geometry for smooth-shaded chunks.
///
/// Returns `true` iff deduplication reduces vertex count by at least 25%.
pub(crate) fn build_exact_indexed(
    vertices: &[Vertex3D],
    picks: Option<&[[u32; 2]]>,
    scratch: &mut DedupScratch,
) -> bool {
    if vertices.is_empty() || !vertices.len().is_multiple_of(3) {
        return false;
    }
    scratch.reset_exact_table(vertices.len());
    scratch.vertices.clear();
    scratch.picks.clear();
    scratch.indices.clear();

    let has_picks = picks.is_some();
    scratch.indices.reserve(vertices.len());
    for (idx, v) in vertices.iter().enumerate() {
        let pick_id = picks.and_then(|p| p.get(idx).copied()).unwrap_or([0, 0]);
        let key: ExactKey = (vec3_bits(v.position), vec3_bits(v.normal), v.color, pick_id);
        let vid = scratch.find_or_insert_exact(key, |verts, pids| {
            let id = verts.len() as u32;
            verts.push(*v);
            if has_picks {
                pids.push(pick_id);
            }
            id
        });
        scratch.indices.push(vid);
    }

    scratch.vertices.len().saturating_mul(4) <= vertices.len().saturating_mul(3)
}

/// Slots in the direct-mapped table of [`local_exact_index`]: 16 KiB of `u32`, small enough to
/// stay in L1 while a chunk of any size streams past it.
const LOCAL_SLOTS: usize = 4096;

/// Input vertices after which [`local_exact_index`] stops when the records kept so far exceed
/// 80% of those read, since the 25% bound is then out of reach in practice.
const LOCAL_PROBE_VERTICES: usize = 3 * 65_536;

/// Input vertices per independently indexed segment of [`local_exact_index`] (whole triangles).
/// Fixed, so the result does not depend on how many threads index it.
const LOCAL_SEGMENT_VERTICES: usize = 3 << 18;

/// A segment of [`local_exact_index`]: its first input vertex, its part of the index buffer and
/// the segment-local sources of the records it keeps.
type LocalSegment<'a> = (usize, &'a mut [u32], Vec<u32>);

/// Index buffer and record sources of a chunk indexed by [`local_exact_index`].
#[derive(Debug)]
pub(crate) struct LocalIndex {
    /// One index per input vertex, in input order.
    pub(crate) indices: Vec<u32>,
    /// Input position of each kept record, strictly increasing, with `sources[k] >= k`.
    pub(crate) sources: Vec<u32>,
}

#[inline]
fn local_slot(v: &Vertex3D, pick: [u32; 2]) -> usize {
    let p = v.position.map(f32::to_bits);
    let n = v.normal.map(f32::to_bits);
    let mut h = u64::from(p[0]).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ u64::from(p[1])).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ u64::from(p[2])).wrapping_mul(0x94d0_49bb_1331_11eb);
    h = (h ^ u64::from(n[0]) ^ (u64::from(n[1]) << 32)).wrapping_mul(0x517c_c1b7_2722_0a95);
    h = (h ^ u64::from(n[2]) ^ (u64::from(u32::from_ne_bytes(v.color)) << 32))
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ u64::from(pick[0]) ^ (u64::from(pick[1]) << 32)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    // The top bits of a multiplicative hash depend on every input bit; the low ones do not.
    (h >> (u64::BITS - LOCAL_SLOTS.trailing_zeros())) as usize
}

/// One segment of [`local_exact_index`]: writes segment-local record numbers to `indices` and
/// the segment-local input position of each kept record to `sources`. Returns `false` when it
/// stops early: on the first segment when the probe falls short (raising `stop`), and on any
/// segment once `stop` is raised.
fn local_index_segment(
    vertices: &[Vertex3D],
    picks: Option<&[[u32; 2]]>,
    indices: &mut [u32],
    sources: &mut Vec<u32>,
    first: bool,
    stop: &std::sync::atomic::AtomicBool,
) -> bool {
    use std::sync::atomic::Ordering;
    let pick_at = |i: usize| picks.and_then(|p| p.get(i).copied()).unwrap_or([0, 0]);
    let mut table = [u32::MAX; LOCAL_SLOTS];
    sources.clear();
    for (i, (v, out)) in vertices.iter().zip(indices.iter_mut()).enumerate() {
        if i % LOCAL_PROBE_VERTICES == 0 && i != 0 {
            if first && i == LOCAL_PROBE_VERTICES && sources.len() * 5 > i * 4 {
                stop.store(true, Ordering::Relaxed);
            }
            if stop.load(Ordering::Relaxed) {
                return false;
            }
        }
        let pick = pick_at(i);
        let Some(entry) = table.get_mut(local_slot(v, pick)) else {
            return false;
        };
        let hit = sources.get(*entry as usize).is_some_and(|&s| {
            let s = s as usize;
            vertices
                .get(s)
                .is_some_and(|c| bytemuck::bytes_of(c) == bytemuck::bytes_of(v))
                && pick_at(s) == pick
        });
        if !hit {
            // Segments hold far fewer than `u32::MAX` vertices.
            *entry = sources.len() as u32;
            sources.push(i as u32);
        }
        *out = *entry;
    }
    true
}

/// Indexes triangle soup of any size by merging records that are bit for bit identical and
/// near each other in input order.
///
/// Each input vertex probes one slot of a small direct-mapped table keyed by a hash of its
/// record and pick ID. A slot hit is reused only when the stored record's bytes and pick ID equal
/// the input's, with no `±0` folding, so every index names a record identical to the one
/// it replaces and the draw is unchanged. Duplicates the table no longer holds, or that lie in
/// another fixed-size segment, become separate records, which costs memory, not exactness. With
/// `workers > 1` the segments are indexed in parallel (with the `threaded` feature). No vertex is
/// copied here: the caller builds the vertex buffer from `sources`. Returns `None` unless the
/// result keeps at most 75% of the input records, the bound [`build_exact_indexed`] uses, or
/// when the input is not whole triangles.
pub(crate) fn local_exact_index(
    vertices: &[Vertex3D],
    picks: Option<&[[u32; 2]]>,
    workers: usize,
) -> Option<LocalIndex> {
    local_exact_index_within(vertices, picks, workers, 75)
}

/// [`local_exact_index`] that keeps at most `max_kept` percent of the input records.
fn local_exact_index_within(
    vertices: &[Vertex3D],
    picks: Option<&[[u32; 2]]>,
    workers: usize,
    max_kept: usize,
) -> Option<LocalIndex> {
    if vertices.is_empty()
        || !vertices.len().is_multiple_of(3)
        || picks.is_some_and(|p| p.len() != vertices.len())
        || u32::try_from(vertices.len()).is_err()
    {
        return None;
    }
    let stop = std::sync::atomic::AtomicBool::new(false);
    let mut indices = vec![0u32; vertices.len()];
    let mut segments: Vec<LocalSegment<'_>> = indices
        .chunks_mut(LOCAL_SEGMENT_VERTICES)
        .enumerate()
        .map(|(k, chunk)| {
            (
                k * LOCAL_SEGMENT_VERTICES,
                chunk,
                Vec::with_capacity(LOCAL_SEGMENT_VERTICES.min(vertices.len())),
            )
        })
        .collect();
    let run = |(start, chunk, sources): &mut LocalSegment<'_>| {
        let end = *start + chunk.len();
        let part_picks = picks.and_then(|p| p.get(*start..end));
        vertices.get(*start..end).is_some_and(|part| {
            local_index_segment(part, part_picks, chunk, sources, *start == 0, &stop)
        })
    };
    if !all_in_parallel(&mut segments, workers, run) {
        return None;
    }
    let kept: usize = segments.iter().map(|(_, _, s)| s.len()).sum();
    if kept.saturating_mul(100) > vertices.len().saturating_mul(max_kept) {
        return None;
    }
    // Offset each segment's record numbers and sources by the records and input before it.
    let mut sources = vec![0u32; kept];
    let mut merges = Vec::with_capacity(segments.len());
    let mut rest = sources.as_mut_slice();
    let mut base = 0u32;
    for (start, chunk, local) in &mut segments {
        let (out, tail) = rest.split_at_mut_checked(local.len())?;
        rest = tail;
        merges.push((
            base,
            u32::try_from(*start).ok()?,
            &mut **chunk,
            &**local,
            out,
        ));
        base = base.checked_add(u32::try_from(local.len()).ok()?)?;
    }
    all_in_parallel(&mut merges, workers, |(base, start, chunk, local, out)| {
        for index in chunk.iter_mut() {
            *index += *base;
        }
        for (dst, &s) in out.iter_mut().zip(local.iter()) {
            *dst = s + *start;
        }
        true
    });
    drop(merges);
    drop(segments);
    Some(LocalIndex { indices, sources })
}

/// [`local_exact_index`] for a run of at most `u16::MAX` vertices: one index per vertex and the
/// position of each kept record. The smaller indices still save memory with 90% of the records.
pub(crate) fn local_exact_index_u16(
    vertices: &[Vertex3D],
    picks: Option<&[[u32; 2]]>,
) -> Option<(Vec<u16>, Vec<u16>)> {
    if vertices.len() > usize::from(u16::MAX) {
        return None;
    }
    let LocalIndex { indices, sources } = local_exact_index_within(vertices, picks, 1, 90)?;
    // Both hold positions below `vertices.len()`.
    let narrow = |items: Vec<u32>| items.into_iter().map(|i| i as u16).collect();
    Some((narrow(indices), narrow(sources)))
}

/// Runs `f` on every item and returns whether every call returned `true`, stopping at the
/// first `false` within a thread. With the `threaded` feature and `workers > 1`, thread `t` takes
/// items `t`, `t + workers`, ...
pub(crate) fn all_in_parallel<T: Send>(
    items: &mut [T],
    workers: usize,
    f: impl Fn(&mut T) -> bool + iletki_wgpu::wgpu::WasmNotSync,
) -> bool {
    #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
    if workers > 1 && items.len() > 1 {
        let workers = workers.min(items.len());
        let mut groups: Vec<Vec<&mut T>> = (0..workers).map(|_| Vec::new()).collect();
        for (k, item) in items.iter_mut().enumerate() {
            if let Some(group) = groups.get_mut(k % workers) {
                group.push(item);
            }
        }
        return std::thread::scope(|scope| {
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| scope.spawn(|| group.into_iter().all(&f)))
                .collect();
            // Threads not joined here are joined when the scope ends.
            handles.into_iter().all(|h| h.join().unwrap_or(false))
        });
    }
    let _ = workers;
    items.iter_mut().all(f)
}

/// Moves `items[sources[k]]` to `items[k]` for every `k`, then drops the rest.
///
/// In place, since `sources` is strictly increasing with `sources[k] >= k`: each move reads a
/// position no earlier move has written.
pub(crate) fn compact_to_sources<T: Copy>(items: &mut Vec<T>, sources: &[u32]) {
    for (k, &s) in sources.iter().enumerate() {
        if let Some(&item) = items.get(s as usize)
            && let Some(dst) = items.get_mut(k)
        {
            *dst = item;
        }
    }
    items.truncate(sources.len());
    items.shrink_to_fit();
}

/// Copies `items[sources[k]]` for every `k`.
pub(crate) fn gather_sources<T: Copy>(items: &[T], sources: &[u32]) -> Vec<T> {
    sources
        .iter()
        .filter_map(|&s| items.get(s as usize).copied())
        .collect()
}

/// Threads [`local_exact_index`] may use when called outside other worker threads: every
/// available core with the `threaded` feature, otherwise one.
pub(crate) fn local_index_workers() -> usize {
    #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
    {
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    }
    #[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
    {
        1
    }
}

/// Indexes a chunk above the full deduplication table bound with [`local_exact_index`] on up to
/// `workers` threads, leaving the indexed geometry in `scratch` and returning `true` on success.
///
/// The vertex and pick buffers are compacted in place when the mesh is not shared and its
/// indexed form is too large for a face batch page, so no second copy of the chunk exists.
/// Otherwise, and so the mesh stays intact for the per-face ranges packing reads, they are copied.
pub(crate) fn build_large_exact_indexed(
    mesh: &mut std::sync::Arc<crate::Mesh3D>,
    workers: usize,
    scratch: &mut DedupScratch,
) -> bool {
    let has_picks = mesh.pick_ids.len() == mesh.vertices.len();
    let Some(LocalIndex { indices, sources }) = local_exact_index(
        &mesh.vertices,
        has_picks.then_some(mesh.pick_ids.as_slice()),
        workers,
    ) else {
        return false;
    };
    let compact = sources.len() > crate::face_batch::MAX_VERTICES;
    if compact && let Some(mesh) = std::sync::Arc::get_mut(mesh) {
        compact_to_sources(&mut mesh.vertices, &sources);
        scratch.vertices = std::mem::take(&mut mesh.vertices);
        if has_picks {
            compact_to_sources(&mut mesh.pick_ids, &sources);
            scratch.picks = std::mem::take(&mut mesh.pick_ids);
        } else {
            scratch.picks = Vec::new();
        }
    } else {
        scratch.vertices = gather_sources(&mesh.vertices, &sources);
        scratch.picks = if has_picks {
            gather_sources(&mesh.pick_ids, &sources)
        } else {
            Vec::new()
        };
    }
    scratch.indices = indices;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mesh3D;
    use iletki_core::{PickId, Vec3};

    fn box_grid(boxes: u32) -> Mesh3D {
        let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
        for i in 0..boxes {
            let o = f64::from(i) * 3.0;
            mesh.push_box(
                Vec3::new(o, 0.0, 0.0),
                Vec3::new(o + 1.0, 1.0, 1.0),
                [120, 170, (i % 251) as u8, 255],
                PickId::new(1, i + 1, 0),
                true,
            );
        }
        mesh
    }

    fn distinct_records(mesh: &Mesh3D) -> usize {
        mesh.vertices
            .iter()
            .zip(&mesh.pick_ids)
            .map(|(v, &p)| (bytemuck::bytes_of(v), p))
            .collect::<std::collections::HashSet<_>>()
            .len()
    }

    #[test]
    fn local_exact_index_names_a_bit_identical_record_for_every_vertex() {
        let mut mesh = box_grid(3_000);
        // A signed zero is a different record and must not be folded into its positive twin.
        mesh.vertices[1].normal[0] = -0.0;
        assert_eq!(mesh.vertices[0].normal[0].to_bits(), 0);
        let ix = local_exact_index(&mesh.vertices, Some(&mesh.pick_ids), 1).expect("indexes");
        assert_eq!(ix.indices.len(), mesh.vertices.len());
        assert!(ix.sources.windows(2).all(|w| w[0] < w[1]));
        assert!(ix.sources.iter().enumerate().all(|(k, &s)| s as usize >= k));
        for (k, &i) in ix.indices.iter().enumerate() {
            let s = ix.sources[i as usize] as usize;
            assert_eq!(
                bytemuck::bytes_of(&mesh.vertices[s]),
                bytemuck::bytes_of(&mesh.vertices[k])
            );
            assert_eq!(mesh.pick_ids[s], mesh.pick_ids[k]);
        }
        // Every duplicate lies within one box, well inside the table's reach: the index keeps
        // the records a full set does, plus the rare slot collision.
        let distinct = distinct_records(&mesh);
        assert!(ix.sources.len() >= distinct);
        assert!(ix.sources.len() * 100 <= distinct * 101);

        let mut compacted = mesh.vertices.clone();
        compact_to_sources(&mut compacted, &ix.sources);
        assert_eq!(compacted, gather_sources(&mesh.vertices, &ix.sources));
    }

    #[test]
    fn local_exact_index_spans_segments_and_ignores_the_thread_count() {
        // 30,000 boxes: 1,080,000 vertices, two segments.
        let mesh = box_grid(30_000);
        assert!(mesh.vertices.len() > LOCAL_SEGMENT_VERTICES);
        let one = local_exact_index(&mesh.vertices, Some(&mesh.pick_ids), 1).expect("indexes");
        let four = local_exact_index(&mesh.vertices, Some(&mesh.pick_ids), 4).expect("indexes");
        assert_eq!((&one.indices, &one.sources), (&four.indices, &four.sources));
        assert!(one.sources.windows(2).all(|w| w[0] < w[1]));
        for (k, &i) in one.indices.iter().enumerate() {
            let s = one.sources[i as usize] as usize;
            assert_eq!(
                bytemuck::bytes_of(&mesh.vertices[s]),
                bytemuck::bytes_of(&mesh.vertices[k])
            );
            assert_eq!(mesh.pick_ids[s], mesh.pick_ids[k]);
        }
    }

    #[test]
    fn local_exact_index_declines_soup_without_enough_reuse() {
        // Every triangle has its own color: nothing to merge.
        let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
        for i in 0..70_000u32 {
            let x = i as f32;
            for p in [[x, 0.0, 0.0], [x + 0.5, 1.0, 0.0], [x, 1.0, 0.0]] {
                mesh.vertices
                    .push(Vertex3D::new(p, [0.0, 0.0, 1.0], [0, 0, 0, 255]));
            }
            for v in mesh.vertices.iter_mut().rev().take(3) {
                v.color = (i | 0xff00_0000).to_le_bytes();
            }
        }
        assert!(local_exact_index(&mesh.vertices, None, 1).is_none());
        assert!(local_exact_index(&mesh.vertices[..4], None, 1).is_none());
        assert!(local_exact_index(&mesh.vertices[..6], Some(&[[0, 0]; 5]), 1).is_none());
    }

    #[test]
    fn large_exact_indexing_compacts_an_unshared_mesh_and_copies_a_shared_one() {
        let mesh = box_grid(8_000);
        let expected_len = mesh.vertices.len();
        let mut scratch = DedupScratch::default();

        let mut shared = std::sync::Arc::new(mesh);
        let keep = std::sync::Arc::clone(&shared);
        assert!(build_large_exact_indexed(&mut shared, 1, &mut scratch));
        assert_eq!(
            shared.vertices.len(),
            expected_len,
            "a shared mesh stays intact"
        );
        let copied = (
            scratch.vertices.clone(),
            scratch.picks.clone(),
            scratch.indices.clone(),
        );
        assert!(copied.0.len() > crate::face_batch::MAX_VERTICES);
        drop(keep);

        assert!(build_large_exact_indexed(&mut shared, 1, &mut scratch));
        assert!(
            shared.vertices.is_empty(),
            "an unshared mesh is compacted into the scratch"
        );
        assert_eq!(
            (
                scratch.vertices.clone(),
                scratch.picks.clone(),
                scratch.indices.clone()
            ),
            copied
        );
    }

    #[test]
    fn provoking_box_reduces_36_vertices_to_8_without_duplication() {
        let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
        mesh.push_box(
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, 1.0),
            [120, 170, 200, 255],
            PickId::new(1, 7, 0),
            true,
        );
        assert!(is_flat_eligible(&mesh.vertices, Some(&mesh.pick_ids)));
        let mut scratch = DedupScratch::default();
        for corner in [ProvokingCorner::First, ProvokingCorner::Last] {
            assert!(build_provoking_indexed(
                &mesh.vertices,
                Some(&mesh.pick_ids),
                corner,
                &mut scratch,
            ));
            assert_eq!(scratch.vertices.len(), 8);
            assert_eq!(scratch.picks.len(), 8);
            assert_eq!(scratch.indices.len(), 36);

            // Reconstruct every triangle and verify exact position, winding, normal, color, pick.
            for (t, orig) in mesh.vertices.as_chunks::<3>().0.iter().enumerate() {
                let i0 = scratch.indices[t * 3] as usize;
                let i1 = scratch.indices[t * 3 + 1] as usize;
                let i2 = scratch.indices[t * 3 + 2] as usize;
                let prov = match corner {
                    ProvokingCorner::First => i0,
                    ProvokingCorner::Last => i2,
                };
                assert_eq!(scratch.vertices[prov].normal, orig[0].normal);
                assert_eq!(scratch.vertices[prov].color, orig[0].color);
                assert_eq!(scratch.picks[prov], mesh.pick_ids[t * 3]);

                let p = [
                    scratch.vertices[i0].position,
                    scratch.vertices[i1].position,
                    scratch.vertices[i2].position,
                ];
                let o = [orig[0].position, orig[1].position, orig[2].position];
                // Must be a cyclic rotation of (o[0], o[1], o[2]) to preserve winding.
                assert!(
                    p == o || p == [o[1], o[2], o[0]] || p == [o[2], o[0], o[1]],
                    "winding changed on triangle {t}"
                );
            }
        }
    }

    #[test]
    fn smooth_triangles_are_rejected_from_flat_and_handled_by_exact_dedup() {
        let mut verts = Vec::new();
        // Smooth quad: 2 triangles sharing 2 vertices with differing corner normals.
        let v0 = Vertex3D::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [255, 255, 255, 255]);
        let v1 = Vertex3D::new([1.0, 0.0, 0.0], [0.1, 0.0, 0.99], [255, 255, 255, 255]);
        let v2 = Vertex3D::new([1.0, 1.0, 0.0], [0.1, 0.1, 0.98], [255, 255, 255, 255]);
        let v3 = Vertex3D::new([0.0, 1.0, 0.0], [0.0, 0.1, 0.99], [255, 255, 255, 255]);
        verts.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
        assert!(!is_flat_eligible(&verts, None));
        let mut scratch = DedupScratch::default();
        assert!(build_exact_indexed(&verts, None, &mut scratch));
        assert_eq!(scratch.vertices.len(), 4);
        assert_eq!(scratch.indices.len(), 6);
    }

    #[test]
    fn make_flat_color_wgsl_handles_windows_crlf_line_endings() {
        let shaders = [
            crate::globals::mesh3d_with_stub(),
            include_str!("shaders/sampled_section.wgsl"),
            include_str!("shaders/raster_section.wgsl"),
            include_str!("shaders/mesh3d_select.wgsl"),
            include_str!("shaders/mesh3d_select_sampled.wgsl"),
            include_str!("shaders/mesh3d_select_raster.wgsl"),
            include_str!("shaders/mesh3d_material_storage.wgsl"),
            include_str!("shaders/mesh3d_material_storage_raster.wgsl"),
            include_str!("shaders/mesh3d_material_storage_sampled.wgsl"),
            include_str!("shaders/mesh3d_material_storage_select.wgsl"),
            include_str!("shaders/mesh3d_material_storage_select_raster.wgsl"),
            include_str!("shaders/mesh3d_material_storage_select_sampled.wgsl"),
        ];
        for src in shaders {
            let crlf = src.replace("\r\n", "\n").replace('\n', "\r\n");
            for (use_either, expected) in [
                (false, "@interpolate(flat)"),
                (true, "@interpolate(flat, either)"),
            ] {
                let transformed = make_flat_color_wgsl(&crlf, use_either);
                assert!(
                    transformed.contains(&format!("@location(1) {expected} normal: vec3<f32>,")),
                    "missing flat normal interpolation for use_either={use_either}"
                );
                assert!(
                    transformed.contains(&format!("@location(2) {expected} color: vec4<f32>,")),
                    "missing flat color interpolation for use_either={use_either}"
                );
            }
        }
    }

    #[test]
    fn analyze_vertices_single_pass_matches_separate_checks_and_guards_hostile_inputs() {
        let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
        mesh.push_box(
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, 1.0),
            [120, 170, 200, 255],
            PickId::new(1, 7, 0),
            true,
        );
        let tight = iletki_core::Bounds3::from_corners(
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, 1.0),
        );
        assert_eq!(
            analyze_vertices_single_pass(tight, &mesh.vertices, Some(&mesh.pick_ids), None, true),
            (true, false, true)
        );
        assert_eq!(
            analyze_vertices_single_pass(tight, &mesh.vertices, Some(&mesh.pick_ids), None, false),
            (true, false, false)
        );
        assert_eq!(
            analyze_vertices_single_pass(
                tight,
                &mesh.vertices,
                Some(&mesh.pick_ids),
                Some(true),
                true,
            ),
            (true, true, true)
        );

        // Empty bounds disables bounds coverage.
        assert_eq!(
            analyze_vertices_single_pass(
                iletki_core::Bounds3::EMPTY,
                &mesh.vertices,
                Some(&mesh.pick_ids),
                None,
                true,
            ),
            (false, false, true)
        );

        // Smaller bounds misses vertices.
        let small = iletki_core::Bounds3::from_corners(
            Vec3::new(-0.5, -0.5, -0.5),
            Vec3::new(0.5, 0.5, 0.5),
        );
        assert_eq!(
            analyze_vertices_single_pass(small, &mesh.vertices, Some(&mesh.pick_ids), None, true),
            (false, false, true)
        );

        // Translucent alpha is detected when palette does not override it, and ignored when overridden.
        let mut trans = mesh.vertices.clone();
        if let Some(last) = trans.last_mut() {
            last.color[3] = 128;
        }
        assert_eq!(
            analyze_vertices_single_pass(tight, &trans, Some(&mesh.pick_ids), None, true),
            (true, true, false)
        );
        assert_eq!(
            analyze_vertices_single_pass(tight, &trans, Some(&mesh.pick_ids), Some(false), true),
            (true, false, false)
        );

        // Mismatched pick ID inside one triangle disqualifies flat-vertex indexing.
        let mut bad_picks = mesh.pick_ids.clone();
        if let Some(p) = bad_picks.get_mut(1) {
            *p = [99, 0];
        }
        assert_eq!(
            analyze_vertices_single_pass(tight, &mesh.vertices, Some(&bad_picks), None, true),
            (true, false, false)
        );

        // Hostile NaN/Inf positions fail bounds coverage safely without panicking.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut hostile = mesh.vertices.clone();
            if let Some(v) = hostile.first_mut() {
                v.position[0] = bad;
            }
            let (in_b, _, _) =
                analyze_vertices_single_pass(tight, &hostile, Some(&mesh.pick_ids), None, true);
            assert!(
                !in_b,
                "non-finite position {bad} must not pass bounds check"
            );
        }

        // Non-multiple-of-3 vertex streams (e.g. edge segments) still check bounds and alpha.
        let line_verts = [
            Vertex3D::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [255, 255, 255, 255]),
            Vertex3D::new([0.5, 0.5, 0.5], [0.0, 0.0, 1.0], [255, 255, 255, 100]),
        ];
        assert_eq!(
            analyze_vertices_single_pass(tight, &line_verts, None, None, true),
            (true, true, false)
        );
        assert_eq!(
            analyze_vertices_single_pass(tight, &[], None, None, true),
            (true, false, false)
        );
    }
}
