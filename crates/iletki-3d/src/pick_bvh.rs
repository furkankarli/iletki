//! Lazy flat world-AABB BVH over pickable chunks for sub-millisecond click, hover, and marquee
//! visibility culling independent of chunk insertion order.

use crate::objects::{PickRelation, PickVolume, SectionRelation, SectionVolume, rel_center_extent};
use iletki_core::{Bounds3, Vec3};

/// Maximum chunks stored directly in one BVH leaf.
const LEAF_SIZE: usize = 16;

/// Maximum iterative build/query stack depth (handles degenerate coincident centroids safely).
const MAX_DEPTH: usize = 60;

/// Switch from sparse `(chunk_index, flags)` list to 2-bit-per-chunk bitset above this count.
const SPARSE_LIMIT: usize = 256;

/// Candidate chunk flags emitted by [`PickBvh::query`].
/// Chunk crosses the pick volume (and possibly section volume): test exact chunk + clusters.
pub(crate) const PICK_FLAG_CROSSING: u8 = 1;
/// Chunk is strictly inside the pick volume, but may cross section planes.
pub(crate) const PICK_FLAG_INSIDE_PICK: u8 = 2;
/// Chunk is strictly inside both the pick volume and all active section planes.
pub(crate) const PICK_FLAG_INSIDE_BOTH: u8 = 3;

/// High bit of [`PackedPickSpan::page_and_flags`] marking chunks that must consult `ChunkEntry`
/// when crossing the pick or section volume (chunks with cluster `face_ranges` or untrusted bounds).
const PACKED_FLAG_NEEDS_CHECK: u32 = 1 << 31;
const PACKED_PAGE_MASK: u32 = !PACKED_FLAG_NEEDS_CHECK;

/// Compact packed-page draw span stored per chunk slot so interior and non-clustered pick chunks
/// never dereference full `ChunkEntry` state or clone `Arc<GeometryPage>` handles during emission.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct PackedPickSpan {
    /// Lower 31 bits: index into the scene's pick page table (`PACKED_PAGE_MASK` = non-packed).
    /// Bit 31: `PACKED_FLAG_NEEDS_CHECK` when crossing chunks must consult `ChunkEntry`.
    page_and_flags: u32,
    pub(crate) base_vertex: i32,
    pub(crate) elem_start: u32,
    pub(crate) elem_end: u32,
}

impl PackedPickSpan {
    pub(crate) const NONE: Self = Self {
        page_and_flags: PACKED_PAGE_MASK,
        base_vertex: 0,
        elem_start: 0,
        elem_end: 0,
    };

    #[inline]
    pub(crate) fn new(
        page_idx: u32,
        base_vertex: i32,
        elem_start: u32,
        elem_end: u32,
        needs_chunk_check: bool,
    ) -> Self {
        if page_idx >= PACKED_PAGE_MASK || elem_start >= elem_end {
            return Self::NONE;
        }
        let flag = if needs_chunk_check {
            PACKED_FLAG_NEEDS_CHECK
        } else {
            0
        };
        Self {
            page_and_flags: page_idx | flag,
            base_vertex,
            elem_start,
            elem_end,
        }
    }

    #[inline]
    pub(crate) fn is_packed(self) -> bool {
        (self.page_and_flags & PACKED_PAGE_MASK) != PACKED_PAGE_MASK
            && self.elem_start < self.elem_end
    }

    #[inline]
    pub(crate) fn page_idx(self) -> u32 {
        self.page_and_flags & PACKED_PAGE_MASK
    }

    #[inline]
    pub(crate) fn needs_chunk_check(self) -> bool {
        (self.page_and_flags & PACKED_FLAG_NEEDS_CHECK) != 0
    }
}

/// Input descriptor for one pickable chunk inserted into [`PickBvh`].
#[derive(Clone, Copy)]
pub(crate) struct PickBvhEntry {
    pub(crate) chunk_index: u32,
    pub(crate) world: Bounds3,
    pub(crate) max_local_extent: f64,
    pub(crate) trusted: bool,
    pub(crate) clip_exempt: bool,
    pub(crate) packed: PackedPickSpan,
}

#[derive(Clone, Copy)]
struct LeafItem {
    center: Vec3,
    half_ext: Vec3,
    max_local_extent: f64,
    chunk_index: u32,
    clip_exempt: bool,
    needs_chunk_check: bool,
}

#[derive(Clone, Copy)]
struct BvhNode {
    center: Vec3,
    half_ext: Vec3,
    max_local_extent: f64,
    /// Starting offset in `PickBvh::items` / `item_chunks` for this whole subtree.
    first_item: u32,
    /// Total items covered by this node (both leaves and internal subtrees).
    item_count: u32,
    /// Index of left child (`right = left_child + 1`), or `0` when this node is a leaf.
    left_child: u32,
    has_clip_exempt: bool,
}

/// Reusable scratch buffer collecting surviving pickable chunks in ascending `chunk_index` order.
#[derive(Default)]
pub(crate) struct PickCandidateSet {
    sparse: Vec<(u32, u8)>,
    dense: Vec<u64>,
    use_dense: bool,
    max_chunks: usize,
}

impl PickCandidateSet {
    /// Clears previous results and prepares capacity for up to `max_chunks` chunk slots.
    pub(crate) fn reset(&mut self, max_chunks: usize) {
        self.sparse.clear();
        if self.use_dense {
            self.dense.fill(0);
            self.use_dense = false;
        }
        self.max_chunks = max_chunks;
    }

    #[inline]
    fn push(&mut self, chunk_index: u32, flags: u8) {
        let flags = flags & 3;
        if flags == 0 {
            return;
        }
        if !self.use_dense {
            if self.sparse.len() < SPARSE_LIMIT {
                self.sparse.push((chunk_index, flags));
                return;
            }
            self.upgrade_to_dense();
        }
        self.set_dense(chunk_index, flags);
    }

    fn upgrade_to_dense(&mut self) {
        let words = self.max_chunks.div_ceil(32);
        if self.dense.len() < words {
            self.dense.resize(words, 0);
        }
        for &(idx, flags) in &self.sparse {
            let word_idx = (idx as usize) >> 5;
            let shift = ((idx as usize) & 31) << 1;
            if let Some(word) = self.dense.get_mut(word_idx) {
                *word |= u64::from(flags) << shift;
            }
        }
        self.sparse.clear();
        self.use_dense = true;
    }

    #[inline]
    fn set_dense(&mut self, chunk_index: u32, flags: u8) {
        let word_idx = (chunk_index as usize) >> 5;
        let shift = ((chunk_index as usize) & 31) << 1;
        if let Some(word) = self.dense.get_mut(word_idx) {
            *word |= u64::from(flags) << shift;
        }
    }

    /// Appends a contiguous slice of strictly-interior chunk indices without per-item branching.
    #[inline]
    fn push_slice_inside_both(&mut self, chunks: &[u32]) {
        if !self.use_dense && self.sparse.len().saturating_add(chunks.len()) > SPARSE_LIMIT {
            self.upgrade_to_dense();
        }
        if !self.use_dense {
            for &idx in chunks {
                self.sparse.push((idx, PICK_FLAG_INSIDE_BOTH));
            }
            return;
        }
        for &idx in chunks {
            let word_idx = (idx as usize) >> 5;
            let shift = ((idx as usize) & 31) << 1;
            if let Some(word) = self.dense.get_mut(word_idx) {
                *word |= u64::from(PICK_FLAG_INSIDE_BOTH) << shift;
            }
        }
    }

    /// Visits every collected chunk in strictly ascending `chunk_index` order.
    pub(crate) fn visit_in_order(&mut self, mut visit: impl FnMut(usize, u8)) {
        if !self.use_dense {
            self.sparse.sort_unstable_by_key(|&(idx, _)| idx);
            for &(idx, flags) in &self.sparse {
                visit(idx as usize, flags);
            }
            return;
        }
        let words = self.max_chunks.div_ceil(32).min(self.dense.len());
        for (wi, &word_val) in self.dense.iter().take(words).enumerate() {
            let mut w = word_val;
            while w != 0 {
                let lane = (w.trailing_zeros() >> 1) as usize;
                let shift = lane << 1;
                let flags = ((w >> shift) & 3) as u8;
                w &= !(3u64 << shift);
                visit(wi.saturating_mul(32).saturating_add(lane), flags);
            }
        }
    }
}

/// Flat world-AABB BVH over pickable chunks plus an always-visited list of untrusted chunks.
pub(crate) struct PickBvh {
    nodes: Vec<BvhNode>,
    items: Vec<LeafItem>,
    /// Chunk indices parallel to `items` for fast linear interior-subtree emission.
    item_chunks: Vec<u32>,
    untrusted: Vec<u32>,
    packed_by_chunk: Vec<PackedPickSpan>,
}

impl PickBvh {
    /// Builds a flat BVH from `entries`. Untrusted or non-finite entries are kept in a separate
    /// always-visited list so they are never culled.
    pub(crate) fn build(
        chunk_slots: usize,
        entries: impl IntoIterator<Item = PickBvhEntry>,
    ) -> Self {
        let iter = entries.into_iter();
        let (hint, _) = iter.size_hint();
        let mut items = Vec::with_capacity(hint);
        let mut untrusted = Vec::new();
        let mut packed_by_chunk = vec![PackedPickSpan::NONE; chunk_slots];
        for e in iter {
            if e.packed.is_packed()
                && let Some(slot) = packed_by_chunk.get_mut(e.chunk_index as usize)
            {
                *slot = e.packed;
            }
            if !e.trusted
                || e.world.is_empty()
                || !e.world.min.is_finite()
                || !e.world.max.is_finite()
                || !e.max_local_extent.is_finite()
            {
                untrusted.push(e.chunk_index);
            } else if let Some((center, half_ext)) = bounds_to_center_extent(e.world) {
                items.push(LeafItem {
                    center,
                    half_ext,
                    max_local_extent: e.max_local_extent.max(0.0),
                    chunk_index: e.chunk_index,
                    clip_exempt: e.clip_exempt,
                    needs_chunk_check: !e.packed.is_packed() || e.packed.needs_chunk_check(),
                });
            } else {
                untrusted.push(e.chunk_index);
            }
        }
        if items.is_empty() {
            return Self {
                nodes: Vec::new(),
                items,
                item_chunks: Vec::new(),
                untrusted,
                packed_by_chunk,
            };
        }
        let est_nodes = (items.len() / (LEAF_SIZE / 2)).saturating_mul(2).max(1);
        let mut nodes = Vec::with_capacity(est_nodes);
        let root_bounds = compute_node_bounds(&items);
        nodes.push(BvhNode {
            center: root_bounds.0,
            half_ext: root_bounds.1,
            max_local_extent: root_bounds.2,
            first_item: 0,
            item_count: u32::try_from(items.len()).unwrap_or(u32::MAX),
            left_child: 0,
            has_clip_exempt: root_bounds.3,
        });

        // Iterative top-down construction using an explicit stack: `(node_idx, start, end, depth)`.
        let mut stack = Vec::with_capacity(64);
        stack.push((0usize, 0usize, items.len(), 0usize));
        while let Some((node_idx, start, end, depth)) = stack.pop() {
            let count = end.saturating_sub(start);
            if count <= LEAF_SIZE || depth >= MAX_DEPTH {
                continue;
            }
            let Some(slice) = items.get_mut(start..end) else {
                continue;
            };
            let split_rel = partition_midpoint_or_median(slice);
            if split_rel == 0 || split_rel >= count {
                continue;
            }
            let mid = start.saturating_add(split_rel);
            let (Some(left_slice), Some(right_slice)) =
                (items.get(start..mid), items.get(mid..end))
            else {
                continue;
            };
            let left_b = compute_node_bounds(left_slice);
            let right_b = compute_node_bounds(right_slice);
            let Ok(left_child) = u32::try_from(nodes.len()) else {
                continue;
            };
            let left_idx = nodes.len();
            let right_idx = left_idx.saturating_add(1);
            nodes.push(BvhNode {
                center: left_b.0,
                half_ext: left_b.1,
                max_local_extent: left_b.2,
                first_item: u32::try_from(start).unwrap_or(0),
                item_count: u32::try_from(left_slice.len()).unwrap_or(0),
                left_child: 0,
                has_clip_exempt: left_b.3,
            });
            nodes.push(BvhNode {
                center: right_b.0,
                half_ext: right_b.1,
                max_local_extent: right_b.2,
                first_item: u32::try_from(mid).unwrap_or(0),
                item_count: u32::try_from(right_slice.len()).unwrap_or(0),
                left_child: 0,
                has_clip_exempt: right_b.3,
            });
            if let Some(parent) = nodes.get_mut(node_idx) {
                parent.left_child = left_child;
            }
            stack.push((right_idx, mid, end, depth.saturating_add(1)));
            stack.push((left_idx, start, mid, depth.saturating_add(1)));
        }

        let item_chunks: Vec<u32> = items.iter().map(|item| item.chunk_index).collect();

        Self {
            nodes,
            items,
            item_chunks,
            untrusted,
            packed_by_chunk,
        }
    }

    /// Returns the cached packed draw span for `chunk_index` if it is packed onto a page.
    #[inline]
    pub(crate) fn packed_span(&self, chunk_index: usize) -> Option<PackedPickSpan> {
        self.packed_by_chunk
            .get(chunk_index)
            .copied()
            .filter(|span| span.is_packed())
    }

    /// Collects every chunk potentially intersecting `pick_volume` (and `section_volume`, when
    /// active and not `clip_exempt`) into `out`.
    pub(crate) fn query(
        &self,
        pick_volume: Option<&PickVolume>,
        section_volume: Option<&SectionVolume>,
        camera: Vec3,
        max_chunks: usize,
        out: &mut PickCandidateSet,
    ) {
        out.reset(max_chunks);
        for &chunk_index in &self.untrusted {
            out.push(chunk_index, PICK_FLAG_CROSSING);
        }
        if self.nodes.is_empty() {
            return;
        }
        if !camera.is_finite() {
            for &chunk_index in &self.item_chunks {
                out.push(chunk_index, PICK_FLAG_CROSSING);
            }
            return;
        }
        let initial_pick_inside = pick_volume.is_none();
        let initial_sec_inside = section_volume.is_none();

        let mut stack: [(usize, bool, bool); MAX_DEPTH + 4] = [(0, false, false); MAX_DEPTH + 4];
        let mut sp: usize = 0;
        if let Some(slot) = stack.get_mut(sp) {
            *slot = (0, initial_pick_inside, initial_sec_inside);
            sp += 1;
        }

        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, mut pick_in, mut sec_in)) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.nodes.get(node_idx) else {
                continue;
            };

            let need_pick = !pick_in && pick_volume.is_some();
            let need_sec = !sec_in && !node.has_clip_exempt && section_volume.is_some();
            if (need_pick || need_sec)
                && let Some((c, e, m)) =
                    rel_center_extent(node.center, node.half_ext, node.max_local_extent, camera)
            {
                if need_pick && let Some(pv) = pick_volume {
                    match pv.classify_center_extent(c, e, m, true) {
                        PickRelation::Outside => continue,
                        PickRelation::Inside => pick_in = true,
                        PickRelation::Crossing => {}
                    }
                }
                if need_sec && let Some(sv) = section_volume {
                    match sv.classify_center_extent(c, e, m, true) {
                        SectionRelation::Outside => continue,
                        SectionRelation::Inside => sec_in = true,
                        SectionRelation::Crossing => {}
                    }
                }
            }

            if pick_in && sec_in {
                let first = node.first_item as usize;
                let end = first.saturating_add(node.item_count as usize);
                if let Some(chunks) = self.item_chunks.get(first..end) {
                    out.push_slice_inside_both(chunks);
                }
                continue;
            }

            if node.left_child == 0 {
                let first = node.first_item as usize;
                let end = first.saturating_add(node.item_count as usize);
                let Some(leaf_items) = self.items.get(first..end) else {
                    continue;
                };
                for item in leaf_items {
                    let check_pick = !pick_in && pick_volume.is_some();
                    let check_sec = !sec_in && !item.clip_exempt && section_volume.is_some();
                    let rel = if check_pick || check_sec {
                        rel_center_extent(item.center, item.half_ext, item.max_local_extent, camera)
                    } else {
                        None
                    };
                    let check_in = item.needs_chunk_check;
                    let item_pick_in = if !check_pick {
                        true
                    } else if let (Some(pv), Some((c, e, m))) = (pick_volume, rel) {
                        match pv.classify_center_extent(c, e, m, check_in) {
                            PickRelation::Outside => continue,
                            PickRelation::Inside => true,
                            PickRelation::Crossing => false,
                        }
                    } else {
                        false
                    };
                    let item_sec_in = if !check_sec {
                        true
                    } else if let (Some(sv), Some((c, e, m))) = (section_volume, rel) {
                        match sv.classify_center_extent(c, e, m, check_in) {
                            SectionRelation::Outside => continue,
                            SectionRelation::Inside => true,
                            SectionRelation::Crossing => false,
                        }
                    } else {
                        false
                    };
                    let flags = match (item_pick_in, item_sec_in) {
                        (true, true) => PICK_FLAG_INSIDE_BOTH,
                        (true, false) => PICK_FLAG_INSIDE_PICK,
                        (false, _) => PICK_FLAG_CROSSING,
                    };
                    out.push(item.chunk_index, flags);
                }
            } else {
                let left = node.left_child as usize;
                let right = left.saturating_add(1);
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = (right, pick_in, sec_in);
                    sp += 1;
                }
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = (left, pick_in, sec_in);
                    sp += 1;
                }
            }
        }
    }
}

fn bounds_to_center_extent(world: Bounds3) -> Option<(Vec3, Vec3)> {
    let center = Vec3::new(
        0.5 * (world.min.x + world.max.x),
        0.5 * (world.min.y + world.max.y),
        0.5 * (world.min.z + world.max.z),
    );
    let half_ext = Vec3::new(
        (world.max.x - center.x)
            .max(center.x - world.min.x)
            .max(0.0),
        (world.max.y - center.y)
            .max(center.y - world.min.y)
            .max(0.0),
        (world.max.z - center.z)
            .max(center.z - world.min.z)
            .max(0.0),
    );
    (center.is_finite() && half_ext.is_finite()).then_some((center, half_ext))
}

fn compute_node_bounds(items: &[LeafItem]) -> (Vec3, Vec3, f64, bool) {
    let mut world = Bounds3::EMPTY;
    let mut max_local = 0.0_f64;
    let mut has_clip_exempt = false;
    for item in items {
        world.include(item.center - item.half_ext);
        world.include(item.center + item.half_ext);
        max_local = max_local.max(item.max_local_extent);
        has_clip_exempt |= item.clip_exempt;
    }
    let (center, half_ext) = bounds_to_center_extent(world).unwrap_or((
        Vec3::ZERO,
        Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
    ));
    (center, half_ext, max_local, has_clip_exempt)
}

#[inline]
fn centroid_axis(center: Vec3, axis: u8) -> f64 {
    match axis {
        0 => center.x,
        1 => center.y,
        _ => center.z,
    }
}

/// Partitions `items` along the longest centroid axis by midpoint, falling back to median split
/// when all centroids land on one side. Returns the split index in `0..items.len()`.
fn partition_midpoint_or_median(items: &mut [LeafItem]) -> usize {
    let mut cmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut cmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for item in items.iter() {
        cmin = cmin.min(item.center);
        cmax = cmax.max(item.center);
    }
    let ext = cmax - cmin;
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0u8
    } else if ext.y >= ext.z {
        1u8
    } else {
        2u8
    };
    let span = match axis {
        0 => ext.x,
        1 => ext.y,
        _ => ext.z,
    };
    let mid_pos = match axis {
        0 => 0.5 * (cmin.x + cmax.x),
        1 => 0.5 * (cmin.y + cmax.y),
        _ => 0.5 * (cmin.z + cmax.z),
    };
    if span > 0.0 && mid_pos.is_finite() {
        let mut left = 0usize;
        let mut right = items.len();
        while left < right {
            let is_left = items
                .get(left)
                .is_some_and(|it| centroid_axis(it.center, axis) < mid_pos);
            if is_left {
                left += 1;
            } else {
                right -= 1;
                items.swap(left, right);
            }
        }
        if left > 0 && left < items.len() {
            return left;
        }
    }
    let mid = items.len() / 2;
    if mid > 0 && mid < items.len() {
        items.select_nth_unstable_by(mid, |a, b| {
            centroid_axis(a.center, axis).total_cmp(&centroid_axis(b.center, axis))
        });
    }
    mid
}

#[cfg(test)]
mod tests {
    use super::*;
    use iletki_core::{Camera, Plane, Vec2};

    #[test]
    fn bvh_matches_linear_scan_at_utm_with_sections_clip_exempt_and_untrusted() {
        let origin = Vec3::new(661_858.0, 4_491_159.0, 120.0);
        let mut camera = Camera::perspective_3d(
            origin + Vec3::new(0.0, -30.0, 10.0),
            origin,
            Vec3::Z,
            55.0_f64.to_radians(),
            0.1,
        );
        camera.set_clip_planes(&[Plane::from_normal_point(Vec3::X, origin).unwrap()]);
        let vp = [1920u32, 1080];
        let proj = camera.view_proj_relative(Vec2::new(1920.0, 1080.0));
        let click_pv = PickVolume::new(proj, vp, [958, 538, 5, 5]);
        let marquee_pv = PickVolume::new(proj, vp, [832, 412, 256, 256]);
        let sv = SectionVolume::new(&camera);
        let cam_pos = camera.position_3d();

        let mut chunks = Vec::new();
        for i in 0..800u32 {
            // Deliberately scrambled spatial order.
            let gx = f64::from((i * 73) % 40) - 20.0;
            let gy = f64::from((i * 29) % 20) - 10.0;
            let gz = f64::from(i % 5) * 1.5 - 3.0;
            let chunk_origin = origin + Vec3::new(gx, gy, gz);
            let local =
                Bounds3::from_corners(Vec3::new(-0.4, -0.4, -0.4), Vec3::new(0.4, 0.4, 0.4));
            let world = Bounds3::from_corners(chunk_origin + local.min, chunk_origin + local.max);
            chunks.push((
                chunk_origin,
                local,
                PickBvhEntry {
                    chunk_index: i,
                    world,
                    max_local_extent: 0.4,
                    trusted: i % 97 != 0,
                    clip_exempt: i % 53 == 0,
                    packed: PackedPickSpan::NONE,
                },
            ));
        }
        let bvh = PickBvh::build(chunks.len(), chunks.iter().map(|(_, _, e)| *e));
        let mut scratch = PickCandidateSet::default();

        for (label, pv) in [("click", &click_pv), ("marquee", &marquee_pv)] {
            bvh.query(Some(pv), Some(&sv), cam_pos, chunks.len(), &mut scratch);
            let mut got = Vec::new();
            scratch.visit_in_order(|idx, flags| got.push((idx, flags)));
            // Strictly ascending order without duplicates.
            assert!(
                got.windows(2).all(|w| w[0].0 < w[1].0),
                "{label}: non-ascending or duplicate candidates"
            );
            // Every chunk accepted by the exact per-chunk test must be present in `got`.
            for (chunk_origin, local, entry) in &chunks {
                let offset = (*chunk_origin - cam_pos).to_f32();
                let sec = (!entry.clip_exempt).then_some(&sv);
                let exact_hit = !entry.trusted || pv.intersects(*local, offset, sec);
                let found = got.binary_search_by_key(&(entry.chunk_index as usize), |&(i, _)| i);
                if exact_hit {
                    assert!(
                        found.is_ok(),
                        "{label}: BVH missed exact-hit chunk {}",
                        entry.chunk_index
                    );
                }
                if let Ok(pos) = found {
                    let flags = got[pos].1;
                    if flags >= PICK_FLAG_INSIDE_PICK {
                        assert_eq!(
                            pv.classify(*local, offset, true),
                            PickRelation::Inside,
                            "{label}: false Inside pick flag on chunk {}",
                            entry.chunk_index
                        );
                    }
                    if flags == PICK_FLAG_INSIDE_BOTH && !entry.clip_exempt {
                        assert_eq!(
                            sv.classify_bounds(*local, offset),
                            SectionRelation::Inside,
                            "{label}: false Inside section flag on chunk {}",
                            entry.chunk_index
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bvh_handles_coincident_centroids_and_empty_inputs() {
        let empty = PickBvh::build(0, std::iter::empty());
        let mut scratch = PickCandidateSet::default();
        empty.query(None, None, Vec3::ZERO, 0, &mut scratch);
        let mut count = 0usize;
        scratch.visit_in_order(|_, _| count += 1);
        assert_eq!(count, 0);

        let same_world = Bounds3::from_corners(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0));
        let bvh = PickBvh::build(
            400,
            (0..400u32).map(|i| PickBvhEntry {
                chunk_index: i,
                world: same_world,
                max_local_extent: 1.0,
                trusted: true,
                clip_exempt: false,
                packed: PackedPickSpan::NONE,
            }),
        );
        bvh.query(None, None, Vec3::ZERO, 400, &mut scratch);
        let mut visited = Vec::new();
        scratch.visit_in_order(|idx, _| visited.push(idx as u32));
        assert_eq!(visited, (0..400u32).collect::<Vec<_>>());
    }

    #[test]
    fn bvh_handles_non_finite_camera_and_packed_span_flags() {
        let span_fast = PackedPickSpan::new(7, -12, 100, 160, false);
        assert!(span_fast.is_packed());
        assert_eq!(span_fast.page_idx(), 7);
        assert!(!span_fast.needs_chunk_check());
        let span_checked = PackedPickSpan::new(42, 0, 10, 40, true);
        assert!(span_checked.is_packed());
        assert_eq!(span_checked.page_idx(), 42);
        assert!(span_checked.needs_chunk_check());
        assert!(!PackedPickSpan::new(0, 0, 10, 10, false).is_packed());

        let world = Bounds3::from_corners(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0));
        let bvh = PickBvh::build(
            8,
            (0..8u32).map(|i| PickBvhEntry {
                chunk_index: i,
                world,
                max_local_extent: 1.0,
                trusted: true,
                clip_exempt: false,
                packed: span_fast,
            }),
        );
        let mut scratch = PickCandidateSet::default();
        bvh.query(
            None,
            None,
            Vec3::new(f64::NAN, 0.0, f64::INFINITY),
            8,
            &mut scratch,
        );
        let mut got = Vec::new();
        scratch.visit_in_order(|idx, flags| got.push((idx as u32, flags)));
        assert_eq!(got.len(), 8);
        assert!(got.iter().all(|&(_, f)| f == PICK_FLAG_CROSSING));
    }
}
