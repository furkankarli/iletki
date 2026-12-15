//! Spatial octree partitioning and uniform-density prefix ordering for 3D point clouds.
//!
//! Each uploaded [`crate::PointCloud`] is partitioned into spatially localized octree leaves (up to
//! [`MAX_LEAF_POINTS`] points per leaf) with tight `f64` bounding boxes. Within each leaf, points
//! are deterministically permuted via a fast bijective hash so drawing any prefix `0..k` yields a
//! spatially uniform screen-space LOD subsample with zero extra GPU memory.
//!
//! The builder classifies and bounds points directly in `f32` (the source precision) using split
//! thresholds that reproduce the `f64` midpoint comparison exactly, caches one octant byte per
//! point between the count and scatter passes, and sorts precomputed `u64` permutation keys.
//! With `feature = "threaded"` (native only), subtrees, leaf permutations and the final gather run
//! on scoped worker threads spawned through the panic-safe `std::thread::Builder::spawn_scoped`,
//! falling back to the calling thread when spawning fails. Both modes emit identical output.

use crate::Point3D;
use iletki_core::{Bounds3, Vec3};
use std::ops::Range;

/// Maximum points stored in one octree leaf before subdividing (unless `MAX_DEPTH` is reached).
pub(crate) const MAX_LEAF_POINTS: usize = 16_384;
/// Maximum octree subdivision depth.
const MAX_DEPTH: u8 = 8;
/// Leaves at or below this size keep their spatial order (no LOD permutation needed).
const PERMUTE_MIN_POINTS: usize = 64;

/// Spatial leaf descriptor referencing a contiguous range inside the chunk's GPU point buffer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OctreeLeaf {
    /// Start point index inside the chunk's reordered GPU point buffer.
    pub(crate) start: u32,
    /// Number of points stored in this leaf.
    pub(crate) count: u32,
    /// Tight chunk-local `f64` AABB covering all points in this leaf.
    pub(crate) local_bounds: Bounds3,
    /// Half-diagonal radius of `local_bounds` for fast screen-space LOD projection.
    pub(crate) radius: f64,
}

/// Deterministic 32-bit splitmix hash for uniform-density in-leaf point permutation.
#[inline]
const fn mix32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x9e37_79b9);
    x = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
    x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

/// Tight `f32` AABB accumulated in the points' native precision.
#[derive(Clone, Copy)]
struct Aabb32 {
    min: [f32; 3],
    max: [f32; 3],
}

impl Aabb32 {
    const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    #[inline]
    fn include(&mut self, p: [f32; 3]) {
        for ((lo, hi), v) in self.min.iter_mut().zip(&mut self.max).zip(p) {
            *lo = lo.min(v);
            *hi = hi.max(v);
        }
    }

    #[cfg_attr(
        not(all(feature = "threaded", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    fn merge(&mut self, other: Self) {
        for (lo, &v) in self.min.iter_mut().zip(&other.min) {
            *lo = lo.min(v);
        }
        for (hi, &v) in self.max.iter_mut().zip(&other.max) {
            *hi = hi.max(v);
        }
    }

    /// Widens to `f64`. Exact: `f32 -> f64` is monotonic, so it commutes with `min`/`max`.
    fn to_bounds(self) -> Bounds3 {
        if self.min.iter().zip(&self.max).any(|(lo, hi)| lo > hi) {
            return Bounds3::EMPTY;
        }
        let [x0, y0, z0] = self.min;
        let [x1, y1, z1] = self.max;
        Bounds3 {
            min: Vec3::new(f64::from(x0), f64::from(y0), f64::from(z0)),
            max: Vec3::new(f64::from(x1), f64::from(y1), f64::from(z1)),
        }
    }
}

/// Smallest `f32` `c` such that `f64::from(x) >= m` exactly when `x >= c` for every finite `x`.
#[inline]
fn f32_threshold(m: f64) -> f32 {
    let c = m as f32;
    if f64::from(c) < m { c.next_up() } else { c }
}

#[inline]
fn octant_of(p: [f32; 3], split: [f32; 3]) -> u8 {
    u8::from(p[0] >= split[0])
        | (u8::from(p[1] >= split[1]) << 1)
        | (u8::from(p[2] >= split[2]) << 2)
}

/// Point record `[x bits, y bits, z bits, source index]`: the position travels with its index so
/// partitioning streams memory sequentially instead of gathering `points[idx]` at random on every
/// octree level. A plain `[u32; 4]` lets `vec![[0; 4]; n]` use a zeroed allocation instead of a
/// single-threaded fill.
type Rec = [u32; 4];

#[inline]
const fn rec_new(p: [f32; 3], idx: u32) -> Rec {
    [p[0].to_bits(), p[1].to_bits(), p[2].to_bits(), idx]
}

#[inline]
const fn rec_pos(r: &Rec) -> [f32; 3] {
    let [x, y, z, _] = *r;
    [f32::from_bits(x), f32::from_bits(y), f32::from_bits(z)]
}

#[inline]
const fn rec_idx(r: &Rec) -> u32 {
    r[3]
}

/// Leaf produced by the partition pass: record range (relative to the subtree slice) and bounds.
struct RawLeaf {
    range: Range<usize>,
    bounds: Bounds3,
}

/// Subtree job waiting to be partitioned.
struct Node {
    range: Range<usize>,
    bounds: Bounds3,
    depth: u8,
}

/// Result of splitting one node: `(offset, count, bounds)` per octant, in octant order.
struct Split {
    children: [(usize, usize, Aabb32); 8],
}

/// Splits one node's records into octants in place (American flag sort, no scratch buffer), or
/// returns `None` if the node is a leaf.
///
/// The in-place pass is not stable. Output stays identical to a stable split because leaf
/// membership and bounds do not depend on order, and [`permute_leaf`] fully re-sorts every leaf.
fn split_node(recs: &mut [Rec], bounds: Bounds3, depth: u8) -> Option<Split> {
    let len = recs.len();
    let extent = bounds.max - bounds.min;
    let max_axis = extent.x.max(extent.y).max(extent.z);
    if len <= MAX_LEAF_POINTS || depth >= MAX_DEPTH || max_axis <= 1e-9 || !max_axis.is_finite() {
        return None;
    }

    let mid = (bounds.min + bounds.max) * 0.5;
    let split = [
        f32_threshold(mid.x),
        f32_threshold(mid.y),
        f32_threshold(mid.z),
    ];
    let mut counts = [0usize; 8];
    let mut child_bounds = [Aabb32::EMPTY; 8];
    for rec in recs.iter() {
        let o = usize::from(octant_of(rec_pos(rec), split));
        if let Some(c) = counts.get_mut(o) {
            *c = c.saturating_add(1);
        }
        if let Some(cb) = child_bounds.get_mut(o) {
            cb.include(rec_pos(rec));
        }
    }

    // Guard against degenerate point clouds where all points land in one octant.
    if counts.iter().filter(|&&c| c > 0).count() <= 1 {
        return None;
    }

    let mut offsets = [0usize; 8];
    let mut ends = [0usize; 8];
    let mut running = 0usize;
    for ((off, end), &c) in offsets.iter_mut().zip(ends.iter_mut()).zip(&counts) {
        *off = running;
        running = running.saturating_add(c);
        *end = running;
    }

    let mut heads = offsets;
    for (bucket, &end) in ends.iter().enumerate() {
        while let Some(&head) = heads.get(bucket).filter(|&&h| h < end) {
            let Some(rec) = recs.get(head) else {
                break;
            };
            let o = usize::from(octant_of(rec_pos(rec), split));
            if o == bucket {
                if let Some(h) = heads.get_mut(bucket) {
                    *h = head.saturating_add(1);
                }
                continue;
            }
            // Move the record to its bucket's next free slot; the displaced record is examined
            // next. Every swap settles one record, so the loop runs at most `len` times.
            let Some(dst) = heads.get_mut(o) else {
                break;
            };
            let target = *dst;
            if target >= len {
                break;
            }
            *dst = target.saturating_add(1);
            recs.swap(head, target);
        }
    }

    let mut children = [(0usize, 0usize, Aabb32::EMPTY); 8];
    for (((child, &off), &count), &cb) in children
        .iter_mut()
        .zip(&offsets)
        .zip(&counts)
        .zip(&child_bounds)
    {
        *child = (off, count, cb);
    }
    Some(Split { children })
}

/// Depth-first partition of one subtree slice; appends leaves in pre-order (octant 0 first).
fn partition_subtree(recs: &mut [Rec], bounds: Bounds3, depth: u8, leaves: &mut Vec<RawLeaf>) {
    let mut stack = vec![Node {
        range: 0..recs.len(),
        bounds,
        depth,
    }];
    while let Some(node) = stack.pop() {
        if node.range.is_empty() {
            continue;
        }
        let Some(slice) = recs.get_mut(node.range.clone()) else {
            continue;
        };
        match split_node(slice, node.bounds, node.depth) {
            None => leaves.push(RawLeaf {
                range: node.range,
                bounds: node.bounds,
            }),
            Some(split) => {
                for &(off, count, cb) in split.children.iter().rev() {
                    if count == 0 {
                        continue;
                    }
                    let start = node.range.start.saturating_add(off);
                    stack.push(Node {
                        range: start..start.saturating_add(count),
                        bounds: cb.to_bounds(),
                        depth: node.depth.saturating_add(1),
                    });
                }
            }
        }
    }
}

/// Sorts one leaf's indices into the deterministic uniform-density LOD prefix order.
///
/// Small leaves keep ascending source order; larger leaves are hash-permuted so any prefix is a
/// spatially uniform subsample.
fn permute_leaf(leaf: &mut [u32], keys: &mut Vec<u64>) {
    if leaf.len() <= PERMUTE_MIN_POINTS {
        leaf.sort_unstable();
        return;
    }
    keys.clear();
    keys.extend(
        leaf.iter()
            .map(|&idx| (u64::from(mix32(idx)) << 32) | u64::from(idx)),
    );
    keys.sort_unstable();
    for (dst, &key) in leaf.iter_mut().zip(keys.iter()) {
        *dst = (key & u64::from(u32::MAX)) as u32;
    }
}

/// Partitions `points` (and optional parallel `pick_ids`) into spatial octree leaves with tight
/// `Bounds3` and uniform-density prefix order inside every leaf.
pub(crate) fn partition_point_octree(
    points: &[Point3D],
    pick_ids: Option<&[[u32; 2]]>,
) -> (Vec<Point3D>, Vec<[u32; 2]>, Vec<OctreeLeaf>) {
    partition_point_octree_with(points, pick_ids, par::enabled_for(points.len()))
}

fn partition_point_octree_with(
    points: &[Point3D],
    pick_ids: Option<&[[u32; 2]]>,
    parallel: bool,
) -> (Vec<Point3D>, Vec<[u32; 2]>, Vec<OctreeLeaf>) {
    // Only the first `u32::MAX + 1` points are addressable by the `u32` record indices.
    let addressable = usize::try_from(u32::MAX).map_or(usize::MAX, |m| m.saturating_add(1));
    let points = points
        .get(..points.len().min(addressable))
        .unwrap_or(points);
    let pick_ids = pick_ids.filter(|p| p.len() == points.len());

    let (recs, leaves) = if parallel {
        par::partition_points(points)
    } else {
        partition_points_sequential(points)
    };
    if recs.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut indices: Vec<u32> = recs.iter().map(rec_idx).collect();
    drop(recs);

    // Leaves tile `indices` in ascending, contiguous pre-order ranges.
    if parallel {
        par::permute_leaves(&mut indices, &leaves);
    } else {
        let mut keys = Vec::new();
        for leaf in &leaves {
            if let Some(slice) = indices.get_mut(leaf.range.clone()) {
                permute_leaf(slice, &mut keys);
            }
        }
    }

    // Zeroed allocations: the OS hands out zero pages lazily instead of a single-threaded fill.
    let mut out_points: Vec<Point3D> = bytemuck::zeroed_vec(indices.len());
    let mut out_picks = vec![[0u32; 2]; if pick_ids.is_some() { indices.len() } else { 0 }];
    if parallel {
        par::gather(points, pick_ids, &indices, &mut out_points, &mut out_picks);
    } else {
        gather_into(points, pick_ids, &indices, &mut out_points, &mut out_picks);
    }

    let mut out_leaves = Vec::with_capacity(leaves.len());
    for leaf in leaves {
        let (Ok(start), Ok(count)) = (
            u32::try_from(leaf.range.start),
            u32::try_from(leaf.range.len()),
        ) else {
            break;
        };
        let radius = ((leaf.bounds.max - leaf.bounds.min) * 0.5).length();
        out_leaves.push(OctreeLeaf {
            start,
            count,
            local_bounds: leaf.bounds,
            radius: if radius.is_finite() { radius } else { 0.0 },
        });
    }
    (out_points, out_picks, out_leaves)
}

/// Collects finite points into records and partitions them depth-first on the calling thread.
fn partition_points_sequential(points: &[Point3D]) -> (Vec<Rec>, Vec<RawLeaf>) {
    let mut recs: Vec<Rec> = Vec::with_capacity(points.len());
    let mut root = Aabb32::EMPTY;
    for (pt, idx) in points.iter().zip(0u32..) {
        if is_finite_point(pt) {
            root.include(pt.position);
            recs.push(rec_new(pt.position, idx));
        }
    }
    let mut leaves = Vec::new();
    if !recs.is_empty() {
        partition_subtree(&mut recs, root.to_bounds(), 0, &mut leaves);
    }
    (recs, leaves)
}

#[inline]
fn is_finite_point(pt: &Point3D) -> bool {
    pt.position.iter().all(|v| v.is_finite())
}

/// Writes `points[indices[i]]` (and pick IDs when present) into the pre-sized output slices.
fn gather_into(
    points: &[Point3D],
    pick_ids: Option<&[[u32; 2]]>,
    indices: &[u32],
    out_points: &mut [Point3D],
    out_picks: &mut [[u32; 2]],
) {
    for (dst, &i) in out_points.iter_mut().zip(indices) {
        if let Some(&pt) = points.get(i as usize) {
            *dst = pt;
        }
    }
    if let Some(pids) = pick_ids {
        for (dst, &i) in out_picks.iter_mut().zip(indices) {
            if let Some(&pid) = pids.get(i as usize) {
                *dst = pid;
            }
        }
    }
}

/// Splits `data` into the disjoint mutable sub-slices covering ascending, non-overlapping `ranges`.
#[cfg_attr(
    not(all(feature = "threaded", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
fn carve<T>(data: &mut [T], ranges: impl Iterator<Item = Range<usize>>) -> Vec<&mut [T]> {
    let mut out = Vec::new();
    let mut rest = data;
    let mut consumed = 0usize;
    for range in ranges {
        let skip = range.start.saturating_sub(consumed).min(rest.len());
        let (_, tail) = rest.split_at_mut(skip);
        let take = range.len().min(tail.len());
        let (slice, tail) = tail.split_at_mut(take);
        rest = tail;
        consumed = consumed.saturating_add(skip).saturating_add(take);
        out.push(slice);
    }
    out
}

#[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
mod par {
    //! Panic-safe scoped work queue for octree builds (identical output to the sequential path).

    use super::{
        Aabb32, MAX_DEPTH, MAX_LEAF_POINTS, Node, Point3D, RawLeaf, Rec, Split, carve,
        f32_threshold, gather_into, is_finite_point, octant_of, partition_points_sequential,
        partition_subtree, permute_leaf, rec_new, split_node,
    };
    use iletki_core::Bounds3;
    use std::sync::{Mutex, MutexGuard};

    /// Clouds below this size are faster to build on the calling thread.
    const PARALLEL_MIN_POINTS: usize = 262_144;
    /// Frontier nodes per worker before handing subtrees to threads (load balancing).
    const JOBS_PER_THREAD: usize = 4;
    /// Points per scan / scatter / gather job.
    const CHUNK_POINTS: usize = 1 << 18;

    /// Source chunk `(first index, points)` and its eight per-octant destination slices.
    type ScatterJob<'p, 'r> = ((u32, &'p [Point3D]), Vec<&'r mut [Rec]>);
    /// Source indices with their output point and pick-ID slices.
    type GatherJob<'a> = (&'a [u32], &'a mut [Point3D], &'a mut [[u32; 2]]);

    fn threads() -> usize {
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    }

    pub(super) fn enabled_for(len: usize) -> bool {
        len >= PARALLEL_MIN_POINTS && threads() > 1
    }

    fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Runs `work` over `jobs` on scoped workers and returns results in job order.
    ///
    /// Workers are spawned with `Builder::spawn_scoped`; if spawning fails, the calling thread
    /// drains the remaining queue on its own. A `None` result marks a job that never completed.
    fn run_jobs<J: Send, R: Send>(jobs: Vec<J>, work: impl Fn(J) -> R + Sync) -> Vec<Option<R>> {
        let n = jobs.len();
        let queue: Mutex<Vec<(usize, J)>> =
            Mutex::new(jobs.into_iter().enumerate().rev().collect());
        let results: Mutex<Vec<Option<R>>> = Mutex::new((0..n).map(|_| None).collect());
        let drain = || {
            loop {
                let next = lock(&queue).pop();
                let Some((idx, job)) = next else {
                    break;
                };
                let out = work(job);
                if let Some(slot) = lock(&results).get_mut(idx) {
                    *slot = Some(out);
                }
            }
        };
        let workers = threads().min(n).saturating_sub(1);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                if std::thread::Builder::new()
                    .spawn_scoped(scope, drain)
                    .is_err()
                {
                    break;
                }
            }
            drain();
        });
        results
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    enum Frontier {
        Leaf(RawLeaf),
        Job(Node),
    }

    /// Root bounds and finite-point count of one scan chunk.
    fn scan_chunk(chunk: &[Point3D]) -> (Aabb32, usize) {
        let mut b = Aabb32::EMPTY;
        let mut n = 0usize;
        for pt in chunk {
            if is_finite_point(pt) {
                b.include(pt.position);
                n = n.saturating_add(1);
            }
        }
        (b, n)
    }

    /// Per-octant counts and bounds of one scan chunk against the root split thresholds.
    fn classify_chunk(chunk: &[Point3D], split: [f32; 3]) -> ([usize; 8], [Aabb32; 8]) {
        let mut counts = [0usize; 8];
        let mut bounds = [Aabb32::EMPTY; 8];
        for pt in chunk {
            if !is_finite_point(pt) {
                continue;
            }
            let o = usize::from(octant_of(pt.position, split));
            if let Some(c) = counts.get_mut(o) {
                *c = c.saturating_add(1);
            }
            if let Some(b) = bounds.get_mut(o) {
                b.include(pt.position);
            }
        }
        (counts, bounds)
    }

    /// Builds the record array with the root already split into octants, scanning, classifying
    /// and scattering `points` in parallel chunks (no scratch buffer: records are written once).
    ///
    /// Returns `None` when the root is a leaf or a job did not complete; the caller then falls
    /// back to the sequential builder.
    fn split_root(points: &[Point3D]) -> Option<(Vec<Rec>, Vec<Frontier>)> {
        let chunks: Vec<(u32, &[Point3D])> = points
            .chunks(CHUNK_POINTS)
            .zip((0u32..).step_by(CHUNK_POINTS))
            .map(|(c, base)| (base, c))
            .collect();

        let mut root = Aabb32::EMPTY;
        let mut total = 0usize;
        for scan in run_jobs(chunks.clone(), |(_, c)| scan_chunk(c)) {
            let (b, n) = scan?;
            root.merge(b);
            total = total.saturating_add(n);
        }
        let root_bounds = root.to_bounds();
        let extent = root_bounds.max - root_bounds.min;
        let max_axis = extent.x.max(extent.y).max(extent.z);
        if total <= MAX_LEAF_POINTS || max_axis <= 1e-9 || !max_axis.is_finite() {
            return None;
        }

        let mid = (root_bounds.min + root_bounds.max) * 0.5;
        let split = [
            f32_threshold(mid.x),
            f32_threshold(mid.y),
            f32_threshold(mid.z),
        ];
        let mut per_chunk = Vec::with_capacity(chunks.len());
        for res in run_jobs(chunks.clone(), |(_, c)| classify_chunk(c, split)) {
            per_chunk.push(res?);
        }
        let mut totals = [0usize; 8];
        let mut child_bounds = [Aabb32::EMPTY; 8];
        for (counts, bounds) in &per_chunk {
            for (((t, &c), cb), &b) in totals
                .iter_mut()
                .zip(counts)
                .zip(child_bounds.iter_mut())
                .zip(bounds)
            {
                *t = t.saturating_add(c);
                cb.merge(b);
            }
        }
        if totals.iter().filter(|&&c| c > 0).count() <= 1 {
            return None;
        }

        // Destination ranges ordered by (octant, chunk): stable, so each chunk owns 8 slices.
        let mut ranges = Vec::with_capacity(per_chunk.len().saturating_mul(8));
        let mut cursor = 0usize;
        for o in 0..8 {
            for (counts, _) in &per_chunk {
                let c = counts.get(o).copied().unwrap_or(0);
                ranges.push((o, cursor..cursor.saturating_add(c)));
                cursor = cursor.saturating_add(c);
            }
        }
        let mut recs = vec![[0u32; 4]; total];
        let mut slices = carve(&mut recs, ranges.iter().map(|(_, r)| r.clone()));
        let n_chunks = per_chunk.len();
        let mut chunk_slices: Vec<Vec<&mut [Rec]>> = (0..n_chunks).map(|_| Vec::new()).collect();
        // `slices` is (octant-major, chunk-minor); regroup per chunk keeping octant order.
        for (pos, slice) in slices.drain(..).enumerate() {
            if let Some(group) = chunk_slices.get_mut(pos % n_chunks.max(1)) {
                group.push(slice);
            }
        }

        let jobs: Vec<ScatterJob<'_, '_>> = chunks.into_iter().zip(chunk_slices).collect();
        let scattered = run_jobs(jobs, |((base, chunk), mut dst)| {
            let mut cursors = [0usize; 8];
            for (pt, idx) in chunk.iter().zip(base..) {
                if !is_finite_point(pt) {
                    continue;
                }
                let o = usize::from(octant_of(pt.position, split));
                let (Some(slice), Some(cur)) = (dst.get_mut(o), cursors.get_mut(o)) else {
                    continue;
                };
                if let Some(rec) = slice.get_mut(*cur) {
                    *rec = rec_new(pt.position, idx);
                }
                *cur = cur.saturating_add(1);
            }
        });
        if scattered.iter().any(Option::is_none) {
            return None;
        }

        let mut frontier = Vec::with_capacity(8);
        let mut start = 0usize;
        for (&count, &cb) in totals.iter().zip(&child_bounds) {
            if count > 0 {
                frontier.push(Frontier::Job(Node {
                    range: start..start.saturating_add(count),
                    bounds: cb.to_bounds(),
                    depth: 1,
                }));
            }
            start = start.saturating_add(count);
        }
        Some((recs, frontier))
    }

    /// Parallel partition: parallel root split, breadth-first frontier rounds split across
    /// workers (keeping pre-order positions), then parallel subtrees spliced back in place.
    pub(super) fn partition_points(points: &[Point3D]) -> (Vec<Rec>, Vec<RawLeaf>) {
        if MAX_DEPTH == 0 {
            return partition_points_sequential(points);
        }
        let Some((mut recs, mut frontier)) = split_root(points) else {
            return partition_points_sequential(points);
        };
        // Keep splitting oversized nodes (one parallel round per level) until every job is at
        // most a fair share of the work, so dense clusters do not serialize on one worker.
        let fair_share = recs
            .len()
            .div_ceil(threads().saturating_mul(JOBS_PER_THREAD))
            .max(MAX_LEAF_POINTS);
        let oversized = |f: &Frontier| matches!(f, Frontier::Job(n) if n.range.len() > fair_share);
        while frontier.iter().any(oversized) {
            let job_nodes: Vec<&Node> = frontier
                .iter()
                .filter_map(|f| match f {
                    Frontier::Job(n) if n.range.len() > fair_share => Some(n),
                    _ => None,
                })
                .collect();
            let slices = carve(&mut recs, job_nodes.iter().map(|n| n.range.clone()));
            let jobs: Vec<(&mut [Rec], Bounds3, u8)> = slices
                .into_iter()
                .zip(&job_nodes)
                .map(|(s, n)| (s, n.bounds, n.depth))
                .collect();
            let mut splits: std::vec::IntoIter<Option<Option<Split>>> =
                run_jobs(jobs, |(slice, bounds, depth)| {
                    split_node(slice, bounds, depth)
                })
                .into_iter();
            drop(job_nodes);

            let mut next = Vec::with_capacity(frontier.len().saturating_add(16));
            for item in frontier {
                let node = match item {
                    Frontier::Job(node) if node.range.len() > fair_share => node,
                    other => {
                        next.push(other);
                        continue;
                    }
                };
                // A leaf node or an incomplete job leaves its range unsplit: keep it as a leaf.
                let Some(split) = splits.next().flatten().flatten() else {
                    next.push(Frontier::Leaf(RawLeaf {
                        range: node.range,
                        bounds: node.bounds,
                    }));
                    continue;
                };
                for &(off, count, cb) in &split.children {
                    if count == 0 {
                        continue;
                    }
                    let start = node.range.start.saturating_add(off);
                    next.push(Frontier::Job(Node {
                        range: start..start.saturating_add(count),
                        bounds: cb.to_bounds(),
                        depth: node.depth.saturating_add(1),
                    }));
                }
            }
            frontier = next;
        }

        let job_nodes: Vec<&Node> = frontier
            .iter()
            .filter_map(|f| match f {
                Frontier::Job(n) => Some(n),
                Frontier::Leaf(_) => None,
            })
            .collect();
        let slices = carve(&mut recs, job_nodes.iter().map(|n| n.range.clone()));
        let jobs: Vec<(&mut [Rec], Bounds3, u8)> = slices
            .into_iter()
            .zip(&job_nodes)
            .map(|(s, n)| (s, n.bounds, n.depth))
            .collect();
        let mut built = run_jobs(jobs, |(slice, bounds, depth)| {
            let mut leaves = Vec::new();
            partition_subtree(slice, bounds, depth, &mut leaves);
            leaves
        })
        .into_iter();
        drop(job_nodes);

        let mut out = Vec::new();
        for item in frontier {
            match item {
                Frontier::Leaf(leaf) => out.push(leaf),
                Frontier::Job(node) => match built.next().flatten() {
                    Some(sub) => {
                        for leaf in sub {
                            let start = node.range.start.saturating_add(leaf.range.start);
                            out.push(RawLeaf {
                                range: start..start.saturating_add(leaf.range.len()),
                                bounds: leaf.bounds,
                            });
                        }
                    }
                    None => out.push(RawLeaf {
                        range: node.range,
                        bounds: node.bounds,
                    }),
                },
            }
        }
        (recs, out)
    }

    /// Permutes every leaf in parallel over disjoint, contiguous leaf groups.
    pub(super) fn permute_leaves(indices: &mut [u32], leaves: &[RawLeaf]) {
        let group_points = indices
            .len()
            .div_ceil(threads().saturating_mul(JOBS_PER_THREAD))
            .max(MAX_LEAF_POINTS);
        let mut groups: Vec<Vec<&mut [u32]>> = Vec::new();
        let mut current: Vec<&mut [u32]> = Vec::new();
        let mut current_len = 0usize;
        for slice in carve(indices, leaves.iter().map(|l| l.range.clone())) {
            current_len = current_len.saturating_add(slice.len());
            current.push(slice);
            if current_len >= group_points {
                groups.push(std::mem::take(&mut current));
                current_len = 0;
            }
        }
        if !current.is_empty() {
            groups.push(current);
        }
        run_jobs(groups, |group| {
            let mut keys = Vec::new();
            for leaf in group {
                permute_leaf(leaf, &mut keys);
            }
        });
    }

    /// Gathers reordered points and pick IDs into the output slices in parallel chunks.
    pub(super) fn gather(
        points: &[Point3D],
        pick_ids: Option<&[[u32; 2]]>,
        indices: &[u32],
        out_points: &mut [Point3D],
        out_picks: &mut [[u32; 2]],
    ) {
        let mut pick_chunks = out_picks.chunks_mut(CHUNK_POINTS);
        let jobs: Vec<GatherJob<'_>> = indices
            .chunks(CHUNK_POINTS)
            .zip(out_points.chunks_mut(CHUNK_POINTS))
            .map(|(idx, pts)| (idx, pts, pick_chunks.next().unwrap_or_default()))
            .collect();
        run_jobs(jobs, |(idx, pts, picks)| {
            gather_into(points, pick_ids, idx, pts, picks);
        });
    }
}

#[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
mod par {
    //! Sequential stand-in when `threaded` is off or on `wasm32`.

    use super::{Point3D, RawLeaf, Rec, gather_into, partition_points_sequential, permute_leaf};

    pub(super) const fn enabled_for(_len: usize) -> bool {
        false
    }

    pub(super) fn partition_points(points: &[Point3D]) -> (Vec<Rec>, Vec<RawLeaf>) {
        partition_points_sequential(points)
    }

    pub(super) fn permute_leaves(indices: &mut [u32], leaves: &[RawLeaf]) {
        let mut keys = Vec::new();
        for leaf in leaves {
            if let Some(slice) = indices.get_mut(leaf.range.clone()) {
                permute_leaf(slice, &mut keys);
            }
        }
    }

    pub(super) fn gather(
        points: &[Point3D],
        pick_ids: Option<&[[u32; 2]]>,
        indices: &[u32],
        out_points: &mut [Point3D],
        out_picks: &mut [[u32; 2]],
    ) {
        gather_into(points, pick_ids, indices, out_points, out_picks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iletki_core::PickId;

    /// Original `f64` builder kept verbatim as the bit-exact reference for the optimized paths.
    fn reference_partition(
        points: &[Point3D],
        pick_ids: Option<&[[u32; 2]]>,
    ) -> (Vec<Point3D>, Vec<[u32; 2]>, Vec<OctreeLeaf>) {
        if points.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let has_picks = pick_ids.is_some_and(|p| p.len() == points.len());
        let pos = |pt: &Point3D| {
            Vec3::new(
                f64::from(pt.position[0]),
                f64::from(pt.position[1]),
                f64::from(pt.position[2]),
            )
        };
        let mut indices: Vec<u32> = Vec::new();
        let mut root_bounds = Bounds3::EMPTY;
        for (idx, pt) in points.iter().enumerate() {
            let p = pos(pt);
            if p.is_finite() {
                root_bounds.include(p);
                indices.push(idx as u32);
            }
        }
        if indices.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let mut leaves: Vec<(Range<usize>, Bounds3)> = Vec::new();
        let mut stack: Vec<(Range<usize>, Bounds3, u8)> = vec![(0..indices.len(), root_bounds, 0)];
        while let Some((range, bounds, depth)) = stack.pop() {
            let len = range.len();
            if len == 0 {
                continue;
            }
            let extent = bounds.max - bounds.min;
            let max_axis = extent.x.max(extent.y).max(extent.z);
            if len <= MAX_LEAF_POINTS
                || depth >= MAX_DEPTH
                || max_axis <= 1e-9
                || !max_axis.is_finite()
            {
                leaves.push((range, bounds));
                continue;
            }
            let mid = (bounds.min + bounds.max) * 0.5;
            let oct_of = |p: Vec3| {
                usize::from(p.x >= mid.x)
                    | (usize::from(p.y >= mid.y) << 1)
                    | (usize::from(p.z >= mid.z) << 2)
            };
            let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); 8];
            let mut child_bounds = [Bounds3::EMPTY; 8];
            for &i in &indices[range.clone()] {
                let p = pos(&points[i as usize]);
                let o = oct_of(p);
                buckets[o].push(i);
                child_bounds[o].include(p);
            }
            if buckets.iter().filter(|b| !b.is_empty()).count() <= 1 {
                leaves.push((range, bounds));
                continue;
            }
            let mut cursor = range.start;
            let mut children = Vec::new();
            for (o, bucket) in buckets.iter().enumerate() {
                indices[cursor..cursor + bucket.len()].copy_from_slice(bucket);
                if !bucket.is_empty() {
                    children.push((cursor..cursor + bucket.len(), child_bounds[o]));
                }
                cursor += bucket.len();
            }
            for (r, b) in children.into_iter().rev() {
                stack.push((r, b, depth + 1));
            }
        }
        let mut out_points = Vec::new();
        let mut out_picks = Vec::new();
        let mut out_leaves = Vec::new();
        for (range, bounds) in leaves {
            let leaf_indices = &mut indices[range];
            if leaf_indices.len() > 64 {
                leaf_indices.sort_unstable_by_key(|&idx| (mix32(idx), idx));
            }
            let start = out_points.len() as u32;
            for &i in leaf_indices.iter() {
                out_points.push(points[i as usize]);
                if has_picks && let Some(p) = pick_ids {
                    out_picks.push(p[i as usize]);
                }
            }
            let radius = ((bounds.max - bounds.min) * 0.5).length();
            out_leaves.push(OctreeLeaf {
                start,
                count: leaf_indices.len() as u32,
                local_bounds: bounds,
                radius,
            });
        }
        (out_points, out_picks, out_leaves)
    }

    fn assert_identical(
        a: &(Vec<Point3D>, Vec<[u32; 2]>, Vec<OctreeLeaf>),
        b: &(Vec<Point3D>, Vec<[u32; 2]>, Vec<OctreeLeaf>),
    ) {
        assert_eq!(a.0, b.0, "reordered points differ");
        assert_eq!(a.1, b.1, "reordered pick IDs differ");
        assert_eq!(a.2.len(), b.2.len(), "leaf count differs");
        for (la, lb) in a.2.iter().zip(&b.2) {
            assert_eq!((la.start, la.count), (lb.start, lb.count));
            assert_eq!(la.local_bounds, lb.local_bounds);
            assert_eq!(la.radius.to_bits(), lb.radius.to_bits());
        }
    }

    /// Clustered LiDAR-like cloud with hostile values, exact-midpoint ties and duplicates.
    fn hostile_cloud(count: usize, seed: u32) -> (Vec<Point3D>, Vec<[u32; 2]>) {
        let mut pts = Vec::with_capacity(count);
        let mut picks = Vec::with_capacity(count);
        for i in 0..count {
            let h = mix32(i as u32 ^ seed);
            let u = (h & 0xffff) as f32 / 65_535.0;
            let v = (h >> 16) as f32 / 65_535.0;
            let w = (mix32(h) & 0xffff) as f32 / 65_535.0;
            let position = match i % 97 {
                0 => [f32::NAN, 1.0, 2.0],
                1 => [f32::INFINITY, 0.0, 0.0],
                // Exactly on the root midpoint planes.
                2 => [250.0, 125.0, 12.5],
                3 => [-0.0, 0.0, 0.0],
                _ if i % 5 == 0 => [u * 20.0 + 100.0, v * 20.0, w],
                _ => [u * 500.0, v * 250.0, w * 25.0 + (u * 7.0).sin()],
            };
            pts.push(Point3D::with_scalar(position, [200, 180, 160, 255], w));
            picks.push(PickId::new(4, i as u32 + 1, 0).to_rg32u());
        }
        (pts, picks)
    }

    #[test]
    fn octree_subdivides_large_cloud_and_preserves_all_points_and_picks() {
        let count = MAX_LEAF_POINTS * 3 + 123;
        let mut pts = Vec::with_capacity(count);
        let mut picks = Vec::with_capacity(count);
        for i in 0..count {
            let x = ((i * 73) % 1000) as f32 * 0.1;
            let y = ((i * 137) % 1000) as f32 * 0.1;
            let z = ((i * 251) % 1000) as f32 * 0.1;
            pts.push(Point3D::with_scalar([x, y, z], [200, 180, 160, 255], z));
            picks.push(PickId::new(4, i as u32 + 1, 0).to_rg32u());
        }

        let (out_pts, out_picks, leaves) = partition_point_octree(&pts, Some(&picks));
        assert_eq!(out_pts.len(), count);
        assert_eq!(out_picks.len(), count);
        assert!(
            leaves.len() >= 4,
            "expected multiple octree leaves, got {}",
            leaves.len()
        );
        let sum: usize = leaves.iter().map(|l| l.count as usize).sum();
        assert_eq!(sum, count);
        for leaf in &leaves {
            assert!(!leaf.local_bounds.is_empty());
            assert!(leaf.count as usize <= MAX_LEAF_POINTS);
        }

        let mut in_ids: Vec<[u32; 2]> = picks;
        let mut out_ids: Vec<[u32; 2]> = out_picks;
        in_ids.sort_unstable();
        out_ids.sort_unstable();
        assert_eq!(in_ids, out_ids);
    }

    #[test]
    fn octree_handles_degenerate_and_nan_points_safely() {
        let pts = vec![
            Point3D::new([f32::NAN, 0.0, 0.0], [255; 4]),
            Point3D::new([1.0, 2.0, 3.0], [255; 4]),
            Point3D::new([1.0, 2.0, 3.0], [255; 4]),
        ];
        let (out_pts, out_picks, leaves) = partition_point_octree(&pts, None);
        assert_eq!(out_pts.len(), 2);
        assert!(out_picks.is_empty());
        assert_eq!(leaves.len(), 1);
    }

    #[test]
    fn f32_threshold_reproduces_f64_midpoint_comparison() {
        let mids = [
            0.0,
            -0.0,
            1.0,
            0.1,
            -0.1,
            1e-30,
            661_234.567_891_234,
            f64::from(f32::MAX),
            f64::from(f32::MIN_POSITIVE) * 0.5,
            (f64::from(1.0_f32) + f64::from(1.0_f32.next_up())) * 0.5,
        ];
        for m in mids {
            let c = f32_threshold(m);
            let base = m as f32;
            let mut probe = base.next_down().next_down();
            for _ in 0..5 {
                assert_eq!(
                    f64::from(probe) >= m,
                    probe >= c,
                    "mid {m:e}: probe {probe:e} vs threshold {c:e}"
                );
                probe = probe.next_up();
            }
        }
    }

    #[test]
    fn optimized_build_is_bit_exact_with_reference_sequential_and_parallel() {
        for (count, seed, with_picks) in [
            (0usize, 1u32, true),
            (1, 2, true),
            (MAX_LEAF_POINTS, 3, false),
            (MAX_LEAF_POINTS * 9 + 17, 4, true),
            (300_000, 5, true),
            (300_000, 6, false),
        ] {
            let (pts, picks) = hostile_cloud(count, seed);
            let picks = with_picks.then_some(picks.as_slice());
            let reference = reference_partition(&pts, picks);
            let sequential = partition_point_octree_with(&pts, picks, false);
            let parallel = partition_point_octree_with(&pts, picks, true);
            assert_identical(&reference, &sequential);
            assert_identical(&reference, &parallel);
        }

        // Degenerate root (all points equal) and a single dense octant both fall back cleanly.
        let dup = vec![Point3D::new([5.0, 5.0, 5.0], [255; 4]); 300_000];
        let mut one_octant = dup.clone();
        if let Some(p) = one_octant.last_mut() {
            p.position = [5.0, 5.0, 5.000_001];
        }
        for pts in [dup, one_octant] {
            let reference = reference_partition(&pts, None);
            assert_identical(&reference, &partition_point_octree_with(&pts, None, false));
            assert_identical(&reference, &partition_point_octree_with(&pts, None, true));
        }
    }

    #[test]
    fn mismatched_pick_ids_are_dropped_not_misaligned() {
        let (pts, picks) = hostile_cloud(5_000, 7);
        let (out_pts, out_picks, _) = partition_point_octree(&pts, Some(&picks[..10]));
        assert!(!out_pts.is_empty());
        assert!(out_picks.is_empty());
    }
}
