//! Spatial octree partitioning and uniform-density prefix ordering for 3D point clouds.
//!
//! Each uploaded [`crate::PointCloud`] is partitioned into spatially localized octree leaves (up to
//! [`MAX_LEAF_POINTS`] points per leaf) with tight `f64` bounding boxes. Within each leaf, points
//! are deterministically permuted via a fast bijective hash so drawing any prefix `0..k` yields a
//! spatially uniform screen-space LOD subsample with zero extra GPU memory.

use crate::Point3D;
use iletki_core::{Bounds3, Vec3};
use std::ops::Range;

/// Maximum points stored in one octree leaf before subdividing (unless `MAX_DEPTH` is reached).
pub(crate) const MAX_LEAF_POINTS: usize = 16_384;
/// Maximum octree subdivision depth.
const MAX_DEPTH: u8 = 8;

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

/// Partitions `points` (and optional parallel `pick_ids`) into spatial octree leaves with tight
/// `Bounds3` and uniform-density prefix order inside every leaf.
pub(crate) fn partition_point_octree(
    points: &[Point3D],
    pick_ids: Option<&[[u32; 2]]>,
) -> (Vec<Point3D>, Vec<[u32; 2]>, Vec<OctreeLeaf>) {
    if points.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let has_picks = pick_ids.is_some_and(|p| p.len() == points.len());

    let mut indices: Vec<u32> = Vec::with_capacity(points.len());
    let mut root_bounds = Bounds3::EMPTY;
    for (idx, pt) in points.iter().enumerate() {
        let Ok(idx_u32) = u32::try_from(idx) else {
            break;
        };
        let p = Vec3::new(
            f64::from(pt.position[0]),
            f64::from(pt.position[1]),
            f64::from(pt.position[2]),
        );
        if p.is_finite() {
            root_bounds.include(p);
            indices.push(idx_u32);
        }
    }
    if indices.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let mut leaves: Vec<(Range<usize>, Bounds3)> = Vec::new();
    let mut stack: Vec<(Range<usize>, Bounds3, u8)> = vec![(0..indices.len(), root_bounds, 0)];
    let mut scratch: Vec<u32> = Vec::new();

    while let Some((range, bounds, depth)) = stack.pop() {
        let len = range.end.saturating_sub(range.start);
        if len == 0 {
            continue;
        }
        let extent = bounds.max - bounds.min;
        let max_axis = extent.x.max(extent.y).max(extent.z);
        if len <= MAX_LEAF_POINTS || depth >= MAX_DEPTH || max_axis <= 1e-9 || !max_axis.is_finite()
        {
            leaves.push((range, bounds));
            continue;
        }

        let mid = (bounds.min + bounds.max) * 0.5;
        let mut counts = [0usize; 8];
        let mut child_bounds = [Bounds3::EMPTY; 8];

        if let Some(slice) = indices.get(range.clone()) {
            for &pt_idx in slice {
                let Some(pt) = points.get(pt_idx as usize) else {
                    continue;
                };
                let p = Vec3::new(
                    f64::from(pt.position[0]),
                    f64::from(pt.position[1]),
                    f64::from(pt.position[2]),
                );
                let oct = usize::from(p.x >= mid.x)
                    | (usize::from(p.y >= mid.y) << 1)
                    | (usize::from(p.z >= mid.z) << 2);
                if let Some(c) = counts.get_mut(oct) {
                    *c = c.saturating_add(1);
                }
                if let Some(cb) = child_bounds.get_mut(oct) {
                    cb.include(p);
                }
            }
        }

        // Guard against degenerate point clouds where all points land in one octant.
        let non_empty = counts.iter().filter(|&&c| c > 0).count();
        if non_empty <= 1 {
            leaves.push((range, bounds));
            continue;
        }

        let mut offsets = [0usize; 8];
        let mut running = 0usize;
        for oct in 0..8 {
            if let (Some(off), Some(&c)) = (offsets.get_mut(oct), counts.get(oct)) {
                *off = running;
                running = running.saturating_add(c);
            }
        }

        scratch.resize(len, 0);
        let mut cursors = offsets;
        if let Some(slice) = indices.get(range.clone()) {
            for &pt_idx in slice {
                let Some(pt) = points.get(pt_idx as usize) else {
                    continue;
                };
                let oct = usize::from(f64::from(pt.position[0]) >= mid.x)
                    | (usize::from(f64::from(pt.position[1]) >= mid.y) << 1)
                    | (usize::from(f64::from(pt.position[2]) >= mid.z) << 2);
                if let Some(cur) = cursors.get_mut(oct) {
                    if let Some(dst) = scratch.get_mut(*cur) {
                        *dst = pt_idx;
                    }
                    *cur = cur.saturating_add(1);
                }
            }
        }
        if let Some(dst) = indices.get_mut(range.clone())
            && dst.len() == scratch.len()
        {
            dst.copy_from_slice(&scratch);
        }

        for oct in (0..8).rev() {
            let count = counts.get(oct).copied().unwrap_or(0);
            if count == 0 {
                continue;
            }
            let off = offsets.get(oct).copied().unwrap_or(0);
            let child_range = range.start.saturating_add(off)
                ..range.start.saturating_add(off).saturating_add(count);
            let cb = child_bounds.get(oct).copied().unwrap_or(Bounds3::EMPTY);
            stack.push((child_range, cb, depth.saturating_add(1)));
        }
    }

    // Deterministically hash-permute each leaf so any prefix `0..k` is a spatially uniform LOD.
    let mut out_points = Vec::with_capacity(indices.len());
    let mut out_picks = if has_picks {
        Vec::with_capacity(indices.len())
    } else {
        Vec::new()
    };
    let mut out_leaves = Vec::with_capacity(leaves.len());

    for (range, bounds) in leaves {
        let Some(leaf_indices) = indices.get_mut(range.clone()) else {
            continue;
        };
        if leaf_indices.len() > 64 {
            leaf_indices.sort_unstable_by_key(|&idx| (mix32(idx), idx));
        }
        let Ok(start) = u32::try_from(out_points.len()) else {
            break;
        };
        let Ok(count) = u32::try_from(leaf_indices.len()) else {
            continue;
        };
        for &pt_idx in leaf_indices.iter() {
            if let Some(&pt) = points.get(pt_idx as usize) {
                out_points.push(pt);
            }
            if has_picks
                && let Some(pids) = pick_ids
                && let Some(&pid) = pids.get(pt_idx as usize)
            {
                out_picks.push(pid);
            }
        }
        let radius = ((bounds.max - bounds.min) * 0.5).length();
        out_leaves.push(OctreeLeaf {
            start,
            count,
            local_bounds: bounds,
            radius: if radius.is_finite() { radius } else { 0.0 },
        });
    }

    (out_points, out_picks, out_leaves)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iletki_core::PickId;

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
}
