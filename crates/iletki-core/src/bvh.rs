//! Zero-dependency double-precision (`f64`) Bounding Volume Hierarchy (BVH) for sub-10 µs
//! analytical 3D raycasting, proximity queries and precision CAD snapping.
//!
//! Architecture:
//! - [`TriangleBvh`] is an immutable bottom-level acceleration structure (BLAS) storing local
//!   `f64` triangles and optional CAD wireframe edges in a 64-byte-aligned flat SAH node array.
//! - [`SceneBvh`] is a two-level top-level acceleration structure (TLAS) over [`SceneInstance`]s
//!   anchored at `f64` world origins. Moving or hiding chunks rebuilds only the lightweight TLAS
//!   while repeated/instanced parts share a single [`Arc<TriangleBvh>`].
//! - All queries use iterative fixed-stack traversal (`0` heap allocations per raycast), honor
//!   active world-space section [`Plane`]s and guard against non-finite or degenerate geometry.

use crate::math::{Bounds3, Plane, Ray, Vec3};
use crate::mode::PickId;
use std::sync::Arc;

const SAH_BINS: usize = 8;
const LEAF_MAX_PRIMS: usize = 4;
const MAX_TREE_DEPTH: usize = 60;
const TRAVERSAL_STACK_CAP: usize = 64;
const CLIP_EPS: f64 = 1e-9;

/// Single `f64` triangle primitive stored inside a [`TriangleBvh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhTriangle {
    /// First triangle corner in chunk-local `f64` space.
    pub a: Vec3,
    /// Second triangle corner in chunk-local `f64` space.
    pub b: Vec3,
    /// Third triangle corner in chunk-local `f64` space.
    pub c: Vec3,
    /// Owning 64-bit CAD pick ID `(layer, object, sub)`.
    pub pick_id: PickId,
    /// Original triangle index in the source mesh.
    pub tri_index: u32,
}

impl BvhTriangle {
    /// Creates a new triangle primitive if all three corners are finite.
    #[must_use]
    pub fn new(a: Vec3, b: Vec3, c: Vec3, pick_id: PickId, tri_index: u32) -> Option<Self> {
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            return None;
        }
        Some(Self {
            a,
            b,
            c,
            pick_id,
            tri_index,
        })
    }

    /// Axis-aligned bounding box of this triangle.
    #[must_use]
    pub fn bounds(&self) -> Bounds3 {
        Bounds3 {
            min: self.a.min(self.b).min(self.c),
            max: self.a.max(self.b).max(self.c),
        }
    }

    /// Centroid of this triangle.
    #[must_use]
    pub fn centroid(&self) -> Vec3 {
        (self.a + self.b + self.c) * (1.0 / 3.0)
    }

    /// Unnormalized cross product `(b - a) × (c - a)` (twice the triangle area vector).
    #[must_use]
    pub fn area_vector(&self) -> Vec3 {
        (self.b - self.a).cross(self.c - self.a)
    }

    /// Unit geometric normal, or `None` if degenerate.
    #[must_use]
    pub fn normal(&self) -> Option<Vec3> {
        self.area_vector().normalized()
    }
}

/// Single `f64` line-segment edge primitive stored inside a [`TriangleBvh`] for CAD snapping and
/// edge selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhEdge {
    /// Start endpoint in chunk-local `f64` space.
    pub a: Vec3,
    /// End endpoint in chunk-local `f64` space.
    pub b: Vec3,
    /// Owning 64-bit CAD pick ID `(layer, object, sub)`.
    pub pick_id: PickId,
    /// Original edge index in the source mesh.
    pub edge_index: u32,
}

impl BvhEdge {
    /// Creates a new edge primitive if both endpoints are finite and distinct.
    #[must_use]
    pub fn new(a: Vec3, b: Vec3, pick_id: PickId, edge_index: u32) -> Option<Self> {
        if !a.is_finite() || !b.is_finite() || (b - a).length_squared() <= 1e-24 {
            return None;
        }
        Some(Self {
            a,
            b,
            pick_id,
            edge_index,
        })
    }

    /// Axis-aligned bounding box of this edge.
    #[must_use]
    pub fn bounds(&self) -> Bounds3 {
        Bounds3::from_corners(self.a, self.b)
    }

    /// Exact midpoint `(a + b) * 0.5`.
    #[must_use]
    pub fn midpoint(&self) -> Vec3 {
        (self.a + self.b) * 0.5
    }
}

/// Result of an analytical `f64` ray-triangle intersection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Ray parameter `t >= 0.0` such that `point == ray.at(t)`.
    pub t: f64,
    /// Exact `f64` world-space intersection point.
    pub point: Vec3,
    /// Unit geometric normal oriented toward the ray origin (`normal · ray.direction <= 0`).
    pub normal: Vec3,
    /// `true` if the ray struck the counter-clockwise front face of the triangle.
    pub front_facing: bool,
    /// Barycentric coordinates `[w, u, v]` summing to `1.0` for triangle corners `[a, b, c]`.
    pub barycentric: [f64; 3],
    /// 64-bit pick ID carried by the hit triangle.
    pub pick_id: PickId,
    /// Scene instance identifier (e.g. chunk slot index) when queried through [`SceneBvh`].
    pub instance_id: u32,
    /// Triangle index within the owning [`TriangleBvh`].
    pub triangle_index: u32,
    /// Exact `f64` world-space vertices `[a, b, c]` of the hit triangle.
    pub vertices: [Vec3; 3],
}

/// Compact 64-byte flat BVH node in preorder DFS layout.
///
/// For internal nodes (`count == 0`), the left child immediately follows at `node_idx + 1` and
/// the right child lives at `second_or_first`. For leaf nodes (`count > 0`), primitives live in
/// `second_or_first..(second_or_first + count)`.
#[derive(Debug, Clone, Copy)]
struct BvhNode {
    bounds: Bounds3,
    second_or_first: u32,
    count: u32,
}

impl BvhNode {
    #[inline]
    const fn is_leaf(&self) -> bool {
        self.count > 0
    }
}

/// Parameters describing a conical/cylindrical screen-space pick volume around a cursor ray.
///
/// At distance `t >= 0` along `ray`, the pick radius is `base_radius + t * tan_half_angle`.
/// Setting `tan_half_angle == 0.0` models an orthographic pick cylinder; setting
/// `base_radius == 0.0` models a perspective pick cone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayCone {
    /// World-space cursor ray.
    pub ray: Ray,
    /// Pick radius at `t = 0.0` (world units).
    pub base_radius: f64,
    /// Cone half-angle tangent (`world_radius_growth / unit_t`, `>= 0.0`).
    pub tan_half_angle: f64,
    /// Maximum ray distance `t_max` (`> 0.0`).
    pub max_t: f64,
}

impl RayCone {
    /// Returns the world-space cone radius at ray parameter `t >= 0.0`.
    #[inline]
    #[must_use]
    pub fn radius_at(&self, t: f64) -> f64 {
        self.base_radius + t.max(0.0) * self.tan_half_angle
    }

    /// Conservative intersection test between this ray cone and `bounds`.
    ///
    /// Computes the closest point along `[0, max_t]` to the box center and inflates the box by
    /// the cone radius at the farthest point of the box along the ray.
    #[must_use]
    pub fn intersects_bounds(&self, bounds: Bounds3) -> Option<f64> {
        if bounds.is_empty() || !self.max_t.is_finite() || self.max_t <= 0.0 {
            return None;
        }
        let center = bounds.center()?;
        let extent = bounds.size() * 0.5;
        let t_center = (center - self.ray.origin).dot(self.ray.direction);
        let proj_half = extent.x * self.ray.direction.x.abs()
            + extent.y * self.ray.direction.y.abs()
            + extent.z * self.ray.direction.z.abs();
        let t_far = (t_center + proj_half).clamp(0.0, self.max_t);
        if t_center + proj_half < 0.0 || t_center - proj_half > self.max_t {
            return None;
        }
        let r = self.radius_at(t_far);
        let pad = Vec3::splat(r);
        let inflated = Bounds3 {
            min: bounds.min - pad,
            max: bounds.max + pad,
        };
        inflated
            .intersect_ray(self.ray, self.max_t)
            .map(|(t_near, _)| t_near)
    }
}

#[derive(Clone, Copy)]
struct BuildPrim {
    bounds: Bounds3,
    centroid: Vec3,
    index: u32,
}

#[derive(Clone, Copy)]
struct SahBin {
    bounds: Bounds3,
    count: u32,
}

impl SahBin {
    const EMPTY: Self = Self {
        bounds: Bounds3::EMPTY,
        count: 0,
    };
}

/// Builds a flat preorder SAH BVH over `prims`, reordering `prims` in-place so each leaf stores a
/// contiguous slice. Returns `(nodes, ordered_indices)`.
fn build_flat_bvh(mut prims: Vec<BuildPrim>) -> (Vec<BvhNode>, Vec<u32>) {
    if prims.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut nodes = Vec::with_capacity(prims.len().saturating_mul(2).min(1 << 24));
    let prim_count = prims.len();
    build_node(&mut prims, 0, prim_count, 0, &mut nodes);
    let ordered = prims.into_iter().map(|p| p.index).collect();
    (nodes, ordered)
}

#[inline]
fn axis_coord(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn build_node(
    prims: &mut [BuildPrim],
    start: usize,
    end: usize,
    depth: usize,
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let node_idx = nodes.len() as u32;
    let mut bounds = Bounds3::EMPTY;
    let mut centroid_bounds = Bounds3::EMPTY;
    if let Some(slice) = prims.get(start..end) {
        for p in slice {
            bounds.include_bounds(p.bounds);
            centroid_bounds.include(p.centroid);
        }
    }
    let count = end.saturating_sub(start);
    nodes.push(BvhNode {
        bounds,
        second_or_first: start as u32,
        count: count as u32,
    });

    if count <= LEAF_MAX_PRIMS || depth >= MAX_TREE_DEPTH {
        return node_idx;
    }

    let c_size = centroid_bounds.size();
    let max_extent = c_size.x.max(c_size.y).max(c_size.z);
    if !max_extent.is_finite() || max_extent <= 1e-12 {
        return node_idx;
    }

    // Evaluate 8-bin SAH across all 3 axes.
    let parent_area = bounds.surface_area();
    let mut best_cost = f64::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0_f64;

    if parent_area > 1e-18 {
        for axis in 0..3usize {
            let min_c = axis_coord(centroid_bounds.min, axis);
            let extent = axis_coord(c_size, axis);
            if extent <= 1e-12 {
                continue;
            }
            let scale = (SAH_BINS as f64) / extent;
            let mut bins = [SahBin::EMPTY; SAH_BINS];
            if let Some(slice) = prims.get(start..end) {
                for p in slice {
                    let b = ((axis_coord(p.centroid, axis) - min_c) * scale)
                        .floor()
                        .clamp(0.0, (SAH_BINS - 1) as f64) as usize;
                    if let Some(bin) = bins.get_mut(b) {
                        bin.count += 1;
                        bin.bounds.include_bounds(p.bounds);
                    }
                }
            }

            // Prefix/suffix sweeps over the SAH_BINS - 1 split planes.
            let mut left_area = [0.0_f64; SAH_BINS - 1];
            let mut left_count = [0u32; SAH_BINS - 1];
            let mut acc_bounds = Bounds3::EMPTY;
            let mut acc_count = 0u32;
            for i in 0..(SAH_BINS - 1) {
                if let Some(bin) = bins.get(i) {
                    acc_count += bin.count;
                    acc_bounds.include_bounds(bin.bounds);
                }
                if let Some(la) = left_area.get_mut(i) {
                    *la = acc_bounds.surface_area();
                }
                if let Some(lc) = left_count.get_mut(i) {
                    *lc = acc_count;
                }
            }

            let mut right_bounds = Bounds3::EMPTY;
            let mut right_count = 0u32;
            for i in (0..(SAH_BINS - 1)).rev() {
                if let Some(bin) = bins.get(i + 1) {
                    right_count += bin.count;
                    right_bounds.include_bounds(bin.bounds);
                }
                let lc = left_count.get(i).copied().unwrap_or(0);
                if lc == 0 || right_count == 0 {
                    continue;
                }
                let la = left_area.get(i).copied().unwrap_or(0.0);
                let ra = right_bounds.surface_area();
                let cost = f64::from(lc) * la + f64::from(right_count) * ra;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = min_c + ((i + 1) as f64) * (extent / (SAH_BINS as f64));
                }
            }
        }
    }

    // Partition primitives around the SAH split (falling back to median split along longest axis).
    let mid = if best_cost.is_finite() {
        partition_range(prims, start, end, best_axis, best_split_pos)
    } else {
        let axis = if c_size.x >= c_size.y && c_size.x >= c_size.z {
            0
        } else if c_size.y >= c_size.z {
            1
        } else {
            2
        };
        let split = axis_coord(centroid_bounds.min, axis) + axis_coord(c_size, axis) * 0.5;
        partition_range(prims, start, end, axis, split)
    };

    let split_idx = if mid <= start || mid >= end {
        start + count / 2
    } else {
        mid
    };
    if split_idx <= start || split_idx >= end {
        return node_idx;
    }

    // Preorder DFS: left child is placed immediately at `node_idx + 1`.
    let _left = build_node(prims, start, split_idx, depth + 1, nodes);
    let right = build_node(prims, split_idx, end, depth + 1, nodes);
    if let Some(node) = nodes.get_mut(node_idx as usize) {
        node.second_or_first = right;
        node.count = 0;
    }
    node_idx
}

fn partition_range(
    prims: &mut [BuildPrim],
    start: usize,
    end: usize,
    axis: usize,
    split_pos: f64,
) -> usize {
    let mut i = start;
    let mut j = end;
    while i < j {
        let go_left = prims
            .get(i)
            .is_some_and(|p| axis_coord(p.centroid, axis) < split_pos);
        if go_left {
            i += 1;
        } else {
            j -= 1;
            if i < j && j < prims.len() {
                prims.swap(i, j);
            }
        }
    }
    i
}

/// Exact `f64` Möller–Trumbore ray-triangle intersection (two-sided, returning `(t, u, v, front)`).
#[inline]
pub(crate) fn intersect_triangle_f64(
    ray: Ray,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    t_max: f64,
) -> Option<(f64, f64, f64, bool)> {
    let e1 = b - a;
    let e2 = c - a;
    let pvec = ray.direction.cross(e2);
    let det = e1.dot(pvec);
    if !det.is_finite() || det.abs() <= 1e-18 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = ray.origin - a;
    let u = tvec.dot(pvec) * inv_det;
    if !(-1e-11..=1.0 + 1e-11).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = ray.direction.dot(qvec) * inv_det;
    if v < -1e-11 || (u + v) > 1.0 + 1e-11 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if !t.is_finite() || t < 0.0 || t > t_max {
        return None;
    }
    let u_clamped = u.clamp(0.0, 1.0);
    let v_clamped = v.clamp(0.0, 1.0 - u_clamped);
    Some((t, u_clamped, v_clamped, det > 0.0))
}

#[inline]
fn point_passes_clip_planes(world_pt: Vec3, clip_planes: &[Plane]) -> bool {
    clip_planes
        .iter()
        .all(|plane| plane.signed_distance(world_pt) >= -CLIP_EPS)
}

/// Bottom-level `f64` SAH BVH over local-space triangles and optional CAD wireframe edges.
#[derive(Debug, Clone, Default)]
pub struct TriangleBvh {
    nodes: Vec<BvhNode>,
    triangles: Vec<BvhTriangle>,
    edges: Vec<BvhEdge>,
    edge_nodes: Vec<BvhNode>,
    bounds: Bounds3,
}

impl TriangleBvh {
    /// Builds a [`TriangleBvh`] from `triangles` and optional CAD `edges`.
    ///
    /// Invalid/non-finite primitives are safely skipped.
    #[must_use]
    pub fn build(triangles: Vec<BvhTriangle>, edges: Vec<BvhEdge>) -> Self {
        let mut tri_prims = Vec::with_capacity(triangles.len());
        let mut overall = Bounds3::EMPTY;
        for (i, tri) in triangles.iter().enumerate() {
            let b = tri.bounds();
            if b.is_empty() {
                continue;
            }
            overall.include_bounds(b);
            tri_prims.push(BuildPrim {
                bounds: b,
                centroid: tri.centroid(),
                index: i as u32,
            });
        }
        let (nodes, tri_order) = build_flat_bvh(tri_prims);
        let ordered_tris: Vec<BvhTriangle> = tri_order
            .into_iter()
            .filter_map(|idx| triangles.get(idx as usize).copied())
            .collect();

        let mut edge_prims = Vec::with_capacity(edges.len());
        for (i, edge) in edges.iter().enumerate() {
            let b = edge.bounds();
            if b.is_empty() {
                continue;
            }
            overall.include_bounds(b);
            edge_prims.push(BuildPrim {
                bounds: b,
                centroid: edge.midpoint(),
                index: i as u32,
            });
        }
        let (edge_nodes, edge_order) = build_flat_bvh(edge_prims);
        let ordered_edges: Vec<BvhEdge> = edge_order
            .into_iter()
            .filter_map(|idx| edges.get(idx as usize).copied())
            .collect();

        Self {
            nodes,
            triangles: ordered_tris,
            edges: ordered_edges,
            edge_nodes,
            bounds: overall,
        }
    }

    /// Local-space bounding box of all stored triangles and edges.
    #[must_use]
    pub const fn bounds(&self) -> Bounds3 {
        self.bounds
    }

    /// Number of indexed triangles.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Number of indexed CAD edges.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Slice of all indexed triangles in BVH leaf order.
    #[must_use]
    pub fn triangles(&self) -> &[BvhTriangle] {
        &self.triangles
    }

    /// Slice of all indexed CAD edges in BVH leaf order.
    #[must_use]
    pub fn edges(&self) -> &[BvhEdge] {
        &self.edges
    }

    /// Returns `true` if neither triangles nor edges are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty() && self.edges.is_empty()
    }

    /// Intersects `world_ray` against this BVH anchored at world `origin`, returning the closest
    /// unclipped triangle hit within `[0.0, max_t]`.
    #[must_use]
    pub fn raycast(
        &self,
        world_ray: Ray,
        origin: Vec3,
        instance_id: u32,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> Option<RayHit> {
        if self.nodes.is_empty() || !origin.is_finite() || !max_t.is_finite() || max_t < 0.0 {
            return None;
        }
        let local_ray = Ray {
            origin: world_ray.origin - origin,
            direction: world_ray.direction,
        };
        let root = self.nodes.first()?;
        let mut best_t = max_t;
        root.bounds.intersect_ray(local_ray, best_t)?;

        let mut best: Option<RayHit> = None;
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.nodes.get(node_idx as usize) else {
                continue;
            };
            if node.bounds.intersect_ray(local_ray, best_t).is_none() {
                continue;
            }
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(leaf_tris) = self.triangles.get(first..end) {
                    for tri in leaf_tris {
                        if let Some((t, u, v, front)) =
                            intersect_triangle_f64(local_ray, tri.a, tri.b, tri.c, best_t)
                        {
                            let world_pt = world_ray.at(t);
                            if !point_passes_clip_planes(world_pt, clip_planes) {
                                continue;
                            }
                            best_t = t;
                            let mut n = tri.normal().unwrap_or(Vec3::Z);
                            if n.dot(world_ray.direction) > 0.0 {
                                n = -n;
                            }
                            let w = (1.0 - u - v).max(0.0);
                            best = Some(RayHit {
                                t,
                                point: world_pt,
                                normal: n,
                                front_facing: front,
                                barycentric: [w, u, v],
                                pick_id: tri.pick_id,
                                instance_id,
                                triangle_index: tri.tri_index,
                                vertices: [origin + tri.a, origin + tri.b, origin + tri.c],
                            });
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                let hit_l = self
                    .nodes
                    .get(left_idx as usize)
                    .and_then(|n| n.bounds.intersect_ray(local_ray, best_t));
                let hit_r = self
                    .nodes
                    .get(right_idx as usize)
                    .and_then(|n| n.bounds.intersect_ray(local_ray, best_t));
                match (hit_l, hit_r) {
                    (Some((tl, _)), Some((tr, _))) => {
                        let (near_i, far_i) = if tl <= tr {
                            (left_idx, right_idx)
                        } else {
                            (right_idx, left_idx)
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = far_i;
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = near_i;
                            sp += 1;
                        }
                    }
                    (Some(_), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = left_idx;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = right_idx;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
        best
    }

    /// Appends every unclipped triangle intersection along `world_ray` within `[0.0, max_t]` into
    /// `out` (used for through-selection and CAD depth cycling).
    pub fn raycast_all_into(
        &self,
        world_ray: Ray,
        origin: Vec3,
        instance_id: u32,
        clip_planes: &[Plane],
        max_t: f64,
        out: &mut Vec<RayHit>,
    ) {
        if self.nodes.is_empty() || !origin.is_finite() || !max_t.is_finite() || max_t < 0.0 {
            return;
        }
        let local_ray = Ray {
            origin: world_ray.origin - origin,
            direction: world_ray.direction,
        };
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.nodes.get(node_idx as usize) else {
                continue;
            };
            if node.bounds.intersect_ray(local_ray, max_t).is_none() {
                continue;
            }
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(leaf_tris) = self.triangles.get(first..end) {
                    for tri in leaf_tris {
                        if let Some((t, u, v, front)) =
                            intersect_triangle_f64(local_ray, tri.a, tri.b, tri.c, max_t)
                        {
                            let world_pt = world_ray.at(t);
                            if !point_passes_clip_planes(world_pt, clip_planes) {
                                continue;
                            }
                            let mut n = tri.normal().unwrap_or(Vec3::Z);
                            if n.dot(world_ray.direction) > 0.0 {
                                n = -n;
                            }
                            let w = (1.0 - u - v).max(0.0);
                            out.push(RayHit {
                                t,
                                point: world_pt,
                                normal: n,
                                front_facing: front,
                                barycentric: [w, u, v],
                                pick_id: tri.pick_id,
                                instance_id,
                                triangle_index: tri.tri_index,
                                vertices: [origin + tri.a, origin + tri.b, origin + tri.c],
                            });
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = right_idx;
                    sp += 1;
                }
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = left_idx;
                    sp += 1;
                }
            }
        }
    }

    /// Visits every triangle whose bounding box intersects `world_cone` (shifted to local space).
    pub fn visit_triangles_in_cone<F>(&self, world_cone: RayCone, origin: Vec3, mut visitor: F)
    where
        F: FnMut(&BvhTriangle),
    {
        if self.nodes.is_empty() || !origin.is_finite() {
            return;
        }
        let local_cone = RayCone {
            ray: Ray {
                origin: world_cone.ray.origin - origin,
                direction: world_cone.ray.direction,
            },
            base_radius: world_cone.base_radius,
            tan_half_angle: world_cone.tan_half_angle,
            max_t: world_cone.max_t,
        };
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.nodes.get(node_idx as usize) else {
                continue;
            };
            if local_cone.intersects_bounds(node.bounds).is_none() {
                continue;
            }
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(leaf_tris) = self.triangles.get(first..end) {
                    for tri in leaf_tris {
                        visitor(tri);
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = right_idx;
                    sp += 1;
                }
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = left_idx;
                    sp += 1;
                }
            }
        }
    }

    /// Visits every CAD edge whose bounding box intersects `world_cone` (shifted to local space).
    pub fn visit_edges_in_cone<F>(&self, world_cone: RayCone, origin: Vec3, mut visitor: F)
    where
        F: FnMut(&BvhEdge),
    {
        if self.edge_nodes.is_empty() || !origin.is_finite() {
            return;
        }
        let local_cone = RayCone {
            ray: Ray {
                origin: world_cone.ray.origin - origin,
                direction: world_cone.ray.direction,
            },
            base_radius: world_cone.base_radius,
            tan_half_angle: world_cone.tan_half_angle,
            max_t: world_cone.max_t,
        };
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.edge_nodes.get(node_idx as usize) else {
                continue;
            };
            if local_cone.intersects_bounds(node.bounds).is_none() {
                continue;
            }
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(leaf_edges) = self.edges.get(first..end) {
                    for edge in leaf_edges {
                        visitor(edge);
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = right_idx;
                    sp += 1;
                }
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = left_idx;
                    sp += 1;
                }
            }
        }
    }

    /// Computes the area-weighted world-space centroid of all triangles sharing `pick_id` (used
    /// for CAD planar face-center snapping).
    #[must_use]
    pub fn face_centroid(&self, pick_id: PickId, origin: Vec3) -> Option<Vec3> {
        if !origin.is_finite() || pick_id.is_none() {
            return None;
        }
        let mut weighted = Vec3::ZERO;
        let mut area_sum = 0.0_f64;
        for tri in &self.triangles {
            if tri.pick_id == pick_id {
                let area = tri.area_vector().length() * 0.5;
                if area.is_finite() && area > 1e-18 {
                    weighted += tri.centroid() * area;
                    area_sum += area;
                }
            }
        }
        if area_sum > 1e-18 {
            Some(origin + weighted / area_sum)
        } else {
            None
        }
    }
}

/// One positioned, toggleable [`TriangleBvh`] instance registered inside a [`SceneBvh`].
#[derive(Debug, Clone)]
pub struct SceneInstance {
    /// Application or chunk slot identifier returned in [`RayHit::instance_id`].
    pub instance_id: u32,
    /// World-space `f64` origin added to the BLAS local coordinates.
    pub origin: Vec3,
    /// Whether this instance participates in raycast and snap queries.
    pub visible: bool,
    /// Shared bottom-level triangle/edge BVH.
    pub blas: Arc<TriangleBvh>,
}

impl SceneInstance {
    /// World-space axis-aligned bounding box of this instance.
    #[must_use]
    pub fn world_bounds(&self) -> Bounds3 {
        let local = self.blas.bounds();
        if local.is_empty() || !self.origin.is_finite() {
            Bounds3::EMPTY
        } else {
            Bounds3 {
                min: self.origin + local.min,
                max: self.origin + local.max,
            }
        }
    }
}

/// Two-level `f64` scene BVH (TLAS over positioned [`TriangleBvh`] instances).
///
/// Rebuilds the lightweight TLAS lazily on the first query after any instance insert, removal,
/// move or visibility change.
#[derive(Debug, Clone, Default)]
pub struct SceneBvh {
    instances: Vec<Option<SceneInstance>>,
    tlas_nodes: Vec<BvhNode>,
    tlas_order: Vec<u32>,
    tlas_dirty: bool,
}

impl SceneBvh {
    /// Creates an empty two-level scene BVH.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces the instance stored at `slot` (`instance_id == slot as u32`).
    pub fn set_instance(
        &mut self,
        slot: usize,
        origin: Vec3,
        visible: bool,
        blas: Arc<TriangleBvh>,
    ) {
        if slot >= self.instances.len() {
            self.instances.resize_with(slot + 1, || None);
        }
        if let Some(entry) = self.instances.get_mut(slot) {
            *entry = Some(SceneInstance {
                instance_id: slot as u32,
                origin: if origin.is_finite() {
                    origin
                } else {
                    Vec3::ZERO
                },
                visible,
                blas,
            });
        }
        self.tlas_dirty = true;
    }

    /// Removes the instance at `slot`.
    pub fn remove_instance(&mut self, slot: usize) {
        if let Some(entry) = self.instances.get_mut(slot)
            && entry.is_some()
        {
            *entry = None;
            self.tlas_dirty = true;
        }
    }

    /// Updates the `f64` world origin of `slot` without rebuilding its triangle BLAS.
    pub fn set_origin(&mut self, slot: usize, origin: Vec3) {
        if !origin.is_finite() {
            return;
        }
        if let Some(Some(inst)) = self.instances.get_mut(slot)
            && inst.origin != origin
        {
            inst.origin = origin;
            self.tlas_dirty = true;
        }
    }

    /// Updates the visibility flag of `slot` without rebuilding its triangle BLAS.
    pub fn set_visible(&mut self, slot: usize, visible: bool) {
        if let Some(Some(inst)) = self.instances.get_mut(slot)
            && inst.visible != visible
        {
            inst.visible = visible;
            self.tlas_dirty = true;
        }
    }

    /// Clears all instances and frees all BVH memory.
    pub fn clear(&mut self) {
        self.instances.clear();
        self.tlas_nodes.clear();
        self.tlas_order.clear();
        self.tlas_dirty = false;
    }

    /// Returns a reference to the instance stored at `slot`, if any.
    #[must_use]
    pub fn instance(&self, slot: usize) -> Option<&SceneInstance> {
        self.instances.get(slot).and_then(Option::as_ref)
    }

    /// Number of active (present) instances in the scene BVH.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.instances.iter().flatten().count()
    }

    /// Conservative world-space bounding box of all visible instances.
    #[must_use]
    pub fn world_bounds(&self) -> Bounds3 {
        let mut bounds = Bounds3::EMPTY;
        for inst in self.instances.iter().flatten() {
            if inst.visible {
                bounds.include_bounds(inst.world_bounds());
            }
        }
        bounds
    }

    /// Rebuilds the top-level acceleration structure if any instance changed.
    pub fn ensure_built(&mut self) {
        if !self.tlas_dirty {
            return;
        }
        self.tlas_dirty = false;
        let mut prims = Vec::with_capacity(self.instances.len());
        for (slot, entry) in self.instances.iter().enumerate() {
            let Some(inst) = entry else {
                continue;
            };
            if !inst.visible || inst.blas.is_empty() {
                continue;
            }
            let b = inst.world_bounds();
            let Some(c) = b.center() else {
                continue;
            };
            prims.push(BuildPrim {
                bounds: b,
                centroid: c,
                index: slot as u32,
            });
        }
        let (nodes, order) = build_flat_bvh(prims);
        self.tlas_nodes = nodes;
        self.tlas_order = order;
    }

    /// Returns the closest unclipped analytical `f64` intersection along `ray` within `[0, max_t]`.
    #[must_use]
    pub fn raycast(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Option<RayHit> {
        self.ensure_built();
        if self.tlas_nodes.is_empty() || !max_t.is_finite() || max_t < 0.0 {
            return None;
        }
        let root = self.tlas_nodes.first()?;
        let mut best_t = max_t;
        root.bounds.intersect_ray(ray, best_t)?;

        let mut best: Option<RayHit> = None;
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.tlas_nodes.get(node_idx as usize) else {
                continue;
            };
            if node.bounds.intersect_ray(ray, best_t).is_none() {
                continue;
            }
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(slots) = self.tlas_order.get(first..end) {
                    for &slot in slots {
                        let Some(Some(inst)) = self.instances.get(slot as usize) else {
                            continue;
                        };
                        if !inst.visible {
                            continue;
                        }
                        if let Some(hit) = inst.blas.raycast(
                            ray,
                            inst.origin,
                            inst.instance_id,
                            clip_planes,
                            best_t,
                        ) {
                            best_t = hit.t;
                            best = Some(hit);
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                let hit_l = self
                    .tlas_nodes
                    .get(left_idx as usize)
                    .and_then(|n| n.bounds.intersect_ray(ray, best_t));
                let hit_r = self
                    .tlas_nodes
                    .get(right_idx as usize)
                    .and_then(|n| n.bounds.intersect_ray(ray, best_t));
                match (hit_l, hit_r) {
                    (Some((tl, _)), Some((tr, _))) => {
                        let (near_i, far_i) = if tl <= tr {
                            (left_idx, right_idx)
                        } else {
                            (right_idx, left_idx)
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = far_i;
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = near_i;
                            sp += 1;
                        }
                    }
                    (Some(_), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = left_idx;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = right_idx;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
        best
    }

    /// Returns every unclipped intersection along `ray` within `[0, max_t]`, sorted front-to-back.
    #[must_use]
    pub fn raycast_all(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Vec<RayHit> {
        self.ensure_built();
        let mut hits = Vec::new();
        if self.tlas_nodes.is_empty() || !max_t.is_finite() || max_t < 0.0 {
            return hits;
        }
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.tlas_nodes.get(node_idx as usize) else {
                continue;
            };
            if node.bounds.intersect_ray(ray, max_t).is_none() {
                continue;
            }
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(slots) = self.tlas_order.get(first..end) {
                    for &slot in slots {
                        let Some(Some(inst)) = self.instances.get(slot as usize) else {
                            continue;
                        };
                        if !inst.visible {
                            continue;
                        }
                        inst.blas.raycast_all_into(
                            ray,
                            inst.origin,
                            inst.instance_id,
                            clip_planes,
                            max_t,
                            &mut hits,
                        );
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = right_idx;
                    sp += 1;
                }
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = left_idx;
                    sp += 1;
                }
            }
        }
        hits.sort_by(|a, b| a.t.total_cmp(&b.t));
        hits
    }

    /// Returns the `instance_id` of every visible instance whose world AABB overlaps `bounds`.
    #[must_use]
    pub fn query_bounds(&mut self, bounds: Bounds3) -> Vec<u32> {
        self.ensure_built();
        let mut result = Vec::new();
        if self.tlas_nodes.is_empty() || bounds.is_empty() {
            return result;
        }
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.tlas_nodes.get(node_idx as usize) else {
                continue;
            };
            if !node.bounds.intersects(bounds) {
                continue;
            }
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(slots) = self.tlas_order.get(first..end) {
                    for &slot in slots {
                        if let Some(Some(inst)) = self.instances.get(slot as usize)
                            && inst.visible
                            && inst.world_bounds().intersects(bounds)
                        {
                            result.push(inst.instance_id);
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = right_idx;
                    sp += 1;
                }
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = left_idx;
                    sp += 1;
                }
            }
        }
        result
    }

    /// Visits every visible instance whose world AABB intersects `cone`.
    pub fn visit_instances_in_cone<F>(&mut self, cone: RayCone, mut visitor: F)
    where
        F: FnMut(&SceneInstance),
    {
        self.ensure_built();
        if self.tlas_nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.tlas_nodes.get(node_idx as usize) else {
                continue;
            };
            if cone.intersects_bounds(node.bounds).is_none() {
                continue;
            }
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(slots) = self.tlas_order.get(first..end) {
                    for &slot in slots {
                        if let Some(Some(inst)) = self.instances.get(slot as usize)
                            && inst.visible
                            && cone.intersects_bounds(inst.world_bounds()).is_some()
                        {
                            visitor(inst);
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = right_idx;
                    sp += 1;
                }
                if let Some(slot) = stack.get_mut(sp) {
                    *slot = left_idx;
                    sp += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_box_bvh(pick_id: PickId) -> Arc<TriangleBvh> {
        let p000 = Vec3::new(-0.5, -0.5, -0.5);
        let p100 = Vec3::new(0.5, -0.5, -0.5);
        let p110 = Vec3::new(0.5, 0.5, -0.5);
        let p010 = Vec3::new(-0.5, 0.5, -0.5);
        let p001 = Vec3::new(-0.5, -0.5, 0.5);
        let p101 = Vec3::new(0.5, -0.5, 0.5);
        let p111 = Vec3::new(0.5, 0.5, 0.5);
        let p011 = Vec3::new(-0.5, 0.5, 0.5);
        let quads = [
            (p001, p101, p111, p011, 0u16),
            (p010, p110, p100, p000, 1u16),
            (p100, p110, p111, p101, 2u16),
            (p010, p000, p001, p011, 3u16),
            (p110, p010, p011, p111, 4u16),
            (p000, p100, p101, p001, 5u16),
        ];
        let mut tris = Vec::new();
        for (idx, (a, b, c, d, sub)) in quads.into_iter().enumerate() {
            let pid = PickId::new(pick_id.layer, pick_id.object, sub);
            tris.push(BvhTriangle::new(a, b, c, pid, (idx * 2) as u32).unwrap());
            tris.push(BvhTriangle::new(a, c, d, pid, (idx * 2 + 1) as u32).unwrap());
        }
        let segs = [
            (p000, p100),
            (p100, p110),
            (p110, p010),
            (p010, p000),
            (p001, p101),
            (p101, p111),
            (p111, p011),
            (p011, p001),
            (p000, p001),
            (p100, p101),
            (p110, p111),
            (p010, p011),
        ];
        let edges = segs
            .into_iter()
            .enumerate()
            .filter_map(|(i, (a, b))| BvhEdge::new(a, b, pick_id, i as u32))
            .collect();
        Arc::new(TriangleBvh::build(tris, edges))
    }

    #[test]
    fn bvh_raycast_utm_precision_clip_planes_and_edits() {
        let utm = Vec3::new(661_858.125, 4_491_159.875, 120.25);
        let blas = unit_box_bvh(PickId::new(1, 42, 0));
        let mut scene = SceneBvh::new();
        scene.set_instance(0, utm, true, Arc::clone(&blas));
        scene.set_instance(1, utm + Vec3::new(0.0, 0.0, -3.0), true, blas);

        let ray = Ray::new(utm + Vec3::new(0.15, -0.1, 5.0), -Vec3::Z).unwrap();
        let hit = scene.raycast(ray, &[], 100.0).expect("must hit top face");
        assert_eq!(hit.instance_id, 0);
        assert_eq!(hit.pick_id, PickId::new(1, 42, 0));
        assert!((hit.t - 4.5).abs() < 1e-11);
        assert!(hit.point.approx_eq(utm + Vec3::new(0.15, -0.1, 0.5), 1e-11));
        assert!(hit.front_facing);

        // Diagonal ray right on the shared quad seam must still be watertight (never leak).
        let diag_ray = Ray::new(utm + Vec3::new(0.0, 0.0, 5.0), -Vec3::Z).unwrap();
        assert!(scene.raycast(diag_ray, &[], 100.0).is_some());

        // Clip plane removing z > utm.z reveals the interior bottom face of box 0 at z = utm.z - 0.5.
        let clip = Plane::from_normal_point(-Vec3::Z, utm).unwrap();
        let hit_clipped = scene
            .raycast(ray, &[clip], 100.0)
            .expect("must hit unclipped back face");
        assert_eq!(hit_clipped.instance_id, 0);
        assert_eq!(hit_clipped.pick_id.sub, 1);
        assert!((hit_clipped.t - 5.5).abs() < 1e-11);
        assert!(!hit_clipped.front_facing);

        // Through-ray returns all 4 faces across both boxes sorted front-to-back.
        let all = scene.raycast_all(ray, &[], 100.0);
        assert_eq!(all.len(), 4);
        assert!(all.windows(2).all(|w| w[0].t <= w[1].t));

        // Hiding instance 0 hits instance 1 cleanly without rebuilding BLAS.
        scene.set_visible(0, false);
        let hit_back = scene.raycast(ray, &[], 100.0).expect("must hit rear box");
        assert_eq!(hit_back.instance_id, 1);
        assert!((hit_back.t - 7.5).abs() < 1e-11);
    }

    #[test]
    fn bvh_handles_hostile_degenerate_and_coincident_inputs() {
        let mut tris = Vec::new();
        for i in 0..200u32 {
            // Identical centroids stress depth cap and fallback median split.
            if let Some(t) = BvhTriangle::new(
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                PickId::new(1, 1, 0),
                i,
            ) {
                tris.push(t);
            }
        }
        assert!(
            BvhTriangle::new(
                Vec3::new(f64::NAN, 0.0, 0.0),
                Vec3::X,
                Vec3::Y,
                PickId::NONE,
                0
            )
            .is_none()
        );
        let bvh = TriangleBvh::build(tris, Vec::new());
        let ray = Ray::new(Vec3::new(0.2, 0.2, 2.0), -Vec3::Z).unwrap();
        let hit = bvh
            .raycast(ray, Vec3::ZERO, 0, &[], 10.0)
            .expect("coincident triangles must still intersect cleanly");
        assert!((hit.t - 2.0).abs() < 1e-12);
        assert!(bvh.raycast(ray, Vec3::ZERO, 0, &[], f64::NAN).is_none());
    }

    #[test]
    #[ignore = "run in release mode with --ignored --nocapture to measure raycast latency"]
    #[allow(clippy::print_stdout)]
    fn bvh_raycast_sub_10us_release_benchmark() {
        use std::time::Instant;

        // 10,000 positioned box instances (120,000 triangles) in a 25×20×20 3D CAD assembly grid.
        let mut scene = SceneBvh::new();
        let blas = unit_box_bvh(PickId::new(1, 1, 0));
        let mut slot = 0usize;
        for iz in 0..20 {
            for iy in 0..20 {
                for ix in 0..25 {
                    let origin = Vec3::new(
                        661_858.0 + (ix as f64) * 2.5,
                        4_491_159.0 + (iy as f64) * 2.5,
                        100.0 + (iz as f64) * 2.5,
                    );
                    scene.set_instance(slot, origin, true, Arc::clone(&blas));
                    slot += 1;
                }
            }
        }
        let t_build = Instant::now();
        scene.ensure_built();
        let tlas_build_ms = t_build.elapsed().as_secs_f64() * 1e3;

        // Cast 5,000 varied camera rays across the assembly.
        let eye = Vec3::new(661_858.0 - 40.0, 4_491_159.0 - 40.0, 140.0);
        let mut rays = Vec::with_capacity(5_000);
        for i in 0..5_000usize {
            let fx = ((i * 73) % 100) as f64 / 100.0;
            let fy = ((i * 37) % 100) as f64 / 100.0;
            let fz = ((i * 19) % 100) as f64 / 100.0;
            let target = Vec3::new(
                661_858.0 + fx * 62.5,
                4_491_159.0 + fy * 50.0,
                100.0 + fz * 50.0,
            );
            rays.push(Ray::new(eye, target - eye).unwrap());
        }

        let mut hit_count = 0usize;
        let t0 = Instant::now();
        for &ray in &rays {
            if scene.raycast(ray, &[], 500.0).is_some() {
                hit_count += 1;
            }
        }
        let mean_us = (t0.elapsed().as_secs_f64() * 1e6) / (rays.len() as f64);

        // Also benchmark a single dense 50,000-triangle BLAS mesh.
        let mut dense_tris = Vec::with_capacity(50_000);
        let mut idx = 0u32;
        for gy in 0..158 {
            for gx in 0..158 {
                let x0 = (gx as f64) * 0.1;
                let y0 = (gy as f64) * 0.1;
                let z = ((gx * 7 + gy * 13) % 5) as f64 * 0.05;
                let p0 = Vec3::new(x0, y0, z);
                let p1 = Vec3::new(x0 + 0.1, y0, z);
                let p2 = Vec3::new(x0 + 0.1, y0 + 0.1, z);
                let p3 = Vec3::new(x0, y0 + 0.1, z);
                dense_tris.push(BvhTriangle::new(p0, p1, p2, PickId::new(2, 1, 0), idx).unwrap());
                idx += 1;
                dense_tris.push(BvhTriangle::new(p0, p2, p3, PickId::new(2, 1, 0), idx).unwrap());
                idx += 1;
            }
        }
        let t_blas = Instant::now();
        let dense_bvh = TriangleBvh::build(dense_tris, Vec::new());
        let blas_build_ms = t_blas.elapsed().as_secs_f64() * 1e3;
        let mut dense_hits = 0usize;
        let t1 = Instant::now();
        for i in 0..5_000usize {
            let rx = ((i * 53) % 158) as f64 * 0.1 + 0.03;
            let ry = ((i * 89) % 158) as f64 * 0.1 + 0.07;
            let r = Ray::new(Vec3::new(rx, ry, 5.0), -Vec3::Z).unwrap();
            if dense_bvh.raycast(r, Vec3::ZERO, 0, &[], 20.0).is_some() {
                dense_hits += 1;
            }
        }
        let dense_mean_us = (t1.elapsed().as_secs_f64() * 1e6) / 5_000.0;

        println!(
            "10k-chunk (120k tri) TLAS build: {tlas_build_ms:.2} ms | raycast mean: {mean_us:.2} us ({hit_count}/5000 hits)"
        );
        println!(
            "50k-tri single BLAS build: {blas_build_ms:.2} ms | raycast mean: {dense_mean_us:.2} us ({dense_hits}/5000 hits)"
        );
        assert!(hit_count > 1000);
        assert_eq!(dense_hits, 5000);
        #[cfg(not(debug_assertions))]
        {
            assert!(
                mean_us < 10.0,
                "10k-chunk analytical raycast must stay < 10 us (got {mean_us:.2} us)"
            );
            assert!(
                dense_mean_us < 10.0,
                "50k-tri BLAS analytical raycast must stay < 10 us (got {dense_mean_us:.2} us)"
            );
        }
    }
}
