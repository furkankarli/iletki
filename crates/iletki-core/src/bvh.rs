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

use crate::camera::{Camera, Projection};
use crate::math::{Bounds3, Mat4, Plane, Ray, Vec2, Vec3, Vec4};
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

/// Tight camera-relative 3D pick frustum corresponding to a screen-space box
/// `[screen_pos.x ± half_extent_px] × [screen_pos.y ± half_extent_px]` clipped to `[0, max_t]`.
///
/// Uses division-free Gribb-Hartmann plane tests against BVH node AABBs, eliminating the wide
/// conservative inflation and per-node divisions of [`RayCone`] while preserving exact `f64`
/// camera-relative precision at UTM coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickFrustum {
    /// Center pick ray in world space (`ray.origin` sits on the near plane).
    pub ray: Ray,
    /// Camera-relative reference origin subtracted from world AABBs (`Vec3::ZERO` once shifted
    /// into a BLAS's local coordinate frame).
    origin_ref: Vec3,
    /// Ray origin relative to `origin_ref` (world `ray.origin - origin_ref`).
    ray_orig_rel: Vec3,
    /// Minimum depth along `ray.direction` (`>= 0.0`).
    pub min_t: f64,
    /// Maximum depth along `ray.direction` (`>= 0.0`).
    pub max_t: f64,
    /// Up to 6 inward-pointing planes `[nx, ny, nz, d]` in the `origin_ref` frame:
    /// left, right, bottom, top, near, and optional seal plane.
    planes: [[f64; 4]; 6],
    plane_count: usize,
    generation: u32,
}

impl PickFrustum {
    /// Constructs a tight [`PickFrustum`] around `screen_pos` with half-width `half_extent_px`
    /// logical pixels for a 3D perspective or orthographic [`Camera`].
    #[must_use]
    pub fn from_camera_box(
        camera: &Camera,
        screen_pos: Vec2,
        viewport_size: Vec2,
        half_extent_px: f64,
    ) -> Option<Self> {
        if matches!(camera.projection, Projection::Ortho2D { .. })
            || !screen_pos.is_finite()
            || !viewport_size.is_finite()
            || viewport_size.x <= 0.0
            || viewport_size.y <= 0.0
            || !half_extent_px.is_finite()
            || half_extent_px <= 0.0
        {
            return None;
        }
        let ray = camera.screen_ray(screen_pos, viewport_size)?;
        let vp = camera.view_proj_relative(viewport_size);
        let cam_pos = camera.position_3d();
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        let nx0 = (2.0 * (screen_pos.x - half_extent_px) / viewport_size.x) - 1.0;
        let nx1 = (2.0 * (screen_pos.x + half_extent_px) / viewport_size.x) - 1.0;
        let ny0 = 1.0 - (2.0 * (screen_pos.y + half_extent_px) / viewport_size.y);
        let ny1 = 1.0 - (2.0 * (screen_pos.y - half_extent_px) / viewport_size.y);

        let lin = |a: Vec4, sa: f64, b: Vec4, sb: f64| -> Option<[f64; 4]> {
            let x = a.x * sa + b.x * sb;
            let y = a.y * sa + b.y * sb;
            let z = a.z * sa + b.z * sb;
            let w = a.w * sa + b.w * sb;
            if x.is_finite() && y.is_finite() && z.is_finite() && w.is_finite() {
                Some([x, y, z, w])
            } else {
                None
            }
        };

        let left = lin(r0, 1.0, r3, -nx0)?;
        let right = lin(r3, nx1, r0, -1.0)?;
        let bottom = lin(r1, 1.0, r3, -ny0)?;
        let top = lin(r3, ny1, r1, -1.0)?;
        let near = lin(r3, 1.0, r2, -1.0)?;

        let max_t = match camera.projection {
            Projection::Perspective3D { .. } => 1e12,
            Projection::Ortho3D { near, far, .. } => (far - near).abs().max(1.0) * 2.0,
            Projection::Ortho2D { .. } => return None,
        };

        Some(Self {
            ray,
            origin_ref: cam_pos,
            ray_orig_rel: ray.origin - cam_pos,
            min_t: 0.0,
            max_t,
            planes: [left, right, bottom, top, near, [0.0; 4]],
            plane_count: 5,
            generation: 0,
        })
    }

    /// Sets the active `[min_t, max_t]` depth slab in place (for two-stage front-skin sweeps).
    #[inline]
    pub fn set_depth_range(&mut self, min_t: f64, max_t: f64) {
        if min_t.is_finite() && max_t.is_finite() && min_t >= 0.0 && max_t >= min_t {
            self.min_t = min_t;
            self.max_t = max_t;
            self.generation = self.generation.wrapping_add(1);
        }
    }

    /// Returns the monotonic revision incremented whenever this frustum is tightened in place.
    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u32 {
        self.generation
    }

    /// Tightens the four screen-space side planes of this frustum in place to
    /// `[screen_pos ± half_extent_px]` using precomputed camera-relative `vp`, preserving the
    /// near plane, optional seal plane, and `max_t`.
    #[inline]
    pub fn tighten_screen_box(
        &mut self,
        vp: Mat4,
        screen_pos: Vec2,
        viewport_size: Vec2,
        half_extent_px: f64,
    ) {
        if !half_extent_px.is_finite()
            || half_extent_px <= 0.0
            || !viewport_size.is_finite()
            || viewport_size.x <= 0.0
            || viewport_size.y <= 0.0
        {
            return;
        }
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r3 = vp.row(3);
        let nx0 = (2.0 * (screen_pos.x - half_extent_px) / viewport_size.x) - 1.0;
        let nx1 = (2.0 * (screen_pos.x + half_extent_px) / viewport_size.x) - 1.0;
        let ny0 = 1.0 - (2.0 * (screen_pos.y + half_extent_px) / viewport_size.y);
        let ny1 = 1.0 - (2.0 * (screen_pos.y - half_extent_px) / viewport_size.y);
        let lin = |a: Vec4, sa: f64, b: Vec4, sb: f64| -> Option<[f64; 4]> {
            let x = a.x * sa + b.x * sb;
            let y = a.y * sa + b.y * sb;
            let z = a.z * sa + b.z * sb;
            let w = a.w * sa + b.w * sb;
            if x.is_finite() && y.is_finite() && z.is_finite() && w.is_finite() {
                Some([x, y, z, w])
            } else {
                None
            }
        };
        if let (Some(l), Some(r), Some(b), Some(t)) = (
            lin(r0, 1.0, r3, -nx0),
            lin(r3, nx1, r0, -1.0),
            lin(r1, 1.0, r3, -ny0),
            lin(r3, ny1, r1, -1.0),
        ) {
            self.planes[0] = l;
            self.planes[1] = r;
            self.planes[2] = b;
            self.planes[3] = t;
            self.generation = self.generation.wrapping_add(1);
        }
    }

    /// Returns a copy of this frustum clamped to `max_t` (no-op if `max_t` is invalid or larger).
    #[inline]
    #[must_use]
    pub fn with_max_t(mut self, max_t: f64) -> Self {
        if max_t.is_finite() && max_t > 0.0 && max_t < self.max_t {
            self.max_t = max_t;
        }
        self
    }

    /// Appends an extra world-space half-space cull plane `(p - point) · normal + eps >= 0`
    /// (for example a front-triangle seal plane pruning hidden rear geometry at every BVH node).
    #[inline]
    #[must_use]
    pub fn with_world_half_space(mut self, point: Vec3, normal: Vec3, eps: f64) -> Self {
        if self.plane_count < 6 && point.is_finite() && normal.is_finite() && eps.is_finite() {
            let d = normal.dot(self.origin_ref - point) + eps;
            if let Some(slot) = self.planes.get_mut(self.plane_count) {
                *slot = [normal.x, normal.y, normal.z, d];
                self.plane_count += 1;
            }
        }
        self
    }

    /// Shifts this frustum into a BLAS's local coordinate space anchored at world `blas_origin`.
    #[inline]
    #[must_use]
    pub fn shifted_to_local(&self, blas_origin: Vec3) -> Self {
        let delta = blas_origin - self.origin_ref;
        let mut planes = self.planes;
        if let Some(active) = planes.get_mut(..self.plane_count) {
            for p in active {
                p[3] += p[0] * delta.x + p[1] * delta.y + p[2] * delta.z;
            }
        }
        Self {
            ray: self.ray,
            origin_ref: Vec3::ZERO,
            ray_orig_rel: self.ray.origin - blas_origin,
            min_t: self.min_t,
            max_t: self.max_t,
            planes,
            plane_count: self.plane_count,
            generation: self.generation,
        }
    }

    /// Fast local-space classification assuming `origin_ref == Vec3::ZERO` (after
    /// [`Self::shifted_to_local`]). Returns `Some((t_near, fully_inside))` when `bounds` overlaps
    /// this frustum, where `fully_inside == true` proves every descendant lies strictly inside
    /// all frustum planes and depth bounds.
    #[inline]
    #[must_use]
    pub fn classify_bounds_local(&self, bounds: Bounds3) -> Option<(f64, bool)> {
        let bmin = bounds.min;
        let bmax = bounds.max;
        if bmin.x > bmax.x {
            return None;
        }
        let mut inside = true;
        if let Some(active) = self.planes.get(..self.plane_count) {
            for p in active {
                let (nx, px) = if p[0] >= 0.0 {
                    (bmin.x, bmax.x)
                } else {
                    (bmax.x, bmin.x)
                };
                let (ny, py) = if p[1] >= 0.0 {
                    (bmin.y, bmax.y)
                } else {
                    (bmax.y, bmin.y)
                };
                let (nz, pz) = if p[2] >= 0.0 {
                    (bmin.z, bmax.z)
                } else {
                    (bmax.z, bmin.z)
                };
                if p[0] * px + p[1] * py + p[2] * pz + p[3] < -1e-9 {
                    return None;
                }
                if inside && p[0] * nx + p[1] * ny + p[2] * nz + p[3] < 0.0 {
                    inside = false;
                }
            }
        }
        let dir = self.ray.direction;
        let (nx, px) = if dir.x >= 0.0 {
            (bmin.x, bmax.x)
        } else {
            (bmax.x, bmin.x)
        };
        let (ny, py) = if dir.y >= 0.0 {
            (bmin.y, bmax.y)
        } else {
            (bmax.y, bmin.y)
        };
        let (nz, pz) = if dir.z >= 0.0 {
            (bmin.z, bmax.z)
        } else {
            (bmax.z, bmin.z)
        };
        let ro = self.ray_orig_rel;
        let t_max_box = (px - ro.x) * dir.x + (py - ro.y) * dir.y + (pz - ro.z) * dir.z;
        if t_max_box < self.min_t - 1e-6 {
            return None;
        }
        let t_min_box = (nx - ro.x) * dir.x + (ny - ro.y) * dir.y + (nz - ro.z) * dir.z;
        if t_min_box > self.max_t {
            return None;
        }
        if t_min_box < self.min_t || t_max_box > self.max_t {
            inside = false;
        }
        Some((t_min_box.max(self.min_t), inside))
    }

    /// Fast local-space variant of [`Self::intersects_bounds`] assuming `origin_ref == Vec3::ZERO`
    /// (after [`Self::shifted_to_local`]), avoiding per-node reference-origin subtraction.
    #[inline]
    #[must_use]
    pub fn intersects_bounds_local(&self, bounds: Bounds3) -> Option<f64> {
        self.classify_bounds_local(bounds).map(|(t, _)| t)
    }

    /// Division-free intersection test against `bounds` in the frustum's coordinate frame
    /// (world space when `origin_ref == cam_pos`, or BLAS-local space after [`Self::shifted_to_local`]).
    ///
    /// Tests the tight screen-space side planes first (rejecting ~95% of nodes in 1-2 dot
    /// products) and returns the lower-bound entry distance `t_near >= 0.0` along
    /// `ray.direction` for front-to-back child ordering.
    #[inline]
    #[must_use]
    pub fn intersects_bounds(&self, bounds: Bounds3) -> Option<f64> {
        if bounds.is_empty() {
            return None;
        }
        let bmin = bounds.min - self.origin_ref;
        let bmax = bounds.max - self.origin_ref;

        // Exact Gribb-Hartmann pick-box planes (and optional front seal plane) first.
        if let Some(active) = self.planes.get(..self.plane_count) {
            for p in active {
                let vx = if p[0] >= 0.0 { bmax.x } else { bmin.x };
                let vy = if p[1] >= 0.0 { bmax.y } else { bmin.y };
                let vz = if p[2] >= 0.0 { bmax.z } else { bmin.z };
                if p[0] * vx + p[1] * vy + p[2] * vz + p[3] < -1e-9 {
                    return None;
                }
            }
        }

        // Depth range along center pick ray: [t_min_box, t_max_box] vs [min_t, max_t].
        let dir = self.ray.direction;
        let (nx, px) = if dir.x >= 0.0 {
            (bmin.x, bmax.x)
        } else {
            (bmax.x, bmin.x)
        };
        let (ny, py) = if dir.y >= 0.0 {
            (bmin.y, bmax.y)
        } else {
            (bmax.y, bmin.y)
        };
        let (nz, pz) = if dir.z >= 0.0 {
            (bmin.z, bmax.z)
        } else {
            (bmax.z, bmin.z)
        };
        let ro = self.ray_orig_rel;
        let t_max_box = (px - ro.x) * dir.x + (py - ro.y) * dir.y + (pz - ro.z) * dir.z;
        if t_max_box < self.min_t - 1e-6 {
            return None;
        }
        let t_min_box = (nx - ro.x) * dir.x + (ny - ro.y) * dir.y + (nz - ro.z) * dir.z;
        if t_min_box > self.max_t {
            return None;
        }
        Some(t_min_box.max(self.min_t))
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
    single_pick_centroid: Option<(PickId, Vec3)>,
}

impl TriangleBvh {
    /// Builds a [`TriangleBvh`] from `triangles` and optional CAD `edges`.
    ///
    /// Invalid/non-finite primitives are safely skipped.
    #[must_use]
    pub fn build(triangles: Vec<BvhTriangle>, edges: Vec<BvhEdge>) -> Self {
        let mut tri_prims = Vec::with_capacity(triangles.len());
        let mut overall = Bounds3::EMPTY;
        let mut uniform_pick: Option<PickId> = None;
        let mut single_pick = true;
        let mut weighted = Vec3::ZERO;
        let mut area_sum = 0.0_f64;
        for (i, tri) in triangles.iter().enumerate() {
            let b = tri.bounds();
            if b.is_empty() {
                continue;
            }
            overall.include_bounds(b);
            let centroid = tri.centroid();
            if single_pick && !tri.pick_id.is_none() {
                match uniform_pick {
                    None => uniform_pick = Some(tri.pick_id),
                    Some(prev) if prev != tri.pick_id => single_pick = false,
                    Some(_) => {}
                }
                if single_pick {
                    let area = tri.area_vector().length() * 0.5;
                    if area.is_finite() && area > 1e-18 {
                        weighted += centroid * area;
                        area_sum += area;
                    }
                }
            } else if tri.pick_id.is_none() && uniform_pick.is_some() {
                single_pick = false;
            }
            tri_prims.push(BuildPrim {
                bounds: b,
                centroid,
                index: i as u32,
            });
        }
        let single_pick_centroid = if single_pick && area_sum > 1e-18 {
            uniform_pick.map(|pid| (pid, weighted / area_sum))
        } else {
            None
        };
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
            single_pick_centroid,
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

    /// Returns the world-space vertices `[a, b, c]` of the first unclipped triangle hit along
    /// `world_ray` within `[0.0, max_t]`, or `None` if no triangle occludes the ray.
    #[must_use]
    pub fn raycast_any_tri(
        &self,
        world_ray: Ray,
        origin: Vec3,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> Option<[Vec3; 3]> {
        if self.nodes.is_empty() || !origin.is_finite() || !max_t.is_finite() || max_t < 0.0 {
            return None;
        }
        let local_ray = Ray {
            origin: world_ray.origin - origin,
            direction: world_ray.direction,
        };
        let root = self.nodes.first()?;
        root.bounds.intersect_ray(local_ray, max_t)?;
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
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(leaf_tris) = self.triangles.get(first..end) {
                    for tri in leaf_tris {
                        if let Some((t, _, _, _)) =
                            intersect_triangle_f64(local_ray, tri.a, tri.b, tri.c, max_t)
                            && (clip_planes.is_empty()
                                || point_passes_clip_planes(world_ray.at(t), clip_planes))
                        {
                            return Some([origin + tri.a, origin + tri.b, origin + tri.c]);
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                let hit_l = self
                    .nodes
                    .get(left_idx as usize)
                    .and_then(|n| n.bounds.intersect_ray(local_ray, max_t));
                let hit_r = self
                    .nodes
                    .get(right_idx as usize)
                    .and_then(|n| n.bounds.intersect_ray(local_ray, max_t));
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
        None
    }

    /// Returns `true` if any unclipped triangle in this BLAS intersects `world_ray` within
    /// `[0.0, max_t]` (early-exit occlusion / shadow ray).
    #[must_use]
    pub fn raycast_any(
        &self,
        world_ray: Ray,
        origin: Vec3,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> bool {
        self.raycast_any_tri(world_ray, origin, clip_planes, max_t)
            .is_some()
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

    /// Visits triangles whose bounding box intersects `world_cone` (shifted to local space) in
    /// front-to-back child order, stopping immediately when `visitor` returns `false`.
    pub fn visit_triangles_in_cone_while<F>(
        &self,
        world_cone: RayCone,
        origin: Vec3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhTriangle) -> bool,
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
        let Some(root) = self.nodes.first() else {
            return;
        };
        if local_cone.intersects_bounds(root.bounds).is_none() {
            return;
        }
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
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(leaf_tris) = self.triangles.get(first..end) {
                    for tri in leaf_tris {
                        if !visitor(tri) {
                            return;
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                let t_left = self
                    .nodes
                    .get(left_idx as usize)
                    .and_then(|n| local_cone.intersects_bounds(n.bounds));
                let t_right = self
                    .nodes
                    .get(right_idx as usize)
                    .and_then(|n| local_cone.intersects_bounds(n.bounds));
                match (t_left, t_right) {
                    (Some(tl), Some(tr)) => {
                        let (far, near) = if tl <= tr {
                            (right_idx, left_idx)
                        } else {
                            (left_idx, right_idx)
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = far;
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = near;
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
    }

    /// Visits every triangle whose bounding box intersects `world_cone` (shifted to local space) in
    /// front-to-back child order.
    pub fn visit_triangles_in_cone<F>(&self, world_cone: RayCone, origin: Vec3, mut visitor: F)
    where
        F: FnMut(&BvhTriangle),
    {
        self.visit_triangles_in_cone_while(world_cone, origin, |tri| {
            visitor(tri);
            true
        });
    }

    /// Visits CAD edges whose bounding box intersects `world_cone` (shifted to local space) in
    /// front-to-back child order, stopping immediately when `visitor` returns `false`.
    pub fn visit_edges_in_cone_while<F>(&self, world_cone: RayCone, origin: Vec3, mut visitor: F)
    where
        F: FnMut(&BvhEdge) -> bool,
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
        let Some(root) = self.edge_nodes.first() else {
            return;
        };
        if local_cone.intersects_bounds(root.bounds).is_none() {
            return;
        }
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
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(leaf_edges) = self.edges.get(first..end) {
                    for edge in leaf_edges {
                        if !visitor(edge) {
                            return;
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                let t_left = self
                    .edge_nodes
                    .get(left_idx as usize)
                    .and_then(|n| local_cone.intersects_bounds(n.bounds));
                let t_right = self
                    .edge_nodes
                    .get(right_idx as usize)
                    .and_then(|n| local_cone.intersects_bounds(n.bounds));
                match (t_left, t_right) {
                    (Some(tl), Some(tr)) => {
                        let (far, near) = if tl <= tr {
                            (right_idx, left_idx)
                        } else {
                            (left_idx, right_idx)
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = far;
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = near;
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
    }

    /// Visits triangles whose bounding box intersects `world_frustum` in front-to-back child
    /// order, allowing `visitor` to tighten `world_frustum` dynamically during traversal and
    /// stopping immediately when `visitor` returns `false`.
    pub fn visit_triangles_in_frustum_dynamic<F>(
        &self,
        world_frustum: &mut PickFrustum,
        origin: Vec3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhTriangle, &mut PickFrustum) -> bool,
    {
        if self.nodes.is_empty() || !origin.is_finite() {
            return;
        }
        let mut local_frustum = world_frustum.shifted_to_local(origin);
        let mut local_gen = world_frustum.generation();
        let Some(root) = self.nodes.first() else {
            return;
        };
        let Some((_, root_inside)) = local_frustum.classify_bounds_local(root.bounds) else {
            return;
        };
        let mut stack = [(0u32, local_gen, root_inside); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, pushed_gen, mut fully_inside)) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.nodes.get(node_idx as usize) else {
                continue;
            };
            if pushed_gen != local_gen {
                let Some((_, ins)) = local_frustum.classify_bounds_local(node.bounds) else {
                    continue;
                };
                fully_inside = ins;
            }
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(leaf_tris) = self.triangles.get(first..end) {
                    for tri in leaf_tris {
                        let keep = visitor(tri, world_frustum);
                        if world_frustum.generation() != local_gen {
                            local_frustum = world_frustum.shifted_to_local(origin);
                            local_gen = world_frustum.generation();
                        }
                        if !keep {
                            return;
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                if fully_inside {
                    if let Some(slot) = stack.get_mut(sp) {
                        *slot = (right_idx, local_gen, true);
                        sp += 1;
                    }
                    if let Some(slot) = stack.get_mut(sp) {
                        *slot = (left_idx, local_gen, true);
                        sp += 1;
                    }
                    continue;
                }
                let t_left = self
                    .nodes
                    .get(left_idx as usize)
                    .and_then(|n| local_frustum.classify_bounds_local(n.bounds));
                let t_right = self
                    .nodes
                    .get(right_idx as usize)
                    .and_then(|n| local_frustum.classify_bounds_local(n.bounds));
                match (t_left, t_right) {
                    (Some((tl, ins_l)), Some((tr, ins_r))) => {
                        let ((far, far_ins), (near, near_ins)) = if tl <= tr {
                            ((right_idx, ins_r), (left_idx, ins_l))
                        } else {
                            ((left_idx, ins_l), (right_idx, ins_r))
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (far, local_gen, far_ins);
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (near, local_gen, near_ins);
                            sp += 1;
                        }
                    }
                    (Some((_, ins_l)), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (left_idx, local_gen, ins_l);
                            sp += 1;
                        }
                    }
                    (None, Some((_, ins_r))) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (right_idx, local_gen, ins_r);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
    }

    /// Visits triangles whose bounding box intersects `world_frustum` (shifted once to local
    /// space) in front-to-back child order, stopping immediately when `visitor` returns `false`.
    pub fn visit_triangles_in_frustum_while<F>(
        &self,
        world_frustum: &PickFrustum,
        origin: Vec3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhTriangle) -> bool,
    {
        let mut f = *world_frustum;
        self.visit_triangles_in_frustum_dynamic(&mut f, origin, |tri, _| visitor(tri));
    }

    /// Visits CAD edges whose bounding box intersects `world_frustum` in front-to-back child
    /// order, allowing `visitor` to tighten `world_frustum` dynamically during traversal and
    /// stopping immediately when `visitor` returns `false`.
    pub fn visit_edges_in_frustum_dynamic<F>(
        &self,
        world_frustum: &mut PickFrustum,
        origin: Vec3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhEdge, &mut PickFrustum) -> bool,
    {
        if self.edge_nodes.is_empty() || !origin.is_finite() {
            return;
        }
        let mut local_frustum = world_frustum.shifted_to_local(origin);
        let mut local_gen = world_frustum.generation();
        let Some(root) = self.edge_nodes.first() else {
            return;
        };
        if local_frustum.intersects_bounds_local(root.bounds).is_none() {
            return;
        }
        let mut stack = [(0u32, local_gen); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, pushed_gen)) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.edge_nodes.get(node_idx as usize) else {
                continue;
            };
            if pushed_gen != local_gen
                && local_frustum.intersects_bounds_local(node.bounds).is_none()
            {
                continue;
            }
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(leaf_edges) = self.edges.get(first..end) {
                    for edge in leaf_edges {
                        let keep = visitor(edge, world_frustum);
                        if world_frustum.generation() != local_gen {
                            local_frustum = world_frustum.shifted_to_local(origin);
                            local_gen = world_frustum.generation();
                        }
                        if !keep {
                            return;
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                let t_left = self
                    .edge_nodes
                    .get(left_idx as usize)
                    .and_then(|n| local_frustum.intersects_bounds_local(n.bounds));
                let t_right = self
                    .edge_nodes
                    .get(right_idx as usize)
                    .and_then(|n| local_frustum.intersects_bounds_local(n.bounds));
                match (t_left, t_right) {
                    (Some(tl), Some(tr)) => {
                        let (far, near) = if tl <= tr {
                            (right_idx, left_idx)
                        } else {
                            (left_idx, right_idx)
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (far, local_gen);
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (near, local_gen);
                            sp += 1;
                        }
                    }
                    (Some(_), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (left_idx, local_gen);
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (right_idx, local_gen);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
    }

    /// Visits CAD edges whose bounding box intersects `world_frustum` (shifted once to local
    /// space) in front-to-back child order, stopping immediately when `visitor` returns `false`.
    pub fn visit_edges_in_frustum_while<F>(
        &self,
        world_frustum: &PickFrustum,
        origin: Vec3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhEdge) -> bool,
    {
        let mut f = *world_frustum;
        self.visit_edges_in_frustum_dynamic(&mut f, origin, |edge, _| visitor(edge));
    }

    /// Visits every CAD edge whose bounding box intersects `world_cone` (shifted to local space) in
    /// front-to-back child order.
    pub fn visit_edges_in_cone<F>(&self, world_cone: RayCone, origin: Vec3, mut visitor: F)
    where
        F: FnMut(&BvhEdge),
    {
        self.visit_edges_in_cone_while(world_cone, origin, |edge| {
            visitor(edge);
            true
        });
    }

    /// Computes the area-weighted world-space centroid of all triangles sharing `pick_id` (used
    /// for CAD planar face-center snapping).
    #[must_use]
    pub fn face_centroid(&self, pick_id: PickId, origin: Vec3) -> Option<Vec3> {
        if !origin.is_finite() || pick_id.is_none() {
            return None;
        }
        if let Some((uniform_pid, local_centroid)) = self.single_pick_centroid {
            return (uniform_pid == pick_id).then_some(origin + local_centroid);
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

const OCCLUDER_TRI_CACHE_CAP: usize = 12;

/// Reusable per-query occlusion cache accelerating coherent shadow/visibility rays in
/// [`SceneBvh::raycast_any_hinted`].
///
/// Stores the last occluding instance slot plus a 12-triangle world-space ring buffer so repeated
/// occlusion tests behind the same faceted front surface resolve without re-traversing the BVH.
#[derive(Debug, Clone, Copy, Default)]
pub struct OccluderHint {
    slot: Option<usize>,
    tris: [[Vec3; 3]; OCCLUDER_TRI_CACHE_CAP],
    tri_len: usize,
    tri_next: usize,
}

impl OccluderHint {
    /// Creates an empty occlusion cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slot: None,
            tris: [[Vec3::ZERO; 3]; OCCLUDER_TRI_CACHE_CAP],
            tri_len: 0,
            tri_next: 0,
        }
    }

    /// Seeds the occlusion cache from an already confirmed front surface [`RayHit`].
    #[must_use]
    pub fn from_hit(hit: RayHit) -> Self {
        let mut out = Self::new();
        out.slot = Some(hit.instance_id as usize);
        out.push_triangle(hit.vertices);
        out
    }

    #[inline]
    fn push_triangle(&mut self, tri: [Vec3; 3]) {
        if let Some(existing) = self.tris.get(..self.tri_len) {
            for &prev in existing {
                if prev == tri {
                    return;
                }
            }
        }
        if let Some(dst) = self.tris.get_mut(self.tri_next) {
            *dst = tri;
        }
        self.tri_next = (self.tri_next + 1) % OCCLUDER_TRI_CACHE_CAP;
        if self.tri_len < OCCLUDER_TRI_CACHE_CAP {
            self.tri_len += 1;
        }
    }

    /// Tests `ray` directly against the cached occluding triangles (`[0, max_t]`), returning
    /// `true` if any cached triangle unclippedly blocks `ray`.
    #[inline]
    #[must_use]
    pub fn test_cached_triangles(&self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> bool {
        if !max_t.is_finite() || max_t < 0.0 {
            return false;
        }
        if let Some(cached) = self.tris.get(..self.tri_len) {
            for &[a, b, c] in cached {
                if let Some((t, _, _, _)) = intersect_triangle_f64(ray, a, b, c, max_t)
                    && (clip_planes.is_empty() || point_passes_clip_planes(ray.at(t), clip_planes))
                {
                    return true;
                }
            }
        }
        false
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
    tlas_inst_bounds: Vec<Bounds3>,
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
        self.tlas_inst_bounds.clear();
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
        let inst_bounds: Vec<Bounds3> = order
            .iter()
            .map(|&slot| {
                self.instances
                    .get(slot as usize)
                    .and_then(Option::as_ref)
                    .map_or(Bounds3::EMPTY, SceneInstance::world_bounds)
            })
            .collect();
        self.tlas_nodes = nodes;
        self.tlas_order = order;
        self.tlas_inst_bounds = inst_bounds;
    }

    /// Read-only occlusion test on an already-built TLAS (caller must have called
    /// [`Self::ensure_built`]), allowing simultaneous traversal and occlusion checks without
    /// re-borrowing `&mut self`.
    #[must_use]
    pub fn raycast_any_hinted_built(
        &self,
        ray: Ray,
        clip_planes: &[Plane],
        max_t: f64,
        hint: &mut OccluderHint,
    ) -> bool {
        if !max_t.is_finite() || max_t < 0.0 {
            return false;
        }
        if hint.test_cached_triangles(ray, clip_planes, max_t) {
            return true;
        }
        if self.tlas_nodes.is_empty() {
            return false;
        }
        let hinted = hint.slot;
        if let Some(slot) = hinted
            && let Some(Some(inst)) = self.instances.get(slot)
            && inst.visible
            && let Some(tri) = inst
                .blas
                .raycast_any_tri(ray, inst.origin, clip_planes, max_t)
        {
            hint.push_triangle(tri);
            return true;
        }
        let Some(root) = self.tlas_nodes.first() else {
            return false;
        };
        if root.bounds.intersect_ray(ray, max_t).is_none() {
            return false;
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
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let (Some(slots), Some(bounds_slice)) = (
                    self.tlas_order.get(first..end),
                    self.tlas_inst_bounds.get(first..end),
                ) {
                    for (&slot, &b) in slots.iter().zip(bounds_slice.iter()) {
                        let slot_usize = slot as usize;
                        if hinted == Some(slot_usize) || b.intersect_ray(ray, max_t).is_none() {
                            continue;
                        }
                        let Some(Some(inst)) = self.instances.get(slot_usize) else {
                            continue;
                        };
                        if !inst.visible {
                            continue;
                        }
                        if let Some(tri) =
                            inst.blas
                                .raycast_any_tri(ray, inst.origin, clip_planes, max_t)
                        {
                            hint.slot = Some(slot_usize);
                            hint.push_triangle(tri);
                            return true;
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                let hit_l = self
                    .tlas_nodes
                    .get(left_idx as usize)
                    .and_then(|n| n.bounds.intersect_ray(ray, max_t));
                let hit_r = self
                    .tlas_nodes
                    .get(right_idx as usize)
                    .and_then(|n| n.bounds.intersect_ray(ray, max_t));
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
        false
    }

    /// Returns `true` if any visible, unclipped triangle in the scene intersects `ray` within
    /// `[0, max_t]`, testing cached occluding triangles and the last occluding instance slot in
    /// `hint` first and updating `hint` on hit.
    #[must_use]
    pub fn raycast_any_hinted(
        &mut self,
        ray: Ray,
        clip_planes: &[Plane],
        max_t: f64,
        hint: &mut OccluderHint,
    ) -> bool {
        if !max_t.is_finite() || max_t < 0.0 {
            return false;
        }
        if hint.test_cached_triangles(ray, clip_planes, max_t) {
            return true;
        }
        self.ensure_built();
        self.raycast_any_hinted_built(ray, clip_planes, max_t, hint)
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
                if let (Some(slots), Some(bounds_slice)) = (
                    self.tlas_order.get(first..end),
                    self.tlas_inst_bounds.get(first..end),
                ) {
                    for (&slot, &b) in slots.iter().zip(bounds_slice.iter()) {
                        if b.intersect_ray(ray, best_t).is_none() {
                            continue;
                        }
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

    /// Visits visible instances whose world AABB intersects `cone` in global front-to-back order
    /// (smallest entry `t_near` first), stopping immediately when `visitor` returns `false`.
    pub fn visit_instances_in_cone_while<F>(&mut self, cone: RayCone, mut visitor: F)
    where
        F: FnMut(&SceneInstance) -> bool,
    {
        #[derive(Clone, Copy)]
        struct ConeEntry {
            t_near: f64,
            is_instance: bool,
            index: u32,
        }
        impl PartialEq for ConeEntry {
            fn eq(&self, other: &Self) -> bool {
                self.t_near.to_bits() == other.t_near.to_bits()
                    && self.is_instance == other.is_instance
                    && self.index == other.index
            }
        }
        impl Eq for ConeEntry {}
        impl PartialOrd for ConeEntry {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for ConeEntry {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                // Min-heap: smaller `t_near` pops first; instances pop before nodes at equal `t`.
                other
                    .t_near
                    .total_cmp(&self.t_near)
                    .then_with(|| self.is_instance.cmp(&other.is_instance))
                    .then_with(|| other.index.cmp(&self.index))
            }
        }

        self.ensure_built();
        let Some(root) = self.tlas_nodes.first() else {
            return;
        };
        let Some(root_t) = cone.intersects_bounds(root.bounds) else {
            return;
        };
        let mut heap = std::collections::BinaryHeap::with_capacity(32);
        heap.push(ConeEntry {
            t_near: root_t,
            is_instance: false,
            index: 0,
        });
        while let Some(entry) = heap.pop() {
            if entry.is_instance {
                if let Some(Some(inst)) = self.instances.get(entry.index as usize)
                    && inst.visible
                    && !visitor(inst)
                {
                    return;
                }
                continue;
            }
            let Some(node) = self.tlas_nodes.get(entry.index as usize) else {
                continue;
            };
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(slots) = self.tlas_order.get(first..end) {
                    for &slot in slots {
                        if let Some(Some(inst)) = self.instances.get(slot as usize)
                            && inst.visible
                            && let Some(t_inst) = cone.intersects_bounds(inst.world_bounds())
                        {
                            heap.push(ConeEntry {
                                t_near: t_inst,
                                is_instance: true,
                                index: slot,
                            });
                        }
                    }
                }
            } else {
                let left_idx = entry.index.saturating_add(1);
                let right_idx = node.second_or_first;
                if let Some(left) = self.tlas_nodes.get(left_idx as usize)
                    && let Some(tl) = cone.intersects_bounds(left.bounds)
                {
                    heap.push(ConeEntry {
                        t_near: tl,
                        is_instance: false,
                        index: left_idx,
                    });
                }
                if let Some(right) = self.tlas_nodes.get(right_idx as usize)
                    && let Some(tr) = cone.intersects_bounds(right.bounds)
                {
                    heap.push(ConeEntry {
                        t_near: tr,
                        is_instance: false,
                        index: right_idx,
                    });
                }
            }
        }
    }

    /// Read-only zero-allocation front-to-back frustum traversal on an already-built TLAS (caller
    /// must have called [`Self::ensure_built`]), allowing `visitor` to tighten `frustum`
    /// dynamically during traversal and stopping immediately when `visitor` returns `false`.
    pub fn visit_instances_in_frustum_built<F>(&self, frustum: &mut PickFrustum, mut visitor: F)
    where
        F: FnMut(&SceneInstance, &mut PickFrustum) -> bool,
    {
        let Some(root) = self.tlas_nodes.first() else {
            return;
        };
        if frustum.intersects_bounds(root.bounds).is_none() {
            return;
        }
        let mut stack = [(0u32, frustum.generation()); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, pushed_gen)) = stack.get(sp) else {
                break;
            };
            let Some(node) = self.tlas_nodes.get(node_idx as usize) else {
                continue;
            };
            let cur_gen = frustum.generation();
            if pushed_gen != cur_gen && frustum.intersects_bounds(node.bounds).is_none() {
                continue;
            }
            if node.is_leaf() {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let (Some(slots), Some(bounds_slice)) = (
                    self.tlas_order.get(first..end),
                    self.tlas_inst_bounds.get(first..end),
                ) {
                    let mut hits = [(0.0_f64, 0u32); LEAF_MAX_PRIMS];
                    let mut hit_len = 0usize;
                    let mut overflow_start = None;
                    for (idx, (&slot, &b)) in slots.iter().zip(bounds_slice.iter()).enumerate() {
                        if let Some(t_inst) = frustum.intersects_bounds(b) {
                            if let Some(dst) = hits.get_mut(hit_len) {
                                *dst = (t_inst, slot);
                                hit_len += 1;
                            } else {
                                overflow_start = Some(idx);
                                break;
                            }
                        }
                    }
                    if let Some(active_hits) = hits.get_mut(..hit_len) {
                        if active_hits.len() > 1 {
                            active_hits.sort_by(|a, b| a.0.total_cmp(&b.0));
                        }
                        for &(_, slot) in active_hits.iter() {
                            if let Some(Some(inst)) = self.instances.get(slot as usize)
                                && inst.visible
                                && !visitor(inst, frustum)
                            {
                                return;
                            }
                        }
                    }
                    if let Some(start_extra) = overflow_start
                        && let (Some(extra_slots), Some(extra_bounds)) =
                            (slots.get(start_extra..), bounds_slice.get(start_extra..))
                    {
                        for (&slot, &b) in extra_slots.iter().zip(extra_bounds.iter()) {
                            if frustum.intersects_bounds(b).is_some()
                                && let Some(Some(inst)) = self.instances.get(slot as usize)
                                && inst.visible
                                && !visitor(inst, frustum)
                            {
                                return;
                            }
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                let t_left = self
                    .tlas_nodes
                    .get(left_idx as usize)
                    .and_then(|n| frustum.intersects_bounds(n.bounds));
                let t_right = self
                    .tlas_nodes
                    .get(right_idx as usize)
                    .and_then(|n| frustum.intersects_bounds(n.bounds));
                match (t_left, t_right) {
                    (Some(tl), Some(tr)) => {
                        let (far, near) = if tl <= tr {
                            (right_idx, left_idx)
                        } else {
                            (left_idx, right_idx)
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (far, cur_gen);
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (near, cur_gen);
                            sp += 1;
                        }
                    }
                    (Some(_), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (left_idx, cur_gen);
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (right_idx, cur_gen);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
    }

    /// Visits visible instances whose world AABB intersects `frustum` in global front-to-back
    /// order (smallest entry `t_near` first), stopping immediately when `visitor` returns `false`.
    pub fn visit_instances_in_frustum_while<F>(&mut self, frustum: &PickFrustum, mut visitor: F)
    where
        F: FnMut(&SceneInstance) -> bool,
    {
        self.ensure_built();
        let mut f = *frustum;
        self.visit_instances_in_frustum_built(&mut f, |inst, _| visitor(inst));
    }

    /// Visits every visible instance whose world AABB intersects `cone` in global front-to-back
    /// order.
    pub fn visit_instances_in_cone<F>(&mut self, cone: RayCone, mut visitor: F)
    where
        F: FnMut(&SceneInstance),
    {
        self.visit_instances_in_cone_while(cone, |inst| {
            visitor(inst);
            true
        });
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
