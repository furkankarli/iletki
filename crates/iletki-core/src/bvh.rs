//! Zero-dependency double-precision (`f64`) Bounding Volume Hierarchy (BVH) for sub-10 µs
//! analytical 3D raycasting, proximity queries and precision CAD snapping.
//!
//! Architecture:
//! - [`TriangleBvh`] is an immutable bottom-level acceleration structure (BLAS) storing compact
//!   chunk-local indexed positions (`[f32; 3]` when source geometry is `f32`-exact, or `[f64; 3]`
//!   when arbitrary `f64` coordinates are provided), compact `u16`/`u32` triangle and CAD edge
//!   indices, uniform or per-primitive 64-bit [`PickId`]s, and 32-byte cache-aligned flat SAH
//!   nodes built with a single-pass 3-axis 8-bin SAH sweep. Triangle intersection always promotes
//!   positions to `f64` for analytical precision.
//! - [`SceneBvh`] is a two-level top-level acceleration structure (TLAS) over [`SceneInstance`]s
//!   anchored at `f64` world origins. Supports both prebuilt [`Arc<TriangleBvh>`] instances and
//!   lazy on-demand BLAS builders ([`SceneBvh::set_lazy_instance`]) so enabling CPU-BVH on large
//!   CAD/BIM assemblies takes O(instances) time without blocking on unused chunks.
//! - Optional `feature = "threaded"` accelerates large single-mesh builds (`>= 16_384` primitives)
//!   and eager [`SceneBvh::build_all_blas`] using panic-safe `std::thread::Builder::spawn_scoped`
//!   with deterministic pre-order node layouts and automatic sequential fallback on thread-spawn
//!   failure. Compiles cleanly as a no-op on `wasm32-unknown-unknown`.

use crate::camera::{Camera, Projection};
use crate::math::{Bounds3, Mat4, Plane, Quat, Ray, RigidTransform3, Vec2, Vec3, Vec4};
use crate::mode::PickId;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

const SAH_BINS: usize = 8;
const TLAS_LEAF_MAX_PRIMS: usize = 4;
const BLAS_LEAF_MAX_PRIMS: usize = 12;
const BLAS_EDGE_LEAF_MAX_PRIMS: usize = 10;
const MAX_TREE_DEPTH: usize = 60;
const TRAVERSAL_STACK_CAP: usize = 64;
const CLIP_EPS: f64 = 1e-9;
const OCCLUDER_TRI_CACHE_CAP: usize = 12;
const MAX_FRUSTUM_PLANES: usize = 12;

#[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
const PARALLEL_BUILD_THRESHOLD: usize = 16_384;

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
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0)
    }
}

#[inline]
fn min_f64(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

#[inline]
fn max_f64(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

#[inline]
fn ray_inv_dir(dir: Vec3) -> Vec3 {
    Vec3::new(
        if dir.x.abs() > 1e-18 {
            1.0 / dir.x
        } else {
            0.0
        },
        if dir.y.abs() > 1e-18 {
            1.0 / dir.y
        } else {
            0.0
        },
        if dir.z.abs() > 1e-18 {
            1.0 / dir.z
        } else {
            0.0
        },
    )
}

/// Precomputed ray slab parameters enabling branchless single-instruction `min`/`max` AABB
/// intersection when all three direction components are finite and non-zero, falling back to the
/// exact zero-component `Bounds3` slab test otherwise.
#[derive(Clone, Copy)]
struct RaySlab {
    orig: Vec3,
    dir: Vec3,
    inv_dir: Vec3,
    all_nonzero: bool,
}

impl RaySlab {
    #[inline]
    fn new(orig: Vec3, dir: Vec3) -> Self {
        let inv_dir = ray_inv_dir(dir);
        let all_nonzero = orig.is_finite()
            && dir.is_finite()
            && inv_dir.is_finite()
            && dir.x.abs() > 1e-18
            && dir.y.abs() > 1e-18
            && dir.z.abs() > 1e-18;
        Self {
            orig,
            dir,
            inv_dir,
            all_nonzero,
        }
    }

    #[inline]
    fn intersect_f32(&self, min: [f32; 3], max: [f32; 3], max_t: f64) -> Option<f64> {
        let [min_x, min_y, min_z] = min;
        let [max_x, max_y, max_z] = max;
        if self.all_nonzero {
            let tx0 = (f64::from(min_x) - self.orig.x) * self.inv_dir.x;
            let tx1 = (f64::from(max_x) - self.orig.x) * self.inv_dir.x;
            let ty0 = (f64::from(min_y) - self.orig.y) * self.inv_dir.y;
            let ty1 = (f64::from(max_y) - self.orig.y) * self.inv_dir.y;
            let tz0 = (f64::from(min_z) - self.orig.z) * self.inv_dir.z;
            let tz1 = (f64::from(max_z) - self.orig.z) * self.inv_dir.z;
            let tmin = max_f64(
                max_f64(0.0, min_f64(tx0, tx1)),
                max_f64(min_f64(ty0, ty1), min_f64(tz0, tz1)),
            );
            let tmax = min_f64(
                min_f64(max_t, max_f64(tx0, tx1)),
                min_f64(max_f64(ty0, ty1), max_f64(tz0, tz1)),
            );
            (tmax >= tmin).then_some(tmin)
        } else {
            Bounds3 {
                min: Vec3::new(f64::from(min_x), f64::from(min_y), f64::from(min_z)),
                max: Vec3::new(f64::from(max_x), f64::from(max_y), f64::from(max_z)),
            }
            .intersect_ray_precomputed(self.orig, self.dir, self.inv_dir, max_t)
            .map(|(t, _)| t)
        }
    }

    #[inline]
    fn intersect_bounds3(&self, b: Bounds3, max_t: f64) -> Option<f64> {
        if b.min.x > b.max.x {
            return None;
        }
        if self.all_nonzero {
            let tx0 = (b.min.x - self.orig.x) * self.inv_dir.x;
            let tx1 = (b.max.x - self.orig.x) * self.inv_dir.x;
            let ty0 = (b.min.y - self.orig.y) * self.inv_dir.y;
            let ty1 = (b.max.y - self.orig.y) * self.inv_dir.y;
            let tz0 = (b.min.z - self.orig.z) * self.inv_dir.z;
            let tz1 = (b.max.z - self.orig.z) * self.inv_dir.z;
            let tmin = max_f64(
                max_f64(0.0, min_f64(tx0, tx1)),
                max_f64(min_f64(ty0, ty1), min_f64(tz0, tz1)),
            );
            let tmax = min_f64(
                min_f64(max_t, max_f64(tx0, tx1)),
                min_f64(max_f64(ty0, ty1), max_f64(tz0, tz1)),
            );
            (tmax >= tmin).then_some(tmin)
        } else {
            b.intersect_ray_precomputed(self.orig, self.dir, self.inv_dir, max_t)
                .map(|(t, _)| t)
        }
    }
}

#[derive(Clone, Copy)]
struct RawRayHit {
    slot: usize,
    t: f64,
    u: f64,
    v: f64,
    front: bool,
    a: Vec3,
    b: Vec3,
    c: Vec3,
}

trait TriIdx: Copy {
    fn unpack(self) -> [u32; 3];
}

impl TriIdx for [u16; 3] {
    #[inline]
    fn unpack(self) -> [u32; 3] {
        let [a, b, c] = self;
        [u32::from(a), u32::from(b), u32::from(c)]
    }
}

impl TriIdx for [u32; 3] {
    #[inline]
    fn unpack(self) -> [u32; 3] {
        self
    }
}

trait EdgeIdx: Copy {
    fn unpack(self) -> [u32; 2];
}

impl EdgeIdx for [u16; 2] {
    #[inline]
    fn unpack(self) -> [u32; 2] {
        let [a, b] = self;
        [u32::from(a), u32::from(b)]
    }
}

impl EdgeIdx for [u32; 2] {
    #[inline]
    fn unpack(self) -> [u32; 2] {
        self
    }
}

#[inline]
fn f64_to_f32_floor(v: f64) -> f32 {
    let clamped = v.clamp(f64::from(f32::MIN), f64::from(f32::MAX));
    let f = clamped as f32;
    if f.is_finite() && f64::from(f) > clamped {
        f.next_down()
    } else {
        f
    }
}

#[inline]
fn f64_to_f32_ceil(v: f64) -> f32 {
    let clamped = v.clamp(f64::from(f32::MIN), f64::from(f32::MAX));
    let f = clamped as f32;
    if f.is_finite() && f64::from(f) < clamped {
        f.next_up()
    } else {
        f
    }
}

#[inline]
fn is_exact_f32_coord(v: f64) -> bool {
    let f = v as f32;
    f.is_finite() && f64::from(f).to_bits() == (if v == 0.0 { 0.0_f64 } else { v }).to_bits()
}

#[inline]
fn is_exact_f32_vec3(v: Vec3) -> bool {
    is_exact_f32_coord(v.x) && is_exact_f32_coord(v.y) && is_exact_f32_coord(v.z)
}

#[inline]
fn f32_canon_bits(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

#[inline]
fn f64_canon_bits(v: f64) -> u64 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

/// Single `f64` triangle primitive used to construct or inspect a [`TriangleBvh`].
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

/// 56-byte `f64` flat BVH node in preorder DFS layout (used for UTM-precision TLAS and high-range
/// `f64` BLASes).
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Compact 32-byte `f32` local-space BVH node (two nodes per 64-byte L1 cache line) with
/// conservative outward-rounded bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
struct BvhNode32 {
    min: [f32; 3],
    second_or_first: u32,
    max: [f32; 3],
    count: u32,
}

const _: () = assert!(std::mem::size_of::<BvhNode32>() == 32);

impl BvhNode32 {
    #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
    #[inline]
    const fn is_leaf(&self) -> bool {
        self.count > 0
    }

    #[inline]
    fn bounds(&self) -> Bounds3 {
        let [min_x, min_y, min_z] = self.min;
        let [max_x, max_y, max_z] = self.max;
        Bounds3 {
            min: Vec3::new(f64::from(min_x), f64::from(min_y), f64::from(min_z)),
            max: Vec3::new(f64::from(max_x), f64::from(max_y), f64::from(max_z)),
        }
    }
}

#[derive(Debug, Clone)]
enum BvhNodes {
    F32(Box<[BvhNode32]>),
    F64(Box<[BvhNode]>),
}

impl Default for BvhNodes {
    fn default() -> Self {
        Self::F32(Box::default())
    }
}

impl BvhNodes {
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::F32(v) => v.is_empty(),
            Self::F64(v) => v.is_empty(),
        }
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        match self {
            Self::F32(v) => v.len().saturating_mul(std::mem::size_of::<BvhNode32>()),
            Self::F64(v) => v.len().saturating_mul(std::mem::size_of::<BvhNode>()),
        }
    }

    #[inline]
    fn get_node(&self, idx: usize) -> Option<(Bounds3, u32, u32)> {
        match self {
            Self::F32(v) => v.get(idx).map(|n| (n.bounds(), n.second_or_first, n.count)),
            Self::F64(v) => v.get(idx).map(|n| (n.bounds, n.second_or_first, n.count)),
        }
    }

    #[inline]
    fn first_bounds(&self) -> Option<Bounds3> {
        match self {
            Self::F32(v) => v.first().map(BvhNode32::bounds),
            Self::F64(v) => v.first().map(|n| n.bounds),
        }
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

    /// Moves this cone into the local frame of a BLAS placed by `transform` (radii and `t` are
    /// unchanged because the transform is rigid).
    #[must_use]
    pub fn transformed_to_local(&self, transform: &RigidTransform3) -> Self {
        Self {
            ray: Ray {
                origin: transform.inverse_transform_point(self.ray.origin),
                direction: transform.inverse_transform_vector(self.ray.direction),
            },
            base_radius: self.base_radius,
            tan_half_angle: self.tan_half_angle,
            max_t: self.max_t,
        }
    }

    /// Conservative intersection test between this ray cone and `bounds`.
    ///
    /// Computes the closest point along `[0, max_t]` to the box center and inflates the box by
    /// the cone radius at the farthest point of the box along the ray.
    #[must_use]
    pub fn intersects_bounds(&self, bounds: Bounds3) -> Option<f64> {
        if bounds.is_empty() || self.max_t.is_nan() || self.max_t <= 0.0 {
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
/// `[screen_pos.x ± half_extent_px] × [screen_pos.y ± half_extent_px]` clipped to `[min_t, max_t]`.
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
    /// Up to 12 inward-pointing planes `[nx, ny, nz, d]` in the `origin_ref` frame:
    /// left, right, bottom, top, near, optional seal plane, and up to 6 section clip planes.
    planes: [[f64; 4]; MAX_FRUSTUM_PLANES],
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
            planes: [
                left, right, bottom, top, near, [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4],
                [0.0; 4], [0.0; 4],
            ],
            plane_count: 5,
            generation: 0,
        })
    }

    /// Sets the active `[min_t, max_t]` depth slab in place.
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
            if let Some(p) = self.planes.get_mut(0) {
                *p = l;
            }
            if let Some(p) = self.planes.get_mut(1) {
                *p = r;
            }
            if let Some(p) = self.planes.get_mut(2) {
                *p = b;
            }
            if let Some(p) = self.planes.get_mut(3) {
                *p = t;
            }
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
        if self.plane_count < MAX_FRUSTUM_PLANES
            && point.is_finite()
            && normal.is_finite()
            && eps.is_finite()
        {
            let d = normal.dot(self.origin_ref - point) + eps;
            if let Some(slot) = self.planes.get_mut(self.plane_count) {
                *slot = [normal.x, normal.y, normal.z, d];
                self.plane_count += 1;
            }
        }
        self
    }

    /// Appends world-space section [`Plane`]s (`plane.signed_distance(p) >= 0` is kept) up to the
    /// frustum's plane capacity, conservatively padded so boundary primitives are never falsely
    /// culled at BVH nodes.
    #[inline]
    #[must_use]
    pub fn with_clip_planes(mut self, clip_planes: &[Plane]) -> Self {
        for plane in clip_planes {
            if self.plane_count >= MAX_FRUSTUM_PLANES {
                break;
            }
            if !plane.normal.is_finite() || !plane.d.is_finite() {
                continue;
            }
            let d = plane.normal.dot(self.origin_ref) + plane.d + 1e-7;
            if !d.is_finite() {
                continue;
            }
            if let Some(slot) = self.planes.get_mut(self.plane_count) {
                *slot = [plane.normal.x, plane.normal.y, plane.normal.z, d];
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
                let [px, py, pz, pd] = *p;
                *p = [px, py, pz, pd + px * delta.x + py * delta.y + pz * delta.z];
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

    /// Moves this frustum into the local frame of a BLAS placed by `transform`.
    ///
    /// Equals [`Self::shifted_to_local`] (bit-exact) when `transform` has no rotation. With a
    /// rotation, the plane normals and the center ray are rotated into the local frame, so local
    /// depth values `t` match world depth values.
    #[must_use]
    pub fn transformed_to_local(&self, transform: &RigidTransform3) -> Self {
        if !transform.has_rotation() {
            return self.shifted_to_local(transform.translation);
        }
        let delta = transform.translation - self.origin_ref;
        let mut planes = self.planes;
        if let Some(active) = planes.get_mut(..self.plane_count) {
            for p in active {
                let [px, py, pz, pd] = *p;
                let n = transform.inverse_transform_vector(Vec3::new(px, py, pz));
                *p = [
                    n.x,
                    n.y,
                    n.z,
                    pd + px * delta.x + py * delta.y + pz * delta.z,
                ];
            }
        }
        let local_origin = transform.inverse_transform_point(self.ray.origin);
        Self {
            ray: Ray {
                origin: local_origin,
                direction: transform.inverse_transform_vector(self.ray.direction),
            },
            origin_ref: Vec3::ZERO,
            ray_orig_rel: local_origin,
            min_t: self.min_t,
            max_t: self.max_t,
            planes,
            plane_count: self.plane_count,
            generation: self.generation,
        }
    }

    /// Fast local-space classification of a compact `f32` AABB assuming `origin_ref == Vec3::ZERO`
    /// (after [`Self::shifted_to_local`] or [`Self::transformed_to_local`]).
    ///
    /// When `need_inside` is `false` (for example on BVH leaf nodes that have no children), skips
    /// the second plane sweep that proves strict containment and returns `inside = false`.
    #[inline]
    #[must_use]
    pub fn classify_aabb32_local(
        &self,
        min: [f32; 3],
        max: [f32; 3],
        need_inside: bool,
    ) -> Option<(f64, bool)> {
        let [min_x32, min_y32, min_z32] = min;
        let [max_x32, max_y32, max_z32] = max;
        let min_x = f64::from(min_x32);
        let max_x = f64::from(max_x32);
        let min_y = f64::from(min_y32);
        let max_y = f64::from(max_y32);
        let min_z = f64::from(min_z32);
        let max_z = f64::from(max_z32);
        if !(min_x <= max_x && min_y <= max_y && min_z <= max_z) {
            return None;
        }

        if self.plane_count == 5 {
            let [pl0, pl1, pl2, pl3, pl4, ..] = self.planes;
            for [p0, p1, p2, p3] in [pl0, pl1, pl2, pl3, pl4] {
                let px = if p0 >= 0.0 { max_x } else { min_x };
                let py = if p1 >= 0.0 { max_y } else { min_y };
                let pz = if p2 >= 0.0 { max_z } else { min_z };
                if p0 * px + p1 * py + p2 * pz + p3 < -1e-9 {
                    return None;
                }
            }
        } else if let Some(active) = self.planes.get(..self.plane_count) {
            for &[p0, p1, p2, p3] in active {
                let px = if p0 >= 0.0 { max_x } else { min_x };
                let py = if p1 >= 0.0 { max_y } else { min_y };
                let pz = if p2 >= 0.0 { max_z } else { min_z };
                if p0 * px + p1 * py + p2 * pz + p3 < -1e-9 {
                    return None;
                }
            }
        }
        let dir = self.ray.direction;
        let (nx, px) = if dir.x >= 0.0 {
            (min_x, max_x)
        } else {
            (max_x, min_x)
        };
        let (ny, py) = if dir.y >= 0.0 {
            (min_y, max_y)
        } else {
            (max_y, min_y)
        };
        let (nz, pz) = if dir.z >= 0.0 {
            (min_z, max_z)
        } else {
            (max_z, min_z)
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
        let mut inside = need_inside && t_min_box >= self.min_t && t_max_box <= self.max_t;
        if inside {
            if self.plane_count == 5 {
                let [pl0, pl1, pl2, pl3, pl4, ..] = self.planes;
                for [p0, p1, p2, p3] in [pl0, pl1, pl2, pl3, pl4] {
                    let vx = if p0 >= 0.0 { min_x } else { max_x };
                    let vy = if p1 >= 0.0 { min_y } else { max_y };
                    let vz = if p2 >= 0.0 { min_z } else { max_z };
                    if p0 * vx + p1 * vy + p2 * vz + p3 < 0.0 {
                        inside = false;
                        break;
                    }
                }
            } else if let Some(active) = self.planes.get(..self.plane_count) {
                for &[p0, p1, p2, p3] in active {
                    let vx = if p0 >= 0.0 { min_x } else { max_x };
                    let vy = if p1 >= 0.0 { min_y } else { max_y };
                    let vz = if p2 >= 0.0 { min_z } else { max_z };
                    if p0 * vx + p1 * vy + p2 * vz + p3 < 0.0 {
                        inside = false;
                        break;
                    }
                }
            }
        }
        Some((max_f64(t_min_box, self.min_t), inside))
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
        // Fast rejection pass: test positive vertex against every active plane and depth slab
        // first so the ~90% of rejected BVH nodes never compute the negative-vertex inside test.
        if let Some(active) = self.planes.get(..self.plane_count) {
            for &[p0, p1, p2, p3] in active {
                let px = if p0 >= 0.0 { bmax.x } else { bmin.x };
                let py = if p1 >= 0.0 { bmax.y } else { bmin.y };
                let pz = if p2 >= 0.0 { bmax.z } else { bmin.z };
                if p0 * px + p1 * py + p2 * pz + p3 < -1e-9 {
                    return None;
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
        let mut inside = t_min_box >= self.min_t && t_max_box <= self.max_t;
        if inside && let Some(active) = self.planes.get(..self.plane_count) {
            for &[p0, p1, p2, p3] in active {
                let vx = if p0 >= 0.0 { bmin.x } else { bmax.x };
                let vy = if p1 >= 0.0 { bmin.y } else { bmax.y };
                let vz = if p2 >= 0.0 { bmin.z } else { bmax.z };
                if p0 * vx + p1 * vy + p2 * vz + p3 < 0.0 {
                    inside = false;
                    break;
                }
            }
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
    /// Tests the tight screen-space side planes first and returns the lower-bound entry distance
    /// `t_near >= 0.0` along `ray.direction` for front-to-back child ordering.
    #[inline]
    #[must_use]
    pub fn intersects_bounds(&self, bounds: Bounds3) -> Option<f64> {
        if bounds.is_empty() {
            return None;
        }
        let bmin = bounds.min - self.origin_ref;
        let bmax = bounds.max - self.origin_ref;

        if let Some(active) = self.planes.get(..self.plane_count) {
            for &[p0, p1, p2, p3] in active {
                let vx = if p0 >= 0.0 { bmax.x } else { bmin.x };
                let vy = if p1 >= 0.0 { bmax.y } else { bmin.y };
                let vz = if p2 >= 0.0 { bmax.z } else { bmin.z };
                if p0 * vx + p1 * vy + p2 * vz + p3 < -1e-9 {
                    return None;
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
        Some(t_min_box.max(self.min_t))
    }
}

const MAX_DISK_EXTRA_PLANES: usize = 8;

/// Precomputed plane with component-wise absolute normal for branchless center+half-extent AABB
/// interval evaluation (`dot(n, c) + d ± dot(|n|, h)`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct DiskPlane {
    n: Vec3,
    d: f64,
    abs_n: Vec3,
}

impl DiskPlane {
    const ZERO: Self = Self {
        n: Vec3::ZERO,
        d: 0.0,
        abs_n: Vec3::ZERO,
    };

    #[inline]
    fn from_coeffs(x: f64, y: f64, z: f64, d: f64) -> Option<Self> {
        if x.is_finite() && y.is_finite() && z.is_finite() && d.is_finite() {
            let n = Vec3::new(x, y, z);
            Some(Self {
                n,
                d,
                abs_n: Vec3::new(x.abs(), y.abs(), z.abs()),
            })
        } else {
            None
        }
    }

    #[inline]
    fn shifted(&self, delta: Vec3) -> Self {
        Self {
            n: self.n,
            d: self.d + self.n.dot(delta),
            abs_n: self.abs_n,
        }
    }

    #[inline]
    fn transformed(&self, transform: &RigidTransform3, delta: Vec3) -> Self {
        let n = transform.inverse_transform_vector(self.n);
        Self {
            n,
            d: self.d + self.n.dot(delta),
            abs_n: Vec3::new(n.x.abs(), n.y.abs(), n.z.abs()),
        }
    }
}

/// Circular screen-space pick volume centered on `screen_pos` enabling single-pass best-first
/// `(d2_lb, t_near)` branch-and-bound traversal across [`SceneBvh`] and [`TriangleBvh`].
///
/// Computes exact, branchless lower bounds on squared pixel distance `d2_lb <= (ex² + ey²) / cw²`
/// directly from center/half-extent AABB intervals so shrinking `max_r_sq` dynamically prunes
/// stacked BVH nodes in a single `f64` comparison without rebuilding frustum planes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickDisk {
    /// Center pick ray in world space (`ray.origin` sits on the near plane).
    pub ray: Ray,
    /// Camera-relative reference origin subtracted from world AABBs (`Vec3::ZERO` in BLAS-local
    /// space after [`Self::shifted_to_local`] or [`Self::transformed_to_local`]).
    origin_ref: Vec3,
    /// Ray origin relative to `origin_ref`.
    ray_orig_rel: Vec3,
    /// Component-wise absolute ray direction for branchless depth-slab bounds.
    abs_ray_dir: Vec3,
    /// Minimum depth along `ray.direction` (`>= 0.0`).
    pub min_t: f64,
    /// Maximum depth along `ray.direction` (`>= 0.0`).
    pub max_t: f64,
    /// Screen-X offset plane: `sx · p = (screen_x(p) - screen_pos.x) * cw`.
    sx: DiskPlane,
    /// Screen-Y offset plane: `sy · p = (screen_y(p) - screen_pos.y) * cw`.
    sy: DiskPlane,
    /// Clip-space homogeneous W plane: `w · p = cw`.
    w: DiskPlane,
    /// Additional half-space cull planes (`p · n + d >= 0`): near plane, optional seal plane,
    /// and up to 6 section clip planes.
    extra_planes: [DiskPlane; MAX_DISK_EXTRA_PLANES],
    extra_count: usize,
}

impl PickDisk {
    /// Constructs a circular [`PickDisk`] around `screen_pos` for a 3D perspective or
    /// orthographic [`Camera`].
    #[must_use]
    pub fn from_camera(camera: &Camera, screen_pos: Vec2, viewport_size: Vec2) -> Option<Self> {
        if matches!(camera.projection, Projection::Ortho2D { .. })
            || !screen_pos.is_finite()
            || !viewport_size.is_finite()
            || viewport_size.x <= 0.0
            || viewport_size.y <= 0.0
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

        let ncx = (2.0 * screen_pos.x / viewport_size.x) - 1.0;
        let ncy = 1.0 - (2.0 * screen_pos.y / viewport_size.y);
        let half_w = 0.5 * viewport_size.x;
        let half_h = 0.5 * viewport_size.y;

        let sx = DiskPlane::from_coeffs(
            (r0.x - ncx * r3.x) * half_w,
            (r0.y - ncx * r3.y) * half_w,
            (r0.z - ncx * r3.z) * half_w,
            (r0.w - ncx * r3.w) * half_w,
        )?;
        let sy = DiskPlane::from_coeffs(
            (ncy * r3.x - r1.x) * half_h,
            (ncy * r3.y - r1.y) * half_h,
            (ncy * r3.z - r1.z) * half_h,
            (ncy * r3.w - r1.w) * half_h,
        )?;
        let w = DiskPlane::from_coeffs(r3.x, r3.y, r3.z, r3.w)?;
        let near = DiskPlane::from_coeffs(r3.x - r2.x, r3.y - r2.y, r3.z - r2.z, r3.w - r2.w)?;

        let max_t = match camera.projection {
            Projection::Perspective3D { .. } => 1e12,
            Projection::Ortho3D { near, far, .. } => (far - near).abs().max(1.0) * 2.0,
            Projection::Ortho2D { .. } => return None,
        };

        let mut extra_planes = [DiskPlane::ZERO; MAX_DISK_EXTRA_PLANES];
        if let Some(slot) = extra_planes.first_mut() {
            *slot = near;
        }
        Some(Self {
            ray,
            origin_ref: cam_pos,
            ray_orig_rel: ray.origin - cam_pos,
            abs_ray_dir: Vec3::new(
                ray.direction.x.abs(),
                ray.direction.y.abs(),
                ray.direction.z.abs(),
            ),
            min_t: 0.0,
            max_t,
            sx,
            sy,
            w,
            extra_planes,
            extra_count: 1,
        })
    }

    /// Returns a copy of this disk clamped to `max_t` (no-op if invalid or larger).
    #[inline]
    #[must_use]
    pub fn with_max_t(mut self, max_t: f64) -> Self {
        if max_t.is_finite() && max_t > 0.0 && max_t < self.max_t {
            self.max_t = max_t;
        }
        self
    }

    /// Appends an extra world-space half-space cull plane `(p - point) · normal + eps >= 0`.
    #[inline]
    #[must_use]
    pub fn with_world_half_space(mut self, point: Vec3, normal: Vec3, eps: f64) -> Self {
        if self.extra_count < MAX_DISK_EXTRA_PLANES
            && point.is_finite()
            && normal.is_finite()
            && eps.is_finite()
            && let Some(p) = DiskPlane::from_coeffs(
                normal.x,
                normal.y,
                normal.z,
                normal.dot(self.origin_ref - point) + eps,
            )
            && let Some(slot) = self.extra_planes.get_mut(self.extra_count)
        {
            *slot = p;
            self.extra_count += 1;
        }
        self
    }

    /// Appends world-space section [`Plane`]s (`plane.signed_distance(p) >= 0` is kept),
    /// conservatively padded so boundary primitives are never falsely culled at BVH nodes.
    #[inline]
    #[must_use]
    pub fn with_clip_planes(mut self, clip_planes: &[Plane]) -> Self {
        for plane in clip_planes {
            if self.extra_count >= MAX_DISK_EXTRA_PLANES {
                break;
            }
            if !plane.normal.is_finite() || !plane.d.is_finite() {
                continue;
            }
            let d = plane.normal.dot(self.origin_ref) + plane.d + 1e-7;
            if let Some(p) =
                DiskPlane::from_coeffs(plane.normal.x, plane.normal.y, plane.normal.z, d)
                && let Some(slot) = self.extra_planes.get_mut(self.extra_count)
            {
                *slot = p;
                self.extra_count += 1;
            }
        }
        self
    }

    /// Shifts this pick disk into a BLAS's local coordinate space anchored at `blas_origin`.
    #[inline]
    #[must_use]
    pub fn shifted_to_local(&self, blas_origin: Vec3) -> Self {
        let delta = blas_origin - self.origin_ref;
        let mut extra_planes = self.extra_planes;
        if let Some(active) = extra_planes.get_mut(..self.extra_count) {
            for p in active {
                *p = p.shifted(delta);
            }
        }
        Self {
            ray: self.ray,
            origin_ref: Vec3::ZERO,
            ray_orig_rel: self.ray.origin - blas_origin,
            abs_ray_dir: self.abs_ray_dir,
            min_t: self.min_t,
            max_t: self.max_t,
            sx: self.sx.shifted(delta),
            sy: self.sy.shifted(delta),
            w: self.w.shifted(delta),
            extra_planes,
            extra_count: self.extra_count,
        }
    }

    /// Moves this pick disk into the local frame of a BLAS placed by rigid `transform`.
    #[inline]
    #[must_use]
    pub fn transformed_to_local(&self, transform: &RigidTransform3) -> Self {
        if !transform.has_rotation() {
            return self.shifted_to_local(transform.translation);
        }
        let delta = transform.translation - self.origin_ref;
        let mut extra_planes = self.extra_planes;
        if let Some(active) = extra_planes.get_mut(..self.extra_count) {
            for p in active {
                *p = p.transformed(transform, delta);
            }
        }
        let local_origin = transform.inverse_transform_point(self.ray.origin);
        let local_dir = transform.inverse_transform_vector(self.ray.direction);
        Self {
            ray: Ray {
                origin: local_origin,
                direction: local_dir,
            },
            origin_ref: Vec3::ZERO,
            ray_orig_rel: local_origin,
            abs_ray_dir: Vec3::new(local_dir.x.abs(), local_dir.y.abs(), local_dir.z.abs()),
            min_t: self.min_t,
            max_t: self.max_t,
            sx: self.sx.transformed(transform, delta),
            sy: self.sy.transformed(transform, delta),
            w: self.w.transformed(transform, delta),
            extra_planes,
            extra_count: self.extra_count,
        }
    }

    #[inline]
    fn classify_center_half(&self, c: Vec3, h: Vec3, max_r_sq: f64) -> Option<(f64, f64)> {
        if !(h.x >= 0.0 && h.y >= 0.0 && h.z >= 0.0) || !max_r_sq.is_finite() || max_r_sq < 0.0 {
            return None;
        }
        let dir = self.ray.direction;
        let ro = self.ray_orig_rel;
        let tc = (c.x - ro.x) * dir.x + (c.y - ro.y) * dir.y + (c.z - ro.z) * dir.z;
        let tr = h.x * self.abs_ray_dir.x + h.y * self.abs_ray_dir.y + h.z * self.abs_ray_dir.z;
        if tc + tr < self.min_t - 1e-6 {
            return None;
        }
        let t_min_box = tc - tr;
        if t_min_box > self.max_t {
            return None;
        }

        let wc = self.w.n.x * c.x + self.w.n.y * c.y + self.w.n.z * c.z + self.w.d;
        let wr = self.w.abs_n.x * h.x + self.w.abs_n.y * h.y + self.w.abs_n.z * h.z;
        let max_cw = wc + wr;
        if max_cw <= 1e-12 {
            return None;
        }

        let r_sq_pad = max_r_sq * (1.0 + 1e-6) + 1e-8;
        let cw2 = max_cw * max_cw;
        let limit_e2 = r_sq_pad * cw2;

        let xc = self.sx.n.x * c.x + self.sx.n.y * c.y + self.sx.n.z * c.z + self.sx.d;
        let xr = self.sx.abs_n.x * h.x + self.sx.abs_n.y * h.y + self.sx.abs_n.z * h.z;
        let abs_ex = max_f64(xc.abs() - xr, 0.0);
        let ex2 = abs_ex * abs_ex;
        if ex2 > limit_e2 {
            return None;
        }

        let yc = self.sy.n.x * c.x + self.sy.n.y * c.y + self.sy.n.z * c.z + self.sy.d;
        let yr = self.sy.abs_n.x * h.x + self.sy.abs_n.y * h.y + self.sy.abs_n.z * h.z;
        let abs_ey = max_f64(yc.abs() - yr, 0.0);
        let e2 = ex2 + abs_ey * abs_ey;
        if e2 > limit_e2 {
            return None;
        }

        let [p0, p1, ..] = &self.extra_planes;
        if self.extra_count == 1 {
            let dc = p0.n.x * c.x + p0.n.y * c.y + p0.n.z * c.z + p0.d;
            let dr = p0.abs_n.x * h.x + p0.abs_n.y * h.y + p0.abs_n.z * h.z;
            if dc + dr < -1e-9 {
                return None;
            }
        } else if self.extra_count == 2 {
            let dc0 = p0.n.x * c.x + p0.n.y * c.y + p0.n.z * c.z + p0.d;
            let dr0 = p0.abs_n.x * h.x + p0.abs_n.y * h.y + p0.abs_n.z * h.z;
            if dc0 + dr0 < -1e-9 {
                return None;
            }
            let dc1 = p1.n.x * c.x + p1.n.y * c.y + p1.n.z * c.z + p1.d;
            let dr1 = p1.abs_n.x * h.x + p1.abs_n.y * h.y + p1.abs_n.z * h.z;
            if dc1 + dr1 < -1e-9 {
                return None;
            }
        } else if let Some(extras) = self.extra_planes.get(..self.extra_count) {
            for p in extras {
                let dc = p.n.x * c.x + p.n.y * c.y + p.n.z * c.z + p.d;
                let dr = p.abs_n.x * h.x + p.abs_n.y * h.y + p.abs_n.z * h.z;
                if dc + dr < -1e-9 {
                    return None;
                }
            }
        }

        let d2_lb = if e2 <= 0.0 { 0.0 } else { e2 / cw2 };
        Some((d2_lb, max_f64(t_min_box, self.min_t)))
    }

    /// Branchless local-space classification of a compact `f32` AABB against this disk with
    /// active squared pixel radius `max_r_sq`. Returns `Some((d2_lb, t_near))` where `d2_lb` is a
    /// guaranteed lower bound on squared pixel distance for every point inside the AABB.
    #[inline]
    #[must_use]
    pub fn classify_aabb32_local(
        &self,
        min: [f32; 3],
        max: [f32; 3],
        max_r_sq: f64,
    ) -> Option<(f64, f64)> {
        let [min_x32, min_y32, min_z32] = min;
        let [max_x32, max_y32, max_z32] = max;
        let min_x = f64::from(min_x32);
        let min_y = f64::from(min_y32);
        let min_z = f64::from(min_z32);
        let max_x = f64::from(max_x32);
        let max_y = f64::from(max_y32);
        let max_z = f64::from(max_z32);
        let c = Vec3::new(
            0.5 * (min_x + max_x),
            0.5 * (min_y + max_y),
            0.5 * (min_z + max_z),
        );
        let h = Vec3::new(
            0.5 * (max_x - min_x),
            0.5 * (max_y - min_y),
            0.5 * (max_z - min_z),
        );
        self.classify_center_half(c, h, max_r_sq)
    }

    /// Branchless local-space classification of an `f64` [`Bounds3`] (`origin_ref == Vec3::ZERO`).
    #[inline]
    #[must_use]
    pub fn classify_bounds_local(&self, bounds: Bounds3, max_r_sq: f64) -> Option<(f64, f64)> {
        if bounds.min.x > bounds.max.x {
            return None;
        }
        let c = (bounds.min + bounds.max) * 0.5;
        let h = (bounds.max - bounds.min) * 0.5;
        self.classify_center_half(c, h, max_r_sq)
    }

    /// Branchless world-space classification of an `f64` [`Bounds3`] in the `origin_ref` frame.
    #[inline]
    #[must_use]
    pub fn classify_bounds(&self, bounds: Bounds3, max_r_sq: f64) -> Option<(f64, f64)> {
        if bounds.min.x > bounds.max.x {
            return None;
        }
        let bmin = bounds.min - self.origin_ref;
        let bmax = bounds.max - self.origin_ref;
        let c = (bmin + bmax) * 0.5;
        let h = (bmax - bmin) * 0.5;
        self.classify_center_half(c, h, max_r_sq)
    }
}

#[derive(Debug, Clone, Copy)]
struct DiskHeapEntry {
    d2_lb: f64,
    t_near: f64,
    index: u32,
    is_instance: bool,
}

impl DiskHeapEntry {
    #[inline]
    fn is_closer_than(&self, other: &Self) -> bool {
        if self.d2_lb < other.d2_lb {
            true
        } else if self.d2_lb > other.d2_lb {
            false
        } else if self.t_near < other.t_near {
            true
        } else if self.t_near > other.t_near {
            false
        } else {
            self.is_instance && !other.is_instance
        }
    }
}

/// Reusable best-first priority queue scratch buffer for zero-allocation [`PickDisk`] traversal
/// across [`SceneBvh::visit_instances_in_disk_built`] and
/// [`TriangleBvh::visit_triangles_indexed_in_disk_transformed`].
#[derive(Debug, Clone, Default)]
pub struct DiskHeap {
    entries: Vec<DiskHeapEntry>,
}

impl DiskHeap {
    /// Creates a reusable empty priority-queue scratch buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::with_capacity(128),
        }
    }

    /// Releases excess capacity if a single very wide query expanded the buffer past 4096 entries.
    pub fn shrink_if_oversized(&mut self) {
        if self.entries.capacity() > 4096 {
            self.entries = Vec::with_capacity(128);
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.entries.clear();
    }

    #[inline]
    fn peek_is_closer_than(&self, cand: &DiskHeapEntry) -> bool {
        self.entries
            .first()
            .is_some_and(|top| top.is_closer_than(cand))
    }

    #[inline]
    fn peek_d2_lb(&self) -> f64 {
        self.entries.first().map_or(f64::INFINITY, |top| top.d2_lb)
    }

    #[inline]
    fn push(&mut self, item: DiskHeapEntry) {
        let mut idx = self.entries.len();
        self.entries.push(item);
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            let Some(&p_item) = self.entries.get(parent) else {
                break;
            };
            if item.is_closer_than(&p_item) {
                if let Some(slot) = self.entries.get_mut(idx) {
                    *slot = p_item;
                }
                idx = parent;
            } else {
                break;
            }
        }
        if let Some(slot) = self.entries.get_mut(idx) {
            *slot = item;
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<DiskHeapEntry> {
        let last = self.entries.pop()?;
        let Some(&top) = self.entries.first() else {
            return Some(last);
        };
        let len = self.entries.len();
        let mut idx = 0usize;
        loop {
            let left = (idx << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let mut best = left;
            if right < len
                && let (Some(r_item), Some(l_item)) =
                    (self.entries.get(right), self.entries.get(left))
                && r_item.is_closer_than(l_item)
            {
                best = right;
            }
            let Some(&b_item) = self.entries.get(best) else {
                break;
            };
            if b_item.is_closer_than(&last) {
                if let Some(slot) = self.entries.get_mut(idx) {
                    *slot = b_item;
                }
                idx = best;
            } else {
                break;
            }
        }
        if let Some(slot) = self.entries.get_mut(idx) {
            *slot = last;
        }
        Some(top)
    }
}

// ============================================================================
// Single-pass 3-axis 8-bin SAH builders (f64 TLAS/BLAS + compact f32 BLAS)
// ============================================================================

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

#[inline]
fn axis_coord(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn compute_prim_bounds(prims: &[BuildPrim]) -> (Bounds3, Bounds3) {
    let mut bounds = Bounds3::EMPTY;
    let mut cbounds = Bounds3::EMPTY;
    for p in prims {
        bounds.include_bounds(p.bounds);
        cbounds.include(p.centroid);
    }
    (bounds, cbounds)
}

fn choose_sah_split_64(
    prims: &[BuildPrim],
    bounds: Bounds3,
    centroid_bounds: Bounds3,
) -> (usize, f64) {
    let c_size = centroid_bounds.size();
    let parent_area = bounds.surface_area();
    let mut best_cost = f64::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0_f64;

    if parent_area > 1e-18 {
        let valid_x = c_size.x > 1e-12;
        let valid_y = c_size.y > 1e-12;
        let valid_z = c_size.z > 1e-12;
        let scale_x = if valid_x {
            (SAH_BINS as f64) / c_size.x
        } else {
            0.0
        };
        let scale_y = if valid_y {
            (SAH_BINS as f64) / c_size.y
        } else {
            0.0
        };
        let scale_z = if valid_z {
            (SAH_BINS as f64) / c_size.z
        } else {
            0.0
        };
        let min_x = centroid_bounds.min.x;
        let min_y = centroid_bounds.min.y;
        let min_z = centroid_bounds.min.z;

        let mut bins_x = [SahBin::EMPTY; SAH_BINS];
        let mut bins_y = [SahBin::EMPTY; SAH_BINS];
        let mut bins_z = [SahBin::EMPTY; SAH_BINS];

        // Single pass over primitives populates all 3 axes' 8 SAH bins simultaneously.
        for p in prims {
            if valid_x {
                let bx = ((p.centroid.x - min_x) * scale_x)
                    .floor()
                    .clamp(0.0, (SAH_BINS - 1) as f64) as usize;
                if let Some(bin) = bins_x.get_mut(bx) {
                    bin.count += 1;
                    bin.bounds.include_bounds(p.bounds);
                }
            }
            if valid_y {
                let by = ((p.centroid.y - min_y) * scale_y)
                    .floor()
                    .clamp(0.0, (SAH_BINS - 1) as f64) as usize;
                if let Some(bin) = bins_y.get_mut(by) {
                    bin.count += 1;
                    bin.bounds.include_bounds(p.bounds);
                }
            }
            if valid_z {
                let bz = ((p.centroid.z - min_z) * scale_z)
                    .floor()
                    .clamp(0.0, (SAH_BINS - 1) as f64) as usize;
                if let Some(bin) = bins_z.get_mut(bz) {
                    bin.count += 1;
                    bin.bounds.include_bounds(p.bounds);
                }
            }
        }

        let axis_sets = [
            (0usize, valid_x, min_x, c_size.x, &bins_x),
            (1usize, valid_y, min_y, c_size.y, &bins_y),
            (2usize, valid_z, min_z, c_size.z, &bins_z),
        ];
        for (axis, valid, min_c, extent, bins) in axis_sets {
            if !valid {
                continue;
            }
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

    if best_cost.is_finite() {
        (best_axis, best_split_pos)
    } else {
        let axis = if c_size.x >= c_size.y && c_size.x >= c_size.z {
            0
        } else if c_size.y >= c_size.z {
            1
        } else {
            2
        };
        let split = axis_coord(centroid_bounds.min, axis) + axis_coord(c_size, axis) * 0.5;
        (axis, split)
    }
}

fn partition_with_bounds_64(
    prims: &mut [BuildPrim],
    axis: usize,
    split_pos: f64,
) -> (usize, Bounds3, Bounds3, Bounds3, Bounds3) {
    let mut left_b = Bounds3::EMPTY;
    let mut left_cb = Bounds3::EMPTY;
    let mut right_b = Bounds3::EMPTY;
    let mut right_cb = Bounds3::EMPTY;
    let mut i = 0usize;
    let mut j = prims.len();
    while i < j {
        if let Some(&p) = prims.get(i) {
            if axis_coord(p.centroid, axis) < split_pos {
                left_b.include_bounds(p.bounds);
                left_cb.include(p.centroid);
                i += 1;
            } else {
                right_b.include_bounds(p.bounds);
                right_cb.include(p.centroid);
                j -= 1;
                if i < j && j < prims.len() {
                    prims.swap(i, j);
                }
            }
        } else {
            break;
        }
    }
    (i, left_b, left_cb, right_b, right_cb)
}

#[allow(clippy::too_many_arguments)]
fn build_node_64_serial(
    prims: &mut [BuildPrim],
    global_start: usize,
    depth: usize,
    leaf_max: usize,
    bounds: Bounds3,
    centroid_bounds: Bounds3,
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let node_idx = nodes.len() as u32;
    let count = prims.len();
    nodes.push(BvhNode {
        bounds,
        second_or_first: global_start as u32,
        count: count as u32,
    });

    if count <= leaf_max || depth >= MAX_TREE_DEPTH {
        return node_idx;
    }

    let c_size = centroid_bounds.size();
    let max_extent = c_size.x.max(c_size.y).max(c_size.z);
    if !max_extent.is_finite() || max_extent <= 1e-12 {
        return node_idx;
    }

    let (axis, split_pos) = choose_sah_split_64(prims, bounds, centroid_bounds);
    let (mid, mut lb, mut lcb, mut rb, mut rcb) = partition_with_bounds_64(prims, axis, split_pos);
    let split_rel = if mid == 0 || mid >= count {
        let half = count / 2;
        if let Some(left_slice) = prims.get(..half) {
            let (b, cb) = compute_prim_bounds(left_slice);
            lb = b;
            lcb = cb;
        }
        if let Some(right_slice) = prims.get(half..) {
            let (b, cb) = compute_prim_bounds(right_slice);
            rb = b;
            rcb = cb;
        }
        half
    } else {
        mid
    };
    if split_rel == 0 || split_rel >= count {
        return node_idx;
    }

    let (left_prims, right_prims) = prims.split_at_mut(split_rel);
    let _left = build_node_64_serial(
        left_prims,
        global_start,
        depth + 1,
        leaf_max,
        lb,
        lcb,
        nodes,
    );
    let right = build_node_64_serial(
        right_prims,
        global_start + split_rel,
        depth + 1,
        leaf_max,
        rb,
        rcb,
        nodes,
    );
    if let Some(node) = nodes.get_mut(node_idx as usize) {
        node.second_or_first = right;
        node.count = 0;
    }
    node_idx
}

#[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
fn build_node_64_parallel(
    prims: &mut [BuildPrim],
    global_start: usize,
    depth: usize,
    leaf_max: usize,
    bounds: Bounds3,
    centroid_bounds: Bounds3,
    par_depth: u32,
) -> Vec<BvhNode> {
    let count = prims.len();
    if par_depth == 0
        || count < PARALLEL_BUILD_THRESHOLD
        || count <= leaf_max
        || depth >= MAX_TREE_DEPTH
    {
        let mut nodes = Vec::with_capacity(count.saturating_mul(2).min(1 << 24));
        build_node_64_serial(
            prims,
            global_start,
            depth,
            leaf_max,
            bounds,
            centroid_bounds,
            &mut nodes,
        );
        return nodes;
    }

    let c_size = centroid_bounds.size();
    let max_extent = c_size.x.max(c_size.y).max(c_size.z);
    if !max_extent.is_finite() || max_extent <= 1e-12 {
        return vec![BvhNode {
            bounds,
            second_or_first: global_start as u32,
            count: count as u32,
        }];
    }

    let (axis, split_pos) = choose_sah_split_64(prims, bounds, centroid_bounds);
    let (mid, mut lb, mut lcb, mut rb, mut rcb) = partition_with_bounds_64(prims, axis, split_pos);
    let split_rel = if mid == 0 || mid >= count {
        let half = count / 2;
        if let Some(left_slice) = prims.get(..half) {
            let (b, cb) = compute_prim_bounds(left_slice);
            lb = b;
            lcb = cb;
        }
        if let Some(right_slice) = prims.get(half..) {
            let (b, cb) = compute_prim_bounds(right_slice);
            rb = b;
            rcb = cb;
        }
        half
    } else {
        mid
    };
    if split_rel == 0 || split_rel >= count {
        return vec![BvhNode {
            bounds,
            second_or_first: global_start as u32,
            count: count as u32,
        }];
    }

    let (left_prims, right_prims) = prims.split_at_mut(split_rel);
    let right_job = Mutex::new(Some(right_prims));
    let right_out: Mutex<Option<Vec<BvhNode>>> = Mutex::new(None);
    let mut left_nodes = Vec::new();
    let right_start = global_start + split_rel;

    std::thread::scope(|scope| {
        let spawned = std::thread::Builder::new().spawn_scoped(scope, || {
            let taken = right_job.lock().ok().and_then(|mut g| g.take());
            if let Some(rp) = taken {
                let built = build_node_64_parallel(
                    rp,
                    right_start,
                    depth + 1,
                    leaf_max,
                    rb,
                    rcb,
                    par_depth - 1,
                );
                if let Ok(mut out) = right_out.lock() {
                    *out = Some(built);
                }
            }
        });
        left_nodes = build_node_64_parallel(
            left_prims,
            global_start,
            depth + 1,
            leaf_max,
            lb,
            lcb,
            par_depth - 1,
        );
        if spawned.is_err() {
            let taken = right_job.lock().ok().and_then(|mut g| g.take());
            if let Some(rp) = taken {
                let built =
                    build_node_64_parallel(rp, right_start, depth + 1, leaf_max, rb, rcb, 0);
                if let Ok(mut out) = right_out.lock() {
                    *out = Some(built);
                }
            }
        }
    });

    let mut right_nodes = right_out.into_inner().ok().flatten().unwrap_or_default();

    // Merge into exact preorder layout: [root, left_nodes (+1), right_nodes (+right_offset)].
    let left_offset = 1u32;
    for node in &mut left_nodes {
        if !node.is_leaf() {
            node.second_or_first = node.second_or_first.saturating_add(left_offset);
        }
    }
    let right_offset = left_offset.saturating_add(left_nodes.len() as u32);
    for node in &mut right_nodes {
        if !node.is_leaf() {
            node.second_or_first = node.second_or_first.saturating_add(right_offset);
        }
    }
    let mut merged = Vec::with_capacity(1 + left_nodes.len() + right_nodes.len());
    merged.push(BvhNode {
        bounds,
        second_or_first: right_offset,
        count: 0,
    });
    merged.extend(left_nodes);
    merged.extend(right_nodes);
    merged
}

/// Builds a flat preorder `f64` SAH BVH over `prims`, reordering `prims` in-place so each leaf
/// stores a contiguous slice. Returns `(nodes, ordered_indices)`.
fn build_flat_bvh_64(mut prims: Vec<BuildPrim>, leaf_max: usize) -> (Vec<BvhNode>, Vec<u32>) {
    if prims.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let (bounds, cbounds) = compute_prim_bounds(&prims);
    let nodes = {
        #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
        {
            if prims.len() >= PARALLEL_BUILD_THRESHOLD {
                let threads =
                    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
                let par_depth = (usize::BITS - threads.leading_zeros()).min(4);
                build_node_64_parallel(&mut prims, 0, 0, leaf_max, bounds, cbounds, par_depth)
            } else {
                let mut nodes = Vec::with_capacity(prims.len().saturating_mul(2).min(1 << 24));
                build_node_64_serial(&mut prims, 0, 0, leaf_max, bounds, cbounds, &mut nodes);
                nodes
            }
        }
        #[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
        {
            let mut nodes = Vec::with_capacity(prims.len().saturating_mul(2).min(1 << 24));
            build_node_64_serial(&mut prims, 0, 0, leaf_max, bounds, cbounds, &mut nodes);
            nodes
        }
    };
    let ordered = prims.into_iter().map(|p| p.index).collect();
    (nodes, ordered)
}

// Compact f32-space SAH builder for 32-byte BLAS nodes (28-byte BuildPrim32 -> ~3x denser cache).
#[inline]
fn min_f32(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline]
fn max_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[derive(Clone, Copy)]
struct Bounds32 {
    min: [f32; 3],
    max: [f32; 3],
}

impl Bounds32 {
    const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    #[inline]
    fn is_empty(&self) -> bool {
        self.min[0] > self.max[0]
    }

    #[inline]
    fn include_point(&mut self, p: [f32; 3]) {
        self.min[0] = min_f32(self.min[0], p[0]);
        self.min[1] = min_f32(self.min[1], p[1]);
        self.min[2] = min_f32(self.min[2], p[2]);
        self.max[0] = max_f32(self.max[0], p[0]);
        self.max[1] = max_f32(self.max[1], p[1]);
        self.max[2] = max_f32(self.max[2], p[2]);
    }

    #[inline]
    fn include_bounds(&mut self, other: Self) {
        self.min[0] = min_f32(self.min[0], other.min[0]);
        self.min[1] = min_f32(self.min[1], other.min[1]);
        self.min[2] = min_f32(self.min[2], other.min[2]);
        self.max[0] = max_f32(self.max[0], other.max[0]);
        self.max[1] = max_f32(self.max[1], other.max[1]);
        self.max[2] = max_f32(self.max[2], other.max[2]);
    }

    #[inline]
    fn surface_area(&self) -> f32 {
        let dx = max_f32(self.max[0] - self.min[0], 0.0);
        let dy = max_f32(self.max[1] - self.min[1], 0.0);
        let dz = max_f32(self.max[2] - self.min[2], 0.0);
        2.0 * (dx * dy + dy * dz + dz * dx)
    }

    #[inline]
    fn size(&self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    #[inline]
    fn to_bounds3(self) -> Bounds3 {
        if self.is_empty() {
            Bounds3::EMPTY
        } else {
            Bounds3 {
                min: Vec3::new(
                    f64::from(self.min[0]),
                    f64::from(self.min[1]),
                    f64::from(self.min[2]),
                ),
                max: Vec3::new(
                    f64::from(self.max[0]),
                    f64::from(self.max[1]),
                    f64::from(self.max[2]),
                ),
            }
        }
    }
}

#[derive(Clone, Copy)]
struct BuildPrim32 {
    bounds: Bounds32,
    centroid: [f32; 3],
    index: u32,
}

#[derive(Clone, Copy)]
struct SahBin32 {
    bounds: Bounds32,
    count: u32,
}

impl SahBin32 {
    const EMPTY: Self = Self {
        bounds: Bounds32::EMPTY,
        count: 0,
    };
}

#[inline]
fn axis_coord32(v: [f32; 3], axis: usize) -> f32 {
    match axis {
        0 => v[0],
        1 => v[1],
        _ => v[2],
    }
}

fn compute_prim_bounds_32(prims: &[BuildPrim32]) -> (Bounds32, Bounds32) {
    let mut bounds = Bounds32::EMPTY;
    let mut cbounds = Bounds32::EMPTY;
    for p in prims {
        bounds.include_bounds(p.bounds);
        cbounds.include_point(p.centroid);
    }
    (bounds, cbounds)
}

#[inline]
fn bin_prims_32_slice(
    prims: &[BuildPrim32],
    valid: [bool; 3],
    min_c: [f32; 3],
    scale: [f32; 3],
) -> [[SahBin32; SAH_BINS]; 3] {
    let mut bins = [[SahBin32::EMPTY; SAH_BINS]; 3];
    let [vx, vy, vz] = valid;
    let [mx, my, mz] = min_c;
    let [sx, sy, sz] = scale;
    for p in prims {
        if vx {
            let b = (max_f32((p.centroid[0] - mx) * sx, 0.0) as usize).min(SAH_BINS - 1);
            if let Some(bin) = bins[0].get_mut(b) {
                bin.count += 1;
                bin.bounds.include_bounds(p.bounds);
            }
        }
        if vy {
            let b = (max_f32((p.centroid[1] - my) * sy, 0.0) as usize).min(SAH_BINS - 1);
            if let Some(bin) = bins[1].get_mut(b) {
                bin.count += 1;
                bin.bounds.include_bounds(p.bounds);
            }
        }
        if vz {
            let b = (max_f32((p.centroid[2] - mz) * sz, 0.0) as usize).min(SAH_BINS - 1);
            if let Some(bin) = bins[2].get_mut(b) {
                bin.count += 1;
                bin.bounds.include_bounds(p.bounds);
            }
        }
    }
    bins
}

fn evaluate_sah_bins_32(
    bins: &[[SahBin32; SAH_BINS]; 3],
    valid: [bool; 3],
    centroid_bounds: Bounds32,
    c_size: [f32; 3],
) -> (f32, usize, f32) {
    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0_f32;
    let [vx, vy, vz] = valid;
    let [min_x, min_y, min_z] = centroid_bounds.min;
    let [ext_x, ext_y, ext_z] = c_size;
    let [bins_x, bins_y, bins_z] = bins;
    let axis_sets = [
        (0usize, vx, min_x, ext_x, bins_x),
        (1usize, vy, min_y, ext_y, bins_y),
        (2usize, vz, min_z, ext_z, bins_z),
    ];
    for (axis, is_valid, min_c, extent, axis_bins) in axis_sets {
        if !is_valid {
            continue;
        }
        let mut left_area = [0.0_f32; SAH_BINS - 1];
        let mut left_count = [0u32; SAH_BINS - 1];
        let mut acc_bounds = Bounds32::EMPTY;
        let mut acc_count = 0u32;
        for i in 0..(SAH_BINS - 1) {
            if let Some(bin) = axis_bins.get(i) {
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
        let mut right_bounds = Bounds32::EMPTY;
        let mut right_count = 0u32;
        for i in (0..(SAH_BINS - 1)).rev() {
            if let Some(bin) = axis_bins.get(i + 1) {
                right_count += bin.count;
                right_bounds.include_bounds(bin.bounds);
            }
            let lc = left_count.get(i).copied().unwrap_or(0);
            if lc == 0 || right_count == 0 {
                continue;
            }
            let la = left_area.get(i).copied().unwrap_or(0.0);
            let ra = right_bounds.surface_area();
            let cost = (lc as f32) * la + (right_count as f32) * ra;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split_pos = min_c + ((i + 1) as f32) * (extent / (SAH_BINS as f32));
            }
        }
    }
    (best_cost, best_axis, best_split_pos)
}

fn choose_sah_split_32(
    prims: &[BuildPrim32],
    bounds: Bounds32,
    centroid_bounds: Bounds32,
    allow_parallel: bool,
) -> (usize, f32) {
    let c_size = centroid_bounds.size();
    let parent_area = bounds.surface_area();
    let longest_axis = if c_size[0] >= c_size[1] && c_size[0] >= c_size[2] {
        0
    } else if c_size[1] >= c_size[2] {
        1
    } else {
        2
    };

    if parent_area > 1e-18 {
        let valid = [c_size[0] > 1e-12, c_size[1] > 1e-12, c_size[2] > 1e-12];
        let scale = [
            if valid[0] {
                (SAH_BINS as f32) / c_size[0]
            } else {
                0.0
            },
            if valid[1] {
                (SAH_BINS as f32) / c_size[1]
            } else {
                0.0
            },
            if valid[2] {
                (SAH_BINS as f32) / c_size[2]
            } else {
                0.0
            },
        ];
        #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
        let bins = if allow_parallel && prims.len() >= 131_072 {
            let workers = std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .min(8);
            if workers > 1 {
                let chunk_len = prims.len().div_ceil(workers);
                let partials: Vec<Mutex<[[SahBin32; SAH_BINS]; 3]>> = (0..workers)
                    .map(|_| Mutex::new([[SahBin32::EMPTY; SAH_BINS]; 3]))
                    .collect();
                std::thread::scope(|scope| {
                    for (slot, chunk) in partials.iter().zip(prims.chunks(chunk_len)) {
                        let _ = std::thread::Builder::new().spawn_scoped(scope, move || {
                            let local =
                                bin_prims_32_slice(chunk, valid, centroid_bounds.min, scale);
                            if let Ok(mut g) = slot.lock() {
                                *g = local;
                            }
                        });
                    }
                });
                let mut merged = [[SahBin32::EMPTY; SAH_BINS]; 3];
                for slot in partials {
                    if let Ok(local) = slot.into_inner() {
                        for (dst_axis, src_axis) in merged.iter_mut().zip(local.iter()) {
                            for (dst, src) in dst_axis.iter_mut().zip(src_axis.iter()) {
                                dst.count += src.count;
                                dst.bounds.include_bounds(src.bounds);
                            }
                        }
                    }
                }
                merged
            } else {
                bin_prims_32_slice(prims, valid, centroid_bounds.min, scale)
            }
        } else {
            bin_prims_32_slice(prims, valid, centroid_bounds.min, scale)
        };
        #[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
        let bins = {
            let _ = allow_parallel;
            bin_prims_32_slice(prims, valid, centroid_bounds.min, scale)
        };
        let (best_cost, best_axis, best_split_pos) =
            evaluate_sah_bins_32(&bins, valid, centroid_bounds, c_size);
        if best_cost.is_finite() {
            return (best_axis, best_split_pos);
        }
    }

    let split =
        axis_coord32(centroid_bounds.min, longest_axis) + axis_coord32(c_size, longest_axis) * 0.5;
    (longest_axis, split)
}

fn partition_with_bounds_32(
    prims: &mut [BuildPrim32],
    axis: usize,
    split_pos: f32,
) -> (usize, Bounds32, Bounds32, Bounds32, Bounds32) {
    let mut left_b = Bounds32::EMPTY;
    let mut left_cb = Bounds32::EMPTY;
    let mut right_b = Bounds32::EMPTY;
    let mut right_cb = Bounds32::EMPTY;
    let mut i = 0usize;
    let mut j = prims.len();
    // Hoare two-pointer partition halves element swaps compared to single-sided end swapping.
    while i < j {
        while i < j {
            let Some(&p) = prims.get(i) else {
                break;
            };
            if axis_coord32(p.centroid, axis) < split_pos {
                left_b.include_bounds(p.bounds);
                left_cb.include_point(p.centroid);
                i += 1;
            } else {
                break;
            }
        }
        while i < j {
            let Some(&p) = prims.get(j - 1) else {
                break;
            };
            if axis_coord32(p.centroid, axis) >= split_pos {
                right_b.include_bounds(p.bounds);
                right_cb.include_point(p.centroid);
                j -= 1;
            } else {
                break;
            }
        }
        if i < j {
            j -= 1;
            if let (Some(&pi), Some(&pj)) = (prims.get(i), prims.get(j)) {
                left_b.include_bounds(pj.bounds);
                left_cb.include_point(pj.centroid);
                right_b.include_bounds(pi.bounds);
                right_cb.include_point(pi.centroid);
            }
            prims.swap(i, j);
            i += 1;
        }
    }
    (i, left_b, left_cb, right_b, right_cb)
}

#[allow(clippy::too_many_arguments)]
fn build_node_32_serial(
    prims: &mut [BuildPrim32],
    global_start: usize,
    depth: usize,
    leaf_max: usize,
    bounds: Bounds32,
    centroid_bounds: Bounds32,
    nodes: &mut Vec<BvhNode32>,
) -> u32 {
    let node_idx = nodes.len() as u32;
    let count = prims.len();
    nodes.push(BvhNode32 {
        min: bounds.min,
        second_or_first: global_start as u32,
        max: bounds.max,
        count: count as u32,
    });

    if count <= leaf_max || depth >= MAX_TREE_DEPTH {
        return node_idx;
    }

    let c_size = centroid_bounds.size();
    let max_extent = c_size[0].max(c_size[1]).max(c_size[2]);
    if !max_extent.is_finite() || max_extent <= 1e-12 {
        return node_idx;
    }

    let (axis, split_pos) = choose_sah_split_32(prims, bounds, centroid_bounds, false);
    let (mid, mut lb, mut lcb, mut rb, mut rcb) = partition_with_bounds_32(prims, axis, split_pos);
    let split_rel = if mid == 0 || mid >= count {
        let half = count / 2;
        if let Some(left_slice) = prims.get(..half) {
            let (b, cb) = compute_prim_bounds_32(left_slice);
            lb = b;
            lcb = cb;
        }
        if let Some(right_slice) = prims.get(half..) {
            let (b, cb) = compute_prim_bounds_32(right_slice);
            rb = b;
            rcb = cb;
        }
        half
    } else {
        mid
    };
    if split_rel == 0 || split_rel >= count {
        return node_idx;
    }

    let (left_prims, right_prims) = prims.split_at_mut(split_rel);
    let _left = build_node_32_serial(
        left_prims,
        global_start,
        depth + 1,
        leaf_max,
        lb,
        lcb,
        nodes,
    );
    let right = build_node_32_serial(
        right_prims,
        global_start + split_rel,
        depth + 1,
        leaf_max,
        rb,
        rcb,
        nodes,
    );
    if let Some(node) = nodes.get_mut(node_idx as usize) {
        node.second_or_first = right;
        node.count = 0;
    }
    node_idx
}

#[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
fn build_node_32_parallel(
    prims: &mut [BuildPrim32],
    global_start: usize,
    depth: usize,
    leaf_max: usize,
    bounds: Bounds32,
    centroid_bounds: Bounds32,
    par_depth: u32,
) -> Vec<BvhNode32> {
    let count = prims.len();
    if par_depth == 0
        || count < PARALLEL_BUILD_THRESHOLD
        || count <= leaf_max
        || depth >= MAX_TREE_DEPTH
    {
        let mut nodes = Vec::with_capacity(count.saturating_mul(2) / leaf_max.max(1) + 4);
        build_node_32_serial(
            prims,
            global_start,
            depth,
            leaf_max,
            bounds,
            centroid_bounds,
            &mut nodes,
        );
        return nodes;
    }

    let c_size = centroid_bounds.size();
    let max_extent = c_size[0].max(c_size[1]).max(c_size[2]);
    if !max_extent.is_finite() || max_extent <= 1e-12 {
        return vec![BvhNode32 {
            min: bounds.min,
            second_or_first: global_start as u32,
            max: bounds.max,
            count: count as u32,
        }];
    }

    let (axis, split_pos) = choose_sah_split_32(prims, bounds, centroid_bounds, par_depth > 0);
    let (mid, mut lb, mut lcb, mut rb, mut rcb) = partition_with_bounds_32(prims, axis, split_pos);
    let split_rel = if mid == 0 || mid >= count {
        let half = count / 2;
        if let Some(left_slice) = prims.get(..half) {
            let (b, cb) = compute_prim_bounds_32(left_slice);
            lb = b;
            lcb = cb;
        }
        if let Some(right_slice) = prims.get(half..) {
            let (b, cb) = compute_prim_bounds_32(right_slice);
            rb = b;
            rcb = cb;
        }
        half
    } else {
        mid
    };
    if split_rel == 0 || split_rel >= count {
        return vec![BvhNode32 {
            min: bounds.min,
            second_or_first: global_start as u32,
            max: bounds.max,
            count: count as u32,
        }];
    }

    let (left_prims, right_prims) = prims.split_at_mut(split_rel);
    let right_job = Mutex::new(Some(right_prims));
    let right_out: Mutex<Option<Vec<BvhNode32>>> = Mutex::new(None);
    let mut left_nodes = Vec::new();
    let right_start = global_start + split_rel;

    std::thread::scope(|scope| {
        let spawned = std::thread::Builder::new().spawn_scoped(scope, || {
            let taken = right_job.lock().ok().and_then(|mut g| g.take());
            if let Some(rp) = taken {
                let built = build_node_32_parallel(
                    rp,
                    right_start,
                    depth + 1,
                    leaf_max,
                    rb,
                    rcb,
                    par_depth - 1,
                );
                if let Ok(mut out) = right_out.lock() {
                    *out = Some(built);
                }
            }
        });
        left_nodes = build_node_32_parallel(
            left_prims,
            global_start,
            depth + 1,
            leaf_max,
            lb,
            lcb,
            par_depth - 1,
        );
        if spawned.is_err() {
            let taken = right_job.lock().ok().and_then(|mut g| g.take());
            if let Some(rp) = taken {
                let built =
                    build_node_32_parallel(rp, right_start, depth + 1, leaf_max, rb, rcb, 0);
                if let Ok(mut out) = right_out.lock() {
                    *out = Some(built);
                }
            }
        }
    });

    let mut right_nodes = right_out.into_inner().ok().flatten().unwrap_or_default();
    let left_offset = 1u32;
    for node in &mut left_nodes {
        if !node.is_leaf() {
            node.second_or_first = node.second_or_first.saturating_add(left_offset);
        }
    }
    let right_offset = left_offset.saturating_add(left_nodes.len() as u32);
    for node in &mut right_nodes {
        if !node.is_leaf() {
            node.second_or_first = node.second_or_first.saturating_add(right_offset);
        }
    }
    let mut merged = Vec::with_capacity(1 + left_nodes.len() + right_nodes.len());
    merged.push(BvhNode32 {
        min: bounds.min,
        second_or_first: right_offset,
        max: bounds.max,
        count: 0,
    });
    merged.extend(left_nodes);
    merged.extend(right_nodes);
    merged
}

#[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
thread_local! {
    static IN_PARALLEL_BLAS_BUILD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn build_flat_bvh_32(mut prims: Vec<BuildPrim32>, leaf_max: usize) -> (Vec<BvhNode32>, Vec<u32>) {
    if prims.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let (bounds, cbounds) = compute_prim_bounds_32(&prims);
    let nodes = {
        #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
        {
            let nested = IN_PARALLEL_BLAS_BUILD.with(std::cell::Cell::get);
            if !nested && prims.len() >= PARALLEL_BUILD_THRESHOLD {
                let threads =
                    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
                let par_depth = (usize::BITS - threads.leading_zeros()).min(4);
                build_node_32_parallel(&mut prims, 0, 0, leaf_max, bounds, cbounds, par_depth)
            } else {
                let cap = prims.len().saturating_mul(2) / leaf_max.max(1) + 4;
                let mut nodes = Vec::with_capacity(cap.min(1 << 24));
                build_node_32_serial(&mut prims, 0, 0, leaf_max, bounds, cbounds, &mut nodes);
                nodes
            }
        }
        #[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
        {
            let cap = prims.len().saturating_mul(2) / leaf_max.max(1) + 4;
            let mut nodes = Vec::with_capacity(cap.min(1 << 24));
            build_node_32_serial(&mut prims, 0, 0, leaf_max, bounds, cbounds, &mut nodes);
            nodes
        }
    };
    let ordered = prims.into_iter().map(|p| p.index).collect();
    (nodes, ordered)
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
    const EDGE_EPS: f64 = 1e-12;
    if !u.is_finite() || u < -EDGE_EPS || u > 1.0 + EDGE_EPS {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = ray.direction.dot(qvec) * inv_det;
    if !v.is_finite() || v < -EDGE_EPS || (u + v) > 1.0 + EDGE_EPS {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if !t.is_finite() || t < 0.0 || t > t_max {
        return None;
    }
    Some((t, u.clamp(0.0, 1.0), v.clamp(0.0, 1.0), det > 0.0))
}

#[inline]
fn point_passes_clip_planes(p: Vec3, clip_planes: &[Plane]) -> bool {
    for plane in clip_planes {
        if plane.signed_distance(p) < -CLIP_EPS {
            return false;
        }
    }
    true
}

// ============================================================================
// Compact indexed storage for TriangleBvh
// ============================================================================

#[derive(Debug, Clone)]
enum BvhPositions {
    F32(Box<[[f32; 3]]>),
    F64(Box<[[f64; 3]]>),
}

impl Default for BvhPositions {
    fn default() -> Self {
        Self::F32(Box::default())
    }
}

impl BvhPositions {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        match self {
            Self::F32(v) => v.len().saturating_mul(std::mem::size_of::<[f32; 3]>()),
            Self::F64(v) => v.len().saturating_mul(std::mem::size_of::<[f64; 3]>()),
        }
    }

    #[inline]
    fn get_vec3(&self, idx: u32) -> Option<Vec3> {
        match self {
            Self::F32(v) => v
                .get(idx as usize)
                .map(|&[x, y, z]| Vec3::new(f64::from(x), f64::from(y), f64::from(z))),
            Self::F64(v) => v.get(idx as usize).map(|&[x, y, z]| Vec3::new(x, y, z)),
        }
    }
}

#[derive(Debug, Clone)]
enum BvhTriIndices {
    U16(Box<[[u16; 3]]>),
    U32(Box<[[u32; 3]]>),
}

impl Default for BvhTriIndices {
    fn default() -> Self {
        Self::U16(Box::default())
    }
}

impl BvhTriIndices {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        match self {
            Self::U16(v) => v.len().saturating_mul(std::mem::size_of::<[u16; 3]>()),
            Self::U32(v) => v.len().saturating_mul(std::mem::size_of::<[u32; 3]>()),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn get(&self, idx: usize) -> Option<[u32; 3]> {
        match self {
            Self::U16(v) => v
                .get(idx)
                .map(|&[a, b, c]| [u32::from(a), u32::from(b), u32::from(c)]),
            Self::U32(v) => v.get(idx).copied(),
        }
    }
}

#[derive(Debug, Clone, Default)]
enum BvhOrigIndices {
    #[default]
    Implicit,
    U16(Box<[u16]>),
    U32(Box<[u32]>),
}

impl BvhOrigIndices {
    #[inline]
    fn memory_bytes(&self) -> usize {
        match self {
            Self::Implicit => 0,
            Self::U16(v) => v.len().saturating_mul(std::mem::size_of::<u16>()),
            Self::U32(v) => v.len().saturating_mul(std::mem::size_of::<u32>()),
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> u32 {
        match self {
            Self::Implicit => idx as u32,
            Self::U16(v) => v.get(idx).copied().map_or(0, u32::from),
            Self::U32(v) => v.get(idx).copied().unwrap_or(0),
        }
    }
}

#[derive(Debug, Clone)]
enum BvhPickIds {
    Uniform(PickId),
    PerPrim(Box<[PickId]>),
}

impl Default for BvhPickIds {
    fn default() -> Self {
        Self::Uniform(PickId::NONE)
    }
}

impl BvhPickIds {
    #[inline]
    fn memory_bytes(&self) -> usize {
        match self {
            Self::Uniform(_) => 0,
            Self::PerPrim(v) => v.len().saturating_mul(std::mem::size_of::<PickId>()),
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> PickId {
        match self {
            Self::Uniform(pid) => *pid,
            Self::PerPrim(v) => v.get(idx).copied().unwrap_or(PickId::NONE),
        }
    }
}

#[derive(Debug, Clone)]
enum BvhEdgeIndices {
    U16(Box<[[u16; 2]]>),
    U32(Box<[[u32; 2]]>),
}

impl Default for BvhEdgeIndices {
    fn default() -> Self {
        Self::U16(Box::default())
    }
}

impl BvhEdgeIndices {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        match self {
            Self::U16(v) => v.len().saturating_mul(std::mem::size_of::<[u16; 2]>()),
            Self::U32(v) => v.len().saturating_mul(std::mem::size_of::<[u32; 2]>()),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn get(&self, idx: usize) -> Option<[u32; 2]> {
        match self {
            Self::U16(v) => v.get(idx).map(|&[a, b]| [u32::from(a), u32::from(b)]),
            Self::U32(v) => v.get(idx).copied(),
        }
    }
}

/// Bottom-level SAH BVH over compact chunk-local triangles and optional CAD wireframe edges.
///
/// Stores deduplicated chunk-local positions (`[f32; 3]` for `Mesh3D` and `f32`-exact inputs, or
/// `[f64; 3]` for full-precision `f64` inputs) together with compact `u16`/`u32` triangle and edge
/// indices and 32-byte cache-aligned nodes. Every intersection test promotes coordinates to `f64`.
#[derive(Debug, Clone, Default)]
pub struct TriangleBvh {
    positions: BvhPositions,
    nodes: BvhNodes,
    tri_indices: BvhTriIndices,
    tri_orig: BvhOrigIndices,
    tri_picks: BvhPickIds,
    edge_nodes: BvhNodes,
    edge_indices: BvhEdgeIndices,
    edge_orig: BvhOrigIndices,
    edge_picks: BvhPickIds,
    bounds: Bounds3,
    single_pick_id: Option<PickId>,
    single_pick_centroid: OnceLock<Option<Vec3>>,
}

impl TriangleBvh {
    /// Builds a [`TriangleBvh`] directly from deduplicated chunk-local `f32` `positions`, indexed
    /// triangles (`tri_indices`), and optional indexed CAD edges (`edge_indices`).
    ///
    /// Invalid or out-of-bounds indices and non-finite positions are safely skipped. When
    /// `tri_picks` is `None`, every triangle inherits `uniform_tri_pick` with zero per-triangle
    /// pick-ID memory overhead.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn build_indexed_f32(
        positions: Vec<[f32; 3]>,
        tri_indices: Vec<[u32; 3]>,
        tri_picks: Option<Vec<PickId>>,
        uniform_tri_pick: PickId,
        edge_indices: Vec<[u32; 2]>,
        edge_picks: Option<Vec<PickId>>,
        uniform_edge_pick: PickId,
    ) -> Self {
        let pos_len = positions.len();
        let mut tri_prims = Vec::with_capacity(tri_indices.len());
        let mut overall32 = Bounds32::EMPTY;

        let mut uniform_pick: Option<PickId> = None;
        let mut single_pick = true;
        let tri_picks_slice = tri_picks.as_deref();

        for (i, &[ia, ib, ic]) in tri_indices.iter().enumerate() {
            let (Some(&pa), Some(&pb), Some(&pc)) = (
                positions.get(ia as usize),
                positions.get(ib as usize),
                positions.get(ic as usize),
            ) else {
                continue;
            };
            if !(pa[0].is_finite()
                && pa[1].is_finite()
                && pa[2].is_finite()
                && pb[0].is_finite()
                && pb[1].is_finite()
                && pb[2].is_finite()
                && pc[0].is_finite()
                && pc[1].is_finite()
                && pc[2].is_finite())
            {
                continue;
            }
            let b32 = Bounds32 {
                min: [
                    min_f32(min_f32(pa[0], pb[0]), pc[0]),
                    min_f32(min_f32(pa[1], pb[1]), pc[1]),
                    min_f32(min_f32(pa[2], pb[2]), pc[2]),
                ],
                max: [
                    max_f32(max_f32(pa[0], pb[0]), pc[0]),
                    max_f32(max_f32(pa[1], pb[1]), pc[1]),
                    max_f32(max_f32(pa[2], pb[2]), pc[2]),
                ],
            };
            overall32.include_bounds(b32);
            let pid = tri_picks_slice
                .and_then(|v| v.get(i).copied())
                .unwrap_or(uniform_tri_pick);
            if single_pick && !pid.is_none() {
                match uniform_pick {
                    None => uniform_pick = Some(pid),
                    Some(prev) if prev != pid => single_pick = false,
                    Some(_) => {}
                }
            } else if pid.is_none() && uniform_pick.is_some() {
                single_pick = false;
            }
            tri_prims.push(BuildPrim32 {
                bounds: b32,
                centroid: [
                    (pa[0] + pb[0] + pc[0]) * (1.0_f32 / 3.0),
                    (pa[1] + pb[1] + pc[1]) * (1.0_f32 / 3.0),
                    (pa[2] + pb[2] + pc[2]) * (1.0_f32 / 3.0),
                ],
                index: i as u32,
            });
        }
        let single_pick_id = if single_pick { uniform_pick } else { None };

        let (tri_nodes_32, tri_order) = build_flat_bvh_32(tri_prims, BLAS_LEAF_MAX_PRIMS);
        let use_u16_verts = pos_len <= usize::from(u16::MAX);
        let use_u16_tris = tri_indices.len() <= usize::from(u16::MAX);

        let ordered_tri_indices = if use_u16_verts {
            let mut out = Vec::with_capacity(tri_order.len());
            for &idx in &tri_order {
                if let Some(&[a, b, c]) = tri_indices.get(idx as usize) {
                    out.push([a as u16, b as u16, c as u16]);
                }
            }
            BvhTriIndices::U16(out.into_boxed_slice())
        } else {
            let mut out = Vec::with_capacity(tri_order.len());
            for &idx in &tri_order {
                if let Some(&tri) = tri_indices.get(idx as usize) {
                    out.push(tri);
                }
            }
            BvhTriIndices::U32(out.into_boxed_slice())
        };

        let ordered_tri_picks = match (&tri_picks, single_pick) {
            (_, true) => BvhPickIds::Uniform(uniform_pick.unwrap_or(uniform_tri_pick)),
            (None, false) => BvhPickIds::Uniform(uniform_tri_pick),
            (Some(v), false) => BvhPickIds::PerPrim(
                tri_order
                    .iter()
                    .map(|&idx| v.get(idx as usize).copied().unwrap_or(uniform_tri_pick))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
        };

        let ordered_tri_orig = if use_u16_tris {
            BvhOrigIndices::U16(
                tri_order
                    .iter()
                    .map(|&idx| idx as u16)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        } else {
            BvhOrigIndices::U32(tri_order.into_boxed_slice())
        };

        // Build compact indexed edge BVH sharing `positions`.
        let mut edge_prims = Vec::with_capacity(edge_indices.len());
        let mut edge_uniform_pick: Option<PickId> = None;
        let mut edge_single_pick = true;
        for (i, &[ia, ib]) in edge_indices.iter().enumerate() {
            let (Some(&pa), Some(&pb)) = (positions.get(ia as usize), positions.get(ib as usize))
            else {
                continue;
            };
            if !(pa[0].is_finite()
                && pa[1].is_finite()
                && pa[2].is_finite()
                && pb[0].is_finite()
                && pb[1].is_finite()
                && pb[2].is_finite())
            {
                continue;
            }
            let dx = f64::from(pb[0]) - f64::from(pa[0]);
            let dy = f64::from(pb[1]) - f64::from(pa[1]);
            let dz = f64::from(pb[2]) - f64::from(pa[2]);
            if dx * dx + dy * dy + dz * dz <= 1e-24 {
                continue;
            }
            let b32 = Bounds32 {
                min: [
                    min_f32(pa[0], pb[0]),
                    min_f32(pa[1], pb[1]),
                    min_f32(pa[2], pb[2]),
                ],
                max: [
                    max_f32(pa[0], pb[0]),
                    max_f32(pa[1], pb[1]),
                    max_f32(pa[2], pb[2]),
                ],
            };
            overall32.include_bounds(b32);
            let pid = edge_picks
                .as_ref()
                .and_then(|v| v.get(i).copied())
                .unwrap_or(uniform_edge_pick);
            if edge_single_pick {
                match edge_uniform_pick {
                    None => edge_uniform_pick = Some(pid),
                    Some(prev) if prev != pid => edge_single_pick = false,
                    Some(_) => {}
                }
            }
            edge_prims.push(BuildPrim32 {
                bounds: b32,
                centroid: [
                    (pa[0] + pb[0]) * 0.5,
                    (pa[1] + pb[1]) * 0.5,
                    (pa[2] + pb[2]) * 0.5,
                ],
                index: i as u32,
            });
        }
        let overall = overall32.to_bounds3();
        let (edge_nodes_32, edge_order) = build_flat_bvh_32(edge_prims, BLAS_EDGE_LEAF_MAX_PRIMS);
        let use_u16_edges = edge_indices.len() <= usize::from(u16::MAX);

        let ordered_edge_indices = if use_u16_verts {
            let mut out = Vec::with_capacity(edge_order.len());
            for &idx in &edge_order {
                if let Some(&[a, b]) = edge_indices.get(idx as usize) {
                    out.push([a as u16, b as u16]);
                }
            }
            BvhEdgeIndices::U16(out.into_boxed_slice())
        } else {
            let mut out = Vec::with_capacity(edge_order.len());
            for &idx in &edge_order {
                if let Some(&edge) = edge_indices.get(idx as usize) {
                    out.push(edge);
                }
            }
            BvhEdgeIndices::U32(out.into_boxed_slice())
        };

        let ordered_edge_picks = match (&edge_picks, edge_single_pick) {
            (_, true) => BvhPickIds::Uniform(edge_uniform_pick.unwrap_or(uniform_edge_pick)),
            (None, false) => BvhPickIds::Uniform(uniform_edge_pick),
            (Some(v), false) => BvhPickIds::PerPrim(
                edge_order
                    .iter()
                    .map(|&idx| v.get(idx as usize).copied().unwrap_or(uniform_edge_pick))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
        };

        let ordered_edge_orig = if edge_order
            .iter()
            .enumerate()
            .all(|(i, &idx)| idx == i as u32)
        {
            BvhOrigIndices::Implicit
        } else if use_u16_edges {
            BvhOrigIndices::U16(
                edge_order
                    .iter()
                    .map(|&idx| idx as u16)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        } else {
            BvhOrigIndices::U32(edge_order.into_boxed_slice())
        };

        Self {
            positions: BvhPositions::F32(positions.into_boxed_slice()),
            nodes: BvhNodes::F32(tri_nodes_32.into_boxed_slice()),
            tri_indices: ordered_tri_indices,
            tri_orig: ordered_tri_orig,
            tri_picks: ordered_tri_picks,
            edge_nodes: BvhNodes::F32(edge_nodes_32.into_boxed_slice()),
            edge_indices: ordered_edge_indices,
            edge_orig: ordered_edge_orig,
            edge_picks: ordered_edge_picks,
            bounds: overall,
            single_pick_id,
            single_pick_centroid: OnceLock::new(),
        }
    }

    /// Builds a [`TriangleBvh`] from `f64` [`BvhTriangle`]s and optional CAD [`BvhEdge`]s.
    ///
    /// Automatically compacts coordinates into deduplicated `[f32; 3]` storage when every vertex
    /// round-trips bit-exactly through `f32`, and preserves full `[f64; 3]` storage otherwise so
    /// analytical `f64` inputs remain bit-exact. Invalid/non-finite primitives are safely skipped.
    #[must_use]
    pub fn build(triangles: Vec<BvhTriangle>, edges: Vec<BvhEdge>) -> Self {
        let all_f32_exact = triangles
            .iter()
            .all(|t| is_exact_f32_vec3(t.a) && is_exact_f32_vec3(t.b) && is_exact_f32_vec3(t.c))
            && edges
                .iter()
                .all(|e| is_exact_f32_vec3(e.a) && is_exact_f32_vec3(e.b));

        if all_f32_exact {
            let mut pos_map: HashMap<[u32; 3], u32, FastBuildHasher> =
                HashMap::with_capacity_and_hasher(
                    triangles.len().saturating_add(edges.len()),
                    FastBuildHasher,
                );
            let mut positions: Vec<[f32; 3]> = Vec::new();
            let mut intern = |v: Vec3| -> u32 {
                let p = [v.x as f32, v.y as f32, v.z as f32];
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

            let mut tri_indices = Vec::with_capacity(triangles.len());
            let mut tri_orig_in = Vec::with_capacity(triangles.len());
            let mut tri_picks_in = Vec::with_capacity(triangles.len());
            let mut first_tri_pick: Option<PickId> = None;
            let mut uniform_tri = true;
            let mut seq_tri_idx = true;
            for (seq, t) in triangles.iter().enumerate() {
                if !t.a.is_finite() || !t.b.is_finite() || !t.c.is_finite() {
                    continue;
                }
                let ia = intern(t.a);
                let ib = intern(t.b);
                let ic = intern(t.c);
                if t.tri_index != seq as u32 {
                    seq_tri_idx = false;
                }
                match first_tri_pick {
                    None => first_tri_pick = Some(t.pick_id),
                    Some(prev) if prev != t.pick_id => uniform_tri = false,
                    Some(_) => {}
                }
                tri_indices.push([ia, ib, ic]);
                tri_orig_in.push(t.tri_index);
                tri_picks_in.push(t.pick_id);
            }

            let mut edge_indices = Vec::with_capacity(edges.len());
            let mut edge_orig_in = Vec::with_capacity(edges.len());
            let mut edge_picks_in = Vec::with_capacity(edges.len());
            let mut first_edge_pick: Option<PickId> = None;
            let mut uniform_edge = true;
            let mut seq_edge_idx = true;
            for (seq, e) in edges.iter().enumerate() {
                if !e.a.is_finite() || !e.b.is_finite() || (e.b - e.a).length_squared() <= 1e-24 {
                    continue;
                }
                let ia = intern(e.a);
                let ib = intern(e.b);
                if e.edge_index != seq as u32 {
                    seq_edge_idx = false;
                }
                match first_edge_pick {
                    None => first_edge_pick = Some(e.pick_id),
                    Some(prev) if prev != e.pick_id => uniform_edge = false,
                    Some(_) => {}
                }
                edge_indices.push([ia, ib]);
                edge_orig_in.push(e.edge_index);
                edge_picks_in.push(e.pick_id);
            }

            let mut bvh = Self::build_indexed_f32(
                positions,
                tri_indices,
                (!uniform_tri).then_some(tri_picks_in),
                first_tri_pick.unwrap_or(PickId::NONE),
                edge_indices,
                (!uniform_edge).then_some(edge_picks_in),
                first_edge_pick.unwrap_or(PickId::NONE),
            );
            // Remap original triangle/edge indices if the caller passed custom non-sequential IDs.
            if !seq_tri_idx {
                let remapped: Vec<u32> = (0..bvh.tri_indices.len())
                    .map(|i| {
                        let seq = bvh.tri_orig.get(i) as usize;
                        tri_orig_in.get(seq).copied().unwrap_or(seq as u32)
                    })
                    .collect();
                bvh.tri_orig = BvhOrigIndices::U32(remapped.into_boxed_slice());
            }
            if !seq_edge_idx {
                let remapped: Vec<u32> = (0..bvh.edge_indices.len())
                    .map(|i| {
                        let seq = bvh.edge_orig.get(i) as usize;
                        edge_orig_in.get(seq).copied().unwrap_or(seq as u32)
                    })
                    .collect();
                bvh.edge_orig = BvhOrigIndices::U32(remapped.into_boxed_slice());
            }
            return bvh;
        }

        // Full f64 precision path (deduplicated [f64; 3] positions + conservative BvhNode32/F64).
        let mut pos_map: HashMap<[u64; 3], u32, FastBuildHasher> =
            HashMap::with_capacity_and_hasher(
                triangles.len().saturating_add(edges.len()),
                FastBuildHasher,
            );
        let mut positions: Vec<[f64; 3]> = Vec::new();
        let mut intern = |v: Vec3| -> u32 {
            let key = [
                f64_canon_bits(v.x),
                f64_canon_bits(v.y),
                f64_canon_bits(v.z),
            ];
            if let Some(&idx) = pos_map.get(&key) {
                idx
            } else {
                let idx = positions.len() as u32;
                positions.push([v.x, v.y, v.z]);
                pos_map.insert(key, idx);
                idx
            }
        };

        let mut tri_prims = Vec::with_capacity(triangles.len());
        let mut tri_raw_idx = Vec::with_capacity(triangles.len());
        let mut overall = Bounds3::EMPTY;
        let mut uniform_pick: Option<PickId> = None;
        let mut single_pick = true;

        for tri in &triangles {
            let b = tri.bounds();
            if b.is_empty() {
                continue;
            }
            let ia = intern(tri.a);
            let ib = intern(tri.b);
            let ic = intern(tri.c);
            let raw_i = tri_raw_idx.len() as u32;
            tri_raw_idx.push(([ia, ib, ic], tri.pick_id, tri.tri_index));
            overall.include_bounds(b);
            let centroid = tri.centroid();
            if single_pick && !tri.pick_id.is_none() {
                match uniform_pick {
                    None => uniform_pick = Some(tri.pick_id),
                    Some(prev) if prev != tri.pick_id => single_pick = false,
                    Some(_) => {}
                }
            } else if tri.pick_id.is_none() && uniform_pick.is_some() {
                single_pick = false;
            }
            tri_prims.push(BuildPrim {
                bounds: b,
                centroid,
                index: raw_i,
            });
        }
        let single_pick_id = if single_pick { uniform_pick } else { None };
        let (nodes_64, tri_order) = build_flat_bvh_64(tri_prims, BLAS_LEAF_MAX_PRIMS);

        let mut edge_prims = Vec::with_capacity(edges.len());
        let mut edge_raw_idx = Vec::with_capacity(edges.len());
        let mut edge_uniform_pick: Option<PickId> = None;
        let mut edge_single_pick = true;
        for edge in &edges {
            let b = edge.bounds();
            if b.is_empty() {
                continue;
            }
            let ia = intern(edge.a);
            let ib = intern(edge.b);
            let raw_i = edge_raw_idx.len() as u32;
            edge_raw_idx.push(([ia, ib], edge.pick_id, edge.edge_index));
            overall.include_bounds(b);
            if edge_single_pick {
                match edge_uniform_pick {
                    None => edge_uniform_pick = Some(edge.pick_id),
                    Some(prev) if prev != edge.pick_id => edge_single_pick = false,
                    Some(_) => {}
                }
            }
            edge_prims.push(BuildPrim {
                bounds: b,
                centroid: edge.midpoint(),
                index: raw_i,
            });
        }
        let (edge_nodes_64, edge_order) = build_flat_bvh_64(edge_prims, BLAS_EDGE_LEAF_MAX_PRIMS);

        let fits_f32_bounds = !overall.is_empty()
            && overall.min.x.abs() < 1e30
            && overall.min.y.abs() < 1e30
            && overall.min.z.abs() < 1e30
            && overall.max.x.abs() < 1e30
            && overall.max.y.abs() < 1e30
            && overall.max.z.abs() < 1e30;

        let nodes = if fits_f32_bounds {
            BvhNodes::F32(
                nodes_64
                    .into_iter()
                    .map(|n| BvhNode32 {
                        min: [
                            f64_to_f32_floor(n.bounds.min.x),
                            f64_to_f32_floor(n.bounds.min.y),
                            f64_to_f32_floor(n.bounds.min.z),
                        ],
                        second_or_first: n.second_or_first,
                        max: [
                            f64_to_f32_ceil(n.bounds.max.x),
                            f64_to_f32_ceil(n.bounds.max.y),
                            f64_to_f32_ceil(n.bounds.max.z),
                        ],
                        count: n.count,
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        } else {
            BvhNodes::F64(nodes_64.into_boxed_slice())
        };

        let edge_nodes = if fits_f32_bounds {
            BvhNodes::F32(
                edge_nodes_64
                    .into_iter()
                    .map(|n| BvhNode32 {
                        min: [
                            f64_to_f32_floor(n.bounds.min.x),
                            f64_to_f32_floor(n.bounds.min.y),
                            f64_to_f32_floor(n.bounds.min.z),
                        ],
                        second_or_first: n.second_or_first,
                        max: [
                            f64_to_f32_ceil(n.bounds.max.x),
                            f64_to_f32_ceil(n.bounds.max.y),
                            f64_to_f32_ceil(n.bounds.max.z),
                        ],
                        count: n.count,
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        } else {
            BvhNodes::F64(edge_nodes_64.into_boxed_slice())
        };

        let use_u16_verts = positions.len() <= usize::from(u16::MAX);
        let ordered_tri_indices = if use_u16_verts {
            let mut out = Vec::with_capacity(tri_order.len());
            for &idx in &tri_order {
                if let Some(&([a, b, c], _, _)) = tri_raw_idx.get(idx as usize) {
                    out.push([a as u16, b as u16, c as u16]);
                }
            }
            BvhTriIndices::U16(out.into_boxed_slice())
        } else {
            let mut out = Vec::with_capacity(tri_order.len());
            for &idx in &tri_order {
                if let Some(&(t, _, _)) = tri_raw_idx.get(idx as usize) {
                    out.push(t);
                }
            }
            BvhTriIndices::U32(out.into_boxed_slice())
        };
        let ordered_tri_orig = BvhOrigIndices::U32(
            tri_order
                .iter()
                .map(|&idx| tri_raw_idx.get(idx as usize).map_or(0, |x| x.2))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let ordered_tri_picks = if single_pick {
            BvhPickIds::Uniform(uniform_pick.unwrap_or(PickId::NONE))
        } else {
            BvhPickIds::PerPrim(
                tri_order
                    .iter()
                    .map(|&idx| tri_raw_idx.get(idx as usize).map_or(PickId::NONE, |x| x.1))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        };

        let ordered_edge_indices = if use_u16_verts {
            let mut out = Vec::with_capacity(edge_order.len());
            for &idx in &edge_order {
                if let Some(&([a, b], _, _)) = edge_raw_idx.get(idx as usize) {
                    out.push([a as u16, b as u16]);
                }
            }
            BvhEdgeIndices::U16(out.into_boxed_slice())
        } else {
            let mut out = Vec::with_capacity(edge_order.len());
            for &idx in &edge_order {
                if let Some(&(e, _, _)) = edge_raw_idx.get(idx as usize) {
                    out.push(e);
                }
            }
            BvhEdgeIndices::U32(out.into_boxed_slice())
        };
        let ordered_edge_orig = BvhOrigIndices::U32(
            edge_order
                .iter()
                .map(|&idx| edge_raw_idx.get(idx as usize).map_or(0, |x| x.2))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let ordered_edge_picks = if edge_single_pick {
            BvhPickIds::Uniform(edge_uniform_pick.unwrap_or(PickId::NONE))
        } else {
            BvhPickIds::PerPrim(
                edge_order
                    .iter()
                    .map(|&idx| edge_raw_idx.get(idx as usize).map_or(PickId::NONE, |x| x.1))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        };

        Self {
            positions: BvhPositions::F64(positions.into_boxed_slice()),
            nodes,
            tri_indices: ordered_tri_indices,
            tri_orig: ordered_tri_orig,
            tri_picks: ordered_tri_picks,
            edge_nodes,
            edge_indices: ordered_edge_indices,
            edge_orig: ordered_edge_orig,
            edge_picks: ordered_edge_picks,
            bounds: overall,
            single_pick_id,
            single_pick_centroid: OnceLock::new(),
        }
    }

    /// Local-space bounding box of all stored triangles and edges.
    #[must_use]
    pub const fn bounds(&self) -> Bounds3 {
        self.bounds
    }

    /// Number of deduplicated local vertices stored in this BLAS.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Returns the local-space `f64` position of vertex `index`, if in range.
    #[inline]
    #[must_use]
    pub fn vertex(&self, index: u32) -> Option<Vec3> {
        self.positions.get_vec3(index)
    }

    /// Number of indexed triangles.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.tri_indices.len()
    }

    /// Number of indexed CAD edges.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edge_indices.len()
    }

    /// Exact heap + struct memory footprint of this BLAS in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(self.positions.memory_bytes())
            .saturating_add(self.nodes.memory_bytes())
            .saturating_add(self.tri_indices.memory_bytes())
            .saturating_add(self.tri_orig.memory_bytes())
            .saturating_add(self.tri_picks.memory_bytes())
            .saturating_add(self.edge_nodes.memory_bytes())
            .saturating_add(self.edge_indices.memory_bytes())
            .saturating_add(self.edge_orig.memory_bytes())
            .saturating_add(self.edge_picks.memory_bytes())
    }

    /// Reconstructs the `f64` [`BvhTriangle`] at BVH leaf-order slot `index`.
    #[inline]
    #[must_use]
    pub fn triangle(&self, index: usize) -> Option<BvhTriangle> {
        let [ia, ib, ic] = self.tri_indices.get(index)?;
        let a = self.positions.get_vec3(ia)?;
        let b = self.positions.get_vec3(ib)?;
        let c = self.positions.get_vec3(ic)?;
        Some(BvhTriangle {
            a,
            b,
            c,
            pick_id: self.tri_picks.get(index),
            tri_index: self.tri_orig.get(index),
        })
    }

    /// Reconstructs the `f64` [`BvhEdge`] at BVH leaf-order slot `index`.
    #[inline]
    #[must_use]
    pub fn edge(&self, index: usize) -> Option<BvhEdge> {
        let [ia, ib] = self.edge_indices.get(index)?;
        let a = self.positions.get_vec3(ia)?;
        let b = self.positions.get_vec3(ib)?;
        Some(BvhEdge {
            a,
            b,
            pick_id: self.edge_picks.get(index),
            edge_index: self.edge_orig.get(index),
        })
    }

    /// Returns `true` if neither triangles nor edges are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tri_indices.is_empty() && self.edge_indices.is_empty()
    }

    #[inline]
    fn tri_verts(&self, slot: usize) -> Option<([u32; 3], Vec3, Vec3, Vec3)> {
        let [ia, ib, ic] = self.tri_indices.get(slot)?;
        let a = self.positions.get_vec3(ia)?;
        let b = self.positions.get_vec3(ib)?;
        let c = self.positions.get_vec3(ic)?;
        Some(([ia, ib, ic], a, b, c))
    }

    #[inline]
    fn edge_verts(&self, slot: usize) -> Option<([u32; 2], Vec3, Vec3)> {
        let [ia, ib] = self.edge_indices.get(slot)?;
        let a = self.positions.get_vec3(ia)?;
        let b = self.positions.get_vec3(ib)?;
        Some(([ia, ib], a, b))
    }

    /// Returns the world-space vertices `[a, b, c]` of the first unclipped triangle hit along
    /// `world_ray` within `[0.0, max_t]` (`f64::INFINITY` accepted), or `None` if unoccluded.
    #[must_use]
    pub fn raycast_any_tri(
        &self,
        world_ray: Ray,
        origin: Vec3,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> Option<[Vec3; 3]> {
        self.raycast_any_tri_placed(
            world_ray,
            &RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: origin,
            },
            clip_planes,
            max_t,
        )
    }

    /// Same as [`Self::raycast_any_tri`], with the BLAS placed by a rigid `transform` instead of
    /// a translation.
    #[must_use]
    pub fn raycast_any_tri_transformed(
        &self,
        world_ray: Ray,
        transform: &RigidTransform3,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> Option<[Vec3; 3]> {
        self.raycast_any_tri_placed(world_ray, transform, clip_planes, max_t)
    }

    #[allow(clippy::too_many_arguments)]
    fn raycast_any_tri_f32<I: TriIdx>(
        nodes: &[BvhNode32],
        positions: &[[f32; 3]],
        tris: &[I],
        world_ray: Ray,
        local_ray: Ray,
        slab: &RaySlab,
        place: &RigidTransform3,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> Option<[Vec3; 3]> {
        let root = nodes.first()?;
        slab.intersect_f32(root.min, root.max, max_t)?;
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some(node) = nodes.get(node_idx as usize) else {
                continue;
            };
            if node.count > 0 {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(tri_slice) = tris.get(first..end) {
                    for &tri in tri_slice {
                        let [ia, ib, ic] = tri.unpack();
                        let (Some(&[ax, ay, az]), Some(&[bx, by, bz]), Some(&[cx, cy, cz])) = (
                            positions.get(ia as usize),
                            positions.get(ib as usize),
                            positions.get(ic as usize),
                        ) else {
                            continue;
                        };
                        let a = Vec3::new(f64::from(ax), f64::from(ay), f64::from(az));
                        let b = Vec3::new(f64::from(bx), f64::from(by), f64::from(bz));
                        let c = Vec3::new(f64::from(cx), f64::from(cy), f64::from(cz));
                        if let Some((t, _, _, _)) =
                            intersect_triangle_f64(local_ray, a, b, c, max_t)
                            && (clip_planes.is_empty()
                                || point_passes_clip_planes(world_ray.at(t), clip_planes))
                        {
                            return Some([
                                place.transform_point(a),
                                place.transform_point(b),
                                place.transform_point(c),
                            ]);
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                let hit_l = nodes
                    .get(left_idx as usize)
                    .and_then(|n| slab.intersect_f32(n.min, n.max, max_t));
                let hit_r = nodes
                    .get(right_idx as usize)
                    .and_then(|n| slab.intersect_f32(n.min, n.max, max_t));
                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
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

    fn raycast_any_tri_placed(
        &self,
        world_ray: Ray,
        place: &RigidTransform3,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> Option<[Vec3; 3]> {
        if self.nodes.is_empty() || !place.is_finite() || max_t.is_nan() || max_t < 0.0 {
            return None;
        }
        let local_orig = place.inverse_transform_point(world_ray.origin);
        let dir = place.inverse_transform_vector(world_ray.direction);
        let slab = RaySlab::new(local_orig, dir);
        let local_ray = Ray {
            origin: local_orig,
            direction: dir,
        };
        if let (BvhNodes::F32(nodes), BvhPositions::F32(positions)) = (&self.nodes, &self.positions)
        {
            return match &self.tri_indices {
                BvhTriIndices::U16(tris) => Self::raycast_any_tri_f32(
                    nodes,
                    positions,
                    tris,
                    world_ray,
                    local_ray,
                    &slab,
                    place,
                    clip_planes,
                    max_t,
                ),
                BvhTriIndices::U32(tris) => Self::raycast_any_tri_f32(
                    nodes,
                    positions,
                    tris,
                    world_ray,
                    local_ray,
                    &slab,
                    place,
                    clip_planes,
                    max_t,
                ),
            };
        }
        let root_bounds = self.nodes.first_bounds()?;
        slab.intersect_bounds3(root_bounds, max_t)?;
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some((_, second_or_first, count)) = self.nodes.get_node(node_idx as usize) else {
                continue;
            };
            if count > 0 {
                let first = second_or_first as usize;
                let end = first.saturating_add(count as usize);
                for slot in first..end {
                    let Some((_, a, b, c)) = self.tri_verts(slot) else {
                        continue;
                    };
                    if let Some((t, _, _, _)) = intersect_triangle_f64(local_ray, a, b, c, max_t)
                        && (clip_planes.is_empty()
                            || point_passes_clip_planes(world_ray.at(t), clip_planes))
                    {
                        return Some([
                            place.transform_point(a),
                            place.transform_point(b),
                            place.transform_point(c),
                        ]);
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = second_or_first;
                let hit_l = self
                    .nodes
                    .get_node(left_idx as usize)
                    .and_then(|(b, _, _)| slab.intersect_bounds3(b, max_t));
                let hit_r = self
                    .nodes
                    .get_node(right_idx as usize)
                    .and_then(|(b, _, _)| slab.intersect_bounds3(b, max_t));
                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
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
    /// `[0.0, max_t]` (early-exit occlusion / shadow ray; accepts `f64::INFINITY`).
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

    /// Same as [`Self::raycast_any`], with the BLAS placed by a rigid `transform`.
    #[must_use]
    pub fn raycast_any_transformed(
        &self,
        world_ray: Ray,
        transform: &RigidTransform3,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> bool {
        self.raycast_any_tri_transformed(world_ray, transform, clip_planes, max_t)
            .is_some()
    }

    /// Intersects `world_ray` against this BVH anchored at world `origin`, returning the closest
    /// unclipped triangle hit within `[0.0, max_t]` (`f64::INFINITY` accepted).
    #[must_use]
    pub fn raycast(
        &self,
        world_ray: Ray,
        origin: Vec3,
        instance_id: u32,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> Option<RayHit> {
        self.raycast_placed(
            world_ray,
            &RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: origin,
            },
            instance_id,
            clip_planes,
            max_t,
        )
    }

    /// Same as [`Self::raycast`], with the BLAS placed by a rigid `transform` instead of
    /// a translation.
    #[must_use]
    pub fn raycast_transformed(
        &self,
        world_ray: Ray,
        transform: &RigidTransform3,
        instance_id: u32,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> Option<RayHit> {
        self.raycast_placed(world_ray, transform, instance_id, clip_planes, max_t)
    }

    fn finalize_ray_hit(
        &self,
        raw: RawRayHit,
        world_ray: Ray,
        local_dir: Vec3,
        place: &RigidTransform3,
        instance_id: u32,
    ) -> RayHit {
        let mut n = (raw.b - raw.a)
            .cross(raw.c - raw.a)
            .normalized()
            .unwrap_or(Vec3::Z);
        if n.dot(local_dir) > 0.0 {
            n = -n;
        }
        let w = (1.0 - raw.u - raw.v).max(0.0);
        RayHit {
            t: raw.t,
            point: world_ray.at(raw.t),
            normal: place.transform_vector(n),
            front_facing: raw.front,
            barycentric: [w, raw.u, raw.v],
            pick_id: self.tri_picks.get(raw.slot),
            instance_id,
            triangle_index: self.tri_orig.get(raw.slot),
            vertices: [
                place.transform_point(raw.a),
                place.transform_point(raw.b),
                place.transform_point(raw.c),
            ],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn raycast_f32<I: TriIdx>(
        &self,
        nodes: &[BvhNode32],
        positions: &[[f32; 3]],
        tris: &[I],
        world_ray: Ray,
        local_ray: Ray,
        slab: &RaySlab,
        place: &RigidTransform3,
        instance_id: u32,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> Option<RayHit> {
        let root = nodes.first()?;
        let mut best_t = max_t;
        let root_t = slab.intersect_f32(root.min, root.max, best_t)?;

        let mut best_raw: Option<RawRayHit> = None;
        let mut stack = [(0u32, root_t); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, t_near)) = stack.get(sp) else {
                break;
            };
            if t_near > best_t {
                continue;
            }
            let Some(node) = nodes.get(node_idx as usize) else {
                continue;
            };
            if node.count > 0 {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(tri_slice) = tris.get(first..end) {
                    for (off, &tri) in tri_slice.iter().enumerate() {
                        let [ia, ib, ic] = tri.unpack();
                        let (Some(&[ax, ay, az]), Some(&[bx, by, bz]), Some(&[cx, cy, cz])) = (
                            positions.get(ia as usize),
                            positions.get(ib as usize),
                            positions.get(ic as usize),
                        ) else {
                            continue;
                        };
                        let a = Vec3::new(f64::from(ax), f64::from(ay), f64::from(az));
                        let b = Vec3::new(f64::from(bx), f64::from(by), f64::from(bz));
                        let c = Vec3::new(f64::from(cx), f64::from(cy), f64::from(cz));
                        if let Some((t, u, v, front)) =
                            intersect_triangle_f64(local_ray, a, b, c, best_t)
                        {
                            if !clip_planes.is_empty()
                                && !point_passes_clip_planes(world_ray.at(t), clip_planes)
                            {
                                continue;
                            }
                            best_t = t;
                            best_raw = Some(RawRayHit {
                                slot: first + off,
                                t,
                                u,
                                v,
                                front,
                                a,
                                b,
                                c,
                            });
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                let hit_l = nodes
                    .get(left_idx as usize)
                    .and_then(|n| slab.intersect_f32(n.min, n.max, best_t));
                let hit_r = nodes
                    .get(right_idx as usize)
                    .and_then(|n| slab.intersect_f32(n.min, n.max, best_t));
                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
                        let ((near_i, near_t), (far_i, far_t)) = if tl <= tr {
                            ((left_idx, tl), (right_idx, tr))
                        } else {
                            ((right_idx, tr), (left_idx, tl))
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (far_i, far_t);
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (near_i, near_t);
                            sp += 1;
                        }
                    }
                    (Some(tl), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (left_idx, tl);
                            sp += 1;
                        }
                    }
                    (None, Some(tr)) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (right_idx, tr);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
        best_raw.map(|raw| {
            self.finalize_ray_hit(raw, world_ray, local_ray.direction, place, instance_id)
        })
    }

    fn raycast_placed(
        &self,
        world_ray: Ray,
        place: &RigidTransform3,
        instance_id: u32,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> Option<RayHit> {
        if self.nodes.is_empty() || !place.is_finite() || max_t.is_nan() || max_t < 0.0 {
            return None;
        }
        let local_orig = place.inverse_transform_point(world_ray.origin);
        let dir = place.inverse_transform_vector(world_ray.direction);
        let slab = RaySlab::new(local_orig, dir);
        let local_ray = Ray {
            origin: local_orig,
            direction: dir,
        };
        if let (BvhNodes::F32(nodes), BvhPositions::F32(positions)) = (&self.nodes, &self.positions)
        {
            return match &self.tri_indices {
                BvhTriIndices::U16(tris) => self.raycast_f32(
                    nodes,
                    positions,
                    tris,
                    world_ray,
                    local_ray,
                    &slab,
                    place,
                    instance_id,
                    clip_planes,
                    max_t,
                ),
                BvhTriIndices::U32(tris) => self.raycast_f32(
                    nodes,
                    positions,
                    tris,
                    world_ray,
                    local_ray,
                    &slab,
                    place,
                    instance_id,
                    clip_planes,
                    max_t,
                ),
            };
        }
        let root_bounds = self.nodes.first_bounds()?;
        let mut best_t = max_t;
        let root_t = slab.intersect_bounds3(root_bounds, best_t)?;

        let mut best_raw: Option<RawRayHit> = None;
        let mut stack = [(0u32, root_t); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, t_near)) = stack.get(sp) else {
                break;
            };
            if t_near > best_t {
                continue;
            }
            let Some((_, second_or_first, count)) = self.nodes.get_node(node_idx as usize) else {
                continue;
            };
            if count > 0 {
                let first = second_or_first as usize;
                let end = first.saturating_add(count as usize);
                for slot in first..end {
                    let Some((_, a, b, c)) = self.tri_verts(slot) else {
                        continue;
                    };
                    if let Some((t, u, v, front)) =
                        intersect_triangle_f64(local_ray, a, b, c, best_t)
                    {
                        if !clip_planes.is_empty()
                            && !point_passes_clip_planes(world_ray.at(t), clip_planes)
                        {
                            continue;
                        }
                        best_t = t;
                        best_raw = Some(RawRayHit {
                            slot,
                            t,
                            u,
                            v,
                            front,
                            a,
                            b,
                            c,
                        });
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = second_or_first;
                let hit_l = self
                    .nodes
                    .get_node(left_idx as usize)
                    .and_then(|(b, _, _)| slab.intersect_bounds3(b, best_t));
                let hit_r = self
                    .nodes
                    .get_node(right_idx as usize)
                    .and_then(|(b, _, _)| slab.intersect_bounds3(b, best_t));
                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
                        let ((near_i, near_t), (far_i, far_t)) = if tl <= tr {
                            ((left_idx, tl), (right_idx, tr))
                        } else {
                            ((right_idx, tr), (left_idx, tl))
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (far_i, far_t);
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (near_i, near_t);
                            sp += 1;
                        }
                    }
                    (Some(tl), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (left_idx, tl);
                            sp += 1;
                        }
                    }
                    (None, Some(tr)) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (right_idx, tr);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
        best_raw.map(|raw| self.finalize_ray_hit(raw, world_ray, dir, place, instance_id))
    }

    /// Appends every unclipped triangle intersection along `world_ray` within `[0.0, max_t]`
    /// (`f64::INFINITY` accepted) into `out`.
    pub fn raycast_all_into(
        &self,
        world_ray: Ray,
        origin: Vec3,
        instance_id: u32,
        clip_planes: &[Plane],
        max_t: f64,
        out: &mut Vec<RayHit>,
    ) {
        self.raycast_all_into_placed(
            world_ray,
            &RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: origin,
            },
            instance_id,
            clip_planes,
            max_t,
            out,
        )
    }

    /// Same as [`Self::raycast_all_into`], with the BLAS placed by a rigid `transform` instead of
    /// a translation.
    pub fn raycast_all_into_transformed(
        &self,
        world_ray: Ray,
        transform: &RigidTransform3,
        instance_id: u32,
        clip_planes: &[Plane],
        max_t: f64,
        out: &mut Vec<RayHit>,
    ) {
        self.raycast_all_into_placed(world_ray, transform, instance_id, clip_planes, max_t, out)
    }

    fn raycast_all_into_placed(
        &self,
        world_ray: Ray,
        place: &RigidTransform3,
        instance_id: u32,
        clip_planes: &[Plane],
        max_t: f64,
        out: &mut Vec<RayHit>,
    ) {
        if self.nodes.is_empty() || !place.is_finite() || max_t.is_nan() || max_t < 0.0 {
            return;
        }
        let local_orig = place.inverse_transform_point(world_ray.origin);
        let dir = place.inverse_transform_vector(world_ray.direction);
        let inv_dir = ray_inv_dir(dir);
        let local_ray = Ray {
            origin: local_orig,
            direction: dir,
        };
        let Some(root_bounds) = self.nodes.first_bounds() else {
            return;
        };
        if root_bounds
            .intersect_ray_precomputed(local_orig, dir, inv_dir, max_t)
            .is_none()
        {
            return;
        }
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some((node_bounds, second_or_first, count)) =
                self.nodes.get_node(node_idx as usize)
            else {
                continue;
            };
            if node_bounds
                .intersect_ray_precomputed(local_orig, dir, inv_dir, max_t)
                .is_none()
            {
                continue;
            }
            if count > 0 {
                let first = second_or_first as usize;
                let end = first.saturating_add(count as usize);
                for slot in first..end {
                    let Some((_, a, b, c)) = self.tri_verts(slot) else {
                        continue;
                    };
                    if let Some((t, u, v, front)) =
                        intersect_triangle_f64(local_ray, a, b, c, max_t)
                    {
                        let world_pt = world_ray.at(t);
                        if !clip_planes.is_empty()
                            && !point_passes_clip_planes(world_pt, clip_planes)
                        {
                            continue;
                        }
                        let mut n = (b - a).cross(c - a).normalized().unwrap_or(Vec3::Z);
                        if n.dot(dir) > 0.0 {
                            n = -n;
                        }
                        let w = (1.0 - u - v).max(0.0);
                        out.push(RayHit {
                            t,
                            point: world_pt,
                            normal: place.transform_vector(n),
                            front_facing: front,
                            barycentric: [w, u, v],
                            pick_id: self.tri_picks.get(slot),
                            instance_id,
                            triangle_index: self.tri_orig.get(slot),
                            vertices: [
                                place.transform_point(a),
                                place.transform_point(b),
                                place.transform_point(c),
                            ],
                        });
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = second_or_first;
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
    pub fn visit_triangles_in_cone_while<F>(&self, world_cone: RayCone, origin: Vec3, visitor: F)
    where
        F: FnMut(&BvhTriangle) -> bool,
    {
        self.visit_triangles_in_cone_while_placed(
            world_cone,
            &RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: origin,
            },
            visitor,
        )
    }

    /// Same as [`Self::visit_triangles_in_cone_while`], with the BLAS placed by a rigid `transform` instead of
    /// a translation.
    pub fn visit_triangles_in_cone_while_transformed<F>(
        &self,
        world_cone: RayCone,
        transform: &RigidTransform3,
        visitor: F,
    ) where
        F: FnMut(&BvhTriangle) -> bool,
    {
        self.visit_triangles_in_cone_while_placed(world_cone, transform, visitor)
    }

    fn visit_triangles_in_cone_while_placed<F>(
        &self,
        world_cone: RayCone,
        place: &RigidTransform3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhTriangle) -> bool,
    {
        if self.nodes.is_empty() || !place.is_finite() {
            return;
        }
        let local_cone = world_cone.transformed_to_local(place);
        let Some(root_bounds) = self.nodes.first_bounds() else {
            return;
        };
        if local_cone.intersects_bounds(root_bounds).is_none() {
            return;
        }
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some((_, second_or_first, count)) = self.nodes.get_node(node_idx as usize) else {
                continue;
            };
            if count > 0 {
                let first = second_or_first as usize;
                let end = first.saturating_add(count as usize);
                for slot in first..end {
                    if let Some(tri) = self.triangle(slot)
                        && !visitor(&tri)
                    {
                        return;
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = second_or_first;
                let t_left = self
                    .nodes
                    .get_node(left_idx as usize)
                    .and_then(|(b, _, _)| local_cone.intersects_bounds(b));
                let t_right = self
                    .nodes
                    .get_node(right_idx as usize)
                    .and_then(|(b, _, _)| local_cone.intersects_bounds(b));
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

    /// Same as [`Self::visit_triangles_in_cone`], with the BLAS placed by a rigid `transform`.
    pub fn visit_triangles_in_cone_transformed<F>(
        &self,
        world_cone: RayCone,
        transform: &RigidTransform3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhTriangle),
    {
        self.visit_triangles_in_cone_while_transformed(world_cone, transform, |tri| {
            visitor(tri);
            true
        });
    }

    /// Visits CAD edges whose bounding box intersects `world_cone` (shifted to local space) in
    /// front-to-back child order, stopping immediately when `visitor` returns `false`.
    pub fn visit_edges_in_cone_while<F>(&self, world_cone: RayCone, origin: Vec3, visitor: F)
    where
        F: FnMut(&BvhEdge) -> bool,
    {
        self.visit_edges_in_cone_while_placed(
            world_cone,
            &RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: origin,
            },
            visitor,
        )
    }

    /// Same as [`Self::visit_edges_in_cone_while`], with the BLAS placed by a rigid `transform` instead of
    /// a translation.
    pub fn visit_edges_in_cone_while_transformed<F>(
        &self,
        world_cone: RayCone,
        transform: &RigidTransform3,
        visitor: F,
    ) where
        F: FnMut(&BvhEdge) -> bool,
    {
        self.visit_edges_in_cone_while_placed(world_cone, transform, visitor)
    }

    fn visit_edges_in_cone_while_placed<F>(
        &self,
        world_cone: RayCone,
        place: &RigidTransform3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhEdge) -> bool,
    {
        if self.edge_nodes.is_empty() || !place.is_finite() {
            return;
        }
        let local_cone = world_cone.transformed_to_local(place);
        let Some(root_bounds) = self.edge_nodes.first_bounds() else {
            return;
        };
        if local_cone.intersects_bounds(root_bounds).is_none() {
            return;
        }
        let mut stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&node_idx) = stack.get(sp) else {
                break;
            };
            let Some((_, second_or_first, count)) = self.edge_nodes.get_node(node_idx as usize)
            else {
                continue;
            };
            if count > 0 {
                let first = second_or_first as usize;
                let end = first.saturating_add(count as usize);
                for slot in first..end {
                    if let Some(edge) = self.edge(slot)
                        && !visitor(&edge)
                    {
                        return;
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = second_or_first;
                let t_left = self
                    .edge_nodes
                    .get_node(left_idx as usize)
                    .and_then(|(b, _, _)| local_cone.intersects_bounds(b));
                let t_right = self
                    .edge_nodes
                    .get_node(right_idx as usize)
                    .and_then(|(b, _, _)| local_cone.intersects_bounds(b));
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

    /// Visits indexed triangles `([v0, v1, v2], a, b, c, pick_id)` overlapping `world_frustum` in
    /// front-to-back child order with fully-contained subtree acceleration, enabling O(1)
    /// vertex-index and edge-index deduplication without hashing coordinates.
    pub fn visit_triangles_indexed_in_frustum_while<F>(
        &self,
        world_frustum: &PickFrustum,
        origin: Vec3,
        visitor: F,
    ) where
        F: FnMut([u32; 3], Vec3, Vec3, Vec3, PickId) -> bool,
    {
        self.visit_triangles_indexed_in_frustum_while_placed(
            world_frustum,
            &RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: origin,
            },
            visitor,
        )
    }

    /// Same as [`Self::visit_triangles_indexed_in_frustum_while`], with the BLAS placed by a rigid `transform` instead of
    /// a translation.
    pub fn visit_triangles_indexed_in_frustum_while_transformed<F>(
        &self,
        world_frustum: &PickFrustum,
        transform: &RigidTransform3,
        visitor: F,
    ) where
        F: FnMut([u32; 3], Vec3, Vec3, Vec3, PickId) -> bool,
    {
        self.visit_triangles_indexed_in_frustum_while_placed(world_frustum, transform, visitor)
    }

    fn visit_tris_f32_static<I: TriIdx, F>(
        nodes: &[BvhNode32],
        positions: &[[f32; 3]],
        tris: &[I],
        tri_picks: &BvhPickIds,
        local_frustum: &PickFrustum,
        mut visitor: F,
    ) where
        F: FnMut([u32; 3], Vec3, Vec3, Vec3, PickId) -> bool,
    {
        let Some(root) = nodes.first() else {
            return;
        };
        let Some((_, root_inside)) =
            local_frustum.classify_aabb32_local(root.min, root.max, root.count == 0)
        else {
            return;
        };
        let uniform_pick = match tri_picks {
            BvhPickIds::Uniform(pid) => Some(*pid),
            BvhPickIds::PerPrim(_) => None,
        };
        if root_inside {
            for (slot_idx, &tri) in tris.iter().enumerate() {
                let [ia, ib, ic] = tri.unpack();
                let (Some(&[ax, ay, az]), Some(&[bx, by, bz]), Some(&[cx, cy, cz])) = (
                    positions.get(ia as usize),
                    positions.get(ib as usize),
                    positions.get(ic as usize),
                ) else {
                    continue;
                };
                let a = Vec3::new(f64::from(ax), f64::from(ay), f64::from(az));
                let b = Vec3::new(f64::from(bx), f64::from(by), f64::from(bz));
                let c = Vec3::new(f64::from(cx), f64::from(cy), f64::from(cz));
                let pid = uniform_pick.unwrap_or_else(|| tri_picks.get(slot_idx));
                if !visitor([ia, ib, ic], a, b, c, pid) {
                    return;
                }
            }
            return;
        }
        let mut stack = [(0u32, false); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, fully_inside)) = stack.get(sp) else {
                break;
            };
            let Some(node) = nodes.get(node_idx as usize) else {
                continue;
            };
            if node.count > 0 {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(tri_slice) = tris.get(first..end) {
                    for (off, &tri) in tri_slice.iter().enumerate() {
                        let [ia, ib, ic] = tri.unpack();
                        let (Some(&[ax, ay, az]), Some(&[bx, by, bz]), Some(&[cx, cy, cz])) = (
                            positions.get(ia as usize),
                            positions.get(ib as usize),
                            positions.get(ic as usize),
                        ) else {
                            continue;
                        };
                        let a = Vec3::new(f64::from(ax), f64::from(ay), f64::from(az));
                        let b = Vec3::new(f64::from(bx), f64::from(by), f64::from(bz));
                        let c = Vec3::new(f64::from(cx), f64::from(cy), f64::from(cz));
                        let pid = uniform_pick.unwrap_or_else(|| tri_picks.get(first + off));
                        if !visitor([ia, ib, ic], a, b, c, pid) {
                            return;
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                if fully_inside {
                    if let Some(slot) = stack.get_mut(sp) {
                        *slot = (right_idx, true);
                        sp += 1;
                    }
                    if let Some(slot) = stack.get_mut(sp) {
                        *slot = (left_idx, true);
                        sp += 1;
                    }
                    continue;
                }
                let t_left = nodes
                    .get(left_idx as usize)
                    .and_then(|n| local_frustum.classify_aabb32_local(n.min, n.max, n.count == 0));
                let t_right = nodes
                    .get(right_idx as usize)
                    .and_then(|n| local_frustum.classify_aabb32_local(n.min, n.max, n.count == 0));
                match (t_left, t_right) {
                    (Some((tl, ins_l)), Some((tr, ins_r))) => {
                        let ((far, far_ins), (near, near_ins)) = if tl <= tr {
                            ((right_idx, ins_r), (left_idx, ins_l))
                        } else {
                            ((left_idx, ins_l), (right_idx, ins_r))
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (far, far_ins);
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (near, near_ins);
                            sp += 1;
                        }
                    }
                    (Some((_, ins_l)), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (left_idx, ins_l);
                            sp += 1;
                        }
                    }
                    (None, Some((_, ins_r))) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (right_idx, ins_r);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
    }

    fn visit_triangles_indexed_in_frustum_while_placed<F>(
        &self,
        world_frustum: &PickFrustum,
        place: &RigidTransform3,
        mut visitor: F,
    ) where
        F: FnMut([u32; 3], Vec3, Vec3, Vec3, PickId) -> bool,
    {
        if self.nodes.is_empty() || !place.is_finite() {
            return;
        }
        let local_frustum = world_frustum.transformed_to_local(place);
        if let (BvhNodes::F32(nodes), BvhPositions::F32(positions)) = (&self.nodes, &self.positions)
        {
            match &self.tri_indices {
                BvhTriIndices::U16(tris) => Self::visit_tris_f32_static(
                    nodes,
                    positions,
                    tris,
                    &self.tri_picks,
                    &local_frustum,
                    visitor,
                ),
                BvhTriIndices::U32(tris) => Self::visit_tris_f32_static(
                    nodes,
                    positions,
                    tris,
                    &self.tri_picks,
                    &local_frustum,
                    visitor,
                ),
            }
            return;
        }
        let Some(root_bounds) = self.nodes.first_bounds() else {
            return;
        };
        let Some((_, root_inside)) = local_frustum.classify_bounds_local(root_bounds) else {
            return;
        };
        let mut stack = [(0u32, root_inside); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, fully_inside)) = stack.get(sp) else {
                break;
            };
            let Some((_, second_or_first, count)) = self.nodes.get_node(node_idx as usize) else {
                continue;
            };
            if count > 0 {
                let first = second_or_first as usize;
                let end = first.saturating_add(count as usize);
                for slot in first..end {
                    let Some((verts, a, b, c)) = self.tri_verts(slot) else {
                        continue;
                    };
                    if !visitor(verts, a, b, c, self.tri_picks.get(slot)) {
                        return;
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = second_or_first;
                if fully_inside {
                    if let Some(slot) = stack.get_mut(sp) {
                        *slot = (right_idx, true);
                        sp += 1;
                    }
                    if let Some(slot) = stack.get_mut(sp) {
                        *slot = (left_idx, true);
                        sp += 1;
                    }
                    continue;
                }
                let t_left = self
                    .nodes
                    .get_node(left_idx as usize)
                    .and_then(|(b, _, _)| local_frustum.classify_bounds_local(b));
                let t_right = self
                    .nodes
                    .get_node(right_idx as usize)
                    .and_then(|(b, _, _)| local_frustum.classify_bounds_local(b));
                match (t_left, t_right) {
                    (Some((tl, ins_l)), Some((tr, ins_r))) => {
                        let ((far, far_ins), (near, near_ins)) = if tl <= tr {
                            ((right_idx, ins_r), (left_idx, ins_l))
                        } else {
                            ((left_idx, ins_l), (right_idx, ins_r))
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (far, far_ins);
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (near, near_ins);
                            sp += 1;
                        }
                    }
                    (Some((_, ins_l)), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (left_idx, ins_l);
                            sp += 1;
                        }
                    }
                    (None, Some((_, ins_r))) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (right_idx, ins_r);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
    }

    /// Visits indexed CAD edges `([v0, v1], a, b, pick_id)` overlapping `world_frustum` in
    /// front-to-back child order with fully-contained subtree acceleration, enabling O(1)
    /// vertex-index deduplication without hashing coordinates.
    #[inline]
    pub fn visit_edges_indexed_in_frustum_while<F>(
        &self,
        world_frustum: &PickFrustum,
        origin: Vec3,
        visitor: F,
    ) where
        F: FnMut([u32; 2], Vec3, Vec3, PickId) -> bool,
    {
        self.visit_edges_indexed_in_frustum_while_placed(
            world_frustum,
            &RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: origin,
            },
            visitor,
        )
    }

    /// Same as [`Self::visit_edges_indexed_in_frustum_while`], with the BLAS placed by a rigid `transform` instead of
    /// a translation.
    pub fn visit_edges_indexed_in_frustum_while_transformed<F>(
        &self,
        world_frustum: &PickFrustum,
        transform: &RigidTransform3,
        visitor: F,
    ) where
        F: FnMut([u32; 2], Vec3, Vec3, PickId) -> bool,
    {
        self.visit_edges_indexed_in_frustum_while_placed(world_frustum, transform, visitor)
    }

    fn visit_edges_f32_static<I: EdgeIdx, F>(
        nodes: &[BvhNode32],
        positions: &[[f32; 3]],
        edges: &[I],
        edge_picks: &BvhPickIds,
        local_frustum: &PickFrustum,
        mut visitor: F,
    ) where
        F: FnMut([u32; 2], Vec3, Vec3, PickId) -> bool,
    {
        let Some(root) = nodes.first() else {
            return;
        };
        let Some((_, root_inside)) =
            local_frustum.classify_aabb32_local(root.min, root.max, root.count == 0)
        else {
            return;
        };
        let uniform_pick = match edge_picks {
            BvhPickIds::Uniform(pid) => Some(*pid),
            BvhPickIds::PerPrim(_) => None,
        };
        if root_inside {
            for (slot_idx, &edge) in edges.iter().enumerate() {
                let [ia, ib] = edge.unpack();
                let (Some(&[ax, ay, az]), Some(&[bx, by, bz])) =
                    (positions.get(ia as usize), positions.get(ib as usize))
                else {
                    continue;
                };
                let a = Vec3::new(f64::from(ax), f64::from(ay), f64::from(az));
                let b = Vec3::new(f64::from(bx), f64::from(by), f64::from(bz));
                let pid = uniform_pick.unwrap_or_else(|| edge_picks.get(slot_idx));
                if !visitor([ia, ib], a, b, pid) {
                    return;
                }
            }
            return;
        }
        let mut stack = [(0u32, false); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, fully_inside)) = stack.get(sp) else {
                break;
            };
            let Some(node) = nodes.get(node_idx as usize) else {
                continue;
            };
            if node.count > 0 {
                let first = node.second_or_first as usize;
                let end = first.saturating_add(node.count as usize);
                if let Some(edge_slice) = edges.get(first..end) {
                    for (off, &edge) in edge_slice.iter().enumerate() {
                        let [ia, ib] = edge.unpack();
                        let (Some(&[ax, ay, az]), Some(&[bx, by, bz])) =
                            (positions.get(ia as usize), positions.get(ib as usize))
                        else {
                            continue;
                        };
                        let a = Vec3::new(f64::from(ax), f64::from(ay), f64::from(az));
                        let b = Vec3::new(f64::from(bx), f64::from(by), f64::from(bz));
                        let pid = uniform_pick.unwrap_or_else(|| edge_picks.get(first + off));
                        if !visitor([ia, ib], a, b, pid) {
                            return;
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                if fully_inside {
                    if let Some(slot) = stack.get_mut(sp) {
                        *slot = (right_idx, true);
                        sp += 1;
                    }
                    if let Some(slot) = stack.get_mut(sp) {
                        *slot = (left_idx, true);
                        sp += 1;
                    }
                    continue;
                }
                let t_left = nodes
                    .get(left_idx as usize)
                    .and_then(|n| local_frustum.classify_aabb32_local(n.min, n.max, n.count == 0));
                let t_right = nodes
                    .get(right_idx as usize)
                    .and_then(|n| local_frustum.classify_aabb32_local(n.min, n.max, n.count == 0));
                match (t_left, t_right) {
                    (Some((tl, ins_l)), Some((tr, ins_r))) => {
                        let ((far, far_ins), (near, near_ins)) = if tl <= tr {
                            ((right_idx, ins_r), (left_idx, ins_l))
                        } else {
                            ((left_idx, ins_l), (right_idx, ins_r))
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (far, far_ins);
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (near, near_ins);
                            sp += 1;
                        }
                    }
                    (Some((_, ins_l)), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (left_idx, ins_l);
                            sp += 1;
                        }
                    }
                    (None, Some((_, ins_r))) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (right_idx, ins_r);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
    }

    fn visit_edges_indexed_in_frustum_while_placed<F>(
        &self,
        world_frustum: &PickFrustum,
        place: &RigidTransform3,
        mut visitor: F,
    ) where
        F: FnMut([u32; 2], Vec3, Vec3, PickId) -> bool,
    {
        if self.edge_nodes.is_empty() || !place.is_finite() {
            return;
        }
        let local_frustum = world_frustum.transformed_to_local(place);
        if let (BvhNodes::F32(nodes), BvhPositions::F32(positions)) =
            (&self.edge_nodes, &self.positions)
        {
            match &self.edge_indices {
                BvhEdgeIndices::U16(edges) => Self::visit_edges_f32_static(
                    nodes,
                    positions,
                    edges,
                    &self.edge_picks,
                    &local_frustum,
                    visitor,
                ),
                BvhEdgeIndices::U32(edges) => Self::visit_edges_f32_static(
                    nodes,
                    positions,
                    edges,
                    &self.edge_picks,
                    &local_frustum,
                    visitor,
                ),
            }
            return;
        }
        let Some(root_bounds) = self.edge_nodes.first_bounds() else {
            return;
        };
        let Some((_, root_inside)) = local_frustum.classify_bounds_local(root_bounds) else {
            return;
        };
        let mut stack = [(0u32, root_inside); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, fully_inside)) = stack.get(sp) else {
                break;
            };
            let Some((_, second_or_first, count)) = self.edge_nodes.get_node(node_idx as usize)
            else {
                continue;
            };
            if count > 0 {
                let first = second_or_first as usize;
                let end = first.saturating_add(count as usize);
                for slot in first..end {
                    let Some((verts, a, b)) = self.edge_verts(slot) else {
                        continue;
                    };
                    if !visitor(verts, a, b, self.edge_picks.get(slot)) {
                        return;
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = second_or_first;
                if fully_inside {
                    if let Some(slot) = stack.get_mut(sp) {
                        *slot = (right_idx, true);
                        sp += 1;
                    }
                    if let Some(slot) = stack.get_mut(sp) {
                        *slot = (left_idx, true);
                        sp += 1;
                    }
                    continue;
                }
                let t_left = self
                    .edge_nodes
                    .get_node(left_idx as usize)
                    .and_then(|(b, _, _)| local_frustum.classify_bounds_local(b));
                let t_right = self
                    .edge_nodes
                    .get_node(right_idx as usize)
                    .and_then(|(b, _, _)| local_frustum.classify_bounds_local(b));
                match (t_left, t_right) {
                    (Some((tl, ins_l)), Some((tr, ins_r))) => {
                        let ((far, far_ins), (near, near_ins)) = if tl <= tr {
                            ((right_idx, ins_r), (left_idx, ins_l))
                        } else {
                            ((left_idx, ins_l), (right_idx, ins_r))
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (far, far_ins);
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (near, near_ins);
                            sp += 1;
                        }
                    }
                    (Some((_, ins_l)), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (left_idx, ins_l);
                            sp += 1;
                        }
                    }
                    (None, Some((_, ins_r))) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (right_idx, ins_r);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_tris_f32_disk<I: TriIdx, F>(
        nodes: &[BvhNode32],
        positions: &[[f32; 3]],
        tris: &[I],
        tri_picks: &BvhPickIds,
        local_disk: &PickDisk,
        max_r_sq: &mut f64,
        heap: &mut DiskHeap,
        mut visitor: F,
    ) where
        F: FnMut([u32; 3], Vec3, Vec3, Vec3, PickId, f64, &mut f64) -> bool,
    {
        let Some(root) = nodes.first() else {
            return;
        };
        let Some((root_d2, root_t)) =
            local_disk.classify_aabb32_local(root.min, root.max, *max_r_sq)
        else {
            return;
        };
        let uniform_pick = match tri_picks {
            BvhPickIds::Uniform(pid) => Some(*pid),
            BvhPickIds::PerPrim(_) => None,
        };
        // Small BLAS fast path: zero-heap stack DFS ordered by `(d2_lb, t_near)`.
        if nodes.len() <= 32 {
            let mut stack = [(0u32, root_d2); TRAVERSAL_STACK_CAP];
            let mut sp = 1usize;
            while sp > 0 {
                sp -= 1;
                let Some(&(node_idx, d2_lb)) = stack.get(sp) else {
                    break;
                };
                if d2_lb > (*max_r_sq) * (1.0 + 1e-6) + 1e-8 {
                    continue;
                }
                let Some(node) = nodes.get(node_idx as usize) else {
                    continue;
                };
                if node.count > 0 {
                    let first = node.second_or_first as usize;
                    let end = first.saturating_add(node.count as usize);
                    if let Some(tri_slice) = tris.get(first..end) {
                        for (off, &tri) in tri_slice.iter().enumerate() {
                            let [ia, ib, ic] = tri.unpack();
                            let (Some(&[ax, ay, az]), Some(&[bx, by, bz]), Some(&[cx, cy, cz])) = (
                                positions.get(ia as usize),
                                positions.get(ib as usize),
                                positions.get(ic as usize),
                            ) else {
                                continue;
                            };
                            let a = Vec3::new(f64::from(ax), f64::from(ay), f64::from(az));
                            let b = Vec3::new(f64::from(bx), f64::from(by), f64::from(bz));
                            let c = Vec3::new(f64::from(cx), f64::from(cy), f64::from(cz));
                            let pid = uniform_pick.unwrap_or_else(|| tri_picks.get(first + off));
                            if !visitor([ia, ib, ic], a, b, c, pid, 0.0, max_r_sq) {
                                return;
                            }
                        }
                    }
                } else {
                    let left_idx = node_idx.saturating_add(1);
                    let right_idx = node.second_or_first;
                    let c_left = nodes
                        .get(left_idx as usize)
                        .and_then(|n| local_disk.classify_aabb32_local(n.min, n.max, *max_r_sq));
                    let c_right = nodes
                        .get(right_idx as usize)
                        .and_then(|n| local_disk.classify_aabb32_local(n.min, n.max, *max_r_sq));
                    match (c_left, c_right) {
                        (Some((dl, tl)), Some((dr, tr))) => {
                            let left_first = dl < dr || (dl <= dr && tl <= tr);
                            let ((far_i, far_d), (near_i, near_d)) = if left_first {
                                ((right_idx, dr), (left_idx, dl))
                            } else {
                                ((left_idx, dl), (right_idx, dr))
                            };
                            if let Some(slot) = stack.get_mut(sp) {
                                *slot = (far_i, far_d);
                                sp += 1;
                            }
                            if let Some(slot) = stack.get_mut(sp) {
                                *slot = (near_i, near_d);
                                sp += 1;
                            }
                        }
                        (Some((dl, _)), None) => {
                            if let Some(slot) = stack.get_mut(sp) {
                                *slot = (left_idx, dl);
                                sp += 1;
                            }
                        }
                        (None, Some((dr, _))) => {
                            if let Some(slot) = stack.get_mut(sp) {
                                *slot = (right_idx, dr);
                                sp += 1;
                            }
                        }
                        (None, None) => {}
                    }
                }
            }
            return;
        }

        // Large BLAS best-first path: monotonically pops leaves in global `(d2_lb, t_near)` order
        // with direct register descent into the nearer child to avoid unnecessary heap round-trips,
        // terminating immediately as soon as `cur.d2_lb > *max_r_sq`.
        heap.clear();
        let mut cur = DiskHeapEntry {
            d2_lb: root_d2,
            t_near: root_t,
            index: 0,
            is_instance: false,
        };
        loop {
            if cur.d2_lb > (*max_r_sq) * (1.0 + 1e-6) + 1e-8 {
                break;
            }
            if let Some(node) = nodes.get(cur.index as usize) {
                if node.count > 0 {
                    let first = node.second_or_first as usize;
                    let end = first.saturating_add(node.count as usize);
                    if let Some(tri_slice) = tris.get(first..end) {
                        for (off, &tri) in tri_slice.iter().enumerate() {
                            let [ia, ib, ic] = tri.unpack();
                            let (Some(&[ax, ay, az]), Some(&[bx, by, bz]), Some(&[cx, cy, cz])) = (
                                positions.get(ia as usize),
                                positions.get(ib as usize),
                                positions.get(ic as usize),
                            ) else {
                                continue;
                            };
                            let a = Vec3::new(f64::from(ax), f64::from(ay), f64::from(az));
                            let b = Vec3::new(f64::from(bx), f64::from(by), f64::from(bz));
                            let c = Vec3::new(f64::from(cx), f64::from(cy), f64::from(cz));
                            let pid = uniform_pick.unwrap_or_else(|| tri_picks.get(first + off));
                            if !visitor([ia, ib, ic], a, b, c, pid, cur.d2_lb, max_r_sq) {
                                return;
                            }
                            if cur.d2_lb > (*max_r_sq) * (1.0 + 1e-6) + 1e-8 {
                                return;
                            }
                        }
                    }
                } else {
                    let left_idx = cur.index.saturating_add(1);
                    let right_idx = node.second_or_first;
                    let c_left = nodes
                        .get(left_idx as usize)
                        .and_then(|n| local_disk.classify_aabb32_local(n.min, n.max, *max_r_sq));
                    let c_right = nodes
                        .get(right_idx as usize)
                        .and_then(|n| local_disk.classify_aabb32_local(n.min, n.max, *max_r_sq));
                    let next_child = match (c_left, c_right) {
                        (Some((dl, tl)), Some((dr, tr))) => {
                            let left_entry = DiskHeapEntry {
                                d2_lb: dl,
                                t_near: tl,
                                index: left_idx,
                                is_instance: false,
                            };
                            let right_entry = DiskHeapEntry {
                                d2_lb: dr,
                                t_near: tr,
                                index: right_idx,
                                is_instance: false,
                            };
                            if left_entry.is_closer_than(&right_entry) {
                                heap.push(right_entry);
                                Some(left_entry)
                            } else {
                                heap.push(left_entry);
                                Some(right_entry)
                            }
                        }
                        (Some((dl, tl)), None) => Some(DiskHeapEntry {
                            d2_lb: dl,
                            t_near: tl,
                            index: left_idx,
                            is_instance: false,
                        }),
                        (None, Some((dr, tr))) => Some(DiskHeapEntry {
                            d2_lb: dr,
                            t_near: tr,
                            index: right_idx,
                            is_instance: false,
                        }),
                        (None, None) => None,
                    };
                    if let Some(cand) = next_child {
                        if !heap.peek_is_closer_than(&cand) {
                            cur = cand;
                            continue;
                        }
                        heap.push(cand);
                    }
                }
            }
            let Some(next) = heap.pop() else {
                break;
            };
            cur = next;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_edges_f32_disk<I: EdgeIdx, F>(
        nodes: &[BvhNode32],
        positions: &[[f32; 3]],
        edges: &[I],
        edge_picks: &BvhPickIds,
        local_disk: &PickDisk,
        max_r_sq: &mut f64,
        heap: &mut DiskHeap,
        mut visitor: F,
    ) where
        F: FnMut([u32; 2], Vec3, Vec3, PickId, f64, &mut f64) -> bool,
    {
        let Some(root) = nodes.first() else {
            return;
        };
        let Some((root_d2, root_t)) =
            local_disk.classify_aabb32_local(root.min, root.max, *max_r_sq)
        else {
            return;
        };
        let uniform_pick = match edge_picks {
            BvhPickIds::Uniform(pid) => Some(*pid),
            BvhPickIds::PerPrim(_) => None,
        };
        if nodes.len() <= 32 {
            let mut stack = [(0u32, root_d2); TRAVERSAL_STACK_CAP];
            let mut sp = 1usize;
            while sp > 0 {
                sp -= 1;
                let Some(&(node_idx, d2_lb)) = stack.get(sp) else {
                    break;
                };
                if d2_lb > (*max_r_sq) * (1.0 + 1e-6) + 1e-8 {
                    continue;
                }
                let Some(node) = nodes.get(node_idx as usize) else {
                    continue;
                };
                if node.count > 0 {
                    let first = node.second_or_first as usize;
                    let end = first.saturating_add(node.count as usize);
                    if let Some(edge_slice) = edges.get(first..end) {
                        for (off, &edge) in edge_slice.iter().enumerate() {
                            let [ia, ib] = edge.unpack();
                            let (Some(&[ax, ay, az]), Some(&[bx, by, bz])) =
                                (positions.get(ia as usize), positions.get(ib as usize))
                            else {
                                continue;
                            };
                            let a = Vec3::new(f64::from(ax), f64::from(ay), f64::from(az));
                            let b = Vec3::new(f64::from(bx), f64::from(by), f64::from(bz));
                            let pid = uniform_pick.unwrap_or_else(|| edge_picks.get(first + off));
                            if !visitor([ia, ib], a, b, pid, 0.0, max_r_sq) {
                                return;
                            }
                        }
                    }
                } else {
                    let left_idx = node_idx.saturating_add(1);
                    let right_idx = node.second_or_first;
                    let c_left = nodes
                        .get(left_idx as usize)
                        .and_then(|n| local_disk.classify_aabb32_local(n.min, n.max, *max_r_sq));
                    let c_right = nodes
                        .get(right_idx as usize)
                        .and_then(|n| local_disk.classify_aabb32_local(n.min, n.max, *max_r_sq));
                    match (c_left, c_right) {
                        (Some((dl, tl)), Some((dr, tr))) => {
                            let left_first = dl < dr || (dl <= dr && tl <= tr);
                            let ((far_i, far_d), (near_i, near_d)) = if left_first {
                                ((right_idx, dr), (left_idx, dl))
                            } else {
                                ((left_idx, dl), (right_idx, dr))
                            };
                            if let Some(slot) = stack.get_mut(sp) {
                                *slot = (far_i, far_d);
                                sp += 1;
                            }
                            if let Some(slot) = stack.get_mut(sp) {
                                *slot = (near_i, near_d);
                                sp += 1;
                            }
                        }
                        (Some((dl, _)), None) => {
                            if let Some(slot) = stack.get_mut(sp) {
                                *slot = (left_idx, dl);
                                sp += 1;
                            }
                        }
                        (None, Some((dr, _))) => {
                            if let Some(slot) = stack.get_mut(sp) {
                                *slot = (right_idx, dr);
                                sp += 1;
                            }
                        }
                        (None, None) => {}
                    }
                }
            }
            return;
        }

        heap.clear();
        let mut cur = DiskHeapEntry {
            d2_lb: root_d2,
            t_near: root_t,
            index: 0,
            is_instance: false,
        };
        loop {
            if cur.d2_lb > (*max_r_sq) * (1.0 + 1e-6) + 1e-8 {
                break;
            }
            if let Some(node) = nodes.get(cur.index as usize) {
                if node.count > 0 {
                    let first = node.second_or_first as usize;
                    let end = first.saturating_add(node.count as usize);
                    if let Some(edge_slice) = edges.get(first..end) {
                        for (off, &edge) in edge_slice.iter().enumerate() {
                            let [ia, ib] = edge.unpack();
                            let (Some(&[ax, ay, az]), Some(&[bx, by, bz])) =
                                (positions.get(ia as usize), positions.get(ib as usize))
                            else {
                                continue;
                            };
                            let a = Vec3::new(f64::from(ax), f64::from(ay), f64::from(az));
                            let b = Vec3::new(f64::from(bx), f64::from(by), f64::from(bz));
                            let pid = uniform_pick.unwrap_or_else(|| edge_picks.get(first + off));
                            if !visitor([ia, ib], a, b, pid, cur.d2_lb, max_r_sq) {
                                return;
                            }
                            if cur.d2_lb > (*max_r_sq) * (1.0 + 1e-6) + 1e-8 {
                                return;
                            }
                        }
                    }
                } else {
                    let left_idx = cur.index.saturating_add(1);
                    let right_idx = node.second_or_first;
                    let c_left = nodes
                        .get(left_idx as usize)
                        .and_then(|n| local_disk.classify_aabb32_local(n.min, n.max, *max_r_sq));
                    let c_right = nodes
                        .get(right_idx as usize)
                        .and_then(|n| local_disk.classify_aabb32_local(n.min, n.max, *max_r_sq));
                    let next_child = match (c_left, c_right) {
                        (Some((dl, tl)), Some((dr, tr))) => {
                            let left_entry = DiskHeapEntry {
                                d2_lb: dl,
                                t_near: tl,
                                index: left_idx,
                                is_instance: false,
                            };
                            let right_entry = DiskHeapEntry {
                                d2_lb: dr,
                                t_near: tr,
                                index: right_idx,
                                is_instance: false,
                            };
                            if left_entry.is_closer_than(&right_entry) {
                                heap.push(right_entry);
                                Some(left_entry)
                            } else {
                                heap.push(left_entry);
                                Some(right_entry)
                            }
                        }
                        (Some((dl, tl)), None) => Some(DiskHeapEntry {
                            d2_lb: dl,
                            t_near: tl,
                            index: left_idx,
                            is_instance: false,
                        }),
                        (None, Some((dr, tr))) => Some(DiskHeapEntry {
                            d2_lb: dr,
                            t_near: tr,
                            index: right_idx,
                            is_instance: false,
                        }),
                        (None, None) => None,
                    };
                    if let Some(cand) = next_child {
                        if !heap.peek_is_closer_than(&cand) {
                            cur = cand;
                            continue;
                        }
                        heap.push(cand);
                    }
                }
            }
            let Some(next) = heap.pop() else {
                break;
            };
            cur = next;
        }
    }

    /// Visits indexed triangles overlapping `world_disk` within squared pixel radius `*max_r_sq`
    /// in center-out `(d2_lb, t_near)` order, allowing `visitor` to shrink `*max_r_sq` dynamically
    /// or return `false` to stop immediately.
    pub fn visit_triangles_indexed_in_disk_transformed<F>(
        &self,
        world_disk: &PickDisk,
        transform: &RigidTransform3,
        max_r_sq: &mut f64,
        heap: &mut DiskHeap,
        mut visitor: F,
    ) where
        F: FnMut([u32; 3], Vec3, Vec3, Vec3, PickId, f64, &mut f64) -> bool,
    {
        if self.nodes.is_empty() || !transform.is_finite() {
            return;
        }
        let local_disk = world_disk.transformed_to_local(transform);
        if let (BvhNodes::F32(nodes), BvhPositions::F32(positions)) = (&self.nodes, &self.positions)
        {
            match &self.tri_indices {
                BvhTriIndices::U16(tris) => Self::visit_tris_f32_disk(
                    nodes,
                    positions,
                    tris,
                    &self.tri_picks,
                    &local_disk,
                    max_r_sq,
                    heap,
                    visitor,
                ),
                BvhTriIndices::U32(tris) => Self::visit_tris_f32_disk(
                    nodes,
                    positions,
                    tris,
                    &self.tri_picks,
                    &local_disk,
                    max_r_sq,
                    heap,
                    visitor,
                ),
            }
            return;
        }
        let Some(root_bounds) = self.nodes.first_bounds() else {
            return;
        };
        let Some((root_d2, root_t)) = local_disk.classify_bounds_local(root_bounds, *max_r_sq)
        else {
            return;
        };
        heap.clear();
        heap.push(DiskHeapEntry {
            d2_lb: root_d2,
            t_near: root_t,
            index: 0,
            is_instance: false,
        });
        while let Some(top) = heap.pop() {
            if top.d2_lb > (*max_r_sq) * (1.0 + 1e-6) + 1e-8 {
                break;
            }
            let Some((_, second_or_first, count)) = self.nodes.get_node(top.index as usize) else {
                continue;
            };
            if count > 0 {
                let first = second_or_first as usize;
                let end = first.saturating_add(count as usize);
                for slot in first..end {
                    let Some((verts, a, b, c)) = self.tri_verts(slot) else {
                        continue;
                    };
                    if !visitor(
                        verts,
                        a,
                        b,
                        c,
                        self.tri_picks.get(slot),
                        top.d2_lb,
                        max_r_sq,
                    ) {
                        return;
                    }
                    if top.d2_lb > (*max_r_sq) * (1.0 + 1e-6) + 1e-8 {
                        return;
                    }
                }
            } else {
                let left_idx = top.index.saturating_add(1);
                let right_idx = second_or_first;
                if let Some((dl, tl)) = self
                    .nodes
                    .get_node(left_idx as usize)
                    .and_then(|(b, _, _)| local_disk.classify_bounds_local(b, *max_r_sq))
                {
                    heap.push(DiskHeapEntry {
                        d2_lb: dl,
                        t_near: tl,
                        index: left_idx,
                        is_instance: false,
                    });
                }
                if let Some((dr, tr)) = self
                    .nodes
                    .get_node(right_idx as usize)
                    .and_then(|(b, _, _)| local_disk.classify_bounds_local(b, *max_r_sq))
                {
                    heap.push(DiskHeapEntry {
                        d2_lb: dr,
                        t_near: tr,
                        index: right_idx,
                        is_instance: false,
                    });
                }
            }
        }
    }

    /// Visits indexed CAD edges overlapping `world_disk` within squared pixel radius `*max_r_sq`
    /// in center-out `(d2_lb, t_near)` order, allowing `visitor` to shrink `*max_r_sq` dynamically
    /// or return `false` to stop immediately.
    pub fn visit_edges_indexed_in_disk_transformed<F>(
        &self,
        world_disk: &PickDisk,
        transform: &RigidTransform3,
        max_r_sq: &mut f64,
        heap: &mut DiskHeap,
        mut visitor: F,
    ) where
        F: FnMut([u32; 2], Vec3, Vec3, PickId, f64, &mut f64) -> bool,
    {
        if self.edge_nodes.is_empty() || !transform.is_finite() {
            return;
        }
        let local_disk = world_disk.transformed_to_local(transform);
        if let (BvhNodes::F32(nodes), BvhPositions::F32(positions)) =
            (&self.edge_nodes, &self.positions)
        {
            match &self.edge_indices {
                BvhEdgeIndices::U16(edges) => Self::visit_edges_f32_disk(
                    nodes,
                    positions,
                    edges,
                    &self.edge_picks,
                    &local_disk,
                    max_r_sq,
                    heap,
                    visitor,
                ),
                BvhEdgeIndices::U32(edges) => Self::visit_edges_f32_disk(
                    nodes,
                    positions,
                    edges,
                    &self.edge_picks,
                    &local_disk,
                    max_r_sq,
                    heap,
                    visitor,
                ),
            }
            return;
        }
        let Some(root_bounds) = self.edge_nodes.first_bounds() else {
            return;
        };
        let Some((root_d2, root_t)) = local_disk.classify_bounds_local(root_bounds, *max_r_sq)
        else {
            return;
        };
        heap.clear();
        heap.push(DiskHeapEntry {
            d2_lb: root_d2,
            t_near: root_t,
            index: 0,
            is_instance: false,
        });
        while let Some(top) = heap.pop() {
            if top.d2_lb > (*max_r_sq) * (1.0 + 1e-6) + 1e-8 {
                break;
            }
            let Some((_, second_or_first, count)) = self.edge_nodes.get_node(top.index as usize)
            else {
                continue;
            };
            if count > 0 {
                let first = second_or_first as usize;
                let end = first.saturating_add(count as usize);
                for slot in first..end {
                    let Some((verts, a, b)) = self.edge_verts(slot) else {
                        continue;
                    };
                    if !visitor(verts, a, b, self.edge_picks.get(slot), top.d2_lb, max_r_sq) {
                        return;
                    }
                    if top.d2_lb > (*max_r_sq) * (1.0 + 1e-6) + 1e-8 {
                        return;
                    }
                }
            } else {
                let left_idx = top.index.saturating_add(1);
                let right_idx = second_or_first;
                if let Some((dl, tl)) = self
                    .edge_nodes
                    .get_node(left_idx as usize)
                    .and_then(|(b, _, _)| local_disk.classify_bounds_local(b, *max_r_sq))
                {
                    heap.push(DiskHeapEntry {
                        d2_lb: dl,
                        t_near: tl,
                        index: left_idx,
                        is_instance: false,
                    });
                }
                if let Some((dr, tr)) = self
                    .edge_nodes
                    .get_node(right_idx as usize)
                    .and_then(|(b, _, _)| local_disk.classify_bounds_local(b, *max_r_sq))
                {
                    heap.push(DiskHeapEntry {
                        d2_lb: dr,
                        t_near: tr,
                        index: right_idx,
                        is_instance: false,
                    });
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
        visitor: F,
    ) where
        F: FnMut(&BvhTriangle, &mut PickFrustum) -> bool,
    {
        self.visit_triangles_in_frustum_dynamic_placed(
            world_frustum,
            &RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: origin,
            },
            visitor,
        )
    }

    /// Same as [`Self::visit_triangles_in_frustum_dynamic`], with the BLAS placed by a rigid `transform` instead of
    /// a translation.
    pub fn visit_triangles_in_frustum_dynamic_transformed<F>(
        &self,
        world_frustum: &mut PickFrustum,
        transform: &RigidTransform3,
        visitor: F,
    ) where
        F: FnMut(&BvhTriangle, &mut PickFrustum) -> bool,
    {
        self.visit_triangles_in_frustum_dynamic_placed(world_frustum, transform, visitor)
    }

    fn visit_triangles_in_frustum_dynamic_placed<F>(
        &self,
        world_frustum: &mut PickFrustum,
        place: &RigidTransform3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhTriangle, &mut PickFrustum) -> bool,
    {
        if self.nodes.is_empty() || !place.is_finite() {
            return;
        }
        let mut local_frustum = world_frustum.transformed_to_local(place);
        let mut local_gen = world_frustum.generation();
        let Some(root_bounds) = self.nodes.first_bounds() else {
            return;
        };
        let Some((_, root_inside)) = local_frustum.classify_bounds_local(root_bounds) else {
            return;
        };
        let mut stack = [(0u32, local_gen, root_inside); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, pushed_gen, mut fully_inside)) = stack.get(sp) else {
                break;
            };
            let Some((node_bounds, second_or_first, count)) =
                self.nodes.get_node(node_idx as usize)
            else {
                continue;
            };
            if pushed_gen != local_gen {
                let Some((_, ins)) = local_frustum.classify_bounds_local(node_bounds) else {
                    continue;
                };
                fully_inside = ins;
            }
            if count > 0 {
                let first = second_or_first as usize;
                let end = first.saturating_add(count as usize);
                for slot in first..end {
                    let Some(tri) = self.triangle(slot) else {
                        continue;
                    };
                    let keep = visitor(&tri, world_frustum);
                    if world_frustum.generation() != local_gen {
                        local_frustum = world_frustum.transformed_to_local(place);
                        local_gen = world_frustum.generation();
                    }
                    if !keep {
                        return;
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = second_or_first;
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
                    .get_node(left_idx as usize)
                    .and_then(|(b, _, _)| local_frustum.classify_bounds_local(b));
                let t_right = self
                    .nodes
                    .get_node(right_idx as usize)
                    .and_then(|(b, _, _)| local_frustum.classify_bounds_local(b));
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

    /// Same as [`Self::visit_triangles_in_frustum_while`], with the BLAS placed by a rigid
    /// `transform`.
    pub fn visit_triangles_in_frustum_while_transformed<F>(
        &self,
        world_frustum: &PickFrustum,
        transform: &RigidTransform3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhTriangle) -> bool,
    {
        let mut f = *world_frustum;
        self.visit_triangles_in_frustum_dynamic_transformed(&mut f, transform, |tri, _| {
            visitor(tri)
        });
    }

    /// Visits CAD edges whose bounding box intersects `world_frustum` in front-to-back child
    /// order, allowing `visitor` to tighten `world_frustum` dynamically during traversal and
    /// stopping immediately when `visitor` returns `false`.
    pub fn visit_edges_in_frustum_dynamic<F>(
        &self,
        world_frustum: &mut PickFrustum,
        origin: Vec3,
        visitor: F,
    ) where
        F: FnMut(&BvhEdge, &mut PickFrustum) -> bool,
    {
        self.visit_edges_in_frustum_dynamic_placed(
            world_frustum,
            &RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: origin,
            },
            visitor,
        )
    }

    /// Same as [`Self::visit_edges_in_frustum_dynamic`], with the BLAS placed by a rigid `transform` instead of
    /// a translation.
    pub fn visit_edges_in_frustum_dynamic_transformed<F>(
        &self,
        world_frustum: &mut PickFrustum,
        transform: &RigidTransform3,
        visitor: F,
    ) where
        F: FnMut(&BvhEdge, &mut PickFrustum) -> bool,
    {
        self.visit_edges_in_frustum_dynamic_placed(world_frustum, transform, visitor)
    }

    fn visit_edges_in_frustum_dynamic_placed<F>(
        &self,
        world_frustum: &mut PickFrustum,
        place: &RigidTransform3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhEdge, &mut PickFrustum) -> bool,
    {
        if self.edge_nodes.is_empty() || !place.is_finite() {
            return;
        }
        let mut local_frustum = world_frustum.transformed_to_local(place);
        let mut local_gen = world_frustum.generation();
        let Some(root_bounds) = self.edge_nodes.first_bounds() else {
            return;
        };
        let Some((_, root_inside)) = local_frustum.classify_bounds_local(root_bounds) else {
            return;
        };
        let mut stack = [(0u32, local_gen, root_inside); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, pushed_gen, mut fully_inside)) = stack.get(sp) else {
                break;
            };
            let Some((node_bounds, second_or_first, count)) =
                self.edge_nodes.get_node(node_idx as usize)
            else {
                continue;
            };
            if pushed_gen != local_gen {
                let Some((_, ins)) = local_frustum.classify_bounds_local(node_bounds) else {
                    continue;
                };
                fully_inside = ins;
            }
            if count > 0 {
                let first = second_or_first as usize;
                let end = first.saturating_add(count as usize);
                for slot in first..end {
                    let Some(edge) = self.edge(slot) else {
                        continue;
                    };
                    let keep = visitor(&edge, world_frustum);
                    if world_frustum.generation() != local_gen {
                        local_frustum = world_frustum.transformed_to_local(place);
                        local_gen = world_frustum.generation();
                    }
                    if !keep {
                        return;
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = second_or_first;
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
                    .edge_nodes
                    .get_node(left_idx as usize)
                    .and_then(|(b, _, _)| local_frustum.classify_bounds_local(b));
                let t_right = self
                    .edge_nodes
                    .get_node(right_idx as usize)
                    .and_then(|(b, _, _)| local_frustum.classify_bounds_local(b));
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

    /// Same as [`Self::visit_edges_in_frustum_while`], with the BLAS placed by a rigid
    /// `transform`.
    pub fn visit_edges_in_frustum_while_transformed<F>(
        &self,
        world_frustum: &PickFrustum,
        transform: &RigidTransform3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhEdge) -> bool,
    {
        let mut f = *world_frustum;
        self.visit_edges_in_frustum_dynamic_transformed(&mut f, transform, |edge, _| visitor(edge));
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

    /// Same as [`Self::visit_edges_in_cone`], with the BLAS placed by a rigid `transform`.
    pub fn visit_edges_in_cone_transformed<F>(
        &self,
        world_cone: RayCone,
        transform: &RigidTransform3,
        mut visitor: F,
    ) where
        F: FnMut(&BvhEdge),
    {
        self.visit_edges_in_cone_while_transformed(world_cone, transform, |edge| {
            visitor(edge);
            true
        });
    }

    /// Computes the area-weighted world-space centroid of all triangles sharing `pick_id` (used
    /// for CAD planar face-center snapping).
    #[must_use]
    pub fn face_centroid(&self, pick_id: PickId, origin: Vec3) -> Option<Vec3> {
        self.face_centroid_placed(
            pick_id,
            &RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: origin,
            },
        )
    }

    /// Same as [`Self::face_centroid`], with the BLAS placed by a rigid `transform` instead of
    /// a translation.
    #[must_use]
    pub fn face_centroid_transformed(
        &self,
        pick_id: PickId,
        transform: &RigidTransform3,
    ) -> Option<Vec3> {
        self.face_centroid_placed(pick_id, transform)
    }

    fn face_centroid_placed(&self, pick_id: PickId, place: &RigidTransform3) -> Option<Vec3> {
        if !place.is_finite() || pick_id.is_none() {
            return None;
        }
        if let Some(uniform_pid) = self.single_pick_id {
            if uniform_pid != pick_id {
                return None;
            }
            let cached = *self.single_pick_centroid.get_or_init(|| {
                let mut weighted = Vec3::ZERO;
                let mut area_sum = 0.0_f64;
                for slot in 0..self.tri_indices.len() {
                    if let Some((_, a, b, c)) = self.tri_verts(slot) {
                        let area = (b - a).cross(c - a).length() * 0.5;
                        if area.is_finite() && area > 1e-18 {
                            weighted += ((a + b + c) * (1.0 / 3.0)) * area;
                            area_sum += area;
                        }
                    }
                }
                (area_sum > 1e-18).then_some(weighted / area_sum)
            });
            return cached.map(|local_centroid| place.transform_point(local_centroid));
        }
        let mut weighted = Vec3::ZERO;
        let mut area_sum = 0.0_f64;
        for slot in 0..self.tri_indices.len() {
            if self.tri_picks.get(slot) == pick_id
                && let Some((_, a, b, c)) = self.tri_verts(slot)
            {
                let area = (b - a).cross(c - a).length() * 0.5;
                if area.is_finite() && area > 1e-18 {
                    weighted += ((a + b + c) * (1.0 / 3.0)) * area;
                    area_sum += area;
                }
            }
        }
        if area_sum > 1e-18 {
            Some(place.transform_point(weighted / area_sum))
        } else {
            None
        }
    }
}

// ============================================================================
// Lazy / prebuilt SceneInstance + OccluderHint + SceneBvh
// ============================================================================

type BlasBuilder = Box<dyn FnOnce() -> TriangleBvh + Send + Sync>;

struct LazyBlasInner {
    built: OnceLock<Arc<TriangleBvh>>,
    builder: Mutex<Option<BlasBuilder>>,
}

#[derive(Clone)]
enum BlasSource {
    Built(Arc<TriangleBvh>),
    Lazy {
        local_bounds: Bounds3,
        inner: Arc<LazyBlasInner>,
    },
}

impl BlasSource {
    #[inline]
    fn local_bounds(&self) -> Bounds3 {
        match self {
            Self::Built(b) => b.bounds(),
            Self::Lazy {
                local_bounds,
                inner,
            } => inner.built.get().map_or(*local_bounds, |b| b.bounds()),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Built(b) => b.is_empty(),
            Self::Lazy {
                local_bounds,
                inner,
            } => inner
                .built
                .get()
                .map_or_else(|| local_bounds.is_empty(), |b| b.is_empty()),
        }
    }

    #[inline]
    fn is_built(&self) -> bool {
        match self {
            Self::Built(_) => true,
            Self::Lazy { inner, .. } => inner.built.get().is_some(),
        }
    }

    #[inline]
    fn get_or_build(&self) -> &TriangleBvh {
        match self {
            Self::Built(b) => b,
            Self::Lazy { inner, .. } => {
                if let Some(b) = inner.built.get() {
                    return b;
                }
                inner.built.get_or_init(|| {
                    let built = inner
                        .builder
                        .lock()
                        .ok()
                        .and_then(|mut g| g.take())
                        .map_or_else(TriangleBvh::default, |f| f());
                    Arc::new(built)
                })
            }
        }
    }

    fn materialize_arc(&mut self) {
        if let Self::Lazy { inner, .. } = self {
            let arc = Arc::clone(inner.built.get_or_init(|| {
                let built = inner
                    .builder
                    .lock()
                    .ok()
                    .and_then(|mut g| g.take())
                    .map_or_else(TriangleBvh::default, |f| f());
                Arc::new(built)
            }));
            *self = Self::Built(arc);
        }
    }
}

/// One positioned, toggleable [`TriangleBvh`] instance registered inside a [`SceneBvh`].
///
/// Supports both prebuilt [`Arc<TriangleBvh>`] instances and lazy on-demand builders that
/// materialize only when a query intersects this instance's world bounding box.
#[derive(Clone)]
pub struct SceneInstance {
    /// Application or chunk slot identifier returned in [`RayHit::instance_id`].
    pub instance_id: u32,
    /// World-space `f64` origin added to the BLAS local coordinates.
    pub origin: Vec3,
    /// Whether this instance participates in raycast and snap queries.
    pub visible: bool,
    /// Rotation applied to BLAS local coordinates before [`Self::origin`] is added
    /// ([`Quat::IDENTITY`] unless set with [`SceneBvh::set_transform`]).
    pub rotation: Quat,
    /// Whether query clip planes apply to this instance (`true` unless set with
    /// [`SceneBvh::set_clipped`]). Unclipped instances (gizmos, datums, a section's own handle)
    /// are hit on both sides of every plane.
    pub clipped: bool,
    blas: BlasSource,
}

impl std::fmt::Debug for SceneInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneInstance")
            .field("instance_id", &self.instance_id)
            .field("origin", &self.origin)
            .field("visible", &self.visible)
            .field("rotation", &self.rotation)
            .field("clipped", &self.clipped)
            .field("blas_built", &self.blas.is_built())
            .field("local_bounds", &self.blas.local_bounds())
            .finish()
    }
}

impl SceneInstance {
    /// The clip planes that apply to this instance: `planes`, or none when it is unclipped.
    #[inline]
    #[must_use]
    pub fn clip_planes<'a>(&self, planes: &'a [Plane]) -> &'a [Plane] {
        if self.clipped { planes } else { &[] }
    }

    /// Local-space bounding box of this instance (never triggers lazy BLAS construction).
    #[must_use]
    pub fn local_bounds(&self) -> Bounds3 {
        self.blas.local_bounds()
    }

    /// World-space axis-aligned bounding box of this instance (never triggers lazy BLAS
    /// construction).
    #[must_use]
    pub fn world_bounds(&self) -> Bounds3 {
        let local = self.blas.local_bounds();
        if local.is_empty() || !self.origin.is_finite() {
            Bounds3::EMPTY
        } else if self.rotation != Quat::IDENTITY {
            self.transform().transform_bounds(local)
        } else {
            Bounds3 {
                min: self.origin + local.min,
                max: self.origin + local.max,
            }
        }
    }

    /// Rigid placement of this instance (`rotation`, then translation by `origin`).
    #[inline]
    #[must_use]
    pub fn transform(&self) -> RigidTransform3 {
        RigidTransform3 {
            rotation: self.rotation,
            translation: self.origin,
        }
    }

    /// Maps a BLAS-local point (for example [`TriangleBvh::vertex`]) to world space.
    #[inline]
    #[must_use]
    pub fn to_world(&self, local: Vec3) -> Vec3 {
        self.transform().transform_point(local)
    }

    /// Returns whether this instance's bottom-level [`TriangleBvh`] has already been built.
    #[must_use]
    pub fn is_blas_built(&self) -> bool {
        self.blas.is_built()
    }

    /// Returns a reference to this instance's [`TriangleBvh`], building it lazily on first access
    /// if registered via [`SceneBvh::set_lazy_instance`].
    #[inline]
    #[must_use]
    pub fn blas(&self) -> &TriangleBvh {
        self.blas.get_or_build()
    }
}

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
        if max_t.is_nan() || max_t < 0.0 {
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

    /// Move-to-front variant of [`Self::test_cached_triangles`], promoting the hitting occluder to
    /// slot `0` so coherent queries behind the same front surface resolve on the very first check.
    #[inline]
    #[must_use]
    pub fn test_cached_triangles_mut(
        &mut self,
        ray: Ray,
        clip_planes: &[Plane],
        max_t: f64,
    ) -> bool {
        if max_t.is_nan() || max_t < 0.0 {
            return false;
        }
        let mut hit_idx = None;
        if let Some(cached) = self.tris.get(..self.tri_len) {
            for (idx, &[a, b, c]) in cached.iter().enumerate() {
                if let Some((t, _, _, _)) = intersect_triangle_f64(ray, a, b, c, max_t)
                    && (clip_planes.is_empty() || point_passes_clip_planes(ray.at(t), clip_planes))
                {
                    hit_idx = Some(idx);
                    break;
                }
            }
        }
        if let Some(idx) = hit_idx {
            if idx > 0 {
                self.tris.swap(0, idx);
            }
            return true;
        }
        false
    }
}

/// Two-level `f64` scene BVH (TLAS over positioned [`TriangleBvh`] instances).
///
/// Rebuilds the lightweight TLAS lazily on the first query after any instance insert, removal,
/// move or visibility change. Supports both prebuilt and lazy per-chunk BLAS construction.
#[derive(Debug, Clone, Default)]
pub struct SceneBvh {
    instances: Vec<Option<SceneInstance>>,
    tlas_nodes: Vec<BvhNode>,
    tlas_order: Vec<u32>,
    tlas_inst_bounds: Vec<Bounds3>,
    tlas_dirty: bool,
    unclipped_instances: usize,
}

impl SceneBvh {
    /// Creates an empty two-level scene BVH.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a prebuilt instance stored at `slot` (`instance_id == slot as u32`).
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
            if let Some(prev) = entry
                && !prev.clipped
            {
                self.unclipped_instances = self.unclipped_instances.saturating_sub(1);
            }
            *entry = Some(SceneInstance {
                instance_id: slot as u32,
                origin: if origin.is_finite() {
                    origin
                } else {
                    Vec3::ZERO
                },
                visible,
                rotation: Quat::IDENTITY,
                clipped: true,
                blas: BlasSource::Built(blas),
            });
        }
        self.tlas_dirty = true;
    }

    /// Inserts or replaces a lazy instance stored at `slot` (`instance_id == slot as u32`).
    ///
    /// The TLAS immediately indexes `origin + local_bounds` without running `builder`. `builder`
    /// executes at most once — on the first ray/cone/frustum query touching this instance's world
    /// AABB, or when [`Self::warmup_blas_budget`] / [`Self::build_all_blas`] is called — and is
    /// dropped immediately afterward to release captured source buffers.
    pub fn set_lazy_instance<F>(
        &mut self,
        slot: usize,
        origin: Vec3,
        visible: bool,
        local_bounds: Bounds3,
        builder: F,
    ) where
        F: FnOnce() -> TriangleBvh + Send + Sync + 'static,
    {
        if slot >= self.instances.len() {
            self.instances.resize_with(slot + 1, || None);
        }
        if let Some(entry) = self.instances.get_mut(slot) {
            if let Some(prev) = entry
                && !prev.clipped
            {
                self.unclipped_instances = self.unclipped_instances.saturating_sub(1);
            }
            *entry = Some(SceneInstance {
                instance_id: slot as u32,
                origin: if origin.is_finite() {
                    origin
                } else {
                    Vec3::ZERO
                },
                visible,
                rotation: Quat::IDENTITY,
                clipped: true,
                blas: BlasSource::Lazy {
                    local_bounds,
                    inner: Arc::new(LazyBlasInner {
                        built: OnceLock::new(),
                        builder: Mutex::new(Some(Box::new(builder))),
                    }),
                },
            });
        }
        self.tlas_dirty = true;
    }

    /// Removes the instance at `slot`.
    pub fn remove_instance(&mut self, slot: usize) {
        if let Some(entry) = self.instances.get_mut(slot)
            && let Some(prev) = entry.take()
        {
            if !prev.clipped {
                self.unclipped_instances = self.unclipped_instances.saturating_sub(1);
            }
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

    /// Updates the rigid placement of `slot` (rotation and `f64` origin) without rebuilding its
    /// triangle BLAS. Non-finite transforms are ignored.
    pub fn set_transform(&mut self, slot: usize, transform: RigidTransform3) {
        if !transform.is_finite() {
            return;
        }
        let transform = RigidTransform3::new(transform.rotation, transform.translation);
        if let Some(Some(inst)) = self.instances.get_mut(slot)
            && (inst.origin != transform.translation || inst.rotation != transform.rotation)
        {
            inst.origin = transform.translation;
            inst.rotation = transform.rotation;
            self.tlas_dirty = true;
        }
    }

    /// Sets whether query clip planes apply to `slot` (see [`SceneInstance::clipped`]).
    pub fn set_clipped(&mut self, slot: usize, clipped: bool) {
        if let Some(Some(inst)) = self.instances.get_mut(slot)
            && inst.clipped != clipped
        {
            inst.clipped = clipped;
            if clipped {
                self.unclipped_instances = self.unclipped_instances.saturating_sub(1);
            } else {
                self.unclipped_instances = self.unclipped_instances.saturating_add(1);
            }
        }
    }

    /// Returns `true` if any active instance is marked unclipped via [`Self::set_clipped`].
    ///
    /// When `false`, section clip planes apply uniformly to every instance and may safely be
    /// folded directly into top-level TLAS [`PickFrustum`] pruning.
    #[inline]
    #[must_use]
    pub const fn has_unclipped_instances(&self) -> bool {
        self.unclipped_instances > 0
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
        self.unclipped_instances = 0;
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

    /// Number of visible instances indexed in the built TLAS (caller must have called
    /// [`Self::ensure_built`]).
    #[inline]
    #[must_use]
    pub fn tlas_instance_count(&self) -> usize {
        self.tlas_order.len()
    }

    /// Number of active instances whose bottom-level [`TriangleBvh`] is already built.
    #[must_use]
    pub fn built_blas_count(&self) -> usize {
        self.instances
            .iter()
            .flatten()
            .filter(|inst| inst.is_blas_built())
            .count()
    }

    /// Number of active instances still waiting for lazy BLAS construction.
    #[must_use]
    pub fn pending_blas_count(&self) -> usize {
        self.instances
            .iter()
            .flatten()
            .filter(|inst| !inst.is_blas_built())
            .count()
    }

    /// Builds up to `max_chunks` pending lazy BLASes (useful for budgeted background warmup),
    /// returning the number of BLASes built in this call.
    pub fn warmup_blas_budget(&mut self, max_chunks: usize) -> usize {
        if max_chunks == 0 {
            return 0;
        }
        let mut built = 0usize;
        for inst in self.instances.iter_mut().flatten() {
            if !inst.is_blas_built() {
                inst.blas.materialize_arc();
                built += 1;
                if built >= max_chunks {
                    break;
                }
            }
        }
        built
    }

    /// Eagerly builds all pending lazy BLASes and builds the TLAS.
    ///
    /// When `feature = "threaded"` is enabled on native targets, pending BLASes are built in
    /// parallel using panic-safe `std::thread::Builder::spawn_scoped` with atomic work stealing
    /// and automatic sequential fallback.
    pub fn build_all_blas(&mut self) {
        #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
        {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let mut pending: Vec<&SceneInstance> = self
                .instances
                .iter()
                .flatten()
                .filter(|inst| !inst.is_blas_built())
                .collect();
            let workers = std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .min(pending.len());
            if pending.len() >= 4 && workers > 1 {
                // Process largest bounding volumes first so heavy parts start immediately rather
                // than stalling the tail of the parallel build.
                pending.sort_unstable_by(|a, b| {
                    b.local_bounds()
                        .surface_area()
                        .total_cmp(&a.local_bounds().surface_area())
                });
                let next_idx = AtomicUsize::new(0);
                let run_worker = || {
                    struct ParallelGuard(bool);
                    impl Drop for ParallelGuard {
                        fn drop(&mut self) {
                            IN_PARALLEL_BLAS_BUILD.with(|c| c.set(self.0));
                        }
                    }
                    let prev = IN_PARALLEL_BLAS_BUILD.with(|c| {
                        let p = c.get();
                        c.set(true);
                        p
                    });
                    let _guard = ParallelGuard(prev);
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        let Some(&inst) = pending.get(idx) else {
                            break;
                        };
                        let _ = inst.blas();
                    }
                };
                std::thread::scope(|scope| {
                    for _ in 1..workers {
                        let _ = std::thread::Builder::new().spawn_scoped(scope, run_worker);
                    }
                    run_worker();
                });
            }
        }
        for inst in self.instances.iter_mut().flatten() {
            inst.blas.materialize_arc();
        }
        self.ensure_built();
    }

    /// Exact heap + struct memory footprint in bytes of the TLAS and all currently built BLASes
    /// (deduplicating shared `Arc<TriangleBvh>` allocations by pointer).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut seen = HashMap::with_hasher(FastBuildHasher);
        let mut total = std::mem::size_of::<Self>()
            .saturating_add(
                self.instances
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Option<SceneInstance>>()),
            )
            .saturating_add(
                self.tlas_nodes
                    .capacity()
                    .saturating_mul(std::mem::size_of::<BvhNode>()),
            )
            .saturating_add(
                self.tlas_order
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.tlas_inst_bounds
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Bounds3>()),
            );
        for inst in self.instances.iter().flatten() {
            if let BlasSource::Built(arc) = &inst.blas {
                let ptr = Arc::as_ptr(arc) as usize;
                if seen.insert(ptr, ()).is_none() {
                    total = total.saturating_add(arc.memory_bytes());
                }
            }
        }
        total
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

    /// Rebuilds the top-level acceleration structure if any instance changed (does not trigger
    /// lazy BLAS construction).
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
        let (nodes, order) = build_flat_bvh_64(prims, TLAS_LEAF_MAX_PRIMS);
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
    /// [`Self::ensure_built`] and already checked [`OccluderHint::test_cached_triangles_mut`]),
    /// skipping redundant cached-triangle re-tests. Accepts `max_t = f64::INFINITY`.
    #[must_use]
    pub fn raycast_any_uncached_built(
        &self,
        ray: Ray,
        clip_planes: &[Plane],
        max_t: f64,
        hint: &mut OccluderHint,
    ) -> bool {
        if max_t.is_nan() || max_t < 0.0 || self.tlas_nodes.is_empty() {
            return false;
        }
        let slab = RaySlab::new(ray.origin, ray.direction);
        let hinted = hint.slot;
        if let Some(slot) = hinted
            && let Some(Some(inst)) = self.instances.get(slot)
            && inst.visible
            && slab.intersect_bounds3(inst.world_bounds(), max_t).is_some()
            && let Some(tri) = inst.blas().raycast_any_tri_transformed(
                ray,
                &inst.transform(),
                inst.clip_planes(clip_planes),
                max_t,
            )
        {
            // Unclipped occluders are not cached: cached triangles are tested against the planes.
            if inst.clipped {
                hint.push_triangle(tri);
            }
            return true;
        }
        let Some(root) = self.tlas_nodes.first() else {
            return false;
        };
        if slab.intersect_bounds3(root.bounds, max_t).is_none() {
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
                        if hinted == Some(slot_usize) || slab.intersect_bounds3(b, max_t).is_none()
                        {
                            continue;
                        }
                        let Some(Some(inst)) = self.instances.get(slot_usize) else {
                            continue;
                        };
                        if !inst.visible {
                            continue;
                        }
                        if let Some(tri) = inst.blas().raycast_any_tri_transformed(
                            ray,
                            &inst.transform(),
                            inst.clip_planes(clip_planes),
                            max_t,
                        ) {
                            hint.slot = Some(slot_usize);
                            // Cached triangles are tested against the planes: unclipped ones are
                            // found again by traversal instead.
                            if inst.clipped {
                                hint.push_triangle(tri);
                            }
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
                    .and_then(|n| slab.intersect_bounds3(n.bounds, max_t));
                let hit_r = self
                    .tlas_nodes
                    .get(right_idx as usize)
                    .and_then(|n| slab.intersect_bounds3(n.bounds, max_t));
                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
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

    /// Read-only occlusion test on an already-built TLAS (caller must have called
    /// [`Self::ensure_built`]), allowing simultaneous traversal and occlusion checks without
    /// re-borrowing `&mut self`. Accepts `max_t = f64::INFINITY`.
    #[must_use]
    pub fn raycast_any_hinted_built(
        &self,
        ray: Ray,
        clip_planes: &[Plane],
        max_t: f64,
        hint: &mut OccluderHint,
    ) -> bool {
        if max_t.is_nan() || max_t < 0.0 {
            return false;
        }
        if hint.test_cached_triangles_mut(ray, clip_planes, max_t) {
            return true;
        }
        self.raycast_any_uncached_built(ray, clip_planes, max_t, hint)
    }

    /// Returns `true` if any visible, unclipped triangle in the scene intersects `ray` within
    /// `[0, max_t]` (`f64::INFINITY` accepted), testing cached occluding triangles and the last
    /// occluding instance slot in `hint` first and updating `hint` on hit.
    #[must_use]
    pub fn raycast_any_hinted(
        &mut self,
        ray: Ray,
        clip_planes: &[Plane],
        max_t: f64,
        hint: &mut OccluderHint,
    ) -> bool {
        if max_t.is_nan() || max_t < 0.0 {
            return false;
        }
        if hint.test_cached_triangles_mut(ray, clip_planes, max_t) {
            return true;
        }
        self.ensure_built();
        self.raycast_any_uncached_built(ray, clip_planes, max_t, hint)
    }

    /// Returns the closest unclipped analytical `f64` intersection along `ray` within `[0, max_t]`
    /// (`f64::INFINITY` accepted as an unbounded ray).
    #[must_use]
    pub fn raycast(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Option<RayHit> {
        self.ensure_built();
        if self.tlas_nodes.is_empty() || max_t.is_nan() || max_t < 0.0 {
            return None;
        }
        let slab = RaySlab::new(ray.origin, ray.direction);
        let root = self.tlas_nodes.first()?;
        let mut best_t = max_t;
        let root_t = slab.intersect_bounds3(root.bounds, best_t)?;

        let mut best: Option<RayHit> = None;
        let mut stack = [(0u32, root_t); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let Some(&(node_idx, t_near)) = stack.get(sp) else {
                break;
            };
            if t_near > best_t {
                continue;
            }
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
                    let mut hits = [(0.0_f64, 0u32); TLAS_LEAF_MAX_PRIMS];
                    let mut hit_len = 0usize;
                    let mut overflow_start = None;
                    for (idx, (&slot, &b)) in slots.iter().zip(bounds_slice.iter()).enumerate() {
                        if let Some(t_inst) = slab.intersect_bounds3(b, best_t) {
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
                        for &(t_inst, slot) in active_hits.iter() {
                            if t_inst > best_t {
                                break;
                            }
                            let Some(Some(inst)) = self.instances.get(slot as usize) else {
                                continue;
                            };
                            if !inst.visible {
                                continue;
                            }
                            if let Some(hit) = inst.blas().raycast_transformed(
                                ray,
                                &inst.transform(),
                                inst.instance_id,
                                inst.clip_planes(clip_planes),
                                best_t,
                            ) {
                                best_t = hit.t;
                                best = Some(hit);
                            }
                        }
                    }
                    if let Some(start) = overflow_start
                        && let (Some(rem_slots), Some(rem_bounds)) =
                            (slots.get(start..), bounds_slice.get(start..))
                    {
                        for (&slot, &b) in rem_slots.iter().zip(rem_bounds.iter()) {
                            if slab.intersect_bounds3(b, best_t).is_none() {
                                continue;
                            }
                            let Some(Some(inst)) = self.instances.get(slot as usize) else {
                                continue;
                            };
                            if !inst.visible {
                                continue;
                            }
                            if let Some(hit) = inst.blas().raycast_transformed(
                                ray,
                                &inst.transform(),
                                inst.instance_id,
                                inst.clip_planes(clip_planes),
                                best_t,
                            ) {
                                best_t = hit.t;
                                best = Some(hit);
                            }
                        }
                    }
                }
            } else {
                let left_idx = node_idx.saturating_add(1);
                let right_idx = node.second_or_first;
                let hit_l = self
                    .tlas_nodes
                    .get(left_idx as usize)
                    .and_then(|n| slab.intersect_bounds3(n.bounds, best_t));
                let hit_r = self
                    .tlas_nodes
                    .get(right_idx as usize)
                    .and_then(|n| slab.intersect_bounds3(n.bounds, best_t));
                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
                        let ((near_i, near_t), (far_i, far_t)) = if tl <= tr {
                            ((left_idx, tl), (right_idx, tr))
                        } else {
                            ((right_idx, tr), (left_idx, tl))
                        };
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (far_i, far_t);
                            sp += 1;
                        }
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (near_i, near_t);
                            sp += 1;
                        }
                    }
                    (Some(tl), None) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (left_idx, tl);
                            sp += 1;
                        }
                    }
                    (None, Some(tr)) => {
                        if let Some(slot) = stack.get_mut(sp) {
                            *slot = (right_idx, tr);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
        best
    }

    /// Returns every unclipped intersection along `ray` within `[0, max_t]` (`f64::INFINITY`
    /// accepted), sorted front-to-back.
    #[must_use]
    pub fn raycast_all(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Vec<RayHit> {
        self.ensure_built();
        let mut hits = Vec::new();
        if self.tlas_nodes.is_empty() || max_t.is_nan() || max_t < 0.0 {
            return hits;
        }
        let orig = ray.origin;
        let dir = ray.direction;
        let inv_dir = ray_inv_dir(dir);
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
            if node
                .bounds
                .intersect_ray_precomputed(orig, dir, inv_dir, max_t)
                .is_none()
            {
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
                        if b.intersect_ray_precomputed(orig, dir, inv_dir, max_t)
                            .is_none()
                        {
                            continue;
                        }
                        let Some(Some(inst)) = self.instances.get(slot as usize) else {
                            continue;
                        };
                        if !inst.visible {
                            continue;
                        }
                        inst.blas().raycast_all_into_transformed(
                            ray,
                            &inst.transform(),
                            inst.instance_id,
                            inst.clip_planes(clip_planes),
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
                if let (Some(slots), Some(bounds_slice)) = (
                    self.tlas_order.get(first..end),
                    self.tlas_inst_bounds.get(first..end),
                ) {
                    for (&slot, &b) in slots.iter().zip(bounds_slice.iter()) {
                        if b.intersects(bounds)
                            && let Some(Some(inst)) = self.instances.get(slot as usize)
                            && inst.visible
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
                if let (Some(slots), Some(bounds_slice)) = (
                    self.tlas_order.get(first..end),
                    self.tlas_inst_bounds.get(first..end),
                ) {
                    for (&slot, &b) in slots.iter().zip(bounds_slice.iter()) {
                        if let Some(t_inst) = cone.intersects_bounds(b) {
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
                    let mut hits = [(0.0_f64, 0u32); TLAS_LEAF_MAX_PRIMS];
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
                        let leaf_gen = frustum.generation();
                        for (k, &(_, slot)) in active_hits.iter().enumerate() {
                            if let Some(Some(inst)) = self.instances.get(slot as usize)
                                && inst.visible
                            {
                                if k > 0
                                    && frustum.generation() != leaf_gen
                                    && frustum.intersects_bounds(inst.world_bounds()).is_none()
                                {
                                    continue;
                                }
                                if !visitor(inst, frustum) {
                                    return;
                                }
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

    /// Read-only best-first `(d2_lb, t_near)` circular disk traversal on an already-built TLAS
    /// (caller must have called [`Self::ensure_built`]), visiting visible instances in global
    /// center-out order and passing `(inst, inst_d2_lb, next_d2_lb, max_r_sq)` where `next_d2_lb`
    /// is a guaranteed lower bound on all remaining unvisited instances (`f64::INFINITY` when none
    /// remain). Stops immediately once `inst_d2_lb > *max_r_sq` or `visitor` returns `false`.
    pub fn visit_instances_in_disk_built<F>(
        &self,
        disk: &PickDisk,
        max_r_sq: &mut f64,
        heap: &mut DiskHeap,
        mut visitor: F,
    ) where
        F: FnMut(&SceneInstance, f64, f64, &mut f64) -> bool,
    {
        let Some(root) = self.tlas_nodes.first() else {
            return;
        };
        let Some((root_d2, root_t)) = disk.classify_bounds(root.bounds, *max_r_sq) else {
            return;
        };
        heap.clear();
        let mut cur = DiskHeapEntry {
            d2_lb: root_d2,
            t_near: root_t,
            index: 0,
            is_instance: false,
        };
        loop {
            if cur.d2_lb > (*max_r_sq) * (1.0 + 1e-6) + 1e-8 {
                break;
            }
            if cur.is_instance {
                if let Some(Some(inst)) = self.instances.get(cur.index as usize)
                    && inst.visible
                    && !visitor(inst, cur.d2_lb, heap.peek_d2_lb(), max_r_sq)
                {
                    return;
                }
            } else if let Some(node) = self.tlas_nodes.get(cur.index as usize) {
                if node.is_leaf() {
                    let first = node.second_or_first as usize;
                    let end = first.saturating_add(node.count as usize);
                    if let (Some(slots), Some(bounds_slice)) = (
                        self.tlas_order.get(first..end),
                        self.tlas_inst_bounds.get(first..end),
                    ) {
                        for (&slot, &b) in slots.iter().zip(bounds_slice.iter()) {
                            if let Some((d2_i, t_i)) = disk.classify_bounds(b, *max_r_sq) {
                                heap.push(DiskHeapEntry {
                                    d2_lb: d2_i,
                                    t_near: t_i,
                                    index: slot,
                                    is_instance: true,
                                });
                            }
                        }
                    }
                } else {
                    let left_idx = cur.index.saturating_add(1);
                    let right_idx = node.second_or_first;
                    let c_left = self
                        .tlas_nodes
                        .get(left_idx as usize)
                        .and_then(|n| disk.classify_bounds(n.bounds, *max_r_sq));
                    let c_right = self
                        .tlas_nodes
                        .get(right_idx as usize)
                        .and_then(|n| disk.classify_bounds(n.bounds, *max_r_sq));
                    let next_child = match (c_left, c_right) {
                        (Some((dl, tl)), Some((dr, tr))) => {
                            let left_entry = DiskHeapEntry {
                                d2_lb: dl,
                                t_near: tl,
                                index: left_idx,
                                is_instance: false,
                            };
                            let right_entry = DiskHeapEntry {
                                d2_lb: dr,
                                t_near: tr,
                                index: right_idx,
                                is_instance: false,
                            };
                            if left_entry.is_closer_than(&right_entry) {
                                heap.push(right_entry);
                                Some(left_entry)
                            } else {
                                heap.push(left_entry);
                                Some(right_entry)
                            }
                        }
                        (Some((dl, tl)), None) => Some(DiskHeapEntry {
                            d2_lb: dl,
                            t_near: tl,
                            index: left_idx,
                            is_instance: false,
                        }),
                        (None, Some((dr, tr))) => Some(DiskHeapEntry {
                            d2_lb: dr,
                            t_near: tr,
                            index: right_idx,
                            is_instance: false,
                        }),
                        (None, None) => None,
                    };
                    if let Some(cand) = next_child {
                        if !heap.peek_is_closer_than(&cand) {
                            cur = cand;
                            continue;
                        }
                        heap.push(cand);
                    }
                }
            }
            let Some(next) = heap.pop() else {
                break;
            };
            cur = next;
        }
    }

    /// Visits visible instances whose world AABB intersects `frustum` in front-to-back order,
    /// stopping immediately when `visitor` returns `false`.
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

    /// Reference 5-pass SAH builder (the previous single-threaded logic, verbatim) for bit-exact node
    /// equivalence tests.
    fn reference_build_node_64(
        prims: &mut [BuildPrim],
        start: usize,
        end: usize,
        depth: usize,
        leaf_max: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> u32 {
        let node_idx = nodes.len() as u32;
        let mut bounds = Bounds3::EMPTY;
        let mut centroid_bounds = Bounds3::EMPTY;
        for p in &prims[start..end] {
            bounds.include_bounds(p.bounds);
            centroid_bounds.include(p.centroid);
        }
        let count = end - start;
        nodes.push(BvhNode {
            bounds,
            second_or_first: start as u32,
            count: count as u32,
        });
        if count <= leaf_max || depth >= MAX_TREE_DEPTH {
            return node_idx;
        }
        let c_size = centroid_bounds.size();
        let max_extent = c_size.x.max(c_size.y).max(c_size.z);
        if !max_extent.is_finite() || max_extent <= 1e-12 {
            return node_idx;
        }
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
                for p in &prims[start..end] {
                    let b = ((axis_coord(p.centroid, axis) - min_c) * scale)
                        .floor()
                        .clamp(0.0, (SAH_BINS - 1) as f64) as usize;
                    bins[b].count += 1;
                    bins[b].bounds.include_bounds(p.bounds);
                }
                let mut left_area = [0.0_f64; SAH_BINS - 1];
                let mut left_count = [0u32; SAH_BINS - 1];
                let mut acc_bounds = Bounds3::EMPTY;
                let mut acc_count = 0u32;
                for i in 0..(SAH_BINS - 1) {
                    acc_count += bins[i].count;
                    acc_bounds.include_bounds(bins[i].bounds);
                    left_area[i] = acc_bounds.surface_area();
                    left_count[i] = acc_count;
                }
                let mut right_bounds = Bounds3::EMPTY;
                let mut right_count = 0u32;
                for i in (0..(SAH_BINS - 1)).rev() {
                    right_count += bins[i + 1].count;
                    right_bounds.include_bounds(bins[i + 1].bounds);
                    let lc = left_count[i];
                    if lc == 0 || right_count == 0 {
                        continue;
                    }
                    let cost = f64::from(lc) * left_area[i]
                        + f64::from(right_count) * right_bounds.surface_area();
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = axis;
                        best_split_pos = min_c + ((i + 1) as f64) * (extent / (SAH_BINS as f64));
                    }
                }
            }
        }
        let (axis, split) = if best_cost.is_finite() {
            (best_axis, best_split_pos)
        } else {
            let axis = if c_size.x >= c_size.y && c_size.x >= c_size.z {
                0
            } else if c_size.y >= c_size.z {
                1
            } else {
                2
            };
            (
                axis,
                axis_coord(centroid_bounds.min, axis) + axis_coord(c_size, axis) * 0.5,
            )
        };
        let mut i = start;
        let mut j = end;
        while i < j {
            if axis_coord(prims[i].centroid, axis) < split {
                i += 1;
            } else {
                j -= 1;
                if i < j {
                    prims.swap(i, j);
                }
            }
        }
        let split_idx = if i <= start || i >= end {
            start + count / 2
        } else {
            i
        };
        let _l = reference_build_node_64(prims, start, split_idx, depth + 1, leaf_max, nodes);
        let r = reference_build_node_64(prims, split_idx, end, depth + 1, leaf_max, nodes);
        nodes[node_idx as usize].second_or_first = r;
        nodes[node_idx as usize].count = 0;
        node_idx
    }

    #[test]
    fn single_pass_sah_produces_identical_node_sequence_as_reference() {
        let mut prims_ref = Vec::with_capacity(2048);
        for i in 0..2048u32 {
            let fx = ((i * 73) % 97) as f64 * 0.37;
            let fy = ((i * 31) % 89) as f64 * 0.41;
            let fz = ((i * 17) % 83) as f64 * 0.29;
            let min = Vec3::new(fx, fy, fz);
            let max = min + Vec3::new(0.2 + (i % 5) as f64 * 0.1, 0.3, 0.25);
            let bounds = Bounds3 { min, max };
            prims_ref.push(BuildPrim {
                bounds,
                centroid: bounds.center().unwrap(),
                index: i,
            });
        }
        let prims_new = prims_ref.clone();
        let mut ref_nodes = Vec::new();
        let len = prims_ref.len();
        reference_build_node_64(
            &mut prims_ref,
            0,
            len,
            0,
            TLAS_LEAF_MAX_PRIMS,
            &mut ref_nodes,
        );
        let ref_order: Vec<u32> = prims_ref.iter().map(|p| p.index).collect();

        let (new_nodes, new_order) = build_flat_bvh_64(prims_new, TLAS_LEAF_MAX_PRIMS);
        assert_eq!(new_nodes.len(), ref_nodes.len());
        assert_eq!(
            new_nodes, ref_nodes,
            "1-pass SAH must produce identical nodes"
        );
        assert_eq!(
            new_order, ref_order,
            "1-pass SAH must produce identical leaf order"
        );
    }

    #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
    #[test]
    fn parallel_sah_build_matches_serial_bit_for_bit() {
        let count = 20_000u32;
        let mut prims_serial = Vec::with_capacity(count as usize);
        for i in 0..count {
            let fx = ((i.wrapping_mul(2654435761) >> 16) % 500) as f32 * 0.25;
            let fy = ((i.wrapping_mul(2246822519) >> 16) % 500) as f32 * 0.25;
            let fz = ((i.wrapping_mul(3266489917) >> 16) % 200) as f32 * 0.25;
            let b = Bounds32 {
                min: [fx, fy, fz],
                max: [fx + 0.5, fy + 0.4, fz + 0.3],
            };
            prims_serial.push(BuildPrim32 {
                bounds: b,
                centroid: [fx + 0.25, fy + 0.2, fz + 0.15],
                index: i,
            });
        }
        let mut prims_par = prims_serial.clone();
        let (b, cb) = compute_prim_bounds_32(&prims_serial);
        let mut serial_nodes = Vec::new();
        build_node_32_serial(
            &mut prims_serial,
            0,
            0,
            BLAS_LEAF_MAX_PRIMS,
            b,
            cb,
            &mut serial_nodes,
        );
        let par_nodes = build_node_32_parallel(&mut prims_par, 0, 0, BLAS_LEAF_MAX_PRIMS, b, cb, 3);
        assert_eq!(
            par_nodes, serial_nodes,
            "threaded BVH build must match serial pre-order nodes bit-for-bit"
        );
        let serial_order: Vec<u32> = prims_serial.iter().map(|p| p.index).collect();
        let par_order: Vec<u32> = prims_par.iter().map(|p| p.index).collect();
        assert_eq!(par_order, serial_order);
    }

    #[test]
    fn f64_triangle_bvh_preserves_bit_exact_precision_and_infinity_max_t() {
        let a = Vec3::new(0.123456789012345, -0.987654321098765, 0.333333333333333);
        let b = Vec3::new(1.123456789012345, -0.987654321098765, 0.333333333333333);
        let c = Vec3::new(0.123456789012345, 0.012345678901235, 0.333333333333333);
        let tri = BvhTriangle::new(a, b, c, PickId::new(1, 7, 2), 99).unwrap();
        let blas = Arc::new(TriangleBvh::build(vec![tri], Vec::new()));
        assert_eq!(blas.triangle(0).unwrap(), tri);

        let mut scene = SceneBvh::new();
        let origin = Vec3::new(661_858.125, 4_491_159.875, 120.25);
        scene.set_instance(0, origin, true, blas);

        let ray = Ray::new(origin + Vec3::new(0.3, -0.7, 50.0), -Vec3::Z).unwrap();
        let hit_fin = scene.raycast(ray, &[], 1e6).expect("finite max_t must hit");
        let hit_inf = scene
            .raycast(ray, &[], f64::INFINITY)
            .expect("+inf max_t must hit");
        assert_eq!(hit_inf.t.to_bits(), hit_fin.t.to_bits());
        assert_eq!(hit_inf.vertices, [origin + a, origin + b, origin + c]);
        assert_eq!(hit_inf.triangle_index, 99);
        assert_eq!(scene.raycast_all(ray, &[], f64::INFINITY).len(), 1);
        let mut hint = OccluderHint::new();
        assert!(scene.raycast_any_hinted(ray, &[], f64::INFINITY, &mut hint));

        // Invalid max_t values must still be safely rejected.
        assert!(scene.raycast(ray, &[], f64::NAN).is_none());
        assert!(scene.raycast(ray, &[], -1.0).is_none());
        assert!(scene.raycast(ray, &[], f64::NEG_INFINITY).is_none());
        assert!(scene.raycast_all(ray, &[], f64::NAN).is_empty());
        assert!(scene.raycast_all(ray, &[], -0.1).is_empty());
        assert!(!scene.raycast_any_hinted(ray, &[], f64::NAN, &mut OccluderHint::new()));
        assert!(!scene.raycast_any_hinted(ray, &[], -1.0, &mut OccluderHint::new()));
    }

    #[test]
    fn lazy_blas_builds_only_touched_instances_and_supports_budget_warmup() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let build_calls = Arc::new(AtomicUsize::new(0));
        let mut scene = SceneBvh::new();
        let local_bounds = Bounds3::from_corners(Vec3::splat(-0.5), Vec3::splat(0.5));
        for i in 0..32usize {
            let counter = Arc::clone(&build_calls);
            let origin = Vec3::new(i as f64 * 10.0, 0.0, 0.0);
            scene.set_lazy_instance(i, origin, true, local_bounds, move || {
                counter.fetch_add(1, Ordering::Relaxed);
                Arc::unwrap_or_clone(unit_box_bvh(PickId::new(1, (i + 1) as u32, 0)))
            });
        }
        scene.ensure_built();
        assert_eq!(build_calls.load(Ordering::Relaxed), 0);
        assert_eq!(scene.built_blas_count(), 0);
        assert_eq!(scene.pending_blas_count(), 32);

        // Ray hits only slot 5 -> must build strictly 1 BLAS!
        let ray = Ray::new(Vec3::new(50.0, 0.0, 5.0), -Vec3::Z).unwrap();
        let hit = scene
            .raycast(ray, &[], f64::INFINITY)
            .expect("must hit lazy box 5");
        assert_eq!(hit.instance_id, 5);
        assert_eq!(build_calls.load(Ordering::Relaxed), 1);
        assert_eq!(scene.built_blas_count(), 1);
        assert_eq!(scene.pending_blas_count(), 31);

        // Second ray to slot 5 reuses cached BLAS (0 new builds).
        assert!(scene.raycast(ray, &[], f64::INFINITY).is_some());
        assert_eq!(build_calls.load(Ordering::Relaxed), 1);

        // Budgeted warmup builds exactly 4 more.
        assert_eq!(scene.warmup_blas_budget(4), 4);
        assert_eq!(scene.built_blas_count(), 5);
        assert_eq!(scene.pending_blas_count(), 27);

        // Eager build_all_blas builds the remaining 27.
        scene.build_all_blas();
        assert_eq!(scene.built_blas_count(), 32);
        assert_eq!(scene.pending_blas_count(), 0);
        assert_eq!(build_calls.load(Ordering::Relaxed), 32);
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

    fn wedge_triangles(rotate: Option<&RigidTransform3>) -> Vec<BvhTriangle> {
        let map = |p: Vec3| rotate.map_or(p, |t| t.rotation.rotate(p));
        let mut tris = Vec::new();
        let mut index = 0u32;
        for i in 0..12 {
            for j in 0..12 {
                let x0 = f64::from(i) * 0.25 - 1.5;
                let y0 = f64::from(j) * 0.2 - 1.2;
                let z = |x: f64, y: f64| 0.3 * x * x - 0.2 * y + 0.05 * x * y;
                let a = Vec3::new(x0, y0, z(x0, y0));
                let b = Vec3::new(x0 + 0.25, y0, z(x0 + 0.25, y0));
                let c = Vec3::new(x0 + 0.25, y0 + 0.2, z(x0 + 0.25, y0 + 0.2));
                let d = Vec3::new(x0, y0 + 0.2, z(x0, y0 + 0.2));
                let pid = PickId::new(3, 7, (i % 4) as u16);
                tris.push(BvhTriangle::new(map(a), map(b), map(c), pid, index).unwrap());
                tris.push(BvhTriangle::new(map(a), map(c), map(d), pid, index + 1).unwrap());
                index += 2;
            }
        }
        tris
    }

    #[test]
    fn rotated_instance_matches_baked_blas_for_rays_cones_frustums_and_centroids() {
        let translation = Vec3::new(661_858.125, 4_491_159.875, 120.25);
        let transform = RigidTransform3::new(
            Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0), 0.7),
            translation,
        );
        assert!(transform.has_rotation());
        let local = Arc::new(TriangleBvh::build(wedge_triangles(None), Vec::new()));
        let baked = Arc::new(TriangleBvh::build(
            wedge_triangles(Some(&transform)),
            Vec::new(),
        ));
        let mut rotated_scene = SceneBvh::new();
        rotated_scene.set_instance(0, Vec3::ZERO, true, Arc::clone(&local));
        rotated_scene.set_transform(0, transform);
        let mut baked_scene = SceneBvh::new();
        baked_scene.set_instance(0, translation, true, Arc::clone(&baked));

        // World bounds stay conservative.
        let wb = rotated_scene.instance(0).unwrap().world_bounds();
        for tri in wedge_triangles(Some(&transform)) {
            for p in [tri.a, tri.b, tri.c] {
                let w = translation + p;
                assert!(w.x >= wb.min.x && w.y >= wb.min.y && w.z >= wb.min.z);
                assert!(w.x <= wb.max.x && w.y <= wb.max.y && w.z <= wb.max.z);
            }
        }

        let close = |a: Vec3, b: Vec3| a.approx_eq(b, 1e-7);
        let clip =
            [Plane::from_normal_point(Vec3::X, translation + Vec3::new(-0.9, 0.0, 0.0)).unwrap()];
        let mut checked = 0;
        for k in 0..64 {
            let fx = f64::from(k % 8) * 0.31 - 1.1;
            let fy = f64::from(k / 8) * 0.27 - 1.0;
            let eye = translation + Vec3::new(fx, fy, 6.0);
            let dir = Vec3::new(0.05 * fx, -0.04 * fy, -1.0);
            let ray = Ray::new(eye, dir).unwrap();
            for planes in [&[][..], &clip[..]] {
                let a = rotated_scene.raycast(ray, planes, f64::INFINITY);
                let b = baked_scene.raycast(ray, planes, f64::INFINITY);
                assert_eq!(a.is_some(), b.is_some(), "ray {k}");
                if let (Some(a), Some(b)) = (a, b) {
                    checked += 1;
                    assert!((a.t - b.t).abs() < 1e-7);
                    assert!(close(a.point, b.point));
                    assert!(close(a.normal, b.normal));
                    assert_eq!(a.pick_id, b.pick_id);
                    assert_eq!(a.triangle_index, b.triangle_index);
                    assert_eq!(a.front_facing, b.front_facing);
                    for (va, vb) in a.vertices.iter().zip(b.vertices.iter()) {
                        assert!(close(*va, *vb));
                    }
                }
                let mut all_a = rotated_scene.raycast_all(ray, planes, f64::INFINITY);
                let mut all_b = baked_scene.raycast_all(ray, planes, f64::INFINITY);
                all_a.sort_by_key(|h| h.triangle_index);
                all_b.sort_by_key(|h| h.triangle_index);
                assert_eq!(
                    all_a.iter().map(|h| h.triangle_index).collect::<Vec<_>>(),
                    all_b.iter().map(|h| h.triangle_index).collect::<Vec<_>>()
                );
                assert_eq!(
                    rotated_scene.raycast_any_hinted(
                        ray,
                        planes,
                        f64::INFINITY,
                        &mut OccluderHint::default()
                    ),
                    baked_scene.raycast_any_hinted(
                        ray,
                        planes,
                        f64::INFINITY,
                        &mut OccluderHint::default()
                    )
                );
            }
        }
        assert!(checked > 40, "expected most rays to hit, got {checked}");

        // Cone and frustum queries visit every triangle the baked BLAS proves inside.
        let world_tri = |t: &BvhTriangle, place: &RigidTransform3| {
            [
                place.transform_point(t.a),
                place.transform_point(t.b),
                place.transform_point(t.c),
            ]
        };
        let camera = Camera::perspective_3d(
            translation + Vec3::new(0.3, -4.0, 3.0),
            translation,
            Vec3::Z,
            0.8,
            0.05,
        );
        let size = Vec2::new(640.0, 480.0);
        let frustum =
            PickFrustum::from_camera_box(&camera, Vec2::new(330.0, 250.0), size, 40.0).unwrap();
        let cone = RayCone {
            ray: camera.screen_ray(Vec2::new(300.0, 260.0), size).unwrap(),
            base_radius: 0.0,
            tan_half_angle: 0.05,
            max_t: 100.0,
        };
        let inside_frustum = |p: [Vec3; 3]| {
            p.iter().all(|&q| {
                frustum
                    .intersects_bounds(Bounds3::from_corners(q, q))
                    .is_some()
            })
        };
        let inside_cone = |p: [Vec3; 3]| {
            p.iter().all(|&q| {
                cone.intersects_bounds(Bounds3::from_corners(q, q))
                    .is_some()
            })
        };
        let baked_place = RigidTransform3::from_translation(translation);
        for (label, use_cone) in [("frustum", false), ("cone", true)] {
            let mut rotated_seen = std::collections::BTreeSet::new();
            let mut baked_inside = std::collections::BTreeSet::new();
            let mut visit_rot = |t: &BvhTriangle| {
                let w = world_tri(t, &transform);
                if if use_cone {
                    inside_cone(w)
                } else {
                    inside_frustum(w)
                } {
                    rotated_seen.insert(t.tri_index);
                }
                true
            };
            let mut visit_baked = |t: &BvhTriangle| {
                let w = world_tri(t, &baked_place);
                if if use_cone {
                    inside_cone(w)
                } else {
                    inside_frustum(w)
                } {
                    baked_inside.insert(t.tri_index);
                }
                true
            };
            if use_cone {
                local.visit_triangles_in_cone_while_transformed(cone, &transform, &mut visit_rot);
                baked.visit_triangles_in_cone_while(cone, translation, &mut visit_baked);
            } else {
                local.visit_triangles_in_frustum_while_transformed(
                    &frustum,
                    &transform,
                    &mut visit_rot,
                );
                baked.visit_triangles_in_frustum_while(&frustum, translation, &mut visit_baked);
            }
            assert!(
                !baked_inside.is_empty(),
                "{label}: query must cover triangles"
            );
            assert_eq!(rotated_seen, baked_inside, "{label}: visited sets differ");
        }

        for sub in 0..4u16 {
            let pid = PickId::new(3, 7, sub);
            let a = local.face_centroid_transformed(pid, &transform).unwrap();
            let b = baked.face_centroid(pid, translation).unwrap();
            assert!(close(a, b));
        }
    }

    #[test]
    fn identity_transform_queries_are_bit_exact_with_translation() {
        let origin = Vec3::new(661_858.125, 4_491_159.875, 120.25);
        let blas = TriangleBvh::build(wedge_triangles(None), Vec::new());
        let place = RigidTransform3::from_translation(origin);
        for k in 0..16 {
            let eye = origin + Vec3::new(f64::from(k) * 0.1 - 0.8, 0.13, 5.0);
            let ray = Ray::new(eye, Vec3::new(0.01, 0.02, -1.0)).unwrap();
            assert_eq!(
                blas.raycast(ray, origin, 9, &[], f64::INFINITY),
                blas.raycast_transformed(ray, &place, 9, &[], f64::INFINITY)
            );
        }
        let mut scene = SceneBvh::new();
        scene.set_instance(0, origin, true, Arc::new(blas.clone()));
        let before = scene.instance(0).unwrap().world_bounds();
        scene.set_transform(0, place);
        assert_eq!(scene.instance(0).unwrap().world_bounds(), before);
        assert_eq!(scene.instance(0).unwrap().rotation, Quat::IDENTITY);
        // Non-finite transforms are ignored.
        scene.set_transform(
            0,
            RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: Vec3::new(f64::NAN, 0.0, 0.0),
            },
        );
        assert_eq!(scene.instance(0).unwrap().origin, origin);
    }

    #[test]
    fn lazy_face_centroid_handles_uniform_per_prim_and_degenerate() {
        let pid = PickId::new(2, 11, 0);
        let other = PickId::new(2, 11, 1);
        // Right triangle in XY: (0,0,0), (3,0,0), (0,6,0) => centroid (1,2,0).
        let tri = BvhTriangle::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(0.0, 6.0, 0.0),
            pid,
            0,
        )
        .unwrap();
        let blas = TriangleBvh::build(vec![tri], Vec::new());
        let expected = Vec3::new(1.0, 2.0, 0.0);
        assert!(
            blas.face_centroid(pid, Vec3::ZERO)
                .unwrap()
                .approx_eq(expected, 1e-5)
        );
        // Second call hits the cached OnceLock value.
        let shift = Vec3::new(10.0, -4.0, 2.5);
        assert!(
            blas.face_centroid(pid, shift)
                .unwrap()
                .approx_eq(expected + shift, 1e-5)
        );
        assert!(blas.face_centroid(other, Vec3::ZERO).is_none());

        // Per-prim PickIds compute distinct centroids per face ID.
        let tri_b = BvhTriangle::new(
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(6.0, 0.0, 4.0),
            Vec3::new(0.0, 3.0, 4.0),
            other,
            1,
        )
        .unwrap();
        let multi = TriangleBvh::build(vec![tri, tri_b], Vec::new());
        assert!(
            multi
                .face_centroid(pid, Vec3::ZERO)
                .unwrap()
                .approx_eq(expected, 1e-5)
        );
        assert!(
            multi
                .face_centroid(other, Vec3::ZERO)
                .unwrap()
                .approx_eq(Vec3::new(2.0, 1.0, 4.0), 1e-5)
        );

        // Empty BLAS returns None safely.
        let empty = TriangleBvh::build(Vec::new(), Vec::new());
        assert!(empty.face_centroid(pid, Vec3::ZERO).is_none());
    }

    #[test]
    fn pick_frustum_aabb32_and_clip_planes_and_unclipped_tracking() {
        let vp = Vec2::new(1280.0, 720.0);
        let cam = Camera::perspective_3d(
            Vec3::new(0.0, -8.0, 2.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Z,
            45.0_f64.to_radians(),
            0.05,
        );
        let base = PickFrustum::from_camera_box(&cam, Vec2::new(640.0, 360.0), vp, 24.0).unwrap();
        let clip = Plane::from_normal_point(Vec3::X, Vec3::ZERO).unwrap();
        let clipped = base.with_clip_planes(&[clip]);

        for frustum in [base, clipped] {
            let local = frustum.shifted_to_local(Vec3::ZERO);
            let boxes = [
                ([-0.2_f32, -0.2, -0.2], [0.2_f32, 0.2, 0.2]),
                ([0.1, -0.1, -0.1], [0.3, 0.1, 0.1]),
                ([-2.0, -0.5, -0.5], [-0.5, 0.5, 0.5]),
                ([50.0, 0.0, 0.0], [51.0, 1.0, 1.0]),
                ([0.0, -20.0, 0.0], [1.0, -15.0, 1.0]),
            ];
            for (mn, mx) in boxes {
                let b = Bounds3::from_corners(
                    Vec3::new(f64::from(mn[0]), f64::from(mn[1]), f64::from(mn[2])),
                    Vec3::new(f64::from(mx[0]), f64::from(mx[1]), f64::from(mx[2])),
                );
                let c64 = local.classify_bounds_local(b);
                let c32_in = local.classify_aabb32_local(mn, mx, true);
                let c32_leaf = local.classify_aabb32_local(mn, mx, false);
                assert_eq!(c64.is_some(), c32_in.is_some());
                assert_eq!(c64.is_some(), c32_leaf.is_some());
                if let (Some((t64, ins64)), Some((t32, ins32))) = (c64, c32_in) {
                    assert!((t64 - t32).abs() < 1e-5);
                    assert_eq!(ins64, ins32);
                }
            }
            // Hostile inverted/NaN AABBs return None cleanly.
            assert!(
                local
                    .classify_aabb32_local([1.0, 0.0, 0.0], [0.0, 1.0, 1.0], true)
                    .is_none()
            );
            assert!(
                local
                    .classify_aabb32_local([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0], true)
                    .is_none()
            );
        }

        // Unclipped instance tracking and TLAS instance count across all mutations.
        let box_blas = unit_box_bvh(PickId::new(1, 1, 0));
        let mut scene = SceneBvh::new();
        assert!(!scene.has_unclipped_instances());
        scene.set_instance(0, Vec3::ZERO, true, Arc::clone(&box_blas));
        scene.set_lazy_instance(1, Vec3::new(4.0, 0.0, 0.0), true, box_blas.bounds(), {
            let b = Arc::clone(&box_blas);
            move || (*b).clone()
        });
        scene.ensure_built();
        assert_eq!(scene.tlas_instance_count(), 2);
        assert!(!scene.has_unclipped_instances());

        scene.set_clipped(0, false);
        assert!(scene.has_unclipped_instances());
        scene.set_clipped(1, false);
        assert!(scene.has_unclipped_instances());
        // Overwriting slot 0 resets its clipped state to default true.
        scene.set_instance(0, Vec3::new(0.0, 0.0, 1.0), true, Arc::clone(&box_blas));
        assert!(scene.has_unclipped_instances());
        scene.remove_instance(1);
        assert!(!scene.has_unclipped_instances());
        scene.ensure_built();
        assert_eq!(scene.tlas_instance_count(), 1);
        scene.set_visible(0, false);
        scene.ensure_built();
        assert_eq!(scene.tlas_instance_count(), 0);
        scene.set_clipped(0, false);
        assert!(scene.has_unclipped_instances());
        scene.clear();
        assert!(!scene.has_unclipped_instances());
    }

    #[test]
    fn pick_disk_lower_bounds_and_best_first_traversal_are_conservative_and_exact() {
        let vp = Vec2::new(1280.0, 720.0);
        let utm = Vec3::new(512_340.0, 4_540_120.0, 85.0);
        let cams = [
            Camera::perspective_3d(
                utm + Vec3::new(0.0, -12.0, 4.0),
                utm,
                Vec3::Z,
                45.0_f64.to_radians(),
                0.05,
            ),
            Camera::ortho_3d(
                utm + Vec3::new(0.0, -12.0, 4.0),
                utm,
                Vec3::Z,
                8.0,
                0.05,
                100.0,
            ),
        ];

        // 2D camera returns None cleanly.
        let cam2d = Camera::ortho_2d(Vec2::ZERO, 10.0);
        assert!(PickDisk::from_camera(&cam2d, Vec2::new(100.0, 100.0), vp).is_none());

        // Build a large grid mesh (> 32 BVH nodes) and a small box mesh (<= 32 BVH nodes).
        let mut grid_tris = Vec::new();
        let mut grid_edges = Vec::new();
        let mut grid_verts = Vec::new();
        let n = 18usize;
        let pid = PickId::new(1, 7, 0);
        for iy in 0..n {
            for ix in 0..n {
                let x0 = (ix as f64 - 9.0) * 0.25;
                let z0 = (iy as f64 - 9.0) * 0.25;
                let a = Vec3::new(x0, 0.0, z0);
                let b = Vec3::new(x0 + 0.25, 0.0, z0);
                let c = Vec3::new(x0 + 0.25, 0.0, z0 + 0.25);
                let d = Vec3::new(x0, 0.0, z0 + 0.25);
                grid_verts.extend_from_slice(&[a, b, c, d]);
                let base = grid_tris.len() as u32;
                grid_tris.push(BvhTriangle::new(a, b, c, pid, base).unwrap());
                grid_tris.push(BvhTriangle::new(a, c, d, pid, base + 1).unwrap());
                let eb = grid_edges.len() as u32;
                grid_edges.push(BvhEdge::new(a, b, pid, eb).unwrap());
                grid_edges.push(BvhEdge::new(a, d, pid, eb + 1).unwrap());
            }
        }
        let large_blas = Arc::new(TriangleBvh::build(grid_tris, grid_edges));
        let small_blas = unit_box_bvh(PickId::new(1, 8, 0));

        let rot = RigidTransform3 {
            rotation: Quat::from_axis_angle(Vec3::Z, 0.35),
            translation: utm,
        };

        for cam in &cams {
            let cursor = Vec2::new(645.0, 355.0);
            let disk = PickDisk::from_camera(cam, cursor, vp)
                .unwrap()
                .with_max_t(500.0);
            let tol = 30.0;
            let tol_sq = tol * tol;

            // Verify conservative lower bound across points and AABBs (including camera-straddling).
            for &local_p in &grid_verts {
                let wp = rot.transform_point(local_p);
                let Some(sp) = cam.world_to_screen_3d(wp, vp) else {
                    continue;
                };
                let actual_d2 = (sp.x - cursor.x).powi(2) + (sp.y - cursor.y).powi(2);
                let box_b = Bounds3::from_corners(wp - Vec3::splat(0.15), wp + Vec3::splat(0.15));
                if actual_d2 <= tol_sq {
                    let (d2_lb, _) = disk
                        .classify_bounds(box_b, tol_sq)
                        .expect("containing box must never be culled");
                    assert!(
                        d2_lb <= actual_d2 + 1e-5,
                        "d2_lb={d2_lb} exceeded actual_d2={actual_d2}"
                    );
                }
            }
            // Box straddling camera origin in perspective must never falsely cull points in front.
            let cam_pos = cam.position_3d();
            let straddle = Bounds3::from_corners(
                cam_pos - Vec3::splat(2.0),
                cam_pos + Vec3::new(2.0, 20.0, 2.0),
            );
            assert!(disk.classify_bounds(straddle, tol_sq).is_some());

            // Verify large-BLAS best-first monotonicity and lossless coverage for tris & edges.
            let mut heap = DiskHeap::new();
            let mut visited_tri_verts = std::collections::BTreeSet::new();
            let mut last_lb = 0.0_f64;
            let mut r_sq = tol_sq;
            large_blas.visit_triangles_indexed_in_disk_transformed(
                &disk,
                &rot,
                &mut r_sq,
                &mut heap,
                |verts, _, _, _, _, leaf_lb, _| {
                    assert!(leaf_lb + 1e-12 >= last_lb, "non-monotonic leaf d2_lb");
                    last_lb = leaf_lb;
                    for vi in verts {
                        visited_tri_verts.insert(vi);
                    }
                    true
                },
            );
            let mut visited_edge_verts = std::collections::BTreeSet::new();
            let mut last_edge_lb = 0.0_f64;
            let mut r_sq_e = tol_sq;
            large_blas.visit_edges_indexed_in_disk_transformed(
                &disk,
                &rot,
                &mut r_sq_e,
                &mut heap,
                |verts, _, _, _, leaf_lb, _| {
                    assert!(leaf_lb + 1e-12 >= last_edge_lb, "non-monotonic edge d2_lb");
                    last_edge_lb = leaf_lb;
                    for vi in verts {
                        visited_edge_verts.insert(vi);
                    }
                    true
                },
            );
            assert!(!visited_tri_verts.is_empty());
            assert!(!visited_edge_verts.is_empty());

            // Every vertex within tol must appear in visited_tri_verts.
            for vi in 0..large_blas.vertex_count() as u32 {
                let wp = rot.transform_point(large_blas.vertex(vi).unwrap());
                if let Some(sp) = cam.world_to_screen_3d(wp, vp) {
                    let d2 = (sp.x - cursor.x).powi(2) + (sp.y - cursor.y).powi(2);
                    if d2 <= (tol - 1e-3).powi(2) {
                        assert!(
                            visited_tri_verts.contains(&vi),
                            "vertex {vi} at d2={d2} missed by PickDisk traversal"
                        );
                    }
                }
            }

            // Small-BLAS stack path + TLAS best-first monotonicity (`inst_d2_lb <= next_d2_lb`).
            let mut scene = SceneBvh::new();
            scene.set_instance(0, rot.translation, true, Arc::clone(&large_blas));
            scene.set_transform(0, rot);
            scene.set_instance(
                1,
                utm + Vec3::new(0.2, -1.0, 0.1),
                true,
                Arc::clone(&small_blas),
            );
            scene.set_instance(
                2,
                utm + Vec3::new(-0.8, 0.5, 0.2),
                true,
                Arc::clone(&small_blas),
            );
            scene.ensure_built();

            let mut tlas_heap = DiskHeap::new();
            let mut tlas_last_lb = 0.0_f64;
            let mut tlas_r_sq = tol_sq;
            let mut seen_insts = Vec::new();
            scene.visit_instances_in_disk_built(
                &disk,
                &mut tlas_r_sq,
                &mut tlas_heap,
                |inst, inst_lb, next_lb, _| {
                    assert!(inst_lb + 1e-12 >= tlas_last_lb);
                    assert!(inst_lb <= next_lb + 1e-12);
                    tlas_last_lb = inst_lb;
                    seen_insts.push(inst.instance_id);
                    true
                },
            );
            assert!(seen_insts.contains(&0));
            assert!(seen_insts.contains(&1));

            // Hostile radii never panic or emit entries.
            for bad_r in [f64::NAN, -1.0, f64::NEG_INFINITY] {
                let mut r = bad_r;
                let mut count = 0usize;
                scene.visit_instances_in_disk_built(&disk, &mut r, &mut tlas_heap, |_, _, _, _| {
                    count += 1;
                    true
                });
                assert_eq!(count, 0);
            }
            heap.shrink_if_oversized();
            tlas_heap.shrink_if_oversized();
        }
    }
}
