//! Precision `f64` CAD snapping (endpoint, midpoint, center, intersection, perpendicular, edge,
//! face plane and construction grid) and hierarchical topological selection filters
//! (`Vertex > Edge > Face > Part > Assembly`) built on top of [`iletki_core::SceneBvh`].
//!
//! Zero external dependencies, `wasm32`-compatible, and fully section-clip-plane aware:
//! edges sliced by active [`Plane`]s automatically expose exact `f64` cut intersections while
//! discarding clipped-away geometry.

use iletki_core::{
    Bounds3, Camera, Mat4, OccluderHint, PickFrustum, PickHit, PickId, Plane, Projection, Ray,
    RayCone, RayHit, RigidTransform3, SceneBvh, Vec2, Vec3, Vec4,
};
use std::collections::HashSet;
use std::hash::{BuildHasher, Hasher};

#[derive(Default, Clone, Copy)]
struct FastBuildHasher;

struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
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

type FastHashSet<T> = HashSet<T, FastBuildHasher>;

const CLIP_EPS: f64 = 1e-9;
const MAX_CONE_EDGES: usize = 512;
const MAX_PAIRWISE_EDGES: usize = 64;

#[cfg(feature = "profiling")]
static LAST_OCCLUSION_RAYCASTS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Resets the profiling counter tracking occlusion raycasts issued by [`snap_scene`] /
/// [`select_scene`].
#[cfg(feature = "profiling")]
pub fn reset_occlusion_raycast_count() {
    LAST_OCCLUSION_RAYCASTS.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Returns the number of `is_point_visible` BVH raycasts executed since the last reset.
#[cfg(feature = "profiling")]
#[must_use]
pub fn last_occlusion_raycast_count() -> usize {
    LAST_OCCLUSION_RAYCASTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Type of geometric snap anchor returned by [`snap_scene`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SnapKind {
    /// Exact vertex / edge endpoint (highest CAD priority).
    Endpoint = 0,
    /// Exact 3D edge-to-edge or edge-to-section-plane intersection.
    Intersection = 1,
    /// Exact midpoint `(a + b) * 0.5` of an edge segment.
    Midpoint = 2,
    /// Area-weighted centroid of a planar face or center of a circular/arc edge loop.
    Center = 3,
    /// Foot of the perpendicular dropped from [`SnapConfig::reference_point`] onto an edge or face.
    Perpendicular = 4,
    /// Closest point along a geometric edge segment.
    NearestEdge = 5,
    /// Exact intersection point on a solid face plane.
    FacePlane = 6,
    /// Fallback snap to a regular grid intersection on [`SnapConfig::construction_plane`].
    Grid = 7,
}

impl SnapKind {
    /// Single-bit [`SnapMask`] corresponding to this snap kind.
    #[must_use]
    pub const fn mask(self) -> SnapMask {
        SnapMask(1u16 << (self as u8))
    }

    /// Lower rank = higher CAD snapping priority when two candidates lie within cursor tolerance.
    #[inline]
    #[must_use]
    pub const fn priority_rank(self) -> u8 {
        self as u8
    }
}

/// Bitmask controlling which [`SnapKind`]s participate in a CAD snapping query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SnapMask(u16);

impl Default for SnapMask {
    fn default() -> Self {
        Self::CAD_DEFAULT
    }
}

impl SnapMask {
    /// No snapping enabled.
    pub const NONE: Self = Self(0);
    /// Vertex / edge endpoint snap.
    pub const ENDPOINT: Self = SnapKind::Endpoint.mask();
    /// Edge-edge and edge-section-plane intersection snap.
    pub const INTERSECTION: Self = SnapKind::Intersection.mask();
    /// Edge midpoint snap.
    pub const MIDPOINT: Self = SnapKind::Midpoint.mask();
    /// Planar face / arc center snap.
    pub const CENTER: Self = SnapKind::Center.mask();
    /// Perpendicular foot snap relative to [`SnapConfig::reference_point`].
    pub const PERPENDICULAR: Self = SnapKind::Perpendicular.mask();
    /// Closest point along an edge segment.
    pub const NEAREST_EDGE: Self = SnapKind::NearestEdge.mask();
    /// Point on solid face surface.
    pub const FACE_PLANE: Self = SnapKind::FacePlane.mask();
    /// Construction-plane grid snap.
    pub const GRID: Self = SnapKind::Grid.mask();
    /// Standard CAD snapping preset (all geometry snaps except free nearest-edge and grid).
    pub const CAD_DEFAULT: Self = Self(
        Self::ENDPOINT.0
            | Self::INTERSECTION.0
            | Self::MIDPOINT.0
            | Self::CENTER.0
            | Self::PERPENDICULAR.0
            | Self::FACE_PLANE.0,
    );
    /// Every snap kind enabled.
    pub const ALL: Self = Self(0x00FF);

    /// Returns `true` if no snap kinds are enabled.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if `kind` is enabled in this mask.
    #[must_use]
    pub const fn contains(self, kind: SnapKind) -> bool {
        (self.0 & kind.mask().0) != 0
    }

    /// Combines two snap masks.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Removes `other` bits from `self`.
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Configuration for a precision `f64` CAD snap query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnapConfig {
    /// Active snap types (default [`SnapMask::CAD_DEFAULT`]).
    pub mask: SnapMask,
    /// Screen-space cursor capture radius in logical pixels (`1.0..=64.0`, default `10.0`).
    pub tolerance_px: f64,
    /// Optional world-space anchor (e.g. start of a drafted segment) enabling [`SnapKind::Perpendicular`].
    pub reference_point: Option<Vec3>,
    /// Optional construction plane for [`SnapKind::Grid`] fallback snapping.
    pub construction_plane: Option<Plane>,
    /// World-space grid spacing on [`Self::construction_plane`] (must be finite and `> 0.0`).
    pub grid_spacing: Option<f64>,
    /// When `true` (default), snaps hidden strictly behind a closer solid surface are rejected.
    pub visible_only: bool,
}

impl Default for SnapConfig {
    fn default() -> Self {
        Self {
            mask: SnapMask::CAD_DEFAULT,
            tolerance_px: 10.0,
            reference_point: None,
            construction_plane: None,
            grid_spacing: None,
            visible_only: true,
        }
    }
}

impl SnapConfig {
    /// Clamps numeric fields into safe, finite ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let tolerance_px = if self.tolerance_px.is_finite() {
            self.tolerance_px.clamp(1.0, 64.0)
        } else {
            10.0
        };
        let reference_point = self.reference_point.filter(|p| p.is_finite());
        let grid_spacing = self
            .grid_spacing
            .filter(|&s| s.is_finite() && s > 1e-9 && s < 1e12);
        Self {
            mask: self.mask,
            tolerance_px,
            reference_point,
            construction_plane: self.construction_plane,
            grid_spacing,
            visible_only: self.visible_only,
        }
    }
}

/// Exact `f64` CAD snap anchor resolved from a viewport cursor position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnapResult {
    /// Winning snap kind.
    pub kind: SnapKind,
    /// Exact `f64` world-space snap position.
    pub position: Vec3,
    /// Associated surface or plane unit normal, when available.
    pub normal: Option<Vec3>,
    /// Logical screen-space distance from the cursor to the projected snap position (pixels).
    pub screen_distance_px: f64,
    /// Distance along the cursor ray (`>= 0.0`).
    pub ray_t: f64,
    /// Owning 64-bit pick ID (`PickId::NONE` for construction-grid snaps).
    pub pick_id: PickId,
    /// Owning [`SceneBvh`] instance slot (`None` for construction-grid snaps).
    pub instance_id: Option<u32>,
}

/// Hierarchical CAD selection granularity (`Vertex > Edge > Face > Part > Assembly`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SelectionLevel {
    /// Exact geometric vertex (highest priority).
    Vertex = 0,
    /// Exact geometric edge segment.
    Edge = 1,
    /// Individual topological face (`PickId { layer, object, sub }`).
    Face = 2,
    /// Whole part / chunk (`PickId { layer, object, sub: 0 }`).
    Part = 3,
    /// Top-level assembly / layer (`PickId { layer, object: 0, sub: 0 }`).
    Assembly = 4,
}

impl SelectionLevel {
    /// Single-bit [`SelectionMask`] for this level.
    #[must_use]
    pub const fn mask(self) -> SelectionMask {
        SelectionMask(1u8 << (self as u8))
    }

    /// Priority rank (`Vertex = 0` highest, `Assembly = 4` lowest).
    #[inline]
    #[must_use]
    pub const fn priority_rank(self) -> u8 {
        self as u8
    }

    /// Normalizes a raw `PickId` to this selection granularity.
    #[must_use]
    pub const fn normalize_pick_id(self, id: PickId) -> PickId {
        match self {
            Self::Vertex | Self::Edge | Self::Face => id,
            Self::Part => PickId::new(id.layer, id.object, 0),
            Self::Assembly => PickId::new(id.layer, 0, 0),
        }
    }
}

/// Bitmask of enabled [`SelectionLevel`]s for hierarchical CAD picking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SelectionMask(u8);

impl Default for SelectionMask {
    fn default() -> Self {
        Self::ALL
    }
}

impl SelectionMask {
    /// No levels enabled.
    pub const NONE: Self = Self(0);
    /// Vertex level.
    pub const VERTEX: Self = SelectionLevel::Vertex.mask();
    /// Edge level.
    pub const EDGE: Self = SelectionLevel::Edge.mask();
    /// Face level.
    pub const FACE: Self = SelectionLevel::Face.mask();
    /// Part / object level.
    pub const PART: Self = SelectionLevel::Part.mask();
    /// Assembly / layer level.
    pub const ASSEMBLY: Self = SelectionLevel::Assembly.mask();
    /// Topological sub-elements (`Vertex | Edge | Face`).
    pub const SUB_ELEMENTS: Self = Self(Self::VERTEX.0 | Self::EDGE.0 | Self::FACE.0);
    /// Every hierarchical level enabled (`Vertex > Edge > Face > Part > Assembly`).
    pub const ALL: Self = Self(0x1F);

    /// Returns `true` if no levels are enabled.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if `level` is enabled.
    #[must_use]
    pub const fn contains(self, level: SelectionLevel) -> bool {
        (self.0 & level.mask().0) != 0
    }

    /// Combines two selection masks.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Removes `other` bits from `self`.
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Occlusion policy for hierarchical selection queries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SelectionPolicy {
    /// Return only the frontmost unoccluded winning selection (respecting clip planes).
    #[default]
    VisibleOnly,
    /// Return every matching entity along the cursor ray/cone sorted by priority and depth
    /// (supports CAD depth-cycling / "Select Other").
    Through,
}

/// Filter controlling hierarchical CAD selection priority, tolerance and occlusion policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectionFilter {
    /// Allowed [`SelectionLevel`]s (resolved in strict `Vertex > Edge > Face > Part > Assembly`
    /// priority order).
    pub mask: SelectionMask,
    /// Visible-only vs. through-selection policy.
    pub policy: SelectionPolicy,
    /// Screen-space logical pixel tolerance for `Vertex` and `Edge` hits (`1.0..=48.0`, default
    /// `8.0`).
    pub tolerance_px: f64,
    /// Optional layer filter (`Some(layer)` restricts hits to `pick_id.layer == layer`).
    pub layer_filter: Option<u16>,
}

impl Default for SelectionFilter {
    fn default() -> Self {
        Self {
            mask: SelectionMask::ALL,
            policy: SelectionPolicy::VisibleOnly,
            tolerance_px: 8.0,
            layer_filter: None,
        }
    }
}

impl SelectionFilter {
    /// Creates a filter restricted to a single [`SelectionLevel`].
    #[must_use]
    pub const fn level(level: SelectionLevel) -> Self {
        Self {
            mask: level.mask(),
            policy: SelectionPolicy::VisibleOnly,
            tolerance_px: 8.0,
            layer_filter: None,
        }
    }

    /// Clamps numeric fields into safe, finite ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let tolerance_px = if self.tolerance_px.is_finite() {
            self.tolerance_px.clamp(1.0, 48.0)
        } else {
            8.0
        };
        Self {
            mask: self.mask,
            policy: self.policy,
            tolerance_px,
            layer_filter: self.layer_filter,
        }
    }

    #[inline]
    fn accepts_pick(&self, id: PickId) -> bool {
        !id.is_none() && self.layer_filter.is_none_or(|l| id.layer == l)
    }
}

/// Exact `f64` geometric entity associated with a [`SelectionCandidate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SelectionGeometry {
    /// Exact world-space vertex position.
    Vertex(Vec3),
    /// Exact world-space clipped edge segment `(start, end)`.
    Edge(Vec3, Vec3),
    /// Exact hit triangle vertices and unit normal.
    Face {
        /// Unit geometric normal oriented toward the viewer.
        normal: Vec3,
        /// Exact `f64` world-space triangle corners.
        vertices: [Vec3; 3],
    },
    /// Whole part / chunk reference.
    Part,
    /// Whole assembly / layer reference.
    Assembly,
}

/// One resolved hierarchical selection candidate under the viewport cursor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectionCandidate {
    /// Resolved hierarchy level (`Vertex`, `Edge`, `Face`, `Part` or `Assembly`).
    pub level: SelectionLevel,
    /// Pick ID normalized to [`Self::level`].
    pub pick_id: PickId,
    /// Raw sub-object pick ID from the underlying triangle or edge.
    pub raw_pick_id: PickId,
    /// Owning [`SceneBvh`] instance slot (`None` if produced solely from a GPU fallback hit).
    pub instance_id: Option<u32>,
    /// Exact `f64` world-space point on the selected entity.
    pub world_pos: Vec3,
    /// Surface normal when available.
    pub normal: Option<Vec3>,
    /// Distance along the cursor ray (`>= 0.0`).
    pub ray_t: f64,
    /// Logical screen distance from the cursor to the candidate (pixels).
    pub screen_distance_px: f64,
    /// Associated geometric primitive.
    pub geometry: SelectionGeometry,
}

#[derive(Clone, Copy)]
struct ClippedSegment {
    a: Vec3,
    b: Vec3,
    a_clipped: bool,
    b_clipped: bool,
    pick_id: PickId,
    instance_id: u32,
    screen_dist_px: f64,
    min_ray_t: f64,
}

#[inline]
fn f64_canon_bits(v: f64) -> u64 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

/// Exact IEEE-754 bit key for deduplicating shared mesh vertices/edges without quantizing `f64`.
#[inline]
fn vec3_exact_key(v: Vec3) -> [u64; 3] {
    [
        f64_canon_bits(v.x),
        f64_canon_bits(v.y),
        f64_canon_bits(v.z),
    ]
}

/// Exact 2D Euclidean distance from point `p` to finite segment `(a, b)`.
#[inline]
fn point_to_segment_dist_2d(p: Vec2, a: Vec2, b: Vec2) -> f64 {
    let ab = b - a;
    let len2 = ab.x * ab.x + ab.y * ab.y;
    let t = if len2 > 1e-18 {
        ((p.x - a.x) * ab.x + (p.y - a.y) * ab.y) / len2
    } else {
        0.0
    };
    let tc = t.clamp(0.0, 1.0);
    let dx = p.x - (a.x + ab.x * tc);
    let dy = p.y - (a.y + ab.y * tc);
    (dx * dx + dy * dy).sqrt()
}

/// Precomputed `f64` camera projector avoiding repeated `view_proj_relative` matrix builds during
/// dense triangle/edge snap evaluation.
#[derive(Clone, Copy)]
struct ScreenProjector {
    vp: Mat4,
    r0: Vec4,
    r1: Vec4,
    r2: Vec4,
    r3: Vec4,
    cam_pos: Vec3,
    viewport_size: Vec2,
    is_ortho: bool,
}

impl ScreenProjector {
    fn new(camera: &Camera, viewport_size: Vec2) -> Option<Self> {
        if !viewport_size.is_finite() || viewport_size.x <= 0.0 || viewport_size.y <= 0.0 {
            return None;
        }
        let vp = camera.view_proj_relative(viewport_size);
        Some(Self {
            vp,
            r0: vp.row(0),
            r1: vp.row(1),
            r2: vp.row(2),
            r3: vp.row(3),
            cam_pos: camera.position_3d(),
            viewport_size,
            is_ortho: matches!(camera.projection, Projection::Ortho3D { .. }),
        })
    }

    #[inline]
    fn project_rel(&self, rel: Vec3) -> Option<Vec2> {
        if !rel.is_finite() {
            return None;
        }
        let clip = self.vp.mul_vec4(Vec4::new(rel.x, rel.y, rel.z, 1.0));
        if !clip.w.is_finite() || clip.w <= 1e-12 {
            return None;
        }
        let inv_w = 1.0 / clip.w;
        let ndc_x = clip.x * inv_w;
        let ndc_y = clip.y * inv_w;
        let ndc_z = clip.z * inv_w;
        if !ndc_x.is_finite() || !ndc_y.is_finite() || !ndc_z.is_finite() || ndc_z > 1.0 + 1e-9 {
            return None;
        }
        if self.is_ortho && ndc_z < -1e-9 {
            return None;
        }
        Some(Vec2::new(
            (ndc_x + 1.0) * 0.5 * self.viewport_size.x,
            (1.0 - ndc_y) * 0.5 * self.viewport_size.y,
        ))
    }

    #[inline]
    fn project(&self, world: Vec3) -> Option<Vec2> {
        if !world.is_finite() {
            return None;
        }
        self.project_rel(world - self.cam_pos)
    }

    /// Projector for BLAS-local vertices of an instance placed by `place`. Folds the rotation into
    /// the projection rows, so it is identical to [`Self::for_instance`] without rotation.
    #[inline]
    fn for_instance_placed(&self, place: &RigidTransform3, screen_pos: Vec2) -> InstProjector {
        let mut out = self.for_instance(place.translation, screen_pos);
        if place.has_rotation() {
            out.r0 = place.inverse_transform_vector(out.r0);
            out.r1 = place.inverse_transform_vector(out.r1);
            out.r2 = place.inverse_transform_vector(out.r2);
            out.r3 = place.inverse_transform_vector(out.r3);
        }
        out
    }

    #[inline]
    fn for_instance(&self, inst_origin: Vec3, screen_pos: Vec2) -> InstProjector {
        let rel = inst_origin - self.cam_pos;
        let half_w = 0.5 * self.viewport_size.x;
        let half_h = 0.5 * self.viewport_size.y;
        let ncx = (2.0 * screen_pos.x / self.viewport_size.x) - 1.0;
        let ncy = 1.0 - (2.0 * screen_pos.y / self.viewport_size.y);
        InstProjector {
            r0: Vec3::new(self.r0.x, self.r0.y, self.r0.z),
            r1: Vec3::new(self.r1.x, self.r1.y, self.r1.z),
            r2: Vec3::new(self.r2.x, self.r2.y, self.r2.z),
            r3: Vec3::new(self.r3.x, self.r3.y, self.r3.z),
            base_x: self.r0.x * rel.x + self.r0.y * rel.y + self.r0.z * rel.z + self.r0.w,
            base_y: self.r1.x * rel.x + self.r1.y * rel.y + self.r1.z * rel.z + self.r1.w,
            base_z: self.r2.x * rel.x + self.r2.y * rel.y + self.r2.z * rel.z + self.r2.w,
            base_w: self.r3.x * rel.x + self.r3.y * rel.y + self.r3.z * rel.z + self.r3.w,
            ncx,
            ncy,
            half_w,
            half_h,
            is_ortho: self.is_ortho,
        }
    }
}

/// Per-instance pre-translated screen projector evaluating squared pixel distance to the cursor
/// with zero `1.0 / cw` divisions and zero `sqrt()` for rejected vertices.
#[derive(Clone, Copy)]
struct InstProjector {
    r0: Vec3,
    r1: Vec3,
    r2: Vec3,
    r3: Vec3,
    base_x: f64,
    base_y: f64,
    base_z: f64,
    base_w: f64,
    ncx: f64,
    ncy: f64,
    half_w: f64,
    half_h: f64,
    is_ortho: bool,
}

impl InstProjector {
    /// Returns `Some(d2)` (exact squared screen distance in pixels) if `local_v` projects in
    /// front of the camera and within the annulus `[min_sq, max_sq]`, using a single division-free
    /// `ex² + ey² <= max_sq * cw²` reject test.
    #[inline]
    fn screen_dist_sq_in_annulus(&self, local_v: Vec3, min_sq: f64, max_sq: f64) -> Option<f64> {
        let cw =
            self.r3.x * local_v.x + self.r3.y * local_v.y + self.r3.z * local_v.z + self.base_w;
        if !cw.is_finite() || cw <= 1e-12 {
            return None;
        }
        let cx =
            self.r0.x * local_v.x + self.r0.y * local_v.y + self.r0.z * local_v.z + self.base_x;
        let ex = (cx - cw * self.ncx) * self.half_w;
        let cw2 = cw * cw;
        let ex2 = ex * ex;
        if ex2 > max_sq * cw2 {
            return None;
        }
        let cy =
            self.r1.x * local_v.x + self.r1.y * local_v.y + self.r1.z * local_v.z + self.base_y;
        let ey = (cw * self.ncy - cy) * self.half_h;
        let e2 = ex2 + ey * ey;
        if !e2.is_finite() || e2 > max_sq * cw2 || e2 < min_sq * cw2 {
            return None;
        }
        let cz =
            self.r2.x * local_v.x + self.r2.y * local_v.y + self.r2.z * local_v.z + self.base_z;
        if !cz.is_finite() || cz > cw * (1.0 + 1e-9) || (self.is_ortho && cz < -1e-9 * cw) {
            return None;
        }
        Some(e2 / cw2)
    }
}

/// Computes `(screen_dist_px, min_ray_t)` of 3D segment `(a, b)` relative to `proj` / `screen_pos`.
#[inline]
fn segment_screen_metrics(
    proj: &ScreenProjector,
    ray: Ray,
    screen_pos: Vec2,
    a: Vec3,
    b: Vec3,
    pa_opt: Option<Vec2>,
    pb_opt: Option<Vec2>,
) -> (f64, f64) {
    let ta = (a - ray.origin).dot(ray.direction);
    let tb = (b - ray.origin).dot(ray.direction);
    let min_t = ta.min(tb).max(0.0);
    if let (Some(pa), Some(pb)) = (pa_opt, pb_opt) {
        let d = point_to_segment_dist_2d(screen_pos, pa, pb);
        if d.is_finite() {
            return (d, min_t);
        }
    }
    let (pt, _, t_ray) = closest_ray_segment(ray, a, b);
    let d = proj
        .project(pt)
        .map_or(f64::INFINITY, |p| (p - screen_pos).length());
    (d, t_ray.max(0.0))
}

/// Clips segment `(a, b)` against `clip_planes` (`plane.signed_distance(p) >= 0` is kept).
fn clip_segment_planes(
    a: Vec3,
    b: Vec3,
    pick_id: PickId,
    instance_id: u32,
    clip_planes: &[Plane],
) -> Option<ClippedSegment> {
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let mut a_clipped = false;
    let mut b_clipped = false;
    let d = b - a;

    for plane in clip_planes {
        let da = plane.signed_distance(a);
        let db = plane.signed_distance(b);
        if da < -CLIP_EPS && db < -CLIP_EPS {
            return None;
        }
        if da >= -CLIP_EPS && db >= -CLIP_EPS {
            continue;
        }
        let denom = da - db;
        if denom.abs() <= 1e-18 {
            continue;
        }
        let t_cut = (da / denom).clamp(0.0, 1.0);
        if da < 0.0 {
            if t_cut > t0 {
                t0 = t_cut;
                a_clipped = true;
            }
        } else if t_cut < t1 {
            t1 = t_cut;
            b_clipped = true;
        }
        if t0 > t1 + 1e-12 {
            return None;
        }
    }
    Some(ClippedSegment {
        a: a + d * t0,
        b: a + d * t1,
        a_clipped,
        b_clipped,
        pick_id,
        instance_id,
        screen_dist_px: f64::INFINITY,
        min_ray_t: f64::INFINITY,
    })
}

/// Builds a conservative [`RayCone`] around `screen_pos` with radius `tolerance_px` logical pixels.
#[must_use]
pub fn camera_pick_cone(
    camera: &Camera,
    screen_pos: Vec2,
    viewport_size: Vec2,
    tolerance_px: f64,
) -> Option<RayCone> {
    let ray = camera.screen_ray(screen_pos, viewport_size)?;
    if !tolerance_px.is_finite() || tolerance_px <= 0.0 || viewport_size.y <= 0.0 {
        return None;
    }
    match camera.projection {
        Projection::Perspective3D { fov_y, near, .. } => {
            let fov = fov_y.clamp(1e-4, std::f64::consts::PI - 1e-4);
            let world_h_unit = 2.0 * (0.5 * fov).tan();
            let px_angle = (world_h_unit / viewport_size.y) * tolerance_px;
            // Account for off-center perspective foreshortening conservatively (~1.4x).
            let tan_half = (px_angle * 1.4).max(1e-6);
            let base_radius = near.max(1e-4) * tan_half;
            Some(RayCone {
                ray,
                base_radius,
                tan_half_angle: tan_half,
                max_t: 1e12,
            })
        }
        Projection::Ortho3D {
            view_height,
            near,
            far,
            ..
        } => {
            let upp = view_height.max(1e-9) / viewport_size.y;
            let span = (far - near).abs().max(1.0);
            Some(RayCone {
                ray,
                base_radius: upp * tolerance_px * 1.15,
                tan_half_angle: 0.0,
                max_t: span * 2.0,
            })
        }
        Projection::Ortho2D { .. } => None,
    }
}

/// Closest point on finite segment `(a, b)` to `ray`, returning `(seg_point, s_in_0_1, t_ray)`.
fn closest_ray_segment(ray: Ray, a: Vec3, b: Vec3) -> (Vec3, f64, f64) {
    let u = ray.direction;
    let v = b - a;
    let c_dot = v.length_squared();
    if c_dot <= 1e-24 {
        let t = (a - ray.origin).dot(u).max(0.0);
        return (a, 0.0, t);
    }
    let w = ray.origin - a;
    let b_dot = u.dot(v);
    let d_dot = u.dot(w);
    let e_dot = v.dot(w);
    let denom = c_dot - b_dot * b_dot;
    let s = if denom.abs() > 1e-18 {
        ((e_dot - b_dot * d_dot) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pt = a + v * s;
    let t = (pt - ray.origin).dot(u).max(0.0);
    (pt, s, t)
}

/// Finds a 3D crossing or T-junction intersection between two non-collinear segments `(a0, b0)`
/// and `(a1, b1)` within tolerance `tol`. Shared corner endpoints (`s ∈ {0,1}` and `t ∈ {0,1}`)
/// are excluded because those are already exact [`SnapKind::Endpoint`] anchors.
fn segment_segment_intersection(a0: Vec3, b0: Vec3, a1: Vec3, b1: Vec3, tol: f64) -> Option<Vec3> {
    let u = b0 - a0;
    let v = b1 - a1;
    let lu2 = u.length_squared();
    let lv2 = v.length_squared();
    if lu2 <= 1e-24 || lv2 <= 1e-24 {
        return None;
    }
    let w = a0 - a1;
    let a = lu2;
    let b = u.dot(v);
    let c = lv2;
    let d = u.dot(w);
    let e = v.dot(w);
    let denom = a * c - b * b;
    // Reject parallel/collinear segments (sin^2(theta) <= 1e-6).
    if denom <= 1e-6 * a * c {
        return None;
    }
    let s = (b * e - c * d) / denom;
    let t = (a * e - b * d) / denom;
    if !(-1e-6..=1.0 + 1e-6).contains(&s) || !(-1e-6..=1.0 + 1e-6).contains(&t) {
        return None;
    }
    let s_c = s.clamp(0.0, 1.0);
    let t_c = t.clamp(0.0, 1.0);
    let p0 = a0 + u * s_c;
    let p1 = a1 + v * t_c;
    if (p1 - p0).length_squared() > tol * tol {
        return None;
    }
    // Skip pure shared vertex corners (already covered with higher priority by Endpoint).
    let s_end = s_c < 1e-4 || s_c > 1.0 - 1e-4;
    let t_end = t_c < 1e-4 || t_c > 1.0 - 1e-4;
    if s_end && t_end {
        return None;
    }
    Some((p0 + p1) * 0.5)
}

/// Computes the 3D circumcenter of 3 non-collinear points `p0, p1, p2` (for circular/arc CAD
/// edge-loop center detection).
fn circumcenter_3d(p0: Vec3, p1: Vec3, p2: Vec3) -> Option<(Vec3, f64)> {
    let a = p1 - p0;
    let b = p2 - p0;
    let cross = a.cross(b);
    let denom = 2.0 * cross.length_squared();
    if !denom.is_finite() || denom <= 1e-18 {
        return None;
    }
    let a2 = a.length_squared();
    let b2 = b.length_squared();
    let offset = (cross.cross(a) * b2 + b.cross(cross) * a2) / denom;
    if !offset.is_finite() {
        return None;
    }
    let center = p0 + offset;
    let radius = offset.length();
    (radius.is_finite() && radius > 1e-9).then_some((center, radius))
}

/// Attempts to detect a circular/arc center from edges in `edges` sharing a radius within `1e-3`.
fn detect_arc_center(edges: &[ClippedSegment]) -> Option<(Vec3, PickId, u32)> {
    if edges.len() < 3 {
        return None;
    }
    let sample = edges.get(..edges.len().min(24))?;
    for (i, e0) in sample.iter().enumerate() {
        let len0 = (e0.b - e0.a).length();
        if len0 <= 1e-9 {
            continue;
        }
        let eps_sq = (len0 * 1e-3) * (len0 * 1e-3);
        let len_min_sq = (len0 * 0.95) * (len0 * 0.95);
        let len_max_sq = (len0 * 1.05) * (len0 * 1.05);
        // Find two edges chained to e0.b (p0 -> p1 -> p2 -> p3) with matching chord lengths.
        for (j, e1) in sample.iter().enumerate() {
            if j == i || e1.instance_id != e0.instance_id {
                continue;
            }
            let p2 = if (e1.a - e0.b).length_squared() <= eps_sq {
                e1.b
            } else if (e1.b - e0.b).length_squared() <= eps_sq {
                e1.a
            } else {
                continue;
            };
            let len1_sq = (p2 - e0.b).length_squared();
            if len1_sq < len_min_sq || len1_sq > len_max_sq {
                continue;
            }
            let Some((center, radius)) = circumcenter_3d(e0.a, e0.b, p2) else {
                continue;
            };
            // Verify a third chord confirms the same circle (avoids triggering on 90° box corners).
            let Some(plane_n) = (e0.b - e0.a).cross(p2 - e0.b).normalized() else {
                continue;
            };
            for (k, e2) in sample.iter().enumerate() {
                if k == i || k == j || e2.instance_id != e0.instance_id {
                    continue;
                }
                let p3 = if (e2.a - p2).length_squared() <= eps_sq {
                    e2.b
                } else if (e2.b - p2).length_squared() <= eps_sq {
                    e2.a
                } else {
                    continue;
                };
                if (p3 - e0.a).length_squared() <= eps_sq {
                    continue;
                }
                let in_plane = (p3 - e0.a).dot(plane_n).abs() <= radius * 1e-3;
                let on_circle = ((p3 - center).length() - radius).abs() <= radius * 2e-3;
                let chord_sq = (p3 - p2).length_squared();
                let chord_ok = chord_sq >= len_min_sq && chord_sq <= len_max_sq;
                // Exclude right-angle square corners (chord / radius == sqrt(2) -> 4-gon).
                let is_box_corner =
                    (len0 - radius * std::f64::consts::SQRT_2).abs() < radius * 0.02;
                if in_plane && on_circle && chord_ok && !is_box_corner {
                    return Some((center, e0.pick_id, e0.instance_id));
                }
            }
        }
    }
    None
}

/// Checks whether candidate world point `pt` is unoccluded from `ray.origin` on an already-built
/// `SceneBvh` when `visible_only` is enabled, resolving repeated shadow checks behind the same
/// surface via `occluder_hint`.
fn is_point_visible_built(
    bvh: &SceneBvh,
    ray_origin: Vec3,
    pt: Vec3,
    clip_planes: &[Plane],
    visible_only: bool,
    occluder_hint: &mut OccluderHint,
) -> bool {
    if !visible_only {
        return true;
    }
    let delta = pt - ray_origin;
    let dist_sq = delta.length_squared();
    if !dist_sq.is_finite() || dist_sq <= 1e-18 {
        return true;
    }
    let dist = dist_sq.sqrt();
    let inv_dist = 1.0 / dist;
    let dir = Vec3::new(delta.x * inv_dist, delta.y * inv_dist, delta.z * inv_dist);
    if !dir.is_finite() {
        return false;
    }
    let test_ray = Ray {
        origin: ray_origin,
        direction: dir,
    };
    let eps = (dist * 1e-4).max(1e-5);
    let max_t = (dist - eps).max(0.0);
    if max_t <= 0.0 {
        return true;
    }
    if occluder_hint.test_cached_triangles_mut(test_ray, clip_planes, max_t) {
        return false;
    }
    #[cfg(feature = "profiling")]
    LAST_OCCLUSION_RAYCASTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    !bvh.raycast_any_hinted_built(test_ray, clip_planes, max_t, occluder_hint)
}

/// Checks whether candidate world point `pt` is unoccluded from `ray.origin` when `visible_only`
/// is enabled, resolving repeated shadow checks behind the same surface via `occluder_hint`.
fn is_point_visible(
    bvh: &mut SceneBvh,
    ray_origin: Vec3,
    pt: Vec3,
    clip_planes: &[Plane],
    visible_only: bool,
    occluder_hint: &mut OccluderHint,
) -> bool {
    if !visible_only {
        return true;
    }
    bvh.ensure_built();
    is_point_visible_built(
        bvh,
        ray_origin,
        pt,
        clip_planes,
        visible_only,
        occluder_hint,
    )
}

/// Exact front-triangle plane seal established when the unclipped center-hit triangle completely
/// covers the entire screen pick disk (`tolerance_px * 1.15`). Any geometry strictly behind this
/// plane inside the pick disk is mathematically guaranteed to be occluded.
#[derive(Clone, Copy)]
struct SealedPlane {
    point: Vec3,
    normal: Vec3,
    eps: f64,
    max_t: f64,
}

impl SealedPlane {
    fn from_hit(
        hit: RayHit,
        proj: &ScreenProjector,
        camera: &Camera,
        screen_pos: Vec2,
        viewport_size: Vec2,
        tolerance_px: f64,
        clip_planes: &[Plane],
    ) -> Option<Self> {
        let [v0, v1, v2] = hit.vertices;
        if !clip_planes.is_empty() {
            for plane in clip_planes {
                if plane.signed_distance(v0) < -CLIP_EPS
                    || plane.signed_distance(v1) < -CLIP_EPS
                    || plane.signed_distance(v2) < -CLIP_EPS
                {
                    return None;
                }
            }
        }
        let sa = proj.project(v0)?;
        let sb = proj.project(v1)?;
        let sc = proj.project(v2)?;
        let area2 = (sb.x - sa.x) * (sc.y - sa.y) - (sb.y - sa.y) * (sc.x - sa.x);
        if !area2.is_finite() || area2.abs() <= 1e-6 {
            return None;
        }
        let c0 = (sb.x - sa.x) * (screen_pos.y - sa.y) - (sb.y - sa.y) * (screen_pos.x - sa.x);
        let c1 = (sc.x - sb.x) * (screen_pos.y - sb.y) - (sc.y - sb.y) * (screen_pos.x - sb.x);
        let c2 = (sa.x - sc.x) * (screen_pos.y - sc.y) - (sa.y - sc.y) * (screen_pos.x - sc.x);
        let inside = (c0 >= 0.0 && c1 >= 0.0 && c2 >= 0.0) || (c0 <= 0.0 && c1 <= 0.0 && c2 <= 0.0);
        if !inside {
            return None;
        }
        let margin_px = tolerance_px + 1e-3;
        if point_to_segment_dist_2d(screen_pos, sa, sb) <= margin_px
            || point_to_segment_dist_2d(screen_pos, sb, sc) <= margin_px
            || point_to_segment_dist_2d(screen_pos, sc, sa) <= margin_px
        {
            return None;
        }
        let eps = (hit.t * 1e-4).max(1e-5);
        let mut max_t = hit.t + eps;
        let corners = [
            Vec2::new(screen_pos.x - margin_px, screen_pos.y - margin_px),
            Vec2::new(screen_pos.x + margin_px, screen_pos.y - margin_px),
            Vec2::new(screen_pos.x - margin_px, screen_pos.y + margin_px),
            Vec2::new(screen_pos.x + margin_px, screen_pos.y + margin_px),
        ];
        for corner in corners {
            let Some(r) = camera.screen_ray(corner, viewport_size) else {
                max_t = f64::INFINITY;
                break;
            };
            let denom = r.direction.dot(hit.normal);
            if denom.abs() <= 1e-3 {
                max_t = f64::INFINITY;
                break;
            }
            let tc = (hit.point - r.origin).dot(hit.normal) / denom;
            if !tc.is_finite() || tc <= 0.0 {
                max_t = f64::INFINITY;
                break;
            }
            if tc + eps > max_t {
                max_t = tc + eps;
            }
        }
        Some(Self {
            point: hit.point,
            normal: hit.normal,
            eps,
            max_t,
        })
    }

    #[inline]
    fn is_point_behind(&self, p: Vec3) -> bool {
        (p - self.point).dot(self.normal) < -self.eps
    }

    #[inline]
    fn is_bounds_behind(&self, b: Bounds3) -> bool {
        let p_max = Vec3::new(
            if self.normal.x >= 0.0 {
                b.max.x
            } else {
                b.min.x
            },
            if self.normal.y >= 0.0 {
                b.max.y
            } else {
                b.min.y
            },
            if self.normal.z >= 0.0 {
                b.max.z
            } else {
                b.min.z
            },
        );
        (p_max - self.point).dot(self.normal) < -self.eps
    }
}

/// Tightens `frustum` depth (and optional front-triangle seal plane) when `visible_only` is
/// enabled and the center cursor ray hits a solid front surface at `hit.t`, pruning hidden rear
/// rooms while preserving tilted corners and foreground silhouettes inside the pick box.
#[inline]
fn tightened_frustum(
    mut frustum: PickFrustum,
    camera: &Camera,
    viewport_size: Vec2,
    tolerance_px: f64,
    center_hit: Option<RayHit>,
    sealed: Option<SealedPlane>,
    visible_only: bool,
) -> PickFrustum {
    if !visible_only {
        return frustum;
    }
    let Some(hit) = center_hit else {
        return frustum;
    };
    let r_px = match camera.projection {
        Projection::Perspective3D { fov_y, .. } => {
            let fov = fov_y.clamp(1e-4, std::f64::consts::PI - 1e-4);
            let world_h_unit = 2.0 * (0.5 * fov).tan();
            hit.t.max(0.0) * (world_h_unit / viewport_size.y) * tolerance_px
        }
        Projection::Ortho3D { view_height, .. } => {
            (view_height.max(1e-9) / viewport_size.y) * tolerance_px
        }
        Projection::Ortho2D { .. } => 0.0,
    };
    let cos_theta = hit.normal.dot(frustum.ray.direction).abs().clamp(0.25, 1.0);
    let tan_tilt = ((1.0 - cos_theta * cos_theta).max(0.0).sqrt() / cos_theta).clamp(0.5, 2.0);
    let margin = (r_px * tan_tilt * 1.15).max(hit.t * 1e-3).max(1e-3);
    frustum = frustum.with_max_t(hit.t + margin);
    if let Some(s) = sealed {
        frustum = frustum
            .with_max_t(s.max_t)
            .with_world_half_space(s.point, s.normal, s.eps);
    }
    frustum
}

enum FrontSweepResult {
    Endpoint(SnapResult),
    Segments(Vec<ClippedSegment>),
}

/// Compact 32-byte endpoint candidate stored during fast frustum sweeps (avoiding `sqrt()` and
/// 112-byte `SnapResult` shuffling when hundreds of vertices fall inside a pick ring).
#[derive(Clone, Copy)]
struct CompactEp {
    d2: f64,
    ray_t: f64,
    pick_id: PickId,
    inst_id: u32,
    vi: u32,
}

#[inline]
fn cmp_compact_ep(a: &CompactEp, b: &CompactEp) -> std::cmp::Ordering {
    a.d2.total_cmp(&b.d2)
        .then_with(|| a.ray_t.total_cmp(&b.ray_t))
        .then_with(|| a.pick_id.to_u64().cmp(&b.pick_id.to_u64()))
        .then_with(|| a.inst_id.cmp(&b.inst_id))
}

#[inline]
fn compact_to_snap(ep: CompactEp, bvh: &SceneBvh) -> Option<SnapResult> {
    let inst = bvh.instance(ep.inst_id as usize)?;
    let local_v = inst.blas().vertex(ep.vi)?;
    let pos = inst.to_world(local_v);
    if !pos.is_finite() {
        return None;
    }
    Some(SnapResult {
        kind: SnapKind::Endpoint,
        position: pos,
        normal: None,
        screen_distance_px: ep.d2.sqrt(),
        ray_t: ep.ray_t,
        pick_id: ep.pick_id,
        instance_id: Some(ep.inst_id),
    })
}

/// Sweeps `frustum` in global front-to-back order using two tight concentric screen-space rings
/// (`0.25x` and `0.55x`, then full `tolerance_px`) with division-free per-instance projection,
/// 32-byte `CompactEp` O(N) top-K extraction, dynamic screen-frustum tightening inside every ring,
/// and globally-sorted deferred visibility verification.
#[allow(clippy::too_many_arguments)]
fn sweep_frustum_segments_or_endpoint(
    bvh: &mut SceneBvh,
    proj: &ScreenProjector,
    screen_pos: Vec2,
    tolerance_px: f64,
    frustum: PickFrustum,
    clip_planes: &[Plane],
    layer_filter: Option<u16>,
    require_non_none_pick: bool,
    sealed: Option<SealedPlane>,
    center_hit: Option<RayHit>,
    visible_only: bool,
    resolve_endpoints: bool,
    collect_segments: bool,
    occluder_hint: &mut OccluderHint,
) -> FrontSweepResult {
    bvh.ensure_built();
    let bvh_ref: &SceneBvh = bvh;
    let ray = frustum.ray;
    let fallback_screen_limit = tolerance_px * 1.15;
    let has_clips = !clip_planes.is_empty();

    let accepts_pick = |pid: PickId| -> bool {
        (!require_non_none_pick || !pid.is_none()) && layer_filter.is_none_or(|l| pid.layer == l)
    };

    const MAX_STACK_VERT_BITS: usize = 8192;
    const EAGER_OCC_BUDGET: usize = 4;

    let mut seen_endpoints: FastHashSet<(u32, [u64; 3])> = FastHashSet::default();
    let mut vert_bits = [0u64; MAX_STACK_VERT_BITS / 64];
    let mut seen_vert_set: FastHashSet<u32> = FastHashSet::default();

    let push_ep = |pt: Vec3,
                   p_opt: Option<Vec2>,
                   pick_id: PickId,
                   inst_id: u32,
                   min_px_sq: f64,
                   max_px_sq: f64,
                   dst: &mut Vec<SnapResult>,
                   seen_endpoints: &mut FastHashSet<(u32, [u64; 3])>| {
        if !pt.is_finite() || !accepts_pick(pick_id) {
            return;
        }
        let Some(p) = p_opt.or_else(|| proj.project(pt)) else {
            return;
        };
        let dx = p.x - screen_pos.x;
        let dy = p.y - screen_pos.y;
        let d2 = dx * dx + dy * dy;
        if !d2.is_finite() || d2 > max_px_sq || d2 < min_px_sq {
            return;
        }
        let ray_t = (pt - ray.origin).dot(ray.direction);
        if !ray_t.is_finite() || ray_t < 0.0 {
            return;
        }
        if !seen_endpoints.insert((inst_id, vec3_exact_key(pt))) {
            return;
        }
        dst.push(SnapResult {
            kind: SnapKind::Endpoint,
            position: pt,
            normal: None,
            screen_distance_px: d2.sqrt(),
            ray_t,
            pick_id,
            instance_id: Some(inst_id),
        });
    };

    let center_inst = center_hit
        .and_then(|hit| bvh_ref.instance(hit.instance_id as usize))
        .filter(|inst| inst.visible);
    let center_inst_id = center_inst.map(|inst| inst.instance_id);

    let mut inst_compact: Vec<CompactEp> = Vec::new();
    let mut deferred_compact: Vec<CompactEp> = Vec::new();
    let mut inst_clipped_eps: Vec<SnapResult> = Vec::new();
    let mut deferred_clipped_eps: Vec<SnapResult> = Vec::new();

    // Pass 0 (Concentric inner rings: 0.24x, 0.50x, and 0.78x of tolerance_px): search only
    // vertices inside tight frustums with zero-division InstProjector, 32-byte CompactEp O(N)
    // top-K extraction, stack bitset dedup, and dynamic screen-frustum tightening on hits.
    let mut verified_inner_r = 0.0_f64;
    if resolve_endpoints && tolerance_px > 1.0 {
        let mut ring_radii = [0.0_f64; 3];
        let mut ring_count = 0usize;
        for frac in [0.24_f64, 0.50_f64, 0.78_f64] {
            let r = (tolerance_px * frac).max(0.5);
            if r < tolerance_px - 0.1
                && (ring_count == 0
                    || r > ring_radii
                        .get(ring_count.saturating_sub(1))
                        .copied()
                        .unwrap_or(0.0)
                        + 0.25)
                && let Some(slot) = ring_radii.get_mut(ring_count)
            {
                *slot = r;
                ring_count += 1;
            }
        }
        if let Some(active_rings) = ring_radii.get(..ring_count) {
            for &r_ring in active_rings {
                let min_sq = if verified_inner_r > 0.0 {
                    let m = (verified_inner_r - 1e-6).max(0.0);
                    m * m
                } else {
                    0.0
                };
                let mut cur_max_sq = r_ring * r_ring;
                let mut ring = frustum;
                ring.tighten_screen_box(proj.vp, screen_pos, proj.viewport_size, r_ring + 0.05);

                let mut best_ring_compact: Option<CompactEp> = None;
                let mut best_ring_snap: Option<SnapResult> = None;
                let mut eager_left = EAGER_OCC_BUDGET;
                deferred_compact.clear();
                deferred_clipped_eps.clear();

                let mut scan_ring_inst =
                    |inst: &iletki_core::SceneInstance, f_cur: &mut PickFrustum| {
                        let origin = inst.origin;
                        let place = inst.transform();
                        let inst_id = inst.instance_id;
                        let blas = inst.blas();
                        let max_sq = cur_max_sq;
                        let f_ro: &PickFrustum = f_cur;

                        if !has_clips {
                            let iproj = proj.for_instance_placed(&place, screen_pos);
                            let base_ray_t = (origin - ray.origin).dot(ray.direction);
                            let rdir = place.inverse_transform_vector(ray.direction);
                            let vcount = blas.vertex_count();
                            let use_bits = vcount <= MAX_STACK_VERT_BITS;
                            if use_bits {
                                let words = vcount.div_ceil(64);
                                if let Some(slice) = vert_bits.get_mut(..words) {
                                    slice.fill(0);
                                }
                            } else if !seen_vert_set.is_empty() {
                                seen_vert_set.clear();
                            }
                            let mut mark_vert = |vi: u32| -> bool {
                                if use_bits {
                                    let wi = (vi as usize) >> 6;
                                    let bit = 1u64 << (vi & 63);
                                    if let Some(w) = vert_bits.get_mut(wi) {
                                        if (*w & bit) != 0 {
                                            return false;
                                        }
                                        *w |= bit;
                                        true
                                    } else {
                                        true
                                    }
                                } else {
                                    seen_vert_set.insert(vi)
                                }
                            };
                            inst_compact.clear();
                            if blas.edge_count() > 0 {
                                blas.visit_edges_indexed_in_frustum_while_transformed(
                                    f_ro,
                                    &place,
                                    |[v0, v1], a, b, pick_id| {
                                        if !accepts_pick(pick_id) {
                                            return true;
                                        }
                                        for (vi, local_v) in [(v0, a), (v1, b)] {
                                            if !mark_vert(vi) {
                                                continue;
                                            }
                                            if let Some(d2) = iproj
                                                .screen_dist_sq_in_annulus(local_v, min_sq, max_sq)
                                            {
                                                let ray_t = base_ray_t + local_v.dot(rdir);
                                                if ray_t.is_finite()
                                                    && ray_t >= 0.0
                                                    && sealed.is_none_or(|s| {
                                                        !s.is_point_behind(
                                                            place.transform_point(local_v),
                                                        )
                                                    })
                                                {
                                                    inst_compact.push(CompactEp {
                                                        d2,
                                                        ray_t,
                                                        pick_id,
                                                        inst_id,
                                                        vi,
                                                    });
                                                }
                                            }
                                        }
                                        true
                                    },
                                );
                            } else {
                                blas.visit_triangles_indexed_in_frustum_while_transformed(
                                    f_ro,
                                    &place,
                                    |[v0, v1, v2], a, b, c, pick_id| {
                                        if !accepts_pick(pick_id) {
                                            return true;
                                        }
                                        for (vi, local_v) in [(v0, a), (v1, b), (v2, c)] {
                                            if !mark_vert(vi) {
                                                continue;
                                            }
                                            if let Some(d2) = iproj
                                                .screen_dist_sq_in_annulus(local_v, min_sq, max_sq)
                                            {
                                                let ray_t = base_ray_t + local_v.dot(rdir);
                                                if ray_t.is_finite()
                                                    && ray_t >= 0.0
                                                    && sealed.is_none_or(|s| {
                                                        !s.is_point_behind(
                                                            place.transform_point(local_v),
                                                        )
                                                    })
                                                {
                                                    inst_compact.push(CompactEp {
                                                        d2,
                                                        ray_t,
                                                        pick_id,
                                                        inst_id,
                                                        vi,
                                                    });
                                                }
                                            }
                                        }
                                        true
                                    },
                                );
                            }

                            if !inst_compact.is_empty() {
                                if eager_left > 0 {
                                    // O(N) top-K extraction: we check at most `eager_left` (<= 4)
                                    // endpoints eagerly, so sorting 800+ elements is wasted work!
                                    let k = inst_compact.len().min(eager_left);
                                    if inst_compact.len() > k {
                                        inst_compact.select_nth_unstable_by(k - 1, cmp_compact_ep);
                                    }
                                    if let Some(top_k) = inst_compact.get_mut(..k) {
                                        top_k.sort_by(cmp_compact_ep);
                                    }
                                    let mut won = false;
                                    let mut checked = 0usize;
                                    while checked < k {
                                        let Some(&cand) = inst_compact.get(checked) else {
                                            break;
                                        };
                                        if let Some(best) = best_ring_compact
                                            && cmp_compact_ep(&cand, &best)
                                                != std::cmp::Ordering::Less
                                        {
                                            won = true;
                                            break;
                                        }
                                        eager_left -= 1;
                                        checked += 1;
                                        if let Some(local_v) = blas.vertex(cand.vi) {
                                            let wv = place.transform_point(local_v);
                                            if is_point_visible_built(
                                                bvh_ref,
                                                ray.origin,
                                                wv,
                                                clip_planes,
                                                visible_only,
                                                occluder_hint,
                                            ) {
                                                best_ring_compact = Some(cand);
                                                let r_tight = cand.d2.sqrt() + 1e-3;
                                                cur_max_sq = cand.d2 + 1e-9;
                                                f_cur.tighten_screen_box(
                                                    proj.vp,
                                                    screen_pos,
                                                    proj.viewport_size,
                                                    r_tight,
                                                );
                                                won = true;
                                                break;
                                            }
                                        }
                                    }
                                    if !won
                                        && checked < inst_compact.len()
                                        && let Some(rem) = inst_compact.get(checked..)
                                    {
                                        for &cand in rem {
                                            if best_ring_compact.is_none_or(|best| {
                                                cmp_compact_ep(&cand, &best)
                                                    == std::cmp::Ordering::Less
                                            }) {
                                                deferred_compact.push(cand);
                                            }
                                        }
                                    }
                                } else {
                                    for &cand in &inst_compact {
                                        if best_ring_compact.is_none_or(|best| {
                                            cmp_compact_ep(&cand, &best) == std::cmp::Ordering::Less
                                        }) {
                                            deferred_compact.push(cand);
                                        }
                                    }
                                }
                                inst_compact.clear();
                            }
                            return;
                        }

                        // Clipped path (`!clip_planes.is_empty()`): exact plane cuts.
                        inst_clipped_eps.clear();
                        if blas.edge_count() > 0 {
                            blas.visit_edges_indexed_in_frustum_while_transformed(
                                f_ro,
                                &place,
                                |_, a, b, pick_id| {
                                    if !accepts_pick(pick_id) {
                                        return true;
                                    }
                                    let wa = place.transform_point(a);
                                    let wb = place.transform_point(b);
                                    if let Some(s) = sealed
                                        && s.is_point_behind(wa)
                                        && s.is_point_behind(wb)
                                    {
                                        return true;
                                    }
                                    if let Some(seg) = clip_segment_planes(
                                        wa,
                                        wb,
                                        pick_id,
                                        inst_id,
                                        inst.clip_planes(clip_planes),
                                    ) {
                                        push_ep(
                                            seg.a,
                                            None,
                                            seg.pick_id,
                                            inst_id,
                                            min_sq,
                                            max_sq,
                                            &mut inst_clipped_eps,
                                            &mut seen_endpoints,
                                        );
                                        push_ep(
                                            seg.b,
                                            None,
                                            seg.pick_id,
                                            inst_id,
                                            min_sq,
                                            max_sq,
                                            &mut inst_clipped_eps,
                                            &mut seen_endpoints,
                                        );
                                    }
                                    true
                                },
                            );
                        } else {
                            blas.visit_triangles_indexed_in_frustum_while_transformed(
                                f_ro,
                                &place,
                                |_, a, b, c, pick_id| {
                                    if !accepts_pick(pick_id) {
                                        return true;
                                    }
                                    let a = place.transform_point(a);
                                    let b = place.transform_point(b);
                                    let c = place.transform_point(c);
                                    if let Some(s) = sealed
                                        && s.is_point_behind(a)
                                        && s.is_point_behind(b)
                                        && s.is_point_behind(c)
                                    {
                                        return true;
                                    }
                                    for (p0, p1) in [(a, b), (b, c), (c, a)] {
                                        if let Some(seg) = clip_segment_planes(
                                            p0,
                                            p1,
                                            pick_id,
                                            inst_id,
                                            inst.clip_planes(clip_planes),
                                        ) {
                                            push_ep(
                                                seg.a,
                                                None,
                                                seg.pick_id,
                                                inst_id,
                                                min_sq,
                                                max_sq,
                                                &mut inst_clipped_eps,
                                                &mut seen_endpoints,
                                            );
                                            push_ep(
                                                seg.b,
                                                None,
                                                seg.pick_id,
                                                inst_id,
                                                min_sq,
                                                max_sq,
                                                &mut inst_clipped_eps,
                                                &mut seen_endpoints,
                                            );
                                        }
                                    }
                                    true
                                },
                            );
                        }
                        if !inst_clipped_eps.is_empty() {
                            if eager_left > 0 {
                                let k = inst_clipped_eps.len().min(eager_left);
                                if inst_clipped_eps.len() > k {
                                    inst_clipped_eps
                                        .select_nth_unstable_by(k - 1, cmp_snap_candidate);
                                }
                                if let Some(top_k) = inst_clipped_eps.get_mut(..k) {
                                    top_k.sort_by(cmp_snap_candidate);
                                }
                                let mut won = false;
                                let mut checked = 0usize;
                                while checked < k {
                                    let Some(&cand) = inst_clipped_eps.get(checked) else {
                                        break;
                                    };
                                    if let Some(best) = best_ring_snap
                                        && cmp_snap_candidate(&cand, &best)
                                            != std::cmp::Ordering::Less
                                    {
                                        won = true;
                                        break;
                                    }
                                    eager_left -= 1;
                                    checked += 1;
                                    if is_point_visible_built(
                                        bvh_ref,
                                        ray.origin,
                                        cand.position,
                                        clip_planes,
                                        visible_only,
                                        occluder_hint,
                                    ) {
                                        best_ring_snap = Some(cand);
                                        let r_tight = cand.screen_distance_px + 1e-3;
                                        cur_max_sq = cand.screen_distance_px
                                            * cand.screen_distance_px
                                            + 1e-9;
                                        f_cur.tighten_screen_box(
                                            proj.vp,
                                            screen_pos,
                                            proj.viewport_size,
                                            r_tight,
                                        );
                                        won = true;
                                        break;
                                    }
                                }
                                if !won
                                    && checked < inst_clipped_eps.len()
                                    && let Some(rem) = inst_clipped_eps.get(checked..)
                                {
                                    for &cand in rem {
                                        if best_ring_snap.is_none_or(|best| {
                                            cmp_snap_candidate(&cand, &best)
                                                == std::cmp::Ordering::Less
                                        }) {
                                            deferred_clipped_eps.push(cand);
                                        }
                                    }
                                }
                            } else {
                                for &cand in &inst_clipped_eps {
                                    if best_ring_snap.is_none_or(|best| {
                                        cmp_snap_candidate(&cand, &best) == std::cmp::Ordering::Less
                                    }) {
                                        deferred_clipped_eps.push(cand);
                                    }
                                }
                            }
                            inst_clipped_eps.clear();
                        }
                    };

                if let Some(cinst) = center_inst {
                    let wb = cinst.world_bounds();
                    if sealed.is_none_or(|s| !s.is_bounds_behind(wb))
                        && ring.intersects_bounds(wb).is_some()
                    {
                        scan_ring_inst(cinst, &mut ring);
                    }
                }
                bvh_ref.visit_instances_in_frustum_built(&mut ring, |inst, f_cur| {
                    if center_inst_id == Some(inst.instance_id) {
                        return true;
                    }
                    if let Some(s) = sealed
                        && s.is_bounds_behind(inst.world_bounds())
                    {
                        return true;
                    }
                    scan_ring_inst(inst, f_cur);
                    true
                });

                if !has_clips {
                    if !deferred_compact.is_empty() {
                        if let Some(best) = best_ring_compact {
                            deferred_compact.retain(|cand| {
                                cmp_compact_ep(cand, &best) == std::cmp::Ordering::Less
                            });
                        }
                        if !deferred_compact.is_empty() {
                            deferred_compact.sort_by(cmp_compact_ep);
                            for &cand in &deferred_compact {
                                if let Some(inst) = bvh_ref.instance(cand.inst_id as usize)
                                    && let Some(local_v) = inst.blas().vertex(cand.vi)
                                    && is_point_visible_built(
                                        bvh_ref,
                                        ray.origin,
                                        inst.to_world(local_v),
                                        clip_planes,
                                        visible_only,
                                        occluder_hint,
                                    )
                                {
                                    best_ring_compact = Some(cand);
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(win_c) = best_ring_compact
                        && let Some(win) = compact_to_snap(win_c, bvh_ref)
                    {
                        return FrontSweepResult::Endpoint(win);
                    }
                } else {
                    if !deferred_clipped_eps.is_empty() {
                        if let Some(best) = best_ring_snap {
                            deferred_clipped_eps.retain(|cand| {
                                cmp_snap_candidate(cand, &best) == std::cmp::Ordering::Less
                            });
                        }
                        if !deferred_clipped_eps.is_empty() {
                            deferred_clipped_eps.sort_by(cmp_snap_candidate);
                            if let Some(&win) = deferred_clipped_eps.iter().find(|&&cand| {
                                is_point_visible_built(
                                    bvh_ref,
                                    ray.origin,
                                    cand.position,
                                    clip_planes,
                                    visible_only,
                                    occluder_hint,
                                )
                            }) {
                                best_ring_snap = Some(win);
                            }
                        }
                    }
                    if let Some(win) = best_ring_snap {
                        return FrontSweepResult::Endpoint(win);
                    }
                }
                verified_inner_r = r_ring;
            }
        }
    }

    // Pass 1 (Full tolerance frustum): collect remaining endpoints (skipping inner rings already
    // verified occluded) and front-to-back candidate segments for lower tiers.
    let min_ep_sq = if verified_inner_r > 0.0 {
        let m = (verified_inner_r - 1e-6).max(0.0);
        m * m
    } else {
        0.0
    };
    let max_ep_sq = tolerance_px * tolerance_px;
    let mut active = frustum;
    if !collect_segments {
        active.tighten_screen_box(proj.vp, screen_pos, proj.viewport_size, tolerance_px + 0.05);
    }
    let mut out = Vec::new();
    let mut seen_tri_edges: FastHashSet<u64> = FastHashSet::default();
    let edge_idx_key = |v0: u32, v1: u32| -> u64 {
        let (lo, hi) = if v0 <= v1 { (v0, v1) } else { (v1, v0) };
        (u64::from(lo) << 32) | u64::from(hi)
    };
    deferred_compact.clear();
    deferred_clipped_eps.clear();

    let mut visit_full_instance = |inst: &iletki_core::SceneInstance,
                                   f_cur: &PickFrustum|
     -> bool {
        if collect_segments && out.len() >= MAX_CONE_EDGES {
            return false;
        }
        if let Some(s) = sealed
            && s.is_bounds_behind(inst.world_bounds())
        {
            return true;
        }
        let origin = inst.origin;
        let place = inst.transform();
        let inst_rel = origin - proj.cam_pos;
        let inst_id = inst.instance_id;
        let blas = inst.blas();
        let vcount = blas.vertex_count();
        let use_bits = vcount <= MAX_STACK_VERT_BITS;
        if resolve_endpoints && !has_clips {
            if use_bits {
                let words = vcount.div_ceil(64);
                if let Some(slice) = vert_bits.get_mut(..words) {
                    slice.fill(0);
                }
            } else if !seen_vert_set.is_empty() {
                seen_vert_set.clear();
            }
        }
        let mut mark_vert = |vi: u32| -> bool {
            if use_bits {
                let wi = (vi as usize) >> 6;
                let bit = 1u64 << (vi & 63);
                if let Some(w) = vert_bits.get_mut(wi) {
                    if (*w & bit) != 0 {
                        return false;
                    }
                    *w |= bit;
                    true
                } else {
                    true
                }
            } else {
                seen_vert_set.insert(vi)
            }
        };
        if blas.edge_count() > 0 {
            if !has_clips && !collect_segments {
                let iproj = proj.for_instance_placed(&place, screen_pos);
                let base_ray_t = (origin - ray.origin).dot(ray.direction);
                let rdir = place.inverse_transform_vector(ray.direction);
                blas.visit_edges_indexed_in_frustum_while_transformed(
                    f_cur,
                    &place,
                    |[v0, v1], a, b, pick_id| {
                        if !accepts_pick(pick_id) {
                            return true;
                        }
                        for (vi, local_v) in [(v0, a), (v1, b)] {
                            if !mark_vert(vi) {
                                continue;
                            }
                            if let Some(d2) =
                                iproj.screen_dist_sq_in_annulus(local_v, min_ep_sq, max_ep_sq)
                            {
                                let ray_t = base_ray_t + local_v.dot(rdir);
                                if ray_t.is_finite()
                                    && ray_t >= 0.0
                                    && sealed.is_none_or(|s| {
                                        !s.is_point_behind(place.transform_point(local_v))
                                    })
                                {
                                    deferred_compact.push(CompactEp {
                                        d2,
                                        ray_t,
                                        pick_id,
                                        inst_id,
                                        vi,
                                    });
                                }
                            }
                        }
                        true
                    },
                );
            } else if !has_clips {
                let base_ray_t = (origin - ray.origin).dot(ray.direction);
                let rdir = place.inverse_transform_vector(ray.direction);
                blas.visit_edges_indexed_in_frustum_while_transformed(
                    f_cur,
                    &place,
                    |[v0, v1], a, b, pick_id| {
                        if out.len() >= MAX_CONE_EDGES {
                            return false;
                        }
                        if !accepts_pick(pick_id) {
                            return true;
                        }
                        let wa = place.transform_point(a);
                        let wb = place.transform_point(b);
                        if let Some(s) = sealed
                            && s.is_point_behind(wa)
                            && s.is_point_behind(wb)
                        {
                            return true;
                        }
                        let pa = proj.project_rel(inst_rel + place.transform_vector(a));
                        let pb = proj.project_rel(inst_rel + place.transform_vector(b));
                        if let (Some(sa), Some(sb)) = (pa, pb) {
                            let min_x = sa.x.min(sb.x);
                            let max_x = sa.x.max(sb.x);
                            let min_y = sa.y.min(sb.y);
                            let max_y = sa.y.max(sb.y);
                            if screen_pos.x < min_x - fallback_screen_limit
                                || screen_pos.x > max_x + fallback_screen_limit
                                || screen_pos.y < min_y - fallback_screen_limit
                                || screen_pos.y > max_y + fallback_screen_limit
                            {
                                return true;
                            }
                        }
                        if resolve_endpoints {
                            for (vi, local_v, p_opt) in [(v0, a, pa), (v1, b, pb)] {
                                if mark_vert(vi)
                                    && let Some(p) = p_opt
                                {
                                    let dx = p.x - screen_pos.x;
                                    let dy = p.y - screen_pos.y;
                                    let d2 = dx * dx + dy * dy;
                                    if d2.is_finite() && d2 <= max_ep_sq && d2 >= min_ep_sq {
                                        let ray_t = base_ray_t + local_v.dot(rdir);
                                        if ray_t.is_finite() && ray_t >= 0.0 {
                                            deferred_compact.push(CompactEp {
                                                d2,
                                                ray_t,
                                                pick_id,
                                                inst_id,
                                                vi,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        let (sdist, min_t) =
                            segment_screen_metrics(proj, ray, screen_pos, wa, wb, pa, pb);
                        if sdist <= fallback_screen_limit {
                            out.push(ClippedSegment {
                                a: wa,
                                b: wb,
                                a_clipped: false,
                                b_clipped: false,
                                pick_id,
                                instance_id: inst_id,
                                screen_dist_px: sdist,
                                min_ray_t: min_t,
                            });
                        }
                        out.len() < MAX_CONE_EDGES
                    },
                );
            } else {
                blas.visit_edges_indexed_in_frustum_while_transformed(
                    f_cur,
                    &place,
                    |_, a, b, pick_id| {
                        if collect_segments && out.len() >= MAX_CONE_EDGES {
                            return false;
                        }
                        if !accepts_pick(pick_id) {
                            return true;
                        }
                        let wa = place.transform_point(a);
                        let wb = place.transform_point(b);
                        if let Some(s) = sealed
                            && s.is_point_behind(wa)
                            && s.is_point_behind(wb)
                        {
                            return true;
                        }
                        if let Some(mut seg) = clip_segment_planes(
                            wa,
                            wb,
                            pick_id,
                            inst_id,
                            inst.clip_planes(clip_planes),
                        ) {
                            let pa = proj.project(seg.a);
                            let pb = proj.project(seg.b);
                            if resolve_endpoints {
                                push_ep(
                                    seg.a,
                                    pa,
                                    seg.pick_id,
                                    inst_id,
                                    min_ep_sq,
                                    max_ep_sq,
                                    &mut deferred_clipped_eps,
                                    &mut seen_endpoints,
                                );
                                push_ep(
                                    seg.b,
                                    pb,
                                    seg.pick_id,
                                    inst_id,
                                    min_ep_sq,
                                    max_ep_sq,
                                    &mut deferred_clipped_eps,
                                    &mut seen_endpoints,
                                );
                            }
                            if collect_segments {
                                let (sdist, min_t) = segment_screen_metrics(
                                    proj, ray, screen_pos, seg.a, seg.b, pa, pb,
                                );
                                if sdist <= fallback_screen_limit {
                                    seg.screen_dist_px = sdist;
                                    seg.min_ray_t = min_t;
                                    out.push(seg);
                                }
                            }
                        }
                        !collect_segments || out.len() < MAX_CONE_EDGES
                    },
                );
            }
        } else {
            if !seen_tri_edges.is_empty() {
                seen_tri_edges.clear();
            }
            if !has_clips && !collect_segments {
                let iproj = proj.for_instance_placed(&place, screen_pos);
                let base_ray_t = (origin - ray.origin).dot(ray.direction);
                let rdir = place.inverse_transform_vector(ray.direction);
                blas.visit_triangles_indexed_in_frustum_while_transformed(
                    f_cur,
                    &place,
                    |[v0, v1, v2], a, b, c, pick_id| {
                        if !accepts_pick(pick_id) {
                            return true;
                        }
                        for (vi, local_v) in [(v0, a), (v1, b), (v2, c)] {
                            if !mark_vert(vi) {
                                continue;
                            }
                            if let Some(d2) =
                                iproj.screen_dist_sq_in_annulus(local_v, min_ep_sq, max_ep_sq)
                            {
                                let ray_t = base_ray_t + local_v.dot(rdir);
                                if ray_t.is_finite()
                                    && ray_t >= 0.0
                                    && sealed.is_none_or(|s| {
                                        !s.is_point_behind(place.transform_point(local_v))
                                    })
                                {
                                    deferred_compact.push(CompactEp {
                                        d2,
                                        ray_t,
                                        pick_id,
                                        inst_id,
                                        vi,
                                    });
                                }
                            }
                        }
                        true
                    },
                );
            } else {
                let base_ray_t = (origin - ray.origin).dot(ray.direction);
                let rdir = place.inverse_transform_vector(ray.direction);
                blas.visit_triangles_indexed_in_frustum_while_transformed(
                    f_cur,
                    &place,
                    |[v0, v1, v2], ta, tb, tc, pick_id| {
                        if collect_segments && out.len() >= MAX_CONE_EDGES {
                            return false;
                        }
                        if !accepts_pick(pick_id) {
                            return true;
                        }
                        let pa = proj.project_rel(inst_rel + place.transform_vector(ta));
                        let pb = proj.project_rel(inst_rel + place.transform_vector(tb));
                        let pc = proj.project_rel(inst_rel + place.transform_vector(tc));
                        if let (Some(sa), Some(sb), Some(sc)) = (pa, pb, pc) {
                            let min_x = sa.x.min(sb.x).min(sc.x);
                            let max_x = sa.x.max(sb.x).max(sc.x);
                            let min_y = sa.y.min(sb.y).min(sc.y);
                            let max_y = sa.y.max(sb.y).max(sc.y);
                            if screen_pos.x < min_x - fallback_screen_limit
                                || screen_pos.x > max_x + fallback_screen_limit
                                || screen_pos.y < min_y - fallback_screen_limit
                                || screen_pos.y > max_y + fallback_screen_limit
                            {
                                return true;
                            }
                        }
                        let a = place.transform_point(ta);
                        let b = place.transform_point(tb);
                        let c = place.transform_point(tc);
                        if let Some(s) = sealed
                            && s.is_point_behind(a)
                            && s.is_point_behind(b)
                            && s.is_point_behind(c)
                        {
                            return true;
                        }
                        if !has_clips {
                            if resolve_endpoints {
                                for (vi, local_v, p_opt) in
                                    [(v0, ta, pa), (v1, tb, pb), (v2, tc, pc)]
                                {
                                    if mark_vert(vi)
                                        && let Some(p) = p_opt
                                    {
                                        let dx = p.x - screen_pos.x;
                                        let dy = p.y - screen_pos.y;
                                        let d2 = dx * dx + dy * dy;
                                        if d2.is_finite() && d2 <= max_ep_sq && d2 >= min_ep_sq {
                                            let ray_t = base_ray_t + local_v.dot(rdir);
                                            if ray_t.is_finite() && ray_t >= 0.0 {
                                                deferred_compact.push(CompactEp {
                                                    d2,
                                                    ray_t,
                                                    pick_id,
                                                    inst_id,
                                                    vi,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                            if !collect_segments {
                                return true;
                            }
                            let pairs = [
                                (v0, v1, a, b, pa, pb),
                                (v1, v2, b, c, pb, pc),
                                (v2, v0, c, a, pc, pa),
                            ];
                            for (i0, i1, p0, p1, s0, s1) in pairs {
                                if out.len() >= MAX_CONE_EDGES {
                                    return false;
                                }
                                let (sdist, min_t) =
                                    segment_screen_metrics(proj, ray, screen_pos, p0, p1, s0, s1);
                                if sdist > fallback_screen_limit {
                                    continue;
                                }
                                if !seen_tri_edges.insert(edge_idx_key(i0, i1)) {
                                    continue;
                                }
                                out.push(ClippedSegment {
                                    a: p0,
                                    b: p1,
                                    a_clipped: false,
                                    b_clipped: false,
                                    pick_id,
                                    instance_id: inst_id,
                                    screen_dist_px: sdist,
                                    min_ray_t: min_t,
                                });
                            }
                        } else {
                            let pairs = [(v0, v1, a, b), (v1, v2, b, c), (v2, v0, c, a)];
                            for (i0, i1, p0, p1) in pairs {
                                if collect_segments && out.len() >= MAX_CONE_EDGES {
                                    return false;
                                }
                                if !seen_tri_edges.insert(edge_idx_key(i0, i1)) {
                                    continue;
                                }
                                if let Some(mut seg) = clip_segment_planes(
                                    p0,
                                    p1,
                                    pick_id,
                                    inst_id,
                                    inst.clip_planes(clip_planes),
                                ) {
                                    let qa = proj.project(seg.a);
                                    let qb = proj.project(seg.b);
                                    if resolve_endpoints {
                                        push_ep(
                                            seg.a,
                                            qa,
                                            seg.pick_id,
                                            inst_id,
                                            min_ep_sq,
                                            max_ep_sq,
                                            &mut deferred_clipped_eps,
                                            &mut seen_endpoints,
                                        );
                                        push_ep(
                                            seg.b,
                                            qb,
                                            seg.pick_id,
                                            inst_id,
                                            min_ep_sq,
                                            max_ep_sq,
                                            &mut deferred_clipped_eps,
                                            &mut seen_endpoints,
                                        );
                                    }
                                    if collect_segments {
                                        let (sdist, min_t) = segment_screen_metrics(
                                            proj, ray, screen_pos, seg.a, seg.b, qa, qb,
                                        );
                                        if sdist <= fallback_screen_limit {
                                            seg.screen_dist_px = sdist;
                                            seg.min_ray_t = min_t;
                                            out.push(seg);
                                        }
                                    }
                                }
                            }
                        }
                        !collect_segments || out.len() < MAX_CONE_EDGES
                    },
                );
            }
        }
        !collect_segments || out.len() < MAX_CONE_EDGES
    };

    let mut keep_going = true;
    if let Some(cinst) = center_inst {
        keep_going = visit_full_instance(cinst, &active);
    }
    if keep_going {
        bvh_ref.visit_instances_in_frustum_built(&mut active, |inst, f| {
            if center_inst_id == Some(inst.instance_id) {
                return true;
            }
            visit_full_instance(inst, f)
        });
    }

    if resolve_endpoints {
        if !has_clips && !deferred_compact.is_empty() {
            deferred_compact.sort_by(cmp_compact_ep);
            for &cand in &deferred_compact {
                if let Some(inst) = bvh_ref.instance(cand.inst_id as usize)
                    && let Some(local_v) = inst.blas().vertex(cand.vi)
                    && is_point_visible_built(
                        bvh_ref,
                        ray.origin,
                        inst.to_world(local_v),
                        clip_planes,
                        visible_only,
                        occluder_hint,
                    )
                    && let Some(win) = compact_to_snap(cand, bvh_ref)
                {
                    return FrontSweepResult::Endpoint(win);
                }
            }
        } else if has_clips && !deferred_clipped_eps.is_empty() {
            deferred_clipped_eps.sort_by(cmp_snap_candidate);
            if let Some(&win) = deferred_clipped_eps.iter().find(|&&cand| {
                is_point_visible_built(
                    bvh_ref,
                    ray.origin,
                    cand.position,
                    clip_planes,
                    visible_only,
                    occluder_hint,
                )
            }) {
                return FrontSweepResult::Endpoint(win);
            }
        }
    }

    // Order closest-to-cursor first so bounded pairwise intersections and arc-center sampling
    // always inspect the nearest candidates first.
    out.sort_by(|x, y| {
        x.screen_dist_px
            .total_cmp(&y.screen_dist_px)
            .then_with(|| x.min_ray_t.total_cmp(&y.min_ray_t))
            .then_with(|| x.pick_id.to_u64().cmp(&y.pick_id.to_u64()))
            .then_with(|| x.instance_id.cmp(&y.instance_id))
    });
    FrontSweepResult::Segments(out)
}

fn cmp_snap_candidate(a: &SnapResult, b: &SnapResult) -> std::cmp::Ordering {
    a.kind
        .priority_rank()
        .cmp(&b.kind.priority_rank())
        .then_with(|| a.screen_distance_px.total_cmp(&b.screen_distance_px))
        .then_with(|| a.ray_t.total_cmp(&b.ray_t))
        .then_with(|| a.pick_id.to_u64().cmp(&b.pick_id.to_u64()))
        .then_with(|| a.instance_id.cmp(&b.instance_id))
}

#[allow(clippy::too_many_arguments)]
fn make_snap_candidate(
    proj: &ScreenProjector,
    ray: Ray,
    screen_pos: Vec2,
    tolerance_px: f64,
    kind: SnapKind,
    pos: Vec3,
    normal: Option<Vec3>,
    pick_id: PickId,
    instance_id: Option<u32>,
    enforce_screen_tol: bool,
) -> Option<SnapResult> {
    if !pos.is_finite() {
        return None;
    }
    let p = proj.project(pos)?;
    let sdist = (p - screen_pos).length();
    if !sdist.is_finite() || (enforce_screen_tol && sdist > tolerance_px) {
        return None;
    }
    let ray_t = (pos - ray.origin).dot(ray.direction);
    if !ray_t.is_finite() || ray_t < 0.0 {
        return None;
    }
    Some(SnapResult {
        kind,
        position: pos,
        normal,
        screen_distance_px: sdist,
        ray_t,
        pick_id,
        instance_id,
    })
}

fn resolve_tier(
    tier: &mut [SnapResult],
    bvh: &mut SceneBvh,
    ray_origin: Vec3,
    clip_planes: &[Plane],
    visible_only: bool,
    occluder_hint: &mut OccluderHint,
) -> Option<SnapResult> {
    if tier.is_empty() {
        return None;
    }
    tier.sort_by(cmp_snap_candidate);
    tier.iter()
        .find(|&&cand| {
            is_point_visible(
                bvh,
                ray_origin,
                cand.position,
                clip_planes,
                visible_only,
                occluder_hint,
            )
        })
        .copied()
}

/// Computes the best precision `f64` CAD snap under `screen_pos` using `camera` and `bvh`.
///
/// Honors `camera.clip_planes()`, screen-space pixel tolerance (`config.tolerance_px`), CAD
/// priority (`Endpoint > Intersection > Midpoint > Center > Perpendicular > NearestEdge >
/// FacePlane > Grid`), and optional occlusion filtering (`config.visible_only`).
#[must_use]
pub fn snap_scene(
    bvh: &mut SceneBvh,
    camera: &Camera,
    screen_pos: Vec2,
    viewport_size: Vec2,
    config: SnapConfig,
) -> Option<SnapResult> {
    let cfg = config.sanitized();
    if cfg.mask.is_empty() {
        return None;
    }
    let proj = ScreenProjector::new(camera, viewport_size)?;
    let frustum =
        PickFrustum::from_camera_box(camera, screen_pos, viewport_size, cfg.tolerance_px * 1.15)?;
    let ray = frustum.ray;
    let clip_planes = camera.clip_planes();

    let need_edges = cfg.mask.contains(SnapKind::Endpoint)
        || cfg.mask.contains(SnapKind::Midpoint)
        || cfg.mask.contains(SnapKind::Intersection)
        || cfg.mask.contains(SnapKind::Perpendicular)
        || cfg.mask.contains(SnapKind::NearestEdge)
        || cfg.mask.contains(SnapKind::Center);
    let need_face = cfg.mask.contains(SnapKind::FacePlane)
        || cfg.mask.contains(SnapKind::Center)
        || (cfg.mask.contains(SnapKind::Perpendicular) && cfg.reference_point.is_some());

    // 0. Fire the single cheap center raycast first when needed (prunes occluded rear geometry
    //    under `visible_only`, seeds the coherent occluder cache, and provides face candidates).
    let center_hit = if need_face || (cfg.visible_only && need_edges) {
        bvh.raycast(ray, clip_planes, frustum.max_t)
    } else {
        None
    };
    let mut occluder_hint = center_hit.map_or_else(OccluderHint::new, OccluderHint::from_hit);
    let sealed = if cfg.visible_only {
        center_hit.and_then(|hit| {
            SealedPlane::from_hit(
                hit,
                &proj,
                camera,
                screen_pos,
                viewport_size,
                cfg.tolerance_px,
                clip_planes,
            )
        })
    } else {
        None
    };

    // 1. Sweep the tightened front-to-back pick frustum with dynamic Tier-0 Endpoint
    //    branch-and-bound (tightening the frustum on every closer visible endpoint and skipping
    //    all lower-priority tiers immediately if any visible endpoint exists).
    let need_lower_segments = cfg.mask.contains(SnapKind::Midpoint)
        || cfg.mask.contains(SnapKind::Intersection)
        || cfg.mask.contains(SnapKind::Perpendicular)
        || cfg.mask.contains(SnapKind::NearestEdge)
        || cfg.mask.contains(SnapKind::Center);
    let edge_frustum = tightened_frustum(
        frustum,
        camera,
        viewport_size,
        cfg.tolerance_px,
        center_hit,
        sealed,
        cfg.visible_only,
    );
    let segments = if need_edges {
        match sweep_frustum_segments_or_endpoint(
            bvh,
            &proj,
            screen_pos,
            cfg.tolerance_px,
            edge_frustum,
            clip_planes,
            None,
            false,
            sealed,
            center_hit,
            cfg.visible_only,
            cfg.mask.contains(SnapKind::Endpoint),
            need_lower_segments,
            &mut occluder_hint,
        ) {
            FrontSweepResult::Endpoint(win) => return Some(win),
            FrontSweepResult::Segments(segs) => segs,
        }
    } else {
        Vec::new()
    };

    let mut tier: Vec<SnapResult> = Vec::new();

    // Tier 1: Intersection (clip-plane cuts + pairwise 3D edge intersections).
    if cfg.mask.contains(SnapKind::Intersection) && !segments.is_empty() {
        for seg in &segments {
            let inst = Some(seg.instance_id);
            if seg.a_clipped
                && let Some(c) = make_snap_candidate(
                    &proj,
                    ray,
                    screen_pos,
                    cfg.tolerance_px,
                    SnapKind::Intersection,
                    seg.a,
                    None,
                    seg.pick_id,
                    inst,
                    true,
                )
            {
                tier.push(c);
            }
            if seg.b_clipped
                && let Some(c) = make_snap_candidate(
                    &proj,
                    ray,
                    screen_pos,
                    cfg.tolerance_px,
                    SnapKind::Intersection,
                    seg.b,
                    None,
                    seg.pick_id,
                    inst,
                    true,
                )
            {
                tier.push(c);
            }
        }
        if segments.len() >= 2 {
            let limit = segments.len().min(MAX_PAIRWISE_EDGES);
            let mut seg_boxes: [(Vec3, Vec3, f64); MAX_PAIRWISE_EDGES] =
                [(Vec3::ZERO, Vec3::ZERO, 0.0); MAX_PAIRWISE_EDGES];
            if let Some(sub) = segments.get(..limit) {
                for (dst, s) in seg_boxes.iter_mut().zip(sub.iter()) {
                    let len = (s.b - s.a).length();
                    let pad = Vec3::splat((len * 1e-4).max(1e-6));
                    *dst = (s.a.min(s.b) - pad, s.a.max(s.b) + pad, len);
                }
            }
            for i in 0..limit {
                let (Some(s0), Some(&(min0, max0, len0))) = (segments.get(i), seg_boxes.get(i))
                else {
                    continue;
                };
                for j in (i + 1)..limit {
                    let (Some(s1), Some(&(min1, max1, len1))) = (segments.get(j), seg_boxes.get(j))
                    else {
                        continue;
                    };
                    if max0.x < min1.x
                        || max1.x < min0.x
                        || max0.y < min1.y
                        || max1.y < min0.y
                        || max0.z < min1.z
                        || max1.z < min0.z
                    {
                        continue;
                    }
                    if s0.a == s1.a || s0.a == s1.b || s0.b == s1.a || s0.b == s1.b {
                        continue;
                    }
                    let tol = (len0.min(len1) * 1e-4).max(1e-6);
                    if let Some(ix) = segment_segment_intersection(s0.a, s0.b, s1.a, s1.b, tol)
                        && let Some(c) = make_snap_candidate(
                            &proj,
                            ray,
                            screen_pos,
                            cfg.tolerance_px,
                            SnapKind::Intersection,
                            ix,
                            None,
                            s0.pick_id,
                            Some(s0.instance_id),
                            true,
                        )
                    {
                        tier.push(c);
                    }
                }
            }
        }
        if let Some(win) = resolve_tier(
            &mut tier,
            bvh,
            ray.origin,
            clip_planes,
            cfg.visible_only,
            &mut occluder_hint,
        ) {
            return Some(win);
        }
        tier.clear();
    }

    // Tier 2: Midpoint.
    if cfg.mask.contains(SnapKind::Midpoint) && !segments.is_empty() {
        for seg in &segments {
            let mid = (seg.a + seg.b) * 0.5;
            if let Some(c) = make_snap_candidate(
                &proj,
                ray,
                screen_pos,
                cfg.tolerance_px,
                SnapKind::Midpoint,
                mid,
                None,
                seg.pick_id,
                Some(seg.instance_id),
                true,
            ) {
                tier.push(c);
            }
        }
        if let Some(win) = resolve_tier(
            &mut tier,
            bvh,
            ray.origin,
            clip_planes,
            cfg.visible_only,
            &mut occluder_hint,
        ) {
            return Some(win);
        }
        tier.clear();
    }

    // Tier 3: Center (arc/circle rim center + planar face centroid).
    if cfg.mask.contains(SnapKind::Center) {
        if let Some((center, pid, inst_id)) = detect_arc_center(&segments)
            && let Some(c) = make_snap_candidate(
                &proj,
                ray,
                screen_pos,
                cfg.tolerance_px,
                SnapKind::Center,
                center,
                None,
                pid,
                Some(inst_id),
                false,
            )
        {
            tier.push(c);
        }
        if let Some(hit) = center_hit
            && let Some(centroid) = bvh.instance(hit.instance_id as usize).and_then(|inst| {
                inst.blas()
                    .face_centroid_transformed(hit.pick_id, &inst.transform())
            })
            && let Some(c) = make_snap_candidate(
                &proj,
                ray,
                screen_pos,
                cfg.tolerance_px,
                SnapKind::Center,
                centroid,
                Some(hit.normal),
                hit.pick_id,
                Some(hit.instance_id),
                true,
            )
        {
            tier.push(c);
        }
        if let Some(win) = resolve_tier(
            &mut tier,
            bvh,
            ray.origin,
            clip_planes,
            cfg.visible_only,
            &mut occluder_hint,
        ) {
            return Some(win);
        }
        tier.clear();
    }

    // Tier 4: Perpendicular (edge foot + face plane foot).
    if cfg.mask.contains(SnapKind::Perpendicular)
        && let Some(ref_pt) = cfg.reference_point
    {
        for seg in &segments {
            let v = seg.b - seg.a;
            let len2 = v.length_squared();
            if len2 > 1e-24 {
                let s = (ref_pt - seg.a).dot(v) / len2;
                if (0.0..=1.0).contains(&s) {
                    let foot = seg.a + v * s;
                    let normal = (ref_pt - foot).normalized();
                    if let Some(c) = make_snap_candidate(
                        &proj,
                        ray,
                        screen_pos,
                        cfg.tolerance_px,
                        SnapKind::Perpendicular,
                        foot,
                        normal,
                        seg.pick_id,
                        Some(seg.instance_id),
                        true,
                    ) {
                        tier.push(c);
                    }
                }
            }
        }
        if let Some(hit) = center_hit {
            let signed = (ref_pt - hit.point).dot(hit.normal);
            let foot = ref_pt - hit.normal * signed;
            if let Some(c) = make_snap_candidate(
                &proj,
                ray,
                screen_pos,
                cfg.tolerance_px,
                SnapKind::Perpendicular,
                foot,
                Some(hit.normal),
                hit.pick_id,
                Some(hit.instance_id),
                true,
            ) {
                tier.push(c);
            }
        }
        if let Some(win) = resolve_tier(
            &mut tier,
            bvh,
            ray.origin,
            clip_planes,
            cfg.visible_only,
            &mut occluder_hint,
        ) {
            return Some(win);
        }
        tier.clear();
    }

    // Tier 5: NearestEdge.
    if cfg.mask.contains(SnapKind::NearestEdge) && !segments.is_empty() {
        for seg in &segments {
            let (pt, _, _) = closest_ray_segment(ray, seg.a, seg.b);
            if let Some(c) = make_snap_candidate(
                &proj,
                ray,
                screen_pos,
                cfg.tolerance_px,
                SnapKind::NearestEdge,
                pt,
                None,
                seg.pick_id,
                Some(seg.instance_id),
                true,
            ) {
                tier.push(c);
            }
        }
        if let Some(win) = resolve_tier(
            &mut tier,
            bvh,
            ray.origin,
            clip_planes,
            cfg.visible_only,
            &mut occluder_hint,
        ) {
            return Some(win);
        }
    }

    // Tier 6: FacePlane (already confirmed visible by the frontmost center raycast).
    if cfg.mask.contains(SnapKind::FacePlane)
        && let Some(hit) = center_hit
        && let Some(c) = make_snap_candidate(
            &proj,
            ray,
            screen_pos,
            cfg.tolerance_px,
            SnapKind::FacePlane,
            hit.point,
            Some(hit.normal),
            hit.pick_id,
            Some(hit.instance_id),
            true,
        )
    {
        return Some(c);
    }

    // Tier 7: Optional construction-plane grid fallback (lowest priority).
    if cfg.mask.contains(SnapKind::Grid)
        && let (Some(plane), Some(spacing)) = (cfg.construction_plane, cfg.grid_spacing)
        && let Some(t) = ray.intersect_plane(plane)
        && t >= 0.0
    {
        let hit_pt = ray.at(t);
        let plane_origin = -plane.normal * plane.d;
        let ref_axis = if plane.normal.dot(Vec3::Z).abs() < 0.9 {
            Vec3::Z
        } else {
            Vec3::X
        };
        if let Some(u) = plane.normal.cross(ref_axis).normalized() {
            let v = plane.normal.cross(u);
            let rel = hit_pt - plane_origin;
            let gu = (rel.dot(u) / spacing).round() * spacing;
            let gv = (rel.dot(v) / spacing).round() * spacing;
            let snapped = plane_origin + u * gu + v * gv;
            if let Some(p) = proj.project(snapped) {
                let sdist = (p - screen_pos).length();
                if sdist.is_finite() {
                    let ray_t = (snapped - ray.origin).dot(ray.direction).max(0.0);
                    return Some(SnapResult {
                        kind: SnapKind::Grid,
                        position: snapped,
                        normal: Some(plane.normal),
                        screen_distance_px: sdist,
                        ray_t,
                        pick_id: PickId::NONE,
                        instance_id: None,
                    });
                }
            }
        }
    }

    None
}

/// Resolves hierarchical CAD selection candidates under `screen_pos` using strict
/// `Vertex > Edge > Face > Part > Assembly` priority and [`SelectionPolicy::VisibleOnly`] vs.
/// [`SelectionPolicy::Through`].
///
/// In [`SelectionPolicy::VisibleOnly`] mode, returns at most 1 winning candidate.
/// In [`SelectionPolicy::Through`] mode, returns all matching unclipped candidates sorted by
/// `(level priority, depth)` with duplicates merged.
#[must_use]
pub fn select_scene(
    bvh: &mut SceneBvh,
    camera: &Camera,
    screen_pos: Vec2,
    viewport_size: Vec2,
    filter: SelectionFilter,
) -> Vec<SelectionCandidate> {
    let flt = filter.sanitized();
    if flt.mask.is_empty() {
        return Vec::new();
    }
    let Some(proj) = ScreenProjector::new(camera, viewport_size) else {
        return Vec::new();
    };
    let Some(frustum) =
        PickFrustum::from_camera_box(camera, screen_pos, viewport_size, flt.tolerance_px * 1.15)
    else {
        return Vec::new();
    };
    let ray = frustum.ray;
    let clip_planes = camera.clip_planes();
    let visible_only = flt.policy == SelectionPolicy::VisibleOnly;

    let want_v = flt.mask.contains(SelectionLevel::Vertex);
    let want_e = flt.mask.contains(SelectionLevel::Edge);
    let surface_level = if flt.mask.contains(SelectionLevel::Face) {
        Some(SelectionLevel::Face)
    } else if flt.mask.contains(SelectionLevel::Part) {
        Some(SelectionLevel::Part)
    } else if flt.mask.contains(SelectionLevel::Assembly) {
        Some(SelectionLevel::Assembly)
    } else {
        None
    };

    // 0. Under `VisibleOnly`, run one center raycast first to tighten frustum depth, seed the
    //    coherent occluder cache, and serve as the frontmost surface hit.
    let center_hit = if visible_only && (surface_level.is_some() || want_v || want_e) {
        bvh.raycast(ray, clip_planes, frustum.max_t)
    } else {
        None
    };
    let mut occluder_hint = center_hit.map_or_else(OccluderHint::new, OccluderHint::from_hit);
    let sealed = if visible_only {
        center_hit.and_then(|hit| {
            SealedPlane::from_hit(
                hit,
                &proj,
                camera,
                screen_pos,
                viewport_size,
                flt.tolerance_px,
                clip_planes,
            )
        })
    } else {
        None
    };

    let segments = if want_v || want_e {
        let edge_frustum = tightened_frustum(
            frustum,
            camera,
            viewport_size,
            flt.tolerance_px,
            center_hit,
            sealed,
            visible_only,
        );
        match sweep_frustum_segments_or_endpoint(
            bvh,
            &proj,
            screen_pos,
            flt.tolerance_px,
            edge_frustum,
            clip_planes,
            flt.layer_filter,
            true,
            sealed,
            center_hit,
            visible_only,
            visible_only && want_v,
            !visible_only || want_e,
            &mut occluder_hint,
        ) {
            FrontSweepResult::Endpoint(win) => {
                return vec![SelectionCandidate {
                    level: SelectionLevel::Vertex,
                    pick_id: SelectionLevel::Vertex.normalize_pick_id(win.pick_id),
                    raw_pick_id: win.pick_id,
                    instance_id: win.instance_id,
                    world_pos: win.position,
                    normal: None,
                    ray_t: win.ray_t,
                    screen_distance_px: win.screen_distance_px,
                    geometry: SelectionGeometry::Vertex(win.position),
                }];
            }
            FrontSweepResult::Segments(segs) => segs,
        }
    } else {
        Vec::new()
    };

    if visible_only {
        // Tier 0 (Vertex) was already resolved via branch-and-bound in the frustum sweep above.

        // Tier 1: Edge.
        if want_e && !segments.is_empty() {
            let mut e_cands: Vec<SelectionCandidate> = Vec::new();
            for seg in &segments {
                if !flt.accepts_pick(seg.pick_id) {
                    continue;
                }
                let (pt, _, ray_t) = closest_ray_segment(ray, seg.a, seg.b);
                if let Some(p) = proj.project(pt) {
                    let sdist = (p - screen_pos).length();
                    if sdist <= flt.tolerance_px && ray_t >= 0.0 {
                        e_cands.push(SelectionCandidate {
                            level: SelectionLevel::Edge,
                            pick_id: SelectionLevel::Edge.normalize_pick_id(seg.pick_id),
                            raw_pick_id: seg.pick_id,
                            instance_id: Some(seg.instance_id),
                            world_pos: pt,
                            normal: None,
                            ray_t,
                            screen_distance_px: sdist,
                            geometry: SelectionGeometry::Edge(seg.a, seg.b),
                        });
                    }
                }
            }
            e_cands.sort_by(|a, b| {
                a.screen_distance_px
                    .total_cmp(&b.screen_distance_px)
                    .then_with(|| a.ray_t.total_cmp(&b.ray_t))
                    .then_with(|| a.raw_pick_id.to_u64().cmp(&b.raw_pick_id.to_u64()))
                    .then_with(|| a.instance_id.cmp(&b.instance_id))
            });
            for cand in e_cands {
                if is_point_visible(
                    bvh,
                    ray.origin,
                    cand.world_pos,
                    clip_planes,
                    true,
                    &mut occluder_hint,
                ) {
                    return vec![cand];
                }
            }
        }

        // Tier 2+: Face / Part / Assembly (already confirmed visible by center raycast).
        if let (Some(level), Some(hit)) = (surface_level, center_hit)
            && flt.accepts_pick(hit.pick_id)
        {
            let geometry = match level {
                SelectionLevel::Face => SelectionGeometry::Face {
                    normal: hit.normal,
                    vertices: hit.vertices,
                },
                SelectionLevel::Part => SelectionGeometry::Part,
                SelectionLevel::Assembly => SelectionGeometry::Assembly,
                SelectionLevel::Vertex | SelectionLevel::Edge => SelectionGeometry::Part,
            };
            return vec![SelectionCandidate {
                level,
                pick_id: level.normalize_pick_id(hit.pick_id),
                raw_pick_id: hit.pick_id,
                instance_id: Some(hit.instance_id),
                world_pos: hit.point,
                normal: Some(hit.normal),
                ray_t: hit.t,
                screen_distance_px: 0.0,
                geometry,
            }];
        }
        return Vec::new();
    }

    // Through policy: keep all unclipped candidates sorted by `(level, depth, screen distance)`
    // with duplicates merged.
    let mut candidates: Vec<SelectionCandidate> = Vec::new();
    if want_v || want_e {
        let mut seen_vertices: FastHashSet<(u32, [u64; 3])> = FastHashSet::default();
        for seg in &segments {
            if !flt.accepts_pick(seg.pick_id) {
                continue;
            }
            if want_v {
                for pt in [seg.a, seg.b] {
                    if !seen_vertices.insert((seg.instance_id, vec3_exact_key(pt))) {
                        continue;
                    }
                    let Some(p) = proj.project(pt) else {
                        continue;
                    };
                    let sdist = (p - screen_pos).length();
                    let ray_t = (pt - ray.origin).dot(ray.direction);
                    if sdist <= flt.tolerance_px && ray_t >= 0.0 {
                        candidates.push(SelectionCandidate {
                            level: SelectionLevel::Vertex,
                            pick_id: SelectionLevel::Vertex.normalize_pick_id(seg.pick_id),
                            raw_pick_id: seg.pick_id,
                            instance_id: Some(seg.instance_id),
                            world_pos: pt,
                            normal: None,
                            ray_t,
                            screen_distance_px: sdist,
                            geometry: SelectionGeometry::Vertex(pt),
                        });
                    }
                }
            }
            if want_e {
                let (pt, _, ray_t) = closest_ray_segment(ray, seg.a, seg.b);
                if let Some(p) = proj.project(pt) {
                    let sdist = (p - screen_pos).length();
                    if sdist <= flt.tolerance_px && ray_t >= 0.0 {
                        candidates.push(SelectionCandidate {
                            level: SelectionLevel::Edge,
                            pick_id: SelectionLevel::Edge.normalize_pick_id(seg.pick_id),
                            raw_pick_id: seg.pick_id,
                            instance_id: Some(seg.instance_id),
                            world_pos: pt,
                            normal: None,
                            ray_t,
                            screen_distance_px: sdist,
                            geometry: SelectionGeometry::Edge(seg.a, seg.b),
                        });
                    }
                }
            }
        }
    }
    if let Some(level) = surface_level {
        for hit in bvh.raycast_all(ray, clip_planes, frustum.max_t) {
            if !flt.accepts_pick(hit.pick_id) {
                continue;
            }
            let geometry = match level {
                SelectionLevel::Face => SelectionGeometry::Face {
                    normal: hit.normal,
                    vertices: hit.vertices,
                },
                SelectionLevel::Part => SelectionGeometry::Part,
                SelectionLevel::Assembly => SelectionGeometry::Assembly,
                SelectionLevel::Vertex | SelectionLevel::Edge => SelectionGeometry::Part,
            };
            candidates.push(SelectionCandidate {
                level,
                pick_id: level.normalize_pick_id(hit.pick_id),
                raw_pick_id: hit.pick_id,
                instance_id: Some(hit.instance_id),
                world_pos: hit.point,
                normal: Some(hit.normal),
                ray_t: hit.t,
                screen_distance_px: 0.0,
                geometry,
            });
        }
    }

    candidates.sort_by(|a, b| {
        a.level
            .priority_rank()
            .cmp(&b.level.priority_rank())
            .then_with(|| a.ray_t.total_cmp(&b.ray_t))
            .then_with(|| a.screen_distance_px.total_cmp(&b.screen_distance_px))
            .then_with(|| a.raw_pick_id.to_u64().cmp(&b.raw_pick_id.to_u64()))
            .then_with(|| a.instance_id.cmp(&b.instance_id))
    });

    let mut deduped: Vec<SelectionCandidate> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        let duplicate = deduped.iter().any(|existing| {
            if existing.level != cand.level {
                return false;
            }
            match (existing.geometry, cand.geometry) {
                (SelectionGeometry::Vertex(a), SelectionGeometry::Vertex(b)) => {
                    (a - b).length_squared() <= 1e-12
                }
                (SelectionGeometry::Edge(a0, b0), SelectionGeometry::Edge(a1, b1)) => {
                    ((a0 - a1).length_squared() <= 1e-12 && (b0 - b1).length_squared() <= 1e-12)
                        || ((a0 - b1).length_squared() <= 1e-12
                            && (b0 - a1).length_squared() <= 1e-12)
                }
                _ => existing.pick_id == cand.pick_id && existing.instance_id == cand.instance_id,
            }
        });
        if !duplicate {
            deduped.push(cand);
        }
    }
    deduped
}

/// Hybrid GPU + CPU-BVH selection resolver: combines an existing GPU [`PickHit`] with analytical
/// `f64` BVH sub-element selection (`Vertex > Edge > Face > Part > Assembly`).
///
/// If a higher-priority `Vertex` or `Edge` lies within `filter.tolerance_px`, it wins over the
/// GPU surface hit. Otherwise, falls back to the exact BVH surface hit or normalizes `gpu_hit`
/// cleanly (supporting layers not indexed in the CPU BVH, such as gizmos or instanced clouds).
#[must_use]
pub fn refine_gpu_pick(
    bvh: &mut SceneBvh,
    camera: &Camera,
    screen_pos: Vec2,
    viewport_size: Vec2,
    gpu_hit: PickHit,
    filter: SelectionFilter,
) -> Option<SelectionCandidate> {
    let flt = filter.sanitized();
    if flt.mask.is_empty() {
        return None;
    }
    let analytical = select_scene(
        bvh,
        camera,
        screen_pos,
        viewport_size,
        SelectionFilter {
            policy: SelectionPolicy::VisibleOnly,
            ..flt
        },
    );
    if let Some(first) = analytical.into_iter().next() {
        return Some(first);
    }
    // Fallback to GPU PickHit when the picked object lives outside the CPU BVH.
    if !flt.accepts_pick(gpu_hit.id) {
        return None;
    }
    let level = if flt.mask.contains(SelectionLevel::Face) {
        SelectionLevel::Face
    } else if flt.mask.contains(SelectionLevel::Part) {
        SelectionLevel::Part
    } else if flt.mask.contains(SelectionLevel::Assembly) {
        SelectionLevel::Assembly
    } else {
        return None;
    };
    let world_pos = gpu_hit.world_pos?;
    let ray_t = camera
        .screen_ray(screen_pos, viewport_size)
        .map_or(0.0, |r| (world_pos - r.origin).dot(r.direction).max(0.0));
    let geometry = match level {
        SelectionLevel::Face => SelectionGeometry::Face {
            normal: Vec3::Z,
            vertices: [world_pos; 3],
        },
        SelectionLevel::Part => SelectionGeometry::Part,
        SelectionLevel::Assembly => SelectionGeometry::Assembly,
        SelectionLevel::Vertex | SelectionLevel::Edge => SelectionGeometry::Part,
    };
    Some(SelectionCandidate {
        level,
        pick_id: level.normalize_pick_id(gpu_hit.id),
        raw_pick_id: gpu_hit.id,
        instance_id: None,
        world_pos,
        normal: None,
        ray_t,
        screen_distance_px: 0.0,
        geometry,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use iletki_core::{BvhEdge, BvhTriangle, TriangleBvh};
    use std::sync::Arc;

    fn make_box_scene(origin: Vec3) -> SceneBvh {
        let p000 = Vec3::new(-1.0, -1.0, 0.0);
        let p100 = Vec3::new(1.0, -1.0, 0.0);
        let p110 = Vec3::new(1.0, 1.0, 0.0);
        let p010 = Vec3::new(-1.0, 1.0, 0.0);
        let p001 = Vec3::new(-1.0, -1.0, 2.0);
        let p101 = Vec3::new(1.0, -1.0, 2.0);
        let p111 = Vec3::new(1.0, 1.0, 2.0);
        let p011 = Vec3::new(-1.0, 1.0, 2.0);
        let quads = [
            (p001, p101, p111, p011, 0u16),
            (p010, p110, p100, p000, 1u16),
            (p100, p110, p111, p101, 2u16),
            (p010, p000, p001, p011, 3u16),
            (p110, p010, p011, p111, 4u16),
            (p000, p100, p101, p001, 5u16),
        ];
        let mut tris = Vec::new();
        for (i, (a, b, c, d, sub)) in quads.into_iter().enumerate() {
            let pid = PickId::new(1, 10, sub);
            tris.push(BvhTriangle::new(a, b, c, pid, (i * 2) as u32).unwrap());
            tris.push(BvhTriangle::new(a, c, d, pid, (i * 2 + 1) as u32).unwrap());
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
            .filter_map(|(i, (a, b))| BvhEdge::new(a, b, PickId::new(1, 10, 0), i as u32))
            .collect();
        let mut scene = SceneBvh::new();
        scene.set_instance(0, origin, true, Arc::new(TriangleBvh::build(tris, edges)));
        scene
    }

    #[test]
    fn snapping_resolves_rotated_instances_like_world_geometry() {
        let origin = Vec3::new(661_858.0, 4_491_159.0, 100.0);
        let place = RigidTransform3::new(
            iletki_core::Quat::from_axis_angle(Vec3::new(0.2, -0.4, 1.0), 0.8),
            origin,
        );
        let mut bvh = make_box_scene(Vec3::ZERO);
        bvh.set_transform(0, place);
        let vp = Vec2::new(800.0, 600.0);
        let cam = Camera::perspective_3d(
            origin + Vec3::new(0.5, -6.0, 6.5),
            origin + Vec3::new(0.0, 0.0, 1.0),
            Vec3::Z,
            45.0_f64.to_radians(),
            0.05,
        );
        let snap_near = |bvh: &mut SceneBvh, cam: &Camera, target: Vec3, offset: Vec2| {
            let px = cam.world_to_screen_3d(target, vp).unwrap();
            snap_scene(bvh, cam, px + offset, vp, SnapConfig::default())
        };
        // Visible top corners, top edge midpoints and the top face center.
        let corners = [
            Vec3::new(1.0, -1.0, 2.0),
            Vec3::new(-1.0, -1.0, 2.0),
            Vec3::new(1.0, 1.0, 2.0),
        ];
        let mut checked = 0;
        for local in corners {
            let world = place.transform_point(local);
            if let Some(res) = snap_near(&mut bvh, &cam, world, Vec2::new(2.0, -1.5))
                && res.kind == SnapKind::Endpoint
            {
                assert!(
                    res.position.approx_eq(world, 1e-7),
                    "{:?} vs {world:?}",
                    res.position
                );
                checked += 1;
            }
        }
        assert!(checked >= 2, "rotated corners must snap ({checked})");
        let mid = place.transform_point(Vec3::new(0.0, -1.0, 2.0));
        let res = snap_near(&mut bvh, &cam, mid, Vec2::new(1.0, 1.0)).expect("midpoint snap");
        assert_eq!(res.kind, SnapKind::Midpoint);
        assert!(res.position.approx_eq(mid, 1e-7));
        let center = place.transform_point(Vec3::new(0.0, 0.0, 2.0));
        let res = snap_near(&mut bvh, &cam, center, Vec2::ZERO).expect("center snap");
        assert_eq!(res.kind, SnapKind::Center);
        assert!(res.position.approx_eq(center, 1e-7));

        // The clipped path cuts rotated edges at the world-space plane.
        let mut cut_cam = cam.clone();
        let plane_point = place.transform_point(Vec3::new(0.25, 0.0, 0.0));
        let clip = Plane::from_normal_point(-place.transform_vector(Vec3::X), plane_point).unwrap();
        cut_cam.set_clip_planes(&[clip]);
        let cut = place.transform_point(Vec3::new(0.25, -1.0, 2.0));
        let res = snap_near(&mut bvh, &cut_cam, cut, Vec2::ZERO).expect("cut snap");
        assert!(
            res.position.approx_eq(cut, 1e-6),
            "{:?} vs {cut:?}",
            res.position
        );
    }

    #[test]
    fn unclipped_instances_snap_and_select_behind_a_section_plane() {
        let origin = Vec3::new(661_858.0, 4_491_159.0, 100.0);
        let mut bvh = make_box_scene(origin);
        let vp = Vec2::new(800.0, 600.0);
        let mut cam = Camera::perspective_3d(
            origin + Vec3::new(0.5, -6.0, 6.5),
            origin + Vec3::new(0.0, 0.0, 1.0),
            Vec3::Z,
            45.0_f64.to_radians(),
            0.05,
        );
        // The plane removes the whole box (it keeps x < -2).
        let clip = Plane::from_normal_point(
            Vec3::new(-1.0, 0.0, 0.0),
            origin + Vec3::new(-2.0, 0.0, 0.0),
        )
        .unwrap();
        cam.set_clip_planes(&[clip]);
        let corner = origin + Vec3::new(1.0, -1.0, 2.0);
        let at = cam.world_to_screen_3d(corner, vp).unwrap() + Vec2::new(2.0, -1.5);
        let filter = SelectionFilter {
            mask: SelectionMask::ALL,
            policy: SelectionPolicy::VisibleOnly,
            tolerance_px: 6.0,
            layer_filter: None,
        };
        assert!(
            snap_scene(&mut bvh, &cam, at, vp, SnapConfig::default()).is_none(),
            "a clipped instance behind the plane does not snap"
        );
        assert!(select_scene(&mut bvh, &cam, at, vp, filter).is_empty());

        bvh.set_clipped(0, false);
        let res = snap_scene(&mut bvh, &cam, at, vp, SnapConfig::default())
            .expect("an unclipped instance snaps through the plane");
        assert_eq!(res.kind, SnapKind::Endpoint);
        assert!(res.position.approx_eq(corner, 1e-7), "{:?}", res.position);
        assert!(!select_scene(&mut bvh, &cam, at, vp, filter).is_empty());
    }

    #[test]
    fn cad_snapping_resolves_endpoint_midpoint_center_perpendicular_intersection_and_grid() {
        let origin = Vec3::new(661_858.0, 4_491_159.0, 100.0);
        let mut bvh = make_box_scene(origin);
        let vp = Vec2::new(800.0, 600.0);
        let cam = Camera::perspective_3d(
            origin + Vec3::new(0.0, -5.0, 6.0),
            origin + Vec3::new(0.0, 0.0, 1.0),
            Vec3::Z,
            45.0_f64.to_radians(),
            0.05,
        );

        // 1. Endpoint snap near top-front-right corner (1, -1, 2)
        let corner = origin + Vec3::new(1.0, -1.0, 2.0);
        let corner_px = cam.world_to_screen_3d(corner, vp).unwrap();
        let res_ep = snap_scene(
            &mut bvh,
            &cam,
            corner_px + Vec2::new(3.0, -2.0),
            vp,
            SnapConfig::default(),
        )
        .expect("endpoint snap must succeed");
        assert_eq!(res_ep.kind, SnapKind::Endpoint);
        assert!(res_ep.position.approx_eq(corner, 1e-9));

        // 2. Midpoint snap on top-front edge (0, -1, 2)
        let mid = origin + Vec3::new(0.0, -1.0, 2.0);
        let mid_px = cam.world_to_screen_3d(mid, vp).unwrap();
        let res_mid = snap_scene(
            &mut bvh,
            &cam,
            mid_px + Vec2::new(2.0, 1.0),
            vp,
            SnapConfig::default(),
        )
        .expect("midpoint snap must succeed");
        assert_eq!(res_mid.kind, SnapKind::Midpoint);
        assert!(res_mid.position.approx_eq(mid, 1e-9));

        // 3. Center snap on top face (0, 0, 2)
        let center = origin + Vec3::new(0.0, 0.0, 2.0);
        let center_px = cam.world_to_screen_3d(center, vp).unwrap();
        let res_ctr = snap_scene(&mut bvh, &cam, center_px, vp, SnapConfig::default())
            .expect("center snap must succeed");
        assert_eq!(res_ctr.kind, SnapKind::Center);
        assert!(res_ctr.position.approx_eq(center, 1e-9));

        // 4. Perpendicular snap from reference point (0.4, -3.0, 2.0) onto top-front edge -> (0.4, -1.0, 2.0)
        let perp_target = origin + Vec3::new(0.4, -1.0, 2.0);
        let perp_px = cam.world_to_screen_3d(perp_target, vp).unwrap();
        let perp_cfg = SnapConfig {
            mask: SnapMask::PERPENDICULAR,
            reference_point: Some(origin + Vec3::new(0.4, -3.0, 2.0)),
            ..SnapConfig::default()
        };
        let res_perp = snap_scene(&mut bvh, &cam, perp_px + Vec2::new(2.0, 0.0), vp, perp_cfg)
            .expect("perpendicular snap must succeed");
        assert_eq!(res_perp.kind, SnapKind::Perpendicular);
        assert!(res_perp.position.approx_eq(perp_target, 1e-9));

        // 5. Section clip plane intersection snap along clipped edge (x = 0.25)
        let mut cam_clipped = cam.clone();
        let clip = Plane::from_normal_point(-Vec3::X, origin + Vec3::new(0.25, 0.0, 0.0)).unwrap();
        cam_clipped.set_clip_planes(&[clip]);
        let cut_pt = origin + Vec3::new(0.25, -1.0, 2.0);
        let cut_px = cam_clipped.world_to_screen_3d(cut_pt, vp).unwrap();
        let res_ix = snap_scene(
            &mut bvh,
            &cam_clipped,
            cut_px,
            vp,
            SnapConfig {
                mask: SnapMask::INTERSECTION,
                ..SnapConfig::default()
            },
        )
        .expect("section plane cut intersection must snap");
        assert_eq!(res_ix.kind, SnapKind::Intersection);
        assert!(res_ix.position.approx_eq(cut_pt, 1e-9));

        // Clipped-away corner (1, -1, 2) must NOT snap!
        let clipped_corner_px = cam_clipped.world_to_screen_3d(corner, vp).unwrap();
        assert!(
            snap_scene(
                &mut bvh,
                &cam_clipped,
                clipped_corner_px,
                vp,
                SnapConfig {
                    mask: SnapMask::ENDPOINT,
                    ..SnapConfig::default()
                },
            )
            .is_none()
        );

        // 6. Construction grid fallback in empty space
        let grid_plane = Plane::from_normal_point(Vec3::Z, origin).unwrap();
        let grid_target = origin + Vec3::new(-3.0, -2.0, 0.0);
        let grid_px = cam
            .world_to_screen_3d(grid_target + Vec3::new(0.08, -0.05, 0.0), vp)
            .unwrap();
        let res_grid = snap_scene(
            &mut bvh,
            &cam,
            grid_px,
            vp,
            SnapConfig {
                mask: SnapMask::GRID,
                construction_plane: Some(grid_plane),
                grid_spacing: Some(0.5),
                ..SnapConfig::default()
            },
        )
        .expect("grid snap must succeed");
        assert_eq!(res_grid.kind, SnapKind::Grid);
        assert!(res_grid.position.approx_eq(grid_target, 1e-9));
    }

    #[test]
    fn hierarchical_selection_enforces_vertex_over_edge_over_face_and_through_policy() {
        let mut bvh = make_box_scene(Vec3::ZERO);
        let vp = Vec2::new(800.0, 600.0);
        let cam = Camera::perspective_3d(
            Vec3::new(0.0, -5.0, 6.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::Z,
            45.0_f64.to_radians(),
            0.05,
        );

        // Near corner: ALL mask resolves Vertex first.
        let corner_px = cam
            .world_to_screen_3d(Vec3::new(1.0, -1.0, 2.0), vp)
            .unwrap();
        let sel_v = select_scene(&mut bvh, &cam, corner_px, vp, SelectionFilter::default());
        assert_eq!(sel_v.len(), 1);
        assert_eq!(sel_v[0].level, SelectionLevel::Vertex);

        // Near edge midpoint (away from corners): ALL mask resolves Edge over Face.
        let edge_px = cam
            .world_to_screen_3d(Vec3::new(0.0, -1.0, 2.0), vp)
            .unwrap();
        let sel_e = select_scene(&mut bvh, &cam, edge_px, vp, SelectionFilter::default());
        assert_eq!(sel_e.len(), 1);
        assert_eq!(sel_e[0].level, SelectionLevel::Edge);

        // Center of top face: resolves Face (sub=0); with Part-only filter resolves Part (sub=0).
        let face_px = cam
            .world_to_screen_3d(Vec3::new(0.0, 0.0, 2.0), vp)
            .unwrap();
        let sel_f = select_scene(&mut bvh, &cam, face_px, vp, SelectionFilter::default());
        assert_eq!(sel_f.len(), 1);
        assert_eq!(sel_f[0].level, SelectionLevel::Face);
        assert_eq!(sel_f[0].pick_id, PickId::new(1, 10, 0));

        // Through policy pierces both top face (sub=0) and hidden rear/bottom face!
        let through = select_scene(
            &mut bvh,
            &cam,
            face_px,
            vp,
            SelectionFilter {
                mask: SelectionMask::FACE,
                policy: SelectionPolicy::Through,
                ..SelectionFilter::default()
            },
        );
        assert!(
            through.len() >= 2,
            "Through policy must return occluded rear faces too (got {})",
            through.len()
        );
        assert!(through[0].ray_t < through[1].ray_t);

        // Part and Assembly normalization strip sub/object IDs respectively.
        let sel_part = select_scene(
            &mut bvh,
            &cam,
            face_px,
            vp,
            SelectionFilter {
                mask: SelectionMask::PART,
                ..SelectionFilter::default()
            },
        );
        assert_eq!(sel_part.len(), 1);
        assert_eq!(sel_part[0].level, SelectionLevel::Part);
        assert_eq!(sel_part[0].pick_id, PickId::new(1, 10, 0));

        let sel_asm = select_scene(
            &mut bvh,
            &cam,
            face_px,
            vp,
            SelectionFilter {
                mask: SelectionMask::ASSEMBLY,
                ..SelectionFilter::default()
            },
        );
        assert_eq!(sel_asm.len(), 1);
        assert_eq!(sel_asm[0].level, SelectionLevel::Assembly);
        assert_eq!(sel_asm[0].pick_id, PickId::new(1, 0, 0));
    }

    #[test]
    fn pairwise_edge_intersection_and_arc_center_and_occlusion_snap_correctly() {
        let vp = Vec2::new(800.0, 600.0);
        let cam = Camera::ortho_3d(
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::ZERO,
            Vec3::Y,
            6.0,
            0.1,
            100.0,
        );

        // 1. Two crossing edges forming an X at (0.25, 0.5, 0.0)
        let pid_x = PickId::new(2, 1, 0);
        let e0 = BvhEdge::new(
            Vec3::new(-1.0, 0.5, 0.0),
            Vec3::new(1.5, 0.5, 0.0),
            pid_x,
            0,
        )
        .unwrap();
        let e1 = BvhEdge::new(
            Vec3::new(0.25, -1.0, 0.0),
            Vec3::new(0.25, 2.0, 0.0),
            pid_x,
            1,
        )
        .unwrap();
        let mut cross_scene = SceneBvh::new();
        cross_scene.set_instance(
            0,
            Vec3::ZERO,
            true,
            Arc::new(TriangleBvh::build(Vec::new(), vec![e0, e1])),
        );
        let ix_target = Vec3::new(0.25, 0.5, 0.0);
        let ix_px = cam.world_to_screen_3d(ix_target, vp).unwrap();
        let res_ix = snap_scene(
            &mut cross_scene,
            &cam,
            ix_px + Vec2::new(2.0, -2.0),
            vp,
            SnapConfig::default(),
        )
        .expect("X-crossing intersection must snap");
        assert_eq!(res_ix.kind, SnapKind::Intersection);
        assert!(res_ix.position.approx_eq(ix_target, 1e-9));

        // 2. 16-segment circular arc loop at center (1.5, -0.5, 0.0), radius 0.25
        let circle_center = Vec3::new(1.5, -0.5, 0.0);
        let radius = 0.25;
        let segs = 16usize;
        let mut circle_edges = Vec::with_capacity(segs);
        for i in 0..segs {
            let a0 = (i as f64) * std::f64::consts::TAU / (segs as f64);
            let a1 = ((i + 1) as f64) * std::f64::consts::TAU / (segs as f64);
            let p0 = circle_center + Vec3::new(radius * a0.cos(), radius * a0.sin(), 0.0);
            let p1 = circle_center + Vec3::new(radius * a1.cos(), radius * a1.sin(), 0.0);
            circle_edges.push(BvhEdge::new(p0, p1, PickId::new(2, 2, 0), i as u32).unwrap());
        }
        let mut arc_scene = SceneBvh::new();
        arc_scene.set_instance(
            0,
            Vec3::ZERO,
            true,
            Arc::new(TriangleBvh::build(Vec::new(), circle_edges)),
        );
        // Hover over the rim with Center-only mask
        let rim_pt = circle_center + Vec3::new(radius, 0.0, 0.0);
        let rim_px = cam.world_to_screen_3d(rim_pt, vp).unwrap();
        let res_arc = snap_scene(
            &mut arc_scene,
            &cam,
            rim_px,
            vp,
            SnapConfig {
                mask: SnapMask::CENTER,
                tolerance_px: 14.0,
                ..SnapConfig::default()
            },
        )
        .expect("circular arc loop must snap to its geometric center");
        assert_eq!(res_arc.kind, SnapKind::Center);
        assert!(res_arc.position.approx_eq(circle_center, 1e-6));

        // 3. Occlusion filtering: front wall at z=2 blocks rear edge at z=0 when visible_only=true
        let wall_pid = PickId::new(3, 1, 0);
        let wall_tris = vec![
            BvhTriangle::new(
                Vec3::new(-2.0, -2.0, 2.0),
                Vec3::new(2.0, -2.0, 2.0),
                Vec3::new(2.0, 2.0, 2.0),
                wall_pid,
                0,
            )
            .unwrap(),
            BvhTriangle::new(
                Vec3::new(-2.0, -2.0, 2.0),
                Vec3::new(2.0, 2.0, 2.0),
                Vec3::new(-2.0, 2.0, 2.0),
                wall_pid,
                1,
            )
            .unwrap(),
        ];
        let rear_edge = BvhEdge::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            PickId::new(3, 2, 0),
            0,
        )
        .unwrap();
        let mut occ_scene = SceneBvh::new();
        occ_scene.set_instance(
            0,
            Vec3::ZERO,
            true,
            Arc::new(TriangleBvh::build(wall_tris, Vec::new())),
        );
        occ_scene.set_instance(
            1,
            Vec3::ZERO,
            true,
            Arc::new(TriangleBvh::build(Vec::new(), vec![rear_edge])),
        );
        let rear_ep_px = cam.world_to_screen_3d(Vec3::ZERO, vp).unwrap();
        assert!(
            snap_scene(
                &mut occ_scene,
                &cam,
                rear_ep_px,
                vp,
                SnapConfig {
                    mask: SnapMask::ENDPOINT,
                    visible_only: true,
                    ..SnapConfig::default()
                },
            )
            .is_none(),
            "occluded rear endpoint must not snap when visible_only=true"
        );
        let through_ep = snap_scene(
            &mut occ_scene,
            &cam,
            rear_ep_px,
            vp,
            SnapConfig {
                mask: SnapMask::ENDPOINT,
                visible_only: false,
                ..SnapConfig::default()
            },
        )
        .expect("rear endpoint must snap when visible_only=false");
        assert_eq!(through_ep.kind, SnapKind::Endpoint);
        assert!(through_ep.position.approx_eq(Vec3::ZERO, 1e-9));
    }

    #[test]
    fn refine_gpu_pick_upgrades_to_vertex_and_falls_back_for_unindexed_layers() {
        let mut bvh = make_box_scene(Vec3::ZERO);
        let vp = Vec2::new(800.0, 600.0);
        let cam = Camera::perspective_3d(
            Vec3::new(0.0, -5.0, 6.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::Z,
            45.0_f64.to_radians(),
            0.05,
        );
        let corner = Vec3::new(1.0, -1.0, 2.0);
        let corner_px = cam.world_to_screen_3d(corner, vp).unwrap();
        let gpu_hit = PickHit {
            id: PickId::new(1, 10, 0),
            depth: 0.5,
            world_pos: Some(corner),
        };
        let refined = refine_gpu_pick(
            &mut bvh,
            &cam,
            corner_px + Vec2::new(2.0, 1.0),
            vp,
            gpu_hit,
            SelectionFilter::default(),
        )
        .expect("must refine GPU hit to Vertex");
        assert_eq!(refined.level, SelectionLevel::Vertex);
        assert!(refined.world_pos.approx_eq(corner, 1e-9));

        // Unindexed layer (e.g. transform gizmo on layer 99) outside BVH rays falls back cleanly.
        let sky_px = Vec2::new(20.0, 20.0);
        let gizmo_hit = PickHit {
            id: PickId::new(99, 3, 7),
            depth: 0.8,
            world_pos: Some(Vec3::new(5.0, 5.0, 5.0)),
        };
        let fallback = refine_gpu_pick(
            &mut bvh,
            &cam,
            sky_px,
            vp,
            gizmo_hit,
            SelectionFilter {
                mask: SelectionMask::PART,
                ..SelectionFilter::default()
            },
        )
        .expect("unindexed GPU pick must fall back to Part");
        assert_eq!(fallback.level, SelectionLevel::Part);
        assert_eq!(fallback.pick_id, PickId::new(99, 3, 0));
        assert_eq!(fallback.instance_id, None);

        // Hostile inputs never crash.
        assert!(
            snap_scene(
                &mut bvh,
                &cam,
                Vec2::new(f64::NAN, 0.0),
                Vec2::ZERO,
                SnapConfig {
                    tolerance_px: f64::INFINITY,
                    ..SnapConfig::default()
                },
            )
            .is_none()
        );
        assert!(
            select_scene(
                &mut bvh,
                &cam,
                Vec2::new(f64::INFINITY, -1.0),
                vp,
                SelectionFilter {
                    tolerance_px: -5.0,
                    ..SelectionFilter::default()
                },
            )
            .is_empty()
        );
    }

    #[test]
    fn box_corner_endpoint_snap_survives_many_hidden_rear_parts_both_directions() {
        let make_unit_box = |half: f64, obj_id: u32| -> Arc<TriangleBvh> {
            let p000 = Vec3::new(-half, -half, -half);
            let p100 = Vec3::new(half, -half, -half);
            let p110 = Vec3::new(half, half, -half);
            let p010 = Vec3::new(-half, half, -half);
            let p001 = Vec3::new(-half, -half, half);
            let p101 = Vec3::new(half, -half, half);
            let p111 = Vec3::new(half, half, half);
            let p011 = Vec3::new(-half, half, half);
            let quads = [
                (p001, p101, p111, p011, 0u16),
                (p010, p110, p100, p000, 1u16),
                (p100, p110, p111, p101, 2u16),
                (p010, p000, p001, p011, 3u16),
                (p110, p010, p011, p111, 4u16),
                (p000, p100, p101, p001, 5u16),
            ];
            let mut tris = Vec::new();
            for (i, (a, b, c, d, sub)) in quads.into_iter().enumerate() {
                let pid = PickId::new(1, obj_id, sub);
                tris.push(BvhTriangle::new(a, b, c, pid, (i * 2) as u32).unwrap());
                tris.push(BvhTriangle::new(a, c, d, pid, (i * 2 + 1) as u32).unwrap());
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
                .filter_map(|(i, (a, b))| BvhEdge::new(a, b, PickId::new(1, obj_id, 0), i as u32))
                .collect();
            Arc::new(TriangleBvh::build(tris, edges))
        };

        let vp = Vec2::new(1920.0, 1080.0);
        // Test BOTH opposite camera directions AND both instance-ID orderings so tree traversal
        // order can never mask the MAX_CONE_EDGES truncation bug.
        for &(dir_label, cam_sign) in &[("from_-Y", -1.0_f64), ("from_+Y", 1.0_f64)] {
            let corner = Vec3::new(1.0, cam_sign * 1.0, 1.0);
            let cam = Camera::perspective_3d(
                Vec3::new(0.4, cam_sign * 6.0, 1.8),
                Vec3::new(0.4, 0.0, 0.4),
                Vec3::Z,
                45.0_f64.to_radians(),
                0.05,
            );
            let corner_px = cam.world_to_screen_3d(corner, vp).unwrap();
            let probe_px = corner_px + Vec2::new(-3.0 * cam_sign.signum(), 3.0);
            let ray = cam.screen_ray(probe_px, vp).unwrap();
            let corner_t = (corner - ray.origin).dot(ray.direction);

            for &hidden_count in &[0usize, 60, 120, 400] {
                let mut scene = SceneBvh::new();
                // Place `hidden_count` small boxes strictly behind the foreground box directly
                // inside the cursor pick cone along `ray`.
                let rear_proto = make_unit_box(0.06, 100);
                for k in 0..hidden_count {
                    let t = corner_t + 2.5 + (k as f64) * 0.04;
                    let jitter_x = ((k % 5) as f64 - 2.0) * 0.01;
                    let jitter_z = (((k / 5) % 5) as f64 - 2.0) * 0.01;
                    let pos = ray.at(t) + Vec3::new(jitter_x, 0.0, jitter_z);
                    scene.set_instance(k, pos, true, Arc::clone(&rear_proto));
                }
                // Large foreground occluding box at origin [-1..1]^3
                scene.set_instance(hidden_count, Vec3::ZERO, true, make_unit_box(1.0, 1));

                let res = snap_scene(
                    &mut scene,
                    &cam,
                    probe_px,
                    vp,
                    SnapConfig {
                        mask: SnapMask::ALL,
                        tolerance_px: 14.0,
                        visible_only: true,
                        ..SnapConfig::default()
                    },
                )
                .unwrap_or_else(|| {
                    panic!("expected Endpoint snap ({dir_label}, hidden={hidden_count}), got None")
                });
                assert_eq!(
                    res.kind,
                    SnapKind::Endpoint,
                    "expected Endpoint ({dir_label}, hidden={hidden_count}), got {:?}",
                    res.kind
                );
                assert!(
                    res.position.approx_eq(corner, 1e-9),
                    "expected corner {corner:?} ({dir_label}, hidden={hidden_count}), got {:?}",
                    res.position
                );
            }
        }
    }
}
