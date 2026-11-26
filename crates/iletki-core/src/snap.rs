//! Precision `f64` CAD snapping (endpoint, midpoint, center, intersection, perpendicular, edge,
//! face plane and construction grid) and hierarchical topological selection filters
//! (`Vertex > Edge > Face > Part > Assembly`) built on top of [`crate::bvh::SceneBvh`].
//!
//! Zero external dependencies, `wasm32`-compatible, and fully section-clip-plane aware:
//! edges sliced by active [`Plane`]s automatically expose exact `f64` cut intersections while
//! discarding clipped-away geometry.

use crate::bvh::{BvhEdge, RayCone, RayHit, SceneBvh};
use crate::camera::{Camera, Projection};
use crate::math::{Plane, Ray, Vec2, Vec3};
use crate::mode::{PickHit, PickId};

const CLIP_EPS: f64 = 1e-9;
const MAX_CONE_EDGES: usize = 512;
const MAX_PAIRWISE_EDGES: usize = 64;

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
        // Find two edges chained to e0.b (p0 -> p1 -> p2 -> p3) with matching chord lengths.
        for (j, e1) in sample.iter().enumerate() {
            if j == i || e1.instance_id != e0.instance_id {
                continue;
            }
            let p2 = if (e1.a - e0.b).length() <= len0 * 1e-3 {
                e1.b
            } else if (e1.b - e0.b).length() <= len0 * 1e-3 {
                e1.a
            } else {
                continue;
            };
            let len1 = (p2 - e0.b).length();
            if (len1 - len0).abs() > len0 * 0.05 {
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
                let p3 = if (e2.a - p2).length() <= len0 * 1e-3 {
                    e2.b
                } else if (e2.b - p2).length() <= len0 * 1e-3 {
                    e2.a
                } else {
                    continue;
                };
                if (p3 - e0.a).length() <= len0 * 1e-3 {
                    continue;
                }
                let in_plane = (p3 - e0.a).dot(plane_n).abs() <= radius * 1e-3;
                let on_circle = ((p3 - center).length() - radius).abs() <= radius * 2e-3;
                let chord_ok = ((p3 - p2).length() - len0).abs() <= len0 * 0.05;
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

/// Checks whether candidate world point `pt` is unoccluded from `ray.origin` when `visible_only`
/// is enabled.
fn is_point_visible(
    bvh: &mut SceneBvh,
    ray_origin: Vec3,
    pt: Vec3,
    clip_planes: &[Plane],
    visible_only: bool,
) -> bool {
    if !visible_only {
        return true;
    }
    let delta = pt - ray_origin;
    let dist = delta.length();
    if !dist.is_finite() || dist <= 1e-9 {
        return true;
    }
    let Some(test_ray) = Ray::new(ray_origin, delta) else {
        return false;
    };
    let eps = (dist * 1e-4).max(1e-5);
    let max_t = (dist - eps).max(0.0);
    if max_t <= 0.0 {
        return true;
    }
    bvh.raycast(test_ray, clip_planes, max_t).is_none()
}

/// Collects clipped candidate segments inside `cone` from explicit CAD edges (falling back to
/// triangle boundary edges on chunks that have no authored wireframe edges).
fn collect_cone_segments(
    bvh: &mut SceneBvh,
    cone: RayCone,
    clip_planes: &[Plane],
    layer_filter: Option<u16>,
) -> Vec<ClippedSegment> {
    let mut out = Vec::new();
    bvh.visit_instances_in_cone(cone, |inst| {
        if out.len() >= MAX_CONE_EDGES {
            return;
        }
        let origin = inst.origin;
        let inst_id = inst.instance_id;
        if inst.blas.edge_count() > 0 {
            inst.blas
                .visit_edges_in_cone(cone, origin, |edge: &BvhEdge| {
                    if out.len() >= MAX_CONE_EDGES {
                        return;
                    }
                    if layer_filter.is_some_and(|l| edge.pick_id.layer != l) {
                        return;
                    }
                    if let Some(seg) = clip_segment_planes(
                        origin + edge.a,
                        origin + edge.b,
                        edge.pick_id,
                        inst_id,
                        clip_planes,
                    ) {
                        out.push(seg);
                    }
                });
        } else {
            inst.blas.visit_triangles_in_cone(cone, origin, |tri| {
                if out.len() >= MAX_CONE_EDGES {
                    return;
                }
                if layer_filter.is_some_and(|l| tri.pick_id.layer != l) {
                    return;
                }
                let a = origin + tri.a;
                let b = origin + tri.b;
                let c = origin + tri.c;
                for (p0, p1) in [(a, b), (b, c), (c, a)] {
                    if out.len() >= MAX_CONE_EDGES {
                        break;
                    }
                    if let Some(seg) =
                        clip_segment_planes(p0, p1, tri.pick_id, inst_id, clip_planes)
                    {
                        out.push(seg);
                    }
                }
            });
        }
    });
    out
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
    let cone = camera_pick_cone(camera, screen_pos, viewport_size, cfg.tolerance_px)?;
    let ray = cone.ray;
    let clip_planes = camera.clip_planes();

    let mut best: Option<SnapResult> = None;
    let mut consider = |kind: SnapKind,
                        pos: Vec3,
                        normal: Option<Vec3>,
                        pick_id: PickId,
                        instance_id: Option<u32>,
                        enforce_screen_tol: bool,
                        bvh_ref: &mut SceneBvh| {
        if !cfg.mask.contains(kind) || !pos.is_finite() {
            return;
        }
        let Some(proj) = camera.world_to_screen_3d(pos, viewport_size) else {
            return;
        };
        let sdist = (proj - screen_pos).length();
        if !sdist.is_finite() || (enforce_screen_tol && sdist > cfg.tolerance_px) {
            return;
        }
        let ray_t = (pos - ray.origin).dot(ray.direction);
        if !ray_t.is_finite() || ray_t < 0.0 {
            return;
        }
        // Check if this candidate can beat the current winner before doing an occlusion raycast.
        if let Some(cur) = best {
            let new_rank = kind.priority_rank();
            let cur_rank = cur.kind.priority_rank();
            if new_rank > cur_rank {
                return;
            }
            if new_rank == cur_rank
                && sdist >= cur.screen_distance_px - 1e-6
                && ((sdist - cur.screen_distance_px).abs() > 1e-6 || ray_t >= cur.ray_t)
            {
                return;
            }
        }
        if kind != SnapKind::Grid
            && kind != SnapKind::FacePlane
            && !is_point_visible(bvh_ref, ray.origin, pos, clip_planes, cfg.visible_only)
        {
            return;
        }
        best = Some(SnapResult {
            kind,
            position: pos,
            normal,
            screen_distance_px: sdist,
            ray_t,
            pick_id,
            instance_id,
        });
    };

    // 1. Collect clipped edges inside the cursor pick cone for Endpoint / Midpoint / Intersection /
    //    Perpendicular / NearestEdge / Arc-Center snaps.
    let need_edges = cfg.mask.contains(SnapKind::Endpoint)
        || cfg.mask.contains(SnapKind::Midpoint)
        || cfg.mask.contains(SnapKind::Intersection)
        || cfg.mask.contains(SnapKind::Perpendicular)
        || cfg.mask.contains(SnapKind::NearestEdge)
        || cfg.mask.contains(SnapKind::Center);
    let segments = if need_edges {
        collect_cone_segments(bvh, cone, clip_planes, None)
    } else {
        Vec::new()
    };

    for seg in &segments {
        let inst = Some(seg.instance_id);
        if cfg.mask.contains(SnapKind::Endpoint) {
            consider(
                SnapKind::Endpoint,
                seg.a,
                None,
                seg.pick_id,
                inst,
                true,
                bvh,
            );
            consider(
                SnapKind::Endpoint,
                seg.b,
                None,
                seg.pick_id,
                inst,
                true,
                bvh,
            );
        }
        if cfg.mask.contains(SnapKind::Intersection) {
            if seg.a_clipped {
                consider(
                    SnapKind::Intersection,
                    seg.a,
                    None,
                    seg.pick_id,
                    inst,
                    true,
                    bvh,
                );
            }
            if seg.b_clipped {
                consider(
                    SnapKind::Intersection,
                    seg.b,
                    None,
                    seg.pick_id,
                    inst,
                    true,
                    bvh,
                );
            }
        }
        if cfg.mask.contains(SnapKind::Midpoint) {
            let mid = (seg.a + seg.b) * 0.5;
            consider(SnapKind::Midpoint, mid, None, seg.pick_id, inst, true, bvh);
        }
        if cfg.mask.contains(SnapKind::Perpendicular)
            && let Some(ref_pt) = cfg.reference_point
        {
            let v = seg.b - seg.a;
            let len2 = v.length_squared();
            if len2 > 1e-24 {
                let s = (ref_pt - seg.a).dot(v) / len2;
                if (0.0..=1.0).contains(&s) {
                    let foot = seg.a + v * s;
                    let normal = (ref_pt - foot).normalized();
                    consider(
                        SnapKind::Perpendicular,
                        foot,
                        normal,
                        seg.pick_id,
                        inst,
                        true,
                        bvh,
                    );
                }
            }
        }
        if cfg.mask.contains(SnapKind::NearestEdge) {
            let (pt, _, _) = closest_ray_segment(ray, seg.a, seg.b);
            consider(
                SnapKind::NearestEdge,
                pt,
                None,
                seg.pick_id,
                inst,
                true,
                bvh,
            );
        }
    }

    // 2. Pairwise 3D edge-to-edge intersections inside the pick cone.
    if cfg.mask.contains(SnapKind::Intersection) && segments.len() >= 2 {
        let limit = segments.len().min(MAX_PAIRWISE_EDGES);
        for i in 0..limit {
            let Some(s0) = segments.get(i) else {
                continue;
            };
            let len0 = (s0.b - s0.a).length();
            for j in (i + 1)..limit {
                let Some(s1) = segments.get(j) else {
                    continue;
                };
                let tol = (len0.min((s1.b - s1.a).length()) * 1e-4).max(1e-6);
                if let Some(ix) = segment_segment_intersection(s0.a, s0.b, s1.a, s1.b, tol) {
                    consider(
                        SnapKind::Intersection,
                        ix,
                        None,
                        s0.pick_id,
                        Some(s0.instance_id),
                        true,
                        bvh,
                    );
                }
            }
        }
    }

    // 3. Circular/arc edge-loop center detection.
    //    In CAD workflows, hovering on an arc/circle's perimeter resolves its center even when
    //    the center itself lies outside the cursor tolerance radius, provided the rim chords
    //    were captured inside the pick cone and the center projects in front of the camera.
    if cfg.mask.contains(SnapKind::Center)
        && let Some((center, pid, inst_id)) = detect_arc_center(&segments)
    {
        consider(
            SnapKind::Center,
            center,
            None,
            pid,
            Some(inst_id),
            false,
            bvh,
        );
    }

    // 4. Direct raycast against solid faces (for FacePlane, planar face Center, and face-plane
    //    Perpendicular foot).
    let need_face = cfg.mask.contains(SnapKind::FacePlane)
        || cfg.mask.contains(SnapKind::Center)
        || (cfg.mask.contains(SnapKind::Perpendicular) && cfg.reference_point.is_some());
    if need_face && let Some(hit) = bvh.raycast(ray, clip_planes, cone.max_t) {
        if cfg.mask.contains(SnapKind::Center) {
            let centroid = bvh
                .instance(hit.instance_id as usize)
                .and_then(|inst| inst.blas.face_centroid(hit.pick_id, inst.origin));
            if let Some(c) = centroid {
                consider(
                    SnapKind::Center,
                    c,
                    Some(hit.normal),
                    hit.pick_id,
                    Some(hit.instance_id),
                    true,
                    bvh,
                );
            }
        }
        if cfg.mask.contains(SnapKind::Perpendicular)
            && let Some(ref_pt) = cfg.reference_point
        {
            let signed = (ref_pt - hit.point).dot(hit.normal);
            let foot = ref_pt - hit.normal * signed;
            consider(
                SnapKind::Perpendicular,
                foot,
                Some(hit.normal),
                hit.pick_id,
                Some(hit.instance_id),
                true,
                bvh,
            );
        }
        if cfg.mask.contains(SnapKind::FacePlane) {
            consider(
                SnapKind::FacePlane,
                hit.point,
                Some(hit.normal),
                hit.pick_id,
                Some(hit.instance_id),
                true,
                bvh,
            );
        }
    }

    // 5. Optional construction-plane grid fallback (lowest priority).
    if best.is_none()
        && cfg.mask.contains(SnapKind::Grid)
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
            if let Some(proj) = camera.world_to_screen_3d(snapped, viewport_size) {
                let sdist = (proj - screen_pos).length();
                if sdist.is_finite() {
                    let ray_t = (snapped - ray.origin).dot(ray.direction).max(0.0);
                    best = Some(SnapResult {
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

    best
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
    let Some(cone) = camera_pick_cone(camera, screen_pos, viewport_size, flt.tolerance_px) else {
        return Vec::new();
    };
    let ray = cone.ray;
    let clip_planes = camera.clip_planes();
    let visible_only = flt.policy == SelectionPolicy::VisibleOnly;

    let mut candidates = Vec::new();

    // 1. Vertex and Edge candidates inside cursor pick cone.
    let want_v = flt.mask.contains(SelectionLevel::Vertex);
    let want_e = flt.mask.contains(SelectionLevel::Edge);
    if want_v || want_e {
        let segments = collect_cone_segments(bvh, cone, clip_planes, flt.layer_filter);
        for seg in &segments {
            if !flt.accepts_pick(seg.pick_id) {
                continue;
            }
            if want_v {
                for pt in [seg.a, seg.b] {
                    let Some(proj) = camera.world_to_screen_3d(pt, viewport_size) else {
                        continue;
                    };
                    let sdist = (proj - screen_pos).length();
                    let ray_t = (pt - ray.origin).dot(ray.direction);
                    if sdist <= flt.tolerance_px
                        && ray_t >= 0.0
                        && is_point_visible(bvh, ray.origin, pt, clip_planes, visible_only)
                    {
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
                if let Some(proj) = camera.world_to_screen_3d(pt, viewport_size) {
                    let sdist = (proj - screen_pos).length();
                    if sdist <= flt.tolerance_px
                        && ray_t >= 0.0
                        && is_point_visible(bvh, ray.origin, pt, clip_planes, visible_only)
                    {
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

    // 2. Face / Part / Assembly candidates along the exact cursor ray.
    let surface_level = if flt.mask.contains(SelectionLevel::Face) {
        Some(SelectionLevel::Face)
    } else if flt.mask.contains(SelectionLevel::Part) {
        Some(SelectionLevel::Part)
    } else if flt.mask.contains(SelectionLevel::Assembly) {
        Some(SelectionLevel::Assembly)
    } else {
        None
    };

    if let Some(level) = surface_level {
        let mut push_hit = |hit: RayHit| {
            if !flt.accepts_pick(hit.pick_id) {
                return;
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
        };

        if visible_only {
            if let Some(hit) = bvh.raycast(ray, clip_planes, cone.max_t) {
                push_hit(hit);
            }
        } else {
            for hit in bvh.raycast_all(ray, clip_planes, cone.max_t) {
                push_hit(hit);
            }
        }
    }

    // Sort by strict CAD priority (`Vertex > Edge > Face > Part > Assembly`), then screen
    // proximity (for vertices/edges) and ray depth (front-to-back).
    candidates.sort_by(|a, b| {
        a.level
            .priority_rank()
            .cmp(&b.level.priority_rank())
            .then_with(|| a.ray_t.total_cmp(&b.ray_t))
            .then_with(|| a.screen_distance_px.total_cmp(&b.screen_distance_px))
    });

    // Deduplicate identical entities (e.g. shared vertices from adjacent edges or multiple
    // triangles on the same face/part).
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

    if visible_only {
        // For VisibleOnly with multiple Vertex/Edge hits inside tolerance, prefer closest to cursor
        // within the highest winning level.
        if let Some(win_level) = deduped.first().map(|c| c.level) {
            let mut best_in_level: Option<SelectionCandidate> = None;
            for cand in deduped.into_iter().filter(|c| c.level == win_level) {
                let better = best_in_level.is_none_or(|cur| {
                    cand.screen_distance_px < cur.screen_distance_px - 1e-6
                        || ((cand.screen_distance_px - cur.screen_distance_px).abs() <= 1e-6
                            && cand.ray_t < cur.ray_t)
                });
                if better {
                    best_in_level = Some(cand);
                }
            }
            return best_in_level.into_iter().collect();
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
    use crate::bvh::{BvhTriangle, TriangleBvh};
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
}
