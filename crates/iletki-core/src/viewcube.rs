//! Framework-agnostic 3D Orientation Gizmo / ViewCube math, 26-region analytical hit-testing,
//! and animated [`CameraTransition`] target builders.
//!
//! Covers all 26 interactive regions of a standard CAD ViewCube (6 cardinal faces, 12 chamfered
//! edges, and 8 chamfered corners) in pure `f64` with zero GPU readback latency.

use crate::camera::{Camera, CameraTransition, Projection, StandardView};
use crate::math::{Bounds2, Bounds3, Ray, Vec2, Vec3};

/// Viewport corner where a ViewCube navigation widget is anchored.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ViewCubeCorner {
    /// Top-right corner (standard CAD default).
    #[default]
    TopRight,
    /// Top-left corner.
    TopLeft,
    /// Bottom-right corner.
    BottomRight,
    /// Bottom-left corner.
    BottomLeft,
}

/// Configuration for the framework-agnostic ViewCube navigation widget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewCubeConfig {
    /// Viewport corner anchoring the ViewCube square.
    pub corner: ViewCubeCorner,
    /// Square widget extent in logical points (default `116.0`, clamped to `48.0..=320.0`).
    pub size_px: f64,
    /// Margin from viewport edges in logical points (default `14.0`, clamped to `0.0..=160.0`).
    pub margin_px: f64,
    /// Duration of animated [`CameraTransition`] when clicking a region, in seconds (`0.30`).
    pub transition_duration_s: f64,
    /// Camera framing margin multiplier passed to [`Camera::fit_3d`] (default `1.22`).
    pub fit_padding: f64,
    /// Whether to render the RGB X/Y/Z orientation axis tripod alongside the cube.
    pub show_axes: bool,
}

impl Default for ViewCubeConfig {
    fn default() -> Self {
        Self {
            corner: ViewCubeCorner::TopRight,
            size_px: 116.0,
            margin_px: 14.0,
            transition_duration_s: 0.30,
            fit_padding: 1.22,
            show_axes: true,
        }
    }
}

impl ViewCubeConfig {
    /// Returns a sanitized copy with all scalar parameters clamped to safe finite ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            corner: self.corner,
            size_px: if self.size_px.is_finite() {
                self.size_px.clamp(48.0, 320.0)
            } else {
                116.0
            },
            margin_px: if self.margin_px.is_finite() {
                self.margin_px.clamp(0.0, 160.0)
            } else {
                14.0
            },
            transition_duration_s: if self.transition_duration_s.is_finite() {
                self.transition_duration_s.clamp(0.0, 2.0)
            } else {
                0.30
            },
            fit_padding: if self.fit_padding.is_finite() {
                self.fit_padding.clamp(1.0, 3.0)
            } else {
                1.22
            },
            show_axes: self.show_axes,
        }
    }
}

/// Topological category of an interactive [`ViewCubeRegion`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewCubeRegionKind {
    /// One of the 6 orthogonal cardinal faces (`Top`, `Bottom`, `Front`, `Back`, `Left`, `Right`).
    Face,
    /// One of the 12 45-degree chamfered edges between two adjacent faces.
    Edge,
    /// One of the 8 isometric corners where three faces meet.
    Corner,
}

/// One of the 26 clickable orientation regions on a Z-up CAD ViewCube.
///
/// Each region is uniquely addressed by signed axis components `(sx, sy, sz)` in `{-1, 0, +1}^3`
/// excluding `(0, 0, 0)`:
/// - `sx`: `-1` = Left, `+1` = Right
/// - `sy`: `-1` = Front, `+1` = Back
/// - `sz`: `-1` = Bottom, `+1` = Top
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewCubeRegion {
    sx: i8,
    sy: i8,
    sz: i8,
}

impl ViewCubeRegion {
    /// `+Z` Top face.
    pub const TOP: Self = Self {
        sx: 0,
        sy: 0,
        sz: 1,
    };
    /// `-Z` Bottom face.
    pub const BOTTOM: Self = Self {
        sx: 0,
        sy: 0,
        sz: -1,
    };
    /// `-Y` Front face.
    pub const FRONT: Self = Self {
        sx: 0,
        sy: -1,
        sz: 0,
    };
    /// `+Y` Back face.
    pub const BACK: Self = Self {
        sx: 0,
        sy: 1,
        sz: 0,
    };
    /// `+X` Right face.
    pub const RIGHT: Self = Self {
        sx: 1,
        sy: 0,
        sz: 0,
    };
    /// `-X` Left face.
    pub const LEFT: Self = Self {
        sx: -1,
        sy: 0,
        sz: 0,
    };
    /// Standard southeast isometric corner (`+X, -Y, +Z`).
    pub const ISO_TOP_FRONT_RIGHT: Self = Self {
        sx: 1,
        sy: -1,
        sz: 1,
    };

    /// Constructs a region from signed axis indicators clamped to `-1..=1`, returning `None` if all
    /// three components are zero.
    #[must_use]
    pub const fn from_dir(sx: i8, sy: i8, sz: i8) -> Option<Self> {
        let sx = sx.signum();
        let sy = sy.signum();
        let sz = sz.signum();
        if sx == 0 && sy == 0 && sz == 0 {
            None
        } else {
            Some(Self { sx, sy, sz })
        }
    }

    /// Returns the signed `(sx, sy, sz)` integer coordinates in `{-1, 0, +1}`.
    #[must_use]
    pub const fn coords(self) -> (i8, i8, i8) {
        (self.sx, self.sy, self.sz)
    }

    /// Classifies this region as a [`ViewCubeRegionKind::Face`], [`ViewCubeRegionKind::Edge`], or
    /// [`ViewCubeRegionKind::Corner`].
    #[must_use]
    pub const fn kind(self) -> ViewCubeRegionKind {
        let non_zero = (self.sx != 0) as u8 + (self.sy != 0) as u8 + (self.sz != 0) as u8;
        match non_zero {
            1 => ViewCubeRegionKind::Face,
            2 => ViewCubeRegionKind::Edge,
            _ => ViewCubeRegionKind::Corner,
        }
    }

    /// Compact stable index in `0..26` for GPU uniform highlighting or lookup tables.
    #[must_use]
    pub const fn region_index(self) -> u32 {
        let raw = ((self.sx + 1) as u32) * 9 + ((self.sy + 1) as u32) * 3 + ((self.sz + 1) as u32);
        // Slot 13 is (0, 0, 0), so compact indices 14..=26 down to 13..=25.
        if raw > 13 { raw - 1 } else { raw }
    }

    /// Unit vector pointing from the scene pivot toward the target camera eye (Z-up convention).
    #[must_use]
    pub fn eye_direction(self) -> Vec3 {
        Vec3::new(f64::from(self.sx), f64::from(self.sy), f64::from(self.sz))
            .normalized()
            .unwrap_or(Vec3::Z)
    }

    /// World up hint appropriate for this orientation (Z-up for side/iso views, ±Y for Top/Bottom).
    #[must_use]
    pub fn up_hint(self) -> Vec3 {
        if self.sx == 0 && self.sy == 0 {
            if self.sz >= 0 { Vec3::Y } else { -Vec3::Y }
        } else {
            Vec3::Z
        }
    }

    /// Maps cardinal faces and the standard southeast corner to [`StandardView`], when exact.
    #[must_use]
    pub const fn standard_view(self) -> Option<StandardView> {
        match (self.sx, self.sy, self.sz) {
            (0, 0, 1) => Some(StandardView::Top),
            (0, 0, -1) => Some(StandardView::Bottom),
            (0, -1, 0) => Some(StandardView::Front),
            (0, 1, 0) => Some(StandardView::Back),
            (1, 0, 0) => Some(StandardView::Right),
            (-1, 0, 0) => Some(StandardView::Left),
            (1, -1, 1) => Some(StandardView::Isometric),
            _ => None,
        }
    }

    /// Human-readable CAD label for tooltips and status bars.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match (self.sx, self.sy, self.sz) {
            (0, 0, 1) => "TOP",
            (0, 0, -1) => "BOTTOM",
            (0, -1, 0) => "FRONT",
            (0, 1, 0) => "BACK",
            (1, 0, 0) => "RIGHT",
            (-1, 0, 0) => "LEFT",
            (0, -1, 1) => "TOP-FRONT",
            (0, 1, 1) => "TOP-BACK",
            (1, 0, 1) => "TOP-RIGHT",
            (-1, 0, 1) => "TOP-LEFT",
            (0, -1, -1) => "BOTTOM-FRONT",
            (0, 1, -1) => "BOTTOM-BACK",
            (1, 0, -1) => "BOTTOM-RIGHT",
            (-1, 0, -1) => "BOTTOM-LEFT",
            (1, -1, 0) => "FRONT-RIGHT",
            (-1, -1, 0) => "FRONT-LEFT",
            (1, 1, 0) => "BACK-RIGHT",
            (-1, 1, 0) => "BACK-LEFT",
            (1, -1, 1) => "TOP-FRONT-RIGHT",
            (-1, -1, 1) => "TOP-FRONT-LEFT",
            (1, 1, 1) => "TOP-BACK-RIGHT",
            (-1, 1, 1) => "TOP-BACK-LEFT",
            (1, -1, -1) => "BOTTOM-FRONT-RIGHT",
            (-1, -1, -1) => "BOTTOM-FRONT-LEFT",
            (1, 1, -1) => "BOTTOM-BACK-RIGHT",
            (-1, 1, -1) => "BOTTOM-BACK-LEFT",
            _ => "VIEW",
        }
    }
}

/// Analytical hit result returned by [`viewcube_hit_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewCubeHit {
    /// Hit face, chamfered edge, or corner region.
    pub region: ViewCubeRegion,
    /// Unit outward surface normal at the intersection point in cube-local space.
    pub local_normal: Vec3,
}

/// Computes the ViewCube widget's viewport-local square rectangle in logical points.
///
/// Returns `None` if `viewport_logical` is too small or non-finite.
#[must_use]
pub fn viewcube_rect(config: ViewCubeConfig, viewport_logical: Vec2) -> Option<Bounds2> {
    if !viewport_logical.is_finite() || viewport_logical.x <= 1.0 || viewport_logical.y <= 1.0 {
        return None;
    }
    let cfg = config.sanitized();
    let max_dim = viewport_logical.x.min(viewport_logical.y);
    let size = cfg.size_px.min(max_dim * 0.45);
    if size < 24.0 {
        return None;
    }
    let margin = cfg.margin_px.min((max_dim - size).max(0.0) * 0.5);
    let x = match cfg.corner {
        ViewCubeCorner::TopRight | ViewCubeCorner::BottomRight => {
            (viewport_logical.x - margin - size).max(0.0)
        }
        ViewCubeCorner::TopLeft | ViewCubeCorner::BottomLeft => margin,
    };
    let y = match cfg.corner {
        ViewCubeCorner::TopRight | ViewCubeCorner::TopLeft => margin,
        ViewCubeCorner::BottomRight | ViewCubeCorner::BottomLeft => {
            (viewport_logical.y - margin - size).max(0.0)
        }
    };
    Some(Bounds2::from_corners(
        Vec2::new(x, y),
        Vec2::new(x + size, y + size),
    ))
}

/// Extracts the camera's orthonormal `(right, up, forward)` world basis for ViewCube projection,
/// returning `None` for 2D orthographic cameras.
#[must_use]
pub fn viewcube_camera_basis(camera: &Camera) -> Option<(Vec3, Vec3, Vec3)> {
    match camera.projection {
        Projection::Perspective3D { .. } | Projection::Ortho3D { .. } => {
            let right = camera.right_3d().normalized()?;
            let up = camera.up_3d().normalized()?;
            let forward = camera.forward_3d().normalized()?;
            Some((right, up, forward))
        }
        Projection::Ortho2D { .. } => None,
    }
}

/// Distance of the local ViewCube camera from the cube center (must match GPU rendering).
pub const VIEWCUBE_CAMERA_DIST: f64 = 4.6;

/// Half-FOV tangent of the mild perspective projection used by the ViewCube (`~30°` vertical FOV).
pub const VIEWCUBE_TAN_HALF_FOV: f64 = 0.275;

/// Half-extent of the ViewCube body (`[-HALF, +HALF]^3`).
pub const VIEWCUBE_HALF_EXTENT: f64 = 0.72;

/// Chamfer threshold fraction (`|coord| >= HALF * CHAMFER_FRAC` selects edge/corner regions).
pub const VIEWCUBE_CHAMFER_FRAC: f64 = 0.70;

/// Analytically hit-tests `cursor_logical` against the 26 interactive regions of the ViewCube.
///
/// Uses the exact same mild-perspective cube camera as `ViewCubeLayer` so hover highlights and
/// clicks align pixel-for-pixel with rendered facets at zero GPU readback cost.
#[must_use]
pub fn viewcube_hit_test(
    camera: &Camera,
    config: ViewCubeConfig,
    cursor_logical: Vec2,
    viewport_logical: Vec2,
) -> Option<ViewCubeHit> {
    if !cursor_logical.is_finite() {
        return None;
    }
    let rect = viewcube_rect(config, viewport_logical)?;
    if cursor_logical.x < rect.min.x
        || cursor_logical.x > rect.max.x
        || cursor_logical.y < rect.min.y
        || cursor_logical.y > rect.max.y
    {
        return None;
    }
    let (right, up, forward) = viewcube_camera_basis(camera)?;
    let size = rect.size();
    if size.x <= 0.0 || size.y <= 0.0 {
        return None;
    }
    let ndc_x = ((cursor_logical.x - rect.min.x) / size.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((cursor_logical.y - rect.min.y) / size.y) * 2.0;

    let eye = -forward * VIEWCUBE_CAMERA_DIST;
    let ray_dir =
        (forward + right * (ndc_x * VIEWCUBE_TAN_HALF_FOV) + up * (ndc_y * VIEWCUBE_TAN_HALF_FOV))
            .normalized()?;
    let ray = Ray::new(eye, ray_dir)?;
    let cube = Bounds3::from_corners(
        Vec3::splat(-VIEWCUBE_HALF_EXTENT),
        Vec3::splat(VIEWCUBE_HALF_EXTENT),
    );
    let (t_near, _) = cube.intersect_ray(ray, VIEWCUBE_CAMERA_DIST * 2.0)?;
    let p = ray.at(t_near);

    // Determine primary face normal from largest magnitude coordinate.
    let ax = p.x.abs();
    let ay = p.y.abs();
    let az = p.z.abs();
    let local_normal = if ax >= ay && ax >= az {
        Vec3::new(p.x.signum(), 0.0, 0.0)
    } else if ay >= ax && ay >= az {
        Vec3::new(0.0, p.y.signum(), 0.0)
    } else {
        Vec3::new(0.0, 0.0, p.z.signum())
    };

    // Classify face vs. edge vs. corner cleanly using the chamfer fraction.
    let thresh = VIEWCUBE_HALF_EXTENT * VIEWCUBE_CHAMFER_FRAC;
    let sx = if ax >= thresh { p.x.signum() as i8 } else { 0 };
    let sy = if ay >= thresh { p.y.signum() as i8 } else { 0 };
    let sz = if az >= thresh { p.z.signum() as i8 } else { 0 };
    let region = ViewCubeRegion::from_dir(sx, sy, sz).or_else(|| {
        ViewCubeRegion::from_dir(
            local_normal.x as i8,
            local_normal.y as i8,
            local_normal.z as i8,
        )
    })?;

    Some(ViewCubeHit {
        region,
        local_normal,
    })
}

/// Builds a destination [`Camera`] framing `bounds` from `region`, preserving the current camera's
/// projection mode (`Perspective3D` vs `Ortho3D`), FOV, near plane, and active clip planes.
///
/// Returns `(target_camera, new_orbit_pivot)`.
#[must_use]
pub fn viewcube_target_camera(
    current: &Camera,
    bounds: Bounds3,
    viewport_logical: Vec2,
    region: ViewCubeRegion,
    padding: f64,
) -> Option<(Camera, Vec3)> {
    let center = bounds.center()?;
    let eye_dir = region.eye_direction();
    let up = region.up_hint();
    let dist = bounds.radius().max(1.0) * 3.0;
    let eye = center + eye_dir * dist;

    let mut target = match current.projection {
        Projection::Perspective3D { fov_y, near, .. } => {
            Camera::perspective_3d(eye, center, up, fov_y, near)
        }
        Projection::Ortho3D {
            view_height,
            near,
            far,
            ..
        } => Camera::ortho_3d(eye, center, up, view_height, near, far),
        Projection::Ortho2D { .. } => return None,
    };
    target.set_clip_planes(current.clip_planes());
    let pivot = target.fit_3d(bounds, viewport_logical, padding)?;
    Some((target, pivot))
}

/// Convenience helper creating a smooth [`CameraTransition`] from `current` to `region` framing
/// `bounds`, returning `(transition, new_orbit_pivot)`.
#[must_use]
pub fn viewcube_transition(
    current: &Camera,
    bounds: Bounds3,
    viewport_logical: Vec2,
    region: ViewCubeRegion,
    config: ViewCubeConfig,
) -> Option<(CameraTransition, Vec3)> {
    let cfg = config.sanitized();
    let (target, pivot) =
        viewcube_target_camera(current, bounds, viewport_logical, region, cfg.fit_padding)?;
    let mut transition = CameraTransition::default();
    transition.start(current.clone(), target, cfg.transition_duration_s);
    Some((transition, pivot))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_26_regions_have_unique_indices_and_valid_basis() {
        let mut seen = [false; 26];
        let mut faces = 0;
        let mut edges = 0;
        let mut corners = 0;
        for sx in -1..=1 {
            for sy in -1..=1 {
                for sz in -1..=1 {
                    let Some(r) = ViewCubeRegion::from_dir(sx, sy, sz) else {
                        assert_eq!((sx, sy, sz), (0, 0, 0));
                        continue;
                    };
                    let idx = r.region_index() as usize;
                    assert!(idx < 26);
                    assert!(!seen[idx], "duplicate index {idx}");
                    seen[idx] = true;
                    assert!((r.eye_direction().length() - 1.0).abs() < 1e-12);
                    assert!(r.up_hint().is_finite());
                    match r.kind() {
                        ViewCubeRegionKind::Face => faces += 1,
                        ViewCubeRegionKind::Edge => edges += 1,
                        ViewCubeRegionKind::Corner => corners += 1,
                    }
                }
            }
        }
        assert_eq!((faces, edges, corners), (6, 12, 8));
        assert!(seen.iter().all(|&b| b));
    }

    #[test]
    fn hit_test_resolves_front_face_edge_and_corner_and_builds_transition() {
        let vp = Vec2::new(1280.0, 800.0);
        let cfg = ViewCubeConfig::default();
        let rect = viewcube_rect(cfg, vp).unwrap();
        let center = (rect.min + rect.max) * 0.5;

        // Camera looking straight at the FRONT (-Y) face.
        let cam_front = Camera::perspective_3d(
            Vec3::new(0.0, -10.0, 0.0),
            Vec3::ZERO,
            Vec3::Z,
            45.0_f64.to_radians(),
            0.05,
        );
        let hit_center = viewcube_hit_test(&cam_front, cfg, center, vp).expect("must hit FRONT");
        assert_eq!(hit_center.region, ViewCubeRegion::FRONT);
        assert_eq!(hit_center.region.kind(), ViewCubeRegionKind::Face);

        // Moving toward top-right corner of the projected front face hits TOP-FRONT-RIGHT corner.
        let half = rect.size().x * 0.5;
        let hit_corner = viewcube_hit_test(
            &cam_front,
            cfg,
            center + Vec2::new(half * 0.54, -half * 0.54),
            vp,
        )
        .expect("must hit corner");
        assert_eq!(hit_corner.region, ViewCubeRegion::ISO_TOP_FRONT_RIGHT);
        assert_eq!(hit_corner.region.kind(), ViewCubeRegionKind::Corner);

        // Outside the ViewCube widget returns None.
        assert!(viewcube_hit_test(&cam_front, cfg, Vec2::new(10.0, 10.0), vp).is_none());

        // Transition builds smoothly while preserving clip planes.
        let mut cam_clip = cam_front.clone();
        let clip = crate::math::Plane::from_normal_point(Vec3::Z, Vec3::ZERO).unwrap();
        cam_clip.set_clip_planes(&[clip]);
        let bounds = Bounds3::from_corners(Vec3::new(-4.0, -4.0, 0.0), Vec3::new(4.0, 4.0, 4.0));
        let (mut tr, pivot) =
            viewcube_transition(&cam_clip, bounds, vp, ViewCubeRegion::TOP, cfg).unwrap();
        assert!(pivot.approx_eq(Vec3::new(0.0, 0.0, 2.0), 1e-9));
        let mut animated = cam_clip.clone();
        tr.tick(1.0, &mut animated);
        assert_eq!(animated.clip_planes().len(), 1);
        assert!(animated.forward_3d().approx_eq(-Vec3::Z, 1e-6));
    }

    #[test]
    fn hostile_inputs_and_2d_cameras_never_crash() {
        let cam2d = Camera::ortho_2d(Vec2::ZERO, 1.0);
        assert!(
            viewcube_hit_test(
                &cam2d,
                ViewCubeConfig::default(),
                Vec2::new(100.0, 100.0),
                Vec2::new(800.0, 600.0),
            )
            .is_none()
        );
        assert!(viewcube_rect(ViewCubeConfig::default(), Vec2::new(f64::NAN, 0.0)).is_none());
    }
}
