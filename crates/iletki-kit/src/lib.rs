//! Optional zero-overhead first-party plugins for `iletki`:
//!
//! - `viewcube` feature: 26-region 3D CAD [`ViewCubeLayer`] and composable [`ViewCubePlugin`] with
//!   crisp SDF face labels and smooth [`iletki_core::CameraTransition`] navigation.
//! - `snap` feature: precision `f64` CAD snapping ([`snap_scene`]), hierarchical topological
//!   selection filters ([`select_scene`], [`refine_gpu_pick`]), GPU OSNAP overlay
//!   ([`CadSnapOverlayLayer`]), and composable [`CadSnapPlugin`].
//! - `annotations` feature: `f64` engineering measurement math ([`measure_distance`],
//!   [`measure_angle`], [`measure_polygon`]), crisp SDF 2D/3D text, callouts and dimensioning
//!   ([`AnnotationLayer`]), and interactive [`AnnotationPlugin`].
//!
//! `iletki-kit` depends strictly on `iletki-core` and `iletki-wgpu` (zero dependency on
//! `iletki-2d`, `iletki-3d`, or any UI/windowing framework). Disable unused features to compile
//! zero bytes for them.

#[cfg(any(feature = "viewcube", feature = "annotations"))]
pub mod sdf_font;

#[cfg(feature = "viewcube")]
pub mod viewcube;

#[cfg(feature = "snap")]
pub mod snap;

#[cfg(feature = "annotations")]
pub mod measure;

#[cfg(feature = "annotations")]
pub mod annotation;

#[cfg(any(feature = "viewcube", feature = "annotations"))]
pub use sdf_font::{GlyphMetrics, GlyphQuad, SdfFontAtlas};

#[cfg(feature = "viewcube")]
pub use viewcube::{
    VIEWCUBE_CAMERA_DIST, VIEWCUBE_CHAMFER_FRAC, VIEWCUBE_HALF_EXTENT, VIEWCUBE_TAN_HALF_FOV,
    ViewCubeConfig, ViewCubeCorner, ViewCubeHit, ViewCubeLayer, ViewCubePlugin, ViewCubeRegion,
    ViewCubeRegionKind, viewcube_camera_basis, viewcube_hit_test, viewcube_rect,
    viewcube_target_camera, viewcube_transition,
};

#[cfg(feature = "snap")]
pub use snap::{
    CadSnapOverlayLayer, CadSnapPlugin, SelectionCandidate, SelectionFilter, SelectionGeometry,
    SelectionLevel, SelectionMask, SelectionPolicy, SnapConfig, SnapKind, SnapMask, SnapResult,
    SnapState, camera_pick_cone, refine_gpu_pick, select_scene, snap_scene,
};
#[cfg(all(feature = "snap", feature = "profiling"))]
pub use snap::{last_occlusion_raycast_count, reset_occlusion_raycast_count};

#[cfg(feature = "annotations")]
pub use measure::{
    AngleMeasurement, AreaMeasurement, DistanceUnit, LinearMeasurement, format_angle_deg,
    measure_angle, measure_distance, measure_polygon,
};

#[cfg(feature = "annotations")]
pub use annotation::{
    Annotation, AnnotationId, AnnotationKind, AnnotationLayer, AnnotationPlugin, AnnotationStyle,
    MeasureMode,
};
