//! Framework-agnostic core types for the `iletki` GPU viewport.
//!
//! `iletki-core` holds all GPU-independent viewport contracts:
//! - Double-precision (`f64`) 2D/3D linear algebra, split `hi/lo` coordinates and Reversed-Z
//!   projection matrices ([`math`]).
//! - 2D orthographic, 3D orthographic and 3D perspective cameras with section clip planes and
//!   camera-relative GPU uniform packing ([`camera`]).
//! - Execution modes, dirty flags, draw phases, upload budgets and 64-bit sub-object pick IDs
//!   ([`mode`]).
//! - UI-agnostic pointer/keyboard/touch/pen input and host commands ([`input`]).
//! - Pluggable camera controllers for 2D CAD, 3D orbit and 3D fly navigation ([`rig`]).
//! - 256-pixel block-aligned offscreen target sizing with shrink hysteresis ([`target`]).
//! - Optional zero-dependency double-precision (`f64`) SAH BVH for sub-10 µs analytical
//!   raycasting ([`bvh`]).
//! - Precision CAD snapping and hierarchical topological selection filters ([`snap`]).
//! - Engineering `f64` measurement math and unit formatting ([`measure`]).
//! - Framework-agnostic 26-region ViewCube math and transitions ([`viewcube`]).
//! - Zero-dependency procedural CAD SDF font atlas and text layout ([`sdf_font`]).

pub mod bvh;
pub mod camera;
pub mod input;
pub mod math;
pub mod measure;
pub mod mode;
pub mod rig;
pub mod sdf_font;
pub mod snap;
pub mod target;
pub mod viewcube;

pub use bvh::{BvhEdge, BvhTriangle, RayCone, RayHit, SceneBvh, SceneInstance, TriangleBvh};
pub use camera::{
    Camera, CameraTransition, CameraUniformData, MAX_CLIP_PLANES, MAX_ZOOM, MIN_ZOOM, Projection,
    StandardView,
};
pub use input::{
    CursorKind, KeyCode, Modifiers, PointerButton, ScrollUnit, ViewportCommand, ViewportInput,
};
pub use math::{
    Bounds2, Bounds3, Frustum, Mat4, Plane, Quat, Ray, Vec2, Vec3, Vec4, split, split2,
};
pub use measure::{
    AngleMeasurement, AreaMeasurement, DistanceUnit, LinearMeasurement, format_angle_deg,
    measure_angle, measure_distance, measure_polygon,
};
pub use mode::{
    DirtyFlags, DrawPhase, DrawPhaseMask, OutlineConfig, PickHit, PickId, UploadBudget, ViewportId,
    ViewportMode,
};
pub use rig::{Cad2DRig, CameraRig, FlyRig, OrbitMode, OrbitRig, RigOutcome};
pub use sdf_font::{GlyphMetrics, GlyphQuad, SdfFontAtlas};
pub use snap::{
    SelectionCandidate, SelectionFilter, SelectionGeometry, SelectionLevel, SelectionMask,
    SelectionPolicy, SnapConfig, SnapKind, SnapMask, SnapResult, camera_pick_cone, refine_gpu_pick,
    select_scene, snap_scene,
};
pub use target::{BLOCK_ALIGN_PX, BlockSizing, MAX_TARGET_DIM, TargetSize};
pub use viewcube::{
    VIEWCUBE_CAMERA_DIST, VIEWCUBE_CHAMFER_FRAC, VIEWCUBE_HALF_EXTENT, VIEWCUBE_TAN_HALF_FOV,
    ViewCubeConfig, ViewCubeCorner, ViewCubeHit, ViewCubeRegion, ViewCubeRegionKind,
    viewcube_camera_basis, viewcube_hit_test, viewcube_rect, viewcube_target_camera,
    viewcube_transition,
};
