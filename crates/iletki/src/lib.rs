//! `iletki` — a fast, framework-agnostic `wgpu` viewport for 2D/3D CAD, game editors, GIS and
//! visualization.
//!
//! This top-level facade re-exports the workspace layers behind granular Cargo features:
//! - `wgpu`: [`ViewportHost`], [`Viewport`], [`ViewportBuilder`], [`ViewportPlugin`], and GPU
//!   pass/pick infrastructure.
//! - `cad2d`: `iletki-2d` split `hi/lo` 2D vector/CAD layer kit.
//! - `cad3d`: `iletki-3d` camera-relative Reversed-Z 3D scene, grid, gizmo, and instancing kit.
//! - `kit-viewcube` / `kit-snap` / `kit-annotations` (or combined `kit` / `full`): optional
//!   first-party plugins from `iletki-kit` (`ViewCubePlugin`, `CadSnapPlugin`, `AnnotationPlugin`).
//! - `threaded` (default): large imports, BVH builds and geometry packing use worker threads on
//!   native targets. Results are identical without it; on `wasm32` it runs single-threaded.

pub use iletki_core as core;
pub use iletki_core::*;

#[cfg(feature = "wgpu")]
pub use iletki_wgpu as gpu;
#[cfg(feature = "wgpu")]
pub use iletki_wgpu::{
    CAMERA_WGSL, CameraUniformsGpu, DEPTH_FORMAT, DEPTH_STENCIL_FORMAT, DrawOrder,
    EnvironmentPreset, FrameOutput, FrameStats, GpuCullCtx, LayerPlugin, LayerRevision,
    OUTLINE_MASK_FORMAT, PICK_ID_FORMAT, PaintCtx, PassHookCtx, PassHookMask, PassHookStage,
    PassTargetDesc, PendingPick, PendingSlotPreview, PrepareCtx, RgbaImage, SELECTION_ID_FORMAT,
    STUDIO_IBL_WGSL, SelectionPreviewSnapshot, SelectionPreviewStats, SpatialLayerPlugin,
    TONEMAP_WGSL, ToneMap, UploadTracker, Viewport, ViewportBuilder, ViewportConfig, ViewportError,
    ViewportHost, ViewportLayer, ViewportLifetime, ViewportPlugin,
};

#[cfg(feature = "cad2d")]
pub use iletki_2d as cad2d;
#[cfg(feature = "cad2d")]
pub use iletki_2d::{
    Chunk2DHandle, DashPattern, DrawStyle2D, GridStyle, HatchLineDef, HatchPattern, HatchStyle,
    LineCap, LineJoin, MAX_CURVE_SEGMENTS, Mesh2D, PagedBuffer, Scene2DLayer, SlotHandle,
    StrokeStyle2D, TileRange, Vertex2D, WideVertex2D, flatten_arc, flatten_cubic_bezier,
    flatten_elliptical_arc, flatten_quad_bezier, generate_hatch_segments, order_to_depth,
    polygon_signed_area, push_wide_segment, screen_curve_tolerance, to_linear, triangulate_polygon,
};

#[cfg(feature = "cad3d")]
pub use iletki_3d as cad3d;
#[cfg(feature = "cad3d")]
pub use iletki_3d::{
    Chunk3DId, ChunkOptions, ContactShadowConfig, DiagnosticView, EdgeDash, EdgeStyle, GizmoAxis,
    Grid3DConfig, GridPlane, GroundShadowConfig, GtaoConfig, HiddenEdgeStyle, InfiniteGrid3DLayer,
    Instance3D, InstancedMesh3DLayer, LightingFrame, Material3D, MaterialFlags, MaterialId, Mesh3D,
    PrototypeId, Scene3DLayer, SceneLighting, SceneRayHit, SectionCapColors, SectionCapConfig,
    SectionCapPattern, SilhouetteConfig, StudioIblConfig, TransformGizmoLayer, TransparencyMode,
    Vertex3D, VisualStyle, palette_index_color, triangle_bvh_from_mesh3d,
};

#[cfg(any(
    feature = "kit-viewcube",
    feature = "kit-snap",
    feature = "kit-annotations"
))]
pub use iletki_kit as kit;
#[cfg(any(
    feature = "kit-viewcube",
    feature = "kit-snap",
    feature = "kit-annotations"
))]
pub use iletki_kit::*;

#[cfg(feature = "points")]
pub use iletki_points as points;
#[cfg(feature = "points")]
pub use iletki_points::{
    ColorMap, ColorMode, EdlConfig, ElevationAxis, Point3D, PointCloud, PointCloud3DLayer,
    PointCloudConfig, PointCloudId, PointCloudPlugin, PointShape, PointSizeMode,
};

#[cfg(feature = "pbr")]
pub use iletki_pbr as pbr;
#[cfg(feature = "pbr")]
pub use iletki_pbr::{
    DirectionalLight, PbrEnvironment, PbrGeometryStats, PbrMaterial, PbrMaterialId, PbrMesh,
    PbrMeshId, PbrPlugin, PbrScene3DLayer, PbrTexture, PbrTextureId, PbrVertex, ShadowConfig,
};

#[cfg(feature = "io")]
pub use iletki_io as io;
#[cfg(feature = "io")]
pub use iletki_io::{
    ImportedMaterial, ImportedMesh, ImportedPoint, ImportedPointCloud, ImportedScene, IoError,
    MeshSink, PointSink, load_glb_bytes, load_gltf_bytes, load_las_bytes, load_obj_bytes,
    load_stl_bytes, stream_las_bytes,
};

#[cfg(feature = "io")]
mod io_bridge;
#[cfg(all(feature = "io", feature = "points"))]
pub use io_bridge::{imported_cloud_to_point_cloud, insert_imported_point_cloud};
#[cfg(all(feature = "io", feature = "cad3d"))]
pub use io_bridge::{imported_mesh_to_mesh3d, insert_imported_scene_3d};
#[cfg(all(feature = "io", feature = "pbr"))]
pub use io_bridge::{imported_mesh_to_pbr, insert_imported_scene_pbr};
