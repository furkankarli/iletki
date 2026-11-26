//! Camera-relative Reversed-Z 3D scene, infinite ground grid, section clip planes, transform
//! gizmos, ViewCube navigation, and SDF annotations for `iletki`.
//!
//! - [`vertex`]: compact 28-byte [`Vertex3D`] and `f64`-anchored [`Mesh3D`] builders.
//! - [`scene`]: [`Scene3DLayer`] with per-chunk `f64` camera-relative transforms, 3D frustum
//!   culling, 6 section clip planes, 64-bit sub-object GPU picking, and opt-in `f64` CPU-BVH.
//! - [`bvh`]: opt-in `f64` BVH builders and raycast/snap/selection result types.
//! - [`grid`]: [`InfiniteGrid3DLayer`] analytic anti-aliased 3D ground grid (XY Z-up or XZ Y-up)
//!   with exact Reversed-Z depth output.
//! - [`gizmo`]: [`TransformGizmoLayer`] screen-size-invariant X/Y/Z axis arrows with per-axis
//!   64-bit GPU picking.
//! - [`viewcube`]: [`ViewCubeLayer`] 26-region 3D CAD orientation cube with SDF face labels and
//!   animated standard-view transitions.
//! - [`annotation`]: [`AnnotationLayer`] crisp SDF 2D/3D text labels, callouts, and engineering
//!   dimensions anchored in `f64` world space.
//! - [`instanced`]: [`InstancedMesh3DLayer`] GPU-instanced 3D batching (100k+ instances in 1 draw
//!   call) with per-instance 64-bit GPU picking and multi-viewport support.

pub mod annotation;
pub mod bvh;
mod face_batch;
pub mod gizmo;
mod gpu_cull;
pub mod grid;
pub mod gtao;
pub mod instanced;
pub mod material;
mod objects;
mod oit;
mod outline_bounds;
mod provoking;
pub mod scene;
mod section;
pub mod section_cap;
mod shading;
mod storage_batch;
pub mod style;
pub mod vertex;
pub mod viewcube;

pub use annotation::{Annotation, AnnotationId, AnnotationKind, AnnotationLayer, AnnotationStyle};
pub use bvh::{SceneRayHit, SceneSelectionHit, SceneSnapResult, triangle_bvh_from_mesh3d};
pub use gizmo::{GizmoAxis, TransformGizmoLayer};
pub use grid::{Grid3DConfig, GridPlane, InfiniteGrid3DLayer};
pub use gtao::GtaoConfig;
pub use instanced::{Instance3D, InstancedMesh3DLayer};
pub use material::{Material3D, MaterialFlags, MaterialId};
pub use scene::{Chunk3DId, Scene3DLayer};
pub use section_cap::{SectionCapConfig, SectionCapPattern};
pub use style::{DiagnosticView, VisualStyle};
pub use vertex::{Mesh3D, Vertex3D};
pub use viewcube::ViewCubeLayer;
