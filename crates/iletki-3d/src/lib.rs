//! Camera-relative Reversed-Z 3D scene, infinite ground grid, section clip planes, transform
//! gizmos, and GPU instancing for `iletki`.
//!
//! - [`vertex`]: compact 28-byte [`Vertex3D`] and `f64`-anchored [`Mesh3D`] builders.
//! - [`scene`]: [`Scene3DLayer`] with per-chunk `f64` camera-relative rigid transforms
//!   ([`Scene3DLayer::set_transform`]), 3D frustum culling, 6 section clip planes, 64-bit
//!   sub-object GPU picking, opt-in `f64` CPU-BVH, and [`iletki_core::SpatialQuery`] support.
//!   Optional palette-indexed vertex colours ([`Scene3DLayer::insert_palette_indexed`]) recolour
//!   chunks without touching vertices.
//! - [`lighting`]: [`SceneLighting`], the configurable key, fill, hemisphere, headlight and
//!   specular terms of the default shading ([`Scene3DLayer::set_lighting`]).
//! - [`bvh`]: opt-in `f64` BVH builders and [`SceneRayHit`].
//! - [`grid`]: [`InfiniteGrid3DLayer`] analytic anti-aliased 3D ground grid (XY Z-up or XZ Y-up)
//!   with exact Reversed-Z depth output.
//! - [`gizmo`]: [`TransformGizmoLayer`] screen-size-invariant X/Y/Z axis arrows with per-axis
//!   64-bit GPU picking.
//! - [`instanced`]: [`InstancedMesh3DLayer`] GPU-instanced 3D batching (100k+ instances in 1 draw
//!   call) with per-instance 64-bit GPU picking and multi-viewport support.

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../tests/support/mod.rs"]
mod test_gpu;

pub mod bvh;
mod cluster;
mod contact_shadow;
mod face_batch;
pub mod gizmo;
mod globals;
mod gpu_cull;
pub mod grid;
mod ground_shadow;
pub mod gtao;
pub mod instanced;
pub mod lighting;
pub mod material;
mod objects;
mod oit;
mod outline_bounds;
mod overdraw;
mod pick_bvh;
mod provoking;
pub mod scene;
mod section;
pub mod section_cap;
mod section_cap_colors;
mod shading;
mod silhouette;
mod storage_batch;
pub mod style;
mod trace;
pub mod vertex;
mod wide_edges;

pub use bvh::{SceneRayHit, triangle_bvh_from_mesh3d};
pub use contact_shadow::ContactShadowConfig;
pub use gizmo::{GizmoAxis, TransformGizmoLayer};
pub use grid::{Grid3DConfig, GridPlane, InfiniteGrid3DLayer};
pub use ground_shadow::GroundShadowConfig;
pub use gtao::GtaoConfig;
pub use instanced::{Instance3D, InstancedMesh3DLayer};
pub use lighting::{EnvironmentPreset, LightingFrame, SceneLighting, StudioIblConfig, ToneMap};
pub use material::{Material3D, MaterialFlags, MaterialId};
pub use scene::{Chunk3DId, ChunkOptions, PrototypeId, Scene3DLayer, TransparencyMode};
pub use section_cap::{SectionCapColors, SectionCapConfig, SectionCapPattern};
pub use silhouette::SilhouetteConfig;
pub use style::{DiagnosticView, EdgeDash, EdgeStyle, HiddenEdgeStyle, VisualStyle};
pub use vertex::{Mesh3D, Vertex3D, palette_index_color};
