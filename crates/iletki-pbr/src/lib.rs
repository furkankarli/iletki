//! Opt-in Metallic-Roughness PBR, procedural HDR IBL, 3-cascade Directional CSM shadows,
//! AgX/ACES/Khronos Neutral tone mapping, 2-phase GPU Hi-Z occlusion culling, and 64-bit GPU
//! picking for `iletki`.
//!
//! - [`mesh`]: `f64`-anchored [`PbrMesh`] and 52-byte [`PbrVertex`] with tangent generation
//!   (packed to compact 32-byte GPU vertex streams and provoking-vertex flat pages on upload).
//! - [`material`]: glTF 2.0 Metallic-Roughness [`PbrMaterial`], [`PbrTexture`], and handles.
//! - [`environment`]: [`PbrEnvironment`], [`EnvironmentPreset`], [`DirectionalLight`],
//!   [`ShadowConfig`], and [`ToneMap`].
//! - [`layer`]: [`PbrScene3DLayer`], [`PbrMeshId`], [`PbrGeometryStats`], and [`PbrPlugin`].

mod csm;
pub mod environment;
mod gpu_cull;
pub mod layer;
pub mod material;
pub mod mesh;
mod object_table;
mod packing;
mod page;
mod trace;

pub use environment::{DirectionalLight, EnvironmentPreset, PbrEnvironment, ShadowConfig, ToneMap};
pub use layer::{PbrGeometryStats, PbrMeshId, PbrPlugin, PbrScene3DLayer};
pub use material::{PbrMaterial, PbrMaterialId, PbrTexture, PbrTextureId};
pub use mesh::{PbrMesh, PbrVertex};
