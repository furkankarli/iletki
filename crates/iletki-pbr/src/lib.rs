//! Opt-in Metallic-Roughness PBR, procedural HDR IBL, 3-cascade Directional CSM shadows,
//! AgX/ACES/Khronos Neutral tone mapping, and 64-bit GPU picking for `iletki`.
//!
//! - [`mesh`]: `f64`-anchored [`PbrMesh`] and 52-byte [`PbrVertex`] with tangent generation.
//! - [`material`]: glTF 2.0 Metallic-Roughness [`PbrMaterial`], [`PbrTexture`], and handles.
//! - [`environment`]: [`PbrEnvironment`], [`EnvironmentPreset`], [`DirectionalLight`],
//!   [`ShadowConfig`], and [`ToneMap`].
//! - [`layer`]: [`PbrScene3DLayer`], [`PbrMeshId`], and [`PbrPlugin`].

mod csm;
pub mod environment;
pub mod layer;
pub mod material;
pub mod mesh;

pub use environment::{DirectionalLight, EnvironmentPreset, PbrEnvironment, ShadowConfig, ToneMap};
pub use layer::{PbrMeshId, PbrPlugin, PbrScene3DLayer};
pub use material::{PbrMaterial, PbrMaterialId, PbrTexture, PbrTextureId};
pub use mesh::{PbrMesh, PbrVertex};
