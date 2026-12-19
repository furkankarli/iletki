//! Zero-dependency, GPU-free pure-Rust loaders for STL, OBJ, glTF 2.0 / GLB, and LAS 1.0–1.4,
//! plus neutral streaming sinks for external STEP / IFC / B-Rep tessellators.
//!
//! All loaders operate purely on `&[u8]` byte slices (100% `wasm32-unknown-unknown` and
//! browser-worker ready) and anchor every imported mesh and point cloud at its `f64` centroid so
//! national-grid / UTM CAD and LiDAR models keep full sub-millimeter precision.

pub mod gltf;
mod json;
pub mod las;
pub mod obj;
mod par;
mod solid;
pub mod stl;
pub mod types;

pub use gltf::{load_glb_bytes, load_gltf_bytes};
pub use las::{load_las_bytes, stream_las_bytes};
pub use obj::load_obj_bytes;
pub use stl::load_stl_bytes;
pub use types::{
    ImportedMaterial, ImportedMesh, ImportedPoint, ImportedPointCloud, ImportedScene, IoError,
    MAX_IMPORT_INDICES, MAX_IMPORT_POINTS, MAX_IMPORT_VERTICES, MeshSink, PointSink,
};
