//! High-precision `f64` octree 3D point clouds, scientific 1D colormaps, Eye-Dome Lighting and
//! 64-bit GPU point picking for `iletki`.
//!
//! - [`point`]: compact 20-byte [`Point3D`] and `f64`-anchored [`PointCloud`] containers.
//! - [`colormap`]: perceptually uniform 1D scientific LUTs ([`ColorMap`], [`ColorMode`],
//!   [`ElevationAxis`]) for FEA/CFD scalar fields, LiDAR intensity and UTM elevation.
//! - [`edl`]: opt-in screen-space Eye-Dome Lighting ([`EdlConfig`], zero GPU cost when disabled).
//! - [`layer`]: [`PointCloud3DLayer`], [`PointCloudPlugin`], [`PointCloudConfig`],
//!   [`PointCloudId`], [`PointShape`], and [`PointSizeMode`].

pub mod colormap;
pub mod edl;
mod gpu_cull;
pub mod layer;
mod octree;
pub mod point;
mod trace;

pub use colormap::{ColorMap, ColorMode, ElevationAxis};
pub use edl::EdlConfig;
pub use layer::{
    PointCloud3DLayer, PointCloudConfig, PointCloudId, PointCloudPlugin, PointShape, PointSizeMode,
};
pub use point::{Point3D, PointCloud};
