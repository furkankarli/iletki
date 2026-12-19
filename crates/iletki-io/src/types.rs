//! Neutral `f64`-anchored scene interchange types, error definitions, and streaming sinks.

use iletki_core::{Bounds3, Vec3};
use std::fmt;

/// Hard upper bound protecting against hostile allocation bombs in malformed files.
pub const MAX_IMPORT_VERTICES: usize = 32_000_000;
/// Hard upper bound on imported indices.
pub const MAX_IMPORT_INDICES: usize = 64_000_000;
/// Hard upper bound on imported point cloud records.
pub const MAX_IMPORT_POINTS: usize = 50_000_000;

/// Errors returned by `iletki-io` parsers on invalid, truncated, or hostile inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IoError {
    /// File magic or header fields do not match the expected format.
    InvalidHeader(&'static str),
    /// Input ended before the declared payload finished.
    UnexpectedEof,
    /// Input contained invalid UTF-8 where text was required.
    InvalidUtf8,
    /// Malformed syntax or structural invariant violation.
    InvalidFormat(&'static str),
    /// Feature or version variant not supported by this zero-dependency loader.
    Unsupported(&'static str),
    /// Declared count exceeded safe memory protection limits.
    LimitExceeded(&'static str),
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader(msg) => write!(f, "invalid header: {msg}"),
            Self::UnexpectedEof => write!(f, "unexpected end of input"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8"),
            Self::InvalidFormat(msg) => write!(f, "invalid format: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported feature: {msg}"),
            Self::LimitExceeded(msg) => write!(f, "safe import limit exceeded: {msg}"),
        }
    }
}

impl std::error::Error for IoError {}

/// Neutral glTF 2.0 Metallic-Roughness material metadata imported from a 3D asset.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedMaterial {
    /// Optional material name.
    pub name: String,
    /// Linear base color RGBA multiplier.
    pub base_color: [f32; 4],
    /// Metallic factor in `[0.0, 1.0]`.
    pub metallic: f32,
    /// Perceptual roughness in `[0.04, 1.0]`.
    pub roughness: f32,
    /// Linear emissive RGB radiance factor.
    pub emissive: [f32; 3],
    /// Whether the material is rendered double-sided (glTF `doubleSided`, default `false`).
    /// Meshes using a double-sided glTF material are never marked
    /// [`ImportedMesh::closed_solid`].
    pub double_sided: bool,
}

impl Default for ImportedMaterial {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color: [0.8, 0.8, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0, 0.0, 0.0],
            double_sided: true,
        }
    }
}

/// GPU-free `f64`-anchored triangle mesh produced by `iletki-io` loaders.
#[derive(Debug, Clone)]
pub struct ImportedMesh {
    /// Optional object/group/node name.
    pub name: String,
    /// World-space `f64` anchor; [`Self::positions`] are stored relative to `origin`.
    pub origin: Vec3,
    /// Chunk-local 3D vertex positions.
    pub positions: Vec<[f32; 3]>,
    /// Unit vertex normals (same length as `positions`).
    pub normals: Vec<[f32; 3]>,
    /// Optional texture coordinates (empty or same length as `positions`).
    pub uvs: Vec<[f32; 2]>,
    /// Optional per-vertex sRGB RGBA8 colors (empty or same length as `positions`).
    pub colors: Vec<[u8; 4]>,
    /// Triangle index list (`3 * triangle_count` indices into `positions`).
    pub indices: Vec<u32>,
    /// Local bounding box relative to `origin`.
    pub local_bounds: Bounds3,
    /// Optional index into [`ImportedScene::materials`].
    pub material_index: Option<usize>,
    /// Watertight, outward-wound (CCW) closed solid: back faces are never visible from outside,
    /// so the renderer may cull them when back-face culling is enabled on the scene.
    ///
    /// The STL, OBJ and glTF loaders set it by an exact test: after welding corners with
    /// bit-identical positions, every edge must join exactly two triangles with opposite winding,
    /// and every connected shell must enclose a positive volume. Anything else (open shells,
    /// non-manifold edges, flipped or flat shells, inward cavity walls, double-sided glTF
    /// materials) leaves it `false`. Set it to `false` before inserting the mesh to opt out.
    ///
    /// The flag changes nothing unless back-face culling is enabled on the scene. With culling,
    /// the image matches two-sided rendering except on samples where a front face and a back
    /// face tie in depth along a silhouette; there the front face is shown.
    pub closed_solid: bool,
}

impl Default for ImportedMesh {
    fn default() -> Self {
        Self {
            name: String::new(),
            origin: Vec3::ZERO,
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            colors: Vec::new(),
            indices: Vec::new(),
            local_bounds: Bounds3::EMPTY,
            material_index: None,
            closed_solid: false,
        }
    }
}

impl ImportedMesh {
    /// Returns the number of triangles in this mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        if !self.indices.is_empty() {
            self.indices.len() / 3
        } else {
            self.positions.len() / 3
        }
    }

    /// Returns the `f64` world-space bounding box of this mesh.
    #[must_use]
    pub fn world_bounds(&self) -> Bounds3 {
        if self.local_bounds.is_empty() {
            Bounds3::EMPTY
        } else {
            Bounds3::from_corners(
                self.origin + self.local_bounds.min,
                self.origin + self.local_bounds.max,
            )
        }
    }
}

/// Collection of `f64`-anchored meshes and materials loaded from a 3D CAD/asset file.
#[derive(Debug, Clone, Default)]
pub struct ImportedScene {
    /// Loaded triangle meshes.
    pub meshes: Vec<ImportedMesh>,
    /// Loaded material definitions referenced by [`ImportedMesh::material_index`].
    pub materials: Vec<ImportedMaterial>,
}

impl ImportedScene {
    /// Returns the combined `f64` world bounding box of all meshes in the scene.
    #[must_use]
    pub fn world_bounds(&self) -> Bounds3 {
        let mut bounds = Bounds3::EMPTY;
        for m in &self.meshes {
            let wb = m.world_bounds();
            if !wb.is_empty() {
                bounds.include(wb.min);
                bounds.include(wb.max);
            }
        }
        bounds
    }

    /// Returns the total triangle count across all meshes in the scene.
    #[must_use]
    pub fn total_triangles(&self) -> usize {
        self.meshes.iter().map(ImportedMesh::triangle_count).sum()
    }
}

/// Single chunk-local point record loaded from a LiDAR / point cloud file (e.g. LAS).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImportedPoint {
    /// Position relative to [`ImportedPointCloud::origin`].
    pub local_pos: [f32; 3],
    /// RGBA8 display color.
    pub color: [u8; 4],
    /// Scalar attribute (e.g. LiDAR intensity).
    pub scalar: f32,
    /// ASPRS LAS classification code (`0` = unassigned).
    pub classification: u8,
}

/// GPU-free `f64`-anchored point cloud loaded from a LiDAR file.
#[derive(Debug, Clone)]
pub struct ImportedPointCloud {
    /// World-space `f64` origin; points are stored relative to `origin`.
    pub origin: Vec3,
    /// Loaded point records.
    pub points: Vec<ImportedPoint>,
    /// Local bounding box relative to `origin`.
    pub local_bounds: Bounds3,
    /// Observed finite `[min, max]` scalar range.
    pub scalar_range: [f32; 2],
}

impl Default for ImportedPointCloud {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            points: Vec::new(),
            local_bounds: Bounds3::EMPTY,
            scalar_range: [0.0, 1.0],
        }
    }
}

impl ImportedPointCloud {
    /// Returns the `f64` world-space bounding box of this point cloud.
    #[must_use]
    pub fn world_bounds(&self) -> Bounds3 {
        if self.local_bounds.is_empty() {
            Bounds3::EMPTY
        } else {
            Bounds3::from_corners(
                self.origin + self.local_bounds.min,
                self.origin + self.local_bounds.max,
            )
        }
    }
}

/// Neutral streaming sink for external STEP, IFC, or B-Rep tessellators to emit `f64` triangles
/// and feature edges without coupling to any GPU crate.
pub trait MeshSink {
    /// Begins a new logical part/solid with an optional name and `f64` world anchor.
    fn begin_part(&mut self, _name: &str, _origin: Vec3, _material_index: Option<usize>) {}

    /// Pushes a single `f64` world-space triangle with explicit unit normals and RGBA8 color.
    fn push_triangle(&mut self, positions: [Vec3; 3], normals: [Vec3; 3], color: [u8; 4]);

    /// Pushes an optional 3D feature/B-Rep edge segment in `f64` world coordinates.
    fn push_edge(&mut self, _a: Vec3, _b: Vec3, _color: [u8; 4]) {}

    /// Finishes the active logical part.
    fn end_part(&mut self) {}
}

/// Neutral streaming sink for external LiDAR/point-cloud decoders (e.g. LAZ/E57/PCD) to emit `f64`
/// world-space points directly into `iletki`.
pub trait PointSink {
    /// Reserves expected point capacity when known upfront.
    fn reserve(&mut self, _count: usize) {}

    /// Pushes one `f64` world-space point with RGBA8 color, scalar value, and classification.
    fn push_point(&mut self, world_pos: Vec3, color: [u8; 4], scalar: f32, classification: u8);
}

/// Helper reading little-endian primitives safely without slice indexing.
#[inline]
pub(crate) fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, IoError> {
    let slice = bytes
        .get(offset..offset.checked_add(2).ok_or(IoError::UnexpectedEof)?)
        .ok_or(IoError::UnexpectedEof)?;
    let arr: [u8; 2] = slice.try_into().map_err(|_| IoError::UnexpectedEof)?;
    Ok(u16::from_le_bytes(arr))
}

#[inline]
pub(crate) fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, IoError> {
    let slice = bytes
        .get(offset..offset.checked_add(4).ok_or(IoError::UnexpectedEof)?)
        .ok_or(IoError::UnexpectedEof)?;
    let arr: [u8; 4] = slice.try_into().map_err(|_| IoError::UnexpectedEof)?;
    Ok(u32::from_le_bytes(arr))
}

#[inline]
pub(crate) fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, IoError> {
    let slice = bytes
        .get(offset..offset.checked_add(8).ok_or(IoError::UnexpectedEof)?)
        .ok_or(IoError::UnexpectedEof)?;
    let arr: [u8; 8] = slice.try_into().map_err(|_| IoError::UnexpectedEof)?;
    Ok(u64::from_le_bytes(arr))
}

#[inline]
pub(crate) fn read_f64_le(bytes: &[u8], offset: usize) -> Result<f64, IoError> {
    let slice = bytes
        .get(offset..offset.checked_add(8).ok_or(IoError::UnexpectedEof)?)
        .ok_or(IoError::UnexpectedEof)?;
    let arr: [u8; 8] = slice.try_into().map_err(|_| IoError::UnexpectedEof)?;
    Ok(f64::from_le_bytes(arr))
}
