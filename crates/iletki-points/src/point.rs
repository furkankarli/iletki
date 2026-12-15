//! Compact `f64`-anchored 3D point records and CPU point-cloud containers.

use bytemuck::{Pod, Zeroable};
use iletki_core::{Bounds3, PickId, Vec3};

/// Compact 20-byte chunk-local 3D point record uploaded directly to GPU vertex/instance buffers.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, PartialEq)]
pub struct Point3D {
    /// Local position relative to the owning [`PointCloud::origin`].
    pub position: [f32; 3],
    /// RGBA8 point color (used in [`crate::ColorMode::VertexColor`]).
    pub color: [u8; 4],
    /// Scalar attribute (e.g. LiDAR intensity, FEA stress, temperature, classification).
    pub scalar: f32,
}

impl Point3D {
    /// Constructs a 3D point with local `position`, RGBA8 `color`, and `scalar` value `0.0`.
    #[must_use]
    pub const fn new(position: [f32; 3], color: [u8; 4]) -> Self {
        Self {
            position,
            color,
            scalar: 0.0,
        }
    }

    /// Constructs a 3D point with local `position`, RGBA8 `color`, and scientific `scalar` value.
    #[must_use]
    pub const fn with_scalar(position: [f32; 3], color: [u8; 4], scalar: f32) -> Self {
        Self {
            position,
            color,
            scalar,
        }
    }
}

/// CPU-side 3D point cloud anchored at an `f64` world origin for jitter-free UTM/GIS coordinates.
#[derive(Debug, Clone)]
pub struct PointCloud {
    /// World-space `f64` anchor of this cloud; points are stored relative to `origin`.
    pub origin: Vec3,
    /// Chunk-local point records.
    pub points: Vec<Point3D>,
    /// Optional parallel 64-bit pick IDs (`[u32; 2]` per point, lazily allocated).
    pub pick_ids: Vec<[u32; 2]>,
    /// Local bounding box relative to [`PointCloud::origin`].
    pub local_bounds: Bounds3,
    /// Observed finite `[min, max]` scalar range (`[0.0, 1.0]` when empty).
    pub scalar_range: [f32; 2],
    has_scalar: bool,
}

impl Default for PointCloud {
    fn default() -> Self {
        Self::at_origin(Vec3::ZERO)
    }
}

impl PointCloud {
    /// Creates an empty point cloud anchored at `origin`.
    #[must_use]
    pub fn at_origin(origin: Vec3) -> Self {
        Self {
            origin: if origin.is_finite() {
                origin
            } else {
                Vec3::ZERO
            },
            points: Vec::new(),
            pick_ids: Vec::new(),
            local_bounds: Bounds3::EMPTY,
            scalar_range: [0.0, 1.0],
            has_scalar: false,
        }
    }

    /// Creates a point cloud with pre-allocated capacity anchored at `origin`.
    #[must_use]
    pub fn with_capacity(origin: Vec3, capacity: usize) -> Self {
        Self {
            origin: if origin.is_finite() {
                origin
            } else {
                Vec3::ZERO
            },
            points: Vec::with_capacity(capacity),
            pick_ids: Vec::new(),
            local_bounds: Bounds3::EMPTY,
            scalar_range: [0.0, 1.0],
            has_scalar: false,
        }
    }

    /// Builds a precision-centered point cloud from `f64` world-space `(position, color, scalar, pick_id)`
    /// tuples, automatically anchoring [`PointCloud::origin`] at the finite bounding-box center so
    /// large national-grid / UTM coordinates retain full sub-millimeter `f32` local precision.
    #[must_use]
    pub fn from_world_points(items: &[(Vec3, [u8; 4], f32, PickId)]) -> Self {
        let mut world_bounds = Bounds3::EMPTY;
        for &(pos, _, _, _) in items {
            if pos.is_finite() {
                world_bounds.include(pos);
            }
        }
        let origin = world_bounds.center().unwrap_or(Vec3::ZERO);
        let mut cloud = Self::with_capacity(origin, items.len());
        for &(pos, color, scalar, pick_id) in items {
            if pos.is_finite() {
                cloud.push_point_scalar(pos - origin, color, scalar, pick_id);
            }
        }
        cloud
    }

    /// Pushes a point at chunk-local `local_pos` with RGBA8 `color` and `pick_id`.
    pub fn push_point(&mut self, local_pos: Vec3, color: [u8; 4], pick_id: PickId) {
        self.push_point_scalar(local_pos, color, 0.0, pick_id);
    }

    /// Pushes a point at chunk-local `local_pos` with RGBA8 `color`, `scalar` field value, and
    /// `pick_id`. Non-finite positions are safely ignored.
    pub fn push_point_scalar(
        &mut self,
        local_pos: Vec3,
        color: [u8; 4],
        scalar: f32,
        pick_id: PickId,
    ) {
        if !local_pos.is_finite() {
            return;
        }
        let clean_scalar = if scalar.is_finite() { scalar } else { 0.0 };
        let prev = self.points.len();
        self.points.push(Point3D::with_scalar(
            local_pos.to_f32(),
            color,
            clean_scalar,
        ));
        self.local_bounds.include(local_pos);
        if !self.has_scalar {
            self.scalar_range = [clean_scalar, clean_scalar];
            self.has_scalar = true;
        } else {
            self.scalar_range[0] = self.scalar_range[0].min(clean_scalar);
            self.scalar_range[1] = self.scalar_range[1].max(clean_scalar);
        }
        if !pick_id.is_none() || !self.pick_ids.is_empty() {
            if self.pick_ids.len() < prev {
                self.pick_ids.resize(prev, [0, 0]);
            }
            self.pick_ids.push(pick_id.to_rg32u());
        }
    }

    /// Returns the number of points in this cloud.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns `true` if this cloud contains zero points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Returns the world-space `f64` bounding box of this cloud.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point3d_is_compact_20_bytes_and_utm_anchoring_is_precise() {
        assert_eq!(std::mem::size_of::<Point3D>(), 20);
        let utm = Vec3::new(661_858.125, 4_491_159.75, 120.5);
        let cloud = PointCloud::from_world_points(&[
            (utm, [255, 0, 0, 255], 10.0, PickId::new(1, 1, 0)),
            (
                utm + Vec3::new(0.01, 0.0, 0.0),
                [0, 255, 0, 255],
                25.0,
                PickId::new(1, 2, 0),
            ),
            (
                Vec3::new(f64::NAN, 0.0, 0.0),
                [0, 0, 255, 255],
                f32::INFINITY,
                PickId::NONE,
            ),
        ]);
        assert_eq!(cloud.len(), 2);
        assert_eq!(cloud.pick_ids.len(), 2);
        assert_eq!(cloud.scalar_range, [10.0, 25.0]);
        let dx = f64::from(cloud.points[1].position[0] - cloud.points[0].position[0]);
        assert!((dx - 0.01).abs() < 1e-6);
    }
}
