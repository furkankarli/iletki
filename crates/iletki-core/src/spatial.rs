//! Scene-agnostic `f64` spatial query contract decoupling geometry layers from interaction
//! plugins (snapping, measurement, picking, orbit-pivot, and custom tools).

use crate::bvh::{RayHit, SceneBvh};
use crate::camera::Camera;
use crate::math::{Bounds3, Plane, Ray, Vec2};

/// Scene-agnostic `f64` spatial query interface implemented by geometry layers (such as
/// `Scene3DLayer`, standalone [`SceneBvh`], point clouds, or custom application worlds).
///
/// Plugins query this trait through `OperatorCtx` without ever depending on a concrete scene layer
/// type.
pub trait SpatialQuery {
    /// Conservative world-space `f64` bounding box of visible scene geometry (`Bounds3::EMPTY` if
    /// the scene is empty).
    fn world_bounds(&self) -> Bounds3;

    /// Returns the closest unclipped analytical `f64` ray intersection within `[0, max_t]`.
    fn raycast(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Option<RayHit>;

    /// Returns all unclipped analytical `f64` intersections along `ray` within `[0, max_t]`,
    /// sorted front-to-back.
    fn raycast_all(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Vec<RayHit>;

    /// Exposes the underlying [`SceneBvh`] when backed by a triangle/edge acceleration structure,
    /// enabling advanced plugins (such as CAD snapping and cone queries) to traverse edges and
    /// faces directly with zero extra allocation.
    fn scene_bvh_mut(&mut self) -> Option<&mut SceneBvh> {
        None
    }

    /// Convenience helper casting an analytical `f64` ray through logical pixel `screen_pos` using
    /// `camera` and honoring `camera.clip_planes()`.
    fn raycast_screen(
        &mut self,
        camera: &Camera,
        screen_pos: Vec2,
        viewport_size: Vec2,
    ) -> Option<RayHit> {
        let ray = camera.screen_ray(screen_pos, viewport_size)?;
        self.raycast(ray, camera.clip_planes(), f64::MAX)
    }
}

impl SpatialQuery for SceneBvh {
    fn world_bounds(&self) -> Bounds3 {
        SceneBvh::world_bounds(self)
    }

    fn raycast(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Option<RayHit> {
        SceneBvh::raycast(self, ray, clip_planes, max_t)
    }

    fn raycast_all(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Vec<RayHit> {
        SceneBvh::raycast_all(self, ray, clip_planes, max_t)
    }

    fn scene_bvh_mut(&mut self) -> Option<&mut SceneBvh> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::{BvhTriangle, TriangleBvh};
    use crate::math::Vec3;
    use crate::mode::PickId;
    use std::sync::Arc;

    #[test]
    fn scene_bvh_implements_spatial_query_cleanly() {
        let tri = BvhTriangle::new(
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            PickId::new(1, 7, 0),
            0,
        )
        .unwrap();
        let blas = Arc::new(TriangleBvh::build(vec![tri], Vec::new()));
        let mut bvh = SceneBvh::new();
        bvh.set_instance(0, Vec3::new(0.0, 0.0, 2.0), true, blas);

        let query: &mut dyn SpatialQuery = &mut bvh;
        assert!(!query.world_bounds().is_empty());
        let cam = Camera::perspective_3d(
            Vec3::new(0.0, 0.0, 8.0),
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::Y,
            45.0_f64.to_radians(),
            0.05,
        );
        let hit = query
            .raycast_screen(&cam, Vec2::new(400.0, 300.0), Vec2::new(800.0, 600.0))
            .expect("screen raycast through SpatialQuery must hit");
        assert_eq!(hit.pick_id, PickId::new(1, 7, 0));
        assert!(query.scene_bvh_mut().is_some());
    }
}
