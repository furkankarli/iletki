//! Property-based tests for `iletki-core` numerical invariants and hostile inputs.

use iletki_core::{BLOCK_ALIGN_PX, BlockSizing, Camera, MAX_TARGET_DIM, PickId, Vec2, Vec3, split};
use proptest::prelude::*;

proptest! {
    #[test]
    fn split_reconstructs_within_double_f32_precision(v in -1e9_f64..1e9_f64) {
        let (hi, lo) = split(v);
        let reconstructed = f64::from(hi) + f64::from(lo);
        let tol = (v.abs() * 1e-13).max(1e-12);
        prop_assert!((reconstructed - v).abs() <= tol);
    }

    #[test]
    fn screen_world_2d_round_trip(
        cx in -1e7_f64..1e7_f64,
        cy in -1e7_f64..1e7_f64,
        zoom in 1e-3_f64..1e4_f64,
        sx in 0.0_f64..4000.0_f64,
        sy in 0.0_f64..4000.0_f64,
    ) {
        let size = Vec2::new(1920.0, 1080.0);
        let cam = Camera::ortho_2d(Vec2::new(cx, cy), zoom);
        let screen = Vec2::new(sx, sy);
        let world = cam.screen_to_world_2d(screen, size).unwrap();
        let back = cam.world_to_screen_2d(world, size).unwrap();
        prop_assert!(back.approx_eq(screen, 1e-5));
    }

    #[test]
    fn pick_id_bit_packing_is_lossless(layer in any::<u16>(), object in any::<u32>(), sub in any::<u16>()) {
        let id = PickId::new(layer, object, sub);
        let meta = (u32::from(layer) << 16) | u32::from(sub);
        prop_assert_eq!(id.to_rg32u(), [object, meta]);
        prop_assert_eq!(id.to_u64(), (u64::from(meta) << 32) | u64::from(object));
        prop_assert_eq!(PickId::from_rg32u(id.to_rg32u()), id);
        prop_assert_eq!(PickId::from_u64(id.to_u64()), id);
    }

    #[test]
    fn block_sizing_always_aligned_and_bounded(w in any::<u32>(), h in any::<u32>()) {
        let sizing = BlockSizing::new([w, h]);
        let cur = sizing.current();
        prop_assert!(cur.active_px[0] >= 1 && cur.active_px[0] <= MAX_TARGET_DIM);
        prop_assert!(cur.active_px[1] >= 1 && cur.active_px[1] <= MAX_TARGET_DIM);
        prop_assert!(cur.allocated_px[0] >= cur.active_px[0]);
        prop_assert!(cur.allocated_px[1] >= cur.active_px[1]);
        prop_assert_eq!(cur.allocated_px[0] % BLOCK_ALIGN_PX, 0);
        prop_assert_eq!(cur.allocated_px[1] % BLOCK_ALIGN_PX, 0);
        prop_assert!(cur.uv_max[0] > 0.0 && cur.uv_max[0] <= 1.0);
        prop_assert!(cur.uv_max[1] > 0.0 && cur.uv_max[1] <= 1.0);
    }
}

proptest! {
    #[test]
    fn reverse_z_matches_analytic_camera_and_ray(
        x in -1.0..1.0_f64, y in -1.0..1.0_f64,
        width in 64u32..4096, height in 64u32..4096,
        depth in 0.001..0.999_f32,
        offset in -1.0e7..1.0e7_f64,
    ) {
        let eye = Vec3::new(offset, -offset, 120.0);
        let size = Vec2::new(f64::from(width), f64::from(height));
        let screen = Vec2::new((x+1.0)*size.x/2.0, (1.0-y)*size.y/2.0);
        let near = 0.25;
        let far = 4096.0;
        let z = f64::from(depth);
        // At a 90-degree vertical field of view the half height equals distance.
        // Use closed-form geometry, independent of matrix construction and inversion.
        for (cam, distance, half_height) in [
            (Camera::perspective_3d(eye, eye - Vec3::Z, Vec3::Y, std::f64::consts::FRAC_PI_2, near), near/z, near/z),
            (Camera::ortho_3d(eye, eye - Vec3::Z, Vec3::Y, 20.0, near, far), far - z*(far-near), 10.0),
        ] {
            let expected = eye + Vec3::new(x*half_height*size.x/size.y, y*half_height, -distance);
            let actual = cam.unproject_depth(screen, depth, size).unwrap();
            prop_assert!(actual.approx_eq(expected, 1e-8));
            let ray = cam.screen_ray(screen, size).unwrap();
            prop_assert!(ray.direction.z < 0.0);
            prop_assert!((ray.origin.z - (eye.z - near)).abs() < 1e-9);
            let hit = ray.at((expected.z - ray.origin.z) / ray.direction.z);
            prop_assert!(hit.approx_eq(expected, 1e-8));
            let units = 2.0*half_height/size.y;
            let projected = cam.world_to_screen_3d(expected, size).unwrap();
            // Account for rounding the world-space addition at national-grid offsets.
            prop_assert!(projected.approx_eq(screen, 1e-8 + 2e-9 / units));
            prop_assert!((cam.world_units_per_pixel(expected, size).unwrap() - units).abs() < 1e-10);
            prop_assert!(cam.world_to_screen_3d(eye - Vec3::Z * (near/2.0), size).is_none());
        }
    }

    #[test]
    fn resize_sequences_preserve_crop_and_report_every_allocation(
        limit in 0u32..=20_000,
        requests in prop::collection::vec(
            prop::array::uniform2(prop_oneof![0u32..20_000, Just(0), Just(u32::MAX)]), 1..100
        ),
    ) {
        let mut sizing = BlockSizing::with_max_dimension([1,1], limit);
        let cap = limit.clamp(1, MAX_TARGET_DIM);
        for requested in requests {
            let before = sizing.current();
            let changed = sizing.request(requested);
            let after = sizing.current();
            prop_assert_eq!(changed, before.allocated_px != after.allocated_px);
            prop_assert_eq!(after.active_px, requested.map(|n| n.clamp(1,cap)));
            for ((active, allocated), uv) in after.active_px.into_iter().zip(after.allocated_px).zip(after.uv_max) {
                prop_assert!((active..=cap).contains(&allocated));
                prop_assert!(allocated == cap || allocated % BLOCK_ALIGN_PX == 0);
                prop_assert_eq!(uv.to_bits(), (active as f32 / allocated as f32).to_bits());
            }
        }
    }
}

#[test]
fn invalid_inputs_cannot_move_the_camera_or_fabricate_a_pick() {
    let mut plan = Camera::ortho_2d(Vec2::new(661_858.125, 4_491_159.875), 1000.0);
    let original = plan.clone();
    let view = Camera::perspective_3d(Vec3::Z, Vec3::ZERO, Vec3::Y, 1.0, 0.1);
    let size = Vec2::new(800.0, 600.0);
    for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY, -1.0, 0.0] {
        assert!(!plan.zoom_at_2d(Vec2::ZERO, size, bad));
        assert!(view.unproject_depth(Vec2::ZERO, bad as f32, size).is_none());
        for invalid in [Vec2::new(bad, 600.0), Vec2::new(800.0, bad)] {
            assert!(view.screen_ray(Vec2::ZERO, invalid).is_none());
            assert!(view.unproject_depth(Vec2::ZERO, 0.5, invalid).is_none());
            assert!(view.world_to_screen_3d(Vec3::ZERO, invalid).is_none());
            if !bad.is_finite() {
                assert!(!plan.pan_2d(invalid));
                assert!(!plan.zoom_at_2d(invalid, size, 1.1));
                assert!(view.screen_ray(invalid, size).is_none());
            }
        }
        assert_eq!(plan, original);
    }
}

#[test]
fn bvh_nearest_any_and_all_match_analytic_stack_with_clipping() {
    use iletki_core::{BvhTriangle, Plane, Ray, TriangleBvh};
    let origin = Vec3::new(661_858.125, 4_491_159.875, 120.0);
    let id = |i| PickId::new(0xfffe, 0x8000_0000 + i, 0xdead);
    // Coprime stride scrambles insertion order. Planes are one millimeter apart.
    let triangles = (0..97)
        .map(|j| {
            let i = j * 37 % 97;
            let a = Vec3::Z * (f64::from(i) / 1000.0);
            BvhTriangle::new(a, a + Vec3::X, a + Vec3::Y, id(i), i).unwrap()
        })
        .collect();
    let bvh = TriangleBvh::build(triangles, Vec::new());
    let ray = Ray::new(origin + Vec3::new(0.25, 0.25, 1.0), -Vec3::Z).unwrap();
    for keep in [0, 1, 32, 65, 97] {
        let cut = Plane::from_normal_point(
            -Vec3::Z,
            origin + Vec3::Z * ((f64::from(keep) - 0.5) / 1000.0),
        )
        .unwrap();
        for max_t in [0.5, 0.9505, f64::INFINITY] {
            let expected: Vec<_> = (0..keep)
                .rev()
                .filter(|&i| 1.0 - f64::from(i) / 1000.0 <= max_t)
                .collect();
            let mut hits = Vec::new();
            bvh.raycast_all_into(ray, origin, 42, &[cut], max_t, &mut hits);
            hits.sort_by(|a, b| a.t.total_cmp(&b.t));
            let first = bvh.raycast(ray, origin, 42, &[cut], max_t);
            assert_eq!(
                first.as_ref().map(|h| h.pick_id),
                expected.first().copied().map(id)
            );
            assert_eq!(
                bvh.raycast_any(ray, origin, &[cut], max_t),
                !expected.is_empty()
            );
            assert_eq!(hits.len(), expected.len());
            for (hit, i) in hits.iter().zip(expected) {
                assert_eq!((hit.instance_id, hit.pick_id), (42, id(i)));
                assert!(hit.front_facing && hit.normal.approx_eq(Vec3::Z, 1e-12));
                assert!((hit.t - (1.0 - f64::from(i) / 1000.0)).abs() < 1e-12);
                assert!(hit.point.approx_eq(ray.at(hit.t), 1e-10));
                for (weight, want) in hit.barycentric.into_iter().zip([0.5, 0.25, 0.25]) {
                    assert!((weight - want).abs() < 1e-12);
                }
            }
        }
    }
}
