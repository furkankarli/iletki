//! Headless multi-backend GPU integration tests for `iletki-points`:
//! - `f64` UTM-anchored octree point cloud rendering (1x & 4x MSAA)
//! - 1D scientific colormap LUTs (`VertexColor`, `Scalar` Viridis, `Elevation` Turbo at 661 km UTM)
//! - World-meter sizing, square and disc splats, continuous screen-space LOD budget, and 6 section
//!   clip planes
//! - Exact 64-bit GPU point picking + `f64` world reconstruction
//! - Opt-in Eye-Dome Lighting (EDL) silhouette darkening, background bit-preservation, and GL fallback
//! - `PointCloudPlugin` high-level `Viewport` integration

#![cfg(not(target_arch = "wasm32"))]

use iletki_core::{Camera, PickId, Plane, UploadBudget, Vec2, Vec3};
use iletki_points::{
    ColorMap, ColorMode, EdlConfig, ElevationAxis, PointCloud, PointCloud3DLayer, PointCloudConfig,
    PointCloudPlugin, PointShape, PointSizeMode,
};
use iletki_wgpu::{PassHookMask, Viewport, ViewportConfig, ViewportHost, ViewportLayer, wgpu};

mod support;
use support::{block_on, headless_adapter};

#[allow(clippy::expect_used)]
fn create_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = headless_adapter()?;
    let required_features = adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8;
    Some(
        block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("iletki-points test device"),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            required_features,
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("headless GPU device"),
    )
}

#[test]
fn utm_point_cloud_renders_colormaps_lod_clips_and_picks_at_661km() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
    // 256 x 200 = 51,200 points spanning [-4..4, -3..3] with scalar ramping left->right
    // and elevation ramping bottom->top (produces multiple octree leaves).
    let mut cloud = PointCloud::with_capacity(utm, 51_200);
    let mut id_counter = 1u32;
    for iy in 0..200 {
        for ix in 0..256 {
            let fx = ix as f64 / 255.0;
            let fy = iy as f64 / 199.0;
            let lx = (fx - 0.5) * 8.0;
            let ly = (fy - 0.5) * 6.0;
            let lz = fy * 4.0;
            cloud.push_point_scalar(
                Vec3::new(lx, ly, lz),
                [210, 140, 80, 255],
                fx as f32 * 100.0,
                PickId::new(7, id_counter, 0),
            );
            id_counter += 1;
        }
    }

    let mut layer = PointCloud3DLayer::new(7);
    layer.set_config(PointCloudConfig {
        shape: PointShape::Circle,
        size: PointSizeMode::Pixels(5.0),
        lod_point_budget: None,
    });
    let cloud_id = layer.insert(cloud);
    assert_eq!(layer.point_count(), 51_200);

    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 4,
            clear_color: [0.04, 0.06, 0.09, 1.0],
            upload_budget: UploadBudget::UNLIMITED,
            initial_px: [256, 160],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let cam = Camera::perspective_3d(
        utm + Vec3::new(0.0, -10.5, 4.5),
        utm + Vec3::new(0.0, 0.0, 2.0),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    *host.camera_mut() = cam.clone();

    let render = |host: &mut ViewportHost, layer: &mut PointCloud3DLayer| {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
        queue.submit([enc.finish()]);
        host.readback_rgba_blocking(&device, &queue).unwrap()
    };

    // 1. VertexColor baseline & multi-leaf octree upload.
    let img_vertex = render(&mut host, &mut layer);
    assert!(
        layer.leaf_count() >= 4,
        "51,200 points must subdivide into >=4 octree leaves, got {}",
        layer.leaf_count()
    );
    let center_v = img_vertex.pixel(128, 80).unwrap();
    assert!(
        center_v[0] > 140 && center_v[2] < 100,
        "center vertex-color point should be warm orange, got {center_v:?}"
    );

    // 2. Scalar Viridis LUT (left = dark purple, right = bright yellow).
    layer.set_color_mode(ColorMode::Scalar {
        map: ColorMap::Viridis,
        min: 0.0,
        max: 100.0,
    });
    let img_viridis = render(&mut host, &mut layer);
    let left_v = img_viridis.pixel(72, 80).unwrap();
    let right_v = img_viridis.pixel(184, 80).unwrap();
    assert!(
        right_v[0] > left_v[0] + 60 && right_v[1] > left_v[1] + 60,
        "Viridis scalar ramp must map low->dark purple and high->bright yellow, left={left_v:?}, right={right_v:?}"
    );

    // 3. Elevation Turbo LUT at 661 km UTM Z (120..124 m).
    layer.set_color_mode(ColorMode::Elevation {
        map: ColorMap::Turbo,
        axis: ElevationAxis::Z,
        min: 120.0,
        max: 124.0,
    });
    let img_elev = render(&mut host, &mut layer);
    assert_ne!(img_elev.pixels, img_viridis.pixels);

    // 4. World-space sizing + square splats + continuous screen-space LOD budget.
    layer.set_config(PointCloudConfig {
        shape: PointShape::Square,
        size: PointSizeMode::World {
            diameter: 0.12,
            min_px: 2.0,
            max_px: 24.0,
        },
        lod_point_budget: Some(12_000),
    });
    let img_lod = render(&mut host, &mut layer);
    let bg = img_lod.pixel(2, 2).unwrap();
    let lit_px = img_lod
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|&&px| px != bg)
        .count();
    assert!(
        lit_px > 2_000,
        "LOD-budgeted world-sized splats must still cover scene, lit_px={lit_px}"
    );

    // 5. Section clip plane cutting away the entire right half (`x <= utm.x - 0.5`).
    let mut clipped_cam = cam.clone();
    clipped_cam.set_clip_planes(&[Plane::from_normal_point(
        Vec3::new(-1.0, 0.0, 0.0),
        utm + Vec3::new(-0.5, 0.0, 0.0),
    )
    .unwrap()]);
    *host.camera_mut() = clipped_cam;
    let img_clipped = render(&mut host, &mut layer);
    let right_clipped = img_clipped.pixel(184, 80).unwrap();
    assert_eq!(
        right_clipped, bg,
        "right half must be cleanly clipped by section plane, got {right_clipped:?}"
    );

    // 6. Exact 64-bit GPU point picking + UTM world reconstruction.
    *host.camera_mut() = cam.clone();
    layer.set_config(PointCloudConfig {
        shape: PointShape::Circle,
        size: PointSizeMode::Pixels(6.0),
        lod_point_budget: None,
    });
    let hits = host
        .pick_rect_blocking(&device, &queue, &(), &mut [&mut layer], [124, 76, 8, 8])
        .unwrap();
    let hit = hits
        .into_iter()
        .find(|h| h.id.layer == 7 && h.id.object > 0)
        .expect("GPU pick must hit point IDs on layer 7");
    let world = hit
        .world_pos
        .expect("pick hit must reconstruct f64 world point");
    assert!(
        (world.x - utm.x).abs() < 2.0
            && (world.y - utm.y).abs() < 2.0
            && (world.z - (utm.z + 2.0)).abs() < 2.0,
        "reconstructed UTM world coordinate out of bounds: {world:?}"
    );

    // 7. PointCloudPlugin registration inside high-level Viewport builder.
    assert!(layer.remove(cloud_id));
    assert_eq!(layer.point_count(), 0);
    let mut single = PointCloud::at_origin(Vec3::ZERO);
    single.push_point(Vec3::ZERO, [0, 240, 120, 255], PickId::new(7, 42, 0));
    layer.insert(single);

    let mut vp: Viewport<()> = Viewport::builder(ViewportConfig {
        color_format: wgpu::TextureFormat::Rgba8Unorm,
        msaa_samples: 1,
        initial_px: [64, 64],
        upload_budget: UploadBudget::UNLIMITED,
        ..ViewportConfig::default()
    })
    .with_plugin(PointCloudPlugin::new(layer))
    .build(&device)
    .unwrap();
    *vp.camera_mut() = Camera::perspective_3d(
        Vec3::new(0.0, -3.0, 0.0),
        Vec3::ZERO,
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    let mut enc = device.create_command_encoder(&Default::default());
    vp.render_to_texture(&device, &queue, &mut enc, &());
    queue.submit([enc.finish()]);
    let _ = Vec2::new(64.0, 64.0);
}

#[test]
fn eye_dome_lighting_darkens_depth_discontinuities_and_preserves_background() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let is_gl = device.adapter_info().backend == wgpu::Backend::Gl;

    // Build two overlapping dense flat point walls at different depths (`y = 0` front left half,
    // `y = +4` back full plane) so EDL sees a sharp depth discontinuity right along the center!
    let mut cloud = PointCloud::at_origin(Vec3::ZERO);
    for iy in 0..80 {
        for ix in 0..120 {
            let x = (ix as f64 / 119.0 - 0.5) * 6.0;
            let z = (iy as f64 / 79.0 - 0.5) * 4.0;
            // Back wall (uniform bright gray).
            cloud.push_point(Vec3::new(x, 4.0, z), [210, 210, 210, 255], PickId::NONE);
            // Front wall covering left half (`x <= 0.0`).
            if x <= 0.0 {
                cloud.push_point(Vec3::new(x, 0.0, z), [210, 210, 210, 255], PickId::NONE);
            }
        }
    }

    for msaa in [1u32, 4u32] {
        let mut layer = PointCloud3DLayer::new(8);
        layer.set_config(PointCloudConfig {
            shape: PointShape::Square,
            size: PointSizeMode::Pixels(5.0),
            lod_point_budget: None,
        });
        layer.insert(cloud.clone());

        let mut host = ViewportHost::new(
            &device,
            ViewportConfig {
                color_format: wgpu::TextureFormat::Rgba8Unorm,
                msaa_samples: msaa,
                clear_color: [0.05, 0.07, 0.11, 1.0],
                upload_budget: UploadBudget::UNLIMITED,
                initial_px: [240, 160],
                ..ViewportConfig::default()
            },
        )
        .unwrap();
        *host.camera_mut() = Camera::perspective_3d(
            Vec3::new(0.0, -5.5, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::Z,
            45.0_f64.to_radians(),
            0.1,
        );

        let render = |host: &mut ViewportHost, layer: &mut PointCloud3DLayer| {
            let mut enc = device.create_command_encoder(&Default::default());
            host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
            queue.submit([enc.finish()]);
            host.readback_rgba_blocking(&device, &queue).unwrap()
        };

        // Disabled by default: zero PassHook overhead.
        let img_base = render(&mut host, &mut layer);
        assert_eq!(
            <PointCloud3DLayer as ViewportLayer<()>>::pass_hooks(&layer, host.id()),
            PassHookMask::NONE
        );

        // Enable EDL.
        layer.set_edl(EdlConfig::with_strength(2.5, 2.0));
        let img_edl = render(&mut host, &mut layer);

        // Background pixels must remain bit-exact untouched.
        assert_eq!(
            img_base.pixel(4, 4),
            img_edl.pixel(4, 4),
            "msaa={msaa}: EDL must preserve background pixels bit-for-bit"
        );

        if !is_gl {
            assert_eq!(
                <PointCloud3DLayer as ViewportLayer<()>>::pass_hooks(&layer, host.id()),
                PassHookMask::POST_SCENE_RESOLVED
            );
            // Scan across the vertical step edge around screen x = 115..135 at y = 80:
            // EDL must clearly darken pixels on the deeper back wall next to the foreground lip!
            let mut max_drop = 0i32;
            for x in 115..135 {
                let b = img_base.pixel(x, 80).unwrap();
                let e = img_edl.pixel(x, 80).unwrap();
                max_drop = max_drop.max(i32::from(b[0]) - i32::from(e[0]));
            }
            assert!(
                max_drop > 30,
                "msaa={msaa}: EDL must darken depth-discontinuity silhouette (max_drop={max_drop})"
            );
        } else {
            assert_eq!(
                img_base.pixels, img_edl.pixels,
                "msaa={msaa}: OpenGL fallback must gracefully no-op EDL"
            );
        }

        // Disabling EDL restores baseline pixels bit-for-bit and releases hook.
        layer.set_edl(EdlConfig::default());
        let img_off = render(&mut host, &mut layer);
        assert_eq!(img_base.pixels, img_off.pixels);
        assert_eq!(
            <PointCloud3DLayer as ViewportLayer<()>>::pass_hooks(&layer, host.id()),
            PassHookMask::NONE
        );
    }
}

#[cfg(feature = "profiling")]
#[test]
fn point_and_edl_passes_report_gpu_timings_without_changing_the_image() {
    use iletki_wgpu::profiling;

    let Some(adapter) = headless_adapter() else {
        return;
    };
    let timing = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
    if !adapter.features().contains(timing) || adapter.get_info().backend == wgpu::Backend::Gl {
        return;
    }
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-points profiling test device"),
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        required_features: timing,
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("advertised device configuration");

    let mut cloud = PointCloud::at_origin(Vec3::ZERO);
    for iy in 0..40 {
        for ix in 0..60 {
            let x = (f64::from(ix) / 59.0 - 0.5) * 6.0;
            let z = (f64::from(iy) / 39.0 - 0.5) * 4.0;
            let y = if x <= 0.0 { 0.0 } else { 4.0 };
            cloud.push_point(Vec3::new(x, y, z), [210, 210, 210, 255], PickId::NONE);
        }
    }
    let mut layer = PointCloud3DLayer::new(8);
    layer.set_config(PointCloudConfig {
        shape: PointShape::Square,
        size: PointSizeMode::Pixels(5.0),
        lod_point_budget: None,
    });
    layer.insert(cloud);
    layer.set_edl(EdlConfig::with_strength(2.5, 2.0));
    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 4,
            upload_budget: UploadBudget::UNLIMITED,
            initial_px: [96, 64],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    *host.camera_mut() = Camera::perspective_3d(
        Vec3::new(0.0, -5.5, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    let frame = |host: &mut ViewportHost, layer: &mut PointCloud3DLayer| {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
        queue.submit([enc.finish()]);
    };
    frame(&mut host, &mut layer);
    let before = host.readback_rgba_blocking(&device, &queue).unwrap();

    // On-demand hosts reuse the cached frame; touching the camera repaints the same view.
    let _ = host.camera_mut();
    profiling::begin(&device);
    frame(&mut host, &mut layer);
    let capture = profiling::finish(&device, &queue).unwrap();
    let after = host.readback_rgba_blocking(&device, &queue).unwrap();

    let labels: Vec<&str> = capture.gpu.iter().map(|(label, _)| *label).collect();
    for wanted in [
        "iletki-points splats",
        "iletki-points edl depth",
        "iletki-points edl pass",
    ] {
        assert!(
            labels.contains(&wanted),
            "missing GPU timing {wanted:?} in {labels:?}"
        );
    }
    assert_eq!(before.pixels, after.pixels, "a capture changed the image");
}

#[test]
fn circle_and_square_gpu_cull_and_ortho_edl_resize_work_cleanly() {
    let Some(adapter) = headless_adapter() else {
        return;
    };
    let wanted = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        | wgpu::Features::INDIRECT_FIRST_INSTANCE
        | wgpu::Features::DEPTH32FLOAT_STENCIL8;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-points p4 regression device"),
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        required_features: adapter.features() & wanted,
        required_limits: adapter.limits(),
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("advertised device configuration");
    let is_gl = adapter.get_info().backend == wgpu::Backend::Gl;

    // Step wall split across 6 chunks (>32 octree leaves total) so GPU `multi_draw_indirect_count`
    // and CPU fallback paths are both exercised alongside 1x/4x Ortho EDL + resize.
    let mut chunks = Vec::new();
    for strip in 0..6 {
        let mut cloud = PointCloud::at_origin(Vec3::ZERO);
        let z0 = -2.0 + f64::from(strip) * (4.0 / 6.0);
        let z1 = z0 + (4.0 / 6.0);
        for iy in 0..70 {
            for ix in 0..160 {
                let x = (f64::from(ix) / 159.0 - 0.5) * 6.0;
                let z = z0 + (f64::from(iy) / 69.0) * (z1 - z0);
                cloud.push_point(Vec3::new(x, 4.0, z), [200, 180, 160, 255], PickId::NONE);
                if x <= 0.0 {
                    cloud.push_point(Vec3::new(x, 0.0, z), [200, 180, 160, 255], PickId::NONE);
                }
            }
        }
        chunks.push(cloud);
    }

    for (msaa, fmt) in [
        (1u32, wgpu::TextureFormat::Rgba8Unorm),
        (4u32, wgpu::TextureFormat::Rgba8Unorm),
        (4u32, wgpu::TextureFormat::Rgba8UnormSrgb),
    ] {
        let mut layer = PointCloud3DLayer::new(12);
        for c in &chunks {
            layer.insert(c.clone());
        }
        let mut host = ViewportHost::new_with_adapter(
            &device,
            &adapter,
            ViewportConfig {
                color_format: fmt,
                msaa_samples: msaa,
                clear_color: [0.05, 0.07, 0.11, 1.0],
                upload_budget: UploadBudget::UNLIMITED,
                initial_px: [200, 140],
                ..ViewportConfig::default()
            },
        )
        .unwrap();
        *host.camera_mut() = Camera::ortho_3d(
            Vec3::new(0.0, -5.5, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::Z,
            6.0,
            0.1,
            40.0,
        );

        let render = |host: &mut ViewportHost, layer: &mut PointCloud3DLayer| {
            let mut enc = device.create_command_encoder(&Default::default());
            host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
            queue.submit([enc.finish()]);
            host.readback_rgba_blocking(&device, &queue).unwrap()
        };

        // Switch Circle -> Square -> Disc -> Circle and compare GPU vs CPU cull bit-exactness.
        for shape in [
            PointShape::Circle,
            PointShape::Square,
            PointShape::Disc,
            PointShape::Circle,
        ] {
            layer.set_config(PointCloudConfig {
                shape,
                size: PointSizeMode::Pixels(5.0),
                lod_point_budget: None,
            });
            layer.set_gpu_culling_enabled(true);
            let gpu_img = render(&mut host, &mut layer);
            assert!(
                layer.leaf_count() >= 32,
                "expected >=32 octree leaves to exercise GPU cull path, got {}",
                layer.leaf_count()
            );
            layer.set_gpu_culling_enabled(false);
            let cpu_img = render(&mut host, &mut layer);
            assert_eq!(
                gpu_img.pixels, cpu_img.pixels,
                "msaa={msaa} fmt={fmt:?} shape={shape:?}: GPU and CPU cull images must match"
            );
        }

        // Enable Ortho3D EDL, verify step darkening and background preservation, then resize
        // viewport to confirm the MSAA log-depth target reallocates cleanly.
        layer.set_gpu_culling_enabled(true);
        layer.set_config(PointCloudConfig {
            shape: PointShape::Circle,
            size: PointSizeMode::Pixels(5.0),
            lod_point_budget: None,
        });
        let base_img = render(&mut host, &mut layer);
        layer.set_edl(EdlConfig::with_strength(2.5, 2.0));
        let edl_img = render(&mut host, &mut layer);
        assert_eq!(base_img.pixel(3, 3), edl_img.pixel(3, 3));
        if !is_gl {
            let hooks = ViewportLayer::<()>::pass_hooks(&layer, host.id());
            assert!(
                hooks.contains(iletki_wgpu::PassHookStage::PostSceneResolved),
                "msaa={msaa} fmt={fmt:?}: missing EDL pass"
            );
            let mut max_drop = 0i32;
            for x in 90..115 {
                let b = base_img.pixel(x, 70).unwrap();
                let e = edl_img.pixel(x, 70).unwrap();
                max_drop = max_drop.max(i32::from(b[0]) - i32::from(e[0]));
            }
            // Compare against the same depth step with direct draws. Equal base colours
            // alone cannot reveal a missing foreground when both walls use the same tint.
            layer.set_gpu_culling_enabled(false);
            let direct_edl = render(&mut host, &mut layer);
            layer.set_gpu_culling_enabled(true);
            assert!(
                max_drop > 20,
                "msaa={msaa} fmt={fmt:?}: Ortho3D EDL must darken depth step (max_drop={max_drop}, hooks={hooks:?}, matches direct EDL={})",
                direct_edl.pixels == edl_img.pixels
            );
            assert!(
                direct_edl.pixels == edl_img.pixels,
                "msaa={msaa} fmt={fmt:?}: EDL differs between GPU and CPU culling"
            );
        }

        // Resize viewport and re-render with EDL active, then toggle EDL off.
        host.resize(&device, [256, 176], 1.0);
        let resized = render(&mut host, &mut layer);
        assert_eq!(resized.width, 256);
        assert_eq!(resized.height, 176);
        layer.set_edl(EdlConfig::default());
        let _ = render(&mut host, &mut layer);
    }
}

#[test]
fn disc_points_are_opaque_order_independent_and_multisample_antialiased() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let near = [230, 120, 40, 255];
    let far = [40, 140, 230, 255];
    // Two overlapping 9 x 9 point grids one meter apart in depth, inserted in both orders.
    let grid = |y: f64, color: [u8; 4]| {
        let mut cloud = PointCloud::at_origin(Vec3::ZERO);
        for iz in 0..9 {
            for ix in 0..9 {
                let p = Vec3::new(f64::from(ix) * 0.3 - 1.2, y, f64::from(iz) * 0.3 - 1.2);
                cloud.push_point(p, color, PickId::NONE);
            }
        }
        cloud
    };
    let config = |shape| PointCloudConfig {
        shape,
        size: PointSizeMode::Pixels(14.0),
        lod_point_budget: None,
    };
    for msaa in [1u32, 4] {
        let mut host = ViewportHost::new(
            &device,
            ViewportConfig {
                color_format: wgpu::TextureFormat::Rgba8Unorm,
                msaa_samples: msaa,
                clear_color: [0.0, 0.0, 0.0, 1.0],
                upload_budget: UploadBudget::UNLIMITED,
                initial_px: [160, 160],
                ..ViewportConfig::default()
            },
        )
        .unwrap();
        *host.camera_mut() = Camera::ortho_3d(
            Vec3::new(0.0, -6.0, 0.0),
            Vec3::ZERO,
            Vec3::Z,
            3.2,
            0.1,
            20.0,
        );
        let mut render = |first: &PointCloud, second: &PointCloud, shape| {
            let mut layer = PointCloud3DLayer::new(3);
            layer.set_config(config(shape));
            layer.insert(first.clone());
            layer.insert(second.clone());
            let mut enc = device.create_command_encoder(&Default::default());
            host.render_to_texture(&device, &queue, &mut enc, &(), &mut [&mut layer]);
            queue.submit([enc.finish()]);
            host.readback_rgba_blocking(&device, &queue).unwrap()
        };
        let (front, back) = (grid(-0.5, near), grid(0.5, far));
        let near_first = render(&front, &back, PointShape::Disc);
        let far_first = render(&back, &front, PointShape::Disc);
        assert_eq!(
            near_first.pixels, far_first.pixels,
            "msaa={msaa}: opaque discs must not depend on draw order"
        );

        // The near color wins everywhere, and with 4x MSAA the round rims mix it with the
        // background while 1x stays binary (a pixel is inside or outside a disc).
        let pixels = near_first.pixels.as_chunks::<4>().0;
        let lit = pixels.iter().filter(|px| px[0] > 150).count();
        assert!(
            lit > 4_000,
            "msaa={msaa}: near discs must be visible, lit={lit}"
        );
        assert!(
            pixels.iter().all(|px| px[2] < 100 || px[0] < 10),
            "msaa={msaa}: far discs must stay hidden behind the near ones"
        );
        let partial = pixels.iter().filter(|px| px[0] > 10 && px[0] < 150).count();
        if msaa == 4 {
            assert!(partial > 0, "4x MSAA disc rims must be antialiased");
        } else {
            assert_eq!(partial, 0, "1x discs have aliased rims");
        }
    }
}
