//! Headless multi-backend GPU integration tests for `iletki-pbr`:
//! - Cook-Torrance GGX Metallic-Roughness shading, checkerboard baseColor texture, and UTM 661 km precision
//! - Procedural IBL presets (`Studio`, `OutdoorSky`, `Warehouse`) and `AgX` / `Aces` / `PbrNeutral` / `Linear` tone mapping
//! - Opt-in 3-cascade camera-relative Directional CSM shadows (`PreScene` pass hook) at UTM coordinates
//! - 6 section clip planes, 64-bit GPU picking, and `PbrPlugin` high-level `Viewport` registration

#![cfg(not(target_arch = "wasm32"))]

use iletki_core::{Camera, PickId, Plane, UploadBudget, Vec2, Vec3};
use iletki_pbr::{
    DirectionalLight, EnvironmentPreset, PbrEnvironment, PbrMaterial, PbrMesh, PbrPlugin,
    PbrScene3DLayer, PbrTexture, PbrVertex, ShadowConfig, ToneMap,
};
use iletki_wgpu::{PassHookMask, Viewport, ViewportConfig, ViewportHost, ViewportLayer, wgpu};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

#[track_caller]
fn block_on<F: Future>(fut: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut boxed: Pin<Box<F>> = Box::pin(fut);
    let start = std::time::Instant::now();
    loop {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(60),
            "GPU operation timed out"
        );
        match boxed.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn headless_adapter() -> Option<wgpu::Adapter> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..wgpu::RequestAdapterOptions::default()
    }))
    .or_else(|_| {
        block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..wgpu::RequestAdapterOptions::default()
        }))
    });
    if let Some(expected) = std::env::var_os("ILETKI_EXPECT_BACKEND") {
        assert!(
            adapter.is_ok(),
            "required {expected:?} adapter: {:?}",
            adapter.as_ref().err()
        );
        if let Ok(adapter) = &adapter {
            let info = adapter.get_info();
            assert_eq!(
                info.backend.to_str(),
                expected,
                "unexpected adapter: {info:?}"
            );
        }
    }
    adapter.ok()
}

#[allow(clippy::expect_used)]
fn create_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = headless_adapter()?;
    let required_features = adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8;
    Some(
        block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("iletki-pbr test device"),
            required_features,
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("headless GPU device"),
    )
}

#[test]
fn pbr_ggx_textures_ibl_tonemap_clip_and_picking_at_utm() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
    let mut layer = PbrScene3DLayer::new(9);

    let checker_tex = layer.insert_texture(PbrTexture::checkerboard(
        64,
        4,
        [235, 235, 235, 255],
        [40, 45, 55, 255],
        true,
    ));
    let floor_mat = layer.insert_material(PbrMaterial {
        base_color: [1.0, 1.0, 1.0, 1.0],
        metallic: 0.0,
        roughness: 0.85,
        base_color_tex: Some(checker_tex),
        ..PbrMaterial::default()
    });
    let gold_mat = layer.insert_material(PbrMaterial::metallic_roughness(
        [1.0, 0.76, 0.33, 1.0],
        1.0,
        0.14,
    ));
    let ceramic_mat = layer.insert_material(PbrMaterial::metallic_roughness(
        [0.12, 0.45, 0.85, 1.0],
        0.0,
        0.65,
    ));

    let mut floor = PbrMesh::at_origin(utm).with_material(floor_mat);
    floor.push_box(
        Vec3::new(-4.0, -4.0, -0.2),
        Vec3::new(4.0, 4.0, 0.0),
        PickId::new(9, 100, 0),
    );
    layer.insert_mesh(floor);

    let mut gold_sphere =
        PbrMesh::at_origin(utm + Vec3::new(-1.5, 0.0, 1.1)).with_material(gold_mat);
    gold_sphere.push_uv_sphere(Vec3::ZERO, 1.1, 24, 36, PickId::new(9, 101, 0));
    layer.insert_mesh(gold_sphere);

    let mut blue_sphere =
        PbrMesh::at_origin(utm + Vec3::new(1.5, 0.0, 1.1)).with_material(ceramic_mat);
    blue_sphere.push_uv_sphere(Vec3::ZERO, 1.1, 24, 36, PickId::new(9, 102, 0));
    let blue_id = layer.insert_mesh(blue_sphere);

    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 4,
            clear_color: [0.05, 0.07, 0.11, 1.0],
            upload_budget: UploadBudget::UNLIMITED,
            initial_px: [256, 160],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let cam = Camera::perspective_3d(
        utm + Vec3::new(0.0, -7.2, 3.6),
        utm + Vec3::new(0.0, 0.0, 0.9),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    *host.camera_mut() = cam.clone();

    let render = |host: &mut ViewportHost, layer: &mut PbrScene3DLayer| {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
        queue.submit([enc.finish()]);
        host.readback_rgba_blocking(&device, &queue).unwrap()
    };

    // 1. Default Studio + AgX renders gold sphere, blue sphere, and textured floor cleanly.
    let img_agx = render(&mut host, &mut layer);
    let bg = img_agx.pixel(4, 4).unwrap();
    let gold_px = img_agx.pixel(84, 72).unwrap();
    let blue_px = img_agx.pixel(172, 72).unwrap();
    assert_ne!(gold_px, bg, "gold metallic sphere must render visibly");
    assert_ne!(blue_px, bg, "blue ceramic sphere must render visibly");
    assert!(
        gold_px[0] > gold_px[2] + 30 && gold_px[1] > gold_px[2],
        "gold metallic sphere should be warm gold under AgX, got {gold_px:?}"
    );
    assert!(
        blue_px[2] > blue_px[0] + 30,
        "blue dielectric sphere should be blue, got {blue_px:?}"
    );

    // 2. ToneMap & EnvironmentPreset switches produce distinct valid renders.
    let mut env = layer.environment();
    env.tone_map = ToneMap::Aces;
    env.preset = EnvironmentPreset::OutdoorSky;
    layer.set_environment(env);
    let img_aces = render(&mut host, &mut layer);
    assert_ne!(img_agx.pixels, img_aces.pixels);

    env.tone_map = ToneMap::PbrNeutral;
    env.preset = EnvironmentPreset::Warehouse;
    layer.set_environment(env);
    let img_neutral = render(&mut host, &mut layer);
    assert_ne!(img_aces.pixels, img_neutral.pixels);

    // 3. Section clip plane cleanly clips the blue sphere (`x <= utm.x`).
    let mut clipped = cam.clone();
    clipped.set_clip_planes(&[Plane::from_normal_point(Vec3::new(-1.0, 0.0, 0.0), utm).unwrap()]);
    *host.camera_mut() = clipped;
    let img_clipped = render(&mut host, &mut layer);
    assert_eq!(
        img_clipped.pixel(172, 72).unwrap(),
        bg,
        "blue sphere on +X side must be cleanly clipped by section plane"
    );

    // 4. Exact 64-bit GPU picking + UTM f64 world reconstruction.
    *host.camera_mut() = cam;
    let hits = host
        .pick_rect_blocking(&device, &queue, &(), &mut [&mut layer], [0, 0, 256, 160])
        .unwrap();
    let objs: std::collections::HashSet<u32> = hits.iter().map(|h| h.id.object).collect();
    assert!(
        objs.contains(&100) && objs.contains(&101) && objs.contains(&102),
        "GPU pick must hit floor and both PBR spheres, got {objs:?}"
    );
    let gold_hit = hits.iter().find(|h| h.id.object == 101).unwrap();
    let wp = gold_hit.world_pos.expect("reconstructed UTM world pos");
    assert!(
        (wp.x - (utm.x - 1.5)).abs() < 1.5 && (wp.z - (utm.z + 1.1)).abs() < 1.5,
        "gold sphere UTM world position out of bounds: {wp:?}"
    );

    // 5. PbrPlugin registration inside Viewport builder.
    assert!(layer.remove_mesh(blue_id));
    let mut vp: Viewport<()> = Viewport::builder(ViewportConfig {
        color_format: wgpu::TextureFormat::Rgba8Unorm,
        msaa_samples: 1,
        initial_px: [64, 64],
        upload_budget: UploadBudget::UNLIMITED,
        ..ViewportConfig::default()
    })
    .with_plugin(PbrPlugin::new(layer))
    .build(&device)
    .unwrap();
    *vp.camera_mut() = Camera::perspective_3d(
        utm + Vec3::new(0.0, -7.0, 3.0),
        utm,
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    let mut enc = device.create_command_encoder(&Default::default());
    vp.render_to_texture(&device, &queue, &mut enc, &());
    queue.submit([enc.finish()]);
}

#[test]
fn pbr_csm_shadows_cast_clear_shadow_at_utm_and_zero_tax_when_disabled() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
    let mut layer = PbrScene3DLayer::new(10);
    let matte = layer.insert_material(PbrMaterial::metallic_roughness(
        [0.85, 0.85, 0.85, 1.0],
        0.0,
        0.9,
    ));

    // Wide flat receiver floor at z = 0.
    let mut floor = PbrMesh::at_origin(utm).with_material(matte);
    floor.push_box(
        Vec3::new(-6.0, -6.0, -0.2),
        Vec3::new(6.0, 6.0, 0.0),
        PickId::new(10, 1, 0),
    );
    layer.insert_mesh(floor);

    // Overhead occluder slab floating directly above the center of the floor (z = 2.0..2.6),
    // illuminated straight from above-left so it casts a crisp shadow onto (0, 0, 0)!
    let mut blocker = PbrMesh::at_origin(utm).with_material(matte);
    blocker.push_box(
        Vec3::new(-1.2, -1.2, 2.2),
        Vec3::new(1.2, 1.2, 2.7),
        PickId::new(10, 2, 0),
    );
    layer.insert_mesh(blocker);

    let base_env = PbrEnvironment {
        sun: DirectionalLight {
            direction: Vec3::new(0.0, 0.0, -1.0),
            color: [1.0, 1.0, 1.0],
            intensity: 4.5,
        },
        ibl_intensity: 0.25,
        tone_map: ToneMap::PbrNeutral,
        shadows: ShadowConfig::default(),
        ..PbrEnvironment::default()
    };
    layer.set_environment(base_env);

    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 1,
            clear_color: [0.05, 0.07, 0.10, 1.0],
            upload_budget: UploadBudget::UNLIMITED,
            initial_px: [240, 160],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let cam = Camera::perspective_3d(
        utm + Vec3::new(0.0, -7.5, 2.0),
        utm + Vec3::new(0.0, 0.0, 0.3),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    *host.camera_mut() = cam.clone();

    let render = |host: &mut ViewportHost, layer: &mut PbrScene3DLayer| {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
        queue.submit([enc.finish()]);
        host.readback_rgba_blocking(&device, &queue).unwrap()
    };

    // Disabled by default -> PassHookMask::NONE.
    let img_no_shadow = render(&mut host, &mut layer);
    assert_eq!(
        <PbrScene3DLayer as ViewportLayer<()>>::pass_hooks(&layer, host.id()),
        PassHookMask::NONE
    );

    // Enable 3-cascade CSM shadows.
    let mut shadow_env = base_env;
    shadow_env.shadows = ShadowConfig {
        enabled: true,
        resolution: 512,
        cascade_splits: [16.0, 48.0, 128.0],
        depth_bias: 0.002,
        normal_bias: 1.0,
    };
    layer.set_environment(shadow_env);
    let img_shadow = render(&mut host, &mut layer);
    assert_eq!(
        <PbrScene3DLayer as ViewportLayer<()>>::pass_hooks(&layer, host.id()),
        PassHookMask::PRE_SCENE
    );

    // Project shadowed floor center (0, 0, 0) and sunlit floor side (+3.0, 0, 0).
    let vp_sz = Vec2::new(240.0, 160.0);
    let shadow_pt = cam.world_to_screen_3d(utm, vp_sz).unwrap();
    let sunlit_pt = cam
        .world_to_screen_3d(utm + Vec3::new(3.0, 0.0, 0.0), vp_sz)
        .unwrap();

    let unshadowed_center = img_no_shadow
        .pixel(shadow_pt.x as u32, shadow_pt.y as u32)
        .unwrap();
    let shadowed_center = img_shadow
        .pixel(shadow_pt.x as u32, shadow_pt.y as u32)
        .unwrap();
    let sunlit_side = img_shadow
        .pixel(sunlit_pt.x as u32, sunlit_pt.y as u32)
        .unwrap();

    assert!(
        i32::from(unshadowed_center[0]) - i32::from(shadowed_center[0]) > 45,
        "CSM shadow must clearly darken floor beneath blocker (unshadowed={unshadowed_center:?}, shadowed={shadowed_center:?})"
    );
    assert!(
        i32::from(sunlit_side[0]) - i32::from(shadowed_center[0]) > 45,
        "sunlit floor beside blocker must remain bright (sunlit={sunlit_side:?}, shadowed={shadowed_center:?})"
    );

    // Disabling shadows restores exact baseline pixels and drops PreScene hook.
    layer.set_environment(base_env);
    let img_off = render(&mut host, &mut layer);
    assert_eq!(img_no_shadow.pixels, img_off.pixels);
    assert_eq!(
        <PbrScene3DLayer as ViewportLayer<()>>::pass_hooks(&layer, host.id()),
        PassHookMask::NONE
    );
}

#[allow(clippy::expect_used)]
fn create_headless_device_with_mdi(first_instance: bool) -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = headless_adapter()?;
    let mut wanted =
        wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    wanted.set(wgpu::Features::INDIRECT_FIRST_INSTANCE, first_instance);
    let required_features = adapter.features() & wanted;
    Some(
        block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("iletki-pbr mdi test device"),
            required_features,
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("headless GPU device"),
    )
}

#[test]
fn pbr_gpu_cull_hiz_and_csm_match_direct_reference_with_zero_wrong_culls() {
    let Some((device, queue)) = create_headless_device_with_mdi(true) else {
        return;
    };

    check_shadow_culling(device, queue);
}

#[test]
fn pbr_csm_uses_vertex_slots_without_indirect_first_instance() {
    let Some((device, queue)) = create_headless_device_with_mdi(false) else {
        return;
    };
    assert!(
        !device
            .features()
            .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE)
    );
    check_shadow_culling(device, queue);
}

// Keep failures readable even when thousands of pixels differ in an entire cascade.
#[track_caller]
fn assert_shadow_image(
    expected: &iletki_wgpu::RgbaImage,
    actual: &iletki_wgpu::RgbaImage,
    case: &str,
) {
    let size = (expected.width, expected.height);
    assert_eq!((actual.width, actual.height), size, "{case}");
    assert!(size.0 > 0 && size.1 > 0, "{case}: empty image");
    assert_eq!(
        expected.pixels.len() as u128,
        u128::from(size.0) * u128::from(size.1) * 4,
        "{case}"
    );
    assert_eq!(actual.pixels.len(), expected.pixels.len(), "{case}");
    let mut diff_px = 0usize;
    let mut max_diff = 0u8;
    let mut first = None;
    let width = size.0 as usize;
    for (i, (a, b)) in expected
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(actual.pixels.as_chunks::<4>().0.iter())
        .enumerate()
    {
        if a != b {
            first.get_or_insert((i % width, i / width, a, b));
            diff_px += 1;
            for (ca, cb) in a.iter().zip(b) {
                max_diff = max_diff.max(ca.abs_diff(*cb));
            }
        }
    }
    assert_eq!(
        diff_px, 0,
        "{case}: {diff_px} px, max_diff={max_diff}, first (x,y,expected,actual)={first:?}"
    );
}

#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
fn check_shadow_culling(device: wgpu::Device, queue: wgpu::Queue) {
    let build_scene = |gpu_cull: bool| -> PbrScene3DLayer {
        let mut layer = PbrScene3DLayer::new(11);
        layer.set_backface_culling(true);
        layer.set_gpu_culling_enabled(gpu_cull);
        let floor_mat = layer.insert_material(PbrMaterial::metallic_roughness(
            [0.82, 0.82, 0.84, 1.0],
            0.0,
            0.85,
        ));
        let metal_mat = layer.insert_material(PbrMaterial::metallic_roughness(
            [0.92, 0.72, 0.35, 1.0],
            0.85,
            0.22,
        ));

        let mut floor = PbrMesh::at_origin(Vec3::ZERO)
            .with_material(floor_mat)
            .with_closed_solid(true);
        floor.push_box(
            Vec3::new(-20.0, -20.0, -0.4),
            Vec3::new(20.0, 20.0, 0.0),
            PickId::new(11, 1, 0),
        );
        for v in &mut floor.vertices {
            v.uv = [0.0, 0.0];
            v.tangent = [1.0, 0.0, 0.0, 1.0];
        }
        layer.insert_mesh(floor);

        // 48 spheres x 16 clusters (32x32 UV sphere = 1,984 tris) = 768 clusters >= MIN_GPU_CULL_ITEMS (512),
        // arranged in 2 depth rows so front row occludes back row (exercises Phase 1 + Phase 2 Hi-Z!).
        let mut proto = PbrMesh::at_origin(Vec3::ZERO)
            .with_material(metal_mat)
            .with_closed_solid(true);
        proto.push_uv_sphere(Vec3::ZERO, 0.75, 32, 32, PickId::NONE);
        for i in 0..48usize {
            let col = (i % 8) as f64;
            let row = (i / 8) as f64;
            let mut m = proto.clone();
            m.origin = Vec3::new((col - 3.5) * 2.2, (row - 2.5) * 2.4, 0.9);
            m.pick_ids = vec![PickId::new(11, (i + 10) as u32, 0).to_rg32u(); m.vertices.len()];
            layer.insert_mesh(m);
        }

        // Overhead shadow caster behind the camera to verify CSM never culls behind-camera casters.
        let mut caster = PbrMesh::at_origin(Vec3::new(0.0, -6.0, 4.0))
            .with_material(floor_mat)
            .with_closed_solid(true);
        caster.push_box(
            Vec3::new(-2.0, -1.0, 0.0),
            Vec3::new(2.0, 1.0, 0.5),
            PickId::new(11, 900, 0),
        );
        for v in &mut caster.vertices {
            v.uv = [0.0, 0.0];
            v.tangent = [1.0, 0.0, 0.0, 1.0];
        }
        layer.insert_mesh(caster);

        layer.set_environment(PbrEnvironment {
            sun: DirectionalLight {
                direction: Vec3::new(-0.25, 0.55, -0.80),
                color: [1.0, 0.98, 0.95],
                intensity: 4.0,
            },
            shadows: ShadowConfig {
                enabled: true,
                resolution: 512,
                cascade_splits: [8.0, 24.0, 80.0],
                depth_bias: 0.002,
                normal_bias: 1.0,
            },
            ..PbrEnvironment::default()
        });
        layer
    };

    let mut gpu_layer = build_scene(true);
    let mut ref_layer = build_scene(false);

    let cfg = ViewportConfig {
        color_format: wgpu::TextureFormat::Rgba8Unorm,
        msaa_samples: 1,
        clear_color: [0.04, 0.06, 0.09, 1.0],
        upload_budget: UploadBudget::UNLIMITED,
        initial_px: [256, 160],
        ..ViewportConfig::default()
    };
    let mut gpu_host = ViewportHost::new(&device, cfg).unwrap();
    let mut ref_host = ViewportHost::new(&device, cfg).unwrap();

    let render = |host: &mut ViewportHost, layer: &mut PbrScene3DLayer| {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
        queue.submit([enc.finish()]);
        host.readback_rgba_blocking(&device, &queue).unwrap()
    };

    // Orbit across 3 angles (exercises cold frame 0, warm Hi-Z frame 1, disocclusion frame 2)
    // plus a section-clipped frame.
    let views = [
        (Vec3::new(0.0, -14.0, 5.5), Vec3::new(0.0, 0.0, 0.8), false),
        (Vec3::new(5.0, -13.0, 4.5), Vec3::new(0.0, 0.0, 0.8), false),
        (Vec3::new(-6.0, -11.0, 3.8), Vec3::new(0.0, 0.0, 0.8), false),
        (Vec3::new(0.0, -14.0, 5.5), Vec3::new(0.0, 0.0, 0.8), true),
    ];

    for (frame_idx, &(eye, target, clipped)) in views.iter().enumerate() {
        let mut cam = Camera::perspective_3d(eye, target, Vec3::Z, 48.0_f64.to_radians(), 0.1);
        if clipped {
            cam.set_clip_planes(&[
                Plane::from_normal_point(Vec3::new(-1.0, 0.0, 0.0), Vec3::ZERO).unwrap(),
            ]);
        }
        *gpu_host.camera_mut() = cam.clone();
        *ref_host.camera_mut() = cam;

        let img_gpu = render(&mut gpu_host, &mut gpu_layer);
        let img_ref = render(&mut ref_host, &mut ref_layer);
        if iletki_wgpu::cull::supports_indirect_count_cull(&device, 4) {
            assert!(ViewportLayer::<()>::uses_gpu_culling(
                &gpu_layer,
                gpu_host.id()
            ));
        }
        assert!(!ViewportLayer::<()>::uses_gpu_culling(
            &ref_layer,
            ref_host.id()
        ));

        assert_shadow_image(
            &img_ref,
            &img_gpu,
            &format!("frame {frame_idx} (clipped={clipped}): GPU Hi-Z + CSM cull"),
        );
    }

    let stats = gpu_layer.geometry_stats();
    assert!(
        stats.flat_provoking_triangles >= 24,
        "flat untextured boxes must use provoking-vertex path: {stats:?}"
    );
    assert!(stats.gpu_vertices < stats.source_corners);

    // Exact 64-bit pick parity between GPU-culled and reference layers.
    let gpu_hits = gpu_host
        .pick_rect_blocking(
            &device,
            &queue,
            &(),
            &mut [&mut gpu_layer],
            [0, 0, 256, 160],
        )
        .unwrap();
    let ref_hits = ref_host
        .pick_rect_blocking(
            &device,
            &queue,
            &(),
            &mut [&mut ref_layer],
            [0, 0, 256, 160],
        )
        .unwrap();
    let gpu_ids: std::collections::BTreeSet<u32> = gpu_hits.iter().map(|h| h.id.object).collect();
    let ref_ids: std::collections::BTreeSet<u32> = ref_hits.iter().map(|h| h.id.object).collect();
    assert_eq!(gpu_ids, ref_ids);
    assert!(gpu_ids.len() >= 10);
}

#[test]
fn pbr_mirrored_closed_solid_backface_cull_and_varying_picks_parity() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let build_layer = |backface_culling: bool| -> PbrScene3DLayer {
        let mut layer = PbrScene3DLayer::new(12);
        layer.set_backface_culling(backface_culling);
        let mat = layer.insert_material(PbrMaterial::metallic_roughness(
            [0.75, 0.32, 0.22, 1.0],
            0.25,
            0.35,
        ));

        // Normal closed solid box on the left.
        let mut normal_box = PbrMesh::at_origin(Vec3::new(-1.8, 0.0, 0.0))
            .with_material(mat)
            .with_closed_solid(true);
        normal_box.push_box(
            Vec3::new(-0.9, -0.9, -0.9),
            Vec3::new(0.9, 0.9, 0.9),
            PickId::new(12, 1, 0),
        );
        layer.insert_mesh(normal_box);

        // Mirrored closed solid box (`scale = [-1.0, 1.0, 1.0]`, det < 0) on the right with
        // varying per-vertex PickIds (exercises both CullMode::Front and varying pick stream!).
        let mut mirrored_box = PbrMesh::at_origin(Vec3::new(1.8, 0.0, 0.0))
            .with_material(mat)
            .with_closed_solid(true)
            .with_scale([-1.0, 1.0, 1.0]);
        mirrored_box.push_box(
            Vec3::new(-0.9, -0.9, -0.9),
            Vec3::new(0.9, 0.9, 0.9),
            PickId::new(12, 2, 0),
        );
        // Assign distinct sub-IDs per face so picks are varying across the mesh.
        for (vi, pid) in mirrored_box.pick_ids.iter_mut().enumerate() {
            let face_sub = u16::try_from(vi / 4 + 1).unwrap_or(u16::MAX);
            *pid = PickId::new(12, 2, face_sub).to_rg32u();
        }
        layer.insert_mesh(mirrored_box);
        layer
    };

    let mut culled = build_layer(true);
    let mut unculled = build_layer(false);

    let cfg = ViewportConfig {
        color_format: wgpu::TextureFormat::Rgba8Unorm,
        msaa_samples: 1,
        clear_color: [0.03, 0.04, 0.06, 1.0],
        upload_budget: UploadBudget::UNLIMITED,
        initial_px: [220, 140],
        ..ViewportConfig::default()
    };
    let mut host_a = ViewportHost::new(&device, cfg).unwrap();
    let mut host_b = ViewportHost::new(&device, cfg).unwrap();

    let render = |host: &mut ViewportHost, layer: &mut PbrScene3DLayer| {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
        queue.submit([enc.finish()]);
        host.readback_rgba_blocking(&device, &queue).unwrap()
    };

    // 1. Unclipped view: CullMode::Back / CullMode::Front must match CullMode::None identically.
    let cam = Camera::perspective_3d(
        Vec3::new(0.0, -6.5, 2.2),
        Vec3::ZERO,
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    *host_a.camera_mut() = cam.clone();
    *host_b.camera_mut() = cam.clone();
    let img_cull = render(&mut host_a, &mut culled);
    let img_none = render(&mut host_b, &mut unculled);
    assert_eq!(
        img_cull.pixels, img_none.pixels,
        "mirrored closed-solid backface culling must produce identical pixels to unculling"
    );

    // 2. Section-clipped view slicing through both boxes: backface culling must suspend so interior
    // faces remain visible and identical to unculling!
    let mut cam_clip = cam.clone();
    cam_clip.set_clip_planes(&[
        Plane::from_normal_point(Vec3::new(0.0, 1.0, 0.0), Vec3::ZERO).unwrap(),
    ]);
    *host_a.camera_mut() = cam_clip.clone();
    *host_b.camera_mut() = cam_clip;
    let img_cull_clip = render(&mut host_a, &mut culled);
    let img_none_clip = render(&mut host_b, &mut unculled);
    assert_eq!(
        img_cull_clip.pixels, img_none_clip.pixels,
        "section-clipped mirrored solids must suspend backface culling identically"
    );

    // 3. Varying per-vertex PickId parity on mirrored box.
    *host_a.camera_mut() = cam;
    let hits = host_a
        .pick_rect_blocking(&device, &queue, &(), &mut [&mut culled], [0, 0, 220, 140])
        .unwrap();
    let subs: std::collections::BTreeSet<u16> = hits
        .iter()
        .filter(|h| h.id.object == 2)
        .map(|h| h.id.sub)
        .collect();
    assert!(
        subs.len() >= 2,
        "varying per-vertex PickIds on mirrored box must resolve distinct face sub-IDs, got {subs:?}"
    );
}

#[cfg(feature = "profiling")]
#[test]
fn csm_shadow_pass_reports_gpu_timing_without_changing_the_image() {
    use iletki_wgpu::profiling;

    let Some(adapter) = headless_adapter() else {
        return;
    };
    if !adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        return;
    }
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-pbr profiling test device"),
        required_features: wgpu::Features::TIMESTAMP_QUERY
            | (adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8),
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("advertised device configuration");

    let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
    let mut layer = PbrScene3DLayer::new(10);
    let matte = layer.insert_material(PbrMaterial::metallic_roughness(
        [0.85, 0.85, 0.85, 1.0],
        0.0,
        0.9,
    ));
    let mut last_id = None;
    for (i, (min, max)) in [
        (Vec3::new(-6.0, -6.0, -0.2), Vec3::new(6.0, 6.0, 0.0)),
        (Vec3::new(-1.2, -1.2, 2.2), Vec3::new(1.2, 1.2, 2.7)),
    ]
    .into_iter()
    .enumerate()
    {
        let mut mesh = PbrMesh::at_origin(utm).with_material(matte);
        mesh.push_box(min, max, PickId::new(10, i as u32 + 1, 0));
        last_id = Some(layer.insert_mesh(mesh));
    }
    layer.set_environment(PbrEnvironment {
        sun: DirectionalLight {
            direction: Vec3::new(0.0, 0.0, -1.0),
            color: [1.0, 1.0, 1.0],
            intensity: 4.5,
        },
        shadows: ShadowConfig {
            enabled: true,
            ..ShadowConfig::default()
        },
        ..PbrEnvironment::default()
    });
    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 1,
            upload_budget: UploadBudget::UNLIMITED,
            initial_px: [96, 64],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    *host.camera_mut() = Camera::perspective_3d(
        utm + Vec3::new(0.0, -7.5, 2.0),
        utm + Vec3::new(0.0, 0.0, 0.3),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    let frame = |host: &mut ViewportHost, layer: &mut PbrScene3DLayer| {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
        queue.submit([enc.finish()]);
    };
    frame(&mut host, &mut layer);
    let before = host.readback_rgba_blocking(&device, &queue).unwrap();

    // Unchanged camera and casters reuse the cached shadow cascades cleanly.
    let _ = host.camera_mut();
    profiling::begin(&device);
    frame(&mut host, &mut layer);
    let cached_capture = profiling::finish(&device, &queue).unwrap();
    let cached_after = host.readback_rgba_blocking(&device, &queue).unwrap();
    assert!(
        !cached_capture
            .gpu
            .iter()
            .any(|(label, _)| *label == "iletki-pbr csm shadow pass"),
        "static unchanged view should reuse cached CSM cascades: {:?}",
        cached_capture.gpu
    );
    assert_eq!(
        before.pixels, cached_after.pixels,
        "cached CSM frame diverged from initial render"
    );

    // Invalidating a caster origin forces a shadow pass while keeping the same geometry/pixels.
    layer.set_origin(last_id.unwrap(), utm);
    profiling::begin(&device);
    frame(&mut host, &mut layer);
    let capture = profiling::finish(&device, &queue).unwrap();
    let after = host.readback_rgba_blocking(&device, &queue).unwrap();

    assert!(
        capture
            .gpu
            .iter()
            .any(|(label, _)| *label == "iletki-pbr csm shadow pass"),
        "missing CSM timing in {:?}",
        capture.gpu
    );
    assert_eq!(before.pixels, after.pixels, "a capture changed the image");
}

#[test]
fn pbr_csm_cascade_cache_partial_refresh_invalidation_and_empty_bounds_match_reference() {
    let Some((device, queue)) = create_headless_device_with_mdi(true) else {
        return;
    };

    let build_scene = |gpu_cull: bool| -> (
        PbrScene3DLayer,
        iletki_pbr::PbrMaterialId,
        iletki_pbr::PbrMeshId,
    ) {
        let mut layer = PbrScene3DLayer::new(15);
        layer.set_gpu_culling_enabled(gpu_cull);
        let floor_mat = layer.insert_material(PbrMaterial::metallic_roughness(
            [0.82, 0.82, 0.84, 1.0],
            0.0,
            0.88,
        ));
        let blocker_mat = layer.insert_material(PbrMaterial::metallic_roughness(
            [0.75, 0.35, 0.25, 1.0],
            0.2,
            0.45,
        ));

        let mut floor = PbrMesh::at_origin(Vec3::ZERO).with_material(floor_mat);
        floor.push_box(
            Vec3::new(-40.0, -40.0, -0.4),
            Vec3::new(40.0, 40.0, 0.0),
            PickId::new(15, 1, 0),
        );
        layer.insert_mesh(floor);

        // Intentionally clear `local_bounds` on a directly-constructed mesh to verify that
        // upload populates bounds and never drops cascades falsely.
        let mut blocker = PbrMesh::at_origin(Vec3::new(0.0, 0.0, 2.5)).with_material(blocker_mat);
        blocker.push_box(
            Vec3::new(-1.8, -1.8, 0.0),
            Vec3::new(1.8, 1.8, 0.6),
            PickId::new(15, 2, 0),
        );
        blocker.local_bounds = iletki_core::Bounds3::EMPTY;
        let blocker_id = layer.insert_mesh(blocker);

        // Add enough spheres for GPU-cull path (`>= 512` clusters) when `gpu_cull = true`.
        let mut proto = PbrMesh::at_origin(Vec3::ZERO).with_material(blocker_mat);
        proto.push_uv_sphere(Vec3::ZERO, 0.65, 32, 32, PickId::NONE);
        for i in 0..36usize {
            let mut m = proto.clone();
            m.origin = Vec3::new(
                ((i % 6) as f64 - 2.5) * 3.2,
                ((i / 6) as f64 - 2.5) * 3.4 + 8.0,
                0.7,
            );
            layer.insert_mesh(m);
        }

        layer.set_environment(PbrEnvironment {
            sun: DirectionalLight {
                direction: Vec3::new(-0.2, 0.3, -0.9).normalized().unwrap(),
                color: [1.0, 1.0, 1.0],
                intensity: 4.0,
            },
            shadows: ShadowConfig {
                enabled: true,
                resolution: 512,
                cascade_splits: [10.0, 26.0, 90.0],
                depth_bias: 0.002,
                normal_bias: 1.0,
            },
            ..PbrEnvironment::default()
        });
        (layer, floor_mat, blocker_id)
    };

    let cfg = ViewportConfig {
        color_format: wgpu::TextureFormat::Rgba8Unorm,
        msaa_samples: 1,
        clear_color: [0.04, 0.06, 0.09, 1.0],
        upload_budget: UploadBudget::UNLIMITED,
        initial_px: [220, 140],
        ..ViewportConfig::default()
    };
    let cam = Camera::perspective_3d(
        Vec3::new(0.0, -14.0, 5.5),
        Vec3::new(0.0, 4.0, 0.6),
        Vec3::Z,
        48.0_f64.to_radians(),
        0.1,
    );

    let render = |host: &mut ViewportHost, layer: &mut PbrScene3DLayer| {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
        queue.submit([enc.finish()]);
        host.readback_rgba_blocking(&device, &queue).unwrap()
    };

    for gpu_cull in [true, false] {
        let (mut cached_layer, floor_mat, blocker_id) = build_scene(gpu_cull);
        let mut cached_host = ViewportHost::new(&device, cfg).unwrap();
        *cached_host.camera_mut() = cam.clone();

        // 1. Cold frame populates all active cascades.
        let img0 = render(&mut cached_host, &mut cached_layer);

        // 2. Material color edit on static camera reuses cached shadow tiles cleanly and matches
        //    a fresh uncached layer bit-for-bit.
        cached_layer.update_material(
            floor_mat,
            PbrMaterial::metallic_roughness([0.55, 0.78, 0.65, 1.0], 0.0, 0.85),
        );
        let img_mat = render(&mut cached_host, &mut cached_layer);
        assert_ne!(img0.pixels, img_mat.pixels);
        {
            let (mut fresh_layer, fresh_floor_mat, _) = build_scene(false);
            fresh_layer.update_material(
                fresh_floor_mat,
                PbrMaterial::metallic_roughness([0.55, 0.78, 0.65, 1.0], 0.0, 0.85),
            );
            let mut fresh_host = ViewportHost::new(&device, cfg).unwrap();
            *fresh_host.camera_mut() = cam.clone();
            let img_fresh = render(&mut fresh_host, &mut fresh_layer);
            assert_shadow_image(
                &img_fresh,
                &img_mat,
                &format!(
                    "gpu_cull={gpu_cull}: material edit with cached CSM diverged from fresh render"
                ),
            );
        }

        // 3. Partial cascade cache hit: change ONLY cascade 2 split (`90 -> 120`) so cascades 0
        //    and 1 stay cached while cascade 2 clears via scissored depth-clear and re-renders.
        let mut env_partial = cached_layer.environment();
        env_partial.shadows.cascade_splits[2] = 120.0;
        cached_layer.set_environment(env_partial);
        let img_partial = render(&mut cached_host, &mut cached_layer);
        {
            let (mut fresh_layer, fresh_floor_mat, _) = build_scene(false);
            fresh_layer.update_material(
                fresh_floor_mat,
                PbrMaterial::metallic_roughness([0.55, 0.78, 0.65, 1.0], 0.0, 0.85),
            );
            fresh_layer.set_environment(env_partial);
            let mut fresh_host = ViewportHost::new(&device, cfg).unwrap();
            *fresh_host.camera_mut() = cam.clone();
            let img_fresh = render(&mut fresh_host, &mut fresh_layer);
            assert_shadow_image(
                &img_fresh,
                &img_partial,
                &format!(
                    "gpu_cull={gpu_cull}: partial CSM cache refresh diverged from fresh render"
                ),
            );
        }

        // 4. Caster mutations (`set_origin`, `set_visible`, `remove_mesh`) invalidate cache and
        //    match a fresh uncached layer bit-for-bit.
        cached_layer.set_origin(blocker_id, Vec3::new(3.5, 0.0, 2.5));
        let img_moved = render(&mut cached_host, &mut cached_layer);
        assert_ne!(img_partial.pixels, img_moved.pixels);
        {
            let (mut fresh_layer, fresh_floor_mat, fresh_blocker_id) = build_scene(false);
            fresh_layer.update_material(
                fresh_floor_mat,
                PbrMaterial::metallic_roughness([0.55, 0.78, 0.65, 1.0], 0.0, 0.85),
            );
            fresh_layer.set_environment(env_partial);
            fresh_layer.set_origin(fresh_blocker_id, Vec3::new(3.5, 0.0, 2.5));
            let mut fresh_host = ViewportHost::new(&device, cfg).unwrap();
            *fresh_host.camera_mut() = cam.clone();
            let img_fresh = render(&mut fresh_host, &mut fresh_layer);
            assert_shadow_image(
                &img_fresh,
                &img_moved,
                &format!(
                    "gpu_cull={gpu_cull}: set_origin cache invalidation diverged from fresh render"
                ),
            );
        }

        cached_layer.set_visible(blocker_id, false);
        let img_hidden = render(&mut cached_host, &mut cached_layer);
        assert_ne!(img_moved.pixels, img_hidden.pixels);
        {
            let (mut fresh_layer, fresh_floor_mat, fresh_blocker_id) = build_scene(false);
            fresh_layer.update_material(
                fresh_floor_mat,
                PbrMaterial::metallic_roughness([0.55, 0.78, 0.65, 1.0], 0.0, 0.85),
            );
            fresh_layer.set_environment(env_partial);
            fresh_layer.set_visible(fresh_blocker_id, false);
            let mut fresh_host = ViewportHost::new(&device, cfg).unwrap();
            *fresh_host.camera_mut() = cam.clone();
            let img_fresh = render(&mut fresh_host, &mut fresh_layer);
            assert_shadow_image(
                &img_fresh,
                &img_hidden,
                &format!("gpu_cull={gpu_cull}: set_visible(false) cache invalidation diverged"),
            );
        }
    }
}

#[test]
fn pbr_lazy_pipeline_transitions_match_fresh_layer() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let build_scene = |gpu_cull: bool| {
        let mut layer = PbrScene3DLayer::new(17);
        layer.set_gpu_culling_enabled(gpu_cull);

        let solid_mat = layer.insert_material(PbrMaterial::metallic_roughness(
            [0.85, 0.32, 0.22, 1.0],
            0.1,
            0.5,
        ));
        let glass_mat = layer.insert_material(PbrMaterial {
            base_color: [0.25, 0.65, 0.95, 0.45],
            metallic: 0.0,
            roughness: 0.2,
            ..PbrMaterial::default()
        });

        // Uniform-pick opaque box at center.
        let mut center = PbrMesh::at_origin(Vec3::ZERO).with_material(solid_mat);
        center.push_box(
            Vec3::new(-1.3, -1.3, 0.0),
            Vec3::new(1.3, 1.3, 2.0),
            PickId::new(17, 1, 0),
        );
        layer.insert_mesh(center);

        // Varying-pick opaque mesh (two boxes with distinct PickIds in one mesh).
        let mut varying = PbrMesh::at_origin(Vec3::new(2.3, 0.0, 0.0)).with_material(solid_mat);
        varying.push_box(
            Vec3::new(-0.5, -0.5, 0.0),
            Vec3::new(0.5, 0.5, 1.0),
            PickId::new(17, 2, 0),
        );
        varying.push_box(
            Vec3::new(-0.5, -0.5, 1.0),
            Vec3::new(0.5, 0.5, 2.0),
            PickId::new(17, 3, 0),
        );
        layer.insert_mesh(varying);

        // Alpha-blend pane in front of the center box.
        let mut pane = PbrMesh::at_origin(Vec3::new(0.0, -2.0, 0.2)).with_material(glass_mat);
        pane.push_box(
            Vec3::new(-0.8, -0.05, 0.0),
            Vec3::new(0.8, 0.05, 1.4),
            PickId::new(17, 4, 0),
        );
        layer.insert_mesh(pane);

        // Shadows OFF initially so Frame 0 stays minimal.
        layer.set_environment(PbrEnvironment {
            shadows: ShadowConfig {
                enabled: false,
                ..ShadowConfig::default()
            },
            ..PbrEnvironment::default()
        });
        layer
    };

    let cfg = ViewportConfig {
        color_format: wgpu::TextureFormat::Rgba8Unorm,
        msaa_samples: 4,
        clear_color: [0.05, 0.07, 0.11, 1.0],
        upload_budget: UploadBudget::UNLIMITED,
        initial_px: [160, 160],
        ..ViewportConfig::default()
    };
    let cam = Camera::perspective_3d(
        Vec3::new(0.0, -9.5, 4.0),
        Vec3::new(0.4, 0.0, 1.0),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    let plane = Plane::from_normal_point(Vec3::new(0.0, 1.0, 0.0), Vec3::ZERO).unwrap();

    let render = |host: &mut ViewportHost, layer: &mut PbrScene3DLayer| {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
        queue.submit([enc.finish()]);
        host.readback_rgba_blocking(&device, &queue).unwrap()
    };

    for gpu_cull in [false, true] {
        let mut layer = build_scene(gpu_cull);
        let mut host = ViewportHost::new(&device, cfg).unwrap();
        *host.camera_mut() = cam.clone();

        // Stage 0: Minimal cold Frame 0 (unclipped, shadows off, backface culling off, no pick).
        let img0 = render(&mut host, &mut layer);
        assert!(
            img0.pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 30 || px[1] > 30 || px[2] > 40)
                .count()
                > 200
        );

        // Stage 1: Enable directional CSM shadows lazily.
        let mut env_shadows = layer.environment();
        env_shadows.shadows.enabled = true;
        env_shadows.shadows.resolution = 512;
        layer.set_environment(env_shadows);
        let img1 = render(&mut host, &mut layer);
        {
            let mut fresh = build_scene(gpu_cull);
            fresh.set_environment(env_shadows);
            let mut fresh_host = ViewportHost::new(&device, cfg).unwrap();
            *fresh_host.camera_mut() = cam.clone();
            assert_eq!(img1.pixels, render(&mut fresh_host, &mut fresh).pixels);
        }

        // Stage 2: Enable backface culling + clip plane lazily.
        layer.set_backface_culling(true);
        host.camera_mut().set_clip_planes(&[plane]);
        let img2 = render(&mut host, &mut layer);
        assert_ne!(img1.pixels, img2.pixels);
        {
            let mut fresh = build_scene(gpu_cull);
            fresh.set_environment(env_shadows);
            fresh.set_backface_culling(true);
            let mut fresh_host = ViewportHost::new(&device, cfg).unwrap();
            *fresh_host.camera_mut() = cam.clone();
            fresh_host.camera_mut().set_clip_planes(&[plane]);
            assert_eq!(img2.pixels, render(&mut fresh_host, &mut fresh).pixels);
        }

        // Stage 3: Clipped GPU picking lazily compiles clipped pick pipelines (uniform + varying).
        let clipped_hits = host
            .pick_rect_blocking(&device, &queue, &(), &mut [&mut layer], [0, 0, 160, 160])
            .unwrap();
        let clipped_objs: std::collections::HashSet<u32> =
            clipped_hits.iter().map(|h| h.id.object).collect();
        assert!(
            clipped_objs.contains(&1)
                && clipped_objs.contains(&2)
                && clipped_objs.contains(&3)
                && !clipped_objs.contains(&4),
            "gpu_cull={gpu_cull}: clipped PBR pick mismatch: got {clipped_objs:?}"
        );

        // Stage 4: Disable clip planes and verify unclipped uniform & varying GPU picking.
        host.camera_mut().set_clip_planes(&[]);
        let img4 = render(&mut host, &mut layer);
        {
            let mut fresh = build_scene(gpu_cull);
            fresh.set_environment(env_shadows);
            fresh.set_backface_culling(true);
            let mut fresh_host = ViewportHost::new(&device, cfg).unwrap();
            *fresh_host.camera_mut() = cam.clone();
            assert_eq!(img4.pixels, render(&mut fresh_host, &mut fresh).pixels);
        }
        let unclipped_hits = host
            .pick_rect_blocking(&device, &queue, &(), &mut [&mut layer], [0, 0, 160, 160])
            .unwrap();
        let unclipped_objs: std::collections::HashSet<u32> =
            unclipped_hits.iter().map(|h| h.id.object).collect();
        assert!(
            unclipped_objs.contains(&1)
                && unclipped_objs.contains(&2)
                && unclipped_objs.contains(&3)
                && unclipped_objs.contains(&4),
            "gpu_cull={gpu_cull}: unclipped PBR pick mismatch: got {unclipped_objs:?}"
        );
    }
}

#[test]
fn pbr_gpu_cull_activates_on_four_storage_buffer_downlevel_device() {
    let Some(adapter) = headless_adapter() else {
        return;
    };
    if !adapter
        .features()
        .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
        || adapter.get_info().backend == wgpu::Backend::Gl
        || adapter.limits().max_storage_buffers_per_shader_stage < 4
    {
        return;
    }
    let mut limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
    limits.max_storage_buffers_per_shader_stage = 4;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-pbr 4-ssbo gpu cull test"),
        required_features: wgpu::Features::MULTI_DRAW_INDIRECT_COUNT,
        required_limits: limits,
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("advertised device configuration");
    assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 4);

    let mut layer = PbrScene3DLayer::new(7);
    let mat = layer.insert_material(PbrMaterial::metallic_roughness(
        [0.7, 0.75, 0.85, 1.0],
        0.2,
        0.5,
    ));
    for i in 0..600u32 {
        let mut mesh = PbrMesh::at_origin(Vec3::new(
            (i % 25) as f64 * 1.5 - 18.0,
            (i / 25) as f64 * 1.5,
            0.0,
        ))
        .with_material(mat);
        mesh.push_box(
            Vec3::new(-0.4, -0.4, -0.4),
            Vec3::new(0.4, 0.4, 0.4),
            PickId::new(7, i + 1, 0),
        );
        layer.insert_mesh(mesh);
    }
    let mut host = ViewportHost::new_with_adapter(
        &device,
        &adapter,
        ViewportConfig {
            initial_px: [96, 96],
            msaa_samples: 1,
            upload_budget: UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    *host.camera_mut() = Camera::perspective_3d(
        Vec3::new(0.0, -24.0, 8.0),
        Vec3::new(0.0, 14.0, 0.0),
        Vec3::Z,
        55.0_f64.to_radians(),
        0.05,
    );
    for _ in 0..3 {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [&mut layer]);
        queue.submit([enc.finish()]);
    }
    assert!(
        ViewportLayer::<()>::uses_gpu_culling(&layer, host.viewport_id()),
        "PbrScene3DLayer GPU culling must activate on max_storage_buffers_per_shader_stage == 4"
    );
}

/// A square that faces +Z, with a second one `depth` behind it if `depth` is not zero.
fn facing_piece(
    material: iletki_pbr::PbrMaterialId,
    center: Vec3,
    half: f32,
    color: [u8; 4],
    depth: f32,
) -> PbrMesh {
    let mut mesh = PbrMesh::at_origin(center).with_material(material);
    let planes: &[f32] = if depth == 0.0 { &[0.0] } else { &[0.0, -depth] };
    for (first, &z) in (0u32..).step_by(4).zip(planes) {
        for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            mesh.push_vertex(
                PbrVertex {
                    position: [x * half, y * half, z],
                    normal: [0.0, 0.0, 1.0],
                    color,
                    ..PbrVertex::default()
                },
                PickId::NONE,
            );
        }
        mesh.indices
            .extend([0, 1, 2, 0, 2, 3].map(|corner| first + corner));
    }
    mesh
}

/// Compares the scene with and without GPU culling while three cameras alternate.
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
#[track_caller]
fn assert_culling_keeps_the_image(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    build_scene: impl Fn(bool) -> PbrScene3DLayer,
) {
    let mut culled = build_scene(true);
    let mut reference = build_scene(false);
    for msaa_samples in [1, 4] {
        let cfg = ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples,
            upload_budget: UploadBudget::UNLIMITED,
            initial_px: [320, 320],
            ..ViewportConfig::default()
        };
        let mut culled_host = ViewportHost::new(device, cfg).unwrap();
        let mut reference_host = ViewportHost::new(device, cfg).unwrap();
        let render = |host: &mut ViewportHost, layer: &mut PbrScene3DLayer| {
            let mut enc = device.create_command_encoder(&Default::default());
            host.render_to_texture(device, queue, &mut enc, &(), &mut [layer]);
            queue.submit([enc.finish()]);
            host.readback_rgba_blocking(device, queue).unwrap()
        };
        for frame in 0..12 {
            let x = [-1.6, 1.6, 0.0][frame % 3];
            let eye = Vec3::new(x, 0.1, 9.0);
            let camera =
                Camera::perspective_3d(eye, eye - Vec3::Z, Vec3::Y, 45.0_f64.to_radians(), 0.1);
            *culled_host.camera_mut() = camera.clone();
            *reference_host.camera_mut() = camera;
            let expected = render(&mut reference_host, &mut reference);
            let actual = render(&mut culled_host, &mut culled);
            if iletki_wgpu::cull::supports_indirect_count_cull(device, 4) {
                assert!(ViewportLayer::<()>::uses_gpu_culling(
                    &culled,
                    culled_host.id()
                ));
            }
            assert_shadow_image(
                &expected,
                &actual,
                &format!("msaa {msaa_samples} frame {frame}"),
            );
        }
    }
}

/// At equal depth the last draw shows, so culling must not change the order of the draws: not
/// between the items of a phase, and not for items that come into view and draw in phase 2.
#[test]
fn coplanar_items_keep_their_order_under_gpu_culling() {
    let Some((device, queue)) = create_headless_device_with_mdi(true) else {
        return;
    };
    let build_scene = |gpu_cull: bool| {
        let mut layer = PbrScene3DLayer::new(3);
        layer.set_gpu_culling_enabled(gpu_cull);
        let first = layer.insert_material(PbrMaterial::metallic_roughness([1.0; 4], 0.0, 0.9));
        let last = layer.insert_material(PbrMaterial::metallic_roughness([1.0; 4], 0.0, 0.8));
        // Two overlapping layers of small tiles, all at one depth for a camera that looks down.
        for i in 0..1_152_u32 {
            let (x, y) = (f64::from(i % 24), f64::from((i / 24) % 24));
            let shift = f64::from(i / 576) * 0.11;
            let center = Vec3::new(x * 0.25 - 2.9 + shift, y * 0.25 - 2.9 + shift, 0.0);
            let shade = (i.wrapping_mul(97) % 200) as u8;
            let color = [shade + 55, 255 - shade, (i % 7) as u8 * 30, 255];
            layer.insert_mesh(facing_piece(first, center, 0.12, color, 0.0));
        }
        // Larger tiles that draw later and so cover the small ones.
        for (x, y) in [
            (-2.0, -1.5),
            (-2.0, 1.5),
            (0.0, 0.0),
            (2.0, -1.5),
            (2.0, 1.5),
        ] {
            layer.insert_mesh(facing_piece(
                last,
                Vec3::new(x, y, 0.0),
                0.7,
                [240, 40, 40, 255],
                0.0,
            ));
        }
        // Hides other tiles from every camera.
        layer.insert_mesh(facing_piece(
            last,
            Vec3::new(0.0, 0.0, 4.0),
            1.1,
            [90, 90, 90, 255],
            0.0,
        ));
        layer
    };
    assert_culling_keeps_the_image(&device, &queue, build_scene);
}

/// Pieces of different thickness, material and closed state share one front plane. Their centers
/// lie at different depths, so an order by distance would show other pieces than the upload order.
#[test]
fn pieces_of_different_thickness_keep_their_order_where_their_fronts_meet() {
    let Some((device, queue)) = create_headless_device_with_mdi(true) else {
        return;
    };
    let build_scene = |gpu_cull: bool| {
        let mut layer = PbrScene3DLayer::new(3);
        layer.set_gpu_culling_enabled(gpu_cull);
        let materials = [0.7, 0.8, 0.9].map(|roughness| {
            layer.insert_material(PbrMaterial::metallic_roughness([1.0; 4], 0.0, roughness))
        });
        // Three overlapping sheets.
        for i in 0..1_728_u32 {
            let (x, y) = (f64::from(i % 24), f64::from((i / 24) % 24));
            let shift = f64::from(i / 576) * 0.07;
            let center = Vec3::new(x * 0.25 - 2.9 + shift, y * 0.25 - 2.9 + shift, 0.0);
            let color = [
                (i * 97 % 251) as u8,
                (i * 31 % 241) as u8,
                (i * 57 % 239) as u8,
                255,
            ];
            let depth = if i % 2 == 0 {
                0.0
            } else {
                (i % 5) as f32 + 1.0
            };
            for (k, &material) in (0..).zip(&materials) {
                if i * 7 % 3 == k {
                    let mut piece = facing_piece(material, center, 0.15, color, depth);
                    piece.closed_solid = i % 4 == 0;
                    layer.insert_mesh(piece);
                }
            }
        }
        layer
    };
    assert_culling_keeps_the_image(&device, &queue, build_scene);
}
