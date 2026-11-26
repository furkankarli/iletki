//! Headless multi-backend GPU integration tests for `iletki-pbr`:
//! - Cook-Torrance GGX Metallic-Roughness shading, checkerboard baseColor texture, and UTM 661 km precision
//! - Procedural IBL presets (`Studio`, `OutdoorSky`, `Warehouse`) and `AgX` / `Aces` / `PbrNeutral` / `Linear` tone mapping
//! - Opt-in 3-cascade camera-relative Directional CSM shadows (`PreScene` pass hook) at UTM coordinates
//! - 6 section clip planes, 64-bit GPU picking, and `PbrPlugin` high-level `Viewport` registration

#![cfg(not(target_arch = "wasm32"))]

use iletki_core::{Camera, PickId, Plane, UploadBudget, Vec2, Vec3};
use iletki_pbr::{
    DirectionalLight, EnvironmentPreset, PbrEnvironment, PbrMaterial, PbrMesh, PbrPlugin,
    PbrScene3DLayer, PbrTexture, ShadowConfig, ToneMap,
};
use iletki_wgpu::{PassHookMask, Viewport, ViewportConfig, ViewportHost, ViewportLayer, wgpu};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut boxed: Pin<Box<F>> = Box::pin(fut);
    loop {
        match boxed.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn create_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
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
    })
    .ok()?;
    let required_features = adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8;
    block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-pbr test device"),
        required_features,
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()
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
