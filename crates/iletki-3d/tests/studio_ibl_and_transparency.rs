//! Headless GPU integration tests for opt-in procedural studio IBL + tone mapping
//! (`StudioIblConfig`, `EnvironmentPreset`, `ToneMap`) and `TransparencyMode::{SortedAlpha, Wboit}`
//! in `Scene3DLayer`.

#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{
    ChunkOptions, EnvironmentPreset, GtaoConfig, Material3D, Mesh3D, Scene3DLayer, StudioIblConfig,
    ToneMap, TransparencyMode, Vertex3D,
};
use iletki_core::{Camera, PickId, Plane, RigidTransform3, UploadBudget, Vec3};
use iletki_wgpu::{RgbaImage, ViewportConfig, ViewportHost, wgpu};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut boxed: Pin<Box<F>> = Box::pin(fut);
    loop {
        if let Poll::Ready(v) = boxed.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

static DEVICE_INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn request_device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let _guard = DEVICE_INIT_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..wgpu::RequestAdapterOptions::default()
    };
    let adapter = block_on(instance.request_adapter(&options))
        .or_else(|_| {
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                force_fallback_adapter: true,
                ..options
            }))
        })
        .ok()?;
    let wanted = wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d studio ibl and transparency test device"),
        required_features: adapter.features() & wanted,
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()?;
    Some((adapter, device, queue))
}

fn make_host(
    device: &wgpu::Device,
    adapter: &wgpu::Adapter,
    px: u32,
    msaa: u32,
    format: wgpu::TextureFormat,
) -> ViewportHost {
    ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            initial_px: [px, px],
            msaa_samples: msaa,
            color_format: format,
            clear_color: [0.02, 0.02, 0.03, 1.0],
            upload_budget: UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap()
}

fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    scene: &mut Scene3DLayer,
) -> RgbaImage {
    for _ in 0..2 {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(device, queue, &mut enc, &(), &mut [scene]);
        queue.submit([enc.finish()]);
    }
    host.readback_rgba_blocking(device, queue).unwrap()
}

fn make_quad_y(half_x: f32, half_z: f32, color: [u8; 4], pick: PickId) -> Mesh3D {
    let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
    let n = [0.0, -1.0, 0.0];
    let p0 = [-half_x, 0.0, -half_z];
    let p1 = [half_x, 0.0, -half_z];
    let p2 = [half_x, 0.0, half_z];
    let p3 = [-half_x, 0.0, half_z];
    for pos in [p0, p1, p2, p0, p2, p3] {
        mesh.vertices.push(Vertex3D::new(pos, n, color));
        mesh.pick_ids.push(pick.to_rg32u());
        mesh.local_bounds.include(Vec3::new(
            f64::from(pos[0]),
            f64::from(pos[1]),
            f64::from(pos[2]),
        ));
    }
    mesh
}

fn make_box(half: f64, color: [u8; 4], pick: PickId) -> Mesh3D {
    let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
    mesh.push_box(
        Vec3::new(-half, -half, -half),
        Vec3::new(half, half, half),
        color,
        pick,
        false,
    );
    mesh.closed_solid = true;
    mesh
}

#[test]
fn studio_ibl_is_zero_diff_when_disabled_and_enhances_metals_and_tonemaps() {
    let Some((adapter, device, queue)) = request_device() else {
        return;
    };
    let mut scene = Scene3DLayer::new(1);
    let left_id = scene.insert(make_box(0.75, [215, 220, 228, 255], PickId::new(1, 1, 0)));
    scene.set_transform(
        left_id,
        RigidTransform3::from_translation(Vec3::new(-1.2, 0.0, 0.0)),
    );
    let right_id = scene.insert(make_box(0.75, [220, 80, 60, 255], PickId::new(1, 2, 0)));
    scene.set_transform(
        right_id,
        RigidTransform3::from_translation(Vec3::new(1.2, 0.0, 0.0)),
    );

    let metal_mat = scene.insert_material(Material3D {
        metallic: 0.95,
        roughness: 0.14,
        ..Material3D::DEFAULT
    });
    let matte_mat = scene.insert_material(Material3D {
        metallic: 0.0,
        roughness: 0.85,
        ..Material3D::DEFAULT
    });
    scene.set_chunk_material(left_id, metal_mat);
    scene.set_chunk_material(right_id, matte_mat);

    let cam = Camera::perspective_3d(
        Vec3::new(0.0, -5.5, 3.2),
        Vec3::ZERO,
        Vec3::Z,
        40.0_f64.to_radians(),
        0.1,
    );
    let mut host = make_host(&device, &adapter, 160, 1, wgpu::TextureFormat::Rgba8Unorm);
    host.set_camera(cam.clone());

    // 1. Default (`None`) vs explicit `StudioIblConfig::DISABLED` must be bit-for-bit identical.
    let img_none = render(&device, &queue, &mut host, &mut scene);
    scene.set_studio_ibl(Some(StudioIblConfig::DISABLED));
    assert_eq!(scene.studio_ibl(), None);
    let img_disabled = render(&device, &queue, &mut host, &mut scene);
    assert_eq!(
        img_none.pixels, img_disabled.pixels,
        "disabled StudioIblConfig must stay bit-exact with default fixed shading"
    );

    // 2. Enabling Studio IBL + PBR Neutral visibly shifts metallic reflections and keeps hues clean.
    scene.set_studio_ibl(Some(
        StudioIblConfig::new()
            .preset(EnvironmentPreset::Studio)
            .tone_map(ToneMap::PbrNeutral)
            .intensity(1.0)
            .exposure(1.0),
    ));
    let img_studio = render(&device, &queue, &mut host, &mut scene);
    assert_ne!(
        img_none.pixels, img_studio.pixels,
        "enabled StudioIblConfig must visibly change shading"
    );

    // Metallic box (left side) must be well-lit from studio dome reflections (not black).
    let metal_px = img_studio.pixel(48, 80).unwrap();
    let metal_lum = u32::from(metal_px[0]) + u32::from(metal_px[1]) + u32::from(metal_px[2]);
    assert!(
        metal_lum > 180,
        "metallic box under Studio IBL must receive bright environment reflections (px={metal_px:?})"
    );
    // Matte red dielectric box (right side) preserves saturated red hue under PBR Neutral.
    let red_px = img_studio.pixel(112, 80).unwrap();
    assert!(
        red_px[0] > red_px[1].saturating_add(40) && red_px[0] > red_px[2].saturating_add(40),
        "matte red box under PBR Neutral must keep saturated red hue (px={red_px:?})"
    );

    // 3. Switching tone map (AgX / Aces / Linear) and presets (OutdoorSky / Warehouse / Custom)
    //    plus hostile NaN inputs works cleanly on sRGB targets too.
    let mut host_srgb = make_host(
        &device,
        &adapter,
        160,
        4,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    host_srgb.set_camera(cam);
    for (preset, tm) in [
        (EnvironmentPreset::OutdoorSky, ToneMap::AgX),
        (EnvironmentPreset::Warehouse, ToneMap::Aces),
        (
            EnvironmentPreset::Custom {
                zenith: [f32::NAN, 0.8, 1.2],
                horizon: [0.6, 0.6, 0.6],
                ground: [-1.0, 0.2, 0.2],
            },
            ToneMap::Linear,
        ),
    ] {
        scene.set_studio_ibl(Some(
            StudioIblConfig::new()
                .preset(preset)
                .tone_map(tm)
                .intensity(f32::NAN)
                .exposure(f32::INFINITY),
        ));
        let img = render(&device, &queue, &mut host_srgb, &mut scene);
        let px = img.pixel(112, 80).unwrap();
        assert!(
            px[0] > 30,
            "sanitized StudioIblConfig ({preset:?}, {tm:?}) must render cleanly (px={px:?})"
        );
    }
}

#[test]
fn sorted_alpha_sorts_back_to_front_disables_depth_write_and_toggles_with_wboit() {
    let Some((adapter, device, queue)) = request_device() else {
        return;
    };
    let mut scene = Scene3DLayer::new(1);
    assert_eq!(scene.transparency_mode(), TransparencyMode::SortedAlpha);

    // Insert NEARER red pane FIRST (y = -1.0), FARTHER blue pane SECOND (y = +1.0),
    // and an OPAQUE green box behind both (y = +3.0).
    let red_proto = scene.register_prototype(make_quad_y(
        1.4,
        1.4,
        [235, 35, 35, 145],
        PickId::new(1, 10, 0),
    ));
    let blue_proto = scene.register_prototype(make_quad_y(
        1.4,
        1.4,
        [35, 65, 235, 145],
        PickId::new(1, 20, 0),
    ));
    let red_id = scene
        .insert_instance(
            red_proto,
            RigidTransform3::from_translation(Vec3::new(0.0, -1.0, 0.0)),
            ChunkOptions::new(),
        )
        .unwrap();
    let blue_id = scene
        .insert_instance(
            blue_proto,
            RigidTransform3::from_translation(Vec3::new(0.0, 1.0, 0.0)),
            ChunkOptions::new(),
        )
        .unwrap();
    let opaque_bg = scene.insert(make_box(0.5, [40, 220, 50, 255], PickId::new(1, 30, 0)));
    scene.set_transform(
        opaque_bg,
        RigidTransform3::from_translation(Vec3::new(0.0, 3.0, 0.0)),
    );

    let mut host = make_host(&device, &adapter, 160, 4, wgpu::TextureFormat::Rgba8Unorm);
    scene.set_gtao(GtaoConfig::enabled());

    // View from -Y: red (-1) is nearer than blue (+1), opaque green (+3) is farthest.
    // SortedAlpha must draw blue first then red on top -> red channel dominates blue AND green
    // still shows through both panes (proving depth_write = false!).
    host.set_camera(Camera::perspective_3d(
        Vec3::new(0.0, -6.0, 0.0),
        Vec3::ZERO,
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    ));
    let front_img = render(&device, &queue, &mut host, &mut scene);
    let front_px = front_img.pixel(80, 80).unwrap();
    assert!(
        front_px[0] > front_px[2].saturating_add(30),
        "from -Y, nearer red pane must blend over farther blue pane despite insertion order (px={front_px:?})"
    );
    assert!(
        front_px[1] > 20,
        "opaque green box behind both panes must remain visible with depth_write=false (px={front_px:?})"
    );

    // Flip camera to +Y looking toward -Y (move green box out of the way so only blue & red overlap):
    // Now blue (+1) is nearer than red (-1) -> blue channel MUST dominate red!
    scene.set_visible(opaque_bg, false);
    host.set_camera(Camera::perspective_3d(
        Vec3::new(0.0, 6.0, 0.0),
        Vec3::ZERO,
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    ));
    let back_img = render(&device, &queue, &mut host, &mut scene);
    let back_px = back_img.pixel(80, 80).unwrap();
    assert!(
        back_px[2] > back_px[0].saturating_add(30),
        "from +Y, nearer blue pane must re-sort on top of farther red pane (px={back_px:?})"
    );

    // Section clip plane cuts the translucent panes cleanly, and marquee preview sees them.
    let mut clipped_cam = Camera::perspective_3d(
        Vec3::new(0.0, -6.0, 0.0),
        Vec3::ZERO,
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    clipped_cam.set_clip_planes(&[Plane::from_normal_point(Vec3::X, Vec3::ZERO).unwrap()]);
    host.set_camera(clipped_cam);
    let clipped_img = render(&device, &queue, &mut host, &mut scene);
    let left_clipped = clipped_img.pixel(35, 80).unwrap();
    let right_kept = clipped_img.pixel(125, 80).unwrap();
    assert!(
        right_kept[0] > left_clipped[0].saturating_add(40),
        "section clip plane must cut SortedAlpha panes (left={left_clipped:?}, right={right_kept:?})"
    );

    if host.supports_color_frame_selection(&device) {
        host.set_color_frame_selection_rect(Some([100, 60, 40, 40]));
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [&mut scene]);
        queue.submit([enc.finish()]);
        let mut pending = host.take_color_frame_selection_preview(&device).unwrap();
        let slots = loop {
            match pending.try_read() {
                std::task::Poll::Ready(s) => break s.unwrap(),
                std::task::Poll::Pending => {
                    let _ = device.poll(wgpu::PollType::Poll);
                    std::thread::yield_now();
                }
            }
        };
        host.set_color_frame_selection_rect(None);
        assert!(
            slots
                .iter()
                .any(|&s| matches!(scene.chunk_id_at_slot(s as usize), Some(id) if id == red_id || id == blue_id)),
            "SortedAlpha marquee preview must include translucent prototype chunks; got {slots:?}"
        );
    }

    // Toggling to Wboit and back to SortedAlpha renders cleanly without errors.
    scene.set_transparency_mode(TransparencyMode::Wboit);
    assert!(scene.oit_enabled());
    let wboit_img = render(&device, &queue, &mut host, &mut scene);
    let wboit_px = wboit_img.pixel(125, 80).unwrap();
    assert!(
        wboit_px[0] > 40,
        "WBOIT mode must render translucent panes cleanly (px={wboit_px:?})"
    );
    scene.set_transparency_mode(TransparencyMode::SortedAlpha);
    assert!(!scene.oit_enabled());
    let back_to_sorted = render(&device, &queue, &mut host, &mut scene);
    assert_eq!(back_to_sorted.pixel(125, 80), clipped_img.pixel(125, 80));
}
