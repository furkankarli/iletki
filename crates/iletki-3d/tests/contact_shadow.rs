//! Contact shadow tests: directional darkening along `SceneLighting::key_direction`, monotonic
//! strength and step count, GTAO coexistence, orthographic views, hostile inputs, OpenGL no-op
//! degradation and pick preservation.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{
    ContactShadowConfig, GtaoConfig, Mesh3D, Scene3DLayer, SceneLighting, SectionCapConfig,
};
use iletki_core::{Camera, PickId, Plane, UploadBudget, Vec3, ViewportMode};
use iletki_wgpu::{RgbaImage, ViewportConfig, ViewportHost, ViewportLayer, wgpu};
use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;
use std::task::{Context, Poll, Waker};

const BG_COLOR: [f64; 4] = [0.22, 0.28, 0.36, 1.0];
const WIDTH: u32 = 160;
const HEIGHT: u32 = 120;

static DEVICE_INIT_LOCK: Mutex<()> = Mutex::new(());

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut boxed: Pin<Box<F>> = Box::pin(future);
    loop {
        match boxed.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn gpu_device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let _guard = DEVICE_INIT_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .or_else(|_| {
        block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
    })
    .ok();
    let expected_backend = std::env::var("ILETKI_EXPECT_BACKEND").ok();
    let Some(adapter) = adapter else {
        assert!(
            expected_backend.is_none(),
            "ILETKI_EXPECT_BACKEND={expected_backend:?} was set, but no wgpu adapter was available"
        );
        return None;
    };
    if let Some(expected) = expected_backend.as_deref() {
        let actual = adapter.get_info().backend.to_str();
        assert!(
            actual.eq_ignore_ascii_case(expected),
            "expected wgpu backend {expected:?}, got {actual:?} ({:?})",
            adapter.get_info().name
        );
    }
    let wanted = wgpu::Features::DEPTH32FLOAT_STENCIL8
        | wgpu::Features::CLIP_DISTANCES
        | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d contact_shadow test"),
        required_features: adapter.features() & wanted,
        required_limits:
            wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
        ..Default::default()
    }))
    .ok()?;
    Some((adapter, device, queue))
}

fn depth_sampleable(adapter: &wgpu::Adapter) -> bool {
    adapter.get_info().backend != wgpu::Backend::Gl
}

fn make_host(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    msaa: u32,
    camera: Camera,
) -> ViewportHost {
    let mut host = ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: msaa,
            clear_color: BG_COLOR,
            mode: ViewportMode::Continuous,
            initial_px: [WIDTH, HEIGHT],
            upload_budget: UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    *host.camera_mut() = camera;
    host
}

fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    scene: &mut Scene3DLayer,
) -> RgbaImage {
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let mut layers: [&mut dyn ViewportLayer<()>; 1] = [scene];
    host.render_to_texture(device, queue, &mut enc, &(), &mut layers);
    queue.submit([enc.finish()]);
    host.readback_rgba_blocking(device, queue).unwrap()
}

fn box_on_floor_scene() -> Scene3DLayer {
    let mut scene = Scene3DLayer::new(1);
    let mut floor = Mesh3D::at_origin(Vec3::ZERO);
    floor.push_box(
        Vec3::new(-3.0, -2.5, -0.15),
        Vec3::new(3.0, 2.5, 0.0),
        [210, 210, 210, 255],
        PickId::new(1, 1, 0),
        true,
    );
    scene.insert(floor);

    let mut pillar = Mesh3D::at_origin(Vec3::ZERO);
    pillar.push_box(
        Vec3::new(-0.45, -0.45, 0.0),
        Vec3::new(0.45, 0.45, 1.4),
        [195, 140, 100, 255],
        PickId::new(1, 2, 0),
        true,
    );
    scene.insert(pillar);
    scene
}

fn total_darkening_in_x_range(
    plain: &RgbaImage,
    shadowed: &RgbaImage,
    x_start: u32,
    x_end: u32,
) -> u64 {
    let mut sum = 0u64;
    for y in 0..plain.height {
        for x in x_start..x_end {
            let i = ((y * plain.width + x) * 4) as usize;
            let p_luma = u32::from(plain.pixels[i])
                + u32::from(plain.pixels[i + 1])
                + u32::from(plain.pixels[i + 2]);
            let s_luma = u32::from(shadowed.pixels[i])
                + u32::from(shadowed.pixels[i + 1])
                + u32::from(shadowed.pixels[i + 2]);
            sum += u64::from(p_luma.saturating_sub(s_luma));
        }
    }
    sum
}

#[test]
fn contact_shadows_follow_key_light_preserve_background_and_picks_and_degrade_on_opengl() {
    let Some((adapter, device, queue)) = gpu_device() else {
        return;
    };
    let cam = Camera::perspective_3d(
        Vec3::new(0.0, -4.6, 2.8),
        Vec3::new(0.0, 0.0, 0.4),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );

    for msaa in [1u32, 4] {
        let mut host = make_host(&adapter, &device, msaa, cam.clone());
        let mut scene = box_on_floor_scene();

        // Key light from +X -> contact shadow falls on the -X (left) side of the pillar.
        let mut light_right = SceneLighting::DEFAULT;
        light_right.key_direction = [1.0, 0.0, 0.45];
        scene.set_lighting(light_right);

        let plain = render(&device, &queue, &mut host, &mut scene);
        let plain_picks: Vec<u64> = host
            .pick_rect_blocking(
                &device,
                &queue,
                &(),
                &mut [&mut scene],
                [0, 0, WIDTH, HEIGHT],
            )
            .unwrap()
            .into_iter()
            .map(|h| h.id.to_u64())
            .collect();

        let cfg = ContactShadowConfig::new(1.2)
            .strength(0.7)
            .steps(16)
            .thickness(0.8)
            .bias(0.005);
        scene.set_contact_shadows(Some(cfg));
        let shadowed_left = render(&device, &queue, &mut host, &mut scene);

        if !depth_sampleable(&adapter) {
            assert_eq!(
                plain.pixels, shadowed_left.pixels,
                "msaa={msaa}: OpenGL without sampleable depth must degrade contact shadows cleanly to a no-op"
            );
            continue;
        }

        // Top background row must remain bit-exact untouched.
        let top_row_bytes = (WIDTH * 4) as usize;
        assert_eq!(
            &plain.pixels[..top_row_bytes],
            &shadowed_left.pixels[..top_row_bytes],
            "msaa={msaa}: background pixels must never be modified by contact shadows"
        );

        let left_dark = total_darkening_in_x_range(&plain, &shadowed_left, 0, WIDTH / 2);
        let right_dark = total_darkening_in_x_range(&plain, &shadowed_left, WIDTH / 2, WIDTH);
        assert!(
            left_dark > 3000 && left_dark > right_dark * 2,
            "msaa={msaa}: +X key light must cast contact shadow mainly to the left (left={left_dark}, right={right_dark})"
        );

        // Flipping key light to -X moves the contact shadow to the +X (right) side.
        let mut light_left = light_right;
        light_left.key_direction = [-1.0, 0.0, 0.45];
        scene.set_lighting(light_left);
        scene.set_contact_shadows(None);
        let plain_flipped = render(&device, &queue, &mut host, &mut scene);
        scene.set_contact_shadows(Some(cfg));
        let shadowed_right = render(&device, &queue, &mut host, &mut scene);
        let left_dark_f = total_darkening_in_x_range(&plain_flipped, &shadowed_right, 0, WIDTH / 2);
        let right_dark_f =
            total_darkening_in_x_range(&plain_flipped, &shadowed_right, WIDTH / 2, WIDTH);
        assert!(
            right_dark_f > 3000 && right_dark_f > left_dark_f * 2,
            "msaa={msaa}: -X key light must cast contact shadow mainly to the right (left={left_dark_f}, right={right_dark_f})"
        );

        // Picks must be unchanged.
        scene.set_lighting(light_right);
        let shadow_picks: Vec<u64> = host
            .pick_rect_blocking(
                &device,
                &queue,
                &(),
                &mut [&mut scene],
                [0, 0, WIDTH, HEIGHT],
            )
            .unwrap()
            .into_iter()
            .map(|h| h.id.to_u64())
            .collect();
        assert_eq!(plain_picks, shadow_picks, "msaa={msaa}: picks changed");

        // Disabling contact shadows restores default pixels bit-for-bit.
        scene.set_contact_shadows(None);
        let restored = render(&device, &queue, &mut host, &mut scene);
        assert_eq!(plain.pixels, restored.pixels);
    }
}

#[test]
fn contact_shadows_are_monotonic_coexist_with_gtao_and_handle_ortho_and_hostile_inputs() {
    let Some((adapter, device, queue)) = gpu_device() else {
        return;
    };
    let cam = Camera::perspective_3d(
        Vec3::new(0.0, -4.6, 2.8),
        Vec3::new(0.0, 0.0, 0.4),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    let mut host = make_host(&adapter, &device, 1, cam);
    let mut scene = box_on_floor_scene();
    let mut light = SceneLighting::DEFAULT;
    light.key_direction = [1.0, 0.0, 0.45];
    scene.set_lighting(light);

    let plain = render(&device, &queue, &mut host, &mut scene);

    if depth_sampleable(&adapter) {
        // Strength monotonicity: 0.0 -> 0.3 -> 0.8.
        scene.set_contact_shadows(Some(
            ContactShadowConfig::new(1.2)
                .strength(0.0)
                .steps(12)
                .thickness(0.8),
        ));
        let s0 = render(&device, &queue, &mut host, &mut scene);
        assert_eq!(plain.pixels, s0.pixels);

        scene.set_contact_shadows(Some(
            ContactShadowConfig::new(1.2)
                .strength(0.3)
                .steps(12)
                .thickness(0.8),
        ));
        let s_low = render(&device, &queue, &mut host, &mut scene);
        let d_low = total_darkening_in_x_range(&plain, &s_low, 0, WIDTH);

        scene.set_contact_shadows(Some(
            ContactShadowConfig::new(1.2)
                .strength(0.8)
                .steps(12)
                .thickness(0.8),
        ));
        let s_high = render(&device, &queue, &mut host, &mut scene);
        let d_high = total_darkening_in_x_range(&plain, &s_high, 0, WIDTH);
        assert!(
            d_high > d_low && d_low > 500,
            "higher strength must darken more (low={d_low}, high={d_high})"
        );

        // Step-count monotonicity: 16 steps visits a strict superset of 4 steps' samples.
        scene.set_contact_shadows(Some(
            ContactShadowConfig::new(1.2)
                .strength(0.7)
                .steps(4)
                .thickness(0.8),
        ));
        let st4 = render(&device, &queue, &mut host, &mut scene);
        let d4 = total_darkening_in_x_range(&plain, &st4, 0, WIDTH);

        scene.set_contact_shadows(Some(
            ContactShadowConfig::new(1.2)
                .strength(0.7)
                .steps(16)
                .thickness(0.8),
        ));
        let st16 = render(&device, &queue, &mut host, &mut scene);
        let d16 = total_darkening_in_x_range(&plain, &st16, 0, WIDTH);
        assert!(
            d16 >= d4 && d4 > 500,
            "16 steps ({d16}) must darken at least as much as 4 steps ({d4})"
        );

        // Coexistence with GTAO: GTAO + contact shadows darkens beyond GTAO alone.
        scene.set_contact_shadows(None);
        scene.set_gtao(GtaoConfig::enabled());
        let gtao_only = render(&device, &queue, &mut host, &mut scene);
        scene.set_contact_shadows(Some(
            ContactShadowConfig::new(1.2)
                .strength(0.7)
                .steps(12)
                .thickness(0.8),
        ));
        let gtao_plus_cs = render(&device, &queue, &mut host, &mut scene);
        let extra = total_darkening_in_x_range(&gtao_only, &gtao_plus_cs, 0, WIDTH);
        assert!(
            extra > 2000,
            "contact shadows must multiply cleanly on top of GTAO (extra={extra})"
        );
        scene.set_gtao(GtaoConfig::default());

        // Orthographic 3D camera with negative near plane.
        let ortho = Camera::ortho_3d(
            Vec3::new(0.0, -5.0, 3.2),
            Vec3::new(0.0, 0.0, 0.4),
            Vec3::Z,
            4.5,
            -20.0,
            30.0,
        );
        *host.camera_mut() = ortho;
        scene.set_contact_shadows(None);
        let ortho_plain = render(&device, &queue, &mut host, &mut scene);
        scene.set_contact_shadows(Some(
            ContactShadowConfig::new(1.2)
                .strength(0.7)
                .steps(12)
                .thickness(0.8),
        ));
        let ortho_cs = render(&device, &queue, &mut host, &mut scene);
        let ortho_dark = total_darkening_in_x_range(&ortho_plain, &ortho_cs, 0, WIDTH / 2);
        assert!(
            ortho_dark > 2000,
            "orthographic contact shadows must darken shadow-side floor (dark={ortho_dark})"
        );
    }

    // Hostile parameters must sanitize cleanly on every backend (including OpenGL).
    scene.set_contact_shadows(Some(
        ContactShadowConfig::new(f32::NAN)
            .strength(f32::INFINITY)
            .steps(0)
            .thickness(-5.0)
            .bias(f32::NEG_INFINITY),
    ));
    let _ = render(&device, &queue, &mut host, &mut scene);
}

#[test]
fn contact_shadows_rebind_after_resize_and_stencil_upgrade() {
    let Some((adapter, device, queue)) = gpu_device() else {
        return;
    };
    if !depth_sampleable(&adapter) {
        return;
    }

    let cam = Camera::perspective_3d(
        Vec3::new(0.0, -4.6, 2.8),
        Vec3::new(0.0, 0.0, 0.4),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    let mut host = make_host(&adapter, &device, 4, cam);
    let mut scene = box_on_floor_scene();
    let mut light_right = SceneLighting::DEFAULT;
    light_right.key_direction = [1.0, 0.0, 0.45];
    scene.set_lighting(light_right);

    let cfg = ContactShadowConfig::new(1.2)
        .strength(0.75)
        .steps(16)
        .thickness(0.8)
        .bias(0.005);
    scene.set_contact_shadows(Some(cfg));
    let gen0 = host.target_generation();
    let _initial = render(&device, &queue, &mut host, &mut scene);

    // Resize across a 256 px block boundary so ViewportTargets reallocates depth_sample_view in-place.
    let big_w = 320u32;
    let big_h = 280u32;
    host.resize(&device, [big_w, big_h], 1.0);
    assert!(
        host.target_generation() > gen0,
        "resizing past 256 px must increment target_generation"
    );
    let gen1 = host.target_generation();

    let resized_cs = render(&device, &queue, &mut host, &mut scene);
    scene.set_contact_shadows(None);
    let resized_plain = render(&device, &queue, &mut host, &mut scene);
    let resized_dark = total_darkening_in_x_range(&resized_plain, &resized_cs, 0, big_w / 2);
    assert!(
        resized_dark > 5_000,
        "contact shadows must rebind to resized depth view (dark={resized_dark})"
    );

    // Upgrade depth target from Depth32Float to Depth32FloatStencil8 via an active section cap.
    scene.set_contact_shadows(Some(cfg));
    scene.set_section_caps(SectionCapConfig::solid([0.82, 0.55, 0.43, 1.0]));
    // Plane far behind the scene so nothing is clipped, while still triggering the stencil upgrade.
    host.camera_mut()
        .set_clip_planes(&[Plane::from_normal_point(Vec3::Z, Vec3::new(0.0, 0.0, -5.0)).unwrap()]);
    let stencil_cs = render(&device, &queue, &mut host, &mut scene);
    assert!(
        host.target_generation() > gen1,
        "enabling section caps must increment target_generation on stencil upgrade"
    );
    scene.set_contact_shadows(None);
    let stencil_plain = render(&device, &queue, &mut host, &mut scene);
    let stencil_dark = total_darkening_in_x_range(&stencil_plain, &stencil_cs, 0, big_w / 2);
    assert!(
        stencil_dark > 5_000,
        "contact shadows must rebind after Depth32FloatStencil8 upgrade (dark={stencil_dark})"
    );
}
