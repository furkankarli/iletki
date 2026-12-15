//! Ground shadow tests: coverage darkening, blur spread, orbit caching, transform/visibility
//! updates, sections, Y-up planes, UTM `f64` precision, hostile inputs, and unchanged picks and
//! selection previews.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{GroundShadowConfig, Mesh3D, Scene3DLayer};
use iletki_core::{Camera, PickId, Plane, Quat, RigidTransform3, UploadBudget, Vec3, ViewportMode};
use iletki_wgpu::{PassHookStage, RgbaImage, ViewportConfig, ViewportHost, ViewportLayer, wgpu};
use std::collections::BTreeSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;
use std::task::{Context, Poll, Waker};

const BG_COLOR: [f64; 4] = [0.85, 0.85, 0.85, 1.0];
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
    gpu_device_with(false)
}

/// `full_limits` asks for the adapter's own limits, which the compute selection preview needs;
/// otherwise the device keeps WebGL2 limits so the tests cover the most restricted backend.
fn gpu_device_with(full_limits: bool) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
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
        label: Some("iletki-3d ground_shadow test"),
        required_features: adapter.features() & wanted,
        required_limits: if full_limits {
            adapter.limits()
        } else {
            wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits())
        },
        ..Default::default()
    }))
    .ok()?;
    Some((adapter, device, queue))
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

fn pixel(img: &RgbaImage, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * img.width + x) * 4) as usize;
    [
        img.pixels[i],
        img.pixels[i + 1],
        img.pixels[i + 2],
        img.pixels[i + 3],
    ]
}

fn darkened_bg_pixels(plain: &RgbaImage, shadowed: &RgbaImage) -> usize {
    let bg = (BG_COLOR[0] * 255.0).round() as i32;
    let mut count = 0usize;
    for (p, s) in plain
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(shadowed.pixels.as_chunks::<4>().0.iter())
    {
        let is_bg = (i32::from(p[0]) - bg).abs() <= 2
            && (i32::from(p[1]) - bg).abs() <= 2
            && (i32::from(p[2]) - bg).abs() <= 2;
        if is_bg && i32::from(s[0]) + 4 < i32::from(p[0]) {
            count += 1;
        }
    }
    count
}

fn floating_box_scene(origin: Vec3) -> (Scene3DLayer, iletki_3d::Chunk3DId) {
    let mut scene = Scene3DLayer::new(1);
    let mut mesh = Mesh3D::at_origin(origin);
    mesh.push_box(
        Vec3::new(-0.7, -0.7, 1.2),
        Vec3::new(0.7, 0.7, 2.2),
        [210, 120, 70, 255],
        PickId::new(1, 10, 0),
        true,
    );
    let id = scene.insert(mesh);
    (scene, id)
}

#[test]
fn ground_shadow_darkens_plane_with_blur_and_preserves_defaults_and_picks() {
    let Some((adapter, device, queue)) = gpu_device() else {
        return;
    };
    let cam = Camera::perspective_3d(
        Vec3::new(0.0, -5.2, 3.0),
        Vec3::new(0.0, 0.0, 0.6),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );

    for msaa in [1u32, 4] {
        let mut host = make_host(&adapter, &device, msaa, cam.clone());
        let (mut scene, id) = floating_box_scene(Vec3::ZERO);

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

        // Sharp ground shadow (blur_texels = 0).
        scene.set_ground_shadow(Some(
            GroundShadowConfig::new(0.0).opacity(0.6).blur_texels(0.0),
        ));
        let sharp = render(&device, &queue, &mut host, &mut scene);
        let sharp_dark = darkened_bg_pixels(&plain, &sharp);
        assert!(
            sharp_dark > 80,
            "msaa={msaa}: expected darkened shadow pixels beneath floating box, got {sharp_dark}"
        );
        // Far sky corner must remain pure background.
        assert_eq!(pixel(&plain, 2, 2), pixel(&sharp, 2, 2));

        // Blurred ground shadow spreads wider than the sharp mask.
        scene.set_ground_shadow(Some(
            GroundShadowConfig::new(0.0).opacity(0.6).blur_texels(8.0),
        ));
        let blurred = render(&device, &queue, &mut host, &mut scene);
        let blurred_dark = darkened_bg_pixels(&plain, &blurred);
        assert!(
            blurred_dark > sharp_dark,
            "msaa={msaa}: blurred shadow ({blurred_dark}) must spread wider than sharp ({sharp_dark})"
        );
        assert_eq!(pixel(&plain, 2, 2), pixel(&blurred, 2, 2));

        // Picks must be completely unchanged.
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

        // Selection MRT path (selection_id_attachment = true) must also render cleanly.
        scene.set_selected(id, true);
        let selected_img = render(&device, &queue, &mut host, &mut scene);
        assert!(
            darkened_bg_pixels(&plain, &selected_img) > 80,
            "msaa={msaa}: ground shadow missing when selection MRT is active"
        );
        scene.set_selected(id, false);

        // Turning ground shadow back off restores exact default output.
        scene.set_ground_shadow(None);
        let restored = render(&device, &queue, &mut host, &mut scene);
        assert_eq!(
            plain.pixels, restored.pixels,
            "msaa={msaa}: disabling ground shadow must restore default output bit-for-bit"
        );
    }
}

#[test]
fn ground_shadow_caches_across_orbits_and_tracks_transform_and_visibility() {
    let Some((adapter, device, queue)) = gpu_device() else {
        return;
    };
    let cam_a = Camera::perspective_3d(
        Vec3::new(0.0, -5.5, 3.2),
        Vec3::new(0.0, 0.0, 0.5),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    let cam_b = Camera::perspective_3d(
        Vec3::new(3.5, -4.2, 3.2),
        Vec3::new(0.0, 0.0, 0.5),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    let mut host = make_host(&adapter, &device, 1, cam_a.clone());
    let (mut scene, id) = floating_box_scene(Vec3::ZERO);
    let plain_a = render(&device, &queue, &mut host, &mut scene);

    scene.set_ground_shadow(Some(
        GroundShadowConfig::new(0.0).opacity(0.65).blur_texels(3.0),
    ));
    let before_move = render(&device, &queue, &mut host, &mut scene);
    assert!(darkened_bg_pixels(&plain_a, &before_move) > 80);

    // After Frame 1 rendered PreScene, the cached mask is clean.
    assert!(
        !ViewportLayer::<()>::pass_hooks(&scene, host.viewport_id())
            .contains(PassHookStage::PreScene),
        "ground shadow mask should be marked clean after PreScene render"
    );

    // Orbiting the camera reuses the cached mask without triggering PreScene again.
    *host.camera_mut() = cam_b;
    let orbited = render(&device, &queue, &mut host, &mut scene);
    assert!(
        !ViewportLayer::<()>::pass_hooks(&scene, host.viewport_id())
            .contains(PassHookStage::PreScene),
        "orbiting camera must not dirty the cached ground shadow mask"
    );
    let mut plain_scene = floating_box_scene(Vec3::ZERO).0;
    let plain_b = render(&device, &queue, &mut host, &mut plain_scene);
    assert!(
        darkened_bg_pixels(&plain_b, &orbited) > 80,
        "orbited view must still show the cached ground shadow"
    );

    // Moving the chunk shifts the shadow footprint.
    *host.camera_mut() = cam_a;
    scene.set_transform(
        id,
        RigidTransform3::new(
            Quat::from_axis_angle(Vec3::Z, 0.6),
            Vec3::new(1.4, 0.0, 0.0),
        ),
    );
    let after_move = render(&device, &queue, &mut host, &mut scene);
    assert_ne!(
        before_move.pixels, after_move.pixels,
        "moving caster chunk must update ground shadow"
    );

    // Hiding the chunk clears the ground shadow cleanly.
    scene.set_visible(id, false);
    let hidden = render(&device, &queue, &mut host, &mut scene);
    let bg = (BG_COLOR[0] * 255.0).round() as u8;
    assert!(
        hidden
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[0].abs_diff(bg) <= 1
                && px[1].abs_diff(bg) <= 1
                && px[2].abs_diff(bg) <= 1),
        "hiding the only caster must leave pure background with no stale shadow"
    );
}

#[test]
fn ground_shadow_handles_utm_y_up_sections_repeated_chunks_and_hostile_inputs() {
    let Some((adapter, device, queue)) = gpu_device() else {
        return;
    };

    // 1. UTM coordinates + camera section plane (ground shadow is not cut by sections).
    let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
    let mut utm_cam = Camera::perspective_3d(
        utm + Vec3::new(0.0, -5.5, 3.0),
        utm + Vec3::new(0.0, 0.0, 0.5),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    utm_cam.set_clip_planes(&[Plane::from_normal_point(Vec3::X, utm).unwrap()]);
    let mut utm_host = make_host(&adapter, &device, 1, utm_cam);
    let (mut utm_scene, _) = floating_box_scene(utm);
    let utm_plain = render(&device, &queue, &mut utm_host, &mut utm_scene);
    utm_scene.set_ground_shadow(Some(
        GroundShadowConfig::new(utm.z).opacity(0.6).blur_texels(4.0),
    ));
    let utm_shadow = render(&device, &queue, &mut utm_host, &mut utm_scene);
    // Shadow must darken both left and right halves of the ground plane (unclipped by x >= utm.x).
    let mut left_dark = 0usize;
    let mut right_dark = 0usize;
    let bg = (BG_COLOR[0] * 255.0).round() as i32;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let p = pixel(&utm_plain, x, y);
            let s = pixel(&utm_shadow, x, y);
            let is_bg = (i32::from(p[0]) - bg).abs() <= 2;
            if is_bg && i32::from(s[0]) + 4 < i32::from(p[0]) {
                if x < WIDTH / 2 {
                    left_dark += 1;
                } else {
                    right_dark += 1;
                }
            }
        }
    }
    assert!(
        left_dark > 20 && right_dark > 20,
        "UTM ground shadow should span across the section plane (left={left_dark}, right={right_dark})"
    );

    // 2. Y-up ground plane with repeated/packed chunks.
    let y_cam = Camera::perspective_3d(
        Vec3::new(0.0, 3.5, 6.0),
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::Y,
        45.0_f64.to_radians(),
        0.1,
    );
    let mut y_host = make_host(&adapter, &device, 1, y_cam);
    let mut y_scene = Scene3DLayer::new(2);
    for i in 0..48u32 {
        let x = f64::from(i % 8) * 0.35 - 1.2;
        let z = f64::from(i / 8) * 0.35 - 0.9;
        let mut m = Mesh3D::at_origin(Vec3::new(x, 0.0, z));
        m.push_box(
            Vec3::new(-0.12, 0.8, -0.12),
            Vec3::new(0.12, 1.3, 0.12),
            [110, 150, 200, 255],
            PickId::new(2, i + 1, 0),
            false,
        );
        y_scene.insert(m);
    }
    let y_plain = render(&device, &queue, &mut y_host, &mut y_scene);
    y_scene.set_ground_shadow(Some(
        GroundShadowConfig::new(0.0)
            .up([0.0, 1.0, 0.0])
            .opacity(0.6)
            .blur_texels(4.0),
    ));
    let y_shadow = render(&device, &queue, &mut y_host, &mut y_scene);
    assert!(
        darkened_bg_pixels(&y_plain, &y_shadow) > 100,
        "Y-up repeated chunks should project a clear ground shadow"
    );

    // 3. Hostile config values must sanitize cleanly and never crash.
    y_scene.set_ground_shadow(Some(
        GroundShadowConfig::new(f64::NAN)
            .up([f32::NAN, 0.0, 0.0])
            .opacity(f32::INFINITY)
            .blur_texels(9999.0)
            .resolution(0),
    ));
    let _ = render(&device, &queue, &mut y_host, &mut y_scene);
}

/// Every way of selecting with the shadow on: exact click and marquee picks, an asynchronous
/// hover pick, and the colour-frame marquee preview, whose pipeline once failed validation.
#[derive(Debug, PartialEq, Eq)]
struct Selection {
    click: Vec<u64>,
    marquee: Vec<u64>,
    hover: Vec<u64>,
    preview: Option<BTreeSet<u32>>,
}

fn select(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    scene: &mut Scene3DLayer,
    point: (u32, u32),
    rect: [u32; 4],
) -> Selection {
    let ids = |hits: Vec<iletki_core::PickHit>| -> Vec<u64> {
        hits.into_iter().map(|hit| hit.id.to_u64()).collect()
    };
    let (x, y) = point;
    let click = ids(host
        .pick_rect_blocking(device, queue, &(), &mut [&mut *scene], [x, y, 1, 1])
        .unwrap());
    let marquee = ids(host
        .pick_rect_blocking(device, queue, &(), &mut [&mut *scene], rect)
        .unwrap());
    let mut pending = host
        .begin_pick_rect(device, queue, &(), &mut [&mut *scene], [x, y, 1, 1])
        .unwrap();
    let hover = loop {
        match pending.try_read() {
            Poll::Ready(hits) => break ids(hits.unwrap()),
            Poll::Pending => {
                let _ = device.poll(wgpu::PollType::Poll);
                std::thread::yield_now();
            }
        }
    };
    let preview = host.supports_color_frame_selection(device).then(|| {
        host.set_color_frame_selection_rect(Some(rect));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        host.render_to_texture(device, queue, &mut enc, &(), &mut [&mut *scene]);
        queue.submit([enc.finish()]);
        let mut pending = host.take_color_frame_selection_preview(device).unwrap();
        let slots = loop {
            match pending.try_read() {
                Poll::Ready(slots) => break slots.unwrap(),
                Poll::Pending => {
                    let _ = device.poll(wgpu::PollType::Poll);
                    std::thread::yield_now();
                }
            }
        };
        host.set_color_frame_selection_rect(None);
        slots.into_iter().collect()
    });
    Selection {
        click,
        marquee,
        hover,
        preview,
    }
}

/// The first pixel of the orange box.
fn box_pixel(img: &RgbaImage) -> Option<(u32, u32)> {
    (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).map(move |x| (x, y)))
        .find(|&(x, y)| {
            let p = pixel(img, x, y);
            i32::from(p[0]) > i32::from(p[2]) + 60
        })
}

/// The first pixel the shadow darkens that shows background without it.
fn shadow_only_pixel(plain: &RgbaImage, shadowed: &RgbaImage) -> Option<(u32, u32)> {
    let bg = (BG_COLOR[0] * 255.0).round() as i32;
    (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).map(move |x| (x, y)))
        .find(|&(x, y)| {
            let (p, s) = (pixel(plain, x, y), pixel(shadowed, x, y));
            (0..3).all(|c| (i32::from(p[c]) - bg).abs() <= 2)
                && i32::from(s[0]) + 8 < i32::from(p[0])
        })
}

#[test]
fn ground_shadow_leaves_picks_hover_and_selection_previews_unchanged() {
    let Some((adapter, device, queue)) = gpu_device_with(true) else {
        return;
    };
    let backend = adapter.get_info().backend;
    let cam = Camera::perspective_3d(
        Vec3::new(0.0, -5.2, 3.0),
        Vec3::new(0.0, 0.0, 0.6),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    // A pick ID that needs all 64 bits: the highest layer, object and sub-object values.
    let wide_id = PickId::new(u16::MAX - 1, u32::MAX - 2, u16::MAX - 3);
    for msaa in [1u32, 4] {
        let mut host = make_host(&adapter, &device, msaa, cam.clone());
        let mut scene = Scene3DLayer::new(u16::MAX - 1);
        // Empty chunks first put the box at slot 65,536, whose slot ID needs both 16-bit halves
        // of the `Rg16Uint` selection target.
        for _ in 0..=u32::from(u16::MAX) {
            let _ = scene.insert(Mesh3D::at_origin(Vec3::ZERO));
        }
        let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
        mesh.push_box(
            Vec3::new(-0.7, -0.7, 1.2),
            Vec3::new(0.7, 0.7, 2.2),
            [210, 120, 70, 255],
            wide_id,
            false,
        );
        let id = scene.insert(mesh);
        assert_eq!(scene.chunk_id_at_slot(65_536), Some(id));

        let plain = render(&device, &queue, &mut host, &mut scene);
        let point = box_pixel(&plain).expect("the box is not in view");
        let full = [0, 0, WIDTH, HEIGHT];
        let before = select(&device, &queue, &mut host, &mut scene, point, full);
        assert!(
            before.click.contains(&wide_id.to_u64()),
            "msaa={msaa}: the box must be picked with its full 64-bit ID: {before:?}"
        );
        // Every backend but OpenGL runs the 4x preview (`scene3d` tests the same support).
        if msaa == 4 && backend != wgpu::Backend::Gl {
            assert!(
                before.preview.is_some(),
                "the selection preview did not run"
            );
        }
        if let Some(preview) = &before.preview {
            assert_eq!(
                preview.iter().copied().collect::<Vec<_>>(),
                vec![65_536],
                "msaa={msaa}: the preview must name the box's slot"
            );
        }

        scene.set_ground_shadow(Some(
            GroundShadowConfig::new(0.0).opacity(0.6).blur_texels(0.0),
        ));
        let shadowed = render(&device, &queue, &mut host, &mut scene);
        let after = select(&device, &queue, &mut host, &mut scene, point, full);
        assert_eq!(
            before, after,
            "msaa={msaa}: the ground shadow changed a selection"
        );

        // The shadow on empty ground is not selectable by any path.
        let (x, y) = shadow_only_pixel(&plain, &shadowed).expect("no shadow-only pixel");
        let rect = [x.saturating_sub(1), y.saturating_sub(1), 3, 3];
        let on_shadow = select(&device, &queue, &mut host, &mut scene, (x, y), rect);
        let empty = Selection {
            click: Vec::new(),
            marquee: Vec::new(),
            hover: Vec::new(),
            preview: on_shadow.preview.as_ref().map(|_| BTreeSet::new()),
        };
        assert_eq!(
            on_shadow, empty,
            "msaa={msaa}: the shadow at ({x}, {y}) was selected"
        );

        // Turning the shadow off again gives the same selections and image as before.
        scene.set_ground_shadow(None);
        assert_eq!(
            select(&device, &queue, &mut host, &mut scene, point, full),
            before,
            "msaa={msaa}: selections differ after the shadow was turned off"
        );
        assert_eq!(
            render(&device, &queue, &mut host, &mut scene).pixels,
            plain.pixels
        );
    }
}
