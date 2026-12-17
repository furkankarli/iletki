//! Headless GPU integration tests for `iletki-2d`:
//! - Split `hi/lo` rendering at national grid coordinates `(661_858.125, 4_491_159.875)`
//! - Incremental `PagedBuffer` chunk update without rebuilding unrelated chunks
//! - Dynamic overlay compositing with 0 static scene redraws
//! - 64-bit `PickId` GPU picking on 2D geometry at national grid coordinates

#![cfg(not(target_arch = "wasm32"))]

use iletki_2d::{
    DashPattern, DrawStyle2D, HatchPattern, HatchStyle, LineCap, LineJoin, Mesh2D, Scene2DLayer,
    StrokeStyle2D, order_to_depth,
};
use iletki_core::{Camera, PickId, UploadBudget, Vec2, ViewportMode};
use iletki_wgpu::{ViewportConfig, ViewportHost, ViewportLayer, wgpu};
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
    create_headless_device_with_limits(wgpu::Limits::default())
}

#[allow(clippy::expect_used)]
fn create_headless_device_with_limits(
    required_limits: wgpu::Limits,
) -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = headless_adapter()?;
    Some(
        block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("iletki-2d test device"),
            required_limits,
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("headless GPU device"),
    )
}

#[test]
fn picking_matches_geometry_across_pages_and_unpickable_chunks() {
    let Some((device, queue)) = create_headless_device_with_limits(wgpu::Limits {
        max_buffer_size: 16 * 1024,
        ..wgpu::Limits::default()
    }) else {
        return;
    };
    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            initial_px: [64, 64],
            msaa_samples: 1,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let wanted = PickId::new(1, 77, 2);
    let mut scene = Scene2DLayer::new(1);
    let mut mesh = Mesh2D::default();
    let style = |id| DrawStyle2D::new([255, 0, 0, 255], false, 0.5, id);
    for _ in 0..114 {
        mesh.push_rect_fill(
            Vec2::new(-1000.0, -10.0),
            Vec2::new(-990.0, 10.0),
            style(PickId::NONE),
        );
    }
    mesh.push_rect_fill(
        Vec2::new(-10.0, -10.0),
        Vec2::new(10.0, 10.0),
        style(wanted),
    );
    scene.upload_static_mesh(&device, &queue, &mesh);

    let pick_center = |host: &mut ViewportHost, scene: &mut Scene2DLayer| {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [scene];
        let mut encoder = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut encoder, &(), &mut layers);
        queue.submit([encoder.finish()]);
        host.pick_rect_blocking(&device, &queue, &(), &mut layers, [32, 32, 1, 1])
            .unwrap()
    };
    assert_eq!(
        pick_center(&mut host, &mut scene).first().map(|hit| hit.id),
        Some(wanted)
    );

    scene.set_static_mesh(&Mesh2D::default());
    let mut unpickable = Mesh2D::default();
    unpickable.push_rect_fill(
        Vec2::new(-30.0, -10.0),
        Vec2::new(-20.0, 10.0),
        style(PickId::NONE),
    );
    scene.insert_chunk(&unpickable);
    let mut pickable = Mesh2D::default();
    pickable.push_rect_fill(
        Vec2::new(-10.0, -10.0),
        Vec2::new(10.0, 10.0),
        style(wanted),
    );
    let handle = scene.insert_chunk(&pickable);
    assert_eq!(
        pick_center(&mut host, &mut scene).first().map(|hit| hit.id),
        Some(wanted)
    );

    scene.remove_chunk(handle);
    let replacement = scene.insert_chunk(&pickable);
    assert_ne!(replacement, handle);
    scene.remove_chunk(handle);
    pickable.triangle_pick_ids.clear();
    scene.update_chunk(handle, &pickable);
    assert_eq!(
        pick_center(&mut host, &mut scene).first().map(|hit| hit.id),
        Some(wanted)
    );
    assert_eq!(scene.update_chunk(replacement, &pickable), replacement);
    assert!(pick_center(&mut host, &mut scene).is_empty());
}

#[test]
fn national_grid_2d_render_incremental_update_overlay_and_pick() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    // National grid coordinates far from the origin (where plain f32 loses precision).
    let origin = Vec2::new(661_858.125, 4_491_159.875);

    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 1,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            mode: ViewportMode::OnDemand,
            initial_px: [128, 128],
            upload_budget: iletki_core::UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    *host.camera_mut() = Camera::ortho_2d(origin, 10.0);

    let mut scene = Scene2DLayer::new(1);
    let left_id = PickId::new(1, 101, 0);
    let right_id = PickId::new(1, 202, 3);

    // Insert two independent incremental chunks (left green box, right blue box).
    let mut left_mesh = Mesh2D::default();
    left_mesh.push_rect_fill(
        origin + Vec2::new(-5.0, -3.0),
        origin + Vec2::new(-1.0, 3.0),
        DrawStyle2D::new([0, 255, 0, 255], false, order_to_depth(0, 10), left_id),
    );
    let left_handle = scene.insert_chunk(&left_mesh);

    let mut right_mesh = Mesh2D::default();
    right_mesh.push_rect_fill(
        origin + Vec2::new(1.0, -3.0),
        origin + Vec2::new(5.0, 3.0),
        DrawStyle2D::new([0, 0, 255, 255], false, order_to_depth(1, 10), right_id),
    );
    let _right_handle = scene.insert_chunk(&right_mesh);

    // Frame 1: renders both static chunks.
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut scene];
        let out = host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
        assert!(out.stats.static_rebuilt);
    }
    queue.submit(std::iter::once(enc.finish()));

    let img1 = host.readback_rgba_blocking(&device, &queue).unwrap();
    // x = 64 - 30 = 34 hits left box (-3 world units); x = 64 + 30 = 94 hits right box (+3).
    assert_eq!(img1.pixel(34, 64), Some([0, 255, 0, 255]));
    assert_eq!(img1.pixel(94, 64), Some([0, 0, 255, 255]));
    assert_eq!(img1.pixel(64, 64), Some([0, 0, 0, 255]));

    // Pick left and right chunks at national grid coordinates!
    let left_hits = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut scene];
        host.pick_rect_blocking(&device, &queue, &(), &mut layers, [32, 62, 5, 5])
            .unwrap()
    };
    assert_eq!(left_hits.len(), 1);
    assert_eq!(left_hits[0].id, left_id);

    let right_hits = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut scene];
        host.pick_rect_blocking(&device, &queue, &(), &mut layers, [92, 62, 5, 5])
            .unwrap()
    };
    assert_eq!(right_hits.len(), 1);
    assert_eq!(right_hits[0].id, right_id);

    // Incremental in-place update: turn ONLY the left chunk yellow.
    let mut left_yellow = Mesh2D::default();
    left_yellow.push_rect_fill(
        origin + Vec2::new(-5.0, -3.0),
        origin + Vec2::new(-1.0, 3.0),
        DrawStyle2D::new([255, 255, 0, 255], false, order_to_depth(0, 10), left_id),
    );
    let _left_handle = scene.update_chunk(left_handle, &left_yellow);

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut scene];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
    }
    queue.submit(std::iter::once(enc.finish()));

    let img2 = host.readback_rgba_blocking(&device, &queue).unwrap();
    assert_eq!(img2.pixel(34, 64), Some([255, 255, 0, 255]));
    assert_eq!(img2.pixel(94, 64), Some([0, 0, 255, 255]));

    // Dynamic overlay (red wide horizontal line across center): MUST NOT rebuild static scene!
    let mut overlay = Mesh2D::default();
    overlay.push_wide_line(
        origin + Vec2::new(-6.0, 0.0),
        origin + Vec2::new(6.0, 0.0),
        6.0,
        DrawStyle2D::new([255, 0, 0, 255], false, 0.995, PickId::NONE),
    );
    scene.set_overlay(&overlay);

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let overlay_stats = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut scene];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers)
            .stats
    };
    queue.submit(std::iter::once(enc.finish()));

    assert!(!overlay_stats.static_rebuilt);
    assert!(overlay_stats.dynamic_drawn);

    let img3 = host.readback_rgba_blocking(&device, &queue).unwrap();
    // Center is now red from wide overlay line, while above it (y=50) yellow & blue remain intact!
    assert_eq!(img3.pixel(64, 64), Some([255, 0, 0, 255]));
    assert_eq!(img3.pixel(34, 50), Some([255, 255, 0, 255]));
    assert_eq!(img3.pixel(94, 50), Some([0, 0, 255, 255]));
}

#[test]
fn progressive_uploads_refresh_every_viewport_cache() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let config = ViewportConfig {
        initial_px: [128, 128],
        msaa_samples: 1,
        color_format: wgpu::TextureFormat::Rgba8Unorm,
        clear_color: [0.0, 0.0, 0.0, 1.0],
        upload_budget: UploadBudget {
            max_bytes_per_frame: 144,
            ..UploadBudget::default()
        },
        ..ViewportConfig::default()
    };
    let mut first = ViewportHost::new(&device, config).unwrap();
    let mut second = ViewportHost::new(&device, config).unwrap();
    let mut scene = Scene2DLayer::new(1);

    let render = |host: &mut ViewportHost, scene: &mut Scene2DLayer| {
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [scene];
        let frame = host.render_to_texture(&device, &queue, &mut encoder, &(), &mut layers);
        let stats = frame.stats;
        queue.submit([encoder.finish()]);
        stats
    };
    render(&mut first, &mut scene);
    render(&mut second, &mut scene);

    for x in [-30.0, 30.0] {
        let mut mesh = Mesh2D::default();
        mesh.push_rect_fill(
            Vec2::new(x - 5.0, -5.0),
            Vec2::new(x + 5.0, 5.0),
            DrawStyle2D::new([255, 0, 0, 255], false, 0.5, PickId::NONE),
        );
        scene.insert_chunk(&mesh);
    }
    let partial = render(&mut first, &mut scene);
    assert!(partial.streaming_pending && partial.static_rebuilt);
    assert_eq!(
        first
            .readback_rgba_blocking(&device, &queue)
            .unwrap()
            .pixel(94, 64),
        Some([0, 0, 0, 255])
    );

    let complete = render(&mut second, &mut scene);
    assert!(!complete.streaming_pending && complete.static_rebuilt);
    assert!(render(&mut first, &mut scene).static_rebuilt);
    assert_eq!(
        first
            .readback_rgba_blocking(&device, &queue)
            .unwrap()
            .pixel(94, 64),
        Some([255, 0, 0, 255])
    );
    assert!(!render(&mut first, &mut scene).static_rebuilt);
    assert!(!render(&mut second, &mut scene).static_rebuilt);
}

#[test]
fn upload_budget_is_shared_by_multiple_layers() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            initial_px: [64, 64],
            msaa_samples: 1,
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            upload_budget: UploadBudget {
                max_bytes_per_frame: 144,
                max_time_ms: f32::INFINITY,
            },
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let layer_with_box = |id, x| {
        let mut layer = Scene2DLayer::new(id);
        let mut mesh = Mesh2D::default();
        mesh.push_rect_fill(
            Vec2::new(x - 5.0, -5.0),
            Vec2::new(x + 5.0, 5.0),
            DrawStyle2D::new([255, 0, 0, 255], false, 0.5, PickId::NONE),
        );
        layer.insert_chunk(&mesh);
        layer
    };
    let mut left = layer_with_box(1, -15.0);
    let mut right = layer_with_box(2, 15.0);
    let mut layers: [&mut dyn ViewportLayer<()>; 2] = [&mut left, &mut right];
    for expected in [true, false] {
        let mut encoder = device.create_command_encoder(&Default::default());
        let frame = host.render_to_texture(&device, &queue, &mut encoder, &(), &mut layers);
        assert_eq!(frame.stats.streaming_pending, expected);
        queue.submit([encoder.finish()]);
        let pixel = host
            .readback_rgba_blocking(&device, &queue)
            .unwrap()
            .pixel(47, 32);
        assert_eq!(pixel, Some([if expected { 0 } else { 255 }, 0, 0, 255]));
    }
}

#[test]
fn curves_dashes_caps_joins_analytic_aa_and_holed_hatches_at_utm() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let origin = Vec2::new(661_858.125, 4_491_159.875);

    // 1x MSAA explicitly verifies zero-compute analytic SDF AA (WebGL2/downlevel parity!).
    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 1,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            mode: ViewportMode::OnDemand,
            initial_px: [256, 256],
            upload_budget: UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    // 1 world unit == 4 logical points -> 256x256 spans [-32, +32] around `origin`.
    *host.camera_mut() = Camera::ortho_2d(origin, 4.0);

    let mut mesh = Mesh2D::default();

    // 1. LineCap comparison at y = +22 (Butt vs Square vs Round, width = 12 pt = 3 world units).
    // Segment runs x in [-22, -14]; past x = -14 (+1.0 world = +4 pt), Butt is dark, Square is lit.
    mesh.push_styled_line(
        origin + Vec2::new(-22.0, 24.0),
        origin + Vec2::new(-14.0, 24.0),
        StrokeStyle2D::solid(12.0).with_cap(LineCap::Butt),
        DrawStyle2D::new(
            [255, 40, 40, 255],
            false,
            order_to_depth(10, 100),
            PickId::new(1, 1, 0),
        ),
    );
    mesh.push_styled_line(
        origin + Vec2::new(-22.0, 18.0),
        origin + Vec2::new(-14.0, 18.0),
        StrokeStyle2D::solid(12.0).with_cap(LineCap::Square),
        DrawStyle2D::new(
            [40, 255, 40, 255],
            false,
            order_to_depth(11, 100),
            PickId::new(1, 2, 0),
        ),
    );
    mesh.push_styled_line(
        origin + Vec2::new(-22.0, 12.0),
        origin + Vec2::new(-14.0, 12.0),
        StrokeStyle2D::solid(12.0).with_cap(LineCap::Round),
        DrawStyle2D::new(
            [40, 140, 255, 255],
            false,
            order_to_depth(12, 100),
            PickId::new(1, 3, 0),
        ),
    );

    // 2. Dashed horizontal stroke across y = +4, x in [-24, +24]: dash=16 pt (4 world), gap=16 pt (4 world).
    let dash_id = PickId::new(1, 40, 0);
    mesh.push_styled_line(
        origin + Vec2::new(-24.0, 4.0),
        origin + Vec2::new(24.0, 4.0),
        StrokeStyle2D::dashed(
            8.0,
            DashPattern::Screen {
                dash_pt: 16.0,
                gap_pt: 16.0,
            },
        ),
        DrawStyle2D::new([255, 220, 40, 255], false, order_to_depth(20, 100), dash_id),
    );

    // 3. 90-degree Miter vs Bevel join comparison at top-right:
    // Miter corner at (+12, +20), outer apex at (+12 + 1.5, +20 + 1.5) = (+13.5, +21.5).
    mesh.push_polyline_styled(
        &[
            origin + Vec2::new(4.0, 20.0),
            origin + Vec2::new(12.0, 20.0),
            origin + Vec2::new(12.0, 12.0),
        ],
        false,
        StrokeStyle2D::solid(12.0)
            .with_cap(LineCap::Butt)
            .with_join(LineJoin::Miter),
        DrawStyle2D::new(
            [255, 120, 255, 255],
            false,
            order_to_depth(30, 100),
            PickId::new(1, 30, 0),
        ),
    );
    // Bevel corner at (+24, +20), outer diagonal chamfer cuts off (+25.3, +21.3).
    mesh.push_polyline_styled(
        &[
            origin + Vec2::new(18.0, 20.0),
            origin + Vec2::new(24.0, 20.0),
            origin + Vec2::new(24.0, 12.0),
        ],
        false,
        StrokeStyle2D::solid(12.0)
            .with_cap(LineCap::Butt)
            .with_join(LineJoin::Bevel),
        DrawStyle2D::new(
            [120, 255, 255, 255],
            false,
            order_to_depth(31, 100),
            PickId::new(1, 31, 0),
        ),
    );

    // 4. Diagonal Cubic Bézier curve (verifies analytic SDF AA soft edge pixels at 1x MSAA!).
    mesh.push_cubic_bezier_styled(
        origin + Vec2::new(-24.0, -4.0),
        origin + Vec2::new(-16.0, -24.0),
        origin + Vec2::new(-8.0, -2.0),
        origin + Vec2::new(0.0, -22.0),
        0.05,
        StrokeStyle2D::solid(5.0),
        DrawStyle2D::new(
            [240, 240, 240, 255],
            false,
            order_to_depth(40, 100),
            PickId::new(1, 41, 0),
        ),
    );

    // 5. Holed polygon with ANSI31 hatch + background fill + 64-bit pick in bottom-right:
    // Outer square x in [6, 26], y in [-26, -6], hole x in [12, 20], y in [-20, -12].
    let poly_id = PickId::new(1, 55, 0);
    let outer = [
        origin + Vec2::new(6.0, -26.0),
        origin + Vec2::new(26.0, -26.0),
        origin + Vec2::new(26.0, -6.0),
        origin + Vec2::new(6.0, -6.0),
    ];
    let hole = [
        origin + Vec2::new(12.0, -20.0),
        origin + Vec2::new(20.0, -20.0),
        origin + Vec2::new(20.0, -12.0),
        origin + Vec2::new(12.0, -12.0),
    ];
    mesh.push_hatch(
        &outer,
        &[&hole],
        &HatchStyle::new(HatchPattern::Ansi31, 2.0)
            .with_origin(origin)
            .with_line_width(1.5)
            .with_background_fill([30, 55, 95, 255]),
        DrawStyle2D::new(
            [190, 225, 255, 255],
            false,
            order_to_depth(50, 100),
            poly_id,
        ),
    );

    let mut scene = Scene2DLayer::new(1);
    scene.upload_static_mesh(&device, &queue, &mesh);

    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut scene];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
    }
    queue.submit([enc.finish()]);
    let img = host.readback_rgba_blocking(&device, &queue).unwrap();

    // Helper: convert world offset (dx, dy) from `origin` to pixel coordinates (zoom=4, center=128).
    let px_at = |dx: f64, dy: f64| -> (u32, u32) {
        (
            (128.0 + dx * 4.0).round() as u32,
            (128.0 - dy * 4.0).round() as u32,
        )
    };

    // Cap check: 1 world unit (4 pt) past x = -14 -> Butt is black, Square is green, Round is blue!
    let (bx, by) = px_at(-13.0, 24.0);
    let (sx, sy) = px_at(-13.0, 18.0);
    let (rx, ry) = px_at(-13.0, 12.0);
    assert_eq!(
        img.pixel(bx, by),
        Some([0, 0, 0, 255]),
        "Butt cap must stop flush"
    );
    assert!(
        img.pixel(sx, sy).unwrap()[1] > 200,
        "Square cap must protrude half-width"
    );
    assert!(
        img.pixel(rx, ry).unwrap()[2] > 200,
        "Round cap center must protrude half-width"
    );
    // Round cap corner (+1.3, +1.3) lies outside circle radius 1.5 (sqrt(2)*1.3 = 1.84 > 1.5),
    // whereas Square cap corner (+1.2, +1.2) lies inside square [-1.5, +1.5]!
    let (scx, scy) = px_at(-12.8, 19.2);
    let (rcx, rcy) = px_at(-12.7, 13.3);
    assert!(
        img.pixel(scx, scy).unwrap()[1] > 200,
        "Square cap corner must be filled"
    );
    assert_eq!(
        img.pixel(rcx, rcy),
        Some([0, 0, 0, 255]),
        "Round cap outer corner must be empty"
    );

    // Miter vs Bevel apex check at (+1.2, +1.2) outside the 90-degree corner:
    let (mx, my) = px_at(13.2, 21.2);
    let (bvx, bvy) = px_at(25.2, 21.2);
    assert!(
        img.pixel(mx, my).unwrap()[0] > 200,
        "Miter join must fill sharp outer corner"
    );
    assert_eq!(
        img.pixel(bvx, bvy),
        Some([0, 0, 0, 255]),
        "Bevel join must clip outer corner"
    );

    // Dash check: along y = +4 starting at x = -24 (dash=4w, gap=4w -> dash [-24,-20], gap [-20,-16]).
    let (dx_on, dy_on) = px_at(-22.0, 4.0);
    let (dx_off, dy_off) = px_at(-18.0, 4.0);
    assert!(
        img.pixel(dx_on, dy_on).unwrap()[0] > 200,
        "dash interior must be lit"
    );
    assert_eq!(
        img.pixel(dx_off, dy_off),
        Some([0, 0, 0, 255]),
        "dash gap must be empty"
    );

    // Pixel-exact 64-bit picking on dashed line: hits dash, skips gap!
    let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut scene];
    let hit_on = host
        .pick_rect_blocking(&device, &queue, &(), &mut layers, [dx_on, dy_on, 1, 1])
        .unwrap();
    let hit_off = host
        .pick_rect_blocking(&device, &queue, &(), &mut layers, [dx_off, dy_off, 1, 1])
        .unwrap();
    assert_eq!(hit_on.first().map(|h| h.id), Some(dash_id));
    assert!(
        hit_off.is_empty(),
        "picking inside dash gap must return empty"
    );

    // Analytic AA check at 1x MSAA: diagonal Cubic Bézier region must contain intermediate AA pixels!
    let mut partial_aa_px = 0usize;
    for y in 140..220u32 {
        for x in 30..130u32 {
            let p = img.pixel(x, y).unwrap();
            if p[0] > 15 && p[0] < 225 {
                partial_aa_px += 1;
            }
        }
    }
    assert!(
        partial_aa_px >= 20,
        "analytic SDF AA must produce smooth partial-coverage edge pixels at 1x MSAA (found {partial_aa_px})"
    );

    // Holed polygon + ANSI31 hatch check: center of hole (+16, -16) must stay pure background and unpickable,
    // while outer ring (+9, -16) must show blue/hatch fill and pick `poly_id`!
    let (hx, hy) = px_at(16.0, -16.0);
    let (wx, wy) = px_at(9.0, -16.0);
    assert_eq!(
        img.pixel(hx, hy),
        Some([0, 0, 0, 255]),
        "polygon hole must remain empty"
    );
    assert!(
        img.pixel(wx, wy).unwrap()[2] > 60,
        "polygon exterior must be filled/hatched"
    );

    let hit_hole = host
        .pick_rect_blocking(&device, &queue, &(), &mut layers, [hx, hy, 1, 1])
        .unwrap();
    let hit_wall = host
        .pick_rect_blocking(&device, &queue, &(), &mut layers, [wx, wy, 1, 1])
        .unwrap();
    assert!(
        hit_hole.is_empty(),
        "picking inside polygon hole must return empty"
    );
    assert_eq!(hit_wall.first().map(|h| h.id), Some(poly_id));
}

#[test]
fn submillimeter_rectangles_keep_exact_coverage_and_ids_after_large_translations() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    // One texel is 1/8192 world units. Integer pixel boundaries keep all centers
    // half a pixel away from the edges, even at the largest translation.
    let id = PickId::new(0xff01, 0xfedc_ba98, 0xabcd);
    for center in [
        Vec2::ZERO,
        Vec2::new(661_858.125, 4_491_159.875),
        Vec2::new(-4_491_159.875, -661_858.125),
    ] {
        let mut host = ViewportHost::new(
            &device,
            ViewportConfig {
                color_format: wgpu::TextureFormat::Rgba8Unorm,
                clear_color: [0.0, 0.0, 0.0, 1.0],
                initial_px: [128, 64],
                msaa_samples: 1,
                ..Default::default()
            },
        )
        .unwrap();
        *host.camera_mut() = Camera::ortho_2d(center, 8192.0);
        let mut mesh = Mesh2D::default();
        let green = [0, 255, 0, 255];
        mesh.push_rect_fill(
            center + Vec2::new(-3.0, -2.0) / 8192.0,
            center + Vec2::new(4.0, 3.0) / 8192.0,
            DrawStyle2D::new(green, false, 0.5, id),
        );
        let mut scene = Scene2DLayer::new(id.layer);
        scene.insert_chunk(&mesh);
        for shift in [0, 13, -7] {
            *host.camera_mut() =
                Camera::ortho_2d(center + Vec2::new(f64::from(shift) / 8192.0, 0.0), 8192.0);
            let mut enc = device.create_command_encoder(&Default::default());
            host.render_to_texture(&device, &queue, &mut enc, &(), &mut [&mut scene]);
            queue.submit([enc.finish()]);
            let image = host.readback_rgba_blocking(&device, &queue).unwrap();
            let left = (61 - shift) as u32;
            for y in 0..64 {
                for x in 0..128 {
                    let inside = (left..left + 7).contains(&x) && (29..34).contains(&y);
                    let expected = if inside { green } else { [0, 0, 0, 255] };
                    assert_eq!(
                        image.pixel(x, y),
                        Some(expected),
                        "{center:?}, shift={shift}, pixel=({x},{y})"
                    );
                }
            }
            for x in [left - 1, left, left + 6, left + 7] {
                let hits = host
                    .pick_rect_blocking(&device, &queue, &(), &mut [&mut scene], [x, 31, 1, 1])
                    .unwrap();
                if (left..left + 7).contains(&x) {
                    assert_eq!(hits.len(), 1);
                    assert_eq!(hits[0].id, id);
                } else {
                    assert!(hits.is_empty());
                }
            }
        }
    }
}
