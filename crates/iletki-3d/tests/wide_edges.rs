//! Headless GPU tests for `Scene3DLayer::set_edge_style`: wide edges cover their width in
//! perspective and orthographic views at UTM coordinates, draw the same on every render path
//! (own buffers, packed pages, repeated pages, GPU culling), are cut by sections and hidden by
//! faces, and 1 px edges stay exactly as before.

#![cfg(not(target_arch = "wasm32"))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{
    ChunkOptions, ContactShadowConfig, EdgeDash, EdgeStyle, GroundShadowConfig, HiddenEdgeStyle,
    Mesh3D, Scene3DLayer, SectionCapColors, SectionCapConfig, SilhouetteConfig, Vertex3D,
};
use iletki_core::{Camera, PickId, Plane, Quat, RigidTransform3, Vec3};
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

fn adapter() -> Option<wgpu::Adapter> {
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
        .ok();
    if let Ok(expected) = std::env::var("ILETKI_EXPECT_BACKEND") {
        let actual = adapter.as_ref().map(|a| a.get_info().backend);
        assert_eq!(
            actual.map(|b| format!("{b:?}").to_ascii_lowercase()),
            Some(expected.to_ascii_lowercase()),
            "requested wide_edges test backend is missing"
        );
    }
    adapter
}

fn device_with(
    adapter: &wgpu::Adapter,
    extra: wgpu::Features,
) -> Option<(wgpu::Device, wgpu::Queue)> {
    let _guard = DEVICE_INIT_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let wanted = wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES | extra;
    block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d wide edge test device"),
        required_features: adapter.features() & wanted,
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()
}

/// Wide edges need non-GL vertex-stage storage buffers (`supports_vertex_storage`, >= 4 bindings);
/// tests skip wide-edge width assertions where OpenGL / downlevel adapters stay on 1 px lines.
fn wide_capable(adapter: &wgpu::Adapter) -> bool {
    adapter.get_info().backend != wgpu::Backend::Gl
        && adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::VERTEX_STORAGE)
        && adapter.limits().max_storage_buffers_per_shader_stage >= 4
}

const ORIGIN: Vec3 = Vec3::new(661_858.0, 4_491_159.0, 120.0);

fn host(device: &wgpu::Device, adapter: &wgpu::Adapter, px: u32, msaa: u32) -> ViewportHost {
    ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            initial_px: [px, px],
            msaa_samples: msaa,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            upload_budget: iletki_core::UploadBudget::UNLIMITED,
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
    for _ in 0..3 {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(device, queue, &mut enc, &(), &mut [scene]);
        queue.submit([enc.finish()]);
    }
    host.readback_rgba_blocking(device, queue).unwrap()
}

fn srgb_to_linear(c: u8) -> f64 {
    let c = f64::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Coverage of a pure red edge on black at pixel `(x, y)`, in linear light.
fn red(img: &RgbaImage, x: u32, y: u32) -> f64 {
    srgb_to_linear(img.pixels[((y * img.width + x) * 4) as usize])
}

/// Coverage summed down column `x`: the edge's width in pixels where it crosses the column.
fn column_width(img: &RgbaImage, x: u32) -> f64 {
    (0..img.height).map(|y| red(img, x, y)).sum()
}

/// Pixels down column `x` at least half covered.
fn column_pixels(img: &RgbaImage, x: u32) -> u32 {
    (0..img.height).filter(|&y| red(img, x, y) >= 0.5).count() as u32
}

/// A horizontal red edge through the middle of the view, much longer than the view is wide.
fn horizontal_edge() -> Scene3DLayer {
    let mut mesh = Mesh3D::at_origin(ORIGIN);
    mesh.push_edge_line(
        Vec3::new(-50.0, 0.0, 0.0),
        Vec3::new(50.0, 0.0, 0.0),
        [255, 0, 0, 255],
    );
    let mut scene = Scene3DLayer::new(1);
    scene.insert(mesh);
    scene
}

fn top_down(perspective: bool) -> Camera {
    let eye = ORIGIN + Vec3::new(0.0, 0.0, 10.0);
    if perspective {
        Camera::perspective_3d(eye, ORIGIN, Vec3::Y, 50.0_f64.to_radians(), 0.05)
    } else {
        Camera::ortho_3d(eye, ORIGIN, Vec3::Y, 12.0, 0.05, 1_000.0)
    }
}

#[test]
fn wide_edges_cover_their_width_in_perspective_and_orthographic() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    let px = 96;
    for msaa in [1, 4] {
        for perspective in [true, false] {
            let mut h = host(&device, &adapter, px, msaa);
            *h.camera_mut() = top_down(perspective);
            let mut scene = horizontal_edge();
            for width in [1.5_f32, 3.0, 6.0, 11.0] {
                for antialiased in [true, false] {
                    scene.set_edge_style(EdgeStyle::new(width).antialiased(antialiased));
                    let img = render(&device, &queue, &mut h, &mut scene);
                    let label = format!(
                        "msaa={msaa} perspective={perspective} width={width} aa={antialiased}"
                    );
                    for x in [px / 4, px / 2, 3 * px / 4] {
                        // Hard sides snap to pixel centres: up to a pixel more or less.
                        let tolerance = if antialiased { 0.75 } else { 1.0 };
                        let covered = column_width(&img, x);
                        assert!(
                            (covered - f64::from(width)).abs() <= tolerance,
                            "{label}: column {x} covers {covered:.2} px"
                        );
                        let pixels = column_pixels(&img, x);
                        assert!(
                            pixels.abs_diff(width.round() as u32) <= 1,
                            "{label}: column {x} has {pixels} half-covered pixels"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn one_pixel_edges_are_unchanged_by_the_style() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let mut h = host(&device, &adapter, 64, 4);
    *h.camera_mut() = top_down(true);
    let mut scene = boxes(6, ChunkOptions::new(), |i| {
        [40 + i as u8 * 30, 120, 200, 255]
    });
    let before = render(&device, &queue, &mut h, &mut scene);
    scene.set_edge_style(EdgeStyle::new(1.0));
    assert_eq!(
        render(&device, &queue, &mut h, &mut scene).pixels,
        before.pixels
    );
    scene.set_edge_style(EdgeStyle::new(4.0));
    let wide = render(&device, &queue, &mut h, &mut scene);
    if wide_capable(&adapter) {
        assert_ne!(
            wide.pixels, before.pixels,
            "4 px edges differ from 1 px edges"
        );
    }
    scene.set_edge_style(EdgeStyle::default());
    assert_eq!(
        render(&device, &queue, &mut h, &mut scene).pixels,
        before.pixels,
        "back to 1 px"
    );
}

/// `count` boxes with white edges in a row, each a chunk inserted with `options`, coloured by
/// `color`.
fn boxes(count: u32, options: ChunkOptions, color: impl Fn(u32) -> [u8; 4]) -> Scene3DLayer {
    let mut scene = Scene3DLayer::new(1);
    for i in 0..count {
        let x = f64::from(i) * 2.2 - f64::from(count) * 1.1;
        let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(x, 0.0, 0.0));
        m.push_box_with_edges(
            Vec3::new(-0.8, -0.8, -0.8),
            Vec3::new(0.8, 0.8, 0.8),
            color(i),
            [255, 255, 255, 255],
            PickId::new(1, i + 1, 0),
            false,
        );
        m.set_closed_solid(true);
        scene.insert_with_options(m, options);
    }
    scene
}

/// Bad pixels (largest channel difference above 24) out of all.
fn bad_fraction(a: &RgbaImage, b: &RgbaImage) -> f64 {
    let bad = a
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels.as_chunks::<4>().0)
        .filter(|(x, y)| x.iter().zip(*y).any(|(p, q)| p.abs_diff(*q) > 24))
        .count();
    bad as f64 / f64::from(a.width * a.height)
}

#[test]
fn wide_edges_draw_the_same_from_own_buffers_packed_and_repeated_pages() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    let style = EdgeStyle::new(3.5);
    for msaa in [1, 4] {
        let mut h = host(&device, &adapter, 128, msaa);
        *h.camera_mut() = Camera::perspective_3d(
            ORIGIN + Vec3::new(3.0, -9.0, 7.0),
            ORIGIN,
            Vec3::Z,
            60.0_f64.to_radians(),
            0.05,
        );
        // Identical boxes pack into a repeated page; differently coloured ones into a normal
        // page; unclipped ones keep their own buffers.
        let same = |_| [60, 110, 190, 255];
        let mut repeated = boxes(10, ChunkOptions::new(), same);
        let mut own = boxes(10, ChunkOptions::new().clipped(false), same);
        let mut packed = boxes(10, ChunkOptions::new(), |i| [60, 110, 190 + i as u8, 255]);
        for scene in [&mut repeated, &mut own, &mut packed] {
            scene.set_edge_style(style);
        }
        let a = render(&device, &queue, &mut h, &mut repeated);
        let b = render(&device, &queue, &mut h, &mut own);
        let c = render(&device, &queue, &mut h, &mut packed);
        assert!(
            bad_fraction(&a, &b) < 0.002,
            "msaa={msaa}: repeated vs own buffers {}",
            bad_fraction(&a, &b)
        );
        assert!(
            bad_fraction(&a, &c) < 0.002,
            "msaa={msaa}: repeated vs packed {}",
            bad_fraction(&a, &c)
        );
        // The edges are drawn: white pixels well beyond what 1 px lines cover.
        let white = |img: &RgbaImage| {
            img.pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|p| p[0] > 200 && p[1] > 200 && p[2] > 200)
                .count()
        };
        let mut thin = boxes(10, ChunkOptions::new(), same);
        let thin_white = white(&render(&device, &queue, &mut h, &mut thin));
        assert!(
            white(&a) > thin_white * 2,
            "msaa={msaa}: wide {} vs 1 px {thin_white}",
            white(&a)
        );
    }
}

#[test]
fn wide_edges_are_cut_by_sections_and_hidden_by_faces() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    let px = 96;
    let mut h = host(&device, &adapter, px, 1);
    *h.camera_mut() = top_down(false);
    let mut scene = horizontal_edge();
    scene.set_edge_style(EdgeStyle::new(5.0));
    // A section keeping x <= 0 removes the right half of the edge.
    h.camera_mut()
        .set_clip_planes(&[Plane::from_normal_point(Vec3::new(-1.0, 0.0, 0.0), ORIGIN).unwrap()]);
    let cut = render(&device, &queue, &mut h, &mut scene);
    assert!(column_width(&cut, px / 4) > 4.0, "the kept half is drawn");
    assert!(
        column_width(&cut, 3 * px / 4) < 0.05,
        "the cut half is gone"
    );
    // Unclipped chunks keep the whole edge.
    let mut whole = Scene3DLayer::new(1);
    let mut mesh = Mesh3D::at_origin(ORIGIN);
    mesh.push_edge_line(
        Vec3::new(-50.0, 0.0, 0.0),
        Vec3::new(50.0, 0.0, 0.0),
        [255, 0, 0, 255],
    );
    whole.insert_with_options(mesh, ChunkOptions::new().clipped(false));
    whole.set_edge_style(EdgeStyle::new(5.0));
    let kept = render(&device, &queue, &mut h, &mut whole);
    assert!(
        column_width(&kept, 3 * px / 4) > 4.0,
        "an unclipped edge stays whole"
    );
    h.camera_mut().set_clip_planes(&[]);

    // A grey plate above the right half hides the edge there.
    let mut plate = Mesh3D::at_origin(ORIGIN);
    plate.push_box(
        Vec3::new(1.0, -5.0, 0.5),
        Vec3::new(30.0, 5.0, 1.0),
        [90, 90, 90, 255],
        PickId::new(1, 7, 0),
        false,
    );
    scene.insert(plate);
    let hidden = render(&device, &queue, &mut h, &mut scene);
    assert!(
        column_width(&hidden, px / 4) > 4.0,
        "the uncovered half is drawn"
    );
    let x = 3 * px / 4;
    assert!(
        (0..px).all(|y| {
            let i = ((y * px + x) * 4) as usize;
            hidden.pixels[i].abs_diff(hidden.pixels[i + 1]) < 8
        }),
        "the covered half is hidden: only grey in column {x}"
    );
}

#[test]
fn gpu_culling_draws_the_same_wide_edges_as_cpu_culling() {
    let Some(adapter) = adapter() else {
        return;
    };
    if !adapter
        .features()
        .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
    {
        return;
    }
    let Some((gpu_device, gpu_queue)) =
        device_with(&adapter, wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
    else {
        return;
    };
    let Some((cpu_device, cpu_queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    // 1200 boxes (above the GPU culling threshold), every tenth identical to its neighbours.
    let grid = || {
        let mut scene = Scene3DLayer::new(1);
        for i in 0..1200u32 {
            let (x, y) = (
                f64::from(i % 40) * 1.5 - 30.0,
                f64::from(i / 40) * 1.5 - 22.0,
            );
            let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(x, y, 0.0));
            let color = if i % 10 == 0 {
                [200, 80, 60, 255]
            } else {
                [60, 110, (i % 200) as u8, 255]
            };
            m.push_box_with_edges(
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(0.5, 0.5, 0.5),
                color,
                [255, 255, 255, 255],
                PickId::new(1, i + 1, 0),
                false,
            );
            m.set_closed_solid(true);
            scene.insert(m);
        }
        scene.set_edge_style(EdgeStyle::new(2.5));
        scene
    };
    let camera = Camera::perspective_3d(
        ORIGIN + Vec3::new(4.0, -38.0, 22.0),
        ORIGIN,
        Vec3::Z,
        60.0_f64.to_radians(),
        0.05,
    );
    for msaa in [1, 4] {
        let mut gh = host(&gpu_device, &adapter, 160, msaa);
        *gh.camera_mut() = camera.clone();
        let mut ch = host(&cpu_device, &adapter, 160, msaa);
        *ch.camera_mut() = camera.clone();
        let mut gs = grid();
        let mut cs = grid();
        // Verify both 1 px repeated edges and 2.5 px wide repeated edges match CPU culling.
        for style in [EdgeStyle::default(), EdgeStyle::new(2.5)] {
            gs.set_edge_style(style);
            cs.set_edge_style(style);
            let g = render(&gpu_device, &gpu_queue, &mut gh, &mut gs);
            let c = render(&cpu_device, &cpu_queue, &mut ch, &mut cs);
            let bad = bad_fraction(&g, &c);
            assert!(
                bad < 0.003,
                "msaa={msaa} width={}: GPU vs CPU culling {bad}",
                style.width_px
            );
        }
    }
}

/// A grey box with red edges, seen from above a corner: three of its edges are behind it.
fn red_edged_box(faces: bool) -> Mesh3D {
    let mut m = Mesh3D::at_origin(ORIGIN);
    m.push_box_with_edges(
        Vec3::new(-2.0, -2.0, -2.0),
        Vec3::new(2.0, 2.0, 2.0),
        [120, 120, 120, 255],
        [255, 0, 0, 255],
        PickId::new(1, 1, 0),
        false,
    );
    if !faces {
        m.vertices.clear();
        m.pick_ids.clear();
    }
    m.set_closed_solid(true);
    m
}

fn corner_camera() -> Camera {
    Camera::perspective_3d(
        ORIGIN + Vec3::new(7.0, -8.0, 6.0),
        ORIGIN,
        Vec3::Z,
        50.0_f64.to_radians(),
        0.05,
    )
}

/// Pixels that are edge red: `strict` only fully covered ones on any background, otherwise also
/// nearly covered ones blended over a grey face.
fn red_pixels(img: &RgbaImage, strict: bool) -> Vec<bool> {
    let (r, rest) = if strict { (230, 25) } else { (200, 70) };
    img.pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| p[0] > r && p[1] < rest && p[2] < rest)
        .collect()
}

#[test]
fn hidden_and_visible_edges_together_are_every_edge() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    for (width, msaa) in [(2.0_f32, 1), (3.0, 1), (3.0, 4)] {
        let mut h = host(&device, &adapter, 128, msaa);
        *h.camera_mut() = corner_camera();
        let label = format!("width={width} msaa={msaa}");
        let hidden = HiddenEdgeStyle::new([255, 0, 0, 255]).width(width);
        let mut wire = Scene3DLayer::new(1);
        wire.insert(red_edged_box(false));
        wire.set_edge_style(EdgeStyle::new(width));
        let mut visible = Scene3DLayer::new(1);
        visible.insert(red_edged_box(true));
        visible.set_edge_style(EdgeStyle::new(width));
        let mut both = Scene3DLayer::new(1);
        both.insert(red_edged_box(true));
        both.set_edge_style(EdgeStyle::new(width).hidden(Some(hidden)));
        let wire = render(&device, &queue, &mut h, &mut wire);
        let front = render(&device, &queue, &mut h, &mut visible);
        let drawn = render(&device, &queue, &mut h, &mut both);
        let (all, all_near) = (red_pixels(&wire, true), red_pixels(&wire, false));
        let front = red_pixels(&front, false);
        let (drawn, drawn_near) = (red_pixels(&drawn, true), red_pixels(&drawn, false));
        let count = |m: &[bool]| m.iter().filter(|x| **x).count();
        // Every fully covered edge pixel of the wireframe is an edge pixel with hidden edges on
        // (possibly blended over the face behind it).
        let missing = all
            .iter()
            .zip(&drawn_near)
            .filter(|(a, d)| **a && !**d)
            .count();
        assert!(
            missing * 100 <= count(&all),
            "{label}: {missing} of {} edge pixels missing",
            count(&all)
        );
        // Hidden edges add pixels the visible edges alone do not draw.
        let added = drawn
            .iter()
            .zip(&front)
            .filter(|(d, f)| **d && !**f)
            .count();
        assert!(
            added * 10 > count(&all),
            "{label}: hidden edges add only {added} pixels of {}",
            count(&all)
        );
        // Nothing is drawn as an edge that is not one.
        let extra = drawn
            .iter()
            .zip(&all_near)
            .filter(|(d, a)| **d && !**a)
            .count();
        assert!(
            extra * 100 <= count(&all),
            "{label}: {extra} stray edge pixels"
        );
    }
}

#[test]
fn hidden_edges_follow_their_occluder_and_sections() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    let px = 96;
    let mut h = host(&device, &adapter, px, 1);
    *h.camera_mut() = top_down(false);
    // A red edge under a grey plate: hidden edges show it in blue.
    let mut scene = horizontal_edge();
    let mut plate = Mesh3D::at_origin(ORIGIN);
    plate.push_box(
        Vec3::new(-30.0, -5.0, 0.5),
        Vec3::new(30.0, 5.0, 1.0),
        [90, 90, 90, 255],
        PickId::new(1, 7, 0),
        false,
    );
    let plate = scene.insert(plate);
    let blue = [0, 0, 255, 255];
    scene.set_edge_style(EdgeStyle::new(1.0).hidden(Some(HiddenEdgeStyle::new(blue).width(4.0))));
    let is_blue = |img: &RgbaImage, x: u32| {
        (0..px).any(|y| {
            let i = ((y * px + x) * 4) as usize;
            img.pixels[i + 2] > 200 && img.pixels[i] < 60
        })
    };
    let covered = render(&device, &queue, &mut h, &mut scene);
    assert!(
        is_blue(&covered, px / 2),
        "the edge under the plate is drawn hidden"
    );
    // Moved away (transforms place the chunk in the world), the plate hides nothing.
    scene.set_transform(
        plate,
        iletki_core::RigidTransform3::from_translation(ORIGIN + Vec3::new(0.0, 40.0, 0.0)),
    );
    let moved = render(&device, &queue, &mut h, &mut scene);
    assert!(
        !is_blue(&moved, px / 2),
        "no hidden edge once the plate moves"
    );
    assert!(
        column_width(&moved, px / 2) > 0.5,
        "the edge is visible again"
    );
    scene.set_transform(
        plate,
        iletki_core::RigidTransform3::from_translation(ORIGIN),
    );
    let back = render(&device, &queue, &mut h, &mut scene);
    assert!(
        is_blue(&back, px / 2),
        "hidden again once the plate is back"
    );
    scene.set_visible(plate, false);
    let gone = render(&device, &queue, &mut h, &mut scene);
    assert!(
        !is_blue(&gone, px / 2),
        "no hidden edge once the plate is hidden"
    );
    scene.set_visible(plate, true);
    // A section keeping x <= 0 cuts the hidden edge too.
    h.camera_mut()
        .set_clip_planes(&[Plane::from_normal_point(Vec3::new(-1.0, 0.0, 0.0), ORIGIN).unwrap()]);
    let cut = render(&device, &queue, &mut h, &mut scene);
    assert!(is_blue(&cut, px / 4), "the kept half stays hidden-drawn");
    assert!(!is_blue(&cut, 3 * px / 4), "the cut half is gone");
}

#[test]
fn hidden_edges_dash_along_each_segment() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    let px = 128;
    let mut h = host(&device, &adapter, px, 1);
    *h.camera_mut() = top_down(false);
    let mut scene = horizontal_edge();
    let mut plate = Mesh3D::at_origin(ORIGIN);
    plate.push_box(
        Vec3::new(-30.0, -5.0, 0.5),
        Vec3::new(30.0, 5.0, 1.0),
        [0, 0, 0, 255],
        PickId::new(1, 7, 0),
        false,
    );
    scene.insert(plate);
    let style = |dash| {
        EdgeStyle::new(1.0).hidden(Some(
            HiddenEdgeStyle::new([255, 0, 0, 255]).width(3.0).dash(dash),
        ))
    };
    // Columns whose centre rows the hidden edge covers, away from the view's sides.
    let covered = |img: &RgbaImage| {
        (8..px - 8)
            .filter(|&x| red(img, x, px / 2 - 1).max(red(img, x, px / 2)) > 0.5)
            .count() as f64
            / f64::from(px - 16)
    };
    scene.set_edge_style(style(None));
    let solid = covered(&render(&device, &queue, &mut h, &mut scene));
    assert!(solid > 0.99, "solid hidden edge: {solid}");
    scene.set_edge_style(style(Some(EdgeDash::new(6.0, 3.0))));
    let dashed = covered(&render(&device, &queue, &mut h, &mut scene));
    assert!(
        (dashed - 6.0 / 9.0).abs() < 0.06,
        "6 px dashes and 3 px gaps cover {dashed}"
    );
}

#[test]
fn gpu_culling_devices_draw_the_same_hidden_edges() {
    let Some(adapter) = adapter() else {
        return;
    };
    if !adapter
        .features()
        .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
        || !wide_capable(&adapter)
    {
        return;
    }
    let Some((gpu_device, gpu_queue)) =
        device_with(&adapter, wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
    else {
        return;
    };
    let Some((cpu_device, cpu_queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    // 1200 boxes behind a wall: GPU occlusion would drop them; their hidden edges must show.
    let grid = || {
        let mut scene = Scene3DLayer::new(1);
        let mut wall = Mesh3D::at_origin(ORIGIN + Vec3::new(0.0, -6.0, 0.0));
        wall.push_box(
            Vec3::new(-40.0, -0.2, -5.0),
            Vec3::new(40.0, 0.2, 5.0),
            [150, 150, 150, 255],
            PickId::new(1, 9_999, 0),
            false,
        );
        scene.insert(wall);
        for i in 0..1200u32 {
            let (x, y) = (f64::from(i % 40) * 1.5 - 30.0, f64::from(i / 40) * 1.5);
            let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(x, y, 0.0));
            m.push_box_with_edges(
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(0.5, 0.5, 0.5),
                [60, 110, (i % 200) as u8, 255],
                [255, 255, 255, 255],
                PickId::new(1, i + 1, 0),
                false,
            );
            m.set_closed_solid(true);
            scene.insert(m);
        }
        scene.set_edge_style(
            EdgeStyle::new(2.0).hidden(Some(HiddenEdgeStyle::new([255, 60, 60, 255]))),
        );
        scene
    };
    let camera = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.0, -30.0, 3.0),
        ORIGIN + Vec3::new(0.0, 20.0, 0.0),
        Vec3::Z,
        60.0_f64.to_radians(),
        0.05,
    );
    let mut gh = host(&gpu_device, &adapter, 160, 1);
    *gh.camera_mut() = camera.clone();
    let mut ch = host(&cpu_device, &adapter, 160, 1);
    *ch.camera_mut() = camera;
    let g = render(&gpu_device, &gpu_queue, &mut gh, &mut grid());
    let c = render(&cpu_device, &cpu_queue, &mut ch, &mut grid());
    let reddish = |img: &RgbaImage| {
        img.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[0] > 120 && p[1] < 100)
            .count()
    };
    assert!(reddish(&c) > 200, "hidden edges show behind the wall");
    let bad = bad_fraction(&g, &c);
    assert!(bad < 0.003, "GPU vs CPU culling devices: {bad}");
}

#[test]
fn constrained_vertex_storage_limit_degrades_wide_edges_cleanly() {
    let Some(adapter) = adapter() else {
        return;
    };
    if adapter.get_info().backend == wgpu::Backend::Gl
        || adapter.limits().max_storage_buffers_per_shader_stage < 2
    {
        return;
    }
    let _guard = DEVICE_INIT_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let mut limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
    limits.max_storage_buffers_per_shader_stage = 2;
    let Ok((device, queue)) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d constrained storage limit test device"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..wgpu::DeviceDescriptor::default()
    })) else {
        return;
    };
    drop(_guard);
    let mut h = host(&device, &adapter, 64, 1);
    *h.camera_mut() = top_down(true);
    let mut scene = boxes(4, ChunkOptions::new(), |_| [80, 120, 180, 255]);
    let baseline = render(&device, &queue, &mut h, &mut scene);
    scene.set_edge_style(
        EdgeStyle::new(4.0).hidden(Some(HiddenEdgeStyle::new([255, 0, 0, 255]).width(3.0))),
    );
    let degraded = render(&device, &queue, &mut h, &mut scene);
    assert_eq!(
        degraded.pixels, baseline.pixels,
        "devices with fewer than 4 vertex storage buffers must stay on 1 px edges without error"
    );
}

/// Devices with and without GPU culling on one adapter, with the adapter's own limits (the
/// colour-frame selection preview needs them), or `None` where GPU culling is unsupported.
fn culling_devices(
    adapter: &wgpu::Adapter,
) -> Option<((wgpu::Device, wgpu::Queue), (wgpu::Device, wgpu::Queue))> {
    if !adapter
        .features()
        .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
        || !wide_capable(adapter)
    {
        return None;
    }
    let _guard = DEVICE_INIT_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let make = |extra: wgpu::Features| {
        let wanted = wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES | extra;
        block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("iletki-3d hidden edge culling test device"),
            required_features: adapter.features() & wanted,
            required_limits: adapter.limits(),
            ..wgpu::DeviceDescriptor::default()
        }))
        .ok()
    };
    Some((
        make(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)?,
        make(wgpu::Features::empty())?,
    ))
}

/// A CAD-like assembly for GPU culling: a wall in front of 1200 edged boxes (the first 600
/// identical and uploaded by `upload` before the rest, so they pack into repeated pages), a translucent box, an unclipped box with its own
/// buffers (an extra, directly drawn chunk), and a part to move. Returns the scene and the part.
fn culled_assembly(
    style: EdgeStyle,
    mut upload: impl FnMut(&mut Scene3DLayer),
) -> (Scene3DLayer, iletki_3d::Chunk3DId) {
    let mut scene = Scene3DLayer::new(1);
    let mut wall = Mesh3D::at_origin(ORIGIN + Vec3::new(0.0, -6.0, 0.0));
    wall.push_box_with_edges(
        Vec3::new(-12.0, -0.2, -3.0),
        Vec3::new(12.0, 0.2, 3.0),
        [150, 150, 150, 255],
        [20, 20, 20, 255],
        PickId::new(1, 9_999, 0),
        false,
    );
    scene.insert(wall);
    for i in 0..1200u32 {
        if i == 600 {
            upload(&mut scene);
        }
        let (x, y) = (f64::from(i % 40) * 1.5 - 30.0, f64::from(i / 40) * 1.5);
        let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(x, y, 0.0));
        // Consecutive identical boxes share repeated pages; the others pack into normal ones.
        let color = if i < 600 {
            [60, 110, 180, 255]
        } else {
            [60, 110, (i % 200) as u8, 255]
        };
        let edge = if i < 600 {
            [255, 255, 255, 255]
        } else {
            [255, 255, 200 + (i % 50) as u8, 255]
        };
        m.push_box_with_edges(
            Vec3::new(-0.5, -0.5, -0.5),
            Vec3::new(0.5, 0.5, 0.5),
            color,
            edge,
            PickId::new(1, i + 1, 0),
            false,
        );
        m.set_closed_solid(true);
        scene.insert(m);
    }
    let mut glass = Mesh3D::at_origin(ORIGIN + Vec3::new(-4.0, -9.0, 0.0));
    glass.push_box_with_edges(
        Vec3::new(-1.5, -0.5, -1.5),
        Vec3::new(1.5, 0.5, 1.5),
        [40, 200, 90, 110],
        [0, 90, 30, 255],
        PickId::new(1, 10_001, 0),
        false,
    );
    scene.insert(glass);
    let mut unclipped = Mesh3D::at_origin(ORIGIN + Vec3::new(5.0, -9.0, 0.0));
    unclipped.push_box_with_edges(
        Vec3::new(-1.0, -1.0, -1.0),
        Vec3::new(1.0, 1.0, 1.0),
        [200, 160, 60, 255],
        [90, 60, 0, 255],
        PickId::new(1, 10_002, 0),
        false,
    );
    scene.insert_with_options(unclipped, ChunkOptions::new().clipped(false));
    let mut part = Mesh3D::at_origin(ORIGIN + Vec3::new(0.0, 2.0, 2.5));
    part.push_box_with_edges(
        Vec3::new(-2.0, -0.4, -0.4),
        Vec3::new(2.0, 0.4, 0.4),
        [180, 70, 70, 255],
        [0, 0, 0, 255],
        PickId::new(1, 10_003, 0),
        false,
    );
    let part = scene.insert(part);
    scene.set_edge_style(style);
    (scene, part)
}

fn sorted_pick_ids(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    scene: &mut Scene3DLayer,
    px: u32,
) -> Vec<u64> {
    let mut ids: Vec<u64> = host
        .pick_rect_blocking(device, queue, &(), &mut [scene], [0, 0, px, px])
        .unwrap()
        .into_iter()
        .map(|hit| hit.id.to_u64())
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn preview_slots(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    scene: &mut Scene3DLayer,
    px: u32,
) -> Option<Vec<u32>> {
    if !host.supports_color_frame_selection(device) {
        return None;
    }
    host.set_color_frame_selection_rect(Some([0, 0, px, px]));
    let mut enc = device.create_command_encoder(&Default::default());
    host.render_to_texture(device, queue, &mut enc, &(), &mut [scene]);
    queue.submit([enc.finish()]);
    let mut pending = host.take_color_frame_selection_preview(device).unwrap();
    let mut slots = loop {
        match pending.try_read() {
            Poll::Ready(slots) => break slots.unwrap(),
            Poll::Pending => {
                let _ = device.poll(wgpu::PollType::Poll);
                std::thread::yield_now();
            }
        }
    };
    host.set_color_frame_selection_rect(None);
    slots.sort_unstable();
    Some(slots)
}

/// Pixels whose largest channel difference is above `tolerance`.
fn differing_pixels(a: &RgbaImage, b: &RgbaImage, tolerance: u8) -> usize {
    a.pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels.as_chunks::<4>().0)
        .filter(|(x, y)| x.iter().zip(*y).any(|(p, q)| p.abs_diff(*q) > tolerance))
        .count()
}

/// Pixels drawn in the hidden-edge magenta, which nothing else in the scene uses.
fn magenta_pixels(img: &RgbaImage) -> Vec<bool> {
    img.pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| p[0] > 200 && p[1] < 60 && p[2] > 200)
        .collect()
}

/// GPU culling draws hidden edges from their own frustum- and section-culled list after all
/// faces: the same hidden edges, selections and picks as the CPU path, with sections, MSAA,
/// translucent, unclipped, repeated and moving parts, wide or thin visible edges, over an orbit.
#[test]
fn gpu_culled_hidden_edges_match_the_cpu_path() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some(((gpu_device, gpu_queue), (cpu_device, cpu_queue))) = culling_devices(&adapter) else {
        return;
    };
    let px = 160;
    let total = (px * px) as usize;
    let hidden = HiddenEdgeStyle::new([255, 0, 255, 255]).width(1.5);
    let views = [
        (Vec3::new(0.0, -30.0, 3.0), Vec3::new(0.0, 20.0, 0.0)),
        (Vec3::new(-18.0, -26.0, 9.0), Vec3::new(0.0, 15.0, 0.0)),
        (Vec3::new(14.0, -22.0, 16.0), Vec3::new(-5.0, 18.0, 0.0)),
    ];
    let section =
        Plane::from_normal_point(Vec3::new(-1.0, 0.0, 0.0), ORIGIN + Vec3::new(2.0, 0.0, 0.0))
            .unwrap();
    for msaa in [1, 4] {
        // The last variant adds the rest of a CAD look: silhouettes, ground and contact
        // shadows and hatched section caps. (Back-face culling is left out: with edges, its
        // selection previews differ between the two paths even without hidden edges.)
        for (visible, cad_look) in [
            (EdgeStyle::new(2.0).antialiased(false), false),
            (EdgeStyle::new(2.0), false),
            (EdgeStyle::new(1.0), false),
            (EdgeStyle::new(2.0), true),
        ] {
            let mut gh = host(&gpu_device, &adapter, px, msaa);
            let mut ch = host(&cpu_device, &adapter, px, msaa);
            let (mut gs, g_part) = culled_assembly(visible.hidden(Some(hidden)), |scene| {
                render(&gpu_device, &gpu_queue, &mut gh, scene);
            });
            let (mut cs, c_part) = culled_assembly(visible.hidden(Some(hidden)), |scene| {
                render(&cpu_device, &cpu_queue, &mut ch, scene);
            });
            if cad_look {
                for scene in [&mut gs, &mut cs] {
                    scene.set_silhouette(Some(
                        SilhouetteConfig::new([24, 28, 34, 255])
                            .width(1.5)
                            .depth_ratio(0.02),
                    ));
                    scene.set_ground_shadow(Some(GroundShadowConfig::new(ORIGIN.z - 3.0)));
                    scene.set_contact_shadows(Some(ContactShadowConfig::default()));
                    scene.set_section_caps(SectionCapConfig::hatch(
                        [0.92, 0.90, 0.86, 1.0],
                        [0.55, 0.54, 0.52, 1.0],
                        0.35,
                    ));
                    scene.set_section_cap_colors(SectionCapColors::FromChunk { weight: 0.65 });
                }
            }
            for (step, (eye, target)) in views.iter().enumerate() {
                for sectioned in [false, true] {
                    let label = format!(
                        "msaa={msaa} width={} aa={} look={cad_look} view={step} section={sectioned}",
                        visible.width_px, visible.antialiased
                    );
                    let camera = || {
                        let mut camera = Camera::perspective_3d(
                            ORIGIN + *eye,
                            ORIGIN + *target,
                            Vec3::Z,
                            60.0_f64.to_radians(),
                            0.05,
                        );
                        if sectioned {
                            camera.set_clip_planes(&[section]);
                        }
                        camera
                    };
                    *gh.camera_mut() = camera();
                    *ch.camera_mut() = camera();
                    let render_both =
                        |gh: &mut ViewportHost,
                         ch: &mut ViewportHost,
                         gs: &mut Scene3DLayer,
                         cs: &mut Scene3DLayer| {
                            (
                                render(&gpu_device, &gpu_queue, gh, gs),
                                render(&cpu_device, &cpu_queue, ch, cs),
                            )
                        };
                    let (g, c) = render_both(&mut gh, &mut ch, &mut gs, &mut cs);
                    // Hidden edges: the same pixels (thin lines are 1 px and not blended).
                    let (gm, cm) = (magenta_pixels(&g), magenta_pixels(&c));
                    let hidden_px = cm.iter().filter(|m| **m).count();
                    let moved = gm.iter().zip(&cm).filter(|(a, b)| a != b).count();
                    assert!(
                        hidden_px >= 40,
                        "{label}: only {hidden_px} hidden-edge pixels"
                    );
                    let allowed = if visible.antialiased || msaa > 1 {
                        hidden_px / 100
                    } else {
                        0
                    };
                    assert!(
                        moved <= allowed,
                        "{label}: {moved} of {hidden_px} hidden-edge pixels differ"
                    );
                    // Visible edges draw without depth writes, so where the 1200 grid boxes'
                    // `[255, 255, 200..249]` edges overlap, GPU atomic emission order can swap
                    // their blue channel by up to 49 between frames. Check strict parity above
                    // that intra-grid band (catching every face, hidden-edge, glass, section,
                    // silhouette or background discrepancy) and a bounded cap at tolerance 24.
                    let bad_on_strict = differing_pixels(&g, &c, 56);
                    let bad_on = differing_pixels(&g, &c, 24);
                    gs.set_edge_style(visible);
                    cs.set_edge_style(visible);
                    let (g_off, c_off) = render_both(&mut gh, &mut ch, &mut gs, &mut cs);
                    let bad_off_strict = differing_pixels(&g_off, &c_off, 56);
                    let bad_off = differing_pixels(&g_off, &c_off, 24);
                    gs.set_edge_style(visible.hidden(Some(hidden)));
                    cs.set_edge_style(visible.hidden(Some(hidden)));
                    assert!(
                        bad_on_strict <= bad_off_strict + total / 1000,
                        "{label}: {bad_on_strict} strict pixels differ with hidden edges, {bad_off_strict} without"
                    );
                    assert!(
                        bad_on <= bad_off + total / 128,
                        "{label}: {bad_on} pixels differ with hidden edges, {bad_off} without"
                    );
                    assert_eq!(
                        preview_slots(&gpu_device, &gpu_queue, &mut gh, &mut gs, px),
                        preview_slots(&cpu_device, &cpu_queue, &mut ch, &mut cs, px),
                        "{label}: selection previews differ"
                    );
                    assert_eq!(
                        sorted_pick_ids(&gpu_device, &gpu_queue, &mut gh, &mut gs, px),
                        sorted_pick_ids(&cpu_device, &cpu_queue, &mut ch, &mut cs, px),
                        "{label}: picks differ"
                    );
                    if std::env::var("ILETKI_SURVEY").is_ok() {
                        eprintln!(
                            "{label}: hidden {hidden_px} moved {moved} bad on {bad_on} off {bad_off}"
                        );
                    }
                }
                // Move the part before the next view; both paths must follow it.
                let to = RigidTransform3::from_translation(
                    ORIGIN + Vec3::new(3.0 * (step as f64 + 1.0), 2.0, 2.5),
                );
                gs.set_transform(g_part, to);
                cs.set_transform(c_part, to);
            }
        }
    }
}

/// Wide and hidden edges crossing the near plane (`da < 0` or `db < 0`) clip cleanly to the
/// in-front part with and without section planes, while segments fully behind the camera draw
/// nothing.
#[test]
fn wide_and_hidden_edges_clip_against_near_plane() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    let px = 128;
    let mut h = host(&device, &adapter, px, 1);
    let cam_base = Camera::perspective_3d(
        ORIGIN,
        ORIGIN + Vec3::new(0.0, 10.0, 0.0),
        Vec3::Z,
        60.0_f64.to_radians(),
        0.5,
    );
    let mut scene = Scene3DLayer::new(1);
    let mut edges = Mesh3D::at_origin(ORIGIN);
    // Start behind the camera (`da < 0`), end in front.
    edges.push_edge_line(
        Vec3::new(-0.5, -3.0, -0.3),
        Vec3::new(-0.5, 9.0, -0.3),
        [255, 0, 0, 255],
    );
    // Start in front, end behind the camera (`db < 0`).
    edges.push_edge_line(
        Vec3::new(0.5, 9.0, -0.3),
        Vec3::new(0.5, -3.0, -0.3),
        [0, 255, 0, 255],
    );
    // Entirely behind the camera: must be culled completely.
    edges.push_edge_line(
        Vec3::new(-2.0, -5.0, 0.0),
        Vec3::new(2.0, -2.0, 0.0),
        [0, 0, 255, 255],
    );
    scene.insert(edges);
    // Wall across y = 3.0..3.2 hides the far half of both crossing segments.
    let mut wall = Mesh3D::at_origin(ORIGIN);
    wall.push_box(
        Vec3::new(-4.0, 3.0, -4.0),
        Vec3::new(4.0, 3.2, 4.0),
        [90, 90, 90, 255],
        PickId::new(1, 1, 0),
        false,
    );
    scene.insert(wall);
    scene.set_edge_style(
        EdgeStyle::new(4.0)
            .antialiased(false)
            .hidden(Some(HiddenEdgeStyle::new([255, 0, 255, 255]).width(4.0))),
    );
    for sectioned in [false, true] {
        let mut cam = cam_base.clone();
        if sectioned {
            cam.set_clip_planes(&[Plane::from_normal_point(
                Vec3::new(0.0, -1.0, 0.0),
                ORIGIN + Vec3::new(0.0, 7.0, 0.0),
            )
            .unwrap()]);
        }
        *h.camera_mut() = cam;
        let img = render(&device, &queue, &mut h, &mut scene);
        let chunks = img.pixels.as_chunks::<4>().0;
        let red_px = chunks
            .iter()
            .filter(|p| p[0] > 200 && p[1] < 40 && p[2] < 40)
            .count();
        let green_px = chunks
            .iter()
            .filter(|p| p[1] > 200 && p[0] < 40 && p[2] < 40)
            .count();
        let blue_px = chunks
            .iter()
            .filter(|p| p[2] > 200 && p[0] < 40 && p[1] < 40)
            .count();
        let mag_px = magenta_pixels(&img).into_iter().filter(|m| *m).count();
        assert!(
            red_px > 20,
            "sectioned={sectioned}: da<0 segment drew {red_px} red px"
        );
        assert!(
            green_px > 20,
            "sectioned={sectioned}: db<0 segment drew {green_px} green px"
        );
        assert!(
            mag_px > 20,
            "sectioned={sectioned}: hidden part drew {mag_px} magenta px"
        );
        assert_eq!(
            blue_px, 0,
            "sectioned={sectioned}: behind-camera segment must draw 0 pixels"
        );
    }
}

/// Vertex-shader section clipping preserves perspective-interpolated endpoint colours on visible
/// wide edges and screen-space linear dash phase on perspective-foreshortened hidden edges for
/// both `u_min > 0` and `u_max < 1` cuts, while fully clipped segments draw nothing.
#[test]
fn section_clipped_wide_edges_interpolate_color_and_preserve_dash_phase() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    let px = 128;
    let mut h = host(&device, &adapter, px, 1);

    // Part A: visible wide edge with distinct endpoint colours (red -> blue) cut at x = 0.
    let cam_a = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.0, -8.0, 6.0),
        ORIGIN,
        Vec3::Z,
        55.0_f64.to_radians(),
        0.05,
    );
    let mut grad_scene = Scene3DLayer::new(1);
    let mut grad_mesh = Mesh3D::at_origin(ORIGIN);
    grad_mesh.push_edge_line(
        Vec3::new(-5.0, 0.0, 0.0),
        Vec3::new(5.0, 0.0, 0.0),
        [255, 0, 0, 255],
    );
    grad_mesh.edges[1] = Vertex3D::new([5.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0, 0, 255, 255]);
    grad_scene.insert(grad_mesh);
    grad_scene.set_edge_style(EdgeStyle::new(6.0).antialiased(false));

    *h.camera_mut() = cam_a.clone();
    let unclipped = render(&device, &queue, &mut h, &mut grad_scene);

    let mut cam_right = cam_a.clone();
    cam_right.set_clip_planes(&[Plane::from_normal_point(Vec3::X, ORIGIN).unwrap()]);
    *h.camera_mut() = cam_right;
    let keep_right = render(&device, &queue, &mut h, &mut grad_scene);

    let mut cam_left = cam_a.clone();
    cam_left.set_clip_planes(&[Plane::from_normal_point(-Vec3::X, ORIGIN).unwrap()]);
    *h.camera_mut() = cam_left;
    let keep_left = render(&device, &queue, &mut h, &mut grad_scene);

    let mut cam_culled = cam_a;
    cam_culled.set_clip_planes(&[Plane::from_normal_point(
        Vec3::X,
        ORIGIN + Vec3::new(10.0, 0.0, 0.0),
    )
    .unwrap()]);
    *h.camera_mut() = cam_culled;
    let culled = render(&device, &queue, &mut h, &mut grad_scene);

    let non_black = |img: &RgbaImage, x_range: std::ops::Range<u32>| {
        let mut n = 0usize;
        for y in 0..img.height {
            for x in x_range.clone() {
                let i = ((y * img.width + x) * 4) as usize;
                if img.pixels[i] > 0 || img.pixels[i + 1] > 0 || img.pixels[i + 2] > 0 {
                    n += 1;
                }
            }
        }
        n
    };
    assert_eq!(
        non_black(&culled, 0..px),
        0,
        "fully section-clipped edge must draw nothing"
    );
    assert_eq!(non_black(&keep_right, 0..(px / 2 - 4)), 0);
    assert_eq!(non_black(&keep_left, (px / 2 + 4)..px), 0);

    // Kept side colours must match the unclipped gradient (proving mix(c0, c1, u)).
    let check_kept_match = |clipped: &RgbaImage, x_range: std::ops::Range<u32>, label: &str| {
        let mut matched_lit = 0usize;
        let mut mixed_near_cut = false;
        for y in 0..px {
            for x in x_range.clone() {
                let i = ((y * px + x) * 4) as usize;
                let u = &unclipped.pixels[i..i + 4];
                let c = &clipped.pixels[i..i + 4];
                for ch in 0..3 {
                    assert!(
                        u[ch].abs_diff(c[ch]) <= 2,
                        "{label}: pixel ({x},{y}) ch {ch} mismatch unclipped={u:?} clipped={c:?}"
                    );
                }
                if c[0] > 0 || c[2] > 0 {
                    matched_lit += 1;
                    if c[0] > 60 && c[2] > 60 {
                        mixed_near_cut = true;
                    }
                }
            }
        }
        assert!(matched_lit > 40, "{label}: expected >40 lit pixels");
        assert!(
            mixed_near_cut,
            "{label}: expected blended red+blue pixels near section cut"
        );
    };
    check_kept_match(&keep_right, (px / 2 + 4)..px, "u_min > 0 (keep right)");
    check_kept_match(&keep_left, 0..(px / 2 - 4), "u_max < 1 (keep left)");

    // Part B: strongly foreshortened dashed hidden edge cut at y = 0.0 preserves dash phase.
    let cam_b = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.0, -9.0, 6.0),
        ORIGIN + Vec3::new(0.0, 1.0, 0.0),
        Vec3::Z,
        60.0_f64.to_radians(),
        0.05,
    );
    let mut dash_scene = Scene3DLayer::new(1);
    let mut slab = Mesh3D::at_origin(ORIGIN);
    slab.push_box(
        Vec3::new(-12.0, -8.0, 0.5),
        Vec3::new(12.0, 35.0, 0.8),
        [50, 50, 50, 255],
        PickId::new(1, 2, 0),
        false,
    );
    dash_scene.insert(slab);
    let mut seg = Mesh3D::at_origin(ORIGIN);
    seg.push_edge_line(
        Vec3::new(0.0, -6.0, 0.0),
        Vec3::new(0.0, 30.0, 0.0),
        [255, 255, 255, 255],
    );
    dash_scene.insert(seg);
    dash_scene.set_edge_style(
        EdgeStyle::new(2.0).antialiased(false).hidden(Some(
            HiddenEdgeStyle::new([255, 0, 255, 255])
                .width(4.0)
                .dash(Some(EdgeDash::new(6.0, 6.0))),
        )),
    );

    *h.camera_mut() = cam_b.clone();
    let dash_full = render(&device, &queue, &mut h, &mut dash_scene);
    let full_mag = magenta_pixels(&dash_full);

    let mut cam_far = cam_b.clone();
    cam_far.set_clip_planes(&[Plane::from_normal_point(Vec3::Y, ORIGIN).unwrap()]);
    *h.camera_mut() = cam_far;
    let dash_far = render(&device, &queue, &mut h, &mut dash_scene);
    let far_mag = magenta_pixels(&dash_far);

    let mut cam_near = cam_b;
    cam_near.set_clip_planes(&[Plane::from_normal_point(-Vec3::Y, ORIGIN).unwrap()]);
    *h.camera_mut() = cam_near;
    let dash_near = render(&device, &queue, &mut h, &mut dash_scene);
    let near_mag = magenta_pixels(&dash_near);

    // Find the cut row where `far_mag` ends (top half of image = farther y, bottom half = nearer y).
    let mid_x = px / 2;
    let full_col: Vec<bool> = (0..px)
        .map(|y| full_mag[(y * px + mid_x) as usize])
        .collect();
    let transitions = full_col.windows(2).filter(|w| w[0] != w[1]).count();
    assert!(
        transitions >= 4,
        "expected dashed hidden edge with >= 4 on/off transitions, got {transitions}"
    );
    // In `far_mag`, rows strictly above the cut (y < cut - 4) must match `full_mag` dash phase.
    let cut_y = (0..px)
        .filter(|&y| far_mag[(y * px + mid_x) as usize])
        .max();
    assert!(cut_y.is_some(), "far half has dashed hidden pixels");
    let cut_y = cut_y.unwrap();
    let mut far_diff = 0usize;
    let mut far_on = 0usize;
    for y in 0..cut_y.saturating_sub(4) {
        let i = (y * px + mid_x) as usize;
        if full_mag[i] {
            far_on += 1;
        }
        if full_mag[i] != far_mag[i] {
            far_diff += 1;
        }
    }
    assert!(far_on >= 10, "expected >= 10 dashed pixels in far half");
    assert_eq!(
        far_diff, 0,
        "u_min > 0 cut shifted dash phase on {far_diff} rows in far half"
    );

    let near_start_y = (0..px).find(|&y| near_mag[(y * px + mid_x) as usize]);
    assert!(near_start_y.is_some(), "near half has dashed hidden pixels");
    let near_start_y = near_start_y.unwrap();
    let mut near_diff = 0usize;
    let mut near_on = 0usize;
    for y in (near_start_y + 4)..px {
        let i = (y * px + mid_x) as usize;
        if full_mag[i] {
            near_on += 1;
        }
        if full_mag[i] != near_mag[i] {
            near_diff += 1;
        }
    }
    assert!(near_on >= 10, "expected >= 10 dashed pixels in near half");
    assert_eq!(
        near_diff, 0,
        "u_max < 1 cut shifted dash phase on {near_diff} rows in near half"
    );
}

/// Wide and hidden edges handle rotated transforms, mirrored (negative-scale) geometry, and
/// degenerate edge buffers (zero-length segments, odd vertex count, empty edges) consistently
/// across packed, repeated, and direct paths without crashing or validation errors.
#[test]
fn wide_and_hidden_edges_handle_rotated_mirrored_and_degenerate_geometry() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    let px = 128;
    let mut h = host(&device, &adapter, px, 1);
    *h.camera_mut() = Camera::perspective_3d(
        ORIGIN + Vec3::new(2.0, -10.0, 6.0),
        ORIGIN,
        Vec3::Z,
        55.0_f64.to_radians(),
        0.05,
    );

    let style = EdgeStyle::new(2.5)
        .antialiased(false)
        .hidden(Some(HiddenEdgeStyle::new([255, 0, 255, 255]).width(2.0)));

    let build_scene = |options: ChunkOptions, vary_color: bool| {
        let mut scene = Scene3DLayer::new(1);
        for i in 0..10u32 {
            let x = f64::from(i % 5) * 2.0 - 4.0;
            let y = f64::from(i / 5) * 2.2 - 1.0;
            let pos = ORIGIN + Vec3::new(x, y, 0.0);
            let mut m = Mesh3D::at_origin(pos);
            let c = if vary_color {
                [60, 110, 180 + i as u8, 255]
            } else {
                [60, 110, 180, 255]
            };
            // Every odd box has mirrored X coordinates (negative determinant / flipped winding).
            if i % 2 == 1 {
                m.push_box_with_edges(
                    Vec3::new(-0.6, -0.6, -0.6),
                    Vec3::new(0.6, 0.6, 0.6),
                    c,
                    [255, 255, 255, 255],
                    PickId::new(1, i + 1, 0),
                    false,
                );
                for v in &mut m.vertices {
                    v.position[0] = -v.position[0];
                    v.normal[0] = -v.normal[0];
                }
                for e in &mut m.edges {
                    e.position[0] = -e.position[0];
                }
            } else {
                m.push_box_with_edges(
                    Vec3::new(-0.6, -0.6, -0.6),
                    Vec3::new(0.6, 0.6, 0.6),
                    c,
                    [255, 255, 255, 255],
                    PickId::new(1, i + 1, 0),
                    false,
                );
            }
            let id = scene.insert_with_options(m, options);
            let angle = f64::from(i) * 0.35 + 0.2;
            let q = Quat::from_axis_angle(Vec3::new(0.3, 0.5, 0.8), angle);
            scene.set_transform(id, RigidTransform3::new(q, pos));
        }
        // Degenerate direct chunk: zero-length segment + dangling odd vertex.
        let mut degen = Mesh3D::at_origin(ORIGIN);
        degen.push_edge_line(Vec3::ZERO, Vec3::ZERO, [255, 255, 0, 255]);
        degen.edges.push(Vertex3D::new(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0, 255, 255, 255],
        ));
        scene.insert_with_options(degen, ChunkOptions::new().clipped(false));
        // Empty edge chunk (faces only).
        let mut empty_edges = Mesh3D::at_origin(ORIGIN + Vec3::new(0.0, 4.0, 0.0));
        empty_edges.push_box(
            Vec3::new(-0.2, -0.2, -0.2),
            Vec3::new(0.2, 0.2, 0.2),
            [80, 80, 80, 255],
            PickId::new(1, 99, 0),
            false,
        );
        scene.insert(empty_edges);
        scene.set_edge_style(style);
        scene
    };

    let mut repeated = build_scene(ChunkOptions::new(), false);
    let mut packed = build_scene(ChunkOptions::new(), true);
    let mut direct = build_scene(ChunkOptions::new().clipped(false), false);

    let a = render(&device, &queue, &mut h, &mut repeated);
    let b = render(&device, &queue, &mut h, &mut packed);
    let c = render(&device, &queue, &mut h, &mut direct);

    let mag_count = magenta_pixels(&a).into_iter().filter(|m| *m).count();
    assert!(
        mag_count > 100,
        "rotated/mirrored boxes should draw >100 hidden edge pixels, got {mag_count}"
    );
    assert!(
        bad_fraction(&a, &b) < 0.003,
        "rotated/mirrored repeated vs packed: {}",
        bad_fraction(&a, &b)
    );
    assert!(
        bad_fraction(&a, &c) < 0.003,
        "rotated/mirrored repeated vs direct: {}",
        bad_fraction(&a, &c)
    );
}

#[test]
fn buried_subfloor_edges_do_not_bleed_through_thin_slabs_at_distance() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    // 256 px with 12 deg vertical FOV matches 1080p at 45 deg (~7 cm/px at 87 m, ~12 cm/px along
    // a 30 deg grazing slab). The old `ca.z * 1.0008 + 1e-5` pull-in + `slope_scale = -2.0`
    // penetrated ~30 cm of slab depth.
    let px = 256;
    let mut h = host(&device, &adapter, px, 4);
    *h.camera_mut() = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.0, -75.0, 44.0),
        ORIGIN,
        Vec3::Z,
        12.0_f64.to_radians(),
        0.1,
    );

    let mut scene = Scene3DLayer::new(1);
    // Solid grey floor slab spanning [-15, 15] x [-15, 15], top surface at z = 0.0, 20 cm thick.
    let mut slab = Mesh3D::at_origin(ORIGIN);
    slab.push_box(
        Vec3::new(-15.0, -15.0, -0.20),
        Vec3::new(15.0, 15.0, 0.0),
        [170, 170, 170, 255],
        PickId::new(1, 1, 0),
        false,
    );
    scene.insert(slab);

    // Bright red beam edges buried 20 cm underneath the floor slab: must NEVER bleed through.
    let mut buried = Mesh3D::at_origin(ORIGIN);
    for i in -3..=3 {
        let y = f64::from(i) * 3.0;
        buried.push_edge_line(
            Vec3::new(-12.0, y, -0.20),
            Vec3::new(12.0, y, -0.20),
            [255, 0, 0, 255],
        );
    }
    scene.insert(buried);

    // A bright green edge lying directly on the top surface of the slab: must stay visible.
    let mut top_edge = Mesh3D::at_origin(ORIGIN);
    top_edge.push_edge_line(
        Vec3::new(-12.0, 0.0, 0.0),
        Vec3::new(12.0, 0.0, 0.0),
        [0, 255, 0, 255],
    );
    scene.insert(top_edge);

    for antialiased in [false, true] {
        scene.set_edge_style(EdgeStyle::new(1.3).antialiased(antialiased));
        let img = render(&device, &queue, &mut h, &mut scene);
        let mut red_bleed = 0usize;
        let mut green_visible = 0usize;
        for chunk in img.pixels.as_chunks::<4>().0 {
            if chunk[0] > chunk[1].saturating_add(30) && chunk[0] > chunk[2].saturating_add(30) {
                red_bleed += 1;
            }
            if chunk[1] > chunk[0].saturating_add(30) && chunk[1] > chunk[2].saturating_add(30) {
                green_visible += 1;
            }
        }
        assert_eq!(
            red_bleed, 0,
            "antialiased={antialiased}: buried sub-floor edges bled through slab ({red_bleed} px)"
        );
        assert!(
            green_visible > 100,
            "antialiased={antialiased}: coplanar top edge must remain visible ({green_visible} px)"
        );
    }
}

#[test]
fn msaa_hard_edges_produce_partial_subpixel_coverage() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    let px = 96;
    let mut h = host(&device, &adapter, px, 4);
    *h.camera_mut() = top_down(false);
    // Diagonal red line across black: 4x MSAA on an exact-width quad must yield partial-coverage
    // edge pixels rather than all-or-nothing 0/255 staircase values.
    let mut mesh = Mesh3D::at_origin(ORIGIN);
    mesh.push_edge_line(
        Vec3::new(-30.0, -12.0, 0.0),
        Vec3::new(30.0, 12.0, 0.0),
        [255, 0, 0, 255],
    );
    let mut scene = Scene3DLayer::new(1);
    scene.insert(mesh);
    scene.set_edge_style(EdgeStyle::new(1.3).antialiased(false));
    let img = render(&device, &queue, &mut h, &mut scene);
    let partial = img
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 15 && p[0] < 240)
        .count();
    assert!(
        partial > 20,
        "4x MSAA hard-sided wide edges must yield partial hardware MSAA coverage (partial={partial})"
    );
}

#[test]
fn stacked_hidden_edges_never_saturate_or_erase_visible_edges() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    let px = 128;
    for msaa in [1u32, 4] {
        let mut h = host(&device, &adapter, px, msaa);
        *h.camera_mut() = top_down(false);

        // Dark grey plate in front, 1 vs 40 identical stacked hidden edges behind it, plus a solid
        // black visible edge directly across the middle on top of the plate.
        let build = |stack: u32| {
            let mut scene = Scene3DLayer::new(1);
            let mut plate = Mesh3D::at_origin(ORIGIN);
            plate.push_box(
                Vec3::new(-30.0, -30.0, 0.2),
                Vec3::new(30.0, 30.0, 0.5),
                [60, 60, 60, 255],
                PickId::new(1, 1, 0),
                false,
            );
            scene.insert(plate);

            // Stacked horizontal hidden edges behind the plate at y = 0..10 (offset from visible).
            let mut hidden_mesh = Mesh3D::at_origin(ORIGIN);
            for k in 0..stack {
                let z = -0.5 - f64::from(k) * 0.05;
                hidden_mesh.push_edge_line(
                    Vec3::new(-25.0, 4.0, z),
                    Vec3::new(25.0, 4.0, z),
                    [0, 0, 0, 255],
                );
                // Also stack directly behind the visible edge at y = 0.0!
                hidden_mesh.push_edge_line(
                    Vec3::new(-25.0, 0.0, z),
                    Vec3::new(25.0, 0.0, z),
                    [0, 0, 0, 255],
                );
            }
            scene.insert(hidden_mesh);

            // Crisp black visible edge on the top face at y = 0.0, z = 0.5.
            let mut vis_mesh = Mesh3D::at_origin(ORIGIN);
            vis_mesh.push_edge_line(
                Vec3::new(-25.0, 0.0, 0.5),
                Vec3::new(25.0, 0.0, 0.5),
                [0, 0, 0, 255],
            );
            scene.insert(vis_mesh);

            // Bright white semi-transparent hidden edge (alpha = 96/255 ~ 0.376).
            scene.set_edge_style(
                EdgeStyle::new(3.0)
                    .antialiased(false)
                    .hidden(Some(HiddenEdgeStyle::new([240, 240, 240, 96]).width(4.0))),
            );
            scene
        };

        let mut s1 = build(1);
        let mut s40 = build(40);
        let img1 = render(&device, &queue, &mut h, &mut s1);
        let img40 = render(&device, &queue, &mut h, &mut s40);

        // 1. 40 stacked hidden edges must produce the EXACT same blended brightness as 1 hidden
        // edge (zero alpha accumulation saturation!).
        let mut max_diff = 0u8;
        for (a, b) in img1.pixels.iter().zip(&img40.pixels) {
            max_diff = max_diff.max(a.abs_diff(*b));
        }
        assert!(
            max_diff <= 2,
            "msaa={msaa}: 40 stacked hidden edges saturated beyond single-layer opacity (max_diff={max_diff})"
        );

        // 2. The black visible edge at the vertical centre (y = px / 2) must stay crisp black,
        // never overwritten by the 40 white hidden edges stacked right behind it.
        let center_y = px / 2;
        let mut black_px = 0usize;
        for x in (px / 4)..(3 * px / 4) {
            let i = ((center_y * px + x) * 4) as usize;
            if img40.pixels[i] < 25 && img40.pixels[i + 1] < 25 && img40.pixels[i + 2] < 25 {
                black_px += 1;
            }
        }
        assert!(
            black_px >= (px / 2) as usize - 2,
            "msaa={msaa}: visible black edge was washed out by hidden edges (black_px={black_px})"
        );
    }
}

#[test]
fn gpu_cull_phase2_and_hidden_compaction_match_cpu_for_hard_and_solid_edges() {
    let Some(adapter) = adapter() else {
        return;
    };
    if !adapter
        .features()
        .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
    {
        return;
    }
    let Some((gpu_device, gpu_queue)) =
        device_with(&adapter, wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
    else {
        return;
    };
    let Some((cpu_device, cpu_queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    if !wide_capable(&adapter) {
        return;
    }
    let build = || {
        let mut scene = Scene3DLayer::new(1);
        for i in 0..1200u32 {
            let (x, y) = (
                f64::from(i % 40) * 1.5 - 30.0,
                f64::from(i / 40) * 1.5 - 22.0,
            );
            let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(x, y, 0.0));
            let color = if i % 5 == 0 {
                [190, 90, 70, 255]
            } else {
                [70, 120, (i % 200) as u8, 255]
            };
            m.push_box_with_edges(
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(0.5, 0.5, 0.5),
                color,
                [240, 240, 240, 255],
                PickId::new(1, i + 1, 0),
                false,
            );
            m.set_closed_solid(true);
            scene.insert(m);
        }
        scene
    };
    let camera = Camera::perspective_3d(
        ORIGIN + Vec3::new(4.0, -38.0, 22.0),
        ORIGIN,
        Vec3::Z,
        60.0_f64.to_radians(),
        0.05,
    );
    let mut gh = host(&gpu_device, &adapter, 160, 4);
    *gh.camera_mut() = camera.clone();
    let mut ch = host(&cpu_device, &adapter, 160, 4);
    *ch.camera_mut() = camera;
    let mut gs = build();
    let mut cs = build();
    let styles = [
        EdgeStyle::new(2.0)
            .antialiased(false)
            .hidden(Some(HiddenEdgeStyle::new([210, 210, 210, 96]).width(1.5))),
        EdgeStyle::new(2.0).antialiased(true).hidden(Some(
            HiddenEdgeStyle::new([210, 210, 210, 96])
                .width(1.5)
                .dash(Some(EdgeDash::new(4.0, 3.0))),
        )),
    ];
    for style in styles {
        gs.set_edge_style(style);
        cs.set_edge_style(style);
        let g = render(&gpu_device, &gpu_queue, &mut gh, &mut gs);
        let c = render(&cpu_device, &cpu_queue, &mut ch, &mut cs);
        let bad = bad_fraction(&g, &c);
        assert!(
            bad < 0.004,
            "aa={} GPU vs CPU culling mismatch (bad={bad})",
            style.antialiased
        );
    }
}
