//! Headless GPU tests for chunks inserted with `ChunkOptions::clipped(false)`: section clip planes
//! must not cut, cull, cap or hide them on any render path, in GPU picking or in CPU BVH queries,
//! while every other chunk stays cut as before.

#![cfg(not(target_arch = "wasm32"))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{
    Chunk3DId, ChunkOptions, Mesh3D, Scene3DLayer, SectionCapConfig, palette_index_color,
};
use iletki_core::{Camera, PickId, Plane, Ray, Vec3};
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
            "requested section_exemption test backend is missing"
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
        label: Some("iletki-3d section exemption test device"),
        required_features: adapter.features() & wanted,
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()
}

const ORIGIN: Vec3 = Vec3::new(661_858.0, 4_491_159.0, 120.0);
const PX: u32 = 192;

fn host(device: &wgpu::Device, adapter: &wgpu::Adapter, msaa: u32) -> ViewportHost {
    let mut host = ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            initial_px: [PX, PX],
            msaa_samples: msaa,
            upload_budget: iletki_core::UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    *host.camera_mut() = Camera::perspective_3d(
        ORIGIN + Vec3::new(2.0, -14.0, 9.0),
        ORIGIN + Vec3::new(0.0, 0.0, 0.5),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.05,
    );
    host
}

/// The section: keeps `x < 0.3` relative to `ORIGIN`.
fn plane() -> Plane {
    Plane::from_normal_point(Vec3::new(-1.0, 0.0, 0.0), ORIGIN + Vec3::new(0.3, 0.0, 0.0)).unwrap()
}

fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    scene: &mut Scene3DLayer,
    section: bool,
) -> RgbaImage {
    let planes = if section { vec![plane()] } else { Vec::new() };
    host.camera_mut().set_clip_planes(&planes);
    for _ in 0..3 {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(device, queue, &mut enc, &(), &mut [scene]);
        queue.submit([enc.finish()]);
    }
    host.readback_rgba_blocking(device, queue).unwrap()
}

/// A closed box of `color` at `ORIGIN + [min, max]`.
fn solid(min: Vec3, max: Vec3, color: [u8; 4], object: u32) -> Mesh3D {
    let mut m = Mesh3D::at_origin(ORIGIN);
    m.push_box_with_edges(
        min,
        max,
        color,
        [20, 24, 30, 255],
        PickId::new(1, object, 0),
        true,
    );
    m.set_closed_solid(true);
    m
}

/// The reference geometry that a section must not cut: a box straddling the plane on the far
/// side, and a thin plate lying in the plane itself.
fn reference_meshes(color: [u8; 4]) -> Vec<Mesh3D> {
    vec![
        solid(
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(2.4, 0.4, 1.4),
            color,
            900,
        ),
        solid(
            Vec3::new(0.29, -3.0, 0.0),
            Vec3::new(0.31, -1.6, 1.6),
            color,
            901,
        ),
    ]
}

/// Ordinary geometry: enough chunks to pack pages and fill several 64-chunk section groups, all
/// on the far side of the plane (fully cut), plus one crossing the plane.
fn ordinary_meshes() -> Vec<Mesh3D> {
    let mut out = Vec::new();
    for i in 0..150u32 {
        let x = 3.5 + f64::from(i % 10) * 0.6;
        let y = -4.0 + f64::from(i / 10) * 0.6;
        out.push(solid(
            Vec3::new(x, y, 0.0),
            Vec3::new(x + 0.4, y + 0.4, 0.5),
            [90, 140, 200, 255],
            i + 1,
        ));
    }
    out.push(solid(
        Vec3::new(-1.6, 1.0, 0.0),
        Vec3::new(1.2, 2.6, 1.0),
        [200, 150, 90, 255],
        400,
    ));
    out
}

fn scene_with(reference: Vec<Mesh3D>, ordinary: Vec<Mesh3D>, palette: bool) -> Scene3DLayer {
    scene_with_ids(reference, ordinary, palette).0
}

fn scene_with_ids(
    reference: Vec<Mesh3D>,
    ordinary: Vec<Mesh3D>,
    palette: bool,
) -> (Scene3DLayer, Vec<Chunk3DId>) {
    let mut ids = Vec::new();
    let mut scene = Scene3DLayer::new(1);
    scene.set_cpu_bvh_enabled(true);
    // Interleave so reference chunks share 64-chunk groups with cut-away ones.
    let mut ordinary = ordinary.into_iter();
    for (k, mesh) in reference.into_iter().enumerate() {
        for mesh in ordinary.by_ref().take(40 + k) {
            scene.insert(mesh);
        }
        ids.push(scene.insert_with_options(
            mesh,
            ChunkOptions::new().clipped(false).palette_indexed(palette),
        ));
    }
    for mesh in ordinary {
        scene.insert(mesh);
    }
    (scene, ids)
}

fn differing(a: &RgbaImage, b: &RgbaImage) -> usize {
    a.pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels.as_chunks::<4>().0)
        .filter(|(x, y)| x != y)
        .count()
}

fn drawn(img: &RgbaImage, background: &RgbaImage) -> usize {
    differing(img, background)
}

#[test]
fn unclipped_chunks_are_drawn_whole_on_every_path_while_others_stay_cut() {
    let Some(adapter) = adapter() else {
        return;
    };
    for gpu_cull in [false, true] {
        let extra = if gpu_cull {
            wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        } else {
            wgpu::Features::empty()
        };
        let Some((device, queue)) = device_with(&adapter, extra) else {
            return;
        };
        for msaa in [1, 4] {
            for caps in [false, true] {
                let label = format!("gpu_cull={gpu_cull} msaa={msaa} caps={caps}");
                let mut h = host(&device, &adapter, msaa);
                let mut empty = Scene3DLayer::new(1);
                let background = render(&device, &queue, &mut h, &mut empty, true);

                // Reference geometry alone: the section must change nothing.
                let mut alone = scene_with(reference_meshes([60, 200, 90, 255]), Vec::new(), false);
                let cap_cfg = SectionCapConfig::solid([0.85, 0.35, 0.25, 1.0]);
                if caps {
                    alone.set_section_caps(cap_cfg);
                }
                let whole = render(&device, &queue, &mut h, &mut alone, false);
                let sectioned = render(&device, &queue, &mut h, &mut alone, true);
                assert!(drawn(&whole, &background) > 500, "{label}: reference drawn");
                assert_eq!(
                    differing(&whole, &sectioned),
                    0,
                    "{label}: the section cut, culled or capped unclipped chunks"
                );

                // With ordinary geometry around it the reference still shows whole, and the
                // ordinary geometry is cut as before.
                let mut mixed = scene_with(
                    reference_meshes([60, 200, 90, 255]),
                    ordinary_meshes(),
                    false,
                );
                let mut ordinary_only = scene_with(Vec::new(), ordinary_meshes(), false);
                if caps {
                    mixed.set_section_caps(cap_cfg);
                    ordinary_only.set_section_caps(cap_cfg);
                }
                let mixed_cut = render(&device, &queue, &mut h, &mut mixed, true);
                let ordinary_cut = render(&device, &queue, &mut h, &mut ordinary_only, true);
                let ordinary_whole = render(&device, &queue, &mut h, &mut ordinary_only, false);
                assert!(
                    differing(&ordinary_cut, &ordinary_whole) > 500,
                    "{label}: ordinary chunks are cut"
                );
                // Every pixel the reference draws alone is drawn the same in the mixed scene,
                // except where ordinary geometry kept by the section lies in front of it.
                let mut reference_pixels = 0usize;
                let mut same = 0usize;
                for (i, (w, bg)) in whole
                    .pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(background.pixels.as_chunks::<4>().0)
                    .enumerate()
                {
                    if w == bg {
                        continue;
                    }
                    reference_pixels += 1;
                    let m = &mixed_cut.pixels.as_chunks::<4>().0[i];
                    let o = &ordinary_cut.pixels.as_chunks::<4>().0[i];
                    if m == w || (o != bg && m == o) {
                        same += 1;
                    }
                }
                assert!(
                    same * 100 >= reference_pixels * 98,
                    "{label}: only {same}/{reference_pixels} reference pixels survive in the mixed scene"
                );
            }
        }
    }
}

#[test]
fn unclipped_translucent_and_palette_chunks_ignore_the_section() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let mut h = host(&device, &adapter, 4);
    // Translucent through vertex alpha (OIT path).
    let mut translucent = scene_with(reference_meshes([60, 200, 90, 110]), Vec::new(), false);
    translucent.set_oit_enabled(true);
    let whole = render(&device, &queue, &mut h, &mut translucent, false);
    let cut = render(&device, &queue, &mut h, &mut translucent, true);
    assert_eq!(
        differing(&whole, &cut),
        0,
        "translucent unclipped chunks were cut"
    );

    // Palette-indexed and translucent through the palette.
    let mut meshes = reference_meshes(palette_index_color(1));
    for m in &mut meshes {
        for v in m.edges.iter_mut() {
            v.color = palette_index_color(0);
        }
    }
    let mut palette = scene_with(meshes, Vec::new(), true);
    palette.set_palette(&[[20, 24, 30, 255], [60, 200, 90, 120]]);
    palette.set_oit_enabled(true);
    let whole = render(&device, &queue, &mut h, &mut palette, false);
    let cut = render(&device, &queue, &mut h, &mut palette, true);
    assert_eq!(
        differing(&whole, &cut),
        0,
        "palette unclipped chunks were cut"
    );
}

#[test]
fn picking_and_cpu_queries_find_unclipped_chunks_behind_the_plane() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let mut h = host(&device, &adapter, 1);
    let (mut scene, ids) = scene_with_ids(
        reference_meshes([60, 200, 90, 255]),
        ordinary_meshes(),
        false,
    );
    for id in &ids {
        assert_eq!(scene.chunk_clipped(*id), Some(false));
    }
    let _ = render(&device, &queue, &mut h, &mut scene, true);

    // GPU picking: the far-side reference box (object 900) is picked through the section.
    let mut found = false;
    for j in (0..PX).step_by(8) {
        for i in (0..PX).step_by(8) {
            let hits = h
                .pick_rect_blocking(&device, &queue, &(), &mut [&mut scene], [i, j, 1, 1])
                .unwrap();
            if hits.iter().any(|hit| hit.id.object == 900) {
                found = true;
            }
            assert!(
                hits.iter()
                    .all(|hit| hit.id.object > 150 || hit.id.object == 0),
                "a cut-away ordinary chunk was picked"
            );
        }
    }
    assert!(found, "the unclipped chunk behind the plane was not picked");

    // CPU BVH: a ray at the far-side box hits it through the plane; the ordinary chunks there
    // stay cut.
    let target = ORIGIN + Vec3::new(1.7, -0.3, 0.7);
    let from = target + Vec3::new(0.0, -20.0, 0.0);
    let ray = Ray::new(from, target - from).unwrap();
    let hit = scene
        .raycast(ray, &[plane()], 1e9)
        .expect("ray hits the box");
    assert!(
        (hit.hit.point - ORIGIN).x > 0.9,
        "the hit is on the unclipped box behind the plane: {:?}",
        hit.hit.point - ORIGIN
    );
    let past = ORIGIN + Vec3::new(4.7, -3.8, 0.25);
    let ray = Ray::new(past + Vec3::new(0.0, -20.0, 0.0), Vec3::new(0.0, 1.0, 0.0)).unwrap();
    assert!(
        scene.raycast(ray, &[plane()], 1e9).is_none(),
        "cut-away ordinary chunks are still cut for CPU queries"
    );
}

#[test]
fn unclipped_chunks_keep_styles_and_selection_outlines() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    for msaa in [1, 4] {
        let mut h = host(&device, &adapter, msaa);
        for style in [
            iletki_3d::VisualStyle::Technical,
            iletki_3d::VisualStyle::Wireframe,
            iletki_3d::VisualStyle::Shaded,
            iletki_3d::VisualStyle::XRay,
        ] {
            let mut scene = scene_with(reference_meshes([60, 200, 90, 255]), Vec::new(), false);
            scene.set_visual_style(style);
            let whole = render(&device, &queue, &mut h, &mut scene, false);
            let cut = render(&device, &queue, &mut h, &mut scene, true);
            assert_eq!(
                differing(&whole, &cut),
                0,
                "msaa={msaa} {style:?}: the section cut unclipped chunks"
            );
        }
        let (mut scene, ids) =
            scene_with_ids(reference_meshes([60, 200, 90, 255]), Vec::new(), false);
        for id in &ids {
            scene.set_selected(*id, true);
        }
        let whole = render(&device, &queue, &mut h, &mut scene, false);
        let cut = render(&device, &queue, &mut h, &mut scene, true);
        assert_eq!(
            differing(&whole, &cut),
            0,
            "msaa={msaa}: the selection outline of unclipped chunks was cut"
        );
    }
}
