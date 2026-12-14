//! Headless GPU tests for per-chunk rigid transforms, palette-indexed vertex colours and
//! configurable lighting in `Scene3DLayer`.
//!
//! Rotated chunks are compared with the same geometry baked into world space on the CPU, across
//! the storage, packed and direct paths, cluster and GPU culling, sections, caps, transparency,
//! diagnostic views, GPU picking and the CPU BVH. Palette chunks are compared with RGBA chunks of
//! the same colours. Lighting is compared with the untouched default.

#![cfg(not(target_arch = "wasm32"))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{
    DiagnosticView, EdgeStyle, LightingFrame, Material3D, Mesh3D, Scene3DLayer, SceneLighting,
    SectionCapConfig, Vertex3D, palette_index_color,
};
use iletki_core::{
    Bounds3, Camera, PickId, Plane, Quat, RigidTransform3, SpatialQuery, Vec2, Vec3,
};
use iletki_wgpu::{RgbaImage, ViewportConfig, ViewportHost, wgpu};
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
            "requested transforms_palette_lighting test backend is missing"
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
        label: Some("iletki-3d transform test device"),
        required_features: adapter.features() & wanted,
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()
}

fn host(device: &wgpu::Device, adapter: &wgpu::Adapter, px: u32, msaa: u32) -> ViewportHost {
    ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            initial_px: [px, px],
            msaa_samples: msaa,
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
    // Two frames: the first uploads and builds culling state, the second is steady state.
    for _ in 0..2 {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(device, queue, &mut enc, &(), &mut [scene]);
        queue.submit([enc.finish()]);
    }
    host.readback_rgba_blocking(device, queue).unwrap()
}

/// Asserts that two images differ only along a few rasterization edges.
fn assert_close(label: &str, a: &RgbaImage, b: &RgbaImage, max_bad_fraction: f64) {
    assert_eq!((a.width, a.height), (b.width, b.height), "{label}: size");
    let mut bad = 0usize;
    let mut sum = 0u64;
    let mut drawn = 0usize;
    for (pa, pb) in a
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels.as_chunks::<4>().0)
    {
        let d = pa
            .iter()
            .zip(pb)
            .map(|(&x, &y)| x.abs_diff(y))
            .max()
            .unwrap_or(0);
        sum += u64::from(d);
        if d > 24 {
            bad += 1;
        }
        if pa != &a.pixels[..4] {
            drawn += 1;
        }
    }
    let n = (a.width * a.height) as f64;
    let frac = bad as f64 / n;
    let mean = sum as f64 / n;
    assert!(
        drawn as f64 > n * 0.05,
        "{label}: scene must cover the view (drawn={drawn})"
    );
    assert!(
        frac <= max_bad_fraction && mean < 1.0,
        "{label}: bad fraction {frac:.5} (limit {max_bad_fraction}), mean diff {mean:.3}"
    );
}

fn assert_identical(label: &str, a: &RgbaImage, b: &RgbaImage) {
    assert_eq!((a.width, a.height), (b.width, b.height), "{label}: size");
    let diff = a
        .pixels
        .iter()
        .zip(&b.pixels)
        .filter(|(x, y)| x != y)
        .count();
    assert_eq!(diff, 0, "{label}: {diff} channel values differ");
}

const ORIGIN: Vec3 = Vec3::new(661_858.0, 4_491_159.0, 120.0);

fn rotation_a() -> Quat {
    Quat::from_axis_angle(Vec3::new(0.3, -0.5, 0.8), 0.9)
}

fn rotation_b() -> Quat {
    Quat::from_axis_angle(Vec3::new(-0.7, 0.2, 0.4), -1.3)
}

/// Pushes an outward-wound closed box with every face split into `n * n` quads.
fn push_subdivided_box(
    mesh: &mut Mesh3D,
    min: Vec3,
    max: Vec3,
    n: u32,
    color: [u8; 4],
    pick: PickId,
) {
    let p = |x: f64, y: f64, z: f64| Vec3::new(x, y, z);
    let (a, b) = (min, max);
    let faces = [
        [
            p(a.x, a.y, b.z),
            p(b.x, a.y, b.z),
            p(b.x, b.y, b.z),
            p(a.x, b.y, b.z),
        ],
        [
            p(a.x, b.y, a.z),
            p(b.x, b.y, a.z),
            p(b.x, a.y, a.z),
            p(a.x, a.y, a.z),
        ],
        [
            p(b.x, a.y, a.z),
            p(b.x, b.y, a.z),
            p(b.x, b.y, b.z),
            p(b.x, a.y, b.z),
        ],
        [
            p(a.x, b.y, a.z),
            p(a.x, a.y, a.z),
            p(a.x, a.y, b.z),
            p(a.x, b.y, b.z),
        ],
        [
            p(b.x, b.y, a.z),
            p(a.x, b.y, a.z),
            p(a.x, b.y, b.z),
            p(b.x, b.y, b.z),
        ],
        [
            p(a.x, a.y, a.z),
            p(b.x, a.y, a.z),
            p(b.x, a.y, b.z),
            p(a.x, a.y, b.z),
        ],
    ];
    let k = f64::from(n.max(1));
    for (face_idx, [c0, c1, c2, c3]) in faces.into_iter().enumerate() {
        let at = |u: f64, v: f64| {
            let bottom = c0.lerp(c1, u);
            let top = c3.lerp(c2, u);
            bottom.lerp(top, v)
        };
        let sub = PickId::new(pick.layer, pick.object, face_idx as u16);
        for i in 0..n {
            for j in 0..n {
                let (u0, u1) = (f64::from(i) / k, f64::from(i + 1) / k);
                let (v0, v1) = (f64::from(j) / k, f64::from(j + 1) / k);
                mesh.push_quad(at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1), color, sub);
            }
        }
    }
}

/// An L-shaped part (two closed boxes with edges) or a dense box for the clustered path.
fn part_local(color: [u8; 4], object: u32, dense: bool) -> Mesh3D {
    let mut m = Mesh3D::at_origin(Vec3::ZERO);
    let edge = [20, 24, 30, 255];
    if dense {
        push_subdivided_box(
            &mut m,
            Vec3::new(-1.2, -0.8, -0.6),
            Vec3::new(1.2, 0.8, 0.6),
            14,
            color,
            PickId::new(1, object, 0),
        );
    } else {
        m.push_box_with_edges(
            Vec3::new(-0.6, -0.3, -0.3),
            Vec3::new(0.6, 0.3, 0.3),
            color,
            edge,
            PickId::new(1, object, 0),
            true,
        );
        m.push_box_with_edges(
            Vec3::new(0.3, 0.3, -0.3),
            Vec3::new(0.6, 0.9, 0.5),
            color,
            edge,
            PickId::new(1, object, 0),
            true,
        );
    }
    m.set_closed_solid(true);
    m
}

/// Bakes `transform`'s rotation into a local mesh and anchors it at the translation.
fn bake(local: &Mesh3D, transform: &RigidTransform3) -> Mesh3D {
    let mut out = local.clone();
    out.origin = transform.translation;
    let map = |v: &mut Vertex3D| {
        let p = Vec3::new(
            f64::from(v.position[0]),
            f64::from(v.position[1]),
            f64::from(v.position[2]),
        );
        let n = Vec3::new(
            f64::from(v.normal[0]),
            f64::from(v.normal[1]),
            f64::from(v.normal[2]),
        );
        v.position = transform.rotation.rotate(p).to_f32();
        v.normal = transform.rotation.rotate(n).to_f32();
    };
    out.vertices.iter_mut().for_each(map);
    out.edges.iter_mut().for_each(map);
    out.local_bounds = Bounds3::EMPTY;
    for v in out.vertices.iter().chain(&out.edges) {
        out.local_bounds.include(Vec3::new(
            f64::from(v.position[0]),
            f64::from(v.position[1]),
            f64::from(v.position[2]),
        ));
    }
    out
}

struct Part {
    transform: RigidTransform3,
    color: [u8; 4],
    dense: bool,
}

fn parts(count: u32) -> Vec<Part> {
    (0..count)
        .map(|i| {
            let x = f64::from(i % 8) * 2.1 - 7.4;
            let y = f64::from((i / 8) % 8) * 2.1 - 7.4;
            let z = f64::from(i / 64) * 2.0;
            let rotation = if i % 3 == 0 {
                rotation_a()
            } else if i % 3 == 1 {
                rotation_b()
            } else {
                Quat::from_axis_angle(Vec3::new(0.1, 1.0, 0.2), f64::from(i) * 0.37)
            };
            Part {
                transform: RigidTransform3::new(rotation, ORIGIN + Vec3::new(x, y, z)),
                color: [
                    (60 + (i * 37) % 180) as u8,
                    (90 + (i * 53) % 150) as u8,
                    (200 - (i * 29) % 120) as u8,
                    255,
                ],
                dense: i % 11 == 0,
            }
        })
        .collect()
}

/// Builds the rotated scene (`baked == false`) or its CPU-baked reference.
fn build(parts: &[Part], baked: bool) -> (Scene3DLayer, Vec<iletki_3d::Chunk3DId>) {
    let mut scene = Scene3DLayer::new(1);
    let mut ids = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let local = part_local(part.color, i as u32 + 1, part.dense);
        if baked {
            ids.push(scene.insert(bake(&local, &part.transform)));
        } else {
            let id = scene.insert(local);
            scene.set_transform(id, part.transform);
            ids.push(id);
        }
    }
    (scene, ids)
}

fn camera() -> Camera {
    Camera::perspective_3d(
        ORIGIN + Vec3::new(3.0, -16.0, 11.0),
        ORIGIN + Vec3::new(0.0, 0.0, 0.5),
        Vec3::Z,
        50.0_f64.to_radians(),
        0.05,
    )
}

fn sample_picks(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    scene: &mut Scene3DLayer,
    px: u32,
) -> Vec<Option<(PickId, Vec3)>> {
    let step = px / 12;
    let mut out = Vec::new();
    for j in 0..12 {
        for i in 0..12 {
            let x = i * step + step / 2;
            let y = j * step + step / 2;
            let hits = host
                .pick_rect_blocking(device, queue, &(), &mut [scene], [x, y, 1, 1])
                .unwrap();
            out.push(
                hits.first()
                    .map(|h| (h.id, h.world_pos.unwrap_or(Vec3::ZERO))),
            );
        }
    }
    out
}

fn assert_picks_match(
    label: &str,
    a: &[Option<(PickId, Vec3)>],
    b: &[Option<(PickId, Vec3)>],
    min_hits: usize,
) {
    let mut same = 0usize;
    let mut hits = 0usize;
    for (pa, pb) in a.iter().zip(b) {
        match (pa, pb) {
            (Some((ia, wa)), Some((ib, wb))) if ia == ib => {
                same += 1;
                hits += 1;
                assert!(
                    wa.approx_eq(*wb, 2e-3),
                    "{label}: pick world positions differ: {wa:?} vs {wb:?}"
                );
            }
            (None, None) => same += 1,
            (Some(_), _) | (_, Some(_)) => hits += 1,
        }
    }
    assert!(hits >= min_hits, "{label}: too few pick hits ({hits})");
    assert!(
        same * 100 >= a.len() * 98,
        "{label}: only {same}/{} picks agree",
        a.len()
    );
}

#[test]
fn rotated_chunks_match_cpu_baked_geometry_across_render_paths_sections_and_picks() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let px = 320;
    let set = parts(72);
    let (mut rotated, _) = build(&set, false);
    let (mut baked, _) = build(&set, true);
    let cam = camera();

    for msaa in [1, 4] {
        let mut h_rot = host(&device, &adapter, px, msaa);
        let mut h_bak = host(&device, &adapter, px, msaa);
        *h_rot.camera_mut() = cam.clone();
        *h_bak.camera_mut() = cam.clone();
        let a = render(&device, &queue, &mut h_rot, &mut rotated);
        let b = render(&device, &queue, &mut h_bak, &mut baked);
        assert_close(&format!("plain msaa={msaa}"), &a, &b, 0.004);

        // Picks: ids and reconstructed world points agree.
        let pa = sample_picks(&device, &queue, &mut h_rot, &mut rotated, px);
        let pb = sample_picks(&device, &queue, &mut h_bak, &mut baked, px);
        assert_picks_match(&format!("picks msaa={msaa}"), &pa, &pb, 40);

        // Normal-cone backface culling on closed solids.
        rotated.set_backface_culling(true);
        baked.set_backface_culling(true);
        let a = render(&device, &queue, &mut h_rot, &mut rotated);
        let b = render(&device, &queue, &mut h_bak, &mut baked);
        assert_close(&format!("backface msaa={msaa}"), &a, &b, 0.004);
        rotated.set_backface_culling(false);
        baked.set_backface_culling(false);

        // Section plane with caps: cut through rotated parts.
        let mut cut = cam.clone();
        cut.set_clip_planes(&[Plane::from_normal_point(
            Vec3::new(0.6, 0.3, -0.2),
            ORIGIN + Vec3::new(0.3, 0.0, 0.0),
        )
        .unwrap()]);
        *h_rot.camera_mut() = cut.clone();
        *h_bak.camera_mut() = cut.clone();
        rotated.set_section_caps(SectionCapConfig::default());
        baked.set_section_caps(SectionCapConfig::default());
        let a = render(&device, &queue, &mut h_rot, &mut rotated);
        let b = render(&device, &queue, &mut h_bak, &mut baked);
        assert_close(&format!("section+caps msaa={msaa}"), &a, &b, 0.006);
        let pa = sample_picks(&device, &queue, &mut h_rot, &mut rotated, px);
        let pb = sample_picks(&device, &queue, &mut h_bak, &mut baked, px);
        assert_picks_match(&format!("section picks msaa={msaa}"), &pa, &pb, 12);

        // Normals diagnostic: normals are rotated in every style path.
        *h_rot.camera_mut() = cam.clone();
        *h_bak.camera_mut() = cam.clone();
        rotated.set_diagnostic_view(DiagnosticView::Normals);
        baked.set_diagnostic_view(DiagnosticView::Normals);
        let a = render(&device, &queue, &mut h_rot, &mut rotated);
        let b = render(&device, &queue, &mut h_bak, &mut baked);
        assert_close(&format!("normals msaa={msaa}"), &a, &b, 0.006);
        rotated.set_diagnostic_view(DiagnosticView::None);
        baked.set_diagnostic_view(DiagnosticView::None);
    }

    // Transparency (WBOIT): every third part is translucent.
    let (mut rotated, rot_ids) = build(&set, false);
    let (mut baked, bak_ids) = build(&set, true);
    for (i, (&r, &b)) in rot_ids.iter().zip(&bak_ids).enumerate() {
        if i % 3 == 0 {
            rotated.set_chunk_opacity(r, 0.45);
            baked.set_chunk_opacity(b, 0.45);
        }
    }
    rotated.set_oit_enabled(true);
    baked.set_oit_enabled(true);
    let mut h_rot = host(&device, &adapter, px, 4);
    let mut h_bak = host(&device, &adapter, px, 4);
    *h_rot.camera_mut() = cam.clone();
    *h_bak.camera_mut() = cam.clone();
    let a = render(&device, &queue, &mut h_rot, &mut rotated);
    let b = render(&device, &queue, &mut h_bak, &mut baked);
    assert_close("oit", &a, &b, 0.006);
}

#[cfg(feature = "profiling")]
#[test]
fn rotated_chunks_match_baked_geometry_on_the_uniform_fallback_path() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let set = parts(40);
    for (storage, batch) in [(false, true), (false, false), (true, false)] {
        let (mut rotated, _) = build(&set, false);
        let (mut baked, _) = build(&set, true);
        for scene in [&mut rotated, &mut baked] {
            scene.set_profile_storage_transforms(storage);
            scene.set_profile_batch_geometry(batch);
        }
        let mut h_rot = host(&device, &adapter, 256, 4);
        let mut h_bak = host(&device, &adapter, 256, 4);
        *h_rot.camera_mut() = camera();
        *h_bak.camera_mut() = camera();
        let a = render(&device, &queue, &mut h_rot, &mut rotated);
        let b = render(&device, &queue, &mut h_bak, &mut baked);
        assert_close(&format!("storage={storage} batch={batch}"), &a, &b, 0.005);
    }
}

#[test]
fn gpu_culling_and_hiz_keep_rotated_chunks_identical_to_cpu_culling() {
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
    let Some((ref_device, ref_queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    // 1100 rotated parts (above the GPU culling activation threshold) behind a rotated wall.
    let build_scene = || {
        let mut scene = Scene3DLayer::new(1);
        let mut wall = Mesh3D::at_origin(Vec3::ZERO);
        wall.push_box(
            Vec3::new(-14.0, -0.3, -1.0),
            Vec3::new(14.0, 0.3, 9.0),
            [160, 150, 140, 255],
            PickId::new(1, 9_999, 0),
            false,
        );
        let wall_id = scene.insert(wall);
        scene.set_transform(
            wall_id,
            RigidTransform3::new(Quat::from_axis_angle(Vec3::Z, 0.15), ORIGIN),
        );
        let mut ids = vec![wall_id];
        for i in 0..1100u32 {
            let mut m = part_local(
                [
                    (80 + (i * 17) % 160) as u8,
                    (60 + (i * 31) % 180) as u8,
                    140,
                    255,
                ],
                i + 1,
                i % 97 == 0,
            );
            m.origin = Vec3::ZERO;
            let id = scene.insert(m);
            let x = f64::from(i % 26) * 0.95 - 12.0;
            let y = 2.5 + f64::from((i / 26) % 20) * 1.0;
            let z = f64::from(i / 520) * 2.4;
            scene.set_transform(
                id,
                RigidTransform3::new(
                    Quat::from_axis_angle(Vec3::new(0.2, 0.5, 1.0), f64::from(i) * 0.61),
                    ORIGIN + Vec3::new(x, y, z),
                ),
            );
            ids.push(id);
        }
        scene.set_backface_culling(true);
        (scene, ids)
    };
    let (mut gpu_scene, gpu_ids) = build_scene();
    let (mut ref_scene, ref_ids) = build_scene();
    let mut gpu_host = host(&gpu_device, &adapter, 256, 4);
    let mut ref_host = host(&ref_device, &adapter, 256, 4);
    let views = [
        Camera::perspective_3d(
            ORIGIN + Vec3::new(0.0, -7.0, 3.0),
            ORIGIN + Vec3::new(0.0, 4.0, 2.0),
            Vec3::Z,
            55.0_f64.to_radians(),
            0.1,
        ),
        Camera::perspective_3d(
            ORIGIN + Vec3::new(2.0, 30.0, 14.0),
            ORIGIN + Vec3::new(0.0, 8.0, 1.5),
            Vec3::Z,
            55.0_f64.to_radians(),
            0.1,
        ),
        Camera::perspective_3d(
            ORIGIN + Vec3::new(-20.0, -2.0, 7.0),
            ORIGIN + Vec3::new(0.0, 8.0, 1.5),
            Vec3::Z,
            55.0_f64.to_radians(),
            0.1,
        ),
    ];
    for (step, cam) in views.iter().enumerate() {
        *gpu_host.camera_mut() = cam.clone();
        *ref_host.camera_mut() = cam.clone();
        // Several frames so two-phase Hi-Z converges on the new view.
        let _ = render(&gpu_device, &gpu_queue, &mut gpu_host, &mut gpu_scene);
        let a = render(&gpu_device, &gpu_queue, &mut gpu_host, &mut gpu_scene);
        let b = render(&ref_device, &ref_queue, &mut ref_host, &mut ref_scene);
        assert_close(&format!("gpu cull view {step}"), &a, &b, 0.0005);

        // Rotate a group of parts between frames: transforms only, no geometry change.
        for (k, (&g, &r)) in gpu_ids.iter().zip(&ref_ids).enumerate().skip(1).step_by(7) {
            let t = RigidTransform3::new(
                Quat::from_axis_angle(Vec3::X, 0.4 + step as f64 + k as f64 * 0.01),
                gpu_scene.transform(g).unwrap().translation,
            );
            gpu_scene.set_transform(g, t);
            ref_scene.set_transform(r, t);
        }
    }
}

#[test]
fn transforms_update_after_upload_across_viewports_and_match_cpu_bvh_queries() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let set = parts(24);
    let (mut rotated, ids) = build(&set, false);
    rotated.set_cpu_bvh_enabled(true);
    let mut h_a = host(&device, &adapter, 256, 4);
    let mut h_b = host(&device, &adapter, 256, 4);
    let cam_a = camera();
    let cam_b = Camera::perspective_3d(
        ORIGIN + Vec3::new(-14.0, 9.0, 8.0),
        ORIGIN,
        Vec3::Z,
        45.0_f64.to_radians(),
        0.05,
    );
    *h_a.camera_mut() = cam_a.clone();
    *h_b.camera_mut() = cam_b.clone();
    // Upload once (CPU meshes are released after upload).
    let _ = render(&device, &queue, &mut h_a, &mut rotated);
    let _ = render(&device, &queue, &mut h_b, &mut rotated);

    // New placements for every part, applied after upload.
    let moved: Vec<Part> = set
        .iter()
        .enumerate()
        .map(|(i, p)| Part {
            transform: RigidTransform3::new(
                p.transform
                    .rotation
                    .mul_quat(Quat::from_axis_angle(Vec3::Y, 0.8)),
                p.transform.translation + Vec3::new(0.25 * (i % 3) as f64, 0.5, 0.0),
            ),
            color: p.color,
            dense: p.dense,
        })
        .collect();
    for (id, p) in ids.iter().zip(&moved) {
        rotated.set_transform(*id, p.transform);
        assert_eq!(rotated.transform(*id), Some(p.transform));
    }
    let (mut baked, _) = build(&moved, true);
    baked.set_cpu_bvh_enabled(true);
    let mut r_a = host(&device, &adapter, 256, 4);
    let mut r_b = host(&device, &adapter, 256, 4);
    *r_a.camera_mut() = cam_a.clone();
    *r_b.camera_mut() = cam_b.clone();
    for (label, h, r) in [
        ("view a", &mut h_a, &mut r_a),
        ("view b", &mut h_b, &mut r_b),
    ] {
        let a = render(&device, &queue, h, &mut rotated);
        let b = render(&device, &queue, r, &mut baked);
        assert_close(label, &a, &b, 0.004);
    }

    // CPU BVH raycasts and spatial-query rays agree with the baked BVH.
    let vp = Vec2::new(256.0, 256.0);
    let mut hits = 0;
    for j in 0..16 {
        for i in 0..16 {
            let px = Vec2::new(8.0 + f64::from(i) * 15.0, 8.0 + f64::from(j) * 15.0);
            let a = rotated.raycast_screen(&cam_a, px, vp);
            let b = baked.raycast_screen(&cam_a, px, vp);
            assert_eq!(a.is_some(), b.is_some(), "raycast presence at {px:?}");
            if let (Some(a), Some(b)) = (a, b) {
                hits += 1;
                assert_eq!(a.hit.pick_id, b.hit.pick_id);
                assert!(
                    (a.hit.t - b.hit.t).abs() < 1e-5,
                    "t {} vs {}",
                    a.hit.t,
                    b.hit.t
                );
                assert!(a.hit.point.approx_eq(b.hit.point, 1e-5));
                assert!(a.hit.normal.approx_eq(b.hit.normal, 1e-5));
            }
        }
    }
    assert!(hits > 30, "expected BVH hits, got {hits}");
    let ray = cam_a.screen_ray(Vec2::new(128.0, 128.0), vp).unwrap();
    let qa = SpatialQuery::raycast(&mut rotated, ray, &[], f64::INFINITY);
    let qb = SpatialQuery::raycast(&mut baked, ray, &[], f64::INFINITY);
    assert_eq!(qa.map(|h| h.pick_id), qb.map(|h| h.pick_id));

    // Hostile transforms are ignored; non-unit rotations are normalized.
    let before = rotated.transform(ids[0]);
    rotated.set_transform(
        ids[0],
        RigidTransform3 {
            rotation: Quat::IDENTITY,
            translation: Vec3::new(f64::NAN, 0.0, 0.0),
        },
    );
    rotated.set_transform(
        ids[0],
        RigidTransform3 {
            rotation: Quat {
                x: f64::INFINITY,
                y: 0.0,
                z: 0.0,
                w: 1.0,
            },
            translation: ORIGIN,
        },
    );
    assert_eq!(rotated.transform(ids[0]), before);
    rotated.set_transform(
        ids[0],
        RigidTransform3 {
            rotation: Quat {
                x: 0.0,
                y: 0.0,
                z: 3.0,
                w: 4.0,
            },
            translation: ORIGIN,
        },
    );
    let q = rotated.transform(ids[0]).unwrap().rotation;
    assert!(((q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) - 1.0).abs() < 1e-12);
    // Removed chunks report no transform.
    rotated.remove(ids[1]);
    assert_eq!(rotated.transform(ids[1]), None);
    let _ = render(&device, &queue, &mut h_a, &mut rotated);
}

#[test]
fn identity_transform_is_pixel_identical_to_plain_insert() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let mk = |with_transform: bool| {
        let mut scene = Scene3DLayer::new(1);
        for (i, p) in parts(30).iter().enumerate() {
            let mut m = part_local(p.color, i as u32 + 1, p.dense);
            m.origin = p.transform.translation;
            let id = scene.insert(m);
            if with_transform {
                scene.set_transform(
                    id,
                    RigidTransform3::from_translation(p.transform.translation),
                );
            }
        }
        scene
    };
    let mut a = mk(false);
    let mut b = mk(true);
    let mut ha = host(&device, &adapter, 256, 4);
    let mut hb = host(&device, &adapter, 256, 4);
    *ha.camera_mut() = camera();
    *hb.camera_mut() = camera();
    let ia = render(&device, &queue, &mut ha, &mut a);
    let ib = render(&device, &queue, &mut hb, &mut b);
    assert_identical("identity transform", &ia, &ib);
}

/// A grid of boxes, each with one colour per box, in RGBA or palette form.
fn palette_scene(palette: Option<&[[u8; 4]]>, colors: &[[u8; 4]]) -> Scene3DLayer {
    let mut scene = Scene3DLayer::new(1);
    if let Some(p) = palette {
        scene.set_palette(p);
    }
    for (i, &rgba) in colors.iter().enumerate() {
        let x = (i % 6) as f64 * 1.6 - 4.0;
        let y = (i / 6) as f64 * 1.6 - 4.0;
        let (face, edge) = if palette.is_some() {
            (
                palette_index_color(i as u32 * 2),
                palette_index_color(i as u32 * 2 + 1),
            )
        } else {
            (rgba, [rgba[0] / 3, rgba[1] / 3, rgba[2] / 3, 255])
        };
        let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(x, y, 0.0));
        m.push_box_with_edges(
            Vec3::new(-0.5, -0.5, 0.0),
            Vec3::new(0.5, 0.5, 0.4 + (i % 4) as f64 * 0.3),
            face,
            edge,
            PickId::new(1, i as u32 + 1, 0),
            false,
        );
        if palette.is_some() {
            scene.insert_palette_indexed(m);
        } else {
            scene.insert(m);
        }
    }
    scene
}

fn palette_for(colors: &[[u8; 4]]) -> Vec<[u8; 4]> {
    colors
        .iter()
        .flat_map(|&c| [c, [c[0] / 3, c[1] / 3, c[2] / 3, 255]])
        .collect()
}

#[test]
fn palette_colors_match_rgba_and_recolor_without_reupload() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let mut colors: Vec<[u8; 4]> = (0..36u32)
        .map(|i| {
            [
                (40 + i * 6) as u8,
                (200 - i * 4) as u8,
                (90 + (i * 13) % 150) as u8,
                255,
            ]
        })
        .collect();
    let cam = Camera::perspective_3d(
        ORIGIN + Vec3::new(2.0, -9.0, 7.0),
        ORIGIN + Vec3::new(0.0, 0.0, 0.2),
        Vec3::Z,
        50.0_f64.to_radians(),
        0.05,
    );
    for msaa in [1, 4] {
        let pal = palette_for(&colors);
        let mut p_scene = palette_scene(Some(&pal), &colors);
        let mut r_scene = palette_scene(None, &colors);
        let mut hp = host(&device, &adapter, 256, msaa);
        let mut hr = host(&device, &adapter, 256, msaa);
        *hp.camera_mut() = cam.clone();
        *hr.camera_mut() = cam.clone();
        let a = render(&device, &queue, &mut hp, &mut p_scene);
        let b = render(&device, &queue, &mut hr, &mut r_scene);
        assert_identical(&format!("palette vs rgba msaa={msaa}"), &a, &b);

        // Recolour three boxes through the palette (vertices were released after upload).
        for &k in &[0usize, 7, 20] {
            colors[k] = [250, 30, 20, 255];
            assert!(p_scene.set_palette_color(k as u32 * 2, colors[k]));
            let c = colors[k];
            assert!(
                p_scene.set_palette_color(k as u32 * 2 + 1, [c[0] / 3, c[1] / 3, c[2] / 3, 255])
            );
        }
        let mut r_scene = palette_scene(None, &colors);
        let a = render(&device, &queue, &mut hp, &mut p_scene);
        let b = render(&device, &queue, &mut hr, &mut r_scene);
        assert_identical(&format!("recolour msaa={msaa}"), &a, &b);

        // Translucent palette entries route the chunk through WBOIT like vertex alpha.
        colors[3][3] = 110;
        colors[9][3] = 140;
        assert!(p_scene.set_palette_color(6, colors[3]));
        assert!(p_scene.set_palette_color(18, colors[9]));
        p_scene.set_oit_enabled(true);
        let mut r_scene = palette_scene(None, &colors);
        r_scene.set_oit_enabled(true);
        let a = render(&device, &queue, &mut hp, &mut p_scene);
        let b = render(&device, &queue, &mut hr, &mut r_scene);
        assert_identical(&format!("translucent palette msaa={msaa}"), &a, &b);

        // Back to opaque.
        colors[3][3] = 255;
        colors[9][3] = 255;
        p_scene.set_palette(&palette_for(&colors));
        let mut r_scene = palette_scene(None, &colors);
        r_scene.set_oit_enabled(true);
        let a = render(&device, &queue, &mut hp, &mut p_scene);
        let b = render(&device, &queue, &mut hr, &mut r_scene);
        assert_identical(&format!("opaque again msaa={msaa}"), &a, &b);
        colors = (0..36u32)
            .map(|i| {
                [
                    (40 + i * 6) as u8,
                    (200 - i * 4) as u8,
                    (90 + (i * 13) % 150) as u8,
                    255,
                ]
            })
            .collect();
    }
}

#[test]
fn palette_handles_growth_out_of_range_indices_and_rotation_together() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let cam = camera();
    // Entry 2500 lives on the third palette texture row.
    let mut big = vec![[0u8, 0, 0, 255]; 3000];
    big[2500] = [10, 220, 30, 255];
    let mk = |palette: bool, index_color: [u8; 4], rgba: [u8; 4]| {
        let mut scene = Scene3DLayer::new(1);
        if palette {
            scene.set_palette(&big);
        }
        let mut m = part_local(if palette { index_color } else { rgba }, 1, true);
        m.origin = ORIGIN;
        let id = if palette {
            scene.insert_palette_indexed(m)
        } else {
            scene.insert(m)
        };
        scene.set_transform(id, RigidTransform3::new(rotation_a(), ORIGIN));
        scene
    };
    let mut hp = host(&device, &adapter, 256, 4);
    let mut hr = host(&device, &adapter, 256, 4);
    *hp.camera_mut() = cam.clone();
    *hr.camera_mut() = cam.clone();
    let mut a_scene = mk(true, palette_index_color(2500), [0; 4]);
    let mut b_scene = mk(false, [0; 4], [10, 220, 30, 255]);
    let a = render(&device, &queue, &mut hp, &mut a_scene);
    let b = render(&device, &queue, &mut hr, &mut b_scene);
    assert_identical("palette row 3 + rotation", &a, &b);

    // Out-of-range indices draw opaque mid grey.
    let mut a_scene = mk(true, palette_index_color(9_000_000), [0; 4]);
    let mut b_scene = mk(false, [0; 4], [128, 128, 128, 255]);
    let a = render(&device, &queue, &mut hp, &mut a_scene);
    let b = render(&device, &queue, &mut hr, &mut b_scene);
    assert_identical("out-of-range index", &a, &b);
    assert_eq!(a_scene.palette_len(), 3000);
    assert_eq!(a_scene.palette_color(2500), Some([10, 220, 30, 255]));
    assert!(!a_scene.set_palette_color(3000, [0; 4]));
}

#[test]
fn lighting_defaults_are_bit_exact_and_custom_lighting_is_reversible() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let mk = || {
        let (mut scene, ids) = build(&parts(30), false);
        // Mix default shading, a custom material and a translucent chunk.
        let mat = scene.insert_material(Material3D {
            metallic: 0.6,
            roughness: 0.3,
            ..Material3D::DEFAULT
        });
        scene.set_chunk_material(ids[2], mat);
        scene.set_chunk_opacity(ids[4], 0.5);
        scene.set_oit_enabled(true);
        scene
    };
    let mut untouched = mk();
    let mut scene = mk();
    let mut hu = host(&device, &adapter, 256, 4);
    let mut hs = host(&device, &adapter, 256, 4);
    *hu.camera_mut() = camera();
    *hs.camera_mut() = camera();
    let reference = render(&device, &queue, &mut hu, &mut untouched);

    scene.set_lighting(SceneLighting::default());
    let same = render(&device, &queue, &mut hs, &mut scene);
    assert_identical("default lighting", &reference, &same);

    let mut warm = SceneLighting::default();
    warm.key_color = [1.0, 0.75, 0.5];
    warm.key_intensity = 0.7;
    warm.sky_color = [0.6, 0.7, 1.0];
    warm.headlight_intensity = 0.05;
    warm.specular_power = 12.0;
    scene.set_lighting(warm);
    assert_eq!(scene.lighting(), warm);
    let lit = render(&device, &queue, &mut hs, &mut scene);
    let changed = reference
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(lit.pixels.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed > 2000,
        "custom lighting must change shading ({changed} px)"
    );

    // Values equal to the defaults go back to the fixed shader path.
    scene.set_lighting(SceneLighting::default());
    let back = render(&device, &queue, &mut hs, &mut scene);
    assert_identical("restored lighting", &reference, &back);

    // Hostile values are sanitized instead of reaching the GPU.
    let mut hostile = SceneLighting::default();
    hostile.key_direction = [f32::NAN, 0.0, 0.0];
    hostile.max_diffuse = -1.0;
    scene.set_lighting(hostile);
    assert_eq!(scene.lighting(), SceneLighting::default());
    let sanitized = render(&device, &queue, &mut hs, &mut scene);
    assert_identical("sanitized lighting", &reference, &sanitized);
}

#[test]
fn display_space_lighting_scales_stored_colours_on_srgb_targets() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let color = [200u8, 120, 40, 255];
    let mut mesh = Mesh3D::at_origin(ORIGIN);
    mesh.push_box(
        Vec3::new(-5.0, -5.0, -1.0),
        Vec3::new(5.0, 5.0, 0.0),
        color,
        PickId::new(1, 1, 0),
        true,
    );
    mesh.set_closed_solid(true);
    let mut scene = Scene3DLayer::new(1);
    scene.insert(mesh);
    // Ambient only: every top-face pixel is the colour times 0.5.
    let mut l = SceneLighting::default();
    l.key_intensity = 0.0;
    l.fill_intensity = 0.0;
    l.headlight_intensity = 0.0;
    l.specular_intensity = 0.0;
    l.sky_intensity = 0.5;
    l.ground_intensity = 0.5;
    l.max_diffuse = 8.0;
    let mut h = host(&device, &adapter, 64, 1);
    *h.camera_mut() = Camera::ortho_3d(
        ORIGIN + Vec3::new(0.0, 0.0, 10.0),
        ORIGIN,
        Vec3::Y,
        4.0,
        0.1,
        50.0,
    );
    let centre = |img: &RgbaImage| {
        let i = ((img.height / 2 * img.width + img.width / 2) * 4) as usize;
        [img.pixels[i], img.pixels[i + 1], img.pixels[i + 2]]
    };
    scene.set_lighting(l);
    let linear = centre(&render(&device, &queue, &mut h, &mut scene));
    l.display_space = true;
    scene.set_lighting(l);
    let display = centre(&render(&device, &queue, &mut h, &mut scene));

    let srgb = ViewportConfig::default().color_format.is_srgb();
    let decode = |c: f64| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let encode = |c: f64| {
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    };
    for k in 0..3 {
        let stored = f64::from(color[k]) / 255.0;
        let want_display = stored * 0.5 * 255.0;
        let want_linear = if srgb {
            encode(decode(stored) * 0.5) * 255.0
        } else {
            want_display
        };
        assert!(
            (f64::from(display[k]) - want_display).abs() <= 1.5,
            "display-space channel {k}: {display:?}, want {want_display:.1}"
        );
        assert!(
            (f64::from(linear[k]) - want_linear).abs() <= 1.5,
            "linear channel {k}: {linear:?}, want {want_linear:.1}"
        );
    }
    if srgb {
        assert_ne!(
            display, linear,
            "display-space shading must differ on sRGB targets"
        );
    }
}

#[test]
fn view_axis_headlight_is_one_direction_per_view() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    // A wide plate facing up, seen from above: in perspective each fragment's direction to the
    // eye differs across it, the view axis does not.
    let mut mesh = Mesh3D::at_origin(ORIGIN);
    mesh.push_box(
        Vec3::new(-6.0, -6.0, -1.0),
        Vec3::new(6.0, 6.0, 0.0),
        [180, 180, 180, 255],
        PickId::new(1, 1, 0),
        true,
    );
    mesh.set_closed_solid(true);
    let mut scene = Scene3DLayer::new(1);
    scene.insert(mesh);
    let mut l = SceneLighting::default();
    l.key_intensity = 0.0;
    l.fill_intensity = 0.0;
    l.sky_intensity = 0.0;
    l.ground_intensity = 0.0;
    l.specular_intensity = 0.0;
    l.headlight_intensity = 0.9;
    l.max_diffuse = 8.0;
    let mut h = host(&device, &adapter, 64, 1);
    let spread = |img: &RgbaImage| {
        let px = |x: u32, y: u32| img.pixels[((y * img.width + x) * 4) as usize];
        let samples = [px(32, 32), px(8, 32), px(56, 32), px(32, 8), px(32, 56)];
        samples.iter().max().unwrap() - samples.iter().min().unwrap()
    };
    *h.camera_mut() = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.0, 0.0, 6.0),
        ORIGIN,
        Vec3::Y,
        70.0_f64.to_radians(),
        0.05,
    );
    scene.set_lighting(l);
    let per_fragment = render(&device, &queue, &mut h, &mut scene);
    l.headlight_from_view_axis = true;
    scene.set_lighting(l);
    let per_view = render(&device, &queue, &mut h, &mut scene);
    assert!(
        spread(&per_fragment) >= 8,
        "per-fragment headlight varies across the plate"
    );
    assert!(
        spread(&per_view) <= 1,
        "view-axis headlight is uniform: {}",
        spread(&per_view)
    );

    // Orthographic: the view axis is uniform there too (the per-fragment form aims at the eye
    // point, which is at a finite distance).
    *h.camera_mut() = Camera::ortho_3d(
        ORIGIN + Vec3::new(0.0, 0.0, 6.0),
        ORIGIN,
        Vec3::Y,
        8.0,
        0.1,
        50.0,
    );
    let ortho = render(&device, &queue, &mut h, &mut scene);
    assert!(
        spread(&ortho) <= 1,
        "orthographic view-axis headlight: {}",
        spread(&ortho)
    );
}

#[test]
fn zero_normals_are_drawn_unlit_under_custom_lighting() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    // An opaque quad and a translucent one beside it, both with zero normals, facing the camera.
    let quad = |x0: f64, color: [u8; 4]| {
        let v = |x: f64, y: f64| Vertex3D::new([x as f32, y as f32, 0.0], [0.0; 3], color);
        [
            v(x0, -2.0),
            v(x0 + 3.0, -2.0),
            v(x0 + 3.0, 2.0),
            v(x0, -2.0),
            v(x0 + 3.0, 2.0),
            v(x0, 2.0),
        ]
    };
    let mut mesh = Mesh3D::at_origin(ORIGIN);
    mesh.vertices.extend(quad(-3.5, [200, 120, 40, 255]));
    let mut glass = Mesh3D::at_origin(ORIGIN);
    glass.vertices.extend(quad(0.5, [40, 160, 220, 110]));
    for m in [&mut mesh, &mut glass] {
        m.local_bounds =
            Bounds3::from_corners(Vec3::new(-3.5, -2.0, 0.0), Vec3::new(3.5, 2.0, 0.0));
    }
    let mut scene = Scene3DLayer::new(1);
    scene.insert(mesh);
    scene.insert(glass);
    let mut h = host(&device, &adapter, 64, 1);
    *h.camera_mut() = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.0, 0.0, 9.0),
        ORIGIN,
        Vec3::Y,
        60.0_f64.to_radians(),
        0.05,
    );
    let px = |img: &RgbaImage, x: u32| {
        let i = ((32 * img.width + x) * 4) as usize;
        [img.pixels[i], img.pixels[i + 1], img.pixels[i + 2]]
    };
    // Two very different lightings, linear and display-space: the same flat colours.
    let mut bright = SceneLighting::default();
    bright.key_intensity = 2.0;
    bright.headlight_intensity = 0.9;
    bright.specular_intensity = 0.5;
    let mut dim = SceneLighting::default();
    dim.key_intensity = 0.1;
    dim.fill_intensity = 0.0;
    dim.sky_intensity = 0.1;
    dim.display_space = true;
    dim.headlight_from_view_axis = true;
    scene.set_lighting(bright);
    let a = render(&device, &queue, &mut h, &mut scene);
    scene.set_lighting(dim);
    let b = render(&device, &queue, &mut h, &mut scene);
    let (opaque, translucent) = (px(&a, 14), px(&a, 46));
    for (c, want) in opaque.iter().zip([200u8, 120, 40]) {
        assert!(c.abs_diff(want) <= 1, "unlit opaque colour {opaque:?}");
    }
    assert_eq!(px(&b, 14), opaque, "opaque: independent of the lighting");
    assert_eq!(
        px(&b, 46),
        translucent,
        "translucent: independent of the lighting"
    );
    assert!(
        translucent[2] > translucent[0],
        "the translucent quad is drawn ({translucent:?})"
    );
}

#[test]
fn view_frame_lighting_tracks_orbit_and_isolates_multi_viewport_state_in_one_encoder() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let mut mesh = Mesh3D::at_origin(ORIGIN);
    mesh.push_box_with_edges(
        Vec3::new(-1.5, -1.5, -1.5),
        Vec3::new(1.5, 1.5, 1.5),
        [200, 200, 200, 255],
        [20, 20, 20, 255],
        PickId::new(1, 1, 0),
        true,
    );
    let mut scene = Scene3DLayer::new(1);
    scene.insert(mesh);
    scene.set_edge_style(EdgeStyle::new(2.0));

    let cam_front = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.0, 0.0, 7.0),
        ORIGIN,
        Vec3::Y,
        45.0_f64.to_radians(),
        0.05,
    );
    let cam_back = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.0, 0.0, -7.0),
        ORIGIN,
        Vec3::Y,
        45.0_f64.to_radians(),
        0.05,
    );
    let cam_ortho_back = Camera::ortho_3d(
        ORIGIN + Vec3::new(0.0, 0.0, -7.0),
        ORIGIN,
        Vec3::Y,
        5.0,
        0.05,
        50.0,
    );

    let center_luma = |img: &RgbaImage| -> u32 {
        let i = (((img.height / 2) * img.width + (img.width / 2)) * 4) as usize;
        u32::from(img.pixels[i]) + u32::from(img.pixels[i + 1]) + u32::from(img.pixels[i + 2])
    };

    // Part A: LightingFrame::View follows camera orbit without calling set_lighting again.
    let mut view_key = SceneLighting::default();
    view_key.frame = LightingFrame::View;
    view_key.key_direction = [0.0, 0.0, 1.0];
    view_key.key_intensity = 0.9;
    view_key.fill_intensity = 0.0;
    view_key.headlight_intensity = 0.0;
    view_key.sky_intensity = 0.05;
    view_key.ground_intensity = 0.05;
    view_key.specular_intensity = 0.0;
    scene.set_lighting(view_key);

    let mut h_front = host(&device, &adapter, 96, 1);
    let mut h_back = host(&device, &adapter, 96, 1);
    let mut h_ortho = host(&device, &adapter, 96, 1);
    *h_front.camera_mut() = cam_front.clone();
    *h_back.camera_mut() = cam_back.clone();
    *h_ortho.camera_mut() = cam_ortho_back;

    let img_front = render(&device, &queue, &mut h_front, &mut scene);
    let img_back = render(&device, &queue, &mut h_back, &mut scene);
    let img_ortho = render(&device, &queue, &mut h_ortho, &mut scene);
    let l_front = center_luma(&img_front);
    let l_back = center_luma(&img_back);
    let l_ortho = center_luma(&img_ortho);
    assert!(
        l_front > 350,
        "front view-frame face must be lit ({l_front})"
    );
    assert!(
        l_front.abs_diff(l_back) <= 3,
        "opposite orbit must stay identically lit under LightingFrame::View: {l_front} vs {l_back}"
    );
    assert!(
        l_front.abs_diff(l_ortho) <= 3,
        "ortho view must match perspective under LightingFrame::View: {l_front} vs {l_ortho}"
    );

    // Sanity check: the same key in LightingFrame::World leaves the -Z face dark.
    let mut world_key = view_key;
    world_key.frame = LightingFrame::World;
    scene.set_lighting(world_key);
    let img_world_back = render(&device, &queue, &mut h_back, &mut scene);
    let l_world_back = center_luma(&img_world_back);
    assert!(
        l_world_back + 120 < l_back,
        "world-frame +Z light must leave -Z face dark ({l_world_back} vs {l_back})"
    );

    // Part B: Two viewports sharing one Scene3DLayer with DIFFERENT World lightings submitted in
    // ONE CommandEncoder must never clobber each other's lighting uniform (COR-001).
    let mut dim_world = world_key;
    dim_world.key_intensity = 0.05;
    let mut h_a = host(&device, &adapter, 96, 1);
    let mut h_b = host(&device, &adapter, 96, 1);
    *h_a.camera_mut() = cam_front.clone();
    *h_b.camera_mut() = cam_front.clone();
    // Warm up both viewports first.
    scene.set_lighting(world_key);
    let _ = render(&device, &queue, &mut h_a, &mut scene);
    scene.set_lighting(dim_world);
    let _ = render(&device, &queue, &mut h_b, &mut scene);

    // Now record BOTH into ONE CommandEncoder and submit once.
    let mut enc = device.create_command_encoder(&Default::default());
    scene.set_lighting(world_key);
    h_a.render_to_texture(&device, &queue, &mut enc, &(), &mut [&mut scene]);
    scene.set_lighting(dim_world);
    h_b.render_to_texture(&device, &queue, &mut enc, &(), &mut [&mut scene]);
    queue.submit([enc.finish()]);
    let out_a = h_a.readback_rgba_blocking(&device, &queue).unwrap();
    let out_b = h_b.readback_rgba_blocking(&device, &queue).unwrap();
    let la = center_luma(&out_a);
    let lb = center_luma(&out_b);
    assert!(
        la > lb + 150,
        "single-encoder multi-view lighting must stay isolated: bright={la}, dim={lb}"
    );

    // Part C: Per-viewport section AA + heterogeneous 1x vs 2x DPI sharing one Scene3DLayer in
    // ONE CommandEncoder (COR-001 & PERF-005).
    let mut h_cut = host(&device, &adapter, 96, 4);
    let mut h_whole = host(&device, &adapter, 96, 4);
    h_whole.resize(&device, [96, 96], 2.0);
    let mut cam_cut = cam_front.clone();
    // Plane cuts away the cube (keeps z <= ORIGIN.z - 2.0) so the center shows background.
    cam_cut.set_clip_planes(&[Plane::from_normal_point(
        -Vec3::Z,
        ORIGIN + Vec3::new(0.0, 0.0, -2.0),
    )
    .unwrap()]);
    *h_cut.camera_mut() = cam_cut;
    *h_whole.camera_mut() = cam_front;
    scene.set_lighting(view_key);
    for _ in 0..3 {
        let mut enc = device.create_command_encoder(&Default::default());
        h_cut.render_to_texture(&device, &queue, &mut enc, &(), &mut [&mut scene]);
        h_whole.render_to_texture(&device, &queue, &mut enc, &(), &mut [&mut scene]);
        queue.submit([enc.finish()]);
    }
    let img_cut = h_cut.readback_rgba_blocking(&device, &queue).unwrap();
    let img_whole = h_whole.readback_rgba_blocking(&device, &queue).unwrap();
    let bg_luma =
        u32::from(img_cut.pixels[0]) + u32::from(img_cut.pixels[1]) + u32::from(img_cut.pixels[2]);
    assert!(
        center_luma(&img_cut).abs_diff(bg_luma) <= 2,
        "clipped viewport must clip the cube to background (center={}, bg={bg_luma})",
        center_luma(&img_cut)
    );
    assert!(
        center_luma(&img_whole) > 350,
        "unclipped 2x DPI sibling viewport must remain intact (got {})",
        center_luma(&img_whole)
    );
}

#[test]
fn place_chunk_outlier_roundtrip_tightens_bounds_and_keeps_section_accurate() {
    let Some(adapter) = adapter() else {
        return;
    };
    let Some((device, queue)) = device_with(&adapter, wgpu::Features::empty()) else {
        return;
    };
    let mut scene = Scene3DLayer::new(1);
    let mut ids = Vec::new();
    for i in 0..64 {
        let mut m =
            Mesh3D::at_origin(ORIGIN + Vec3::new((i % 8) as f64 * 2.0, (i / 8) as f64 * 2.0, 0.0));
        m.push_box_with_edges(
            Vec3::new(-0.5, -0.5, -0.5),
            Vec3::new(0.5, 0.5, 0.5),
            [180, 140, 120, 255],
            [15, 15, 15, 255],
            PickId::new(1, i + 1, 0),
            true,
        );
        ids.push(scene.insert(m));
    }
    scene.set_section_caps(SectionCapConfig::solid([
        220.0 / 255.0,
        80.0 / 255.0,
        60.0 / 255.0,
        1.0,
    ]));

    let mut h = host(&device, &adapter, 96, 1);
    let mut cam = Camera::perspective_3d(
        ORIGIN + Vec3::new(7.0, -18.0, 12.0),
        ORIGIN + Vec3::new(7.0, 7.0, 0.0),
        Vec3::Z,
        50.0_f64.to_radians(),
        0.05,
    );
    cam.set_clip_planes(&[
        Plane::from_normal_point(-Vec3::Z, ORIGIN + Vec3::new(0.0, 0.0, 0.0)).unwrap(),
    ]);
    *h.camera_mut() = cam;

    let baseline = render(&device, &queue, &mut h, &mut scene);
    let base_bounds = scene.world_bounds();

    // Move chunk 0 far away, render, then return it to its original origin.
    scene.set_origin(ids[0], ORIGIN + Vec3::new(10_000.0, 0.0, 0.0));
    let _ = render(&device, &queue, &mut h, &mut scene);
    assert!(scene.world_bounds().max.x > ORIGIN.x + 9_999.0);

    scene.set_origin(ids[0], ORIGIN);
    let restored = render(&device, &queue, &mut h, &mut scene);
    let restored_bounds = scene.world_bounds();
    assert!(
        (restored_bounds.max.x - base_bounds.max.x).abs() < 1e-6,
        "world bounds must tighten after returning outlier chunk: {restored_bounds:?} vs {base_bounds:?}"
    );
    assert_identical("outlier roundtrip image", &baseline, &restored);
}
