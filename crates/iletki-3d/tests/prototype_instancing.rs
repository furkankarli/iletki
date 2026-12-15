//! Headless GPU and CPU integration tests for `Scene3DLayer` prototype instancing
//! (`register_prototype`, `insert_instance`, `remove_prototype`) across rendering, unified GPU
//! culling, wide/hidden edges, section clipping and caps, WBOIT, selection outlines, color-frame
//! marquee preview, 64-bit GPU picking (uniform and composed), and CPU-BVH raycasting.

#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{
    ChunkOptions, EdgeDash, EdgeStyle, HiddenEdgeStyle, Mesh3D, Scene3DLayer, SectionCapConfig,
    Vertex3D, palette_index_color,
};
use iletki_core::{Camera, PickId, Plane, Quat, Ray, RigidTransform3, UploadBudget, Vec3};
use iletki_wgpu::{RgbaImage, ViewportConfig, ViewportHost, wgpu};
use std::collections::HashSet;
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

fn request_device(extra: wgpu::Features) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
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
    let wanted = wgpu::Features::DEPTH32FLOAT_STENCIL8
        | wgpu::Features::CLIP_DISTANCES
        | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        | extra;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d prototype instancing test device"),
        required_features: adapter.features() & wanted,
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()?;
    Some((adapter, device, queue))
}

fn request_uniform_only_device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let _guard = DEVICE_INIT_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..wgpu::RequestAdapterOptions::default()
    }))
    .ok()?;
    let limits = wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d prototype uniform-only fallback device"),
        required_features: adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8,
        required_limits: limits,
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()?;
    Some((adapter, device, queue))
}

fn make_host(
    device: &wgpu::Device,
    adapter: &wgpu::Adapter,
    w: u32,
    h: u32,
    msaa: u32,
) -> ViewportHost {
    ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            initial_px: [w, h],
            msaa_samples: msaa,
            clear_color: [0.05, 0.05, 0.07, 1.0],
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
    for _ in 0..3 {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(device, queue, &mut enc, &(), &mut [scene]);
        queue.submit([enc.finish()]);
    }
    host.readback_rgba_blocking(device, queue).unwrap()
}

fn make_box_mesh(half: f32, color: [u8; 4], edge_color: [u8; 4], sub_pick_ids: bool) -> Mesh3D {
    let c = half;
    let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
    mesh.closed_solid = true;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [[-c, -c, c], [c, -c, c], [c, c, c], [-c, c, c]],
        ),
        (
            [0.0, 0.0, -1.0],
            [[c, -c, -c], [-c, -c, -c], [-c, c, -c], [c, c, -c]],
        ),
        (
            [1.0, 0.0, 0.0],
            [[c, -c, c], [c, -c, -c], [c, c, -c], [c, c, c]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [[-c, -c, -c], [-c, -c, c], [-c, c, c], [-c, c, -c]],
        ),
        (
            [0.0, 1.0, 0.0],
            [[-c, c, c], [c, c, c], [c, c, -c], [-c, c, -c]],
        ),
        (
            [0.0, -1.0, 0.0],
            [[-c, -c, -c], [c, -c, -c], [c, -c, c], [-c, -c, c]],
        ),
    ];
    for (face_idx, (normal, [a, b, d, e])) in faces.into_iter().enumerate() {
        let tris = [a, b, d, a, d, e];
        for pos in tris {
            mesh.vertices.push(Vertex3D::new(pos, normal, color));
            mesh.local_bounds.include(Vec3::new(
                f64::from(pos[0]),
                f64::from(pos[1]),
                f64::from(pos[2]),
            ));
            if sub_pick_ids {
                mesh.pick_ids
                    .push(PickId::new(1, 0, (face_idx as u16) + 1).to_rg32u());
            }
        }
    }
    let corners = [
        [-c, -c, -c],
        [c, -c, -c],
        [c, c, -c],
        [-c, c, -c],
        [-c, -c, c],
        [c, -c, c],
        [c, c, c],
        [-c, c, c],
    ];
    let edge_pairs = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (i, j) in edge_pairs {
        let a = corners[i];
        let b = corners[j];
        mesh.push_edge_line(
            Vec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2])),
            Vec3::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2])),
            edge_color,
        );
    }
    mesh
}

fn make_pyramid_mesh(half: f32, color: [u8; 4], edge_color: [u8; 4]) -> Mesh3D {
    let c = half;
    let apex = [0.0, 0.0, c * 1.5];
    let base = [[-c, -c, -c], [c, -c, -c], [c, c, -c], [-c, c, -c]];
    let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
    mesh.closed_solid = true;
    for pos in [base[0], base[2], base[1], base[0], base[3], base[2]] {
        mesh.vertices
            .push(Vertex3D::new(pos, [0.0, 0.0, -1.0], color));
        mesh.local_bounds.include(Vec3::new(
            f64::from(pos[0]),
            f64::from(pos[1]),
            f64::from(pos[2]),
        ));
    }
    for side in 0..4 {
        let p0 = base[side];
        let p1 = base[(side + 1) % 4];
        let ux = p1[0] - p0[0];
        let uy = p1[1] - p0[1];
        let uz = p1[2] - p0[2];
        let vx = apex[0] - p0[0];
        let vy = apex[1] - p0[1];
        let vz = apex[2] - p0[2];
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
        let n = [nx / len, ny / len, nz / len];
        for pos in [p0, p1, apex] {
            mesh.vertices.push(Vertex3D::new(pos, n, color));
            mesh.local_bounds.include(Vec3::new(
                f64::from(pos[0]),
                f64::from(pos[1]),
                f64::from(pos[2]),
            ));
        }
        mesh.push_edge_line(
            Vec3::new(f64::from(p0[0]), f64::from(p0[1]), f64::from(p0[2])),
            Vec3::new(f64::from(p1[0]), f64::from(p1[1]), f64::from(p1[2])),
            edge_color,
        );
        mesh.push_edge_line(
            Vec3::new(f64::from(p0[0]), f64::from(p0[1]), f64::from(p0[2])),
            Vec3::new(f64::from(apex[0]), f64::from(apex[1]), f64::from(apex[2])),
            edge_color,
        );
    }
    mesh
}

fn image_diff_stats(a: &RgbaImage, b: &RgbaImage) -> (usize, u8) {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    let mut diff_px = 0usize;
    let mut max_ch = 0u8;
    for (pa, pb) in a
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels.as_chunks::<4>().0)
    {
        let mut d = 0u8;
        for i in 0..4 {
            d = d.max(pa[i].abs_diff(pb[i]));
        }
        if d > 2 {
            diff_px += 1;
        }
        max_ch = max_ch.max(d);
    }
    (diff_px, max_ch)
}

#[test]
fn prototype_instances_match_regular_chunks_across_features() {
    let Some((adapter, device, queue)) = request_device(wgpu::Features::empty()) else {
        return;
    };
    assert_prototype_feature_parity(&adapter, &device, &queue);
}

#[test]
fn prototype_instances_match_regular_chunks_without_storage_buffers() {
    let Some((adapter, device, queue)) = request_uniform_only_device() else {
        return;
    };
    assert_prototype_feature_parity(&adapter, &device, &queue);
}

fn assert_prototype_feature_parity(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) {
    let transforms = [
        RigidTransform3::new(Quat::IDENTITY, Vec3::new(-2.2, 0.0, 0.0)),
        RigidTransform3::new(
            Quat::from_axis_angle(Vec3::Z, 0.65),
            Vec3::new(0.0, 0.3, 0.2),
        ),
        RigidTransform3::new(
            Quat::from_axis_angle(Vec3::new(1.0, 1.0, 0.0).normalized().unwrap(), 0.9),
            Vec3::new(2.2, -0.4, 0.1),
        ),
    ];

    for msaa in [1u32, 4u32] {
        let mut ref_scene = Scene3DLayer::new(1);
        let mut proto_scene = Scene3DLayer::new(1);

        let palette = [[220, 90, 70, 255], [70, 160, 220, 255], [90, 200, 120, 140]];
        ref_scene.set_palette(&palette);
        proto_scene.set_palette(&palette);

        let edge_style = EdgeStyle::new(2.5).hidden(Some(
            HiddenEdgeStyle::new([180, 180, 200, 140]).dash(Some(EdgeDash::new(4.0, 3.0))),
        ));
        ref_scene.set_edge_style(edge_style);
        proto_scene.set_edge_style(edge_style);
        ref_scene.set_oit_enabled(true);
        proto_scene.set_oit_enabled(true);
        let cap_cfg = SectionCapConfig {
            enabled: true,
            ..SectionCapConfig::default()
        };
        ref_scene.set_section_caps(cap_cfg);
        proto_scene.set_section_caps(cap_cfg);

        let pal_mesh_0 = make_box_mesh(0.6, palette_index_color(0), [20, 20, 20, 255], false);
        let pal_mesh_2 = make_box_mesh(0.5, palette_index_color(2), [20, 20, 20, 255], false);
        let proto_opaque = proto_scene.register_prototype(pal_mesh_0.clone());
        let proto_trans = proto_scene.register_prototype(pal_mesh_2.clone());

        for (idx, &t) in transforms.iter().enumerate() {
            let mut m = if idx == 2 {
                pal_mesh_2.clone()
            } else {
                pal_mesh_0.clone()
            };
            m.origin = t.translation;
            let rid = ref_scene.insert_with_options(m, ChunkOptions::new().palette_indexed(true));
            ref_scene.set_transform(rid, t);

            let pid = if idx == 2 { proto_trans } else { proto_opaque };
            let cid = proto_scene
                .insert_instance(pid, t, ChunkOptions::new().palette_indexed(true))
                .unwrap();
            if idx == 0 {
                ref_scene.set_selected(rid, true);
                proto_scene.set_selected(cid, true);
            }
        }

        let mut cam = Camera::perspective_3d(
            Vec3::new(0.0, -7.5, 4.0),
            Vec3::ZERO,
            Vec3::Z,
            45.0_f64.to_radians(),
            0.1,
        );
        cam.set_clip_planes(&[Plane::from_normal_point(
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, 0.0, 0.25),
        )
        .unwrap()]);

        let mut ref_host = make_host(device, adapter, 192, 192, msaa);
        let mut proto_host = make_host(device, adapter, 192, 192, msaa);
        ref_host.set_camera(cam.clone());
        proto_host.set_camera(cam);

        let ref_img = render(device, queue, &mut ref_host, &mut ref_scene);
        let proto_img = render(device, queue, &mut proto_host, &mut proto_scene);
        let (diff_px, max_ch) = image_diff_stats(&ref_img, &proto_img);
        assert!(
            diff_px <= 8,
            "prototype vs regular parity failed at msaa={msaa}: diff_px={diff_px}, max_ch={max_ch}"
        );
    }
}

#[test]
fn prototype_unified_gpu_cull_1200_interleaved_instances() {
    let Some((adapter, device, queue)) = request_device(wgpu::Features::empty()) else {
        return;
    };
    let mut ref_scene = Scene3DLayer::new(1);
    let mut proto_scene = Scene3DLayer::new(1);

    let edge_style = EdgeStyle::new(2.0).antialiased(false);
    ref_scene.set_edge_style(edge_style);
    proto_scene.set_edge_style(edge_style);

    let box_mesh = make_box_mesh(0.32, [190, 120, 80, 255], [25, 25, 25, 255], false);
    let pyr_mesh = make_pyramid_mesh(0.32, [80, 150, 210, 255], [25, 25, 25, 255]);
    let proto_a = proto_scene.register_prototype(box_mesh.clone());
    let proto_b = proto_scene.register_prototype(pyr_mesh.clone());

    // 1,280 interleaved instances across two prototypes (> 1,024 unified GPU culling threshold).
    let mut idx = 0usize;
    for iz in 0..4 {
        for iy in 0..16 {
            for ix in 0..20 {
                let pos = Vec3::new(
                    (ix as f64 - 9.5) * 1.1,
                    (iy as f64 - 7.5) * 1.1,
                    (iz as f64) * 1.2,
                );
                let angle = ((idx % 7) as f64) * 0.4;
                let t = RigidTransform3::new(Quat::from_axis_angle(Vec3::Z, angle), pos);
                let use_a = (idx & 1) == 0;
                let mut m = if use_a {
                    box_mesh.clone()
                } else {
                    pyr_mesh.clone()
                };
                m.origin = pos;
                let rid = ref_scene.insert(m);
                ref_scene.set_transform(rid, t);
                let pid = if use_a { proto_a } else { proto_b };
                assert!(
                    proto_scene
                        .insert_instance(pid, t, ChunkOptions::new())
                        .is_some()
                );
                idx += 1;
            }
        }
    }
    assert_eq!(idx, 1280);

    let mut ref_host = make_host(&device, &adapter, 256, 192, 1);
    let mut proto_host = make_host(&device, &adapter, 256, 192, 1);

    let cameras = [
        Camera::perspective_3d(
            Vec3::new(14.0, -18.0, 12.0),
            Vec3::new(0.0, 0.0, 1.5),
            Vec3::Z,
            45.0_f64.to_radians(),
            0.1,
        ),
        Camera::perspective_3d(
            Vec3::new(-12.0, -16.0, 10.0),
            Vec3::new(0.0, 0.0, 1.5),
            Vec3::Z,
            45.0_f64.to_radians(),
            0.1,
        ),
    ];
    for (frame, cam) in cameras.into_iter().enumerate() {
        ref_host.set_camera(cam.clone());
        proto_host.set_camera(cam);
        let ref_img = render(&device, &queue, &mut ref_host, &mut ref_scene);
        let proto_img = render(&device, &queue, &mut proto_host, &mut proto_scene);
        let (diff_px, max_ch) = image_diff_stats(&ref_img, &proto_img);
        assert!(
            diff_px <= 32,
            "1,280-instance GPU cull parity failed on frame {frame}: diff_px={diff_px}, max_ch={max_ch}"
        );
    }
}

#[test]
fn prototype_gpu_picking_marquee_and_cpu_bvh_raycast() {
    let Some((adapter, device, queue)) = request_device(wgpu::Features::empty()) else {
        return;
    };
    let mut scene = Scene3DLayer::new(1);
    scene.set_cpu_bvh_enabled(true);

    let plain_box = make_box_mesh(0.5, [200, 100, 90, 255], [20, 20, 20, 255], false);
    let sub_box = make_box_mesh(0.5, [90, 180, 210, 255], [20, 20, 20, 255], true);
    let proto_plain = scene.register_prototype(plain_box);
    let proto_sub = scene.register_prototype(sub_box);

    // 1. Uniform per-instance PickId on a prototype without per-vertex picks.
    let id_uniform = PickId::new(101, 2, 7);
    let chunk_uniform = scene
        .insert_instance(
            proto_plain,
            RigidTransform3::from_translation(Vec3::new(-2.0, 0.0, 0.0)),
            ChunkOptions::new().pick_id(id_uniform),
        )
        .unwrap();

    // 2. Composed per-instance PickId + prototype per-vertex sub-element IDs.
    let id_base = PickId::new(202, 3, 10);
    let chunk_composed = scene
        .insert_instance(
            proto_sub,
            RigidTransform3::from_translation(Vec3::new(0.0, 0.0, 0.0)),
            ChunkOptions::new().pick_id(id_base),
        )
        .unwrap();

    // 3. Prototype per-vertex PickIds with no per-instance override.
    let chunk_vert_only = scene
        .insert_instance(
            proto_sub,
            RigidTransform3::from_translation(Vec3::new(2.0, 0.0, 0.0)),
            ChunkOptions::new(),
        )
        .unwrap();

    // 4. Clip-exempt prototype instance with per-instance PickId on the clipped side of a plane.
    let id_exempt = PickId::new(404, 5, 9);
    let _chunk_exempt = scene
        .insert_instance(
            proto_plain,
            RigidTransform3::from_translation(Vec3::new(0.0, 0.0, 2.2)),
            ChunkOptions::new().clipped(false).pick_id(id_exempt),
        )
        .unwrap();

    let mut cam = Camera::perspective_3d(
        Vec3::new(0.0, -7.0, 0.6),
        Vec3::new(0.0, 0.0, 0.6),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    cam.set_clip_planes(&[Plane::from_normal_point(
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
    )
    .unwrap()]);

    let mut host = make_host(&device, &adapter, 256, 256, 1);
    host.set_camera(cam);

    // Full-screen exact GPU marquee pick must contain all 4 distinct pick identities.
    let picked = host
        .pick_rect_blocking(&device, &queue, &(), &mut [&mut scene], [0, 0, 256, 256])
        .unwrap();
    let picked_set: HashSet<PickId> = picked.into_iter().map(|h| h.id).collect();
    assert!(
        picked_set.contains(&id_uniform),
        "expected uniform instance pick {id_uniform:?} in {picked_set:?}"
    );
    assert!(
        picked_set
            .iter()
            .any(|id| id.layer == 202 && id.object == 3 && (11..=16).contains(&id.sub)),
        "expected composed prototype pick (layer=202, object=3, sub=11..=16) in {picked_set:?}"
    );
    assert!(
        picked_set
            .iter()
            .any(|id| id.layer == 1 && id.object == 0 && (1..=6).contains(&id.sub)),
        "expected vertex-only prototype pick (layer=1, object=0, sub=1..=6) in {picked_set:?}"
    );
    assert!(
        picked_set.contains(&id_exempt),
        "expected clip-exempt prototype pick {id_exempt:?} in {picked_set:?}"
    );

    // Color-frame marquee selection preview resolves exact Chunk3DId slots.
    if host.supports_color_frame_selection(&device) {
        host.set_color_frame_selection_rect(Some([0, 0, 256, 256]));
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut [&mut scene]);
        queue.submit([enc.finish()]);
        let mut pending = host
            .take_color_frame_selection_preview(&device)
            .expect("marquee preview ready");
        let preview_slots = loop {
            match pending.try_read() {
                std::task::Poll::Ready(s) => break s.unwrap(),
                std::task::Poll::Pending => {
                    let _ = device.poll(wgpu::PollType::Poll);
                    std::thread::yield_now();
                }
            }
        };
        host.set_color_frame_selection_rect(None);
        let preview_chunks: HashSet<_> = preview_slots
            .into_iter()
            .filter_map(|slot| scene.chunk_id_at_slot(slot as usize))
            .collect();
        assert!(preview_chunks.contains(&chunk_uniform));
        assert!(preview_chunks.contains(&chunk_composed));
        assert!(preview_chunks.contains(&chunk_vert_only));
    }

    // CPU BVH raycast hits exact chunk & composes per-instance PickId.
    let hit_uniform = scene
        .raycast(
            Ray::new(Vec3::new(-2.0, -5.0, 0.0), Vec3::Y).unwrap(),
            &[],
            100.0,
        )
        .expect("ray hits uniform prototype instance");
    assert_eq!(hit_uniform.chunk_id, chunk_uniform);
    assert_eq!(hit_uniform.hit.pick_id, id_uniform);

    let hit_composed = scene
        .raycast(
            Ray::new(Vec3::new(0.0, -5.0, 0.0), Vec3::Y).unwrap(),
            &[],
            100.0,
        )
        .expect("ray hits composed prototype instance");
    assert_eq!(hit_composed.chunk_id, chunk_composed);
    assert_eq!(hit_composed.hit.pick_id.layer, 202);
    assert_eq!(hit_composed.hit.pick_id.object, 3);
    assert!((11..=16).contains(&hit_composed.hit.pick_id.sub));
}

#[test]
fn prototype_lifecycle_and_hostile_inputs_never_panic() {
    let Some((adapter, device, queue)) = request_device(wgpu::Features::empty()) else {
        return;
    };
    let mut scene = Scene3DLayer::new(1);
    let proto = scene.register_prototype(make_box_mesh(
        0.5,
        [150, 200, 120, 255],
        [20, 20, 20, 255],
        false,
    ));
    assert_eq!(scene.prototype_count(), 1);

    // Non-finite transforms are rejected cleanly without panicking.
    assert!(
        scene
            .insert_instance(
                proto,
                RigidTransform3 {
                    rotation: Quat::IDENTITY,
                    translation: Vec3::new(f64::NAN, 0.0, 0.0),
                },
                ChunkOptions::new()
            )
            .is_none()
    );
    assert!(
        scene
            .insert_instance(
                proto,
                RigidTransform3 {
                    rotation: Quat::IDENTITY,
                    translation: Vec3::new(f64::INFINITY, 0.0, 0.0),
                },
                ChunkOptions::new()
            )
            .is_none()
    );

    // Insert a valid instance, remove the prototype BEFORE first prepare, and verify it still renders.
    let live = scene
        .insert_instance(
            proto,
            RigidTransform3::from_translation(Vec3::ZERO),
            ChunkOptions::new(),
        )
        .unwrap();
    assert!(scene.remove_prototype(proto));
    assert!(!scene.remove_prototype(proto));
    assert_eq!(scene.prototype_count(), 0);
    assert!(
        scene
            .insert_instance(
                proto,
                RigidTransform3::from_translation(Vec3::new(2.0, 0.0, 0.0)),
                ChunkOptions::new()
            )
            .is_none()
    );

    let mut host = make_host(&device, &adapter, 128, 128, 1);
    host.set_camera(Camera::perspective_3d(
        Vec3::new(0.0, -4.0, 2.0),
        Vec3::ZERO,
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    ));
    let img = render(&device, &queue, &mut host, &mut scene);
    let non_bg = img
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 60 || px[1] > 60 || px[2] > 60)
        .count();
    assert!(
        non_bg > 50,
        "live instance of removed prototype must still render, got {non_bg} lit pixels"
    );

    // Remove the live instance and ensure rendering stays clean.
    scene.remove(live);
    let _empty = render(&device, &queue, &mut host, &mut scene);
}
