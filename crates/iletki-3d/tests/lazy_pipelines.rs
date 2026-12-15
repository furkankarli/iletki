//! Headless GPU regression tests for lazy per-variant pipeline compilation in `iletki-3d`.
//!
//! Starts each `Scene3DLayer` from a minimal Frame 0 (plain unclipped opaque rendering, no
//! selection, no picking, no wide edges, no ground shadows, no section caps) and progressively
//! enables every optional pipeline variant — verifying bit-for-bit parity against a fresh
//! `Scene3DLayer` that started with those features already enabled, plus multi-viewport mixed
//! demand within the same frame.

#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{
    Chunk3DId, ChunkOptions, EdgeStyle, GroundShadowConfig, HiddenEdgeStyle, Mesh3D, Scene3DLayer,
    SectionCapConfig, Vertex3D,
};
use iletki_core::{Camera, OutlineConfig, PickId, Plane, UploadBudget, Vec3};
use iletki_wgpu::{RgbaImage, ViewportConfig, ViewportHost, ViewportLayer, wgpu};
use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;
use std::task::{Context, Poll, Waker};

const PX: u32 = 160;
const ORIGIN: Vec3 = Vec3::new(12_000.0, 24_000.0, 50.0);

static DEVICE_INIT_LOCK: Mutex<()> = Mutex::new(());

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

fn gpu_device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let _guard = DEVICE_INIT_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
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
    .ok()?;
    let wanted = wgpu::Features::DEPTH32FLOAT_STENCIL8
        | wgpu::Features::CLIP_DISTANCES
        | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d lazy pipelines test device"),
        required_features: adapter.features() & wanted,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    Some((adapter, device, queue))
}

fn make_host(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    msaa: u32,
    outline: Option<OutlineConfig>,
) -> ViewportHost {
    let mut host = ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: msaa,
            clear_color: [0.06, 0.08, 0.12, 1.0],
            initial_px: [PX, PX],
            upload_budget: UploadBudget::UNLIMITED,
            outline: outline.unwrap_or_default(),
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    *host.camera_mut() = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.0, -10.5, 5.0),
        ORIGIN + Vec3::new(0.0, 0.0, 0.8),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    host
}

struct TestIds {
    center_box: Chunk3DId,
    exempt_box: Chunk3DId,
}

fn build_scene() -> (Scene3DLayer, TestIds) {
    let mut scene = Scene3DLayer::new(1);

    // Flat closed solid with edges at the center.
    let mut center = Mesh3D::at_origin(ORIGIN);
    center.push_box(
        Vec3::new(-1.4, -1.4, 0.0),
        Vec3::new(1.4, 1.4, 2.2),
        [190, 90, 60, 255],
        PickId::new(1, 10, 0),
        true,
    );
    let center_box = scene.insert(center);

    // Smooth-shaded quad on the left to cover smooth pipelines alongside flat ones.
    let mut smooth = Mesh3D::at_origin(ORIGIN + Vec3::new(-2.8, 0.0, 0.2));
    let v0 = Vertex3D::new([0.0, -0.8, 0.0], [-0.2, -0.9, 0.3], [70, 180, 120, 255]);
    let v1 = Vertex3D::new([1.2, -0.8, 0.0], [0.2, -0.9, 0.3], [70, 180, 120, 255]);
    let v2 = Vertex3D::new([1.2, 0.8, 1.6], [0.2, -0.4, 0.9], [90, 210, 150, 255]);
    let v3 = Vertex3D::new([0.0, 0.8, 1.6], [-0.2, -0.4, 0.9], [90, 210, 150, 255]);
    smooth.vertices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
    smooth.pick_ids.resize(6, PickId::new(1, 11, 0).to_rg32u());
    scene.insert(smooth);

    // Translucent panel to exercise alpha-blend variants.
    let mut glass = Mesh3D::at_origin(ORIGIN + Vec3::new(0.0, -2.1, 0.2));
    glass.push_box(
        Vec3::new(-0.7, -0.05, 0.0),
        Vec3::new(0.7, 0.05, 1.4),
        [80, 160, 230, 110],
        PickId::new(1, 12, 0),
        false,
    );
    scene.insert(glass);

    // Clip-exempt solid on the right (`ChunkOptions::clipped(false)`).
    let mut exempt = Mesh3D::at_origin(ORIGIN + Vec3::new(2.4, 0.0, 0.0));
    exempt.push_box(
        Vec3::new(-0.7, -0.7, 0.0),
        Vec3::new(0.7, 0.7, 1.8),
        [220, 195, 70, 255],
        PickId::new(1, 13, 0),
        true,
    );
    let exempt_box = scene.insert_with_options(exempt, ChunkOptions::default().clipped(false));

    // 10 identical small boxes to exercise repeated-page pipelines (`>= 8` identical parts).
    for i in 0..10usize {
        let mut small = Mesh3D::at_origin(ORIGIN + Vec3::new(-3.6 + (i as f64) * 0.8, 2.2, 0.0));
        small.push_box(
            Vec3::new(-0.22, -0.22, 0.0),
            Vec3::new(0.22, 0.22, 0.6),
            [150, 150, 175, 255],
            PickId::new(1, 100 + i as u32, 0),
            true,
        );
        scene.insert(small);
    }

    (
        scene,
        TestIds {
            center_box,
            exempt_box,
        },
    )
}

fn clip_plane() -> Plane {
    // Cuts away `y < 0.0` (front half of the center box) while keeping `y >= 0.0`.
    Plane::from_normal_point(Vec3::new(0.0, 1.0, 0.0), ORIGIN).unwrap()
}

fn render_img(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    scene: &mut Scene3DLayer,
) -> RgbaImage {
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [scene];
        host.render_to_texture(device, queue, &mut enc, &(), &mut layers);
    }
    queue.submit([enc.finish()]);
    host.readback_rgba_blocking(device, queue).unwrap()
}

struct GpuCtx {
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn assert_matches_fresh(
    gpu: &GpuCtx,
    msaa: u32,
    outline: Option<OutlineConfig>,
    actual: &RgbaImage,
    label: &str,
    configure: impl Fn(&mut ViewportHost, &mut Scene3DLayer, &TestIds),
) {
    let (mut fresh_scene, ids) = build_scene();
    let mut fresh_host = make_host(&gpu.adapter, &gpu.device, msaa, outline);
    configure(&mut fresh_host, &mut fresh_scene, &ids);
    let expected = render_img(&gpu.device, &gpu.queue, &mut fresh_host, &mut fresh_scene);
    assert_eq!(
        actual.pixels, expected.pixels,
        "lazy pipeline state diverged from fresh scene at stage `{label}` (msaa={msaa})"
    );
}

#[test]
fn lazy_pipeline_transitions_match_fresh_scene_across_msaa_modes() {
    let Some((adapter, device, queue)) = gpu_device() else {
        return;
    };
    let gpu = GpuCtx {
        adapter,
        device,
        queue,
    };

    let outline = Some(OutlineConfig {
        color: [1.0, 0.55, 0.1, 1.0],
        width_px: 3.0,
    });

    for msaa in [1u32, 4u32] {
        let (mut scene, ids) = build_scene();
        let mut host = make_host(&gpu.adapter, &gpu.device, msaa, outline);

        // Stage 0: Minimal cold Frame 0 (plain unclipped, no selection, no shadows, no wide edges).
        let img0 = render_img(&gpu.device, &gpu.queue, &mut host, &mut scene);
        let non_bg = img0
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 30 || px[1] > 30 || px[2] > 40)
            .count();
        assert!(non_bg > 200, "stage 0 produced blank frame (msaa={msaa})");

        // Stage 1: Enable backface culling lazily.
        scene.set_backface_culling(true);
        let img1 = render_img(&gpu.device, &gpu.queue, &mut host, &mut scene);
        assert_matches_fresh(&gpu, msaa, outline, &img1, "backface_culling", |_, s, _| {
            s.set_backface_culling(true);
        });

        // Stage 2: Enable selection (activates color selection MRT + outline mask pipelines) and
        // run an unclipped GPU pick query (activates pick pipelines lazily).
        scene.set_selected(ids.center_box, true);
        let img2 = render_img(&gpu.device, &gpu.queue, &mut host, &mut scene);
        assert_ne!(
            img1.pixels, img2.pixels,
            "selection outline must alter rendered frame"
        );
        assert_matches_fresh(
            &gpu,
            msaa,
            outline,
            &img2,
            "selection_unclipped",
            |_, s, i| {
                s.set_backface_culling(true);
                s.set_selected(i.center_box, true);
            },
        );
        let picks_unclipped = host
            .pick_rect_blocking(
                &gpu.device,
                &gpu.queue,
                &(),
                &mut [&mut scene],
                [0, 0, PX, PX],
            )
            .unwrap();
        let unclipped_objs: std::collections::HashSet<u32> =
            picks_unclipped.iter().map(|h| h.id.object).collect();
        assert!(
            unclipped_objs.contains(&10)
                && unclipped_objs.contains(&11)
                && unclipped_objs.contains(&13),
            "unclipped lazy pick missed scene geometry (msaa={msaa}): got {unclipped_objs:?}"
        );

        // Stage 3: Enable clip plane + section caps (activates section color, cap stencil/fill,
        // section outline mask, and clipped pick pipelines lazily).
        let cap_cfg = SectionCapConfig {
            enabled: true,
            ..SectionCapConfig::default()
        };
        host.camera_mut().set_clip_planes(&[clip_plane()]);
        scene.set_section_caps(cap_cfg);
        let img3 = render_img(&gpu.device, &gpu.queue, &mut host, &mut scene);
        assert_ne!(
            img2.pixels, img3.pixels,
            "clip plane + cap must change rendered frame"
        );
        assert_matches_fresh(
            &gpu,
            msaa,
            outline,
            &img3,
            "clipped_with_caps",
            |h, s, i| {
                h.camera_mut().set_clip_planes(&[clip_plane()]);
                s.set_backface_culling(true);
                s.set_selected(i.center_box, true);
                s.set_section_caps(cap_cfg);
            },
        );
        // Clipped pick must hit the cut box interior (10) and exempt box (13), while the glass
        // panel (12, at y = -2.1 < 0) is completely clipped away.
        let picks_clipped = host
            .pick_rect_blocking(
                &gpu.device,
                &gpu.queue,
                &(),
                &mut [&mut scene],
                [0, 0, PX, PX],
            )
            .unwrap();
        let clipped_objs: std::collections::HashSet<u32> =
            picks_clipped.iter().map(|h| h.id.object).collect();
        assert!(
            clipped_objs.contains(&10) && clipped_objs.contains(&13) && !clipped_objs.contains(&12),
            "clipped lazy pick mismatch (msaa={msaa}): got {clipped_objs:?}"
        );

        // Stage 4: Enable wide edges, hidden edges, and ground shadows (first unblurred, then blurred).
        let edge_style =
            EdgeStyle::new(2.5).hidden(Some(HiddenEdgeStyle::new([200, 200, 220, 140])));
        let mut gs_sharp = GroundShadowConfig::new(ORIGIN.z);
        gs_sharp.blur_texels = 0.0;
        scene.set_edge_style(edge_style);
        scene.set_ground_shadow(Some(gs_sharp));
        scene.set_selected(ids.exempt_box, true);
        let img4_sharp = render_img(&gpu.device, &gpu.queue, &mut host, &mut scene);
        assert_matches_fresh(
            &gpu,
            msaa,
            outline,
            &img4_sharp,
            "wide_edges_hidden_and_sharp_ground_shadow",
            |h, s, i| {
                h.camera_mut().set_clip_planes(&[clip_plane()]);
                s.set_backface_culling(true);
                s.set_selected(i.center_box, true);
                s.set_selected(i.exempt_box, true);
                s.set_section_caps(cap_cfg);
                s.set_edge_style(edge_style);
                s.set_ground_shadow(Some(gs_sharp));
            },
        );

        let mut gs_blur = GroundShadowConfig::new(ORIGIN.z);
        gs_blur.blur_texels = 4.0;
        scene.set_ground_shadow(Some(gs_blur));
        let img4_blur = render_img(&gpu.device, &gpu.queue, &mut host, &mut scene);
        assert_matches_fresh(
            &gpu,
            msaa,
            outline,
            &img4_blur,
            "blurred_ground_shadow",
            |h, s, i| {
                h.camera_mut().set_clip_planes(&[clip_plane()]);
                s.set_backface_culling(true);
                s.set_selected(i.center_box, true);
                s.set_selected(i.exempt_box, true);
                s.set_section_caps(cap_cfg);
                s.set_edge_style(edge_style);
                s.set_ground_shadow(Some(gs_blur));
            },
        );

        // Stage 5: Toggle clips back OFF and verify unclipped pipelines remain valid.
        host.camera_mut().set_clip_planes(&[]);
        let img5 = render_img(&gpu.device, &gpu.queue, &mut host, &mut scene);
        assert_matches_fresh(
            &gpu,
            msaa,
            outline,
            &img5,
            "clips_off_after_on",
            |_, s, i| {
                s.set_backface_culling(true);
                s.set_selected(i.center_box, true);
                s.set_selected(i.exempt_box, true);
                s.set_section_caps(cap_cfg);
                s.set_edge_style(edge_style);
                s.set_ground_shadow(Some(gs_blur));
            },
        );
    }
}

#[test]
fn multi_viewport_mixed_lazy_demand_in_same_encoder() {
    let Some((adapter, device, queue)) = gpu_device() else {
        return;
    };
    let gpu = GpuCtx {
        adapter,
        device,
        queue,
    };

    let (mut scene, ids) = build_scene();
    scene.set_selected(ids.center_box, true);
    let cap_cfg = SectionCapConfig {
        enabled: true,
        ..SectionCapConfig::default()
    };
    scene.set_section_caps(cap_cfg);
    scene.set_edge_style(EdgeStyle::new(2.0));

    let outline = Some(OutlineConfig {
        color: [1.0, 0.55, 0.1, 1.0],
        width_px: 2.0,
    });
    let mut host_plain = make_host(&gpu.adapter, &gpu.device, 4, outline);
    let mut host_clipped = make_host(&gpu.adapter, &gpu.device, 4, outline);
    host_clipped.camera_mut().set_clip_planes(&[clip_plane()]);

    // Render BOTH viewports sharing the same `Scene3DLayer` into one command encoder.
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut scene];
        host_plain.render_to_texture(&gpu.device, &gpu.queue, &mut enc, &(), &mut layers);
    }
    {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut scene];
        host_clipped.render_to_texture(&gpu.device, &gpu.queue, &mut enc, &(), &mut layers);
    }
    gpu.queue.submit([enc.finish()]);

    let img_plain = host_plain
        .readback_rgba_blocking(&gpu.device, &gpu.queue)
        .unwrap();
    let img_clipped = host_clipped
        .readback_rgba_blocking(&gpu.device, &gpu.queue)
        .unwrap();
    assert_ne!(img_plain.pixels, img_clipped.pixels);

    assert_matches_fresh(&gpu, 4, outline, &img_plain, "multi_vp_plain", |_, s, i| {
        s.set_selected(i.center_box, true);
        s.set_section_caps(cap_cfg);
        s.set_edge_style(EdgeStyle::new(2.0));
    });
    assert_matches_fresh(
        &gpu,
        4,
        outline,
        &img_clipped,
        "multi_vp_clipped",
        |h, s, i| {
            h.camera_mut().set_clip_planes(&[clip_plane()]);
            s.set_selected(i.center_box, true);
            s.set_section_caps(cap_cfg);
            s.set_edge_style(EdgeStyle::new(2.0));
        },
    );
}
