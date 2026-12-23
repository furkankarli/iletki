//! Headless GPU tests for profiling captures of the opt-in CAD passes: wide and hidden edges,
//! silhouettes, ground and contact shadows report their own GPU timings, and a capture leaves the
//! rendered image unchanged.

#![cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{
    ContactShadowConfig, EdgeDash, EdgeStyle, GroundShadowConfig, HiddenEdgeStyle, Mesh3D,
    Scene3DLayer, SceneLighting, SectionCapConfig, SilhouetteConfig,
};
use iletki_core::{Camera, PickId, Plane, Vec3};
use iletki_wgpu::{RgbaImage, ViewportConfig, ViewportHost, profiling, wgpu};
#[path = "support/image.rs"]
mod image;
mod support;
use image::assert_same_image;

/// A device with in-pass timestamps, or `None` where the adapter cannot time inside passes or
/// pull edge vertices from storage buffers.
#[allow(clippy::print_stderr)]
fn timing_device(indirect: bool) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let adapter = support::adapter(wgpu::PowerPreference::LowPower)?;
    let timing = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
    let required = if indirect {
        timing | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
    } else {
        timing
    };
    let wide_capable = adapter.get_info().backend != wgpu::Backend::Gl
        && adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::VERTEX_STORAGE)
        && adapter.limits().max_storage_buffers_per_shader_stage >= 4;
    if !adapter.features().contains(required) || !wide_capable {
        eprintln!(
            "{}: missing {:?}, vertex storage available: {wide_capable}",
            adapter.get_info().name,
            required - adapter.features()
        );
        return None;
    }
    // Keep the indirect test on the shader clipping path.
    let optional = if indirect {
        wgpu::Features::DEPTH32FLOAT_STENCIL8
    } else {
        wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES
    };
    let (device, queue) = support::device(
        &adapter,
        &wgpu::DeviceDescriptor {
            label: Some("iletki-3d profiling span test device"),
            required_features: required | (adapter.features() & optional),
            ..wgpu::DeviceDescriptor::default()
        },
    );
    Some((adapter, device, queue))
}

const ORIGIN: Vec3 = Vec3::new(661_858.0, 4_491_159.0, 120.0);

/// Two boxes, the front one hiding part of the back one, with the CAD passes switched on.
fn cad_scene() -> Scene3DLayer {
    let mut scene = Scene3DLayer::new(1);
    for (i, offset) in [Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.6, 0.0, 3.0)]
        .into_iter()
        .enumerate()
    {
        let mut mesh = Mesh3D::at_origin(ORIGIN + offset);
        mesh.push_box_with_edges(
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
            [120, 150, 200, 255],
            [10, 10, 10, 255],
            PickId::new(1, i as u32 + 1, 0),
            true,
        );
        scene.insert(mesh);
    }
    scene.set_edge_style(EdgeStyle::new(2.0).hidden(Some(
        HiddenEdgeStyle::new([90, 90, 90, 255]).dash(Some(EdgeDash::HIDDEN)),
    )));
    scene.set_silhouette(Some(SilhouetteConfig::new([0, 0, 0, 255])));
    scene.set_ground_shadow(Some(GroundShadowConfig::new(ORIGIN.z - 0.01)));
    scene.set_contact_shadows(Some(ContactShadowConfig::default()));
    scene
}

fn host(device: &wgpu::Device, adapter: &wgpu::Adapter) -> ViewportHost {
    let mut host = ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            initial_px: [96, 96],
            msaa_samples: 4,
            clear_color: [1.0, 1.0, 1.0, 1.0],
            upload_budget: iletki_core::UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    *host.camera_mut() = Camera::perspective_3d(
        ORIGIN + Vec3::new(9.0, -11.0, 8.0),
        ORIGIN + Vec3::new(0.3, 0.0, 1.5),
        Vec3::Z,
        45_f64.to_radians(),
        0.05,
    );
    host
}

fn frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    scene: &mut Scene3DLayer,
) {
    let mut enc = device.create_command_encoder(&Default::default());
    host.render_to_texture(device, queue, &mut enc, &(), &mut [scene]);
    queue.submit([enc.finish()]);
}

fn settle(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    scene: &mut Scene3DLayer,
) -> RgbaImage {
    for _ in 0..4 {
        frame(device, queue, host, scene);
    }
    host.readback_rgba_blocking(device, queue).unwrap()
}

#[test]
fn cad_passes_report_gpu_timings_without_changing_the_image() {
    let Some((adapter, device, queue)) = timing_device(false) else {
        return;
    };
    let mut scene = cad_scene();
    let mut host = host(&device, &adapter);
    let before = settle(&device, &queue, &mut host, &mut scene);

    // On-demand hosts reuse the cached frame; touching the camera repaints the same view.
    let _ = host.camera_mut();
    profiling::begin(&device);
    frame(&device, &queue, &mut host, &mut scene);
    let capture = profiling::finish(&device, &queue).unwrap();
    let after = host.readback_rgba_blocking(&device, &queue).unwrap();

    let labels: Vec<&str> = capture.gpu.iter().map(|(label, _)| *label).collect();
    for wanted in [
        "iletki-3d wide edges",
        "iletki-3d hidden edges",
        "iletki-3d silhouettes",
        "iletki-3d contact shadow",
        "iletki-3d ground shadow quad",
    ] {
        assert!(
            labels.contains(&wanted),
            "missing GPU timing {wanted:?} in {labels:?}"
        );
    }
    assert!(
        capture.gpu.iter().all(|(_, time)| time.as_secs_f64() < 1.0),
        "implausible GPU timings: {:?}",
        capture.gpu
    );
    assert_same_image(&before, &after, "CAD profiling capture");

    // The ground shadow mask is cached: a scene edit draws and times it again.
    scene.set_ground_shadow(Some(GroundShadowConfig::new(ORIGIN.z - 0.02)));
    profiling::begin(&device);
    frame(&device, &queue, &mut host, &mut scene);
    let capture = profiling::finish(&device, &queue).unwrap();
    let labels: Vec<&str> = capture.gpu.iter().map(|(label, _)| *label).collect();
    assert!(
        labels.contains(&"iletki-3d ground shadow mask"),
        "missing ground shadow mask timing in {labels:?}"
    );
}

#[test]
fn spans_record_nothing_outside_a_capture() {
    assert!(profiling::span("iletki-3d wide edges").is_none());
    assert!(profiling::pass("iletki-3d silhouettes").is_none());
}

/// GPU culling keeps hidden edges in their own list, timed apart and allocated only while
/// hidden edges are drawn.
#[test]
fn gpu_culled_hidden_edges_report_their_list_and_timings() {
    let Some((adapter, device, queue)) = timing_device(true) else {
        return;
    };
    // Enough chunks for GPU culling, a wall hiding most of them.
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
    let mut host = host(&device, &adapter);
    // 600 identical boxes upload first and share repeated pages; 600 different ones upload in
    // the next frame into normal pages.
    for (first, identical) in [(0u32, true), (600, false)] {
        for i in first..first + 600 {
            let (x, y) = (f64::from(i % 40) * 1.5 - 30.0, f64::from(i / 40) * 1.5);
            let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(x, y, 0.0));
            let (face, edge) = if identical {
                ([60, 110, 180, 255], [255, 255, 255, 255])
            } else {
                (
                    [60, 110, (i % 200) as u8, 255],
                    [255, 255, 200 + (i % 50) as u8, 255],
                )
            };
            m.push_box_with_edges(
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(0.5, 0.5, 0.5),
                face,
                edge,
                PickId::new(1, i + 1, 0),
                false,
            );
            scene.insert(m);
        }
        frame(&device, &queue, &mut host, &mut scene);
    }
    let mut step = 0.0;
    // A new view each time, so the layer prepares (and counts) the frame again.
    let mut capture = |scene: &mut Scene3DLayer, host: &mut ViewportHost| {
        step += 0.25;
        *host.camera_mut() = Camera::perspective_3d(
            ORIGIN + Vec3::new(step, -30.0, 3.0),
            ORIGIN + Vec3::new(0.0, 20.0, 0.0),
            Vec3::Z,
            60.0_f64.to_radians(),
            0.05,
        );
        settle(&device, &queue, host, scene);
        *host.camera_mut() = Camera::perspective_3d(
            ORIGIN + Vec3::new(step + 0.1, -30.0, 3.0),
            ORIGIN + Vec3::new(0.0, 20.0, 0.0),
            Vec3::Z,
            60.0_f64.to_radians(),
            0.05,
        );
        profiling::begin(&device);
        frame(&device, &queue, host, scene);
        profiling::finish(&device, &queue).unwrap()
    };
    let counter = |capture: &profiling::Capture, name: &str| {
        capture
            .counters
            .iter()
            .find(|(label, _)| *label == name)
            .map(|(_, value)| *value)
    };
    let gpu_labels = |capture: &profiling::Capture| -> Vec<&'static str> {
        capture.gpu.iter().map(|(label, _)| *label).collect()
    };

    scene.set_edge_style(EdgeStyle::new(2.0));
    let off = capture(&mut scene, &mut host);
    assert_eq!(
        counter(&off, "scene.gpu_cull_active"),
        Some(1),
        "GPU culling is off"
    );
    assert_eq!(
        counter(&off, "scene.gpu_cull_hidden_list_bytes"),
        Some(0),
        "a hidden-edge list exists without hidden edges"
    );
    let labels = gpu_labels(&off);
    assert!(
        !labels.contains(&"iletki gpu cull hidden edges"),
        "{labels:?}"
    );
    assert!(
        !labels.contains(&"iletki-3d hidden edges gpu cull"),
        "{labels:?}"
    );

    scene.set_edge_style(EdgeStyle::new(2.0).hidden(Some(HiddenEdgeStyle::new([255, 0, 0, 255]))));
    let on = capture(&mut scene, &mut host);
    assert_eq!(
        counter(&on, "scene.gpu_cull_active"),
        Some(1),
        "hidden edges turned GPU culling off"
    );
    // 20-byte indexed draws: one per packed edge chunk (600) and one for the repeated page, whose
    // 600 instances take a word each; then a count word per bucket.
    let bytes = counter(&on, "scene.gpu_cull_hidden_list_bytes").unwrap();
    let least = 601 * 20 + 600 * 4;
    assert!(
        (least..least + 1024).contains(&bytes),
        "hidden list of {bytes} bytes"
    );
    let labels = gpu_labels(&on);
    for wanted in [
        "iletki gpu cull hidden edges",
        "iletki-3d hidden edges gpu cull",
    ] {
        assert!(
            labels.contains(&wanted),
            "missing GPU timing {wanted:?} in {labels:?}"
        );
    }

    // Turning hidden edges off frees the list again.
    scene.set_edge_style(EdgeStyle::new(2.0));
    let again = capture(&mut scene, &mut host);
    assert_eq!(counter(&again, "scene.gpu_cull_hidden_list_bytes"), Some(0));
}

#[test]
fn shading_updates_and_heterogeneous_dpi_skip_visibility_and_pipeline_rebuilds() {
    let Some((adapter, device, queue)) = timing_device(false) else {
        return;
    };
    let mut scene = Scene3DLayer::new(1);
    let mut first_id = None;
    for i in 0..48u32 {
        let mut m =
            Mesh3D::at_origin(ORIGIN + Vec3::new((i % 8) as f64 * 2.0, (i / 8) as f64 * 2.0, 0.0));
        m.push_box_with_edges(
            Vec3::new(-0.6, -0.6, -0.6),
            Vec3::new(0.6, 0.6, 0.6),
            [160, 180, 200, 255],
            [20, 20, 20, 255],
            PickId::new(1, i + 1, 0),
            true,
        );
        let id = scene.insert(m);
        if first_id.is_none() {
            first_id = Some(id);
        }
    }
    scene.set_selected(first_id.unwrap(), true);
    scene.set_edge_style(EdgeStyle::new(2.0));
    scene.set_section_caps(SectionCapConfig::solid([0.8, 0.3, 0.2, 1.0]));

    let mut l1 = SceneLighting::default();
    l1.key_intensity = 0.8;
    let mut l2 = SceneLighting::default();
    l2.key_intensity = 0.3;
    scene.set_lighting(l1);

    let mut host_1x = host(&device, &adapter);
    let mut cam = Camera::perspective_3d(
        ORIGIN + Vec3::new(7.0, -18.0, 10.0),
        ORIGIN + Vec3::new(7.0, 5.0, 0.0),
        Vec3::Z,
        50_f64.to_radians(),
        0.05,
    );
    cam.set_clip_planes(&[Plane::from_normal_point(-Vec3::Z, ORIGIN).unwrap()]);
    *host_1x.camera_mut() = cam.clone();
    let _ = settle(&device, &queue, &mut host_1x, &mut scene);

    // 1. Custom lighting change on stationary camera must NOT rebuild visibility or pipelines,
    // while still updating the rendered color pixels.
    let before_img = host_1x.readback_rgba_blocking(&device, &queue).unwrap();
    scene.set_lighting(l2);
    profiling::begin(&device);
    frame(&device, &queue, &mut host_1x, &mut scene);
    let cap = profiling::finish(&device, &queue).unwrap();
    let after_img = host_1x.readback_rgba_blocking(&device, &queue).unwrap();
    assert_ne!(
        before_img.pixels, after_img.pixels,
        "set_lighting must still redraw updated shading"
    );
    let cpu_labels: Vec<&str> = cap.cpu.iter().map(|(label, _)| *label).collect();
    assert!(
        !cpu_labels.contains(&"scene.visibility"),
        "set_lighting must not trigger scene.visibility rebuild: {cpu_labels:?}"
    );
    assert!(
        !cap.counters
            .iter()
            .any(|(k, _)| *k == "scene.pipelines_built"),
        "custom-to-custom set_lighting must not recompile ScenePipelines: {:?}",
        cap.counters
    );
    assert!(
        !cpu_labels.contains(&"scene.section_cap_pipelines"),
        "set_lighting must not rebuild section cap pipelines: {cpu_labels:?}"
    );

    // 2. Alternating 1x DPI and 2x DPI viewports sharing one Scene3DLayer with wide edges must
    // warm-swap stashed pipelines with zero `ScenePipelines::build` recompilations after warmup.
    let mut host_2x = host(&device, &adapter);
    host_2x.resize(&device, [96, 96], 2.0);
    *host_2x.camera_mut() = cam;
    // Warm up both DPI pipeline sets.
    for _ in 0..2 {
        frame(&device, &queue, &mut host_1x, &mut scene);
        frame(&device, &queue, &mut host_2x, &mut scene);
    }
    // Now alternate 1x -> 2x -> 1x with camera touches and verify ZERO pipeline recompilations.
    let _ = host_1x.camera_mut();
    let _ = host_2x.camera_mut();
    profiling::begin(&device);
    frame(&device, &queue, &mut host_1x, &mut scene);
    frame(&device, &queue, &mut host_2x, &mut scene);
    let _ = host_1x.camera_mut();
    frame(&device, &queue, &mut host_1x, &mut scene);
    let cap_dpi = profiling::finish(&device, &queue).unwrap();
    assert!(
        !cap_dpi
            .counters
            .iter()
            .any(|(k, _)| *k == "scene.pipelines_built"),
        "alternating 1x/2x DPI viewports must swap stashed pipelines without recompiling: {:?}",
        cap_dpi.counters
    );
}

#[test]
fn downlevel_four_storage_buffers_activates_gpu_culling_and_hidden_edges() {
    let Some(adapter) = support::adapter(wgpu::PowerPreference::LowPower) else {
        return;
    };
    let wanted = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        | wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
    if !adapter.features().contains(wanted)
        || adapter.get_info().backend == wgpu::Backend::Gl
        || adapter.limits().max_storage_buffers_per_shader_stage < 4
    {
        return;
    }
    let mut limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
    limits.max_storage_buffers_per_shader_stage = 4;
    let (device, queue) = support::device(
        &adapter,
        &wgpu::DeviceDescriptor {
            label: Some("iletki-3d 4-ssbo gpu cull test"),
            required_features: wanted,
            required_limits: limits,
            ..wgpu::DeviceDescriptor::default()
        },
    );
    assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 4);

    let mut scene = Scene3DLayer::new(1);
    for batch in 0..2u32 {
        for i in 0..600u32 {
            let x = (i % 25) as f64 * 1.4 - 17.0;
            let y = (i / 25) as f64 * 1.4 + f64::from(batch) * 0.3;
            let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(x, y, f64::from(batch) * 2.0));
            let face = if batch == 0 {
                [140, 170, 200, 255]
            } else {
                [(i % 200) as u8 + 40, 130, 180, 255]
            };
            m.push_box_with_edges(
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(0.5, 0.5, 0.5),
                face,
                [20, 20, 20, 255],
                PickId::new(1, batch * 600 + i + 1, 0),
                true,
            );
            scene.insert(m);
        }
    }
    scene.set_edge_style(EdgeStyle::new(2.0).hidden(Some(HiddenEdgeStyle::new([80, 80, 80, 255]))));
    let mut h = host(&device, &adapter);
    *h.camera_mut() = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.0, -30.0, 6.0),
        ORIGIN + Vec3::new(0.0, 16.0, 1.0),
        Vec3::Z,
        60.0_f64.to_radians(),
        0.05,
    );
    let _ = settle(&device, &queue, &mut h, &mut scene);
    *h.camera_mut() = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.25, -30.0, 6.0),
        ORIGIN + Vec3::new(0.0, 16.0, 1.0),
        Vec3::Z,
        60.0_f64.to_radians(),
        0.05,
    );
    profiling::begin(&device);
    frame(&device, &queue, &mut h, &mut scene);
    let cap = profiling::finish(&device, &queue).unwrap();
    let captured = h.readback_rgba_blocking(&device, &queue).unwrap();
    let _ = h.camera_mut();
    frame(&device, &queue, &mut h, &mut scene);
    let uncaptured = h.readback_rgba_blocking(&device, &queue).unwrap();
    assert_same_image(&uncaptured, &captured, "four storage buffers, hidden edges");
    assert!(
        iletki_wgpu::ViewportLayer::<()>::uses_gpu_culling(&scene, h.viewport_id()),
        "uses_gpu_culling must be true on max_storage_buffers_per_shader_stage == 4"
    );
    let active = cap
        .counters
        .iter()
        .find(|(k, _)| *k == "scene.gpu_cull_active")
        .map(|(_, v)| *v);
    assert_eq!(
        active,
        Some(1),
        "GPU culling must activate with max_storage_buffers_per_shader_stage == 4"
    );
    let gpu_labels: Vec<&str> = cap.gpu.iter().map(|(label, _)| *label).collect();
    assert!(
        gpu_labels.contains(&"iletki gpu cull hidden edges"),
        "hidden-edge GPU cull must run on 4-SSBO device: {gpu_labels:?}"
    );
}

/// Compiling the culling shaders can take seconds on DX12 without DXC, so a scene pays for it only
/// once it is large enough to be culled on the GPU.
#[test]
fn culling_shaders_compile_only_once_the_scene_is_large_enough() {
    let Some((adapter, device, queue)) = timing_device(true) else {
        return;
    };
    let add = |scene: &mut Scene3DLayer, range: std::ops::Range<u32>| {
        for i in range {
            let cell = Vec3::new(f64::from(i % 40), f64::from(i / 40), 0.0) * 0.2;
            let mut mesh = Mesh3D::at_origin(ORIGIN + cell);
            mesh.push_box_with_edges(
                Vec3::ZERO,
                Vec3::splat(0.15),
                [120, 150, 200, 255],
                [10, 10, 10, 255],
                PickId::new(1, i, 0),
                true,
            );
            scene.insert(mesh);
        }
    };
    let captured = |host: &mut ViewportHost, scene: &mut Scene3DLayer| {
        profiling::begin(&device);
        let image = settle(&device, &queue, host, scene);
        let capture = profiling::finish(&device, &queue).unwrap();
        let compiled = capture
            .cpu
            .iter()
            .filter(|(label, _)| *label == "scene.gpu_cull_pipelines")
            .count();
        (image, compiled)
    };

    let mut grown_host = host(&device, &adapter);
    let mut grown = Scene3DLayer::new(1);
    add(&mut grown, 0..8);
    let (_, compiled) = captured(&mut grown_host, &mut grown);
    assert_eq!(compiled, 0, "a small scene compiled the culling shaders");

    add(&mut grown, 8..1600);
    let (after_growth, compiled) = captured(&mut grown_host, &mut grown);
    assert_eq!(
        compiled, 1,
        "a large scene compiles the culling shaders once"
    );

    let mut fresh = Scene3DLayer::new(1);
    add(&mut fresh, 0..1600);
    let (from_start, _) = captured(&mut host(&device, &adapter), &mut fresh);
    assert_same_image(&after_growth, &from_start, "grown and fresh scenes");
}
