//! Headless GPU tests for profiling captures of the opt-in CAD passes: wide and hidden edges,
//! silhouettes, ground and contact shadows report their own GPU timings, and a capture leaves the
//! rendered image unchanged.

#![cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{
    ContactShadowConfig, EdgeDash, EdgeStyle, GroundShadowConfig, HiddenEdgeStyle, Mesh3D,
    Scene3DLayer, SilhouetteConfig,
};
use iletki_core::{Camera, PickId, Vec3};
use iletki_wgpu::{RgbaImage, ViewportConfig, ViewportHost, profiling, wgpu};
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

/// A device with in-pass timestamps, or `None` where the adapter cannot time inside passes or
/// pull edge vertices from storage buffers.
fn timing_device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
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
    let timing = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
    let wide_capable = adapter.get_info().backend != wgpu::Backend::Gl
        && adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::VERTEX_STORAGE)
        && adapter.limits().max_storage_buffers_per_shader_stage >= 4;
    if !adapter.features().contains(timing) || !wide_capable {
        return None;
    }
    let wanted = timing | wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d profiling span test device"),
        required_features: adapter.features() & wanted,
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()?;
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
    let Some((adapter, device, queue)) = timing_device() else {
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
    assert_eq!(before.width, after.width);
    assert!(before.pixels == after.pixels, "a capture changed the image");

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
