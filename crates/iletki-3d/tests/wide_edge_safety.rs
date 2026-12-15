//! Mathematical safety regression tests for projective wide-edge rendering:
//! guards against NaN, +Inf, -Inf, zero-length segments, near-zero-W near-plane crossings,
//! extreme coordinates/zoom, section planes, and MSAA 1x/4x in both perspective and orthographic
//! projections.

#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{EdgeDash, EdgeStyle, HiddenEdgeStyle, Mesh3D, Scene3DLayer, Vertex3D};
use iletki_core::{Camera, PickId, Plane, UploadBudget, Vec3};
use iletki_wgpu::{ViewportConfig, ViewportHost, wgpu};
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

fn adapter_and_device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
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
            "requested wide_edge_safety test backend is missing"
        );
    }
    let adapter = adapter?;
    let wanted = wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d wide edge safety test device"),
        required_features: adapter.features() & wanted,
        ..wgpu::DeviceDescriptor::default()
    }))
    .unwrap();
    Some((adapter, device, queue))
}

#[test]
fn wide_edges_reject_nan_inf_degenerate_and_survive_extreme_cameras_and_msaa() {
    let Some((adapter, device, queue)) = adapter_and_device() else {
        return;
    };
    let origin = Vec3::new(661_858.0, 4_491_159.0, 120.0);

    for msaa in [1u32, 4u32] {
        let mut host = ViewportHost::new_with_adapter(
            &device,
            &adapter,
            ViewportConfig {
                initial_px: [128, 128],
                msaa_samples: msaa,
                clear_color: [0.0, 0.0, 0.0, 1.0],
                upload_budget: UploadBudget::UNLIMITED,
                ..ViewportConfig::default()
            },
        )
        .unwrap();

        let mut mesh = Mesh3D::at_origin(origin);

        // Pair NaN, +Inf and -Inf with finite endpoints.
        mesh.edges.push(Vertex3D::new(
            [f32::NAN, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [255, 0, 0, 255],
        ));
        mesh.edges.push(Vertex3D::new(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [255, 0, 0, 255],
        ));
        mesh.edges.push(Vertex3D::new(
            [f32::INFINITY, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0, 255, 0, 255],
        ));
        mesh.edges.push(Vertex3D::new(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0, 255, 0, 255],
        ));
        mesh.edges.push(Vertex3D::new(
            [f32::NEG_INFINITY, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0, 255, 255, 255],
        ));
        mesh.edges.push(Vertex3D::new(
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0, 255, 255, 255],
        ));
        // Zero-length degenerate segment.
        mesh.push_edge_line(Vec3::ZERO, Vec3::ZERO, [0, 0, 255, 255]);
        let hostile_vertex_count = mesh.edges.len();
        // Keep a finite segment entirely in view at the closest zoom. The GL fallback
        // draws 1 px lines and can lose both endpoints of the kilometre-scale segment.
        mesh.push_edge_line(
            Vec3::new(-0.0003, 0.0001, 0.0),
            Vec3::new(0.0003, 0.0001, 0.0),
            [128, 255, 0, 255],
        );
        // Segment crossing near plane (w -> 0+).
        mesh.push_edge_line(
            Vec3::new(-2.0, -50.0, 0.0),
            Vec3::new(2.0, 50.0, 0.0),
            [255, 255, 0, 255],
        );
        // Huge coordinates segment.
        mesh.push_edge_line(
            Vec3::new(-1e6, 0.0, 0.0),
            Vec3::new(1e6, 0.0, 0.0),
            [0, 255, 255, 255],
        );
        // Valid reference edge + occluding box to exercise both visible and hidden wide-edge paths.
        mesh.push_edge_line(
            Vec3::new(-3.0, 0.0, 1.5),
            Vec3::new(3.0, 0.0, 1.5),
            [255, 128, 0, 255],
        );
        mesh.push_box(
            Vec3::new(-4.0, -4.0, 0.5),
            Vec3::new(4.0, 4.0, 0.9),
            [60, 60, 60, 255],
            PickId::new(1, 1, 0),
            false,
        );
        let style = EdgeStyle::new(3.0).antialiased(true).hidden(Some(
            HiddenEdgeStyle::new([255, 0, 255, 255])
                .width(3.0)
                .dash(Some(EdgeDash::new(5.0, 5.0))),
        ));
        let mut reference_mesh = mesh.clone();
        reference_mesh.edges.drain(..hostile_vertex_count);
        let mut scene = Scene3DLayer::new(1);
        scene.insert(mesh);
        scene.set_edge_style(style);
        let mut reference = Scene3DLayer::new(1);
        reference.insert(reference_mesh);
        reference.set_edge_style(style);

        let mut section_cam = Camera::perspective_3d(
            origin + Vec3::new(0.0, -10.0, 6.0),
            origin,
            Vec3::Z,
            60.0_f64.to_radians(),
            0.05,
        );
        section_cam.set_clip_planes(&[Plane::from_normal_point(Vec3::Y, origin).unwrap()]);

        let cameras = [
            (
                "persp_near_clip",
                Camera::perspective_3d(
                    origin + Vec3::new(0.0, -10.0, 2.0),
                    origin,
                    Vec3::Z,
                    60.0_f64.to_radians(),
                    0.05,
                ),
            ),
            (
                "persp_extreme_zoom_in",
                Camera::perspective_3d(
                    origin + Vec3::new(0.0, -0.001, 0.001),
                    origin,
                    Vec3::Z,
                    45.0_f64.to_radians(),
                    1e-4,
                ),
            ),
            (
                "persp_extreme_zoom_out",
                Camera::perspective_3d(
                    origin + Vec3::new(0.0, -5e5, 5e5),
                    origin,
                    Vec3::Z,
                    45.0_f64.to_radians(),
                    1.0,
                ),
            ),
            (
                "ortho_utm",
                Camera::ortho_3d(
                    origin + Vec3::new(0.0, 0.0, 100.0),
                    origin,
                    Vec3::Y,
                    20.0,
                    0.1,
                    500.0,
                ),
            ),
            ("persp_section_cut", section_cam),
        ];

        for (label, cam) in cameras {
            *host.camera_mut() = cam;
            let mut render = |layer: &mut Scene3DLayer| {
                for _ in 0..2 {
                    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("wide_edge_safety"),
                    });
                    host.render_to_texture(&device, &queue, &mut enc, &(), &mut [layer]);
                    queue.submit([enc.finish()]);
                }
                host.readback_rgba_blocking(&device, &queue).unwrap()
            };
            let img = render(&mut scene);
            let expected = render(&mut reference);
            let non_bg = img
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0)
                .count();
            assert!(
                non_bg > 0,
                "valid geometry must remain visible alongside hostile NaN/Inf edges ({label}, msaa={msaa})"
            );
            assert!(
                img.pixels == expected.pixels,
                "NaN/Inf and zero-length edges must leave pixels unchanged ({label}, msaa={msaa})"
            );
        }
    }
}
