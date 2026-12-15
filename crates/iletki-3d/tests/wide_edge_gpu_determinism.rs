//! Deterministic GPU wide-edge culling regression test across multiple 256-workgroup scan
//! blocks (`> 256` workgroups, exercising `cull_phase2_edge_block_carry`), verifying bit-exact
//! repeatability across runs and pixel-exact agreement with CPU culling.

#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{EdgeStyle, Mesh3D, Scene3DLayer};
use iletki_core::{Camera, UploadBudget, Vec3, ViewportMode};
use iletki_wgpu::{ViewportConfig, ViewportHost, ViewportLayer, wgpu};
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

fn adapter() -> Option<wgpu::Adapter> {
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
            "requested wide_edge_gpu_determinism test backend is missing"
        );
    }
    adapter
}

fn build_multi_block_edge_scene(solid_color: Option<[u8; 4]>) -> Scene3DLayer {
    // 16,640 edged chunks span 260 workgroups of 64 lanes and exercise block carry.
    let mut scene = Scene3DLayer::new(1);
    let cols = 130usize;
    let rows = 128usize;
    for r in 0..rows {
        for c in 0..cols {
            let x = (c as f64 - cols as f64 * 0.5) * 0.12;
            let y = (r as f64 - rows as f64 * 0.5) * 0.12;
            let z = ((r * cols + c + 1) as f64) * 1e-4;
            let mut m = Mesh3D::at_origin(Vec3::new(x, y, z));
            let col = solid_color.unwrap_or([
                ((r * 7 + c * 3) % 220 + 35) as u8,
                ((r * 11 + c * 5) % 220 + 35) as u8,
                ((r * 13 + c * 17) % 220 + 35) as u8,
                255,
            ]);
            m.push_edge_line(Vec3::new(-0.08, 0.0, 0.0), Vec3::new(0.08, 0.04, 0.0), col);
            m.push_edge_line(Vec3::new(0.0, -0.08, 0.0), Vec3::new(0.04, 0.08, 0.0), col);
            scene.insert(m);
        }
    }
    scene.set_edge_style(EdgeStyle::new(3.0).antialiased(true));
    scene
}

#[test]
fn multi_block_gpu_wide_edge_culling_is_bit_exact_and_matches_cpu_fallback() {
    let Some(adapter) = adapter() else {
        return;
    };
    if !adapter
        .features()
        .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
        || adapter.get_info().backend == wgpu::Backend::Gl
    {
        return;
    }

    let wanted = wgpu::Features::DEPTH32FLOAT_STENCIL8
        | wgpu::Features::CLIP_DISTANCES
        | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    let (gpu_device, gpu_queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d wide_edge_gpu_determinism gpu"),
        required_features: adapter.features() & wanted,
        ..wgpu::DeviceDescriptor::default()
    }))
    .unwrap();
    let host = |device: &wgpu::Device| {
        ViewportHost::new_with_adapter(
            device,
            &adapter,
            ViewportConfig {
                initial_px: [128, 128],
                mode: ViewportMode::Continuous,
                msaa_samples: 1,
                clear_color: [0.0, 0.0, 0.0, 1.0],
                upload_budget: UploadBudget::UNLIMITED,
                ..ViewportConfig::default()
            },
        )
        .unwrap()
    };
    let mut gpu_host = host(&gpu_device);
    // Keep GPU culling features enabled. The scene needs 260 workgroups and more than 1 MiB
    // of cull records. Each device limit independently triggers the regular CPU cull path.
    let mut fallbacks = [
        (
            "scan width limit",
            wgpu::Limits {
                max_compute_workgroup_size_x: 128,
                ..wgpu::Limits::default()
            },
        ),
        (
            "workgroup limit",
            wgpu::Limits {
                max_compute_workgroups_per_dimension: 256,
                ..wgpu::Limits::default()
            },
        ),
        (
            "storage limit",
            wgpu::Limits {
                max_storage_buffer_binding_size: 1024 * 1024,
                ..wgpu::Limits::default()
            },
        ),
    ]
    .map(|(label, required_limits)| {
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some(label),
            required_features: adapter.features() & wanted,
            required_limits,
            ..wgpu::DeviceDescriptor::default()
        }))
        .unwrap();
        let cpu_host = host(&device);
        let mut scene = build_multi_block_edge_scene(Some([255, 128, 64, 255]));
        scene.set_edge_style(EdgeStyle::new(3.0).antialiased(false));
        (label, device, queue, cpu_host, scene)
    });

    let mut gpu_scene = build_multi_block_edge_scene(None);
    // The wide-edge pass leaves depth unchanged, so overlapping opaque edges use the last
    // submitted colour. A shared colour makes exact coverage comparable across draw orders.
    let mut gpu_hard_scene = build_multi_block_edge_scene(Some([255, 128, 64, 255]));
    gpu_hard_scene.set_edge_style(EdgeStyle::new(3.0).antialiased(false));

    let cameras = [
        (
            "perspective",
            Camera::perspective_3d(
                Vec3::new(0.0, -14.0, 10.0),
                Vec3::ZERO,
                Vec3::Z,
                45.0_f64.to_radians(),
                0.1,
            ),
        ),
        (
            "orthographic",
            Camera::ortho_3d(
                Vec3::new(0.0, 0.0, 20.0),
                Vec3::ZERO,
                Vec3::Y,
                12.0,
                0.1,
                60.0,
            ),
        ),
    ];

    for (cam_name, cam) in cameras {
        *gpu_host.camera_mut() = cam.clone();

        // Distinct colours and order-dependent AA blending make draw-order changes visible.
        for _ in 0..2 {
            let mut enc = gpu_device.create_command_encoder(&Default::default());
            gpu_host.render_to_texture(
                &gpu_device,
                &gpu_queue,
                &mut enc,
                &(),
                &mut [&mut gpu_scene],
            );
            gpu_queue.submit([enc.finish()]);
        }
        assert!(ViewportLayer::<()>::uses_gpu_culling(
            &gpu_scene,
            gpu_host.viewport_id()
        ));
        let mut first_aa: Option<Vec<u8>> = None;
        for run in 0..10 {
            let mut enc = gpu_device.create_command_encoder(&Default::default());
            gpu_host.render_to_texture(
                &gpu_device,
                &gpu_queue,
                &mut enc,
                &(),
                &mut [&mut gpu_scene],
            );
            gpu_queue.submit([enc.finish()]);
            let img = gpu_host
                .readback_rgba_blocking(&gpu_device, &gpu_queue)
                .unwrap();
            if let Some(ref base) = first_aa {
                let diffs = base
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(img.pixels.as_chunks::<4>().0.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    diffs, 0,
                    "multi-block GPU AA wide-edge render must be bit-exact across runs ({cam_name}, run={run})"
                );
            } else {
                let non_black = img
                    .pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0)
                    .count();
                assert!(non_black > 500, "scene must cover viewport ({cam_name})");
                first_aa = Some(img.pixels);
            }
        }

        for _ in 0..2 {
            let mut enc = gpu_device.create_command_encoder(&Default::default());
            gpu_host.render_to_texture(
                &gpu_device,
                &gpu_queue,
                &mut enc,
                &(),
                &mut [&mut gpu_hard_scene],
            );
            gpu_queue.submit([enc.finish()]);
        }
        let gpu_hard = gpu_host
            .readback_rgba_blocking(&gpu_device, &gpu_queue)
            .unwrap();
        assert!(ViewportLayer::<()>::uses_gpu_culling(
            &gpu_hard_scene,
            gpu_host.viewport_id()
        ));
        for (limit, device, queue, cpu_host, scene) in &mut fallbacks {
            *cpu_host.camera_mut() = cam.clone();
            let mut enc = device.create_command_encoder(&Default::default());
            cpu_host.render_to_texture(device, queue, &mut enc, &(), &mut [scene]);
            queue.submit([enc.finish()]);
            assert!(!ViewportLayer::<()>::uses_gpu_culling(
                scene,
                cpu_host.viewport_id()
            ));
            let cpu_hard = cpu_host.readback_rgba_blocking(device, queue).unwrap();
            let cpu_diffs = gpu_hard
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .zip(cpu_hard.pixels.as_chunks::<4>().0.iter())
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(
                cpu_diffs, 0,
                "multi-block GPU wide-edge culling must match CPU fallback pixel-for-pixel ({cam_name}, {limit})"
            );
        }
    }
}
