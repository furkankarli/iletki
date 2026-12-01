//! Headless GPU tests for `Scene3DLayer::set_draw_order`: an `Under` layer never hides another
//! layer, and an `Over` layer is never hidden by one, in one host and one depth buffer.

#![cfg(not(target_arch = "wasm32"))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{Mesh3D, Scene3DLayer};
use iletki_core::{Camera, PickId, Vec3, ViewportMode};
use iletki_wgpu::{DrawOrder, RgbaImage, ViewportConfig, ViewportHost, ViewportLayer, wgpu};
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

fn device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..wgpu::RequestAdapterOptions::default()
    }))
    .ok()?;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d draw order test device"),
        required_features: adapter.features()
            & (wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES),
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()?;
    Some((adapter, device, queue))
}

const ORIGIN: Vec3 = Vec3::new(661_858.0, 4_491_159.0, 120.0);
const PX: u32 = 128;

fn host(
    device: &wgpu::Device,
    adapter: &wgpu::Adapter,
    msaa: u32,
    mode: ViewportMode,
) -> ViewportHost {
    let mut host = ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            initial_px: [PX, PX],
            msaa_samples: msaa,
            mode,
            upload_budget: iletki_core::UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    // Straight down: every quad and the box are centred on the view.
    *host.camera_mut() = Camera::perspective_3d(
        ORIGIN + Vec3::new(0.0, 0.0, 12.0),
        ORIGIN,
        Vec3::Y,
        50.0_f64.to_radians(),
        0.05,
    );
    host
}

fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    layers: &mut [&mut dyn ViewportLayer<()>],
) -> RgbaImage {
    for _ in 0..3 {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(device, queue, &mut enc, &(), layers);
        queue.submit([enc.finish()]);
    }
    host.readback_rgba_blocking(device, queue).unwrap()
}

/// An opaque box under the ground plane (`z` in `[-2, -1]`).
fn model_layer() -> Scene3DLayer {
    let mut m = Mesh3D::at_origin(ORIGIN);
    m.push_box(
        Vec3::new(-1.5, -1.5, -2.0),
        Vec3::new(1.5, 1.5, -1.0),
        [40, 90, 220, 255],
        PickId::new(1, 1, 0),
        true,
    );
    m.set_closed_solid(true);
    let mut layer = Scene3DLayer::new(1);
    layer.insert(m);
    layer
}

/// A horizontal, pickable quad of `color` at height `z`, `half` wide.
fn quad_layer(id: u16, z: f64, half: f64, color: [u8; 4]) -> Scene3DLayer {
    let mut m = Mesh3D::at_origin(ORIGIN);
    let v = |x: f64, y: f64| Vec3::new(x, y, z);
    let pick = PickId::new(id, 1, 0);
    m.push_triangle(v(-half, -half), v(half, -half), v(half, half), color, pick);
    m.push_triangle(v(-half, -half), v(half, half), v(-half, half), color, pick);
    let mut layer = Scene3DLayer::new(id);
    layer.insert(m);
    layer
}

fn pixel(img: &RgbaImage, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * img.width + x) * 4) as usize;
    [
        img.pixels[i],
        img.pixels[i + 1],
        img.pixels[i + 2],
        img.pixels[i + 3],
    ]
}

/// The layers picked around the centre of the view.
fn picked_layers(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    layers: &mut [&mut dyn ViewportLayer<()>],
) -> Vec<u16> {
    let mut ids: Vec<u16> = host
        .pick_rect_blocking(device, queue, &(), layers, [PX / 2 - 1, PX / 2 - 1, 3, 3])
        .unwrap()
        .iter()
        .map(|hit| hit.id.layer)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Every mode and sample count the host draws with.
const SETUPS: [(ViewportMode, u32); 4] = [
    (ViewportMode::OnDemand, 1),
    (ViewportMode::OnDemand, 4),
    (ViewportMode::Continuous, 1),
    (ViewportMode::Continuous, 4),
];

/// Pixels where `a` and `b` differ.
fn differing(a: &RgbaImage, b: &RgbaImage) -> usize {
    a.pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels.as_chunks::<4>().0)
        .filter(|(x, y)| x != y)
        .count()
}

#[test]
fn under_layers_never_hide_other_layers() {
    let Some((adapter, device, queue)) = device() else {
        return;
    };
    for (mode, msaa) in SETUPS {
        let mut h = host(&device, &adapter, msaa, mode);
        let mut model = model_layer();
        let alone = render(&device, &queue, &mut h, &mut [&mut model]);
        let centre = pixel(&alone, PX / 2, PX / 2);

        // A ground quad above the box covers it in the normal order...
        let mut ground = quad_layer(2, 0.0, 40.0, [200, 60, 60, 255]);
        let normal = render(&device, &queue, &mut h, &mut [&mut ground, &mut model]);
        assert_ne!(
            pixel(&normal, PX / 2, PX / 2),
            centre,
            "{mode:?} msaa={msaa}: normal order"
        );

        // ...and never as an under layer, whatever its place in the layer list.
        ground.set_draw_order(DrawOrder::Under);
        assert_eq!(ViewportLayer::<()>::draw_order(&ground), DrawOrder::Under);
        for order in [true, false] {
            let img = if order {
                render(&device, &queue, &mut h, &mut [&mut ground, &mut model])
            } else {
                render(&device, &queue, &mut h, &mut [&mut model, &mut ground])
            };
            // Every pixel the box draws alone is the box's; the rest is the ground.
            let background = pixel(
                &render(&device, &queue, &mut h, &mut [&mut Scene3DLayer::new(9)]),
                0,
                0,
            );
            // Interior pixels only: MSAA edges blend with whatever lies behind them.
            let interior = |x: u32, y: u32| {
                (x.saturating_sub(1)..=(x + 1).min(PX - 1)).all(|i| {
                    (y.saturating_sub(1)..=(y + 1).min(PX - 1))
                        .all(|j| pixel(&alone, i, j) != background)
                })
            };
            let mut box_pixels = 0;
            for y in 0..PX {
                for x in 0..PX {
                    let a = pixel(&alone, x, y);
                    if interior(x, y) {
                        box_pixels += 1;
                        assert_eq!(
                            pixel(&img, x, y),
                            a,
                            "{mode:?} msaa={msaa} under-first={order}: box pixel ({x}, {y})"
                        );
                    }
                }
            }
            assert!(box_pixels > 400, "the box is drawn ({box_pixels})");
            // The ground is never picked over the box either.
            let picked = if order {
                picked_layers(&device, &queue, &mut h, &mut [&mut ground, &mut model])
            } else {
                picked_layers(&device, &queue, &mut h, &mut [&mut model, &mut ground])
            };
            assert_eq!(
                picked,
                vec![1],
                "{mode:?} msaa={msaa} under-first={order}: picks"
            );
        }

        // Back to normal: the same picture as before.
        ground.set_draw_order(DrawOrder::Normal);
        let again = render(&device, &queue, &mut h, &mut [&mut ground, &mut model]);
        assert_eq!(
            differing(&again, &normal),
            0,
            "{mode:?} msaa={msaa}: normal order restored"
        );
    }
}

#[test]
fn over_layers_are_never_hidden_by_other_layers() {
    let Some((adapter, device, queue)) = device() else {
        return;
    };
    for (mode, msaa) in SETUPS {
        let mut h = host(&device, &adapter, msaa, mode);
        let mut model = model_layer();
        // A small quad far below the box: hidden by it in the normal order.
        let mut overlay = quad_layer(3, -10.0, 0.6, [240, 220, 40, 255]);
        let normal = render(&device, &queue, &mut h, &mut [&mut model, &mut overlay]);
        let mut overlay_alone = quad_layer(3, -10.0, 0.6, [240, 220, 40, 255]);
        let alone = render(&device, &queue, &mut h, &mut [&mut overlay_alone]);
        let centre = pixel(&alone, PX / 2, PX / 2);
        assert_ne!(
            pixel(&normal, PX / 2, PX / 2),
            centre,
            "{mode:?} msaa={msaa}: hidden"
        );

        overlay.set_draw_order(DrawOrder::Over);
        for order in [true, false] {
            let img = if order {
                render(&device, &queue, &mut h, &mut [&mut model, &mut overlay])
            } else {
                render(&device, &queue, &mut h, &mut [&mut overlay, &mut model])
            };
            assert_eq!(
                pixel(&img, PX / 2, PX / 2),
                centre,
                "{mode:?} msaa={msaa} overlay-last={order}: the overlay is drawn over the box"
            );
            let picked = if order {
                picked_layers(&device, &queue, &mut h, &mut [&mut model, &mut overlay])
            } else {
                picked_layers(&device, &queue, &mut h, &mut [&mut overlay, &mut model])
            };
            assert_eq!(
                picked,
                vec![3],
                "{mode:?} msaa={msaa} overlay-last={order}: picks"
            );
        }
    }
}
