//! Headless GPU tests for `Scene3DLayer::set_draw_order`: an `Under` layer never hides another
//! layer, and an `Over` layer is never hidden by one, in one host and one depth buffer.

#![cfg(not(target_arch = "wasm32"))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{ChunkOptions, Mesh3D, Scene3DLayer, VisualStyle};
use iletki_core::{Camera, PickId, Plane, Vec3, ViewportMode};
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
            "requested draw_order test backend is missing"
        );
    }
    adapter
}

fn device_with(extra: wgpu::Features) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let adapter = adapter()?;
    let _guard = DEVICE_INIT_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let wanted = wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES | extra;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d draw order test device"),
        required_features: adapter.features() & wanted,
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()?;
    Some((adapter, device, queue))
}

fn device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    device_with(wgpu::Features::empty())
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

#[test]
fn large_under_and_over_layers_respect_order_with_gpu_cull_device() {
    let Some((adapter, device, queue)) = device_with(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
    else {
        return;
    };
    let mut h = host(&device, &adapter, 1, ViewportMode::Continuous);
    let mut model = model_layer();
    let alone = render(&device, &queue, &mut h, &mut [&mut model]);
    let model_centre = pixel(&alone, PX / 2, PX / 2);

    // 1,100 packed boxes (> GPU-culling threshold) in an Under layer, with a red slab above the
    // model at z = 0.0: it must never enter two-phase GPU culling or overwrite the Normal model.
    let mut under = quad_layer(2, 0.0, 40.0, [200, 60, 60, 255]);
    for i in 0..1_100u32 {
        let mut m = Mesh3D::at_origin(
            ORIGIN
                + Vec3::new(
                    f64::from(i % 40) * 0.2 - 4.0,
                    f64::from(i / 40) * 0.2 - 3.0,
                    0.2,
                ),
        );
        m.push_box(
            Vec3::new(-0.08, -0.08, -0.05),
            Vec3::new(0.08, 0.08, 0.05),
            [200, 60, 60, 255],
            PickId::new(2, i + 10, 0),
            false,
        );
        m.set_closed_solid(true);
        under.insert(m);
    }
    under.set_draw_order(DrawOrder::Under);

    let img_under = render(&device, &queue, &mut h, &mut [&mut model, &mut under]);
    assert!(
        !<Scene3DLayer as ViewportLayer<()>>::uses_gpu_culling(&under, h.id()),
        "Under layer must not enable two-phase GPU culling"
    );
    assert_eq!(
        pixel(&img_under, PX / 2, PX / 2),
        model_centre,
        "large Under layer must never cover the Normal model"
    );

    // 1,100 packed edged boxes in an Over layer, with a yellow box behind the model at z = -10.0:
    // every face and edge must draw over the Normal model even on a GPU-culling device.
    let mut over = Scene3DLayer::new(3);
    for i in 0..1_100u32 {
        let mut m = Mesh3D::at_origin(
            ORIGIN
                + Vec3::new(
                    f64::from(i % 40) * 0.02 - 0.4,
                    f64::from(i / 40) * 0.02 - 0.3,
                    -10.0,
                ),
        );
        m.push_box_with_edges(
            Vec3::new(-0.008, -0.008, -0.008),
            Vec3::new(0.008, 0.008, 0.008),
            [240, 220, 40, 255],
            [255, 255, 255, 255],
            PickId::new(3, i + 10, 0),
            false,
        );
        m.set_closed_solid(true);
        over.insert(m);
    }
    let mut center_box = Mesh3D::at_origin(ORIGIN);
    center_box.push_box_with_edges(
        Vec3::new(-0.8, -0.8, -10.5),
        Vec3::new(0.8, 0.8, -9.5),
        [240, 220, 40, 255],
        [255, 255, 255, 255],
        PickId::new(3, 9_999, 0),
        false,
    );
    center_box.set_closed_solid(true);
    over.insert(center_box);
    over.set_draw_order(DrawOrder::Over);

    let img_over = render(&device, &queue, &mut h, &mut [&mut model, &mut over]);
    assert!(
        !<Scene3DLayer as ViewportLayer<()>>::uses_gpu_culling(&over, h.id()),
        "Over layer must not enable two-phase GPU culling"
    );
    let c = pixel(&img_over, PX / 2, PX / 2);
    assert!(
        c[0] > 150 && c[1] > 130 && c[2] < 120,
        "large Over layer must draw yellow faces over the Normal model, got {c:?}"
    );
}

#[test]
fn under_style_unclipped_chunks_never_write_depth() {
    let Some((adapter, device, queue)) = device() else {
        return;
    };
    let mut h = host(&device, &adapter, 1, ViewportMode::OnDemand);
    // Clip plane keeping x <= 10 (keeps the model, triggers unclipped style pipelines on Under).
    h.camera_mut().set_clip_planes(&[Plane::from_normal_point(
        Vec3::new(-1.0, 0.0, 0.0),
        ORIGIN + Vec3::new(10.0, 0.0, 0.0),
    )
    .unwrap()]);
    let mut model = model_layer();
    let alone = render(&device, &queue, &mut h, &mut [&mut model]);
    let centre = pixel(&alone, PX / 2, PX / 2);

    // Unclipped Under quad above the model in Technical style: must still not write depth.
    let mut m = Mesh3D::at_origin(ORIGIN);
    let v = |x: f64, y: f64| Vec3::new(x, y, 0.0);
    let pick = PickId::new(2, 1, 0);
    m.push_triangle(
        v(-20.0, -20.0),
        v(20.0, -20.0),
        v(20.0, 20.0),
        [200, 60, 60, 255],
        pick,
    );
    m.push_triangle(
        v(-20.0, -20.0),
        v(20.0, 20.0),
        v(-20.0, 20.0),
        [200, 60, 60, 255],
        pick,
    );
    let mut under = Scene3DLayer::new(2);
    under.insert_with_options(m, ChunkOptions::new().clipped(false));
    under.set_draw_order(DrawOrder::Under);
    under.set_visual_style(VisualStyle::Technical);

    let img = render(&device, &queue, &mut h, &mut [&mut under, &mut model]);
    assert_eq!(
        pixel(&img, PX / 2, PX / 2),
        centre,
        "Under layer unclipped Technical style chunk must not hide the Normal model"
    );
}
