//! Headless GPU tests for `Scene3DLayer::set_silhouette`: outlines lie on the near side of depth
//! jumps with the configured width, never on the background or inside a flat face, outline
//! objects in front of others, and leave picks unchanged.

#![cfg(not(target_arch = "wasm32"))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{Mesh3D, Scene3DLayer, SilhouetteConfig};
use iletki_core::{Camera, PickId, Vec3};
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

fn device() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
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
            "requested silhouette test backend is missing"
        );
    }
    let adapter = adapter?;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d silhouette test device"),
        required_features: adapter.features()
            & (wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES),
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()?;
    Some((adapter, device, queue))
}

/// Silhouettes sample scene depth; OpenGL targets disable depth sampling and degrade to a no-op.
fn silhouette_capable(adapter: &wgpu::Adapter) -> bool {
    adapter.get_info().backend != wgpu::Backend::Gl
}

const ORIGIN: Vec3 = Vec3::new(661_858.0, 4_491_159.0, 120.0);
const PX: u32 = 96;
const GREEN: [u8; 4] = [0, 255, 0, 255];

fn host(
    device: &wgpu::Device,
    adapter: &wgpu::Adapter,
    msaa: u32,
    perspective: bool,
) -> ViewportHost {
    let mut host = ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            initial_px: [PX, PX],
            msaa_samples: msaa,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            upload_budget: iletki_core::UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let eye = ORIGIN + Vec3::new(0.0, 0.0, 20.0);
    *host.camera_mut() = if perspective {
        Camera::perspective_3d(eye, ORIGIN, Vec3::Y, 40.0_f64.to_radians(), 0.05)
    } else {
        Camera::ortho_3d(eye, ORIGIN, Vec3::Y, 14.0, 0.05, 1_000.0)
    };
    host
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

fn pixel(img: &RgbaImage, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * img.width + x) * 4) as usize;
    [
        img.pixels[i],
        img.pixels[i + 1],
        img.pixels[i + 2],
        img.pixels[i + 3],
    ]
}

/// A grey box `half` wide on each side, its top at height `top`, chunk `object`.
fn box_mesh(half: f64, top: f64, object: u32) -> Mesh3D {
    let mut m = Mesh3D::at_origin(ORIGIN);
    m.push_box(
        Vec3::new(-half, -half, top - 1.0),
        Vec3::new(half, half, top),
        [128, 128, 128, 255],
        PickId::new(1, object, 0),
        false,
    );
    m.set_closed_solid(true);
    m
}

/// Green coverage of a pixel (0..1): how much of the outline colour replaced the grey face.
fn green(img: &RgbaImage, x: u32, y: u32) -> f64 {
    let [r, g, _, _] = pixel(img, x, y);
    (f64::from(g) - f64::from(r)).max(0.0) / 255.0
}

#[test]
fn outlines_lie_on_objects_with_their_width() {
    let Some((adapter, device, queue)) = device() else {
        return;
    };
    for msaa in [1, 4] {
        for perspective in [false, true] {
            for width in [1.0_f32, 2.0, 4.0] {
                let label = format!("msaa={msaa} perspective={perspective} width={width}");
                let mut h = host(&device, &adapter, msaa, perspective);
                let mut scene = Scene3DLayer::new(1);
                scene.insert(box_mesh(3.0, 0.0, 1));
                let plain = render(&device, &queue, &mut h, &mut scene);
                scene.set_silhouette(Some(SilhouetteConfig::new(GREEN).width(width)));
                let outlined = render(&device, &queue, &mut h, &mut scene);
                if !silhouette_capable(&adapter) {
                    assert_eq!(
                        outlined.pixels, plain.pixels,
                        "{label}: OpenGL degrades silhouettes cleanly to a no-op"
                    );
                    continue;
                }
                let background = pixel(&plain, 0, 0);
                for y in 0..PX {
                    for x in 0..PX {
                        if pixel(&outlined, x, y) == pixel(&plain, x, y) {
                            continue;
                        }
                        assert_ne!(
                            pixel(&plain, x, y),
                            background,
                            "{label}: outline on the background at ({x}, {y})"
                        );
                    }
                }
                // Across the box's left border on the middle row: one band `width` wide.
                let y = PX / 2;
                let band: f64 = (0..PX / 2).map(|x| green(&outlined, x, y)).sum();
                assert!(
                    (band - f64::from(width)).abs() <= 0.75,
                    "{label}: band {band:.2} px"
                );
                // The face's middle, away from any border, is untouched.
                assert_eq!(
                    pixel(&outlined, PX / 2, PX / 2),
                    pixel(&plain, PX / 2, PX / 2),
                    "{label}: inside of the face"
                );
            }
        }
    }
}

#[test]
fn objects_in_front_of_others_are_outlined() {
    let Some((adapter, device, queue)) = device() else {
        return;
    };
    let mut h = host(&device, &adapter, 1, false);
    let mut scene = Scene3DLayer::new(1);
    scene.insert(box_mesh(6.0, 0.0, 1));
    scene.insert(box_mesh(1.5, 4.0, 2));
    let plain = render(&device, &queue, &mut h, &mut scene);
    scene.set_silhouette(Some(SilhouetteConfig::new(GREEN).width(2.0)));
    let outlined = render(&device, &queue, &mut h, &mut scene);
    if !silhouette_capable(&adapter) {
        assert_eq!(
            outlined.pixels, plain.pixels,
            "OpenGL degrades silhouettes cleanly to a no-op"
        );
        return;
    }
    // The small box's border (the scene's middle third): outlined on the small box, inside it.
    let y = PX / 2;
    let small_left = (0..PX)
        .find(|&x| pixel(&plain, x, y) != pixel(&plain, 2, y))
        .map(|_| ());
    assert!(small_left.is_some());
    let band: f64 = (PX / 4..PX / 2).map(|x| green(&outlined, x, y)).sum();
    assert!(
        (band - 2.0).abs() <= 0.75,
        "band at the small box: {band:.2}"
    );
    // A depth ratio larger than the jump leaves the small box unoutlined.
    scene.set_silhouette(Some(
        SilhouetteConfig::new(GREEN).width(2.0).depth_ratio(10.0),
    ));
    let loose = render(&device, &queue, &mut h, &mut scene);
    let band: f64 = (PX / 4..PX / 2).map(|x| green(&loose, x, y)).sum();
    assert!(band < 0.05, "no outline below the depth ratio: {band:.2}");
}

#[test]
fn outlines_leave_picks_and_the_default_unchanged() {
    let Some((adapter, device, queue)) = device() else {
        return;
    };
    let mut h = host(&device, &adapter, 4, true);
    let mut scene = Scene3DLayer::new(1);
    scene.insert(box_mesh(3.0, 0.0, 1));
    let plain = render(&device, &queue, &mut h, &mut scene);
    let picks = |h: &mut ViewportHost, scene: &mut Scene3DLayer| {
        let mut layers: [&mut dyn iletki_wgpu::ViewportLayer<()>; 1] = [scene];
        h.pick_rect_blocking(&device, &queue, &(), &mut layers, [0, 0, PX, PX])
            .unwrap()
            .iter()
            .map(|hit| (hit.id, hit.depth.to_bits()))
            .collect::<Vec<_>>()
    };
    let before = picks(&mut h, &mut scene);
    scene.set_silhouette(Some(SilhouetteConfig::new(GREEN)));
    let _ = render(&device, &queue, &mut h, &mut scene);
    assert_eq!(picks(&mut h, &mut scene), before, "picks");
    scene.set_silhouette(None);
    assert_eq!(
        render(&device, &queue, &mut h, &mut scene).pixels,
        plain.pixels,
        "no silhouette: the picture as before"
    );
}

#[test]
fn orthographic_silhouettes_work_with_negative_near_and_hostile_dpi() {
    let Some((adapter, device, queue)) = device() else {
        return;
    };
    let mut h = host(&device, &adapter, 1, false);
    // Camera sits at z = +2 with negative near (-1000..1000): the foreground box (top at z = +6)
    // has negative eye-space depth (-4.0), and the background box (top at z = +2) sits at depth 0.
    let eye = ORIGIN + Vec3::new(0.0, 0.0, 2.0);
    *h.camera_mut() = Camera::ortho_3d(eye, ORIGIN, Vec3::Y, 14.0, -1_000.0, 1_000.0);
    let mut scene = Scene3DLayer::new(1);
    scene.insert(box_mesh(6.0, 2.0, 1));
    scene.insert(box_mesh(1.5, 6.0, 2));
    let plain = render(&device, &queue, &mut h, &mut scene);
    scene.set_silhouette(Some(SilhouetteConfig::new(GREEN).width(2.0)));
    let outlined = render(&device, &queue, &mut h, &mut scene);
    if !silhouette_capable(&adapter) {
        assert_eq!(outlined.pixels, plain.pixels);
        return;
    }
    // Flat interior of the negative-depth face must stay untouched (no sign-flip solid fill).
    assert_eq!(
        pixel(&outlined, PX / 2, PX / 2),
        pixel(&plain, PX / 2, PX / 2),
        "negative-depth ortho face interior must not be filled"
    );
    // Depth jump of 4.0 world units > 14.0 * 0.05 outlines the foreground box cleanly.
    let y = PX / 2;
    let band: f64 = (PX / 4..PX / 2).map(|x| green(&outlined, x, y)).sum();
    assert!(
        (band - 2.0).abs() <= 0.75,
        "negative-near ortho foreground band: {band:.2}"
    );
    // Raising depth_ratio above the jump removes the interior silhouette.
    scene.set_silhouette(Some(
        SilhouetteConfig::new(GREEN).width(2.0).depth_ratio(10.0),
    ));
    let loose = render(&device, &queue, &mut h, &mut scene);
    let loose_band: f64 = (PX / 4..PX / 2).map(|x| green(&loose, x, y)).sum();
    assert!(
        loose_band < 0.05,
        "negative-near ortho above depth_ratio: {loose_band:.2}"
    );
    // Hostile DPI scale keeps radius bounded and renders without hanging or crashing.
    h.resize(&device, [PX, PX], 1_000.0);
    scene.set_silhouette(Some(SilhouetteConfig::new(GREEN).width(8.0)));
    let _ = render(&device, &queue, &mut h, &mut scene);
}
