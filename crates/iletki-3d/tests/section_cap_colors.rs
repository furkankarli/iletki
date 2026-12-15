//! Headless GPU tests for `SectionCapColors::FromChunk`: each section cap takes the colour of the
//! chunk it cuts, on the direct, packed and storage paths, and follows palette recolouring.

#![cfg(not(target_arch = "wasm32"))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use iletki_3d::{
    ChunkOptions, Mesh3D, Scene3DLayer, SectionCapColors, SectionCapConfig, palette_index_color,
};
use iletki_core::{Camera, PickId, Plane, Vec3};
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
            "requested section_cap_colors test backend is missing"
        );
    }
    let adapter = adapter?;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki-3d cap colour test device"),
        required_features: adapter.features()
            & (wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES),
        ..wgpu::DeviceDescriptor::default()
    }))
    .ok()?;
    Some((adapter, device, queue))
}

const ORIGIN: Vec3 = Vec3::new(661_858.0, 4_491_159.0, 120.0);
const PX: u32 = 160;
const CAP: [f32; 4] = [0.1, 0.2, 0.9, 1.0];
const RED: [u8; 4] = [200, 40, 40, 255];
const GREEN: [u8; 4] = [40, 190, 60, 255];

fn host(device: &wgpu::Device, adapter: &wgpu::Adapter, msaa: u32) -> ViewportHost {
    let mut host = ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            initial_px: [PX, PX],
            msaa_samples: msaa,
            upload_budget: iletki_core::UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    // Looking along -X at the cut faces: +Y is to the right.
    let mut cam = Camera::perspective_3d(
        ORIGIN + Vec3::new(7.0, 0.0, 0.5),
        ORIGIN + Vec3::new(0.0, 0.0, 0.5),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.05,
    );
    // Keeps x < 0.
    cam.set_clip_planes(&[Plane::from_normal_point(Vec3::new(-1.0, 0.0, 0.0), ORIGIN).unwrap()]);
    *host.camera_mut() = cam;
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

fn cut_box(y0: f64, y1: f64, color: [u8; 4], object: u32) -> Mesh3D {
    let mut m = Mesh3D::at_origin(ORIGIN);
    m.push_box(
        Vec3::new(-1.5, y0, 0.0),
        Vec3::new(1.5, y1, 1.0),
        color,
        PickId::new(1, object, 0),
        true,
    );
    m.set_closed_solid(true);
    m
}

/// Two boxes cut by the plane (red at -Y, green at +Y) and, optionally, filler chunks so the
/// scene packs its geometry.
fn scene(palette: bool, filler: u32) -> Scene3DLayer {
    let mut s = Scene3DLayer::new(1);
    let opts = ChunkOptions::new().palette_indexed(palette);
    let (red, green) = if palette {
        (palette_index_color(0), palette_index_color(1))
    } else {
        (RED, GREEN)
    };
    for i in 0..filler {
        let x = -8.0 - f64::from(i % 10);
        let y = -4.0 + f64::from(i / 10) * 0.5;
        let mut m = Mesh3D::at_origin(ORIGIN);
        m.push_box(
            Vec3::new(x, y, 0.0),
            Vec3::new(x + 0.3, y + 0.3, 0.3),
            if palette {
                palette_index_color(2)
            } else {
                [120, 120, 120, 255]
            },
            PickId::new(1, 100 + i, 0),
            true,
        );
        m.set_closed_solid(true);
        s.insert_with_options(m, opts);
    }
    s.insert_with_options(cut_box(-2.0, -0.3, red, 1), opts);
    s.insert_with_options(cut_box(0.3, 2.0, green, 2), opts);
    if palette {
        s.set_palette(&[RED, GREEN, [120, 120, 120, 255]]);
    }
    s.set_section_caps(SectionCapConfig::solid(CAP));
    s
}

fn uniform_cap() -> [u8; 4] {
    [
        (CAP[0] * 255.0).round() as u8,
        (CAP[1] * 255.0).round() as u8,
        (CAP[2] * 255.0).round() as u8,
        255,
    ]
}

fn close(a: [u8; 4], b: [u8; 4]) -> bool {
    (0..3).all(|k| a[k].abs_diff(b[k]) <= 3)
}

/// Pixels showing the uniform cap colour, split into the left (red box) and right halves.
type Pixels = Vec<(u32, u32)>;

fn cap_pixels(img: &RgbaImage) -> (Pixels, Pixels) {
    let cap = [
        (CAP[0] * 255.0).round() as u8,
        (CAP[1] * 255.0).round() as u8,
        (CAP[2] * 255.0).round() as u8,
        255,
    ];
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for y in 0..img.height {
        for x in 0..img.width {
            let i = ((y * img.width + x) * 4) as usize;
            let px = [img.pixels[i], img.pixels[i + 1], img.pixels[i + 2], 255];
            if close(px, cap) {
                if x < img.width / 2 {
                    left.push((x, y))
                } else {
                    right.push((x, y))
                }
            }
        }
    }
    (left, right)
}

fn pixel(img: &RgbaImage, (x, y): (u32, u32)) -> [u8; 4] {
    let i = ((y * img.width + x) * 4) as usize;
    [img.pixels[i], img.pixels[i + 1], img.pixels[i + 2], 255]
}

fn share(img: &RgbaImage, pixels: &[(u32, u32)], color: [u8; 4]) -> f64 {
    let hits = pixels
        .iter()
        .filter(|&&p| close(pixel(img, p), color))
        .count();
    hits as f64 / pixels.len().max(1) as f64
}

#[test]
fn caps_take_the_colour_of_the_chunk_they_cut() {
    let Some((adapter, device, queue)) = device() else {
        return;
    };
    for msaa in [1, 4] {
        for (palette, filler) in [(false, 0), (false, 200), (true, 0), (true, 200)] {
            let label = format!("msaa={msaa} palette={palette} filler={filler}");
            let mut h = host(&device, &adapter, msaa);
            let mut s = scene(palette, filler);
            let uniform = render(&device, &queue, &mut h, &mut s);
            let (left, right) = cap_pixels(&uniform);
            assert!(left.len() > 200 && right.len() > 200, "{label}: caps drawn");

            // Weight 0 keeps the cap colour.
            s.set_section_cap_colors(SectionCapColors::FromChunk { weight: 0.0 });
            let zero = render(&device, &queue, &mut h, &mut s);
            assert!(
                share(&zero, &left, uniform_cap()) > 0.9,
                "{label}: weight 0"
            );
            s.set_section_cap_colors(SectionCapColors::FromChunk { weight: 1.0 });
            let coloured = render(&device, &queue, &mut h, &mut s);
            // Interior cap pixels (MSAA edges blend).
            assert!(share(&coloured, &left, RED) > 0.9, "{label}: red cap");
            assert!(share(&coloured, &right, GREEN) > 0.9, "{label}: green cap");

            if palette {
                // Recolouring the palette recolours the caps; nothing is uploaded again.
                let blue = [30, 60, 210, 255];
                s.set_palette_color(0, blue);
                let recoloured = render(&device, &queue, &mut h, &mut s);
                assert!(
                    share(&recoloured, &left, blue) > 0.9,
                    "{label}: recoloured cap"
                );
            }

            // Back to one colour: the same picture as before.
            s.set_section_cap_colors(SectionCapColors::Uniform);
            if palette {
                s.set_palette_color(0, RED);
            }
            let again = render(&device, &queue, &mut h, &mut s);
            assert_eq!(
                again.pixels, uniform.pixels,
                "{label}: uniform caps restored"
            );
        }
    }
}
