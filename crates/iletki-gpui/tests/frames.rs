//! Exercise GPUI frame scheduling against real GPU copies without opening a window.
#![cfg(not(target_arch = "wasm32"))]

use iletki_core::{DrawPhase, DrawPhaseMask, Vec2};
use iletki_gpui::{BgraImage, GpuiViewport};
use iletki_wgpu::{PaintCtx, PrepareCtx, ViewportConfig, ViewportError, ViewportLayer, wgpu};
use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

fn wait<T>(future: impl Future<Output = T>) -> T {
    let mut future = pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    let start = Instant::now();
    loop {
        if let Poll::Ready(result) = future.as_mut().poll(&mut cx) {
            return result;
        }
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "GPU request timed out"
        );
        std::thread::yield_now();
    }
}

struct TwoUploads(bool);

impl ViewportLayer<()> for TwoUploads {
    fn id(&self) -> u16 {
        1
    }
    fn phases(&self) -> DrawPhaseMask {
        DrawPhaseMask::OPAQUE
    }
    fn prepare(&mut self, _: &mut PrepareCtx<'_, ()>) -> bool {
        std::mem::replace(&mut self.0, false)
    }
    fn paint(&self, _: DrawPhase, _: &mut wgpu::RenderPass<'_>, _: &PaintCtx<'_, ()>) {}
}

#[test]
fn active_bgra_pixels_survive_resize_and_coalesced_redraws() {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let expected = std::env::var_os("ILETKI_EXPECT_BACKEND");
    let adapter = match wait(instance.request_adapter(&Default::default())) {
        Ok(adapter) => adapter,
        Err(error)
            if expected.is_none() && std::env::var_os("ILETKI_REQUIRE_GPU_CULL").is_none() =>
        {
            eprintln!("Skipping GPUI test without an adapter: {error}");
            return;
        }
        Err(error) => panic!("Required adapter {expected:?}: {error}"),
    };
    let info = adapter.get_info();
    if let Some(expected) = expected {
        assert_eq!(info.backend.to_str(), expected);
    }
    let (device, queue) = wait(adapter.request_device(&Default::default())).unwrap();
    let unsupported = ViewportConfig {
        color_format: wgpu::TextureFormat::Rgba16Float,
        ..Default::default()
    };
    assert!(matches!(
        GpuiViewport::new(&device, &queue, unsupported),
        Err(ViewportError::UnsupportedColorFormat(_))
    ));

    for color_format in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
    ] {
        let config = ViewportConfig {
            color_format,
            initial_px: [31, 47],
            msaa_samples: 1,
            clear_color: [1., 0., 0., 1.],
            ..Default::default()
        };
        let mut view = GpuiViewport::new_with_adapter(&device, &queue, &adapter, config).unwrap();
        let first = view.update(&(), &mut []).unwrap();
        assert!(first.image.is_none() && first.needs_redraw);
        view.resize(Vec2::new(205.6, 71.2), 1.25).unwrap();
        let read = |view: &mut GpuiViewport| -> BgraImage {
            let start = Instant::now();
            loop {
                let next = view.update(&(), &mut []).unwrap();
                if let Some(image) = next.image {
                    assert_eq!([image.width, image.height], [257, 89]);
                    assert_eq!(image.pixels.len(), 257 * 89 * 4);
                    return image;
                }
                assert!(next.needs_redraw);
                assert!(
                    start.elapsed() < Duration::from_secs(30),
                    "frame timed out on {info:?}"
                );
                std::thread::yield_now();
            }
        };
        let red = read(&mut view);
        assert!(
            red.pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&p| p == [0, 0, 255, 255])
        );
        let idle = view.update(&(), &mut []).unwrap();
        assert!(idle.image.is_none() && !idle.needs_redraw);
        view.request_redraw();
        assert!(view.update(&(), &mut []).unwrap().needs_redraw);
        view.host_mut().set_clear_color([0., 1., 0., 1.]);
        view.host_mut().set_clear_color([0., 0., 1., 1.]);
        assert_eq!(read(&mut view).pixels, red.pixels);
        let blue = read(&mut view);
        assert!(
            blue.pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&p| p == [255, 0, 0, 255])
        );
        assert!(!view.update(&(), &mut []).unwrap().needs_redraw);
        let mut layer = TwoUploads(true);
        view.request_redraw();
        let partial = view.update(&(), &mut [&mut layer]).unwrap();
        assert!(partial.needs_redraw && partial.image.is_none() && !layer.0);
        view.host_mut().set_clear_color([0., 1., 0., 1.]);
        let complete = view.update(&(), &mut [&mut layer]).unwrap();
        assert!(complete.needs_redraw && complete.image.is_none());
        assert_eq!(read(&mut view).pixels, [0, 255, 0, 255].repeat(257 * 89));
        for (size, scale) in [
            (Vec2::new(f64::NAN, 4.), 1.),
            (Vec2::ZERO, 1.),
            (Vec2::new(7., 5.), f32::INFINITY),
        ] {
            view.resize(size, scale).unwrap();
            assert!(!view.update(&(), &mut []).unwrap().needs_redraw);
            assert!(view.begin_pick(&(), &mut [], Vec2::ZERO).unwrap().is_none());
        }
    }
}
