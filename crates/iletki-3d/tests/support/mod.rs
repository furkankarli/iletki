//! Common native GPU setup for the 3D test binaries.
//! Only discovery may skip locally. An advertised configuration must actually work.

use iletki_wgpu::wgpu;
use std::future::Future;
use std::pin::pin;
use std::sync::Mutex;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

static INIT: Mutex<()> = Mutex::new(());

#[track_caller]
pub(super) fn wait<T>(future: impl Future<Output = T>) -> T {
    let start = Instant::now();
    let mut future = pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return value;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "GPU operation timed out after 60 seconds"
        );
        std::thread::yield_now();
    }
}

#[track_caller]
#[allow(clippy::print_stderr)]
pub(super) fn adapter(preference: wgpu::PowerPreference) -> Option<wgpu::Adapter> {
    let _guard = INIT.lock().unwrap_or_else(|err| err.into_inner());
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let options = wgpu::RequestAdapterOptions {
        power_preference: preference,
        ..Default::default()
    };
    let result = wait(instance.request_adapter(&options)).or_else(|first| {
        wait(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            force_fallback_adapter: true,
            ..options
        }))
        .map_err(|fallback| format!("{first}; fallback: {fallback}"))
    });
    if let Some(expected) = std::env::var_os("ILETKI_EXPECT_BACKEND") {
        assert!(
            result.is_ok(),
            "required {expected:?} adapter: {:?}",
            result.as_ref().err()
        );
        if let Ok(adapter) = &result {
            let info = adapter.get_info();
            assert_eq!(
                info.backend.to_str(),
                expected,
                "unexpected adapter: {info:?}"
            );
        }
    } else if let Err(error) = &result {
        assert!(
            std::env::var_os("ILETKI_REQUIRE_GPU_CULL").is_none(),
            "GPU culling requires an adapter: {error}"
        );
        eprintln!("Skipping GPU test without an adapter: {error}");
    }
    result.ok()
}

#[track_caller]
#[allow(clippy::panic, clippy::print_stderr)]
pub(super) fn device(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> (wgpu::Device, wgpu::Queue) {
    let _guard = INIT.lock().unwrap_or_else(|err| err.into_inner());
    // A parallel test can own two independent devices for GPU/reference parity. Avoid
    // reserving performance-sized heaps for every small offscreen viewport.
    let desc = wgpu::DeviceDescriptor {
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        ..desc.clone()
    };
    let (device, queue) = wait(adapter.request_device(&desc)).unwrap_or_else(|err| {
        panic!(
            "device request {desc:?} failed on {:?}: {err}",
            adapter.get_info()
        )
    });
    let info = adapter.get_info();
    device.set_device_lost_callback(move |reason, message| {
        if reason != wgpu::DeviceLostReason::Destroyed {
            eprintln!("GPU device lost on {info:?} ({reason:?}): {message}");
        }
    });
    (device, queue)
}
