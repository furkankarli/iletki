use iletki_wgpu::wgpu;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

#[track_caller]
pub(crate) fn block_on<F: Future>(fut: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut boxed: Pin<Box<F>> = Box::pin(fut);
    let start = std::time::Instant::now();
    loop {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(60),
            "GPU operation timed out"
        );
        match boxed.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

pub(crate) fn headless_adapter() -> Option<wgpu::Adapter> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..wgpu::RequestAdapterOptions::default()
    }))
    .or_else(|_| {
        block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..wgpu::RequestAdapterOptions::default()
        }))
    });
    if let Some(expected) = std::env::var_os("ILETKI_EXPECT_BACKEND") {
        assert!(
            adapter.is_ok(),
            "required {expected:?} adapter: {:?}",
            adapter.as_ref().err()
        );
        if let Ok(adapter) = &adapter {
            let info = adapter.get_info();
            assert_eq!(
                info.backend.to_str(),
                expected,
                "unexpected adapter: {info:?}"
            );
        }
    }
    adapter.ok()
}
