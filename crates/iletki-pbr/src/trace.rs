//! GPU timing helpers for profiling captures. Ordinary builds compile them to plain calls.

use iletki_wgpu::wgpu;

/// Runs `draw` on `pass`, bracketed by a GPU timestamp span named `label` during a profiling
/// capture.
#[inline]
pub(crate) fn in_pass<'p, R>(
    pass: &mut wgpu::RenderPass<'p>,
    label: &'static str,
    draw: impl FnOnce(&mut wgpu::RenderPass<'p>) -> R,
) -> R {
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    if let Some(span) = iletki_wgpu::profiling::span(label) {
        span.begin(pass);
        let out = draw(pass);
        span.end(pass);
        return out;
    }
    #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
    let _ = label;
    draw(pass)
}

/// GPU timer for a whole render pass during a profiling capture.
pub(crate) struct PassTimer {
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    timer: Option<iletki_wgpu::profiling::Pass>,
}

impl PassTimer {
    /// Allocates the timer; it records nothing outside a capture.
    #[inline]
    pub(crate) fn new(label: &'static str) -> Self {
        #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
        let _ = label;
        Self {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            timer: iletki_wgpu::profiling::pass(label),
        }
    }

    /// Timestamp writes for the render pass descriptor.
    #[inline]
    pub(crate) fn render_writes(&self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let writes = self
            .timer
            .as_ref()
            .and_then(iletki_wgpu::profiling::Pass::render_writes);
        #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
        let writes = None;
        writes
    }

    /// Timestamp writes for the compute pass descriptor.
    #[inline]
    pub(crate) fn compute_writes(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let writes = self
            .timer
            .as_ref()
            .and_then(iletki_wgpu::profiling::Pass::compute_writes);
        #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
        let writes = None;
        writes
    }
}
