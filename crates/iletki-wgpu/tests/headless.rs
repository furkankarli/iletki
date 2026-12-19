//! Headless `wgpu` integration tests for `iletki-wgpu`:
//! - OnDemand static-cache reuse (zero static redraw on idle and overlay-only updates)
//! - Exact RGBA pixel verification of static scene + dynamic overlay compositing
//! - BorrowedPass blitting into an external target
//! - 64-bit `PickId` + Reversed-Z depth picking

#![cfg(not(target_arch = "wasm32"))]

use iletki_core::{DirtyFlags, DrawPhase, DrawPhaseMask, PickId, ViewportId, ViewportMode};
use iletki_wgpu::{
    CAMERA_WGSL, DEPTH_FORMAT, DEPTH_STENCIL_FORMAT, PICK_ID_FORMAT, PaintCtx, PassHookCtx,
    PassHookMask, PassHookStage, PassTargetDesc, PrepareCtx, ViewportConfig, ViewportError,
    ViewportHost, ViewportLayer, wgpu,
};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

#[track_caller]
fn block_on<F: Future>(fut: F) -> F::Output {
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

fn create_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    create_headless_device_with_limits(wgpu::Limits::default())
}

#[allow(clippy::expect_used)]
fn create_headless_device_with_limits(
    required_limits: wgpu::Limits,
) -> Option<(wgpu::Device, wgpu::Queue)> {
    let expected = std::env::var_os("ILETKI_EXPECT_BACKEND");
    let result = request_adapter(expected.as_deref());
    assert!(
        expected.is_none() || result.is_ok(),
        "could not use the expected {expected:?} backend: {:?}",
        result.as_ref().err()
    );
    let adapter = result.ok()?;
    let required_features = adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8;
    Some(
        block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("iletki test device"),
            required_features,
            required_limits,
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("headless GPU device"),
    )
}

#[allow(clippy::print_stderr)] // Include the selected adapter in the CI smoke test output.
fn request_adapter(expected: Option<&std::ffi::OsStr>) -> Result<wgpu::Adapter, String> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        ..wgpu::RequestAdapterOptions::default()
    };
    let adapter = block_on(instance.request_adapter(&options))
        .or_else(|_| {
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                force_fallback_adapter: true,
                ..options
            }))
        })
        .map_err(|error| error.to_string())?;
    let info = adapter.get_info();
    if let Some(expected) = expected {
        assert_eq!(info.backend.to_str(), expected, "unexpected GPU backend");
        eprintln!(
            "Backend {} using {} ({:?})",
            info.backend, info.name, info.device_type
        );
    }
    Ok(adapter)
}

#[test]
fn gpu_configuration_returns_errors_before_creating_pipelines() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let format = wgpu::TextureFormat::Rgba8Uint;
    let invalid_color = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: format,
            ..ViewportConfig::default()
        },
    );
    assert_eq!(
        invalid_color.unwrap_err(),
        ViewportError::UnsupportedColorFormat(format)
    );

    let config = ViewportConfig::default();
    let invalid_samples = ViewportHost::new(
        &device,
        ViewportConfig {
            msaa_samples: 2,
            ..config
        },
    );
    assert_eq!(
        invalid_samples.unwrap_err(),
        ViewportError::UnsupportedSampleCount {
            format: config.color_format,
            sample_count: 2,
        }
    );

    let mut host = ViewportHost::new(&device, config).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    let pass = PassTargetDesc {
        format: config.color_format,
        sample_count: 1,
        depth_format: Some(format),
        blend_alpha: false,
    };
    assert_eq!(
        host.prepare_for_pass(&device, &queue, &mut encoder, &(), &mut [], pass),
        Err(ViewportError::UnsupportedDepthFormat(format)),
    );
    assert_eq!(
        host.prepare_for_pass(
            &device,
            &queue,
            &mut encoder,
            &(),
            &mut [],
            PassTargetDesc {
                sample_count: 0,
                depth_format: None,
                ..pass
            }
        ),
        Err(ViewportError::UnsupportedSampleCount {
            format: pass.format,
            sample_count: 0
        }),
    );
    assert!(block_on(scope.pop()).is_none());
}

#[test]
fn target_sizing_and_readback_respect_device_limits() {
    let Some((device, queue)) = create_headless_device_with_limits(wgpu::Limits {
        max_texture_dimension_2d: 500,
        max_buffer_size: 16 * 1024,
        ..wgpu::Limits::default()
    }) else {
        return;
    };
    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            initial_px: [128, 128],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    host.resize(&device, [513, 128], 1.0);
    assert_eq!(host.size().active_px, [500, 128]);
    assert_eq!(host.size().allocated_px, [500, 256]);
    assert_eq!(
        host.size().uv_max.map(f32::to_bits),
        [1.0_f32, 0.5].map(f32::to_bits)
    );

    let mut encoder = device.create_command_encoder(&Default::default());
    let mut layers: [&mut dyn ViewportLayer<()>; 0] = [];
    host.render_to_texture(&device, &queue, &mut encoder, &(), &mut layers);
    queue.submit([encoder.finish()]);

    assert_eq!(
        host.readback_rgba_blocking(&device, &queue),
        Err(ViewportError::RegionTooLarge)
    );
    assert_eq!(
        host.pick_rect_blocking(&device, &queue, &(), &mut layers, [0, 0, 500, 128]),
        Err(ViewportError::RegionTooLarge)
    );
}

/// Test layer that draws a green quad in `Opaque`, an optional red center quad in `Overlay`, and
/// writes a 64-bit `PickId` in `Picking`.
struct SolidQuadLayer {
    opaque_pipe: Option<wgpu::RenderPipeline>,
    overlay_pipe: Option<wgpu::RenderPipeline>,
    pick_pipe: Option<wgpu::RenderPipeline>,
    draw_overlay: bool,
    pick_id: PickId,
}

impl SolidQuadLayer {
    fn new(pick_id: PickId) -> Self {
        Self {
            opaque_pipe: None,
            overlay_pipe: None,
            pick_pipe: None,
            draw_overlay: false,
            pick_id,
        }
    }
}

impl ViewportLayer<()> for SolidQuadLayer {
    fn id(&self) -> u16 {
        self.pick_id.layer
    }

    fn phases(&self) -> DrawPhaseMask {
        let base = DrawPhaseMask::OPAQUE.union(DrawPhaseMask::PICKING);
        if self.draw_overlay {
            base.union(DrawPhaseMask::OVERLAY)
        } else {
            base
        }
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, ()>) -> bool {
        if self.opaque_pipe.is_some() {
            return false;
        }
        let [id_lo, id_hi] = self.pick_id.to_rg32u();
        let src = format!(
            "{CAMERA_WGSL}
            @vertex fn vs_big(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
                var pos = array<vec2<f32>, 6>(
                    vec2(-0.8, -0.8), vec2(0.8, -0.8), vec2(0.8, 0.8),
                    vec2(-0.8, -0.8), vec2(0.8, 0.8), vec2(-0.8, 0.8),
                );
                // Reversed-Z depth 0.5 (well in front of far=0.0).
                return vec4(pos[i], 0.5, 1.0);
            }}
            @vertex fn vs_center(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
                var pos = array<vec2<f32>, 6>(
                    vec2(-0.25, -0.25), vec2(0.25, -0.25), vec2(0.25, 0.25),
                    vec2(-0.25, -0.25), vec2(0.25, 0.25), vec2(-0.25, 0.25),
                );
                return vec4(pos[i], 0.8, 1.0);
            }}
            @fragment fn fs_green() -> @location(0) vec4<f32> {{ return vec4(0.0, 1.0, 0.0, 1.0); }}
            @fragment fn fs_red() -> @location(0) vec4<f32> {{ return vec4(1.0, 0.0, 0.0, 1.0); }}
            @fragment fn fs_pick() -> @location(0) vec2<u32> {{ return vec2({id_lo}u, {id_hi}u); }}
            "
        );
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("solid quad test"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
        let layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("solid quad layout"),
                bind_group_layouts: &[Some(ctx.camera_bind_group_layout)],
                immediate_size: 0,
            });
        let mk_color = |vs: &str, fs: &str| {
            ctx.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("solid quad color"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vs),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fs),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: ctx.color_format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: ctx.depth_format,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: ctx.msaa_samples,
                        ..wgpu::MultisampleState::default()
                    },
                    multiview_mask: None,
                    cache: None,
                })
        };
        self.opaque_pipe = Some(mk_color("vs_big", "fs_green"));
        self.overlay_pipe = Some(mk_color("vs_center", "fs_red"));
        self.pick_pipe = Some(
            ctx.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("solid quad pick"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_big"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_pick"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: PICK_ID_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                }),
        );
        false
    }

    fn paint(&self, phase: DrawPhase, pass: &mut wgpu::RenderPass<'_>, _ctx: &PaintCtx<'_, ()>) {
        let pipe = match phase {
            DrawPhase::Opaque => self.opaque_pipe.as_ref(),
            DrawPhase::Overlay => self.overlay_pipe.as_ref(),
            DrawPhase::Picking => self.pick_pipe.as_ref(),
            _ => None,
        };
        if let Some(p) = pipe {
            pass.set_pipeline(p);
            pass.draw(0..6, 0..1);
        }
    }
}

#[test]
fn on_demand_caches_static_scene_and_picks_64bit_id() {
    let Some((device, queue)) = create_headless_device() else {
        // CI host without any GPU or software Vulkan/DX12/Metal adapter.
        return;
    };

    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 1,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            mode: ViewportMode::OnDemand,
            initial_px: [128, 128],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let expected_id = PickId::new(7, 42_001, 19);
    let mut layer = SolidQuadLayer::new(expected_id);

    // Frame 1: static scene builds into static_cache.
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let stats1 = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut layer];
        let out = host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
        assert_eq!(out.active_px, [128, 128]);
        assert!((out.uv_max[0] - 0.5).abs() < 1e-6);
        out.stats
    };
    queue.submit(std::iter::once(enc.finish()));
    assert!(stats1.static_rebuilt);
    assert!(!stats1.dynamic_drawn);

    let img1 = host.readback_rgba_blocking(&device, &queue).unwrap();
    // Center is green, corner is black.
    assert_eq!(img1.pixel(64, 64), Some([0, 255, 0, 255]));
    assert_eq!(img1.pixel(2, 2), Some([0, 0, 0, 255]));

    // Frame 2 (idle): zero static redraws, zero dynamic redraws!
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let stats2 = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut layer];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers)
            .stats
    };
    queue.submit(std::iter::once(enc.finish()));
    assert!(!stats2.static_rebuilt);
    assert!(!stats2.dynamic_drawn);
    assert_eq!(stats2.layer_draws, 0);

    // Frame 3 (overlay-only dirty): static scene stays cached (0 opaque draws!), red overlay runs!
    layer.draw_overlay = true;
    host.mark_dirty(DirtyFlags::OVERLAY);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let stats3 = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut layer];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers)
            .stats
    };
    queue.submit(std::iter::once(enc.finish()));
    assert!(!stats3.static_rebuilt);
    assert!(stats3.dynamic_drawn);
    assert_eq!(stats3.layer_draws, 1);

    let img3 = host.readback_rgba_blocking(&device, &queue).unwrap();
    // Center is now red (overlay), mid-ring stays green (blitted from static_cache), corner black!
    assert_eq!(img3.pixel(64, 64), Some([255, 0, 0, 255]));
    assert_eq!(img3.pixel(30, 64), Some([0, 255, 0, 255]));
    assert_eq!(img3.pixel(2, 2), Some([0, 0, 0, 255]));

    // GPU 64-bit ID + depth picking at center.
    let hits = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut layer];
        host.pick_rect_blocking(&device, &queue, &(), &mut layers, [60, 60, 9, 9])
            .unwrap()
    };
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, expected_id);
    assert!((hits[0].depth - 0.5).abs() < 1e-4);

    // Picking in empty corner returns no hits.
    let empty = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut layer];
        host.pick_rect_blocking(&device, &queue, &(), &mut layers, [0, 0, 4, 4])
            .unwrap()
    };
    assert!(empty.is_empty());

    // Async cross-platform GPU picking path (also available on wasm32/WebGPU) matches blocking.
    let async_hits = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut layer];
        block_on(host.pick_rect_async(&device, &queue, &(), &mut layers, [60, 60, 9, 9])).unwrap()
    };
    assert_eq!(async_hits.len(), 1);
    assert_eq!(async_hits[0].id, expected_id);
    assert!((async_hits[0].depth - 0.5).abs() < 1e-4);
}

#[test]
fn pick_can_start_before_render_and_outlive_the_viewport() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            msaa_samples: 1,
            initial_px: [128, 128],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let id = PickId::new(7, 98, 3);
    let mut layer = SolidQuadLayer::new(id);
    let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut layer];
    let mut request = host
        .begin_pick_rect(&device, &queue, &(), &mut layers, [60, 60, 9, 9])
        .unwrap();
    let mut corner = host
        .begin_pick_rect(&device, &queue, &(), &mut layers, [0, 0, 9, 9])
        .unwrap();
    let empty = block_on(std::future::poll_fn(|_| corner.try_read())).unwrap();
    assert!(empty.is_empty());
    let mut reused = host
        .begin_pick_rect(&device, &queue, &(), &mut layers, [63, 63, 3, 3])
        .unwrap();
    let hits = block_on(std::future::poll_fn(|_| reused.try_read())).unwrap();
    assert_eq!(hits.first().map(|hit| hit.id), Some(id));

    host.resize(&device, [512, 384], 2.0);
    drop(host);
    drop(layer);

    let hits = block_on(std::future::poll_fn(|_| request.try_read())).unwrap();
    assert_eq!(hits.first().map(|hit| hit.id), Some(id));
    assert_eq!(
        request.try_read(),
        Poll::Ready(Err(ViewportError::PickAlreadyRead))
    );
}

struct HookProbeLayer {
    hooks: PassHookMask,
    want_stencil: bool,
    draw_overlay: bool,
    draw_opaque: bool,
    seen_depth_format: Option<wgpu::TextureFormat>,
    stages_seen: Vec<PassHookStage>,
    post_resolved_saw_depth_sample: bool,
    post_opaque_pipe: Option<(wgpu::TextureFormat, u32, wgpu::RenderPipeline)>,
    post_resolved_pipe: Option<wgpu::RenderPipeline>,
    rev: iletki_wgpu::LayerRevision,
}

impl HookProbeLayer {
    fn new() -> Self {
        Self {
            hooks: PassHookMask::NONE,
            want_stencil: false,
            draw_overlay: false,
            draw_opaque: false,
            seen_depth_format: None,
            stages_seen: Vec::new(),
            post_resolved_saw_depth_sample: false,
            post_opaque_pipe: None,
            post_resolved_pipe: None,
            rev: iletki_wgpu::LayerRevision::new(),
        }
    }
}

impl ViewportLayer<()> for HookProbeLayer {
    fn id(&self) -> u16 {
        9
    }

    fn revision(&self) -> iletki_wgpu::LayerRevision {
        self.rev
    }

    fn phases(&self) -> DrawPhaseMask {
        let mut mask = DrawPhaseMask::NONE;
        if self.draw_opaque {
            mask = mask.union(DrawPhaseMask::OPAQUE);
        }
        if self.draw_overlay {
            mask = mask.union(DrawPhaseMask::OVERLAY);
        }
        mask
    }

    fn requires_stencil(&self, _viewport_id: ViewportId) -> bool {
        self.want_stencil
    }

    fn pass_hooks(&self, _viewport_id: ViewportId) -> PassHookMask {
        self.hooks
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, ()>) -> bool {
        self.seen_depth_format = Some(ctx.depth_format);
        let needs_post_opaque = self
            .post_opaque_pipe
            .as_ref()
            .is_none_or(|(df, msaa, _)| *df != ctx.depth_format || *msaa != ctx.msaa_samples);
        if needs_post_opaque && self.hooks.contains(PassHookStage::PostOpaque) {
            let shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("hook post opaque shader"),
                    source: wgpu::ShaderSource::Wgsl(
                        r#"
                        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                            var p = array<vec2<f32>, 3>(
                                vec2<f32>(-1.0, -1.0),
                                vec2<f32>( 3.0, -1.0),
                                vec2<f32>(-1.0,  3.0)
                            );
                            return vec4<f32>(p[i], 0.5, 1.0);
                        }
                        @fragment fn fs() -> @location(0) vec4<f32> {
                            return vec4<f32>(0.0, 0.0, 1.0, 1.0);
                        }
                        "#
                        .into(),
                    ),
                });
            let pipe = ctx
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("hook post opaque pipe"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: ctx.color_format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: ctx.depth_format,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::Always),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: ctx.msaa_samples,
                        ..Default::default()
                    },
                    multiview_mask: None,
                    cache: None,
                });
            self.post_opaque_pipe = Some((ctx.depth_format, ctx.msaa_samples, pipe));
        }
        if self.post_resolved_pipe.is_none()
            && self.hooks.contains(PassHookStage::PostSceneResolved)
        {
            let shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("hook post resolved shader"),
                    source: wgpu::ShaderSource::Wgsl(
                        r#"
                        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                            var p = array<vec2<f32>, 3>(
                                vec2<f32>(-1.0, -1.0),
                                vec2<f32>( 3.0, -1.0),
                                vec2<f32>(-1.0,  3.0)
                            );
                            return vec4<f32>(p[i], 0.5, 1.0);
                        }
                        @fragment fn fs() -> @location(0) vec4<f32> {
                            return vec4<f32>(1.0, 1.0, 0.0, 1.0);
                        }
                        "#
                        .into(),
                    ),
                });
            self.post_resolved_pipe = Some(ctx.device.create_render_pipeline(
                &wgpu::RenderPipelineDescriptor {
                    label: Some("hook post resolved pipe"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: ctx.color_format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: ctx.pipeline_cache(),
                },
            ));
        }
        false
    }

    fn encode_pass_hook(
        &mut self,
        stage: PassHookStage,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, ()>,
    ) {
        assert!(ctx.pipeline_cache().is_none());
        self.stages_seen.push(stage);
        match stage {
            PassHookStage::PreScene => {}
            PassHookStage::PostOpaque => {
                if let Some((_, _, pipe)) = &self.post_opaque_pipe {
                    let stencil_ops =
                        ctx.depth_format
                            .has_stencil_aspect()
                            .then_some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            });
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("probe post opaque"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: ctx.color_attachment_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: ctx.depth_stencil_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    // Paint a blue square in the top-left [0..16, 0..16] corner.
                    pass.set_viewport(0.0, 0.0, 16.0, 16.0, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, 16, 16);
                    pass.set_pipeline(pipe);
                    pass.draw(0..3, 0..1);
                }
            }
            PassHookStage::PostSceneResolved => {
                self.post_resolved_saw_depth_sample = ctx.depth_sample_view.is_some();
                if let (Some(resolved), Some(pipe)) =
                    (ctx.resolved_color_view, &self.post_resolved_pipe)
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("probe post resolved"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: resolved,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    // Paint a yellow square in the bottom-right [112..128, 112..128] corner.
                    pass.set_viewport(112.0, 112.0, 16.0, 16.0, 0.0, 1.0);
                    pass.set_scissor_rect(112, 112, 16, 16);
                    pass.set_pipeline(pipe);
                    pass.draw(0..3, 0..1);
                }
            }
        }
    }

    fn paint(&self, _phase: DrawPhase, _pass: &mut wgpu::RenderPass<'_>, _ctx: &PaintCtx<'_, ()>) {}
}

#[test]
fn pass_hooks_and_lazy_stencil_execute_and_toggle_cleanly() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 4,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            mode: ViewportMode::OnDemand,
            initial_px: [128, 128],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let mut probe = HookProbeLayer::new();

    // Default state: plain Depth32Float, zero hooks invoked.
    assert_eq!(host.depth_format(), DEPTH_FORMAT);
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut probe];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
    }
    queue.submit([enc.finish()]);
    assert_eq!(host.depth_format(), DEPTH_FORMAT);
    assert!(probe.stages_seen.is_empty());

    // Enable lazy stencil + all three pass hooks.
    probe.want_stencil = true;
    probe.hooks = PassHookMask::ALL;
    host.mark_dirty(DirtyFlags::STATIC_SCENE);
    let mut enc = device.create_command_encoder(&Default::default());
    let stats = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut probe];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers)
            .stats
    };
    queue.submit([enc.finish()]);
    if host.supports_stencil(&device) {
        assert_eq!(host.depth_format(), DEPTH_STENCIL_FORMAT);
        assert_eq!(probe.seen_depth_format, Some(DEPTH_STENCIL_FORMAT));
        assert!(stats.target_reallocated);
    }
    assert_eq!(
        probe.stages_seen,
        vec![
            PassHookStage::PreScene,
            PassHookStage::PostOpaque,
            PassHookStage::PostSceneResolved,
        ]
    );
    if device.adapter_info().backend != wgpu::Backend::Gl {
        assert!(probe.post_resolved_saw_depth_sample);
    }
    let img = host.readback_rgba_blocking(&device, &queue).unwrap();
    assert_eq!(img.pixel(8, 8), Some([0, 0, 255, 255]));
    assert_eq!(img.pixel(120, 120), Some([255, 255, 0, 255]));
    assert_eq!(img.pixel(64, 64), Some([0, 0, 0, 255]));

    // Idle OnDemand frame: static scene & hooks remain cached (zero re-runs).
    probe.stages_seen.clear();
    let mut enc = device.create_command_encoder(&Default::default());
    let idle_stats = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut probe];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers)
            .stats
    };
    queue.submit([enc.finish()]);
    assert!(!idle_stats.static_rebuilt);
    assert!(probe.stages_seen.is_empty());

    // Continuous mode with overlay + post-scene resolved hook routes cleanly and keeps both corners.
    host.set_mode(ViewportMode::Continuous);
    probe.draw_overlay = true;
    probe.stages_seen.clear();
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut probe];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
    }
    queue.submit([enc.finish()]);
    assert_eq!(
        probe.stages_seen,
        vec![
            PassHookStage::PreScene,
            PassHookStage::PostOpaque,
            PassHookStage::PostSceneResolved,
        ]
    );
    let cont_img = host.readback_rgba_blocking(&device, &queue).unwrap();
    assert_eq!(cont_img.pixel(8, 8), Some([0, 0, 255, 255]));
    assert_eq!(cont_img.pixel(120, 120), Some([255, 255, 0, 255]));

    // Disable stencil and hooks: depth target drops back to plain Depth32Float.
    probe.want_stencil = false;
    probe.hooks = PassHookMask::NONE;
    probe.draw_overlay = false;
    probe.stages_seen.clear();
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut probe];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
    }
    queue.submit([enc.finish()]);
    assert_eq!(host.depth_format(), DEPTH_FORMAT);
    assert!(probe.stages_seen.is_empty());
    assert!(host.pipeline_cache().is_none());
    host.set_pipeline_cache(None);
    assert!(host.pipeline_cache().is_none());
}

#[test]
fn depth_sampling_follows_hook_layers_with_release_hysteresis() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 4,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            mode: ViewportMode::Continuous,
            initial_px: [64, 64],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let mut probe = HookProbeLayer::new();
    let frame = |host: &mut ViewportHost, probe: &mut HookProbeLayer| {
        let mut enc = device.create_command_encoder(&Default::default());
        let stats = {
            let mut layers: [&mut dyn ViewportLayer<()>; 1] = [probe];
            host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers)
                .stats
        };
        queue.submit([enc.finish()]);
        stats
    };
    let sampling = device.adapter_info().backend != wgpu::Backend::Gl;

    // Without depth consumers the first frame keeps the plain attachment it started with.
    assert!(!frame(&mut host, &mut probe).target_reallocated);

    // A hook layer gets a sampleable depth view in the very frame it appears.
    probe.hooks = PassHookMask::POST_SCENE_RESOLVED;
    let stats = frame(&mut host, &mut probe);
    assert_eq!(stats.target_reallocated, sampling);
    assert_eq!(probe.post_resolved_saw_depth_sample, sampling);

    // Once the hooks go away, the attachment is released only after the hysteresis window.
    probe.hooks = PassHookMask::NONE;
    let released: Vec<usize> = (0..130)
        .filter(|_| frame(&mut host, &mut probe).target_reallocated)
        .collect();
    if sampling {
        assert_eq!(released, [119]);
    } else {
        assert!(released.is_empty());
    }

    // Re-enabling them upgrades again without losing a frame.
    probe.hooks = PassHookMask::POST_SCENE_RESOLVED;
    probe.post_resolved_saw_depth_sample = false;
    let stats = frame(&mut host, &mut probe);
    assert_eq!(stats.target_reallocated, sampling);
    assert_eq!(probe.post_resolved_saw_depth_sample, sampling);
}

#[test]
fn set_camera_dedup_shading_revision_and_resize_preserve_caches() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 1,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            mode: ViewportMode::OnDemand,
            initial_px: [128, 128],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let mut probe = HookProbeLayer::new();
    probe.draw_opaque = true;
    let initial_cam = host.camera().clone();

    let mut enc = device.create_command_encoder(&Default::default());
    let first = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut probe];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers)
            .stats
    };
    queue.submit([enc.finish()]);
    assert!(first.static_rebuilt);

    // Passing an identical camera to `set_camera` must return `false` and preserve static cache.
    assert!(!host.set_camera(initial_cam.clone()));
    let mut enc = device.create_command_encoder(&Default::default());
    let idle = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut probe];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers)
            .stats
    };
    queue.submit([enc.finish()]);
    assert!(
        !idle.static_rebuilt,
        "set_camera with an identical camera must not invalidate static cache"
    );

    // Passing a changed camera returns `true` and triggers a rebuild.
    let moved_cam = iletki_core::Camera::perspective_3d(
        iletki_core::Vec3::new(0.0, -5.0, 2.0),
        iletki_core::Vec3::ZERO,
        iletki_core::Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    );
    assert!(host.set_camera(moved_cam));
    let mut enc = device.create_command_encoder(&Default::default());
    let moved = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut probe];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers)
            .stats
    };
    queue.submit([enc.finish()]);
    assert!(moved.static_rebuilt);

    // `LayerRevision::mark_shading()` invalidates `static_only()` (forcing color redraw) while
    // keeping `geometry_only()` and `without_shading()` untouched.
    let before_rev = probe.rev;
    probe.rev.mark_shading();
    assert_eq!(probe.rev.geometry_only(), before_rev.geometry_only());
    assert_eq!(probe.rev.without_shading(), before_rev.without_shading());
    assert_ne!(probe.rev.static_only(), before_rev.static_only());

    let mut enc = device.create_command_encoder(&Default::default());
    let shaded = {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut probe];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers)
            .stats
    };
    queue.submit([enc.finish()]);
    assert!(
        shaded.static_rebuilt,
        "mark_shading() must trigger a static color redraw in ViewportHost"
    );

    // Resize within the same power-of-two bucket and across buckets cleanly.
    for px in [[120, 120], [160, 160], [96, 96]] {
        host.resize(&device, px, 1.0);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut probe];
            host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
        }
        queue.submit([enc.finish()]);
        let img = host.readback_rgba_blocking(&device, &queue).unwrap();
        assert_eq!((img.width, img.height), (px[0], px[1]));
    }
}

#[test]
fn recommended_features_and_limits_create_valid_device_and_host() {
    let expected = std::env::var_os("ILETKI_EXPECT_BACKEND");
    let Ok(adapter) = request_adapter(expected.as_deref()) else {
        assert!(
            expected.is_none(),
            "required adapter {expected:?} unavailable"
        );
        return;
    };
    let required_features = ViewportHost::recommended_features(&adapter);
    let required_limits = ViewportHost::recommended_limits(&adapter);
    assert!(adapter.features().contains(required_features));
    let Ok((device, queue)) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("iletki recommended limits test"),
        required_features,
        required_limits,
        ..wgpu::DeviceDescriptor::default()
    })) else {
        panic!(
            "ViewportHost::recommended_features/recommended_limits must never fail request_device"
        );
    };
    let mut host = ViewportHost::new_with_adapter(
        &device,
        &adapter,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 1,
            initial_px: [64, 64],
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    let mut probe = HookProbeLayer::new();
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut probe];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
    }
    queue.submit([enc.finish()]);
    let img = host.readback_rgba_blocking(&device, &queue).unwrap();
    assert_eq!((img.width, img.height), (64, 64));
}

#[test]
fn odd_readback_rows_and_clipped_picks_survive_resize_and_dpi_changes() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            msaa_samples: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let id = PickId::new(0xfedc, 0xabcd_9876, 0x8123);
    let mut layer = SolidQuadLayer::new(id);
    for ([w, h], dpi) in [
        ([63, 33], 1.0),
        ([67, 31], 1.25),
        ([257, 129], 2.0),
        ([63, 33], 1.5),
    ] {
        host.resize(&device, [w, h], dpi);
        let mut enc = device.create_command_encoder(&Default::default());
        let out = host.render_to_texture(&device, &queue, &mut enc, &(), &mut [&mut layer]);
        assert_eq!(out.active_px, [w, h]);
        queue.submit([enc.finish()]);
        let img = host.readback_rgba_blocking(&device, &queue).unwrap();
        assert_eq!(
            (img.width, img.height, img.pixels.len()),
            (w, h, (w * h * 4) as usize)
        );
        // The probe occupies the central 80% on both axes. No sample lies on an edge.
        for y in 0..h {
            for x in 0..w {
                let inside = |i: u32, n: u32| (n..9 * n).contains(&(10 * i + 5));
                let expected = if inside(x, w) && inside(y, h) {
                    [0, 255, 0, 255]
                } else {
                    [0, 0, 0, 255]
                };
                assert_eq!(
                    img.pixel(x, y),
                    Some(expected),
                    "{w}x{h} @ {dpi}: ({x},{y})"
                );
            }
        }
        for rect in [
            [0, 0, 0, h],
            [0, 0, w, 0],
            [w, 0, 1, 1],
            [u32::MAX, u32::MAX, 2, 2],
        ] {
            assert_eq!(
                host.pick_rect_blocking(&device, &queue, &(), &mut [&mut layer], rect),
                Err(ViewportError::ZeroSize)
            );
        }
        let rect = [w / 2, h / 2, u32::MAX, u32::MAX];
        let hits = host
            .pick_rect_blocking(&device, &queue, &(), &mut [&mut layer], rect)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, id);
        assert_eq!(hits[0].depth.to_bits(), 0.5_f32.to_bits());
        let async_hits =
            block_on(host.pick_rect_async(&device, &queue, &(), &mut [&mut layer], rect)).unwrap();
        assert_eq!(hits, async_hits);
    }
}
