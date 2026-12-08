//! Opt-in screen-space Eye-Dome Lighting (EDL) depth shading for 3D point clouds.
//!
//! Runs inside [`iletki_wgpu::PassHookStage::PostSceneResolved`] directly over the resolved 1×
//! scene color target using multiplicative blending (zero background modification, automatic no-op
//! when disabled or when depth sampling is unavailable on OpenGL). At 1× MSAA no intermediate
//! texture is allocated; at MSAA > 1 a compact per-view 1× `R32Float` log-depth texture is
//! resolved once per pixel so the 8-tap neighborhood filter performs 9 scalar loads instead of
//! `9 × msaa_samples` multisampled depth loads.

use bytemuck::{Pod, Zeroable};
use iletki_core::{Camera, Projection};
use iletki_wgpu::{PassHookCtx, PrepareCtx, wgpu};
use std::num::NonZeroU64;

/// Configuration for opt-in screen-space Eye-Dome Lighting (EDL).
///
/// Disabled by default (`0 B` VRAM and `0 ms` GPU overhead). Enable via
/// [`crate::PointCloud3DLayer::set_edl`] to accentuate silhouettes and depth discontinuities on
/// dense LiDAR point clouds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdlConfig {
    /// Enables Eye-Dome Lighting (`false` by default).
    pub enabled: bool,
    /// Shading strength (`0.0..=5.0`, default `1.25`).
    pub strength: f32,
    /// Screen-space neighbor sampling radius in physical pixels (`1.0..=4.0`, default `1.5`).
    pub radius_px: f32,
}

impl Default for EdlConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            strength: 1.25,
            radius_px: 1.5,
        }
    }
}

impl EdlConfig {
    /// Returns an enabled EDL configuration with balanced LiDAR defaults.
    #[must_use]
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    /// Returns an enabled EDL configuration with custom `strength` and `radius_px`.
    #[must_use]
    pub fn with_strength(strength: f32, radius_px: f32) -> Self {
        Self {
            enabled: true,
            strength,
            radius_px,
        }
        .sanitized()
    }

    /// Clamps every parameter into a finite, safe range.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let strength = if self.strength.is_finite() {
            self.strength.clamp(0.0, 5.0)
        } else {
            1.25
        };
        let radius_px = if self.radius_px.is_finite() {
            self.radius_px.clamp(1.0, 4.0)
        } else {
            1.5
        };
        Self {
            enabled: self.enabled,
            strength,
            radius_px,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, Default, PartialEq)]
pub(crate) struct EdlUniform {
    depth_params: [f32; 2],
    active_px: [u32; 2],
    strength: f32,
    radius_px: f32,
    is_perspective: u32,
    msaa_samples: u32,
}

impl EdlUniform {
    pub(crate) fn from_camera(
        camera: &Camera,
        active_px: [u32; 2],
        msaa_samples: u32,
        config: EdlConfig,
    ) -> Option<Self> {
        let cfg = config.sanitized();
        if !cfg.enabled || cfg.strength <= 0.0 || active_px[0] == 0 || active_px[1] == 0 {
            return None;
        }
        let (depth_params, is_perspective) = match camera.projection {
            Projection::Perspective3D { near, .. } => {
                if !near.is_finite() || near <= 0.0 {
                    return None;
                }
                let near_f = near as f32;
                let log_bias = (near.log2() + 32.0) as f32;
                if !log_bias.is_finite() {
                    return None;
                }
                ([near_f, log_bias], 1u32)
            }
            Projection::Ortho3D { near, far, .. } => {
                let span = far - near;
                if !near.is_finite() || !span.is_finite() || span <= 0.0 {
                    return None;
                }
                ([near as f32, span as f32], 0u32)
            }
            Projection::Ortho2D { .. } => return None,
        };
        Some(Self {
            depth_params,
            active_px,
            strength: cfg.strength,
            radius_px: cfg.radius_px,
            is_perspective,
            msaa_samples: msaa_samples.max(1),
        })
    }
}

/// Returns whether the active backend exposes sampleable scene depth for EDL.
pub(crate) fn supports_edl(device: &wgpu::Device, msaa_samples: u32) -> bool {
    let backend = device.adapter_info().backend;
    if backend == wgpu::Backend::Gl {
        return false;
    }
    if msaa_samples > 1 {
        let features = device.features();
        // Standard wgpu / Vulkan / DX12 / Metal / WebGPU support multisampled depth `textureLoad`
        // and unfilterable `R32Float` render targets.
        let _ = features;
    }
    true
}

const EDL_SUFFIX_1X: &str = r#"
@group(0) @binding(1)
var depth_tex: texture_depth_2d;

fn contrib_1x(d_n: f32, d_center: f32, log_c: f32, sum: ptr<function, f32>, count: ptr<function, f32>) {
    if (d_n > 0.0) {
        *count = *count + 1.0;
        // Reversed-Z: only closer neighbors (d_n > d_center) darken the center pixel.
        if (d_n > d_center) {
            let log_n = encode_log_depth(d_n);
            *sum = *sum + max(0.0, log_c - log_n);
        }
    }
}

@fragment
fn fs_edl(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(i32(pos.x), i32(pos.y));
    let d_center = textureLoad(depth_tex, coord, 0);
    if (d_center <= 0.0) {
        discard;
    }
    let log_c = encode_log_depth(d_center);
    let r = max(i32(round(edl.radius_px)), 1);
    let max_x = max(i32(edl.active_px.x) - 1, 0);
    let max_y = max(i32(edl.active_px.y) - 1, 0);

    let x_p = min(coord.x + r, max_x);
    let x_m = max(coord.x - r, 0);
    let y_p = min(coord.y + r, max_y);
    let y_m = max(coord.y - r, 0);

    let d0 = textureLoad(depth_tex, vec2<i32>(x_p, coord.y), 0);
    let d1 = textureLoad(depth_tex, vec2<i32>(x_m, coord.y), 0);
    let d2 = textureLoad(depth_tex, vec2<i32>(coord.x, y_p), 0);
    let d3 = textureLoad(depth_tex, vec2<i32>(coord.x, y_m), 0);
    let d4 = textureLoad(depth_tex, vec2<i32>(x_p, y_p), 0);
    let d5 = textureLoad(depth_tex, vec2<i32>(x_m, y_p), 0);
    let d6 = textureLoad(depth_tex, vec2<i32>(x_p, y_m), 0);
    let d7 = textureLoad(depth_tex, vec2<i32>(x_m, y_m), 0);

    var sum = 0.0;
    var count = 0.0;
    contrib_1x(d0, d_center, log_c, &sum, &count);
    contrib_1x(d1, d_center, log_c, &sum, &count);
    contrib_1x(d2, d_center, log_c, &sum, &count);
    contrib_1x(d3, d_center, log_c, &sum, &count);
    contrib_1x(d4, d_center, log_c, &sum, &count);
    contrib_1x(d5, d_center, log_c, &sum, &count);
    contrib_1x(d6, d_center, log_c, &sum, &count);
    contrib_1x(d7, d_center, log_c, &sum, &count);

    if (count <= 0.0 || sum <= 0.0) {
        discard;
    }
    let response = sum / count;
    let shade = clamp(exp(-response * edl.strength * 2.5), 0.15, 1.0);
    return vec4<f32>(shade, shade, shade, 1.0);
}
"#;

const EDL_SUFFIX_MSAA_RESOLVE: &str = r#"
@group(0) @binding(1)
var depth_tex: texture_depth_multisampled_2d;

@fragment
fn fs_edl_resolve(@builtin(position) pos: vec4<f32>) -> @location(0) f32 {
    let coord = vec2<i32>(i32(pos.x), i32(pos.y));
    var best = 0.0;
    if (edl.msaa_samples == 4u) {
        let d0 = textureLoad(depth_tex, coord, 0);
        let d1 = textureLoad(depth_tex, coord, 1);
        let d2 = textureLoad(depth_tex, coord, 2);
        let d3 = textureLoad(depth_tex, coord, 3);
        best = max(max(d0, d1), max(d2, d3));
    } else {
        let samples = max(edl.msaa_samples, 1u);
        for (var s: u32 = 0u; s < samples; s = s + 1u) {
            best = max(best, textureLoad(depth_tex, coord, i32(s)));
        }
    }
    return encode_log_depth(best);
}
"#;

const EDL_SUFFIX_FROM_LOG: &str = r#"
@group(0) @binding(1)
var log_depth_tex: texture_2d<f32>;

@fragment
fn fs_edl(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(i32(pos.x), i32(pos.y));
    let log_c = textureLoad(log_depth_tex, coord, 0).x;
    if (log_c <= 0.0) {
        discard;
    }
    let r = max(i32(round(edl.radius_px)), 1);
    let max_x = max(i32(edl.active_px.x) - 1, 0);
    let max_y = max(i32(edl.active_px.y) - 1, 0);

    let x_p = min(coord.x + r, max_x);
    let x_m = max(coord.x - r, 0);
    let y_p = min(coord.y + r, max_y);
    let y_m = max(coord.y - r, 0);

    let n0 = textureLoad(log_depth_tex, vec2<i32>(x_p, coord.y), 0).x;
    let n1 = textureLoad(log_depth_tex, vec2<i32>(x_m, coord.y), 0).x;
    let n2 = textureLoad(log_depth_tex, vec2<i32>(coord.x, y_p), 0).x;
    let n3 = textureLoad(log_depth_tex, vec2<i32>(coord.x, y_m), 0).x;
    let n4 = textureLoad(log_depth_tex, vec2<i32>(x_p, y_p), 0).x;
    let n5 = textureLoad(log_depth_tex, vec2<i32>(x_m, y_p), 0).x;
    let n6 = textureLoad(log_depth_tex, vec2<i32>(x_p, y_m), 0).x;
    let n7 = textureLoad(log_depth_tex, vec2<i32>(x_m, y_m), 0).x;

    var sum = 0.0;
    var count = 0.0;
    if (n0 > 0.0) { sum = sum + max(0.0, log_c - n0); count = count + 1.0; }
    if (n1 > 0.0) { sum = sum + max(0.0, log_c - n1); count = count + 1.0; }
    if (n2 > 0.0) { sum = sum + max(0.0, log_c - n2); count = count + 1.0; }
    if (n3 > 0.0) { sum = sum + max(0.0, log_c - n3); count = count + 1.0; }
    if (n4 > 0.0) { sum = sum + max(0.0, log_c - n4); count = count + 1.0; }
    if (n5 > 0.0) { sum = sum + max(0.0, log_c - n5); count = count + 1.0; }
    if (n6 > 0.0) { sum = sum + max(0.0, log_c - n6); count = count + 1.0; }
    if (n7 > 0.0) { sum = sum + max(0.0, log_c - n7); count = count + 1.0; }

    if (count <= 0.0 || sum <= 0.0) {
        discard;
    }
    let response = sum / count;
    let shade = clamp(exp(-response * edl.strength * 2.5), 0.15, 1.0);
    return vec4<f32>(shade, shade, shade, 1.0);
}
"#;

struct MsaaResolvePipeline {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

pub(crate) struct EdlPipelines {
    color_format: wgpu::TextureFormat,
    msaa_samples: u32,
    resolve: Option<MsaaResolvePipeline>,
    shade_layout: wgpu::BindGroupLayout,
    shade_pipeline: wgpu::RenderPipeline,
}

impl EdlPipelines {
    pub(crate) fn matches<W>(&self, ctx: &PrepareCtx<'_, W>) -> bool {
        self.color_format == ctx.color_format && self.msaa_samples == ctx.msaa_samples
    }

    pub(crate) fn build<W>(ctx: &PrepareCtx<'_, W>) -> Self {
        let multisampled = ctx.msaa_samples > 1;
        let common = include_str!("shaders/edl.wgsl");

        let make_bgl = |label: &str, sample_type: wgpu::TextureSampleType, ms: bool| {
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: NonZeroU64::new(size_of::<EdlUniform>() as u64),
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: ms,
                            },
                            count: None,
                        },
                    ],
                })
        };

        let resolve = if multisampled {
            let layout = make_bgl(
                "iletki-points edl resolve layout",
                wgpu::TextureSampleType::Depth,
                true,
            );
            let src = format!("{common}\n{EDL_SUFFIX_MSAA_RESOLVE}");
            let module = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-points edl resolve shader"),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("iletki-points edl resolve pipeline layout"),
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    });
            let pipeline = ctx
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("iletki-points edl resolve pipeline"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_fullscreen"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_edl_resolve"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::R32Float,
                            blend: None,
                            write_mask: wgpu::ColorWrites::RED,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: ctx.pipeline_cache(),
                });
            Some(MsaaResolvePipeline { layout, pipeline })
        } else {
            None
        };

        let (shade_sample_type, shade_suffix) = if multisampled {
            (
                wgpu::TextureSampleType::Float { filterable: false },
                EDL_SUFFIX_FROM_LOG,
            )
        } else {
            (wgpu::TextureSampleType::Depth, EDL_SUFFIX_1X)
        };
        let shade_layout = make_bgl("iletki-points edl layout", shade_sample_type, false);
        let shade_src = format!("{common}\n{shade_suffix}");
        let shade_module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-points edl shader"),
                source: wgpu::ShaderSource::Wgsl(shade_src.into()),
            });
        let shade_pipeline_layout =
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("iletki-points edl pipeline layout"),
                    bind_group_layouts: &[Some(&shade_layout)],
                    immediate_size: 0,
                });
        // Multiplicative blend onto resolved scene color (`dst * src.rgb`, preserve `dst.a`).
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::Src,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let shade_pipeline = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iletki-points edl pipeline"),
                layout: Some(&shade_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shade_module,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shade_module,
                    entry_point: Some("fs_edl"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: ctx.color_format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: ctx.pipeline_cache(),
            });
        Self {
            color_format: ctx.color_format,
            msaa_samples: ctx.msaa_samples,
            resolve,
            shade_layout,
            shade_pipeline,
        }
    }
}

struct LogDepthTarget {
    size: [u32; 2],
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    shade_bg: wgpu::BindGroup,
}

pub(crate) struct ViewEdlState {
    pub(crate) active: bool,
    uniform_buf: wgpu::Buffer,
    last_uniform: Option<EdlUniform>,
    cached_depth_bg: Option<(u64, wgpu::BindGroup)>,
    log_depth: Option<LogDepthTarget>,
}

impl ViewEdlState {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-points edl uniform"),
            size: size_of::<EdlUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            active: false,
            uniform_buf,
            last_uniform: None,
            cached_depth_bg: None,
            log_depth: None,
        }
    }

    pub(crate) fn update(&mut self, queue: &wgpu::Queue, uniform: EdlUniform) {
        if self.last_uniform != Some(uniform) {
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            self.last_uniform = Some(uniform);
        }
    }

    fn ensure_log_depth(
        &mut self,
        device: &wgpu::Device,
        pipelines: &EdlPipelines,
        size: [u32; 2],
    ) -> Option<&LogDepthTarget> {
        let max_dim = device.limits().max_texture_dimension_2d;
        if size[0] == 0 || size[1] == 0 || size[0] > max_dim || size[1] > max_dim {
            return None;
        }
        let matches = self.log_depth.as_ref().is_some_and(|t| t.size == size);
        if !matches {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("iletki-points edl log depth"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let shade_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-points edl log depth bg"),
                layout: &pipelines.shade_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ],
            });
            self.log_depth = Some(LogDepthTarget {
                size,
                _tex: tex,
                view,
                shade_bg,
            });
        }
        self.log_depth.as_ref()
    }

    pub(crate) fn encode<W>(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &EdlPipelines,
        ctx: &PassHookCtx<'_, W>,
    ) {
        if !self.active {
            return;
        }
        let (Some(resolved_view), Some(depth_view)) =
            (ctx.resolved_color_view, ctx.depth_sample_view)
        else {
            return;
        };
        let [aw, ah] = ctx.active_px;
        if aw == 0 || ah == 0 {
            return;
        }

        let depth_layout = pipelines
            .resolve
            .as_ref()
            .map_or(&pipelines.shade_layout, |r| &r.layout);
        let need_bg = self
            .cached_depth_bg
            .as_ref()
            .is_none_or(|(cached_gen, _)| *cached_gen != ctx.target_generation);
        if need_bg {
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-points edl bg"),
                layout: depth_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                ],
            });
            self.cached_depth_bg = Some((ctx.target_generation, bg));
        }

        if let Some(resolve) = &pipelines.resolve {
            if self
                .ensure_log_depth(ctx.device, pipelines, [aw, ah])
                .is_none()
            {
                return;
            }
            let (Some((_, depth_bg)), Some(log_target)) = (&self.cached_depth_bg, &self.log_depth)
            else {
                return;
            };
            {
                let gpu_timer = crate::trace::PassTimer::new("iletki-points edl depth");
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("iletki-points edl depth"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &log_target.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: gpu_timer.render_writes(),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, aw, ah);
                pass.set_pipeline(&resolve.pipeline);
                pass.set_bind_group(0, depth_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            let gpu_timer = crate::trace::PassTimer::new("iletki-points edl pass");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("iletki-points edl pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: resolved_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: gpu_timer.render_writes(),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, aw, ah);
            pass.set_pipeline(&pipelines.shade_pipeline);
            pass.set_bind_group(0, &log_target.shade_bg, &[]);
            pass.draw(0..3, 0..1);
            return;
        }

        // 1x MSAA: single pass directly over the non-multisampled scene depth buffer.
        self.log_depth = None;
        let Some((_, depth_bg)) = &self.cached_depth_bg else {
            return;
        };
        let gpu_timer = crate::trace::PassTimer::new("iletki-points edl pass");
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iletki-points edl pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: resolved_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: gpu_timer.render_writes(),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, aw, ah);
        pass.set_pipeline(&pipelines.shade_pipeline);
        pass.set_bind_group(0, depth_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iletki_core::Vec3;

    #[test]
    fn edl_config_defaults_disabled_and_sanitizes_hostile_values() {
        let def = EdlConfig::default();
        assert!(!def.enabled);

        let bad = EdlConfig {
            enabled: true,
            strength: f32::NAN,
            radius_px: -100.0,
        }
        .sanitized();
        assert!(bad.strength.is_finite() && bad.strength > 0.0);
        assert!(bad.radius_px >= 1.0);

        let cam = Camera::perspective_3d(
            Vec3::new(0.0, -5.0, 2.0),
            Vec3::ZERO,
            Vec3::Z,
            std::f64::consts::FRAC_PI_4,
            0.1,
        );
        assert!(EdlUniform::from_camera(&cam, [128, 128], 4, def).is_none());
        let u = EdlUniform::from_camera(&cam, [128, 128], 4, EdlConfig::enabled())
            .expect("enabled EDL builds uniform");
        assert_eq!(u.is_perspective, 1);
        assert_eq!(u.msaa_samples, 4);
        assert!((u.depth_params[1] - (0.1_f64.log2() + 32.0) as f32).abs() < 1e-4);

        // Ortho3D, zero-size viewport, and hostile camera near planes.
        let ortho = Camera::ortho_3d(
            Vec3::new(0.0, -5.0, 2.0),
            Vec3::ZERO,
            Vec3::Z,
            10.0,
            0.5,
            50.0,
        );
        let uo = EdlUniform::from_camera(&ortho, [64, 64], 0, EdlConfig::enabled())
            .expect("ortho EDL builds uniform");
        assert_eq!(uo.is_perspective, 0);
        assert_eq!(uo.msaa_samples, 1);
        assert!((uo.depth_params[0] - 0.5).abs() < 1e-6);
        assert!((uo.depth_params[1] - 49.5).abs() < 1e-6);
        assert!(EdlUniform::from_camera(&cam, [0, 128], 4, EdlConfig::enabled()).is_none());
        assert!(EdlUniform::from_camera(&cam, [128, 0], 4, EdlConfig::enabled()).is_none());
        let mut bad_cam = cam.clone();
        if let Projection::Perspective3D { near, .. } = &mut bad_cam.projection {
            *near = f64::NAN;
        }
        assert!(EdlUniform::from_camera(&bad_cam, [128, 128], 4, EdlConfig::enabled()).is_none());
        let cam2d = Camera::ortho_2d(iletki_core::Vec2::ZERO, 1.0);
        assert!(EdlUniform::from_camera(&cam2d, [128, 128], 4, EdlConfig::enabled()).is_none());
    }
}
