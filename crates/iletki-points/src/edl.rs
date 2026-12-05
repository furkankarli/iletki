//! Opt-in screen-space Eye-Dome Lighting (EDL) depth shading for 3D point clouds.
//!
//! Runs inside [`iletki_wgpu::PassHookStage::PostSceneResolved`] directly over the resolved 1×
//! scene color target using multiplicative blending (zero intermediate textures, zero background
//! modification, automatic no-op when disabled or when depth sampling is unavailable on OpenGL).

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
                ([near as f32, 0.0], 1u32)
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
        // Standard wgpu / Vulkan / DX12 / Metal / WebGPU support multisampled depth `textureLoad`.
        let _ = features;
    }
    true
}

const EDL_SUFFIX_1X: &str = r#"
@group(0) @binding(1)
var depth_tex: texture_depth_2d;

fn load_depth(coord: vec2<i32>) -> f32 {
    return textureLoad(depth_tex, coord, 0);
}

@fragment
fn fs_edl(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(i32(pos.x), i32(pos.y));
    let d_center = load_depth(coord);
    return edl_shade_from_depths(d_center, coord);
}
"#;

const EDL_SUFFIX_MSAA: &str = r#"
@group(0) @binding(1)
var depth_tex: texture_depth_multisampled_2d;

fn load_depth(coord: vec2<i32>) -> f32 {
    var best = 0.0;
    let samples = max(edl.msaa_samples, 1u);
    for (var s: u32 = 0u; s < samples; s = s + 1u) {
        best = max(best, textureLoad(depth_tex, coord, i32(s)));
    }
    return best;
}

@fragment
fn fs_edl(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(i32(pos.x), i32(pos.y));
    let d_center = load_depth(coord);
    return edl_shade_from_depths(d_center, coord);
}
"#;

pub(crate) struct EdlPipelines {
    color_format: wgpu::TextureFormat,
    msaa_samples: u32,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl EdlPipelines {
    pub(crate) fn matches<W>(&self, ctx: &PrepareCtx<'_, W>) -> bool {
        self.color_format == ctx.color_format && self.msaa_samples == ctx.msaa_samples
    }

    pub(crate) fn build<W>(ctx: &PrepareCtx<'_, W>) -> Self {
        let multisampled = ctx.msaa_samples > 1;
        let layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iletki-points edl layout"),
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
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled,
                        },
                        count: None,
                    },
                ],
            });
        let common = include_str!("shaders/edl.wgsl");
        let suffix = if multisampled {
            EDL_SUFFIX_MSAA
        } else {
            EDL_SUFFIX_1X
        };
        let src = format!("{common}\n{suffix}");
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-points edl shader"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iletki-points edl pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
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
        let pipeline = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iletki-points edl pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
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
                cache: None,
            });
        Self {
            color_format: ctx.color_format,
            msaa_samples: ctx.msaa_samples,
            layout,
            pipeline,
        }
    }
}

pub(crate) struct ViewEdlState {
    pub(crate) active: bool,
    uniform_buf: wgpu::Buffer,
    last_uniform: Option<EdlUniform>,
    cached_bg: Option<(u64, wgpu::BindGroup)>,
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
            cached_bg: None,
        }
    }

    pub(crate) fn update(&mut self, queue: &wgpu::Queue, uniform: EdlUniform) {
        if self.last_uniform != Some(uniform) {
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            self.last_uniform = Some(uniform);
        }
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
        let need_bg = self
            .cached_bg
            .as_ref()
            .is_none_or(|(cached_gen, _)| *cached_gen != ctx.target_generation);
        if need_bg {
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-points edl bg"),
                layout: &pipelines.layout,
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
            self.cached_bg = Some((ctx.target_generation, bg));
        }
        let Some((_, bg)) = &self.cached_bg else {
            return;
        };
        let [aw, ah] = ctx.active_px;
        if aw == 0 || ah == 0 {
            return;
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
        pass.set_pipeline(&pipelines.pipeline);
        pass.set_bind_group(0, bg, &[]);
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
    }
}
