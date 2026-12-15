//! Silhouette outlines around every object ([`crate::Scene3DLayer::set_silhouette`]).
//!
//! A full-screen pass after the scene is resolved (`PostSceneResolved`) reads the scene depth and
//! draws a band of the configured width on the near side of every depth discontinuity. Nothing
//! is allocated until a silhouette is set, and each viewport keeps one small uniform buffer.

use bytemuck::{Pod, Zeroable};
use iletki_core::{Camera, Projection, ViewportId};
use iletki_wgpu::{PassHookCtx, wgpu};
use std::collections::HashMap;
use std::num::NonZeroU64;

/// Maximum outline width in physical pixels (keeps the fragment search radius bounded under
/// hostile DPI scales).
const MAX_PHYSICAL_WIDTH_PX: f32 = 32.0;

/// Outlines drawn around every object of the scene, where depth jumps: object borders against
/// the background or against objects behind them ([`crate::Scene3DLayer::set_silhouette`]).
///
/// The outline lies on the near object, so it never covers the background. It is drawn from the
/// depth of the whole viewport, after ambient occlusion, once per layer that sets it. Picking is
/// unchanged. On backends without sampleable depth (such as OpenGL and WebGL2), silhouettes
/// automatically degrade to a no-op.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SilhouetteConfig {
    /// Outline width in logical pixels (`0.5..=8.0`).
    pub width_px: f32,
    /// Outline colour, sRGB with straight alpha.
    pub color: [u8; 4],
    /// Smallest relative depth jump that counts as a silhouette: in perspective, `0.05` outlines
    /// an object 5 % farther away than the one in front of it; in orthographic views, `0.05`
    /// outlines jumps larger than 5 % of the camera's `view_height`.
    pub depth_ratio: f32,
}

impl SilhouetteConfig {
    /// 1.5 px outlines in `color` at depth jumps of 5 % or more.
    #[must_use]
    pub const fn new(color: [u8; 4]) -> Self {
        Self {
            width_px: 1.5,
            color,
            depth_ratio: 0.05,
        }
    }

    /// Sets [`Self::width_px`].
    #[must_use]
    pub const fn width(mut self, width_px: f32) -> Self {
        self.width_px = width_px;
        self
    }

    /// Sets [`Self::depth_ratio`].
    #[must_use]
    pub const fn depth_ratio(mut self, depth_ratio: f32) -> Self {
        self.depth_ratio = depth_ratio;
        self
    }

    fn sanitized_width(&self) -> f32 {
        if self.width_px.is_finite() {
            self.width_px.clamp(0.5, 8.0)
        } else {
            1.5
        }
    }

    fn sanitized_ratio(&self) -> f32 {
        if self.depth_ratio.is_finite() && self.depth_ratio > 0.0 {
            self.depth_ratio
        } else {
            0.05
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct SilhouetteUniform {
    color: [f32; 4],
    width_px: f32,
    depth_ratio: f32,
    radius: i32,
    flags: u32,
    depth_params: [f32; 2],
    active_px: [u32; 2],
}

impl SilhouetteUniform {
    fn new<W>(cfg: &SilhouetteConfig, ctx: &PassHookCtx<'_, W>) -> Option<Self> {
        Self::from_params(
            cfg,
            ctx.camera,
            ctx.color_format,
            ctx.dpi_scale,
            ctx.active_px,
        )
    }

    fn from_params(
        cfg: &SilhouetteConfig,
        camera: &Camera,
        color_format: wgpu::TextureFormat,
        dpi_scale: f32,
        active_px: [u32; 2],
    ) -> Option<Self> {
        let (flags, depth_params) = match camera.projection {
            Projection::Perspective3D { near, .. } => {
                let near = if near.is_finite() && near > 1e-9 {
                    let n = near as f32;
                    if n.is_finite() && n > 0.0 { n } else { 0.01 }
                } else {
                    0.01
                };
                (1, [near, 0.0])
            }
            Projection::Ortho3D {
                view_height,
                near,
                far,
                ..
            } => {
                let span = if near.is_finite() && far.is_finite() && far > near {
                    let s = (far - near) as f32;
                    if s.is_finite() && s > 0.0 { s } else { 2000.0 }
                } else {
                    2000.0
                };
                let scale = if view_height.is_finite() && view_height > 1e-9 {
                    let h = view_height as f32;
                    if h.is_finite() && h > 0.0 { h } else { 10.0 }
                } else {
                    10.0
                };
                (0, [span, scale])
            }
            Projection::Ortho2D { .. } => return None,
        };
        let dpi = if dpi_scale.is_finite() && dpi_scale > 0.0 {
            dpi_scale.clamp(0.5, 16.0)
        } else {
            1.0
        };
        let width = (cfg.sanitized_width() * dpi).min(MAX_PHYSICAL_WIDTH_PX);
        let srgb = matches!(
            color_format,
            wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let channel = |c: u8| {
            let v = f32::from(c) / 255.0;
            if !srgb {
                v
            } else if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        Some(Self {
            color: [
                channel(cfg.color[0]),
                channel(cfg.color[1]),
                channel(cfg.color[2]),
                f32::from(cfg.color[3]) / 255.0,
            ],
            width_px: width,
            depth_ratio: cfg.sanitized_ratio(),
            radius: (width + 0.5).ceil() as i32,
            flags,
            depth_params,
            active_px,
        })
    }
}

struct Pipeline {
    key: (wgpu::TextureFormat, u32),
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl Pipeline {
    fn build(
        device: &wgpu::Device,
        color: wgpu::TextureFormat,
        msaa: u32,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let multisampled = msaa > 1;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-3d silhouette layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<SilhouetteUniform>() as u64),
                    },
                    count: None,
                },
            ],
        });
        let (decl, load) = if multisampled {
            (
                "var src_depth: texture_depth_multisampled_2d;",
                "return textureLoad(src_depth, clamped, 0);",
            )
        } else {
            (
                "var src_depth: texture_depth_2d;",
                "return textureLoad(src_depth, clamped, 0);",
            )
        };
        let source = include_str!("shaders/silhouette.wgsl")
            .replace("__DEPTH_DECL__", decl)
            .replace("__DEPTH_LOAD__", load);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-3d silhouette shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-3d silhouette pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iletki-3d silhouettes"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_silhouette"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_silhouette"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache,
        });
        Self {
            key: (color, msaa),
            layout,
            pipeline,
        }
    }
}

struct ViewState {
    uniform: wgpu::Buffer,
    last: Option<SilhouetteUniform>,
    /// The bind group and the depth target generation it reads.
    group: Option<(u64, u32, wgpu::BindGroup)>,
}

/// A layer's silhouette pass: its pipeline and per-viewport state, made on first use.
#[derive(Default)]
pub(crate) struct Silhouettes {
    pipeline: Option<Pipeline>,
    views: HashMap<ViewportId, ViewState>,
}

impl Silhouettes {
    /// Draws the outlines of `ctx`'s viewport into its resolved colour, reading `depth`.
    pub(crate) fn encode<W>(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
        cfg: &SilhouetteConfig,
        depth: &wgpu::TextureView,
        color: &wgpu::TextureView,
    ) {
        let Some(uniform) = SilhouetteUniform::new(cfg, ctx) else {
            return;
        };
        if self
            .pipeline
            .as_ref()
            .is_none_or(|p| p.key != (ctx.color_format, ctx.msaa_samples))
        {
            self.pipeline = Some(Pipeline::build(
                ctx.device,
                ctx.color_format,
                ctx.msaa_samples,
                ctx.pipeline_cache(),
            ));
            for view in self.views.values_mut() {
                view.group = None;
            }
        }
        let Some(pipeline) = self.pipeline.as_ref() else {
            return;
        };
        let view = self
            .views
            .entry(ctx.viewport_id)
            .or_insert_with(|| ViewState {
                uniform: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("iletki-3d silhouette uniform"),
                    size: size_of::<SilhouetteUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                last: None,
                group: None,
            });
        if view.last != Some(uniform) {
            ctx.queue
                .write_buffer(&view.uniform, 0, bytemuck::bytes_of(&uniform));
            view.last = Some(uniform);
        }
        if view.group.as_ref().is_none_or(|(generation, msaa, _)| {
            *generation != ctx.target_generation || *msaa != ctx.msaa_samples
        }) {
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-3d silhouette group"),
                layout: &pipeline.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: view.uniform.as_entire_binding(),
                    },
                ],
            });
            view.group = Some((ctx.target_generation, ctx.msaa_samples, group));
        }
        let Some((_, _, group)) = view.group.as_ref() else {
            return;
        };
        let [aw, ah] = ctx.active_px;
        let gpu_timer = crate::trace::PassTimer::new("iletki-3d silhouettes");
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iletki-3d silhouettes"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color,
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
        pass.set_pipeline(&pipeline.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Forgets viewports that are gone.
    pub(crate) fn retain(&mut self, alive: impl Fn(ViewportId) -> bool) {
        self.views.retain(|id, _| alive(*id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iletki_core::{Quat, Vec3};

    #[test]
    fn uniform_sanitizes_hostile_dpi_and_ortho_bounds() {
        let cfg = SilhouetteConfig::new([0, 255, 0, 255])
            .width(f32::INFINITY)
            .depth_ratio(-2.0);
        let mut ortho = Camera::ortho_3d(
            Vec3::new(0.0, 0.0, 20.0),
            Vec3::ZERO,
            Vec3::Y,
            14.0,
            -1_000.0,
            1_000.0,
        );
        for dpi in [f32::NAN, f32::INFINITY, -5.0, 0.0, 1e9] {
            let u = SilhouetteUniform::from_params(
                &cfg,
                &ortho,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                dpi,
                [128, 128],
            )
            .expect("ortho camera produces silhouette uniform");
            assert_eq!(u.flags, 0);
            assert!(u.width_px.is_finite() && u.width_px <= MAX_PHYSICAL_WIDTH_PX);
            assert!(u.radius >= 1 && u.radius <= 33, "radius={}", u.radius);
            assert_eq!(u.depth_params, [2_000.0, 14.0]);
            assert!((u.depth_ratio - 0.05).abs() < 1e-6);
        }

        // Direct mutation with hostile non-finite / inverted Ortho3D bounds never produces NaN/Inf.
        ortho.projection = Projection::Ortho3D {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            view_height: f64::NAN,
            near: 100.0,
            far: -100.0,
        };
        let u = SilhouetteUniform::from_params(
            &SilhouetteConfig::new([255, 255, 255, 255]).width(8.0),
            &ortho,
            wgpu::TextureFormat::Rgba8Unorm,
            100.0,
            [64, 64],
        )
        .expect("sanitized ortho uniform");
        assert!(u.depth_params[0].is_finite() && u.depth_params[0] > 0.0);
        assert!(u.depth_params[1].is_finite() && u.depth_params[1] > 0.0);
        assert!(u.radius <= 33);

        // 2D cameras never run silhouettes.
        assert!(
            SilhouetteUniform::from_params(
                &cfg,
                &Camera::ortho_2d(iletki_core::Vec2::ZERO, 1.0),
                wgpu::TextureFormat::Rgba8Unorm,
                1.0,
                [64, 64],
            )
            .is_none()
        );
    }
}
