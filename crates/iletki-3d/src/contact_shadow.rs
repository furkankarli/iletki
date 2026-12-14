//! Screen-space contact shadows marched toward the scene's key light
//! ([`crate::Scene3DLayer::set_contact_shadows`]).
//!
//! Runs inside [`iletki_wgpu::PassHookStage::PostSceneResolved`] over the resolved Reversed-Z
//! depth buffer using multiplicative blending, darkening tight self-contact detail along the
//! active [`crate::SceneLighting::key_direction`]. Zero GPU resources are allocated until enabled
//! and backends without sampleable depth (OpenGL / WebGL2) automatically degrade to a no-op.

use crate::lighting::LightingFrame;
use bytemuck::{Pod, Zeroable};
use iletki_core::{Camera, Projection, Vec2, Vec3, ViewportId};
use iletki_wgpu::{PassHookCtx, wgpu};
use std::collections::HashMap;
use std::num::NonZeroU64;

const DEFAULT_STRENGTH: f32 = 0.45;
const DEFAULT_MAX_DISTANCE: f32 = 0.35;
const DEFAULT_STEPS: u32 = 12;
const MIN_STEPS: u32 = 1;
const MAX_STEPS: u32 = 32;
const DEFAULT_THICKNESS: f32 = 0.08;
const DEFAULT_BIAS: f32 = 0.005;

/// Configuration for opt-in screen-space contact shadows marched toward the scene's key light
/// ([`crate::Scene3DLayer::set_contact_shadows`]).
///
/// Runs in [`iletki_wgpu::PassHookStage::PostSceneResolved`] after ambient occlusion and multiplies
/// directional contact darkening directly into the resolved colour buffer. Background pixels and
/// picking are never modified. On backends without sampleable depth (such as OpenGL and WebGL2)
/// or while diagnostic, wireframe or X-Ray views are active, contact shadows automatically degrade
/// to a no-op.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ContactShadowConfig {
    /// Maximum shadow darkening strength (`0.0..=1.0`, default `0.45`).
    pub strength: f32,
    /// Maximum world-space ray march distance toward the key light (`> 0.0`, default `0.35`).
    pub max_distance: f32,
    /// Number of ray march steps (`1..=32`, default `12`).
    pub steps: u32,
    /// Depth thickness threshold in world units (`> 0.0`, default `0.08`). Occluders farther in
    /// front of the ray than `thickness` are rejected to avoid false halos.
    pub thickness: f32,
    /// Starting ray bias in world units (`>= 0.0`, default `0.005`) to prevent self-shadowing.
    pub bias: f32,
}

impl Default for ContactShadowConfig {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_DISTANCE)
    }
}

impl ContactShadowConfig {
    /// Creates a contact shadow configuration with a world-space march length of `max_distance`.
    #[must_use]
    pub const fn new(max_distance: f32) -> Self {
        Self {
            strength: DEFAULT_STRENGTH,
            max_distance,
            steps: DEFAULT_STEPS,
            thickness: DEFAULT_THICKNESS,
            bias: DEFAULT_BIAS,
        }
    }

    /// Sets [`Self::strength`].
    #[must_use]
    pub const fn strength(mut self, strength: f32) -> Self {
        self.strength = strength;
        self
    }

    /// Sets [`Self::max_distance`].
    #[must_use]
    pub const fn max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Sets [`Self::steps`].
    #[must_use]
    pub const fn steps(mut self, steps: u32) -> Self {
        self.steps = steps;
        self
    }

    /// Sets [`Self::thickness`].
    #[must_use]
    pub const fn thickness(mut self, thickness: f32) -> Self {
        self.thickness = thickness;
        self
    }

    /// Sets [`Self::bias`].
    #[must_use]
    pub const fn bias(mut self, bias: f32) -> Self {
        self.bias = bias;
        self
    }

    /// Clamps every parameter into a finite, safe operating range.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let strength = if self.strength.is_finite() {
            self.strength.clamp(0.0, 1.0)
        } else {
            DEFAULT_STRENGTH
        };
        let max_distance = if self.max_distance.is_finite() && self.max_distance > 0.0 {
            self.max_distance.clamp(1e-4, 1e5)
        } else {
            DEFAULT_MAX_DISTANCE
        };
        let steps = if self.steps == 0 {
            DEFAULT_STEPS
        } else {
            self.steps.clamp(MIN_STEPS, MAX_STEPS)
        };
        let thickness = if self.thickness.is_finite() && self.thickness > 0.0 {
            self.thickness.clamp(1e-4, 1e5)
        } else {
            DEFAULT_THICKNESS
        };
        let bias = if self.bias.is_finite() && self.bias >= 0.0 {
            self.bias.clamp(0.0, 1e4)
        } else {
            DEFAULT_BIAS
        };
        Self {
            strength,
            max_distance,
            steps,
            thickness,
            bias,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct ContactShadowUniform {
    proj_xy: [f32; 2],
    depth_params: [f32; 2],
    light_dir_view: [f32; 4],
    params: [f32; 4],
    active_px: [u32; 2],
    steps: u32,
    flags: u32,
}

impl ContactShadowUniform {
    fn from_params(
        cfg: &ContactShadowConfig,
        key_direction: [f32; 3],
        frame: LightingFrame,
        camera: &Camera,
        logical_size: Vec2,
        active_px: [u32; 2],
    ) -> Option<Self> {
        let [aw, ah] = active_px;
        if aw < 2
            || ah < 2
            || !logical_size.is_finite()
            || logical_size.x <= 0.0
            || logical_size.y <= 0.0
        {
            return None;
        }
        let aspect = logical_size.x / logical_size.y;
        if !aspect.is_finite() || aspect <= 1e-6 {
            return None;
        }
        let clean = cfg.sanitized();
        if clean.strength <= 0.0 {
            return None;
        }
        let (proj_xy, depth_params, flags) = match camera.projection {
            Projection::Perspective3D { fov_y, near, .. } => {
                let fov = fov_y.clamp(1e-4, std::f64::consts::PI - 1e-4);
                let tan_y = (0.5 * fov).tan();
                let tan_x = tan_y * aspect;
                let near_clamped = if near.is_finite() && near > 1e-9 {
                    let n = near as f32;
                    if n.is_finite() && n > 0.0 { n } else { 0.01 }
                } else {
                    0.01
                };
                ([tan_x as f32, tan_y as f32], [near_clamped, 0.0], 1u32)
            }
            Projection::Ortho3D {
                view_height,
                near,
                far,
                ..
            } => {
                let half_h = if view_height.is_finite() && view_height > 1e-9 {
                    0.5 * view_height
                } else {
                    5.0
                };
                let half_w = half_h * aspect;
                let (far_f32, span_f32) = if near.is_finite() && far.is_finite() && far > near {
                    let f = far as f32;
                    let s = (far - near) as f32;
                    if f.is_finite() && s.is_finite() && s > 0.0 {
                        (f, s)
                    } else {
                        (1000.0, 2000.0)
                    }
                } else {
                    (1000.0, 2000.0)
                };
                ([half_w as f32, half_h as f32], [far_f32, span_f32], 0u32)
            }
            Projection::Ortho2D { .. } => return None,
        };
        if !proj_xy[0].is_finite()
            || !proj_xy[1].is_finite()
            || proj_xy[0] <= 0.0
            || proj_xy[1] <= 0.0
            || !depth_params[0].is_finite()
            || !depth_params[1].is_finite()
        {
            return None;
        }

        let light_dir = Vec3::new(
            f64::from(key_direction[0]),
            f64::from(key_direction[1]),
            f64::from(key_direction[2]),
        )
        .normalized()
        .unwrap_or_else(|| Vec3::new(0.45, 0.35, 0.82).normalized().unwrap_or(Vec3::Z));

        let light_view = match frame {
            LightingFrame::World => {
                let lx = light_dir.dot(camera.right_3d());
                let ly = light_dir.dot(camera.up_3d());
                let lz = -light_dir.dot(camera.forward_3d());
                Vec3::new(lx, ly, lz).normalized().unwrap_or(Vec3::Z)
            }
            LightingFrame::View => light_dir,
        };
        let lv = light_view.to_f32();
        if !lv.iter().all(|c| c.is_finite()) {
            return None;
        }

        Some(Self {
            proj_xy,
            depth_params,
            light_dir_view: [lv[0], lv[1], lv[2], 0.0],
            params: [
                clean.strength,
                clean.max_distance,
                clean.thickness,
                clean.bias,
            ],
            active_px,
            steps: clean.steps,
            flags,
        })
    }
}

struct ContactShadowPipeline {
    format: wgpu::TextureFormat,
    multisampled: bool,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl ContactShadowPipeline {
    fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        multisampled: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-3d contact shadow layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<ContactShadowUniform>() as u64),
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
        let depth_decl = if multisampled {
            "@group(0) @binding(1)\nvar depth_tex: texture_depth_multisampled_2d;\n\
             fn cs_depth_at(p: vec2<i32>) -> f32 { return textureLoad(depth_tex, p, 0); }\n"
        } else {
            "@group(0) @binding(1)\nvar depth_tex: texture_depth_2d;\n\
             fn cs_depth_at(p: vec2<i32>) -> f32 { return textureLoad(depth_tex, p, 0); }\n"
        };
        let wgsl = format!(
            "{depth_decl}\n{}",
            include_str!("shaders/contact_shadow.wgsl")
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-3d contact shadow shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-3d contact shadow pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iletki-3d contact shadow pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_contact_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_contact_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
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
                    }),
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
            format,
            multisampled,
            layout,
            pipeline,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ContactShadowBindKey {
    target_generation: u64,
    allocated_px: [u32; 2],
    depth_format: wgpu::TextureFormat,
    msaa_samples: u32,
}

struct ViewState {
    uniform_buf: wgpu::Buffer,
    last: Option<ContactShadowUniform>,
    bind_group: Option<wgpu::BindGroup>,
    bind_key: Option<ContactShadowBindKey>,
}

/// Lazy pipeline and per-viewport uniforms for [`ContactShadowConfig`].
#[derive(Default)]
pub(crate) struct ContactShadows {
    pipeline: Option<ContactShadowPipeline>,
    views: HashMap<ViewportId, ViewState>,
}

impl ContactShadows {
    /// Releases all GPU resources when the feature is disabled.
    pub(crate) fn clear(&mut self) {
        self.pipeline = None;
        self.views.clear();
    }

    pub(crate) fn retain(&mut self, keep: impl Fn(ViewportId) -> bool) {
        self.views.retain(|id, _| keep(*id));
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode<W>(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
        cfg: &ContactShadowConfig,
        key_direction: [f32; 3],
        frame: LightingFrame,
        depth_sample: &wgpu::TextureView,
        resolved_color: &wgpu::TextureView,
    ) {
        let Some(uniform) = ContactShadowUniform::from_params(
            cfg,
            key_direction,
            frame,
            ctx.camera,
            ctx.logical_size,
            ctx.active_px,
        ) else {
            return;
        };
        let multisampled = ctx.msaa_samples > 1;
        let rebuild = self
            .pipeline
            .as_ref()
            .is_none_or(|p| p.format != ctx.color_format || p.multisampled != multisampled);
        if rebuild {
            self.pipeline = Some(ContactShadowPipeline::new(
                ctx.device,
                ctx.color_format,
                multisampled,
                ctx.pipeline_cache(),
            ));
            self.views.clear();
        }
        let Some(pl) = self.pipeline.as_ref() else {
            return;
        };
        let bind_key = ContactShadowBindKey {
            target_generation: ctx.target_generation,
            allocated_px: ctx.allocated_px,
            depth_format: ctx.depth_format,
            msaa_samples: ctx.msaa_samples,
        };
        let view = self.views.entry(ctx.viewport_id).or_insert_with(|| {
            let uniform_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-3d contact shadow uniform"),
                size: size_of::<ContactShadowUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ViewState {
                uniform_buf,
                last: None,
                bind_group: None,
                bind_key: None,
            }
        });
        if view.last != Some(uniform) {
            ctx.queue
                .write_buffer(&view.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            view.last = Some(uniform);
        }
        if view.bind_group.is_none() || view.bind_key != Some(bind_key) {
            view.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-3d contact shadow bg"),
                layout: &pl.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: view.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_sample),
                    },
                ],
            }));
            view.bind_key = Some(bind_key);
        }
        let Some(bg) = view.bind_group.as_ref() else {
            return;
        };
        let [aw, ah] = ctx.active_px;
        let gpu_timer = crate::trace::PassTimer::new("iletki-3d contact shadow");
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iletki-3d contact shadow"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: resolved_color,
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
        pass.set_pipeline(&pl.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_sanitizes_hostile_inputs() {
        let bad = ContactShadowConfig::new(f32::NAN)
            .strength(f32::INFINITY)
            .steps(0)
            .thickness(-1.0)
            .bias(f32::NEG_INFINITY)
            .sanitized();
        assert_eq!(bad.strength, DEFAULT_STRENGTH);
        assert_eq!(bad.max_distance, DEFAULT_MAX_DISTANCE);
        assert_eq!(bad.steps, DEFAULT_STEPS);
        assert_eq!(bad.thickness, DEFAULT_THICKNESS);
        assert_eq!(bad.bias, DEFAULT_BIAS);

        let huge = ContactShadowConfig::new(1e12)
            .strength(9.0)
            .steps(999)
            .thickness(1e12)
            .bias(1e12)
            .sanitized();
        assert_eq!(huge.strength, 1.0);
        assert_eq!(huge.max_distance, 1e5);
        assert_eq!(huge.steps, MAX_STEPS);
        assert_eq!(huge.thickness, 1e5);
        assert_eq!(huge.bias, 1e4);
    }

    #[test]
    fn uniform_maps_world_light_into_right_handed_view_space() {
        // Camera looking along +Y, with right = +X, up = +Z.
        let cam = Camera::perspective_3d(
            Vec3::new(0.0, -5.0, 0.0),
            Vec3::ZERO,
            Vec3::Z,
            45.0_f64.to_radians(),
            0.1,
        );
        let cfg = ContactShadowConfig::default();
        // World +X light -> view +X.
        let u_right = ContactShadowUniform::from_params(
            &cfg,
            [1.0, 0.0, 0.0],
            LightingFrame::World,
            &cam,
            Vec2::new(160.0, 120.0),
            [160, 120],
        )
        .unwrap();
        assert!((u_right.light_dir_view[0] - 1.0).abs() < 1e-5);
        assert!(u_right.light_dir_view[1].abs() < 1e-5);
        assert!(u_right.light_dir_view[2].abs() < 1e-5);

        // World +Y light (into scene) -> view -Z.
        let u_fwd = ContactShadowUniform::from_params(
            &cfg,
            [0.0, 1.0, 0.0],
            LightingFrame::World,
            &cam,
            Vec2::new(160.0, 120.0),
            [160, 120],
        )
        .unwrap();
        assert!((u_fwd.light_dir_view[2] + 1.0).abs() < 1e-5);

        // View-space light direction passes through directly in right-handed view space.
        let u_view = ContactShadowUniform::from_params(
            &cfg,
            [0.0, 1.0, 0.0],
            LightingFrame::View,
            &cam,
            Vec2::new(160.0, 120.0),
            [160, 120],
        )
        .unwrap();
        assert!((u_view.light_dir_view[1] - 1.0).abs() < 1e-5);

        // Ortho2D returns None cleanly.
        let cam_2d = Camera::ortho_2d(Vec2::ZERO, 1.0);
        assert!(
            ContactShadowUniform::from_params(
                &cfg,
                [1.0, 0.0, 0.0],
                LightingFrame::World,
                &cam_2d,
                Vec2::new(160.0, 120.0),
                [160, 120]
            )
            .is_none()
        );
    }
}
