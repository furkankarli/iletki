//! Cached, camera-independent soft ground shadow projected onto a world plane
//! ([`crate::Scene3DLayer::set_ground_shadow`]).
//!
//! Visible opaque chunks are rendered top-down along `-up` into an `R8Unorm` coverage mask in
//! [`iletki_wgpu::PassHookStage::PreScene`], softened by a two-pass separable Gaussian blur and
//! drawn as an unclipped alpha-blended quad on `dot(p, up) = height` during
//! [`iletki_core::DrawPhase::Transparent`]. The mask and blur are cached across camera motion and
//! recomputed only when caster geometry, transforms, visibility or the shadow configuration
//! change. Nothing is allocated until enabled.

use crate::face_batch::{VertexLayout, VertexRange};
use crate::scene::ObjectUniforms;
use crate::storage_batch::{ChunkTransformTable, StorageDraws, StorageViewBinding};
use bytemuck::{Pod, Zeroable};
use iletki_core::{Bounds3, Projection, Vec3, ViewportId};
use iletki_wgpu::{
    CAMERA_WGSL, PaintCtx, PassHookCtx, PrepareCtx, SELECTION_ID_FORMAT, cull::Q32_SUB_WGSL, wgpu,
};
use std::collections::HashMap;
use std::num::NonZeroU64;

const MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
const MIN_RESOLUTION: u32 = 32;
const MAX_RESOLUTION: u32 = 2048;
const DEFAULT_RESOLUTION: u32 = 256;
const DEFAULT_OPACITY: f32 = 0.28;
const DEFAULT_BLUR_TEXELS: f32 = 6.0;
const MAX_BLUR_TEXELS: f32 = 32.0;
const MAX_BLUR_RADIUS: i32 = 40;

/// Configuration for a cached, camera-independent soft ground shadow projected onto a world plane
/// ([`crate::Scene3DLayer::set_ground_shadow`]).
///
/// Visible opaque chunks at or above `height` along `up` are projected top-down into an `R8Unorm`
/// coverage mask, softened by a separable Gaussian blur and drawn as an alpha-blended quad on the
/// plane `dot(p, up) = height` after opaque geometry, without depth writes and unclipped by
/// camera sections. Orbiting the camera reuses the cached mask without recomputing it; moving,
/// hiding, adding or removing casters refreshes it automatically.
///
/// Works on all backends (Vulkan, DX12, Metal, OpenGL, WebGPU and WebAssembly). Picking is
/// unchanged.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GroundShadowConfig {
    /// World-space ground plane normal (normalized on upload; defaults to Z-up `[0.0, 0.0, 1.0]`).
    pub up: [f32; 3],
    /// Signed world-space height of the ground plane along [`Self::up`] (`f64` for large/UTM
    /// worlds; default `0.0`).
    pub height: f64,
    /// Maximum shadow darkening opacity (`0.0..=1.0`, default `0.28`).
    pub opacity: f32,
    /// Gaussian blur radius in mask texels (`0.0..=32.0`, default `6.0`). `0.0` skips blurring.
    pub blur_texels: f32,
    /// Square coverage mask resolution in texels (`32..=2048`, default `256`).
    pub resolution: u32,
}

impl Default for GroundShadowConfig {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl GroundShadowConfig {
    /// Creates a Z-up ground shadow on the horizontal plane `z = height`.
    #[must_use]
    pub const fn new(height: f64) -> Self {
        Self {
            up: [0.0, 0.0, 1.0],
            height,
            opacity: DEFAULT_OPACITY,
            blur_texels: DEFAULT_BLUR_TEXELS,
            resolution: DEFAULT_RESOLUTION,
        }
    }

    /// Sets [`Self::up`].
    #[must_use]
    pub const fn up(mut self, up: [f32; 3]) -> Self {
        self.up = up;
        self
    }

    /// Sets [`Self::height`].
    #[must_use]
    pub const fn height(mut self, height: f64) -> Self {
        self.height = height;
        self
    }

    /// Sets [`Self::opacity`].
    #[must_use]
    pub const fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    /// Sets [`Self::blur_texels`].
    #[must_use]
    pub const fn blur_texels(mut self, blur_texels: f32) -> Self {
        self.blur_texels = blur_texels;
        self
    }

    /// Sets [`Self::resolution`].
    #[must_use]
    pub const fn resolution(mut self, resolution: u32) -> Self {
        self.resolution = resolution;
        self
    }

    /// Clamps every parameter into a finite, safe operating range.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let up = sanitize_up_f64(self.up);
        let height = if self.height.is_finite() {
            canonical_f64(self.height)
        } else {
            0.0
        };
        let opacity = if self.opacity.is_finite() {
            canonical_f32(self.opacity.clamp(0.0, 1.0))
        } else {
            DEFAULT_OPACITY
        };
        let blur_texels = if self.blur_texels.is_finite() {
            canonical_f32(self.blur_texels.clamp(0.0, MAX_BLUR_TEXELS))
        } else {
            DEFAULT_BLUR_TEXELS
        };
        let resolution = if self.resolution == 0 {
            DEFAULT_RESOLUTION
        } else {
            self.resolution.clamp(MIN_RESOLUTION, MAX_RESOLUTION)
        };
        Self {
            up: [
                canonical_f32(up.x as f32),
                canonical_f32(up.y as f32),
                canonical_f32(up.z as f32),
            ],
            height,
            opacity,
            blur_texels,
            resolution,
        }
    }
}

#[inline]
fn canonical_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn canonical_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn sanitize_up_f64(up: [f32; 3]) -> Vec3 {
    if up.iter().all(|c| c.is_finite()) {
        let v = Vec3::new(f64::from(up[0]), f64::from(up[1]), f64::from(up[2]));
        if let Some(unit) = v.normalized() {
            return unit;
        }
    }
    Vec3::Z
}

/// Builds a deterministic right-handed orthonormal basis `(right, forward, up)`.
fn plane_basis(up: Vec3) -> (Vec3, Vec3, Vec3) {
    let ref_axis = if up.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
    let right = ref_axis.cross(up).normalized().unwrap_or(Vec3::X);
    let forward = up.cross(right).normalized().unwrap_or(Vec3::Y);
    (right, forward, up)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GroundMaskKey {
    caster_rev: (u64, u64),
    up_bits: [u32; 3],
    height_bits: u64,
    blur_bits: u32,
    resolution: u32,
    vertex_layout: VertexLayout,
    use_storage: bool,
}

impl GroundMaskKey {
    fn new(
        caster_rev: (u64, u64),
        clean: &GroundShadowConfig,
        vertex_layout: VertexLayout,
        use_storage: bool,
    ) -> Self {
        Self {
            caster_rev,
            up_bits: [
                canonical_f32(clean.up[0]).to_bits(),
                canonical_f32(clean.up[1]).to_bits(),
                canonical_f32(clean.up[2]).to_bits(),
            ],
            height_bits: canonical_f64(clean.height).to_bits(),
            blur_bits: canonical_f32(clean.blur_texels).to_bits(),
            resolution: clean.resolution,
            vertex_layout,
            use_storage,
        }
    }
}

/// One visible opaque caster chunk handed to [`GroundShadows::prepare`].
pub(crate) struct GroundCaster<'a> {
    pub(crate) slot: usize,
    pub(crate) origin: Vec3,
    pub(crate) placed_bounds: Bounds3,
    pub(crate) rotation: Option<[f32; 4]>,
    pub(crate) object_flags: u32,
    pub(crate) vertex_buf: &'a VertexRange,
}

#[derive(Clone, Copy, Debug)]
struct ShadowFrame {
    plane_center: Vec3,
    right: Vec3,
    forward: Vec3,
    up: Vec3,
    half_extent: f64,
    z_span: f64,
    z_bias: f64,
}

impl ShadowFrame {
    fn from_casters<'a>(
        cfg: &GroundShadowConfig,
        casters: impl IntoIterator<Item = &'a GroundCaster<'a>>,
    ) -> Option<Self> {
        let up = sanitize_up_f64(cfg.up);
        let (right, forward, up) = plane_basis(up);
        let height = cfg.height;

        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        let mut h_max = f64::NEG_INFINITY;
        let mut any = false;

        for caster in casters {
            if !caster.origin.is_finite() || caster.placed_bounds.is_empty() {
                continue;
            }
            let bmin = caster.origin + caster.placed_bounds.min;
            let bmax = caster.origin + caster.placed_bounds.max;
            if !bmin.is_finite() || !bmax.is_finite() {
                continue;
            }
            let corners = [
                Vec3::new(bmin.x, bmin.y, bmin.z),
                Vec3::new(bmax.x, bmin.y, bmin.z),
                Vec3::new(bmin.x, bmax.y, bmin.z),
                Vec3::new(bmax.x, bmax.y, bmin.z),
                Vec3::new(bmin.x, bmin.y, bmax.z),
                Vec3::new(bmax.x, bmin.y, bmax.z),
                Vec3::new(bmin.x, bmax.y, bmax.z),
                Vec3::new(bmax.x, bmax.y, bmax.z),
            ];
            let mut chunk_h_max = f64::NEG_INFINITY;
            let mut cu_min = f64::INFINITY;
            let mut cu_max = f64::NEG_INFINITY;
            let mut cv_min = f64::INFINITY;
            let mut cv_max = f64::NEG_INFINITY;
            for c in corners {
                let u = c.dot(right);
                let v = c.dot(forward);
                let h = c.dot(up);
                cu_min = cu_min.min(u);
                cu_max = cu_max.max(u);
                cv_min = cv_min.min(v);
                cv_max = cv_max.max(v);
                chunk_h_max = chunk_h_max.max(h);
            }
            // Ignore geometry strictly below the ground plane.
            if chunk_h_max < height - 1e-4 {
                continue;
            }
            u_min = u_min.min(cu_min);
            u_max = u_max.max(cu_max);
            v_min = v_min.min(cv_min);
            v_max = v_max.max(cv_max);
            h_max = h_max.max(chunk_h_max);
            any = true;
        }

        if !any
            || !u_min.is_finite()
            || !u_max.is_finite()
            || !v_min.is_finite()
            || !v_max.is_finite()
            || !h_max.is_finite()
        {
            return None;
        }

        let u_center = 0.5 * (u_min + u_max);
        let v_center = 0.5 * (v_min + v_max);
        let content_half = (0.5 * (u_max - u_min)).max(0.5 * (v_max - v_min)).max(1e-3);
        let res = f64::from(cfg.resolution);
        let kernel_r = if cfg.blur_texels > 0.0 {
            f64::from((cfg.blur_texels * 1.25).ceil().min(MAX_BLUR_RADIUS as f32))
        } else {
            0.0
        };
        let margin_texels = (kernel_r + 2.0).min(res * 0.35);
        let usable = (1.0 - (2.0 * margin_texels) / res).max(0.30);
        let half_extent = (content_half / usable).max(1e-3);
        let height_above = (h_max - height).max(1e-3);
        // Pad slightly below `height` and above `h_max` so faces lying on `height` or `h_max`
        // stay strictly inside NDC z in (0, 1) while underground geometry clips at z < 0.
        let pad_below = (height_above * 1e-3).clamp(1e-5, 1e-2);
        let pad_above = (height_above * 0.02).max(1e-3);
        let z_span = height_above + pad_below + pad_above;
        let z_bias = pad_below / z_span;
        let plane_center = right * u_center + forward * v_center + up * height;
        if !plane_center.is_finite() || !half_extent.is_finite() || !z_span.is_finite() {
            return None;
        }
        Some(Self {
            plane_center,
            right,
            forward,
            up,
            half_extent,
            z_span,
            z_bias,
        })
    }

    fn mask_uniform(&self) -> Option<GroundMaskFrameUniform> {
        let inv_half = (1.0 / self.half_extent) as f32;
        let inv_z = (1.0 / self.z_span) as f32;
        let z_bias = self.z_bias as f32;
        if !inv_half.is_finite() || !inv_z.is_finite() || !z_bias.is_finite() {
            return None;
        }
        let r = self.right.to_f32();
        let f = self.forward.to_f32();
        let u = self.up.to_f32();
        Some(GroundMaskFrameUniform {
            right_inv: [r[0] * inv_half, r[1] * inv_half, r[2] * inv_half, 0.0],
            forward_inv: [f[0] * inv_half, f[1] * inv_half, f[2] * inv_half, 0.0],
            up_inv: [u[0] * inv_z, u[1] * inv_z, u[2] * inv_z, z_bias],
        })
    }

    fn quad_uniform(&self, camera_pos: Vec3, opacity: f32) -> Option<GroundQuadUniform> {
        let center_rel = (self.plane_center - camera_pos).to_f32();
        let right_half = (self.right * self.half_extent).to_f32();
        let forward_half = (self.forward * self.half_extent).to_f32();
        if !center_rel.iter().all(|c| c.is_finite())
            || !right_half.iter().all(|c| c.is_finite())
            || !forward_half.iter().all(|c| c.is_finite())
        {
            return None;
        }
        Some(GroundQuadUniform {
            center_rel: [center_rel[0], center_rel[1], center_rel[2], opacity],
            right_half: [right_half[0], right_half[1], right_half[2], 0.0],
            forward_half: [forward_half[0], forward_half[1], forward_half[2], 0.0],
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct GroundMaskFrameUniform {
    right_inv: [f32; 4],
    forward_inv: [f32; 4],
    up_inv: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct GroundBlurUniform {
    step_uv: [f32; 2],
    inv_two_sigma2: f32,
    radius: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct GroundQuadUniform {
    center_rel: [f32; 4],
    right_half: [f32; 4],
    forward_half: [f32; 4],
}

struct DirectDrawRecord {
    chunk_slot: usize,
    uniform_offset: u32,
}

struct MaskTextures {
    resolution: u32,
    _mask_tex: wgpu::Texture,
    mask_view: wgpu::TextureView,
    _temp_tex: wgpu::Texture,
    temp_view: wgpu::TextureView,
    _blurred_tex: wgpu::Texture,
    blurred_view: wgpu::TextureView,
    blur_h_bg: wgpu::BindGroup,
    blur_v_bg: wgpu::BindGroup,
    blur_h_buf: wgpu::Buffer,
    blur_v_buf: wgpu::Buffer,
}

impl MaskTextures {
    fn new(
        device: &wgpu::Device,
        resolution: u32,
        blur_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> Self {
        let desc = |label| wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: resolution,
                height: resolution,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: MASK_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        };
        let mask_tex = device.create_texture(&desc("iletki-3d ground shadow mask"));
        let mask_view = mask_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let temp_tex = device.create_texture(&desc("iletki-3d ground shadow blur temp"));
        let temp_view = temp_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let blurred_tex = device.create_texture(&desc("iletki-3d ground shadow blurred"));
        let blurred_view = blurred_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let blur_h_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d ground shadow blur H uniform"),
            size: size_of::<GroundBlurUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let blur_v_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d ground shadow blur V uniform"),
            size: size_of::<GroundBlurUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_blur_bg = |label, buf: &wgpu::Buffer, src: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: blur_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            })
        };

        let blur_h_bg = make_blur_bg("iletki-3d ground shadow blur H bg", &blur_h_buf, &mask_view);
        let blur_v_bg = make_blur_bg("iletki-3d ground shadow blur V bg", &blur_v_buf, &temp_view);

        Self {
            resolution,
            _mask_tex: mask_tex,
            mask_view,
            _temp_tex: temp_tex,
            temp_view,
            _blurred_tex: blurred_tex,
            blurred_view,
            blur_h_bg,
            blur_v_bg,
            blur_h_buf,
            blur_v_buf,
        }
    }
}

struct MaskPipelines {
    vertex_layout: VertexLayout,
    has_storage: bool,
    frame_layout: wgpu::BindGroupLayout,
    frame_buf: wgpu::Buffer,
    frame_bg: wgpu::BindGroup,
    direct_obj_layout: wgpu::BindGroupLayout,
    direct_pipeline: Option<wgpu::RenderPipeline>,
    storage_shader: Option<wgpu::ShaderModule>,
    storage_pl_layout: Option<wgpu::PipelineLayout>,
    storage_pipeline: Option<wgpu::RenderPipeline>,
    storage_repeated_pipeline: Option<wgpu::RenderPipeline>,
    blur_layout: wgpu::BindGroupLayout,
    blur_pipeline: Option<wgpu::RenderPipeline>,
    sampler: wgpu::Sampler,
}

impl MaskPipelines {
    fn new(device: &wgpu::Device, vertex_layout: VertexLayout, has_storage: bool) -> Self {
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-3d ground shadow mask frame layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<GroundMaskFrameUniform>() as u64),
                },
                count: None,
            }],
        });
        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d ground shadow mask frame uniform"),
            size: size_of::<GroundMaskFrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iletki-3d ground shadow mask frame bg"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });

        let direct_obj_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-3d ground shadow direct object layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(size_of::<ObjectUniforms>() as u64),
                },
                count: None,
            }],
        });

        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-3d ground shadow blur layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<GroundBlurUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iletki-3d ground shadow linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..wgpu::SamplerDescriptor::default()
        });

        Self {
            vertex_layout,
            has_storage,
            frame_layout,
            frame_buf,
            frame_bg,
            direct_obj_layout,
            direct_pipeline: None,
            storage_shader: None,
            storage_pl_layout: None,
            storage_pipeline: None,
            storage_repeated_pipeline: None,
            blur_layout,
            blur_pipeline: None,
            sampler,
        }
    }

    fn ensure_direct(&mut self, device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) {
        if self.direct_pipeline.is_some() {
            return;
        }
        let base_wgsl = include_str!("shaders/ground_shadow_mask.wgsl");
        let direct_wgsl = format!(
            "{base_wgsl}\n{}",
            include_str!("shaders/ground_shadow_mask_direct.wgsl")
        );
        let direct_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-3d ground shadow direct mask shader"),
            source: wgpu::ShaderSource::Wgsl(direct_wgsl.into()),
        });
        let direct_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-3d ground shadow direct mask pipeline layout"),
            bind_group_layouts: &[Some(&self.frame_layout), Some(&self.direct_obj_layout)],
            immediate_size: 0,
        });
        let pos_layout = self.vertex_layout.position();
        self.direct_pipeline = Some(device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("iletki-3d ground shadow direct mask pipeline"),
                layout: Some(&direct_pl_layout),
                vertex: wgpu::VertexState {
                    module: &direct_shader,
                    entry_point: Some("vs_mask_direct"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(pos_layout)],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &direct_shader,
                    entry_point: Some("fs_mask"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: MASK_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::RED,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache,
            },
        ));
    }

    fn ensure_storage(
        &mut self,
        device: &wgpu::Device,
        storage_bgl: &wgpu::BindGroupLayout,
        need_normal: bool,
        need_repeated: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) {
        let want_normal = need_normal && self.storage_pipeline.is_none();
        let want_repeated = need_repeated && self.storage_repeated_pipeline.is_none();
        if !want_normal && !want_repeated {
            return;
        }
        let storage_shader = self.storage_shader.get_or_insert_with(|| {
            let base_wgsl = include_str!("shaders/ground_shadow_mask.wgsl");
            let storage_wgsl = format!(
                "{Q32_SUB_WGSL}\n{base_wgsl}\n{}",
                include_str!("shaders/ground_shadow_mask_storage.wgsl")
            );
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-3d ground shadow storage mask shader"),
                source: wgpu::ShaderSource::Wgsl(storage_wgsl.into()),
            })
        });
        let storage_pl_layout = self.storage_pl_layout.get_or_insert_with(|| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iletki-3d ground shadow storage mask pipeline layout"),
                bind_group_layouts: &[Some(&self.frame_layout), Some(storage_bgl)],
                immediate_size: 0,
            })
        });
        const SLOT_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![3 => Uint32];
        let pos_layout = self.vertex_layout.position();
        let make_storage_pl = |label, step_mode| {
            let slot_layout = wgpu::VertexBufferLayout {
                array_stride: size_of::<u32>() as u64,
                step_mode,
                attributes: &SLOT_ATTR,
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(storage_pl_layout),
                vertex: wgpu::VertexState {
                    module: storage_shader,
                    entry_point: Some("vs_mask_storage"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(pos_layout.clone()), Some(slot_layout)],
                },
                fragment: Some(wgpu::FragmentState {
                    module: storage_shader,
                    entry_point: Some("fs_mask"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: MASK_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::RED,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache,
            })
        };
        if want_normal {
            self.storage_pipeline = Some(make_storage_pl(
                "iletki-3d ground shadow storage mask pipeline",
                wgpu::VertexStepMode::Vertex,
            ));
        }
        if want_repeated {
            self.storage_repeated_pipeline = Some(make_storage_pl(
                "iletki-3d ground shadow storage repeated mask pipeline",
                wgpu::VertexStepMode::Instance,
            ));
        }
    }

    fn ensure_blur(&mut self, device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) {
        if self.blur_pipeline.is_some() {
            return;
        }
        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-3d ground shadow blur shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/ground_shadow_blur.wgsl").into(),
            ),
        });
        let blur_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-3d ground shadow blur pipeline layout"),
            bind_group_layouts: &[Some(&self.blur_layout)],
            immediate_size: 0,
        });
        self.blur_pipeline = Some(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iletki-3d ground shadow blur pipeline"),
                layout: Some(&blur_pl_layout),
                vertex: wgpu::VertexState {
                    module: &blur_shader,
                    entry_point: Some("vs_blur"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &blur_shader,
                    entry_point: Some("fs_blur"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: MASK_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::RED,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache,
            }),
        );
    }
}

struct QuadPipelines {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    msaa_samples: u32,
    bind_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    pipeline: Option<wgpu::RenderPipeline>,
    select_pipeline: Option<wgpu::RenderPipeline>,
}

impl QuadPipelines {
    fn new<W>(ctx: &PrepareCtx<'_, W>) -> Self {
        let bind_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("iletki-3d ground shadow quad layout"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: NonZeroU64::new(
                                    size_of::<GroundQuadUniform>() as u64
                                ),
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                    ],
                });
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iletki-3d ground shadow quad pipeline layout"),
                bind_group_layouts: &[Some(ctx.camera_bind_group_layout), Some(&bind_layout)],
                immediate_size: 0,
            });
        let wgsl = format!(
            "{CAMERA_WGSL}\n{}",
            include_str!("shaders/ground_shadow_quad.wgsl")
        );
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-3d ground shadow quad shader"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        Self {
            color_format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa_samples: ctx.msaa_samples,
            bind_layout,
            pipeline_layout,
            shader,
            pipeline: None,
            select_pipeline: None,
        }
    }

    fn ensure_plain_pipeline(
        &mut self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) {
        if self.pipeline.is_some() {
            return;
        }
        self.pipeline = Some(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iletki-3d ground shadow quad pipeline"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_ground_shadow"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some("fs_ground_shadow"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: self.depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.msaa_samples,
                    ..wgpu::MultisampleState::default()
                },
                multiview_mask: None,
                cache,
            }),
        );
    }

    fn ensure_select_pipeline(
        &mut self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) {
        if self.select_pipeline.is_some() {
            return;
        }
        self.select_pipeline = Some(device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("iletki-3d ground shadow quad select pipeline"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_ground_shadow"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some("fs_ground_shadow_select"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: self.color_format,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: SELECTION_ID_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::empty(),
                        }),
                    ],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: self.depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: self.msaa_samples,
                    ..wgpu::MultisampleState::default()
                },
                multiview_mask: None,
                cache,
            },
        ));
    }
}

struct ViewQuadState {
    uniform_buf: wgpu::Buffer,
    last_uniform: Option<GroundQuadUniform>,
    bind_group: Option<wgpu::BindGroup>,
    bound_texture_gen: u64,
    active: bool,
}

#[derive(Default)]
pub(crate) struct GroundShadows {
    mask_pipelines: Option<MaskPipelines>,
    quad_pipelines: Option<QuadPipelines>,
    textures: Option<MaskTextures>,
    texture_gen: u64,
    sampled_blurred: bool,
    views: HashMap<ViewportId, ViewQuadState>,
    frame: Option<ShadowFrame>,
    prepared_key: Option<GroundMaskKey>,
    cached_key: Option<GroundMaskKey>,
    needs_rebuild: bool,
    has_casters: bool,
    blur_texels: f32,
    storage_draws: StorageDraws,
    storage_binding: Option<StorageViewBinding>,
    use_storage: bool,
    direct_draws: Vec<DirectDrawRecord>,
    direct_uniform_buf: Option<wgpu::Buffer>,
    direct_uniform_bg: Option<wgpu::BindGroup>,
    direct_uniform_cap: usize,
    direct_staging: Vec<u8>,
}

impl GroundShadows {
    /// Releases all GPU resources when the feature is disabled.
    pub(crate) fn clear(&mut self) {
        self.mask_pipelines = None;
        self.quad_pipelines = None;
        self.textures = None;
        self.views.clear();
        self.frame = None;
        self.prepared_key = None;
        self.cached_key = None;
        self.needs_rebuild = false;
        self.has_casters = false;
        self.storage_binding = None;
        self.direct_draws.clear();
        self.direct_uniform_buf = None;
        self.direct_uniform_bg = None;
        self.direct_uniform_cap = 0;
        self.direct_staging.clear();
    }

    pub(crate) fn has_casters(&self) -> bool {
        self.has_casters
    }

    pub(crate) fn needs_rebuild(&self) -> bool {
        self.has_casters && self.needs_rebuild
    }

    pub(crate) fn prune_views(&mut self, keep: impl Fn(ViewportId) -> bool) {
        self.views.retain(|id, _| keep(*id));
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare<'a, W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        cfg: &GroundShadowConfig,
        caster_rev: (u64, u64),
        vertex_layout: VertexLayout,
        storage_layout: Option<&wgpu::BindGroupLayout>,
        transform_table: &ChunkTransformTable,
        casters: impl FnOnce() -> Vec<GroundCaster<'a>>,
    ) {
        let clean = cfg.sanitized();
        let can_storage = storage_layout.is_some() && transform_table.buffer().is_some();
        let target_key = GroundMaskKey::new(caster_rev, &clean, vertex_layout, can_storage);

        let mask_pl_stale = self.mask_pipelines.as_ref().is_none_or(|p| {
            p.vertex_layout != vertex_layout || p.has_storage != storage_layout.is_some()
        });
        if mask_pl_stale {
            self.mask_pipelines = Some(MaskPipelines::new(
                ctx.device,
                vertex_layout,
                storage_layout.is_some(),
            ));
            self.textures = None;
            self.cached_key = None;
            self.prepared_key = None;
            self.direct_uniform_bg = None;
        }

        let quad_pl_stale = self.quad_pipelines.as_ref().is_none_or(|p| {
            p.color_format != ctx.color_format
                || p.depth_format != ctx.depth_format
                || p.msaa_samples != ctx.msaa_samples
        });
        if quad_pl_stale {
            self.quad_pipelines = Some(QuadPipelines::new(ctx));
            self.views.clear();
        }
        if let Some(qp) = self.quad_pipelines.as_mut() {
            if ctx.selection_id_attachment() {
                qp.ensure_select_pipeline(ctx.device, ctx.pipeline_cache());
            } else {
                qp.ensure_plain_pipeline(ctx.device, ctx.pipeline_cache());
            }
        }

        if self.prepared_key != Some(target_key) {
            let caster_list = casters();
            let Some(frame) = ShadowFrame::from_casters(&clean, &caster_list) else {
                self.frame = None;
                self.has_casters = false;
                self.needs_rebuild = false;
                self.prepared_key = Some(target_key);
                self.cached_key = Some(target_key);
                for v in self.views.values_mut() {
                    v.active = false;
                }
                return;
            };
            let Some(mask_uniform) = frame.mask_uniform() else {
                self.frame = None;
                self.has_casters = false;
                self.needs_rebuild = false;
                return;
            };
            let (direct_obj_layout, has_storage_pl) = {
                let Some(mask_pl) = self.mask_pipelines.as_ref() else {
                    return;
                };
                let want_blurred = clean.blur_texels > 0.0;
                let tex_stale = self
                    .textures
                    .as_ref()
                    .is_none_or(|t| t.resolution != clean.resolution);
                if tex_stale {
                    self.textures = Some(MaskTextures::new(
                        ctx.device,
                        clean.resolution,
                        &mask_pl.blur_layout,
                        &mask_pl.sampler,
                    ));
                    self.texture_gen = self.texture_gen.wrapping_add(1);
                    self.sampled_blurred = want_blurred;
                } else if self.sampled_blurred != want_blurred {
                    self.sampled_blurred = want_blurred;
                    self.texture_gen = self.texture_gen.wrapping_add(1);
                }

                ctx.queue
                    .write_buffer(&mask_pl.frame_buf, 0, bytemuck::bytes_of(&mask_uniform));

                if want_blurred && let Some(tex) = self.textures.as_ref() {
                    let sigma = (clean.blur_texels * 0.4).max(0.25);
                    let inv_two_sigma2 = 0.5 / (sigma * sigma);
                    let radius = (clean.blur_texels * 1.25)
                        .ceil()
                        .clamp(1.0, MAX_BLUR_RADIUS as f32) as i32;
                    let step = 1.0 / (clean.resolution as f32);
                    let h_u = GroundBlurUniform {
                        step_uv: [step, 0.0],
                        inv_two_sigma2,
                        radius,
                    };
                    let v_u = GroundBlurUniform {
                        step_uv: [0.0, step],
                        inv_two_sigma2,
                        radius,
                    };
                    ctx.queue
                        .write_buffer(&tex.blur_h_buf, 0, bytemuck::bytes_of(&h_u));
                    ctx.queue
                        .write_buffer(&tex.blur_v_buf, 0, bytemuck::bytes_of(&v_u));
                }
                (mask_pl.direct_obj_layout.clone(), mask_pl.has_storage)
            };

            let use_storage_now = can_storage
                && has_storage_pl
                && transform_table.in_range_for_camera(frame.plane_center);
            self.use_storage = use_storage_now;
            self.direct_draws.clear();

            if use_storage_now && let Some(storage_bgl) = storage_layout {
                let mut need_normal_storage = false;
                let mut need_repeated_storage = false;
                for c in &caster_list {
                    if !c.vertex_buf.is_direct() {
                        if c.vertex_buf.repeats() {
                            need_repeated_storage = true;
                        } else {
                            need_normal_storage = true;
                        }
                    }
                }
                let binding = self
                    .storage_binding
                    .get_or_insert_with(|| StorageViewBinding::new(ctx.device));
                binding.update(
                    ctx.device,
                    ctx.queue,
                    storage_bgl,
                    transform_table,
                    frame.plane_center,
                );
                self.storage_draws.rebuild_unordered(
                    ctx.device,
                    ctx.queue,
                    caster_list.iter().map(|c| (c.slot, c.vertex_buf)),
                );
                // Direct chunks (non-packed) also need per-chunk dynamic uniforms.
                self.upload_direct_uniforms(
                    ctx.device,
                    ctx.queue,
                    &direct_obj_layout,
                    frame.plane_center,
                    caster_list.iter().filter(|c| c.vertex_buf.is_direct()),
                );
                if let Some(mask_pl) = self.mask_pipelines.as_mut() {
                    let cache = ctx.pipeline_cache();
                    mask_pl.ensure_storage(
                        ctx.device,
                        storage_bgl,
                        need_normal_storage,
                        need_repeated_storage,
                        cache,
                    );
                    if !self.direct_draws.is_empty() {
                        mask_pl.ensure_direct(ctx.device, cache);
                    }
                    if clean.blur_texels > 0.0 {
                        mask_pl.ensure_blur(ctx.device, cache);
                    }
                }
            } else {
                self.upload_direct_uniforms(
                    ctx.device,
                    ctx.queue,
                    &direct_obj_layout,
                    frame.plane_center,
                    caster_list.iter(),
                );
                if let Some(mask_pl) = self.mask_pipelines.as_mut() {
                    let cache = ctx.pipeline_cache();
                    if !self.direct_draws.is_empty() {
                        mask_pl.ensure_direct(ctx.device, cache);
                    }
                    if clean.blur_texels > 0.0 {
                        mask_pl.ensure_blur(ctx.device, cache);
                    }
                }
            }

            self.frame = Some(frame);
            self.blur_texels = clean.blur_texels;
            self.has_casters = true;
            self.prepared_key = Some(target_key);
            self.needs_rebuild = self.cached_key != Some(target_key);
        }

        // Update this viewport's camera-relative quad uniform (O(1) on camera orbit).
        let is_3d = !matches!(ctx.camera.projection, Projection::Ortho2D { .. });
        let quad_u = self
            .frame
            .filter(|_| self.has_casters && is_3d && clean.opacity > 0.0)
            .and_then(|f| f.quad_uniform(ctx.camera.position_3d(), clean.opacity));

        let Some(qp) = self.quad_pipelines.as_ref() else {
            return;
        };
        let Some(mask_pl) = self.mask_pipelines.as_ref() else {
            return;
        };
        let Some(tex) = self.textures.as_ref() else {
            return;
        };
        let sampled_view = if self.sampled_blurred {
            &tex.blurred_view
        } else {
            &tex.mask_view
        };
        let tex_gen = self.texture_gen;

        let view = self.views.entry(ctx.viewport_id).or_insert_with(|| {
            let uniform_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-3d ground shadow quad uniform"),
                size: size_of::<GroundQuadUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ViewQuadState {
                uniform_buf,
                last_uniform: None,
                bind_group: None,
                bound_texture_gen: 0,
                active: false,
            }
        });

        let Some(quad_u) = quad_u else {
            view.active = false;
            return;
        };
        if view.last_uniform != Some(quad_u) {
            ctx.queue
                .write_buffer(&view.uniform_buf, 0, bytemuck::bytes_of(&quad_u));
            view.last_uniform = Some(quad_u);
        }
        if view.bind_group.is_none() || view.bound_texture_gen != tex_gen {
            view.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-3d ground shadow quad bg"),
                layout: &qp.bind_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: view.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(sampled_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&mask_pl.sampler),
                    },
                ],
            }));
            view.bound_texture_gen = tex_gen;
        }
        view.active = true;
    }

    fn upload_direct_uniforms<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        plane_center: Vec3,
        casters: impl Iterator<Item = &'a GroundCaster<'a>>,
    ) {
        let align = (device.limits().min_uniform_buffer_offset_alignment as usize).max(1);
        let stride = size_of::<ObjectUniforms>()
            .div_ceil(align)
            .saturating_mul(align);
        if stride == 0 {
            return;
        }
        self.direct_draws.clear();
        self.direct_staging.clear();

        for caster in casters {
            let offset_rel = (caster.origin - plane_center).to_f32();
            if !offset_rel.iter().all(|c| c.is_finite()) {
                continue;
            }
            let Some(offset_u32) = u32::try_from(self.direct_staging.len()).ok() else {
                break;
            };
            let u = ObjectUniforms {
                offset_rel,
                scale: 1.0,
                rotation: caster.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]),
                flags: caster.object_flags,
                _pad: [0; 3],
            };
            let start = self.direct_staging.len();
            let Some(end) = start.checked_add(stride) else {
                break;
            };
            self.direct_staging.resize(end, 0);
            if let Some(dst) = self
                .direct_staging
                .get_mut(start..start.saturating_add(size_of::<ObjectUniforms>()))
            {
                dst.copy_from_slice(bytemuck::bytes_of(&u));
            }
            self.direct_draws.push(DirectDrawRecord {
                chunk_slot: caster.slot,
                uniform_offset: offset_u32,
            });
        }

        if self.direct_staging.is_empty() {
            return;
        }
        let needed = self.direct_staging.len();
        if self.direct_uniform_buf.is_none() || self.direct_uniform_cap < needed {
            let cap = needed.max(stride).next_power_of_two();
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-3d ground shadow direct uniforms"),
                size: cap as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.direct_uniform_buf = Some(buf);
            self.direct_uniform_cap = cap;
            self.direct_uniform_bg = None;
        }
        if let Some(buf) = self.direct_uniform_buf.as_ref() {
            queue.write_buffer(buf, 0, &self.direct_staging);
            if self.direct_uniform_bg.is_none() {
                self.direct_uniform_bg =
                    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("iletki-3d ground shadow direct uniforms bg"),
                        layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: buf,
                                offset: 0,
                                size: NonZeroU64::new(size_of::<ObjectUniforms>() as u64),
                            }),
                        }],
                    }));
            }
        }
    }

    /// Encodes the top-down mask render pass and two-pass separable Gaussian blur in
    /// [`iletki_wgpu::PassHookStage::PreScene`] when the cache is dirty.
    pub(crate) fn encode_pre_scene<'a, W>(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        _ctx: &PassHookCtx<'_, W>,
        lookup_chunk: impl Fn(usize) -> Option<(&'a VertexRange, u32)>,
    ) {
        if !self.needs_rebuild || !self.has_casters {
            return;
        }
        let (Some(mask_pl), Some(tex)) = (self.mask_pipelines.as_ref(), self.textures.as_ref())
        else {
            return;
        };

        // Pass 1: top-down orthographic coverage mask (`R8Unorm`, cleared to 0).
        {
            let gpu_timer = crate::trace::PassTimer::new("iletki-3d ground shadow mask");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("iletki-3d ground shadow mask"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &tex.mask_view,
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
            pass.set_bind_group(0, &mask_pl.frame_bg, &[]);

            let direct_bg = self.direct_uniform_bg.as_ref();
            let direct_draws = &self.direct_draws;
            let draw_direct_slot = |pass: &mut wgpu::RenderPass<'_>, slot: usize| {
                let (Some(bg), Some(direct_pl)) = (direct_bg, mask_pl.direct_pipeline.as_ref())
                else {
                    return;
                };
                if let Some(rec) = direct_draws.iter().find(|r| r.chunk_slot == slot)
                    && let Some((vbuf, vcount)) = lookup_chunk(slot)
                {
                    pass.set_pipeline(direct_pl);
                    pass.set_bind_group(1, bg, &[rec.uniform_offset]);
                    vbuf.draw_direct_position(pass, vcount);
                }
            };

            if self.use_storage
                && (mask_pl.storage_pipeline.is_some()
                    || mask_pl.storage_repeated_pipeline.is_some())
                && let Some(storage_bg) = self
                    .storage_binding
                    .as_ref()
                    .and_then(StorageViewBinding::bind_group)
            {
                self.storage_draws.paint_position_only(
                    &mut pass,
                    storage_bg,
                    mask_pl.storage_pipeline.as_ref(),
                    mask_pl.storage_repeated_pipeline.as_ref(),
                    |pass, slot| {
                        draw_direct_slot(pass, slot);
                    },
                );
            } else if let (Some(bg), Some(direct_pl)) =
                (direct_bg, mask_pl.direct_pipeline.as_ref())
            {
                pass.set_pipeline(direct_pl);
                for rec in direct_draws {
                    if let Some((vbuf, vcount)) = lookup_chunk(rec.chunk_slot) {
                        pass.set_bind_group(1, bg, &[rec.uniform_offset]);
                        vbuf.draw_direct_position(&mut pass, vcount);
                    }
                }
            }
        }

        // Pass 2 & 3: separable Gaussian blur (`mask -> temp -> blurred`).
        if self.blur_texels > 0.0
            && let Some(blur_pl) = mask_pl.blur_pipeline.as_ref()
        {
            for (label, target_view, bg) in [
                (
                    "iletki-3d ground shadow blur H",
                    &tex.temp_view,
                    &tex.blur_h_bg,
                ),
                (
                    "iletki-3d ground shadow blur V",
                    &tex.blurred_view,
                    &tex.blur_v_bg,
                ),
            ] {
                let gpu_timer = crate::trace::PassTimer::new(label);
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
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
                pass.set_pipeline(blur_pl);
                pass.set_bind_group(0, bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        self.cached_key = self.prepared_key;
        self.needs_rebuild = false;
    }

    /// Draws the alpha-blended ground shadow quad in [`iletki_core::DrawPhase::Transparent`].
    pub(crate) fn paint<W>(&self, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        if !self.has_casters {
            return;
        }
        let Some(qp) = self.quad_pipelines.as_ref() else {
            return;
        };
        let Some(view) = self.views.get(&ctx.viewport_id).filter(|v| v.active) else {
            return;
        };
        let Some(bg) = view.bind_group.as_ref() else {
            return;
        };
        let Some(pipeline) = (if ctx.selection_id_attachment() {
            qp.select_pipeline.as_ref()
        } else {
            qp.pipeline.as_ref()
        }) else {
            return;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, ctx.camera_bind_group, &[]);
        pass.set_bind_group(1, bg, &[]);
        pass.draw(0..6, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_sanitizes_hostile_inputs() {
        let cfg = GroundShadowConfig::new(f64::NAN)
            .up([0.0, 0.0, 0.0])
            .opacity(f32::INFINITY)
            .blur_texels(-5.0)
            .resolution(0)
            .sanitized();
        assert_eq!(cfg.up, [0.0, 0.0, 1.0]);
        assert_eq!(cfg.height, 0.0);
        assert_eq!(cfg.opacity, DEFAULT_OPACITY);
        assert_eq!(cfg.blur_texels, 0.0);
        assert_eq!(cfg.resolution, DEFAULT_RESOLUTION);

        let huge = GroundShadowConfig::new(125.5)
            .up([0.0, 2.0, 0.0])
            .opacity(99.0)
            .blur_texels(1000.0)
            .resolution(100_000)
            .sanitized();
        assert_eq!(huge.up, [0.0, 1.0, 0.0]);
        assert_eq!(huge.height, 125.5);
        assert_eq!(huge.opacity, 1.0);
        assert_eq!(huge.blur_texels, MAX_BLUR_TEXELS);
        assert_eq!(huge.resolution, MAX_RESOLUTION);
    }

    #[test]
    fn plane_basis_is_right_handed_and_orthonormal() {
        for up in [
            Vec3::Z,
            Vec3::Y,
            Vec3::X,
            Vec3::new(1.0, 2.0, 3.0).normalized().unwrap(),
            Vec3::new(0.0, 0.0, -1.0),
        ] {
            let (r, f, u) = plane_basis(up);
            assert!((r.length() - 1.0).abs() < 1e-12);
            assert!((f.length() - 1.0).abs() < 1e-12);
            assert!((u.length() - 1.0).abs() < 1e-12);
            assert!(r.dot(f).abs() < 1e-12);
            assert!(r.dot(u).abs() < 1e-12);
            assert!(f.dot(u).abs() < 1e-12);
            assert!((r.cross(f) - u).length() < 1e-12);
        }
    }

    #[test]
    fn mask_key_ignores_opacity_and_canonicalizes_negative_zero() {
        let a = GroundShadowConfig::new(-0.0).opacity(0.2).sanitized();
        let b = GroundShadowConfig::new(0.0).opacity(0.9).sanitized();
        assert_eq!(
            GroundMaskKey::new((7, 1), &a, VertexLayout::Separate, true),
            GroundMaskKey::new((7, 1), &b, VertexLayout::Separate, true),
        );
    }
}
