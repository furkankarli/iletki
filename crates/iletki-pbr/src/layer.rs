//! Camera-relative Reversed-Z PBR scene layer (`PbrScene3DLayer`) and `PbrPlugin`.

use crate::csm::{CascadeMatrices, ShadowAtlas, compute_cascades};
use crate::environment::PbrEnvironment;
use crate::material::{PbrMaterial, PbrMaterialId, PbrMaterialUniform, PbrTexture, PbrTextureId};
use crate::mesh::{PbrMesh, PbrVertex};
use bytemuck::{Pod, Zeroable};
use iletki_core::{Bounds3, DrawPhase, DrawPhaseMask, Frustum, Vec3, ViewportId};
use iletki_wgpu::wgpu::util::DeviceExt;
use iletki_wgpu::{
    CAMERA_WGSL, DEPTH_FORMAT, LayerRevision, PICK_ID_FORMAT, PaintCtx, PassHookCtx, PassHookMask,
    PassHookStage, PrepareCtx, SELECTION_ID_FORMAT, ViewportLayer, ViewportLifetime,
    ViewportPlugin, wgpu,
};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_MESH_ID: AtomicU64 = AtomicU64::new(1);

const SHADOW_WGSL: &str = r#"
struct ShadowCascadeUniform {
    light_vp: mat4x4<f32>,
};
struct PbrObjectUniforms {
    offset_rel: vec3<f32>,
    scale: f32,
};

@group(0) @binding(0)
var<uniform> cascade: ShadowCascadeUniform;
@group(1) @binding(0)
var<uniform> obj: PbrObjectUniforms;

@vertex
fn vs_shadow(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    let pos_rel = position * obj.scale + obj.offset_rel;
    return cascade.light_vp * vec4<f32>(pos_rel, 1.0);
}
"#;

/// Identifier of a PBR mesh stored inside [`PbrScene3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PbrMeshId {
    index: usize,
    generation: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct PbrEnvUniforms {
    light_vp_0: [[f32; 4]; 4],
    light_vp_1: [[f32; 4]; 4],
    light_vp_2: [[f32; 4]; 4],
    sun_to_light_and_intensity: [f32; 4],
    sun_color_and_ibl: [f32; 4],
    up_and_exposure: [f32; 4],
    cam_fwd_and_bias: [f32; 4],
    zenith_and_nbias: [f32; 4],
    horizon_and_sres: [f32; 4],
    ground_and_pad: [f32; 4],
    cascade_splits: [f32; 4],
    cascade_texels: [f32; 4],
    modes: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct PbrObjectUniforms {
    offset_rel: [f32; 3],
    scale: f32,
}

struct TextureEntry {
    pending: Option<PbrTexture>,
    view: Option<wgpu::TextureView>,
}

struct MaterialEntry {
    material: PbrMaterial,
    uniform_buf: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,
    dirty: bool,
}

struct MeshEntry {
    generation: u64,
    origin: Vec3,
    local_bounds: Bounds3,
    visible: bool,
    material: PbrMaterialId,
    pending: Option<Box<PbrMesh>>,
    vertex_buf: Option<wgpu::Buffer>,
    index_buf: Option<wgpu::Buffer>,
    pick_buf: Option<wgpu::Buffer>,
    vertex_count: u32,
    index_count: u32,
    has_picks: bool,
}

struct Pipelines {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    msaa_samples: u32,
    env_layout: wgpu::BindGroupLayout,
    mat_layout: wgpu::BindGroupLayout,
    obj_layout: wgpu::BindGroupLayout,
    shadow_cascade_layout: wgpu::BindGroupLayout,
    color_pipeline: wgpu::RenderPipeline,
    select_pipeline: Option<wgpu::RenderPipeline>,
    pick_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    color_shader: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    white_srgb_view: wgpu::TextureView,
    white_lin_view: wgpu::TextureView,
    flat_normal_view: wgpu::TextureView,
    dummy_shadow_view: wgpu::TextureView,
    mat_sampler: wgpu::Sampler,
    shadow_cmp_sampler: wgpu::Sampler,
}

fn create_solid_texture_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &'static str,
    rgba: [u8; 4],
    srgb: bool,
) -> wgpu::TextureView {
    let format = if srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

impl Pipelines {
    fn matches<W>(&self, ctx: &PrepareCtx<'_, W>) -> bool {
        self.color_format == ctx.color_format
            && self.depth_format == ctx.depth_format
            && self.msaa_samples == ctx.msaa_samples
    }

    fn build<W>(ctx: &PrepareCtx<'_, W>) -> Self {
        let device = ctx.device;
        let queue = ctx.queue;

        let env_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-pbr env layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<PbrEnvUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mat_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-pbr material layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<PbrMaterialUniform>() as u64),
                    },
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                tex_entry(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let obj_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-pbr object layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<PbrObjectUniforms>() as u64),
                },
                count: None,
            }],
        });

        let shadow_cascade_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iletki-pbr shadow cascade layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<[[f32; 4]; 4]>() as u64),
                    },
                    count: None,
                }],
            });

        let raw_wgsl = include_str!("shaders/pbr3d.wgsl");
        let adapted = if device.adapter_info().backend == wgpu::Backend::Gl {
            raw_wgsl.replace("@interpolate(flat)", "@interpolate(flat, either)")
        } else {
            raw_wgsl.to_owned()
        };
        let full_src = format!("{CAMERA_WGSL}\n{adapted}");
        let color_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-pbr shader"),
            source: wgpu::ShaderSource::Wgsl(full_src.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-pbr pipeline layout"),
            bind_group_layouts: &[
                Some(ctx.camera_bind_group_layout),
                Some(&env_layout),
                Some(&mat_layout),
                Some(&obj_layout),
            ],
            immediate_size: 0,
        });

        let color_pipeline = Self::create_color_pipeline(
            device,
            &pipeline_layout,
            &color_shader,
            ctx.color_format,
            ctx.depth_format,
            ctx.msaa_samples,
            false,
        );
        let pick_pipeline = Self::create_pick_pipeline(device, &pipeline_layout, &color_shader);

        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-pbr shadow shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_WGSL.into()),
        });
        let shadow_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-pbr shadow pipeline layout"),
            bind_group_layouts: &[Some(&shadow_cascade_layout), Some(&obj_layout)],
            immediate_size: 0,
        });
        const POS_ONLY: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iletki-pbr shadow pipeline"),
            layout: Some(&shadow_pl_layout),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<PbrVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &POS_ONLY,
                })],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let white_srgb_view =
            create_solid_texture_view(device, queue, "iletki-pbr white srgb", [255; 4], true);
        let white_lin_view =
            create_solid_texture_view(device, queue, "iletki-pbr white linear", [255; 4], false);
        let flat_normal_view = create_solid_texture_view(
            device,
            queue,
            "iletki-pbr flat normal",
            [128, 128, 255, 255],
            false,
        );
        let dummy_shadow = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iletki-pbr dummy shadow"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let dummy_shadow_view = dummy_shadow.create_view(&wgpu::TextureViewDescriptor::default());

        let mat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iletki-pbr material sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let shadow_cmp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iletki-pbr shadow cmp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        Self {
            color_format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa_samples: ctx.msaa_samples,
            env_layout,
            mat_layout,
            obj_layout,
            shadow_cascade_layout,
            color_pipeline,
            select_pipeline: None,
            pick_pipeline,
            shadow_pipeline,
            color_shader,
            pipeline_layout,
            white_srgb_view,
            white_lin_view,
            flat_normal_view,
            dummy_shadow_view,
            mat_sampler,
            shadow_cmp_sampler,
        }
    }

    fn ensure_select<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        if self.select_pipeline.is_none() {
            self.select_pipeline = Some(Self::create_color_pipeline(
                ctx.device,
                &self.pipeline_layout,
                &self.color_shader,
                ctx.color_format,
                ctx.depth_format,
                ctx.msaa_samples,
                true,
            ));
        }
    }

    fn create_color_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        msaa_samples: u32,
        with_select_mrt: bool,
    ) -> wgpu::RenderPipeline {
        const ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x4,
            3 => Float32x2,
            4 => Unorm8x4,
        ];
        let single = [Some(wgpu::ColorTargetState {
            format: color_format,
            blend: Some(wgpu::BlendState::REPLACE),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let mrt = [
            Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: SELECTION_ID_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::empty(),
            }),
        ];
        let targets: &[Option<wgpu::ColorTargetState>] =
            if with_select_mrt { &mrt } else { &single };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if with_select_mrt {
                "iletki-pbr color mrt pipeline"
            } else {
                "iletki-pbr color pipeline"
            }),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<PbrVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &ATTRS,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        })
    }

    fn create_pick_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
    ) -> wgpu::RenderPipeline {
        const POS_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
        const PICK_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![5 => Uint32x2];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iletki-pbr pick pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_pick"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<PbrVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &POS_ATTR,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<[u32; 2]>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &PICK_ATTR,
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_pick"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: PICK_ID_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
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
        })
    }
}

struct ObjectSlot {
    buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct PreparedMeshDraw {
    mesh_index: usize,
    material_index: usize,
    obj_slot: usize,
}

struct ViewState {
    id: ViewportId,
    picking: bool,
    lifetime: ViewportLifetime,
    env_buf: wgpu::Buffer,
    env_bg: Option<(u64, wgpu::BindGroup)>,
    shadow_atlas: Option<ShadowAtlas>,
    shadow_cascade_bufs: Option<[wgpu::Buffer; 3]>,
    shadow_cascade_bgs: Option<[wgpu::BindGroup; 3]>,
    shadow_draws: Vec<(usize, usize)>,
    draws: Vec<PreparedMeshDraw>,
    obj_slots: Vec<ObjectSlot>,
}

impl ViewState {
    fn new<W>(ctx: &PrepareCtx<'_, W>, picking: bool) -> Self {
        let env_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-pbr env uniform"),
            size: size_of::<PbrEnvUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            id: ctx.viewport_id,
            picking,
            lifetime: ctx.viewport_lifetime(),
            env_buf,
            env_bg: None,
            shadow_atlas: None,
            shadow_cascade_bufs: None,
            shadow_cascade_bgs: None,
            shadow_draws: Vec::new(),
            draws: Vec::new(),
            obj_slots: Vec::new(),
        }
    }

    fn ensure_obj_slot(
        &mut self,
        slot_idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        uniform: &PbrObjectUniforms,
    ) {
        while self.obj_slots.len() <= slot_idx {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-pbr object uniform"),
                size: size_of::<PbrObjectUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-pbr object bg"),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            self.obj_slots.push(ObjectSlot { buf, bg });
        }
        if let Some(slot) = self.obj_slots.get(slot_idx) {
            queue.write_buffer(&slot.buf, 0, bytemuck::bytes_of(uniform));
        }
    }
}

/// Camera-relative Reversed-Z PBR 3D scene layer implementing [`ViewportLayer`].
///
/// Features Metallic-Roughness Cook-Torrance GGX shading, optional RGBA8 PBR textures, procedural
/// HDR IBL presets, opt-in 3-cascade Directional Cascaded Shadow Maps (`PreScene` hook), AgX/ACES/
/// Khronos Neutral tone mapping, 6 section clip planes, and 64-bit GPU picking.
pub struct PbrScene3DLayer {
    layer_id: u16,
    revision: LayerRevision,
    environment: PbrEnvironment,
    shadow_gen_counter: u64,
    pipelines: Option<Pipelines>,
    textures: Vec<TextureEntry>,
    materials: Vec<MaterialEntry>,
    meshes: Vec<Option<MeshEntry>>,
    free_meshes: BinaryHeap<Reverse<usize>>,
    pending_meshes: usize,
    views: Vec<ViewState>,
}

impl std::fmt::Debug for PbrScene3DLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PbrScene3DLayer")
            .field("layer_id", &self.layer_id)
            .field("meshes", &self.meshes.len())
            .field("materials", &self.materials.len())
            .field("shadows", &self.environment.shadows.enabled)
            .finish()
    }
}

impl PbrScene3DLayer {
    /// Creates an empty PBR scene layer with identifier `layer_id` and default studio environment.
    #[must_use]
    pub fn new(layer_id: u16) -> Self {
        let default_mat = MaterialEntry {
            material: PbrMaterial::default(),
            uniform_buf: None,
            bind_group: None,
            dirty: true,
        };
        Self {
            layer_id,
            revision: LayerRevision::new(),
            environment: PbrEnvironment::default(),
            shadow_gen_counter: 1,
            pipelines: None,
            textures: Vec::new(),
            materials: vec![default_mat],
            meshes: Vec::new(),
            free_meshes: BinaryHeap::new(),
            pending_meshes: 0,
            views: Vec::new(),
        }
    }

    /// Registers a 2D RGBA8 [`PbrTexture`] and returns its [`PbrTextureId`].
    pub fn insert_texture(&mut self, texture: PbrTexture) -> PbrTextureId {
        let id = u32::try_from(self.textures.len()).unwrap_or(u32::MAX);
        self.textures.push(TextureEntry {
            pending: Some(texture),
            view: None,
        });
        self.revision.mark_static();
        PbrTextureId(id)
    }

    /// Registers a [`PbrMaterial`] and returns its [`PbrMaterialId`].
    pub fn insert_material(&mut self, material: PbrMaterial) -> PbrMaterialId {
        let id = u32::try_from(self.materials.len()).unwrap_or(u32::MAX);
        self.materials.push(MaterialEntry {
            material: material.sanitized(),
            uniform_buf: None,
            bind_group: None,
            dirty: true,
        });
        self.revision.mark_static();
        PbrMaterialId(id)
    }

    /// Updates an existing [`PbrMaterial`] in place without re-uploading mesh geometry.
    pub fn update_material(&mut self, id: PbrMaterialId, material: PbrMaterial) -> bool {
        if let Some(entry) = self.materials.get_mut(id.0 as usize) {
            entry.material = material.sanitized();
            entry.dirty = true;
            entry.bind_group = None;
            self.revision.mark_static();
            return true;
        }
        false
    }

    /// Inserts an `f64`-anchored [`PbrMesh`] and returns its [`PbrMeshId`].
    pub fn insert_mesh(&mut self, mesh: PbrMesh) -> PbrMeshId {
        self.revision.mark_static();
        self.pending_meshes = self.pending_meshes.saturating_add(1);
        let generation = NEXT_MESH_ID.fetch_add(1, Ordering::Relaxed);
        let origin = mesh.origin;
        let local_bounds = mesh.local_bounds;
        let material = mesh.material;
        let has_picks = !mesh.pick_ids.is_empty();
        let entry = MeshEntry {
            generation,
            origin,
            local_bounds,
            visible: true,
            material,
            pending: Some(Box::new(mesh)),
            vertex_buf: None,
            index_buf: None,
            pick_buf: None,
            vertex_count: 0,
            index_count: 0,
            has_picks,
        };
        let index = if let Some(Reverse(idx)) = self.free_meshes.pop()
            && let Some(slot @ None) = self.meshes.get_mut(idx)
        {
            *slot = Some(entry);
            idx
        } else {
            let idx = self.meshes.len();
            self.meshes.push(Some(entry));
            idx
        };
        PbrMeshId { index, generation }
    }

    /// Removes a PBR mesh and releases its GPU buffers.
    pub fn remove_mesh(&mut self, id: PbrMeshId) -> bool {
        if let Some(slot) = self.meshes.get_mut(id.index)
            && slot.as_ref().is_some_and(|m| m.generation == id.generation)
        {
            if let Some(removed) = slot.take()
                && removed.pending.is_some()
            {
                self.pending_meshes = self.pending_meshes.saturating_sub(1);
            }
            self.free_meshes.push(Reverse(id.index));
            self.revision.mark_static();
            return true;
        }
        false
    }

    /// Toggles visibility of a PBR mesh.
    pub fn set_visible(&mut self, id: PbrMeshId, visible: bool) {
        if let Some(m) = self.mesh_mut(id)
            && m.visible != visible
        {
            m.visible = visible;
            self.revision.mark_static();
        }
    }

    /// Updates a PBR mesh's `f64` world origin without re-uploading vertices.
    pub fn set_origin(&mut self, id: PbrMeshId, origin: Vec3) {
        if origin.is_finite()
            && let Some(m) = self.mesh_mut(id)
        {
            m.origin = origin;
            self.revision.mark_static();
        }
    }

    /// Updates a live PBR mesh's assigned [`PbrMaterialId`].
    pub fn set_mesh_material(&mut self, id: PbrMeshId, material: PbrMaterialId) {
        if let Some(m) = self.mesh_mut(id)
            && m.material != material
        {
            m.material = material;
            self.revision.mark_static();
        }
    }

    /// Sets the active [`PbrEnvironment`] (sun light, IBL preset, exposure, tone map, CSM shadows).
    pub fn set_environment(&mut self, env: PbrEnvironment) {
        let clean = env.sanitized();
        if self.environment == clean {
            return;
        }
        if !clean.shadows.enabled {
            for v in &mut self.views {
                if v.shadow_atlas.is_some() {
                    v.shadow_atlas = None;
                    v.shadow_cascade_bufs = None;
                    v.shadow_cascade_bgs = None;
                    v.env_bg = None;
                }
            }
        }
        self.environment = clean;
        self.revision.mark_static();
    }

    /// Returns the active [`PbrEnvironment`].
    #[must_use]
    pub const fn environment(&self) -> PbrEnvironment {
        self.environment
    }

    /// Conservative `f64` world-space bounding box of all currently visible PBR meshes.
    #[must_use]
    pub fn world_bounds(&self) -> Bounds3 {
        let mut bounds = Bounds3::EMPTY;
        for m in self.meshes.iter().flatten() {
            if m.visible && m.origin.is_finite() && !m.local_bounds.is_empty() {
                bounds.include(m.origin + m.local_bounds.min);
                bounds.include(m.origin + m.local_bounds.max);
            }
        }
        bounds
    }

    fn mesh_mut(&mut self, id: PbrMeshId) -> Option<&mut MeshEntry> {
        self.meshes
            .get_mut(id.index)?
            .as_mut()
            .filter(|m| m.generation == id.generation)
    }

    fn prune_closed_viewports(&mut self) {
        self.views.retain(|v| v.lifetime.is_alive());
    }

    fn ensure_pipelines<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        if self.pipelines.as_ref().is_some_and(|p| p.matches(ctx)) {
            if ctx.selection_id_attachment()
                && let Some(p) = self.pipelines.as_mut()
            {
                p.ensure_select(ctx);
            }
            return;
        }
        self.views.clear();
        for mat in &mut self.materials {
            mat.bind_group = None;
            mat.dirty = true;
        }
        let mut built = Pipelines::build(ctx);
        if ctx.selection_id_attachment() {
            built.ensure_select(ctx);
        }
        self.pipelines = Some(built);
    }

    fn upload_textures_and_materials(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        for entry in &mut self.textures {
            if let Some(tex) = entry.pending.take() {
                let format = if tex.srgb {
                    wgpu::TextureFormat::Rgba8UnormSrgb
                } else {
                    wgpu::TextureFormat::Rgba8Unorm
                };
                let gpu_tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("iletki-pbr material texture"),
                    size: wgpu::Extent3d {
                        width: tex.width,
                        height: tex.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &gpu_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &tex.rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(tex.width.saturating_mul(4)),
                        rows_per_image: Some(tex.height),
                    },
                    wgpu::Extent3d {
                        width: tex.width,
                        height: tex.height,
                        depth_or_array_layers: 1,
                    },
                );
                entry.view = Some(gpu_tex.create_view(&wgpu::TextureViewDescriptor::default()));
            }
        }

        let Some(p) = &self.pipelines else {
            return;
        };
        let textures = &self.textures;
        fn resolve_tex<'a>(
            textures: &'a [TextureEntry],
            opt: Option<PbrTextureId>,
            fallback: &'a wgpu::TextureView,
        ) -> &'a wgpu::TextureView {
            opt.and_then(|id| textures.get(id.0 as usize))
                .and_then(|t| t.view.as_ref())
                .unwrap_or(fallback)
        }
        for entry in &mut self.materials {
            if entry.uniform_buf.is_none() {
                entry.uniform_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("iletki-pbr material uniform"),
                    size: size_of::<PbrMaterialUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                entry.dirty = true;
            }
            if entry.dirty
                && let Some(buf) = &entry.uniform_buf
            {
                let u = entry.material.to_gpu_uniform();
                queue.write_buffer(buf, 0, bytemuck::bytes_of(&u));
                entry.dirty = false;
            }
            if entry.bind_group.is_none()
                && let Some(buf) = &entry.uniform_buf
            {
                let base_v =
                    resolve_tex(textures, entry.material.base_color_tex, &p.white_srgb_view);
                let mr_v = resolve_tex(
                    textures,
                    entry.material.metallic_roughness_tex,
                    &p.white_lin_view,
                );
                let norm_v = resolve_tex(textures, entry.material.normal_tex, &p.flat_normal_view);
                let occ_v = resolve_tex(textures, entry.material.occlusion_tex, &p.white_lin_view);
                let emis_v = resolve_tex(textures, entry.material.emissive_tex, &p.white_srgb_view);
                entry.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("iletki-pbr material bg"),
                    layout: &p.mat_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(base_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(mr_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(norm_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(occ_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(emis_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::Sampler(&p.mat_sampler),
                        },
                    ],
                }));
            }
        }
    }
}

impl<W> ViewportLayer<W> for PbrScene3DLayer {
    fn id(&self) -> u16 {
        self.layer_id
    }

    fn phases(&self) -> DrawPhaseMask {
        DrawPhaseMask::OPAQUE.union(DrawPhaseMask::PICKING)
    }

    fn revision(&self) -> LayerRevision {
        self.revision
    }

    fn pass_hooks(&self, viewport_id: ViewportId) -> PassHookMask {
        if self.environment.shadows.enabled
            && self.views.iter().any(|v| {
                v.id == viewport_id
                    && !v.picking
                    && v.shadow_atlas.is_some()
                    && !v.shadow_draws.is_empty()
            })
        {
            PassHookMask::PRE_SCENE
        } else {
            PassHookMask::NONE
        }
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, W>) -> bool {
        self.prune_closed_viewports();
        self.ensure_pipelines(ctx);
        self.upload_textures_and_materials(ctx.device, ctx.queue);

        let mut pending = false;
        if self.pending_meshes > 0 {
            for entry in &mut self.meshes {
                let Some(mesh_entry) = entry.as_mut() else {
                    continue;
                };
                let Some(mesh) = &mesh_entry.pending else {
                    continue;
                };
                let bytes = mesh
                    .vertices
                    .len()
                    .saturating_mul(size_of::<PbrVertex>())
                    .saturating_add(mesh.indices.len().saturating_mul(size_of::<u32>()))
                    .saturating_add(mesh.pick_ids.len().saturating_mul(size_of::<[u32; 2]>()));
                if !ctx.uploads.reserve(bytes) {
                    pending = true;
                    continue;
                }
                if let Some(mesh) = mesh_entry.pending.take() {
                    self.pending_meshes = self.pending_meshes.saturating_sub(1);
                    self.revision.mark_static();
                    if mesh.vertices.is_empty() {
                        mesh_entry.vertex_buf = None;
                        mesh_entry.index_buf = None;
                        mesh_entry.pick_buf = None;
                        mesh_entry.vertex_count = 0;
                        mesh_entry.index_count = 0;
                        mesh_entry.has_picks = false;
                    } else {
                        mesh_entry.vertex_count = u32::try_from(mesh.vertices.len()).unwrap_or(0);
                        mesh_entry.vertex_buf = Some(ctx.device.create_buffer_init(
                            &wgpu::util::BufferInitDescriptor {
                                label: Some("iletki-pbr vertex buffer"),
                                contents: bytemuck::cast_slice(&mesh.vertices),
                                usage: wgpu::BufferUsages::VERTEX,
                            },
                        ));
                        if !mesh.indices.is_empty() {
                            mesh_entry.index_count = u32::try_from(mesh.indices.len()).unwrap_or(0);
                            mesh_entry.index_buf = Some(ctx.device.create_buffer_init(
                                &wgpu::util::BufferInitDescriptor {
                                    label: Some("iletki-pbr index buffer"),
                                    contents: bytemuck::cast_slice(&mesh.indices),
                                    usage: wgpu::BufferUsages::INDEX,
                                },
                            ));
                        } else {
                            mesh_entry.index_count = 0;
                            mesh_entry.index_buf = None;
                        }
                        mesh_entry.has_picks =
                            mesh.pick_ids.len() == mesh.vertices.len() && !mesh.pick_ids.is_empty();
                        mesh_entry.pick_buf = mesh_entry.has_picks.then(|| {
                            ctx.device
                                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                    label: Some("iletki-pbr pick buffer"),
                                    contents: bytemuck::cast_slice(&mesh.pick_ids),
                                    usage: wgpu::BufferUsages::VERTEX,
                                })
                        });
                    }
                    ctx.uploads.finish_upload();
                }
            }
        }

        let scene_bounds = self.world_bounds();
        let Some(p) = self.pipelines.as_ref() else {
            return pending;
        };
        let picking = ctx.picking_rect_px().is_some();
        let view_idx = self
            .views
            .iter()
            .position(|v| v.id == ctx.viewport_id && v.picking == picking)
            .unwrap_or_else(|| {
                let idx = self.views.len();
                self.views.push(ViewState::new(ctx, picking));
                idx
            });

        let cam_pos = ctx.camera.position_3d();
        let cam_fwd = ctx.camera.forward_3d().normalized().unwrap_or(-Vec3::Z);
        let vp = ctx.camera.view_proj_relative(ctx.logical_size);
        let frustum = Frustum::from_view_proj_reverse_z(vp);
        let env_cfg = self.environment;
        let shadows_active = !picking && env_cfg.shadows.enabled;

        let cascades = if shadows_active {
            compute_cascades(
                ctx.camera,
                ctx.logical_size,
                env_cfg.sun.direction,
                scene_bounds,
                env_cfg.shadows,
            )
        } else {
            CascadeMatrices::default()
        };

        let to_sun = (-env_cfg.sun.direction)
            .normalized()
            .unwrap_or(Vec3::Z)
            .to_f32();
        let (zenith, horizon, ground) = env_cfg.preset.colors();
        let env_uniform = PbrEnvUniforms {
            light_vp_0: cascades.light_vp[0],
            light_vp_1: cascades.light_vp[1],
            light_vp_2: cascades.light_vp[2],
            sun_to_light_and_intensity: [to_sun[0], to_sun[1], to_sun[2], env_cfg.sun.intensity],
            sun_color_and_ibl: [
                env_cfg.sun.color[0],
                env_cfg.sun.color[1],
                env_cfg.sun.color[2],
                env_cfg.ibl_intensity,
            ],
            up_and_exposure: [
                env_cfg.up_axis.x as f32,
                env_cfg.up_axis.y as f32,
                env_cfg.up_axis.z as f32,
                env_cfg.exposure,
            ],
            cam_fwd_and_bias: [
                cam_fwd.x as f32,
                cam_fwd.y as f32,
                cam_fwd.z as f32,
                env_cfg.shadows.depth_bias,
            ],
            zenith_and_nbias: [zenith[0], zenith[1], zenith[2], env_cfg.shadows.normal_bias],
            horizon_and_sres: [
                horizon[0],
                horizon[1],
                horizon[2],
                env_cfg.shadows.resolution as f32,
            ],
            ground_and_pad: [ground[0], ground[1], ground[2], 0.0],
            cascade_splits: [
                cascades.splits[0],
                cascades.splits[1],
                cascades.splits[2],
                0.0,
            ],
            cascade_texels: [
                cascades.texel_world_sizes[0],
                cascades.texel_world_sizes[1],
                cascades.texel_world_sizes[2],
                0.0,
            ],
            modes: [
                env_cfg.tone_map.as_u32(),
                env_cfg.preset.style_id(),
                u32::from(shadows_active),
                0,
            ],
        };

        // Collect all visible meshes and their camera-relative object uniforms.
        let mut obj_uniforms: Vec<PbrObjectUniforms> = Vec::new();
        let mut draws: Vec<PreparedMeshDraw> = Vec::new();
        let mut shadow_draws: Vec<(usize, usize)> = Vec::new();

        for (mesh_index, entry) in self.meshes.iter().enumerate() {
            let Some(m) = entry else { continue };
            if !m.visible || m.vertex_buf.is_none() || m.vertex_count == 0 {
                continue;
            }
            if picking && !m.has_picks {
                continue;
            }
            let world_b =
                Bounds3::from_corners(m.origin + m.local_bounds.min, m.origin + m.local_bounds.max);
            let in_frustum =
                world_b.is_empty() || frustum.intersects_bounds_world(world_b, cam_pos);
            if !in_frustum && !shadows_active {
                continue;
            }
            let slot = obj_uniforms.len();
            obj_uniforms.push(PbrObjectUniforms {
                offset_rel: (m.origin - cam_pos).to_f32(),
                scale: 1.0,
            });
            if shadows_active {
                shadow_draws.push((mesh_index, slot));
            }
            if in_frustum {
                let mat_idx = (m.material.0 as usize).min(self.materials.len().saturating_sub(1));
                draws.push(PreparedMeshDraw {
                    mesh_index,
                    material_index: mat_idx,
                    obj_slot: slot,
                });
            }
        }

        if let Some(view) = self.views.get_mut(view_idx) {
            ctx.queue
                .write_buffer(&view.env_buf, 0, bytemuck::bytes_of(&env_uniform));
            if shadows_active {
                let need_atlas = view
                    .shadow_atlas
                    .as_ref()
                    .is_none_or(|a| a.resolution != env_cfg.shadows.resolution);
                if need_atlas {
                    self.shadow_gen_counter = self.shadow_gen_counter.wrapping_add(1);
                    view.shadow_atlas = Some(ShadowAtlas::new(
                        ctx.device,
                        env_cfg.shadows.resolution,
                        self.shadow_gen_counter,
                    ));
                    view.env_bg = None;
                }
                if view.shadow_cascade_bufs.is_none() {
                    let make_buf = || {
                        ctx.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("iletki-pbr shadow cascade uniform"),
                            size: size_of::<[[f32; 4]; 4]>() as u64,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        })
                    };
                    let bufs = [make_buf(), make_buf(), make_buf()];
                    let make_bg = |buf: &wgpu::Buffer| {
                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("iletki-pbr shadow cascade bg"),
                            layout: &p.shadow_cascade_layout,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: buf.as_entire_binding(),
                            }],
                        })
                    };
                    let bgs = [make_bg(&bufs[0]), make_bg(&bufs[1]), make_bg(&bufs[2])];
                    view.shadow_cascade_bufs = Some(bufs);
                    view.shadow_cascade_bgs = Some(bgs);
                }
                if let Some(bufs) = &view.shadow_cascade_bufs {
                    for (buf, mat) in bufs.iter().zip(&cascades.light_vp) {
                        ctx.queue.write_buffer(buf, 0, bytemuck::bytes_of(mat));
                    }
                }
            } else if view.shadow_atlas.is_some() {
                view.shadow_atlas = None;
                view.shadow_cascade_bufs = None;
                view.shadow_cascade_bgs = None;
                view.env_bg = None;
            }

            let target_shadow_gen = view.shadow_atlas.as_ref().map_or(0, |a| a.generation);
            let need_env_bg = view
                .env_bg
                .as_ref()
                .is_none_or(|(g, _)| *g != target_shadow_gen);
            if need_env_bg {
                let shadow_view = view
                    .shadow_atlas
                    .as_ref()
                    .map_or(&p.dummy_shadow_view, |a| &a.view);
                let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("iletki-pbr env bg"),
                    layout: &p.env_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: view.env_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(shadow_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&p.shadow_cmp_sampler),
                        },
                    ],
                });
                view.env_bg = Some((target_shadow_gen, bg));
            }

            for (slot_idx, u) in obj_uniforms.iter().enumerate() {
                view.ensure_obj_slot(slot_idx, ctx.device, ctx.queue, &p.obj_layout, u);
            }
            view.draws = draws;
            view.shadow_draws = shadow_draws;
        }
        pending
    }

    fn encode_pass_hook(
        &mut self,
        stage: PassHookStage,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
    ) {
        if stage != PassHookStage::PreScene || !self.environment.shadows.enabled {
            return;
        }
        let Some(p) = &self.pipelines else {
            return;
        };
        let Some(view) = self
            .views
            .iter()
            .find(|v| v.id == ctx.viewport_id && !v.picking)
        else {
            return;
        };
        let (Some(atlas), Some(cascade_bgs)) = (&view.shadow_atlas, &view.shadow_cascade_bgs)
        else {
            return;
        };
        if view.shadow_draws.is_empty() {
            return;
        }

        let res = atlas.resolution;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iletki-pbr csm shadow pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &atlas.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&p.shadow_pipeline);

        for (ci, cascade_bg) in cascade_bgs.iter().enumerate() {
            let x0 = (ci as u32).saturating_mul(res);
            pass.set_viewport(x0 as f32, 0.0, res as f32, res as f32, 0.0, 1.0);
            pass.set_scissor_rect(x0, 0, res, res);
            pass.set_bind_group(0, cascade_bg, &[]);
            for &(mesh_idx, obj_slot) in &view.shadow_draws {
                let Some(Some(mesh)) = self.meshes.get(mesh_idx) else {
                    continue;
                };
                let Some(vbuf) = &mesh.vertex_buf else {
                    continue;
                };
                let Some(slot) = view.obj_slots.get(obj_slot) else {
                    continue;
                };
                pass.set_bind_group(1, &slot.bg, &[]);
                pass.set_vertex_buffer(0, vbuf.slice(..));
                if let Some(ibuf) = &mesh.index_buf {
                    pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                } else {
                    pass.draw(0..mesh.vertex_count, 0..1);
                }
            }
        }
    }

    fn paint(&self, phase: DrawPhase, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        let Some(p) = &self.pipelines else {
            return;
        };
        let picking = phase == DrawPhase::Picking;
        if phase != DrawPhase::Opaque && !picking {
            return;
        }
        let Some(view) = self
            .views
            .iter()
            .find(|v| v.id == ctx.viewport_id && v.picking == picking)
        else {
            return;
        };
        if view.draws.is_empty() {
            return;
        }
        let Some((_, env_bg)) = &view.env_bg else {
            return;
        };
        let pipeline = if picking {
            &p.pick_pipeline
        } else if ctx.selection_id_attachment() {
            let Some(sel) = &p.select_pipeline else {
                return;
            };
            sel
        } else {
            &p.color_pipeline
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, env_bg, &[]);

        let mut active_mat: Option<usize> = None;
        for draw in &view.draws {
            let Some(Some(mesh)) = self.meshes.get(draw.mesh_index) else {
                continue;
            };
            let Some(vbuf) = &mesh.vertex_buf else {
                continue;
            };
            let Some(obj_slot) = view.obj_slots.get(draw.obj_slot) else {
                continue;
            };
            if active_mat != Some(draw.material_index) {
                let Some(mat_bg) = self
                    .materials
                    .get(draw.material_index)
                    .and_then(|m| m.bind_group.as_ref())
                else {
                    continue;
                };
                pass.set_bind_group(2, mat_bg, &[]);
                active_mat = Some(draw.material_index);
            }
            pass.set_bind_group(3, &obj_slot.bg, &[]);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            if picking {
                let Some(pk_buf) = &mesh.pick_buf else {
                    continue;
                };
                pass.set_vertex_buffer(1, pk_buf.slice(..));
            }
            if let Some(ibuf) = &mesh.index_buf {
                pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            } else {
                pass.draw(0..mesh.vertex_count, 0..1);
            }
        }
    }
}

/// First-party [`ViewportPlugin`] wrapper for [`PbrScene3DLayer`].
#[derive(Debug)]
pub struct PbrPlugin {
    layer: PbrScene3DLayer,
}

impl PbrPlugin {
    /// Wraps `layer` as a [`ViewportPlugin`] for [`iletki_wgpu::ViewportBuilder::with_plugin`].
    #[must_use]
    pub const fn new(layer: PbrScene3DLayer) -> Self {
        Self { layer }
    }

    /// Returns a shared reference to the inner [`PbrScene3DLayer`].
    #[must_use]
    pub const fn layer(&self) -> &PbrScene3DLayer {
        &self.layer
    }

    /// Returns a mutable reference to the inner [`PbrScene3DLayer`].
    #[must_use]
    pub fn layer_mut(&mut self) -> &mut PbrScene3DLayer {
        &mut self.layer
    }
}

impl<W> ViewportPlugin<W> for PbrPlugin {
    fn id(&self) -> &'static str {
        "iletki-pbr.scene"
    }

    fn layer(&self) -> Option<&dyn ViewportLayer<W>> {
        Some(&self.layer)
    }

    fn layer_mut(&mut self) -> Option<&mut dyn ViewportLayer<W>> {
        Some(&mut self.layer)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}
