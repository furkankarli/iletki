//! Decoupled 3D shading pipeline registry for [`crate::Scene3DLayer`].
//!
//! Isolates GPU shader compilation, render-pipeline variants (smooth, provoking-vertex flat,
//! unclipped, raster/sampled section AA, repeated instancing, MRT color-frame selection, and
//! persistent [`crate::Material3D`] shading), and depth-format adaptation (`Depth32Float` vs.
//! `Depth32FloatStencil8`) from scene geometry storage and culling.

use crate::face_batch::{self, CullFacePipelines, PageBuilder, VertexLayout};
use crate::material;
use crate::provoking::{self, FlatSupport};
use crate::scene::ObjectUniforms;
use crate::section::SectionAa;
use crate::storage_batch;
use iletki_wgpu::wgpu;
use iletki_wgpu::wgpu::util::DeviceExt;
use iletki_wgpu::{
    CAMERA_WGSL, DEPTH_FORMAT, OUTLINE_MASK_FORMAT, PICK_ID_FORMAT, PrepareCtx, SELECTION_ID_FORMAT,
};

#[derive(Default)]
pub(crate) struct ColorPipelines {
    pub(crate) faces: Option<wgpu::RenderPipeline>,
    pub(crate) edges: Option<wgpu::RenderPipeline>,
}

impl ColorPipelines {
    fn both(faces: wgpu::RenderPipeline, edges: wgpu::RenderPipeline) -> Self {
        Self {
            faces: Some(faces),
            edges: Some(edges),
        }
    }
}

/// Per-frame set of shading pipeline variants demanded by [`crate::Scene3DLayer`].
///
/// Only the shader modules and render pipelines flagged here are compiled; already-compiled
/// variants stay cached across viewports until the pipeline key changes.
#[derive(Clone, Copy, Default)]
pub(crate) struct PipelineDemand {
    pub(crate) has_clip_planes: bool,
    pub(crate) antialiased_section: bool,
    pub(crate) picking: bool,
    pub(crate) use_select: bool,
    pub(crate) has_selection: bool,
    pub(crate) has_clip_exempt: bool,
    pub(crate) need_color_faces: bool,
    pub(crate) need_color_edges: bool,
    pub(crate) need_non_cull_faces: bool,
    pub(crate) need_cull_faces: bool,
    pub(crate) has_smooth_faces: bool,
    pub(crate) has_flat_faces: bool,
    pub(crate) need_direct_faces: bool,
    pub(crate) need_direct_edges: bool,
    pub(crate) need_direct_pick: bool,
    /// Direct chunks with a single pick id need the position-only object pick pipelines.
    pub(crate) need_direct_object_pick: bool,
    /// Single-colour direct chunks exist: build the uniform-colour sibling pipelines.
    pub(crate) need_uniform_color_faces: bool,
    pub(crate) need_packed_faces: bool,
    pub(crate) need_packed_edges: bool,
    pub(crate) need_packed_pick: bool,
    pub(crate) need_storage_faces: bool,
    pub(crate) need_storage_edges: bool,
    pub(crate) need_storage_pick: bool,
    pub(crate) need_repeated_faces: bool,
    pub(crate) need_repeated_edges: bool,
    pub(crate) need_repeated_mask: bool,
}

pub(crate) struct FaceShadingSet {
    pub(crate) base: wgpu::RenderPipeline,
    pub(crate) unclipped: wgpu::RenderPipeline,
    pub(crate) unclipped_cull: wgpu::RenderPipeline,
    pub(crate) flat_base: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) section: Option<wgpu::RenderPipeline>,
    pub(crate) flat_section: Option<wgpu::RenderPipeline>,
}

impl FaceShadingSet {
    pub(crate) fn select(
        &self,
        has_clip_planes: bool,
        antialiased_section: bool,
        backface_cull: bool,
    ) -> (&wgpu::RenderPipeline, Option<&wgpu::RenderPipeline>) {
        if !has_clip_planes {
            if backface_cull {
                (&self.unclipped_cull, self.flat_unclipped_cull.as_ref())
            } else {
                (&self.unclipped, self.flat_unclipped.as_ref())
            }
        } else {
            let smooth = self
                .section
                .as_ref()
                .filter(|_| antialiased_section)
                .unwrap_or(&self.base);
            let flat = self
                .flat_section
                .as_ref()
                .filter(|_| antialiased_section)
                .or(self.flat_base.as_ref());
            (smooth, flat)
        }
    }
}

#[derive(Default)]
pub(crate) struct SectionPipelines {
    pub(crate) lit: Option<wgpu::RenderPipeline>,
    pub(crate) lit_flat: Option<wgpu::RenderPipeline>,
    pub(crate) edge: Option<wgpu::RenderPipeline>,
    pub(crate) multisampled_mask: Option<wgpu::RenderPipeline>,
}

#[derive(Default)]
pub(crate) struct SectionSelectPipelines {
    pub(crate) lit: Option<wgpu::RenderPipeline>,
    pub(crate) lit_flat: Option<wgpu::RenderPipeline>,
    pub(crate) edge: Option<wgpu::RenderPipeline>,
}

pub(crate) struct RepeatedPipelines {
    pub(crate) base: ColorPipelines,
    pub(crate) unclipped: ColorPipelines,
    pub(crate) unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) flat_base: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) section: Option<ColorPipelines>,
    pub(crate) flat_section: Option<wgpu::RenderPipeline>,
    pub(crate) slots: wgpu::Buffer,
    pub(crate) mask: Option<wgpu::RenderPipeline>,
    pub(crate) multisampled_mask: Option<wgpu::RenderPipeline>,
    pub(crate) section_mask: Option<wgpu::RenderPipeline>,
    pub(crate) pick_vert: Option<wgpu::RenderPipeline>,
    pub(crate) pick_vert_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) pick_inst: Option<wgpu::RenderPipeline>,
    pub(crate) pick_inst_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) pick_composed: Option<wgpu::RenderPipeline>,
    pub(crate) pick_composed_unclipped: Option<wgpu::RenderPipeline>,
}

#[derive(Default)]
pub(crate) struct RepeatedSelectPipelines {
    pub(crate) base: ColorPipelines,
    pub(crate) unclipped: ColorPipelines,
    pub(crate) unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) flat_base: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) section: Option<ColorPipelines>,
    pub(crate) flat_section: Option<wgpu::RenderPipeline>,
}

pub(crate) struct PackedPipelines {
    pub(crate) layout: wgpu::BindGroupLayout,
    pub(crate) storage: bool,
    pub(crate) pick_supported: bool,
    pub(crate) section_aa: Option<SectionAa>,
    pub(crate) base: ColorPipelines,
    pub(crate) unclipped: ColorPipelines,
    pub(crate) unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) flat_base: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) section: Option<ColorPipelines>,
    pub(crate) flat_section: Option<wgpu::RenderPipeline>,
    pub(crate) pipeline_layout: wgpu::PipelineLayout,
    source_wgsl: Option<String>,
    flat_source_wgsl: Option<String>,
    pub(crate) shader: Option<wgpu::ShaderModule>,
    pub(crate) flat_shader: Option<wgpu::ShaderModule>,
    pub(crate) section_shader: Option<wgpu::ShaderModule>,
    pub(crate) flat_section_shader: Option<wgpu::ShaderModule>,
    pub(crate) repeated: Option<RepeatedPipelines>,
    pub(crate) pick: Option<wgpu::RenderPipeline>,
    pub(crate) pick_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) mask: Option<wgpu::RenderPipeline>,
    pub(crate) multisampled_mask: Option<wgpu::RenderPipeline>,
    pub(crate) section_mask: Option<wgpu::RenderPipeline>,
}

pub(crate) struct StorageSelectPipelines {
    pub(crate) section_aa: Option<SectionAa>,
    pub(crate) base: ColorPipelines,
    pub(crate) unclipped: ColorPipelines,
    pub(crate) unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) flat_base: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) section: Option<ColorPipelines>,
    pub(crate) flat_section: Option<wgpu::RenderPipeline>,
    source_wgsl: Option<String>,
    flat_source_wgsl: Option<String>,
    pub(crate) shader: Option<wgpu::ShaderModule>,
    pub(crate) flat_shader: Option<wgpu::ShaderModule>,
    pub(crate) section_shader: Option<wgpu::ShaderModule>,
    pub(crate) flat_section_shader: Option<wgpu::ShaderModule>,
    pub(crate) repeated: Option<RepeatedSelectPipelines>,
}

pub(crate) struct SelectPipelines {
    base_wgsl: Option<String>,
    flat_wgsl: Option<String>,
    direct_shader: Option<wgpu::ShaderModule>,
    direct_flat_shader: Option<wgpu::ShaderModule>,
    direct_section_shader: Option<wgpu::ShaderModule>,
    direct_flat_section_shader: Option<wgpu::ShaderModule>,
    pub(crate) lit: Option<wgpu::RenderPipeline>,
    pub(crate) lit_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) lit_unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) lit_flat: Option<wgpu::RenderPipeline>,
    pub(crate) lit_flat_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) lit_flat_unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) edge: Option<wgpu::RenderPipeline>,
    pub(crate) edge_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) section: Option<SectionSelectPipelines>,
    pub(crate) storage: Option<StorageSelectPipelines>,
}

/// Lazily compiled persistent-material storage pipelines (`@group(1) @binding(3)` SSBO).
pub(crate) struct StorageMaterialPipelines {
    pub(crate) layout: wgpu::BindGroupLayout,
    pub(crate) pipeline_layout: wgpu::PipelineLayout,
    pub(crate) base: ColorPipelines,
    pub(crate) unclipped: ColorPipelines,
    pub(crate) unclipped_cull: wgpu::RenderPipeline,
    pub(crate) flat_base: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) section: Option<ColorPipelines>,
    pub(crate) flat_section: Option<wgpu::RenderPipeline>,
    shader: wgpu::ShaderModule,
    flat_shader: Option<wgpu::ShaderModule>,
    section_shader: Option<(SectionAa, wgpu::ShaderModule)>,
    flat_section_shader: Option<(SectionAa, wgpu::ShaderModule)>,
    pub(crate) repeated: Option<RepeatedSelectPipelines>,
    pub(crate) select: Option<StorageMaterialSelectPipelines>,
}

pub(crate) struct StorageMaterialSelectPipelines {
    pub(crate) base: ColorPipelines,
    pub(crate) unclipped: ColorPipelines,
    pub(crate) unclipped_cull: wgpu::RenderPipeline,
    pub(crate) flat_base: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) flat_unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) section: Option<ColorPipelines>,
    pub(crate) flat_section: Option<wgpu::RenderPipeline>,
    shader: wgpu::ShaderModule,
    flat_shader: Option<wgpu::ShaderModule>,
    section_shader: Option<(SectionAa, wgpu::ShaderModule)>,
    flat_section_shader: Option<(SectionAa, wgpu::ShaderModule)>,
    pub(crate) repeated: Option<RepeatedSelectPipelines>,
}

/// Lazily compiled shading pipelines for scenes with custom [`crate::Material3D`] records.
///
/// Never created while every chunk uses [`crate::MaterialId::DEFAULT`].
pub(crate) struct MaterialPipelines {
    pub(crate) direct_material_layout: wgpu::BindGroupLayout,
    direct_pipeline_layout: wgpu::PipelineLayout,
    pub(crate) direct: FaceShadingSet,
    pub(crate) direct_select: Option<FaceShadingSet>,
    pub(crate) storage: Option<StorageMaterialPipelines>,
}

/// Complete shading pipeline set cached for a `(color_format, depth_format, msaa, storage)` tuple.
///
/// Shader modules and render pipelines inside this set are compiled lazily per variant on first
/// demand via [`Self::ensure_for_demand`].
pub(crate) struct ScenePipelines {
    pub(crate) format: wgpu::TextureFormat,
    pub(crate) depth_format: wgpu::TextureFormat,
    pub(crate) msaa: u32,
    pub(crate) vertex_layout: VertexLayout,
    pub(crate) flat_support: Option<FlatSupport>,
    pub(crate) use_either: bool,
    pub(crate) section_aa: Option<SectionAa>,
    pub(crate) object_layout: wgpu::BindGroupLayout,
    /// `@group(3)` scene globals layout shared by every colour pipeline.
    pub(crate) globals_layout: wgpu::BindGroupLayout,
    /// Colour shaders read the lighting uniform (`false` compiles the fixed default lighting).
    pub(crate) custom_lighting: bool,
    /// Colour pipelines write depth (`false` for a [`iletki_wgpu::DrawOrder::Under`] layer).
    pub(crate) depth_write: bool,
    /// Face pipelines push faces back by their slope over this many pixels ([`face_bias`]).
    pub(crate) face_bias: u32,
    /// Depth role of the face pipelines ([`depth_prepass`]).
    pub(crate) depth_role: depth_prepass::Role,
    /// Device supports the vertex-stage storage bindings required by [`crate::wide_edges`].
    pub(crate) wide_edges_supported: bool,
    pub(crate) pipeline_layout: wgpu::PipelineLayout,
    /// Outline mask pipelines without clip tests (1×, 4×) for chunks sections never cut, built
    /// by [`Self::ensure_unclipped_mask`] only while such chunks exist with clip planes active.
    pub(crate) unclipped_mask: Option<(wgpu::RenderPipeline, Option<wgpu::RenderPipeline>)>,
    pub(crate) dynamic_uniforms: bool,
    base_wgsl: Option<String>,
    flat_wgsl: Option<String>,
    direct_shader: Option<wgpu::ShaderModule>,
    direct_flat_shader: Option<wgpu::ShaderModule>,
    direct_section_shader: Option<wgpu::ShaderModule>,
    direct_flat_section_shader: Option<wgpu::ShaderModule>,
    pub(crate) lit: Option<wgpu::RenderPipeline>,
    pub(crate) lit_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) lit_unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) lit_flat: Option<wgpu::RenderPipeline>,
    pub(crate) lit_flat_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) lit_flat_unclipped_cull: Option<wgpu::RenderPipeline>,
    pub(crate) packed: Option<PackedPipelines>,
    pub(crate) storage: Option<PackedPipelines>,
    pub(crate) select: Option<SelectPipelines>,
    pub(crate) materials: Option<MaterialPipelines>,
    pub(crate) section: Option<SectionPipelines>,
    pub(crate) edge: Option<wgpu::RenderPipeline>,
    pub(crate) edge_unclipped: Option<wgpu::RenderPipeline>,
    pub(crate) mask: Option<wgpu::RenderPipeline>,
    pub(crate) multisampled_mask: Option<wgpu::RenderPipeline>,
    pub(crate) pick: Option<wgpu::RenderPipeline>,
    pub(crate) pick_unclipped: Option<wgpu::RenderPipeline>,
    /// Position-only direct pick pipelines that read a chunk's single pick id from its object
    /// uniforms (built only once such a chunk exists).
    pub(crate) pick_object: Option<wgpu::RenderPipeline>,
    pub(crate) pick_object_unclipped: Option<wgpu::RenderPipeline>,
    /// Lazy sibling with [`VertexLayout::SeparateUniformColor`] direct pipelines
    /// (lit, select and section families), built once a uniform-colour direct chunk exists.
    pub(crate) uniform_color: Option<Box<ScenePipelines>>,
}

fn color_select_pipeline<W>(
    ctx: &PrepareCtx<'_, W>,
    shader: &wgpu::ShaderModule,
    vertex: &str,
    fragment: &str,
    layout: &wgpu::PipelineLayout,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    edges: bool,
) -> wgpu::RenderPipeline {
    color_select_pipeline_with_cull(ctx, shader, vertex, fragment, layout, buffers, edges, None)
}

/// Converts a face vertex buffer layout slice into the compact 16 B/vertex edge layout,
/// preserving an optional trailing `@location(3)` object-slot stream.
fn edge_vertex_buffers<'a>(
    buffers: &[Option<wgpu::VertexBufferLayout<'a>>],
) -> Vec<Option<wgpu::VertexBufferLayout<'a>>> {
    let mut out = VertexLayout::CompactEdge.buffers();
    if let Some(Some(slot)) = buffers.last()
        && slot
            .attributes
            .first()
            .is_some_and(|attr| attr.shader_location == 3)
    {
        out.push(Some(slot.clone()));
    }
    out
}

/// Depth-prepass entry points for a shaded face pipeline `(vertex, fragment)`: the position-only
/// vertex entry of the same family and section mode, and a fragment entry with the same clipping
/// discard. `None` keeps the shaded entries (materials, unlit and other variants).
fn depth_only_entries(vertex: &str, fragment: &str) -> Option<(&'static str, &'static str)> {
    let (family, rest) = if let Some(rest) = vertex.strip_prefix("vs_mesh_storage") {
        (2, rest)
    } else if let Some(rest) = vertex.strip_prefix("vs_mesh_batched") {
        (1, rest)
    } else {
        (0, vertex.strip_prefix("vs_mesh")?)
    };
    let section = match rest.strip_prefix("_select").unwrap_or(rest) {
        "" => 0,
        "_sampled" => 1,
        "_raster" => 2,
        _ => return None,
    };
    let fs = match (fragment, section) {
        ("fs_lit", 0) => "fs_depth",
        ("fs_lit_select", 0) => "fs_depth_select",
        ("fs_lit_unclipped", 0) | ("fs_lit_raster", 2) => "fs_depth_unclipped",
        ("fs_lit_select_unclipped", 0) | ("fs_lit_select_raster", 2) => "fs_depth_select_unclipped",
        ("fs_lit_sampled", 1) => "fs_depth_sampled",
        ("fs_lit_select_sampled", 1) => "fs_depth_select_sampled",
        _ => return None,
    };
    let vs = match (family, section) {
        (0, 0) => "vs_depth",
        (0, 1) => "vs_depth_sampled",
        (0, _) => "vs_depth_raster",
        (1, 0) => "vs_depth_batched",
        (1, 1) => "vs_depth_batched_sampled",
        (1, _) => "vs_depth_batched_raster",
        (_, 0) => "vs_depth_storage",
        (_, 1) => "vs_depth_storage_sampled",
        (_, _) => "vs_depth_storage_raster",
    };
    Some((vs, fs))
}

/// Attributes of `buffers` that a depth-only vertex entry reads: position (`0`) and object slot
/// (`3`). Buffer slots keep their index so draws bind the same vertex buffers; emptied slots are
/// left unbound by the pipeline.
fn depth_only_attributes(
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
) -> Vec<Option<(u64, wgpu::VertexStepMode, Vec<wgpu::VertexAttribute>)>> {
    buffers
        .iter()
        .map(|b| {
            let b = b.as_ref()?;
            let attrs: Vec<wgpu::VertexAttribute> = b
                .attributes
                .iter()
                .filter(|a| a.shader_location == 0 || a.shader_location == 3)
                .copied()
                .collect();
            (!attrs.is_empty()).then_some((b.array_stride, b.step_mode, attrs))
        })
        .collect()
}

fn layouts_of(
    attrs: &[Option<(u64, wgpu::VertexStepMode, Vec<wgpu::VertexAttribute>)>],
) -> Vec<Option<wgpu::VertexBufferLayout<'_>>> {
    attrs
        .iter()
        .map(|a| {
            a.as_ref()
                .map(|(stride, step, attrs)| wgpu::VertexBufferLayout {
                    array_stride: *stride,
                    step_mode: *step,
                    attributes: attrs,
                })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn color_select_pipeline_with_cull<W>(
    ctx: &PrepareCtx<'_, W>,
    shader: &wgpu::ShaderModule,
    vertex: &str,
    fragment: &str,
    layout: &wgpu::PipelineLayout,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    edges: bool,
    cull_mode: Option<wgpu::Face>,
) -> wgpu::RenderPipeline {
    let edge_bufs = edges.then(|| edge_vertex_buffers(buffers));
    let vertex_buffers = edge_bufs.as_deref().unwrap_or(buffers);
    // Edges only test depth, so a depth prepass leaves them unchanged.
    let role = if edges {
        depth_prepass::Role::Shaded
    } else {
        depth_prepass::current()
    };
    let writes_depth = !edges && depth_write::current();
    let writes_color = !role.skips_color();
    let depth_only = (!edges && role.skips_color())
        .then(|| depth_only_entries(vertex, fragment))
        .flatten();
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    if depth_only.is_some() {
        iletki_wgpu::profiling::count("scene.depth_only_pipelines", 1);
    }
    let depth_attrs = depth_only.map(|_| depth_only_attributes(vertex_buffers));
    let depth_layouts = depth_attrs.as_deref().map(layouts_of);
    let vertex_buffers = depth_layouts.as_deref().unwrap_or(vertex_buffers);
    let (vertex, fragment) = depth_only.unwrap_or((vertex, fragment));
    let targets = [
        Some(wgpu::ColorTargetState {
            format: ctx.color_format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: if writes_color {
                wgpu::ColorWrites::ALL
            } else {
                wgpu::ColorWrites::empty()
            },
        }),
        Some(wgpu::ColorTargetState {
            format: SELECTION_ID_FORMAT,
            blend: None,
            write_mask: if edges || !writes_color {
                wgpu::ColorWrites::empty()
            } else {
                wgpu::ColorWrites::ALL
            },
        }),
    ];
    ctx.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if edges {
                "iletki-3d shaded edges (selection MRT)"
            } else {
                "iletki-3d lit mesh (selection MRT)"
            }),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vertex),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: vertex_buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(fragment),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: if edges {
                    wgpu::PrimitiveTopology::LineList
                } else {
                    wgpu::PrimitiveTopology::TriangleList
                },
                cull_mode: if edges { None } else { cull_mode },
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: ctx.depth_format,
                depth_write_enabled: Some(writes_depth && !role.tests_equal()),
                depth_compare: Some(if writes_depth && role.tests_equal() {
                    wgpu::CompareFunction::Equal
                } else {
                    wgpu::CompareFunction::GreaterEqual
                }),
                stencil: wgpu::StencilState::default(),
                bias: if edges {
                    wgpu::DepthBiasState::default()
                } else {
                    face_bias::state()
                },
            }),
            multisample: wgpu::MultisampleState {
                count: ctx.msaa_samples,
                ..wgpu::MultisampleState::default()
            },
            multiview_mask: None,
            cache: ctx.pipeline_cache(),
        })
}

fn color_pipeline<W>(
    ctx: &PrepareCtx<'_, W>,
    shader: &wgpu::ShaderModule,
    vertex: &str,
    fragment: &str,
    layout: &wgpu::PipelineLayout,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    edges: bool,
) -> wgpu::RenderPipeline {
    color_pipeline_with_cull(ctx, shader, vertex, fragment, layout, buffers, edges, None)
}

#[allow(clippy::too_many_arguments)]
fn color_pipeline_with_cull<W>(
    ctx: &PrepareCtx<'_, W>,
    shader: &wgpu::ShaderModule,
    vertex: &str,
    fragment: &str,
    layout: &wgpu::PipelineLayout,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    edges: bool,
    cull_mode: Option<wgpu::Face>,
) -> wgpu::RenderPipeline {
    let edge_bufs = edges.then(|| edge_vertex_buffers(buffers));
    let vertex_buffers = edge_bufs.as_deref().unwrap_or(buffers);
    // Edges only test depth, so a depth prepass leaves them unchanged.
    let role = if edges {
        depth_prepass::Role::Shaded
    } else {
        depth_prepass::current()
    };
    let writes_depth = !edges && depth_write::current();
    let depth_only = (!edges && role.skips_color())
        .then(|| depth_only_entries(vertex, fragment))
        .flatten();
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    if depth_only.is_some() {
        iletki_wgpu::profiling::count("scene.depth_only_pipelines", 1);
    }
    let depth_attrs = depth_only.map(|_| depth_only_attributes(vertex_buffers));
    let depth_layouts = depth_attrs.as_deref().map(layouts_of);
    let vertex_buffers = depth_layouts.as_deref().unwrap_or(vertex_buffers);
    let (vertex, fragment) = depth_only.unwrap_or((vertex, fragment));
    let targets = [Some(wgpu::ColorTargetState {
        format: ctx.color_format,
        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask: if role.skips_color() {
            wgpu::ColorWrites::empty()
        } else {
            wgpu::ColorWrites::ALL
        },
    })];
    ctx.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if edges {
                "iletki-3d shaded edges"
            } else {
                "iletki-3d lit mesh"
            }),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vertex),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: vertex_buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(fragment),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: if edges {
                    wgpu::PrimitiveTopology::LineList
                } else {
                    wgpu::PrimitiveTopology::TriangleList
                },
                // Back faces remain visible when cull_mode is None (open CAD shells or clip planes).
                cull_mode: if edges { None } else { cull_mode },
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: ctx.depth_format,
                depth_write_enabled: Some(writes_depth && !role.tests_equal()),
                depth_compare: Some(if writes_depth && role.tests_equal() {
                    wgpu::CompareFunction::Equal
                } else {
                    wgpu::CompareFunction::GreaterEqual
                }),
                stencil: wgpu::StencilState::default(),
                bias: if edges {
                    wgpu::DepthBiasState::default()
                } else {
                    face_bias::state()
                },
            }),
            multisample: wgpu::MultisampleState {
                count: ctx.msaa_samples,
                ..wgpu::MultisampleState::default()
            },
            multiview_mask: None,
            cache: ctx.pipeline_cache(),
        })
}

fn mask_pipeline<W>(
    ctx: &PrepareCtx<'_, W>,
    shader: &wgpu::ShaderModule,
    vertex: &str,
    fragment: &str,
    count: u32,
    layout: &wgpu::PipelineLayout,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
) -> wgpu::RenderPipeline {
    ctx.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iletki-3d outline mask"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vertex),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(fragment),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OUTLINE_MASK_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count,
                ..Default::default()
            },
            multiview_mask: None,
            cache: ctx.pipeline_cache(),
        })
}

fn pick_pipeline<W>(
    ctx: &PrepareCtx<'_, W>,
    shader: &wgpu::ShaderModule,
    vertex: &str,
    fragment: &str,
    layout: &wgpu::PipelineLayout,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
) -> wgpu::RenderPipeline {
    ctx.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iletki-3d pick mesh"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vertex),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(fragment),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: PICK_ID_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                // An `Under` layer's picks never hide another layer's, as its colour never does.
                depth_write_enabled: Some(depth_write::current()),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: ctx.pipeline_cache(),
        })
}

impl StorageSelectPipelines {
    fn empty(section_aa: Option<SectionAa>) -> Self {
        Self {
            section_aa,
            base: ColorPipelines::default(),
            unclipped: ColorPipelines::default(),
            unclipped_cull: None,
            flat_base: None,
            flat_unclipped: None,
            flat_unclipped_cull: None,
            section: None,
            flat_section: None,
            source_wgsl: None,
            flat_source_wgsl: None,
            shader: None,
            flat_shader: None,
            section_shader: None,
            flat_section_shader: None,
            repeated: None,
        }
    }

    fn face_entry(section: Option<SectionAa>, unclipped: bool) -> (&'static str, &'static str) {
        match section {
            None if unclipped => ("vs_mesh_storage_select", "fs_lit_select_unclipped"),
            None => ("vs_mesh_storage_select", "fs_lit_select"),
            Some(SectionAa::Sampled) => ("vs_mesh_storage_select_sampled", "fs_lit_select_sampled"),
            Some(SectionAa::Raster) => ("vs_mesh_storage_select_raster", "fs_lit_select_raster"),
        }
    }

    fn edge_entry(section: Option<SectionAa>, unclipped: bool) -> (&'static str, &'static str) {
        match section {
            None if unclipped => ("vs_edge_storage_select", "fs_unlit_select"),
            None => ("vs_edge_storage_select", "fs_edge_select"),
            Some(SectionAa::Sampled) => {
                ("vs_edge_storage_select_sampled", "fs_edge_select_sampled")
            }
            Some(SectionAa::Raster) => ("vs_edge_storage_select_raster", "fs_unlit_select_raster"),
        }
    }

    fn face_only<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
        section: Option<SectionAa>,
        unclipped: bool,
    ) -> wgpu::RenderPipeline {
        let (face, face_fragment) = Self::face_entry(section, unclipped);
        color_select_pipeline(ctx, shader, face, face_fragment, layout, buffers, false)
    }

    fn edge_only<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
        section: Option<SectionAa>,
        unclipped: bool,
    ) -> wgpu::RenderPipeline {
        let (edge, edge_fragment) = Self::edge_entry(section, unclipped);
        color_select_pipeline(ctx, shader, edge, edge_fragment, layout, buffers, true)
    }

    fn face_only_cull<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    ) -> wgpu::RenderPipeline {
        color_select_pipeline_with_cull(
            ctx,
            shader,
            "vs_mesh_storage_select",
            "fs_lit_select_unclipped",
            layout,
            buffers,
            false,
            Some(wgpu::Face::Back),
        )
    }

    fn ensure_source(&mut self, select_base_wgsl: &str) -> &str {
        self.source_wgsl.get_or_insert_with(|| {
            let storage_base = crate::storage_batch::storage_wgsl();
            format!(
                "{select_base_wgsl}\n{storage_base}\n{}",
                include_str!("shaders/mesh3d_storage_select.wgsl")
            )
        })
    }

    fn ensure_flat_source(&mut self, select_flat_wgsl: &str) -> &str {
        self.flat_source_wgsl.get_or_insert_with(|| {
            let storage_base = crate::storage_batch::storage_wgsl();
            format!(
                "{select_flat_wgsl}\n{storage_base}\n{}",
                include_str!("shaders/mesh3d_storage_select.wgsl")
            )
        })
    }

    fn ensure_shader(&mut self, device: &wgpu::Device, select_base_wgsl: &str) {
        if self.shader.is_none() {
            let src = self.ensure_source(select_base_wgsl).to_owned();
            self.shader = Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-3d storage selection MRT shader"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            }));
        }
    }

    fn ensure_flat_shader(&mut self, device: &wgpu::Device, select_flat_wgsl: &str) {
        if self.flat_shader.is_none() {
            let src = self.ensure_flat_source(select_flat_wgsl).to_owned();
            self.flat_shader = Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-3d storage flat selection MRT shader"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            }));
        }
    }

    fn ensure_section_shader(&mut self, device: &wgpu::Device, select_base_wgsl: &str) {
        let Some(aa) = self.section_aa else {
            return;
        };
        if self.section_shader.is_none() {
            let sampled_extra = concat!(
                include_str!("shaders/mesh3d_sampled.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_select_sampled.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_storage_select_sampled.wgsl")
            );
            let raster_extra = concat!(
                include_str!("shaders/mesh3d_raster.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_select_raster.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_storage_select_raster.wgsl")
            );
            let src = self.ensure_source(select_base_wgsl).to_owned();
            self.section_shader = Some(aa.shader(device, &src, sampled_extra, raster_extra));
        }
    }

    fn ensure_flat_section_shader(
        &mut self,
        device: &wgpu::Device,
        select_flat_wgsl: &str,
        use_either: bool,
    ) {
        let Some(aa) = self.section_aa else {
            return;
        };
        if self.flat_section_shader.is_none() {
            let sampled_extra = concat!(
                include_str!("shaders/mesh3d_sampled.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_select_sampled.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_storage_select_sampled.wgsl")
            );
            let raster_extra = concat!(
                include_str!("shaders/mesh3d_raster.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_select_raster.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_storage_select_raster.wgsl")
            );
            let base = self.ensure_flat_source(select_flat_wgsl).to_owned();
            let raw = aa.shader_source(&base, sampled_extra, raster_extra);
            let flat_src = provoking::make_flat_color_wgsl(&raw, use_either);
            self.flat_section_shader =
                Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d storage flat section selection MRT shader"),
                    source: wgpu::ShaderSource::Wgsl(flat_src.into()),
                }));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_for_demand<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        vertex_layout: VertexLayout,
        pipeline_layout: &wgpu::PipelineLayout,
        select_base_wgsl: &str,
        select_flat_wgsl: Option<&str>,
        use_either: bool,
        demand: PipelineDemand,
    ) {
        let need_smooth =
            demand.has_smooth_faces || (demand.has_flat_faces && select_flat_wgsl.is_none());
        let need_flat = demand.has_flat_faces && select_flat_wgsl.is_some();
        let use_section_aa =
            demand.has_clip_planes && demand.antialiased_section && self.section_aa.is_some();

        let need_normal_faces = demand.need_color_faces && demand.need_storage_faces;
        let need_normal_edges = demand.need_color_edges && demand.need_storage_edges;
        let need_rep_faces = demand.need_color_faces && demand.need_repeated_faces;
        let need_rep_edges = demand.need_color_edges && demand.need_repeated_edges;

        let any_faces = need_normal_faces || need_rep_faces;
        let any_edges = need_normal_edges || need_rep_edges;
        if !any_faces && !any_edges {
            return;
        }

        if use_section_aa {
            if any_edges || (any_faces && need_smooth) {
                self.ensure_section_shader(ctx.device, select_base_wgsl);
            }
            if any_faces
                && need_flat
                && let Some(fw) = select_flat_wgsl
            {
                self.ensure_flat_section_shader(ctx.device, fw, use_either);
            }
        } else {
            if any_edges || (any_faces && need_smooth) {
                self.ensure_shader(ctx.device, select_base_wgsl);
            }
            if any_faces
                && need_flat
                && let Some(fw) = select_flat_wgsl
            {
                self.ensure_flat_shader(ctx.device, fw);
            }
        }

        if need_normal_faces || need_normal_edges {
            let mut buffers = vertex_layout.buffers();
            buffers.push(Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<u32>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![3 => Uint32],
            }));
            if !demand.has_clip_planes {
                if need_normal_faces && demand.need_non_cull_faces {
                    if need_smooth
                        && self.unclipped.faces.is_none()
                        && let Some(sh) = self.shader.as_ref()
                    {
                        self.unclipped.faces = Some(Self::face_only(
                            ctx,
                            sh,
                            pipeline_layout,
                            &buffers,
                            None,
                            true,
                        ));
                    }
                    if need_flat
                        && self.flat_unclipped.is_none()
                        && let Some(sh) = self.flat_shader.as_ref()
                    {
                        self.flat_unclipped = Some(Self::face_only(
                            ctx,
                            sh,
                            pipeline_layout,
                            &buffers,
                            None,
                            true,
                        ));
                    }
                }
                if need_normal_faces && demand.need_cull_faces {
                    if need_smooth
                        && self.unclipped_cull.is_none()
                        && let Some(sh) = self.shader.as_ref()
                    {
                        self.unclipped_cull =
                            Some(Self::face_only_cull(ctx, sh, pipeline_layout, &buffers));
                    }
                    if need_flat
                        && self.flat_unclipped_cull.is_none()
                        && let Some(sh) = self.flat_shader.as_ref()
                    {
                        self.flat_unclipped_cull =
                            Some(Self::face_only_cull(ctx, sh, pipeline_layout, &buffers));
                    }
                }
                if need_normal_edges
                    && self.unclipped.edges.is_none()
                    && let Some(sh) = self.shader.as_ref()
                {
                    self.unclipped.edges = Some(Self::edge_only(
                        ctx,
                        sh,
                        pipeline_layout,
                        &buffers,
                        None,
                        true,
                    ));
                }
            } else if let Some(aa) = self.section_aa.filter(|_| use_section_aa) {
                if (need_normal_faces && need_smooth) || need_normal_edges {
                    let sec = self.section.get_or_insert_with(ColorPipelines::default);
                    if need_normal_faces
                        && need_smooth
                        && sec.faces.is_none()
                        && let Some(sh) = self.section_shader.as_ref()
                    {
                        sec.faces = Some(Self::face_only(
                            ctx,
                            sh,
                            pipeline_layout,
                            &buffers,
                            Some(aa),
                            false,
                        ));
                    }
                    if need_normal_edges
                        && sec.edges.is_none()
                        && let Some(sh) = self.section_shader.as_ref()
                    {
                        sec.edges = Some(Self::edge_only(
                            ctx,
                            sh,
                            pipeline_layout,
                            &buffers,
                            Some(aa),
                            false,
                        ));
                    }
                }
                if need_normal_faces
                    && need_flat
                    && self.flat_section.is_none()
                    && let Some(sh) = self.flat_section_shader.as_ref()
                {
                    self.flat_section = Some(Self::face_only(
                        ctx,
                        sh,
                        pipeline_layout,
                        &buffers,
                        Some(aa),
                        false,
                    ));
                }
            } else {
                if need_normal_faces
                    && need_smooth
                    && self.base.faces.is_none()
                    && let Some(sh) = self.shader.as_ref()
                {
                    self.base.faces = Some(Self::face_only(
                        ctx,
                        sh,
                        pipeline_layout,
                        &buffers,
                        None,
                        false,
                    ));
                }
                if need_normal_faces
                    && need_flat
                    && self.flat_base.is_none()
                    && let Some(sh) = self.flat_shader.as_ref()
                {
                    self.flat_base = Some(Self::face_only(
                        ctx,
                        sh,
                        pipeline_layout,
                        &buffers,
                        None,
                        false,
                    ));
                }
                if need_normal_edges
                    && self.base.edges.is_none()
                    && let Some(sh) = self.shader.as_ref()
                {
                    self.base.edges = Some(Self::edge_only(
                        ctx,
                        sh,
                        pipeline_layout,
                        &buffers,
                        None,
                        false,
                    ));
                }
            }
        }

        if need_rep_faces || need_rep_edges {
            let mut buffers = vertex_layout.buffers();
            buffers.push(Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<u32>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![3 => Uint32],
            }));
            let rep = self
                .repeated
                .get_or_insert_with(RepeatedSelectPipelines::default);
            if !demand.has_clip_planes {
                if need_rep_faces && demand.need_non_cull_faces {
                    if need_smooth
                        && rep.unclipped.faces.is_none()
                        && let Some(sh) = self.shader.as_ref()
                    {
                        rep.unclipped.faces = Some(Self::face_only(
                            ctx,
                            sh,
                            pipeline_layout,
                            &buffers,
                            None,
                            true,
                        ));
                    }
                    if need_flat
                        && rep.flat_unclipped.is_none()
                        && let Some(sh) = self.flat_shader.as_ref()
                    {
                        rep.flat_unclipped = Some(Self::face_only(
                            ctx,
                            sh,
                            pipeline_layout,
                            &buffers,
                            None,
                            true,
                        ));
                    }
                }
                if need_rep_faces && demand.need_cull_faces {
                    if need_smooth
                        && rep.unclipped_cull.is_none()
                        && let Some(sh) = self.shader.as_ref()
                    {
                        rep.unclipped_cull =
                            Some(Self::face_only_cull(ctx, sh, pipeline_layout, &buffers));
                    }
                    if need_flat
                        && rep.flat_unclipped_cull.is_none()
                        && let Some(sh) = self.flat_shader.as_ref()
                    {
                        rep.flat_unclipped_cull =
                            Some(Self::face_only_cull(ctx, sh, pipeline_layout, &buffers));
                    }
                }
                if need_rep_edges
                    && rep.unclipped.edges.is_none()
                    && let Some(sh) = self.shader.as_ref()
                {
                    rep.unclipped.edges = Some(Self::edge_only(
                        ctx,
                        sh,
                        pipeline_layout,
                        &buffers,
                        None,
                        true,
                    ));
                }
            } else if let Some(aa) = self.section_aa.filter(|_| use_section_aa) {
                if (need_rep_faces && need_smooth) || need_rep_edges {
                    let sec = rep.section.get_or_insert_with(ColorPipelines::default);
                    if need_rep_faces
                        && need_smooth
                        && sec.faces.is_none()
                        && let Some(sh) = self.section_shader.as_ref()
                    {
                        sec.faces = Some(Self::face_only(
                            ctx,
                            sh,
                            pipeline_layout,
                            &buffers,
                            Some(aa),
                            false,
                        ));
                    }
                    if need_rep_edges
                        && sec.edges.is_none()
                        && let Some(sh) = self.section_shader.as_ref()
                    {
                        sec.edges = Some(Self::edge_only(
                            ctx,
                            sh,
                            pipeline_layout,
                            &buffers,
                            Some(aa),
                            false,
                        ));
                    }
                }
                if need_rep_faces
                    && need_flat
                    && rep.flat_section.is_none()
                    && let Some(sh) = self.flat_section_shader.as_ref()
                {
                    rep.flat_section = Some(Self::face_only(
                        ctx,
                        sh,
                        pipeline_layout,
                        &buffers,
                        Some(aa),
                        false,
                    ));
                }
            } else {
                if need_rep_faces
                    && need_smooth
                    && rep.base.faces.is_none()
                    && let Some(sh) = self.shader.as_ref()
                {
                    rep.base.faces = Some(Self::face_only(
                        ctx,
                        sh,
                        pipeline_layout,
                        &buffers,
                        None,
                        false,
                    ));
                }
                if need_rep_faces
                    && need_flat
                    && rep.flat_base.is_none()
                    && let Some(sh) = self.flat_shader.as_ref()
                {
                    rep.flat_base = Some(Self::face_only(
                        ctx,
                        sh,
                        pipeline_layout,
                        &buffers,
                        None,
                        false,
                    ));
                }
                if need_rep_edges
                    && rep.base.edges.is_none()
                    && let Some(sh) = self.shader.as_ref()
                {
                    rep.base.edges = Some(Self::edge_only(
                        ctx,
                        sh,
                        pipeline_layout,
                        &buffers,
                        None,
                        false,
                    ));
                }
            }
        }
    }

    pub(crate) fn select_cull_faces(
        &self,
        has_clip_planes: bool,
        backface_culling: bool,
    ) -> Option<CullFacePipelines<'_>> {
        if has_clip_planes || !backface_culling {
            return None;
        }
        let smooth = self.unclipped_cull.as_ref();
        let flat = self.flat_unclipped_cull.as_ref();
        let repeated_smooth = self
            .repeated
            .as_ref()
            .and_then(|r| r.unclipped_cull.as_ref());
        let repeated_flat = self
            .repeated
            .as_ref()
            .and_then(|r| r.flat_unclipped_cull.as_ref());
        (smooth.is_some() || flat.is_some() || repeated_smooth.is_some() || repeated_flat.is_some())
            .then_some(CullFacePipelines {
                smooth,
                flat,
                repeated_smooth,
                repeated_flat,
            })
    }

    pub(crate) fn select_color(
        &self,
        has_clip_planes: bool,
        antialiased_section: bool,
    ) -> (Option<&ColorPipelines>, Option<&wgpu::RenderPipeline>) {
        if !has_clip_planes {
            (Some(&self.unclipped), self.flat_unclipped.as_ref())
        } else if antialiased_section && self.section_aa.is_some() {
            (self.section.as_ref(), self.flat_section.as_ref())
        } else {
            (Some(&self.base), self.flat_base.as_ref())
        }
    }

    pub(crate) fn select_repeated(
        &self,
        has_clip_planes: bool,
        antialiased_section: bool,
    ) -> Option<(Option<&ColorPipelines>, Option<&wgpu::RenderPipeline>)> {
        let repeated = self.repeated.as_ref()?;
        if !has_clip_planes {
            Some((Some(&repeated.unclipped), repeated.flat_unclipped.as_ref()))
        } else if antialiased_section && self.section_aa.is_some() {
            Some((repeated.section.as_ref(), repeated.flat_section.as_ref()))
        } else {
            Some((Some(&repeated.base), repeated.flat_base.as_ref()))
        }
    }
}

impl StorageMaterialPipelines {
    fn color<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
        section: Option<SectionAa>,
        unclipped: bool,
    ) -> ColorPipelines {
        let (face, face_fragment, edge, edge_fragment) = match section {
            None if unclipped => (
                "vs_mesh_storage_mat",
                "fs_lit_storage_mat_unclipped",
                "vs_edge_storage",
                "fs_unlit",
            ),
            None => (
                "vs_mesh_storage_mat",
                "fs_lit_storage_mat",
                "vs_edge_storage",
                "fs_edge",
            ),
            Some(SectionAa::Sampled) => (
                "vs_mesh_storage_mat_sampled",
                "fs_lit_storage_mat_sampled",
                "vs_edge_storage_sampled",
                "fs_edge_sampled",
            ),
            Some(SectionAa::Raster) => (
                "vs_mesh_storage_mat_raster",
                "fs_lit_storage_mat_unclipped",
                "vs_edge_storage_raster",
                "fs_unlit",
            ),
        };
        ColorPipelines::both(
            color_pipeline(ctx, shader, face, face_fragment, layout, buffers, false),
            color_pipeline(ctx, shader, edge, edge_fragment, layout, buffers, true),
        )
    }

    fn face_only<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
        section: Option<SectionAa>,
        unclipped: bool,
    ) -> wgpu::RenderPipeline {
        let (face, face_fragment) = match section {
            None if unclipped => ("vs_mesh_storage_mat", "fs_lit_storage_mat_unclipped"),
            None => ("vs_mesh_storage_mat", "fs_lit_storage_mat"),
            Some(SectionAa::Sampled) => {
                ("vs_mesh_storage_mat_sampled", "fs_lit_storage_mat_sampled")
            }
            Some(SectionAa::Raster) => {
                ("vs_mesh_storage_mat_raster", "fs_lit_storage_mat_unclipped")
            }
        };
        color_pipeline(ctx, shader, face, face_fragment, layout, buffers, false)
    }

    fn face_only_cull<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    ) -> wgpu::RenderPipeline {
        color_pipeline_with_cull(
            ctx,
            shader,
            "vs_mesh_storage_mat",
            "fs_lit_storage_mat_unclipped",
            layout,
            buffers,
            false,
            Some(wgpu::Face::Back),
        )
    }

    pub(crate) fn ensure_repeated<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        vertex_layout: VertexLayout,
    ) {
        if self.repeated.is_none() {
            let mut buffers = vertex_layout.buffers();
            buffers.push(Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<u32>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![3 => Uint32],
            }));
            let color = |shader, section, unclipped| {
                Self::color(
                    ctx,
                    shader,
                    &self.pipeline_layout,
                    &buffers,
                    section,
                    unclipped,
                )
            };
            let face_only = |shader, section, unclipped| {
                Self::face_only(
                    ctx,
                    shader,
                    &self.pipeline_layout,
                    &buffers,
                    section,
                    unclipped,
                )
            };
            self.repeated = Some(RepeatedSelectPipelines {
                base: color(&self.shader, None, false),
                unclipped: color(&self.shader, None, true),
                unclipped_cull: Some(Self::face_only_cull(
                    ctx,
                    &self.shader,
                    &self.pipeline_layout,
                    &buffers,
                )),
                flat_base: self
                    .flat_shader
                    .as_ref()
                    .map(|sh| face_only(sh, None, false)),
                flat_unclipped: self
                    .flat_shader
                    .as_ref()
                    .map(|sh| face_only(sh, None, true)),
                flat_unclipped_cull: self
                    .flat_shader
                    .as_ref()
                    .map(|sh| Self::face_only_cull(ctx, sh, &self.pipeline_layout, &buffers)),
                section: self
                    .section_shader
                    .as_ref()
                    .map(|(aa, sh)| color(sh, Some(*aa), false)),
                flat_section: self
                    .flat_section_shader
                    .as_ref()
                    .map(|(aa, sh)| face_only(sh, Some(*aa), false)),
            });
        }
        if let Some(sel) = self.select.as_mut() {
            sel.ensure_repeated(ctx, vertex_layout, &self.pipeline_layout);
        }
    }

    pub(crate) fn select_cull_faces(
        &self,
        has_clip_planes: bool,
        backface_culling: bool,
    ) -> Option<CullFacePipelines<'_>> {
        (!has_clip_planes && backface_culling).then(|| CullFacePipelines {
            smooth: Some(&self.unclipped_cull),
            flat: self.flat_unclipped_cull.as_ref(),
            repeated_smooth: self
                .repeated
                .as_ref()
                .and_then(|r| r.unclipped_cull.as_ref()),
            repeated_flat: self
                .repeated
                .as_ref()
                .and_then(|r| r.flat_unclipped_cull.as_ref()),
        })
    }

    pub(crate) fn select_color(
        &self,
        has_clip_planes: bool,
        antialiased_section: bool,
    ) -> (Option<&ColorPipelines>, Option<&wgpu::RenderPipeline>) {
        if !has_clip_planes {
            (Some(&self.unclipped), self.flat_unclipped.as_ref())
        } else {
            let color = self
                .section
                .as_ref()
                .filter(|_| antialiased_section)
                .unwrap_or(&self.base);
            let flat = self
                .flat_section
                .as_ref()
                .filter(|_| antialiased_section)
                .or(self.flat_base.as_ref());
            (Some(color), flat)
        }
    }

    pub(crate) fn select_repeated(
        &self,
        has_clip_planes: bool,
        antialiased_section: bool,
    ) -> Option<(Option<&ColorPipelines>, Option<&wgpu::RenderPipeline>)> {
        let repeated = self.repeated.as_ref()?;
        if !has_clip_planes {
            Some((Some(&repeated.unclipped), repeated.flat_unclipped.as_ref()))
        } else {
            let color = repeated
                .section
                .as_ref()
                .filter(|_| antialiased_section)
                .unwrap_or(&repeated.base);
            let flat = repeated
                .flat_section
                .as_ref()
                .filter(|_| antialiased_section)
                .or(repeated.flat_base.as_ref());
            Some((Some(color), flat))
        }
    }
}

impl StorageMaterialSelectPipelines {
    fn color<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
        section: Option<SectionAa>,
        unclipped: bool,
    ) -> ColorPipelines {
        let (face, face_fragment, edge, edge_fragment) = match section {
            None if unclipped => (
                "vs_mesh_storage_mat_select",
                "fs_lit_storage_mat_select_unclipped",
                "vs_edge_storage_select",
                "fs_unlit_select",
            ),
            None => (
                "vs_mesh_storage_mat_select",
                "fs_lit_storage_mat_select",
                "vs_edge_storage_select",
                "fs_edge_select",
            ),
            Some(SectionAa::Sampled) => (
                "vs_mesh_storage_mat_select_sampled",
                "fs_lit_storage_mat_select_sampled",
                "vs_edge_storage_select_sampled",
                "fs_edge_select_sampled",
            ),
            Some(SectionAa::Raster) => (
                "vs_mesh_storage_mat_select_raster",
                "fs_lit_storage_mat_select_unclipped",
                "vs_edge_storage_select_raster",
                "fs_unlit_select_raster",
            ),
        };
        ColorPipelines::both(
            color_select_pipeline(ctx, shader, face, face_fragment, layout, buffers, false),
            color_select_pipeline(ctx, shader, edge, edge_fragment, layout, buffers, true),
        )
    }

    fn face_only<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
        section: Option<SectionAa>,
        unclipped: bool,
    ) -> wgpu::RenderPipeline {
        let (face, face_fragment) = match section {
            None if unclipped => (
                "vs_mesh_storage_mat_select",
                "fs_lit_storage_mat_select_unclipped",
            ),
            None => ("vs_mesh_storage_mat_select", "fs_lit_storage_mat_select"),
            Some(SectionAa::Sampled) => (
                "vs_mesh_storage_mat_select_sampled",
                "fs_lit_storage_mat_select_sampled",
            ),
            Some(SectionAa::Raster) => (
                "vs_mesh_storage_mat_select_raster",
                "fs_lit_storage_mat_select_unclipped",
            ),
        };
        color_select_pipeline(ctx, shader, face, face_fragment, layout, buffers, false)
    }

    fn face_only_cull<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    ) -> wgpu::RenderPipeline {
        color_select_pipeline_with_cull(
            ctx,
            shader,
            "vs_mesh_storage_mat_select",
            "fs_lit_storage_mat_select_unclipped",
            layout,
            buffers,
            false,
            Some(wgpu::Face::Back),
        )
    }

    fn ensure_repeated<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        vertex_layout: VertexLayout,
        pipeline_layout: &wgpu::PipelineLayout,
    ) {
        if self.repeated.is_some() {
            return;
        }
        let mut buffers = vertex_layout.buffers();
        buffers.push(Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<u32>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![3 => Uint32],
        }));
        let color = |shader, section, unclipped| {
            Self::color(ctx, shader, pipeline_layout, &buffers, section, unclipped)
        };
        let face_only = |shader, section, unclipped| {
            Self::face_only(ctx, shader, pipeline_layout, &buffers, section, unclipped)
        };
        self.repeated = Some(RepeatedSelectPipelines {
            base: color(&self.shader, None, false),
            unclipped: color(&self.shader, None, true),
            unclipped_cull: Some(Self::face_only_cull(
                ctx,
                &self.shader,
                pipeline_layout,
                &buffers,
            )),
            flat_base: self
                .flat_shader
                .as_ref()
                .map(|sh| face_only(sh, None, false)),
            flat_unclipped: self
                .flat_shader
                .as_ref()
                .map(|sh| face_only(sh, None, true)),
            flat_unclipped_cull: self
                .flat_shader
                .as_ref()
                .map(|sh| Self::face_only_cull(ctx, sh, pipeline_layout, &buffers)),
            section: self
                .section_shader
                .as_ref()
                .map(|(aa, sh)| color(sh, Some(*aa), false)),
            flat_section: self
                .flat_section_shader
                .as_ref()
                .map(|(aa, sh)| face_only(sh, Some(*aa), false)),
        });
    }

    pub(crate) fn select_cull_faces(
        &self,
        has_clip_planes: bool,
        backface_culling: bool,
    ) -> Option<CullFacePipelines<'_>> {
        (!has_clip_planes && backface_culling).then(|| CullFacePipelines {
            smooth: Some(&self.unclipped_cull),
            flat: self.flat_unclipped_cull.as_ref(),
            repeated_smooth: self
                .repeated
                .as_ref()
                .and_then(|r| r.unclipped_cull.as_ref()),
            repeated_flat: self
                .repeated
                .as_ref()
                .and_then(|r| r.flat_unclipped_cull.as_ref()),
        })
    }

    pub(crate) fn select_color(
        &self,
        has_clip_planes: bool,
        antialiased_section: bool,
    ) -> (Option<&ColorPipelines>, Option<&wgpu::RenderPipeline>) {
        if !has_clip_planes {
            (Some(&self.unclipped), self.flat_unclipped.as_ref())
        } else {
            let color = self
                .section
                .as_ref()
                .filter(|_| antialiased_section)
                .unwrap_or(&self.base);
            let flat = self
                .flat_section
                .as_ref()
                .filter(|_| antialiased_section)
                .or(self.flat_base.as_ref());
            (Some(color), flat)
        }
    }

    pub(crate) fn select_repeated(
        &self,
        has_clip_planes: bool,
        antialiased_section: bool,
    ) -> Option<(Option<&ColorPipelines>, Option<&wgpu::RenderPipeline>)> {
        let repeated = self.repeated.as_ref()?;
        if !has_clip_planes {
            Some((Some(&repeated.unclipped), repeated.flat_unclipped.as_ref()))
        } else {
            let color = repeated
                .section
                .as_ref()
                .filter(|_| antialiased_section)
                .unwrap_or(&repeated.base);
            let flat = repeated
                .flat_section
                .as_ref()
                .filter(|_| antialiased_section)
                .or(repeated.flat_base.as_ref());
            Some((Some(color), flat))
        }
    }
}

impl PackedPipelines {
    fn new_lazy<W>(
        ctx: &PrepareCtx<'_, W>,
        is_storage: bool,
        globals_layout: &wgpu::BindGroupLayout,
        section_aa: Option<SectionAa>,
    ) -> Self {
        let layout = if is_storage {
            storage_batch::bind_layout(ctx.device)
        } else {
            face_batch::bind_layout(ctx.device)
        };
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(if is_storage {
                    "iletki-3d storage geometry layout"
                } else {
                    "iletki-3d packed geometry layout"
                }),
                bind_group_layouts: &[
                    Some(ctx.camera_bind_group_layout),
                    Some(&layout),
                    None,
                    Some(globals_layout),
                ],
                immediate_size: 0,
            });
        let limits = ctx.device.limits();
        let pick_supported = limits.max_vertex_buffers >= 3 && limits.max_vertex_attributes >= 5;
        Self {
            layout,
            storage: is_storage,
            pick_supported,
            section_aa,
            base: ColorPipelines::default(),
            unclipped: ColorPipelines::default(),
            unclipped_cull: None,
            flat_base: None,
            flat_unclipped: None,
            flat_unclipped_cull: None,
            section: None,
            flat_section: None,
            pipeline_layout,
            source_wgsl: None,
            flat_source_wgsl: None,
            shader: None,
            flat_shader: None,
            section_shader: None,
            flat_section_shader: None,
            repeated: None,
            pick: None,
            pick_unclipped: None,
            mask: None,
            multisampled_mask: None,
            section_mask: None,
        }
    }

    fn new_lazy_sharing_layouts(&self) -> Self {
        Self {
            layout: self.layout.clone(),
            storage: self.storage,
            pick_supported: self.pick_supported,
            section_aa: self.section_aa,
            base: ColorPipelines::default(),
            unclipped: ColorPipelines::default(),
            unclipped_cull: None,
            flat_base: None,
            flat_unclipped: None,
            flat_unclipped_cull: None,
            section: None,
            flat_section: None,
            pipeline_layout: self.pipeline_layout.clone(),
            source_wgsl: None,
            flat_source_wgsl: None,
            shader: None,
            flat_shader: None,
            section_shader: None,
            flat_section_shader: None,
            repeated: None,
            pick: None,
            pick_unclipped: None,
            mask: None,
            multisampled_mask: None,
            section_mask: None,
        }
    }

    fn face_entry(
        storage: bool,
        section: Option<SectionAa>,
        unclipped: bool,
    ) -> (&'static str, &'static str) {
        match (storage, section) {
            (false, None) if unclipped => ("vs_mesh_batched", "fs_lit_unclipped"),
            (false, None) => ("vs_mesh_batched", "fs_lit"),
            (false, Some(SectionAa::Sampled)) => ("vs_mesh_batched_sampled", "fs_lit_sampled"),
            (false, Some(SectionAa::Raster)) => ("vs_mesh_batched_raster", "fs_lit_raster"),
            (true, None) if unclipped => ("vs_mesh_storage", "fs_lit_unclipped"),
            (true, None) => ("vs_mesh_storage", "fs_lit"),
            (true, Some(SectionAa::Sampled)) => ("vs_mesh_storage_sampled", "fs_lit_sampled"),
            (true, Some(SectionAa::Raster)) => ("vs_mesh_storage_raster", "fs_lit_raster"),
        }
    }

    fn edge_entry(
        storage: bool,
        section: Option<SectionAa>,
        unclipped: bool,
    ) -> (&'static str, &'static str) {
        match (storage, section) {
            (false, None) if unclipped => ("vs_edge_batched", "fs_unlit"),
            (false, None) => ("vs_edge_batched", "fs_edge"),
            (false, Some(SectionAa::Sampled)) => ("vs_edge_batched_sampled", "fs_edge_sampled"),
            (false, Some(SectionAa::Raster)) => ("vs_edge_batched_raster", "fs_unlit"),
            (true, None) if unclipped => ("vs_edge_storage", "fs_unlit"),
            (true, None) => ("vs_edge_storage", "fs_edge"),
            (true, Some(SectionAa::Sampled)) => ("vs_edge_storage_sampled", "fs_edge_sampled"),
            (true, Some(SectionAa::Raster)) => ("vs_edge_storage_raster", "fs_unlit"),
        }
    }

    fn face_only<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
        section: Option<SectionAa>,
        unclipped: bool,
        storage: bool,
    ) -> wgpu::RenderPipeline {
        let (face, face_fragment) = Self::face_entry(storage, section, unclipped);
        color_pipeline(ctx, shader, face, face_fragment, layout, buffers, false)
    }

    fn edge_only<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
        section: Option<SectionAa>,
        unclipped: bool,
        storage: bool,
    ) -> wgpu::RenderPipeline {
        let (edge, edge_fragment) = Self::edge_entry(storage, section, unclipped);
        color_pipeline(ctx, shader, edge, edge_fragment, layout, buffers, true)
    }

    fn face_only_cull<W>(
        ctx: &PrepareCtx<'_, W>,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
        storage: bool,
    ) -> wgpu::RenderPipeline {
        let face = if storage {
            "vs_mesh_storage"
        } else {
            "vs_mesh_batched"
        };
        color_pipeline_with_cull(
            ctx,
            shader,
            face,
            "fs_lit_unclipped",
            layout,
            buffers,
            false,
            Some(wgpu::Face::Back),
        )
    }

    fn ensure_source(&mut self, base_wgsl: &str) -> &str {
        let storage = self.storage;
        self.source_wgsl.get_or_insert_with(|| {
            if storage {
                let extra = crate::storage_batch::storage_wgsl();
                format!("{base_wgsl}\n{extra}")
            } else {
                format!(
                    "{base_wgsl}\n{}",
                    include_str!("shaders/mesh3d_batched.wgsl")
                )
            }
        })
    }

    fn ensure_flat_source(&mut self, flat_wgsl: &str) -> &str {
        let storage = self.storage;
        self.flat_source_wgsl.get_or_insert_with(|| {
            if storage {
                let extra = crate::storage_batch::storage_wgsl();
                format!("{flat_wgsl}\n{extra}")
            } else {
                format!(
                    "{flat_wgsl}\n{}",
                    include_str!("shaders/mesh3d_batched.wgsl")
                )
            }
        })
    }

    fn ensure_shader(&mut self, device: &wgpu::Device, base_wgsl: &str) {
        if self.shader.is_none() {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("pipelines.storage_shaders");
            let src = self.ensure_source(base_wgsl).to_owned();
            let storage = self.storage;
            self.shader = Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(if storage {
                    "iletki-3d storage geometry shader"
                } else {
                    "iletki-3d packed geometry shader"
                }),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            }));
        }
    }

    fn ensure_flat_shader(&mut self, device: &wgpu::Device, flat_wgsl: &str) {
        if self.flat_shader.is_none() {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("pipelines.storage_shaders");
            let src = self.ensure_flat_source(flat_wgsl).to_owned();
            let storage = self.storage;
            self.flat_shader = Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(if storage {
                    "iletki-3d storage flat geometry shader"
                } else {
                    "iletki-3d packed flat geometry shader"
                }),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            }));
        }
    }

    fn section_extras(storage: bool) -> (&'static str, &'static str) {
        if storage {
            (
                concat!(
                    include_str!("shaders/mesh3d_sampled.wgsl"),
                    "\n",
                    include_str!("shaders/mesh3d_storage_sampled.wgsl")
                ),
                concat!(
                    include_str!("shaders/mesh3d_raster.wgsl"),
                    "\n",
                    include_str!("shaders/mesh3d_storage_raster.wgsl")
                ),
            )
        } else {
            (
                concat!(
                    include_str!("shaders/mesh3d_sampled.wgsl"),
                    "\n",
                    include_str!("shaders/mesh3d_batched_sampled.wgsl")
                ),
                concat!(
                    include_str!("shaders/mesh3d_raster.wgsl"),
                    "\n",
                    include_str!("shaders/mesh3d_batched_raster.wgsl")
                ),
            )
        }
    }

    fn ensure_section_shader(&mut self, device: &wgpu::Device, base_wgsl: &str) {
        let Some(aa) = self.section_aa else {
            return;
        };
        if self.section_shader.is_none() {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("pipelines.storage_section");
            let (sampled_extra, raster_extra) = Self::section_extras(self.storage);
            let src = self.ensure_source(base_wgsl).to_owned();
            self.section_shader = Some(aa.shader(device, &src, sampled_extra, raster_extra));
        }
    }

    fn ensure_flat_section_shader(
        &mut self,
        device: &wgpu::Device,
        flat_wgsl: &str,
        use_either: bool,
    ) {
        let Some(aa) = self.section_aa else {
            return;
        };
        if self.flat_section_shader.is_none() {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("pipelines.storage_section");
            let (sampled_extra, raster_extra) = Self::section_extras(self.storage);
            let base = self.ensure_flat_source(flat_wgsl).to_owned();
            let raw = aa.shader_source(&base, sampled_extra, raster_extra);
            let flat_src = provoking::make_flat_color_wgsl(&raw, use_either);
            let storage = self.storage;
            self.flat_section_shader =
                Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(if storage {
                        "iletki-3d storage flat section shader"
                    } else {
                        "iletki-3d packed flat section shader"
                    }),
                    source: wgpu::ShaderSource::Wgsl(flat_src.into()),
                }));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_for_demand<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        vertex_layout: VertexLayout,
        base_wgsl: &str,
        flat_wgsl: Option<&str>,
        use_either: bool,
        need_faces: bool,
        need_edges: bool,
        need_pick: bool,
        need_mask: bool,
        need_rep_faces: bool,
        need_rep_edges: bool,
        need_rep_mask: bool,
        demand: PipelineDemand,
    ) {
        if !need_faces
            && !need_edges
            && !need_pick
            && !need_mask
            && !need_rep_faces
            && !need_rep_edges
            && !need_rep_mask
        {
            return;
        }
        let storage = self.storage;
        let need_smooth = demand.has_smooth_faces || (demand.has_flat_faces && flat_wgsl.is_none());
        let need_flat = demand.has_flat_faces && flat_wgsl.is_some();
        let use_section_aa =
            demand.has_clip_planes && demand.antialiased_section && self.section_aa.is_some();

        let slot_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<u32>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![3 => Uint32],
        };
        let rep_slot_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<u32>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![3 => Uint32],
        };

        // 1. Normal packed / storage color pipelines.
        if need_faces || need_edges {
            let mut buffers = vertex_layout.buffers();
            buffers.push(Some(slot_layout.clone()));
            if !demand.has_clip_planes {
                let want_unclipped_faces = need_faces
                    && demand.need_non_cull_faces
                    && need_smooth
                    && self.unclipped.faces.is_none();
                let want_unclipped_cull = need_faces
                    && demand.need_cull_faces
                    && need_smooth
                    && self.unclipped_cull.is_none();
                let want_unclipped_edges = need_edges && self.unclipped.edges.is_none();
                let want_flat_unclipped = need_faces
                    && demand.need_non_cull_faces
                    && need_flat
                    && self.flat_unclipped.is_none();
                let want_flat_cull = need_faces
                    && demand.need_cull_faces
                    && need_flat
                    && self.flat_unclipped_cull.is_none();
                if want_unclipped_faces || want_unclipped_cull || want_unclipped_edges {
                    self.ensure_shader(ctx.device, base_wgsl);
                }
                if (want_flat_unclipped || want_flat_cull)
                    && let Some(fw) = flat_wgsl
                {
                    self.ensure_flat_shader(ctx.device, fw);
                }
                if want_unclipped_faces
                    || want_unclipped_cull
                    || want_unclipped_edges
                    || want_flat_unclipped
                    || want_flat_cull
                {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let _profile = iletki_wgpu::profiling::scope("pipelines.storage_color");
                    if want_unclipped_faces && let Some(sh) = self.shader.as_ref() {
                        self.unclipped.faces = Some(Self::face_only(
                            ctx,
                            sh,
                            &self.pipeline_layout,
                            &buffers,
                            None,
                            true,
                            storage,
                        ));
                    }
                    if want_unclipped_cull && let Some(sh) = self.shader.as_ref() {
                        self.unclipped_cull = Some(Self::face_only_cull(
                            ctx,
                            sh,
                            &self.pipeline_layout,
                            &buffers,
                            storage,
                        ));
                    }
                    if want_unclipped_edges && let Some(sh) = self.shader.as_ref() {
                        self.unclipped.edges = Some(Self::edge_only(
                            ctx,
                            sh,
                            &self.pipeline_layout,
                            &buffers,
                            None,
                            true,
                            storage,
                        ));
                    }
                    if want_flat_unclipped && let Some(sh) = self.flat_shader.as_ref() {
                        self.flat_unclipped = Some(Self::face_only(
                            ctx,
                            sh,
                            &self.pipeline_layout,
                            &buffers,
                            None,
                            true,
                            storage,
                        ));
                    }
                    if want_flat_cull && let Some(sh) = self.flat_shader.as_ref() {
                        self.flat_unclipped_cull = Some(Self::face_only_cull(
                            ctx,
                            sh,
                            &self.pipeline_layout,
                            &buffers,
                            storage,
                        ));
                    }
                }
            } else if let Some(aa) = self.section_aa.filter(|_| use_section_aa) {
                let want_sec_faces = need_faces
                    && need_smooth
                    && self.section.as_ref().is_none_or(|s| s.faces.is_none());
                let want_sec_edges =
                    need_edges && self.section.as_ref().is_none_or(|s| s.edges.is_none());
                let want_flat_sec = need_faces && need_flat && self.flat_section.is_none();
                if want_sec_faces || want_sec_edges {
                    self.ensure_section_shader(ctx.device, base_wgsl);
                }
                if want_flat_sec && let Some(fw) = flat_wgsl {
                    self.ensure_flat_section_shader(ctx.device, fw, use_either);
                }
                if want_sec_faces || want_sec_edges || want_flat_sec {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let _profile = iletki_wgpu::profiling::scope("pipelines.storage_section");
                    if want_sec_faces || want_sec_edges {
                        let sec = self.section.get_or_insert_with(ColorPipelines::default);
                        if want_sec_faces && let Some(sh) = self.section_shader.as_ref() {
                            sec.faces = Some(Self::face_only(
                                ctx,
                                sh,
                                &self.pipeline_layout,
                                &buffers,
                                Some(aa),
                                false,
                                storage,
                            ));
                        }
                        if want_sec_edges && let Some(sh) = self.section_shader.as_ref() {
                            sec.edges = Some(Self::edge_only(
                                ctx,
                                sh,
                                &self.pipeline_layout,
                                &buffers,
                                Some(aa),
                                false,
                                storage,
                            ));
                        }
                    }
                    if want_flat_sec && let Some(sh) = self.flat_section_shader.as_ref() {
                        self.flat_section = Some(Self::face_only(
                            ctx,
                            sh,
                            &self.pipeline_layout,
                            &buffers,
                            Some(aa),
                            false,
                            storage,
                        ));
                    }
                }
            } else {
                let want_base_faces = need_faces && need_smooth && self.base.faces.is_none();
                let want_base_edges = need_edges && self.base.edges.is_none();
                let want_flat_base = need_faces && need_flat && self.flat_base.is_none();
                if want_base_faces || want_base_edges {
                    self.ensure_shader(ctx.device, base_wgsl);
                }
                if want_flat_base && let Some(fw) = flat_wgsl {
                    self.ensure_flat_shader(ctx.device, fw);
                }
                if want_base_faces || want_base_edges || want_flat_base {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let _profile = iletki_wgpu::profiling::scope("pipelines.storage_color");
                    if want_base_faces && let Some(sh) = self.shader.as_ref() {
                        self.base.faces = Some(Self::face_only(
                            ctx,
                            sh,
                            &self.pipeline_layout,
                            &buffers,
                            None,
                            false,
                            storage,
                        ));
                    }
                    if want_base_edges && let Some(sh) = self.shader.as_ref() {
                        self.base.edges = Some(Self::edge_only(
                            ctx,
                            sh,
                            &self.pipeline_layout,
                            &buffers,
                            None,
                            false,
                            storage,
                        ));
                    }
                    if want_flat_base && let Some(sh) = self.flat_shader.as_ref() {
                        self.flat_base = Some(Self::face_only(
                            ctx,
                            sh,
                            &self.pipeline_layout,
                            &buffers,
                            None,
                            false,
                            storage,
                        ));
                    }
                }
            }
        }

        // 2. Repeated packed / storage color + mask pipelines.
        let need_rep_pick =
            storage && need_pick && self.pick_supported && demand.need_repeated_faces;
        if need_rep_faces || need_rep_edges || (need_rep_mask && storage) || need_rep_pick {
            if self.repeated.is_none() {
                let slots = (0..face_batch::OBJECTS as u32).collect::<Vec<_>>();
                self.repeated = Some(RepeatedPipelines {
                    base: ColorPipelines::default(),
                    unclipped: ColorPipelines::default(),
                    unclipped_cull: None,
                    flat_base: None,
                    flat_unclipped: None,
                    flat_unclipped_cull: None,
                    section: None,
                    flat_section: None,
                    slots: ctx
                        .device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("iletki-3d repeated geometry slots"),
                            contents: bytemuck::cast_slice(&slots),
                            usage: wgpu::BufferUsages::VERTEX,
                        }),
                    mask: None,
                    multisampled_mask: None,
                    section_mask: None,
                    pick_vert: None,
                    pick_vert_unclipped: None,
                    pick_inst: None,
                    pick_inst_unclipped: None,
                    pick_composed: None,
                    pick_composed_unclipped: None,
                });
            }
            if need_rep_faces || need_rep_edges {
                let mut buffers = vertex_layout.buffers();
                buffers.push(Some(rep_slot_layout.clone()));
                if !demand.has_clip_planes {
                    let (want_uf, want_uc, want_ue, want_fu, want_fc) =
                        if let Some(r) = self.repeated.as_ref() {
                            (
                                need_rep_faces
                                    && demand.need_non_cull_faces
                                    && need_smooth
                                    && r.unclipped.faces.is_none(),
                                need_rep_faces
                                    && demand.need_cull_faces
                                    && need_smooth
                                    && r.unclipped_cull.is_none(),
                                need_rep_edges && r.unclipped.edges.is_none(),
                                need_rep_faces
                                    && demand.need_non_cull_faces
                                    && need_flat
                                    && r.flat_unclipped.is_none(),
                                need_rep_faces
                                    && demand.need_cull_faces
                                    && need_flat
                                    && r.flat_unclipped_cull.is_none(),
                            )
                        } else {
                            (false, false, false, false, false)
                        };
                    if want_uf || want_uc || want_ue {
                        self.ensure_shader(ctx.device, base_wgsl);
                    }
                    if (want_fu || want_fc)
                        && let Some(fw) = flat_wgsl
                    {
                        self.ensure_flat_shader(ctx.device, fw);
                    }
                    if (want_uf || want_uc || want_ue || want_fu || want_fc)
                        && let Some(rep) = self.repeated.as_mut()
                    {
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        let _profile = iletki_wgpu::profiling::scope("pipelines.storage_color");
                        if want_uf && let Some(sh) = self.shader.as_ref() {
                            rep.unclipped.faces = Some(Self::face_only(
                                ctx,
                                sh,
                                &self.pipeline_layout,
                                &buffers,
                                None,
                                true,
                                storage,
                            ));
                        }
                        if want_uc && let Some(sh) = self.shader.as_ref() {
                            rep.unclipped_cull = Some(Self::face_only_cull(
                                ctx,
                                sh,
                                &self.pipeline_layout,
                                &buffers,
                                storage,
                            ));
                        }
                        if want_ue && let Some(sh) = self.shader.as_ref() {
                            rep.unclipped.edges = Some(Self::edge_only(
                                ctx,
                                sh,
                                &self.pipeline_layout,
                                &buffers,
                                None,
                                true,
                                storage,
                            ));
                        }
                        if want_fu && let Some(sh) = self.flat_shader.as_ref() {
                            rep.flat_unclipped = Some(Self::face_only(
                                ctx,
                                sh,
                                &self.pipeline_layout,
                                &buffers,
                                None,
                                true,
                                storage,
                            ));
                        }
                        if want_fc && let Some(sh) = self.flat_shader.as_ref() {
                            rep.flat_unclipped_cull = Some(Self::face_only_cull(
                                ctx,
                                sh,
                                &self.pipeline_layout,
                                &buffers,
                                storage,
                            ));
                        }
                    }
                } else if let Some(aa) = self.section_aa.filter(|_| use_section_aa) {
                    let (want_sf, want_se, want_fs) = if let Some(r) = self.repeated.as_ref() {
                        (
                            need_rep_faces
                                && need_smooth
                                && r.section.as_ref().is_none_or(|s| s.faces.is_none()),
                            need_rep_edges && r.section.as_ref().is_none_or(|s| s.edges.is_none()),
                            need_rep_faces && need_flat && r.flat_section.is_none(),
                        )
                    } else {
                        (false, false, false)
                    };
                    if want_sf || want_se {
                        self.ensure_section_shader(ctx.device, base_wgsl);
                    }
                    if want_fs && let Some(fw) = flat_wgsl {
                        self.ensure_flat_section_shader(ctx.device, fw, use_either);
                    }
                    if (want_sf || want_se || want_fs)
                        && let Some(rep) = self.repeated.as_mut()
                    {
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        let _profile = iletki_wgpu::profiling::scope("pipelines.storage_section");
                        if want_sf || want_se {
                            let sec = rep.section.get_or_insert_with(ColorPipelines::default);
                            if want_sf && let Some(sh) = self.section_shader.as_ref() {
                                sec.faces = Some(Self::face_only(
                                    ctx,
                                    sh,
                                    &self.pipeline_layout,
                                    &buffers,
                                    Some(aa),
                                    false,
                                    storage,
                                ));
                            }
                            if want_se && let Some(sh) = self.section_shader.as_ref() {
                                sec.edges = Some(Self::edge_only(
                                    ctx,
                                    sh,
                                    &self.pipeline_layout,
                                    &buffers,
                                    Some(aa),
                                    false,
                                    storage,
                                ));
                            }
                        }
                        if want_fs && let Some(sh) = self.flat_section_shader.as_ref() {
                            rep.flat_section = Some(Self::face_only(
                                ctx,
                                sh,
                                &self.pipeline_layout,
                                &buffers,
                                Some(aa),
                                false,
                                storage,
                            ));
                        }
                    }
                } else {
                    let (want_bf, want_be, want_fb) = if let Some(r) = self.repeated.as_ref() {
                        (
                            need_rep_faces && need_smooth && r.base.faces.is_none(),
                            need_rep_edges && r.base.edges.is_none(),
                            need_rep_faces && need_flat && r.flat_base.is_none(),
                        )
                    } else {
                        (false, false, false)
                    };
                    if want_bf || want_be {
                        self.ensure_shader(ctx.device, base_wgsl);
                    }
                    if want_fb && let Some(fw) = flat_wgsl {
                        self.ensure_flat_shader(ctx.device, fw);
                    }
                    if (want_bf || want_be || want_fb)
                        && let Some(rep) = self.repeated.as_mut()
                    {
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        let _profile = iletki_wgpu::profiling::scope("pipelines.storage_color");
                        if want_bf && let Some(sh) = self.shader.as_ref() {
                            rep.base.faces = Some(Self::face_only(
                                ctx,
                                sh,
                                &self.pipeline_layout,
                                &buffers,
                                None,
                                false,
                                storage,
                            ));
                        }
                        if want_be && let Some(sh) = self.shader.as_ref() {
                            rep.base.edges = Some(Self::edge_only(
                                ctx,
                                sh,
                                &self.pipeline_layout,
                                &buffers,
                                None,
                                false,
                                storage,
                            ));
                        }
                        if want_fb && let Some(sh) = self.flat_shader.as_ref() {
                            rep.flat_base = Some(Self::face_only(
                                ctx,
                                sh,
                                &self.pipeline_layout,
                                &buffers,
                                None,
                                false,
                                storage,
                            ));
                        }
                    }
                }
            }
            if need_rep_mask && storage {
                let want_m1 = self.repeated.as_ref().is_some_and(|r| r.mask.is_none());
                let want_m4 = ctx.msaa_samples == 4
                    && !use_section_aa
                    && self
                        .repeated
                        .as_ref()
                        .is_some_and(|r| r.multisampled_mask.is_none());
                let want_ms = ctx.msaa_samples == 4
                    && use_section_aa
                    && self
                        .repeated
                        .as_ref()
                        .is_some_and(|r| r.section_mask.is_none());
                if want_m1 || want_m4 {
                    self.ensure_shader(ctx.device, base_wgsl);
                }
                if want_ms {
                    self.ensure_section_shader(ctx.device, base_wgsl);
                }
                if (want_m1 || want_m4 || want_ms)
                    && let Some(rep) = self.repeated.as_mut()
                {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let _profile = iletki_wgpu::profiling::scope("pipelines.storage_pick_mask");
                    let mask_buffers = [
                        Some(vertex_layout.position()),
                        Some(rep_slot_layout.clone()),
                    ];
                    if want_m1 && let Some(sh) = self.shader.as_ref() {
                        rep.mask = Some(mask_pipeline(
                            ctx,
                            sh,
                            "vs_mask_storage",
                            "fs_mask",
                            1,
                            &self.pipeline_layout,
                            &mask_buffers,
                        ));
                    }
                    if want_m4 && let Some(sh) = self.shader.as_ref() {
                        rep.multisampled_mask = Some(mask_pipeline(
                            ctx,
                            sh,
                            "vs_mask_storage",
                            "fs_mask",
                            4,
                            &self.pipeline_layout,
                            &mask_buffers,
                        ));
                    }
                    if want_ms
                        && let (Some(aa), Some(sh)) =
                            (self.section_aa, self.section_shader.as_ref())
                    {
                        let (vertex, fragment) = match aa {
                            SectionAa::Sampled => {
                                ("vs_mask_storage_sampled", "fs_mask_sampled_pos")
                            }
                            SectionAa::Raster => ("vs_mask_storage_raster", "fs_mask_unclipped"),
                        };
                        rep.section_mask = Some(mask_pipeline(
                            ctx,
                            sh,
                            vertex,
                            fragment,
                            4,
                            &self.pipeline_layout,
                            &mask_buffers,
                        ));
                    }
                }
            }
        }

        // 3. Outline mask pipelines for normal packed / storage pages.
        if need_mask {
            let want_m1 = self.mask.is_none();
            let want_m4 =
                ctx.msaa_samples == 4 && !use_section_aa && self.multisampled_mask.is_none();
            let want_ms = ctx.msaa_samples == 4 && use_section_aa && self.section_mask.is_none();
            if want_m1 || want_m4 {
                self.ensure_shader(ctx.device, base_wgsl);
            }
            if want_ms {
                self.ensure_section_shader(ctx.device, base_wgsl);
            }
            if want_m1 || want_m4 || want_ms {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _profile = iletki_wgpu::profiling::scope("pipelines.storage_pick_mask");
                let mask_vs = if storage {
                    "vs_mask_storage"
                } else {
                    "vs_mask_batched"
                };
                let mask_buffers = if storage {
                    vec![Some(vertex_layout.position()), Some(slot_layout.clone())]
                } else {
                    let mut b = vertex_layout.buffers();
                    b.push(Some(slot_layout.clone()));
                    b
                };
                if want_m1 && let Some(sh) = self.shader.as_ref() {
                    self.mask = Some(mask_pipeline(
                        ctx,
                        sh,
                        mask_vs,
                        "fs_mask",
                        1,
                        &self.pipeline_layout,
                        &mask_buffers,
                    ));
                }
                if want_m4 && let Some(sh) = self.shader.as_ref() {
                    self.multisampled_mask = Some(mask_pipeline(
                        ctx,
                        sh,
                        mask_vs,
                        "fs_mask",
                        4,
                        &self.pipeline_layout,
                        &mask_buffers,
                    ));
                }
                if want_ms
                    && let (Some(aa), Some(sh)) = (self.section_aa, self.section_shader.as_ref())
                {
                    let (vertex, fragment) = match (storage, aa) {
                        (false, SectionAa::Sampled) => {
                            ("vs_mesh_batched_sampled", "fs_mask_sampled")
                        }
                        (false, SectionAa::Raster) => {
                            ("vs_mesh_batched_raster", "fs_mask_unclipped")
                        }
                        (true, SectionAa::Sampled) => {
                            ("vs_mask_storage_sampled", "fs_mask_sampled_pos")
                        }
                        (true, SectionAa::Raster) => {
                            ("vs_mask_storage_raster", "fs_mask_unclipped")
                        }
                    };
                    self.section_mask = Some(mask_pipeline(
                        ctx,
                        sh,
                        vertex,
                        fragment,
                        4,
                        &self.pipeline_layout,
                        &mask_buffers,
                    ));
                }
            }
        }

        // 4. Pick pipelines.
        if need_pick && self.pick_supported {
            let want_clipped = demand.has_clip_planes && self.pick.is_none();
            let want_unclipped = !demand.has_clip_planes && self.pick_unclipped.is_none();
            if want_clipped || want_unclipped {
                self.ensure_shader(ctx.device, base_wgsl);
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _profile = iletki_wgpu::profiling::scope("pipelines.storage_pick_mask");
                let pick_vs = if storage {
                    "vs_pick_storage"
                } else {
                    "vs_pick_batched"
                };
                let id_layout = wgpu::VertexBufferLayout {
                    array_stride: size_of::<[u32; 2]>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![4 => Uint32x2],
                };
                let pick_buffers = [
                    Some(vertex_layout.position()),
                    Some(slot_layout),
                    Some(id_layout),
                ];
                if want_clipped && let Some(sh) = self.shader.as_ref() {
                    self.pick = Some(pick_pipeline(
                        ctx,
                        sh,
                        pick_vs,
                        "fs_pick",
                        &self.pipeline_layout,
                        &pick_buffers,
                    ));
                }
                if want_unclipped && let Some(sh) = self.shader.as_ref() {
                    self.pick_unclipped = Some(pick_pipeline(
                        ctx,
                        sh,
                        pick_vs,
                        "fs_pick_unclipped",
                        &self.pipeline_layout,
                        &pick_buffers,
                    ));
                }
            }
            if need_rep_pick {
                let want_clipped = demand.has_clip_planes
                    && self.repeated.as_ref().is_some_and(|r| {
                        r.pick_vert.is_none() || r.pick_inst.is_none() || r.pick_composed.is_none()
                    });
                let want_unclipped = !demand.has_clip_planes
                    && self.repeated.as_ref().is_some_and(|r| {
                        r.pick_vert_unclipped.is_none()
                            || r.pick_inst_unclipped.is_none()
                            || r.pick_composed_unclipped.is_none()
                    });
                if want_clipped || want_unclipped {
                    self.ensure_shader(ctx.device, base_wgsl);
                    if let (Some(sh), Some(rep)) = (self.shader.as_ref(), self.repeated.as_mut()) {
                        let vert_id_layout = wgpu::VertexBufferLayout {
                            array_stride: size_of::<[u32; 2]>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &wgpu::vertex_attr_array![4 => Uint32x2],
                        };
                        let inst_slot_pick_layout = wgpu::VertexBufferLayout {
                            array_stride: size_of::<[u32; 3]>() as u64,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &wgpu::vertex_attr_array![3 => Uint32, 4 => Uint32x2],
                        };
                        let composed_vert_id_layout = wgpu::VertexBufferLayout {
                            array_stride: size_of::<[u32; 2]>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &wgpu::vertex_attr_array![5 => Uint32x2],
                        };
                        let vert_bufs = [
                            Some(vertex_layout.position()),
                            Some(rep_slot_layout),
                            Some(vert_id_layout),
                        ];
                        let inst_bufs = [
                            Some(vertex_layout.position()),
                            Some(inst_slot_pick_layout.clone()),
                        ];
                        let composed_bufs = [
                            Some(vertex_layout.position()),
                            Some(inst_slot_pick_layout),
                            Some(composed_vert_id_layout),
                        ];
                        if want_clipped {
                            if rep.pick_vert.is_none() {
                                rep.pick_vert = Some(pick_pipeline(
                                    ctx,
                                    sh,
                                    "vs_pick_storage",
                                    "fs_pick",
                                    &self.pipeline_layout,
                                    &vert_bufs,
                                ));
                            }
                            if rep.pick_inst.is_none() {
                                rep.pick_inst = Some(pick_pipeline(
                                    ctx,
                                    sh,
                                    "vs_pick_storage",
                                    "fs_pick",
                                    &self.pipeline_layout,
                                    &inst_bufs,
                                ));
                            }
                            if rep.pick_composed.is_none() {
                                rep.pick_composed = Some(pick_pipeline(
                                    ctx,
                                    sh,
                                    "vs_pick_storage_composed",
                                    "fs_pick",
                                    &self.pipeline_layout,
                                    &composed_bufs,
                                ));
                            }
                        }
                        if want_unclipped {
                            if rep.pick_vert_unclipped.is_none() {
                                rep.pick_vert_unclipped = Some(pick_pipeline(
                                    ctx,
                                    sh,
                                    "vs_pick_storage",
                                    "fs_pick_unclipped",
                                    &self.pipeline_layout,
                                    &vert_bufs,
                                ));
                            }
                            if rep.pick_inst_unclipped.is_none() {
                                rep.pick_inst_unclipped = Some(pick_pipeline(
                                    ctx,
                                    sh,
                                    "vs_pick_storage",
                                    "fs_pick_unclipped",
                                    &self.pipeline_layout,
                                    &inst_bufs,
                                ));
                            }
                            if rep.pick_composed_unclipped.is_none() {
                                rep.pick_composed_unclipped = Some(pick_pipeline(
                                    ctx,
                                    sh,
                                    "vs_pick_storage_composed",
                                    "fs_pick_unclipped",
                                    &self.pipeline_layout,
                                    &composed_bufs,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn select_cull_faces(
        &self,
        has_clip_planes: bool,
        backface_culling: bool,
    ) -> Option<CullFacePipelines<'_>> {
        if has_clip_planes || !backface_culling {
            return None;
        }
        let smooth = self.unclipped_cull.as_ref();
        let flat = self.flat_unclipped_cull.as_ref();
        let repeated_smooth = self
            .repeated
            .as_ref()
            .and_then(|r| r.unclipped_cull.as_ref());
        let repeated_flat = self
            .repeated
            .as_ref()
            .and_then(|r| r.flat_unclipped_cull.as_ref());
        (smooth.is_some() || flat.is_some() || repeated_smooth.is_some() || repeated_flat.is_some())
            .then_some(CullFacePipelines {
                smooth,
                flat,
                repeated_smooth,
                repeated_flat,
            })
    }

    pub(crate) fn select_color(
        &self,
        has_clip_planes: bool,
        antialiased_section: bool,
    ) -> (Option<&ColorPipelines>, Option<&wgpu::RenderPipeline>) {
        if !has_clip_planes {
            (Some(&self.unclipped), self.flat_unclipped.as_ref())
        } else if antialiased_section && self.section_aa.is_some() {
            (self.section.as_ref(), self.flat_section.as_ref())
        } else {
            (Some(&self.base), self.flat_base.as_ref())
        }
    }

    pub(crate) fn select_repeated(
        &self,
        has_clip_planes: bool,
        antialiased_section: bool,
    ) -> Option<(
        Option<&ColorPipelines>,
        Option<&wgpu::RenderPipeline>,
        &wgpu::Buffer,
    )> {
        let repeated = self.repeated.as_ref()?;
        if !has_clip_planes {
            Some((
                Some(&repeated.unclipped),
                repeated.flat_unclipped.as_ref(),
                &repeated.slots,
            ))
        } else if antialiased_section && self.section_aa.is_some() {
            Some((
                repeated.section.as_ref(),
                repeated.flat_section.as_ref(),
                &repeated.slots,
            ))
        } else {
            Some((
                Some(&repeated.base),
                repeated.flat_base.as_ref(),
                &repeated.slots,
            ))
        }
    }
}

impl ScenePipelines {
    pub(crate) fn matches<W>(
        &self,
        ctx: &PrepareCtx<'_, W>,
        want_storage: bool,
        custom_lighting: bool,
    ) -> bool {
        self.custom_lighting == custom_lighting
            && self.format == ctx.color_format
            && self.depth_format == ctx.depth_format
            && self.msaa == ctx.msaa_samples
            && self.storage.is_some() == want_storage
    }

    pub(crate) const fn supports_multisampled_mask(&self) -> bool {
        self.msaa == 4
    }

    pub(crate) fn build<W>(
        ctx: &PrepareCtx<'_, W>,
        want_storage: bool,
        globals_layout: &wgpu::BindGroupLayout,
        custom_lighting: bool,
        depth_write: bool,
        face_bias: u32,
    ) -> Self {
        let section_aa = SectionAa::for_viewport(ctx);
        let flat_support =
            provoking::detect_flat_support_with_cache(ctx.device, ctx.queue, ctx.pipeline_cache());
        let use_either = flat_support.is_some_and(|s| s.use_either)
            || ctx.device.adapter_info().backend == wgpu::Backend::Gl;
        let dynamic_uniforms = ctx
            .device
            .limits()
            .max_dynamic_uniform_buffers_per_pipeline_layout
            > 0;
        let object_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iletki-3d object layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: dynamic_uniforms,
                        min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                            ObjectUniforms,
                        >()
                            as u64),
                    },
                    count: None,
                }],
            });
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iletki-3d mesh pipeline layout"),
                bind_group_layouts: &[
                    Some(ctx.camera_bind_group_layout),
                    Some(&object_layout),
                    None,
                    Some(globals_layout),
                ],
                immediate_size: 0,
            });
        let vertex_layout = VertexLayout::for_device(ctx.device);
        let storage =
            want_storage.then(|| PackedPipelines::new_lazy(ctx, true, globals_layout, section_aa));
        let packed = (!want_storage && PageBuilder::supports(ctx.device))
            .then(|| PackedPipelines::new_lazy(ctx, false, globals_layout, section_aa));

        Self {
            format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa: ctx.msaa_samples,
            vertex_layout,
            flat_support,
            use_either,
            section_aa,
            object_layout,
            globals_layout: globals_layout.clone(),
            custom_lighting,
            depth_write,
            face_bias,
            depth_role: depth_prepass::Role::Shaded,
            wide_edges_supported: crate::wide_edges::supports(ctx.device),
            pipeline_layout,
            unclipped_mask: None,
            dynamic_uniforms,
            base_wgsl: None,
            flat_wgsl: None,
            direct_shader: None,
            direct_flat_shader: None,
            direct_section_shader: None,
            direct_flat_section_shader: None,
            lit: None,
            lit_unclipped: None,
            lit_unclipped_cull: None,
            lit_flat: None,
            lit_flat_unclipped: None,
            lit_flat_unclipped_cull: None,
            packed,
            storage,
            select: None,
            materials: None,
            section: None,
            edge: None,
            edge_unclipped: None,
            mask: None,
            multisampled_mask: None,
            pick: None,
            pick_unclipped: None,
            pick_object: None,
            pick_object_unclipped: None,
            uniform_color: None,
        }
    }

    /// Creates a lazy depth-read-only (`depth_write = false`, `face_bias = 0`) sibling sharing
    /// every `@group(1)`/`@group(3)` bind group layout with `self` for sorted alpha blending.
    pub(crate) fn new_depth_read_only_sharing_layouts(&self) -> Self {
        Self {
            format: self.format,
            depth_format: self.depth_format,
            msaa: self.msaa,
            vertex_layout: self.vertex_layout,
            flat_support: self.flat_support,
            use_either: self.use_either,
            section_aa: self.section_aa,
            object_layout: self.object_layout.clone(),
            globals_layout: self.globals_layout.clone(),
            custom_lighting: self.custom_lighting,
            depth_write: false,
            face_bias: 0,
            depth_role: depth_prepass::Role::Shaded,
            wide_edges_supported: self.wide_edges_supported,
            pipeline_layout: self.pipeline_layout.clone(),
            unclipped_mask: None,
            dynamic_uniforms: self.dynamic_uniforms,
            base_wgsl: None,
            flat_wgsl: None,
            direct_shader: None,
            direct_flat_shader: None,
            direct_section_shader: None,
            direct_flat_section_shader: None,
            lit: None,
            lit_unclipped: None,
            lit_unclipped_cull: None,
            lit_flat: None,
            lit_flat_unclipped: None,
            lit_flat_unclipped_cull: None,
            packed: self
                .packed
                .as_ref()
                .map(PackedPipelines::new_lazy_sharing_layouts),
            storage: self
                .storage
                .as_ref()
                .map(PackedPipelines::new_lazy_sharing_layouts),
            select: None,
            materials: None,
            section: None,
            edge: None,
            edge_unclipped: None,
            mask: None,
            multisampled_mask: None,
            pick: None,
            pick_unclipped: None,
            pick_object: None,
            pick_object_unclipped: None,
            uniform_color: None,
        }
    }

    /// Creates a lazy sibling with another [`depth_prepass::Role`], sharing every bind group layout with `self`. Its face
    /// pipelines keep the depth writes, bias and culling of `self`, so they rasterize the same
    /// depth; its edge pipelines match those of `self`.
    pub(crate) fn new_depth_prepass_sharing_layouts(&self, role: depth_prepass::Role) -> Self {
        Self {
            depth_write: self.depth_write,
            face_bias: self.face_bias,
            depth_role: role,
            ..self.new_depth_read_only_sharing_layouts()
        }
    }

    /// A lazy sibling with the same states, layouts and role whose direct and single-chunk
    /// storage-repeated face pipelines read [`VertexLayout::SeparateUniformColor`].
    fn new_uniform_color_sibling(&self) -> Self {
        Self {
            vertex_layout: VertexLayout::SeparateUniformColor,
            depth_write: self.depth_write,
            face_bias: self.face_bias,
            depth_role: self.depth_role,
            packed: None,
            ..self.new_depth_read_only_sharing_layouts()
        }
    }

    /// The uniform-colour variant of the face pipeline `pl` of `self`, when the sibling has it
    /// (direct lit/select/section and storage-repeated lit/select/section families).
    pub(crate) fn uniform_color_variant(
        &self,
        pl: &wgpu::RenderPipeline,
    ) -> Option<&wgpu::RenderPipeline> {
        let sibling = self.uniform_color.as_deref()?;
        fn pairs<'a>(
            pl: &wgpu::RenderPipeline,
            a: &Option<wgpu::RenderPipeline>,
            b: &'a Option<wgpu::RenderPipeline>,
        ) -> Option<&'a wgpu::RenderPipeline> {
            a.as_ref().filter(|a| *a == pl).and(b.as_ref())
        }
        let pairs = |a, b| pairs(pl, a, b);
        let lit = [
            (&self.lit, &sibling.lit),
            (&self.lit_unclipped, &sibling.lit_unclipped),
            (&self.lit_unclipped_cull, &sibling.lit_unclipped_cull),
            (&self.lit_flat, &sibling.lit_flat),
            (&self.lit_flat_unclipped, &sibling.lit_flat_unclipped),
            (
                &self.lit_flat_unclipped_cull,
                &sibling.lit_flat_unclipped_cull,
            ),
        ];
        if let Some(found) = lit.into_iter().find_map(|(a, b)| pairs(a, b)) {
            return Some(found);
        }
        if let (Some(a), Some(b)) = (&self.section, &sibling.section)
            && let Some(found) = pairs(&a.lit, &b.lit).or_else(|| pairs(&a.lit_flat, &b.lit_flat))
        {
            return Some(found);
        }
        if let (Some(a), Some(b)) = (
            self.storage.as_ref().and_then(|s| s.repeated.as_ref()),
            sibling.storage.as_ref().and_then(|s| s.repeated.as_ref()),
        ) {
            let rep_pairs = [
                (&a.base.faces, &b.base.faces),
                (&a.unclipped.faces, &b.unclipped.faces),
                (&a.unclipped_cull, &b.unclipped_cull),
                (&a.flat_base, &b.flat_base),
                (&a.flat_unclipped, &b.flat_unclipped),
                (&a.flat_unclipped_cull, &b.flat_unclipped_cull),
                (&a.flat_section, &b.flat_section),
            ];
            if let Some(found) = rep_pairs.into_iter().find_map(|(pa, pb)| pairs(pa, pb)) {
                return Some(found);
            }
            if let (Some(sa), Some(sb)) = (&a.section, &b.section)
                && let Some(found) = pairs(&sa.faces, &sb.faces)
            {
                return Some(found);
            }
        }
        let (a, b) = (self.select.as_ref()?, sibling.select.as_ref()?);
        let select = [
            (&a.lit, &b.lit),
            (&a.lit_unclipped, &b.lit_unclipped),
            (&a.lit_unclipped_cull, &b.lit_unclipped_cull),
            (&a.lit_flat, &b.lit_flat),
            (&a.lit_flat_unclipped, &b.lit_flat_unclipped),
            (&a.lit_flat_unclipped_cull, &b.lit_flat_unclipped_cull),
        ];
        if let Some(found) = select.into_iter().find_map(|(pa, pb)| pairs(pa, pb)) {
            return Some(found);
        }
        if let (Some(sa), Some(sb)) = (&a.section, &b.section)
            && let Some(found) =
                pairs(&sa.lit, &sb.lit).or_else(|| pairs(&sa.lit_flat, &sb.lit_flat))
        {
            return Some(found);
        }
        let (ra, rb) = (
            a.storage.as_ref().and_then(|s| s.repeated.as_ref())?,
            b.storage.as_ref().and_then(|s| s.repeated.as_ref())?,
        );
        let sel_rep_pairs = [
            (&ra.base.faces, &rb.base.faces),
            (&ra.unclipped.faces, &rb.unclipped.faces),
            (&ra.unclipped_cull, &rb.unclipped_cull),
            (&ra.flat_base, &rb.flat_base),
            (&ra.flat_unclipped, &rb.flat_unclipped),
            (&ra.flat_unclipped_cull, &rb.flat_unclipped_cull),
            (&ra.flat_section, &rb.flat_section),
        ];
        if let Some(found) = sel_rep_pairs.into_iter().find_map(|(pa, pb)| pairs(pa, pb)) {
            return Some(found);
        }
        let (sa, sb) = (ra.section.as_ref()?, rb.section.as_ref()?);
        pairs(&sa.faces, &sb.faces)
    }

    fn ensure_base_wgsl(&mut self) {
        if self.base_wgsl.is_none() {
            let custom_lighting = self.custom_lighting;
            let use_either = self.use_either;
            self.base_wgsl = Some(provoking::adapt_flat_sampling(
                &format!(
                    "{CAMERA_WGSL}\n{}",
                    crate::globals::mesh3d_with_globals(custom_lighting)
                ),
                use_either,
            ));
        }
    }

    fn ensure_flat_wgsl(&mut self) {
        if self.flat_support.is_none() || self.flat_wgsl.is_some() {
            return;
        }
        self.ensure_base_wgsl();
        if let Some(base) = self.base_wgsl.as_deref() {
            self.flat_wgsl = Some(provoking::make_flat_color_wgsl(base, self.use_either));
        }
    }

    fn ensure_direct_shader(&mut self, device: &wgpu::Device) {
        if self.direct_shader.is_none() {
            self.ensure_base_wgsl();
            if let Some(wgsl) = self.base_wgsl.as_deref() {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _profile = iletki_wgpu::profiling::scope("pipelines.direct_shaders");
                self.direct_shader =
                    Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("iletki-3d mesh shader"),
                        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
                    }));
            }
        }
    }

    fn ensure_direct_flat_shader(&mut self, device: &wgpu::Device) {
        if self.flat_support.is_none() || self.direct_flat_shader.is_some() {
            return;
        }
        self.ensure_flat_wgsl();
        if let Some(source) = self.flat_wgsl.as_deref() {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("pipelines.direct_shaders");
            self.direct_flat_shader =
                Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d flat mesh shader"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                }));
        }
    }

    fn ensure_direct_section_shader(&mut self, device: &wgpu::Device) {
        let Some(aa) = self.section_aa else {
            return;
        };
        if self.direct_section_shader.is_none() {
            self.ensure_base_wgsl();
            if let Some(wgsl) = self.base_wgsl.as_deref() {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _profile = iletki_wgpu::profiling::scope("pipelines.direct_section");
                self.direct_section_shader = Some(aa.shader(
                    device,
                    wgsl,
                    include_str!("shaders/mesh3d_sampled.wgsl"),
                    include_str!("shaders/mesh3d_raster.wgsl"),
                ));
            }
        }
    }

    fn ensure_direct_flat_section_shader(&mut self, device: &wgpu::Device) {
        let Some(aa) = self.section_aa else {
            return;
        };
        if self.flat_support.is_none() || self.direct_flat_section_shader.is_some() {
            return;
        }
        self.ensure_flat_wgsl();
        if let Some(fw) = self.flat_wgsl.as_deref() {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("pipelines.direct_section");
            let raw = aa.shader_source(
                fw,
                include_str!("shaders/mesh3d_sampled.wgsl"),
                include_str!("shaders/mesh3d_raster.wgsl"),
            );
            let flat_src = provoking::make_flat_color_wgsl(&raw, self.use_either);
            self.direct_flat_section_shader =
                Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d flat section shader"),
                    source: wgpu::ShaderSource::Wgsl(flat_src.into()),
                }));
        }
    }

    /// Compiles only the shader modules and render pipelines missing for `demand`.
    pub(crate) fn ensure_for_demand<W>(&mut self, ctx: &PrepareCtx<'_, W>, demand: PipelineDemand) {
        let _role = depth_prepass::scope(self.depth_role);
        let _depth = depth_write::scope(self.depth_write);
        let _bias = face_bias::scope(self.face_bias);
        if demand.need_uniform_color_faces
            && (demand.need_direct_faces || demand.need_repeated_faces)
        {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("pipelines.uniform_color_sibling");
            let sibling_demand = PipelineDemand {
                need_uniform_color_faces: false,
                need_direct_edges: false,
                need_direct_pick: false,
                need_direct_object_pick: false,
                need_packed_faces: false,
                need_packed_edges: false,
                need_packed_pick: false,
                need_storage_faces: false,
                need_storage_edges: false,
                need_storage_pick: false,
                need_repeated_edges: false,
                need_repeated_mask: false,
                ..demand
            };
            if self.uniform_color.is_none() {
                self.uniform_color = Some(Box::new(self.new_uniform_color_sibling()));
            }
            if let Some(sibling) = self.uniform_color.as_mut() {
                sibling.ensure_for_demand(ctx, sibling_demand);
            }
        }
        let need_smooth =
            demand.has_smooth_faces || (demand.has_flat_faces && self.flat_support.is_none());
        let need_flat = demand.has_flat_faces && self.flat_support.is_some();
        let use_section_aa =
            demand.has_clip_planes && demand.antialiased_section && self.section_aa.is_some();
        let face_layout = self.vertex_layout.buffers();

        // 1. Direct color / pick / mask pipelines.
        let need_direct_color_faces = !demand.use_select
            && !demand.picking
            && demand.need_color_faces
            && demand.need_direct_faces;
        let need_direct_color_edges = !demand.use_select
            && !demand.picking
            && demand.need_color_edges
            && demand.need_direct_edges;
        let need_direct_mask = demand.has_selection && demand.need_direct_faces;

        if need_direct_color_faces || need_direct_color_edges {
            if !demand.has_clip_planes || demand.has_clip_exempt {
                let want_unclipped_non_cull = need_direct_color_faces
                    && (demand.need_non_cull_faces
                        || (demand.has_clip_planes && demand.has_clip_exempt));
                let want_lu =
                    want_unclipped_non_cull && need_smooth && self.lit_unclipped.is_none();
                let want_lc = need_direct_color_faces
                    && !demand.has_clip_planes
                    && demand.need_cull_faces
                    && need_smooth
                    && self.lit_unclipped_cull.is_none();
                let want_eu = need_direct_color_edges && self.edge_unclipped.is_none();
                let want_lfu =
                    want_unclipped_non_cull && need_flat && self.lit_flat_unclipped.is_none();
                let want_lfc = need_direct_color_faces
                    && !demand.has_clip_planes
                    && demand.need_cull_faces
                    && need_flat
                    && self.lit_flat_unclipped_cull.is_none();
                if want_lu || want_lc || want_eu {
                    self.ensure_direct_shader(ctx.device);
                }
                if want_lfu || want_lfc {
                    self.ensure_direct_flat_shader(ctx.device);
                }
                if want_lu || want_lc || want_eu || want_lfu || want_lfc {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let _profile = iletki_wgpu::profiling::scope("pipelines.direct_color");
                    if want_lu && let Some(sh) = self.direct_shader.as_ref() {
                        self.lit_unclipped = Some(color_pipeline(
                            ctx,
                            sh,
                            "vs_mesh",
                            "fs_lit_unclipped",
                            &self.pipeline_layout,
                            &face_layout,
                            false,
                        ));
                    }
                    if want_lc && let Some(sh) = self.direct_shader.as_ref() {
                        self.lit_unclipped_cull = Some(color_pipeline_with_cull(
                            ctx,
                            sh,
                            "vs_mesh",
                            "fs_lit_unclipped",
                            &self.pipeline_layout,
                            &face_layout,
                            false,
                            Some(wgpu::Face::Back),
                        ));
                    }
                    if want_eu && let Some(sh) = self.direct_shader.as_ref() {
                        self.edge_unclipped = Some(color_pipeline(
                            ctx,
                            sh,
                            "vs_edge",
                            "fs_unlit",
                            &self.pipeline_layout,
                            &face_layout,
                            true,
                        ));
                    }
                    if want_lfu && let Some(sh) = self.direct_flat_shader.as_ref() {
                        self.lit_flat_unclipped = Some(color_pipeline(
                            ctx,
                            sh,
                            "vs_mesh",
                            "fs_lit_unclipped",
                            &self.pipeline_layout,
                            &face_layout,
                            false,
                        ));
                    }
                    if want_lfc && let Some(sh) = self.direct_flat_shader.as_ref() {
                        self.lit_flat_unclipped_cull = Some(color_pipeline_with_cull(
                            ctx,
                            sh,
                            "vs_mesh",
                            "fs_lit_unclipped",
                            &self.pipeline_layout,
                            &face_layout,
                            false,
                            Some(wgpu::Face::Back),
                        ));
                    }
                }
            }
            if demand.has_clip_planes {
                if let Some(aa) = self.section_aa.filter(|_| use_section_aa) {
                    let want_sl = need_direct_color_faces
                        && need_smooth
                        && self.section.as_ref().is_none_or(|s| s.lit.is_none());
                    let want_slf = need_direct_color_faces
                        && need_flat
                        && self.section.as_ref().is_none_or(|s| s.lit_flat.is_none());
                    let want_se = need_direct_color_edges
                        && self.section.as_ref().is_none_or(|s| s.edge.is_none());
                    if want_sl || want_se {
                        self.ensure_direct_section_shader(ctx.device);
                    }
                    if want_slf {
                        self.ensure_direct_flat_section_shader(ctx.device);
                    }
                    if want_sl || want_slf || want_se {
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        let _profile = iletki_wgpu::profiling::scope("pipelines.direct_section");
                        let (face_vs, face_fs, edge_vs, edge_fs) = match aa {
                            SectionAa::Sampled => (
                                "vs_mesh_sampled",
                                "fs_lit_sampled",
                                "vs_edge_sampled",
                                "fs_edge_sampled",
                            ),
                            SectionAa::Raster => (
                                "vs_mesh_raster",
                                "fs_lit_raster",
                                "vs_edge_raster",
                                "fs_unlit",
                            ),
                        };
                        let sec = self.section.get_or_insert_with(SectionPipelines::default);
                        if want_sl && let Some(sh) = self.direct_section_shader.as_ref() {
                            sec.lit = Some(color_pipeline(
                                ctx,
                                sh,
                                face_vs,
                                face_fs,
                                &self.pipeline_layout,
                                &face_layout,
                                false,
                            ));
                        }
                        if want_slf && let Some(sh) = self.direct_flat_section_shader.as_ref() {
                            sec.lit_flat = Some(color_pipeline(
                                ctx,
                                sh,
                                face_vs,
                                face_fs,
                                &self.pipeline_layout,
                                &face_layout,
                                false,
                            ));
                        }
                        if want_se && let Some(sh) = self.direct_section_shader.as_ref() {
                            sec.edge = Some(color_pipeline(
                                ctx,
                                sh,
                                edge_vs,
                                edge_fs,
                                &self.pipeline_layout,
                                &face_layout,
                                true,
                            ));
                        }
                    }
                } else {
                    let want_l = need_direct_color_faces && need_smooth && self.lit.is_none();
                    let want_lf = need_direct_color_faces && need_flat && self.lit_flat.is_none();
                    let want_e = need_direct_color_edges && self.edge.is_none();
                    if want_l || want_e {
                        self.ensure_direct_shader(ctx.device);
                    }
                    if want_lf {
                        self.ensure_direct_flat_shader(ctx.device);
                    }
                    if want_l || want_lf || want_e {
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        let _profile = iletki_wgpu::profiling::scope("pipelines.direct_color");
                        if want_l && let Some(sh) = self.direct_shader.as_ref() {
                            self.lit = Some(color_pipeline(
                                ctx,
                                sh,
                                "vs_mesh",
                                "fs_lit",
                                &self.pipeline_layout,
                                &face_layout,
                                false,
                            ));
                        }
                        if want_lf && let Some(sh) = self.direct_flat_shader.as_ref() {
                            self.lit_flat = Some(color_pipeline(
                                ctx,
                                sh,
                                "vs_mesh",
                                "fs_lit",
                                &self.pipeline_layout,
                                &face_layout,
                                false,
                            ));
                        }
                        if want_e && let Some(sh) = self.direct_shader.as_ref() {
                            self.edge = Some(color_pipeline(
                                ctx,
                                sh,
                                "vs_edge",
                                "fs_edge",
                                &self.pipeline_layout,
                                &face_layout,
                                true,
                            ));
                        }
                    }
                }
            }
        }

        if demand.need_direct_pick {
            let want_p = demand.has_clip_planes && self.pick.is_none();
            let want_pu = (!demand.has_clip_planes || demand.has_clip_exempt)
                && self.pick_unclipped.is_none();
            if want_p || want_pu {
                self.ensure_direct_shader(ctx.device);
                if let Some(sh) = self.direct_shader.as_ref() {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let _profile = iletki_wgpu::profiling::scope("pipelines.direct_pick_mask");
                    let pick_layout = wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[u32; 2]>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![3 => Uint32x2],
                    };
                    let pick_buffers = [Some(self.vertex_layout.position()), Some(pick_layout)];
                    if want_p {
                        self.pick = Some(pick_pipeline(
                            ctx,
                            sh,
                            "vs_mesh_pick",
                            "fs_pick",
                            &self.pipeline_layout,
                            &pick_buffers,
                        ));
                    }
                    if want_pu {
                        self.pick_unclipped = Some(pick_pipeline(
                            ctx,
                            sh,
                            "vs_mesh_pick",
                            "fs_pick_unclipped",
                            &self.pipeline_layout,
                            &pick_buffers,
                        ));
                    }
                }
            }
        }

        if demand.need_direct_object_pick {
            let want_p = demand.has_clip_planes && self.pick_object.is_none();
            let want_pu = (!demand.has_clip_planes || demand.has_clip_exempt)
                && self.pick_object_unclipped.is_none();
            if want_p || want_pu {
                self.ensure_direct_shader(ctx.device);
                if let Some(sh) = self.direct_shader.as_ref() {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let _profile = iletki_wgpu::profiling::scope("pipelines.direct_object_pick");
                    let buffers = [Some(self.vertex_layout.position())];
                    if want_p {
                        self.pick_object = Some(pick_pipeline(
                            ctx,
                            sh,
                            "vs_mesh_pick_object",
                            "fs_pick",
                            &self.pipeline_layout,
                            &buffers,
                        ));
                    }
                    if want_pu {
                        self.pick_object_unclipped = Some(pick_pipeline(
                            ctx,
                            sh,
                            "vs_mesh_pick_object",
                            "fs_pick_unclipped",
                            &self.pipeline_layout,
                            &buffers,
                        ));
                    }
                }
            }
        }

        if need_direct_mask {
            let want_m1 = self.mask.is_none();
            let want_m4 = self.msaa == 4 && !use_section_aa && self.multisampled_mask.is_none();
            let want_ms = self.msaa == 4
                && use_section_aa
                && self
                    .section
                    .as_ref()
                    .is_none_or(|s| s.multisampled_mask.is_none());
            if want_m1 || want_m4 {
                self.ensure_direct_shader(ctx.device);
            }
            if want_ms {
                self.ensure_direct_section_shader(ctx.device);
            }
            if want_m1 || want_m4 || want_ms {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _profile = iletki_wgpu::profiling::scope("pipelines.direct_pick_mask");
                if want_m1 && let Some(sh) = self.direct_shader.as_ref() {
                    self.mask = Some(mask_pipeline(
                        ctx,
                        sh,
                        "vs_mask",
                        "fs_mask",
                        1,
                        &self.pipeline_layout,
                        &face_layout,
                    ));
                }
                if want_m4 && let Some(sh) = self.direct_shader.as_ref() {
                    self.multisampled_mask = Some(mask_pipeline(
                        ctx,
                        sh,
                        "vs_mask",
                        "fs_mask",
                        4,
                        &self.pipeline_layout,
                        &face_layout,
                    ));
                }
                if want_ms
                    && let (Some(aa), Some(sh)) =
                        (self.section_aa, self.direct_section_shader.as_ref())
                {
                    let (vs, fs) = match aa {
                        SectionAa::Sampled => ("vs_mesh_sampled", "fs_mask_sampled"),
                        SectionAa::Raster => ("vs_mesh_raster", "fs_mask_unclipped"),
                    };
                    let sec = self.section.get_or_insert_with(SectionPipelines::default);
                    sec.multisampled_mask = Some(mask_pipeline(
                        ctx,
                        sh,
                        vs,
                        fs,
                        4,
                        &self.pipeline_layout,
                        &face_layout,
                    ));
                }
            }
        }

        // 2. Storage / packed pipelines.
        let need_storage_color_faces = !demand.use_select
            && !demand.picking
            && demand.need_color_faces
            && demand.need_storage_faces;
        let need_storage_color_edges = !demand.use_select
            && !demand.picking
            && demand.need_color_edges
            && demand.need_storage_edges;
        let need_storage_rep_faces = !demand.use_select
            && !demand.picking
            && demand.need_color_faces
            && demand.need_repeated_faces;
        let need_storage_rep_edges = !demand.use_select
            && !demand.picking
            && demand.need_color_edges
            && demand.need_repeated_edges;
        let need_storage_mask = demand.has_selection && demand.need_storage_faces;
        let need_storage_rep_mask = demand.has_selection && demand.need_repeated_mask;

        let need_packed_color_faces = !demand.use_select
            && !demand.picking
            && demand.need_color_faces
            && demand.need_packed_faces;
        let need_packed_color_edges = !demand.use_select
            && !demand.picking
            && demand.need_color_edges
            && demand.need_packed_edges;
        let need_packed_mask = demand.has_selection && demand.need_packed_faces;

        let any_storage_work = self.storage.is_some()
            && (need_storage_color_faces
                || need_storage_color_edges
                || demand.need_storage_pick
                || need_storage_mask
                || need_storage_rep_faces
                || need_storage_rep_edges
                || need_storage_rep_mask);
        let any_packed_work = self.packed.is_some()
            && (need_packed_color_faces
                || need_packed_color_edges
                || demand.need_packed_pick
                || need_packed_mask
                || need_storage_rep_faces
                || need_storage_rep_edges);

        if any_storage_work || any_packed_work {
            self.ensure_base_wgsl();
            if need_flat {
                self.ensure_flat_wgsl();
            }
            let vertex_layout = self.vertex_layout;
            let use_either = self.use_either;
            if any_storage_work
                && let (Some(storage), Some(base_wgsl)) =
                    (self.storage.as_mut(), self.base_wgsl.as_deref())
            {
                storage.ensure_for_demand(
                    ctx,
                    vertex_layout,
                    base_wgsl,
                    self.flat_wgsl.as_deref(),
                    use_either,
                    need_storage_color_faces,
                    need_storage_color_edges,
                    demand.need_storage_pick,
                    need_storage_mask,
                    need_storage_rep_faces,
                    need_storage_rep_edges,
                    need_storage_rep_mask,
                    demand,
                );
            }
            if any_packed_work
                && let (Some(packed), Some(base_wgsl)) =
                    (self.packed.as_mut(), self.base_wgsl.as_deref())
            {
                packed.ensure_for_demand(
                    ctx,
                    vertex_layout,
                    base_wgsl,
                    self.flat_wgsl.as_deref(),
                    use_either,
                    need_packed_color_faces,
                    need_packed_color_edges,
                    demand.need_packed_pick,
                    need_packed_mask,
                    need_storage_rep_faces,
                    need_storage_rep_edges,
                    false,
                    demand,
                );
            }
        }

        // 3. Color-frame selection MRT pipelines (only when selection attachment is active).
        if demand.use_select && !demand.picking {
            self.ensure_select_for_demand(ctx, demand);
        }
    }

    /// Builds [`Self::unclipped_mask`] once.
    pub(crate) fn ensure_unclipped_mask<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        let _depth = depth_write::scope(self.depth_write);
        let _bias = face_bias::scope(self.face_bias);
        if self.unclipped_mask.is_some() {
            return;
        }
        let wgsl = crate::section::unclipped_wgsl(&format!(
            "{CAMERA_WGSL}\n{}",
            crate::globals::mesh3d_with_globals(self.custom_lighting)
        ));
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-3d unclipped mask shader"),
                source: wgpu::ShaderSource::Wgsl(wgsl.as_str().into()),
            });
        let face_layout = self.vertex_layout.buffers();
        let single = mask_pipeline(
            ctx,
            &shader,
            "vs_mask",
            "fs_mask",
            1,
            &self.pipeline_layout,
            &face_layout,
        );
        let multisampled = (self.msaa == 4).then(|| {
            mask_pipeline(
                ctx,
                &shader,
                "vs_mask",
                "fs_mask",
                4,
                &self.pipeline_layout,
                &face_layout,
            )
        });
        self.unclipped_mask = Some((single, multisampled));
    }

    fn ensure_select_for_demand<W>(&mut self, ctx: &PrepareCtx<'_, W>, demand: PipelineDemand) {
        let section_aa = self.section_aa;
        let has_storage = self.storage.is_some();
        let custom_lighting = self.custom_lighting;
        let use_either = self.use_either;
        let flat_supported = self.flat_support.is_some();
        let need_smooth = demand.has_smooth_faces || (demand.has_flat_faces && !flat_supported);
        let need_flat = demand.has_flat_faces && flat_supported;
        let use_section_aa =
            demand.has_clip_planes && demand.antialiased_section && section_aa.is_some();

        let sel = self.select.get_or_insert_with(|| SelectPipelines {
            base_wgsl: None,
            flat_wgsl: None,
            direct_shader: None,
            direct_flat_shader: None,
            direct_section_shader: None,
            direct_flat_section_shader: None,
            lit: None,
            lit_unclipped: None,
            lit_unclipped_cull: None,
            lit_flat: None,
            lit_flat_unclipped: None,
            lit_flat_unclipped_cull: None,
            edge: None,
            edge_unclipped: None,
            section: None,
            storage: has_storage.then(|| StorageSelectPipelines::empty(section_aa)),
        });

        let need_direct_faces = demand.need_color_faces && demand.need_direct_faces;
        let need_direct_edges = demand.need_color_edges && demand.need_direct_edges;
        let need_storage_any = sel.storage.is_some()
            && ((demand.need_color_faces
                && (demand.need_storage_faces || demand.need_repeated_faces))
                || (demand.need_color_edges
                    && (demand.need_storage_edges || demand.need_repeated_edges)));

        if !need_direct_faces && !need_direct_edges && !need_storage_any {
            return;
        }

        if sel.base_wgsl.is_none() {
            sel.base_wgsl = Some(provoking::adapt_flat_sampling(
                &format!(
                    "{CAMERA_WGSL}\n{}\n{}",
                    crate::globals::mesh3d_with_globals(custom_lighting),
                    include_str!("shaders/mesh3d_select.wgsl")
                ),
                use_either,
            ));
        }
        if need_flat
            && sel.flat_wgsl.is_none()
            && let Some(base) = sel.base_wgsl.as_deref()
        {
            sel.flat_wgsl = Some(provoking::make_flat_color_wgsl(base, use_either));
        }

        let face_layout = self.vertex_layout.buffers();
        if need_direct_faces || need_direct_edges {
            if !demand.has_clip_planes || demand.has_clip_exempt {
                let want_unclipped_non_cull = need_direct_faces
                    && (demand.need_non_cull_faces
                        || (demand.has_clip_planes && demand.has_clip_exempt));
                let want_lu = want_unclipped_non_cull && need_smooth && sel.lit_unclipped.is_none();
                let want_lc = need_direct_faces
                    && !demand.has_clip_planes
                    && demand.need_cull_faces
                    && need_smooth
                    && sel.lit_unclipped_cull.is_none();
                let want_eu = need_direct_edges && sel.edge_unclipped.is_none();
                let want_lfu =
                    want_unclipped_non_cull && need_flat && sel.lit_flat_unclipped.is_none();
                let want_lfc = need_direct_faces
                    && !demand.has_clip_planes
                    && demand.need_cull_faces
                    && need_flat
                    && sel.lit_flat_unclipped_cull.is_none();
                if (want_lu || want_lc || want_eu)
                    && sel.direct_shader.is_none()
                    && let Some(src) = sel.base_wgsl.as_deref()
                {
                    sel.direct_shader = Some(ctx.device.create_shader_module(
                        wgpu::ShaderModuleDescriptor {
                            label: Some("iletki-3d selection MRT shader"),
                            source: wgpu::ShaderSource::Wgsl(src.into()),
                        },
                    ));
                }
                if (want_lfu || want_lfc)
                    && sel.direct_flat_shader.is_none()
                    && let Some(src) = sel.flat_wgsl.as_deref()
                {
                    sel.direct_flat_shader = Some(ctx.device.create_shader_module(
                        wgpu::ShaderModuleDescriptor {
                            label: Some("iletki-3d flat selection MRT shader"),
                            source: wgpu::ShaderSource::Wgsl(src.into()),
                        },
                    ));
                }
                if want_lu && let Some(sh) = sel.direct_shader.as_ref() {
                    sel.lit_unclipped = Some(color_select_pipeline(
                        ctx,
                        sh,
                        "vs_mesh_select",
                        "fs_lit_select_unclipped",
                        &self.pipeline_layout,
                        &face_layout,
                        false,
                    ));
                }
                if want_lc && let Some(sh) = sel.direct_shader.as_ref() {
                    sel.lit_unclipped_cull = Some(color_select_pipeline_with_cull(
                        ctx,
                        sh,
                        "vs_mesh_select",
                        "fs_lit_select_unclipped",
                        &self.pipeline_layout,
                        &face_layout,
                        false,
                        Some(wgpu::Face::Back),
                    ));
                }
                if want_eu && let Some(sh) = sel.direct_shader.as_ref() {
                    sel.edge_unclipped = Some(color_select_pipeline(
                        ctx,
                        sh,
                        "vs_edge_select",
                        "fs_unlit_select",
                        &self.pipeline_layout,
                        &face_layout,
                        true,
                    ));
                }
                if want_lfu && let Some(sh) = sel.direct_flat_shader.as_ref() {
                    sel.lit_flat_unclipped = Some(color_select_pipeline(
                        ctx,
                        sh,
                        "vs_mesh_select",
                        "fs_lit_select_unclipped",
                        &self.pipeline_layout,
                        &face_layout,
                        false,
                    ));
                }
                if want_lfc && let Some(sh) = sel.direct_flat_shader.as_ref() {
                    sel.lit_flat_unclipped_cull = Some(color_select_pipeline_with_cull(
                        ctx,
                        sh,
                        "vs_mesh_select",
                        "fs_lit_select_unclipped",
                        &self.pipeline_layout,
                        &face_layout,
                        false,
                        Some(wgpu::Face::Back),
                    ));
                }
            }
            if demand.has_clip_planes {
                if let Some(aa) = section_aa.filter(|_| use_section_aa) {
                    let want_sl = need_direct_faces
                        && need_smooth
                        && sel.section.as_ref().is_none_or(|s| s.lit.is_none());
                    let want_slf = need_direct_faces
                        && need_flat
                        && sel.section.as_ref().is_none_or(|s| s.lit_flat.is_none());
                    let want_se =
                        need_direct_edges && sel.section.as_ref().is_none_or(|s| s.edge.is_none());
                    let sampled_direct = concat!(
                        include_str!("shaders/mesh3d_sampled.wgsl"),
                        "\n",
                        include_str!("shaders/mesh3d_select_sampled.wgsl")
                    );
                    let raster_direct = concat!(
                        include_str!("shaders/mesh3d_raster.wgsl"),
                        "\n",
                        include_str!("shaders/mesh3d_select_raster.wgsl")
                    );
                    if (want_sl || want_se)
                        && sel.direct_section_shader.is_none()
                        && let Some(base) = sel.base_wgsl.as_deref()
                    {
                        sel.direct_section_shader =
                            Some(aa.shader(ctx.device, base, sampled_direct, raster_direct));
                    }
                    if want_slf
                        && sel.direct_flat_section_shader.is_none()
                        && let Some(fw) = sel.flat_wgsl.as_deref()
                    {
                        let raw = aa.shader_source(fw, sampled_direct, raster_direct);
                        let flat_src = provoking::make_flat_color_wgsl(&raw, use_either);
                        sel.direct_flat_section_shader = Some(ctx.device.create_shader_module(
                            wgpu::ShaderModuleDescriptor {
                                label: Some("iletki-3d flat section selection MRT shader"),
                                source: wgpu::ShaderSource::Wgsl(flat_src.into()),
                            },
                        ));
                    }
                    if want_sl || want_slf || want_se {
                        let (face_vs, face_fs, edge_vs, edge_fs) = match aa {
                            SectionAa::Sampled => (
                                "vs_mesh_select_sampled",
                                "fs_lit_select_sampled",
                                "vs_edge_select_sampled",
                                "fs_edge_select_sampled",
                            ),
                            SectionAa::Raster => (
                                "vs_mesh_select_raster",
                                "fs_lit_select_raster",
                                "vs_edge_select_raster",
                                "fs_unlit_select_raster",
                            ),
                        };
                        let sec = sel
                            .section
                            .get_or_insert_with(SectionSelectPipelines::default);
                        if want_sl && let Some(sh) = sel.direct_section_shader.as_ref() {
                            sec.lit = Some(color_select_pipeline(
                                ctx,
                                sh,
                                face_vs,
                                face_fs,
                                &self.pipeline_layout,
                                &face_layout,
                                false,
                            ));
                        }
                        if want_slf && let Some(sh) = sel.direct_flat_section_shader.as_ref() {
                            sec.lit_flat = Some(color_select_pipeline(
                                ctx,
                                sh,
                                face_vs,
                                face_fs,
                                &self.pipeline_layout,
                                &face_layout,
                                false,
                            ));
                        }
                        if want_se && let Some(sh) = sel.direct_section_shader.as_ref() {
                            sec.edge = Some(color_select_pipeline(
                                ctx,
                                sh,
                                edge_vs,
                                edge_fs,
                                &self.pipeline_layout,
                                &face_layout,
                                true,
                            ));
                        }
                    }
                } else {
                    let want_l = need_direct_faces && need_smooth && sel.lit.is_none();
                    let want_lf = need_direct_faces && need_flat && sel.lit_flat.is_none();
                    let want_e = need_direct_edges && sel.edge.is_none();
                    if (want_l || want_e)
                        && sel.direct_shader.is_none()
                        && let Some(src) = sel.base_wgsl.as_deref()
                    {
                        sel.direct_shader = Some(ctx.device.create_shader_module(
                            wgpu::ShaderModuleDescriptor {
                                label: Some("iletki-3d selection MRT shader"),
                                source: wgpu::ShaderSource::Wgsl(src.into()),
                            },
                        ));
                    }
                    if want_lf
                        && sel.direct_flat_shader.is_none()
                        && let Some(src) = sel.flat_wgsl.as_deref()
                    {
                        sel.direct_flat_shader = Some(ctx.device.create_shader_module(
                            wgpu::ShaderModuleDescriptor {
                                label: Some("iletki-3d flat selection MRT shader"),
                                source: wgpu::ShaderSource::Wgsl(src.into()),
                            },
                        ));
                    }
                    if want_l && let Some(sh) = sel.direct_shader.as_ref() {
                        sel.lit = Some(color_select_pipeline(
                            ctx,
                            sh,
                            "vs_mesh_select",
                            "fs_lit_select",
                            &self.pipeline_layout,
                            &face_layout,
                            false,
                        ));
                    }
                    if want_lf && let Some(sh) = sel.direct_flat_shader.as_ref() {
                        sel.lit_flat = Some(color_select_pipeline(
                            ctx,
                            sh,
                            "vs_mesh_select",
                            "fs_lit_select",
                            &self.pipeline_layout,
                            &face_layout,
                            false,
                        ));
                    }
                    if want_e && let Some(sh) = sel.direct_shader.as_ref() {
                        sel.edge = Some(color_select_pipeline(
                            ctx,
                            sh,
                            "vs_edge_select",
                            "fs_edge_select",
                            &self.pipeline_layout,
                            &face_layout,
                            true,
                        ));
                    }
                }
            }
        }

        if need_storage_any
            && let (Some(st_sel), Some(storage_pl), Some(base_wgsl)) = (
                sel.storage.as_mut(),
                self.storage.as_ref(),
                sel.base_wgsl.as_deref(),
            )
        {
            st_sel.ensure_for_demand(
                ctx,
                self.vertex_layout,
                &storage_pl.pipeline_layout,
                base_wgsl,
                sel.flat_wgsl.as_deref(),
                use_either,
                demand,
            );
        }
    }

    /// Lazily compiles material-aware pipelines (direct `@group(2)` + storage `@group(1) @binding(3)`
    /// SSBO, plus MRT selection variants when requested). Never called while only default material
    /// `0` is in use.
    pub(crate) fn ensure_materials<W>(&mut self, ctx: &PrepareCtx<'_, W>, need_select: bool) {
        self.ensure_materials_with_shared_layouts(ctx, need_select, None, None);
    }

    pub(crate) fn ensure_materials_with_shared_layouts<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        need_select: bool,
        shared_direct_mat: Option<&wgpu::BindGroupLayout>,
        shared_storage_mat: Option<&wgpu::BindGroupLayout>,
    ) {
        let _depth = depth_write::scope(self.depth_write);
        let _bias = face_bias::scope(self.face_bias);
        let section_aa = SectionAa::for_viewport(ctx);
        let use_either = self.flat_support.is_some_and(|s| s.use_either)
            || ctx.device.adapter_info().backend == wgpu::Backend::Gl;
        let face_layout = self.vertex_layout.buffers();
        let need_build = self
            .materials
            .as_ref()
            .is_none_or(|m| section_aa.is_some() && m.direct.section.is_none());

        if need_build {
            let direct_material_layout = shared_direct_mat
                .cloned()
                .unwrap_or_else(|| material::direct_bind_layout(ctx.device, self.dynamic_uniforms));
            let direct_pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("iletki-3d direct material pipeline layout"),
                        bind_group_layouts: &[
                            Some(ctx.camera_bind_group_layout),
                            Some(&self.object_layout),
                            Some(&direct_material_layout),
                            Some(&self.globals_layout),
                        ],
                        immediate_size: 0,
                    });
            let direct_wgsl = provoking::adapt_flat_sampling(
                &format!(
                    "{CAMERA_WGSL}\n{}\n{}\n{}",
                    crate::globals::mesh3d_with_globals(self.custom_lighting),
                    crate::globals::material3d_wgsl(self.custom_lighting),
                    include_str!("shaders/mesh3d_material_direct.wgsl")
                ),
                use_either,
            );
            let direct_shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d direct material shader"),
                    source: wgpu::ShaderSource::Wgsl(direct_wgsl.as_str().into()),
                });
            let direct_flat_wgsl = self
                .flat_support
                .as_ref()
                .map(|_| provoking::make_flat_color_wgsl(&direct_wgsl, use_either));
            let direct_flat_shader = direct_flat_wgsl.as_ref().map(|src| {
                ctx.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("iletki-3d direct flat material shader"),
                        source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
                    })
            });
            let direct_sampled_extra = concat!(
                include_str!("shaders/mesh3d_sampled.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_material_direct_sampled.wgsl")
            );
            let direct_raster_extra = include_str!("shaders/mesh3d_raster.wgsl");
            let direct_sec_shader = section_aa.map(|aa| {
                (
                    aa,
                    aa.shader(
                        ctx.device,
                        &direct_wgsl,
                        direct_sampled_extra,
                        direct_raster_extra,
                    ),
                )
            });
            let direct_flat_sec_shader = section_aa.and_then(|aa| {
                let fw = direct_flat_wgsl.as_ref()?;
                let raw = aa.shader_source(fw, direct_sampled_extra, direct_raster_extra);
                let flat_src = provoking::make_flat_color_wgsl(&raw, use_either);
                let module = ctx
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("iletki-3d direct flat section material shader"),
                        source: wgpu::ShaderSource::Wgsl(flat_src.into()),
                    });
                Some((aa, module))
            });
            let direct_sec_entry = |aa: SectionAa| match aa {
                SectionAa::Sampled => ("vs_mesh_sampled", "fs_lit_mat_sampled"),
                SectionAa::Raster => ("vs_mesh_raster", "fs_lit_mat_unclipped"),
            };
            let direct = FaceShadingSet {
                base: color_pipeline(
                    ctx,
                    &direct_shader,
                    "vs_mesh",
                    "fs_lit_mat",
                    &direct_pipeline_layout,
                    &face_layout,
                    false,
                ),
                unclipped: color_pipeline(
                    ctx,
                    &direct_shader,
                    "vs_mesh",
                    "fs_lit_mat_unclipped",
                    &direct_pipeline_layout,
                    &face_layout,
                    false,
                ),
                unclipped_cull: color_pipeline_with_cull(
                    ctx,
                    &direct_shader,
                    "vs_mesh",
                    "fs_lit_mat_unclipped",
                    &direct_pipeline_layout,
                    &face_layout,
                    false,
                    Some(wgpu::Face::Back),
                ),
                flat_base: direct_flat_shader.as_ref().map(|sh| {
                    color_pipeline(
                        ctx,
                        sh,
                        "vs_mesh",
                        "fs_lit_mat",
                        &direct_pipeline_layout,
                        &face_layout,
                        false,
                    )
                }),
                flat_unclipped: direct_flat_shader.as_ref().map(|sh| {
                    color_pipeline(
                        ctx,
                        sh,
                        "vs_mesh",
                        "fs_lit_mat_unclipped",
                        &direct_pipeline_layout,
                        &face_layout,
                        false,
                    )
                }),
                flat_unclipped_cull: direct_flat_shader.as_ref().map(|sh| {
                    color_pipeline_with_cull(
                        ctx,
                        sh,
                        "vs_mesh",
                        "fs_lit_mat_unclipped",
                        &direct_pipeline_layout,
                        &face_layout,
                        false,
                        Some(wgpu::Face::Back),
                    )
                }),
                section: direct_sec_shader.as_ref().map(|(aa, sh)| {
                    let (vs, fs) = direct_sec_entry(*aa);
                    color_pipeline(
                        ctx,
                        sh,
                        vs,
                        fs,
                        &direct_pipeline_layout,
                        &face_layout,
                        false,
                    )
                }),
                flat_section: direct_flat_sec_shader.as_ref().map(|(aa, sh)| {
                    let (vs, fs) = direct_sec_entry(*aa);
                    color_pipeline(
                        ctx,
                        sh,
                        vs,
                        fs,
                        &direct_pipeline_layout,
                        &face_layout,
                        false,
                    )
                }),
            };

            let storage = self.storage.is_some().then(|| {
                let layout = shared_storage_mat
                    .cloned()
                    .unwrap_or_else(|| storage_batch::bind_layout_with_materials(ctx.device));
                let pipeline_layout =
                    ctx.device
                        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("iletki-3d storage material pipeline layout"),
                            bind_group_layouts: &[
                                Some(ctx.camera_bind_group_layout),
                                Some(&layout),
                                None,
                                Some(&self.globals_layout),
                            ],
                            immediate_size: 0,
                        });
                let storage_wgsl = provoking::adapt_flat_sampling(
                    &format!(
                        "{CAMERA_WGSL}\n{}\n{}\n{}\n{}",
                        crate::globals::mesh3d_with_globals(self.custom_lighting),
                        crate::globals::material3d_wgsl(self.custom_lighting),
                        crate::storage_batch::storage_wgsl(),
                        include_str!("shaders/mesh3d_material_storage.wgsl")
                    ),
                    use_either,
                );
                let shader = ctx
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("iletki-3d storage material shader"),
                        source: wgpu::ShaderSource::Wgsl(storage_wgsl.as_str().into()),
                    });
                let flat_wgsl = self
                    .flat_support
                    .as_ref()
                    .map(|_| provoking::make_flat_color_wgsl(&storage_wgsl, use_either));
                let flat_shader = flat_wgsl.as_ref().map(|src| {
                    ctx.device
                        .create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some("iletki-3d storage flat material shader"),
                            source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
                        })
                });
                let mut buffers = face_layout.clone();
                buffers.push(Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<u32>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![3 => Uint32],
                }));
                let base = StorageMaterialPipelines::color(
                    ctx,
                    &shader,
                    &pipeline_layout,
                    &buffers,
                    None,
                    false,
                );
                let unclipped = StorageMaterialPipelines::color(
                    ctx,
                    &shader,
                    &pipeline_layout,
                    &buffers,
                    None,
                    true,
                );
                let unclipped_cull = StorageMaterialPipelines::face_only_cull(
                    ctx,
                    &shader,
                    &pipeline_layout,
                    &buffers,
                );
                let flat_base = flat_shader.as_ref().map(|sh| {
                    StorageMaterialPipelines::face_only(
                        ctx,
                        sh,
                        &pipeline_layout,
                        &buffers,
                        None,
                        false,
                    )
                });
                let flat_unclipped = flat_shader.as_ref().map(|sh| {
                    StorageMaterialPipelines::face_only(
                        ctx,
                        sh,
                        &pipeline_layout,
                        &buffers,
                        None,
                        true,
                    )
                });
                let flat_unclipped_cull = flat_shader.as_ref().map(|sh| {
                    StorageMaterialPipelines::face_only_cull(ctx, sh, &pipeline_layout, &buffers)
                });
                let sampled_extra = concat!(
                    include_str!("shaders/mesh3d_sampled.wgsl"),
                    "\n",
                    include_str!("shaders/mesh3d_storage_sampled.wgsl"),
                    "\n",
                    include_str!("shaders/mesh3d_material_storage_sampled.wgsl")
                );
                let raster_extra = concat!(
                    include_str!("shaders/mesh3d_raster.wgsl"),
                    "\n",
                    include_str!("shaders/mesh3d_storage_raster.wgsl"),
                    "\n",
                    include_str!("shaders/mesh3d_material_storage_raster.wgsl")
                );
                let section_shader = section_aa.map(|aa| {
                    (
                        aa,
                        aa.shader(ctx.device, &storage_wgsl, sampled_extra, raster_extra),
                    )
                });
                let flat_section_shader = section_aa.and_then(|aa| {
                    let fw = flat_wgsl.as_ref()?;
                    let raw = aa.shader_source(fw, sampled_extra, raster_extra);
                    let flat_src = provoking::make_flat_color_wgsl(&raw, use_either);
                    let module = ctx
                        .device
                        .create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some("iletki-3d storage flat section material shader"),
                            source: wgpu::ShaderSource::Wgsl(flat_src.into()),
                        });
                    Some((aa, module))
                });
                let section = section_shader.as_ref().map(|(aa, sh)| {
                    StorageMaterialPipelines::color(
                        ctx,
                        sh,
                        &pipeline_layout,
                        &buffers,
                        Some(*aa),
                        false,
                    )
                });
                let flat_section = flat_section_shader.as_ref().map(|(aa, sh)| {
                    StorageMaterialPipelines::face_only(
                        ctx,
                        sh,
                        &pipeline_layout,
                        &buffers,
                        Some(*aa),
                        false,
                    )
                });
                StorageMaterialPipelines {
                    layout,
                    pipeline_layout,
                    base,
                    unclipped,
                    unclipped_cull,
                    flat_base,
                    flat_unclipped,
                    flat_unclipped_cull,
                    section,
                    flat_section,
                    shader,
                    flat_shader,
                    section_shader,
                    flat_section_shader,
                    repeated: None,
                    select: None,
                }
            });

            self.materials = Some(MaterialPipelines {
                direct_material_layout,
                direct_pipeline_layout,
                direct,
                direct_select: None,
                storage,
            });
        }

        if !need_select {
            return;
        }
        let Some(mats) = self.materials.as_mut() else {
            return;
        };
        if mats.direct_select.is_none() {
            let direct_sel_wgsl = provoking::adapt_flat_sampling(
                &format!(
                    "{CAMERA_WGSL}\n{}\n{}\n{}\n{}\n{}",
                    crate::globals::mesh3d_with_globals(self.custom_lighting),
                    crate::globals::material3d_wgsl(self.custom_lighting),
                    include_str!("shaders/mesh3d_select.wgsl"),
                    include_str!("shaders/mesh3d_material_direct.wgsl"),
                    include_str!("shaders/mesh3d_material_direct_select.wgsl")
                ),
                use_either,
            );
            let shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d direct material selection MRT shader"),
                    source: wgpu::ShaderSource::Wgsl(direct_sel_wgsl.as_str().into()),
                });
            let flat_wgsl = self
                .flat_support
                .as_ref()
                .map(|_| provoking::make_flat_color_wgsl(&direct_sel_wgsl, use_either));
            let flat_shader = flat_wgsl.as_ref().map(|src| {
                ctx.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("iletki-3d direct flat material selection MRT shader"),
                        source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
                    })
            });
            let sampled_extra = concat!(
                include_str!("shaders/mesh3d_sampled.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_select_sampled.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_material_direct_select_sampled.wgsl")
            );
            let raster_extra = concat!(
                include_str!("shaders/mesh3d_raster.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_select_raster.wgsl")
            );
            let sec_shader = section_aa.map(|aa| {
                (
                    aa,
                    aa.shader(ctx.device, &direct_sel_wgsl, sampled_extra, raster_extra),
                )
            });
            let flat_sec_shader = section_aa.and_then(|aa| {
                let fw = flat_wgsl.as_ref()?;
                let raw = aa.shader_source(fw, sampled_extra, raster_extra);
                let flat_src = provoking::make_flat_color_wgsl(&raw, use_either);
                let module = ctx
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("iletki-3d direct flat section material selection MRT shader"),
                        source: wgpu::ShaderSource::Wgsl(flat_src.into()),
                    });
                Some((aa, module))
            });
            let sec_entry = |aa: SectionAa| match aa {
                SectionAa::Sampled => ("vs_mesh_select_sampled", "fs_lit_select_mat_sampled"),
                SectionAa::Raster => ("vs_mesh_select_raster", "fs_lit_select_mat_unclipped"),
            };
            mats.direct_select = Some(FaceShadingSet {
                base: color_select_pipeline(
                    ctx,
                    &shader,
                    "vs_mesh_select",
                    "fs_lit_select_mat",
                    &mats.direct_pipeline_layout,
                    &face_layout,
                    false,
                ),
                unclipped: color_select_pipeline(
                    ctx,
                    &shader,
                    "vs_mesh_select",
                    "fs_lit_select_mat_unclipped",
                    &mats.direct_pipeline_layout,
                    &face_layout,
                    false,
                ),
                unclipped_cull: color_select_pipeline_with_cull(
                    ctx,
                    &shader,
                    "vs_mesh_select",
                    "fs_lit_select_mat_unclipped",
                    &mats.direct_pipeline_layout,
                    &face_layout,
                    false,
                    Some(wgpu::Face::Back),
                ),
                flat_base: flat_shader.as_ref().map(|sh| {
                    color_select_pipeline(
                        ctx,
                        sh,
                        "vs_mesh_select",
                        "fs_lit_select_mat",
                        &mats.direct_pipeline_layout,
                        &face_layout,
                        false,
                    )
                }),
                flat_unclipped: flat_shader.as_ref().map(|sh| {
                    color_select_pipeline(
                        ctx,
                        sh,
                        "vs_mesh_select",
                        "fs_lit_select_mat_unclipped",
                        &mats.direct_pipeline_layout,
                        &face_layout,
                        false,
                    )
                }),
                flat_unclipped_cull: flat_shader.as_ref().map(|sh| {
                    color_select_pipeline_with_cull(
                        ctx,
                        sh,
                        "vs_mesh_select",
                        "fs_lit_select_mat_unclipped",
                        &mats.direct_pipeline_layout,
                        &face_layout,
                        false,
                        Some(wgpu::Face::Back),
                    )
                }),
                section: sec_shader.as_ref().map(|(aa, sh)| {
                    let (vs, fs) = sec_entry(*aa);
                    color_select_pipeline(
                        ctx,
                        sh,
                        vs,
                        fs,
                        &mats.direct_pipeline_layout,
                        &face_layout,
                        false,
                    )
                }),
                flat_section: flat_sec_shader.as_ref().map(|(aa, sh)| {
                    let (vs, fs) = sec_entry(*aa);
                    color_select_pipeline(
                        ctx,
                        sh,
                        vs,
                        fs,
                        &mats.direct_pipeline_layout,
                        &face_layout,
                        false,
                    )
                }),
            });
        }

        if let Some(st) = mats.storage.as_mut()
            && st.select.is_none()
        {
            let storage_sel_wgsl = provoking::adapt_flat_sampling(
                &format!(
                    "{CAMERA_WGSL}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
                    crate::globals::mesh3d_with_globals(self.custom_lighting),
                    crate::globals::material3d_wgsl(self.custom_lighting),
                    include_str!("shaders/mesh3d_select.wgsl"),
                    crate::storage_batch::storage_wgsl(),
                    include_str!("shaders/mesh3d_storage_select.wgsl"),
                    include_str!("shaders/mesh3d_material_storage.wgsl"),
                    include_str!("shaders/mesh3d_material_storage_select.wgsl")
                ),
                use_either,
            );
            let shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d storage material selection MRT shader"),
                    source: wgpu::ShaderSource::Wgsl(storage_sel_wgsl.as_str().into()),
                });
            let flat_wgsl = self
                .flat_support
                .as_ref()
                .map(|_| provoking::make_flat_color_wgsl(&storage_sel_wgsl, use_either));
            let flat_shader = flat_wgsl.as_ref().map(|src| {
                ctx.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("iletki-3d storage flat material selection MRT shader"),
                        source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
                    })
            });
            let mut buffers = face_layout;
            buffers.push(Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<u32>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![3 => Uint32],
            }));
            let base = StorageMaterialSelectPipelines::color(
                ctx,
                &shader,
                &st.pipeline_layout,
                &buffers,
                None,
                false,
            );
            let unclipped = StorageMaterialSelectPipelines::color(
                ctx,
                &shader,
                &st.pipeline_layout,
                &buffers,
                None,
                true,
            );
            let unclipped_cull = StorageMaterialSelectPipelines::face_only_cull(
                ctx,
                &shader,
                &st.pipeline_layout,
                &buffers,
            );
            let flat_base = flat_shader.as_ref().map(|sh| {
                StorageMaterialSelectPipelines::face_only(
                    ctx,
                    sh,
                    &st.pipeline_layout,
                    &buffers,
                    None,
                    false,
                )
            });
            let flat_unclipped = flat_shader.as_ref().map(|sh| {
                StorageMaterialSelectPipelines::face_only(
                    ctx,
                    sh,
                    &st.pipeline_layout,
                    &buffers,
                    None,
                    true,
                )
            });
            let flat_unclipped_cull = flat_shader.as_ref().map(|sh| {
                StorageMaterialSelectPipelines::face_only_cull(
                    ctx,
                    sh,
                    &st.pipeline_layout,
                    &buffers,
                )
            });
            let sampled_extra = concat!(
                include_str!("shaders/mesh3d_sampled.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_select_sampled.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_storage_select_sampled.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_material_storage_select_sampled.wgsl")
            );
            let raster_extra = concat!(
                include_str!("shaders/mesh3d_raster.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_select_raster.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_storage_select_raster.wgsl"),
                "\n",
                include_str!("shaders/mesh3d_material_storage_select_raster.wgsl")
            );
            let section_shader = section_aa.map(|aa| {
                (
                    aa,
                    aa.shader(ctx.device, &storage_sel_wgsl, sampled_extra, raster_extra),
                )
            });
            let flat_section_shader = section_aa.and_then(|aa| {
                let fw = flat_wgsl.as_ref()?;
                let raw = aa.shader_source(fw, sampled_extra, raster_extra);
                let flat_src = provoking::make_flat_color_wgsl(&raw, use_either);
                let module = ctx
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("iletki-3d storage flat section material selection MRT shader"),
                        source: wgpu::ShaderSource::Wgsl(flat_src.into()),
                    });
                Some((aa, module))
            });
            let section = section_shader.as_ref().map(|(aa, sh)| {
                StorageMaterialSelectPipelines::color(
                    ctx,
                    sh,
                    &st.pipeline_layout,
                    &buffers,
                    Some(*aa),
                    false,
                )
            });
            let flat_section = flat_section_shader.as_ref().map(|(aa, sh)| {
                StorageMaterialSelectPipelines::face_only(
                    ctx,
                    sh,
                    &st.pipeline_layout,
                    &buffers,
                    Some(*aa),
                    false,
                )
            });
            st.select = Some(StorageMaterialSelectPipelines {
                base,
                unclipped,
                unclipped_cull,
                flat_base,
                flat_unclipped,
                flat_unclipped_cull,
                section,
                flat_section,
                shader,
                flat_shader,
                section_shader,
                flat_section_shader,
                repeated: None,
            });
        }
    }
}

/// Whether colour pipelines built on this thread write depth.
///
/// [`ScenePipelines`] builders run inside [`depth_write::scope`] with the layer's setting, so a
/// [`iletki_wgpu::DrawOrder::Under`] layer gets the same pipelines without depth writes and the
/// default build is unchanged.
/// Face pipelines built inside [`face_bias::scope`] push faces back by their own slope over
/// `quarter_px * 0.25` pixels plus a small constant depth ULP offset: wide edges
/// ([`crate::EdgeStyle`]) are drawn at their centre line's depth, and a face sloping away beside
/// an edge would otherwise cover its sides. `0` (the default) builds faces without depth bias.
pub(crate) mod face_bias {
    use iletki_wgpu::wgpu;
    use std::cell::Cell;

    thread_local! {
        static QUARTER_PIXELS: Cell<u32> = const { Cell::new(0) };
    }

    /// The depth bias of face pipelines built now (Reversed-Z: toward the far plane).
    pub(crate) fn state() -> wgpu::DepthBiasState {
        let quarter_px = QUARTER_PIXELS.with(Cell::get);
        if quarter_px == 0 {
            return wgpu::DepthBiasState::default();
        }
        wgpu::DepthBiasState {
            constant: 0,
            slope_scale: -(quarter_px as f32) * 0.25,
            clamp: 0.0,
        }
    }

    /// Sets the bias in quarter-pixels (`4 == 1.0 px`) until the returned guard drops.
    pub(crate) fn scope(quarter_px: u32) -> Guard {
        Guard(QUARTER_PIXELS.with(|p| p.replace(quarter_px)))
    }

    pub(crate) struct Guard(u32);

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0;
            QUARTER_PIXELS.with(|p| p.set(previous));
        }
    }
}

/// Depth role of the face pipelines built inside [`depth_prepass::scope`]
/// ([`iletki_wgpu::DepthPrepass`]).
///
/// Every role runs the same vertex and fragment shaders with the same rasterization state; the
/// roles differ only in write masks and the depth compare function. The Vulkan invariance rules
/// (Rule 2, Corollary 1) keep fragment generation, including depth, invariant across exactly these
/// state changes, so the depth-only and `Equal` pipelines produce the single pass's fragments.
pub(crate) mod depth_prepass {
    use std::cell::Cell;

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub(crate) enum Role {
        /// Single pass: faces test `GreaterEqual` and write depth.
        #[default]
        Shaded,
        /// Prepass: faces write depth with every color write masked off.
        DepthOnly,
        /// After a prepass: faces shade where their depth is `Equal` to the stored depth, without
        /// writing it.
        Equal,
        /// Counts samples whose depth is `Equal` to the stored depth, and writes nothing.
        TieProbe,
    }

    thread_local! {
        static ROLE: Cell<Role> = const { Cell::new(Role::Shaded) };
    }

    impl Role {
        /// Draws faces without color, with the position-only shaders where they exist.
        pub(crate) fn skips_color(self) -> bool {
            matches!(self, Self::DepthOnly | Self::TieProbe)
        }

        /// Tests `Equal` and leaves depth unchanged.
        pub(crate) fn tests_equal(self) -> bool {
            matches!(self, Self::Equal | Self::TieProbe)
        }
    }

    pub(crate) fn current() -> Role {
        ROLE.with(Cell::get)
    }

    /// Sets the role until the returned guard drops.
    pub(crate) fn scope(role: Role) -> Guard {
        Guard(ROLE.with(|r| r.replace(role)))
    }

    pub(crate) struct Guard(Role);

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0;
            ROLE.with(|r| r.set(previous));
        }
    }
}

pub(crate) mod depth_write {
    use std::cell::Cell;

    thread_local! {
        static WRITE: Cell<bool> = const { Cell::new(true) };
    }

    pub(crate) fn current() -> bool {
        WRITE.with(Cell::get)
    }

    /// Sets the depth-write flag until the returned guard drops.
    pub(crate) fn scope(write: bool) -> Guard {
        Guard(WRITE.with(|w| w.replace(write)))
    }

    pub(crate) struct Guard(bool);

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0;
            WRITE.with(|w| w.set(previous));
        }
    }
}
