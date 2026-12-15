//! Section caps coloured by the cut chunk ([`crate::SectionCapColors::FromChunk`]).
//!
//! Between a plane's stencil pass and its cap fill, a colour pass draws the back faces of the
//! chunks the plane crosses, clipped by that plane only, into a single-sample colour and depth
//! target: the nearest back face past the plane wins, which is the body the cap pixel lies in (as
//! a CAD viewer's back-face capping does). The fill then mixes each pixel's face colour into the
//! cap colour. Nothing here is created while caps use one colour.

use crate::face_batch::VertexLayout;
use crate::provoking;
use iletki_wgpu::{CAMERA_WGSL, PrepareCtx, wgpu};

/// Single-sample face colour written by the colour pass (straight sRGB bytes, alpha 1 where a
/// back face was found).
const CAP_FACE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const CAP_FACE_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Colour-pass helpers appended to the mesh shader (`@group(2)` = the stencil pass's plane).
const COLOR_HELPERS: &str = "
struct CapPlaneUniform {
    plane: vec4<f32>,
};

@group(2) @binding(0)
var<uniform> cap_plane: CapPlaneUniform;

struct CapFaceOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) plane_dist: f32,
    // Flat: indexed flat chunks hold a face's colour on its provoking vertex only.
    @location(1) @interpolate(flat) color: vec4<f32>,
};

fn cap_face_vertex(position: vec3<f32>, color: vec4<f32>, placement: ObjectUniforms) -> CapFaceOut {
    let pos_rel = object_position(placement, position);
    let dist = dot(cap_plane.plane.xyz, pos_rel) + cap_plane.plane.w + ILETKI_CLIP_TOLERANCE;
    return CapFaceOut(iletki_project_3d(pos_rel), dist, object_color(placement, color));
}

fn cap_face_hidden() -> CapFaceOut {
    return CapFaceOut(vec4<f32>(2.0, 2.0, 2.0, 1.0), -1.0, vec4<f32>(0.0));
}

@fragment
fn fs_cap_face(in: CapFaceOut) -> @location(0) vec4<f32> {
    if (in.plane_dist < 0.0) {
        discard;
    }
    return vec4<f32>(in.color.rgb, 1.0);
}
";

/// The cap fill line replaced in the chunk-coloured fill module.
const FILL_BASE_LINE: &str = "    let base_rgb = iletki_color_to_target(cap_quad.color.rgb);";
const FILL_CHUNK_LINES: &str =
    "    let face = textureLoad(cap_face_color, vec2<i32>(in.clip_pos.xy), 0);
    let face_weight = select(0.0, cap_quad.hatch_phase.z, face.a > 0.5);
    let base_rgb = iletki_color_to_target(mix(cap_quad.color.rgb, face.rgb, face_weight));";

/// The chunk-coloured cap fill shader: the default fill with the face colour mixed in.
pub(crate) fn fill_wgsl() -> Option<String> {
    let base = include_str!("shaders/section_cap.wgsl");
    base.contains(FILL_BASE_LINE).then(|| {
        format!(
            "{CAMERA_WGSL}\n{}\n@group(2) @binding(0)\nvar cap_face_color: texture_2d<f32>;\n",
            base.replace(FILL_BASE_LINE, FILL_CHUNK_LINES)
        )
    })
}

/// Pipelines of the colour pass and the chunk-coloured fill.
pub(crate) struct CapColorPipelines {
    pub(crate) texture_layout: wgpu::BindGroupLayout,
    pub(crate) direct: wgpu::RenderPipeline,
    pub(crate) packed: Option<wgpu::RenderPipeline>,
    pub(crate) storage: Option<wgpu::RenderPipeline>,
    pub(crate) storage_repeated: Option<wgpu::RenderPipeline>,
    pub(crate) fill: wgpu::RenderPipeline,
}

/// Layouts the colour pipelines bind, shared with the stencil and quad passes.
pub(crate) struct CapColorLayouts<'a> {
    pub(crate) vertex_layout: VertexLayout,
    pub(crate) object_layout: &'a wgpu::BindGroupLayout,
    pub(crate) packed_layout: Option<&'a wgpu::BindGroupLayout>,
    pub(crate) storage_layout: Option<&'a wgpu::BindGroupLayout>,
    pub(crate) plane_layout: &'a wgpu::BindGroupLayout,
    pub(crate) quad_layout: &'a wgpu::BindGroupLayout,
    pub(crate) globals_layout: &'a wgpu::BindGroupLayout,
    pub(crate) use_either_flat: bool,
}

impl CapColorPipelines {
    pub(crate) fn build<W>(ctx: &PrepareCtx<'_, W>, l: &CapColorLayouts<'_>) -> Option<Self> {
        let fill_src = fill_wgsl()?;
        let base_wgsl = provoking::adapt_flat_sampling(
            &format!(
                "{CAMERA_WGSL}\n{}\n{COLOR_HELPERS}",
                crate::globals::mesh3d_with_globals(false)
            ),
            l.use_either_flat,
        );
        let module = |label: &str, src: String| {
            ctx.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                })
        };
        let layout = |label: &str, group1: &wgpu::BindGroupLayout| {
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[
                        Some(ctx.camera_bind_group_layout),
                        Some(group1),
                        Some(l.plane_layout),
                        Some(l.globals_layout),
                    ],
                    immediate_size: 0,
                })
        };
        let face_pipeline =
            |label: &str,
             shader: &wgpu::ShaderModule,
             vs_entry: &str,
             pl_layout: &wgpu::PipelineLayout,
             buffers: &[Option<wgpu::VertexBufferLayout<'_>>]| {
                ctx.device
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some(label),
                        layout: Some(pl_layout),
                        vertex: wgpu::VertexState {
                            module: shader,
                            entry_point: Some(vs_entry),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            buffers,
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: shader,
                            entry_point: Some("fs_cap_face"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: CAP_FACE_FORMAT,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        // Back faces only: the nearest one past the plane is the body containing
                        // the cap pixel.
                        primitive: wgpu::PrimitiveState {
                            topology: wgpu::PrimitiveTopology::TriangleList,
                            front_face: wgpu::FrontFace::Ccw,
                            cull_mode: Some(wgpu::Face::Front),
                            ..wgpu::PrimitiveState::default()
                        },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: CAP_FACE_DEPTH_FORMAT,
                            depth_write_enabled: Some(true),
                            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                            stencil: wgpu::StencilState::default(),
                            bias: wgpu::DepthBiasState::default(),
                        }),
                        multisample: wgpu::MultisampleState::default(),
                        multiview_mask: None,
                        cache: ctx.pipeline_cache(),
                    })
            };

        let face_buffers = l.vertex_layout.buffers();
        let direct_shader = module(
            "iletki-3d direct section cap face shader",
            format!(
                "{base_wgsl}\n@vertex\nfn vs_cap_face_direct(v: VertIn) -> CapFaceOut {{\n    \
                 return cap_face_vertex(v.position, v.color, object);\n}}\n"
            ),
        );
        let direct = face_pipeline(
            "iletki-3d direct section cap face",
            &direct_shader,
            "vs_cap_face_direct",
            &layout("iletki-3d direct section cap face layout", l.object_layout),
            &face_buffers,
        );

        let slot_layout = |step_mode| wgpu::VertexBufferLayout {
            array_stride: size_of::<u32>() as u64,
            step_mode,
            attributes: &SLOT_ATTRIBUTE,
        };
        let with_slot = |step_mode| {
            let mut buffers = face_buffers.clone();
            buffers.push(Some(slot_layout(step_mode)));
            buffers
        };

        let packed = l.packed_layout.map(|packed_layout| {
            let shader = module(
                "iletki-3d packed section cap face shader",
                format!(
                    "{base_wgsl}\n{}\n@vertex\nfn vs_cap_face_batched(v: VertIn, @location(3) slot: u32) -> CapFaceOut {{\n    \
                     return cap_face_vertex(v.position, v.color, page_objects[slot]);\n}}\n",
                    include_str!("shaders/mesh3d_batched.wgsl")
                ),
            );
            face_pipeline(
                "iletki-3d packed section cap face",
                &shader,
                "vs_cap_face_batched",
                &layout("iletki-3d packed section cap face layout", packed_layout),
                &with_slot(wgpu::VertexStepMode::Vertex),
            )
        });

        let (storage, storage_repeated) = match l.storage_layout {
            Some(storage_layout) => {
                let shader = module(
                    "iletki-3d storage section cap face shader",
                    format!(
                        "{base_wgsl}\n{}\n@vertex\nfn vs_cap_face_storage(v: VertIn, @location(3) slot: u32) -> CapFaceOut {{\n    \
                         let st = load_storage_transform(slot);\n    \
                         if (!st.visible) {{\n        return cap_face_hidden();\n    }}\n    \
                         return cap_face_vertex(v.position, v.color, st.placement);\n}}\n",
                        crate::storage_batch::storage_wgsl()
                    ),
                );
                let pl_layout = layout("iletki-3d storage section cap face layout", storage_layout);
                (
                    Some(face_pipeline(
                        "iletki-3d storage section cap face",
                        &shader,
                        "vs_cap_face_storage",
                        &pl_layout,
                        &with_slot(wgpu::VertexStepMode::Vertex),
                    )),
                    Some(face_pipeline(
                        "iletki-3d repeated section cap face",
                        &shader,
                        "vs_cap_face_storage",
                        &pl_layout,
                        &with_slot(wgpu::VertexStepMode::Instance),
                    )),
                )
            }
            None => (None, None),
        };

        let texture_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("iletki-3d section cap face texture layout"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    }],
                });
        let fill_shader = module("iletki-3d chunk-coloured section cap shader", fill_src);
        let fill_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iletki-3d chunk-coloured section cap layout"),
                bind_group_layouts: &[
                    Some(ctx.camera_bind_group_layout),
                    Some(l.quad_layout),
                    Some(&texture_layout),
                ],
                immediate_size: 0,
            });
        let fill = crate::section_cap::cap_quad_pipeline(
            ctx,
            "iletki-3d chunk-coloured section cap quad",
            &fill_shader,
            &fill_layout,
        );
        Some(Self {
            texture_layout,
            direct,
            packed,
            storage,
            storage_repeated,
            fill,
        })
    }
}

const SLOT_ATTRIBUTE: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![3 => Uint32];

/// Per-view single-sample targets of the colour pass.
pub(crate) struct CapColorTargets {
    size: [u32; 2],
    pub(crate) color_view: wgpu::TextureView,
    pub(crate) depth_view: wgpu::TextureView,
    pub(crate) bind_group: wgpu::BindGroup,
}

impl CapColorTargets {
    /// Returns targets of `size`, reallocating `slot` when the size changed.
    pub(crate) fn ensure<'a>(
        slot: &'a mut Option<Self>,
        device: &wgpu::Device,
        texture_layout: &wgpu::BindGroupLayout,
        size: [u32; 2],
    ) -> Option<&'a Self> {
        let size = [size[0].max(1), size[1].max(1)];
        if slot.as_ref().is_none_or(|t| t.size != size) {
            let extent = wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            };
            let make = |label, format, usage| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: extent,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage,
                        view_formats: &[],
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default())
            };
            let color_view = make(
                "iletki-3d section cap face colour",
                CAP_FACE_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let depth_view = make(
                "iletki-3d section cap face depth",
                CAP_FACE_DEPTH_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            );
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-3d section cap face texture"),
                layout: texture_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                }],
            });
            *slot = Some(Self {
                size,
                color_view,
                depth_view,
                bind_group,
            });
        }
        slot.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_coloured_fill_replaces_the_base_colour_line() {
        let src = fill_wgsl().expect("the fill shader still has the base colour line");
        assert!(src.contains("cap_face_color"));
        assert!(!src.contains(FILL_BASE_LINE));
    }

    #[test]
    fn color_helpers_adapt_flat_interpolation_for_opengl() {
        let gl = provoking::adapt_flat_sampling(COLOR_HELPERS, true);
        assert!(gl.contains("@interpolate(flat, either)"));
        assert!(!gl.contains("@interpolate(flat, first)"));
        assert!(!gl.contains("@interpolate(flat)"));
    }
}
