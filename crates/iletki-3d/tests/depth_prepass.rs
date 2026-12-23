//! Headless GPU tests for `ViewportHost::set_depth_prepass`: with or without a depth prepass, a
//! frame renders the same color, depth samples, selection preview and picks, including exact
//! depth ties, mixed layers, materials, translucency, camera motion and GPU culling. With
//! `profiling`, chunks too large for the full deduplication table also render the same indexed
//! and unindexed, with and without the prepass. Where the scene depth cannot be sampled
//! (OpenGL), depth tests read its bits instead.

#![cfg(not(target_arch = "wasm32"))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic
)]

use iletki_3d::{
    ChunkOptions, EdgeStyle, Grid3DConfig, HiddenEdgeStyle, InfiniteGrid3DLayer, Material3D,
    MaterialId, Mesh3D, Scene3DLayer, SectionCapConfig, TransparencyMode, VisualStyle,
};
use iletki_core::{
    Camera, DrawPhase, DrawPhaseMask, PickId, Plane, Quat, RigidTransform3, Vec3, ViewportMode,
};
use iletki_wgpu::{
    DepthPrepass, DrawOrder, PaintCtx, PassHookCtx, PassHookMask, PassHookStage, PrepareCtx,
    RgbaImage, ViewportConfig, ViewportHost, ViewportLayer, wgpu,
};
mod support;

const ORIGIN: Vec3 = Vec3::new(661_858.0, 4_491_159.0, 120.0);
const PX: u32 = 96;

/// Stencil section caps and hardware clip distances (antialiased sections) where supported.
const BASE: wgpu::Features =
    wgpu::Features::DEPTH32FLOAT_STENCIL8.union(wgpu::Features::CLIP_DISTANCES);

/// A device with the `wanted` features the adapter supports.
fn device_with(wanted: wgpu::Features) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let adapter = support::adapter(wgpu::PowerPreference::LowPower)?;
    let (device, queue) = support::device(
        &adapter,
        &wgpu::DeviceDescriptor {
            label: Some("iletki-3d depth prepass test device"),
            required_features: adapter.features() & wanted,
            ..wgpu::DeviceDescriptor::default()
        },
    );
    Some((adapter, device, queue))
}

/// Bits searched per depth sample: depth values in `[0, 1]` order like their bit patterns, which
/// stay below `1 << 30`.
const DEPTH_BITS: u32 = 30;

/// What the depth-test search finds for a stored zero where fragment depth flushes denormals.
const FLUSHED_ZERO: u32 = 0x007F_FFFF;

/// Copies every depth sample of the scene into a readback buffer after the scene resolves. Where
/// the scene depth cannot be sampled (OpenGL), or with `by_depth_test`, it reads the same bits
/// through depth tests instead.
#[derive(Default)]
struct DepthProbe {
    by_depth_test: bool,
    /// Depth-test options: resolve each sample's hits (as on OpenGL), and pass every test.
    resolve_hits: bool,
    always: bool,
    sampled: Option<([u32; 3], wgpu::BindGroupLayout, wgpu::ComputePipeline)>,
    tested: Option<TestedDepth>,
    /// Storage buffer of the sampled path, and the readback buffer of either path.
    readback: Option<(Option<wgpu::Buffer>, wgpu::Buffer)>,
    /// `(row_bytes, padded_row_bytes)` of the readback buffer.
    rows: (u32, u32),
    /// Which path ran last: `Some(true)` for depth tests.
    ran_tested: Option<bool>,
    /// Selection slot ids of every sample when the frame draws them (`Rg16Uint`, packed).
    ids: Option<IdProbe>,
}

/// Copies every sample of the selection id target into a readback buffer.
struct IdProbe {
    key: [u32; 3],
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    samples: wgpu::Buffer,
    readback: wgpu::Buffer,
    ran: bool,
}

impl IdProbe {
    fn new(device: &wgpu::Device, key: [u32; 3]) -> Self {
        let [w, h, samples] = key;
        let multisampled = samples > 1;
        let texture = if multisampled {
            "texture_multisampled_2d<u32>"
        } else {
            "texture_2d<u32>"
        };
        let source = format!(
            "@group(0) @binding(0) var ids: {texture};
             @group(0) @binding(1) var<storage, read_write> out: array<u32>;
             @compute @workgroup_size(8, 8)
             fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
                 if (id.x >= {w}u || id.y >= {h}u) {{ return; }}
                 for (var s = 0u; s < {samples}u; s++) {{
                     let index = (id.y * {w}u + id.x) * {samples}u + s;
                     let sample = select(0, i32(s), {multisampled});
                     let v = textureLoad(ids, vec2<i32>(id.xy), sample);
                     out[index] = v.x | (v.y << 16u);
                 }}
             }}"
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("id probe"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("id probe"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("id probe"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("id probe"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let size = u64::from(w * h * samples * 4);
        let buffer = |usage, label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            key,
            layout,
            pipeline,
            samples: buffer(
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                "id probe samples",
            ),
            readback: buffer(
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                "id probe readback",
            ),
            ran: false,
        }
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
    ) {
        let [w, h, _] = self.key;
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("id probe"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.samples.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&self.samples, 0, &self.readback, 0, self.samples.size());
        self.ran = true;
    }

    fn read(&self, device: &wgpu::Device) -> Option<Vec<u32>> {
        if !self.ran {
            return None;
        }
        let slice = self.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let ids = slice
            .get_mapped_range()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        self.readback.unmap();
        Some(ids)
    }
}

impl DepthProbe {
    fn by_depth_test() -> Self {
        Self {
            by_depth_test: true,
            ..Self::default()
        }
    }

    /// Depth tests whose hits are resolved per sample, as on OpenGL; with `always`, every test
    /// passes, so every covered sample reads all `DEPTH_BITS` bits.
    fn by_resolved_depth_test(always: bool) -> Self {
        Self {
            by_depth_test: true,
            resolve_hits: true,
            always,
            ..Self::default()
        }
    }

    /// The depth bits of every sample, row by row.
    fn read(&self, device: &wgpu::Device) -> Vec<u32> {
        let (_, readback) = self.readback.as_ref().expect("depth probe ran");
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let (row_bytes, padded) = self.rows;
        let bits = slice
            .get_mapped_range()
            .unwrap()
            .chunks(padded as usize)
            .flat_map(|row| row[..row_bytes as usize].as_chunks::<4>().0.to_vec())
            .map(u32::from_le_bytes)
            .map(|bits| {
                // Fragment depth flushes denormals to zero, so depth tests cannot tell zero from
                // a denormal: the search ends on the largest denormal for a stored zero.
                if self.ran_tested == Some(true) && bits == FLUSHED_ZERO {
                    0
                } else {
                    bits
                }
            })
            .collect();
        readback.unmap();
        bits
    }

    fn encode_sampled<W>(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
        depth: &wgpu::TextureView,
    ) {
        let [w, h] = ctx.active_px;
        let samples = ctx.msaa_samples;
        let key = [w, h, samples];
        if self.sampled.as_ref().is_none_or(|(k, _, _)| *k != key) {
            let multisampled = samples > 1;
            let texture = if multisampled {
                "texture_depth_multisampled_2d"
            } else {
                "texture_depth_2d"
            };
            // `textureLoad`'s last argument is the sample index (multisampled) or mip level 0.
            let source = format!(
                "@group(0) @binding(0) var depth: {texture};
                 @group(0) @binding(1) var<storage, read_write> out: array<u32>;
                 @compute @workgroup_size(8, 8)
                 fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
                     if (id.x >= {w}u || id.y >= {h}u) {{ return; }}
                     for (var s = 0u; s < {samples}u; s++) {{
                         let index = (id.y * {w}u + id.x) * {samples}u + s;
                         let sample = select(0, i32(s), {multisampled});
                         out[index] = bitcast<u32>(textureLoad(depth, vec2<i32>(id.xy), sample));
                     }}
                 }}"
            );
            let module = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("depth probe"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
            let layout = ctx
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("depth probe"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Depth,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });
            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("depth probe"),
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    });
            let pipeline = ctx
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("depth probe"),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            let size = u64::from(w * h * samples * 4);
            let buffer = |usage, label| {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            self.readback = Some((
                Some(buffer(
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    "depth probe samples",
                )),
                buffer(
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    "depth probe readback",
                ),
            ));
            self.rows = (w * samples * 4, w * samples * 4);
            self.sampled = Some((key, layout, pipeline));
        }
        let (Some((_, layout, pipeline)), Some((Some(samples_buf), readback))) =
            (&self.sampled, &self.readback)
        else {
            return;
        };
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("depth probe"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: samples_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(samples_buf, 0, readback, 0, samples_buf.size());
    }

    fn encode_tested<W>(&mut self, encoder: &mut wgpu::CommandEncoder, ctx: &PassHookCtx<'_, W>) {
        let [w, h] = ctx.active_px;
        let samples = ctx.msaa_samples;
        let key = [w, h, ctx.allocated_px[0], ctx.allocated_px[1], samples];
        if self.tested.as_ref().is_none_or(|t| t.key != key) {
            let resolve =
                self.resolve_hits || ctx.device.adapter_info().backend == wgpu::Backend::Gl;
            let tested = TestedDepth::new(ctx, key, resolve, self.always);
            self.rows = (tested.row_bytes, tested.padded_row_bytes);
            self.readback = Some((None, tested.readback.clone()));
            self.tested = Some(tested);
        }
        if let Some(tested) = &self.tested {
            tested.encode(encoder, ctx);
        }
    }
}

/// Depth readout without sampling the depth texture. For each sample and each bit from the
/// highest, a full-screen pass writes `candidate | bit` as fragment depth against the scene depth
/// with `LessEqual` and no depth writes, and a second pass keeps the bit for the samples that
/// passed. `DEPTH_BITS` steps per sample leave the stored bits of every sample.
///
/// OpenGL reads nothing from a multisampled hit target, so there (and with `resolve`) the test
/// pass shades per sample and writes only the current one, and the update pass reads the
/// resolved hits: the written sample leaves a non-zero resolved value.
struct TestedDepth {
    /// Active width and height, allocated width and height, and sample count.
    key: [u32; 5],
    /// One `(bit, sample, samples, 0)` step per pass, at `stride` bytes.
    _steps: wgpu::Buffer,
    stride: u32,
    acc: [wgpu::Texture; 2],
    acc_views: [wgpu::TextureView; 2],
    hit_view: wgpu::TextureView,
    /// The multisampled hit target resolved into `hit_view`, with `resolve`.
    hit_ms_view: Option<wgpu::TextureView>,
    test_groups: [wgpu::BindGroup; 2],
    update_groups: [wgpu::BindGroup; 2],
    test: wgpu::RenderPipeline,
    update: wgpu::RenderPipeline,
    readback: wgpu::Buffer,
    row_bytes: u32,
    padded_row_bytes: u32,
}

impl TestedDepth {
    fn new<W>(ctx: &PassHookCtx<'_, W>, key: [u32; 5], resolve: bool, always: bool) -> Self {
        use wgpu::util::DeviceExt;
        let device = ctx.device;
        let [w, h, aw, ah, samples] = key;
        let resolve = resolve && samples > 1;
        let multisampled = samples > 1 && !resolve;
        // naga's GLSL output cannot assign a `sample_mask` output (wgpu 30), so the resolved
        // variant shades per sample and keeps only the current one.
        let (sample_input, keep_sample) = if resolve {
            (
                ", @builtin(sample_index) sample: u32",
                "if (sample != step.sample) { discard; }",
            )
        } else {
            ("", "")
        };
        let hit_texture = if multisampled {
            "texture_multisampled_2d<f32>"
        } else {
            "texture_2d<f32>"
        };
        let source = format!(
            "struct Step {{ bit: u32, sample: u32, samples: u32, pad: u32 }};
             @group(0) @binding(0) var<uniform> step: Step;
             @group(0) @binding(1) var acc: texture_2d<u32>;
             @group(0) @binding(2) var hit: {hit_texture};
             @vertex
             fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
                 let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
                 return vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0);
             }}
             struct TestOut {{ @location(0) hit: vec4<f32>, @builtin(frag_depth) depth: f32 }};
             @fragment
             fn fs_test(@builtin(position) pos: vec4<f32>{sample_input}) -> TestOut {{
                 {keep_sample}
                 let xy = vec2<u32>(pos.xy);
                 let at = vec2<u32>(xy.x * step.samples + step.sample, xy.y);
                 let candidate = textureLoad(acc, at, 0).x | step.bit;
                 return TestOut(vec4<f32>(1.0), bitcast<f32>(candidate));
             }}
             @fragment
             fn fs_update(@builtin(position) pos: vec4<f32>) -> @location(0) u32 {{
                 let at = vec2<u32>(pos.xy);
                 let old = textureLoad(acc, at, 0).x;
                 if (at.x % step.samples != step.sample) {{ return old; }}
                 let passed = textureLoad(hit, vec2<u32>(at.x / step.samples, at.y), {index}).x;
                 return select(old, old | step.bit, passed > 0.0);
             }}",
            index = if multisampled { "step.sample" } else { "0" },
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("depth test probe"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let step_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(16),
            },
            count: None,
        };
        let texture_entry = |binding, sample_type, multisampled| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled,
            },
            count: None,
        };
        let acc_entry = texture_entry(1, wgpu::TextureSampleType::Uint, false);
        let hit_entry = texture_entry(
            2,
            wgpu::TextureSampleType::Float { filterable: false },
            multisampled,
        );
        let test_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("depth test probe"),
            entries: &[step_entry, acc_entry],
        });
        let update_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("depth test probe update"),
            entries: &[step_entry, acc_entry, hit_entry],
        });
        let pipeline = |layout: &wgpu::BindGroupLayout,
                        fragment: &str,
                        format: wgpu::TextureFormat,
                        depth: Option<wgpu::DepthStencilState>,
                        count: u32| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("depth test probe"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("depth test probe"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: depth,
                multisample: wgpu::MultisampleState {
                    count,
                    ..wgpu::MultisampleState::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fragment),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let test = pipeline(
            &test_layout,
            "fs_test",
            wgpu::TextureFormat::R8Unorm,
            Some(wgpu::DepthStencilState {
                format: ctx.depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(if always {
                    wgpu::CompareFunction::Always
                } else {
                    wgpu::CompareFunction::LessEqual
                }),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            samples,
        );
        let update = pipeline(
            &update_layout,
            "fs_update",
            wgpu::TextureFormat::R32Uint,
            None,
            1,
        );

        let stride = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let mut steps = Vec::new();
        for sample in 0..samples {
            for bit in (0..DEPTH_BITS).rev() {
                let mut step = [1u32 << bit, sample, samples, 0]
                    .map(u32::to_le_bytes)
                    .concat();
                step.resize(stride as usize, 0);
                steps.extend(step);
            }
        }
        let steps = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("depth test probe steps"),
            contents: &steps,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let texture = |label, size: [u32; 2], format, count, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: count,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let acc_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let acc = [0, 1].map(|_| {
            texture(
                "depth test probe bits",
                [w * samples, h],
                wgpu::TextureFormat::R32Uint,
                1,
                acc_usage,
            )
        });
        let acc_views = [0, 1].map(|i| acc[i].create_view(&Default::default()));
        let hit = texture(
            "depth test probe hits",
            [aw, ah],
            wgpu::TextureFormat::R8Unorm,
            if resolve { 1 } else { samples },
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let hit_view = hit.create_view(&Default::default());
        let hit_ms_view = resolve.then(|| {
            texture(
                "depth test probe sample hits",
                [aw, ah],
                wgpu::TextureFormat::R8Unorm,
                samples,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
            .create_view(&Default::default())
        });
        let step_binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &steps,
            offset: 0,
            size: wgpu::BufferSize::new(16),
        });
        let test_groups = [0, 1].map(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("depth test probe"),
                layout: &test_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: step_binding.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&acc_views[i]),
                    },
                ],
            })
        });
        let update_groups = [0, 1].map(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("depth test probe update"),
                layout: &update_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: step_binding.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&acc_views[i]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&hit_view),
                    },
                ],
            })
        });
        let row_bytes = w * samples * 4;
        let padded_row_bytes = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("depth test probe readback"),
            size: u64::from(padded_row_bytes * h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            key,
            _steps: steps,
            stride,
            acc,
            acc_views,
            hit_view,
            hit_ms_view,
            test_groups,
            update_groups,
            test,
            update,
            readback,
            row_bytes,
            padded_row_bytes,
        }
    }

    fn encode<W>(&self, encoder: &mut wgpu::CommandEncoder, ctx: &PassHookCtx<'_, W>) {
        let [w, h, _, _, samples] = self.key;
        let color = |view, load| wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        };
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("depth test probe clear"),
            color_attachments: &[Some(color(&self.acc_views[0], clear))],
            ..Default::default()
        });
        fn keep<V>() -> wgpu::Operations<V> {
            wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }
        }
        let mut current = 0;
        for step in 0..samples * DEPTH_BITS {
            let offset = [step * self.stride];
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("depth test probe"),
                    color_attachments: &[Some(match &self.hit_ms_view {
                        Some(ms) => wgpu::RenderPassColorAttachment {
                            resolve_target: Some(&self.hit_view),
                            ..color(ms, clear)
                        },
                        None => color(&self.hit_view, clear),
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: ctx.depth_stencil_view,
                        depth_ops: Some(keep()),
                        stencil_ops: ctx.depth_format.has_stencil_aspect().then(keep),
                    }),
                    ..Default::default()
                });
                pass.set_viewport(0.0, 0.0, w as f32, h as f32, 0.0, 1.0);
                pass.set_pipeline(&self.test);
                pass.set_bind_group(0, &self.test_groups[current], &offset);
                pass.draw(0..3, 0..1);
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("depth test probe update"),
                    color_attachments: &[Some(color(&self.acc_views[1 - current], clear))],
                    ..Default::default()
                });
                pass.set_pipeline(&self.update);
                pass.set_bind_group(0, &self.update_groups[current], &offset);
                pass.draw(0..3, 0..1);
            }
            current = 1 - current;
        }
        encoder.copy_texture_to_buffer(
            self.acc[current].as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_row_bytes),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w * samples,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }
}

impl<W> ViewportLayer<W> for DepthProbe {
    fn id(&self) -> u16 {
        999 - u16::from(self.by_depth_test)
            - 2 * u16::from(self.resolve_hits)
            - 4 * u16::from(self.always)
    }

    fn phases(&self) -> DrawPhaseMask {
        DrawPhaseMask::NONE
    }

    fn prepare(&mut self, _ctx: &mut PrepareCtx<'_, W>) -> bool {
        false
    }

    fn pass_hooks(&self, _viewport_id: iletki_core::ViewportId) -> PassHookMask {
        PassHookMask::POST_SCENE_RESOLVED
    }

    fn encode_pass_hook(
        &mut self,
        stage: PassHookStage,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
    ) {
        if stage != PassHookStage::PostSceneResolved {
            return;
        }
        if let Some(view) = ctx.selection_id_view
            && !self.by_depth_test
        {
            let key = [ctx.active_px[0], ctx.active_px[1], ctx.msaa_samples];
            if self.ids.as_ref().is_none_or(|p| p.key != key) {
                self.ids = Some(IdProbe::new(ctx.device, key));
            }
            if let Some(ids) = &mut self.ids {
                ids.encode(ctx.device, encoder, view);
            }
        }
        match ctx.depth_sample_view {
            Some(depth) if !self.by_depth_test => {
                self.encode_sampled(encoder, ctx, depth);
                self.ran_tested = Some(false);
            }
            _ => {
                self.encode_tested(encoder, ctx);
                self.ran_tested = Some(true);
            }
        }
    }

    fn paint(&self, _phase: DrawPhase, _pass: &mut wgpu::RenderPass<'_>, _ctx: &PaintCtx<'_, W>) {}
}

/// Everything a frame shows to the user or the application.
#[derive(Debug, PartialEq)]
struct Frame {
    color: Vec<u8>,
    depth: Vec<u32>,
    preview: Option<Vec<u32>>,
    /// Selection slot ids of every sample and the preview of the frame that drew them, where the
    /// preview runs (the frame also draws the depth probe's pass hook).
    ids: Option<Vec<u32>>,
    probed_preview: Option<Vec<u32>>,
    picks: Vec<Vec<u64>>,
}

#[derive(Clone, Copy)]
struct Setup {
    mode: ViewportMode,
    msaa: u32,
}

const SETUPS: [Setup; 4] = [
    Setup {
        mode: ViewportMode::OnDemand,
        msaa: 4,
    },
    Setup {
        mode: ViewportMode::Continuous,
        msaa: 4,
    },
    Setup {
        mode: ViewportMode::OnDemand,
        msaa: 1,
    },
    Setup {
        mode: ViewportMode::Continuous,
        msaa: 1,
    },
];

fn camera(eye: Vec3, target: Vec3) -> Camera {
    Camera::perspective_3d(
        ORIGIN + eye,
        ORIGIN + target,
        Vec3::Z,
        50.0_f64.to_radians(),
        0.05,
    )
}

/// Poses around the models, so a moving camera crosses every depth relation.
fn poses() -> Vec<Camera> {
    vec![
        camera(Vec3::new(0.0, -0.01, 12.0), Vec3::ZERO),
        camera(Vec3::new(7.0, -6.0, 5.0), Vec3::new(0.0, 0.0, -0.5)),
        camera(Vec3::new(-6.5, 3.0, 2.0), Vec3::new(0.3, 0.0, 0.0)),
        camera(Vec3::new(0.5, 8.0, -3.0), Vec3::new(0.0, 0.0, -1.0)),
    ]
}

fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    layers: &mut [&mut dyn ViewportLayer<()>],
) {
    for _ in 0..3 {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(device, queue, &mut enc, &(), layers);
        queue.submit([enc.finish()]);
    }
}

/// Renders every pose with `prepass` and returns the frames and whether the prepass ran.
fn capture(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    setup: Setup,
    prepass: DepthPrepass,
    clip: &[Plane],
    layers: &mut [&mut dyn ViewportLayer<()>],
) -> (Vec<Frame>, bool, bool) {
    let mut host = ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            initial_px: [PX, PX],
            msaa_samples: setup.msaa,
            mode: setup.mode,
            upload_budget: iletki_core::UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    host.set_depth_prepass(prepass);
    let mut frames = Vec::new();
    let mut active = true;
    let mut gpu_cull = true;
    for pose in poses() {
        *host.camera_mut() = pose;
        host.camera_mut().set_clip_planes(clip);
        render(device, queue, &mut host, layers);
        active &= host.depth_prepass_active();
        gpu_cull &= layers.iter().any(|l| l.uses_gpu_culling(host.id()));
        let color: RgbaImage = host.readback_rgba_blocking(device, queue).unwrap();

        // Styles without a selection preview (Technical) yield `None` on both sides.
        let preview = host.supports_color_frame_selection(device).then(|| {
            host.set_color_frame_selection_rect(Some([PX / 4, PX / 4, PX / 2, PX / 2]));
            let mut enc = device.create_command_encoder(&Default::default());
            host.render_to_texture(device, queue, &mut enc, &(), layers);
            queue.submit([enc.finish()]);
            active &= host.depth_prepass_active();
            let slots = host
                .take_color_frame_selection_preview(device)
                .map(|mut pending| {
                    support::wait(std::future::poll_fn(|_| pending.try_read())).unwrap()
                });
            host.set_color_frame_selection_rect(None);
            slots
        });
        let preview = preview.flatten();

        let picks = [
            [PX / 2, PX / 2, 1, 1],
            [PX / 3, PX / 2, 9, 5],
            [0, 0, PX, PX],
        ]
        .into_iter()
        .map(|rect| {
            let mut ids: Vec<u64> = host
                .pick_rect_blocking(device, queue, &(), layers, rect)
                .unwrap()
                .iter()
                .map(|hit| hit.id.to_u64())
                .collect();
            ids.sort_unstable();
            ids
        })
        .collect();

        let mut probe = DepthProbe::default();
        let mut probed: Vec<&mut dyn ViewportLayer<()>> = Vec::new();
        for layer in layers.iter_mut() {
            probed.push(&mut **layer);
        }
        probed.push(&mut probe);
        let previews = host.supports_color_frame_selection(device);
        if previews {
            host.set_color_frame_selection_rect(Some([PX / 4, PX / 4, PX / 2, PX / 2]));
        }
        host.mark_dirty(iletki_core::DirtyFlags::STATIC_SCENE);
        render(device, queue, &mut host, &mut probed);
        active &= host.depth_prepass_active();
        let probed_preview = previews
            .then(|| {
                let slots = host
                    .take_color_frame_selection_preview(device)
                    .map(|mut pending| {
                        support::wait(std::future::poll_fn(|_| pending.try_read())).unwrap()
                    });
                host.set_color_frame_selection_rect(None);
                slots
            })
            .flatten();
        let depth = probe.read(device);
        let ids = probe.ids.as_ref().and_then(|ids| ids.read(device));

        frames.push(Frame {
            color: color.pixels,
            depth,
            preview,
            ids,
            probed_preview,
            picks,
        });
    }
    (frames, active, gpu_cull)
}

/// Asserts that `On` and `Auto` render exactly what `Off` renders, and whether `On` used the
/// prepass on every frame.
fn assert_exact(
    case: &str,
    features: wgpu::Features,
    expect_prepass: bool,
    expect_gpu_cull: bool,
    clip: &[Plane],
    make: &dyn Fn() -> Vec<Box<dyn ViewportLayer<()>>>,
) {
    let Some((adapter, device, queue)) = device_with(features) else {
        return;
    };
    for setup in SETUPS {
        let run = |prepass| {
            let mut owned = make();
            let mut layers: Vec<&mut dyn ViewportLayer<()>> =
                owned.iter_mut().map(|l| &mut **l as _).collect();
            capture(&adapter, &device, &queue, setup, prepass, clip, &mut layers)
        };
        let (off, off_active, off_cull) = run(DepthPrepass::Off);
        let (auto, auto_active, _) = run(DepthPrepass::Auto);
        let (on, on_active, on_cull) = run(DepthPrepass::On);
        let label = format!("{case} {:?} msaa={}", setup.mode, setup.msaa);
        assert_eq!(
            (off_cull, on_cull),
            (expect_gpu_cull, expect_gpu_cull),
            "{label}: GPU culling"
        );
        assert!(
            !off_active && !auto_active,
            "{label}: Off and Auto draw a single pass"
        );
        assert_eq!(on_active, expect_prepass, "{label}: prepass active");
        assert!(
            off.iter().any(|f| f
                .color
                .as_chunks::<4>()
                .0
                .iter()
                .any(|p| p[..] != off[0].color[..4])),
            "{label}: the scene is visible"
        );
        for (pose, ((off, auto), on)) in off.iter().zip(&auto).zip(&on).enumerate() {
            for (name, other) in [("Auto", auto), ("On", on)] {
                let color_px = off
                    .color
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(other.color.as_chunks::<4>().0)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    color_px, 0,
                    "{label} pose {pose}: {name} color pixels differ"
                );
                let depth_samples = off
                    .depth
                    .iter()
                    .zip(&other.depth)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    depth_samples, 0,
                    "{label} pose {pose}: {name} depth samples differ"
                );
                if let (Some(a), Some(b)) = (&off.ids, &other.ids) {
                    let first = a.iter().zip(b).position(|(x, y)| x != y);
                    if first.is_some() {
                        // Tell a difference of the prepass from a single pass that does not
                        // repeat its own selection ids.
                        let again = run(DepthPrepass::Off).0;
                        let repeat = again
                            .get(pose)
                            .and_then(|f| f.ids.as_ref())
                            .map(|again| differences(a, again));
                        panic!(
                            "{label} pose {pose}: {name} selection ids differ: {}; depth there \
                             {:?}; Off again differs from Off in {repeat:?}",
                            differences(a, b),
                            first.map(|i| (off.depth.get(i), other.depth.get(i)))
                        );
                    }
                }
                assert_eq!(
                    off.probed_preview, other.probed_preview,
                    "{label} pose {pose}: {name} preview with a pass hook"
                );
                assert_eq!(
                    off.preview, other.preview,
                    "{label} pose {pose}: {name} preview"
                );
                assert_eq!(off.picks, other.picks, "{label} pose {pose}: {name} picks");
            }
        }
    }
}

fn quad(m: &mut Mesh3D, z: f64, half: f64, color: [u8; 4], pick: PickId) {
    let v = |x: f64, y: f64| Vec3::new(x, y, z);
    m.push_triangle(v(-half, -half), v(half, -half), v(half, half), color, pick);
    m.push_triangle(v(-half, -half), v(half, half), v(-half, half), color, pick);
}

/// Shows every chunk in one plain colour: the draw order decides each pixel, and lighting adds no
/// rounding that depends on which other triangles a software rasterizer draws.
fn plain_lighting() -> iletki_3d::SceneLighting {
    let mut lighting = iletki_3d::SceneLighting::default();
    lighting.key_intensity = 0.0;
    lighting.fill_intensity = 0.0;
    lighting.headlight_intensity = 0.0;
    lighting.specular_intensity = 0.0;
    lighting.sky_color = [1.0; 3];
    lighting.sky_intensity = 1.0;
    lighting.ground_color = [1.0; 3];
    lighting.ground_intensity = 1.0;
    lighting
}

/// Boxes, coplanar quads and coincident boxes in several chunks: many exact depth ties.
fn tie_layer(id: u16, shift: f64, edges: bool) -> Scene3DLayer {
    let mut layer = Scene3DLayer::new(id);
    let colors = [
        [220, 60, 40, 255],
        [40, 180, 90, 255],
        [50, 90, 230, 255],
        [230, 200, 40, 255],
    ];
    for (i, color) in colors.into_iter().enumerate() {
        let i = i as u32;
        let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(shift, 0.0, 0.0));
        // The same box in every chunk: every face ties with the other chunks' faces.
        m.push_box(
            Vec3::new(-1.2, -1.2, -1.5),
            Vec3::new(1.2, 1.2, 0.0),
            color,
            PickId::new(id, 10 + i, 0),
            edges,
        );
        m.set_closed_solid(i.is_multiple_of(2));
        // Coplanar quads on top of the box and at the floor, overlapping each other.
        quad(
            &mut m,
            0.0,
            1.6 - f64::from(i) * 0.3,
            color,
            PickId::new(id, 20 + i, 0),
        );
        quad(&mut m, -2.0, 3.0, color, PickId::new(id, 30 + i, 0));
        layer.insert(m);
    }
    let mut far = Mesh3D::at_origin(ORIGIN + Vec3::new(shift, 0.5, 0.0));
    far.push_box(
        Vec3::new(-0.6, -0.6, -3.0),
        Vec3::new(0.6, 0.6, 1.2),
        [140, 60, 200, 255],
        PickId::new(id, 40, 0),
        edges,
    );
    layer.insert(far);
    layer
}

/// Depth read through depth tests matches depth read by sampling, bit for bit, on every sample.
/// OpenGL compares frames with depth tests only, since its scene depth is not sampleable.
#[test]
fn depth_tests_read_the_same_depth_as_sampling() {
    let Some((adapter, device, queue)) = device_with(BASE) else {
        return;
    };
    let plane =
        Plane::from_normal_point(Vec3::new(1.0, 0.2, 0.0), ORIGIN + Vec3::new(0.3, 0.0, 0.0))
            .unwrap();
    for setup in SETUPS {
        for clip in [&[][..], std::slice::from_ref(&plane)] {
            let mut host = ViewportHost::new_with_adapter(
                &device,
                &adapter,
                ViewportConfig {
                    initial_px: [PX, PX],
                    msaa_samples: setup.msaa,
                    mode: setup.mode,
                    upload_budget: iletki_core::UploadBudget::UNLIMITED,
                    ..ViewportConfig::default()
                },
            )
            .unwrap();
            host.set_depth_prepass(DepthPrepass::On);
            let mut scene = section_layer();
            for pose in poses() {
                *host.camera_mut() = pose;
                host.camera_mut().set_clip_planes(clip);
                let mut sampled = DepthProbe::default();
                let mut tested = DepthProbe::by_depth_test();
                let mut resolved = DepthProbe::by_resolved_depth_test(false);
                let mut every = DepthProbe::by_resolved_depth_test(true);
                render(
                    &device,
                    &queue,
                    &mut host,
                    &mut [
                        &mut scene,
                        &mut sampled,
                        &mut tested,
                        &mut resolved,
                        &mut every,
                    ],
                );
                let by_test = tested.read(&device);
                let samples = (PX * PX * setup.msaa) as usize;
                assert_eq!(by_test.len(), samples);
                let distinct: std::collections::BTreeSet<u32> = by_test.iter().copied().collect();
                assert!(distinct.len() > 64, "{} distinct depths", distinct.len());
                let label = format!("msaa {} clip {}", setup.msaa, clip.len());
                // When every test passes, every sample of every pixel reads the same depth, at
                // least 1.0 (fragment depth above 1.0 may be clamped or dropped).
                let every = every.read(&device);
                let top = every.first().copied().unwrap_or(0);
                assert!(
                    top >= 1.0_f32.to_bits() && every.iter().all(|&d| d == top),
                    "{label}: {} of {samples} samples read other than {top:#x}",
                    every.iter().filter(|&&d| d != top).count()
                );
                assert!(
                    resolved.read(&device) == by_test,
                    "{label}: resolved depth tests read other depth"
                );
                match sampled.ran_tested {
                    Some(false) => {
                        let by_sampling = sampled.read(&device);
                        assert!(
                            by_sampling == by_test,
                            "{label}: depth tests read other depth than sampling: {}",
                            differences(&by_sampling, &by_test)
                        );
                    }
                    _ => assert_eq!(adapter.get_info().backend, wgpu::Backend::Gl),
                }
            }
        }
    }
}

#[test]
fn exact_depth_ties_render_the_same_with_and_without_prepass() {
    assert_exact("ties", BASE, true, false, &[], &|| {
        vec![Box::new(tie_layer(1, 0.0, true))]
    });
}

#[test]
fn mixed_layers_render_the_same_with_and_without_prepass() {
    // Two meshes layers that tie with each other, a grid and backface culling.
    assert_exact("mixed", BASE, true, false, &[], &|| {
        let mut culled = tie_layer(2, 0.3, false);
        culled.set_backface_culling(true);
        vec![
            Box::new(tie_layer(1, 0.0, true)),
            Box::new(InfiniteGrid3DLayer::new(7, Grid3DConfig::default())),
            Box::new(culled),
        ]
    });
    // An `Under` layer has no prepass yet: the whole frame draws a single pass.
    assert_exact("mixed under", BASE, false, false, &[], &|| {
        let mut under = tie_layer(2, 0.3, false);
        under.set_draw_order(DrawOrder::Under);
        vec![Box::new(tie_layer(1, 0.0, true)), Box::new(under)]
    });
}

#[test]
fn materials_and_translucency_render_the_same_with_and_without_prepass() {
    let translucent = |mode| {
        let mut layer = tie_layer(1, 0.0, true);
        let mut glass = Mesh3D::at_origin(ORIGIN);
        glass.push_box(
            Vec3::new(-2.0, -0.4, -1.0),
            Vec3::new(2.0, 0.4, 0.8),
            [90, 200, 230, 120],
            PickId::new(1, 50, 0),
            true,
        );
        layer.insert(glass);
        layer.set_transparency_mode(mode);
        layer
    };
    // Translucent chunks draw after opaque depth in both modes.
    assert_exact("sorted alpha", BASE, true, false, &[], &|| {
        vec![Box::new(translucent(TransparencyMode::SortedAlpha))]
    });
    assert_exact("oit", BASE, true, false, &[], &|| {
        vec![Box::new(translucent(TransparencyMode::Wboit))]
    });
    // Custom materials have no prepass yet.
    assert_exact("materials", BASE, false, false, &[], &|| {
        let mut layer = tie_layer(1, 0.0, true);
        let mut m = Mesh3D::at_origin(ORIGIN);
        m.push_box(
            Vec3::new(-0.5, -2.0, -1.0),
            Vec3::new(0.5, 2.0, 0.5),
            [255, 255, 255, 255],
            PickId::new(1, 60, 0),
            true,
        );
        let chunk = layer.insert(m);
        let material = layer.insert_material(Material3D {
            base_color_factor: [0.9, 0.4, 0.1, 1.0],
            roughness: 0.3,
            metallic: 0.8,
            ..Material3D::default()
        });
        layer.set_chunk_material(chunk, material);
        vec![Box::new(layer)]
    });
}

#[test]
fn edge_styles_render_the_same_with_and_without_prepass() {
    assert_exact("wide hidden edges", BASE, true, false, &[], &|| {
        let mut layer = tie_layer(1, 0.0, true);
        layer.set_edge_style(
            EdgeStyle::new(2.5).hidden(Some(HiddenEdgeStyle::new([200, 200, 220, 140]))),
        );
        vec![Box::new(layer)]
    });
}

/// The tie scene plus a chunk sections never cut, under one layer of clip planes.
fn section_layer() -> Scene3DLayer {
    let mut layer = tie_layer(1, 0.0, true);
    let mut exempt = Mesh3D::at_origin(ORIGIN + Vec3::new(0.4, -0.3, 0.0));
    exempt.push_box(
        Vec3::new(-0.5, -0.5, -1.0),
        Vec3::new(0.5, 0.5, 0.9),
        [30, 200, 210, 255],
        PickId::new(1, 50, 0),
        true,
    );
    layer.insert_with_options(exempt, ChunkOptions::new().clipped(false));
    layer
}

/// A sample that a section cuts away keeps no selection id, and a frame that draws selection ids
/// shows the same colours as one that does not.
#[test]
fn sections_leave_no_selection_ids_on_cut_samples() {
    let cut = Plane::from_normal_point(Vec3::new(1.0, 0.2, 0.0), ORIGIN + Vec3::new(0.3, 0.0, 0.0))
        .unwrap();
    for features in [BASE, wgpu::Features::DEPTH32FLOAT_STENCIL8] {
        let Some((adapter, device, queue)) = device_with(features) else {
            return;
        };
        for materials in [false, true] {
            for setup in SETUPS {
                let label = format!("{features:?} {materials} {:?} {}", setup.mode, setup.msaa);
                let mut layer = section_layer();
                if materials {
                    let id = layer.insert_material(Material3D::default());
                    let mut metal = Mesh3D::at_origin(ORIGIN);
                    quad(
                        &mut metal,
                        0.4,
                        1.0,
                        [90, 90, 90, 255],
                        PickId::new(1, 60, 0),
                    );
                    let chunk = layer.insert(metal);
                    layer.set_chunk_material(chunk, id);
                }
                let mut host = ViewportHost::new_with_adapter(
                    &device,
                    &adapter,
                    ViewportConfig {
                        initial_px: [PX, PX],
                        msaa_samples: setup.msaa,
                        mode: setup.mode,
                        upload_budget: iletki_core::UploadBudget::UNLIMITED,
                        ..ViewportConfig::default()
                    },
                )
                .unwrap();
                if !host.supports_color_frame_selection(&device) {
                    return;
                }
                for (pose, camera) in poses().into_iter().enumerate() {
                    let mut probe = DepthProbe::default();
                    *host.camera_mut() = camera;
                    host.camera_mut().set_clip_planes(&[cut]);
                    let mut frame = |rect| {
                        host.set_color_frame_selection_rect(rect);
                        host.mark_dirty(iletki_core::DirtyFlags::STATIC_SCENE);
                        let mut layers: [&mut dyn ViewportLayer<()>; 2] = [&mut layer, &mut probe];
                        render(&device, &queue, &mut host, &mut layers);
                        host.readback_rgba_blocking(&device, &queue).unwrap().pixels
                    };
                    let plain = frame(None);
                    let selecting = frame(Some([PX / 4, PX / 4, PX / 2, PX / 2]));
                    assert!(
                        plain == selecting,
                        "{label} pose {pose}: {}",
                        differences(&plain, &selecting)
                    );
                    let depth = probe.read(&device);
                    let ids = probe.ids.as_ref().unwrap().read(&device).unwrap();
                    assert_eq!(ids.len(), depth.len());
                    let empty = |depth| depth == 0 || depth == FLUSHED_ZERO;
                    let stray = ids
                        .iter()
                        .zip(&depth)
                        .filter(|(id, depth)| **id != 0 && empty(**depth))
                        .count();
                    assert_eq!(stray, 0, "{label} pose {pose}: ids on empty samples");
                    assert!(ids.iter().any(|id| *id != 0) && depth.iter().any(|d| empty(*d)));
                }
            }
        }
    }
}

#[test]
fn section_planes_render_the_same_with_and_without_prepass() {
    let plane = |n: Vec3, p: Vec3| Plane::from_normal_point(n, ORIGIN + p).unwrap();
    let oblique = plane(Vec3::new(1.0, 0.2, 0.0), Vec3::new(0.3, 0.0, 0.0));
    // Two opposing planes cut a slab; the third one cuts across it.
    let slab = [
        plane(Vec3::new(0.0, 1.0, 0.1), Vec3::new(0.0, -0.7, 0.0)),
        plane(Vec3::new(0.0, -1.0, -0.1), Vec3::new(0.0, 0.6, 0.0)),
        plane(Vec3::new(-0.3, 0.0, 1.0), Vec3::new(0.0, 0.0, -0.4)),
    ];
    // Hardware clip distances where supported; without them, antialiased sections discard per
    // sample, and single-sampled targets discard per pixel.
    for (path, features) in [
        ("clip distances", BASE),
        ("sample discard", wgpu::Features::DEPTH32FLOAT_STENCIL8),
    ] {
        for (case, planes) in [
            ("one plane", std::slice::from_ref(&oblique)),
            ("slab", &slab[..2]),
            ("three planes", &slab[..]),
        ] {
            assert_exact(
                &format!("sections, {path}, {case}"),
                features,
                true,
                false,
                planes,
                &|| vec![Box::new(section_layer())],
            );
        }
    }
    // Mixed: sections across two layers with backface culling, edges and the grid on top.
    assert_exact(
        "sections, mixed layers",
        BASE,
        true,
        false,
        &slab[..2],
        &|| {
            let mut back = tie_layer(2, 0.6, false);
            back.set_backface_culling(true);
            vec![
                Box::new(section_layer()),
                Box::new(back),
                Box::new(InfiniteGrid3DLayer::new(7, Grid3DConfig::default())),
            ]
        },
    );
}

#[test]
fn gpu_culled_scenes_render_the_same_with_and_without_prepass() {
    let features = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    // GPU culling needs indirect draw counts; other devices check the CPU-culled fallback.
    let gpu_cull = support::adapter(wgpu::PowerPreference::LowPower)
        .is_some_and(|adapter| adapter.features().contains(features));
    // GPU culling also skips objects the planes cut away entirely.
    let section = [Plane::from_normal_point(Vec3::new(0.7, 1.0, 0.0), ORIGIN).unwrap()];
    for (case, planes) in [("gpu cull", &[][..]), ("gpu cull, sections", &section[..])] {
        assert_exact(case, features | BASE, true, gpu_cull, planes, &packed_boxes);
    }
}

#[test]
fn section_caps_render_the_same_with_and_without_prepass() {
    let plane = |n: Vec3, p: Vec3| Plane::from_normal_point(n, ORIGIN + p).unwrap();
    let slab = [
        plane(Vec3::new(0.0, 1.0, 0.1), Vec3::new(0.0, -0.7, 0.0)),
        plane(Vec3::new(0.0, -1.0, -0.1), Vec3::new(0.0, 0.6, 0.0)),
        plane(Vec3::new(-0.3, 0.0, 1.0), Vec3::new(0.0, 0.0, -0.4)),
    ];
    let patterns = [
        ("solid", SectionCapConfig::solid([0.85, 0.55, 0.2, 1.0])),
        (
            "hatch",
            SectionCapConfig::hatch([0.8, 0.3, 0.2, 1.0], [0.1, 0.1, 0.1, 1.0], 0.15),
        ),
        (
            "cross hatch",
            SectionCapConfig::cross_hatch([0.2, 0.5, 0.8, 1.0], [0.9, 0.9, 0.9, 1.0], 0.1),
        ),
    ];
    let capped = |caps: SectionCapConfig| {
        let mut layer = section_layer();
        layer.set_section_caps(caps);
        layer
    };
    for (_, caps) in patterns {
        assert_caps_draw(&slab[..1], caps, &|caps| vec![Box::new(capped(caps))]);
    }
    // Caps draw after the opaque passes, with clip distances or per-sample discard on the faces.
    for (path, features) in [
        ("clip distances", BASE),
        ("sample discard", wgpu::Features::DEPTH32FLOAT_STENCIL8),
    ] {
        for (case, planes) in [("one plane", &slab[..1]), ("three planes", &slab[..])] {
            for (pattern, caps) in patterns {
                assert_exact(
                    &format!("caps, {path}, {case}, {pattern}"),
                    features,
                    true,
                    false,
                    planes,
                    &|| vec![Box::new(capped(caps))],
                );
            }
        }
    }
    // Mixed: capped and uncapped layers, wide edges, a translucent chunk and the grid, which
    // depth-test against the cap depth.
    let solid = SectionCapConfig::solid([0.85, 0.55, 0.2, 1.0]);
    for mode in [TransparencyMode::SortedAlpha, TransparencyMode::Wboit] {
        let mixed = |caps| -> Vec<Box<dyn ViewportLayer<()>>> {
            let mut layer = capped(caps);
            layer.set_edge_style(
                EdgeStyle::new(2.5).hidden(Some(HiddenEdgeStyle::new([200, 200, 220, 140]))),
            );
            let mut glass = Mesh3D::at_origin(ORIGIN);
            glass.push_box(
                Vec3::new(-2.0, -0.4, -1.0),
                Vec3::new(2.0, 0.4, 0.8),
                [90, 200, 230, 120],
                PickId::new(1, 60, 0),
                true,
            );
            layer.insert(glass);
            layer.set_transparency_mode(mode);
            let mut back = tie_layer(2, 0.6, false);
            back.set_backface_culling(true);
            vec![
                Box::new(layer),
                Box::new(back),
                Box::new(InfiniteGrid3DLayer::new(7, Grid3DConfig::default())),
            ]
        };
        assert_caps_draw(&slab[..2], solid, &mixed);
        assert_exact(
            &format!("caps, mixed, {mode:?}"),
            BASE,
            true,
            false,
            &slab[..2],
            &|| mixed(solid),
        );
    }
    // Caps on a GPU-culled scene.
    let features = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    let gpu_cull = support::adapter(wgpu::PowerPreference::LowPower)
        .is_some_and(|adapter| adapter.features().contains(features));
    let cut = [plane(Vec3::new(0.7, 1.0, 0.0), Vec3::new(0.0, 0.0, 0.0))];
    let culled = |caps| {
        let mut layers = packed_boxes();
        let mut capped = Scene3DLayer::new(2);
        capped.set_section_caps(caps);
        let mut m = Mesh3D::at_origin(ORIGIN);
        m.push_box(
            Vec3::new(-1.0, -1.0, -1.2),
            Vec3::new(1.0, 1.0, 0.3),
            [200, 120, 60, 255],
            PickId::new(2, 10, 0),
            true,
        );
        m.set_closed_solid(true);
        capped.insert(m);
        layers.push(Box::new(capped));
        layers
    };
    assert_caps_draw(&cut, solid, &culled);
    assert_exact(
        "caps, gpu cull",
        features | BASE,
        true,
        gpu_cull,
        &cut,
        &|| culled(solid),
    );
}

/// Asserts that enabled `caps` change the image: a cap config that is not enabled would
/// otherwise compare two uncapped frames.
fn assert_caps_draw(
    clip: &[Plane],
    caps: SectionCapConfig,
    make: &dyn Fn(SectionCapConfig) -> Vec<Box<dyn ViewportLayer<()>>>,
) {
    let Some((adapter, device, queue)) = device_with(BASE) else {
        return;
    };
    let run = |config| {
        let mut owned = make(config);
        let mut layers: Vec<&mut dyn ViewportLayer<()>> =
            owned.iter_mut().map(|l| &mut **l as _).collect();
        capture(
            &adapter,
            &device,
            &queue,
            SETUPS[0],
            DepthPrepass::Off,
            clip,
            &mut layers,
        )
        .0
    };
    let (capped, plain) = (run(caps), run(SectionCapConfig::default()));
    assert!(caps.enabled && !SectionCapConfig::default().enabled);
    assert!(
        capped.iter().zip(&plain).any(|(a, b)| a.color != b.color),
        "section caps change the image"
    );
}

/// More packed boxes than the GPU culling threshold, many hidden behind a wall.
fn packed_boxes() -> Vec<Box<dyn ViewportLayer<()>>> {
    let mut layer = Scene3DLayer::new(1);
    for i in 0..1_200u32 {
        let mut m = Mesh3D::at_origin(
            ORIGIN
                + Vec3::new(
                    f64::from(i % 30) * 0.2 - 3.0,
                    f64::from(i / 30) * 0.2 - 4.0,
                    f64::from(i % 7) * -0.3,
                ),
        );
        m.push_box(
            Vec3::new(-0.08, -0.08, -0.2),
            Vec3::new(0.08, 0.08, 0.2),
            [(i * 37 % 256) as u8, (i * 91 % 256) as u8, 160, 255],
            PickId::new(1, i + 10, 0),
            i.is_multiple_of(3),
        );
        m.set_closed_solid(true);
        layer.insert(m);
    }
    let mut wall = Mesh3D::at_origin(ORIGIN);
    quad(
        &mut wall,
        0.5,
        1.5,
        [230, 230, 230, 255],
        PickId::new(1, 5, 0),
    );
    layer.insert(wall);
    vec![Box::new(layer)]
}

/// 14,600 boxes with edges in one chunk: 525,600 face vertices, past the bound above which
/// chunks are indexed by the local exact indexer.
#[cfg(feature = "profiling")]
fn large_box_chunk(layer_id: u16, alpha: u8) -> Mesh3D {
    let mut m = Mesh3D::at_origin(ORIGIN);
    for i in 0..14_600u32 {
        let (x, y) = (f64::from(i % 121), f64::from(i / 121));
        let min = Vec3::new(x * 0.06 - 3.6, y * 0.06 - 3.6, f64::from(i % 5) * -0.05);
        m.push_box_with_edges(
            min,
            min + Vec3::new(0.045, 0.045, 0.3),
            [(i * 37 % 256) as u8, (i * 91 % 256) as u8, 160, alpha],
            [20, 24, 30, 255],
            PickId::new(layer_id, i + 100, 0),
            i.is_multiple_of(3),
        );
    }
    m
}

/// A smooth `n` x `n` quad height field spanning `half` around `center`, whose rows share
/// vertices further apart than adjacent triangles.
#[cfg(feature = "profiling")]
fn height_field(layer_id: u16, n: u32, center: Vec3, half: f64) -> Mesh3D {
    let at = |i: u32, j: u32| {
        let (x, y) = (
            (f64::from(i) / f64::from(n) * 2.0 - 1.0) * half + center.x,
            (f64::from(j) / f64::from(n) * 2.0 - 1.0) * half + center.y,
        );
        let z = 0.3 * (x * 2.0).sin() * (y * 1.5).cos() + center.z;
        let (dx, dy) = (
            0.6 * (x * 2.0).cos() * (y * 1.5).cos(),
            -0.45 * (x * 2.0).sin() * (y * 1.5).sin(),
        );
        let len = (dx * dx + dy * dy + 1.0).sqrt();
        let normal = [(-dx / len) as f32, (-dy / len) as f32, (1.0 / len) as f32];
        iletki_3d::Vertex3D::new(
            [x as f32, y as f32, z as f32],
            normal,
            [180, (j * 7 % 200) as u8 + 40, 90, 255],
        )
    };
    let mut m = Mesh3D::at_origin(ORIGIN);
    for j in 0..n {
        let pick = PickId::new(layer_id, 20_000 + j, 0).to_rg32u();
        for i in 0..n {
            let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
            m.vertices.extend_from_slice(&[a, b, c, a, c, d]);
        }
        m.pick_ids.resize(m.vertices.len(), pick);
    }
    let reach = Vec3::new(half, half, 0.4);
    m.local_bounds = iletki_core::Bounds3::from_corners(center - reach, center + reach);
    m
}

/// A 300 x 300 quad height field in one chunk: 540,000 vertices.
#[cfg(feature = "profiling")]
fn large_height_field(layer_id: u16) -> Mesh3D {
    height_field(layer_id, 300, Vec3::new(0.0, 0.0, -0.8), 3.0)
}

/// Asserts that scenes made by `make(indexed)` render with large chunks indexed exactly what
/// they render unindexed, without and with the depth prepass, and that indexing ran.
#[cfg(feature = "profiling")]
fn assert_indexing_exact(
    case: &str,
    features: wgpu::Features,
    clip: &[Plane],
    make: &dyn Fn(bool) -> Vec<Box<dyn ViewportLayer<()>>>,
) {
    let Some((adapter, device, queue)) = device_with(features) else {
        return;
    };
    for indexed in [false, true] {
        let mut owned = make(indexed);
        let mut layers: Vec<&mut dyn ViewportLayer<()>> =
            owned.iter_mut().map(|l| &mut **l as _).collect();
        let mut host = ViewportHost::new_with_adapter(
            &device,
            &adapter,
            ViewportConfig {
                initial_px: [PX, PX],
                upload_budget: iletki_core::UploadBudget::UNLIMITED,
                ..ViewportConfig::default()
            },
        )
        .unwrap();
        *host.camera_mut() = poses()[0].clone();
        iletki_wgpu::profiling::begin(&device);
        render(&device, &queue, &mut host, &mut layers);
        let counters = iletki_wgpu::profiling::finish(&device, &queue)
            .unwrap()
            .counters;
        let count = |name| {
            counters
                .iter()
                .filter(|(n, _)| *n == name)
                .map(|&(_, v)| v)
                .max()
                .unwrap_or(0)
        };
        let (input, stored) = (
            count("scene.uploaded_input_vertices"),
            count("scene.uploaded_stored_vertices"),
        );
        assert!(input > 524_288, "{case}: a large chunk uploads");
        assert_eq!(
            count("scene.uploaded_smooth_indexed_chunks") > 0,
            indexed,
            "{case}: indexed={indexed} smooth indexed chunks"
        );
        assert_eq!(
            stored < input,
            indexed,
            "{case}: indexed={indexed} stores fewer vertices"
        );
    }
    for setup in SETUPS {
        let run = |indexed, prepass| {
            let mut owned = make(indexed);
            let mut layers: Vec<&mut dyn ViewportLayer<()>> =
                owned.iter_mut().map(|l| &mut **l as _).collect();
            capture(&adapter, &device, &queue, setup, prepass, clip, &mut layers)
        };
        let label = format!("{case} {:?} msaa={}", setup.mode, setup.msaa);
        let (reference, _, ref_cull) = run(false, DepthPrepass::Off);
        for prepass in [DepthPrepass::Off, DepthPrepass::On] {
            let (frames, _, cull) = run(true, prepass);
            assert_eq!(cull, ref_cull, "{label} {prepass:?}: GPU culling");
            for (pose, (a, b)) in reference.iter().zip(&frames).enumerate() {
                let color_px = a
                    .color
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(b.color.as_chunks::<4>().0)
                    .filter(|(x, y)| x != y)
                    .count();
                assert_eq!(
                    color_px, 0,
                    "{label} {prepass:?} pose {pose}: color pixels differ"
                );
                let depth = a.depth.iter().zip(&b.depth).filter(|(x, y)| x != y).count();
                assert_eq!(
                    depth, 0,
                    "{label} {prepass:?} pose {pose}: depth samples differ"
                );
                assert_eq!(
                    a.preview, b.preview,
                    "{label} {prepass:?} pose {pose}: preview"
                );
                assert_eq!(a.picks, b.picks, "{label} {prepass:?} pose {pose}: picks");
            }
        }
    }
}

/// Sends large chunks through GPU culling however little geometry they hold.
fn cull_all_pages(layer: &mut Scene3DLayer) {
    #[cfg(feature = "profiling")]
    layer.set_profile_min_culled_page_elements(0);
    #[cfg(not(feature = "profiling"))]
    let _ = layer;
}

/// Large translucent and opaque chunks with hidden edges and backface culling, small indexed
/// chunks, the grid and a GPU-culled layer. The first layer's four pending chunks upload as one
/// batch, on worker threads with `threaded`.
#[cfg(feature = "profiling")]
fn mixed_large(indexed: bool, mode: TransparencyMode) -> Vec<Box<dyn ViewportLayer<()>>> {
    let mut layer = Scene3DLayer::new(2);
    cull_all_pages(&mut layer);
    layer.set_profile_indexed_geometry(indexed);
    layer.set_transparency_mode(mode);
    layer.set_edge_style(
        EdgeStyle::new(2.0).hidden(Some(HiddenEdgeStyle::new([200, 200, 220, 140]))),
    );
    layer.insert(large_box_chunk(2, 150));
    layer.insert(large_height_field(2));
    // Small smooth patches keep exact-record indexing, which leaves vertex order alone.
    for k in 0..2u32 {
        let center = Vec3::new(f64::from(k) * 1.2 - 0.6, 1.6, 0.7);
        layer.insert(height_field(2, 12, center, 0.4));
    }
    // Small boxes take flat provoking-vertex indexing in both runs: the switch above would also
    // turn it off, and its rotated vertex order may move depth by an ULP on software rasterizers.
    let mut boxes = Scene3DLayer::new(4);
    for k in 0..4u32 {
        let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(f64::from(k) - 1.5, 1.0, 0.6));
        m.push_box(
            Vec3::new(-0.3, -0.3, -0.3),
            Vec3::new(0.3, 0.3, 0.3),
            [230, 90, 60, 255],
            PickId::new(4, 40_000 + k, 0),
            true,
        );
        boxes.insert(m);
    }
    let mut back = Scene3DLayer::new(3);
    back.set_profile_indexed_geometry(indexed);
    back.set_backface_culling(true);
    back.insert(large_box_chunk(3, 255));
    let mut layers: Vec<Box<dyn ViewportLayer<()>>> = vec![
        Box::new(layer),
        Box::new(boxes),
        Box::new(back),
        Box::new(InfiniteGrid3DLayer::new(7, Grid3DConfig::default())),
    ];
    layers.extend(packed_boxes());
    layers
}

#[cfg(feature = "profiling")]
#[test]
fn large_chunks_render_the_same_indexed_and_unindexed() {
    let plane = |n: Vec3, p: Vec3| Plane::from_normal_point(n, ORIGIN + p).unwrap();
    let cut = [plane(Vec3::new(1.0, 0.35, 0.2), Vec3::new(0.2, 0.0, 0.0))];
    let solid = SectionCapConfig::solid([0.85, 0.55, 0.2, 1.0]);
    // Two pending chunks upload one by one, compacted in place.
    let pair = |indexed: bool, caps: SectionCapConfig, bvh: bool| {
        let mut layer = Scene3DLayer::new(1);
        cull_all_pages(&mut layer);
        layer.set_profile_indexed_geometry(indexed);
        // A CPU BVH shares each mesh, so indexing copies instead of compacting.
        layer.set_cpu_bvh_enabled(bvh);
        layer.set_section_caps(caps);
        let mut boxes = large_box_chunk(1, 255);
        boxes.set_closed_solid(true);
        layer.insert(boxes);
        layer.insert(large_height_field(1));
        vec![Box::new(layer) as Box<dyn ViewportLayer<()>>]
    };
    assert_indexing_exact("large chunks", BASE, &[], &|i| {
        pair(i, SectionCapConfig::default(), false)
    });
    assert_indexing_exact("large chunks, cpu bvh", BASE, &[], &|i| {
        pair(i, SectionCapConfig::default(), true)
    });
    // Slices that keep an odd number of vertices, then slices that share none and stay unindexed.
    // OpenGL does not split chunks and keeps this one unindexed as a whole.
    let splits = device_with(BASE).is_some_and(|(a, ..)| a.get_info().backend != wgpu::Backend::Gl);
    if splits {
        assert_indexing_exact("large chunk, mixed slices", BASE, &[], &|indexed| {
            let mut layer = Scene3DLayer::new(1);
            cull_all_pages(&mut layer);
            layer.set_profile_indexed_geometry(indexed);
            let mut mesh = large_box_chunk(1, 255);
            let half = mesh.vertices.len() / 2;
            for (i, v) in mesh.vertices.iter_mut().enumerate() {
                if i >= half {
                    v.color = [(i % 251) as u8, (i / 251 % 251) as u8, 90, 255];
                } else if i % 30_011 == 0 {
                    v.color = [250, 40, 40, 255];
                }
            }
            layer.insert(mesh);
            vec![Box::new(layer) as Box<dyn ViewportLayer<()>>]
        });
    }
    for (path, features) in [
        ("clip distances", BASE),
        ("sample discard", wgpu::Features::DEPTH32FLOAT_STENCIL8),
    ] {
        assert_indexing_exact(
            &format!("large chunks, section, {path}"),
            features,
            &cut,
            &|i| pair(i, SectionCapConfig::default(), false),
        );
    }
    assert_indexing_exact("large chunks, caps", BASE, &cut, &|i| pair(i, solid, false));

    // Batched uploads in mixed scenes.
    for mode in [TransparencyMode::SortedAlpha, TransparencyMode::Wboit] {
        let mixed = |indexed: bool| mixed_large(indexed, mode);
        let features = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT | BASE;
        assert_indexing_exact(
            &format!("large chunks, mixed, {mode:?}"),
            features,
            &[],
            &mixed,
        );
        assert_indexing_exact(
            &format!("large chunks, mixed, {mode:?}, section"),
            features,
            &cut,
            &mixed,
        );
    }
}

/// A direct chunk of `boxes` boxes (576k vertices for 16k boxes, indexed; fewer stay unindexed)
/// with one `pick` id per row of `row` boxes (`row == 0`: one id for the chunk) and one colour.
/// A triangle outside the view carries another colour with `twin_color` and another pick id with
/// `twin_pick`, so that the chunk keeps those streams.
fn direct_grid(
    boxes: u32,
    pick: PickId,
    row: u32,
    color: [u8; 4],
    (twin_color, twin_pick): (bool, bool),
    clipped: bool,
) -> (Mesh3D, ChunkOptions) {
    let mut m = Mesh3D::at_origin(ORIGIN);
    for i in 0..boxes {
        let (x, y) = (f64::from(i % 128), f64::from(i / 128));
        let min = Vec3::new(x * 0.05 - 3.2, y * 0.05 - 3.2, f64::from(i % 7) * -0.04);
        let start = m.vertices.len();
        m.push_box(min, min + Vec3::new(0.04, 0.04, 0.25), color, pick, true);
        // `push_box` gives every face its own sub id; keep one id per box or chunk instead.
        let id = i.checked_div(row).map_or(pick, |r| {
            PickId::new(pick.layer, pick.object, u16::try_from(r).unwrap())
        });
        m.pick_ids[start..].fill(id.to_rg32u());
    }
    // A small triangle outside every pose, in both variants so that the geometry is the same: a
    // software rasterizer can round another sample's depth differently when a draw gains a
    // triangle. Only in the twin does it carry another colour (`twin_color`) or pick id
    // (`twin_pick`), which keeps that chunk on its per-vertex streams.
    let far = Vec3::new(1000.0, 1000.0, 1000.0);
    m.push_triangle(
        far,
        far + Vec3::new(0.01, 0.0, 0.0),
        far + Vec3::new(0.0, 0.01, 0.0),
        if twin_color { [1, 2, 3, 255] } else { color },
        if twin_pick {
            PickId::new(pick.layer, 999_999, 99)
        } else {
            pick
        },
    );
    (m, ChunkOptions::new().clipped(clipped))
}

/// Asserts that the scenes `make(false)` and `make(true)` render the same color, depth samples,
/// selection preview and picks in every setup, without and with the depth prepass.
/// How many elements differ, and the first few as `index: left/right`.
fn differences<T: PartialEq + std::fmt::Debug>(a: &[T], b: &[T]) -> String {
    let diffs: Vec<_> = a
        .iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| x != y)
        .collect();
    let first: Vec<_> = diffs
        .iter()
        .take(8)
        .map(|(i, (x, y))| format!("{i}: {x:?}/{y:?}"))
        .collect();
    format!("{} of {} ({})", diffs.len(), a.len(), first.join(", "))
}

/// The direct-chunk optimization an equivalence test covers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Optimized {
    /// One pick id in the object uniforms (A2b).
    PickId,
    /// One colour without a per-vertex colour stream (A3).
    Colour,
}

/// Path counters of a capture (profiling): `[depth-only prepass pipelines built, direct picks
/// from one id per draw, direct and paged picks from the stream, draws of single-colour chunks (with
/// their pipelines, or their expanded stream where a style or material needs it)]`.
#[cfg(feature = "profiling")]
fn counted<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    f: impl FnOnce() -> T,
) -> (T, [usize; 4]) {
    iletki_wgpu::profiling::begin(device);
    let out = f();
    let capture = iletki_wgpu::profiling::finish(device, queue).unwrap();
    let mut counts = [0usize; 4];
    for (name, value) in capture.counters {
        let slot = match name {
            "scene.depth_only_pipelines" => 0,
            "scene.pick_direct_object_draws" | "scene.pick_paged_uniform_draws" => 1,
            "scene.pick_direct_stream_draws" | "scene.pick_paged_stream_draws" => 2,
            "scene.uniform_color_variant_draws" | "scene.uniform_color_expanded_draws" => 3,
            _ => continue,
        };
        counts[slot] += value;
    }
    (out, counts)
}

/// Whether `device` keeps one colour for single-colour direct chunks (as the scene decides).
fn uniform_colours(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    device.adapter_info().backend != wgpu::Backend::Gl
        && limits.max_storage_buffers_per_shader_stage >= 3
        && limits.max_compute_workgroup_size_x >= 256
        && limits.max_compute_invocations_per_workgroup >= 256
}

/// Renders the chunks of `make(false)` (optimized) and their twins `make(true)` (per-vertex
/// streams) and compares every frame. With profiling, it also checks that the optimized path
/// runs where the backend supports it, that the twins keep the streams, and that the prepass
/// draws with the position-only depth pipelines (A1).
fn assert_same_frames(
    case: &str,
    optimized: Optimized,
    clip: &[Plane],
    make: &dyn Fn(bool) -> Vec<Box<dyn ViewportLayer<()>>>,
) {
    let Some((adapter, device, queue)) = device_with(BASE) else {
        return;
    };
    for setup in SETUPS {
        for prepass in [DepthPrepass::Off, DepthPrepass::On] {
            let run = |twin| {
                let mut owned = make(twin);
                let mut layers: Vec<&mut dyn ViewportLayer<()>> =
                    owned.iter_mut().map(|l| &mut **l as _).collect();
                let go = || capture(&adapter, &device, &queue, setup, prepass, clip, &mut layers);
                #[cfg(feature = "profiling")]
                let ((frames, active, _), counts) = counted(&device, &queue, go);
                #[cfg(not(feature = "profiling"))]
                let ((frames, active, _), counts) = ({ go }(), [0usize; 4]);
                (frames, active, counts)
            };
            let ((single, active, paths), (streams, _, twin_paths)) = (run(false), run(true));
            let label = format!("{case} {:?} msaa={} {prepass:?}", setup.mode, setup.msaa);
            if cfg!(feature = "profiling") {
                let [depth_only, object_picks, _, uniform_draws] = paths;
                if prepass == DepthPrepass::On && active {
                    assert!(depth_only > 0, "{label}: no position-only prepass pipeline");
                }
                match optimized {
                    Optimized::PickId => {
                        assert!(object_picks > 0, "{label}: no pick from one id per draw");
                        assert_eq!(
                            twin_paths[1], 0,
                            "{label}: a twin picked without its stream"
                        );
                        assert!(twin_paths[2] > 0, "{label}: the twins picked no stream");
                    }
                    Optimized::Colour if uniform_colours(&device) => {
                        assert!(uniform_draws > 0, "{label}: no single-colour draw");
                    }
                    Optimized::Colour => {
                        assert_eq!(
                            uniform_draws, 0,
                            "{label}: single-colour draw on this backend"
                        );
                    }
                }
            }
            assert!(
                single.iter().any(|f| f.picks.iter().any(|p| !p.is_empty())),
                "{label}: the chunks are picked"
            );
            for (pose, (a, b)) in single.iter().zip(&streams).enumerate() {
                assert!(
                    a.color == b.color,
                    "{label} pose {pose}: color pixels differ: {}",
                    differences(&a.color, &b.color)
                );
                assert!(
                    a.depth == b.depth,
                    "{label} pose {pose}: depth samples differ: {}",
                    differences(&a.depth, &b.depth)
                );
                if let (Some(x), Some(y)) = (&a.ids, &b.ids) {
                    assert!(
                        x == y,
                        "{label} pose {pose}: selection ids differ: {}",
                        differences(x, y)
                    );
                }
                assert_eq!(
                    a.probed_preview, b.probed_preview,
                    "{label} pose {pose}: preview with a pass hook"
                );
                assert_eq!(a.preview, b.preview, "{label} pose {pose}: preview");
                assert_eq!(a.picks, b.picks, "{label} pose {pose}: picks");
            }
        }
    }
}

#[test]
fn direct_chunks_with_one_pick_id_pick_like_their_streams() {
    let plane = |n: Vec3, p: Vec3| Plane::from_normal_point(n, ORIGIN + p).unwrap();
    let cut = [plane(Vec3::new(1.0, 0.35, 0.2), Vec3::new(0.2, 0.0, 0.0))];
    // One id with a sub id (indexed and unindexed), one id per row, and a chunk sections never
    // cut; the twin of each keeps its pick stream.
    // `small` chunks more make the scene pick through its bounding volume hierarchy.
    let scene = |twin: bool, small: u32, batched: bool| {
        let twin = (false, twin);
        let mut layer = Scene3DLayer::new(1);
        #[cfg(feature = "profiling")]
        layer.set_profile_batch_picking(batched);
        #[cfg(not(feature = "profiling"))]
        let _ = batched;
        let chunks = [
            direct_grid(
                16_384,
                PickId::new(1, 900, 7),
                0,
                [200, 120, 60, 255],
                twin,
                true,
            ),
            direct_grid(
                8_192,
                PickId::new(1, 901, 0),
                0,
                [60, 160, 220, 255],
                twin,
                true,
            ),
            direct_grid(
                8_192,
                PickId::new(1, 902, 0),
                128,
                [90, 200, 90, 255],
                twin,
                true,
            ),
            direct_grid(
                8_192,
                PickId::new(1, 903, 3),
                0,
                [220, 220, 90, 255],
                twin,
                false,
            ),
        ];
        for (k, (mut mesh, options)) in chunks.into_iter().enumerate() {
            mesh.origin = ORIGIN + Vec3::new(0.0, 0.0, -0.3 * k as f64);
            layer.insert_with_options(mesh, options);
        }
        for i in 0..small {
            let (x, y) = (f64::from(i % 32) * 0.1, f64::from(i / 32) * 0.1);
            let mut mesh = Mesh3D::at_origin(ORIGIN + Vec3::new(x - 1.6, y - 1.6, -2.0));
            mesh.push_box(
                Vec3::ZERO,
                Vec3::new(0.08, 0.08, 0.08),
                [120, 120, 130, 255],
                PickId::new(1, 2_000 + i, 0),
                true,
            );
            layer.insert(mesh);
        }
        vec![Box::new(layer) as Box<dyn ViewportLayer<()>>]
    };
    let make = |twin: bool| scene(twin, 0, true);
    assert_same_frames("one pick id", Optimized::PickId, &[], &make);
    assert_same_frames("one pick id, section", Optimized::PickId, &cut, &make);
    let many = |twin: bool| scene(twin, 600, true);
    assert_same_frames("one pick id, many chunks", Optimized::PickId, &[], &many);
    assert_same_frames(
        "one pick id, many chunks, section",
        Optimized::PickId,
        &cut,
        &many,
    );
    // Every chunk picked with its own draw, as on devices without batched picking.
    let direct = |twin: bool| scene(twin, 0, false);
    assert_same_frames("one pick id, direct", Optimized::PickId, &[], &direct);
}

/// A large chunk and a packed one share a face: the later one shows, whether the GPU or the CPU
/// culls them and whichever is nearer.
#[test]
fn coplanar_large_and_packed_chunks_keep_their_order() {
    let white = [235, 235, 235, 255];
    let render = |gpu_cull: bool, all_pages: bool, large_last: bool| {
        let extra = if gpu_cull {
            wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        } else {
            wgpu::Features::empty()
        };
        let (adapter, device, queue) = device_with(BASE | extra)?;
        let mut layer = Scene3DLayer::new(1);
        if all_pages {
            cull_all_pages(&mut layer);
        }
        for i in 0..3u32 {
            let mut small = Mesh3D::at_origin(ORIGIN);
            quad(&mut small, 1.0, 1.5, white, PickId::new(1, 10 + i, 0));
            let color = [200, 40 + 60 * i as u8, 40, 255];
            let pick = PickId::new(1, 20 + i, 0);
            let (mut large, options) = direct_grid(8_192, pick, 0, color, (false, false), true);
            large.origin = ORIGIN;
            quad(&mut large, 1.0, 1.2, color, pick);
            if large_last {
                layer.insert(small);
                layer.insert_with_options(large, options);
            } else {
                layer.insert_with_options(large, options);
                layer.insert(small);
            }
        }
        let mut frames = Vec::new();
        for setup in SETUPS {
            let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut layer];
            let (captured, _, _) = capture(
                &adapter,
                &device,
                &queue,
                setup,
                DepthPrepass::Off,
                &[],
                &mut layers,
            );
            frames.extend(captured.into_iter().map(|f| f.color));
        }
        Some(frames)
    };
    for large_last in [true, false] {
        let Some(cpu) = render(false, false, large_last) else {
            return;
        };
        // The large chunks go through GPU culling, or draw on their own as small totals do.
        for all_pages in [true, false] {
            let Some(gpu) = render(true, all_pages, large_last) else {
                return;
            };
            for (pose, (a, b)) in gpu.iter().zip(&cpu).enumerate() {
                assert!(
                    a == b,
                    "all pages {all_pages}, large last {large_last}, frame {pose}: {}",
                    differences(a, b)
                );
            }
        }
    }
}

/// One frame per camera position while parts of coplanar large, packed and repeated chunks come
/// into view and out from behind a wall: every frame matches CPU culling.
#[test]
fn coplanar_chunks_keep_their_order_while_the_camera_moves() {
    let render = |gpu_cull: bool| {
        let extra = if gpu_cull {
            wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        } else {
            wgpu::Features::empty()
        };
        let (adapter, device, queue) = device_with(BASE | extra)?;
        let culls = gpu_cull && device.features().contains(extra);
        let mut layer = Scene3DLayer::new(1);
        cull_all_pages(&mut layer);
        layer.set_lighting(plain_lighting());
        let mut plate = Mesh3D::at_origin(Vec3::ZERO);
        quad(
            &mut plate,
            1.0,
            0.3,
            [90, 90, 240, 255],
            PickId::new(1, 5, 0),
        );
        let plate = layer.register_prototype(plate);
        let add_small = |layer: &mut Scene3DLayer, n: u32| {
            for i in 0..40u32 {
                let at = Vec3::new(f64::from(i % 8) * 0.8 - 2.8, f64::from(i / 8) - 2.0, 0.0);
                if (i + n).is_multiple_of(3) {
                    let transform = RigidTransform3::new(Quat::IDENTITY, ORIGIN + at);
                    layer.insert_instance(plate, transform, ChunkOptions::default());
                } else {
                    let mut m = Mesh3D::at_origin(ORIGIN + at);
                    let color = [40 + 5 * i as u8, 200 - 60 * n as u8, 60, 255];
                    quad(&mut m, 1.0, 0.35, color, PickId::new(1, 10 + i, 0));
                    layer.insert(m);
                }
            }
        };
        for n in 0..3u32 {
            add_small(&mut layer, n);
            let color = [220, 60 + 50 * n as u8, 40, 255];
            let pick = PickId::new(1, 900 + n, 0);
            let (mut large, options) = direct_grid(8_192, pick, 0, color, (false, false), true);
            for i in 0..400u32 {
                let (x, y) = (
                    f64::from(i % 20) * 0.32 - 3.2,
                    f64::from(i / 20) * 0.32 - 3.2,
                );
                if (i + n).is_multiple_of(2) {
                    let v = |dx: f64, dy: f64| Vec3::new(x + dx, y + dy, 1.0);
                    large.push_triangle(v(0.0, 0.0), v(0.3, 0.0), v(0.3, 0.3), color, pick);
                }
            }
            layer.insert_with_options(large, options);
        }
        add_small(&mut layer, 3);
        let mut wall = Mesh3D::at_origin(ORIGIN);
        wall.push_box(
            Vec3::new(-1.0, -4.0, 2.0),
            Vec3::new(1.5, 4.0, 2.1),
            [120, 120, 120, 255],
            PickId::new(1, 990, 0),
            true,
        );
        layer.insert(wall);

        let mut frames = Vec::new();
        for msaa in [1, 4] {
            let mut host = ViewportHost::new_with_adapter(
                &device,
                &adapter,
                ViewportConfig {
                    initial_px: [PX, PX],
                    msaa_samples: msaa,
                    mode: ViewportMode::OnDemand,
                    upload_budget: iletki_core::UploadBudget::UNLIMITED,
                    ..ViewportConfig::default()
                },
            )
            .unwrap();
            for step in 0..60u32 {
                let x = f64::from(step) * 0.23 - 7.0;
                // Off the planes of the box sides (multiples of 0.05): software rasterizers let a
                // side seen exactly edge-on show through the wall, which culling prevents.
                let eye = Vec3::new(x, -0.53, 6.0);
                *host.camera_mut() = camera(eye, Vec3::new(x * 0.6, 0.0, 1.0));
                let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut layer];
                let mut enc = device.create_command_encoder(&Default::default());
                host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
                queue.submit([enc.finish()]);
                assert_eq!(layers[0].uses_gpu_culling(host.id()), culls);
                frames.push(host.readback_rgba_blocking(&device, &queue).unwrap());
            }
        }
        Some(frames)
    };
    let (Some(gpu), Some(cpu)) = (render(true), render(false)) else {
        return;
    };
    let wrong: Vec<_> = gpu
        .iter()
        .zip(&cpu)
        .enumerate()
        .filter(|(_, (a, b))| a.pixels != b.pixels)
        .map(|(step, (a, b))| format!("{step}: {}", differences(&a.pixels, &b.pixels)))
        .collect();
    assert!(wrong.is_empty(), "{} frames: {wrong:#?}", wrong.len());
}

/// A small chunk comes out from behind a wall onto a wide surface that a later large chunk drew
/// at the same depth and that was in view all along: the later one still shows.
#[test]
fn revealed_chunks_stay_under_later_coplanar_ones() {
    let render = |gpu_cull: bool| {
        let extra = if gpu_cull {
            wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        } else {
            wgpu::Features::empty()
        };
        let (adapter, device, queue) = device_with(BASE | extra)?;
        let culls = gpu_cull && device.features().contains(extra);
        let mut layer = Scene3DLayer::new(1);
        cull_all_pages(&mut layer);
        layer.set_lighting(plain_lighting());
        let mut small = Mesh3D::at_origin(ORIGIN);
        quad(
            &mut small,
            1.0,
            0.3,
            [230, 60, 40, 255],
            PickId::new(1, 10, 0),
        );
        layer.insert(small);
        let mut repeated = Mesh3D::at_origin(Vec3::ZERO);
        quad(
            &mut repeated,
            1.0,
            0.12,
            [240, 220, 40, 255],
            PickId::new(1, 11, 0),
        );
        let prototype = layer.register_prototype(repeated);
        for x in [-0.45, 0.45] {
            let at = RigidTransform3::new(Quat::IDENTITY, ORIGIN + Vec3::new(x, 0.0, 0.0));
            layer
                .insert_instance(prototype, at, ChunkOptions::new())
                .unwrap();
        }
        let (color, pick) = ([60, 90, 230, 255], PickId::new(1, 20, 0));
        let (mut large, options) = direct_grid(12_288, pick, 0, color, (false, false), true);
        large.origin = ORIGIN;
        quad(&mut large, 1.0, 3.0, color, pick);
        layer.insert_with_options(large, options);
        let mut wall = Mesh3D::at_origin(ORIGIN);
        quad(
            &mut wall,
            3.0,
            0.8,
            [120, 120, 120, 255],
            PickId::new(1, 30, 0),
        );
        layer.insert(wall);
        let mut frames = Vec::new();
        let section =
            Plane::from_normal_point(Vec3::X, ORIGIN + Vec3::new(-0.2, 0.0, 0.0)).unwrap();
        for (msaa, prepass, sections, select) in [
            (1, false, false, false),
            (4, false, false, false),
            (4, true, false, false),
            (4, false, true, false),
            (1, true, true, false),
            (4, false, false, true),
        ] {
            let mut host = ViewportHost::new_with_adapter(
                &device,
                &adapter,
                ViewportConfig {
                    initial_px: [PX, PX],
                    msaa_samples: msaa,
                    mode: ViewportMode::OnDemand,
                    upload_budget: iletki_core::UploadBudget::UNLIMITED,
                    ..ViewportConfig::default()
                },
            )
            .unwrap();
            host.set_depth_prepass(if prepass {
                DepthPrepass::On
            } else {
                DepthPrepass::Off
            });
            if select {
                host.set_color_frame_selection_rect(Some([PX / 4, PX / 4, PX / 2, PX / 2]));
            }
            for x in [0.0, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 2.5] {
                *host.camera_mut() = camera(Vec3::new(x, -0.53, 7.0), Vec3::new(0.0, 0.0, 1.0));
                if sections {
                    host.camera_mut().set_clip_planes(&[section]);
                }
                let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut layer];
                let mut enc = device.create_command_encoder(&Default::default());
                host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
                queue.submit([enc.finish()]);
                assert_eq!(layers[0].uses_gpu_culling(host.id()), culls);
                frames.push(host.readback_rgba_blocking(&device, &queue).unwrap());
            }
        }
        Some(frames)
    };
    let (Some(gpu), Some(cpu)) = (render(true), render(false)) else {
        return;
    };
    for (step, (a, b)) in gpu.iter().zip(&cpu).enumerate() {
        assert!(
            a.pixels == b.pixels,
            "frame {step}: {}",
            differences(&a.pixels, &b.pixels)
        );
    }
}

/// A translucent chunk shows the opacity it was given, whether it is packed or drawn on its own,
/// and translucent chunks accumulate in the same order either way.
#[test]
fn packed_and_direct_chunks_show_the_same_opacity() {
    let Some((adapter, device, queue)) = device_with(BASE) else {
        return;
    };
    let render = |opacity: f32, direct: bool| {
        let mut layer = Scene3DLayer::new(1);
        let mut back = Mesh3D::at_origin(ORIGIN);
        quad(
            &mut back,
            -1.0,
            3.0,
            [250, 250, 250, 255],
            PickId::new(1, 1, 0),
        );
        layer.insert(back);
        let mut front = Mesh3D::at_origin(ORIGIN);
        quad(
            &mut front,
            0.0,
            2.0,
            [200, 40, 20, 255],
            PickId::new(1, 2, 0),
        );
        // A chunk that ignores the section planes is never packed.
        let id = layer.insert_with_options(front, ChunkOptions::new().clipped(!direct));
        layer.set_chunk_opacity(id, opacity);
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut layer];
        let (frames, _, _) = capture(
            &adapter,
            &device,
            &queue,
            SETUPS[0],
            DepthPrepass::Off,
            &[],
            &mut layers,
        );
        frames.into_iter().map(|f| f.color).collect::<Vec<_>>()
    };
    for opacity in [0.02, 0.1, 0.25, 0.45, 0.517, 0.75, 0.985] {
        for (pose, (a, b)) in render(opacity, false)
            .iter()
            .zip(&render(opacity, true))
            .enumerate()
        {
            assert!(
                a == b,
                "opacity {opacity}, pose {pose}: {}",
                differences(a, b)
            );
        }
    }
}

/// Scene variants that draw single-colour chunks with the uniform-colour pipelines, and ones
/// that draw them with the rebuilt per-vertex stream (materials, translucency, styles, section
/// caps, a selected chunk).
#[test]
fn direct_chunks_with_one_colour_render_like_their_streams() {
    let plane = |n: Vec3, p: Vec3| Plane::from_normal_point(n, ORIGIN + p).unwrap();
    let cut = [plane(Vec3::new(1.0, 0.35, 0.2), Vec3::new(0.2, 0.0, 0.0))];
    let solid = SectionCapConfig::solid([0.85, 0.55, 0.2, 1.0]);
    for variant in [
        "plain",
        "section",
        "caps",
        "material",
        "translucent",
        "technical",
        "selected",
    ] {
        let make = |twin: bool| {
            let twin = (twin, false);
            let mut layer = Scene3DLayer::new(1);
            layer.set_backface_culling(true);
            let chunks = [
                direct_grid(
                    16_384,
                    PickId::new(1, 900, 7),
                    0,
                    [200, 120, 60, 255],
                    twin,
                    true,
                ),
                direct_grid(
                    8_192,
                    PickId::new(1, 901, 0),
                    128,
                    [60, 160, 220, 255],
                    twin,
                    true,
                ),
                direct_grid(
                    8_192,
                    PickId::new(1, 903, 3),
                    0,
                    [220, 220, 90, 255],
                    twin,
                    false,
                ),
            ];
            let mut ids = Vec::new();
            for (k, (mut mesh, options)) in chunks.into_iter().enumerate() {
                mesh.origin = ORIGIN + Vec3::new(0.0, 0.0, -0.3 * k as f64);
                ids.push(layer.insert_with_options(mesh, options));
            }
            match variant {
                "caps" => layer.set_section_caps(solid),
                "material" => {
                    let m = layer.insert_material(Material3D {
                        metallic: 0.7,
                        roughness: 0.25,
                        ..Material3D::DEFAULT
                    });
                    layer.set_chunk_material(ids[0], m);
                }
                "translucent" => layer.set_chunk_opacity(ids[1], 0.4),
                "technical" => layer.set_visual_style(VisualStyle::Technical),
                "selected" => layer.set_selected(ids[0], true),
                _ => {}
            }
            vec![Box::new(layer) as Box<dyn ViewportLayer<()>>]
        };
        let clip: &[Plane] = if matches!(variant, "section" | "caps") {
            &cut
        } else {
            &[]
        };
        assert_same_frames(
            &format!("one colour, {variant}"),
            Optimized::Colour,
            clip,
            &make,
        );
    }
}

/// Changing the material of a single-colour chunk between frames shows the same image as a scene
/// that had the material from the start, also when both materials are opaque.
#[test]
fn material_changes_between_frames_reach_single_colour_chunks() {
    let Some((adapter, device, queue)) = device_with(BASE) else {
        return;
    };
    let scene = || {
        let mut layer = Scene3DLayer::new(1);
        let (mut mesh, options) = direct_grid(
            16_384,
            PickId::new(1, 900, 7),
            0,
            [200, 120, 60, 255],
            (false, false),
            true,
        );
        mesh.origin = ORIGIN;
        let chunk = layer.insert_with_options(mesh, options);
        let material = layer.insert_material(Material3D {
            metallic: 0.7,
            roughness: 0.25,
            ..Material3D::DEFAULT
        });
        (layer, chunk, material)
    };
    let host = || {
        let mut host = ViewportHost::new_with_adapter(
            &device,
            &adapter,
            ViewportConfig {
                initial_px: [256, 256],
                mode: ViewportMode::Continuous,
                upload_budget: iletki_core::UploadBudget::UNLIMITED,
                ..Default::default()
            },
        )
        .unwrap();
        *host.camera_mut() = Camera::perspective_3d(
            ORIGIN + Vec3::new(1.0, -1.5, 6.0),
            ORIGIN,
            Vec3::Y,
            0.9,
            0.05,
        );
        host
    };
    let frames = |host: &mut ViewportHost, layer: &mut Scene3DLayer| {
        for _ in 0..3 {
            let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut *layer];
            let mut encoder = device.create_command_encoder(&Default::default());
            host.render_to_texture(&device, &queue, &mut encoder, &(), &mut layers);
            queue.submit([encoder.finish()]);
        }
        host.readback_rgba_blocking(&device, &queue).unwrap().pixels
    };
    let fresh = |shaded: bool| {
        let (mut layer, chunk, material) = scene();
        if shaded {
            layer.set_chunk_material(chunk, material);
        }
        frames(&mut host(), &mut layer)
    };
    let (plain, shaded) = (fresh(false), fresh(true));
    assert!(plain != shaded, "the material must show");

    let (mut layer, chunk, material) = scene();
    let mut live = host();
    assert!(frames(&mut live, &mut layer) == plain, "first frames");
    layer.set_chunk_material(chunk, material);
    assert!(frames(&mut live, &mut layer) == shaded, "material set");
    layer.set_chunk_material(chunk, MaterialId::DEFAULT);
    assert!(frames(&mut live, &mut layer) == plain, "material reset");
    layer.set_chunk_material(chunk, material);
    assert!(
        frames(&mut live, &mut layer) == shaded,
        "material set again"
    );
    assert!(layer.remove_material(material));
    let never = {
        let (mut layer, _, material) = scene();
        assert!(layer.remove_material(material));
        frames(&mut host(), &mut layer)
    };
    assert!(frames(&mut live, &mut layer) == never, "material removed");
}

// Box edges seen end-on, 0.2 behind a wall, span less than a pixel. Their depth must not reach
// past their ends at the samples they cover, or they show through the wall.
#[test]
fn edges_seen_end_on_stay_behind_a_wall() {
    let Some((adapter, device, queue)) =
        device_with(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT | BASE)
    else {
        return;
    };
    let mut back = Scene3DLayer::new(3);
    for c in 0..146u32 {
        let mut m = Mesh3D::at_origin(ORIGIN);
        for i in c * 100..(c + 1) * 100 {
            let min = Vec3::new(
                f64::from(i % 121) * 0.06 - 3.6,
                f64::from(i / 121) * 0.06 - 3.6,
                f64::from(i % 5) * -0.05,
            );
            m.push_box_with_edges(
                min,
                min + Vec3::new(0.045, 0.045, 0.3),
                [90, 90, 160, 255],
                [20, 24, 30, 255],
                PickId::new(3, i + 100, 0),
                i.is_multiple_of(3),
            );
        }
        back.insert(m);
    }
    let mut front = Scene3DLayer::new(1);
    let mut wall = Mesh3D::at_origin(ORIGIN);
    quad(
        &mut wall,
        0.5,
        1.5,
        [230, 230, 230, 255],
        PickId::new(1, 5, 0),
    );
    front.insert(wall);
    let mut layers: Vec<&mut dyn ViewportLayer<()>> = vec![&mut back, &mut front];
    let mut host = ViewportHost::new_with_adapter(
        &device,
        &adapter,
        ViewportConfig {
            initial_px: [PX, PX],
            msaa_samples: 4,
            mode: ViewportMode::Continuous,
            upload_budget: iletki_core::UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    *host.camera_mut() = poses().into_iter().next().unwrap();
    render(&device, &queue, &mut host, &mut layers);
    let px = host.readback_rgba_blocking(&device, &queue).unwrap().pixels;
    let dark = (40..56usize)
        .flat_map(|y| (40..56usize).map(move |x| (y * PX as usize + x) * 4))
        .filter(|&i| px[i] < 225)
        .count();
    assert_eq!(dark, 0, "edges show through the wall");
}

// Edges pull their vertices only in multisampled views without clip planes, so viewports that
// share a layer can draw them differently in the same frame.
#[test]
fn viewports_sharing_a_layer_keep_their_own_edges() {
    let Some((adapter, device, queue)) = device_with(wgpu::Features::empty()) else {
        return;
    };
    let scene = || {
        let mut layer = Scene3DLayer::new(1);
        for i in 0..6u32 {
            let at = f64::from(i) * 0.35 - 1.0;
            let mut mesh = Mesh3D::at_origin(ORIGIN);
            mesh.push_box_with_edges(
                Vec3::new(at, at, 0.0),
                Vec3::new(at + 0.3, at + 0.3, 0.3),
                [90, 140, 200, 255],
                [20, 24, 30, 255],
                PickId::new(1, i + 1, 0),
                true,
            );
            layer.insert(mesh);
        }
        layer
    };
    let clip = Plane::from_normal_point(Vec3::X, ORIGIN).unwrap();
    let views = [(4u32, false), (1, false), (4, true), (1, true)];
    let host = |(msaa_samples, clipped): (u32, bool)| {
        let mut host = ViewportHost::new_with_adapter(
            &device,
            &adapter,
            ViewportConfig {
                initial_px: [PX, PX],
                msaa_samples,
                mode: ViewportMode::Continuous,
                upload_budget: iletki_core::UploadBudget::UNLIMITED,
                ..ViewportConfig::default()
            },
        )
        .unwrap();
        let mut camera = poses().into_iter().next().unwrap();
        if clipped {
            camera.set_clip_planes(&[clip]);
        }
        *host.camera_mut() = camera;
        host
    };
    let shot = |host: &mut ViewportHost, layer: &mut Scene3DLayer| {
        let mut layers: Vec<&mut dyn ViewportLayer<()>> = vec![layer];
        render(&device, &queue, host, &mut layers);
        host.readback_rgba_blocking(&device, &queue).unwrap().pixels
    };
    let alone = views.map(|view| shot(&mut host(view), &mut scene()));
    let mut shared = scene();
    let mut hosts = views.map(host);
    for round in 0..3 {
        for ((view, host), alone) in views.iter().zip(&mut hosts).zip(&alone) {
            assert!(
                shot(host, &mut shared) == *alone,
                "round {round}: (MSAA, clipped) = {view:?} differs from a layer of its own"
            );
        }
    }
}

/// `Auto` turns the prepass on where submission order shades many hidden layers, keeps the single
/// pass where it does not, and renders what `Off` renders in both.
#[test]
fn auto_uses_the_prepass_only_where_layers_hide_each_other() {
    const SIZE: u32 = 640;
    let Some((adapter, device, queue)) = device_with(BASE) else {
        return;
    };
    let sheets = |far_to_near: bool| {
        let mut layer = Scene3DLayer::new(1);
        for i in 0..64_u32 {
            let level = if far_to_near { i } else { 63 - i };
            let mut m = Mesh3D::at_origin(ORIGIN);
            let color = [
                (i * 37 % 200) as u8 + 40,
                (i * 91 % 200) as u8 + 40,
                90,
                255,
            ];
            // Every second pair of sheets is coplanar, and each leaves a rim of the one below.
            let z = f64::from(level / 4 * 4 + level % 4 / 2) * 0.05 - 4.0;
            quad(
                &mut m,
                z,
                6.0 - f64::from(level) * 0.05,
                color,
                PickId::new(1, 1 + i, 0),
            );
            layer.insert(m);
        }
        layer
    };
    let front = camera(Vec3::new(0.0, -0.01, 7.0), Vec3::ZERO);
    let behind = camera(Vec3::new(0.0, -0.01, -12.0), Vec3::ZERO);
    let oblique = camera(Vec3::new(5.0, -4.0, 5.0), Vec3::new(0.0, 0.0, -2.0));
    let exact = device.adapter_info().backend == wgpu::Backend::Vulkan;
    for msaa in [1, 4] {
        for far_to_near in [true, false] {
            let run = |prepass| {
                let mut host = ViewportHost::new_with_adapter(
                    &device,
                    &adapter,
                    ViewportConfig {
                        initial_px: [SIZE, SIZE],
                        msaa_samples: msaa,
                        mode: ViewportMode::OnDemand,
                        upload_budget: iletki_core::UploadBudget::UNLIMITED,
                        ..ViewportConfig::default()
                    },
                )
                .unwrap();
                host.set_depth_prepass(prepass);
                let mut layer = sheets(far_to_near);
                // Coming back to a view after others checks that no answer or order goes stale.
                [&front, &behind, &oblique, &front].map(|pose| {
                    *host.camera_mut() = pose.clone();
                    render(&device, &queue, &mut host, &mut [&mut layer]);
                    let active = host.depth_prepass_active();
                    let image = host.readback_rgba_blocking(&device, &queue).unwrap();
                    (active, image.pixels)
                })
            };
            let label = format!("msaa {msaa} far to near {far_to_near}");
            let off = run(DepthPrepass::Off);
            let auto = run(DepthPrepass::Auto);
            assert!(off.iter().all(|(active, _)| !active), "{label}: Off");
            let [front, behind, _, again] = auto.each_ref().map(|(active, _)| *active);
            assert_eq!(
                [front, behind, again],
                [far_to_near, !far_to_near, far_to_near].map(|wasteful| wasteful && exact),
                "{label}: Auto in the front, back and front view"
            );
            for (view, (off, auto)) in off.iter().zip(&auto).enumerate() {
                let differ = off
                    .1
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(auto.1.as_chunks::<4>().0)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(differ, 0, "{label} view {view}: pixels differ");
                assert!(
                    off.1.as_chunks::<4>().0.iter().any(|p| p[..] != off.1[..4]),
                    "{label} view {view}: the scene is visible"
                );
            }
        }
    }
}
