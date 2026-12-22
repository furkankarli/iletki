//! Temporary diagnosis: does a per-sample `discard` also mask an integer color attachment?
//! Plain wgpu, nothing from iletki but the device helper.
#![allow(clippy::all, unused)]
use iletki_wgpu::wgpu;
use wgpu::util::DeviceExt;
mod support;

const N: u32 = 64;

const COMMON: &str = "
struct V { @builtin(position) p: vec4<f32>, @location(0) @interpolate(perspective, sample) x: f32,
           @location(1) @interpolate(flat) id: u32 };
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> V {
    let q = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    // An oblique cut, so some pixels are cut between their samples.
    return V(vec4<f32>(q, 0.5, 1.0), q.x + 0.13 * q.y, n);
}
struct O { @location(0) c: vec4<f32>, @location(1) id: vec2<u32> };
struct M { @location(0) c: vec4<f32>, @location(1) id: vec2<u32>, @builtin(sample_mask) m: u32 };
fn color(n: u32) -> vec4<f32> { return vec4<f32>(f32(n) / 8.0, 1.0, 0.0, 1.0); }
";

/// `(name, fragment)`; `id` 1.. so 0 means nothing was drawn.
const FRAGMENTS: [(&str, &str); 5] = [
    (
        "discard",
        "@fragment fn fs(v: V) -> O { if (v.x < 0.0) { discard; } return O(color(v.id), vec2<u32>(v.id, 0u)); }",
    ),
    (
        "discard, zero id",
        "@fragment fn fs(v: V) -> O { if (v.x < 0.0) { discard; return O(vec4<f32>(0.0), vec2<u32>(0u)); }
          return O(color(v.id), vec2<u32>(v.id, 0u)); }",
    ),
    (
        "discard and mask",
        "@fragment fn fs(v: V) -> M { let cut = v.x < 0.0; if (cut) { discard; }
          return M(color(v.id), vec2<u32>(v.id, 0u), select(0xffffffffu, 0u, cut)); }",
    ),
    (
        "mask",
        "@fragment fn fs(v: V) -> M { let cut = v.x < 0.0;
          return M(color(v.id), vec2<u32>(v.id, 0u), select(0xffffffffu, 0u, cut)); }",
    ),
    (
        "sample index",
        "@fragment fn fs(v: V, @builtin(sample_index) s: u32) -> O { if (v.x < 0.0 || s > 7u) { discard; }
          return O(color(v.id), vec2<u32>(v.id, 0u)); }",
    ),
];

fn target(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: N, height: N, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 4,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

#[test]
fn discard_masks_every_attachment() {
    let Some(adapter) = support::adapter(wgpu::PowerPreference::LowPower) else {
        return;
    };
    let (device, queue) = support::device(
        &adapter,
        &wgpu::DeviceDescriptor {
            required_features: adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8,
            ..Default::default()
        },
    );
    println!("DIAG adapter {:?}", adapter.get_info().name);
    let read = "
@group(0) @binding(0) var c: texture_multisampled_2d<f32>;
@group(0) @binding(1) var i: texture_multisampled_2d<u32>;
@group(0) @binding(2) var d: texture_depth_multisampled_2d;
@group(0) @binding(3) var<storage, read_write> o: array<vec4<u32>>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    for (var s = 0u; s < 4u; s++) {
        let at = vec2<i32>(g.xy);
        let q = textureLoad(c, at, i32(s));
        o[(g.y * 64u + g.x) * 4u + s] = vec4<u32>(u32(round(q.x * 8.0)), u32(q.y > 0.5),
            textureLoad(i, at, i32(s)).x, u32(textureLoad(d, at, i32(s)) != 0.0));
    }
}";
    let module = |src: String| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(src.into()),
        })
    };
    let reader = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module(read.into()),
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let id_formats = [
        wgpu::TextureFormat::Rg16Uint,
        wgpu::TextureFormat::Rgba16Uint,
        wgpu::TextureFormat::Rgba8Uint,
    ];
    let mut bad = Vec::new();
    for id_format in id_formats {
        for (name, fs) in FRAGMENTS {
            for (draws, depth_format) in [
                (1u32, wgpu::TextureFormat::Depth32Float),
                (3, wgpu::TextureFormat::Depth32Float),
                (3, wgpu::TextureFormat::Depth32FloatStencil8),
            ] {
                if !device.features().contains(wgpu::Features::DEPTH32FLOAT_STENCIL8)
                    && depth_format == wgpu::TextureFormat::Depth32FloatStencil8
                {
                    continue;
                }
                let shader = module(format!("{COMMON}{fs}"));
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: None,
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
                        targets: &[
                            Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::Rgba8Unorm,
                                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(id_format.into()),
                        ],
                    }),
                    primitive: Default::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: depth_format,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState { count: 4, ..Default::default() },
                    multiview_mask: None,
                    cache: None,
                });
                let color = target(&device, wgpu::TextureFormat::Rgba8Unorm);
                let ids = target(&device, id_format);
                let depth = target(&device, depth_format);
                let depth_only = &depth;
                let size = u64::from(N * N * 4 * 16);
                let buffer = |usage| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: None,
                        size,
                        usage,
                        mapped_at_creation: false,
                    })
                };
                let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
                let back = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let at = |view, load| {
                        Some(wgpu::RenderPassColorAttachment {
                            view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                        })
                    };
                    let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[at(&color, clear), at(&ids, clear)],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &depth,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(0.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: (depth_format
                                == wgpu::TextureFormat::Depth32FloatStencil8)
                                .then_some(wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(0),
                                    store: wgpu::StoreOp::Store,
                                }),
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&pipeline);
                    for n in 1..=draws {
                        pass.draw(0..3, n..n + 1);
                    }
                }
                let depth_view = depth.texture().create_view(&wgpu::TextureViewDescriptor {
                    aspect: wgpu::TextureAspect::DepthOnly,
                    ..Default::default()
                });
                let bind = |binding, view| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                };
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &reader.get_bind_group_layout(0),
                    entries: &[
                        bind(0, &color),
                        bind(1, &ids),
                        bind(2, &depth_view),
                        wgpu::BindGroupEntry { binding: 3, resource: out.as_entire_binding() },
                    ],
                });
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&reader);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(N / 8, N / 8, 1);
                }
                enc.copy_buffer_to_buffer(&out, 0, &back, 0, size);
                queue.submit([enc.finish()]);
                back.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let data: Vec<[u32; 4]> =
                    bytemuck::cast_slice(&back.slice(..).get_mapped_range().unwrap()).to_vec();
                // Per sample index: samples without depth (cut away) that kept a color or an id,
                // and samples with depth that lack the last draw's color or id.
                let (mut cut, mut leak_c, mut leak_i, mut lost_c, mut lost_i) =
                    ([0; 4], [0; 4], [0; 4], [0; 4], [0; 4]);
                for (k, [c, any, id, d]) in data.iter().copied().enumerate() {
                    let s = k % 4;
                    if d == 0 {
                        cut[s] += 1;
                        leak_c[s] += u32::from(any != 0 || c != 0);
                        leak_i[s] += u32::from(id != 0);
                    } else {
                        lost_c[s] += u32::from(c != draws);
                        lost_i[s] += u32::from(id != draws);
                    }
                }
                let ok = [leak_c, leak_i, lost_c, lost_i] == [[0; 4]; 4] && cut[0] > 1000;
                println!(
                    "DIAG {} | {id_format:?} {name} draws={draws} {depth_format:?}: cut {cut:?} \
                     leaked color {leak_c:?} id {leak_i:?}; wrong color {lost_c:?} id {lost_i:?}",
                    if ok { "ok " } else { "BAD" }
                );
                if !ok {
                    bad.push(format!("{id_format:?} {name} {draws} {depth_format:?}"));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
