//! Crisp anti-aliased screen-space SDF overlay for M7.1 CAD OSNAP markers and topological
//! Vertex/Edge selection highlights in `iletki-demo`.

use iletki::gpu::wgpu;
use iletki::{Camera, SelectionGeometry, SnapKind, SnapResult, Vec2, Vec3};

const SNAP_OVERLAY_WGSL: &str = r#"
struct OverlayUniform {
    viewport_px: vec2<f32>,
    snap_px: vec2<f32>,
    snap_kind: f32,
    dpi: f32,
    line_enabled: f32,
    line_style: f32,
    line_a: vec2<f32>,
    line_b: vec2<f32>,
    sel_pt: vec2<f32>,
    sel_enabled: f32,
    _pad: f32,
};

@group(0) @binding(0)
var<uniform> u: OverlayUniform;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    let x = f32((idx << 1u) & 2u);
    let y = f32(idx & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

fn sd_equilateral_triangle(p_in: vec2<f32>, r: f32) -> f32 {
    let k = 1.7320508;
    var p = vec2<f32>(abs(p_in.x), -p_in.y);
    p.x -= r;
    p.y += r / k;
    if (p.x + k * p.y > 0.0) {
        p = vec2<f32>(p.x - k * p.y, -k * p.x - p.y) * 0.5;
    }
    p.x -= clamp(p.x, -2.0 * r, 0.0);
    return -length(p) * sign(p.y);
}

fn blend_over(dst: vec4<f32>, src: vec4<f32>) -> vec4<f32> {
    let out_a = src.a + dst.a * (1.0 - src.a);
    if (out_a <= 1e-5) {
        return vec4<f32>(0.0);
    }
    let out_rgb = (src.rgb * src.a + dst.rgb * dst.a * (1.0 - src.a)) / out_a;
    return vec4<f32>(out_rgb, out_a);
}

fn stroke_with_halo(sd: f32, half_w: f32, halo_w: f32, color: vec3<f32>, alpha_scale: f32) -> vec4<f32> {
    let halo_a = (1.0 - smoothstep(half_w + halo_w - 0.75, half_w + halo_w + 0.75, sd)) * 0.85 * alpha_scale;
    let fill_a = (1.0 - smoothstep(half_w - 0.65, half_w + 0.65, sd)) * alpha_scale;
    let base = vec4<f32>(0.05, 0.07, 0.10, halo_a);
    return blend_over(base, vec4<f32>(color, fill_a));
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = frag.xy;
    let s = max(u.dpi, 1.0);
    var out_col = vec4<f32>(0.0);

    // 1. Optional Edge highlight or Perpendicular guide line.
    if (u.line_enabled > 0.5) {
        let d_line = sd_segment(p, u.line_a, u.line_b);
        if (u.line_style < 0.5) {
            // Selected CAD Edge: crisp glowing cyan line.
            let c = stroke_with_halo(d_line, 1.6 * s, 1.4 * s, vec3<f32>(0.18, 0.92, 1.0), 0.95);
            out_col = blend_over(out_col, c);
        } else {
            // Perpendicular reference guide: dashed lime line.
            let dir = normalize(u.line_b - u.line_a + vec2<f32>(1e-5, 0.0));
            let along = dot(p - u.line_a, dir) / s;
            let dash = step(0.45, fract(along * 0.09));
            if (dash > 0.5) {
                let c = stroke_with_halo(d_line, 1.1 * s, 1.0 * s, vec3<f32>(0.42, 1.0, 0.42), 0.85);
                out_col = blend_over(out_col, c);
            }
        }
    }

    // 2. Optional selected Vertex / reference anchor marker.
    if (u.sel_enabled > 0.5) {
        let q = p - u.sel_pt;
        let r = 6.5 * s;
        let d_diamond = abs(abs(q.x) + abs(q.y) - r) * 0.70710678;
        let d_dot = length(q) - 2.2 * s;
        let d = min(d_diamond, d_dot);
        let c = stroke_with_halo(d, 1.35 * s, 1.25 * s, vec3<f32>(1.0, 0.62, 0.12), 0.95);
        out_col = blend_over(out_col, c);
    }

    // 3. Active live CAD OSNAP glyph.
    let kind = i32(u.snap_kind + 0.5);
    if (kind > 0) {
        let q = p - u.snap_px;
        var sd = 1e6;
        var col = vec3<f32>(1.0, 0.90, 0.15);
        let stroke = 1.45 * s;
        let halo = 1.4 * s;

        if (kind == 1) {
            // Endpoint: yellow square.
            let r = 6.5 * s;
            let d_box = max(abs(q.x), abs(q.y)) - r;
            sd = abs(d_box);
            col = vec3<f32>(1.0, 0.90, 0.14);
        } else if (kind == 2) {
            // Intersection: vivid orange-red X.
            let r = 7.0 * s;
            let d1 = sd_segment(q, vec2<f32>(-r, -r), vec2<f32>(r, r));
            let d2 = sd_segment(q, vec2<f32>(-r, r), vec2<f32>(r, -r));
            sd = min(d1, d2);
            col = vec3<f32>(1.0, 0.36, 0.16);
        } else if (kind == 3) {
            // Midpoint: cyan triangle.
            let d_tri = sd_equilateral_triangle(q - vec2<f32>(0.0, 1.2 * s), 7.5 * s);
            sd = abs(d_tri);
            col = vec3<f32>(0.14, 0.94, 1.0);
        } else if (kind == 4) {
            // Center: magenta circle + crosshair.
            let r = 7.0 * s;
            let c_ring = abs(length(q) - r);
            let h_bar = sd_segment(q, vec2<f32>(-4.0 * s, 0.0), vec2<f32>(4.0 * s, 0.0));
            let v_bar = sd_segment(q, vec2<f32>(0.0, -4.0 * s), vec2<f32>(0.0, 4.0 * s));
            sd = min(c_ring, min(h_bar, v_bar));
            col = vec3<f32>(1.0, 0.32, 0.88);
        } else if (kind == 5) {
            // Perpendicular: bright lime right-angle symbol.
            let r = 7.0 * s;
            let base_l = sd_segment(q, vec2<f32>(-r, r * 0.75), vec2<f32>(r, r * 0.75));
            let stem = sd_segment(q, vec2<f32>(0.0, -r * 0.9), vec2<f32>(0.0, r * 0.75));
            let tick_h = sd_segment(q, vec2<f32>(0.0, 0.0), vec2<f32>(r * 0.55, 0.0));
            let tick_v = sd_segment(q, vec2<f32>(r * 0.55, 0.0), vec2<f32>(r * 0.55, r * 0.75));
            sd = min(min(base_l, stem), min(tick_h, tick_v));
            col = vec3<f32>(0.36, 1.0, 0.36);
        } else if (kind == 6) {
            // NearestEdge: sky-blue diamond.
            let r = 7.5 * s;
            sd = abs(abs(q.x) + abs(q.y) - r) * 0.70710678;
            col = vec3<f32>(0.42, 0.78, 1.0);
        } else if (kind == 7) {
            // FacePlane: warm white crosshair.
            let h_bar = sd_segment(q, vec2<f32>(-5.5 * s, 0.0), vec2<f32>(5.5 * s, 0.0));
            let v_bar = sd_segment(q, vec2<f32>(0.0, -5.5 * s), vec2<f32>(0.0, 5.5 * s));
            sd = min(h_bar, v_bar);
            col = vec3<f32>(0.95, 0.96, 1.0);
        } else {
            // Grid: subtle teal dot.
            sd = length(q) - 3.0 * s;
            col = vec3<f32>(0.35, 0.84, 0.78);
        }

        let glyph = stroke_with_halo(sd, stroke, halo, col, 1.0);
        out_col = blend_over(out_col, glyph);
    }

    if (out_col.a <= 0.002) {
        discard;
    }
    return out_col;
}
"#;

pub(crate) struct SnapOverlay {
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl SnapOverlay {
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cad snap overlay shader"),
            source: wgpu::ShaderSource::Wgsl(SNAP_OVERLAY_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cad snap overlay bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(64),
                },
                count: None,
            }],
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cad snap overlay uniform"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cad snap overlay bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cad snap overlay layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cad snap overlay pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            uniform_buf,
            bind_group,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_and_draw<'a>(
        &'a self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'a>,
        camera: &Camera,
        logical_vp: Vec2,
        physical_vp: [u32; 2],
        dpi: f64,
        snap: Option<SnapResult>,
        reference_pt: Option<Vec3>,
        selection_geom: Option<SelectionGeometry>,
    ) {
        let proj_px = |world: Vec3| -> Option<[f32; 2]> {
            let p = camera.world_to_screen_3d(world, logical_vp)?;
            Some([(p.x * dpi) as f32, (p.y * dpi) as f32])
        };

        let (snap_px, snap_kind) = match snap.and_then(|s| proj_px(s.position).map(|px| (px, s))) {
            Some((px, s)) => (px, snap_kind_code(s.kind)),
            None => ([0.0, 0.0], 0.0),
        };

        let mut line_enabled = 0.0_f32;
        let mut line_style = 0.0_f32;
        let mut line_a = [0.0_f32; 2];
        let mut line_b = [0.0_f32; 2];

        // Priority: dashed lime Perpendicular guide line when actively snapping Perpendicular,
        // otherwise solid cyan highlight for a selected CAD Edge.
        if let (Some(s), Some(ref_pt)) = (snap, reference_pt)
            && s.kind == SnapKind::Perpendicular
            && let (Some(pa), Some(pb)) = (proj_px(ref_pt), proj_px(s.position))
        {
            line_enabled = 1.0;
            line_style = 1.0;
            line_a = pa;
            line_b = pb;
        } else if let Some(SelectionGeometry::Edge(a, b)) = selection_geom
            && let (Some(pa), Some(pb)) = (proj_px(a), proj_px(b))
        {
            line_enabled = 1.0;
            line_style = 0.0;
            line_a = pa;
            line_b = pb;
        }

        let sel_world = match selection_geom {
            Some(SelectionGeometry::Vertex(p)) => Some(p),
            _ => reference_pt,
        };
        let (sel_pt, sel_enabled) = match sel_world.and_then(proj_px) {
            Some(px) => (px, 1.0_f32),
            None => ([0.0, 0.0], 0.0_f32),
        };

        if snap_kind < 0.5 && line_enabled < 0.5 && sel_enabled < 0.5 {
            return;
        }

        let floats: [f32; 16] = [
            physical_vp[0] as f32,
            physical_vp[1] as f32,
            snap_px[0],
            snap_px[1],
            snap_kind,
            dpi as f32,
            line_enabled,
            line_style,
            line_a[0],
            line_a[1],
            line_b[0],
            line_b[1],
            sel_pt[0],
            sel_pt[1],
            sel_enabled,
            0.0,
        ];
        let mut bytes = [0u8; 64];
        for (chunk, val) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(floats) {
            *chunk = val.to_le_bytes();
        }
        queue.write_buffer(&self.uniform_buf, 0, &bytes);

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn snap_kind_code(kind: SnapKind) -> f32 {
    match kind {
        SnapKind::Endpoint => 1.0,
        SnapKind::Intersection => 2.0,
        SnapKind::Midpoint => 3.0,
        SnapKind::Center => 4.0,
        SnapKind::Perpendicular => 5.0,
        SnapKind::NearestEdge => 6.0,
        SnapKind::FacePlane => 7.0,
        SnapKind::Grid => 8.0,
    }
}
