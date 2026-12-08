//! Anti-aliased screen-space SDF overlay [`ViewportLayer`] rendering live CAD OSNAP glyphs
//! (Endpoint, Intersection, Midpoint, Center, Perpendicular, Edge, Face, Grid), perpendicular
//! guide lines, and Vertex/Edge topological selection highlights in [`DrawPhase::Overlay`].
//!
//! Strictly zero-tax when idle or hidden (`0 B` uniform updates and `0` draw calls).

use crate::snap::math::{SelectionGeometry, SnapKind, SnapResult};
use bytemuck::{Pod, Zeroable};
use iletki_core::{DrawPhase, DrawPhaseMask, Projection, Vec2, Vec3, ViewportId};
use iletki_wgpu::wgpu;
use iletki_wgpu::{LayerRevision, PaintCtx, PrepareCtx, ViewportLayer, ViewportLifetime};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SnapOverlayUniform {
    viewport_px: [f32; 2],
    snap_px: [f32; 2],
    snap_kind: f32,
    dpi: f32,
    line_enabled: f32,
    line_style: f32,
    line_a: [f32; 2],
    line_b: [f32; 2],
    sel_pt: [f32; 2],
    sel_enabled: f32,
    is_srgb: f32,
}

struct SnapViewport {
    id: ViewportId,
    lifetime: ViewportLifetime,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    has_draw: bool,
}

struct SnapOverlayGpu {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    msaa: u32,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    viewports: Vec<SnapViewport>,
}

/// First-party GPU overlay layer rendering crisp SDF CAD OSNAP markers and topological selection
/// highlights in [`DrawPhase::Overlay`].
pub struct CadSnapOverlayLayer {
    layer_id: u16,
    revision: LayerRevision,
    visible: bool,
    snap: Option<SnapResult>,
    reference_point: Option<Vec3>,
    selection_geometry: Option<SelectionGeometry>,
    gpu: Option<SnapOverlayGpu>,
}

impl std::fmt::Debug for CadSnapOverlayLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CadSnapOverlayLayer")
            .field("layer_id", &self.layer_id)
            .field("visible", &self.visible)
            .field("has_snap", &self.snap.is_some())
            .field("has_reference", &self.reference_point.is_some())
            .field("has_selection", &self.selection_geometry.is_some())
            .finish()
    }
}

impl CadSnapOverlayLayer {
    /// Creates an initially idle CAD OSNAP overlay layer with identifier `layer_id`.
    #[must_use]
    pub fn new(layer_id: u16) -> Self {
        Self {
            layer_id,
            revision: LayerRevision::new(),
            visible: true,
            snap: None,
            reference_point: None,
            selection_geometry: None,
            gpu: None,
        }
    }

    /// Shows or hides this overlay layer cleanly.
    pub fn set_visible(&mut self, visible: bool) {
        if self.visible != visible {
            self.visible = visible;
            self.revision.mark_dynamic();
        }
    }

    /// Returns whether this overlay layer is visible.
    #[must_use]
    pub const fn is_visible(&self) -> bool {
        self.visible
    }

    /// Updates the displayed live [`SnapResult`], optional perpendicular reference point, and
    /// optional topological [`SelectionGeometry`], invalidating the overlay cache only on change.
    pub fn set_state(
        &mut self,
        snap: Option<SnapResult>,
        reference_point: Option<Vec3>,
        selection_geometry: Option<SelectionGeometry>,
    ) {
        if self.snap != snap
            || self.reference_point != reference_point
            || self.selection_geometry != selection_geometry
        {
            self.snap = snap;
            self.reference_point = reference_point;
            self.selection_geometry = selection_geometry;
            self.revision.mark_dynamic();
        }
    }

    /// Returns `true` when there is nothing to draw (`0` GPU draw calls).
    #[must_use]
    pub const fn is_idle(&self) -> bool {
        self.snap.is_none() && self.reference_point.is_none() && self.selection_geometry.is_none()
    }

    /// Releases per-viewport GPU uniform bindings belonging to closed viewports.
    pub fn prune_closed_viewports(&mut self) -> usize {
        let Some(gpu) = self.gpu.as_mut() else {
            return 0;
        };
        let before = gpu.viewports.len();
        gpu.viewports.retain(|vp| vp.lifetime.is_alive());
        before.saturating_sub(gpu.viewports.len())
    }

    fn ensure_gpu<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        if self.gpu.as_ref().is_some_and(|g| {
            g.color_format == ctx.color_format
                && g.depth_format == ctx.depth_format
                && g.msaa == ctx.msaa_samples
        }) {
            return;
        }
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-kit snap overlay shader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("../shaders/snap_overlay.wgsl").into(),
                ),
            });
        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iletki-kit snap overlay bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            SnapOverlayUniform,
                        >() as u64),
                    },
                    count: None,
                }],
            });
        let layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iletki-kit snap overlay layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let pipeline = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iletki-kit snap overlay pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: ctx.color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: ctx.depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: ctx.msaa_samples,
                    ..wgpu::MultisampleState::default()
                },
                multiview_mask: None,
                cache: ctx.pipeline_cache(),
            });
        self.gpu = Some(SnapOverlayGpu {
            color_format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa: ctx.msaa_samples,
            bgl,
            pipeline,
            viewports: Vec::new(),
        });
    }
}

impl<W> ViewportLayer<W> for CadSnapOverlayLayer {
    fn id(&self) -> u16 {
        self.layer_id
    }

    fn phases(&self) -> DrawPhaseMask {
        if self.visible && !self.is_idle() {
            DrawPhaseMask::OVERLAY
        } else {
            DrawPhaseMask::NONE
        }
    }

    fn revision(&self) -> LayerRevision {
        self.revision
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, W>) -> bool {
        if !self.visible || self.is_idle() {
            return false;
        }
        self.ensure_gpu(ctx);
        let Some(gpu) = self.gpu.as_mut() else {
            return false;
        };
        gpu.viewports.retain(|vp| vp.lifetime.is_alive());

        let vp_idx = if let Some(idx) = gpu.viewports.iter().position(|v| v.id == ctx.viewport_id) {
            idx
        } else {
            let uniform_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-kit snap overlay uniform"),
                size: std::mem::size_of::<SnapOverlayUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-kit snap overlay bg"),
                layout: &gpu.bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                }],
            });
            gpu.viewports.push(SnapViewport {
                id: ctx.viewport_id,
                lifetime: ctx.viewport_lifetime(),
                uniform_buf,
                bind_group,
                has_draw: false,
            });
            gpu.viewports.len().saturating_sub(1)
        };

        let Some(vp) = gpu.viewports.get_mut(vp_idx) else {
            return false;
        };

        let dpi = f64::from(ctx.dpi_scale.max(0.5));
        let logical_vp = ctx.logical_size;
        let proj_px = |world: Vec3| -> Option<[f32; 2]> {
            if !world.is_finite() {
                return None;
            }
            let p = match ctx.camera.projection {
                Projection::Ortho2D { .. } => ctx
                    .camera
                    .world_to_screen_2d(Vec2::new(world.x, world.y), logical_vp)?,
                Projection::Perspective3D { .. } | Projection::Ortho3D { .. } => {
                    ctx.camera.world_to_screen_3d(world, logical_vp)?
                }
            };
            Some([(p.x * dpi) as f32, (p.y * dpi) as f32])
        };

        let (snap_px, snap_kind) = match self
            .snap
            .and_then(|s| proj_px(s.position).map(|px| (px, s)))
        {
            Some((px, s)) => (px, snap_kind_code(s.kind)),
            None => ([0.0, 0.0], 0.0),
        };

        let mut line_enabled = 0.0_f32;
        let mut line_style = 0.0_f32;
        let mut line_a = [0.0_f32; 2];
        let mut line_b = [0.0_f32; 2];

        if let (Some(s), Some(ref_pt)) = (self.snap, self.reference_point)
            && s.kind == SnapKind::Perpendicular
            && let (Some(pa), Some(pb)) = (proj_px(ref_pt), proj_px(s.position))
        {
            line_enabled = 1.0;
            line_style = 1.0;
            line_a = pa;
            line_b = pb;
        } else if let Some(SelectionGeometry::Edge(a, b)) = self.selection_geometry
            && let (Some(pa), Some(pb)) = (proj_px(a), proj_px(b))
        {
            line_enabled = 1.0;
            line_style = 0.0;
            line_a = pa;
            line_b = pb;
        }

        let sel_world = match self.selection_geometry {
            Some(SelectionGeometry::Vertex(p)) => Some(p),
            _ => self.reference_point,
        };
        let (sel_pt, sel_enabled) = match sel_world.and_then(proj_px) {
            Some(px) => (px, 1.0_f32),
            None => ([0.0, 0.0], 0.0_f32),
        };

        vp.has_draw = snap_kind >= 0.5 || line_enabled >= 0.5 || sel_enabled >= 0.5;
        if vp.has_draw {
            let uniform = SnapOverlayUniform {
                viewport_px: [ctx.active_px[0] as f32, ctx.active_px[1] as f32],
                snap_px,
                snap_kind,
                dpi: dpi as f32,
                line_enabled,
                line_style,
                line_a,
                line_b,
                sel_pt,
                sel_enabled,
                is_srgb: if ctx.color_format.is_srgb() { 1.0 } else { 0.0 },
            };
            ctx.queue
                .write_buffer(&vp.uniform_buf, 0, bytemuck::bytes_of(&uniform));
        }
        false
    }

    fn paint(&self, phase: DrawPhase, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        if phase != DrawPhase::Overlay || !self.visible || self.is_idle() {
            return;
        }
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        let Some(vp) = gpu.viewports.iter().find(|v| v.id == ctx.viewport_id) else {
            return;
        };
        if !vp.has_draw {
            return;
        }
        pass.set_pipeline(&gpu.pipeline);
        pass.set_bind_group(0, &vp.bind_group, &[]);
        pass.draw(0..3, 0..1);
        pass.set_bind_group(0, ctx.camera_bind_group, &[]);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_snap_overlay_is_strictly_zero_tax() {
        let mut layer = CadSnapOverlayLayer::new(8);
        assert!(layer.is_idle());
        assert_eq!(ViewportLayer::<()>::phases(&layer), DrawPhaseMask::NONE);
        layer.set_state(None, Some(Vec3::ZERO), None);
        assert!(!layer.is_idle());
        assert_eq!(ViewportLayer::<()>::phases(&layer), DrawPhaseMask::OVERLAY);
        layer.set_visible(false);
        assert_eq!(ViewportLayer::<()>::phases(&layer), DrawPhaseMask::NONE);
    }
}
