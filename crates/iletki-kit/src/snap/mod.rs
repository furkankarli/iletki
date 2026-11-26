//! Precision `f64` CAD snapping, hierarchical topological selection filters, GPU OSNAP overlay
//! ([`CadSnapOverlayLayer`]), shared blackboard state ([`SnapState`]), and composable
//! [`CadSnapPlugin`].

mod math;
mod overlay;

pub use math::{
    SelectionCandidate, SelectionFilter, SelectionGeometry, SelectionLevel, SelectionMask,
    SelectionPolicy, SnapConfig, SnapKind, SnapMask, SnapResult, camera_pick_cone, refine_gpu_pick,
    select_scene, snap_scene,
};
#[cfg(feature = "profiling")]
pub use math::{last_occlusion_raycast_count, reset_occlusion_raycast_count};
pub use overlay::CadSnapOverlayLayer;

use iletki_core::{DirtyFlags, OperatorCtx, OperatorOutcome, PRIORITY_TOOL, Vec3, ViewportInput};
use iletki_wgpu::{ViewportLayer, ViewportPlugin};
use std::any::Any;

/// Shared blackboard snapshot published by [`CadSnapPlugin`] so decoupled tools (such as
/// `AnnotationPlugin`, custom drafting tools, or status bars) can read the live snapped `f64`
/// anchor without coupling to [`CadSnapPlugin`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SnapState {
    /// Currently hovered exact `f64` snap anchor, if any.
    pub hovered: Option<SnapResult>,
    /// Optional active reference point (used for perpendicular snapping and rubber-band tools).
    pub reference_point: Option<Vec3>,
    /// Optional highlighted topological selection geometry (`Vertex` or `Edge`).
    pub selection_geometry: Option<SelectionGeometry>,
}

/// Composable zero-overhead [`ViewportPlugin`] driving live `f64` CAD OSNAP queries against any
/// [`iletki_core::SpatialQuery`] scene backed by a [`iletki_core::SceneBvh`], rendering crisp SDF
/// OSNAP glyphs via [`CadSnapOverlayLayer`], and publishing [`SnapState`] to the blackboard.
#[derive(Debug)]
pub struct CadSnapPlugin {
    config: SnapConfig,
    enabled: bool,
    hovered: Option<SnapResult>,
    selection_geometry: Option<SelectionGeometry>,
    overlay: CadSnapOverlayLayer,
    pressed_buttons: u8,
}

impl Default for CadSnapPlugin {
    fn default() -> Self {
        Self::new(8, SnapConfig::default())
    }
}

impl CadSnapPlugin {
    /// Creates a new CAD snap plugin with overlay `layer_id` and `config`.
    #[must_use]
    pub fn new(layer_id: u16, config: SnapConfig) -> Self {
        Self {
            config,
            enabled: true,
            hovered: None,
            selection_geometry: None,
            overlay: CadSnapOverlayLayer::new(layer_id),
            pressed_buttons: 0,
        }
    }

    /// Creates a CAD snap plugin using default layer ID `8` and `config`.
    #[must_use]
    pub fn with_config(config: SnapConfig) -> Self {
        Self::new(8, config)
    }

    /// Returns the active [`SnapConfig`].
    #[must_use]
    pub const fn config(&self) -> SnapConfig {
        self.config
    }

    /// Returns a mutable reference to the active [`SnapConfig`].
    #[must_use]
    pub fn config_mut(&mut self) -> &mut SnapConfig {
        &mut self.config
    }

    /// Replaces the active [`SnapConfig`] and refreshes the overlay reference marker.
    pub fn set_config(&mut self, config: SnapConfig) {
        self.config = config;
        self.sync_overlay();
    }

    /// Returns whether live CAD snapping is currently enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Enables or disables live CAD snapping (strictly zero-tax when disabled).
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        self.overlay.set_visible(enabled);
        if !enabled {
            self.hovered = None;
            self.config.reference_point = None;
            self.sync_overlay();
        }
    }

    /// Updates the optional perpendicular snap reference point.
    pub fn set_reference_point(&mut self, point: Option<Vec3>) {
        self.config.reference_point = point;
        self.sync_overlay();
    }

    /// Returns the current perpendicular snap reference point, if any.
    #[must_use]
    pub const fn reference_point(&self) -> Option<Vec3> {
        self.config.reference_point
    }

    /// Updates the highlighted topological [`SelectionGeometry`] (Vertex diamond / Edge cyan line).
    pub fn set_selection_geometry(&mut self, geometry: Option<SelectionGeometry>) {
        self.selection_geometry = geometry;
        self.sync_overlay();
    }

    /// Returns the currently highlighted topological [`SelectionGeometry`], if any.
    #[must_use]
    pub const fn selection_geometry(&self) -> Option<SelectionGeometry> {
        self.selection_geometry
    }

    /// Returns the most recently hovered [`SnapResult`], if any.
    #[must_use]
    pub const fn hovered(&self) -> Option<SnapResult> {
        self.hovered
    }

    /// Clears the currently hovered snap indicator cleanly.
    pub fn clear_hover(&mut self) {
        self.hovered = None;
        self.sync_overlay();
    }

    /// Returns a shared reference to the inner [`CadSnapOverlayLayer`].
    #[must_use]
    pub const fn overlay(&self) -> &CadSnapOverlayLayer {
        &self.overlay
    }

    /// Returns a mutable reference to the inner [`CadSnapOverlayLayer`].
    #[must_use]
    pub fn overlay_mut(&mut self) -> &mut CadSnapOverlayLayer {
        &mut self.overlay
    }

    fn sync_overlay(&mut self) {
        self.overlay.set_state(
            if self.enabled { self.hovered } else { None },
            self.config.reference_point,
            self.selection_geometry,
        );
    }

    fn publish_state(&self, ctx: &mut OperatorCtx<'_>) {
        ctx.blackboard.insert(SnapState {
            hovered: if self.enabled { self.hovered } else { None },
            reference_point: self.config.reference_point,
            selection_geometry: self.selection_geometry,
        });
    }
}

impl<W: 'static> ViewportPlugin<W> for CadSnapPlugin {
    fn id(&self) -> &'static str {
        "iletki.cad_snap"
    }

    fn priority(&self) -> i32 {
        PRIORITY_TOOL
    }

    fn enabled(&self) -> bool {
        self.enabled || self.selection_geometry.is_some() || self.config.reference_point.is_some()
    }

    fn on_input(&mut self, input: &ViewportInput, ctx: &mut OperatorCtx<'_>) -> OperatorOutcome {
        match input {
            ViewportInput::PointerDown { .. } => {
                self.pressed_buttons = self.pressed_buttons.saturating_add(1);
                OperatorOutcome::ignored()
            }
            ViewportInput::PointerUp { .. } => {
                self.pressed_buttons = self.pressed_buttons.saturating_sub(1);
                OperatorOutcome::ignored()
            }
            ViewportInput::FocusLost => {
                self.pressed_buttons = 0;
                if self.hovered.take().is_some() {
                    self.sync_overlay();
                    self.publish_state(ctx);
                    OperatorOutcome::observed(DirtyFlags::OVERLAY)
                } else {
                    OperatorOutcome::ignored()
                }
            }
            ViewportInput::PointerMove { pos, .. } if self.enabled && self.pressed_buttons == 0 => {
                let next = ctx
                    .spatial
                    .as_deref_mut()
                    .and_then(|sq| sq.scene_bvh_mut())
                    .and_then(|bvh| {
                        snap_scene(bvh, ctx.camera, *pos, ctx.viewport_size, self.config)
                    });
                let changed = self.hovered != next;
                self.hovered = next;
                self.sync_overlay();
                self.publish_state(ctx);
                if changed {
                    OperatorOutcome::observed(DirtyFlags::OVERLAY)
                } else {
                    OperatorOutcome::ignored()
                }
            }
            _ => OperatorOutcome::ignored(),
        }
    }

    fn layer(&self) -> Option<&dyn ViewportLayer<W>> {
        Some(&self.overlay)
    }

    fn layer_mut(&mut self) -> Option<&mut dyn ViewportLayer<W>> {
        Some(&mut self.overlay)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
