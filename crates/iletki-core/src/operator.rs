//! Priority-routed interaction operators, shared typed [`Blackboard`] state, and [`OperatorStack`]
//! decoupling navigation widgets, gizmos, tools, and camera rigs.

use crate::bvh::RayHit;
use crate::camera::{Camera, CameraTransition};
use crate::input::{ViewportCommand, ViewportInput};
use crate::math::{Bounds3, Vec2, Vec3};
use crate::mode::DirtyFlags;
use crate::rig::{CameraRig, OrbitRig};
use crate::spatial::SpatialQuery;
use std::any::{Any, TypeId};
use std::collections::HashMap;

/// Priority tier for corner HUD navigation widgets (e.g. ViewCube, compass).
pub const PRIORITY_HUD_WIDGET: i32 = 100;
/// Priority tier for interactive 3D/2D manipulation gizmos (e.g. TransformGizmo, section handles).
pub const PRIORITY_GIZMO: i32 = 80;
/// Priority tier for interactive drafting, snapping, selection, and measurement tools.
pub const PRIORITY_TOOL: i32 = 50;
/// Lowest priority tier for fallback camera navigation rigs (Orbit, Pan, Zoom, Fly).
pub const PRIORITY_CAMERA: i32 = 0;

/// Typed blackboard message emitted by navigation widgets (such as ViewCube) requesting an active
/// [`OrbitRig`] to synchronize its orbit pivot without coupling the widget to `OrbitRig`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitPivotTarget(pub Vec3);

/// Lightweight type-keyed blackboard for zero-coupling communication between plugins/operators
/// within a viewport (for example, publishing the latest snap result or orbit pivot target).
#[derive(Default)]
pub struct Blackboard {
    entries: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for Blackboard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Blackboard")
            .field("entry_count", &self.entries.len())
            .finish()
    }
}

impl Blackboard {
    /// Creates an empty blackboard.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a typed value `T`.
    pub fn insert<T: Any + Send + Sync + 'static>(&mut self, value: T) {
        self.entries.insert(TypeId::of::<T>(), Box::new(value));
    }

    /// Returns a shared reference to the stored `T`, if present.
    #[must_use]
    pub fn get<T: Any + Send + Sync + 'static>(&self) -> Option<&T> {
        self.entries
            .get(&TypeId::of::<T>())
            .and_then(|v| v.downcast_ref::<T>())
    }

    /// Returns a mutable reference to the stored `T`, if present.
    #[must_use]
    pub fn get_mut<T: Any + Send + Sync + 'static>(&mut self) -> Option<&mut T> {
        self.entries
            .get_mut(&TypeId::of::<T>())
            .and_then(|v| v.downcast_mut::<T>())
    }

    /// Removes and returns the stored `T`, if present.
    pub fn remove<T: Any + Send + Sync + 'static>(&mut self) -> Option<T> {
        self.entries
            .remove(&TypeId::of::<T>())
            .and_then(|v| v.downcast::<T>().ok())
            .map(|b| *b)
    }

    /// Clears all entries from the blackboard.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// How an operator handled an incoming [`ViewportInput`] event.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum InputDisposition {
    /// Operator did not interact with the event; continue routing to lower-priority operators.
    #[default]
    Ignored,
    /// Operator updated hover/overlay state from the event without swallowing it; lower-priority
    /// operators still receive the event (e.g. live hover snapping during navigation).
    Observed,
    /// Operator swallowed the event completely; stop propagation to lower-priority operators.
    Consumed,
}

/// Outcome returned by [`ViewportOperator::on_input`] or [`OperatorStack::dispatch`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OperatorOutcome {
    /// Propagation disposition (`Ignored`, `Observed`, or `Consumed`).
    pub disposition: InputDisposition,
    /// Viewport dirty flags invalidated by this operator.
    pub dirty: DirtyFlags,
    /// Host commands emitted back to the windowing/UI host (cursor icon, redraw, pointer grab).
    pub commands: Vec<ViewportCommand>,
}

impl OperatorOutcome {
    /// Event was ignored with no state changes.
    #[must_use]
    pub const fn ignored() -> Self {
        Self {
            disposition: InputDisposition::Ignored,
            dirty: DirtyFlags::NONE,
            commands: Vec::new(),
        }
    }

    /// Event was observed without blocking lower-priority operators.
    #[must_use]
    pub fn observed(dirty: DirtyFlags) -> Self {
        let mut commands = Vec::new();
        if !dirty.is_empty() {
            commands.push(ViewportCommand::RequestRedraw);
        }
        Self {
            disposition: InputDisposition::Observed,
            dirty,
            commands,
        }
    }

    /// Event was consumed and propagation should stop immediately.
    #[must_use]
    pub fn consumed(dirty: DirtyFlags) -> Self {
        let mut commands = Vec::new();
        if !dirty.is_empty() {
            commands.push(ViewportCommand::RequestRedraw);
        }
        Self {
            disposition: InputDisposition::Consumed,
            dirty,
            commands,
        }
    }

    /// Appends a [`ViewportCommand`] to this outcome.
    #[must_use]
    pub fn with_command(mut self, cmd: ViewportCommand) -> Self {
        self.commands.push(cmd);
        self
    }

    /// Returns `true` if the event was swallowed (`InputDisposition::Consumed`).
    #[must_use]
    pub const fn is_consumed(&self) -> bool {
        matches!(self.disposition, InputDisposition::Consumed)
    }

    /// Merges another outcome into `self`, escalating `disposition` (`Consumed > Observed > Ignored`).
    pub fn merge(&mut self, other: Self) {
        self.disposition = match (self.disposition, other.disposition) {
            (InputDisposition::Consumed, _) | (_, InputDisposition::Consumed) => {
                InputDisposition::Consumed
            }
            (InputDisposition::Observed, _) | (_, InputDisposition::Observed) => {
                InputDisposition::Observed
            }
            (InputDisposition::Ignored, InputDisposition::Ignored) => InputDisposition::Ignored,
        };
        self.dirty = self.dirty.union(other.dirty);
        self.commands.extend(other.commands);
    }
}

/// Mutable viewport context passed to [`ViewportOperator::on_input`] and
/// [`ViewportOperator::on_tick`].
pub struct OperatorCtx<'a> {
    /// Active viewport camera (editable by navigation widgets, tools, and rigs).
    pub camera: &'a mut Camera,
    /// Shared smooth camera transition slot (e.g. driven by ViewCube or Fit commands).
    pub transition: &'a mut CameraTransition,
    /// Active viewport size in logical points.
    pub viewport_size: Vec2,
    /// Conservative scene world bounds (for Fit / ViewCube framing).
    pub scene_bounds: Bounds3,
    /// Optional scene-agnostic spatial query provider (e.g. `Scene3DLayer` CPU-BVH).
    pub spatial: Option<&'a mut dyn SpatialQuery>,
    /// Shared typed blackboard for decoupled plugin-to-plugin communication.
    pub blackboard: &'a mut Blackboard,
}

impl std::fmt::Debug for OperatorCtx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OperatorCtx")
            .field("viewport_size", &self.viewport_size)
            .field("scene_bounds", &self.scene_bounds)
            .field("has_spatial", &self.spatial.is_some())
            .field("blackboard", &self.blackboard)
            .finish()
    }
}

impl OperatorCtx<'_> {
    /// Casts an analytical `f64` ray through `screen_pos` against the active [`SpatialQuery`], if
    /// any is registered.
    #[must_use]
    pub fn raycast_screen(&mut self, screen_pos: Vec2) -> Option<RayHit> {
        self.spatial
            .as_deref_mut()?
            .raycast_screen(self.camera, screen_pos, self.viewport_size)
    }

    /// Starts a smooth animated camera transition to `target` over `duration_s` seconds.
    pub fn start_transition(&mut self, target: Camera, duration_s: f64) {
        let from = self.camera.clone();
        self.transition.start(from, target, duration_s);
    }

    /// Cancels any active camera transition immediately.
    pub fn cancel_transition(&mut self) {
        self.transition.cancel();
    }
}

/// Pluggable priority-ordered viewport interaction handler (widgets, gizmos, tools, rigs).
pub trait ViewportOperator: Send + Sync {
    /// Stable identifier for lookup and removal.
    fn id(&self) -> &'static str;

    /// Dispatch priority (higher values receive input first).
    fn priority(&self) -> i32 {
        PRIORITY_TOOL
    }

    /// Returns `false` to bypass input routing and ticking cleanly.
    fn enabled(&self) -> bool {
        true
    }

    /// Processes a single [`ViewportInput`] event against `ctx`.
    fn on_input(&mut self, input: &ViewportInput, ctx: &mut OperatorCtx<'_>) -> OperatorOutcome;

    /// Advances time-based animations (`dt_secs`), returning any invalidated [`DirtyFlags`].
    fn on_tick(&mut self, _dt_secs: f64, _ctx: &mut OperatorCtx<'_>) -> DirtyFlags {
        DirtyFlags::NONE
    }
}

/// Adapter exposing any [`CameraRig`] as a lowest-priority [`ViewportOperator`] (`PRIORITY_CAMERA`).
#[derive(Debug)]
pub struct CameraRigOperator<R: CameraRig> {
    rig: R,
    sync_orbit_pivot: bool,
}

impl<R: CameraRig> CameraRigOperator<R> {
    /// Wraps `rig` as a [`ViewportOperator`]. If `R` is [`OrbitRig`], [`OrbitPivotTarget`]
    /// blackboard updates are automatically synchronized onto `rig.pivot`.
    #[must_use]
    pub const fn new(rig: R) -> Self {
        Self {
            rig,
            sync_orbit_pivot: true,
        }
    }

    /// Returns a shared reference to the inner rig.
    #[must_use]
    pub const fn rig(&self) -> &R {
        &self.rig
    }

    /// Returns a mutable reference to the inner rig.
    #[must_use]
    pub fn rig_mut(&mut self) -> &mut R {
        &mut self.rig
    }
}

impl CameraRigOperator<OrbitRig> {
    /// Wraps an [`OrbitRig`] with automatic [`OrbitPivotTarget`] blackboard synchronization.
    #[must_use]
    pub const fn orbit(rig: OrbitRig) -> Self {
        Self::new(rig)
    }
}

impl<R: CameraRig + 'static> ViewportOperator for CameraRigOperator<R> {
    fn id(&self) -> &'static str {
        "iletki.camera_rig"
    }

    fn priority(&self) -> i32 {
        PRIORITY_CAMERA
    }

    fn on_input(&mut self, input: &ViewportInput, ctx: &mut OperatorCtx<'_>) -> OperatorOutcome {
        if self.sync_orbit_pivot
            && let Some(orbit) = (&mut self.rig as &mut dyn Any).downcast_mut::<OrbitRig>()
            && let Some(OrbitPivotTarget(pivot)) = ctx.blackboard.remove::<OrbitPivotTarget>()
            && pivot.is_finite()
        {
            orbit.pivot = pivot;
        }
        let outcome = self.rig.handle_input(input, ctx.camera, ctx.viewport_size);
        if outcome.camera_changed {
            ctx.transition.cancel();
        }
        OperatorOutcome {
            disposition: if outcome.consumed {
                InputDisposition::Consumed
            } else {
                InputDisposition::Ignored
            },
            dirty: if outcome.camera_changed {
                DirtyFlags::CAMERA
            } else {
                DirtyFlags::NONE
            },
            commands: outcome.commands,
        }
    }

    fn on_tick(&mut self, dt_secs: f64, ctx: &mut OperatorCtx<'_>) -> DirtyFlags {
        if self.sync_orbit_pivot
            && let Some(orbit) = (&mut self.rig as &mut dyn Any).downcast_mut::<OrbitRig>()
            && let Some(OrbitPivotTarget(pivot)) = ctx.blackboard.remove::<OrbitPivotTarget>()
            && pivot.is_finite()
        {
            orbit.pivot = pivot;
        }
        if self.rig.tick(dt_secs, ctx.camera) {
            DirtyFlags::CAMERA
        } else {
            DirtyFlags::NONE
        }
    }
}

/// Priority-ordered collection of [`ViewportOperator`]s routing input and frame ticks.
///
/// Higher `priority()` operators execute first; the first `Consumed` outcome halts propagation.
#[derive(Default)]
pub struct OperatorStack {
    operators: Vec<Box<dyn ViewportOperator>>,
}

impl std::fmt::Debug for OperatorStack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ids: Vec<(&'static str, i32)> = self
            .operators
            .iter()
            .map(|op| (op.id(), op.priority()))
            .collect();
        f.debug_struct("OperatorStack")
            .field("operators", &ids)
            .finish()
    }
}

impl OperatorStack {
    /// Creates an empty operator stack.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts an operator and preserves stable descending priority ordering.
    pub fn push(&mut self, operator: Box<dyn ViewportOperator>) {
        let prio = operator.priority();
        let pos = self
            .operators
            .iter()
            .position(|existing| existing.priority() < prio)
            .unwrap_or(self.operators.len());
        self.operators.insert(pos, operator);
    }

    /// Removes the first operator matching `id`, returning `true` if found.
    pub fn remove_by_id(&mut self, id: &str) -> bool {
        if let Some(pos) = self.operators.iter().position(|op| op.id() == id) {
            self.operators.remove(pos);
            true
        } else {
            false
        }
    }

    /// Number of registered operators.
    #[must_use]
    pub fn len(&self) -> usize {
        self.operators.len()
    }

    /// Returns `true` if no operators are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.operators.is_empty()
    }

    /// Dispatches `input` in descending priority order until an operator returns
    /// [`InputDisposition::Consumed`].
    pub fn dispatch(
        &mut self,
        input: &ViewportInput,
        ctx: &mut OperatorCtx<'_>,
    ) -> OperatorOutcome {
        let mut combined = OperatorOutcome::ignored();
        for op in &mut self.operators {
            if !op.enabled() {
                continue;
            }
            let out = op.on_input(input, ctx);
            let consumed = out.is_consumed();
            combined.merge(out);
            if consumed {
                break;
            }
        }
        combined
    }

    /// Advances active camera transition and all enabled operators by `dt_secs`, returning the
    /// union of invalidated [`DirtyFlags`].
    pub fn tick(&mut self, dt_secs: f64, ctx: &mut OperatorCtx<'_>) -> DirtyFlags {
        let mut dirty = DirtyFlags::NONE;
        if ctx.transition.is_active() && ctx.transition.tick(dt_secs, ctx.camera) {
            dirty = dirty.union(DirtyFlags::CAMERA);
        }
        for op in &mut self.operators {
            if op.enabled() {
                dirty = dirty.union(op.on_tick(dt_secs, ctx));
            }
        }
        dirty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{Modifiers, PointerButton};

    struct BlockingHudOp {
        hits: usize,
    }

    impl ViewportOperator for BlockingHudOp {
        fn id(&self) -> &'static str {
            "test.hud"
        }

        fn priority(&self) -> i32 {
            PRIORITY_HUD_WIDGET
        }

        fn on_input(
            &mut self,
            input: &ViewportInput,
            _ctx: &mut OperatorCtx<'_>,
        ) -> OperatorOutcome {
            if let ViewportInput::PointerDown { pos, .. } = input
                && pos.x > 700.0
            {
                self.hits += 1;
                return OperatorOutcome::consumed(DirtyFlags::OVERLAY);
            }
            OperatorOutcome::ignored()
        }
    }

    #[test]
    fn operator_stack_respects_priority_and_blackboard_pivot_sync() {
        let mut stack = OperatorStack::new();
        stack.push(Box::new(CameraRigOperator::orbit(OrbitRig::default())));
        stack.push(Box::new(BlockingHudOp { hits: 0 }));

        let mut cam = Camera::perspective_3d(
            Vec3::new(0.0, -10.0, 5.0),
            Vec3::ZERO,
            Vec3::Z,
            45.0_f64.to_radians(),
            0.05,
        );
        let mut transition = CameraTransition::default();
        let mut blackboard = Blackboard::new();
        blackboard.insert(OrbitPivotTarget(Vec3::new(1.0, 2.0, 3.0)));

        let mut ctx = OperatorCtx {
            camera: &mut cam,
            transition: &mut transition,
            viewport_size: Vec2::new(800.0, 600.0),
            scene_bounds: Bounds3::EMPTY,
            spatial: None,
            blackboard: &mut blackboard,
        };

        // Click inside HUD corner (x > 700) is consumed at priority 100; camera rig never sees it.
        let hud_click = ViewportInput::PointerDown {
            pos: Vec2::new(750.0, 40.0),
            button: PointerButton::Middle,
            modifiers: Modifiers::default(),
        };
        let out_hud = stack.dispatch(&hud_click, &mut ctx);
        assert!(out_hud.is_consumed());
        assert_eq!(out_hud.dirty, DirtyFlags::OVERLAY);

        // Click in canvas center passes through HUD to OrbitRig at priority 0 and consumes pivot.
        let canvas_click = ViewportInput::PointerDown {
            pos: Vec2::new(400.0, 300.0),
            button: PointerButton::Middle,
            modifiers: Modifiers::default(),
        };
        let out_rig = stack.dispatch(&canvas_click, &mut ctx);
        assert!(out_rig.is_consumed());
        assert!(ctx.blackboard.get::<OrbitPivotTarget>().is_none());
    }
}
