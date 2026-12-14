//! Configurable studio lighting for [`crate::Scene3DLayer`].
//!
//! [`SceneLighting::default`] is the fixed CAD lighting iletki has always used: a key light, a
//! fill light, a sky/ground hemisphere, a headlight and a key-light specular highlight. A host
//! can change any of these to match its own look with [`crate::Scene3DLayer::set_lighting`].
//! The default renders exactly as before: the shaders keep the original fixed code path until a
//! non-default value is set. Leaving or returning to the default recompiles the layer's colour
//! pipelines once; changes between custom lightings only update a uniform.

/// Coordinate frame in which [`SceneLighting`] directions (`key_direction`, `fill_direction`,
/// `up_direction`) are interpreted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum LightingFrame {
    /// World-space coordinates (default): light directions remain fixed in world space as the
    /// camera orbits.
    #[default]
    World,
    /// Right-handed view-space coordinates (`+X` right, `+Y` up, `+Z` toward the camera): light
    /// directions follow each viewport's camera automatically on the GPU with zero per-frame CPU
    /// lighting updates and full multi-viewport isolation.
    View,
}

/// Lighting parameters for the default shaded style, materials and order-independent
/// transparency of a [`crate::Scene3DLayer`].
///
/// Directions are unit vectors pointing toward the light (normalized on upload) expressed in
/// [`Self::frame`] (`World` by default, or right-handed `View` space). Colours are linear RGB
/// multipliers (`[1.0, 1.0, 1.0]` is white). Non-finite values, zero directions and negative
/// intensities fall back to the default value of that field.
///
/// The diffuse shade of a surface with normal `n` is
/// `min(mix(ground, sky, dot(n, up) * 0.5 + 0.5) + key + fill + headlight, max_diffuse)`,
/// multiplied by `backface_tint` on back faces revealed by sections. The key light also adds a
/// Blinn-Phong highlight with `specular_intensity` and `specular_power`. Vertices with a zero
/// normal (reference planes, flat fills) are drawn unlit, in their own colour, under any
/// non-default lighting.
///
/// Diagnostic views and [`crate::VisualStyle::Technical`] keep their own fixed shading.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SceneLighting {
    /// Direction toward the key light.
    pub key_direction: [f32; 3],
    /// Key light colour.
    pub key_color: [f32; 3],
    /// Key light intensity.
    pub key_intensity: f32,
    /// Direction toward the fill light.
    pub fill_direction: [f32; 3],
    /// Fill light colour.
    pub fill_color: [f32; 3],
    /// Fill light intensity.
    pub fill_intensity: f32,
    /// Sky colour of the hemisphere ambient term (surfaces facing `up_direction`).
    pub sky_color: [f32; 3],
    /// Sky ambient intensity.
    pub sky_intensity: f32,
    /// Ground colour of the hemisphere ambient term (surfaces facing away from `up_direction`).
    pub ground_color: [f32; 3],
    /// Ground ambient intensity.
    pub ground_intensity: f32,
    /// Hemisphere up axis (Z-up by default).
    pub up_direction: [f32; 3],
    /// View-aligned headlight intensity.
    pub headlight_intensity: f32,
    /// Key-light specular intensity.
    pub specular_intensity: f32,
    /// Key-light specular exponent (clamped to `1.0..=4096.0`).
    pub specular_power: f32,
    /// Upper limit of the summed diffuse shade (must be positive).
    pub max_diffuse: f32,
    /// Shade factor of back faces revealed by section planes (`0.0..=1.0`).
    pub backface_tint: f32,
    /// Scales colours as stored (sRGB-encoded) instead of in linear light, then clamps to 1.
    ///
    /// This matches CAD viewers that light display values directly. It only differs from the
    /// default on sRGB colour targets, where linear-light shading darkens less.
    pub display_space: bool,
    /// Lights the headlight and specular highlight from the view axis (one direction per view)
    /// instead of each fragment's direction to the camera position, as viewers that light from
    /// the camera's direction do. The per-fragment form varies across the view in perspective,
    /// and in orthographic views by the camera's distance.
    pub headlight_from_view_axis: bool,
    /// Coordinate frame for [`Self::key_direction`], [`Self::fill_direction`] and
    /// [`Self::up_direction`] ([`LightingFrame::World`] by default).
    pub frame: LightingFrame,
}

impl Default for SceneLighting {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl SceneLighting {
    /// The fixed default lighting.
    pub const DEFAULT: Self = Self {
        key_direction: [0.45, 0.35, 0.82],
        key_color: [1.0, 1.0, 1.0],
        key_intensity: 0.48,
        fill_direction: [-0.6, -0.5, 0.3],
        fill_color: [1.0, 1.0, 1.0],
        fill_intensity: 0.16,
        sky_color: [1.0, 1.0, 1.0],
        sky_intensity: 0.36,
        ground_color: [1.0, 1.0, 1.0],
        ground_intensity: 0.22,
        up_direction: [0.0, 0.0, 1.0],
        headlight_intensity: 0.20,
        specular_intensity: 0.07,
        specular_power: 32.0,
        max_diffuse: 1.05,
        backface_tint: 0.72,
        display_space: false,
        headlight_from_view_axis: false,
        frame: LightingFrame::World,
    };

    /// Returns a copy with every invalid field replaced by its default value.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let d = Self::DEFAULT;
        let dir = |v: [f32; 3], fallback: [f32; 3]| {
            let len2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if v.iter().all(|c| c.is_finite()) && len2.is_finite() && len2 > 1e-12 {
                v
            } else {
                fallback
            }
        };
        let color = |v: [f32; 3], fallback: [f32; 3]| {
            if v.iter().all(|c| c.is_finite() && *c >= 0.0) {
                v
            } else {
                fallback
            }
        };
        let nonneg = |v: f32, fallback: f32| {
            if v.is_finite() && v >= 0.0 {
                v
            } else {
                fallback
            }
        };
        Self {
            key_direction: dir(self.key_direction, d.key_direction),
            key_color: color(self.key_color, d.key_color),
            key_intensity: nonneg(self.key_intensity, d.key_intensity),
            fill_direction: dir(self.fill_direction, d.fill_direction),
            fill_color: color(self.fill_color, d.fill_color),
            fill_intensity: nonneg(self.fill_intensity, d.fill_intensity),
            sky_color: color(self.sky_color, d.sky_color),
            sky_intensity: nonneg(self.sky_intensity, d.sky_intensity),
            ground_color: color(self.ground_color, d.ground_color),
            ground_intensity: nonneg(self.ground_intensity, d.ground_intensity),
            up_direction: dir(self.up_direction, d.up_direction),
            headlight_intensity: nonneg(self.headlight_intensity, d.headlight_intensity),
            specular_intensity: nonneg(self.specular_intensity, d.specular_intensity),
            specular_power: if self.specular_power.is_finite() {
                self.specular_power.clamp(1.0, 4096.0)
            } else {
                d.specular_power
            },
            max_diffuse: if self.max_diffuse.is_finite() && self.max_diffuse > 0.0 {
                self.max_diffuse
            } else {
                d.max_diffuse
            },
            backface_tint: if self.backface_tint.is_finite() {
                self.backface_tint.clamp(0.0, 1.0)
            } else {
                d.backface_tint
            },
            display_space: self.display_space,
            headlight_from_view_axis: self.headlight_from_view_axis,
            frame: self.frame,
        }
    }
}

/// `@group(3) @binding(0)` uniform mirror of `SceneLighting` in `scene_globals.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct LightingGpu {
    key: [f32; 4],
    fill: [f32; 4],
    key_color: [f32; 4],
    fill_color: [f32; 4],
    sky: [f32; 4],
    ground: [f32; 4],
    up: [f32; 4],
    params: [u32; 4],
}

fn normalized(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len.is_finite() && len > 0.0 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

impl LightingGpu {
    /// Packs sanitized lighting plus the palette length and texture width.
    pub(crate) fn new(lighting: &SceneLighting, palette_len: u32, palette_width: u32) -> Self {
        let l = lighting.sanitized();
        let custom = l != SceneLighting::DEFAULT;
        let [kx, ky, kz] = normalized(l.key_direction);
        let [fx, fy, fz] = normalized(l.fill_direction);
        let [ux, uy, uz] = normalized(l.up_direction);
        let scaled = |c: [f32; 3], s: f32| [c[0] * s, c[1] * s, c[2] * s];
        let [sr, sg, sb] = scaled(l.sky_color, l.sky_intensity);
        let [gr, gg, gb] = scaled(l.ground_color, l.ground_intensity);
        Self {
            key: [kx, ky, kz, l.headlight_intensity],
            fill: [fx, fy, fz, l.specular_power],
            key_color: [
                l.key_color[0],
                l.key_color[1],
                l.key_color[2],
                l.key_intensity,
            ],
            fill_color: [
                l.fill_color[0],
                l.fill_color[1],
                l.fill_color[2],
                l.fill_intensity,
            ],
            sky: [sr, sg, sb, l.specular_intensity],
            ground: [gr, gg, gb, l.max_diffuse],
            up: [ux, uy, uz, l.backface_tint],
            params: [
                u32::from(custom),
                palette_len,
                palette_width.max(1),
                u32::from(l.display_space)
                    | (u32::from(l.headlight_from_view_axis) << 1)
                    | (u32::from(l.frame == LightingFrame::View) << 2),
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_lighting_is_not_custom_and_hostile_values_fall_back() {
        let gpu = LightingGpu::new(&SceneLighting::default(), 0, 1);
        assert_eq!(gpu.params[0], 0);
        assert_eq!(size_of::<LightingGpu>(), 128);
        let hostile = SceneLighting {
            key_direction: [0.0, 0.0, 0.0],
            key_intensity: f32::NAN,
            sky_color: [f32::INFINITY, 1.0, 1.0],
            specular_power: -5.0,
            max_diffuse: 0.0,
            backface_tint: 3.0,
            ..SceneLighting::default()
        };
        let s = hostile.sanitized();
        assert_eq!(s.key_direction, SceneLighting::DEFAULT.key_direction);
        assert_eq!(s.key_intensity, SceneLighting::DEFAULT.key_intensity);
        assert_eq!(s.sky_color, SceneLighting::DEFAULT.sky_color);
        assert_eq!(s.specular_power, 1.0);
        assert_eq!(s.max_diffuse, SceneLighting::DEFAULT.max_diffuse);
        assert_eq!(s.backface_tint, 1.0);
        let warm = SceneLighting {
            key_color: [1.0, 0.9, 0.8],
            ..SceneLighting::default()
        };
        assert_eq!(LightingGpu::new(&warm, 3, 4).params, [1, 3, 4, 0]);
    }
}
