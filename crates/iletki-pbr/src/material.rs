//! PBR Metallic-Roughness materials and RGBA8 texture descriptors.

use bytemuck::{Pod, Zeroable};

/// Identifier of a PBR texture uploaded to [`crate::PbrScene3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PbrTextureId(pub(crate) u32);

/// Identifier of a PBR material registered in [`crate::PbrScene3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PbrMaterialId(pub(crate) u32);

impl PbrMaterialId {
    /// Built-in default neutral dielectric material (`base_color = [0.8, 0.8, 0.8, 1.0]`,
    /// `metallic = 0.0`, `roughness = 0.5`).
    pub const DEFAULT: Self = Self(0);
}

/// CPU-side 2D RGBA8 image uploaded as a PBR material texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PbrTexture {
    /// Width in texels (`>= 1`).
    pub width: u32,
    /// Height in texels (`>= 1`).
    pub height: u32,
    /// Tightly packed row-major RGBA8 texels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
    /// `true` for sRGB color textures (base color, emissive); `false` for linear data textures
    /// (metallic-roughness, normal map, ambient occlusion).
    pub srgb: bool,
}

impl PbrTexture {
    /// Constructs a validated RGBA8 texture, returning `None` on zero size or mismatched length.
    #[must_use]
    pub fn new(width: u32, height: u32, rgba: Vec<u8>, srgb: bool) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let expected = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        if rgba.len() != expected {
            return None;
        }
        Some(Self {
            width,
            height,
            rgba,
            srgb,
        })
    }

    /// Generates a procedural RGBA8 checkerboard texture (handy for UV/material verification).
    #[must_use]
    pub fn checkerboard(size: u32, cells: u32, a: [u8; 4], b: [u8; 4], srgb: bool) -> Self {
        let dim = size.clamp(2, 2048);
        let cell = (dim / cells.max(1)).max(1);
        let mut rgba = Vec::with_capacity((dim as usize) * (dim as usize) * 4);
        for y in 0..dim {
            for x in 0..dim {
                let c = if ((x / cell) ^ (y / cell)) & 1 == 0 {
                    a
                } else {
                    b
                };
                rgba.extend_from_slice(&c);
            }
        }
        Self {
            width: dim,
            height: dim,
            rgba,
            srgb,
        }
    }
}

/// Physically based glTF 2.0 Metallic-Roughness material descriptor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PbrMaterial {
    /// Linear base color RGBA multiplier (default `[0.8, 0.8, 0.8, 1.0]`).
    pub base_color: [f32; 4],
    /// Metallic factor in `[0.0, 1.0]` (`0.0` = dielectric, `1.0` = conductor/metal).
    pub metallic: f32,
    /// Perceptual roughness in `[0.04, 1.0]` (`0.04` = mirror-smooth, `1.0` = matte).
    pub roughness: f32,
    /// Linear emissive RGB radiance factor (`[0.0, 0.0, 0.0]` by default).
    pub emissive: [f32; 3],
    /// Tangent-space normal map strength (default `1.0`).
    pub normal_scale: f32,
    /// Ambient occlusion texture strength in `[0.0, 1.0]` (default `1.0`).
    pub occlusion_strength: f32,
    /// Optional sRGB base-color texture.
    pub base_color_tex: Option<PbrTextureId>,
    /// Optional linear metallic-roughness texture (glTF convention: `G` = roughness, `B` = metallic).
    pub metallic_roughness_tex: Option<PbrTextureId>,
    /// Optional linear tangent-space normal map (`RG` = XY, `B` = Z).
    pub normal_tex: Option<PbrTextureId>,
    /// Optional linear ambient occlusion texture (`R` channel).
    pub occlusion_tex: Option<PbrTextureId>,
    /// Optional sRGB emissive texture.
    pub emissive_tex: Option<PbrTextureId>,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            base_color: [0.8, 0.8, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0, 0.0, 0.0],
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            base_color_tex: None,
            metallic_roughness_tex: None,
            normal_tex: None,
            occlusion_tex: None,
            emissive_tex: None,
        }
    }
}

impl PbrMaterial {
    /// Constructs a metallic-roughness material from linear `base_color`, `metallic`, and
    /// `roughness`.
    #[must_use]
    pub fn metallic_roughness(base_color: [f32; 4], metallic: f32, roughness: f32) -> Self {
        Self {
            base_color,
            metallic,
            roughness,
            ..Self::default()
        }
        .sanitized()
    }

    /// Clamps every scalar parameter into a finite, physically valid range.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let c = |v: f32, lo: f32, hi: f32, fb: f32| {
            if v.is_finite() { v.clamp(lo, hi) } else { fb }
        };
        Self {
            base_color: [
                c(self.base_color[0], 0.0, 1.0, 0.8),
                c(self.base_color[1], 0.0, 1.0, 0.8),
                c(self.base_color[2], 0.0, 1.0, 0.8),
                c(self.base_color[3], 0.0, 1.0, 1.0),
            ],
            metallic: c(self.metallic, 0.0, 1.0, 0.0),
            roughness: c(self.roughness, 0.04, 1.0, 0.5),
            emissive: [
                c(self.emissive[0], 0.0, 1000.0, 0.0),
                c(self.emissive[1], 0.0, 1000.0, 0.0),
                c(self.emissive[2], 0.0, 1000.0, 0.0),
            ],
            normal_scale: c(self.normal_scale, 0.0, 4.0, 1.0),
            occlusion_strength: c(self.occlusion_strength, 0.0, 1.0, 1.0),
            ..self
        }
    }

    pub(crate) fn to_gpu_uniform(self) -> PbrMaterialUniform {
        let s = self.sanitized();
        let mut flags = 0u32;
        if s.normal_tex.is_some() {
            flags |= 1 << 0;
        }
        if s.base_color_tex.is_some() {
            flags |= 1 << 1;
        }
        if s.metallic_roughness_tex.is_some() {
            flags |= 1 << 2;
        }
        if s.occlusion_tex.is_some() {
            flags |= 1 << 3;
        }
        if s.emissive_tex.is_some() {
            flags |= 1 << 4;
        }
        PbrMaterialUniform {
            base_color: s.base_color,
            emissive_and_normal_scale: [
                s.emissive[0],
                s.emissive[1],
                s.emissive[2],
                s.normal_scale,
            ],
            factors: [s.metallic, s.roughness, s.occlusion_strength, 0.0],
            flags: [flags, 0, 0, 0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, Default, PartialEq)]
pub(crate) struct PbrMaterialUniform {
    base_color: [f32; 4],
    emissive_and_normal_scale: [f32; 4],
    factors: [f32; 4],
    flags: [u32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_sanitizes_hostile_values_and_texture_validates_bytes() {
        let m = PbrMaterial::metallic_roughness([f32::NAN, -1.0, 2.0, 1.0], 5.0, -0.5);
        assert_eq!(m.base_color, [0.8, 0.0, 1.0, 1.0]);
        assert_eq!(m.metallic, 1.0);
        assert_eq!(m.roughness, 0.04);

        assert!(PbrTexture::new(0, 4, vec![], true).is_none());
        assert!(PbrTexture::new(2, 2, vec![0; 12], true).is_none());
        assert!(PbrTexture::new(2, 2, vec![255; 16], true).is_some());
    }
}
