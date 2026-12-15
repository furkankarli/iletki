//! Shader variants for antialiased section cuts.

use iletki_wgpu::PrepareCtx;
use iletki_wgpu::wgpu;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SectionAa {
    Sampled,
    Raster,
}

impl SectionAa {
    pub(crate) fn for_viewport<W>(ctx: &PrepareCtx<'_, W>) -> Option<Self> {
        ctx.supports_section_antialiasing().then(|| {
            if ctx
                .device
                .features()
                .contains(wgpu::Features::CLIP_DISTANCES)
            {
                Self::Raster
            } else {
                Self::Sampled
            }
        })
    }

    pub(crate) fn shader_source(self, base: &str, sampled: &str, raster: &str) -> String {
        match self {
            Self::Sampled => format!(
                "{base}\n{}\n{sampled}",
                include_str!("shaders/sampled_section.wgsl")
            ),
            Self::Raster => format!(
                "enable clip_distances;\n{base}\n{}\n{raster}",
                include_str!("shaders/raster_section.wgsl")
            ),
        }
    }

    pub(crate) fn shader(
        self,
        device: &wgpu::Device,
        base: &str,
        sampled: &str,
        raster: &str,
    ) -> wgpu::ShaderModule {
        let source = self.shader_source(base, sampled, raster);
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-3d antialiased section shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    }
}

/// The plane-count expression every clip test and clip-distance function reads.
const CLIP_PLANE_COUNT: &str = "min(iletki_camera.clip_plane_count, 6u)";

/// `src` with every clip test reading zero planes: the module of a pipeline variant for chunks
/// that sections never cut ([`crate::ChunkOptions::clipped`]). Built only when such chunks are
/// drawn with clip planes active, so default modules never change.
pub(crate) fn unclipped_wgsl(src: &str) -> String {
    src.replace(CLIP_PLANE_COUNT, "0u")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unclipped_modules_read_no_planes() {
        // The pattern must stay in sync with the clip test it disables.
        assert!(iletki_wgpu::CAMERA_WGSL.contains(CLIP_PLANE_COUNT));
        let out = unclipped_wgsl(iletki_wgpu::CAMERA_WGSL);
        assert!(!out.contains("clip_plane_count, 6u"));
        assert!(out.contains("let count = 0u;"));
    }
}
