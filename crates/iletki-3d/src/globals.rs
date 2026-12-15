//! Scene-wide `@group(3)` bindings of [`crate::Scene3DLayer`]: the lighting uniform and the
//! palette texture used by palette-indexed chunks.
//!
//! Only colour pipelines bind `@group(3)`. Updating the lighting or a palette entry writes a
//! uniform or a few texels; vertex buffers are never touched.

use crate::lighting::{LightingGpu, SceneLighting, StudioIblConfig};
use iletki_wgpu::{STUDIO_IBL_WGSL, TONEMAP_WGSL, wgpu};
use std::ops::Range;
use std::sync::LazyLock;

/// Palette texture row width; rows grow in powers of two.
const PALETTE_ROW: u32 = 1024;

/// `mesh3d.wgsl` with the bound scene globals and uniform-driven lighting.
pub(crate) const MESH3D_WITH_GLOBALS: &str = concat!(
    include_str!("shaders/scene_globals.wgsl"),
    "\n",
    include_str!("shaders/mesh3d.wgsl")
);
/// `mesh3d.wgsl` with fixed lighting and no palette (pipelines without `@group(3)`).
const MESH3D_WITH_STUB_RAW: &str = concat!(
    include_str!("shaders/scene_globals_stub.wgsl"),
    "\n",
    include_str!("shaders/mesh3d.wgsl")
);
const MATERIAL3D_RAW: &str = include_str!("shaders/material3d.wgsl");

const CUSTOM_MESH_BRANCH: &str = "    if (iletki_lighting_is_custom()) {\n        return shade_mesh_custom(pos_rel, normal, color, is_front);\n    }\n";
const CUSTOM_MESH_FN_START: &str = "\nfn shade_mesh_custom(";
const CUSTOM_MESH_FN_END: &str = "\n@fragment\nfn fs_lit(";

const CUSTOM_MAT_BRANCH_START: &str = "    if (iletki_lighting_is_custom()) {\n";
const CUSTOM_MAT_BRANCH_END: &str = "    }\n    let n_raw = normalize(normal);";
const CUSTOM_MAT_FN_START: &str = "\n// Host-configured lighting";

fn strip_custom_mesh_lighting(src: &str) -> String {
    let normalized = src.replace('\r', "");
    let without_branch = normalized.replacen(CUSTOM_MESH_BRANCH, "", 1);
    if let Some((head, tail)) = without_branch.split_once(CUSTOM_MESH_FN_START)
        && let Some((_, rest)) = tail.split_once(CUSTOM_MESH_FN_END)
    {
        let mut out = String::with_capacity(head.len() + CUSTOM_MESH_FN_END.len() + rest.len());
        out.push_str(head);
        out.push_str(CUSTOM_MESH_FN_END);
        out.push_str(rest);
        return out;
    }
    without_branch
}

fn strip_custom_material_lighting(src: &str) -> String {
    let normalized = src.replace('\r', "");
    let without_branch = if let Some((head, tail)) = normalized.split_once(CUSTOM_MAT_BRANCH_START)
        && let Some((_, rest)) = tail.split_once(CUSTOM_MAT_BRANCH_END)
    {
        format!("{head}    let n_raw = normalize(normal);{rest}")
    } else {
        normalized
    };
    if let Some((head, _)) = without_branch.split_once(CUSTOM_MAT_FN_START) {
        head.to_string()
    } else {
        without_branch
    }
}

static MESH3D_WITH_GLOBALS_CUSTOM: LazyLock<String> =
    LazyLock::new(|| format!("{TONEMAP_WGSL}\n{STUDIO_IBL_WGSL}\n{MESH3D_WITH_GLOBALS}"));

static MESH3D_WITH_GLOBALS_FIXED: LazyLock<String> = LazyLock::new(|| {
    strip_custom_mesh_lighting(&MESH3D_WITH_GLOBALS.replace(
        "    return scene_lighting.params.x != 0u;",
        "    return false;",
    ))
    .replace(
        "    return scene_lighting.ibl_modes.x != 0u;",
        "    return false;",
    )
});

static MESH3D_WITH_STUB_FIXED: LazyLock<String> =
    LazyLock::new(|| strip_custom_mesh_lighting(MESH3D_WITH_STUB_RAW));

static MATERIAL3D_FIXED: LazyLock<String> =
    LazyLock::new(|| strip_custom_material_lighting(MATERIAL3D_RAW));

/// `mesh3d.wgsl` with the bound scene globals (colour pipelines that bind `@group(3)`).
///
/// With `custom_lighting == false` the lighting test is the literal `false` and the custom
/// `shade_mesh_custom` / IBL / tone-mapping functions are omitted so drivers compile the minimal
/// original fixed shading code without reading the lighting uniform.
pub(crate) fn mesh3d_with_globals(custom_lighting: bool) -> &'static str {
    if custom_lighting {
        MESH3D_WITH_GLOBALS_CUSTOM.as_str()
    } else {
        MESH3D_WITH_GLOBALS_FIXED.as_str()
    }
}

/// `material3d.wgsl` matching `custom_lighting`: omits custom lighting / IBL code when `false`.
pub(crate) fn material3d_wgsl(custom_lighting: bool) -> &'static str {
    if custom_lighting {
        MATERIAL3D_RAW
    } else {
        MATERIAL3D_FIXED.as_str()
    }
}

/// `mesh3d.wgsl` with fixed lighting and no palette (pipelines without `@group(3)`).
pub(crate) fn mesh3d_with_stub() -> &'static str {
    MESH3D_WITH_STUB_FIXED.as_str()
}

/// CPU copy of the palette, used for GPU uploads and translucency routing.
#[derive(Default)]
pub(crate) struct ScenePalette {
    colors: Vec<[u8; 4]>,
    dirty: Option<Range<usize>>,
    /// Bumped on every change (translucency of palette chunks is re-evaluated against it).
    revision: u64,
}

impl ScenePalette {
    pub(crate) fn len(&self) -> usize {
        self.colors.len()
    }

    pub(crate) fn get(&self, index: u32) -> Option<[u8; 4]> {
        self.colors.get(index as usize).copied()
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns whether any entry in `used` has alpha below `255`. Out-of-range indices draw
    /// opaque grey, so they are not translucent.
    pub(crate) fn any_translucent(&self, used: &[u32]) -> bool {
        used.iter()
            .any(|&i| self.colors.get(i as usize).is_some_and(|c| c[3] < 255))
    }

    fn mark(&mut self, range: Range<usize>) {
        self.dirty = Some(match self.dirty.take() {
            Some(d) => d.start.min(range.start)..d.end.max(range.end),
            None => range,
        });
        self.revision = self.revision.wrapping_add(1);
    }

    pub(crate) fn set_all(&mut self, colors: &[[u8; 4]], max_len: usize) {
        let n = colors.len().min(max_len);
        self.colors.clear();
        self.colors
            .extend_from_slice(colors.get(..n).unwrap_or_default());
        self.mark(0..n.max(1));
    }

    pub(crate) fn set_one(&mut self, index: u32, color: [u8; 4]) -> bool {
        let i = index as usize;
        match self.colors.get_mut(i) {
            Some(slot) if *slot == color => true,
            Some(slot) => {
                *slot = color;
                self.mark(i..i + 1);
                true
            }
            None => false,
        }
    }
}

/// GPU side of the scene globals for one device (shared palette + layout).
pub(crate) struct SceneGlobalsGpu {
    pub(crate) layout: wgpu::BindGroupLayout,
    lighting_buf: wgpu::Buffer,
    palette_tex: wgpu::Texture,
    /// Allocated `[width, height]` of the palette texture.
    palette_dims: [u32; 2],
    palette_len: u32,
    palette_gen: u64,
    bind_group: wgpu::BindGroup,
    uploaded_lighting: Option<LightingGpu>,
}

/// Per-viewport `@group(3)` binding with an isolated 128 B lighting uniform sharing the scene's
/// palette texture, preventing multi-viewport clobbering in a single command encoder.
pub(crate) struct ViewGlobalsGpu {
    lighting_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    palette_gen: u64,
    uploaded_lighting: Option<LightingGpu>,
    lighting: SceneLighting,
}

impl ViewGlobalsGpu {
    pub(crate) fn new(device: &wgpu::Device, globals: &SceneGlobalsGpu) -> Self {
        let lighting_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d view lighting"),
            size: size_of::<LightingGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = SceneGlobalsGpu::create_bind_group(
            device,
            &globals.layout,
            &lighting_buf,
            &globals.palette_tex,
        );
        Self {
            lighting_buf,
            bind_group,
            palette_gen: globals.palette_gen,
            uploaded_lighting: None,
            lighting: SceneLighting::DEFAULT,
        }
    }

    pub(crate) fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        globals: &SceneGlobalsGpu,
        lighting: &SceneLighting,
        ibl: Option<&StudioIblConfig>,
    ) -> bool {
        let mut rebound = false;
        if self.palette_gen != globals.palette_gen {
            self.bind_group = SceneGlobalsGpu::create_bind_group(
                device,
                &globals.layout,
                &self.lighting_buf,
                &globals.palette_tex,
            );
            self.palette_gen = globals.palette_gen;
            rebound = true;
        }
        let gpu = LightingGpu::new(lighting, ibl, globals.palette_len, globals.palette_dims[0]);
        if self.uploaded_lighting != Some(gpu) {
            queue.write_buffer(&self.lighting_buf, 0, bytemuck::bytes_of(&gpu));
            self.uploaded_lighting = Some(gpu);
        }
        self.lighting = *lighting;
        rebound
    }

    pub(crate) fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub(crate) const fn lighting(&self) -> &SceneLighting {
        &self.lighting
    }
}

fn palette_dims(device: &wgpu::Device, len: usize) -> [u32; 2] {
    let max_dim = device.limits().max_texture_dimension_2d.max(1);
    let width = PALETTE_ROW.min(max_dim);
    let rows = u32::try_from(len.div_ceil(width as usize)).unwrap_or(u32::MAX);
    [width, rows.max(1).next_power_of_two().min(max_dim)]
}

impl SceneGlobalsGpu {
    pub(crate) fn bind_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-3d scene globals layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            size_of::<LightingGpu>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        })
    }

    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let layout = Self::bind_layout(device);
        let lighting_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d scene lighting"),
            size: size_of::<LightingGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dims = palette_dims(device, 1);
        let palette_tex = Self::create_palette(device, dims);
        let bind_group = Self::create_bind_group(device, &layout, &lighting_buf, &palette_tex);
        Self {
            layout,
            lighting_buf,
            palette_tex,
            palette_dims: dims,
            palette_len: 0,
            palette_gen: 1,
            bind_group,
            uploaded_lighting: None,
        }
    }

    fn create_palette(device: &wgpu::Device, dims: [u32; 2]) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iletki-3d scene palette"),
            size: wgpu::Extent3d {
                width: dims[0],
                height: dims[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        lighting_buf: &wgpu::Buffer,
        palette_tex: &wgpu::Texture,
    ) -> wgpu::BindGroup {
        let view = palette_tex.create_view(&wgpu::TextureViewDescriptor::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iletki-3d scene globals"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lighting_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        })
    }

    pub(crate) fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// Uploads changed lighting and palette entries. Returns `true` if the bind group changed.
    pub(crate) fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lighting: &SceneLighting,
        ibl: Option<&StudioIblConfig>,
        palette: &mut ScenePalette,
    ) -> bool {
        let mut rebound = false;
        let needed = palette_dims(device, palette.len());
        if needed[0] != self.palette_dims[0] || needed[1] > self.palette_dims[1] {
            self.palette_tex = Self::create_palette(device, needed);
            self.palette_dims = needed;
            self.palette_gen = self.palette_gen.wrapping_add(1);
            self.bind_group = Self::create_bind_group(
                device,
                &self.layout,
                &self.lighting_buf,
                &self.palette_tex,
            );
            palette.dirty = Some(0..palette.len());
            rebound = true;
        }
        let width = self.palette_dims[0] as usize;
        let capacity = width.saturating_mul(self.palette_dims[1] as usize);
        if let Some(range) = palette.dirty.take() {
            let end = range.end.min(palette.len()).min(capacity);
            let mut row = range.start / width.max(1);
            while width > 0 && row * width < end {
                let start = (row * width).max(range.start);
                let stop = ((row + 1) * width).min(end);
                if let Some(texels) = palette.colors.get(start..stop)
                    && !texels.is_empty()
                {
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &self.palette_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: u32::try_from(start - row * width).unwrap_or(0),
                                y: u32::try_from(row).unwrap_or(0),
                                z: 0,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        bytemuck::cast_slice(texels),
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(
                                u32::try_from(texels.len() * 4).unwrap_or(u32::MAX),
                            ),
                            rows_per_image: None,
                        },
                        wgpu::Extent3d {
                            width: u32::try_from(texels.len()).unwrap_or(0),
                            height: 1,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                row += 1;
            }
        }
        let len = u32::try_from(palette.len().min(capacity)).unwrap_or(u32::MAX);
        self.palette_len = len;
        let gpu = LightingGpu::new(lighting, ibl, len, self.palette_dims[0]);
        if self.uploaded_lighting != Some(gpu) {
            queue.write_buffer(&self.lighting_buf, 0, bytemuck::bytes_of(&gpu));
            self.uploaded_lighting = Some(gpu);
        }
        rebound
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_lighting_shader_never_reads_the_lighting_uniform() {
        let fixed = mesh3d_with_globals(false);
        assert!(MESH3D_WITH_GLOBALS.contains("    return scene_lighting.params.x != 0u;"));
        assert!(!fixed.contains("scene_lighting.params.x != 0u"));
        assert!(!fixed.contains("shade_mesh_custom"));
        assert!(fixed.contains("fn iletki_light_view_dir("));
        assert!(!mesh3d_with_stub().contains("shade_mesh_custom"));
        let custom = mesh3d_with_globals(true);
        assert!(custom.contains("scene_lighting.params.x != 0u"));
        assert!(custom.contains("fn shade_mesh_custom("));

        // Regression: Windows CRLF checkouts must strip custom lighting/IBL identically.
        let crlf_mesh = MESH3D_WITH_GLOBALS.replace('\r', "").replace('\n', "\r\n");
        let stripped_mesh = strip_custom_mesh_lighting(&crlf_mesh);
        assert!(!stripped_mesh.contains("shade_mesh_custom"));
        assert!(!stripped_mesh.contains("iletki_ibl_multi_scatter"));
        let crlf_mat = MATERIAL3D_RAW.replace('\r', "").replace('\n', "\r\n");
        let stripped_mat = strip_custom_material_lighting(&crlf_mat);
        assert!(!stripped_mat.contains("iletki_shade_studio_ibl"));
        assert!(!stripped_mat.contains("iletki_lighting_is_custom"));
    }

    #[test]
    fn palette_tracks_dirty_ranges_and_translucency() {
        let mut p = ScenePalette::default();
        p.set_all(&[[1, 2, 3, 255], [4, 5, 6, 128]], 16);
        assert_eq!(p.len(), 2);
        assert!(p.any_translucent(&[1]));
        assert!(!p.any_translucent(&[0, 7]));
        let rev = p.revision();
        p.dirty = None;
        assert!(p.set_one(0, [9, 9, 9, 255]));
        assert_eq!(p.dirty, Some(0..1));
        assert!(p.revision() != rev);
        assert!(!p.set_one(5, [0; 4]), "out-of-range entries are rejected");
        p.set_all(&[[0; 4]; 32], 8);
        assert_eq!(p.len(), 8, "palette length is capped");
    }
}
