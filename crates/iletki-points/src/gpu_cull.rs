//! Order-preserving GPU octree-leaf culling, LOD budgeting and indirect draws for
//! [`crate::PointCloud3DLayer`].
//!
//! Every uploaded leaf owns one fixed `DrawIndirectArgs` slot in its original draw order (chunk
//! index, then octree leaf order). The compute passes only change `instance_count`, so a frame
//! draws exactly the primitives of the CPU path in exactly the same order. That keeps pixels,
//! Eye-Dome Lighting and alpha-blended splat edges unchanged, with no prefix sum or scatter.
//!
//! The path needs compute shaders, storage buffers and [`wgpu::Features::INDIRECT_FIRST_INSTANCE`]
//! (leaf start offsets travel in `first_instance`) on a non-GL backend. OpenGL / WebGL2, and
//! WebGPU devices created without `indirect-first-instance`, keep the CPU path.

use crate::octree::OctreeLeaf;
use bytemuck::{Pod, Zeroable};
use iletki_core::Bounds3;
use iletki_wgpu::cull::{
    CULL_COMMON_WGSL, DRAW_INDIRECT_STRIDE, DrawIndirectArgs, dispatch_grid_2d,
    supports_compute_cull,
};
use iletki_wgpu::wgpu;
use std::num::NonZeroU64;

/// Storage buffers bound by the cull passes (leaves, chunks, args, scratch, totals).
const STORAGE_BINDINGS: u32 = 5;
const WORKGROUP: u32 = 64;
const REDUCE_THREADS: u32 = 256;
/// Below this many leaves the CPU loop is cheaper than three compute dispatches.
pub(crate) const MIN_GPU_LEAVES: usize = 32;
/// `ChunkView::flags` bit: the chunk is drawn in this view.
pub(crate) const CHUNK_DRAWN: u32 = 1;

/// One octree leaf in chunk-local `f32` bounds that conservatively contain the `f64` bounds.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LeafGpu {
    bmin: [f32; 3],
    start: u32,
    bmax: [f32; 3],
    count: u32,
    chunk: u32,
    _pad: [u32; 3],
}

/// Per-view chunk record: camera-relative origin and draw flags.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub(crate) struct ChunkView {
    pub(crate) offset_rel: [f32; 3],
    pub(crate) flags: u32,
}

/// Per-view cull uniforms (mirrors `CullParams` in `points_cull.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub(crate) struct CullParams {
    pub(crate) view_proj: [[f32; 4]; 4],
    pub(crate) clip_planes: [[f32; 4]; 6],
    pub(crate) ndc_margin: [f32; 2],
    pub(crate) leaf_count: u32,
    pub(crate) clip_count: u32,
    pub(crate) dispatch_x_threads: u32,
    pub(crate) lod_budget: u32,
    pub(crate) vertex_count: u32,
    pub(crate) _pad1: u32,
}

/// Rounds `v` toward `-inf` (`down`) or `+inf` so the `f32` value bounds the `f64` one.
fn f32_bound(v: f64, down: bool) -> f32 {
    let f = v as f32;
    let widened = f64::from(f);
    if down && widened > v {
        f.next_down()
    } else if !down && widened < v {
        f.next_up()
    } else {
        f
    }
}

/// Returns whether `device` can run the GPU leaf-cull path.
#[must_use]
pub(crate) fn supports(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    supports_compute_cull(device, STORAGE_BINDINGS)
        // `reduce_lod` runs one 256-thread workgroup (the WebGPU default maximum).
        && limits.max_compute_invocations_per_workgroup >= REDUCE_THREADS
        && limits.max_compute_workgroup_size_x >= REDUCE_THREADS
        && device
            .features()
            .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE)
}

/// Compute pipelines shared by every view of a layer.
pub(crate) struct CullPipelines {
    layout: wgpu::BindGroupLayout,
    cull: wgpu::ComputePipeline,
    reduce: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
    max_wg_x: u32,
    supports_indirect_count: bool,
}

impl CullPipelines {
    pub(crate) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-points cull layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<CullParams>() as u64),
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, false),
                storage(5, false),
            ],
        });
        let src = format!(
            "{CULL_COMMON_WGSL}\n{}",
            include_str!("shaders/points_cull.wgsl")
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-points cull shader"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-points cull pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache,
            })
        };
        Self {
            cull: make("cull_leaves"),
            reduce: make("reduce_lod"),
            apply: make("apply_lod"),
            layout,
            max_wg_x: device.limits().max_compute_workgroups_per_dimension,
            supports_indirect_count: device
                .features()
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
        }
    }

    pub(crate) const fn max_wg_x(&self) -> u32 {
        self.max_wg_x
    }

    pub(crate) const fn supports_indirect_count(&self) -> bool {
        self.supports_indirect_count
    }
}

/// One chunk's leaf range inside the layer-wide leaf table.
#[derive(Clone, Copy)]
pub(crate) struct ChunkLeaves {
    pub(crate) chunk_index: usize,
    pub(crate) dense_index: u32,
    pub(crate) base: u32,
    pub(crate) count: u32,
}

/// Layer-wide leaf table in draw order, rebuilt when chunks are uploaded or removed.
pub(crate) struct LeafTable {
    buf: wgpu::Buffer,
    counts_buf: wgpu::Buffer,
    pub(crate) chunks: Vec<ChunkLeaves>,
    pub(crate) leaf_count: u32,
    pub(crate) generation: u64,
}

impl LeafTable {
    pub(crate) const fn counts_buf(&self) -> &wgpu::Buffer {
        &self.counts_buf
    }

    /// Builds the table from `(chunk_index, leaves)` in draw order; `None` if it would be empty or
    /// overflow `u32` indices.
    pub(crate) fn build<'a>(
        device: &wgpu::Device,
        chunks: impl Iterator<Item = (usize, &'a [OctreeLeaf])>,
        generation: u64,
    ) -> Option<Self> {
        let mut gpu: Vec<LeafGpu> = Vec::new();
        let mut table = Vec::new();
        let mut counts: Vec<u32> = Vec::new();
        for (chunk_index, leaves) in chunks {
            let dense = u32::try_from(table.len()).ok()?;
            let base = u32::try_from(gpu.len()).ok()?;
            for leaf in leaves {
                let Bounds3 { min, max } = leaf.local_bounds;
                gpu.push(LeafGpu {
                    bmin: [
                        f32_bound(min.x, true),
                        f32_bound(min.y, true),
                        f32_bound(min.z, true),
                    ],
                    start: leaf.start,
                    bmax: [
                        f32_bound(max.x, false),
                        f32_bound(max.y, false),
                        f32_bound(max.z, false),
                    ],
                    count: leaf.count,
                    chunk: dense,
                    _pad: [0; 3],
                });
            }
            let count = u32::try_from(leaves.len()).ok()?;
            table.push(ChunkLeaves {
                chunk_index,
                dense_index: dense,
                base,
                count,
            });
            counts.push(count);
        }
        let leaf_count = u32::try_from(gpu.len()).ok().filter(|&n| n > 0)?;
        // Larger tables than the device can bind stay on the CPU path instead of failing.
        let limits = device.limits();
        let bytes = u64::try_from(size_of_val(gpu.as_slice())).ok()?;
        if bytes > limits.max_storage_buffer_binding_size || bytes > limits.max_buffer_size {
            return None;
        }
        let buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("iletki-points leaf table"),
                contents: bytemuck::cast_slice(&gpu),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        let counts_buf = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("iletki-points leaf draw counts"),
                contents: bytemuck::cast_slice(&counts),
                usage: wgpu::BufferUsages::INDIRECT,
            },
        );
        Some(Self {
            buf,
            counts_buf,
            chunks: table,
            leaf_count,
            generation,
        })
    }
}

/// Chunk drawn by the GPU path: its uniform slot and indirect slot range.
pub(crate) struct GpuDraw {
    pub(crate) chunk_index: usize,
    pub(crate) dense_index: u32,
    pub(crate) uniform_slot: usize,
    pub(crate) leaf_base: u32,
    pub(crate) leaf_count: u32,
}

/// Per-view GPU cull buffers and bind group.
pub(crate) struct ViewCull {
    params_buf: wgpu::Buffer,
    chunk_buf: wgpu::Buffer,
    args_buf: wgpu::Buffer,
    // Owned so the LOD scratch and totals live as long as the bind group that uses them.
    _scratch_buf: wgpu::Buffer,
    _totals_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    leaf_capacity: u32,
    chunk_capacity: u32,
    table_generation: u64,
    leaf_count: u32,
    dispatch: (u32, u32),
    lod: bool,
}

impl ViewCull {
    fn create(
        device: &wgpu::Device,
        pipelines: &CullPipelines,
        table: &LeafTable,
        leaf_capacity: u32,
        chunk_capacity: u32,
    ) -> Self {
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let leaves = u64::from(leaf_capacity);
        let params_buf = buffer(
            "iletki-points cull params",
            size_of::<CullParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let chunk_buf = buffer(
            "iletki-points cull chunks",
            u64::from(chunk_capacity) * size_of::<ChunkView>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let args_buf = buffer(
            "iletki-points indirect args",
            leaves * DRAW_INDIRECT_STRIDE,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        );
        let scratch_buf = buffer(
            "iletki-points lod scratch",
            leaves * 8,
            wgpu::BufferUsages::STORAGE,
        );
        let totals_buf = buffer("iletki-points lod totals", 16, wgpu::BufferUsages::STORAGE);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iletki-points cull bind group"),
            layout: &pipelines.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: table.buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: chunk_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: args_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scratch_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: totals_buf.as_entire_binding(),
                },
            ],
        });
        Self {
            params_buf,
            chunk_buf,
            args_buf,
            _scratch_buf: scratch_buf,
            _totals_buf: totals_buf,
            bind_group,
            leaf_capacity,
            chunk_capacity,
            table_generation: table.generation,
            leaf_count: 0,
            dispatch: (1, 1),
            lod: false,
        }
    }

    /// Reuses `slot` when it fits `table`, otherwise reallocates it.
    pub(crate) fn ensure<'a>(
        slot: &'a mut Option<Self>,
        device: &wgpu::Device,
        pipelines: &CullPipelines,
        table: &LeafTable,
    ) -> &'a mut Self {
        let chunks = u32::try_from(table.chunks.len()).unwrap_or(u32::MAX);
        let fits = slot.as_ref().is_some_and(|v| {
            v.table_generation == table.generation
                && v.leaf_capacity >= table.leaf_count
                && v.chunk_capacity >= chunks
        });
        if !fits {
            *slot = None;
        }
        slot.get_or_insert_with(|| {
            Self::create(device, pipelines, table, table.leaf_count, chunks.max(1))
        })
    }

    /// Uploads this frame's chunk records and cull parameters.
    pub(crate) fn update(
        &mut self,
        queue: &wgpu::Queue,
        pipelines: &CullPipelines,
        chunks: &[ChunkView],
        mut params: CullParams,
    ) {
        let (wg_x, wg_y, threads_x) =
            dispatch_grid_2d(params.leaf_count, WORKGROUP, pipelines.max_wg_x());
        params.dispatch_x_threads = threads_x;
        self.dispatch = (wg_x, wg_y);
        self.leaf_count = params.leaf_count;
        self.lod = params.lod_budget > 0;
        queue.write_buffer(&self.chunk_buf, 0, bytemuck::cast_slice(chunks));
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
    }

    /// Records the cull (and, with a budget, LOD) compute passes.
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder, pipelines: &CullPipelines) {
        if self.leaf_count == 0 {
            return;
        }
        let gpu_timer = crate::trace::PassTimer::new("iletki-points leaf cull");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("iletki-points leaf cull"),
            timestamp_writes: gpu_timer.compute_writes(),
        });
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&pipelines.cull);
        pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
        if self.lod {
            pass.set_pipeline(&pipelines.reduce);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&pipelines.apply);
            pass.dispatch_workgroups(self.dispatch.0, self.dispatch.1, 1);
        }
    }

    pub(crate) const fn args(&self) -> &wgpu::Buffer {
        &self.args_buf
    }
}

/// Size of one indirect record, re-exported for draw offsets.
pub(crate) const ARGS_STRIDE: u64 = DRAW_INDIRECT_STRIDE;

const _: () = assert!(size_of::<DrawIndirectArgs>() as u64 == DRAW_INDIRECT_STRIDE);
const _: () = assert!(size_of::<LeafGpu>() == 48);
const _: () = assert!(size_of::<CullParams>() == 192);
const _: () = assert!(size_of::<ChunkView>() == 16);

#[cfg(test)]
mod tests {
    use super::f32_bound;

    #[test]
    fn f32_bounds_contain_the_f64_value() {
        for v in [0.1_f64, -0.1, 661_858.123_456_789, -1e-30, 3.0, 1e20] {
            assert!(f64::from(f32_bound(v, true)) <= v);
            assert!(f64::from(f32_bound(v, false)) >= v);
        }
    }
}
