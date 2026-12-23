//! Shared 64 MB `u16`-indexed PBR geometry mega-pages with separate position, shading, object-slot,
//! and optional per-vertex pick streams.

use crate::packing::{PbrPackedBlock, PbrShadeAttrsGpu};
use iletki_core::Bounds3;
use iletki_wgpu::cull::ClusterInfo;
use iletki_wgpu::wgpu;
use iletki_wgpu::wgpu::util::DeviceExt;
use std::sync::Arc;

/// Upper bound on vertices per mega-page (`1.5M * 20 B = 30 MB` shade stream, `18 MB` pos stream,
/// `6 MB` slot stream — well inside WebGPU's 128 MB default buffer limit and 64 MB page target).
const MAX_PAGE_VERTICES: usize = 1_572_864;
/// Upper bound on `u16` indices per mega-page (`16M * 2 B = 32 MB`).
const MAX_PAGE_INDICES: usize = 16_777_216;
/// Lower bound on page vertices and indices, so one full `u16`-indexed block always fits.
const MIN_PAGE_ELEMS: usize = 65_536;
// `usize::clamp` requires `min <= max`; enforce it at compile time.
const _: () = assert!(MIN_PAGE_ELEMS <= MAX_PAGE_VERTICES && MIN_PAGE_ELEMS <= MAX_PAGE_INDICES);

/// Immutable GPU mega-page storing multiple packed PBR blocks with `u16` indices and `base_vertex`.
pub(crate) struct PbrGeometryPage {
    /// Creation order, which sorts draws the same way on every run (an address would not).
    id: u64,
    positions: wgpu::Buffer,
    shade: wgpu::Buffer,
    slots: Option<wgpu::Buffer>,
    picks: Option<wgpu::Buffer>,
    indices: wgpu::Buffer,
    flat: bool,
}

impl PbrGeometryPage {
    #[inline]
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub(crate) fn positions(&self) -> &wgpu::Buffer {
        &self.positions
    }

    #[inline]
    pub(crate) fn shade(&self) -> &wgpu::Buffer {
        &self.shade
    }

    #[inline]
    pub(crate) fn slots(&self) -> Option<&wgpu::Buffer> {
        self.slots.as_ref()
    }

    #[inline]
    pub(crate) fn picks(&self) -> Option<&wgpu::Buffer> {
        self.picks.as_ref()
    }

    #[inline]
    pub(crate) fn indices(&self) -> &wgpu::Buffer {
        &self.indices
    }

    #[inline]
    pub(crate) const fn is_flat(&self) -> bool {
        self.flat
    }
}

/// One mesh's uploaded geometry slice inside a [`PbrGeometryPage`] (one per `<= 16,384`-tri block).
#[derive(Clone)]
pub(crate) struct PbrBlockRef {
    pub(crate) page: Arc<PbrGeometryPage>,
    pub(crate) base_vertex: i32,
    pub(crate) first_index: u32,
    pub(crate) index_count: u32,
    pub(crate) bounds: Bounds3,
    pub(crate) clusters: Box<[ClusterInfo]>,
}

/// Staging key separating flat vs smooth pages and uniform-pick vs varying-pick pages.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PageKey {
    flat: bool,
    has_varying_picks: bool,
}

struct PendingPlacement {
    mesh_index: usize,
    block_slot: usize,
    base_vertex: i32,
    first_index: u32,
    index_count: u32,
    bounds: Bounds3,
    clusters: Box<[ClusterInfo]>,
}

struct OpenPage {
    key: PageKey,
    positions: Vec<[f32; 3]>,
    shade: Vec<PbrShadeAttrsGpu>,
    slots: Vec<u32>,
    picks: Vec<[u32; 2]>,
    indices: Vec<u16>,
    placements: Vec<PendingPlacement>,
}

impl OpenPage {
    fn new(key: PageKey) -> Self {
        Self {
            key,
            positions: Vec::new(),
            shade: Vec::new(),
            slots: Vec::new(),
            picks: Vec::new(),
            indices: Vec::new(),
            placements: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    fn can_fit(
        &self,
        vert_count: usize,
        idx_count: usize,
        max_verts: usize,
        max_idxs: usize,
    ) -> bool {
        if self.is_empty() {
            return true;
        }
        self.positions.len().saturating_add(vert_count) <= max_verts
            && self.indices.len().saturating_add(idx_count) <= max_idxs
    }

    fn flush(
        &mut self,
        device: &wgpu::Device,
        use_storage: bool,
        out: &mut Vec<(usize, usize, PbrBlockRef)>,
    ) {
        if self.is_empty() {
            return;
        }
        let positions = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iletki-pbr page positions"),
            contents: bytemuck::cast_slice(&self.positions),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let shade = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iletki-pbr page shade"),
            contents: bytemuck::cast_slice(&self.shade),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let slots = use_storage.then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-pbr page object slots"),
                contents: bytemuck::cast_slice(&self.slots),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        let picks = self.key.has_varying_picks.then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-pbr page varying picks"),
                contents: bytemuck::cast_slice(&self.picks),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iletki-pbr page u16 indices"),
            contents: bytemuck::cast_slice(&self.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let page = Arc::new(PbrGeometryPage {
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            positions,
            shade,
            slots,
            picks,
            indices,
            flat: self.key.flat,
        });
        for p in self.placements.drain(..) {
            out.push((
                p.mesh_index,
                p.block_slot,
                PbrBlockRef {
                    page: Arc::clone(&page),
                    base_vertex: p.base_vertex,
                    first_index: p.first_index,
                    index_count: p.index_count,
                    bounds: p.bounds,
                    clusters: p.clusters,
                },
            ));
        }
        self.positions.clear();
        self.shade.clear();
        self.slots.clear();
        self.picks.clear();
        self.indices.clear();
    }
}

/// Batching mega-page builder packing multiple meshes/blocks into shared GPU buffers during
/// `prepare()`.
pub(crate) struct PbrPageBatcher {
    use_storage: bool,
    max_verts: usize,
    max_idxs: usize,
    open: [OpenPage; 4],
    completed: Vec<(usize, usize, PbrBlockRef)>,
}

impl PbrPageBatcher {
    pub(crate) fn new(device: &wgpu::Device, use_storage: bool) -> Self {
        let max_buf = device.limits().max_buffer_size as usize;
        // Largest per-vertex stream is `shade` (20 bytes); keep well under device max_buffer_size.
        let max_verts = (max_buf / size_of::<PbrShadeAttrsGpu>().max(1))
            .clamp(MIN_PAGE_ELEMS, MAX_PAGE_VERTICES);
        let max_idxs = (max_buf / size_of::<u16>()).clamp(MIN_PAGE_ELEMS, MAX_PAGE_INDICES);
        Self {
            use_storage,
            max_verts,
            max_idxs,
            open: [
                OpenPage::new(PageKey {
                    flat: false,
                    has_varying_picks: false,
                }),
                OpenPage::new(PageKey {
                    flat: true,
                    has_varying_picks: false,
                }),
                OpenPage::new(PageKey {
                    flat: false,
                    has_varying_picks: true,
                }),
                OpenPage::new(PageKey {
                    flat: true,
                    has_varying_picks: true,
                }),
            ],
            completed: Vec::new(),
        }
    }

    pub(crate) fn push_block(
        &mut self,
        device: &wgpu::Device,
        mesh_index: usize,
        block_slot: usize,
        block: PbrPackedBlock,
    ) {
        let has_varying_picks = !block.picks.is_empty();
        let idx = usize::from(block.flat) + usize::from(has_varying_picks) * 2;
        let Some(open) = self.open.get_mut(idx) else {
            return;
        };
        if !open.can_fit(
            block.positions.len(),
            block.indices.len(),
            self.max_verts,
            self.max_idxs,
        ) {
            open.flush(device, self.use_storage, &mut self.completed);
        }

        let base_vertex = i32::try_from(open.positions.len()).unwrap_or(0);
        let first_index = u32::try_from(open.indices.len()).unwrap_or(0);
        let index_count = u32::try_from(block.indices.len()).unwrap_or(0);

        let mut block_bounds = Bounds3::EMPTY;
        for c in &block.clusters {
            if !c.bounds.is_empty() {
                block_bounds.include(c.bounds.min);
                block_bounds.include(c.bounds.max);
            }
        }

        open.positions.extend_from_slice(&block.positions);
        open.shade.extend_from_slice(&block.shade);
        if self.use_storage {
            let slot_u32 = u32::try_from(mesh_index).unwrap_or(0);
            open.slots.resize(open.positions.len(), slot_u32);
        }
        if has_varying_picks {
            open.picks.extend_from_slice(&block.picks);
        }
        open.indices.extend_from_slice(&block.indices);

        open.placements.push(PendingPlacement {
            mesh_index,
            block_slot,
            base_vertex,
            first_index,
            index_count,
            bounds: block_bounds,
            clusters: block.clusters.into_boxed_slice(),
        });
    }

    pub(crate) fn finish(mut self, device: &wgpu::Device) -> Vec<(usize, usize, PbrBlockRef)> {
        for open in &mut self.open {
            open.flush(device, self.use_storage, &mut self.completed);
        }
        self.completed
    }
}
