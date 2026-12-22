//! Exercise the production edge compaction kernels without executing unverified draws.
//! A serial filter over the input is the oracle for counts and indirect arguments.

use super::*;
use std::time::Duration;
use wgpu::BufferUsages as Usage;

use crate::test_gpu as support;

#[allow(clippy::print_stderr)]
fn edge_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = support::adapter(wgpu::PowerPreference::LowPower)?;
    if adapter.get_info().backend == wgpu::Backend::Gl
        || !adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        || adapter.limits().max_storage_buffers_per_shader_stage < 4
    {
        assert!(
            std::env::var_os("ILETKI_REQUIRE_GPU_CULL").is_none(),
            "edge scan requires compute and four storage buffers"
        );
        eprintln!("Skipping GPU edge tests on {:?}", adapter.get_info());
        return None;
    }
    Some(support::device(
        &adapter,
        &wgpu::DeviceDescriptor {
            label: Some("edge scan readback"),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        },
    ))
}

fn edge_buffers(
    device: &wgpu::Device,
    pipelines: &GpuCullPipelines,
    uniforms: &CullViewUniforms,
    items: &[ChunkCullItem],
    packed: &[u32],
) -> (wgpu::BindGroup, wgpu::Buffer, wgpu::Buffer) {
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("edge scan fixture"),
            contents,
            usage,
        })
    };
    let output = buffer(
        bytemuck::cast_slice(packed),
        Usage::STORAGE | Usage::COPY_SRC,
    );
    let counts = buffer(
        bytemuck::cast_slice(&vec![0u32; uniforms.bucket_count as usize]),
        Usage::STORAGE | Usage::COPY_SRC,
    );
    let bind = make_group0_bg(
        device,
        &pipelines.group0_layout,
        &buffer(bytemuck::bytes_of(uniforms), Usage::UNIFORM),
        &buffer(
            bytemuck::bytes_of(&ChunkTransformGpu::default()),
            Usage::STORAGE,
        ),
        &buffer(bytemuck::cast_slice(items), Usage::STORAGE),
        &counts,
        &output,
    );
    (bind, output, counts)
}

// DX12 WARP crashed in cull_phase2 before the scan ran. Exercise the real producer
// with no edge groups, a partial edge prefix, and edges up to the final partial group.
#[test]
fn phase2_writes_visibility_masks_only_for_edge_groups() {
    let Some((device, queue)) = edge_device() else {
        return;
    };
    let pipelines = GpuCullPipelines::new(&device, None);
    let depth = device.create_texture_with_data(
        &queue,
        &wgpu::TextureDescriptor {
            label: Some("phase 2 constant Hi-Z"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::bytes_of(&0.5f32),
    );
    let hiz = create_hiz_sample_bind_group(
        &device,
        &pipelines.hiz_layout,
        &depth.create_view(&Default::default()),
        "phase 2 test Hi-Z",
    );
    const N: u32 = 18 * 64 + 1;
    const CANARY: u32 = 0xdead_beef;
    const PASSED_FS_AND_DRAWN_P1: u32 = 4 | 2;
    for edges in [0, 65, N] {
        let groups = edges.div_ceil(64);
        let layout = compute_cull_out_layout(N, 1, edges, 0, 0, 0, 0).unwrap();
        let mut uniforms = CullViewUniforms {
            active_w: 1,
            active_h: 1,
            item_count: N,
            bucket_count: 1,
            edge_wg_count: groups,
            edge_vertex_scale: crate::wide_edges::VERTEX_SCALE,
            out_edge_meta_off: layout.edge_meta_off,
            ..CullViewUniforms::zeroed()
        };
        for (i, column) in uniforms.view_proj.iter_mut().enumerate() {
            column[i] = 1.0;
        }
        // Extra words make even a stray mask write by the last face-only group observable.
        let meta = layout.edge_meta_off as usize;
        let mut packed = vec![CANARY; meta + N.div_ceil(64) as usize * 4];
        packed[..N as usize].fill(PASSED_FS_AND_DRAWN_P1);
        let mut expected = packed.clone();
        for group in 0..groups as usize {
            let start = meta + group * 4 + 1;
            expected[start..start + 2].fill(0);
        }
        let mut items = Vec::new();
        for i in 0..N as usize {
            let visible = i % 5 != 2;
            let z = if visible { 0.75 } else { 0.25 };
            let edged = i < edges as usize;
            items.push(ChunkCullItem {
                local_min: [-0.1, -0.1, z],
                local_max: [0.1, 0.1, z],
                flags: FLAG_TRUSTED | FLAG_HAS_FACES | if edged { FLAG_HAS_EDGES } else { 0 },
                edge_count: if edged { 2 } else { 0 },
                ..Default::default()
            });
            // Visible for the next frame, or the reason it was culled.
            expected[i] = if visible { 1 } else { CULL_VIS_CULLED_HIZ };
            if visible && edged {
                expected[meta + (i / 64) * 4 + 1 + (i % 64) / 32] |= 1 << (i % 32);
            }
        }
        let (bind, output, _) = edge_buffers(&device, &pipelines, &uniforms, &items, &packed);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipelines.phase2_pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.set_bind_group(1, &hiz, &[]);
            pass.dispatch_workgroups(N.div_ceil(64), 1, 1);
        }
        queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        wgpu::util::DownloadBuffer::read_buffer(&device, &queue, &output.slice(..), move |r| {
            tx.send(r).unwrap()
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(60)),
            })
            .unwrap();
        let data = rx.try_recv().unwrap().unwrap();
        let words: &[u32] = bytemuck::cast_slice(&data);
        assert_eq!(words.len(), expected.len());
        for (i, (actual, want)) in words.iter().zip(expected).enumerate() {
            assert_eq!(*actual, want, "edges={edges}, word={i}");
        }
    }
}

#[test]
fn segmented_edge_draws_match_serial_filter_across_word_workgroup_and_block_boundaries() {
    let Some((device, queue)) = edge_device() else {
        return;
    };
    let pipelines = GpuCullPipelines::new(&device, None);
    // The first bucket is repeated, others have individual indexed draws. Include
    // shared boundary groups, a completely hidden bucket and a run spanning 3 blocks.
    for lengths in [&[600, 600][..], &[31, 1, 32, 63, 65, 32_991, 7]] {
        for sparse in [false, true] {
            let n: u32 = lengths.iter().sum();
            let buckets = lengths.len() as u32;
            let groups = n.div_ceil(64);
            let blocks = groups.div_ceil(256);
            let repeated = lengths[0];
            let draws = 1 + n - repeated;
            let layout = compute_cull_out_layout(n, buckets, n, 0, 0, repeated, draws).unwrap();
            let uniforms = CullViewUniforms {
                item_count: n,
                bucket_count: buckets,
                edge_wg_count: groups,
                edge_vertex_scale: crate::wide_edges::VERTEX_SCALE,
                wide_edge_repeated_count: 1,
                out_indexed_off: layout.indexed_off,
                out_repeated_off: layout.repeated_off,
                out_edge_ranges_off: layout.edge_ranges_off,
                out_edge_meta_off: layout.edge_meta_off,
                ..CullViewUniforms::zeroed()
            };
            let mut items = Vec::new();
            let mut packed = vec![0u32; layout.total_bytes as usize / 4];
            let mut expected_counts = vec![0u32; lengths.len()];
            let mut expected_args = vec![[0u32; 5]; draws as usize];
            let mut instances = vec![0u32; repeated as usize];
            let meta = layout.edge_meta_off as usize;
            for group in 0..groups as usize {
                packed[meta + group * 4] = u32::MAX;
            }
            for (b, &len) in lengths.iter().enumerate() {
                let start = items.len() as u32;
                let end = start + len;
                let range = layout.edge_ranges_off as usize + 4 * b;
                packed[range..range + 2].copy_from_slice(&[start, end]);
                for w in start / 64 + 1..(end - 1) / 64 {
                    packed[meta + w as usize * 4] = b as u32;
                }
                let base = if b == 0 { 0 } else { 1 + start - repeated };
                for i in start..end {
                    items.push(ChunkCullItem {
                        chunk_index: i + 1,
                        flags: FLAG_HAS_EDGES | if b == 0 { FLAG_EDGE_REPEATED } else { 0 },
                        edge_bucket: b as u32,
                        edge_count: 2,
                        edge_first: 2 * i,
                        hidden_edge_base: base,
                        ..Default::default()
                    });
                    if sparse && (b == 1 || i % 7 < 3 || (i / 64) % 13 == 5) {
                        continue;
                    }
                    let word = meta + (i / 64) as usize * 4 + 1 + ((i % 64) / 32) as usize;
                    packed[word] |= 1 << (i % 32);
                    let rank = expected_counts[b];
                    expected_counts[b] += 1;
                    if b == 0 {
                        instances[rank as usize] = i + 1;
                        expected_args[0] = [6, rank + 1, 0, 0, 0];
                    } else {
                        expected_args[(base + rank) as usize] = [6, 1, 6 * i, 0, 0];
                    }
                }
            }
            let (bind, output, counts) =
                edge_buffers(&device, &pipelines, &uniforms, &items, &packed);
            let read = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("edge scan arguments"),
                size: output.size() + counts.size(),
                usage: Usage::COPY_DST | Usage::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &bind, &[]);
                pass.set_pipeline(&pipelines.phase2_edge_block_scan_pipeline);
                pass.dispatch_workgroups(blocks, 1, 1);
                if blocks > 1 {
                    pass.set_pipeline(&pipelines.phase2_edge_block_carry_pipeline);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                pass.set_pipeline(&pipelines.phase2_edge_finalize_pipeline);
                pass.dispatch_workgroups(buckets.div_ceil(64), 1, 1);
                pass.set_pipeline(&pipelines.phase2_edge_scatter_pipeline);
                pass.dispatch_workgroups(groups, 1, 1);
                pass.set_pipeline(&pipelines.phase2_finalize_pipeline);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&output, 0, &read, 0, output.size());
            enc.copy_buffer_to_buffer(&counts, 0, &read, output.size(), counts.size());
            let submission = queue.submit([enc.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..)
                .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: Some(Duration::from_secs(60)),
                })
                .unwrap();
            rx.try_recv().unwrap().unwrap();
            let mapped = read.slice(..).get_mapped_range().unwrap();
            let words: &[u32] = bytemuck::cast_slice(&mapped);
            let case = format!("{lengths:?}, sparse={sparse}");
            assert_eq!(
                &words[packed.len()..],
                expected_counts,
                "{case}: bucket counts"
            );
            let offset = layout.repeated_off as usize;
            assert_eq!(
                &words[offset..offset + instances.len()],
                instances,
                "{case}: repeated instances"
            );
            for (slot, expected) in expected_args.iter().enumerate() {
                let offset = layout.indexed_off as usize + slot * 5;
                assert_eq!(
                    &words[offset..offset + 5],
                    expected,
                    "{case}: indexed draw {slot}"
                );
            }
        }
    }
}
