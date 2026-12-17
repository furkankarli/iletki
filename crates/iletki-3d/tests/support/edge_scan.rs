//! Exercise the production edge compaction kernels without executing unverified draws.
//! A serial filter over the input is the oracle for counts and indirect arguments.

use super::*;
use std::time::Duration;
use wgpu::BufferUsages as Usage;

use crate::test_gpu as support;

#[test]
fn segmented_edge_draws_match_serial_filter_across_word_workgroup_and_block_boundaries() {
    let Some(adapter) = support::adapter(wgpu::PowerPreference::LowPower) else {
        return;
    };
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
        return;
    }
    let (device, queue) = support::device(
        &adapter,
        &wgpu::DeviceDescriptor {
            label: Some("edge scan readback"),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        },
    );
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
                edge_vertex_scale: 2,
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
            let buffer = |contents: &[u8], usage| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("edge scan fixture"),
                    contents,
                    usage,
                })
            };
            let output = buffer(
                bytemuck::cast_slice(&packed),
                Usage::STORAGE | Usage::COPY_SRC,
            );
            let counts = buffer(
                bytemuck::cast_slice(&vec![0u32; lengths.len()]),
                Usage::STORAGE | Usage::COPY_SRC,
            );
            let bind = make_group0_bg(
                &device,
                &pipelines.group0_layout,
                &buffer(bytemuck::bytes_of(&uniforms), Usage::UNIFORM),
                &buffer(
                    bytemuck::bytes_of(&ChunkTransformGpu::default()),
                    Usage::STORAGE,
                ),
                &buffer(bytemuck::cast_slice(&items), Usage::STORAGE),
                &counts,
                &output,
            );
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
