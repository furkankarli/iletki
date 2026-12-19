//! Clean-room glTF 2.0 and binary GLB 2.0 loader with `f64` node hierarchy transforms and
//! Metallic-Roughness PBR material extraction.

use crate::json::{JsonValue, parse_json};
use crate::types::{
    ImportedMaterial, ImportedMesh, ImportedScene, IoError, MAX_IMPORT_INDICES,
    MAX_IMPORT_VERTICES, read_u32_le,
};
use crate::{par, solid};
use iletki_core::{Bounds3, Mat4, Quat, Vec3, Vec4};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"
const MAX_NODE_DEPTH: usize = 64;

const COMP_U8: u32 = 5121;
const COMP_U16: u32 = 5123;
const COMP_U32: u32 = 5125;
const COMP_F32: u32 = 5126;

/// Loads a binary `.glb` (glTF 2.0) byte slice into an `f64`-anchored [`ImportedScene`].
///
/// Invalid strides, misaligned accessors and out-of-range indices are errors. A non-finite
/// vertex is excluded from the bounds but stays in the mesh at the world origin; see the crate
/// README for the full sanitization table.
pub fn load_glb_bytes(bytes: &[u8]) -> Result<ImportedScene, IoError> {
    if bytes.len() < 12 {
        return Err(IoError::UnexpectedEof);
    }
    let magic = read_u32_le(bytes, 0)?;
    if magic != GLB_MAGIC {
        return Err(IoError::InvalidHeader("expected glTF magic in GLB"));
    }
    let version = read_u32_le(bytes, 4)?;
    if version != 2 {
        return Err(IoError::Unsupported("only glTF 2.0 is supported"));
    }
    let declared_len = read_u32_le(bytes, 8)? as usize;
    if declared_len > bytes.len() || declared_len < 12 {
        return Err(IoError::UnexpectedEof);
    }

    let mut pos = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;

    while pos + 8 <= declared_len {
        let chunk_len = read_u32_le(bytes, pos)? as usize;
        let chunk_type = read_u32_le(bytes, pos + 4)?;
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(chunk_len)
            .ok_or(IoError::UnexpectedEof)?;
        if data_end > declared_len {
            return Err(IoError::UnexpectedEof);
        }
        let slice = bytes
            .get(data_start..data_end)
            .ok_or(IoError::UnexpectedEof)?;
        match chunk_type {
            CHUNK_JSON if json_chunk.is_none() => json_chunk = Some(slice),
            CHUNK_BIN if bin_chunk.is_none() => bin_chunk = Some(slice),
            _ => {}
        }
        pos = data_end;
    }

    let json_bytes = json_chunk.ok_or(IoError::InvalidHeader("GLB missing JSON chunk"))?;
    load_gltf_bytes(json_bytes, bin_chunk.unwrap_or(&[]))
}

/// Loads a glTF 2.0 JSON document paired with its primary binary buffer slice into an
/// `f64`-anchored [`ImportedScene`].
pub fn load_gltf_bytes(json_bytes: &[u8], bin_buffer: &[u8]) -> Result<ImportedScene, IoError> {
    let root = parse_json(json_bytes)?;
    let materials = parse_materials(&root);
    let views = parse_buffer_views(&root);
    let accessors = parse_accessors(&root);
    let json_meshes = root.get("meshes").and_then(JsonValue::as_array);
    let json_nodes = root.get("nodes").and_then(JsonValue::as_array);

    let mut out_meshes = Vec::new();
    let mut total_verts = 0usize;
    let mut total_indices = 0usize;

    let mut visit_ctx = VisitCtx {
        bin: bin_buffer,
        views: &views,
        accessors: &accessors,
        json_meshes: json_meshes.unwrap_or(&[]),
        json_nodes: json_nodes.unwrap_or(&[]),
        out_meshes: &mut out_meshes,
        total_verts: &mut total_verts,
        total_indices: &mut total_indices,
    };

    if let Some(nodes) = json_nodes
        && !nodes.is_empty()
    {
        let root_indices: Vec<usize> =
            if let Some(scenes) = root.get("scenes").and_then(JsonValue::as_array) {
                let active = root.get("scene").and_then(JsonValue::as_usize).unwrap_or(0);
                scenes
                    .get(active)
                    .and_then(|s| s.get("nodes"))
                    .and_then(JsonValue::as_array)
                    .map(|arr| arr.iter().filter_map(JsonValue::as_usize).collect())
                    .unwrap_or_default()
            } else {
                (0..nodes.len()).collect()
            };
        for root_idx in root_indices {
            visit_node(&mut visit_ctx, root_idx, Mat4::IDENTITY, 0)?;
        }
    } else if let Some(meshes) = json_meshes {
        for mesh_idx in 0..meshes.len() {
            emit_mesh(&mut visit_ctx, mesh_idx, "", Mat4::IDENTITY)?;
        }
    }

    // Materials marked `doubleSided` are meant to show their back faces: never cull them.
    solid::mark_closed_solids(&mut out_meshes, |m| {
        m.material_index
            .and_then(|i| materials.get(i))
            .is_none_or(|mat| !mat.double_sided)
    });

    Ok(ImportedScene {
        meshes: out_meshes,
        materials,
    })
}

struct BufferView {
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

struct Accessor {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: u32,
    count: usize,
    kind: &'static str,
}

fn parse_buffer_views(root: &JsonValue) -> Vec<BufferView> {
    let Some(arr) = root.get("bufferViews").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .map(|v| BufferView {
            byte_offset: v
                .get("byteOffset")
                .and_then(JsonValue::as_usize)
                .unwrap_or(0),
            byte_length: v
                .get("byteLength")
                .and_then(JsonValue::as_usize)
                .unwrap_or(0),
            byte_stride: v.get("byteStride").and_then(JsonValue::as_usize),
        })
        .collect()
}

fn parse_accessors(root: &JsonValue) -> Vec<Accessor> {
    let Some(arr) = root.get("accessors").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .map(|a| {
            let kind = match a.get("type").and_then(JsonValue::as_str).unwrap_or("") {
                "SCALAR" => "SCALAR",
                "VEC2" => "VEC2",
                "VEC3" => "VEC3",
                "VEC4" => "VEC4",
                _ => "",
            };
            Accessor {
                buffer_view: a.get("bufferView").and_then(JsonValue::as_usize),
                byte_offset: a
                    .get("byteOffset")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0),
                component_type: a
                    .get("componentType")
                    .and_then(JsonValue::as_u32)
                    .unwrap_or(0),
                count: a.get("count").and_then(JsonValue::as_usize).unwrap_or(0),
                kind,
            }
        })
        .collect()
}

fn parse_materials(root: &JsonValue) -> Vec<ImportedMaterial> {
    let Some(arr) = root.get("materials").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .map(|m| {
            let mut mat = ImportedMaterial {
                name: m
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                double_sided: m
                    .get("doubleSided")
                    .and_then(JsonValue::as_bool)
                    // glTF 2.0 default (5.19): single-sided.
                    .unwrap_or(false),
                ..ImportedMaterial::default()
            };
            if let Some(pbr) = m.get("pbrMetallicRoughness") {
                if let Some(bc) = pbr.get("baseColorFactor").and_then(JsonValue::as_array)
                    && bc.len() == 4
                {
                    mat.base_color = [
                        bc.first().and_then(JsonValue::as_f64).unwrap_or(1.0) as f32,
                        bc.get(1).and_then(JsonValue::as_f64).unwrap_or(1.0) as f32,
                        bc.get(2).and_then(JsonValue::as_f64).unwrap_or(1.0) as f32,
                        bc.get(3).and_then(JsonValue::as_f64).unwrap_or(1.0) as f32,
                    ];
                }
                if let Some(met) = pbr.get("metallicFactor").and_then(JsonValue::as_f64) {
                    mat.metallic = (met as f32).clamp(0.0, 1.0);
                }
                if let Some(rough) = pbr.get("roughnessFactor").and_then(JsonValue::as_f64) {
                    mat.roughness = (rough as f32).clamp(0.04, 1.0);
                }
            }
            if let Some(em) = m.get("emissiveFactor").and_then(JsonValue::as_array)
                && em.len() == 3
            {
                mat.emissive = [
                    em.first().and_then(JsonValue::as_f64).unwrap_or(0.0) as f32,
                    em.get(1).and_then(JsonValue::as_f64).unwrap_or(0.0) as f32,
                    em.get(2).and_then(JsonValue::as_f64).unwrap_or(0.0) as f32,
                ];
            }
            mat
        })
        .collect()
}

struct VisitCtx<'a> {
    bin: &'a [u8],
    views: &'a [BufferView],
    accessors: &'a [Accessor],
    json_meshes: &'a [JsonValue],
    json_nodes: &'a [JsonValue],
    out_meshes: &'a mut Vec<ImportedMesh>,
    total_verts: &'a mut usize,
    total_indices: &'a mut usize,
}

fn node_local_matrix(node: &JsonValue) -> Mat4 {
    if let Some(mat_arr) = node.get("matrix").and_then(JsonValue::as_array)
        && mat_arr.len() == 16
    {
        let col = |c: usize| -> Vec4 {
            let entry = |r: usize| {
                mat_arr
                    .get(c * 4 + r)
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(if c == r { 1.0 } else { 0.0 })
            };
            Vec4::new(entry(0), entry(1), entry(2), entry(3))
        };
        return Mat4::from_cols(col(0), col(1), col(2), col(3));
    }

    let t = node
        .get("translation")
        .and_then(JsonValue::as_array)
        .filter(|a| a.len() == 3)
        .map_or(Vec3::ZERO, |a| {
            Vec3::new(
                a.first().and_then(JsonValue::as_f64).unwrap_or(0.0),
                a.get(1).and_then(JsonValue::as_f64).unwrap_or(0.0),
                a.get(2).and_then(JsonValue::as_f64).unwrap_or(0.0),
            )
        });
    let r = node
        .get("rotation")
        .and_then(JsonValue::as_array)
        .filter(|a| a.len() == 4)
        .map_or(Quat::IDENTITY, |a| {
            Quat {
                x: a.first().and_then(JsonValue::as_f64).unwrap_or(0.0),
                y: a.get(1).and_then(JsonValue::as_f64).unwrap_or(0.0),
                z: a.get(2).and_then(JsonValue::as_f64).unwrap_or(0.0),
                w: a.get(3).and_then(JsonValue::as_f64).unwrap_or(1.0),
            }
            .normalized()
        });
    let s = node
        .get("scale")
        .and_then(JsonValue::as_array)
        .filter(|a| a.len() == 3)
        .map_or(Vec3::new(1.0, 1.0, 1.0), |a| {
            Vec3::new(
                a.first().and_then(JsonValue::as_f64).unwrap_or(1.0),
                a.get(1).and_then(JsonValue::as_f64).unwrap_or(1.0),
                a.get(2).and_then(JsonValue::as_f64).unwrap_or(1.0),
            )
        });

    let rx = r.rotate(Vec3::new(s.x, 0.0, 0.0));
    let ry = r.rotate(Vec3::new(0.0, s.y, 0.0));
    let rz = r.rotate(Vec3::new(0.0, 0.0, s.z));
    Mat4::from_cols(
        Vec4::new(rx.x, rx.y, rx.z, 0.0),
        Vec4::new(ry.x, ry.y, ry.z, 0.0),
        Vec4::new(rz.x, rz.y, rz.z, 0.0),
        Vec4::new(t.x, t.y, t.z, 1.0),
    )
}

fn visit_node(
    ctx: &mut VisitCtx<'_>,
    node_idx: usize,
    parent_xform: Mat4,
    depth: usize,
) -> Result<(), IoError> {
    if depth > MAX_NODE_DEPTH {
        return Err(IoError::LimitExceeded("glTF node hierarchy depth"));
    }
    let Some(node) = ctx.json_nodes.get(node_idx) else {
        return Ok(());
    };
    let world_xform = parent_xform.mul_mat4(node_local_matrix(node));
    let node_name = node.get("name").and_then(JsonValue::as_str).unwrap_or("");
    if let Some(mesh_idx) = node.get("mesh").and_then(JsonValue::as_usize) {
        emit_mesh(ctx, mesh_idx, node_name, world_xform)?;
    }
    if let Some(children) = node.get("children").and_then(JsonValue::as_array) {
        for child in children {
            if let Some(ci) = child.as_usize() {
                visit_node(ctx, ci, world_xform, depth + 1)?;
            }
        }
    }
    Ok(())
}

/// `m * (p, 1)` widened from `f32` via [`Mat4::mul_vec4`] (`w` is dropped).
#[inline]
fn transform_point(m: &Mat4, p: &[f32; 3]) -> Vec3 {
    let [x, y, z] = p.map(f64::from);
    let v = m.mul_vec4(Vec4::new(x, y, z, 1.0));
    Vec3::new(v.x, v.y, v.z)
}

/// Fails if a parallel worker did not finish its chunk.
fn all_done<R>(results: &[Option<R>]) -> Result<(), IoError> {
    if results.iter().all(Option::is_some) {
        Ok(())
    } else {
        Err(IoError::InvalidFormat("parallel decode did not complete"))
    }
}

/// Merges per-chunk bounds in chunk order. `min`/`max` always select one of their operands, so
/// an in-order merge of in-order chunk folds equals one sequential fold, bit for bit.
fn merge_bounds(parts: Vec<Option<Bounds3>>) -> Result<Bounds3, IoError> {
    all_done(&parts)?;
    Ok(parts
        .into_iter()
        .flatten()
        .fold(Bounds3::EMPTY, Bounds3::union))
}

/// Normal transform by the cofactor matrix of the upper-left 3x3 (handles non-uniform scaling),
/// computed once per primitive instead of once per normal.
struct NormalXform {
    r0: Vec3,
    r1: Vec3,
    r2: Vec3,
}

impl NormalXform {
    fn new(m: Mat4) -> Self {
        let c0 = Vec3::new(m.c0.x, m.c0.y, m.c0.z);
        let c1 = Vec3::new(m.c1.x, m.c1.y, m.c1.z);
        let c2 = Vec3::new(m.c2.x, m.c2.y, m.c2.z);
        Self {
            r0: c1.cross(c2),
            r1: c2.cross(c0),
            r2: c0.cross(c1),
        }
    }

    fn apply(&self, n: Vec3) -> Vec3 {
        (self.r0 * n.x + self.r1 * n.y + self.r2 * n.z)
            .normalized()
            .unwrap_or(Vec3::Z)
    }
}

#[inline]
fn f32x3(c: &[u8; 12]) -> [f32; 3] {
    let [a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3] = *c;
    [
        f32::from_le_bytes([a0, a1, a2, a3]),
        f32::from_le_bytes([b0, b1, b2, b3]),
        f32::from_le_bytes([c0, c1, c2, c3]),
    ]
}

#[inline]
fn f32x2(c: &[u8; 8]) -> [f32; 2] {
    let [a0, a1, a2, a3, b0, b1, b2, b3] = *c;
    [
        f32::from_le_bytes([a0, a1, a2, a3]),
        f32::from_le_bytes([b0, b1, b2, b3]),
    ]
}

/// Decodes `count` records of `N` bytes spaced `stride` apart.
///
/// Tightly packed data (`stride == N`, the common case) is validated once and decoded with
/// `as_chunks`; interleaved data validates each record. `accessor_slice` has already checked
/// that every record lies inside the buffer view.
fn read_records<const N: usize, T: Clone + Default + Send>(
    slice: &[u8],
    stride: usize,
    count: usize,
    decode: impl Fn(&[u8; N]) -> T + Sync,
) -> Result<Vec<T>, IoError> {
    if stride == N {
        let len = count.checked_mul(N).ok_or(IoError::UnexpectedEof)?;
        let records = slice
            .get(..len)
            .ok_or(IoError::UnexpectedEof)?
            .as_chunks::<N>()
            .0;
        if !par::PARALLEL || count <= par::CHUNK {
            // One pass straight into the output: no zero-fill before the writes.
            return Ok(records.iter().map(decode).collect());
        }
        // Zero-valued `T` (floats, integers and their arrays) gets a lazily zeroed allocation.
        let mut out = vec![T::default(); count];
        let done = par::chunks_mut(&mut out, |offset, chunk| {
            let src = records.get(offset..).unwrap_or_default();
            for (dst, rec) in chunk.iter_mut().zip(src) {
                *dst = decode(rec);
            }
        });
        return all_done(&done).map(|()| out);
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i.checked_mul(stride).ok_or(IoError::UnexpectedEof)?;
        let rec = slice
            .get(base..base.checked_add(N).ok_or(IoError::UnexpectedEof)?)
            .and_then(|r| r.as_array::<N>())
            .ok_or(IoError::UnexpectedEof)?;
        out.push(decode(rec));
    }
    Ok(out)
}

/// Resolves an accessor to its buffer-view bytes and element stride, validating stride,
/// component alignment and that every element lies inside the view.
fn accessor_slice<'a>(
    bin: &'a [u8],
    views: &[BufferView],
    acc: &Accessor,
    elem_bytes: usize,
    component_bytes: usize,
) -> Result<(&'a [u8], usize), IoError> {
    let bv_idx = acc
        .buffer_view
        .ok_or(IoError::InvalidFormat("accessor missing bufferView"))?;
    let bv = views
        .get(bv_idx)
        .ok_or(IoError::InvalidFormat("invalid bufferView index"))?;
    // glTF 2.0: byteStride is 4..=252 and an element never overlaps the next one.
    let stride = match bv.byte_stride {
        Some(s) if s < elem_bytes || s > 252 => {
            return Err(IoError::InvalidFormat("invalid glTF byteStride"));
        }
        Some(s) => s,
        None => elem_bytes,
    };
    let start = bv
        .byte_offset
        .checked_add(acc.byte_offset)
        .ok_or(IoError::UnexpectedEof)?;
    if !start.is_multiple_of(component_bytes.max(1))
        || !stride.is_multiple_of(component_bytes.max(1))
    {
        return Err(IoError::InvalidFormat("misaligned glTF accessor"));
    }
    let view_end = bv
        .byte_offset
        .checked_add(bv.byte_length)
        .ok_or(IoError::UnexpectedEof)?;
    if view_end > bin.len() || start > view_end {
        return Err(IoError::UnexpectedEof);
    }
    if acc.count > 0 {
        let last_end = acc
            .count
            .saturating_sub(1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(elem_bytes))
            .and_then(|n| n.checked_add(start))
            .ok_or(IoError::UnexpectedEof)?;
        if last_end > view_end {
            return Err(IoError::UnexpectedEof);
        }
    }
    let slice = bin.get(start..view_end).ok_or(IoError::UnexpectedEof)?;
    Ok((slice, stride))
}

fn read_vec3_f32(
    bin: &[u8],
    views: &[BufferView],
    acc: &Accessor,
) -> Result<Vec<[f32; 3]>, IoError> {
    if acc.component_type != COMP_F32 || acc.kind != "VEC3" {
        return Err(IoError::Unsupported("expected VEC3 f32 accessor"));
    }
    let (slice, stride) = accessor_slice(bin, views, acc, 12, 4)?;
    read_records::<12, _>(slice, stride, acc.count, f32x3)
}

fn read_vec2_f32(
    bin: &[u8],
    views: &[BufferView],
    acc: &Accessor,
) -> Result<Vec<[f32; 2]>, IoError> {
    if acc.component_type != COMP_F32 || acc.kind != "VEC2" {
        return Err(IoError::Unsupported("expected VEC2 f32 accessor"));
    }
    let (slice, stride) = accessor_slice(bin, views, acc, 8, 4)?;
    read_records::<8, _>(slice, stride, acc.count, f32x2)
}

fn read_indices(bin: &[u8], views: &[BufferView], acc: &Accessor) -> Result<Vec<u32>, IoError> {
    if acc.kind != "SCALAR" {
        return Err(IoError::InvalidFormat("index accessor must be SCALAR"));
    }
    match acc.component_type {
        COMP_U8 => {
            let (slice, stride) = accessor_slice(bin, views, acc, 1, 1)?;
            read_records::<1, _>(slice, stride, acc.count, |&[v]| u32::from(v))
        }
        COMP_U16 => {
            let (slice, stride) = accessor_slice(bin, views, acc, 2, 2)?;
            read_records::<2, _>(slice, stride, acc.count, |&b| {
                u32::from(u16::from_le_bytes(b))
            })
        }
        COMP_U32 => {
            let (slice, stride) = accessor_slice(bin, views, acc, 4, 4)?;
            read_records::<4, _>(slice, stride, acc.count, |&b| u32::from_le_bytes(b))
        }
        _ => Err(IoError::Unsupported(
            "unsupported glTF index component type",
        )),
    }
}

fn emit_mesh(
    ctx: &mut VisitCtx<'_>,
    mesh_idx: usize,
    node_name: &str,
    world_xform: Mat4,
) -> Result<(), IoError> {
    let Some(mesh_val) = ctx.json_meshes.get(mesh_idx) else {
        return Ok(());
    };
    let mesh_name = mesh_val
        .get("name")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(node_name);
    let Some(prims) = mesh_val.get("primitives").and_then(JsonValue::as_array) else {
        return Ok(());
    };

    for prim in prims {
        // Default glTF primitive mode is 4 (TRIANGLES). Skip lines/points cleanly.
        let mode = prim.get("mode").and_then(JsonValue::as_u32).unwrap_or(4);
        if mode != 4 {
            continue;
        }
        let Some(attrs) = prim.get("attributes") else {
            continue;
        };
        let Some(pos_acc_idx) = attrs.get("POSITION").and_then(JsonValue::as_usize) else {
            continue;
        };
        let pos_acc = ctx
            .accessors
            .get(pos_acc_idx)
            .ok_or(IoError::InvalidFormat("invalid POSITION accessor"))?;
        *ctx.total_verts = ctx.total_verts.saturating_add(pos_acc.count);
        if *ctx.total_verts > MAX_IMPORT_VERTICES {
            return Err(IoError::LimitExceeded("glTF vertex count"));
        }
        let mut raw_pos = read_vec3_f32(ctx.bin, ctx.views, pos_acc)?;
        let raw_norm = attrs
            .get("NORMAL")
            .and_then(JsonValue::as_usize)
            .and_then(|idx| ctx.accessors.get(idx))
            .map(|acc| read_vec3_f32(ctx.bin, ctx.views, acc))
            .transpose()?;
        let raw_uv = attrs
            .get("TEXCOORD_0")
            .and_then(JsonValue::as_usize)
            .and_then(|idx| ctx.accessors.get(idx))
            .map(|acc| read_vec2_f32(ctx.bin, ctx.views, acc))
            .transpose()?;

        let indices: Vec<u32> =
            if let Some(idx_acc_idx) = prim.get("indices").and_then(JsonValue::as_usize) {
                let acc = ctx
                    .accessors
                    .get(idx_acc_idx)
                    .ok_or(IoError::InvalidFormat("invalid indices accessor"))?;
                *ctx.total_indices = ctx.total_indices.saturating_add(acc.count);
                if *ctx.total_indices > MAX_IMPORT_INDICES {
                    return Err(IoError::LimitExceeded("glTF index count"));
                }
                let indices = read_indices(ctx.bin, ctx.views, acc)?;
                if indices.iter().any(|&i| i as usize >= raw_pos.len()) {
                    return Err(IoError::InvalidFormat("glTF index out of vertex range"));
                }
                indices
            } else {
                (0..raw_pos.len() as u32).collect()
            };

        // Transform vertices to f64 world coordinates, then re-anchor at the centroid. The
        // transform is deterministic, so it is recomputed in the second pass instead of storing
        // a full f64 copy; the copy is only kept when normals must be derived from it.
        let derive_normals = raw_norm.as_ref().is_none_or(|ns| ns.len() != raw_pos.len());
        let to_world = |p: &[f32; 3]| {
            let wp = transform_point(&world_xform, p);
            if wp.is_finite() { Some(wp) } else { None }
        };
        let mut world_pos = Vec::new();
        let world_bounds = if derive_normals {
            world_pos.reserve(raw_pos.len());
            let mut b = Bounds3::EMPTY;
            for p in &raw_pos {
                let wp = to_world(p);
                if let Some(wp) = wp {
                    b.include(wp);
                }
                world_pos.push(wp.unwrap_or(Vec3::ZERO));
            }
            b
        } else {
            merge_bounds(par::chunks_mut(&mut raw_pos, |_, chunk| {
                let mut b = Bounds3::EMPTY;
                for wp in chunk.iter().filter_map(to_world) {
                    b.include(wp);
                }
                b
            }))?
        };
        let origin = world_bounds.center().unwrap_or(Vec3::ZERO);
        // Rewrite the source positions in place: no second 12-byte-per-vertex allocation.
        let local_bounds = merge_bounds(par::chunks_mut(&mut raw_pos, |_, chunk| {
            let mut b = Bounds3::EMPTY;
            for p in chunk {
                let local = to_world(p).unwrap_or(Vec3::ZERO) - origin;
                b.include(local);
                *p = local.to_f32();
            }
            b
        }))?;
        let positions = raw_pos;

        let normals: Vec<[f32; 3]> = if let Some(mut ns) = raw_norm
            && ns.len() == positions.len()
        {
            let nx = NormalXform::new(world_xform);
            all_done(&par::chunks_mut(&mut ns, |_, chunk| {
                for n in chunk {
                    *n = nx
                        .apply(Vec3::new(f64::from(n[0]), f64::from(n[1]), f64::from(n[2])))
                        .to_f32();
                }
            }))?;
            ns
        } else {
            // Compute smooth vertex normals from transformed triangles when NORMAL is omitted.
            let mut accum = vec![Vec3::ZERO; positions.len()];
            let (tris, _) = indices.as_chunks::<3>();
            for &[a, b, c] in tris {
                if let (Some(&pa), Some(&pb), Some(&pc)) = (
                    world_pos.get(a as usize),
                    world_pos.get(b as usize),
                    world_pos.get(c as usize),
                ) {
                    let fnrm = (pb - pa).cross(pc - pa);
                    for idx in [a as usize, b as usize, c as usize] {
                        if let Some(dst) = accum.get_mut(idx) {
                            *dst += fnrm;
                        }
                    }
                }
            }
            accum
                .into_iter()
                .map(|v| v.normalized().unwrap_or(Vec3::Z).to_f32())
                .collect()
        };

        let uvs = raw_uv
            .filter(|u| u.len() == positions.len())
            .unwrap_or_default();
        let material_index = prim.get("material").and_then(JsonValue::as_usize);

        ctx.out_meshes.push(ImportedMesh {
            name: mesh_name.to_owned(),
            origin,
            positions,
            normals,
            uvs,
            colors: Vec::new(),
            indices,
            local_bounds,
            material_index,
            closed_solid: false,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_glb() -> Vec<u8> {
        // 1 triangle with UVs, u16 indices, node translation to UTM-scale (10000, 20000, 5),
        // and a metallic gold PBR material.
        let mut bin = Vec::new();
        // Positions: 3 * 12 = 36 bytes (offset 0)
        for p in [[0.0_f32, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]] {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        // UVs: 3 * 8 = 24 bytes (offset 36)
        for uv in [[0.0_f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
            for f in uv {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        // Indices u16: 3 * 2 = 6 bytes + 2 pad = 8 bytes (offset 60)
        for idx in [0u16, 1, 2] {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }

        let json_str = r#"{
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "gold_plate", "mesh": 0, "translation": [10000.0, 20000.0, 5.0]}],
            "materials": [{
                "name": "gold",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 0.78, 0.34, 1.0],
                    "metallicFactor": 1.0,
                    "roughnessFactor": 0.2
                }
            }],
            "meshes": [{
                "name": "tri_mesh",
                "primitives": [{
                    "attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                    "indices": 2,
                    "material": 0
                }]
            }],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 24},
                {"buffer": 0, "byteOffset": 60, "byteLength": 6}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
                {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ]
        }"#;
        let mut json_bytes = json_str.as_bytes().to_vec();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        glb.extend_from_slice(&bin);
        glb
    }

    #[test]
    fn closed_solid_detection_respects_double_sided_and_mirroring() {
        // Outward (CCW) tetrahedron shared by four meshes.
        let mut bin = Vec::new();
        for p in [
            [0.0_f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ] {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        for idx in [0_u16, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3] {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        let prim = |material: &str| {
            format!(
                r#"{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1{material}}}]}}"#
            )
        };
        let json = format!(
            r#"{{
            "asset": {{"version": "2.0"}},
            "scenes": [{{"nodes": [0, 1, 2, 3]}}],
            "nodes": [
                {{"mesh": 0}}, {{"mesh": 1}}, {{"mesh": 2}},
                {{"mesh": 1, "scale": [-1.0, 1.0, 1.0]}}
            ],
            "materials": [{{"doubleSided": true}}, {{"name": "default_single_sided"}}],
            "meshes": [{}, {}, {}],
            "bufferViews": [
                {{"buffer": 0, "byteOffset": 0, "byteLength": 48}},
                {{"buffer": 0, "byteOffset": 48, "byteLength": 24}}
            ],
            "accessors": [
                {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"}},
                {{"bufferView": 1, "componentType": 5123, "count": 12, "type": "SCALAR"}}
            ]
        }}"#,
            prim(r#", "material": 0"#),
            prim(r#", "material": 1"#),
            prim(""),
        );
        let scene = load_glb_bytes(&glb(&json, &bin)).unwrap();
        assert!(scene.materials[0].double_sided);
        assert!(
            !scene.materials[1].double_sided,
            "glTF default is single-sided"
        );
        let closed: Vec<bool> = scene.meshes.iter().map(|m| m.closed_solid).collect();
        // Double-sided material, single-sided material, no material, mirrored (inward) node.
        assert_eq!(closed, [false, true, true, false]);
    }

    /// Packs `json` and `bin` into a GLB container (4-byte padded chunks).
    fn glb(json: &str, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = json.as_bytes().to_vec();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let mut bin = bin.to_vec();
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&bin);
        out
    }

    fn one_mesh_json(
        attrs: &str,
        views: &str,
        accessors: &str,
        extra_prim: &str,
        matrix: &str,
    ) -> String {
        format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],
            "nodes":[{{"mesh":0{matrix}}}],
            "meshes":[{{"primitives":[{{"attributes":{{{attrs}}}{extra_prim}}}]}}],
            "bufferViews":[{views}],"accessors":[{accessors}]}}"#
        )
    }

    /// The pre-optimization algorithm, kept verbatim as the bit-exact reference.
    fn reference_mesh(m: Mat4, pos: &[[f32; 3]], norm: Option<&[[f32; 3]]>) -> ImportedMesh {
        let tp = |p: Vec3| {
            let v = m.mul_vec4(Vec4::new(p.x, p.y, p.z, 1.0));
            Vec3::new(v.x, v.y, v.z)
        };
        let tn = |n: Vec3| {
            let c0 = Vec3::new(m.c0.x, m.c0.y, m.c0.z);
            let c1 = Vec3::new(m.c1.x, m.c1.y, m.c1.z);
            let c2 = Vec3::new(m.c2.x, m.c2.y, m.c2.z);
            (c1.cross(c2) * n.x + c2.cross(c0) * n.y + c0.cross(c1) * n.z)
                .normalized()
                .unwrap_or(Vec3::Z)
        };
        let v64 = |p: &[f32; 3]| Vec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
        let mut world_pos = Vec::new();
        let mut world_bounds = Bounds3::EMPTY;
        for p in pos {
            let wp = tp(v64(p));
            if wp.is_finite() {
                world_bounds.include(wp);
                world_pos.push(wp);
            } else {
                world_pos.push(Vec3::ZERO);
            }
        }
        let origin = world_bounds.center().unwrap_or(Vec3::ZERO);
        let mut positions = Vec::new();
        let mut local_bounds = Bounds3::EMPTY;
        for wp in &world_pos {
            let local = *wp - origin;
            local_bounds.include(local);
            positions.push(local.to_f32());
        }
        let indices: Vec<u32> = (0..pos.len() as u32).collect();
        let normals = if let Some(ns) = norm {
            ns.iter().map(|n| tn(v64(n)).to_f32()).collect()
        } else {
            let mut accum = vec![Vec3::ZERO; positions.len()];
            for &[a, b, c] in indices.as_chunks::<3>().0 {
                let (a, b, c) = (a as usize, b as usize, c as usize);
                let f = (world_pos[b] - world_pos[a]).cross(world_pos[c] - world_pos[a]);
                for i in [a, b, c] {
                    accum[i] += f;
                }
            }
            accum
                .into_iter()
                .map(|v| v.normalized().unwrap_or(Vec3::Z).to_f32())
                .collect()
        };
        ImportedMesh {
            name: String::new(),
            origin,
            positions,
            normals,
            uvs: Vec::new(),
            colors: Vec::new(),
            indices,
            local_bounds,
            material_index: None,
            closed_solid: false,
        }
    }

    fn assert_bits(a: &ImportedMesh, b: &ImportedMesh) {
        let bits = |v: &[[f32; 3]]| {
            v.iter()
                .flat_map(|p| p.map(f32::to_bits))
                .collect::<Vec<_>>()
        };
        let b3 = |v: Vec3| [v.x, v.y, v.z].map(f64::to_bits);
        assert_eq!(b3(a.origin), b3(b.origin));
        assert_eq!(b3(a.local_bounds.min), b3(b.local_bounds.min));
        assert_eq!(b3(a.local_bounds.max), b3(b.local_bounds.max));
        assert_eq!(bits(&a.positions), bits(&b.positions));
        assert_eq!(bits(&a.normals), bits(&b.normals));
        assert_eq!(a.indices, b.indices);
    }

    #[test]
    fn large_strided_and_signed_zero_glb_matches_reference_bits() {
        let n = 3 * crate::par::CHUNK + 1233; // multiple of 3, spans several parallel chunks
        let mut pos = Vec::with_capacity(n);
        let mut norm = Vec::with_capacity(n);
        for i in 0..n {
            let h = (i as u32).wrapping_mul(2_654_435_761);
            let f = |k: u32| ((h >> k) & 0x3ff) as f32 * 0.37 - 150.0;
            let p = match i % 1009 {
                0 => [-0.0, 0.0, -0.0],
                1 => [0.0, -0.0, 0.0],
                2 => [f32::NAN, 1.0, 2.0],
                3 => [f32::INFINITY, 0.0, 0.0],
                4 => [3.0e38, -3.0e38, 1.0],
                _ => [f(0), f(11), f(21)],
            };
            pos.push(p);
            norm.push([f(3), f(9), -0.0]);
        }
        // Rotation + non-uniform scale + UTM-scale translation (column-major).
        let m = Mat4::from_cols(
            Vec4::new(0.0, 2.0, 0.0, 0.0),
            Vec4::new(-0.5, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.5, 0.0),
            Vec4::new(661_858.0, 4_491_159.0, -0.0, 1.0),
        );
        let matrix = r#","matrix":[0,2,0,0,-0.5,0,0,0,0,0,1.5,0,661858,4491159,-0.0,1]"#;
        let tight: Vec<u8> = pos
            .iter()
            .chain(&norm)
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let interleaved: Vec<u8> = pos
            .iter()
            .zip(&norm)
            .flat_map(|(p, q)| p.iter().chain(q).flat_map(|f| f.to_le_bytes()))
            .collect();
        let bytes = n * 12;
        let acc = |view: usize, off: usize| {
            format!(
                r#"{{"bufferView":{view},"byteOffset":{off},"componentType":5126,"count":{n},"type":"VEC3"}}"#
            )
        };
        let reference = reference_mesh(m, &pos, Some(&norm));
        let reference_derived = reference_mesh(m, &pos, None);

        let tight_glb = glb(
            &one_mesh_json(
                r#""POSITION":0,"NORMAL":1"#,
                &format!(
                    r#"{{"buffer":0,"byteOffset":0,"byteLength":{bytes}}},{{"buffer":0,"byteOffset":{bytes},"byteLength":{bytes}}}"#
                ),
                &format!("{},{}", acc(0, 0), acc(1, 0)),
                "",
                matrix,
            ),
            &tight,
        );
        let scene = load_glb_bytes(&tight_glb).unwrap();
        assert_bits(&scene.meshes[0], &reference);

        let strided_glb = glb(
            &one_mesh_json(
                r#""POSITION":0,"NORMAL":1"#,
                &format!(
                    r#"{{"buffer":0,"byteOffset":0,"byteLength":{},"byteStride":24}}"#,
                    n * 24
                ),
                &format!("{},{}", acc(0, 0), acc(0, 12)),
                "",
                matrix,
            ),
            &interleaved,
        );
        let scene = load_glb_bytes(&strided_glb).unwrap();
        assert_bits(&scene.meshes[0], &reference);

        let no_normals = glb(
            &one_mesh_json(
                r#""POSITION":0"#,
                &format!(r#"{{"buffer":0,"byteOffset":0,"byteLength":{bytes}}}"#),
                &acc(0, 0),
                "",
                matrix,
            ),
            &tight,
        );
        let scene = load_glb_bytes(&no_normals).unwrap();
        assert_bits(&scene.meshes[0], &reference_derived);
        assert!(
            scene.meshes[0]
                .positions
                .iter()
                .flatten()
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn malformed_glb_inputs_return_errors_without_panicking() {
        let tri: Vec<u8> = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            .iter()
            .flat_map(|p| p.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let view = |len: usize, extra: &str| {
            format!(r#"{{"buffer":0,"byteOffset":0,"byteLength":{len}{extra}}}"#)
        };
        let pos = |count: &str, off: usize| {
            format!(
                r#"{{"bufferView":0,"byteOffset":{off},"componentType":5126,"count":{count},"type":"VEC3"}}"#
            )
        };
        let ok = glb(
            &one_mesh_json(r#""POSITION":0"#, &view(36, ""), &pos("3", 0), "", ""),
            &tri,
        );
        assert!(load_glb_bytes(&ok).is_ok());

        let mut cases: Vec<(&str, Vec<u8>)> = vec![
            ("empty", Vec::new()),
            ("short header", ok[..10].to_vec()),
            ("truncated body", ok[..ok.len() - 8].to_vec()),
            ("bad magic", [b"glTX".as_slice(), &ok[4..]].concat()),
            (
                "view beyond buffer",
                glb(
                    &one_mesh_json(r#""POSITION":0"#, &view(48, ""), &pos("3", 0), "", ""),
                    &tri,
                ),
            ),
            (
                "count beyond view",
                glb(
                    &one_mesh_json(r#""POSITION":0"#, &view(36, ""), &pos("4", 0), "", ""),
                    &tri,
                ),
            ),
            (
                "count overflow",
                glb(
                    &one_mesh_json(
                        r#""POSITION":0"#,
                        &view(36, ""),
                        &pos("18446744073709551615", 0),
                        "",
                        "",
                    ),
                    &tri,
                ),
            ),
            (
                "stride below element",
                glb(
                    &one_mesh_json(
                        r#""POSITION":0"#,
                        &view(36, r#","byteStride":8"#),
                        &pos("3", 0),
                        "",
                        "",
                    ),
                    &tri,
                ),
            ),
            (
                "stride too large",
                glb(
                    &one_mesh_json(
                        r#""POSITION":0"#,
                        &view(36, r#","byteStride":256"#),
                        &pos("1", 0),
                        "",
                        "",
                    ),
                    &tri,
                ),
            ),
            (
                "misaligned offset",
                glb(
                    &one_mesh_json(r#""POSITION":0"#, &view(36, ""), &pos("2", 2), "", ""),
                    &tri,
                ),
            ),
        ];
        // Index 7 exceeds the 3 vertices.
        let mut with_idx = tri.clone();
        with_idx.extend_from_slice(&[0, 0, 1, 0, 7, 0, 0, 0]);
        cases.push((
            "index out of range",
            glb(
                &one_mesh_json(
                    r#""POSITION":0"#,
                    &format!(
                        r#"{},{{"buffer":0,"byteOffset":36,"byteLength":6}}"#,
                        view(36, "")
                    ),
                    &format!(
                        r#"{},{{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}"#,
                        pos("3", 0)
                    ),
                    r#","indices":1"#,
                    "",
                ),
                &with_idx,
            ),
        ));
        for (name, bytes) in &cases {
            assert!(load_glb_bytes(bytes).is_err(), "{name} must be rejected");
        }

        // Non-finite coordinates are sanitized, never propagated.
        let hostile: Vec<u8> = [
            [f32::NAN, 0.0, 0.0],
            [f32::INFINITY, 1.0, 0.0],
            [0.0, f32::NEG_INFINITY, 0.0],
        ]
        .iter()
        .flat_map(|p| p.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
        let scene = load_glb_bytes(&glb(
            &one_mesh_json(r#""POSITION":0"#, &view(36, ""), &pos("3", 0), "", ""),
            &hostile,
        ))
        .unwrap();
        let mesh = &scene.meshes[0];
        assert!(mesh.origin.is_finite());
        assert!(
            mesh.positions
                .iter()
                .chain(&mesh.normals)
                .flatten()
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn loads_glb_2_0_with_node_transforms_uvs_normals_and_pbr_materials() {
        let glb = build_minimal_glb();
        let scene = load_glb_bytes(&glb).expect("parse GLB 2.0");
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.materials[0].name, "gold");
        assert!((scene.materials[0].metallic - 1.0).abs() < 1e-6);

        let m = &scene.meshes[0];
        assert_eq!(m.name, "tri_mesh");
        assert_eq!(m.triangle_count(), 1);
        assert_eq!(m.uvs.len(), 3);
        assert_eq!(m.material_index, Some(0));
        assert!((m.origin.x - 10_001.0).abs() < 1e-6);
        assert!((m.origin.y - 20_001.0).abs() < 1e-6);
        assert!((m.origin.z - 5.0).abs() < 1e-6);
        assert!((m.normals[0][2] - 1.0).abs() < 1e-5);

        // Hostile truncated GLB returns error without panicking.
        assert!(load_glb_bytes(&glb[..20]).is_err());
    }
}
