//! Ergonomic 3-line bridges connecting GPU-free `iletki-io` scenes/clouds to `iletki-3d`,
//! `iletki-pbr`, and `iletki-points`.

#[cfg(all(feature = "io", feature = "cad3d"))]
use iletki_3d::{Chunk3DId, Mesh3D, Scene3DLayer, Vertex3D};
#[cfg(all(feature = "io", feature = "pbr"))]
use iletki_pbr::{PbrMaterial, PbrMaterialId, PbrMesh, PbrMeshId, PbrScene3DLayer, PbrVertex};
#[cfg(all(feature = "io", feature = "points"))]
use iletki_points::{PointCloud, PointCloud3DLayer, PointCloudId};

#[cfg(all(
    feature = "io",
    any(feature = "cad3d", feature = "pbr", feature = "points")
))]
use iletki_core::PickId;
#[cfg(all(feature = "io", feature = "cad3d"))]
use iletki_io::ImportedMaterial;
#[cfg(all(feature = "io", feature = "points"))]
use iletki_io::ImportedPointCloud;
#[cfg(all(feature = "io", any(feature = "cad3d", feature = "pbr")))]
use iletki_io::{ImportedMesh, ImportedScene};

#[cfg(all(feature = "io", feature = "cad3d"))]
fn linear_to_srgb_u8(c: f32) -> u8 {
    let x = c.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[cfg(all(feature = "io", feature = "cad3d"))]
fn material_rgba8(mat: Option<&ImportedMaterial>) -> [u8; 4] {
    match mat {
        Some(m) => [
            linear_to_srgb_u8(m.base_color[0]),
            linear_to_srgb_u8(m.base_color[1]),
            linear_to_srgb_u8(m.base_color[2]),
            (m.base_color[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        ],
        None => [200, 206, 214, 255],
    }
}

/// Converts a GPU-free [`ImportedMesh`] into a [`Mesh3D`] ready for [`Scene3DLayer::insert`].
#[cfg(all(feature = "io", feature = "cad3d"))]
#[must_use]
pub fn imported_mesh_to_mesh3d(
    mesh: &ImportedMesh,
    fallback_color: [u8; 4],
    pick_id: PickId,
) -> Mesh3D {
    let mut out = Mesh3D::at_origin(mesh.origin).with_closed_solid(mesh.closed_solid);
    out.local_bounds = mesh.local_bounds;
    let packed_pick = pick_id.to_rg32u();
    let emit_vert = |idx: usize, dst: &mut Mesh3D| {
        let Some(&pos) = mesh.positions.get(idx) else {
            return;
        };
        let norm = mesh.normals.get(idx).copied().unwrap_or([0.0, 0.0, 1.0]);
        let col = mesh.colors.get(idx).copied().unwrap_or(fallback_color);
        dst.vertices.push(Vertex3D::new(pos, norm, col));
        if !pick_id.is_none() {
            dst.pick_ids.push(packed_pick);
        }
    };
    if !mesh.indices.is_empty() {
        out.vertices.reserve(mesh.indices.len());
        if !pick_id.is_none() {
            out.pick_ids.reserve(mesh.indices.len());
        }
        for &idx in &mesh.indices {
            emit_vert(idx as usize, &mut out);
        }
    } else {
        out.vertices.reserve(mesh.positions.len());
        if !pick_id.is_none() {
            out.pick_ids.reserve(mesh.positions.len());
        }
        for idx in 0..mesh.positions.len() {
            emit_vert(idx, &mut out);
        }
    }
    out
}

/// Inserts every mesh in an [`ImportedScene`] into `scene`, assigning sequential 64-bit pick IDs
/// on `pick_layer` and returning the created [`Chunk3DId`] handles.
#[cfg(all(feature = "io", feature = "cad3d"))]
pub fn insert_imported_scene_3d(
    scene: &mut Scene3DLayer,
    imported: &ImportedScene,
    pick_layer: u16,
) -> Vec<Chunk3DId> {
    let mut ids = Vec::with_capacity(imported.meshes.len());
    for (idx, mesh) in imported.meshes.iter().enumerate() {
        let mat = mesh
            .material_index
            .and_then(|mi| imported.materials.get(mi));
        let color = material_rgba8(mat);
        let obj_id = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
        let m3d = imported_mesh_to_mesh3d(mesh, color, PickId::new(pick_layer, obj_id, 0));
        ids.push(scene.insert(m3d));
    }
    ids
}

/// Converts a GPU-free [`ImportedMesh`] into a [`PbrMesh`] with generated orthonormal tangents.
#[cfg(all(feature = "io", feature = "pbr"))]
#[must_use]
pub fn imported_mesh_to_pbr(
    mesh: &ImportedMesh,
    material: PbrMaterialId,
    pick_id: PickId,
) -> PbrMesh {
    let mut out = PbrMesh::at_origin(mesh.origin)
        .with_material(material)
        .with_closed_solid(mesh.closed_solid);
    out.local_bounds = mesh.local_bounds;
    out.vertices.reserve(mesh.positions.len());
    let packed_pick = pick_id.to_rg32u();
    if !pick_id.is_none() {
        out.pick_ids.reserve(mesh.positions.len());
    }
    for (idx, &pos) in mesh.positions.iter().enumerate() {
        let normal = mesh.normals.get(idx).copied().unwrap_or([0.0, 0.0, 1.0]);
        let uv = mesh.uvs.get(idx).copied().unwrap_or([0.0, 0.0]);
        let color = mesh
            .colors
            .get(idx)
            .copied()
            .unwrap_or([255, 255, 255, 255]);
        out.vertices.push(PbrVertex {
            position: pos,
            normal,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv,
            color,
        });
        if !pick_id.is_none() {
            out.pick_ids.push(packed_pick);
        }
    }
    out.indices.clone_from(&mesh.indices);
    if !mesh.uvs.is_empty() {
        out.compute_tangents();
    }
    out
}

/// Inserts every material and mesh from an [`ImportedScene`] into `layer`, returning the created
/// [`PbrMeshId`] handles.
#[cfg(all(feature = "io", feature = "pbr"))]
pub fn insert_imported_scene_pbr(
    layer: &mut PbrScene3DLayer,
    imported: &ImportedScene,
    pick_layer: u16,
) -> Vec<PbrMeshId> {
    let mut mat_ids = Vec::with_capacity(imported.materials.len());
    for m in &imported.materials {
        let pbr_mat = PbrMaterial {
            base_color: m.base_color,
            metallic: m.metallic,
            roughness: m.roughness,
            emissive: m.emissive,
            ..PbrMaterial::default()
        };
        mat_ids.push(layer.insert_material(pbr_mat));
    }
    let mut ids = Vec::with_capacity(imported.meshes.len());
    for (idx, mesh) in imported.meshes.iter().enumerate() {
        let mat_id = mesh
            .material_index
            .and_then(|mi| mat_ids.get(mi).copied())
            .unwrap_or(PbrMaterialId::DEFAULT);
        let obj_id = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
        let pbr = imported_mesh_to_pbr(mesh, mat_id, PickId::new(pick_layer, obj_id, 0));
        ids.push(layer.insert_mesh(pbr));
    }
    ids
}

/// Converts a GPU-free [`ImportedPointCloud`] into a [`PointCloud`] ready for
/// [`PointCloud3DLayer::insert`].
#[cfg(all(feature = "io", feature = "points"))]
#[must_use]
pub fn imported_cloud_to_point_cloud(
    cloud: &ImportedPointCloud,
    pick_layer: Option<u16>,
) -> PointCloud {
    let mut out = PointCloud::with_capacity(cloud.origin, cloud.points.len());
    for (idx, pt) in cloud.points.iter().enumerate() {
        let pid = pick_layer.map_or(PickId::NONE, |layer| {
            let obj = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
            PickId::new(layer, obj, 0)
        });
        let local = iletki_core::Vec3::new(
            f64::from(pt.local_pos[0]),
            f64::from(pt.local_pos[1]),
            f64::from(pt.local_pos[2]),
        );
        out.push_point_scalar(local, pt.color, pt.scalar, pid);
    }
    out
}

/// Inserts an [`ImportedPointCloud`] directly into `layer` and returns its [`PointCloudId`].
#[cfg(all(feature = "io", feature = "points"))]
pub fn insert_imported_point_cloud(
    layer: &mut PointCloud3DLayer,
    cloud: &ImportedPointCloud,
    pick_layer: Option<u16>,
) -> PointCloudId {
    layer.insert(imported_cloud_to_point_cloud(cloud, pick_layer))
}
