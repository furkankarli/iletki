//! Clean-room ASPRS LAS 1.0–1.4 LiDAR point cloud loader with exact `f64` scale/offset precision.

use crate::types::{
    ImportedPoint, ImportedPointCloud, IoError, MAX_IMPORT_POINTS, PointSink, read_f64_le,
    read_u16_le, read_u32_le, read_u64_le,
};
use iletki_core::{Bounds3, Vec3};

struct LasHeader {
    point_offset: usize,
    point_format: u8,
    record_len: usize,
    point_count: usize,
    scale: Vec3,
    offset: Vec3,
    bounds: Bounds3,
}

fn parse_las_header(bytes: &[u8]) -> Result<LasHeader, IoError> {
    if bytes.len() < 227 {
        return Err(IoError::UnexpectedEof);
    }
    if bytes.get(0..4) != Some(b"LASF") {
        return Err(IoError::InvalidHeader("expected LASF magic"));
    }
    let ver_major = bytes.get(24).copied().ok_or(IoError::UnexpectedEof)?;
    let ver_minor = bytes.get(25).copied().ok_or(IoError::UnexpectedEof)?;
    if ver_major != 1 || ver_minor > 4 {
        return Err(IoError::Unsupported("only LAS 1.0–1.4 is supported"));
    }
    let point_offset = read_u32_le(bytes, 96)? as usize;
    let raw_format = bytes.get(104).copied().ok_or(IoError::UnexpectedEof)?;
    // Bits 6..7 indicate LAZ compression (laszip); reject cleanly with a clear Unsupported error.
    if (raw_format & 0xC0) != 0 {
        return Err(IoError::Unsupported(
            "compressed LAZ streams require an external decoder implementing PointSink",
        ));
    }
    let point_format = raw_format & 0x3F;
    let record_len = read_u16_le(bytes, 105)? as usize;
    let legacy_count = read_u32_le(bytes, 107)? as u64;
    let point_count_u64 = if ver_minor >= 4 && bytes.len() >= 255 {
        let ext = read_u64_le(bytes, 247)?;
        if ext > 0 { ext } else { legacy_count }
    } else {
        legacy_count
    };
    let point_count =
        usize::try_from(point_count_u64).map_err(|_| IoError::LimitExceeded("LAS point count"))?;
    if point_count > MAX_IMPORT_POINTS {
        return Err(IoError::LimitExceeded("LAS point count"));
    }

    let min_record = match point_format {
        0 => 20,
        1 => 28,
        2 => 26,
        3 => 34,
        6 => 30,
        7 => 36,
        8 => 38,
        _ => return Err(IoError::Unsupported("unsupported LAS point record format")),
    };
    if record_len < min_record {
        return Err(IoError::InvalidHeader("LAS point record length too small"));
    }

    let sx = read_f64_le(bytes, 131)?;
    let sy = read_f64_le(bytes, 139)?;
    let sz = read_f64_le(bytes, 147)?;
    let ox = read_f64_le(bytes, 155)?;
    let oy = read_f64_le(bytes, 163)?;
    let oz = read_f64_le(bytes, 171)?;
    let scale = Vec3::new(sx, sy, sz);
    let offset = Vec3::new(ox, oy, oz);
    if !scale.is_finite() || !offset.is_finite() {
        return Err(IoError::InvalidHeader("non-finite LAS scale or offset"));
    }

    let max_x = read_f64_le(bytes, 179)?;
    let min_x = read_f64_le(bytes, 187)?;
    let max_y = read_f64_le(bytes, 195)?;
    let min_y = read_f64_le(bytes, 203)?;
    let max_z = read_f64_le(bytes, 211)?;
    let min_z = read_f64_le(bytes, 219)?;
    let bounds = if [min_x, min_y, min_z, max_x, max_y, max_z]
        .into_iter()
        .all(f64::is_finite)
    {
        Bounds3::from_corners(
            Vec3::new(min_x, min_y, min_z),
            Vec3::new(max_x, max_y, max_z),
        )
    } else {
        Bounds3::EMPTY
    };

    let data_end = point_count
        .checked_mul(record_len)
        .and_then(|n| n.checked_add(point_offset))
        .ok_or(IoError::LimitExceeded("LAS byte range overflow"))?;
    if bytes.len() < data_end {
        return Err(IoError::UnexpectedEof);
    }

    Ok(LasHeader {
        point_offset,
        point_format,
        record_len,
        point_count,
        scale,
        offset,
        bounds,
    })
}

/// Streams decoded `f64` world-space points from an uncompressed LAS 1.0–1.4 byte slice into `sink`.
pub fn stream_las_bytes(bytes: &[u8], sink: &mut impl PointSink) -> Result<usize, IoError> {
    let hdr = parse_las_header(bytes)?;
    sink.reserve(hdr.point_count);
    let rgb_offset: Option<usize> = match hdr.point_format {
        2 => Some(20),
        3 => Some(28),
        7 | 8 => Some(30),
        _ => None,
    };
    let class_offset: usize = match hdr.point_format {
        6..=8 => 16,
        _ => 15,
    };

    // The header parser checked `point_offset + point_count * record_len <= len`, so the records
    // are validated once and each is decoded from its own fixed-size slice.
    let end = hdr
        .point_count
        .checked_mul(hdr.record_len)
        .and_then(|n| n.checked_add(hdr.point_offset))
        .ok_or(IoError::UnexpectedEof)?;
    let records = bytes
        .get(hdr.point_offset..end)
        .ok_or(IoError::UnexpectedEof)?;
    let u16_at = |rec: &[u8], at: usize| -> Result<u16, IoError> {
        rec.get(at..)
            .and_then(<[u8]>::first_chunk::<2>)
            .map(|b| u16::from_le_bytes(*b))
            .ok_or(IoError::UnexpectedEof)
    };
    for rec in records.chunks_exact(hdr.record_len.max(1)) {
        let [x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3, i0, i1] =
            *rec.first_chunk::<14>().ok_or(IoError::UnexpectedEof)?;
        let xi = i32::from_le_bytes([x0, x1, x2, x3]);
        let yi = i32::from_le_bytes([y0, y1, y2, y3]);
        let zi = i32::from_le_bytes([z0, z1, z2, z3]);
        let intensity = u16::from_le_bytes([i0, i1]);
        let class_raw = rec.get(class_offset).copied().unwrap_or(0);
        let classification = if hdr.point_format >= 6 {
            class_raw
        } else {
            class_raw & 0x1F
        };

        let world = Vec3::new(
            f64::from(xi) * hdr.scale.x + hdr.offset.x,
            f64::from(yi) * hdr.scale.y + hdr.offset.y,
            f64::from(zi) * hdr.scale.z + hdr.offset.z,
        );
        if !world.is_finite() {
            continue;
        }
        let color = if let Some(ro) = rgb_offset {
            let r16 = u16_at(rec, ro)?;
            let g16 = u16_at(rec, ro + 2)?;
            let b16 = u16_at(rec, ro + 4)?;
            // Handle both 16-bit [0..65535] (ASPRS spec) and 8-bit-stored-in-low-byte producers.
            let scale_ch = |c: u16| -> u8 { if c > 255 { (c >> 8) as u8 } else { c as u8 } };
            [scale_ch(r16), scale_ch(g16), scale_ch(b16), 255]
        } else {
            let lum = if intensity > 255 {
                (intensity >> 8) as u8
            } else {
                intensity as u8
            };
            [lum, lum, lum, 255]
        };
        sink.push_point(world, color, f32::from(intensity), classification);
    }
    Ok(hdr.point_count)
}

/// Loads an uncompressed LAS 1.0–1.4 byte slice into an `f64`-anchored [`ImportedPointCloud`].
pub fn load_las_bytes(bytes: &[u8]) -> Result<ImportedPointCloud, IoError> {
    let hdr = parse_las_header(bytes)?;
    let origin = hdr.bounds.center().unwrap_or(hdr.offset);

    struct Collector {
        origin: Vec3,
        points: Vec<ImportedPoint>,
        local_bounds: Bounds3,
        min_s: f32,
        max_s: f32,
    }
    impl PointSink for Collector {
        fn reserve(&mut self, count: usize) {
            self.points.reserve(count);
        }
        fn push_point(&mut self, world_pos: Vec3, color: [u8; 4], scalar: f32, classification: u8) {
            let local = world_pos - self.origin;
            if !local.is_finite() {
                return;
            }
            self.local_bounds.include(local);
            if scalar.is_finite() {
                self.min_s = self.min_s.min(scalar);
                self.max_s = self.max_s.max(scalar);
            }
            self.points.push(ImportedPoint {
                local_pos: local.to_f32(),
                color,
                scalar,
                classification,
            });
        }
    }

    let mut collector = Collector {
        origin,
        points: Vec::new(),
        local_bounds: Bounds3::EMPTY,
        min_s: f32::INFINITY,
        max_s: f32::NEG_INFINITY,
    };
    stream_las_bytes(bytes, &mut collector)?;

    let scalar_range = if collector.min_s.is_finite() && collector.max_s.is_finite() {
        [collector.min_s, collector.max_s]
    } else {
        [0.0, 1.0]
    };

    Ok(ImportedPointCloud {
        origin,
        points: collector.points,
        local_bounds: collector.local_bounds,
        scalar_range,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_las_1_2_format2_rgb_with_utm_f64_precision() {
        let offset_data = 227usize;
        let rec_len = 26usize; // Format 2: XYZ + intensity + flags + RGB
        let mut buf = vec![0u8; offset_data + rec_len * 2];
        buf[0..4].copy_from_slice(b"LASF");
        buf[24] = 1;
        buf[25] = 2;
        buf[96..100].copy_from_slice(&(offset_data as u32).to_le_bytes());
        buf[104] = 2; // format 2 (XYZ + RGB)
        buf[105..107].copy_from_slice(&(rec_len as u16).to_le_bytes());
        buf[107..111].copy_from_slice(&2u32.to_le_bytes());
        // Scale 0.001 m (1 mm), UTM offset (661858, 4491159, 120)
        for (i, v) in [0.001_f64, 0.001, 0.001, 661_858.0, 4_491_159.0, 120.0]
            .into_iter()
            .enumerate()
        {
            buf[131 + i * 8..139 + i * 8].copy_from_slice(&v.to_le_bytes());
        }
        // Bounds: max_x, min_x, max_y, min_y, max_z, min_z
        for (i, v) in [
            661_859.0_f64,
            661_858.0,
            4_491_160.0,
            4_491_159.0,
            122.0,
            120.0,
        ]
        .into_iter()
        .enumerate()
        {
            buf[179 + i * 8..187 + i * 8].copy_from_slice(&v.to_le_bytes());
        }

        // Point 0: (0, 0, 0) mm -> (661858.0, 4491159.0, 120.0), intensity 500, class 2 (ground), RGB=(65535, 0, 0)
        let p0 = offset_data;
        buf[p0 + 12..p0 + 14].copy_from_slice(&500u16.to_le_bytes());
        buf[p0 + 15] = 2;
        buf[p0 + 20..p0 + 22].copy_from_slice(&65535u16.to_le_bytes());

        // Point 1: (1000, 1000, 2000) mm -> (+1.0, +1.0, +2.0), intensity 1200, class 6 (building), RGB=(0, 65535, 32768)
        let p1 = offset_data + rec_len;
        buf[p1..p1 + 4].copy_from_slice(&1000i32.to_le_bytes());
        buf[p1 + 4..p1 + 8].copy_from_slice(&1000i32.to_le_bytes());
        buf[p1 + 8..p1 + 12].copy_from_slice(&2000i32.to_le_bytes());
        buf[p1 + 12..p1 + 14].copy_from_slice(&1200u16.to_le_bytes());
        buf[p1 + 15] = 6;
        buf[p1 + 22..p1 + 24].copy_from_slice(&65535u16.to_le_bytes());
        buf[p1 + 24..p1 + 26].copy_from_slice(&32768u16.to_le_bytes());

        let cloud = load_las_bytes(&buf).expect("parse LAS");
        assert_eq!(cloud.points.len(), 2);
        assert_eq!(cloud.points[0].color, [255, 0, 0, 255]);
        assert_eq!(cloud.points[0].classification, 2);
        assert_eq!(cloud.points[1].color, [0, 255, 128, 255]);
        assert_eq!(cloud.points[1].classification, 6);
        assert_eq!(cloud.scalar_range, [500.0, 1200.0]);
        let dz = f64::from(cloud.points[1].local_pos[2] - cloud.points[0].local_pos[2]);
        assert!((dz - 2.0).abs() < 1e-6);

        // Compressed LAZ flag cleanly returns Unsupported.
        buf[104] = 2 | 0x80;
        assert!(matches!(load_las_bytes(&buf), Err(IoError::Unsupported(_))));
    }
}
