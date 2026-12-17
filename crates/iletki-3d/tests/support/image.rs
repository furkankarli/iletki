//! Exact comparisons with bounded failure output, including the pixel coordinates.

use iletki_wgpu::RgbaImage;

#[track_caller]
pub(crate) fn assert_same_image(expected: &RgbaImage, actual: &RgbaImage, case: &str) {
    let size = (expected.width, expected.height);
    assert_eq!((actual.width, actual.height), size, "{case}: dimensions");
    assert!(size.0 > 0 && size.1 > 0, "{case}: empty image");
    let bytes = u128::from(size.0) * u128::from(size.1) * 4;
    assert_eq!(
        expected.pixels.len() as u128,
        bytes,
        "{case}: reference length"
    );
    assert_eq!(
        actual.pixels.len() as u128,
        bytes,
        "{case}: readback length"
    );
    let mut samples = Vec::new();
    let mut count = 0usize;
    let width = size.0 as usize;
    for (i, (a, b)) in expected
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(actual.pixels.as_chunks::<4>().0.iter())
        .enumerate()
    {
        if a != b {
            count += 1;
            if samples.len() < 8 {
                samples.push((i % width, i / width, a, b));
            }
        }
    }
    assert_eq!(
        count, 0,
        "{case}: {size:?}, (x, y, expected, actual) {samples:?}"
    );
}
