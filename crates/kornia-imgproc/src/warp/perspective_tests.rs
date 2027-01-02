//! Tests of the bilinear [`warp_perspective_u8`].

use kornia_image::{Image, ImageError, ImageSize};

use super::warp_perspective_u8;
use crate::interpolation::InterpolationMode;

/// Warp a constant image and return the bytes per row.
fn warp(src: [usize; 2], dst: [usize; 2], m: &[f32; 9]) -> Result<Vec<Vec<u8>>, ImageError> {
    let size = |[width, height]: [usize; 2]| ImageSize { width, height };
    let src = Image::<u8, 1>::from_size_val(size(src), 200)?;
    let mut out = Image::<u8, 1>::from_size_val(size(dst), 0)?;
    warp_perspective_u8(&src, &mut out, m, InterpolationMode::Bilinear)?;
    Ok(out.as_slice().chunks(dst[0]).map(<[u8]>::to_vec).collect())
}

/// A homography that is solved for can have a residue of about 1e-19 where the exact value
/// is 0. The bounds of a row are then above `i64::MAX`, which used to leave it empty.
#[test]
fn bilinear_keeps_rows_with_a_tiny_slope() -> Result<(), ImageError> {
    for i in [3, 6, 7] {
        for residue in [1e-19, -1e-19] {
            let mut m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            m[i] = residue;
            let rows = warp([8, 6], [8, 6], &m)?;
            // Row 0 can map to a tiny negative coordinate, which is outside.
            assert!(rows[1..].iter().all(|row| row == &[200; 8]), "{m:?}");
        }
    }
    // The crop (28, 8)-(212, 93) of a 690 x 532 image, solved from its corners.
    let m = [
        2.385_869_5,
        7.728_045e-17,
        -66.804_344,
        0.0,
        3.070_588_4,
        -24.564_707,
        2.959_115e-19,
        5.712_524e-19,
        1.0,
    ];
    let rows = warp([690, 532], [440, 262], &m)?;
    assert!(rows[1..261].iter().all(|row| row[1..439] == [200; 438]));
    Ok(())
}
