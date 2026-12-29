//! Device against CPU for the kernels of the u8 warps: the comparison and the
//! cases their tests share.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use kornia_image::{Image, ImageError, ImageSize};
use kornia_oxide_kernels as oxide;
use kornia_tensor::CudaKernel;

use super::color::test_utils::default_stream;
use crate::interpolation::InterpolationMode;
use crate::warp::{
    get_rotation_matrix2d, invert_affine_transform, invert_homography, warp_affine_u8,
    warp_perspective_u8,
};

const SENTINEL: u8 = 0xA5;

/// Which build of a kernel to test.
#[derive(Clone, Copy)]
pub enum Build {
    Oxide,
    Nvrtc,
}

impl Build {
    /// The kernel to launch: `kernel` for [`Build::Oxide`], `None` for NVRTC's.
    pub fn select<'a>(
        self,
        stream: &Arc<CudaStream>,
        kernel: Option<&'a CudaKernel>,
    ) -> Option<&'a CudaKernel> {
        match self {
            Self::Oxide => {
                // Without real PTX, or on an older GPU, the launcher runs NVRTC.
                let sm = stream.context().compute_capability().unwrap();
                assert_eq!(kernel.is_some(), !oxide::IS_STUB && sm >= oxide::MIN_SM);
                kernel
            }
            Self::Nvrtc => None,
        }
    }
}

/// [`check_u8`] for the affine warp by `m`; `launch` gets the inverse matrix.
pub fn check_affine_u8<const C: usize>(
    src_size: (usize, usize),
    dst_size: (usize, usize),
    m: &[f32; 6],
    mode: InterpolationMode,
    launch: impl FnOnce(&Arc<CudaStream>, &CudaSlice<u8>, &mut CudaSlice<u8>, &[f32; 6]),
) {
    check_u8::<C>(
        src_size,
        dst_size,
        &format!("affine {m:?}"),
        |src, dst| warp_affine_u8(src, dst, m, mode),
        |stream, src, dst| launch(stream, src, dst, &invert_affine_transform(m)),
    );
}

/// [`check_u8`] for the perspective warp by `m`; `launch` gets the inverse matrix.
pub fn check_perspective_u8<const C: usize>(
    src_size: (usize, usize),
    dst_size: (usize, usize),
    m: &[f32; 9],
    mode: InterpolationMode,
    launch: impl FnOnce(&Arc<CudaStream>, &CudaSlice<u8>, &mut CudaSlice<u8>, &[f32; 9]),
) {
    check_u8::<C>(
        src_size,
        dst_size,
        &format!("perspective {m:?}"),
        |src, dst| warp_perspective_u8(src, dst, m, mode),
        |stream, src, dst| launch(stream, src, dst, &invert_homography(m).unwrap()),
    );
}

/// Compare the output of `launch` with that of the CPU path `cpu_warp`; no byte after
/// the image may change.
fn check_u8<const C: usize>(
    src_size: (usize, usize),
    dst_size: (usize, usize),
    what: &str,
    cpu_warp: impl FnOnce(&Image<u8, C>, &mut Image<u8, C>) -> Result<(), ImageError>,
    launch: impl FnOnce(&Arc<CudaStream>, &CudaSlice<u8>, &mut CudaSlice<u8>),
) {
    let stream = default_stream();
    let size = |(width, height)| ImageSize { width, height };
    // Never 0, the value outside the source.
    let data = (0..src_size.0 * src_size.1 * C)
        .map(|i| (i * 37 % 251 + 1) as u8)
        .collect();
    let src = Image::<u8, C>::new(size(src_size), data).unwrap();
    let mut cpu = Image::<u8, C>::from_size_val(size(dst_size), 7).unwrap();
    cpu_warp(&src, &mut cpu).unwrap();

    let n = cpu.as_slice().len();
    let d_src = stream.clone_htod(src.as_slice()).unwrap();
    let mut d_dst = stream.clone_htod(&vec![SENTINEL; n + 64]).unwrap();
    launch(&stream, &d_src, &mut d_dst);

    let out = stream.clone_dtoh(&d_dst).unwrap();
    stream.synchronize().unwrap();
    let what = format!("{src_size:?} -> {dst_size:?}, C={C}, {what}");
    // Not `assert_eq!`, which would print whole images.
    assert!(&out[..n] == cpu.as_slice(), "GPU != CPU: {what}");
    assert!(
        out[n..].iter().all(|&b| b == SENTINEL),
        "wrote past dst: {what}"
    );
}

/// Source and destination sizes: odd ones, one row, one column, one pixel and HD.
const SIZES: [((usize, usize), (usize, usize)); 7] = [
    ((1, 1), (1, 1)),
    ((1, 67), (5, 71)),
    ((67, 1), (71, 5)),
    ((33, 21), (1, 40)),
    ((33, 21), (40, 1)),
    ((129, 97), (131, 95)),
    ((1920, 1080), (1920, 1080)),
];

/// Call `check` with [`SIZES`] and a forward matrix: an identity, a half-pixel
/// shift, a mirror, right angles, a rotation with a scale, and a shift that leaves
/// most of the image outside the source.
pub fn for_each_affine_case(check: impl Fn((usize, usize), (usize, usize), &[f32; 6])) {
    for (src, dst) in SIZES {
        let (w, h) = (src.0 as f32, src.1 as f32);
        let center = ((w - 1.0) / 2.0, (h - 1.0) / 2.0);
        let matrices = [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.5, 0.0, 1.0, 0.5],
            [-1.0, 0.0, w - 1.0, 0.0, 1.0, 0.0],
            get_rotation_matrix2d(center, 90.0, 1.0),
            get_rotation_matrix2d(center, 180.0, 1.0),
            get_rotation_matrix2d(center, 270.0, 1.0),
            get_rotation_matrix2d(center, 37.0, 1.3),
            [1.0, 0.0, w * 0.75, 0.0, 1.0, h * -0.6],
        ];
        for m in &matrices {
            check(src, dst, m);
        }
    }
    // Columns on both sides of 2^23, where the fractional coordinates end, and of
    // 2^24, where the odd ones do.
    for column in [1 << 23, 1 << 24] {
        let shift = [1.0, 0.0, 20.5 - column as f32, 0.0, 1.0, 0.0];
        check((column + 9, 1), (64, 1), &shift);
    }
}

/// Inverse matrix whose divisor `w = 1 - x / 8` is 0 in column 8 and negative after
/// it. Both sides of that column show parts of the source.
pub const HORIZON: [f32; 9] = [-1.0, 0.0, 4.0, -0.5, 0.125, 2.0, -0.125, 0.0, 1.0];

/// As [`HORIZON`], with a coordinate of `0 / 0` at pixel (8, 0).
pub const ZERO_BY_ZERO: [f32; 9] = [-1.0, 0.25, 8.0, -0.5, 1.0, 2.0, -0.125, 0.0, 1.0];

/// Call `check` with [`SIZES`] and a forward matrix: an identity, a half-pixel
/// shift, a mirror, a tilted rotation, the same one with a negative divisor
/// everywhere, a tilted shift that leaves most of the image outside the source,
/// and rows whose divisor changes sign or is 0.
pub fn for_each_perspective_case(check: impl Fn((usize, usize), (usize, usize), &[f32; 9])) {
    for (src, dst) in SIZES {
        let (w, h) = (src.0 as f32, src.1 as f32);
        let [a, b, c, d, e, f] = get_rotation_matrix2d((w / 2.0, h / 2.0), 37.0, 1.3);
        let tilted = [a, b, c, d, e, f, 0.2 / w, -0.1 / h, 1.0];
        let matrices = [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.5, 0.0, 1.0, 0.5, 0.0, 0.0, 1.0],
            [-1.0, 0.0, w - 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            tilted,
            tilted.map(|v| -v),
            [
                1.0,
                0.0,
                w * 0.75,
                0.0,
                1.0,
                h * -0.6,
                0.1 / w,
                0.1 / h,
                1.0,
            ],
            invert_homography(&HORIZON).unwrap(),
            invert_homography(&ZERO_BY_ZERO).unwrap(),
        ];
        for m in &matrices {
            check(src, dst, m);
        }
    }
}

/// The two inverse matrices survive the trip through the forward one, and the
/// horizon does show the source on both sides.
#[test]
fn perspective_cases_reach_a_zero_divisor() {
    for inverse in [HORIZON, ZERO_BY_ZERO] {
        let forward = invert_homography(&inverse).unwrap();
        assert_eq!(invert_homography(&forward).unwrap(), inverse);
    }
    let size = |width, height| ImageSize { width, height };
    let src = Image::<u8, 1>::from_size_val(size(129, 97), 9).unwrap();
    let mut dst = Image::<u8, 1>::from_size_val(size(131, 95), 7).unwrap();
    let forward = invert_homography(&HORIZON).unwrap();
    warp_perspective_u8(&src, &mut dst, &forward, InterpolationMode::Nearest).unwrap();
    let row = &dst.as_slice()[..131];
    assert!(row[..8].contains(&9) && row[8] == 0 && row[9..].contains(&9));
}
