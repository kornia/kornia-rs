//! Device against CPU for the kernels of `warp_affine_u8`: the comparison and
//! the cases its nearest and bilinear tests share.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use kornia_image::{Image, ImageSize};
use kornia_oxide_kernels as oxide;
use kornia_tensor::CudaKernel;

use super::color::test_utils::default_stream;
use crate::interpolation::InterpolationMode;
use crate::warp::{get_rotation_matrix2d, invert_affine_transform, warp_affine_u8};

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

/// Warp by the forward matrix `m` with `launch`, which gets the inverse one, and
/// compare with the CPU path; no byte after the image may change.
pub fn check_affine_u8<const C: usize>(
    src_size: (usize, usize),
    dst_size: (usize, usize),
    m: &[f32; 6],
    mode: InterpolationMode,
    launch: impl FnOnce(&Arc<CudaStream>, &CudaSlice<u8>, &mut CudaSlice<u8>, &[f32; 6]),
) {
    let stream = default_stream();
    let size = |(width, height)| ImageSize { width, height };
    // Never 0, the value outside the source.
    let data = (0..src_size.0 * src_size.1 * C)
        .map(|i| (i * 37 % 251 + 1) as u8)
        .collect();
    let src = Image::<u8, C>::new(size(src_size), data).unwrap();
    let mut cpu = Image::<u8, C>::from_size_val(size(dst_size), 7).unwrap();
    warp_affine_u8(&src, &mut cpu, m, mode).unwrap();

    let n = cpu.as_slice().len();
    let d_src = stream.clone_htod(src.as_slice()).unwrap();
    let mut d_dst = stream.clone_htod(&vec![SENTINEL; n + 64]).unwrap();
    launch(&stream, &d_src, &mut d_dst, &invert_affine_transform(m));

    let out = stream.clone_dtoh(&d_dst).unwrap();
    stream.synchronize().unwrap();
    let what = format!("{src_size:?} -> {dst_size:?}, C={C}, {m:?}");
    // Not `assert_eq!`, which would print whole images.
    assert!(&out[..n] == cpu.as_slice(), "GPU != CPU: {what}");
    assert!(
        out[n..].iter().all(|&b| b == SENTINEL),
        "wrote past dst: {what}"
    );
}

/// Call `check` with a source size, a destination size and a forward matrix: odd
/// sizes, one row, one column, one pixel and HD, each with an identity, a
/// half-pixel shift, a mirror, right angles, a rotation with a scale, and a shift
/// that leaves most of the image outside the source.
pub fn for_each_affine_case(check: impl Fn((usize, usize), (usize, usize), &[f32; 6])) {
    let sizes = [
        ((1, 1), (1, 1)),
        ((1, 67), (5, 71)),
        ((67, 1), (71, 5)),
        ((33, 21), (1, 40)),
        ((33, 21), (40, 1)),
        ((129, 97), (131, 95)),
        ((1920, 1080), (1920, 1080)),
    ];
    for (src, dst) in sizes {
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
