use super::{try_filter, Extremum};
use crate::morphology::{dilate, erode, Kernel, KernelShape};
use crate::padding::PaddingMode;
use kornia_image::{Image, ImageError, ImageSize};

/// Every padding mode.
const MODES: [PaddingMode; 5] = [
    PaddingMode::Constant,
    PaddingMode::Replicate,
    PaddingMode::Reflect101,
    PaddingMode::Reflect,
    PaddingMode::Wrap,
];

/// Deterministic bytes covering the whole `u8` range.
fn pattern(n: usize, seed: u32) -> Vec<u8> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()[0]
        })
        .collect()
}

type Op<T, const C: usize> =
    fn(&Image<T, C>, &mut Image<T, C>, &Kernel, PaddingMode, [T; C]) -> Result<(), ImageError>;

/// Runs `op_u8` on `src` and `op_u16` on `src` widened to `u16`, which keeps
/// the per-pixel path. Max and min commute with widening, so equal results
/// mean the fast path gives the same bytes as the per-pixel path; an error
/// must be the same error.
fn check<const C: usize>(
    src: &Image<u8, C>,
    kernel: &Kernel,
    mode: PaddingMode,
    (op_u8, op_u16): (Op<u8, C>, Op<u16, C>),
) -> Result<(), ImageError> {
    let wide: Vec<u16> = src.as_slice().iter().map(|&v| u16::from(v)).collect();
    let src_wide = Image::<u16, C>::new(src.size(), wide)?;
    let mut dst = Image::<u8, C>::from_size_val(src.size(), 7)?;
    let mut dst_wide = Image::<u16, C>::from_size_val(src.size(), 7)?;
    let constant = [200u8; C];
    let got = op_u8(src, &mut dst, kernel, mode, constant);
    let expected = op_u16(
        &src_wide,
        &mut dst_wide,
        kernel,
        mode,
        constant.map(u16::from),
    );
    let what = format!(
        "{}x{} C={C} kernel {}x{} {mode:?}",
        src.width(),
        src.height(),
        kernel.width(),
        kernel.height()
    );
    match (got, expected) {
        (Ok(()), Ok(())) => {
            let wide_got: Vec<u16> = dst.as_slice().iter().map(|&v| u16::from(v)).collect();
            assert_eq!(wide_got, dst_wide.as_slice(), "{what}");
        }
        (got, expected) => assert_eq!(format!("{got:?}"), format!("{expected:?}"), "{what}"),
    }
    Ok(())
}

fn check_all<const C: usize>(width: usize, height: usize, seed: u32) -> Result<(), ImageError> {
    let size = ImageSize { width, height };
    let src = Image::<u8, C>::new(size, pattern(width * height * C, seed))?;
    // Odd and even sizes, and sizes larger than the image.
    for k in 1..=9 {
        let kernel = Kernel::new(KernelShape::Box { size: k });
        for mode in MODES {
            check(&src, &kernel, mode, (dilate::<u8, C>, dilate::<u16, C>))?;
            check(&src, &kernel, mode, (erode::<u8, C>, erode::<u16, C>))?;
        }
    }
    Ok(())
}

/// Sizes smaller than the kernels, and heights across several row tasks.
const SIZES: [(usize, usize); 9] = [
    (1, 1),
    (2, 1),
    (1, 5),
    (3, 2),
    (4, 4),
    (7, 3),
    (13, super::ROWS_PER_TASK + 1),
    (29, 3 * super::ROWS_PER_TASK + 5),
    (64, 48),
];

#[test]
fn box_dilate_erode_match_per_pixel_path() -> Result<(), ImageError> {
    for (seed, &(width, height)) in (0u32..).zip(&SIZES) {
        check_all::<1>(width, height, seed)?;
        check_all::<2>(width, height, seed + 100)?;
        check_all::<3>(width, height, seed + 200)?;
        check_all::<4>(width, height, seed + 300)?;
    }
    Ok(())
}

/// Only box kernels take the fast path; the others still match too.
#[test]
fn other_kernels_are_unchanged() -> Result<(), ImageError> {
    let size = ImageSize {
        width: 31,
        height: 21,
    };
    let src = Image::<u8, 1>::new(size, pattern(31 * 21, 9))?;
    for kernel in [
        Kernel::new(KernelShape::Cross { size: 5 }),
        Kernel::new(KernelShape::Ellipse {
            width: 5,
            height: 3,
        }),
        Kernel::new(KernelShape::Box { size: 0 }),
    ] {
        for mode in MODES {
            check(&src, &kernel, mode, (dilate::<u8, 1>, dilate::<u16, 1>))?;
            check(&src, &kernel, mode, (erode::<u8, 1>, erode::<u16, 1>))?;
        }
    }
    Ok(())
}

/// The fast path runs for `u8` box kernels only, so the comparisons above test it.
#[test]
fn fast_path_runs_for_u8_box_kernels_only() -> Result<(), ImageError> {
    let padded_size = ImageSize {
        width: 7,
        height: 6,
    };
    let size = ImageSize {
        width: 5,
        height: 4,
    };
    let box3 = Kernel::new(KernelShape::Box { size: 3 });
    let cross3 = Kernel::new(KernelShape::Cross { size: 3 });
    let padded = Image::<u8, 1>::new(padded_size, pattern(7 * 6, 3))?;
    let mut dst = Image::<u8, 1>::from_size_val(size, 0)?;
    assert!(try_filter(&padded, &mut dst, &box3, Extremum::Max));
    assert!(!try_filter(&padded, &mut dst, &cross3, Extremum::Max));
    let padded_wide = Image::<u16, 1>::from_size_val(padded_size, 1)?;
    let mut dst_wide = Image::<u16, 1>::from_size_val(size, 0)?;
    assert!(!try_filter(
        &padded_wide,
        &mut dst_wide,
        &box3,
        Extremum::Min
    ));
    Ok(())
}
