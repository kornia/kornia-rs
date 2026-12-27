#![cfg(all(feature = "metal", target_vendor = "apple"))]

use kornia_image::{metal::MetalContext, Image, ImageError, ImageSize};
use kornia_imgproc::{
    interpolation::InterpolationMode::{Bilinear, Nearest},
    warp::{get_rotation_matrix2d, warp_affine},
};
use std::error::Error;

type TestResult = Result<(), Box<dyn Error>>;
type Rgb = Image<f32, 3>;
const SIZE: ImageSize = ImageSize {
    width: 3,
    height: 5,
};
const EMPTY: ImageSize = ImageSize { width: 0, ..SIZE };
const IDENTITY: [f32; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
const SINGULAR: [f32; 6] = [1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
const SENTINEL: f32 = -999.0;

fn check_parity(
    ctx: &MetalContext,
    input: [usize; 2],
    output: [usize; 2],
    m: [f32; 6],
) -> TestResult {
    let size = ImageSize::from(input);
    let data = (0..size.checked_len(3)?)
        .map(|i| ((i * 73 + i / 11 + 29) % 509) as f32 / 127.0 - 2.0)
        .collect();
    check_image(ctx, &Rgb::new(size, data)?, output, m)
}

fn check_image(ctx: &MetalContext, src: &Rgb, output: [usize; 2], m: [f32; 6]) -> TestResult {
    check_image_with(ctx, src, output, m, |cpu, metal| {
        metal.to_bits() == cpu.to_bits()
    })
}

fn check_image_with(
    ctx: &MetalContext,
    src: &Rgb,
    output: [usize; 2],
    m: [f32; 6],
    matches: impl Fn(f32, f32) -> bool,
) -> TestResult {
    let input = src.size();
    let mut expected = Rgb::from_size_val(output.into(), SENTINEL)?;
    warp_affine(src, &mut expected, &m, Bilinear)?;
    if input.checked_len(1)? == 0 {
        assert!(expected.as_slice().iter().all(|v| v.to_bits() == 0));
    }

    let src = src.to_metal(ctx)?;
    let mut dst = Rgb::zeros_metal(output.into(), ctx)?;
    dst.metal_host_view_mut()?.fill(SENTINEL);
    warp_affine(&src, &mut dst, &m, Bilinear)?;
    let actual = dst.metal_host_view()?;
    assert_eq!(actual.len(), expected.as_slice().len());
    for (i, (&cpu, &metal)) in expected.as_slice().iter().zip(actual).enumerate() {
        assert!(
            matches(cpu, metal),
            "{input:?} -> {output:?}, m={m:?}: x={}, y={}, c={}, cpu_bits={:#010x}, metal_bits={:#010x}, abs_diff={:?}",
            i / 3 % output[0], i / 3 / output[0], i % 3,
            cpu.to_bits(), metal.to_bits(), (cpu - metal).abs()
        );
    }
    Ok(())
}

#[test]
fn bit_exact_for_odd_thin_and_mismatched_images() -> TestResult {
    let ctx = MetalContext::system_default()?;
    for (input, output) in [
        ([3, 5], [7, 9]),
        ([17, 13], [11, 19]),
        ([1, 65], [3, 17]),
        ([65, 1], [17, 3]),
    ] {
        for m in [
            IDENTITY,
            [1.0, 0.0, -2.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 0.375, 0.0, 1.0, -0.625],
            [2.0, 0.0, 0.0, 0.0, 1.5, 0.0],
            [0.5, 0.0, 0.0, 0.0, 0.75, 0.0],
            [1.0, 0.3, 0.0, -0.2, 1.0, 0.0],
            [1.0, 0.0, 100.0, 0.0, 1.0, -100.0],
        ] {
            check_parity(&ctx, input, output, m)?;
        }
    }
    Ok(())
}

#[test]
fn bit_exact_for_rotations_including_right_angle_edges_and_hd() -> TestResult {
    let ctx = MetalContext::system_default()?;
    // At 90 degrees the tiny negative cosine must not erase the last row.
    for angle in [37.0, 90.0, 180.0, 270.0] {
        let m = get_rotation_matrix2d((8.0, 8.0), angle, 1.0);
        check_parity(&ctx, [17, 17], [17, 17], m)?;
    }
    let hd = [1920, 1080];
    check_parity(
        &ctx,
        hd,
        hd,
        get_rotation_matrix2d((959.5, 539.5), 37.0, 0.85),
    )
}

#[test]
fn bit_exact_for_subnormal_pixels_under_identity_and_fractional_shift() -> TestResult {
    let ctx = MetalContext::system_default()?;
    let pos = f32::from_bits(1);
    let neg = f32::from_bits(0x8000_0001);
    let largest = f32::from_bits(0x007f_ffff);
    let data = vec![
        pos, neg, largest, neg, largest, pos, largest, pos, neg, pos, largest, neg,
    ];
    let src = Rgb::new([2, 2].into(), data)?;
    for (output, m) in [
        ([2, 2], IDENTITY),
        ([1, 1], [1.0, 0.0, -0.5, 0.0, 1.0, -0.5]),
    ] {
        check_image_with(&ctx, &src, output, m, |cpu, metal| {
            metal.to_bits() == cpu.to_bits() || metal == 0.0
        })?;
    }
    Ok(())
}

#[test]
fn preserves_negative_zero_at_the_left_edge() -> TestResult {
    let ctx = MetalContext::system_default()?;
    // At (0, 0), all four weighted terms are negative zero only if fx keeps its sign.
    let data = [-0.0, 1.0, -1.0, 1.0]
        .into_iter()
        .flat_map(|v| [v; 3])
        .collect();
    let src = Rgb::new([2, 2].into(), data)?;
    let flip = [-1.0, -0.0, -0.0, 0.0, 1.0, -0.0];
    check_image(&ctx, &src, [1, 1], flip)
}

#[test]
fn bit_exact_for_empty_extents() -> TestResult {
    let ctx = MetalContext::system_default()?;
    for empty in [[0, 0], [0, 5], [3, 0]] {
        check_parity(&ctx, empty, empty, IDENTITY)?;
        check_parity(&ctx, empty, [7, 9], IDENTITY)?;
        check_parity(&ctx, [3, 5], empty, IDENTITY)?;
    }
    Ok(())
}

#[test]
fn preserves_trailing_guard_for_warp_and_zero_fill() -> TestResult {
    const GUARD: [f32; 64] = [SENTINEL; 64];
    let ctx = MetalContext::system_default()?;
    let n = SIZE.checked_len(3)?;
    for size in [SIZE, EMPTY] {
        let src = Rgb::from_size_val(size, 37.0)?.to_metal(&ctx)?;
        let mut storage = kornia_tensor::zeros_metal::<f32, 3>([1, 1, n + GUARD.len()], &ctx)?;
        storage.metal_host_view_mut()?.fill(SENTINEL);
        let layout = (storage.shape, storage.strides);
        storage.shape = [SIZE.height, SIZE.width, 3];
        storage.strides = [SIZE.width * 3, 3, 1];
        let mut dst = Image(storage);
        warp_affine(&src, &mut dst, &IDENTITY, Bilinear)?;
        (dst.0.shape, dst.0.strides) = layout;
        let (pixels, guard) = dst.0.metal_host_view()?.split_at(n);
        let expected = if size == EMPTY { 0.0 } else { 37.0 };
        assert!(pixels.iter().all(|&v| v == expected));
        assert_eq!(guard, GUARD);
    }
    Ok(())
}

#[test]
fn rejects_invalid_inverses_without_writing_output() -> TestResult {
    let ctx = MetalContext::system_default()?;
    let mut dst = Rgb::from_size_val(SIZE, SENTINEL)?.to_metal(&ctx)?;
    for size in [SIZE, EMPTY] {
        let src = Rgb::zeros_metal(size, &ctx)?;
        for m in [
            SINGULAR,
            [f32::INFINITY, 0.0, 0.0, 0.0, 1.0, 0.0],
            [1e30, 0.0, 0.0, 0.0, 1e30, 0.0],
            [0.5, 0.0, f32::MAX, 0.0, 1.0, 0.0],
        ] {
            assert!(matches!(
                warp_affine(&src, &mut dst, &m, Bilinear),
                Err(ImageError::CannotComputeDeterminant)
            ));
            assert!(dst.metal_host_view()?.iter().all(|&v| v == SENTINEL));
        }
    }
    Ok(())
}

#[test]
fn checks_determinant_before_unsupported_modes_and_channels() -> TestResult {
    let ctx = MetalContext::system_default()?;
    let rgb = Rgb::zeros_metal(SIZE, &ctx)?;
    let mut dst = Rgb::zeros_metal(SIZE, &ctx)?;
    let gray = Image::<f32, 1>::zeros_metal(SIZE, &ctx)?;
    let mut gray_dst = Image::<f32, 1>::zeros_metal(SIZE, &ctx)?;
    for result in [
        warp_affine(&rgb, &mut dst, &SINGULAR, Nearest),
        warp_affine(&gray, &mut gray_dst, &SINGULAR, Bilinear),
    ] {
        assert!(matches!(result, Err(ImageError::CannotComputeDeterminant)));
    }
    for result in [
        warp_affine(&rgb, &mut dst, &IDENTITY, Nearest),
        warp_affine(&gray, &mut gray_dst, &IDENTITY, Bilinear),
    ] {
        assert!(matches!(result, Err(ImageError::Metal(_))));
    }
    Ok(())
}

#[test]
fn rejects_mixed_residency_in_both_directions() -> TestResult {
    let ctx = MetalContext::system_default()?;
    let mut host = Rgb::from_size_val(SIZE, 0.0)?;
    let mut gpu = host.to_metal(&ctx)?;
    assert!(matches!(
        warp_affine(&host, &mut gpu, &IDENTITY, Bilinear),
        Err(ImageError::MixedResidency)
    ));
    assert!(matches!(
        warp_affine(&gpu, &mut host, &IDENTITY, Bilinear),
        Err(ImageError::MixedResidency)
    ));
    Ok(())
}

#[test]
fn rejects_foreign_context_even_on_empty_grids() -> TestResult {
    let a = MetalContext::system_default()?;
    let b = MetalContext::system_default()?;
    for (input, output) in [(SIZE, SIZE), (SIZE, EMPTY), (EMPTY, SIZE), (EMPTY, EMPTY)] {
        let src = Rgb::zeros_metal(input, &a)?;
        let mut dst = Rgb::from_size_val(output, SENTINEL)?.to_metal(&b)?;
        assert!(matches!(
            warp_affine(&src, &mut dst, &IDENTITY, Bilinear),
            Err(ImageError::Metal(_))
        ));
        assert!(dst.metal_host_view()?.iter().all(|&v| v == SENTINEL));
    }
    Ok(())
}

#[test]
fn rejects_oversized_grid_dimensions_and_invalid_layouts() -> TestResult {
    let ctx = MetalContext::system_default()?;
    let mut src = Rgb::zeros_metal(SIZE, &ctx)?;
    let mut dst = Rgb::zeros_metal(SIZE, &ctx)?;
    dst.0.shape[0] = u32::MAX as usize;
    assert!(matches!(
        warp_affine(&src, &mut dst, &IDENTITY, Bilinear),
        Err(ImageError::Metal(_))
    ));
    dst.0.shape[0] = SIZE.height + 1;
    assert!(matches!(
        warp_affine(&src, &mut dst, &IDENTITY, Bilinear),
        Err(ImageError::InvalidImageShape(_))
    ));
    dst.0.shape[0] = SIZE.height;
    src.0.shape[0] = u32::MAX as usize + 1;
    assert!(matches!(
        warp_affine(&src, &mut dst, &IDENTITY, Bilinear),
        Err(ImageError::Metal(_))
    ));
    src.0.shape[0] = SIZE.height;
    src.0.shape[2] = 1;
    assert!(matches!(
        warp_affine(&src, &mut dst, &IDENTITY, Bilinear),
        Err(ImageError::InvalidChannelShape(1, 3))
    ));
    src.0.shape[2] = 3;
    dst.0.strides[0] += 1;
    assert!(matches!(
        warp_affine(&src, &mut dst, &IDENTITY, Bilinear),
        Err(ImageError::ImageDataNotContiguous)
    ));
    Ok(())
}
