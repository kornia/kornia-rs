#![cfg(all(feature = "metal", target_vendor = "apple"))]

use kornia_image::{metal::MetalContext, Image, ImageError, ImageSize};
use kornia_imgproc::color::{gray_from_rgb, gray_from_rgb_u8};
use std::error::Error;

const SIZE: ImageSize = ImageSize {
    width: 3,
    height: 5,
};

fn check_parity(ctx: &MetalContext, size: ImageSize) -> Result<(), ImageError> {
    let n = size.width * size.height;
    let data = (0..3 * n).map(|i| (i * 73 + i / 11 + 29) as u8).collect();
    let src = Image::<u8, 3>::new(size, data)?;
    let mut expected = Image::<u8, 1>::from_size_val(size, 0)?;
    gray_from_rgb(&src, &mut expected)?;

    let src = src.to_metal(ctx)?;
    let mut dst = Image::<u8, 1>::zeros_metal(size, ctx)?;
    gray_from_rgb(&src, &mut dst)?;
    assert_eq!(dst.metal_host_view()?, expected.as_slice(), "{size}");
    Ok(())
}

#[test]
fn byte_exact_for_odd_thin_hd_and_empty_images() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    for (width, height) in [
        (1, 1),
        (3, 5),
        (17, 13),
        (257, 19),
        (1, 65),
        (65, 1),
        (1920, 1080),
        (0, 0),
        (0, 4),
    ] {
        check_parity(&ctx, ImageSize { width, height })?;
    }
    Ok(())
}

#[test]
fn preserves_output_guard() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let src = Image::<u8, 3>::from_size_val(SIZE, 37)?;
    let mut expected = Image::<u8, 1>::from_size_val(SIZE, 0)?;
    gray_from_rgb(&src, &mut expected)?;

    const GUARD: [u8; 64] = [0xA5; 64];
    let n = expected.as_slice().len();
    let full = ImageSize {
        width: n + GUARD.len(),
        height: 1,
    };
    let mut dst = Image::<u8, 1>::zeros_metal(full, &ctx)?;
    dst.metal_host_view_mut()?[n..].copy_from_slice(&GUARD);

    // Narrow the logical image, then restore the full view to inspect the guard.
    let layout = (dst.0.shape, dst.0.strides);
    (dst.0.shape, dst.0.strides) = (expected.0.shape, expected.0.strides);
    gray_from_rgb_u8(&src.to_metal(&ctx)?, &mut dst)?;
    (dst.0.shape, dst.0.strides) = layout;
    let (pixels, guard) = dst.metal_host_view()?.split_at(n);
    assert_eq!(pixels, expected.as_slice());
    assert_eq!(guard, GUARD);
    Ok(())
}

#[test]
fn rejects_size_and_residency_mismatches() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let host = Image::<u8, 3>::from_size_val(SIZE, 0)?;
    let src = host.to_metal(&ctx)?;
    let mut dst = Image::<u8, 1>::zeros_metal(SIZE, &ctx)?;
    let mut host_dst = Image::<u8, 1>::from_size_val(SIZE, 0)?;
    assert!(matches!(
        gray_from_rgb(&src, &mut host_dst),
        Err(ImageError::MixedResidency)
    ));
    assert!(matches!(
        gray_from_rgb(&host, &mut dst),
        Err(ImageError::MixedResidency)
    ));
    for size in [
        ImageSize { width: 1, ..SIZE },
        ImageSize {
            width: 5,
            height: 3,
        },
    ] {
        let mut mismatched = Image::<u8, 1>::zeros_metal(size, &ctx)?;
        assert!(matches!(
            gray_from_rgb(&src, &mut mismatched),
            Err(ImageError::InvalidImageSize(..))
        ));
    }
    Ok(())
}

#[test]
fn rejects_oversized_grid_and_short_storage_before_launch() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let mut src = Image::<u8, 3>::zeros_metal(SIZE, &ctx)?;
    let mut dst = Image::<u8, 1>::zeros_metal(SIZE, &ctx)?;
    // Changing the row count keeps the strides packed without allocating a huge buffer.
    src.0.shape[0] = u32::MAX as usize;
    dst.0.shape[0] = src.0.shape[0];
    assert!(matches!(
        gray_from_rgb(&src, &mut dst),
        Err(ImageError::Metal(message)) if message == "pixel count exceeds u32"
    ));
    src.0.shape[0] = SIZE.height + 1;
    dst.0.shape[0] = src.0.shape[0];
    assert!(matches!(
        gray_from_rgb(&src, &mut dst),
        Err(ImageError::InvalidImageShape(_))
    ));
    Ok(())
}

#[test]
fn rejects_foreign_context_even_for_empty_images() -> Result<(), Box<dyn Error>> {
    let a = MetalContext::system_default()?;
    let b = MetalContext::system_default()?;
    for size in [SIZE, ImageSize { width: 0, ..SIZE }] {
        let src = Image::<u8, 3>::zeros_metal(size, &a)?;
        let mut dst = Image::<u8, 1>::zeros_metal(size, &b)?;
        assert!(matches!(
            gray_from_rgb(&src, &mut dst),
            Err(ImageError::Metal(_))
        ));
    }
    Ok(())
}

#[test]
fn unsupported_f32_cannot_read_metal_pixels_on_cpu() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let src = Image::<f32, 3>::zeros_metal(SIZE, &ctx)?;
    let mut dst = Image::<f32, 1>::zeros_metal(SIZE, &ctx)?;
    assert!(matches!(
        gray_from_rgb(&src, &mut dst),
        Err(ImageError::UnsupportedDevice)
    ));
    Ok(())
}
