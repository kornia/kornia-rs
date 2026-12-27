#![cfg(all(feature = "metal", target_vendor = "apple"))]

use kornia_image::{metal::MetalContext, Image, ImageError, ImageSize};
use kornia_imgproc::{
    interpolation::InterpolationMode::{self, Bilinear},
    resize::resize_fast_u8,
};
use std::error::Error;

type Rgb = Image<u8, 3>;

fn size(width: usize, height: usize) -> ImageSize {
    ImageSize { width, height }
}

fn input(s: ImageSize) -> Result<Rgb, ImageError> {
    let data = (0..s.checked_len(3)?)
        .map(|i| (i * 73 + i / 11 + 29) as u8)
        .collect();
    Rgb::new(s, data)
}

#[test]
fn matches_host_and_preserves_guard() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    for (sw, sh, dw, dh) in [
        (3, 5, 5, 3),
        (5, 3, 17, 11),
        (2, 2, 1, 1),
        (17, 13, 1, 65),
        (17, 13, 65, 1),
        (257, 19, 37, 27),
        (19, 7, 19, 7),
        (38, 14, 19, 7),
        (19, 7, 38, 14),
        (1920, 1080, 1280, 720),
        (960, 540, 1920, 1080),
        (1920, 1080, 960, 540),
        (0, 4, 0, 4),
        (1, 1, 4, 0),
        (3, 5, 0, 0),
    ] {
        let src = input(size(sw, sh))?;
        let mut expected = Rgb::from_size_val(size(dw, dh), 0)?;
        resize_fast_u8(&src, &mut expected, Bilinear)?;
        let n = expected.as_slice().len();
        // Keep at least 64 guard bytes after the packed RGB view.
        let mut dst = Rgb::zeros_metal(size(dw * dh + 22, 1), &ctx)?;
        dst.metal_host_view_mut()?[n..].fill(0xa5);
        let layout = (dst.0.shape, dst.0.strides);
        (dst.0.shape, dst.0.strides) = (expected.0.shape, expected.0.strides);
        resize_fast_u8(&src.to_metal(&ctx)?, &mut dst, Bilinear)?;
        (dst.0.shape, dst.0.strides) = layout;
        let (actual, guard) = dst.metal_host_view()?.split_at(n);
        assert_eq!(actual, expected.as_slice(), "{sw}x{sh} -> {dw}x{dh}");
        assert_eq!(guard, [0xa5; 66]);
    }
    Ok(())
}

#[test]
fn empty_output_skips_unused_extents_but_checks_contexts() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let other = MetalContext::system_default()?;
    let big = u32::MAX as usize + 1;
    for (from, to) in [
        (size(big, 0), size(0, 4)),
        (size(0, big), size(4, 0)),
        (size(3, 5), size(big, 0)),
        (size(3, 5), size(0, big)),
    ] {
        let src = input(from)?;
        let mut dst = input(to)?;
        resize_fast_u8(&src, &mut dst, Bilinear)?;
        let device = src.to_metal(&ctx)?;
        resize_fast_u8(&device, &mut dst.to_metal(&ctx)?, Bilinear)?;
        assert!(matches!(
            resize_fast_u8(&device, &mut dst.to_metal(&other)?, Bilinear),
            Err(ImageError::Metal(message)) if message.contains("contexts differ")
        ));
    }
    Ok(())
}

#[test]
fn matches_host_size_errors() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let big = u32::MAX as usize + 1;
    for s in [
        size(0, 3),
        size(3, 0),
        size(1, 4),
        size(4, 1),
        size(big, 0),
        size(0, big),
    ] {
        let src = input(s)?;
        let mut dst = input(size(3, 5))?;
        let host = resize_fast_u8(&src, &mut dst, Bilinear);
        let gpu = resize_fast_u8(&src.to_metal(&ctx)?, &mut dst.to_metal(&ctx)?, Bilinear);
        assert!(matches!(host, Err(ImageError::InvalidImageSize(..))));
        assert!(matches!(gpu, Err(ImageError::InvalidImageSize(..))));
        assert_eq!(host.unwrap_err().to_string(), gpu.unwrap_err().to_string());
    }
    Ok(())
}

#[test]
fn rejects_unsupported_modes_and_channels() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let s = size(3, 5);
    let src = Rgb::zeros_metal(s, &ctx)?;
    let mut dst = Rgb::zeros_metal(s, &ctx)?;
    for mode in [
        InterpolationMode::Nearest,
        InterpolationMode::Bicubic,
        InterpolationMode::Lanczos,
    ] {
        assert!(matches!(
            resize_fast_u8(&src, &mut dst, mode),
            Err(ImageError::Metal(_))
        ));
    }
    let rgba = Image::<u8, 4>::zeros_metal(s, &ctx)?;
    let mut out = Image::<u8, 4>::zeros_metal(s, &ctx)?;
    assert!(matches!(
        resize_fast_u8(&rgba, &mut out, Bilinear),
        Err(ImageError::Metal(_))
    ));
    let gray = Image::<u8, 1>::zeros_metal(s, &ctx)?;
    let mut out = Image::<u8, 1>::zeros_metal(s, &ctx)?;
    assert!(matches!(
        resize_fast_u8(&gray, &mut out, Bilinear),
        Err(ImageError::Metal(_))
    ));
    Ok(())
}

#[test]
fn rejects_mixed_and_foreign_even_when_empty() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let other = MetalContext::system_default()?;
    for s in [size(3, 5), size(0, 4)] {
        let mut host = input(s)?;
        let mut src = host.to_metal(&ctx)?;
        let mut dst = host.to_metal(&other)?;
        assert!(matches!(
            resize_fast_u8(&host, &mut src, Bilinear),
            Err(ImageError::MixedResidency)
        ));
        assert!(matches!(
            resize_fast_u8(&src, &mut host, Bilinear),
            Err(ImageError::MixedResidency)
        ));
        assert!(matches!(
            resize_fast_u8(&src, &mut dst, Bilinear),
            Err(ImageError::Metal(_))
        ));
    }
    Ok(())
}

#[test]
fn rejects_oversized_grid_and_invalid_layouts() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let mut src = Rgb::zeros_metal(size(3, 5), &ctx)?;
    let mut dst = Rgb::zeros_metal(size(3, 5), &ctx)?;
    src.0.shape[0] = u32::MAX as usize + 1;
    assert!(matches!(
        resize_fast_u8(&src, &mut dst, Bilinear),
        Err(ImageError::Metal(_))
    ));
    src.0.shape[0] = 5;
    dst.0.shape[0] = u32::MAX as usize;
    assert!(matches!(
        resize_fast_u8(&src, &mut dst, Bilinear),
        Err(ImageError::Metal(_))
    ));
    dst.0.shape[0] = 6;
    assert!(matches!(
        resize_fast_u8(&src, &mut dst, Bilinear),
        Err(ImageError::InvalidImageShape(_))
    ));
    dst.0.shape[0] = 5;
    src.0.shape[0] = 6;
    assert!(matches!(
        resize_fast_u8(&src, &mut dst, Bilinear),
        Err(ImageError::InvalidImageShape(_))
    ));
    src.0.shape[0] = 5;
    src.0.strides[0] += 1;
    assert!(matches!(
        resize_fast_u8(&src, &mut dst, Bilinear),
        Err(ImageError::ImageDataNotContiguous)
    ));
    Ok(())
}

#[test]
#[ignore = "manual resident-buffer timing on physical hardware"]
fn resident_timing() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let src = input(size(1920, 1080))?.to_metal(&ctx)?;
    for (w, h) in [(1280, 720), (960, 540), (3840, 2160)] {
        let mut dst = Rgb::zeros_metal(size(w, h), &ctx)?;
        let mut samples = Vec::new();
        for i in 0..35 {
            let start = std::time::Instant::now();
            resize_fast_u8(&src, &mut dst, Bilinear)?;
            ctx.synchronize()?;
            if i >= 4 {
                samples.push(start.elapsed());
            }
        }
        samples.sort_unstable();
        println!(
            "{} 1920x1080 -> {w}x{h} median {:?}",
            ctx.device_name(),
            samples[15]
        );
    }
    Ok(())
}
