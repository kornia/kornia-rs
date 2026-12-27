#![cfg(all(feature = "metal", target_vendor = "apple"))]

use kornia_image::{
    color_spaces::Rgb8,
    metal::{MetalContext, MetalElement},
    Image, ImageError, ImageSize,
};
use kornia_tensor::{Backend, MemoryDomain, TensorError};
use std::{
    error::Error,
    fmt::Debug,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
};

const SIZE: ImageSize = ImageSize {
    width: 5,
    height: 3,
};

fn check_zeros<T: MetalElement + Debug + PartialEq, const C: usize>(
    ctx: &MetalContext,
    zero: T,
    value: T,
) -> Result<(), ImageError> {
    let mut img = Image::<T, C>::zeros_metal(SIZE, ctx)?;
    assert_eq!(img.0.storage.backend(), Backend::Metal);
    assert_eq!(img.0.storage.domain(), MemoryDomain::Device { id: 0 });
    assert_eq!(img.size(), SIZE);
    assert_eq!(img.rows(), SIZE.height);
    assert_eq!(img.cols(), SIZE.width);
    assert_eq!(img.num_channels(), C);
    assert!(img.metal_context().is_some());

    assert!(catch_unwind(AssertUnwindSafe(|| img.as_slice())).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        img.as_slice_mut();
    }))
    .is_err());

    let view = img.metal_host_view()?;
    assert_eq!(view.len(), SIZE.height * SIZE.width * C);
    assert!(view.iter().all(|&v| v == zero));
    assert!(ptr::eq(view.as_ptr(), img.0.storage.as_ptr()));

    img.metal_host_view_mut()?[0] = value;
    let host = img.metal_to_host()?;
    assert_eq!(host.0.storage.backend(), Backend::Host);
    assert_eq!(host.size(), SIZE);
    assert_eq!(host.as_slice(), img.metal_host_view()?);
    img.metal_host_view_mut()?[0] = zero;
    assert_eq!(host.as_slice()[0], value);
    Ok(())
}

#[test]
fn zeros_gate_host_access_and_download_independent_pixels() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    check_zeros::<u8, 3>(&ctx, 0, 255)?;
    check_zeros::<f32, 1>(&ctx, 0.0, -1.5)?;
    Ok(())
}

#[test]
fn rgb_round_trip_preserves_interleaved_layout() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let pixels: Vec<u8> = (0..45).collect();
    let rgb = Rgb8::from_size_vec(SIZE, pixels)?;
    let mut device = Rgb8(rgb.to_metal(&ctx)?);
    assert!(device.metal_context().is_some());
    assert_eq!(device.shape, [3, 5, 3]);
    assert_eq!(device.strides, [15, 3, 1]);
    assert_eq!(device.metal_host_view()?, rgb.as_slice());
    let host = device.metal_to_host()?;
    assert_eq!(host.size(), SIZE);
    assert_eq!(host.as_slice(), rgb.as_slice());
    device.metal_host_view_mut()?[1] = 99;
    assert_eq!(device.metal_host_view()?[1], 99);
    assert_eq!(rgb.as_slice()[1], 1);
    Ok(())
}

#[test]
fn float_round_trip_preserves_signed_zero_and_nan_payload() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let bits = [(-0.0_f32).to_bits(), 0x7fc0_1234];
    let size = ImageSize {
        width: 2,
        height: 1,
    };
    let src = Image::<f32, 1>::new(size, bits.map(f32::from_bits).to_vec())?;
    let host = src.to_metal(&ctx)?.metal_to_host()?;
    assert_eq!(
        host.as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        bits
    );
    Ok(())
}

#[test]
fn zero_width_or_height_keeps_shape_and_empty_views() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    for size in [
        ImageSize {
            width: 0,
            height: 4,
        },
        ImageSize {
            width: 4,
            height: 0,
        },
    ] {
        let host = Image::<f32, 3>::new(size, vec![])?;
        for mut img in [Image::zeros_metal(size, &ctx)?, host.to_metal(&ctx)?] {
            assert_eq!(img.size(), size);
            assert!(!img.0.storage.as_ptr().is_null());
            assert!(img.metal_host_view()?.is_empty());
            assert!(img.metal_host_view_mut()?.is_empty());
            let copy = img.metal_to_host()?;
            assert_eq!(copy.size(), size);
            assert!(copy.as_slice().is_empty());
        }
    }
    Ok(())
}

#[test]
fn host_image_has_no_metal_storage() -> Result<(), ImageError> {
    let mut host = Image::<u8, 3>::from_size_val(SIZE, 0)?;
    assert!(host.metal_context().is_none());
    assert!(matches!(host.metal_host_view(), Err(ImageError::Metal(_))));
    assert!(matches!(
        host.metal_host_view_mut(),
        Err(ImageError::Metal(_))
    ));
    assert!(matches!(host.metal_to_host(), Err(ImageError::Metal(_))));
    Ok(())
}

#[test]
fn allocation_preserves_shape_overflow() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let size = ImageSize {
        width: usize::MAX,
        height: 2,
    };
    assert!(matches!(
        Image::<u8, 3>::zeros_metal(size, &ctx),
        Err(ImageError::InvalidImageShape(TensorError::ShapeOverflow(_)))
    ));
    Ok(())
}

#[test]
fn upload_and_view_reject_non_contiguous_strides() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let mut host = Image::<u8, 3>::from_size_val(SIZE, 0)?;
    let mut device = host.to_metal(&ctx)?;
    host.0.strides = [3, 9, 1];
    device.0.strides = host.0.strides;
    assert!(matches!(
        host.to_metal(&ctx),
        Err(ImageError::InvalidImageShape(TensorError::InvalidLayout(_)))
    ));
    assert!(matches!(
        device.metal_host_view(),
        Err(ImageError::InvalidImageShape(TensorError::InvalidLayout(_)))
    ));
    Ok(())
}

#[cfg(feature = "dlpack")]
#[test]
fn dlpack_export_rejects_metal() -> Result<(), Box<dyn Error>> {
    let ctx = MetalContext::system_default()?;
    let img = Image::<u8, 3>::zeros_metal(SIZE, &ctx)?;
    let panic = catch_unwind(AssertUnwindSafe(|| {
        kornia_image::dlpack::image_to_dlpack(img)
    }))
    .expect_err("exporting a Metal image must panic");
    assert!(panic
        .downcast_ref::<String>()
        .is_some_and(|msg| msg.contains("does not support backend Metal")));
    Ok(())
}
