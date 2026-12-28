//! Classify image pairs without transferring pixels between backends.

use kornia_image::{Image, ImageError};
use kornia_tensor::{Backend, MetalContext, MetalElement, MetalError};

pub(crate) enum Residency<'a> {
    NotMetal,
    Metal(&'a MetalContext),
}

pub(crate) fn is_device<T, const C: usize>(img: &Image<T, C>) -> bool {
    img.0.storage.domain().is_device_accessible()
}

pub(crate) fn check_packed<T, const C: usize>(img: &Image<T, C>) -> Result<(), ImageError> {
    if img.0.shape[2] != C {
        return Err(ImageError::InvalidChannelShape(img.0.shape[2], C));
    }
    if !img.0.is_standard_layout() {
        return Err(ImageError::ImageDataNotContiguous);
    }
    img.0.check_layout()?;
    Ok(())
}

pub(crate) fn checked_u32(value: usize, field: &str) -> Result<u32, ImageError> {
    u32::try_from(value).map_err(|_| ImageError::Metal(format!("{field} exceeds u32")))
}

pub(crate) fn metal_err(err: MetalError) -> ImageError {
    match err {
        MetalError::Tensor(te) => ImageError::InvalidImageShape(te),
        other => ImageError::Metal(other.to_string()),
    }
}

pub(crate) fn pair_residency<'a, T: MetalElement, U, const C: usize, const D: usize>(
    src: &'a Image<T, C>,
    dst: &Image<U, D>,
) -> Result<Residency<'a>, ImageError> {
    match (is_device(src), is_device(dst)) {
        (false, false) => Ok(Residency::NotMetal),
        (true, true) => match (src.0.storage.backend(), dst.0.storage.backend()) {
            (Backend::Metal, Backend::Metal) => {
                // dispatch_1d checks both buffers against this context, even for an empty grid.
                let ctx = src
                    .metal_context()
                    .ok_or_else(|| ImageError::Metal("missing source context".into()))?;
                Ok(Residency::Metal(ctx))
            }
            // Let a subsequent try_device! handle CUDA pairs.
            (Backend::Cuda, Backend::Cuda) => Ok(Residency::NotMetal),
            _ => Err(ImageError::MixedResidency),
        },
        _ => Err(ImageError::MixedResidency),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_image::ImageSize;
    use kornia_tensor::MemoryDomain;
    use std::{error::Error, ptr, sync::Arc};

    const EMPTY: ImageSize = ImageSize {
        width: 0,
        height: 0,
    };

    fn fake_cuda() -> Result<Image<u8, 1>, ImageError> {
        // SAFETY: The empty resource needs only a non-null, aligned pointer.
        // Dispatch reads its device metadata without accessing any pixels.
        let cuda = unsafe {
            Image::from_borrowed(
                EMPTY,
                ptr::dangling(),
                MemoryDomain::Device { id: 0 },
                Arc::new(()),
            )?
        };
        assert_eq!(cuda.0.storage.backend(), Backend::Cuda);
        Ok(cuda)
    }

    #[test]
    fn cuda_pairs_fall_through() -> Result<(), ImageError> {
        let cuda = fake_cuda()?;
        assert!(matches!(
            pair_residency(&cuda, &cuda),
            Ok(Residency::NotMetal)
        ));
        Ok(())
    }

    #[test]
    fn rejects_mixed_metal_pairs() -> Result<(), Box<dyn Error>> {
        let cuda = fake_cuda()?;
        let metal = Image::<u8, 1>::zeros_metal(EMPTY, &MetalContext::system_default()?)?;
        let host = Image::<u8, 1>::from_size_val(EMPTY, 0)?;
        for (src, dst) in [
            (&metal, &cuda),
            (&cuda, &metal),
            (&metal, &host),
            (&host, &metal),
        ] {
            assert!(matches!(
                pair_residency(src, dst),
                Err(ImageError::MixedResidency)
            ));
        }
        Ok(())
    }
}
