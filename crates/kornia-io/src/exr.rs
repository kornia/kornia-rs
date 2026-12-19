use std::{
    fs::File,
    io::{self, BufReader},
    path::Path,
};

use exr::prelude::{read, ReadChannels, ReadLayers};
use kornia_image::{color_spaces::Rgbf32, ImageSize};

use crate::{
    error::IoError,
    limits::{alloc_image, check_image_dimensions},
};

/// Reads the highest-resolution data window of the first OpenEXR layer with RGB channels.
///
/// Returns interleaved RGB samples as `f32` without color conversion, normalization, or
/// clamping. The output starts at the data window's origin and omits alpha and extra channels.
///
/// # Errors
///
/// Returns an error if the file cannot be read or decoded, has no supported RGB layer,
/// declares dimensions above the decoder's image size limit in any layer, or the output
/// cannot be allocated. The decoder reads block-offset tables for all layers, including
/// layers whose pixels it skips.
///
/// # Example
///
/// ```no_run
/// use kornia_io::exr::read_image_exr_rgb32f;
///
/// # fn main() -> Result<(), kornia_io::error::IoError> {
/// let image = read_image_exr_rgb32f("scene.exr")?;
/// println!("{}x{}", image.width(), image.height());
/// # Ok(())
/// # }
/// ```
pub fn read_image_exr_rgb32f(file_path: impl AsRef<Path>) -> Result<Rgbf32, IoError> {
    let file = BufReader::new(File::open(file_path)?);
    let chunks = exr::block::read(file, true).map_err(exr_io_error)?;
    // Bound layer dimensions before exr reads the offset tables for every layer.
    for header in chunks.headers() {
        check_image_dimensions(header.layer_size.width(), header.layer_size.height())?;
    }

    let decoded = read()
        .no_deep_data()
        .largest_resolution_level()
        .rgb_channels(
            |size, _| {
                alloc_image::<f32, 3>(ImageSize {
                    width: size.width(),
                    height: size.height(),
                })
            },
            |image, position, (r, g, b)| {
                if let Ok(image) = image {
                    let offset = (position.y() * image.width() + position.x()) * 3;
                    image.as_slice_mut()[offset..offset + 3].copy_from_slice(&[r, g, b]);
                }
            },
        )
        .first_valid_layer()
        .all_attributes()
        .pedantic()
        .non_parallel()
        .from_chunks(chunks)
        .map_err(exr_io_error)?;

    decoded.layer_data.channel_data.pixels.map(Rgbf32)
}

/// Preserves underlying I/O errors and maps EXR decoding failures to invalid data.
fn exr_io_error(error: exr::error::Error) -> IoError {
    match error {
        exr::error::Error::Io(error) => error.into(),
        error => io::Error::new(io::ErrorKind::InvalidData, error).into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_hdr_samples_in_row_major_rgb_order() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rgb.exr");
        let pixels = [
            (2.5f32, 0.125f32, -0.5f32),
            (0.0, 3.25, 0.75),
            (-2.0, 0.25, 4.0),
            (1.5, -0.25, 0.0),
            (0.125, 5.5, 1.0),
            (-1.0, 2.0, 6.0),
        ];
        exr::prelude::write_rgb_file(&path, 3, 2, |x, y| pixels[y * 3 + x])?;

        let image = read_image_exr_rgb32f(path)?;
        assert_eq!((image.width(), image.height()), (3, 2));
        assert_eq!(
            image.as_slice(),
            &[
                2.5, 0.125, -0.5, 0.0, 3.25, 0.75, -2.0, 0.25, 4.0, 1.5, -0.25, 0.0, 0.125, 5.5,
                1.0, -1.0, 2.0, 6.0,
            ]
        );
        Ok(())
    }

    #[test]
    fn reports_missing_and_invalid_exr_files() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("invalid.exr");
        assert!(matches!(
            read_image_exr_rgb32f(&path),
            Err(IoError::FileError(error)) if error.kind() == io::ErrorKind::NotFound
        ));
        std::fs::write(&path, b"invalid image")?;
        assert!(matches!(
            read_image_exr_rgb32f(path),
            Err(IoError::FileError(error)) if error.kind() == io::ErrorKind::InvalidData
        ));
        Ok(())
    }
}
