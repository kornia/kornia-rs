use crate::{
    error::IoError,
    limits::{alloc_image, check_image_dimensions},
};
use kornia_image::{Image, ImageError, ImageSize};
use std::{path::Path, sync::Mutex};
use turbojpeg;

/// Re-exported so callers don't need a direct ``turbojpeg`` dep just to
/// call [`JpegTurboEncoder::set_subsamp`].
pub use turbojpeg::Subsamp;

/// Error types for the JPEG module.
#[derive(thiserror::Error, Debug)]
pub enum JpegTurboError {
    /// Error when the JPEG compressor cannot be created.
    #[error("Something went wrong with the JPEG compressor")]
    TurboJpegError(#[from] turbojpeg::Error),

    /// Error when the image data is not contiguous.
    #[error("Image data is not contiguous")]
    ImageDataNotContiguous,

    /// Error to create the image.
    #[error("Failed to create image")]
    ImageCreationError(#[from] ImageError),

    /// Error when mutex is poisoned.
    #[error("Mutex is poisoned")]
    MutexPoisoned,

    /// The pixel buffer length does not match `width * height * channels`.
    #[error("pixel buffer length {got} != expected {expected}")]
    InvalidBufferLength {
        /// Actual slice length.
        got: usize,
        /// Length implied by the given `ImageSize` and channel count.
        expected: usize,
    },

    /// The JPEG header declares more pixels than [`crate::limits::MAX_IMAGE_PIXELS`].
    #[error("JPEG of {width}x{height} exceeds the maximum of {max_pixels} pixels")]
    ImageTooLarge {
        /// Declared width in pixels.
        width: usize,
        /// Declared height in pixels.
        height: usize,
        /// Maximum number of pixels allowed.
        max_pixels: usize,
    },

    /// Failed to allocate the output buffer.
    #[error("Failed to allocate {0} bytes for the decoded image")]
    AllocationFailed(usize),

    /// I/O error, e.g. when reading a JPEG file from disk.
    #[error(transparent)]
    IoError(#[from] std::io::Error),
}

impl JpegTurboError {
    // Converts the errors of the crate-wide decode limits (`crate::limits`) without
    // losing information. `IoError` cannot be embedded directly since it already
    // wraps `JpegTurboError`.
    fn from_limits(err: IoError) -> Self {
        match err {
            IoError::ImageTooLarge {
                width,
                height,
                max_pixels,
            } => Self::ImageTooLarge {
                width,
                height,
                max_pixels,
            },
            IoError::AllocationFailed(bytes) => Self::AllocationFailed(bytes),
            IoError::ImageCreationError(e) => Self::ImageCreationError(e),
            IoError::JpegTurboError(e) => e,
            other => Self::IoError(std::io::Error::other(other)),
        }
    }
}

/// A JPEG decoder using the turbojpeg library.
///
/// Holds no state: every call uses its own libjpeg-turbo handle, so threads can share one decoder
/// and decode at the same time, and an invalid file cannot affect the next one.
///
/// **Note on migration:** The `Default` trait implementation was removed. Please use [`JpegTurboDecoder::new()`] instead.
pub struct JpegTurboDecoder(());

/// A JPEG encoder using the turbojpeg library.
/// **Note on migration:** The `Default` trait implementation was removed. Please use [`JpegTurboEncoder::new()`] instead.
pub struct JpegTurboEncoder(Mutex<turbojpeg::Compressor>);

// Implementations for ImageDecoder and ImageEncoder

/// Implementation of the ImageEncoder struct.
impl JpegTurboEncoder {
    /// Creates a new `ImageEncoder`.
    ///
    /// # Returns
    ///
    /// A new `ImageEncoder` instance.
    ///
    /// # Panics
    ///
    /// Panics if the compressor cannot be created.
    pub fn new() -> Result<Self, JpegTurboError> {
        let compressor = turbojpeg::Compressor::new()?;
        Ok(Self(Mutex::new(compressor)))
    }

    /// Encodes the given RGB8 image into a JPEG image.
    ///
    /// # Arguments
    ///
    /// * `image` - The image to encode.
    ///
    /// # Returns
    ///
    /// The encoded data as `Vec<u8>`.
    pub fn encode_rgb8(&self, image: &Image<u8, 3>) -> Result<Vec<u8>, JpegTurboError> {
        self.encode_rgb8_slice(image.as_slice(), image.size())
    }

    /// Encodes a borrowed RGB8 pixel slice (`width * height * 3`, row-major, no padding) into a
    /// JPEG image.
    ///
    /// Zero-copy input: turbojpeg reads the slice directly, so no owning [`Image`] has to be
    /// built first. [`encode_rgb8`](Self::encode_rgb8) delegates here.
    ///
    /// # Arguments
    ///
    /// * `pixels` - The RGB8 pixels, row-major `R,G,B` with no row padding.
    /// * `size` - The image dimensions; `pixels.len()` must equal `width * height * 3`.
    pub fn encode_rgb8_slice(
        &self,
        pixels: &[u8],
        size: ImageSize,
    ) -> Result<Vec<u8>, JpegTurboError> {
        let expected = size.checked_len(3)?;
        if pixels.len() != expected {
            return Err(JpegTurboError::InvalidBufferLength {
                got: pixels.len(),
                expected,
            });
        }

        let buf = turbojpeg::Image {
            pixels,
            width: size.width,
            pitch: 3 * size.width,
            height: size.height,
            format: turbojpeg::PixelFormat::RGB,
        };

        Ok(self
            .0
            .lock()
            .map_err(|_| JpegTurboError::MutexPoisoned)?
            .compress_to_vec(buf)?)
    }

    /// Sets the quality of the encoder.
    ///
    /// # Arguments
    ///
    /// * `quality` - The quality to set.
    pub fn set_quality(&self, quality: i32) -> Result<(), JpegTurboError> {
        Ok(self
            .0
            .lock()
            .map_err(|_| JpegTurboError::MutexPoisoned)?
            .set_quality(quality)?)
    }

    /// Sets chroma subsampling: ``Subsamp::None`` is 4:4:4 (no subsampling,
    /// largest files, highest quality), ``Sub2x1`` is 4:2:2, ``Sub2x2`` is
    /// 4:2:0 (half the chroma data, fastest, default for cv2/PIL at q ≤ 95).
    pub fn set_subsamp(&self, subsamp: turbojpeg::Subsamp) -> Result<(), JpegTurboError> {
        self.0
            .lock()
            .map_err(|_| JpegTurboError::MutexPoisoned)?
            .set_subsamp(subsamp)?;
        Ok(())
    }
}

/// Implementation of the ImageDecoder struct.
impl JpegTurboDecoder {
    /// Creates a new `ImageDecoder`.
    ///
    /// # Returns
    ///
    /// A new `ImageDecoder` instance.
    pub fn new() -> Result<Self, JpegTurboError> {
        Ok(Self(()))
    }

    /// Reads the header of a JPEG image.
    ///
    /// # Arguments
    ///
    /// * `jpeg_data` - The JPEG data to read the header from.
    ///
    /// # Returns
    ///
    /// The image size.
    ///
    /// # Errors
    ///
    /// Returns an error if the header cannot be read, or
    /// [`JpegTurboError::ImageTooLarge`] if it declares more pixels than
    /// [`crate::limits::MAX_IMAGE_PIXELS`].
    pub fn read_header(&self, jpeg_data: &[u8]) -> Result<ImageSize, JpegTurboError> {
        Ok(open_jpeg(jpeg_data)?.1)
    }

    /// Decodes the given JPEG data as RGB8 image.
    pub fn decode_rgb8(&self, jpeg_data: &[u8]) -> Result<Image<u8, 3>, JpegTurboError> {
        decode(jpeg_data, turbojpeg::PixelFormat::RGB)
    }

    /// Decodes the given JPEG data as Gray/Mono8 image.
    pub fn decode_gray8(&self, jpeg_data: &[u8]) -> Result<Image<u8, 1>, JpegTurboError> {
        decode(jpeg_data, turbojpeg::PixelFormat::GRAY)
    }

    /// Decodes JPEG bytes as RGB8 into a pre-allocated buffer.
    pub fn decode_rgb8_into(
        &self,
        jpeg_data: &[u8],
        dst: &mut Image<u8, 3>,
    ) -> Result<(), JpegTurboError> {
        decode_into(jpeg_data, dst, turbojpeg::PixelFormat::RGB)
    }

    /// Decodes JPEG bytes as Gray/Mono8 into a pre-allocated buffer.
    pub fn decode_gray8_into(
        &self,
        jpeg_data: &[u8],
        dst: &mut Image<u8, 1>,
    ) -> Result<(), JpegTurboError> {
        decode_into(jpeg_data, dst, turbojpeg::PixelFormat::GRAY)
    }
}

/// Reads the header with a new handle and returns both, for one decode of the same `jpeg_data`.
///
/// The handle must be new. After a header cut short, libjpeg-turbo reports the size of the
/// previous image as a success, for that file or for the next one.
fn open_jpeg(jpeg_data: &[u8]) -> Result<(turbojpeg::Decompressor, ImageSize), JpegTurboError> {
    let mut handle = turbojpeg::Decompressor::new()?;
    let header = handle.read_header(jpeg_data)?;

    // Reject headers declaring more pixels than the decode limit before any allocation.
    check_image_dimensions(header.width, header.height).map_err(JpegTurboError::from_limits)?;

    let size = ImageSize {
        width: header.width,
        height: header.height,
    };
    Ok((handle, size))
}

/// Decodes into a new image. `format` must have `C` channels.
fn decode<const C: usize>(
    jpeg_data: &[u8],
    format: turbojpeg::PixelFormat,
) -> Result<Image<u8, C>, JpegTurboError> {
    let (mut handle, size) = open_jpeg(jpeg_data)?;
    let mut dst = alloc_image(size).map_err(JpegTurboError::from_limits)?;
    decompress(&mut handle, jpeg_data, &mut dst, format)?;
    Ok(dst)
}

/// Decodes into `dst`, which must have the size of the JPEG. `format` must have `C` channels.
fn decode_into<const C: usize>(
    jpeg_data: &[u8],
    dst: &mut Image<u8, C>,
    format: turbojpeg::PixelFormat,
) -> Result<(), JpegTurboError> {
    let (mut handle, size) = open_jpeg(jpeg_data)?;
    if size != dst.size() {
        return Err(JpegTurboError::ImageCreationError(
            ImageError::InvalidImageSize(size.width, size.height, dst.width(), dst.height()),
        ));
    }
    decompress(&mut handle, jpeg_data, dst, format)
}

fn decompress<const C: usize>(
    handle: &mut turbojpeg::Decompressor,
    jpeg_data: &[u8],
    dst: &mut Image<u8, C>,
    format: turbojpeg::PixelFormat,
) -> Result<(), JpegTurboError> {
    let size = dst.size();
    let buf = turbojpeg::Image {
        pixels: dst.as_slice_mut(),
        width: size.width,
        pitch: format.size() * size.width,
        height: size.height,
        format,
    };
    Ok(handle.decompress(jpeg_data, buf)?)
}

/// Reads a JPEG image in `RGB8` format from the given file path.
///
/// The method reads the JPEG image data directly from a file leveraging the libjpeg-turbo library.
///
/// # Arguments
///
/// * `image_path` - The path to the JPEG image.
///
/// # Returns
///
/// An in image containing the JPEG image data.
///
/// # Example
///
/// ```
/// use kornia_image::Image;
/// use kornia_io::jpegturbo as F;
///
/// let image: Image<u8, 3> = F::read_image_jpegturbo_rgb8("../../tests/data/dog.jpeg").unwrap();
///
/// assert_eq!(image.cols(), 258);
/// assert_eq!(image.rows(), 195);
/// assert_eq!(image.num_channels(), 3);
/// ```
pub fn read_image_jpegturbo_rgb8(file_path: impl AsRef<Path>) -> Result<Image<u8, 3>, IoError> {
    let file_path = file_path.as_ref().to_owned();
    // verify the file exists and is a JPEG
    if !file_path.exists() {
        return Err(IoError::FileDoesNotExist(file_path.to_path_buf()));
    }

    if file_path
        .extension()
        .is_none_or(|ext| !ext.eq_ignore_ascii_case("jpg") && !ext.eq_ignore_ascii_case("jpeg"))
    {
        return Err(IoError::InvalidFileExtension(file_path.to_path_buf()));
    }

    // open the file and map it to memory
    let jpeg_data = std::fs::read(file_path)?;

    // decode the data directly from memory
    let image = {
        let decoder = JpegTurboDecoder::new()?;
        decoder.decode_rgb8(&jpeg_data)?
    };

    Ok(image)
}

/// Writes the given JPEG data to the given file path.
///
/// # Arguments
///
/// * `file_path` - The path to the JPEG image.
/// * `image` - The tensor containing the JPEG image data.
/// * `quality` - The quality of the JPEG encoding, range from 0 (lowest) to 100 (highest)
pub fn write_image_jpegturbo_rgb8(
    file_path: impl AsRef<Path>,
    image: &Image<u8, 3>,
    quality: u8,
) -> Result<(), IoError> {
    let file_path = file_path.as_ref().to_owned();

    // compress the image
    let encoder = JpegTurboEncoder::new()?;
    encoder.set_quality(quality as i32)?;

    let jpeg_data = encoder.encode_rgb8(image)?;

    // write the data directly to a file
    std::fs::write(file_path, jpeg_data)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::IoError;

    #[test]
    fn encode_rgb8_slice_matches_owning_and_validates_len() -> Result<(), JpegTurboError> {
        let size = ImageSize {
            width: 64,
            height: 48,
        };
        let pixels: Vec<u8> = (0..size.width * size.height * 3)
            .map(|i| (i % 251) as u8)
            .collect();
        let enc = JpegTurboEncoder::new()?;
        // The zero-copy slice path and the owning path must produce identical bytes.
        let img = Image::<u8, 3>::from_size_slice(size, &pixels)?;
        assert_eq!(
            enc.encode_rgb8_slice(&pixels, size)?,
            enc.encode_rgb8(&img)?
        );
        // A wrong-length slice is rejected, not read out of bounds.
        assert!(matches!(
            enc.encode_rgb8_slice(&pixels[..pixels.len() - 1], size),
            Err(JpegTurboError::InvalidBufferLength { .. })
        ));
        Ok(())
    }

    #[test]
    fn image_decoder() -> Result<(), JpegTurboError> {
        let jpeg_data = std::fs::read("../../tests/data/dog.jpeg")?;
        // read the header
        let image_size = JpegTurboDecoder::new()?.read_header(&jpeg_data)?;
        assert_eq!(image_size.width, 258);
        assert_eq!(image_size.height, 195);
        // load the image as file and decode it
        let image = JpegTurboDecoder::new()?.decode_rgb8(&jpeg_data)?;
        assert_eq!(image.cols(), 258);
        assert_eq!(image.rows(), 195);
        assert_eq!(image.num_channels(), 3);
        Ok(())
    }

    #[test]
    fn image_decoder_gray8() -> Result<(), JpegTurboError> {
        let jpeg_data = std::fs::read("../../tests/data/dog.jpeg")?;
        let image = JpegTurboDecoder::new()?.decode_gray8(&jpeg_data)?;
        assert_eq!(image.cols(), 258);
        assert_eq!(image.rows(), 195);
        assert_eq!(image.num_channels(), 1);
        assert_eq!(image.as_slice().len(), 258 * 195);
        Ok(())
    }

    /// A small and a big valid JPEG, and the big one cut just before and just after its frame
    /// header, the segment with the image size.
    struct Samples {
        small: Vec<u8>,
        big: Vec<u8>,
        cuts: [Vec<u8>; 2],
    }

    const SMALL: ImageSize = ImageSize {
        width: 48,
        height: 64,
    };
    const BIG: ImageSize = ImageSize {
        width: 320,
        height: 240,
    };

    fn samples() -> Result<Samples, Box<dyn std::error::Error>> {
        let encode = |size: ImageSize| {
            let pixels = (0..size.width * size.height * 3)
                .map(|i| (i * 7 % 251) as u8)
                .collect();
            JpegTurboEncoder::new()?.encode_rgb8(&Image::new(size, pixels)?)
        };
        let big = encode(BIG)?;
        let sof = big
            .windows(2)
            .position(|marker| marker == [0xFF, 0xC0])
            .ok_or("no frame header")?;
        let len = usize::from(u16::from_be_bytes([big[sof + 2], big[sof + 3]]));
        let cuts = [big[..sof].to_vec(), big[..sof + 2 + len].to_vec()];
        Ok(Samples {
            small: encode(SMALL)?,
            big,
            cuts,
        })
    }

    #[test]
    fn truncated_jpeg_does_not_report_the_previous_size() -> Result<(), Box<dyn std::error::Error>>
    {
        let s = samples()?;
        for (i, cut) in s.cuts.iter().enumerate() {
            let decoder = JpegTurboDecoder::new()?;
            assert_eq!(decoder.read_header(&s.small)?, SMALL);
            let size = decoder.read_header(cut);
            assert!(size.is_err(), "cut {i}: {size:?}");
        }
        Ok(())
    }

    #[test]
    fn valid_jpeg_decodes_after_a_truncated_one() -> Result<(), Box<dyn std::error::Error>> {
        let s = samples()?;
        let expected = JpegTurboDecoder::new()?.decode_rgb8(&s.big)?;
        for cut in &s.cuts {
            let decoder = JpegTurboDecoder::new()?;
            decoder.decode_rgb8(&s.small)?;
            assert!(decoder.decode_rgb8(cut).is_err());
            assert_eq!(decoder.read_header(&s.big)?, BIG);
            assert!(decoder.decode_rgb8(cut).is_err());
            assert_eq!(decoder.decode_rgb8(&s.big)?.as_slice(), expected.as_slice());

            // The small image must not land in a corner of the big buffer.
            assert!(decoder.decode_rgb8(cut).is_err());
            let mut dst = Image::from_size_val(BIG, 0)?;
            assert!(decoder.decode_rgb8_into(&s.small, &mut dst).is_err());
        }
        Ok(())
    }

    #[test]
    fn threads_share_one_decoder() -> Result<(), Box<dyn std::error::Error>> {
        const THREADS: usize = 8;
        let s = samples()?;
        let valid = [(&s.small, SMALL), (&s.big, BIG)]
            .into_iter()
            .map(|(jpeg, size)| {
                let decoder = JpegTurboDecoder::new()?;
                Ok((
                    jpeg,
                    size,
                    decoder.decode_rgb8(jpeg)?,
                    decoder.decode_gray8(jpeg)?,
                ))
            })
            .collect::<Result<Vec<_>, JpegTurboError>>()?;

        let decoder = JpegTurboDecoder::new()?;
        let start = std::sync::Barrier::new(THREADS);
        let work = &|thread: usize| -> Result<(), JpegTurboError> {
            start.wait();
            for i in 0..500 {
                // Every thread mixes valid and truncated files, in a different order.
                let step = i * 5 + thread;
                let (jpeg, size, rgb, gray) = &valid[step % 2];
                let cut = &s.cuts[step / 2 % 2];
                match step % 3 {
                    0 => {
                        assert!(decoder.read_header(cut).is_err());
                        assert_eq!(decoder.read_header(jpeg)?, *size);
                    }
                    1 => {
                        assert!(decoder.decode_gray8(cut).is_err());
                        assert_eq!(decoder.decode_gray8(jpeg)?.as_slice(), gray.as_slice());
                    }
                    _ => {
                        assert!(decoder.decode_rgb8(cut).is_err());
                        assert_eq!(decoder.decode_rgb8(jpeg)?.as_slice(), rgb.as_slice());
                        let mut dst = Image::from_size_val(*size, 0)?;
                        decoder.decode_rgb8_into(jpeg, &mut dst)?;
                        assert_eq!(dst.as_slice(), rgb.as_slice());
                    }
                }
            }
            Ok(())
        };
        std::thread::scope(|scope| {
            let threads: Vec<_> = (0..THREADS).map(|t| scope.spawn(move || work(t))).collect();
            for thread in threads {
                thread.join().map_err(|_| "a thread panicked")??;
            }
            Ok(())
        })
    }

    #[test]
    fn image_encoder() -> Result<(), Box<dyn std::error::Error>> {
        let jpeg_data_fs = std::fs::read("../../tests/data/dog.jpeg")?;
        let image = JpegTurboDecoder::new()?.decode_rgb8(&jpeg_data_fs)?;
        let jpeg_data = JpegTurboEncoder::new()?.encode_rgb8(&image)?;
        let image_back = JpegTurboDecoder::new()?.decode_rgb8(&jpeg_data)?;
        assert_eq!(image_back.cols(), 258);
        assert_eq!(image_back.rows(), 195);
        assert_eq!(image_back.num_channels(), 3);
        Ok(())
    }

    #[test]
    fn read_jpeg() -> Result<(), IoError> {
        let image = read_image_jpegturbo_rgb8("../../tests/data/dog.jpeg")?;
        assert_eq!(image.cols(), 258);
        assert_eq!(image.rows(), 195);
        Ok(())
    }

    #[test]
    fn read_write_jpeg() -> Result<(), IoError> {
        let tmp_dir = tempfile::tempdir()?;
        std::fs::create_dir_all(tmp_dir.path())?;

        let file_path = tmp_dir.path().join("dog.jpeg");
        let image_data = read_image_jpegturbo_rgb8("../../tests/data/dog.jpeg")?;
        write_image_jpegturbo_rgb8(&file_path, &image_data, 100)?;

        let image_data_back = read_image_jpegturbo_rgb8(&file_path)?;
        assert!(file_path.exists(), "File does not exist: {file_path:?}");

        assert_eq!(image_data_back.cols(), 258);
        assert_eq!(image_data_back.rows(), 195);
        assert_eq!(image_data_back.num_channels(), 3);

        Ok(())
    }
}
