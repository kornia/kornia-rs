use std::{
    cell::Cell,
    collections::HashSet,
    fs::File,
    io::{self, BufReader},
    path::Path,
};

use exr::{
    block::{reader::ChunksReader, UncompressedBlock},
    image::read::layers::ChannelsReader,
    meta::{header::Header, BlockDescription},
    prelude::{read, ReadChannels, Vec2},
};
use kornia_image::{color_spaces::Rgbf32, Image, ImageSize};

use crate::{
    error::IoError,
    limits::{check_image_dimensions, try_alloc_zeroed},
};

/// Largest uncompressed scan-line block or tile, in bytes, that the reader accepts.
///
/// exr allocates one such block at a time and aborts if that fails. The limit fits a single
/// 4096x4096 RGBA `f32` tile.
const MAX_BLOCK_BYTES: usize = 1 << 28;

/// Reads the highest-resolution data window of the first OpenEXR layer with RGB channels.
///
/// Returns interleaved RGB samples as `f32` without color conversion, normalization, or
/// clamping. The output starts at the data window's origin and omits alpha and extra channels.
/// UINT samples above 2^24 are rounded to the nearest `f32`.
///
/// The output takes 12 bytes per declared pixel. As with the other decoders, a small untrusted
/// file can request up to [`MAX_IMAGE_PIXELS`](crate::limits::MAX_IMAGE_PIXELS), about 12 GiB.
///
/// # Errors
///
/// Returns an error if the file cannot be read or decoded, uses DWAA or DWAB compression, has a
/// deep layer or a subsampled channel (even next to a flat RGB layer), has no layer with `R`,
/// `G` and `B` channels, declares dimensions above the decoder's image size limit or blocks
/// (tiles) above 256 MiB in any layer, or the output cannot be allocated. The limits cover skipped layers too: the
/// decoder reads the block-offset tables of all layers, and a corrupt block can name any layer.
///
/// Not every corrupt file is detected: a damaged B44 block can decode to wrong samples, and
/// blocks that swapped their positions are read where they say they belong.
///
/// # Panics
///
/// In builds with overflow checks, a corrupt B44 or B44A block can overflow inside the decoder.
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
        check_block_size(header)?;
    }

    let is_rgb = |header: &Header| {
        let has = |name: &str| header.channels.list.iter().any(|c| c.name == *name);
        has("R") && has("G") && has("B")
    };
    let layer = chunks
        .headers()
        .iter()
        .position(is_rgb)
        .ok_or_else(|| invalid_data("no layer with R, G and B channels"))?;

    // Read the offset tables first: a file too short to hold them fails before the output is
    // allocated.
    let chunks = chunks
        .filter_chunks(true, |_, tile, block| {
            block.layer == layer && tile.is_largest_resolution_level()
        })
        .map_err(exr_io_error)?;
    let meta = chunks.meta_data().clone();
    let header = &meta.headers[layer];
    let size = ImageSize {
        width: header.layer_size.width(),
        height: header.layer_size.height(),
    };
    let samples = Cell::new(try_alloc_zeroed::<f32>(size.checked_len(3)?)?);
    let rgb = read()
        .no_deep_data()
        .largest_resolution_level()
        .rgb_channels(
            |_, _| samples.take(),
            |samples, position, (r, g, b)| {
                let offset = (position.y() * size.width + position.x()) * 3;
                samples[offset..offset + 3].copy_from_slice(&[r, g, b]);
            },
        );
    let mut pixels = rgb.create_channels_reader(header).map_err(exr_io_error)?;

    // Each chunk repeats its layer and position, and a corrupt file can contradict the offset
    // table. There are as many chunks as blocks, so without a repeat every block is written.
    let mut seen = HashSet::new();
    for chunk in chunks {
        let chunk = chunk.map_err(exr_io_error)?;
        if chunk.layer_index != layer {
            return Err(invalid_data("chunk belongs to another layer"));
        }
        let tile = header
            .get_block_data_indices(&chunk.compressed_block)
            .map_err(exr_io_error)?;
        if !tile.is_largest_resolution_level() || !seen.insert(tile.tile_index) {
            return Err(invalid_data(
                "chunk has a wrong level or a repeated position",
            ));
        }
        let block =
            UncompressedBlock::decompress_chunk(chunk, &meta, true).map_err(exr_io_error)?;
        pixels.read_block(header, block).map_err(exr_io_error)?;
    }

    Ok(Rgbf32(Image::new(size, pixels.into_channels().pixels)?))
}

/// Rejects layers whose tile size or channel count makes one block larger than
/// [`MAX_BLOCK_BYTES`]. The dimension check does not cover this: tiles can exceed the image.
fn check_block_size(header: &Header) -> Result<(), IoError> {
    let size = match header.blocks {
        BlockDescription::Tiles(tiles) => tiles.tile_size,
        BlockDescription::ScanLines => Vec2(
            header.layer_size.width(),
            header.compression.scan_lines_per_block(),
        ),
    };
    let bytes = size
        .width()
        .checked_mul(size.height())
        .and_then(|pixels| pixels.checked_mul(header.channels.bytes_per_pixel));
    match bytes {
        Some(bytes) if bytes <= MAX_BLOCK_BYTES => Ok(()),
        _ => Err(invalid_data("block size exceeds the decoder limit")),
    }
}

fn invalid_data(message: &str) -> IoError {
    io::Error::new(io::ErrorKind::InvalidData, message).into()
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
    use exr::prelude::{
        Blocks, Encoding, Image, ImageAttributes, IntegerBounds, Layer, LayerAttributes, SmallVec,
        SpecificChannels, WritableImage,
    };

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

    /// Overwrites the bytes that follow the first `marker` in `file`, `skip` bytes after it.
    fn patch(file: &mut [u8], marker: &[u8], skip: usize, value: &[u8]) {
        let start = file.windows(marker.len()).position(|w| w == marker);
        let start = start.expect("marker in file") + marker.len() + skip;
        file[start..start + value.len()].copy_from_slice(value);
    }

    fn encode_layers(
        sizes: &[(usize, usize)],
        encoding: Encoding,
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let layers = sizes.iter().enumerate().map(|(index, &size)| {
            let pixels = SpecificChannels::rgb(|_: Vec2<usize>| (1.0f32, 2.0f32, 3.0f32));
            let name = LayerAttributes::named(format!("layer{index}").as_str());
            Layer::new(size, name, encoding, pixels)
        });
        let attributes = ImageAttributes::new(IntegerBounds::from_dimensions((2, 4)));
        let mut file = io::Cursor::new(Vec::new());
        Image::from_layers(attributes, layers.collect::<SmallVec<[_; 2]>>())
            .write()
            .to_buffered(&mut file)?;
        Ok(file.into_inner())
    }

    fn read_bytes(bytes: &[u8]) -> Result<Rgbf32, IoError> {
        let file = tempfile::NamedTempFile::new()?;
        std::fs::write(&file, bytes)?;
        read_image_exr_rgb32f(&file)
    }

    fn assert_invalid_data(result: Result<Rgbf32, IoError>) {
        assert!(matches!(
            result,
            Err(IoError::FileError(error)) if error.kind() == io::ErrorKind::InvalidData
        ));
    }

    #[test]
    fn rejects_dimensions_above_the_limit() -> Result<(), Box<dyn std::error::Error>> {
        let mut file = encode_layers(&[(2, 2)], Encoding::UNCOMPRESSED)?;
        // Attribute size, xMin and yMin precede xMax.
        patch(
            &mut file,
            b"dataWindow\0box2i\0",
            12,
            &0x2fff_ffff_i32.to_le_bytes(),
        );
        assert!(matches!(
            read_bytes(&file),
            Err(IoError::ImageTooLarge { .. })
        ));
        Ok(())
    }

    #[test]
    fn rejects_oversized_blocks() -> Result<(), Box<dyn std::error::Error>> {
        let encoding = Encoding {
            blocks: Blocks::Tiles(Vec2(64, 64)),
            ..Encoding::UNCOMPRESSED
        };
        let mut file = encode_layers(&[(2, 2)], encoding)?;
        assert!(read_bytes(&file).is_ok());
        let side = (1u32 << 16).to_le_bytes();
        patch(&mut file, b"tiles\0tiledesc\0", 4, &[side, side].concat());
        assert_invalid_data(read_bytes(&file));
        Ok(())
    }

    #[test]
    fn rejects_blocks_of_another_layer() -> Result<(), Box<dyn std::error::Error>> {
        let mut file = encode_layers(&[(2, 1), (2, 4)], Encoding::UNCOMPRESSED)?;
        assert_eq!(read_bytes(&file)?.size().height, 1);
        // Five chunks of one row end the file: part number, y, byte count, 2 RGB f32 pixels.
        let first_chunk = file.len() - 5 * (12 + 24);
        file[first_chunk] = 1;
        file[first_chunk + 4] = 3;
        assert_invalid_data(read_bytes(&file));
        Ok(())
    }

    #[test]
    fn rejects_repeated_block_positions() -> Result<(), Box<dyn std::error::Error>> {
        let tiled = Encoding {
            blocks: Blocks::Tiles(Vec2(2, 2)),
            ..Encoding::UNCOMPRESSED
        };
        // Both files end with their last block. A row is y, byte count and 2 RGB f32 pixels.
        // A tile is x, y, two levels, byte count and 4 pixels.
        for (encoding, last_block, y) in [(Encoding::UNCOMPRESSED, 8 + 24, 0), (tiled, 20 + 48, 4)]
        {
            let mut file = encode_layers(&[(2, 4)], encoding)?;
            assert!(read_bytes(&file)?.as_slice().iter().all(|&v| v != 0.0));
            let y = file.len() - last_block + y;
            assert_ne!(file[y], 0);
            file[y] = 0;
            assert_invalid_data(read_bytes(&file));
        }
        Ok(())
    }
}
