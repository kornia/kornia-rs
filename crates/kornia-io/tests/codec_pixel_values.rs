//! Decoded pixel values of the `tests/data` fixtures, and the channel order of
//! the encoders.
//!
//! The other codec tests check sizes, magic bytes and kornia-io round trips,
//! which a swapped channel order (RGB as BGR, BGRA as RGBA) or swapped gray
//! weights pass unchanged. Here each decoder must reproduce pixels of its
//! fixture that an independent decoder produced, and each encoder's output must
//! decode to the colors it was given.
//!
//! The reference pixels are the fixtures as decoded by opencv-python-headless
//! 5.0.0 (`cv2.imread(path, cv2.IMREAD_UNCHANGED)`, flipped to RGB). The chosen
//! pixels are the corners and, per quadrant, the pixel with the largest
//! `|R - B|`, so swapping R and B moves every non-corner pin by tens of levels.
//! The gray references are `cv2.imread(path, cv2.IMREAD_GRAYSCALE)` for JPEG
//! and `cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)` of the decoded RGB for WebP.
//! Lossless formats must match exactly. Lossy decoders may round differently
//! from libjpeg-turbo and libwebp, so they get [`LOSSY_TOL`].

// New in Rust 1.98; moving to `as_chunks` is a separate change.
#![allow(clippy::chunks_exact_to_as_chunks)]

use kornia_image::color_spaces::{Gray8, Rgb16, Rgb8, Rgbf32};
use kornia_image::{Image, ImageError, ImageSize};
use kornia_io::{exr, jpeg, png, tiff, webp};

const DATA: &str = "../../tests/data";

#[test]
fn exr_decoder_preserves_ffmpeg_hdr_samples() -> Result<(), Box<dyn std::error::Error>> {
    // FFmpeg encoded these 2x2 fixtures from the RGB pixels below, fed as
    // planar, little-endian f32 in G, B, R plane order (gbrpf32le).
    // Encoder options: -c:v exr -compression zip16 -format {half,float}.
    let expected = [
        2.5f32, 0.125, -0.5, 0.0, 3.25, 0.75, -2.0, 0.25, 4.0, 1.5, -0.25, 0.0,
    ];
    for filename in ["rgb-hdr-half.exr", "rgb-hdr-float.exr"] {
        let image = exr::read_image_exr_rgb32f(path(filename))?;
        assert_eq!((image.width(), image.height()), (2, 2), "{filename}");
        assert_eq!(image.as_slice(), &expected, "{filename}");
    }
    Ok(())
}

/// Largest per-channel difference allowed between two decoders of the same
/// lossy stream. Measured on these pins: zune-jpeg is up to 2 levels from
/// libjpeg-turbo; turbojpeg and image-webp match exactly. Swapping R and B
/// moves each non-corner RGB pin of `dog.jpeg` and `fire.webp` by at least 89
/// levels, and each non-corner WebP gray pin by at least 40.
const LOSSY_TOL: i32 = 2;

/// The gray weights differ: kornia-io WebP uses `(77 R + 150 G + 29 B) >> 8`,
/// OpenCV rounds `0.299 R + 0.587 G + 0.114 B`. They agree on these pins, but
/// may differ by 1 elsewhere.
const GRAY_TOL: i32 = 1;

/// `(x, y, rgb)` from cv2 on `dog.jpeg`; `dog-rgb8.png` holds the same pixels.
const DOG_RGB: [(usize, usize, [u8; 3]); 6] = [
    (0, 0, [188, 179, 174]),
    (257, 194, [217, 203, 194]),
    (39, 46, [235, 173, 124]),
    (174, 32, [233, 182, 137]),
    (65, 97, [170, 114, 79]),
    (152, 97, [182, 142, 93]),
];

/// cv2 on `dog-gray.jpeg` (a single-component JPEG).
const DOG_GRAY_JPEG: [(usize, usize, u8); 5] = [
    (0, 0, 181),
    (257, 194, 206),
    (100, 50, 181),
    (200, 150, 203),
    (37, 170, 209),
];

/// cv2 on `dog.png` (an 8-bit gray PNG).
const DOG_GRAY_PNG: [(usize, usize, u8); 5] = [
    (0, 0, 180),
    (257, 194, 205),
    (100, 50, 178),
    (200, 150, 201),
    (37, 170, 208),
];

/// cv2 on `dog.tiff` (uncompressed RGB8).
const DOG_TIFF_RGB: [(usize, usize, [u8; 3]); 6] = [
    (0, 0, [188, 179, 174]),
    (257, 194, [217, 203, 194]),
    (40, 46, [252, 188, 140]),
    (174, 32, [233, 182, 137]),
    (119, 183, [192, 90, 101]),
    (152, 97, [182, 142, 93]),
];

/// cv2 on `rgb16.png` and `rgb16.tiff`: 31710 is not a multiple of 257, so a
/// decoder that drops to 8 bits and widens back fails too.
const RGB16: [(usize, usize, [u16; 3]); 4] = [
    (0, 0, [65535, 65535, 0]),
    (16, 0, [31710, 65535, 0]),
    (0, 16, [65535, 31710, 0]),
    (31, 31, [0, 0, 65535]),
];

/// cv2 on `rgb32.tiff`.
const RGB32F: [(usize, usize, [f32; 3]); 4] = [
    (0, 0, [1.0, 1.0, 0.0]),
    (16, 0, [0.483_863_6, 1.0, 0.0]),
    (0, 16, [1.0, 0.483_863_6, 0.0]),
    (31, 31, [0.0, 0.0, 1.0]),
];

/// cv2 (libwebp) on `fire.webp`.
const FIRE_RGB: [(usize, usize, [u8; 3]); 6] = [
    (0, 0, [39, 4, 9]),
    (319, 234, [33, 29, 28]),
    (105, 105, [255, 139, 0]),
    (195, 85, [249, 98, 15]),
    (53, 158, [255, 144, 0]),
    (206, 128, [252, 137, 32]),
];

/// `cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)` of `fire.webp` at the [`FIRE_RGB`]
/// pixels.
const FIRE_GRAY: [(usize, usize, u8); 6] = [
    (0, 0, 15),
    (319, 234, 30),
    (105, 105, 158),
    (195, 85, 134),
    (53, 158, 161),
    (206, 128, 159),
];

fn path(name: &str) -> String {
    format!("{DATA}/{name}")
}

/// All `C` channels of pixel `(x, y)`; an out-of-image pin is an error.
fn pixel<T: Copy, const C: usize>(
    img: &Image<T, C>,
    x: usize,
    y: usize,
) -> Result<[T; C], ImageError> {
    let mut out = [*img.get_pixel(x, y, 0)?; C];
    for (c, v) in out.iter_mut().enumerate().skip(1) {
        *v = *img.get_pixel(x, y, c)?;
    }
    Ok(out)
}

/// Asserts every pin of `pins` within `tol` levels per channel.
fn assert_u8_pins<const C: usize>(
    img: &Image<u8, C>,
    pins: &[(usize, usize, [u8; C])],
    tol: i32,
    what: &str,
) -> Result<(), ImageError> {
    for &(x, y, want) in pins {
        let got = pixel(img, x, y)?;
        let off = got
            .iter()
            .zip(want)
            .map(|(&g, w)| (g as i32 - w as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(
            off <= tol,
            "{what} at ({x}, {y}): got {got:?}, want {want:?} (tolerance {tol})"
        );
    }
    Ok(())
}

/// Asserts every pin of `pins` exactly.
fn assert_exact_pins<T: Copy + PartialEq + std::fmt::Debug, const C: usize>(
    img: &Image<T, C>,
    pins: &[(usize, usize, [T; C])],
    what: &str,
) -> Result<(), ImageError> {
    for &(x, y, want) in pins {
        assert_eq!(pixel(img, x, y)?, want, "{what} at ({x}, {y})");
    }
    Ok(())
}

fn gray_pins<const N: usize>(pins: &[(usize, usize, u8); N]) -> [(usize, usize, [u8; 1]); N] {
    pins.map(|(x, y, v)| (x, y, [v]))
}

#[test]
fn jpeg_decoders_match_libjpeg_turbo() -> Result<(), Box<dyn std::error::Error>> {
    let rgb = jpeg::read_image_jpeg_rgb8(path("dog.jpeg"))?;
    assert_u8_pins(&rgb, &DOG_RGB, LOSSY_TOL, "read_image_jpeg_rgb8")?;

    let bytes = std::fs::read(path("dog.jpeg"))?;
    let mut dst = Image::<u8, 3>::from_size_val(rgb.size(), 0)?;
    jpeg::decode_image_jpeg_rgb8(&bytes, &mut dst)?;
    assert_u8_pins(&dst, &DOG_RGB, LOSSY_TOL, "decode_image_jpeg_rgb8")?;

    let gray = jpeg::read_image_jpeg_mono8(path("dog-gray.jpeg"))?;
    let pins = gray_pins(&DOG_GRAY_JPEG);
    assert_u8_pins(&gray, &pins, LOSSY_TOL, "read_image_jpeg_mono8")?;

    let bytes = std::fs::read(path("dog-gray.jpeg"))?;
    let mut dst = Image::<u8, 1>::from_size_val(gray.size(), 0)?;
    jpeg::decode_image_jpeg_mono8(&bytes, &mut dst)?;
    assert_u8_pins(&dst, &pins, LOSSY_TOL, "decode_image_jpeg_mono8")?;
    Ok(())
}

// The `read_*` and the byte-slice `decode_*` functions run separate code, so
// each fixture goes through both.

#[test]
fn png_decoders_match_opencv() -> Result<(), Box<dyn std::error::Error>> {
    let rgb = png::read_image_png_rgb8(path("dog-rgb8.png"))?;
    assert_u8_pins(&rgb, &DOG_RGB, 0, "read_image_png_rgb8")?;
    let mut dst = Rgb8::from_size_val(rgb.size(), 0)?;
    png::decode_image_png_rgb8(&std::fs::read(path("dog-rgb8.png"))?, &mut dst)?;
    assert_u8_pins(&dst, &DOG_RGB, 0, "decode_image_png_rgb8")?;

    let pins = gray_pins(&DOG_GRAY_PNG);
    let gray = png::read_image_png_mono8(path("dog.png"))?;
    assert_u8_pins(&gray, &pins, 0, "read_image_png_mono8")?;
    let mut dst = Gray8::from_size_val(gray.size(), 0)?;
    png::decode_image_png_mono8(&std::fs::read(path("dog.png"))?, &mut dst)?;
    assert_u8_pins(&dst, &pins, 0, "decode_image_png_mono8")?;

    let rgb16 = png::read_image_png_rgb16(path("rgb16.png"))?;
    assert_exact_pins(&rgb16, &RGB16, "read_image_png_rgb16")?;
    let mut dst = Rgb16::from_size_val(rgb16.size(), 0)?;
    png::decode_image_png_rgb16(&std::fs::read(path("rgb16.png"))?, &mut dst)?;
    assert_exact_pins(&dst, &RGB16, "decode_image_png_rgb16")?;
    Ok(())
}

#[test]
fn tiff_decoders_match_opencv() -> Result<(), Box<dyn std::error::Error>> {
    let rgb = tiff::read_image_tiff_rgb8(path("dog.tiff"))?;
    assert_u8_pins(&rgb, &DOG_TIFF_RGB, 0, "read_image_tiff_rgb8")?;
    let mut dst = Rgb8::from_size_val(rgb.size(), 0)?;
    tiff::decode_image_tiff_rgb8(&std::fs::read(path("dog.tiff"))?, &mut dst)?;
    assert_u8_pins(&dst, &DOG_TIFF_RGB, 0, "decode_image_tiff_rgb8")?;

    let rgb16 = tiff::read_image_tiff_rgb16(path("rgb16.tiff"))?;
    assert_exact_pins(&rgb16, &RGB16, "read_image_tiff_rgb16")?;
    let mut dst = Rgb16::from_size_val(rgb16.size(), 0)?;
    tiff::decode_image_tiff_rgb16(&std::fs::read(path("rgb16.tiff"))?, &mut dst)?;
    assert_exact_pins(&dst, &RGB16, "decode_image_tiff_rgb16")?;

    let rgb32 = tiff::read_image_tiff_rgb32f(path("rgb32.tiff"))?;
    assert_exact_pins(&rgb32, &RGB32F, "read_image_tiff_rgb32f")?;
    let mut dst = Rgbf32::from_size_val(rgb32.size(), 0.0)?;
    tiff::decode_image_tiff_rgb32f(&std::fs::read(path("rgb32.tiff"))?, &mut dst)?;
    assert_exact_pins(&dst, &RGB32F, "decode_image_tiff_rgb32f")?;
    Ok(())
}

#[test]
fn webp_decoders_match_libwebp() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path("fire.webp"))?;
    let rgb = webp::read_image_webp_rgb8(path("fire.webp"))?;
    assert_u8_pins(&rgb, &FIRE_RGB, LOSSY_TOL, "read_image_webp_rgb8")?;
    let mut dst = Image::<u8, 3>::from_size_val(rgb.size(), 0)?;
    webp::decode_image_webp_rgb8(&bytes, &mut dst)?;
    assert_u8_pins(&dst, &FIRE_RGB, LOSSY_TOL, "decode_image_webp_rgb8")?;

    let pins = gray_pins(&FIRE_GRAY);
    let gray = webp::read_image_webp_gray8(path("fire.webp"))?;
    assert_u8_pins(&gray, &pins, LOSSY_TOL + GRAY_TOL, "read_image_webp_gray8")?;
    let mut dst = Image::<u8, 1>::from_size_val(gray.size(), 0)?;
    webp::decode_image_webp_gray8(&bytes, &mut dst)?;
    assert_u8_pins(&dst, &pins, LOSSY_TOL + GRAY_TOL, "decode_image_webp_gray8")?;
    Ok(())
}

/// Saturated red, green, blue and gray blocks of `BLOCK × BLOCK` pixels side by
/// side, as RGB triplets.
const BLOCK: usize = 16;
const COLORS: [[u8; 3]; 4] = [[220, 20, 20], [20, 220, 20], [20, 20, 220], [128, 128, 128]];

/// Largest per-channel error of a block center after a quality-95 JPEG round
/// trip of a flat block (measured: 1); far below the 200-level gap a channel
/// swap opens.
const ENCODE_TOL: i32 = 4;

fn color_blocks() -> Result<Image<u8, 3>, Box<dyn std::error::Error>> {
    let size = ImageSize {
        width: BLOCK * COLORS.len(),
        height: BLOCK,
    };
    let data = (0..size.height)
        .flat_map(|_| (0..size.width).flat_map(|x| COLORS[x / BLOCK]))
        .collect();
    Ok(Image::new(size, data)?)
}

fn assert_block_colors(decoded: &Image<u8, 3>, what: &str) -> Result<(), ImageError> {
    let pins: Vec<_> = COLORS
        .iter()
        .enumerate()
        .map(|(i, &c)| (i * BLOCK + BLOCK / 2, BLOCK / 2, c))
        .collect();
    assert_u8_pins(decoded, &pins, ENCODE_TOL, what)
}

#[test]
fn jpeg_encoders_keep_channel_order() -> Result<(), Box<dyn std::error::Error>> {
    let rgb = color_blocks()?;

    let mut buffer = Vec::new();
    jpeg::encode_image_jpeg_rgb8(&rgb, 95, &mut buffer)?;
    let mut decoded = Image::<u8, 3>::from_size_val(rgb.size(), 0)?;
    jpeg::decode_image_jpeg_rgb8(&buffer, &mut decoded)?;
    assert_block_colors(&decoded, "encode_image_jpeg_rgb8")?;

    // The same colors laid out as B, G, R, A.
    let bgra_data = rgb
        .as_slice()
        .chunks_exact(3)
        .flat_map(|p| [p[2], p[1], p[0], 255])
        .collect();
    let bgra = Image::<u8, 4>::new(rgb.size(), bgra_data)?;
    buffer.clear();
    jpeg::encode_image_jpeg_bgra8(&bgra, 95, &mut buffer)?;
    jpeg::decode_image_jpeg_rgb8(&buffer, &mut decoded)?;
    assert_block_colors(&decoded, "encode_image_jpeg_bgra8")?;
    Ok(())
}

#[cfg(feature = "turbojpeg")]
mod turbo {
    use super::*;
    use kornia_io::jpegturbo::{JpegTurboDecoder, JpegTurboEncoder};

    /// `cv2.IMREAD_GRAYSCALE` of `dog.jpeg` at the [`DOG_RGB`] pixels.
    const DOG_GRAY: [(usize, usize, u8); 6] = [
        (0, 0, 181),
        (257, 194, 206),
        (39, 46, 186),
        (174, 32, 192),
        (65, 97, 127),
        (152, 97, 148),
    ];

    #[test]
    fn turbojpeg_decoder_matches_libjpeg_turbo() -> Result<(), Box<dyn std::error::Error>> {
        let bytes = std::fs::read(path("dog.jpeg"))?;
        let decoder = JpegTurboDecoder::new()?;
        let rgb = decoder.decode_rgb8(&bytes)?;
        assert_u8_pins(&rgb, &DOG_RGB, LOSSY_TOL, "JpegTurboDecoder::decode_rgb8")?;
        // libjpeg-turbo's own color-to-gray path on a color JPEG.
        let gray = decoder.decode_gray8(&bytes)?;
        assert_u8_pins(
            &gray,
            &gray_pins(&DOG_GRAY),
            LOSSY_TOL,
            "JpegTurboDecoder::decode_gray8",
        )?;
        Ok(())
    }

    #[test]
    fn turbojpeg_encoder_keeps_channel_order() -> Result<(), Box<dyn std::error::Error>> {
        let rgb = color_blocks()?;
        let encoder = JpegTurboEncoder::new()?;
        encoder.set_quality(95)?;
        let buffer = encoder.encode_rgb8(&rgb)?;
        // Decoded by zune-jpeg, so a swap shared by the turbojpeg encoder and
        // decoder cannot cancel out.
        let mut decoded = Image::<u8, 3>::from_size_val(rgb.size(), 0)?;
        jpeg::decode_image_jpeg_rgb8(&buffer, &mut decoded)?;
        assert_block_colors(&decoded, "JpegTurboEncoder::encode_rgb8")?;
        Ok(())
    }
}
