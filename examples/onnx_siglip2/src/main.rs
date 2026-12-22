use argh::FromArgs;
use kornia::image::ops::cast_and_scale;
use kornia::image::{Image, ImageSize};
use kornia::imgproc::interpolation::InterpolationMode;
use kornia::imgproc::normalize::normalize_mean_std;
use kornia::imgproc::resize::resize_fast_rgb;
use kornia::io::functional as F;
use kornia_tensor::Tensor;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use std::borrow::Cow;
use std::path::PathBuf;
use std::time::Instant;

const DEFAULT_IMAGE_SIZE: usize = 224;
const SIGLIP2_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
const SIGLIP2_STD: [f32; 3] = [0.5, 0.5, 0.5];

#[derive(FromArgs)]
/// Run SigLIP2 vision encoder inference using ONNX Runtime
struct Args {
    /// path to an input RGB image
    #[argh(option, short = 'i')]
    image_path: PathBuf,

    /// path to an exported SigLIP2 ONNX vision model
    #[argh(option, short = 'm', long = "model-path")]
    onnx_model_path: PathBuf,

    /// path to the ONNX Runtime shared library
    #[argh(option)]
    ort_dylib_path: PathBuf,

    /// target square input resolution (default: 224)
    #[argh(option, default = "DEFAULT_IMAGE_SIZE")]
    image_size: usize,

    /// input tensor name override (defaults to the model's first input)
    #[argh(option)]
    input_name: Option<String>,
}

/// Resize an RGB8 image to `target_size x target_size` using bilinear interpolation.
fn resize_for_siglip2(
    image: &Image<u8, 3>,
    target_size: usize,
) -> Result<Cow<'_, Image<u8, 3>>, Box<dyn std::error::Error>> {
    if target_size == 0 {
        return Err("target image size must be greater than zero".into());
    }
    let src_size = image.size();
    if src_size.width == 0 || src_size.height == 0 {
        return Err("input image dimensions must be greater than zero".into());
    }
    let dst_size = ImageSize {
        width: target_size,
        height: target_size,
    };
    if src_size == dst_size {
        return Ok(Cow::Borrowed(image));
    }
    let mut resized = Image::from_size_val(dst_size, 0u8)?;
    resize_fast_rgb(image, &mut resized, InterpolationMode::Bilinear)?;
    Ok(Cow::Owned(resized))
}

/// Convert an RGB8 image to normalized `[1, 3, H, W]` `f32` tensor for SigLIP2.
///
/// Matches SigLIP2 vision preprocessing: bilinear resize to `(target_size, target_size)`,
/// rescale by `1 / 255`, normalize with mean `0.5` and std `0.5` per channel (mapping
/// pixel values to `[-1.0, 1.0]`), and permute HWC to contiguous NCHW.
/// Uses explicit step-by-step ops matching `examples/onnx` for readability.
fn preprocess_image(
    image: &Image<u8, 3>,
    target_size: usize,
) -> Result<Tensor<f32, 4>, Box<dyn std::error::Error>> {
    let resized = resize_for_siglip2(image, target_size)?;
    let size = resized.size();

    let mut scaled = Image::from_size_val(size, 0.0f32)?;
    cast_and_scale(resized.as_ref(), &mut scaled, 1.0 / 255.0)?;

    let mut normalized = Image::from_size_val(size, 0.0f32)?;
    normalize_mean_std(&scaled, &mut normalized, &SIGLIP2_MEAN, &SIGLIP2_STD)?;

    let chw = normalized.permute_axes([2, 0, 1])?.as_contiguous()?;
    let nchw = Tensor::from_shape_vec(
        [1, chw.shape[0], chw.shape[1], chw.shape[2]],
        chw.into_vec(),
    )?;
    Ok(nchw)
}

/// Run SigLIP2 ONNX vision-encoder inference on one image and print output shapes and first values.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Args = argh::from_env();

    // SAFETY: no other thread exists yet, so nothing reads the environment
    // while ORT_DYLIB_PATH is written.
    unsafe { std::env::set_var("ORT_DYLIB_PATH", &args.ort_dylib_path) };

    let image = F::read_image_any_rgb8(&args.image_path)?;
    let image_nchw = preprocess_image(&image, args.image_size)?;
    println!("input_tensor: {:?}", image_nchw.shape);

    let mut model = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(4)?
        .commit_from_file(&args.onnx_model_path)?;

    let input_names = model
        .inputs()
        .iter()
        .map(|input| input.name().to_string())
        .collect::<Vec<_>>();
    let output_names = model
        .outputs()
        .iter()
        .map(|output| output.name().to_string())
        .collect::<Vec<_>>();
    println!("inputs: {input_names:?}");
    println!("outputs: {output_names:?}");

    let input_name = args
        .input_name
        .or_else(|| input_names.first().cloned())
        .ok_or("model exposes no inputs")?;

    let ort_tensor = ort::value::Tensor::from_array((image_nchw.shape, image_nchw.into_vec()))?;
    let start = Instant::now();
    let outputs = model.run(ort::inputs![
        input_name => ort_tensor,
    ])?;
    println!("time ms: {:.3}", start.elapsed().as_secs_f32() * 1000.0);

    for name in &output_names {
        let output = outputs
            .get(name.as_str())
            .ok_or_else(|| format!("missing output '{name}'"))?;
        let (shape, values) = output.try_extract_tensor::<f32>()?;
        let preview = &values[..values.len().min(5)];
        println!("output '{name}': shape={shape:?}, first_values={preview:?}");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rgb_image(width: usize, height: usize, data: Vec<u8>) -> Image<u8, 3> {
        Image::new(ImageSize { width, height }, data).expect("valid synthetic image")
    }

    #[test]
    fn preprocess_outputs_expected_nchw_shape_and_range() {
        let width = 6;
        let height = 4;
        let mut data = Vec::with_capacity(width * height * 3);
        for i in 0..(width * height) {
            data.push(((i * 11) % 256) as u8);
            data.push(((i * 37) % 256) as u8);
            data.push(((i * 73) % 256) as u8);
        }
        let image = make_rgb_image(width, height, data);

        let tensor = preprocess_image(&image, 8).expect("preprocess succeeds");
        assert_eq!(tensor.shape, [1, 3, 8, 8]);
        assert_eq!(tensor.as_slice().len(), 3 * 8 * 8);
        for &v in tensor.as_slice() {
            assert!(v.is_finite());
            assert!((-1.0 - 1e-6..=1.0 + 1e-6).contains(&v));
        }
    }

    #[test]
    fn preprocess_preserves_channel_layout_and_normalization() {
        // Row-major HWC 2x2 image with distinct R, G, B values per pixel.
        let data = vec![
            0, 128, 255, // (0, 0)
            255, 0, 128, // (0, 1)
            64, 192, 0, // (1, 0)
            128, 255, 64, // (1, 1)
        ];
        let image = make_rgb_image(2, 2, data);
        let tensor = preprocess_image(&image, 2).expect("preprocess succeeds");
        assert_eq!(tensor.shape, [1, 3, 2, 2]);

        let norm = |v: u8| ((f32::from(v) / 255.0) - 0.5) / 0.5;
        let expected = [
            // R plane
            norm(0),
            norm(255),
            norm(64),
            norm(128),
            // G plane
            norm(128),
            norm(0),
            norm(192),
            norm(255),
            // B plane
            norm(255),
            norm(128),
            norm(0),
            norm(64),
        ];

        for (actual, exp) in tensor.as_slice().iter().zip(expected.iter()) {
            assert!(
                (actual - exp).abs() < 1e-5,
                "actual={actual}, expected={exp}"
            );
        }
    }

    #[test]
    fn preprocess_resizes_rectangular_image_and_preserves_orientation() {
        // Horizontal gradient in R, vertical gradient in G, constant 128 in B across 4x2.
        let (w, h) = (4usize, 2usize);
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let r = (x * 85) as u8;
                let g = (y * 255) as u8;
                data.extend_from_slice(&[r, g, 128]);
            }
        }
        let image = make_rgb_image(w, h, data);
        let tensor = preprocess_image(&image, 3).expect("preprocess succeeds");
        assert_eq!(tensor.shape, [1, 3, 3, 3]);

        let s = tensor.as_slice();
        let plane = 9;
        let r_plane = &s[..plane];
        let g_plane = &s[plane..2 * plane];
        let b_plane = &s[2 * plane..];

        // R increases left-to-right on every row.
        for row in 0..3 {
            assert!(r_plane[row * 3] < r_plane[row * 3 + 1]);
            assert!(r_plane[row * 3 + 1] < r_plane[row * 3 + 2]);
        }
        // G increases top-to-bottom on every column.
        for col in 0..3 {
            assert!(g_plane[col] < g_plane[3 + col]);
            assert!(g_plane[3 + col] < g_plane[6 + col]);
        }
        // B stays uniform around normalized 128.
        let mid = ((128.0_f32 / 255.0) - 0.5) / 0.5;
        assert!(b_plane.iter().all(|&v| (v - mid).abs() < 1e-2));
    }

    #[test]
    fn preprocess_rejects_zero_target_size() {
        let image = make_rgb_image(2, 2, vec![0; 2 * 2 * 3]);
        assert!(preprocess_image(&image, 0).is_err());
    }

    #[test]
    fn preprocess_rejects_zero_extent_image() {
        let empty = make_rgb_image(0, 4, Vec::new());
        assert!(preprocess_image(&empty, 4).is_err());
    }
}
