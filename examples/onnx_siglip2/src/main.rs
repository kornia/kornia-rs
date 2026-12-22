use argh::FromArgs;
use kornia::image::Image;
use kornia::imgproc::preprocess::{Normalize, Preprocessor, ResizeMode};
use kornia::io::functional as F;
use kornia_tensor::Tensor;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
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

/// Preprocess an RGB8 image into a `[1, 3, target_size, target_size]` NCHW `f32` tensor.
///
/// Uses [`Preprocessor`] with [`ResizeMode::Stretch`] and [`Normalize::MeanStd`] (`0.5` / `0.5`
/// per channel, mapping `[0, 255]` to `[-1.0, 1.0]`). Note that reference SigLIP2 bilinear
/// downscaling is antialiased whereas Kornia's bilinear resize is not, so downscaled outputs
/// are not identical to the reference implementation.
fn preprocess_image(
    image: &Image<u8, 3>,
    target_size: usize,
) -> Result<Tensor<f32, 4>, Box<dyn std::error::Error>> {
    if target_size == 0 {
        return Err("target image size must be greater than zero".into());
    }
    let src_size = image.size();
    if src_size.width == 0 || src_size.height == 0 {
        return Err("input image dimensions must be greater than zero".into());
    }
    let pre = Preprocessor::builder()
        .mode(ResizeMode::Stretch)
        .normalize(Normalize::MeanStd {
            mean: SIGLIP2_MEAN,
            std: SIGLIP2_STD,
        })
        .build()?;
    let mut nchw = Tensor::from_shape_vec(
        [1, 3, target_size, target_size],
        vec![0.0f32; 3 * target_size * target_size],
    )?;
    pre.run(image, &mut nchw)?;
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
    use kornia::image::ImageSize;

    fn make_rgb_image(width: usize, height: usize, data: Vec<u8>) -> Image<u8, 3> {
        Image::new(ImageSize { width, height }, data).expect("valid synthetic image")
    }

    #[test]
    fn preprocess_outputs_normalized_nchw_tensor() {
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
            norm(0),
            norm(255),
            norm(64),
            norm(128),
            norm(128),
            norm(0),
            norm(192),
            norm(255),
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
    fn preprocess_rejects_zero_dimensions() {
        let image = make_rgb_image(2, 2, vec![0; 2 * 2 * 3]);
        assert!(preprocess_image(&image, 0).is_err());

        let empty = make_rgb_image(0, 4, Vec::new());
        assert!(preprocess_image(&empty, 4).is_err());
    }
}
