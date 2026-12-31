// New in Rust 1.98; moving to `as_chunks` is a separate change.
#![allow(clippy::chunks_exact_to_as_chunks)]

use argh::FromArgs;
use kornia_tensor::Tensor;
use std::fmt;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

use kornia::image::Image;
use kornia::io::functional as F;

use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;

/// Execution provider the ONNX Runtime session runs on.
#[derive(Clone, Copy, Debug)]
enum Device {
    /// Default CPU execution provider.
    Cpu,
    /// CUDA execution provider; session creation fails if it cannot be registered.
    Cuda,
}

impl FromStr for Device {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            _ => Err(format!("unknown device `{s}`, expected one of: cpu, cuda")),
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda => f.write_str("cuda"),
        }
    }
}

/// Represents a detected object in an image.
#[derive(Debug)]
pub struct Detection {
    /// The class label of the detected object.
    pub label: u32,
    /// The confidence score of the detection (typically between 0 and 1).
    pub score: f32,
    /// The x-coordinate of the top-left corner of the bounding box.
    pub x: f32,
    /// The y-coordinate of the top-left corner of the bounding box.
    pub y: f32,
    /// The width of the bounding box.
    pub w: f32,
    /// The height of the bounding box.
    pub h: f32,
}

#[derive(FromArgs)]
/// Perform object detection using ONNX Runtime and log it to Rerun
struct Args {
    /// path to an input image
    #[argh(option, short = 'i')]
    image_path: PathBuf,

    /// path to an ONNX model
    #[argh(option, short = 'm', long = "model-path")]
    onnx_model_path: PathBuf,

    /// path to the ORT dylib
    #[argh(option)]
    ort_dylib_path: PathBuf,

    /// execution provider to run on: cpu or cuda
    #[argh(option, default = "Device::Cpu")]
    device: Device,

    /// number of timed inference runs
    #[argh(option, default = "NonZeroUsize::MIN")]
    num_iterations: NonZeroUsize,

    /// number of untimed inference runs before the timed ones
    #[argh(option, default = "1")]
    warmup: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Args = argh::from_env();

    // set the ort dylib path
    // SAFETY: no other thread exists yet, so nothing reads the environment
    // while it is written.
    unsafe { std::env::set_var("ORT_DYLIB_PATH", &args.ort_dylib_path) };

    // read the image
    let image = F::read_image_any_rgb8(&args.image_path)?;

    // read the onnx model

    let mut builder = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(4)?;

    if let Device::Cuda = args.device {
        // fail instead of silently falling back to the CPU provider
        builder =
            builder.with_execution_providers([ep::CUDA::default().build().error_on_failure()])?;
    }

    let mut model = builder.commit_from_file(&args.onnx_model_path)?;

    println!("device: {}", args.device);

    // cast and scale the image to f32
    let mut image_hwc_f32 = Image::from_size_val(image.size(), 0.0f32)?;
    kornia::image::ops::cast_and_scale(&image, &mut image_hwc_f32, 1.0 / 255.0)?;

    // convert to HWC -> CHW
    let image_chw = image_hwc_f32.permute_axes([2, 0, 1])?.as_contiguous()?;

    // TODO: create a Tensor::insert_axis in kornia-rs
    let image_nchw = Tensor::from_shape_vec(
        [
            1,
            image_chw.shape[0],
            image_chw.shape[1],
            image_chw.shape[2],
        ],
        image_chw.into_vec(),
    )?;

    // make the ort tensor
    let ort_tensor = ort::value::Tensor::from_array((image_nchw.shape, image_nchw.into_vec()))?;

    println!("ort_tensor: {:?}", ort_tensor.shape());

    // get the inputs names
    let inputs_names = model
        .inputs()
        .iter()
        .map(|x| x.name().to_string())
        .collect::<Vec<_>>();

    println!("inputs_name: {inputs_names:?}");

    // get the outputs names
    let outputs_names = model
        .outputs()
        .iter()
        .map(|x| x.name().to_string())
        .collect::<Vec<_>>();

    println!("outputs_name: {outputs_names:?}");

    // warm-up runs absorb the one-off allocation and graph setup cost
    for _ in 0..args.warmup {
        model.run(ort::inputs![
            "input" => &ort_tensor,
        ])?;
    }

    // time only `model.run` and keep the output of the last run
    let num_iterations = args.num_iterations.get();
    let mut latencies_ms = Vec::with_capacity(num_iterations);
    let mut last_output = None;
    for i in 0..num_iterations {
        let time = Instant::now();
        let outputs = model.run(ort::inputs![
            "input" => &ort_tensor,
        ])?;
        latencies_ms.push(time.elapsed().as_secs_f64() * 1000.0);

        if i + 1 == num_iterations {
            let (out_shape, out_ort) = outputs["output"].try_extract_tensor::<f32>()?;
            last_output = Some((out_shape.to_vec(), out_ort.to_vec()));
        }
    }

    print_latency_stats(args.device, args.warmup, &mut latencies_ms);

    let (out_shape, out_ort) = last_output.ok_or("the model was not run")?;
    println!("out_shape: {out_shape:?}");

    let out_tensor = Tensor::<f32, 3>::from_shape_vec(
        [
            out_shape[0] as usize,
            out_shape[1] as usize,
            out_shape[2] as usize,
        ],
        out_ort,
    )?;

    println!("out_tensor: {:?}", out_tensor.shape);

    // parse the output tensor
    // we expect the output tensor to be a tensor of shape [1, 300, 6]
    // where each element is a detection [label, score, x, y, w, h]
    let detections = out_tensor
        .as_slice()
        .chunks_exact(6)
        .map(|chunk| Detection {
            label: chunk[0] as u32,
            score: chunk[1],
            x: chunk[2],
            y: chunk[3],
            w: chunk[4],
            h: chunk[5],
        })
        .collect::<Vec<_>>();

    // filter out detections with low confidence
    let detections = detections
        .into_iter()
        .filter(|d| d.score > 0.75)
        .collect::<Vec<_>>();

    // let's log the detections
    let mut boxes_mins = Vec::new();
    let mut boxes_sizes = Vec::new();
    for detection in detections {
        println!("{detection:?}");
        boxes_mins.push((detection.x, detection.y));
        boxes_sizes.push((detection.w, detection.h));
    }

    // create a Rerun recording stream
    let rec = rerun::RecordingStreamBuilder::new("Kornia App").spawn()?;

    rec.log(
        "output",
        &rerun::Image::from_elements(
            image.as_slice(),
            image.size().into(),
            rerun::ColorModel::RGB,
        ),
    )?;

    rec.log(
        "boxes",
        &rerun::Boxes2D::from_mins_and_sizes(boxes_mins, boxes_sizes),
    )?;

    Ok(())
}

/// Prints mean, min, max and median of the timed runs in milliseconds.
fn print_latency_stats(device: Device, warmup: usize, latencies_ms: &mut [f64]) {
    latencies_ms.sort_by(f64::total_cmp);
    let n = latencies_ms.len();
    let mean = latencies_ms.iter().sum::<f64>() / n as f64;
    let median = if n.is_multiple_of(2) {
        (latencies_ms[n / 2 - 1] + latencies_ms[n / 2]) / 2.0
    } else {
        latencies_ms[n / 2]
    };
    println!(
        "latency ms on {device} ({n} runs after {warmup} warm-up): mean {mean:.3}, min {:.3}, max {:.3}, median {median:.3}",
        latencies_ms[0],
        latencies_ms[n - 1],
    );
}
