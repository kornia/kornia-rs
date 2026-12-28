//! Camera pose from rolling-shutter images: each path of `kornia_3d` on the same
//! matches, scored against motion-capture poses.
//!
//! It reads recordings of the TUM rolling-shutter visual-inertial dataset
//! (TUM-RSVI). The images of its global-shutter camera (`cam0`) and the
//! reference poses give a map, and the images of its rolling-shutter camera
//! (`cam1`) are matched with it (`images.rs`). The recordings are 1 to 4 GB each:
//!
//! ```sh
//! curl -O https://cdn3.vision.in.tum.de/rolling/exported/euroc/dataset-seq1.tar
//! tar xf dataset-seq1.tar
//! cargo run --release -p kornia-3d --example rolling_shutter_pnp -- dataset-seq1
//! ```

mod data;
mod images;

use data::{Frame, GyroTrack, CAMERA, LINE_DELAY, MIDDLE_ROW};
use kornia_3d::camera::CameraModel;
use kornia_3d::pnp::{solve_pnp_ransac_normalized, PnPMethod, PnPResult, RansacParams};
use kornia_3d::rolling_shutter::{derotate_normalized, Readout};
use kornia_algebra::{Vec2F32, Vec3AF32, Vec3F64, SE3F64, SO3F64};
use std::error::Error;
use std::path::PathBuf;

/// Inlier threshold of the RANSACs, pixels.
const THRESHOLD_PX: f64 = 4.0;
/// A pose is a failure beyond these errors, degrees and centimetres.
const FAILED: [f64; 2] = [5.0, 50.0];

fn main() -> Result<(), Box<dyn Error>> {
    let dirs: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if dirs.is_empty() {
        return Err("give it the directory of a recording, e.g. dataset-seq1 (see main.rs)".into());
    }
    println!("rotation error in degrees, position error in cm; failed: over 5° or 50 cm");
    for dir in &dirs {
        let recording = images::read(dir)?;
        println!("\n{}: {} frames", dir.display(), recording.frames.len());
        println!(
            "{:<28}{:>9}{:>9}{:>9}{:>9}",
            "", "median °", "p90 °", "med. cm", "failed"
        );
        let mut paths: Vec<(&str, Vec<[f64; 2]>)> = Vec::new();
        for frame in &recording.frames {
            for (i, (name, pose)) in solve(frame, &recording.gyro)?.into_iter().enumerate() {
                if i == paths.len() {
                    paths.push((name, Vec::new()));
                }
                paths[i].1.push(pose_error(pose.as_ref(), frame));
            }
        }
        for (name, errors) in &paths {
            let quantile = |axis: usize, q: f64| {
                let mut e: Vec<f64> = errors.iter().map(|e| e[axis]).collect();
                e.sort_by(f64::total_cmp);
                e[((e.len() - 1) as f64 * q).round() as usize]
            };
            let failed = errors
                .iter()
                .filter(|e| e[0] > FAILED[0] || e[1] > FAILED[1]);
            println!(
                "{name:<28}{:>9.3}{:>9.3}{:>9.2}{:>9}",
                quantile(0, 0.5),
                quantile(0, 0.9),
                quantile(1, 0.5),
                failed.count()
            );
        }
    }
    Ok(())
}

/// The poses of one frame, `None` where a path found none.
type Poses = Vec<(&'static str, Option<PnPResult>)>;

/// The pose at the middle row by every path.
fn solve(frame: &Frame, gyro: &GyroTrack) -> Result<Poses, Box<dyn Error>> {
    // The camera stamps its images at row 0.
    let readout = Readout::new(LINE_DELAY);
    let t_ref = readout.time_at(frame.t_stamp, MIDDLE_ROW);

    let mut world: Vec<Vec3AF32> = Vec::new();
    let mut points: Vec<Vec2F32> = Vec::new();
    let mut times: Vec<f64> = Vec::new();
    for (pixel, &p) in frame.pixels.iter().zip(&frame.world) {
        let Some(ray) = CAMERA.unproject(pixel).filter(|ray| ray.z > 0.0) else {
            continue;
        };
        world.push(p);
        points.push(Vec2F32::new((ray.x / ray.z) as f32, (ray.y / ray.z) as f32));
        times.push(readout.time_at(frame.t_stamp, pixel.y));
    }

    let params = RansacParams {
        threshold: THRESHOLD_PX / CAMERA.fx,
        ..RansacParams::DEFAULT_NORMALIZED
    };
    let ransac = |points: &[Vec2F32]| {
        let fit = solve_pnp_ransac_normalized(&world, points, PnPMethod::P3P, &params);
        fit.ok().map(|fit| fit.pose)
    };

    let mut derotated = vec![Vec2F32::ZERO; points.len()];
    let rotation_at = |t| gyro.rotation_at(t);
    derotate_normalized(&points, &times, t_ref, rotation_at, &mut derotated)?;
    Ok(vec![
        ("global shutter", ransac(&points)),
        ("gyro de-rotation", ransac(&derotated)),
    ])
}

/// Rotation (degrees) and position (centimetres) error against the reference,
/// infinite without a pose.
fn pose_error(pose: Option<&PnPResult>, frame: &Frame) -> [f64; 2] {
    let Some(pose) = pose else {
        return [f64::INFINITY; 2];
    };
    let camera_from_world = SE3F64::new(
        SO3F64::from_matrix(&pose.rotation.into()),
        Vec3F64::from(pose.translation),
    );
    let reference = frame.world_from_camera;
    let rotation = (camera_from_world.r * reference.r).angle();
    let centre = camera_from_world.inverse().t;
    [
        rotation.to_degrees(),
        (centre - reference.t).length() * 100.0,
    ]
}
