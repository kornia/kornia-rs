//! UP2P against P3P inside `solve_pnp_ransac`, over the share of wrong matches and the error of the
//! vertical. `cargo bench -p kornia-3d --bench bench_up2p` prints a Markdown table.
//!
//! Each cell covers the same 1000 random poses and verticals with the default `RansacParams`. The
//! camera has f = 800 px and sees the points anywhere in its 1280 × 960 image, at depths of 2 to 10.
//! Pixel noise is Gaussian and a wrong match gets a random pixel. The vertical in the camera frame is
//! turned by exactly the given angle. A pose counts as found when its rotation is less than 1° off
//! and its camera centre less than 0.1. The errors are medians over all scenes, the draws and times
//! are means, and each call is timed as the best of three.
use kornia_3d::pnp::{solve_pnp_ransac, PnPMethod, RansacParams, UP2PParams};
use kornia_algebra::{Mat3AF32, Mat3F64, Vec2F32, Vec3AF32, Vec3F64, SO3F64};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::{f64::consts::PI, hint::black_box, time::Instant};

mod common;
use common::gaussian;

const SCENES: u64 = 1000;
/// Errors of the vertical in degrees, one UP2P column each.
const TILTS_DEG: [f64; 5] = [0.0, 0.5, 1.0, 2.0, 5.0];

struct Scene {
    world: Vec<Vec3AF32>,
    image: Vec<Vec2F32>,
    rotation: Mat3F64,
    center: Vec3F64,
    /// One per column: P3P, then UP2P with each of [`TILTS_DEG`].
    methods: Vec<PnPMethod>,
}

fn direction(rng: &mut StdRng) -> Vec3F64 {
    Vec3F64::new(gaussian(rng), gaussian(rng), gaussian(rng)).normalize()
}

fn scene(matches: usize, wrong: usize, noise_px: f64, rng: &mut StdRng) -> Scene {
    let rotation = SO3F64::exp(direction(rng) * rng.random_range(0.0..PI)).matrix();
    let center = direction(rng) * rng.random_range(0.0..5.0);
    let (world, image) = (0..matches)
        .map(|i| {
            let mut pixel = || [1280.0, 960.0].map(|size| rng.random_range(0.0..size));
            let ([u, v], random) = (pixel(), pixel());
            let ray = Vec3F64::new((u - 640.0) / 800.0, (v - 480.0) / 800.0, 1.0);
            let point = rotation.transpose() * (ray * rng.random_range(2.0..10.0)) + center;
            let noisy = [u, v].map(|x| x + noise_px * gaussian(rng));
            let [u, v] = if i < wrong { random } else { noisy };
            (point.as_vec3af32(), Vec2F32::new(u as f32, v as f32))
        })
        .unzip();
    let up_world = direction(rng);
    let up_camera = rotation * up_world;
    let axis = up_camera.cross(direction(rng)).normalize();
    let up2p = TILTS_DEG.map(|tilt| {
        let tilted = SO3F64::exp(axis * tilt.to_radians()).matrix() * up_camera;
        PnPMethod::UP2P(UP2PParams {
            gravity_world: up_world.as_vec3af32(),
            gravity_camera: tilted.as_vec3af32(),
        })
    });
    Scene {
        world,
        image,
        rotation,
        center,
        methods: [PnPMethod::P3P].into_iter().chain(up2p).collect(),
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Poses found (%), rotation error (°), centre error, draws and time (µs) of one column.
fn measure(scenes: &[Scene], k: &Mat3AF32, column: usize) -> [f64; 5] {
    let (mut found, mut draws, mut micros) = (0, 0, 0.0);
    let (mut rotation_errors, mut center_errors) = (Vec::new(), Vec::new());
    for (seed, scene) in (0..).zip(scenes) {
        let params = RansacParams {
            random_seed: Some(seed),
            ..RansacParams::DEFAULT
        };
        let (mut fastest, mut errors) = (f64::INFINITY, [f64::INFINITY; 2]);
        for _ in 0..3 {
            let method = scene.methods[column].clone();
            let start = Instant::now();
            let result = solve_pnp_ransac(&scene.world, &scene.image, k, None, method, &params);
            fastest = fastest.min(start.elapsed().as_secs_f64() * 1e6);
            if let Ok(result) = black_box(result) {
                let inverse = Mat3F64::from(result.pose.rotation).transpose();
                let center = -(inverse * Vec3F64::from(result.pose.translation));
                let turn = SO3F64::from_matrix(&(scene.rotation * inverse)).log();
                errors = [turn.length().to_degrees(), (center - scene.center).length()];
                draws += result.num_iterations;
            }
        }
        micros += fastest;
        found += usize::from(errors[0] < 1.0 && errors[1] < 0.1);
        rotation_errors.push(errors[0]);
        center_errors.push(errors[1]);
    }
    let count = scenes.len() as f64;
    [
        100.0 * found as f64 / count,
        median(rotation_errors),
        median(center_errors),
        draws as f64 / (3.0 * count),
        micros / count,
    ]
}

fn main() {
    let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 640.0, 480.0, 1.0]);
    print!("| Matches | Noise (px) | Wrong (%) | Value | P3P |");
    TILTS_DEG.iter().for_each(|t| print!(" UP2P {t}° |"));
    println!("\n|--:|--:|--:|---|--:|{}", "--:|".repeat(TILTS_DEG.len()));
    for (matches, noise_px) in [(100, 0.5), (100, 1.0), (20, 0.5), (20, 1.0)] {
        for wrong_percent in [30, 50, 80] {
            let mut rng = StdRng::seed_from_u64(0);
            let wrong = matches * wrong_percent / 100;
            let scenes: Vec<_> = (0..SCENES)
                .map(|_| scene(matches, wrong, noise_px, &mut rng))
                .collect();
            let columns = [0, 1, 2, 3, 4, 5].map(|column| measure(&scenes, &k, column));
            let values = ["found (%)", "rotation (°)", "centre", "draws", "time (µs)"];
            for (row, (value, digits)) in values.into_iter().zip([1, 3, 4, 0, 0]).enumerate() {
                print!("| {matches} | {noise_px} | {wrong_percent} | {value} |");
                columns
                    .iter()
                    .for_each(|c| print!(" {:.digits$} |", c[row]));
                println!();
            }
        }
    }
}
