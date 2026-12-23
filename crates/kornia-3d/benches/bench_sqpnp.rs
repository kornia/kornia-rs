//! SQPnP on flat targets, against P3P RANSAC and EPnP on the same scenes.
//!
//! `cargo bench -p kornia-3d --bench bench_sqpnp` first prints how often each
//! solver fails (no pose, or a rotation more than 5° off), then times one call.
//!
//! The target is a 2 m square with random points on it, or a 2 m cube for the
//! last row. The camera has f = 800 px and a 1280 × 960 image; the target sits at
//! the given distance, up to a tenth of it off axis in x and y, turned by up to 180°
//! about a random axis. Pixel noise is Gaussian. There are no outliers. The RANSAC
//! threshold is three standard deviations of the noise.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::pnp::{
    refine_pose_lm, solve_pnp, solve_pnp_ransac, sqpnp::solve_sqpnp, EPnPParams, LMRefineParams,
    PnPError, PnPMethod, PnPResult, RansacParams,
};
use kornia_algebra::{Mat3AF32, Mat3F64, Vec2F32, Vec3AF32, Vec3F64, SO3F64};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::{f64::consts::PI, hint::black_box};

const FOCAL_PX: f64 = 800.0;
const CENTER_PX: [f64; 2] = [640.0, 480.0];
const TRIALS: usize = 2000;
const MAX_ERROR_DEG: f64 = 5.0;

struct Case {
    points: usize,
    distance: f64,
    noise_px: f64,
    flat: bool,
}

const CASES: [Case; 6] = [
    case(20, 6.0, 1.0, true),
    case(20, 15.0, 1.0, true),
    case(20, 20.0, 1.0, true),
    case(50, 20.0, 1.0, true),
    case(10, 6.0, 3.0, true),
    case(20, 6.0, 1.0, false),
];

const fn case(points: usize, distance: f64, noise_px: f64, flat: bool) -> Case {
    Case {
        points,
        distance,
        noise_px,
        flat,
    }
}

impl Case {
    fn name(&self) -> String {
        let shape = if self.flat { "flat" } else { "cube" };
        let (n, d, s) = (self.points, self.distance, self.noise_px);
        format!("{shape}_{n}pt_{d}m_{s}px")
    }
}

struct Scene {
    world: Vec<Vec3AF32>,
    image: Vec<Vec2F32>,
    rotation: Mat3F64,
    noise_px: f64,
}

fn gaussian(rng: &mut StdRng) -> f64 {
    let radius = (-2.0 * rng.random_range(f64::MIN_POSITIVE..1.0).ln()).sqrt();
    radius * rng.random_range(-PI..PI).cos()
}

fn scene(case: &Case, rng: &mut StdRng) -> Scene {
    let axis = Vec3F64::new(gaussian(rng), gaussian(rng), gaussian(rng)).normalize();
    let rotation = SO3F64::exp(axis * rng.random_range(0.0..PI)).matrix();
    let mut offset = || rng.random_range(-0.1..0.1) * case.distance;
    let translation = Vec3F64::new(offset(), offset(), case.distance);
    let (world, image) = (0..case.points)
        .map(|_| {
            let mut side = || rng.random_range(-1.0..1.0);
            let p = Vec3F64::new(side(), side(), if case.flat { 0.0 } else { side() });
            let q = rotation * p + translation;
            let mut pixel = |ray: f64, center: f64| {
                (FOCAL_PX * ray / q.z + center + case.noise_px * gaussian(rng)) as f32
            };
            let uv = Vec2F32::new(pixel(q.x, CENTER_PX[0]), pixel(q.y, CENTER_PX[1]));
            (p.as_vec3af32(), uv)
        })
        .unzip();
    Scene {
        world,
        image,
        rotation,
        noise_px: case.noise_px,
    }
}

type Solver = fn(&Scene, &Mat3AF32) -> Result<PnPResult, PnPError>;

fn epnp_lm() -> PnPMethod {
    PnPMethod::EPnP(EPnPParams {
        refine_lm: Some(LMRefineParams::default()),
        ..Default::default()
    })
}

const SOLVERS: [(&str, Solver); 5] = [
    ("sqpnp", |s, k| solve_sqpnp(&s.world, &s.image, k, None)),
    ("sqpnp_lm", |s, k| {
        let p = solve_sqpnp(&s.world, &s.image, k, None)?;
        let lm = LMRefineParams::default();
        let (r, t) = (&p.rotation, &p.translation);
        refine_pose_lm(&s.world, &s.image, k, r, t, None, &lm)
    }),
    ("p3p_ransac", |s, k| {
        let params = RansacParams {
            threshold: 3.0 * s.noise_px,
            ..Default::default()
        };
        solve_pnp_ransac(&s.world, &s.image, k, None, PnPMethod::P3P, &params)
            .map(|r| r.pose)
            .map_err(|e| PnPError::InvalidInput(e.to_string()))
    }),
    ("epnp", |s, k| {
        solve_pnp(&s.world, &s.image, k, None, PnPMethod::EPnPDefault)
    }),
    ("epnp_lm", |s, k| {
        solve_pnp(&s.world, &s.image, k, None, epnp_lm())
    }),
];

/// Percentage of `scenes` without a pose within `MAX_ERROR_DEG` of the truth.
fn failure_rate(scenes: &[Scene], k: &Mat3AF32, solve: Solver) -> f64 {
    let failed = scenes.iter().filter(|s| {
        !solve(s, k).is_ok_and(|pose| {
            let error =
                SO3F64::from_matrix(&(Mat3F64::from(pose.rotation) * s.rotation.transpose()));
            error.log().length().to_degrees() <= MAX_ERROR_DEG
        })
    });
    100.0 * failed.count() as f64 / scenes.len() as f64
}

fn bench_sqpnp(c: &mut Criterion) {
    let k = Mat3AF32::from_cols_array(&[
        FOCAL_PX as f32,
        0.0,
        0.0,
        0.0,
        FOCAL_PX as f32,
        0.0,
        CENTER_PX[0] as f32,
        CENTER_PX[1] as f32,
        1.0,
    ]);
    print!("failures over {TRIALS} scenes (%)");
    SOLVERS.iter().for_each(|(name, _)| print!(" | {name:>10}"));
    println!();
    let mut group = c.benchmark_group("sqpnp");
    for case in &CASES {
        let mut rng = StdRng::seed_from_u64(0);
        let scenes: Vec<_> = (0..TRIALS).map(|_| scene(case, &mut rng)).collect();
        print!("{:<31}", case.name());
        for (_, solve) in SOLVERS {
            print!(" | {:>10.1}", failure_rate(&scenes, &k, solve));
        }
        println!();
        for (name, solve) in SOLVERS {
            group.bench_function(BenchmarkId::new(name, case.name()), |b| {
                let mut next = scenes.iter().cycle();
                b.iter(|| next.next().map(|s| solve(black_box(s), &k)));
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_sqpnp);
criterion_main!(benches);
