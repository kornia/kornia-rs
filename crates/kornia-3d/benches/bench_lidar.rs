//! Deskew of one 120k-point spinning-lidar sweep (KITTI-like: 0.1 s,
//! 1.2 m and 2 deg of motion): the closed-form constant-velocity deskew with
//! its range crop against the generic `deskew` with `constant_velocity`
//! (one `SE3::exp` per point), and an extrinsic `transformed`.
//!
//! `Lidar2d`: Karto-style correlative matching of a 181-beam scan against a
//! 10 m x 8 m room seen by 70 buffered scans (1 cm grid, 3 cm smear): the
//! grid build (new and in-place rebuild) and `correlative_match` with
//! Karto's windows, and `correlative_refine` from its result, also for a full
//! turn of 720 beams.

use criterion::{criterion_group, criterion_main, Criterion};
use kornia_3d::lidar::{constant_velocity, Scan};
use kornia_3d::registration::{
    correlative_match, correlative_refine, CorrelativeParams, CorrelativeRefineParams,
    CorrelativeRefineScratch, LikelihoodGrid2d,
};
use kornia_algebra::{Vec3F64, SE3F64, SO3F64};
use std::hint::black_box;

const N: usize = 120_000;

fn sweep() -> Scan {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut pts, mut times) = (Vec::with_capacity(N), Vec::with_capacity(N));
    for i in 0..N {
        let az = i as f64 / N as f64 * std::f64::consts::TAU;
        let r = 2.0 + 60.0 * rnd();
        let el = (rnd() - 0.5) * 0.45;
        pts.push([
            r * az.cos() * el.cos(),
            r * az.sin() * el.cos(),
            r * el.sin(),
        ]);
        times.push(i as f64 / N as f64 * 0.1);
    }
    Scan::new(pts, times, None).unwrap()
}

fn bench_lidar(c: &mut Criterion) {
    let mut group = c.benchmark_group("Lidar");
    group.sample_size(20);
    let scan = sweep();
    let delta = SE3F64::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.0, 2f64.to_radians())),
        Vec3F64::new(1.2, 0.02, 0.0),
    );
    group.bench_function("deskew_constant_velocity_120k", |b| {
        b.iter(|| scan.deskew_constant_velocity(delta, 0.1, 0.1, 0.0..=f64::INFINITY))
    });
    let mut dst = Scan::default();
    group.bench_function("deskew_constant_velocity_into_120k", |b| {
        b.iter(|| {
            scan.deskew_constant_velocity_into(delta, 0.1, 0.1, 0.0..=f64::INFINITY, &mut dst)
        })
    });
    group.bench_function("deskew_generic_constant_velocity_120k", |b| {
        b.iter(|| scan.deskew(0.1, constant_velocity(delta, 0.0, 0.1)))
    });
    // The odometry's half-voxel downsample (KISS-ICP default 1 m voxel).
    group.bench_function("deskew_then_first_per_voxel_120k", |b| {
        b.iter(|| {
            let f = black_box(&scan).deskew_constant_velocity(
                black_box(delta),
                0.1,
                0.1,
                0.0..=f64::INFINITY,
            );
            kornia_3d::voxel::first_per_voxel(f.points(), black_box(0.5))
        })
    });
    group.bench_function("deskew_first_per_voxel_120k", |b| {
        b.iter(|| {
            black_box(&scan).deskew_first_per_voxel(
                black_box(delta),
                0.1,
                0.1,
                0.0..=f64::INFINITY,
                black_box(0.5),
            )
        })
    });
    group.bench_function("transformed_120k", |b| b.iter(|| scan.transformed(delta)));
    group.finish();
}

/// Beam endpoints of a 181-beam, 180° scan from `(x, y, yaw)` in a box room
/// `[-4, 6] x [-3, 5]` with a pillar, in the sensor frame.
fn scan2d(x: f64, y: f64, yaw: f64) -> Vec<[f64; 2]> {
    beams2d(x, y, yaw, 181, std::f64::consts::PI / 180.0)
}

/// [`scan2d`] with `n` beams, `step` radians apart.
fn beams2d(x: f64, y: f64, yaw: f64, n: usize, step: f64) -> Vec<[f64; 2]> {
    (0..n)
        .map(|i| {
            let a = yaw - std::f64::consts::FRAC_PI_2 + i as f64 * step;
            let (dx, dy) = (a.cos(), a.sin());
            let mut t = f64::INFINITY;
            for (lo, hi, d, o) in [(-4.0, 6.0, dx, x), (-3.0, 5.0, dy, y)] {
                if d > 1e-12 {
                    t = t.min((hi - o) / d);
                } else if d < -1e-12 {
                    t = t.min((lo - o) / d);
                }
            }
            // Pillar: the disc of radius 0.4 at (2, 1).
            let (px, py) = (x - 2.0, y - 1.0);
            let b = px * dx + py * dy;
            let disc = b * b - (px * px + py * py - 0.16);
            if disc > 0.0 && -b - disc.sqrt() > 0.0 {
                t = t.min(-b - disc.sqrt());
            }
            let a_local = a - yaw;
            [t * a_local.cos(), t * a_local.sin()]
        })
        .collect()
}

fn bench_lidar2d(c: &mut Criterion) {
    let mut group = c.benchmark_group("Lidar2d");
    group.sample_size(20);
    let mut map = Vec::new();
    for k in 0..70 {
        let (x, y, yaw) = (-2.0 + k as f64 * 0.05, 0.3, k as f64 * 0.09);
        let (s, c) = yaw.sin_cos();
        map.extend(
            scan2d(x, y, yaw)
                .into_iter()
                .map(|p| [c * p[0] - s * p[1] + x, s * p[0] + c * p[1] + y]),
        );
    }
    let truth = SE3F64::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.5)),
        Vec3F64::new(1.5, 0.3, 0.0),
    );
    let scan = scan2d(1.5, 0.3, 0.5);
    let guess = SE3F64::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.45)),
        Vec3F64::new(1.45, 0.33, 0.0),
    );
    let anchor = [guess.t.x, guess.t.y];
    group.bench_function("grid_build_12k_points", |b| {
        b.iter(|| LikelihoodGrid2d::new(black_box(&map), 0.01, 0.03, anchor).unwrap())
    });
    let mut grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, anchor).unwrap();
    group.bench_function("grid_rebuild_12k_points", |b| {
        b.iter(|| grid.rebuild(black_box(&map), anchor).unwrap())
    });
    let params = CorrelativeParams::default();
    let res = correlative_match(&grid, &scan, &guess, &params).unwrap();
    assert!((res.pose.t - truth.t).length() < 0.02);
    group.bench_function("correlative_match_181", |b| {
        b.iter(|| correlative_match(&grid, black_box(&scan), black_box(&guess), &params).unwrap())
    });
    let mut scratch = CorrelativeRefineScratch::default();
    let turn = beams2d(1.5, 0.3, 0.5, 720, 0.5f64.to_radians());
    for (name, scan) in [("181", &scan), ("720", &turn)] {
        group.bench_function(format!("correlative_refine_{name}"), |b| {
            let refine = CorrelativeRefineParams::default();
            b.iter(|| {
                let (scan, pose) = (black_box(scan), black_box(&res.pose));
                correlative_refine(&grid, scan, pose, &refine, &mut scratch).unwrap()
            })
        });
    }
    group.finish();
}

/// The same room seen by full turns of 500 beams with 1 cm of range noise: the
/// grids of a small spinning lidar, and a search over 1 m and 45 degrees on a
/// five times coarser grid.
fn bench_spinning_lidar2d(c: &mut Criterion) {
    let mut group = c.benchmark_group("Lidar2d");
    group.sample_size(20);
    let mut noise = 0x9e37_79b9_7f4a_7c15u64;
    let mut noisy = |x: f64, y: f64, yaw: f64| -> Vec<[f64; 2]> {
        let mut scan = beams2d(x, y, yaw, 500, std::f64::consts::TAU / 500.0);
        for p in &mut scan {
            noise ^= noise << 13;
            noise ^= noise >> 7;
            noise ^= noise << 17;
            let shift = 0.02 * ((noise >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
            let range = p[0].hypot(p[1]);
            *p = p.map(|v| v * (1.0 + shift / range));
        }
        scan
    };
    let mut map = Vec::new();
    for k in 0..70 {
        let (x, y, yaw) = (-2.0 + k as f64 * 0.05, 0.3, k as f64 * 0.09);
        let (s, c) = yaw.sin_cos();
        map.extend(
            noisy(x, y, yaw)
                .into_iter()
                .map(|p| [c * p[0] - s * p[1] + x, s * p[0] + c * p[1] + y]),
        );
    }
    let scan = noisy(1.5, 0.3, 0.5);
    let guess = SE3F64::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.45)),
        Vec3F64::new(1.45, 0.33, 0.0),
    );
    let anchor = [guess.t.x, guess.t.y];
    let near = CorrelativeParams::default();
    let wide = CorrelativeParams {
        linear_window: 1.0,
        angular_window: 45f64.to_radians(),
        ..near
    };
    for (name, cell, smear, params) in [
        ("spinning", 0.01, 0.03, near),
        ("spinning_wide", 0.05, 0.1, wide),
    ] {
        let mut grid = LikelihoodGrid2d::new(&map, cell, smear, anchor).unwrap();
        group.bench_function(format!("{name}_grid_rebuild"), |b| {
            b.iter(|| grid.rebuild(black_box(&map), anchor).unwrap())
        });
        group.bench_function(format!("{name}_match"), |b| {
            let (scan, guess) = (black_box(&scan), black_box(&guess));
            b.iter(|| correlative_match(&grid, scan, guess, &params).unwrap())
        });
    }
    group.finish();
}

criterion_group!(benches, bench_lidar, bench_lidar2d, bench_spinning_lidar2d);
criterion_main!(benches);
