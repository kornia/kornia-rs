//! Deskew of one 120k-point spinning-lidar sweep (KITTI-like: 0.1 s,
//! 1.2 m and 2 deg of motion): the closed-form constant-velocity deskew with
//! its range crop against the generic `deskew` with `constant_velocity`
//! (one `SE3::exp` per point), and an extrinsic `transformed`.

use criterion::{criterion_group, criterion_main, Criterion};
use kornia_3d::lidar::{constant_velocity, Scan};
use kornia_algebra::{Vec3F64, SE3F64, SO3F64};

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
    group.bench_function("transformed_120k", |b| b.iter(|| scan.transformed(delta)));
    group.finish();
}

criterion_group!(benches, bench_lidar);
criterion_main!(benches);
