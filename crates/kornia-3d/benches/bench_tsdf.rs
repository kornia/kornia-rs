//! Warmed `TsdfVolume::integrate` steps on a synthetic 640x480 `u16` depth
//! frame with colour (a slanted wall with a bump, 1-3 m away), 2 cm and 5 cm
//! voxels: `Scalar`, and `Simd` inside a rayon pool (the parallel path).
//! Every iteration integrates the same frame and pose, so after warm-up no
//! block is allocated and the time is the steady per-frame cost.
//!
//! On the volume those steps build, `raycast` times `raycast_into` from the
//! integration pose (serial) and `raycast_pool` the same call inside the
//! pool (rows in parallel); `mesh` times a full `extract_mesh_into` (normals and
//! colours on) into a reused mesh; `mesh_update` times `update_mesh_cache`
//! after one more integration step on a warm cache; `raycast_color` is
//! `raycast` with the colour map on.
//!
//! `tsdf_submap_640x480` times `SubmapTsdf::integrate` (one agent, one
//! sensor, one submap, inside the pool) and its serial `raycast_into`.
//!
//! With `--features cuda`, `tsdf_cuda_640x480` times the same integrate,
//! raycast, full mesh and `mesh_update` on `CudaTsdfVolume` (each timed
//! batch is bracketed by stream synchronisations).
//!
//! `cargo bench -p kornia-3d --bench bench_tsdf [--features cuda]`
//! Pool size: `RAYON_NUM_THREADS`.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::camera::PinholeCamera;
use kornia_3d::depth::DepthImage;
use kornia_3d::mesh::TriangleMesh;
use kornia_3d::pose::Pose3d;
use kornia_3d::tsdf::{
    AgentId, AgentStep, BlockMeshCache, DepthRange, MeshParams, PinholeSensor, RaycastMaps,
    RaycastParams, RigSensor, SensorFrame, SensorId, SensorObservation, SensorRig, SpawnPolicy,
    SubmapFilter, SubmapParams, SubmapTsdf, TsdfKernel, TsdfLayout, TsdfParams, TsdfVolume,
    TsdfWorkspace,
};
use kornia_image::{Image, ImageSize};
use std::hint::black_box;
use std::time::{Duration, Instant};

const SIZE: ImageSize = ImageSize {
    width: 640,
    height: 480,
};
const VOXELS_M: [f32; 2] = [0.02, 0.05];
const WARMUP_STEPS: usize = 3;

/// Depth in millimetres: a wall from 1 m (left) to 3 m (right) with a
/// 0.3 m bump in the middle.
fn depth() -> DepthImage<u16> {
    let (w, h) = (SIZE.width, SIZE.height);
    let mut mm = Vec::with_capacity(w * h);
    for v in 0..h {
        for u in 0..w {
            let (x, y) = (u as f32 / w as f32, v as f32 / h as f32);
            let r2 = (x - 0.5).powi(2) + (y - 0.5).powi(2);
            let z = 1.0 + 2.0 * x - 0.3 * (-r2 / 0.02).exp();
            mm.push((z * 1000.0) as u16);
        }
    }
    let img = Image::new(SIZE, mm).expect("depth image");
    DepthImage::new(img, 1000.0).expect("depth scale")
}

fn camera() -> PinholeCamera {
    PinholeCamera {
        fx: 525.0,
        fy: 525.0,
        cx: 319.5,
        cy: 239.5,
        ..PinholeCamera::IDENTITY
    }
}

fn sensor(camera: &PinholeCamera) -> PinholeSensor {
    let range = DepthRange::new(0.1, 4.0).expect("range");
    PinholeSensor::new(camera, SIZE, range).expect("sensor")
}

fn color() -> Image<u8, 3> {
    Image::from_size_val(SIZE, 128).expect("colour")
}

fn bench_integrate(c: &mut Criterion) {
    let camera = camera();
    let sensor = sensor(&camera);
    let depth = depth();
    let color = color();
    let obs = [SensorObservation {
        sensor: &sensor,
        volume_from_sensor: Pose3d::IDENTITY,
        depth: (&depth).into(),
        color: Some(&color),
    }];
    let pool = rayon::ThreadPoolBuilder::new().build().expect("pool");

    let mut group = c.benchmark_group("tsdf_integrate_640x480");
    for voxel in VOXELS_M {
        for kernel in [TsdfKernel::Scalar, TsdfKernel::Simd] {
            let layout = TsdfLayout::new(voxel, 4.0).expect("layout");
            let mut vol = TsdfVolume::new(layout, TsdfParams::default()).expect("volume");
            let mut ws = TsdfWorkspace::new(kernel);
            let id = BenchmarkId::new(format!("{kernel:?}"), format!("{}cm", voxel * 100.0));
            pool.install(|| {
                for _ in 0..WARMUP_STEPS {
                    vol.integrate(&mut ws, &obs).expect("warm-up step");
                }
            });
            // each batch runs inside the pool; only the steps are timed
            group.bench_function(id, |b| {
                b.iter_custom(|iters| {
                    pool.install(|| {
                        let start = Instant::now();
                        for _ in 0..iters {
                            vol.integrate(&mut ws, black_box(&obs)).expect("step");
                        }
                        start.elapsed()
                    })
                })
            });
        }
    }
    group.finish();
}

/// Serial and pooled `raycast`, full `mesh` and `mesh_update` on a warm volume.
fn bench_raycast_mesh(c: &mut Criterion) {
    let camera = camera();
    let sensor = sensor(&camera);
    let depth = depth();
    let color = color();
    let obs = [SensorObservation {
        sensor: &sensor,
        volume_from_sensor: Pose3d::IDENTITY,
        depth: (&depth).into(),
        color: Some(&color),
    }];
    let pool = rayon::ThreadPoolBuilder::new().build().expect("pool");
    let mut group = c.benchmark_group("tsdf_view_640x480");
    for voxel in VOXELS_M {
        let layout = TsdfLayout::new(voxel, 4.0).expect("layout");
        let mut vol = TsdfVolume::new(layout, TsdfParams::default()).expect("volume");
        let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
        for _ in 0..WARMUP_STEPS {
            vol.integrate(&mut ws, &obs).expect("step");
        }
        let cm = format!("{}cm", voxel * 100.0);

        let params = RaycastParams::new(&layout, 0.1, 4.0).expect("raycast params");
        let mut maps = RaycastMaps::new(SIZE, false).expect("maps");
        group.bench_function(BenchmarkId::new("raycast", &cm), |b| {
            b.iter(|| {
                vol.raycast_into(&camera, black_box(&Pose3d::IDENTITY), &params, &mut maps)
                    .expect("raycast")
            })
        });
        let color_params = RaycastParams {
            colors: true,
            ..params
        };
        let mut color_maps = RaycastMaps::new(SIZE, true).expect("colour maps");
        vol.raycast_into(&camera, &Pose3d::IDENTITY, &color_params, &mut color_maps)
            .expect("raycast");
        let colors = color_maps.colors().expect("colour map");
        assert!(colors.as_slice().iter().any(|&c| c != 0), "no colour hit");
        group.bench_function(BenchmarkId::new("raycast_color", &cm), |b| {
            b.iter(|| {
                vol.raycast_into(
                    &camera,
                    black_box(&Pose3d::IDENTITY),
                    &color_params,
                    &mut color_maps,
                )
                .expect("raycast")
            })
        });
        group.bench_function(BenchmarkId::new("raycast_pool", &cm), |b| {
            pool.install(|| {
                b.iter(|| {
                    vol.raycast_into(&camera, black_box(&Pose3d::IDENTITY), &params, &mut maps)
                        .expect("raycast")
                })
            })
        });

        let mesh_params = MeshParams {
            normals: true,
            colors: true,
            ..MeshParams::default()
        };
        let mut mesh = TriangleMesh::new();
        vol.extract_mesh_into(&mut ws, &mesh_params, &mut mesh)
            .expect("warm-up mesh");
        group.bench_function(BenchmarkId::new("mesh", &cm), |b| {
            b.iter(|| {
                vol.extract_mesh_into(&mut ws, black_box(&mesh_params), &mut mesh)
                    .expect("mesh")
            })
        });

        let mut cache = BlockMeshCache::new();
        group.bench_function(BenchmarkId::new("mesh_update", &cm), |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    vol.update_mesh_cache(&mut ws, &mesh_params, &mut cache)
                        .expect("warm cache");
                    vol.integrate(&mut ws, &obs).expect("step");
                    let start = Instant::now();
                    black_box(
                        vol.update_mesh_cache(&mut ws, black_box(&mesh_params), &mut cache)
                            .expect("update"),
                    );
                    total += start.elapsed();
                }
                total
            })
        });
    }
    group.finish();
}

/// `SubmapTsdf` integrate (in the pool) and serial raycast.
fn bench_submap(c: &mut Criterion) {
    let camera = camera();
    let sensor = sensor(&camera);
    let depth = depth();
    let color = color();
    let frames = [SensorFrame {
        sensor: SensorId(0),
        depth: (&depth).into(),
        color: Some(&color),
    }];
    let pool = rayon::ThreadPoolBuilder::new().build().expect("pool");
    let mut group = c.benchmark_group("tsdf_submap_640x480");
    for voxel in VOXELS_M {
        let layout = TsdfLayout::new(voxel, 4.0).expect("layout");
        let mut map = SubmapTsdf::new(SubmapParams {
            layout,
            volume: TsdfParams::default(),
            arena_blocks: 1 << 16,
            max_submaps: 1,
        })
        .expect("submap map");
        let rig = SensorRig::new(vec![RigSensor {
            id: SensorId(0),
            sensor: sensor.clone(),
            body_from_sensor: Pose3d::IDENTITY,
        }])
        .expect("rig");
        map.add_agent(AgentId(0), rig, SpawnPolicy::default())
            .expect("agent");
        let mut ws = TsdfWorkspace::new(TsdfKernel::Simd);
        // stamps must strictly increase per agent
        let mut stamp = 0u64;
        let mut step = |map: &mut SubmapTsdf, ws: &mut TsdfWorkspace| {
            stamp += 1;
            let s = AgentStep {
                agent: AgentId(0),
                stamp,
                world_from_body: Pose3d::IDENTITY,
                frames: &frames,
            };
            map.integrate(ws, black_box(&s)).expect("step");
        };
        pool.install(|| {
            for _ in 0..WARMUP_STEPS {
                step(&mut map, &mut ws);
            }
        });
        let cm = format!("{}cm", voxel * 100.0);
        group.bench_function(BenchmarkId::new("integrate", &cm), |b| {
            b.iter_custom(|iters| {
                pool.install(|| {
                    let start = Instant::now();
                    for _ in 0..iters {
                        step(&mut map, &mut ws);
                    }
                    start.elapsed()
                })
            })
        });

        let params = RaycastParams::new(&layout, 0.1, 4.0).expect("raycast params");
        let mut maps = RaycastMaps::new(SIZE, false).expect("maps");
        group.bench_function(BenchmarkId::new("raycast", &cm), |b| {
            b.iter(|| {
                map.raycast_into(
                    &mut ws,
                    &camera,
                    black_box(&Pose3d::IDENTITY),
                    SubmapFilter::All,
                    &params,
                    &mut maps,
                )
                .expect("raycast")
            })
        });
    }
    group.finish();
}

#[cfg(feature = "cuda")]
fn bench_cuda(c: &mut Criterion) {
    use kornia_3d::tsdf::CudaTsdfVolume;
    let stream = cudarc::driver::CudaContext::new(0)
        .and_then(|ctx| ctx.new_stream())
        .expect("CUDA device 0");
    let camera = camera();
    let sensor = sensor(&camera);
    let depth = depth();
    let color = color();
    let obs = [SensorObservation {
        sensor: &sensor,
        volume_from_sensor: Pose3d::IDENTITY,
        depth: (&depth).into(),
        color: Some(&color),
    }];
    // times `iters` calls of `f` between two stream synchronisations
    let timed = |iters: u64, f: &mut dyn FnMut()| {
        stream.synchronize().expect("sync");
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        stream.synchronize().expect("sync");
        start.elapsed()
    };
    let mut group = c.benchmark_group("tsdf_cuda_640x480");
    for voxel in VOXELS_M {
        let layout = TsdfLayout::new(voxel, 4.0).expect("layout");
        let mut vol =
            CudaTsdfVolume::new(layout, TsdfParams::default(), stream.clone()).expect("volume");
        for _ in 0..WARMUP_STEPS {
            vol.integrate(&obs).expect("warm-up step");
        }
        let cm = format!("{}cm", voxel * 100.0);
        group.bench_function(BenchmarkId::new("integrate", &cm), |b| {
            b.iter_custom(|iters| {
                timed(iters, &mut || {
                    black_box(vol.integrate(black_box(&obs)).expect("step"));
                })
            })
        });

        let params = RaycastParams::new(&layout, 0.1, 4.0).expect("raycast params");
        let mut maps = RaycastMaps::new(SIZE, false).expect("maps");
        group.bench_function(BenchmarkId::new("raycast", &cm), |b| {
            b.iter_custom(|iters| {
                timed(iters, &mut || {
                    vol.raycast_into(&camera, black_box(&Pose3d::IDENTITY), &params, &mut maps)
                        .expect("raycast")
                })
            })
        });

        let mesh_params = MeshParams {
            normals: true,
            colors: true,
            ..MeshParams::default()
        };
        let mut mesh = TriangleMesh::new();
        vol.extract_mesh_into(&mesh_params, &mut mesh)
            .expect("warm-up mesh");
        group.bench_function(BenchmarkId::new("mesh", &cm), |b| {
            b.iter_custom(|iters| {
                timed(iters, &mut || {
                    vol.extract_mesh_into(black_box(&mesh_params), &mut mesh)
                        .expect("mesh")
                })
            })
        });

        // only the update is timed; the integration step is untimed
        let mut cache = BlockMeshCache::new();
        group.bench_function(BenchmarkId::new("mesh_update", &cm), |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    vol.update_mesh_cache(&mesh_params, &mut cache)
                        .expect("warm cache");
                    vol.integrate(&obs).expect("step");
                    total += timed(1, &mut || {
                        black_box(
                            vol.update_mesh_cache(black_box(&mesh_params), &mut cache)
                                .expect("update"),
                        );
                    });
                }
                total
            })
        });
    }
    group.finish();
}

#[cfg(not(feature = "cuda"))]
criterion_group!(benches, bench_integrate, bench_raycast_mesh, bench_submap);
#[cfg(feature = "cuda")]
criterion_group!(
    benches,
    bench_integrate,
    bench_raycast_mesh,
    bench_submap,
    bench_cuda
);
criterion_main!(benches);
