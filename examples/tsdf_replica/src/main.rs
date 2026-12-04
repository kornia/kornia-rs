//! Fuses a Replica (NICE-SLAM layout) sequence into a TSDF volume and times
//! it the way `scripts/tsdf/bench_open3d_vbg.py` times Open3D's
//! `VoxelBlockGrid`.
//!
//! * Frames are decoded one at a time outside the timer.
//! * The integrate timer starts after a stream sync and covers one
//!   `integrate` call. `CudaTsdfVolume::integrate` uploads depth and colour
//!   (H2D), allocates blocks, integrates and returns after a stream sync,
//!   so the call is sync-bracketed on its own. The first `--warm` frames are
//!   left out of the statistics.
//! * Full meshes (one cold, `--mesh-reps` warm) and the raycast of the last
//!   frame's view return host data, so on CUDA their timers include the D2H
//!   copy.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

use argh::FromArgs;
use kornia_3d::camera::PinholeCamera;
use kornia_3d::depth::DepthImage;
use kornia_3d::io::ply::write_ply_mesh;
use kornia_3d::mesh::TriangleMesh;
use kornia_3d::pose::Pose3d;
use kornia_3d::tsdf::{
    BlockMeshCache, DepthRange, MeshParams, PinholeSensor, PoolGrowth, RaycastMaps, RaycastParams,
    SensorObservation, TsdfKernel, TsdfLayout, TsdfParams, TsdfVolume, TsdfWorkspace,
};
use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_image::{Image, ImageSize};
use serde_json::{json, Value};

type Res<T> = Result<T, Box<dyn Error + Send + Sync>>;

/// Fuse a Replica sequence into a TSDF volume and time it.
#[derive(FromArgs)]
struct Args {
    /// scene directory holding `traj.txt` and `results/`
    #[argh(option)]
    scene: PathBuf,
    /// voxel edge in metres
    #[argh(option, default = "0.02")]
    voxel: f32,
    /// backend: cuda, simd or scalar (default cuda with `--features cuda`, else simd)
    #[argh(option, default = "default_backend()")]
    backend: String,
    /// frames to fuse
    #[argh(option, default = "2000")]
    frames: usize,
    /// leading frames left out of the statistics
    #[argh(option, default = "5")]
    warm: usize,
    /// worker threads of the simd backend
    #[argh(option, default = "6")]
    threads: usize,
    /// timed full mesh extractions after the first (cold) one
    #[argh(option, default = "3")]
    mesh_reps: usize,
    /// refresh the incremental mesh cache every N frames (0 = never), timed apart
    #[argh(option, default = "0")]
    incremental_every: usize,
    /// timed raycasts of the last frame's view, after `RAYCAST_WARM` untimed ones
    #[argh(option, default = "50")]
    raycast_reps: usize,
    /// summary JSON output
    #[argh(option)]
    out: PathBuf,
    /// PLY output of the final mesh
    #[argh(option)]
    ply: Option<PathBuf>,
}

const DEPTH_SCALE: f32 = 6553.5;
const TRUNC_VOXELS: f32 = 4.0;
const DEPTH_MIN: f32 = 0.1;
const DEPTH_MAX: f32 = 7.0;
// Effectively uncapped, like Open3D's float weight (2000 frames never
// reach 65535).
const MAX_WEIGHT: u16 = u16::MAX;
const BLOCK_CAPACITY: usize = 1 << 14;
const RAYCAST_WARM: usize = 5;
const MEMORY_EVERY: usize = 50;

/// A frame decoded off the clock.
struct Frame {
    depth: DepthImage<u16>,
    color: Image<u8, 3>,
}

fn load(scene: &Path, i: usize) -> Res<(Frame, f64)> {
    let t = Instant::now();
    let d = kornia_io::png::read_image_png_mono16(scene.join(format!("results/depth{i:06}.png")))?;
    let c = kornia_io::jpeg::read_image_jpeg_rgb8(scene.join(format!("results/frame{i:06}.jpg")))?;
    let frame = Frame {
        depth: DepthImage::new(d.into_inner(), DEPTH_SCALE)?,
        color: c.into_inner(),
    };
    Ok((frame, t.elapsed().as_secs_f64() * 1e3))
}

/// Camera-to-world poses of `traj.txt` (one row-major 4x4 per line).
fn poses(scene: &Path) -> Res<Vec<Pose3d>> {
    let text = std::fs::read_to_string(scene.join("traj.txt"))?;
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let v = line
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        if v.len() != 16 {
            return Err(format!("traj.txt: {} values on a line", v.len()).into());
        }
        let r = Mat3F64::from_cols_array(&[v[0], v[4], v[8], v[1], v[5], v[9], v[2], v[6], v[10]]);
        out.push(Pose3d::new(r, Vec3F64::new(v[3], v[7], v[11])));
    }
    Ok(out)
}

/// Summary statistics; percentiles interpolate linearly, as numpy's default.
fn stats(x: &[f64]) -> Value {
    if x.is_empty() {
        return Value::Null;
    }
    let mut s = x.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let pct = |q: f64| {
        let p = q * (n - 1) as f64;
        let (lo, hi) = (p.floor() as usize, p.ceil() as usize);
        s[lo] + (s[hi] - s[lo]) * (p - lo as f64)
    };
    let mean = s.iter().sum::<f64>() / n as f64;
    let std = (s.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    json!({"n": n, "mean": mean, "median": pct(0.5), "p95": pct(0.95),
           "min": s[0], "max": s[n - 1], "std": std})
}

/// The volume behind one backend, driven through the same calls.
enum Backend {
    Cpu(Box<TsdfVolume>, Box<TsdfWorkspace>),
    #[cfg(feature = "cuda")]
    Cuda(
        Box<kornia_3d::tsdf::CudaTsdfVolume>,
        std::sync::Arc<cudarc::driver::CudaStream>,
    ),
}

impl Backend {
    /// Waits for the volume's stream (no-op on the CPU).
    fn sync(&self) -> Res<()> {
        #[cfg(feature = "cuda")]
        if let Self::Cuda(_, s) = self {
            s.synchronize()?;
        }
        Ok(())
    }

    fn integrate(&mut self, o: &[SensorObservation<'_>]) -> Res<()> {
        match self {
            Self::Cpu(v, ws) => {
                v.integrate(ws, o)?;
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(v, _) => {
                v.integrate(o)?;
            }
        }
        Ok(())
    }

    fn mesh(&mut self, p: &MeshParams, m: &mut TriangleMesh) -> Res<()> {
        match self {
            Self::Cpu(v, ws) => v.extract_mesh_into(ws, p, m)?,
            #[cfg(feature = "cuda")]
            Self::Cuda(v, _) => v.extract_mesh_into(p, m)?,
        }
        Ok(())
    }

    fn update_mesh(&mut self, p: &MeshParams, c: &mut BlockMeshCache) -> Res<()> {
        match self {
            Self::Cpu(v, ws) => {
                v.update_mesh_cache(ws, p, c)?;
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(v, _) => {
                v.update_mesh_cache(p, c)?;
            }
        }
        Ok(())
    }

    fn raycast(
        &mut self,
        camera: &PinholeCamera,
        pose: &Pose3d,
        p: &RaycastParams,
        maps: &mut RaycastMaps,
    ) -> Res<()> {
        match self {
            Self::Cpu(v, _) => v.raycast_into(camera, pose, p, maps)?,
            #[cfg(feature = "cuda")]
            Self::Cuda(v, _) => v.raycast_into(camera, pose, p, maps)?,
        }
        Ok(())
    }

    fn blocks(&self) -> usize {
        match self {
            Self::Cpu(v, _) => v.num_blocks(),
            #[cfg(feature = "cuda")]
            Self::Cuda(v, _) => v.num_blocks(),
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            Self::Cpu(v, _) => v.memory_bytes(),
            #[cfg(feature = "cuda")]
            Self::Cuda(v, _) => v.memory_bytes(),
        }
    }

    fn is_device(&self) -> bool {
        !matches!(self, Self::Cpu(..))
    }
}

/// Free device memory (system-wide on Orin's unified memory).
#[cfg(feature = "cuda")]
fn device_free() -> Option<usize> {
    cudarc::driver::result::mem_get_info()
        .ok()
        .map(|(free, _)| free)
}

#[cfg(not(feature = "cuda"))]
fn device_free() -> Option<usize> {
    None
}

fn default_backend() -> String {
    String::from(if cfg!(feature = "cuda") {
        "cuda"
    } else {
        "simd"
    })
}

/// Lowest free device memory seen, sampled outside the timers.
struct FreeMin(Option<usize>);

impl FreeMin {
    fn sample(&mut self) {
        if let (Some(m), Some(f)) = (self.0, device_free()) {
            self.0 = Some(m.min(f));
        }
    }
}

/// Fuses a Replica sequence and prints the JSON timing summary.
fn main() -> Res<()> {
    let a: Args = argh::from_env();
    let poses = poses(&a.scene)?;
    if a.frames <= a.warm {
        return Err(format!("--frames {} must exceed --warm {}", a.frames, a.warm).into());
    }
    if poses.len() < a.frames {
        return Err(format!("{} poses for {} frames", poses.len(), a.frames).into());
    }
    // Replica's published cx/cy (599.5, 339.5) put pixel centres at
    // half-integers; kornia's at integers, hence -0.5. Open3D's truncating
    // projection applies the same shift.
    let camera = PinholeCamera {
        fx: 600.0,
        fy: 600.0,
        cx: 599.0,
        cy: 339.0,
        ..PinholeCamera::IDENTITY
    };
    let size = ImageSize {
        width: 1200,
        height: 680,
    };
    let sensor = PinholeSensor::new(&camera, size, DepthRange::new(DEPTH_MIN, DEPTH_MAX)?)?;
    let layout = TsdfLayout::new(a.voxel, TRUNC_VOXELS)?;
    let params = TsdfParams {
        max_weight: MAX_WEIGHT,
        block_capacity: BLOCK_CAPACITY,
        growth: PoolGrowth::Geometric,
        ..TsdfParams::default()
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(a.threads)
        .build()?;
    let cpu = |kernel| -> Res<(Backend, Option<usize>)> {
        Ok((
            Backend::Cpu(
                Box::new(TsdfVolume::new(layout, params.clone())?),
                Box::new(TsdfWorkspace::new(kernel)),
            ),
            None,
        ))
    };
    let (mut backend, free0) = match a.backend.as_str() {
        "simd" => cpu(TsdfKernel::Simd)?,
        "scalar" => cpu(TsdfKernel::Scalar)?,
        #[cfg(feature = "cuda")]
        "cuda" => {
            // the context exists before the memory baseline: it is not the volume's
            let stream = cudarc::driver::CudaContext::new(0)?.new_stream()?;
            let free0 = device_free();
            let volume = kornia_3d::tsdf::CudaTsdfVolume::new(layout, params, stream.clone())?;
            (Backend::Cuda(Box::new(volume), stream), free0)
        }
        b => return Err(format!("unknown backend {b} (cuda needs --features cuda)").into()),
    };
    let mesh_params = MeshParams {
        weight_threshold: 1,
        normals: true,
        colors: true,
    };
    let mut cache = BlockMeshCache::new();
    let (mut e2e, mut decode, mut incremental) = (Vec::new(), Vec::new(), Vec::new());
    let mut free_min = FreeMin(free0);
    pool.install(|| -> Res<()> {
        for (i, pose) in poses.iter().enumerate().take(a.frames) {
            let (f, decode_ms) = load(&a.scene, i)?;
            let o = [SensorObservation {
                sensor: &sensor,
                volume_from_sensor: *pose,
                depth: (&f.depth).into(),
                color: Some(&f.color),
            }];
            backend.sync()?;
            let t = Instant::now();
            backend.integrate(&o)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if i >= a.warm {
                e2e.push(ms);
                decode.push(decode_ms);
            }
            if a.incremental_every > 0 && (i + 1) % a.incremental_every == 0 {
                let t = Instant::now();
                backend.update_mesh(&mesh_params, &mut cache)?;
                incremental.push(t.elapsed().as_secs_f64() * 1e3);
            }
            if i % MEMORY_EVERY == 0 || i + 1 == a.frames {
                free_min.sample();
            }
        }
        Ok(())
    })?;

    let mut mesh = TriangleMesh::new();
    let mut mesh_ms = Vec::new();
    let ray_params = RaycastParams {
        colors: true,
        ..RaycastParams::new(&layout, DEPTH_MIN, DEPTH_MAX)?
    };
    let mut maps = RaycastMaps::new(size, true)?;
    let mut ray_ms = Vec::new();
    let last_pose = poses[a.frames - 1];
    pool.install(|| -> Res<()> {
        for _ in 0..=a.mesh_reps {
            backend.sync()?;
            let t = Instant::now();
            backend.mesh(&mesh_params, &mut mesh)?;
            mesh_ms.push(t.elapsed().as_secs_f64() * 1e3);
            free_min.sample();
        }
        for k in 0..RAYCAST_WARM + a.raycast_reps {
            backend.sync()?;
            let t = Instant::now();
            backend.raycast(&camera, &last_pose, &ray_params, &mut maps)?;
            if k >= RAYCAST_WARM {
                ray_ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
            free_min.sample();
        }
        Ok(())
    })?;
    if let Some(p) = &a.ply {
        write_ply_mesh(p, &mesh)?;
    }
    let depth = maps.depth().as_slice();
    let valid_px_frac = depth.iter().filter(|d| **d > 0.0).count() as f64 / depth.len() as f64;
    let peak_device_mb = match (free0, free_min.0) {
        (Some(f0), Some(m)) => Some(f0.saturating_sub(m) as f64 / (1 << 20) as f64),
        _ => None,
    };
    let on_device = backend.is_device();
    let summary = json!({
        "library": "kornia-rs",
        "backend": a.backend,
        "scene": a.scene,
        "voxel_m": a.voxel,
        "block_resolution": 8,
        "params": {"trunc_voxels": TRUNC_VOXELS, "depth_max": DEPTH_MAX, "depth_min": DEPTH_MIN,
                   "max_weight": MAX_WEIGHT, "mesh_weight_threshold": 1, "color": true},
        "threads": a.threads,
        "frames_integrated": a.frames,
        "warmup_frames_discarded": a.warm,
        "integrate_e2e_ms": stats(&e2e),
        "decode_ms_excluded": stats(&decode),
        "mesh_full_cold_ms": mesh_ms[0],
        "mesh_full_warm_ms": stats(&mesh_ms[1..]),
        "mesh_includes_d2h": on_device,
        "mesh_incremental_ms": stats(&incremental),
        "mesh_incremental_every": a.incremental_every,
        "mesh_vertices": mesh.vertices.len(),
        "mesh_triangles": mesh.triangles.len(),
        "raycast": {
            "view": format!("frame {} pose, {}x{}", a.frames - 1, size.width, size.height),
            "attrs": ["depth", "vertex", "normal", "color"],
            "blocks": "all",
            "includes_d2h": on_device,
            "warmup_calls_discarded": RAYCAST_WARM,
            "ms": stats(&ray_ms),
            "valid_px_frac": valid_px_frac,
        },
        "blocks": backend.blocks(),
        "volume_memory_mb": backend.memory_bytes() as f64 / (1 << 20) as f64,
        "device_peak_delta_mb": peak_device_mb,
    });
    std::fs::write(&a.out, serde_json::to_string_pretty(&summary)?)?;
    let med = |v: &Value| v["median"].as_f64().unwrap_or(f64::NAN);
    println!(
        "{} {} voxel {}: integrate median {:.2} ms p95 {:.2} | mesh warm {:.1} ms, {} tris | raycast {:.2} ms | {} blocks",
        a.scene.display(),
        a.backend,
        a.voxel,
        med(&summary["integrate_e2e_ms"]),
        summary["integrate_e2e_ms"]["p95"]
            .as_f64()
            .unwrap_or(f64::NAN),
        med(&summary["mesh_full_warm_ms"]),
        mesh.triangles.len(),
        med(&summary["raycast"]["ms"]),
        backend.blocks()
    );
    Ok(())
}
