//! Two agents map one office into TSDF submaps ([`SubmapTsdf`]) and the
//! result is written to a Rerun `.rrd` file. Dataset, run and viewing steps
//! are in `README.md`.
//!
//! Each agent spawns a new submap after 1.25 m of travel or a 90 degree
//! turn. With `--drift`, agent B reports poses with a SYNTHETIC odometry
//! drift; at the end each of its submaps is moved back with the drift known
//! at its spawn ([`SubmapTsdf::set_submap_poses`]), a stand-in for a loop
//! closure.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

use argh::FromArgs;
use kornia_3d::camera::PinholeCamera;
use kornia_3d::depth::DepthImage;
use kornia_3d::mesh::TriangleMesh;
use kornia_3d::pose::Pose3d;
use kornia_3d::tsdf::{
    AgentId, AgentStep, DepthRange, MeshParams, PinholeSensor, PoolGrowth, RigSensor, SensorFrame,
    SensorId, SensorRig, SpawnPolicy, SubmapFilter, SubmapFrame, SubmapId, SubmapMeshCache,
    SubmapParams, SubmapPose, SubmapTsdf, TsdfKernel, TsdfLayout, TsdfParams, TsdfWorkspace,
};
use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_image::{Image, ImageSize};

/// Fuse two CP-SLAM Replica agents into TSDF submaps and log them to Rerun.
#[derive(FromArgs)]
struct Args {
    /// agent A sequence directory (`traj.txt`, `results/`)
    #[argh(option)]
    agent_a: PathBuf,
    /// agent B sequence directory
    #[argh(option)]
    agent_b: PathBuf,
    /// voxel edge in metres
    #[argh(option, default = "0.02")]
    voxel: f32,
    /// frames per agent (default: all)
    #[argh(option)]
    frames: Option<usize>,
    /// integrate every Nth frame
    #[argh(option, default = "1")]
    stride: usize,
    /// integration kernel: simd or scalar
    #[argh(option, default = "String::from(\"simd\")")]
    kernel: String,
    /// output recording
    #[argh(option, default = "PathBuf::from(\"tsdf_submaps.rrd\")")]
    rrd: PathBuf,
    /// synthetic odometry drift of agent B at its last frame, metres
    #[argh(option, default = "0.0")]
    drift: f64,
}

const DEPTH_SCALE: f32 = 6553.5;
const DEPTH_MAX: f32 = 7.0;
const TRUNC_VOXELS: f32 = 4.0;
const MAX_WEIGHT: u16 = 64;
const WIDTH: usize = 1200;
const HEIGHT: usize = 680;
/// Log the cameras every this many frames.
const LOG_EVERY: usize = 10;
/// Logged depth images keep every this many pixels per axis.
const DEPTH_DOWNSCALE: usize = 4;
/// Drift yaw (radians) per metre of drift translation.
const YAW_PER_METRE: f64 = 0.2;

/// One agent of the run.
struct Agent {
    id: AgentId,
    name: &'static str,
    dir: PathBuf,
    color: [u8; 3],
    /// Ground-truth camera-to-world poses.
    poses: Vec<Pose3d>,
    /// Reported camera positions so far.
    track: Vec<[f32; 3]>,
    /// Submaps with the frame that spawned them.
    spawns: Vec<(SubmapId, usize)>,
}

/// Camera-to-world poses of `traj.txt` (one row-major 4x4 per line).
fn read_poses(dir: &Path) -> Result<Vec<Pose3d>, Box<dyn Error>> {
    let text = std::fs::read_to_string(dir.join("traj.txt"))?;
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

fn load(dir: &Path, i: usize) -> Result<(DepthImage<u16>, Image<u8, 3>), Box<dyn Error>> {
    let d = kornia_io::png::read_image_png_mono16(dir.join(format!("results/depth{i:06}.png")))?;
    let c = kornia_io::jpeg::read_image_jpeg_rgb8(dir.join(format!("results/frame{i:06}.jpg")))?;
    Ok((
        DepthImage::new(d.into_inner(), DEPTH_SCALE)?,
        c.into_inner(),
    ))
}

/// Synthetic drift at progress `s` in `[0, 1]`: a yaw about `pivot` and a
/// shift along world x, both growing linearly to `drift` metres.
fn drift_at(drift: f64, s: f64, pivot: Vec3F64) -> Pose3d {
    let (sin, cos) = (YAW_PER_METRE * drift * s).sin_cos();
    let r = Mat3F64::from_cols_array(&[cos, sin, 0.0, -sin, cos, 0.0, 0.0, 0.0, 1.0]);
    let t = pivot - r * pivot + Vec3F64::new(drift * s, 0.0, 0.0);
    Pose3d::new(r, t)
}

/// Converts a `Pose3d` into a Rerun `Transform3D` (translation plus rotation matrix).
fn transform(p: &Pose3d) -> rerun::Transform3D {
    let t = p.translation;
    let m = p.rotation.to_cols_array().map(|x| x as f32);
    rerun::Transform3D::from_translation_mat3x3(
        [t.x as f32, t.y as f32, t.z as f32],
        rerun::Mat3x3(m),
    )
}

fn log_submap(
    rec: &rerun::RecordingStream,
    agent: &Agent,
    id: SubmapId,
    pose: &Pose3d,
) -> Result<(), Box<dyn Error>> {
    let path = format!("world/submaps/{}_{}", agent.name, id.seq);
    rec.log(path.as_str(), &transform(pose))?;
    rec.log(path.as_str(), &rerun::TransformAxes3D::new(0.25))?;
    rec.log(
        path.as_str(),
        &rerun::Points3D::new([[0.0f32; 3]])
            .with_colors([agent.color])
            .with_radii([0.05])
            .with_labels([format!("{} #{}", agent.name, id.seq)]),
    )?;
    Ok(())
}

fn log_camera(
    rec: &rerun::RecordingStream,
    agent: &Agent,
    camera: &PinholeCamera,
    pose: &Pose3d,
    depth: &DepthImage<u16>,
) -> Result<(), Box<dyn Error>> {
    let path = format!("world/{}", agent.name);
    rec.log(
        format!("{path}/trajectory"),
        &rerun::LineStrips3D::new([agent.track.clone()]).with_colors([agent.color]),
    )?;
    rec.log(format!("{path}/camera"), &transform(pose))?;
    let k = DEPTH_DOWNSCALE as f32;
    let (w, h) = (WIDTH / DEPTH_DOWNSCALE, HEIGHT / DEPTH_DOWNSCALE);
    rec.log(
        format!("{path}/camera"),
        &rerun::Pinhole::from_focal_length_and_resolution(
            [camera.fx as f32 / k, camera.fy as f32 / k],
            [w as f32, h as f32],
        )
        .with_principal_point([camera.cx as f32 / k, camera.cy as f32 / k])
        .with_image_plane_distance(0.3)
        .with_color(agent.color),
    )?;
    // nearest-pixel subsampling keeps the depth units
    let src = depth.image().as_slice();
    let mut bytes = Vec::with_capacity(w * h * 2);
    for y in 0..h {
        for x in 0..w {
            let v = src[y * DEPTH_DOWNSCALE * WIDTH + x * DEPTH_DOWNSCALE];
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    rec.log(
        format!("{path}/camera/depth"),
        &rerun::DepthImage::from_gray16(bytes, [w as u32, h as u32]).with_meter(DEPTH_SCALE),
    )?;
    Ok(())
}

fn log_mesh(
    rec: &rerun::RecordingStream,
    path: &str,
    mesh: &TriangleMesh,
) -> Result<(), Box<dyn Error>> {
    rec.log(
        path,
        &rerun::Mesh3D::new(mesh.vertices.iter().copied())
            .with_triangle_indices(mesh.triangles.iter().copied())
            .with_vertex_normals(mesh.normals.iter().copied())
            .with_vertex_colors(mesh.colors.iter().copied()),
    )?;
    Ok(())
}

fn dist(a: Vec3F64, b: Vec3F64) -> f64 {
    let d = a - b;
    (d.x * d.x + d.y * d.y + d.z * d.z).sqrt()
}

/// Median and p95 of `x`.
/// Median and p95 with numpy's linear interpolation, as in `tsdf_replica`.
fn median_p95(x: &[f64]) -> (f64, f64) {
    let mut s = x.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let pct = |q: f64| {
        let p = q * (n - 1) as f64;
        let (lo, hi) = (p.floor() as usize, p.ceil() as usize);
        s[lo] + (s[hi] - s[lo]) * (p - lo as f64)
    };
    (pct(0.5), pct(0.95))
}

/// Maps the two CP-SLAM agents into submaps and writes a Rerun `.rrd` file.
fn main() -> Result<(), Box<dyn Error>> {
    let args: Args = argh::from_env();
    let kernel = match args.kernel.as_str() {
        "simd" => TsdfKernel::Simd,
        "scalar" => TsdfKernel::Scalar,
        k => return Err(format!("unknown kernel {k} (simd or scalar)").into()),
    };
    let mut agents = [
        (AgentId(0), "agent_a", &args.agent_a, [230, 120, 40]),
        (AgentId(1), "agent_b", &args.agent_b, [40, 140, 230]),
    ]
    .map(|(id, name, dir, color)| Agent {
        id,
        name,
        dir: dir.clone(),
        color,
        poses: Vec::new(),
        track: Vec::new(),
        spawns: Vec::new(),
    });
    for a in &mut agents {
        a.poses = read_poses(&a.dir)?;
    }
    let available = agents[0].poses.len().min(agents[1].poses.len());
    let n = args.frames.unwrap_or(available).min(available);
    if n == 0 {
        return Err("no frames: both agents need poses and --frames must be > 0".into());
    }
    let frames: Vec<usize> = (0..n).step_by(args.stride.max(1)).collect();
    let last = frames.last().copied().unwrap_or(0).max(1) as f64;
    let pivot = agents[1].poses[0].translation;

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
        width: WIDTH,
        height: HEIGHT,
    };
    let sensor = PinholeSensor::new(&camera, size, DepthRange::new(0.1, DEPTH_MAX)?)?;
    let mut map = SubmapTsdf::new(SubmapParams {
        layout: TsdfLayout::new(args.voxel, TRUNC_VOXELS)?,
        volume: TsdfParams {
            max_weight: MAX_WEIGHT,
            block_capacity: 1 << 14,
            growth: PoolGrowth::Geometric,
            ..TsdfParams::default()
        },
        arena_blocks: 1 << 16,
        max_submaps: 32,
    })?;
    // travel is the straight-line distance from the spawn pose, so the
    // submap count does not depend on --stride
    let spawn = SpawnPolicy {
        max_translation: 1.25,
        max_rotation: std::f64::consts::FRAC_PI_2,
        frame: SubmapFrame::BodyAtSpawn,
        ..SpawnPolicy::default()
    };
    for a in &agents {
        let rig = SensorRig::new(vec![RigSensor {
            id: SensorId(0),
            sensor: sensor.clone(),
            body_from_sensor: Pose3d::IDENTITY,
        }])?;
        map.add_agent(a.id, rig, spawn)?;
    }

    let rec = rerun::RecordingStreamBuilder::new("kornia_tsdf_submaps").save(&args.rrd)?;
    rec.log_static("world", &rerun::ViewCoordinates::RIGHT_HAND_Z_UP())?;
    let pool = rayon::ThreadPoolBuilder::new().build()?;
    let mut ws = TsdfWorkspace::new(kernel);
    let log_every = LOG_EVERY.div_ceil(args.stride.max(1));
    let mut integrate_ms = Vec::with_capacity(frames.len());

    for (i, &k) in frames.iter().enumerate() {
        let (depth_a, color_a) = load(&agents[0].dir, k)?;
        let (depth_b, color_b) = load(&agents[1].dir, k)?;
        let drift = drift_at(args.drift, k as f64 / last, pivot);
        let reported = [agents[0].poses[k], drift.compose(&agents[1].poses[k])];
        let fa = [SensorFrame {
            sensor: SensorId(0),
            depth: (&depth_a).into(),
            color: Some(&color_a),
        }];
        let fb = [SensorFrame {
            sensor: SensorId(0),
            depth: (&depth_b).into(),
            color: Some(&color_b),
        }];
        let steps = [
            AgentStep {
                agent: agents[0].id,
                stamp: k as u64,
                world_from_body: reported[0],
                frames: &fa,
            },
            AgentStep {
                agent: agents[1].id,
                stamp: k as u64,
                world_from_body: reported[1],
                frames: &fb,
            },
        ];
        let t = Instant::now();
        pool.install(|| map.integrate_batch(&mut ws, &steps))?;
        integrate_ms.push(t.elapsed().as_secs_f64() * 1e3);

        rec.set_time_sequence("frame", k as i64);
        for (a, (pose, depth)) in agents
            .iter_mut()
            .zip(reported.iter().zip([&depth_a, &depth_b]))
        {
            let c = pose.translation;
            a.track.push([c.x as f32, c.y as f32, c.z as f32]);
            let active = map.active_submap(a.id).ok_or("no active submap")?;
            if a.spawns.last().map(|s| s.0) != Some(active) {
                a.spawns.push((active, k));
                let p = map.submap_pose(active).ok_or("unknown submap")?;
                log_submap(&rec, a, active, &p)?;
            }
            if i % log_every == 0 {
                log_camera(&rec, a, &camera, pose, depth)?;
            }
        }
    }

    let mesh_params = MeshParams {
        weight_threshold: 1,
        normals: true,
        colors: true,
    };
    let mut cache = SubmapMeshCache::new();
    let t = Instant::now();
    pool.install(|| map.update_mesh_cache(&mut ws, &mesh_params, &mut cache))?;
    let mesh_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut mesh = TriangleMesh::new();
    rec.set_time_sequence("frame", n as i64);
    let b = [agents[1].id];
    let mut drift_error = None;
    if args.drift != 0.0 {
        cache.write_into(&map, SubmapFilter::Agents(&b), &mut mesh)?;
        log_mesh(&rec, "world/mesh_drifted/agent_b", &mesh)?;
        let (mut fixed, mut olds) = (Vec::new(), Vec::new());
        for &(id, k) in &agents[1].spawns {
            let old = map.submap_pose(id).ok_or("unknown submap")?;
            let d = drift_at(args.drift, k as f64 / last, pivot);
            fixed.push(SubmapPose {
                id,
                world_from_submap: d.inverse().compose(&old),
            });
            olds.push(old);
        }
        // moves submaps only; the cached meshes are reused as they are
        map.set_submap_poses(&fixed)?;
        for p in &fixed {
            log_submap(&rec, &agents[1], p.id, &p.world_from_submap)?;
        }
        // agent B camera error vs ground truth, moved with its submap
        let mut moves = Vec::new();
        for (&(id, k), old) in agents[1].spawns.iter().zip(&olds) {
            let new = map.submap_pose(id).ok_or("unknown submap")?;
            moves.push((k, new.compose(&old.inverse())));
        }
        let (mut before, mut after) = (Vec::new(), Vec::new());
        for &k in &frames {
            let (_, m) = moves.iter().rev().find(|m| m.0 <= k).ok_or("no submap")?;
            let gt = agents[1].poses[k].translation;
            let c = drift_at(args.drift, k as f64 / last, pivot)
                .compose(&agents[1].poses[k])
                .translation;
            before.push(dist(c, gt));
            after.push(dist(m.transform_point(&c), gt));
        }
        drift_error = Some((before, after));
    }
    let (mut write_ms, mut vertices, mut triangles) = (0.0, 0, 0);
    for a in &agents {
        let t = Instant::now();
        cache.write_into(&map, SubmapFilter::Agents(&[a.id]), &mut mesh)?;
        write_ms += t.elapsed().as_secs_f64() * 1e3;
        vertices += mesh.vertices.len();
        triangles += mesh.triangles.len();
        log_mesh(&rec, &format!("world/mesh/{}", a.name), &mesh)?;
    }
    rec.flush_blocking()?;
    drop(rec);

    let (median, p95) = median_p95(&integrate_ms);
    let reserved = map.memory_bytes(None);
    let used: usize = agents
        .iter()
        .map(|a| map.memory_bytes(Some(a.id)).bytes)
        .sum();
    for a in &agents {
        println!(
            "{}: {} frames, {} submaps (spawned at frames {:?})",
            a.name,
            frames.len(),
            a.spawns.len(),
            a.spawns.iter().map(|s| s.1).collect::<Vec<_>>()
        );
    }
    println!(
        "integrate per batch (2 agents): median {median:.2} ms, p95 {p95:.2} ms over {} batches",
        integrate_ms.len()
    );
    println!("mesh cache update {mesh_ms:.1} ms, world mesh write {write_ms:.1} ms");
    println!(
        "mesh: {vertices} vertices, {triangles} triangles | {} blocks, \
         {:.1} MiB used, {:.1} MiB reserved",
        reserved.blocks,
        used as f64 / (1 << 20) as f64,
        reserved.bytes as f64 / (1 << 20) as f64
    );
    if let Some((before, after)) = drift_error {
        let stats = |x: &[f64]| {
            let max = x.iter().copied().fold(0.0, f64::max);
            (max, x.iter().sum::<f64>() / x.len().max(1) as f64)
        };
        let ((bmax, bmean), (amax, amean)) = (stats(&before), stats(&after));
        // drift keeps growing inside a submap after its spawn
        println!(
            "SYNTHETIC drift {} m on agent_b, corrected per submap at its spawn; \
             camera error vs ground truth: before max {bmax:.3} m mean {bmean:.3} m, \
             after max {amax:.3} m mean {amean:.3} m",
            args.drift
        );
    }
    let bytes = std::fs::metadata(&args.rrd)?.len();
    println!(
        "rrd: {} ({:.1} MiB)",
        args.rrd.display(),
        bytes as f64 / (1 << 20) as f64
    );
    Ok(())
}
