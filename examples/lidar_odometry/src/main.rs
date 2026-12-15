//! KISS-ICP-style LiDAR odometry from kornia-3d primitives, timed per stage.
//!
//! Input: a directory of `NNNNNN.bin` scans, each `[x, y, z, t]` f64 rows in
//! the sensor frame (see README.md to make them from KITTI). Output:
//! `poses.txt` (one row-major 3x4 pose per line, KITTI format),
//! `stages_ms.csv` and `summary.json`; with `--viz`, a viewer dataset
//! (scripts/lidar/viz).

// New in Rust 1.98; moving to `as_chunks` is a separate change.
#![allow(clippy::chunks_exact_to_as_chunks)]

use std::error::Error;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use argh::FromArgs;
use kornia_3d::lidar::Scan;
use kornia_3d::linalg::transform_points3d;
use kornia_3d::registration::{align_to_map, AdaptiveThreshold, MapIcpParams};
use kornia_3d::voxel::{first_per_voxel_into, FirstPerVoxelWorkspace, VoxelPointMap};
use kornia_algebra::SE3F64;

#[derive(FromArgs)]
/// KISS-ICP-style odometry on xyzt scans.
struct Args {
    /// directory of NNNNNN.bin scans
    #[argh(option)]
    scans: PathBuf,
    /// output directory
    #[argh(option)]
    out: PathBuf,
    /// map voxel size, metres
    #[argh(option, default = "1.0")]
    voxel: f64,
    /// max range, metres
    #[argh(option, default = "100.0")]
    max_range: f64,
    /// min range, metres
    #[argh(option, default = "0.0")]
    min_range: f64,
    /// max points per map voxel
    #[argh(option, default = "20")]
    max_points: usize,
    /// first N scans only (0 = all)
    #[argh(option, default = "0")]
    frames: usize,
    /// add each frame to the map while the next frame is deskewed and
    /// voxelized (same poses; the update is timed as
    /// map_update_background_ms_median, any wait for it as voxelize)
    #[argh(switch)]
    overlap: bool,
    /// also write a viewer dataset here: a voxel-thinned world map, every
    /// Nth scan in the world frame and the poses (scripts/lidar/viz)
    #[argh(option)]
    viz: Option<PathBuf>,
    /// with --viz, keep every Nth scan
    #[argh(option, default = "10")]
    viz_every: usize,
}

type Res<T> = Result<T, Box<dyn Error + Send + Sync>>;

fn read_scan(path: &Path) -> Res<Scan> {
    let bytes = std::fs::read(path)?;
    if bytes.len() % 32 != 0 {
        return Err(format!(
            "{}: {} bytes is not whole xyzt f64 rows",
            path.display(),
            bytes.len()
        )
        .into());
    }
    let mut pts = Vec::with_capacity(bytes.len() / 32);
    let mut ts = Vec::with_capacity(bytes.len() / 32);
    for r in bytes.chunks_exact(32) {
        let f = |i: usize| f64::from_le_bytes(r[8 * i..8 * i + 8].try_into().unwrap_or([0; 8]));
        pts.push([f(0), f(1), f(2)]);
        ts.push(f(3));
    }
    Ok(Scan::new(pts, ts, None)?)
}

/// `points` moved by `pose`.
fn to_world(points: &[[f64; 3]], pose: &SE3F64) -> Res<Vec<[f64; 3]>> {
    let m = pose.r.matrix().to_cols_array();
    let rot = [[m[0], m[3], m[6]], [m[1], m[4], m[7]], [m[2], m[5], m[8]]];
    let mut moved = vec![[0.0; 3]; points.len()];
    transform_points3d(points, &rot, &pose.t.to_array(), &mut moved).map_err(|e| e.to_string())?;
    Ok(moved)
}

/// Adds a frame's points at `pose` to the map, then drops voxels past
/// `max_range` from it.
fn add_frame(
    map: &mut VoxelPointMap,
    points: &[[f64; 3]],
    pose: &SE3F64,
    max_range: f64,
) -> Res<()> {
    map.add_points(&to_world(points, pose)?);
    map.remove_far(&pose.t.to_array(), max_range);
    Ok(())
}

/// Viewer data, gathered outside the timed stages: every frame's points in
/// the world frame, thinned to one per `voxel`, and every `every`th scan.
struct Viz {
    voxel: f64,
    every: usize,
    map: Vec<[f64; 3]>,
    thinned: usize,
    scans: Vec<(usize, Vec<[f64; 3]>)>,
    ws: FirstPerVoxelWorkspace,
}

impl Viz {
    fn new(voxel: f64, every: usize) -> Self {
        Self {
            voxel,
            every: every.max(1),
            map: Vec::new(),
            thinned: 0,
            scans: Vec::new(),
            ws: FirstPerVoxelWorkspace::default(),
        }
    }

    fn add(&mut self, frame: usize, points: &[[f64; 3]], pose: &SE3F64) -> Res<()> {
        let world = to_world(points, pose)?;
        if frame.is_multiple_of(self.every) {
            self.scans.push((frame, world.clone()));
        }
        self.map.extend(world);
        // Thin once the map has doubled since the last pass, plus 1M points.
        if self.map.len() > 2 * self.thinned + 1_000_000 {
            self.thin()?;
        }
        Ok(())
    }

    fn thin(&mut self) -> Res<()> {
        let mut out = Vec::new();
        first_per_voxel_into(&self.map, self.voxel, &mut self.ws, &mut out)?;
        self.map = out;
        self.thinned = self.map.len();
        Ok(())
    }
}

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`: a symlink at `path` is replaced, never followed.
fn replace_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let tmp = path.with_file_name(format!(".{name}.tmp"));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

/// Writes a viewer dataset (scripts/lidar/viz): `viz.json` and
/// little-endian f32 xyz rows in `poses.f32`, `map.f32` and `scans.f32`.
fn write_viz(
    dir: &Path,
    dims: u8,
    poses: &[[f64; 3]],
    map: &[[f64; 3]],
    scans: &[(usize, Vec<[f64; 3]>)],
) -> Res<()> {
    std::fs::create_dir_all(dir)?;
    // The index goes last: a failed export leaves no index, never a mix.
    match std::fs::remove_file(dir.join("viz.json")) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    let f32s = |rows: &mut dyn Iterator<Item = &[f64; 3]>| -> Vec<u8> {
        rows.flat_map(|p| p.map(|v| (v as f32).to_le_bytes()))
            .flatten()
            .collect()
    };
    replace_file(&dir.join("poses.f32"), &f32s(&mut poses.iter()))?;
    replace_file(&dir.join("map.f32"), &f32s(&mut map.iter()))?;
    replace_file(
        &dir.join("scans.f32"),
        &f32s(&mut scans.iter().flat_map(|(_, s)| s)),
    )?;
    let index = serde_json::json!({
        "dims": dims,
        "poses": poses.len(),
        "map": map.len(),
        "scans": scans.iter().map(|(f, s)| [*f, s.len()]).collect::<Vec<_>>(),
    });
    replace_file(
        &dir.join("viz.json"),
        serde_json::to_string(&index)?.as_bytes(),
    )?;
    Ok(())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

/// An odometry run: poses, per-frame stage times (deskew, voxelize, align,
/// map update in ms; ICP iterations), helper-thread update times and the
/// final map.
struct Run {
    poses: Vec<SE3F64>,
    stages: Vec<[f64; 5]>,
    background_ms: Vec<f64>,
    map: VoxelPointMap,
    viz: Option<Viz>,
}

/// Runs the odometry over `scans` in order.
fn odometry(scans: impl IntoIterator<Item = Res<Scan>>, a: &Args) -> Res<Run> {
    let mut map = VoxelPointMap::new(a.voxel, a.max_points)?;
    let mut threshold = AdaptiveThreshold::new(2.0, 0.1, a.max_range);
    let params = MapIcpParams::default();
    let (mut last_pose, mut last_delta) = (SE3F64::IDENTITY, SE3F64::IDENTITY);
    let mut poses = Vec::new();
    // Per frame: deskew, voxelize, align, map update (ms); ICP iterations.
    let mut stages: Vec<[f64; 5]> = Vec::new();

    // With --overlap: the last frame's points and pose, not yet in the map,
    // and the map update times on the helper thread.
    let mut pending: Option<(Vec<[f64; 3]>, SE3F64)> = None;
    let mut background_ms = Vec::new();
    let mut viz = a.viz.as_ref().map(|_| Viz::new(a.voxel * 0.5, a.viz_every));
    let (mut voxel_ws, mut source) = (FirstPerVoxelWorkspace::default(), Vec::new());
    for scan in scans {
        let scan = scan?;
        let t0 = Instant::now();
        let (mut t1, mut down) = (t0, Vec::new());
        let mut prepare = || -> Res<()> {
            // Deskew to the sweep end with the last frame's motion, range-crop,
            // and keep the first point per half voxel, in one pass.
            let (ta, tb) = scan.time_span().unwrap_or((0.0, 1.0));
            down = scan.deskew_first_per_voxel(
                last_delta,
                tb - ta,
                tb,
                a.min_range..=a.max_range,
                a.voxel * 0.5,
            )?;
            t1 = Instant::now();
            first_per_voxel_into(&down, a.voxel * 1.5, &mut voxel_ws, &mut source)?;
            Ok(())
        };
        match pending.take() {
            // The map update reads nothing this frame's preparation writes.
            // It must not use the rayon pool: a pool worker waits on it, and
            // with one rayon thread that deadlocks.
            Some((points, pose)) => std::thread::scope(|s| {
                let update = s.spawn(|| {
                    let t = Instant::now();
                    let r = add_frame(&mut map, &points, &pose, a.max_range);
                    background_ms.push((Instant::now() - t).as_secs_f64() * 1e3);
                    r
                });
                let r = prepare();
                update.join().map_err(|_| "map update panicked")??;
                r
            }),
            None => prepare(),
        }?;
        let t2 = Instant::now();
        let sigma = threshold.threshold();
        let guess = last_pose * last_delta;
        let res = align_to_map(&source, &map, &guess, 3.0 * sigma, sigma, &params);
        let t3 = Instant::now();
        threshold.update(&(guess.inverse() * res.pose));
        if a.overlap {
            pending = Some((down, res.pose));
        } else {
            add_frame(&mut map, &down, &res.pose, a.max_range)?;
        }
        let t4 = Instant::now();
        if let Some(v) = viz.as_mut() {
            v.add(poses.len(), &source, &res.pose)?;
        }
        last_delta = last_pose.inverse() * res.pose;
        last_pose = res.pose;
        poses.push(res.pose);
        let ms = |x: Instant, y: Instant| (y - x).as_secs_f64() * 1e3;
        stages.push([
            ms(t0, t1),
            ms(t1, t2),
            ms(t2, t3),
            ms(t3, t4),
            res.iterations as f64,
        ]);
    }

    // The last frame's update, timed into its row.
    if let Some((points, pose)) = pending.take() {
        let t = Instant::now();
        add_frame(&mut map, &points, &pose, a.max_range)?;
        if let Some(row) = stages.last_mut() {
            row[3] += (Instant::now() - t).as_secs_f64() * 1e3;
        }
    }
    if let Some(v) = viz.as_mut() {
        v.thin()?;
    }
    Ok(Run {
        poses,
        stages,
        background_ms,
        map,
        viz,
    })
}

/// Runs `f` on a worker of rayon's global pool, so kornia-3d's parallel
/// calls start on a pool thread: with one thread they run inline, and with
/// more the caller takes part instead of sleeping while the pool works (a
/// sleeping caller lets the CPU governor lower the clock).
#[cfg(feature = "rayon")]
fn run_on_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    rayon::scope(|_| f())
}

#[cfg(not(feature = "rayon"))]
fn run_on_pool<T>(f: impl FnOnce() -> T) -> T {
    f()
}

fn main() -> Res<()> {
    let a: Args = argh::from_env();
    std::fs::create_dir_all(&a.out)?;
    let mut files: Vec<PathBuf> = std::fs::read_dir(&a.scans)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "bin"))
        .collect();
    files.sort();
    if a.frames > 0 {
        files.truncate(a.frames);
    }

    let Run {
        poses,
        stages,
        background_ms,
        map,
        viz,
    } = run_on_pool(|| odometry(files.iter().map(|f| read_scan(f)), &a))?;

    let mut pf = std::fs::File::create(a.out.join("poses.txt"))?;
    for p in &poses {
        let m = p.matrix().to_cols_array();
        // Row-major 3x4 from the column-major 4x4.
        let row: Vec<String> = (0..3)
            .flat_map(|r| (0..4).map(move |c| format!("{:.12e}", m[c * 4 + r])))
            .collect();
        writeln!(pf, "{}", row.join(" "))?;
    }
    let mut sf = std::fs::File::create(a.out.join("stages_ms.csv"))?;
    writeln!(sf, "deskew,voxelize,align,map_update,icp_iterations")?;
    for s in &stages {
        writeln!(sf, "{},{},{},{},{}", s[0], s[1], s[2], s[3], s[4])?;
    }
    let col = |k: usize| stages.iter().map(|s| s[k]).collect::<Vec<_>>();
    let total: Vec<f64> = stages.iter().map(|s| s[..4].iter().sum()).collect();
    let mut summary = serde_json::json!({
        "frames": poses.len(),
        "ms_median": median(total.clone()),
        "ms_mean": total.iter().sum::<f64>() / total.len().max(1) as f64,
        "icp_iterations_mean": col(4).iter().sum::<f64>() / total.len().max(1) as f64,
        "map_voxels": map.num_voxels(),
        "stage_ms_median": {
            "deskew": median(col(0)),
            "voxelize": median(col(1)),
            "align": median(col(2)),
            "map_update": median(col(3)),
        },
    });
    if !background_ms.is_empty() {
        summary["map_update_background_ms_median"] = median(background_ms).into();
    }
    std::fs::write(
        a.out.join("summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    println!("{summary}");
    // Last, so a failed viewer write cannot lose the run's output.
    if let (Some(dir), Some(v)) = (&a.viz, &viz) {
        let xyz: Vec<[f64; 3]> = poses.iter().map(|p| p.t.to_array()).collect();
        write_viz(dir, 3, &xyz, &v.map, &v.scans)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::Vec3F64;

    /// Scans of a 12 x 9 x 3 m room from a sensor moving 0.3 m and turning
    /// 0.02 rad a frame, in the sensor frame, times over [0, 1).
    fn room_scans(frames: usize) -> Vec<Scan> {
        let mut wall = Vec::new();
        for i in 0..120 {
            for k in 0..30 {
                let (s, z) = (i as f64 / 120.0, k as f64 * 0.1);
                wall.extend([
                    [-6.0 + 12.0 * s, -4.5, z],
                    [-6.0 + 12.0 * s, 4.5, z],
                    [-6.0, -4.5 + 9.0 * s, z],
                    [6.0, -4.5 + 9.0 * s, z],
                ]);
            }
        }
        (0..frames)
            .map(|f| {
                let pose = SE3F64::exp(
                    Vec3F64::new(0.3 * f as f64, 0.0, 0.0),
                    Vec3F64::new(0.0, 0.0, 0.02 * f as f64),
                );
                let inv = pose.inverse();
                let pts: Vec<[f64; 3]> = wall
                    .iter()
                    .map(|p| (inv * Vec3F64::from_array(*p)).to_array())
                    .collect();
                let times = (0..pts.len())
                    .map(|i| i as f64 / pts.len() as f64)
                    .collect();
                Scan::new(pts, times, None).unwrap()
            })
            .collect()
    }

    fn args(overlap: bool) -> Args {
        Args {
            scans: PathBuf::new(),
            out: PathBuf::new(),
            voxel: 0.5,
            max_range: 100.0,
            min_range: 0.0,
            max_points: 20,
            frames: 0,
            overlap,
            viz: None,
            viz_every: 10,
        }
    }

    /// Same pose and map bits and stage row counts with and without overlap,
    /// including no frame and one frame (only the final flush).
    #[test]
    fn overlap_keeps_poses_and_map() {
        for frames in [0, 1, 6] {
            let run =
                |overlap| odometry(room_scans(frames).into_iter().map(Ok), &args(overlap)).unwrap();
            let (serial, overlap) = (run(false), run(true));
            assert_eq!(serial.poses.len(), frames);
            assert_eq!(serial.stages.len(), frames);
            assert_eq!(overlap.stages.len(), frames);
            let pose_bits = |r: &Run| -> Vec<[u64; 16]> {
                r.poses
                    .iter()
                    .map(|p| p.matrix().to_cols_array().map(f64::to_bits))
                    .collect()
            };
            let map_bits = |r: &Run| -> Vec<[u64; 3]> {
                r.map.points().iter().map(|p| p.map(f64::to_bits)).collect()
            };
            assert_eq!(pose_bits(&serial), pose_bits(&overlap), "{frames}");
            assert_eq!(map_bits(&serial), map_bits(&overlap), "{frames}");
            assert_eq!(serial.map.num_voxels(), overlap.map.num_voxels());
            assert_eq!(overlap.background_ms.len(), frames.saturating_sub(1));
            if frames > 0 {
                assert!(serial.map.num_points() > 0);
            }
        }
    }

    /// --viz leaves the poses alone, keeps every Nth scan, and writes files
    /// whose sizes match the index.
    #[test]
    fn viz_keeps_poses_and_writes_its_index() {
        let dir = std::env::temp_dir().join(format!("lidar_viz_{}", std::process::id()));
        let plain = odometry(room_scans(7).into_iter().map(Ok), &args(false)).unwrap();
        let a = Args {
            viz: Some(dir.clone()),
            viz_every: 3,
            ..args(false)
        };
        let run = odometry(room_scans(7).into_iter().map(Ok), &a).unwrap();
        let bits = |r: &Run| -> Vec<[u64; 16]> {
            r.poses
                .iter()
                .map(|p| p.matrix().to_cols_array().map(f64::to_bits))
                .collect()
        };
        assert_eq!(bits(&plain), bits(&run));
        let v = run.viz.unwrap();
        assert_eq!(
            v.scans.iter().map(|(f, _)| *f).collect::<Vec<_>>(),
            [0, 3, 6]
        );
        assert!(!v.map.is_empty());
        let xyz: Vec<[f64; 3]> = run.poses.iter().map(|p| p.t.to_array()).collect();
        write_viz(&dir, 3, &xyz, &v.map, &v.scans).unwrap();
        let index: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("viz.json")).unwrap()).unwrap();
        let len = |f: &str| std::fs::metadata(dir.join(f)).unwrap().len() as usize;
        assert_eq!(index["poses"], 7);
        assert_eq!(len("poses.f32"), 7 * 12);
        assert_eq!(len("map.f32"), v.map.len() * 12);
        let scan_points: usize = v.scans.iter().map(|(_, s)| s.len()).sum();
        assert_eq!(len("scans.f32"), scan_points * 12);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
