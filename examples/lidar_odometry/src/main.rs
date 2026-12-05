//! KISS-ICP-style LiDAR odometry from kornia-3d primitives, timed per stage.
//!
//! Input: a directory of `NNNNNN.bin` scans, each `[x, y, z, t]` f64 rows in
//! the sensor frame. Output: `poses.txt` (one row-major 3x4 pose per line,
//! KITTI format), `stages_ms.csv` and `summary.json`.

use std::error::Error;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use argh::FromArgs;
use kornia_3d::lidar::Scan;
use kornia_3d::registration::{align_to_map, AdaptiveThreshold, MapIcpParams};
use kornia_3d::voxel::{first_per_voxel, VoxelPointMap};
use kornia_algebra::SE3F64;
use rayon::prelude::*;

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
}

fn read_scan(path: &Path) -> Result<Scan, Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let mut pts = Vec::with_capacity(bytes.len() / 32);
    let mut ts = Vec::with_capacity(bytes.len() / 32);
    for r in bytes.chunks_exact(32) {
        let f = |i: usize| f64::from_le_bytes(r[8 * i..8 * i + 8].try_into().unwrap_or([0; 8]));
        pts.push([f(0), f(1), f(2)]);
        ts.push(f(3));
    }
    Ok(Scan::new(pts, ts, None)?)
}

/// `pose * p` for every point.
fn transform_points(pose: &SE3F64, pts: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let r = pose.r.matrix().to_cols_array();
    let t = pose.t.to_array();
    pts.par_iter()
        .with_min_len(4096)
        .map(|p| {
            [
                r[0] * p[0] + r[3] * p[1] + r[6] * p[2] + t[0],
                r[1] * p[0] + r[4] * p[1] + r[7] * p[2] + t[1],
                r[2] * p[0] + r[5] * p[1] + r[8] * p[2] + t[2],
            ]
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

fn main() -> Result<(), Box<dyn Error>> {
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

    let mut map = VoxelPointMap::new(a.voxel, a.max_points)?;
    let mut threshold = AdaptiveThreshold::new(2.0, 0.1, a.max_range);
    let params = MapIcpParams::default();
    let (mut last_pose, mut last_delta) = (SE3F64::IDENTITY, SE3F64::IDENTITY);
    let mut poses = Vec::with_capacity(files.len());
    // Per frame: deskew, voxelize, align, map update (ms); ICP iterations.
    let mut stages: Vec<[f64; 5]> = Vec::with_capacity(files.len());

    for f in &files {
        let scan = read_scan(f)?;
        let t0 = Instant::now();
        // Deskew to the sweep end with the last frame's motion, range-crop.
        let (ta, tb) = scan.time_span().unwrap_or((0.0, 1.0));
        let frame =
            scan.deskew_constant_velocity(last_delta, tb - ta, tb, a.min_range..=a.max_range);
        let t1 = Instant::now();
        let down = first_per_voxel(frame.points(), a.voxel * 0.5)?;
        let source = first_per_voxel(&down, a.voxel * 1.5)?;
        let t2 = Instant::now();
        let sigma = threshold.threshold();
        let guess = last_pose * last_delta;
        let res = align_to_map(&source, &map, &guess, 3.0 * sigma, sigma, &params);
        let t3 = Instant::now();
        threshold.update(&(guess.inverse() * res.pose));
        map.add_points(&transform_points(&res.pose, &down));
        map.remove_far(&res.pose.t.to_array(), a.max_range);
        let t4 = Instant::now();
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
    let summary = serde_json::json!({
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
        }
    });
    std::fs::write(
        a.out.join("summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    println!("{summary}");
    Ok(())
}
