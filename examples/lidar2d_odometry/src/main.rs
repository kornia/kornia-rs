//! Karto-style 2D lidar odometry on a CARMEN log, from kornia-3d primitives:
//! a running buffer of matched scans, `LikelihoodGrid2d` built at the pose
//! guess from the points that face it, and `correlative_match`.

use std::collections::VecDeque;
use std::error::Error;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use argh::FromArgs;
use kornia_3d::registration::{
    align_to_map, correlative_match, facing_points, CorrelativeError, CorrelativeParams,
    CorrelativeResult, LikelihoodGrid2d, MapIcpParams,
};
use kornia_3d::voxel::{first_per_voxel, VoxelPointMap};
use kornia_algebra::{Vec3F64, SE3F64, SO3F64};

#[derive(FromArgs)]
/// Karto-style 2D lidar odometry on a CARMEN log.
struct Args {
    /// CARMEN log with FLASER lines (180° scans)
    #[argh(option)]
    log: PathBuf,
    /// output poses, one `ts x y yaw` line per scan
    #[argh(option)]
    out: PathBuf,
    /// ranges at or beyond this are dropped, metres (Karto's range threshold)
    #[argh(option, default = "40.0")]
    max_range: f64,
    /// match only after this much odometric travel, metres
    #[argh(option, default = "0.2")]
    min_travel: f64,
    /// or this much odometric turn, radians
    #[argh(option, default = "0.175")]
    min_heading: f64,
    /// running buffer size, scans
    #[argh(option, default = "70")]
    buffer: usize,
    /// running buffer length, front to back, metres
    #[argh(option, default = "20.0")]
    buffer_dist: f64,
    /// skip Karto's near-chain matches (only the running buffer)
    #[argh(switch)]
    no_near_chains: bool,
    /// refine the running-buffer match with planar map ICP, Geman-McClure
    /// kernel in metres (0 = off)
    #[argh(option, default = "0.05")]
    icp_kernel: f64,
    /// coarse ICP pass voxel, metres
    #[argh(option, default = "0.05")]
    icp_voxel: f64,
    /// fine ICP pass voxel, metres (0 = coarse pass only)
    #[argh(option, default = "0.01")]
    icp_fine_voxel: f64,
    /// leave the scans the travel gate skips on odometry, as Karto does,
    /// instead of matching them against the map (they are never added)
    #[argh(switch)]
    no_track_skipped: bool,
    /// grid cell, metres
    #[argh(option, default = "0.01")]
    resolution: f64,
    /// grid smear deviation, metres
    #[argh(option, default = "0.03")]
    sigma: f64,
    /// relations file (Kümmerle et al. 2009) to score the trajectory against
    #[argh(option)]
    relations: Option<PathBuf>,
    /// also write a viewer dataset here: the map of every scan in the world
    /// frame thinned to 5 cm, every Nth scan and the poses (scripts/lidar/viz)
    #[argh(option)]
    viz: Option<PathBuf>,
    /// with --viz, keep every Nth scan
    #[argh(option, default = "20")]
    viz_every: usize,
    /// retry correlative search with --fallback-window when match response drops below this (0 = off)
    #[argh(option, default = "0.0")]
    fallback_min_resp: f64,
    /// wide fallback linear half-window, metres
    #[argh(option, default = "0.75")]
    fallback_window: f64,
    /// wide fallback angular half-window, degrees
    #[argh(option, default = "30.0")]
    fallback_angle: f64,
    /// minimum response improvement required to accept the wide fallback pose
    #[argh(option, default = "0.05")]
    fallback_min_gain: f64,
    /// skip planar map ICP refinement when match response is below this (0 = always refine)
    #[argh(option, default = "0.0")]
    icp_min_resp: f64,
    /// reject ICP refinement if it moves pose further than this from correlative match, metres (0 = off)
    #[argh(option, default = "0.0")]
    icp_max_shift: f64,
    /// reject ICP refinement if it rotates pose further than this from correlative match, degrees (0 = off)
    #[argh(option, default = "0.0")]
    icp_max_rot: f64,
}

struct Frame {
    ts: f64,
    odom: [f64; 3],
    /// Sensor-frame points in beam order.
    pts: Vec<[f64; 2]>,
    /// Beam count; Karto's response counts every beam.
    beams: usize,
}

/// One `FLASER n r1..rn x y th odom_x odom_y odom_th ts ...` line.
fn parse(line: &str, max_range: f64) -> Option<Frame> {
    let mut it = line.split_whitespace();
    if it.next()? != "FLASER" {
        return None;
    }
    let n: usize = it.next()?.parse().ok()?;
    if n < 2 {
        return None;
    }
    // Stop at the first missing or malformed token.
    let mut num = || it.next()?.parse::<f64>().ok();
    let r = (0..n).map(|_| num()).collect::<Option<Vec<f64>>>()?;
    let v = (0..7).map(|_| num()).collect::<Option<Vec<f64>>>()?;
    if !v[3..7].iter().all(|x| x.is_finite()) {
        return None;
    }
    let step = std::f64::consts::PI / (n - 1) as f64;
    let pts = r
        .iter()
        .enumerate()
        .filter(|(_, d)| **d > 0.05 && **d < max_range)
        .map(|(i, &d)| {
            let a = -std::f64::consts::FRAC_PI_2 + i as f64 * step;
            [d * a.cos(), d * a.sin()]
        })
        .collect();
    Some(Frame {
        ts: v[6],
        odom: [v[3], v[4], v[5]],
        pts,
        beams: n,
    })
}

fn se2(p: [f64; 3]) -> SE3F64 {
    SE3F64::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.0, p[2])),
        Vec3F64::new(p[0], p[1], 0.0),
    )
}

fn yaw(p: &SE3F64) -> f64 {
    let r = p.r.matrix();
    r.x_axis.y.atan2(r.x_axis.x)
}

/// Wraps an angle in radians to `[-pi, pi]`.
fn wrap_angle(d: f64) -> f64 {
    d.sin().atan2(d.cos())
}

fn to_world(pose: &SE3F64, pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    pts.iter()
        .map(|p| {
            let q = pose.r * Vec3F64::new(p[0], p[1], 0.0) + pose.t;
            [q.x, q.y]
        })
        .collect()
}

/// Mean translation (m) and rotation (deg) error of the relations
/// `t1 t2 x y z roll pitch yaw` whose stamps both have a pose within 1 ms.
fn score(
    relations: &std::path::Path,
    poses: &[(f64, [f64; 3])],
) -> Result<(f64, f64, usize), Box<dyn Error + Send + Sync>> {
    let find = |t: f64| {
        let i = poses.partition_point(|p| p.0 < t);
        [i.wrapping_sub(1), i]
            .into_iter()
            .filter(|&j| j < poses.len() && (poses[j].0 - t).abs() < 1e-3)
            .min_by(|&a, &b| (poses[a].0 - t).abs().total_cmp(&(poses[b].0 - t).abs()))
    };
    let (mut et, mut er, mut n) = (0.0, 0.0, 0usize);
    for line in std::fs::read_to_string(relations)?.lines() {
        let v: Vec<f64> = line
            .split_whitespace()
            .filter_map(|x| x.parse().ok())
            .collect();
        if v.len() < 8 {
            continue;
        }
        let (Some(i), Some(j)) = (find(v[0]), find(v[1])) else {
            continue;
        };
        let (a, b) = (poses[i].1, poses[j].1);
        let (s, c) = a[2].sin_cos();
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let (rx, ry, rt) = (c * dx + s * dy, -s * dx + c * dy, b[2] - a[2]);
        et += (rx - v[2]).hypot(ry - v[3]);
        er += wrap_angle(rt - v[7]).abs().to_degrees();
        n += 1;
    }
    if n == 0 {
        return Err(format!(
            "no relation in {} matches a scan stamp",
            relations.display()
        )
        .into());
    }
    Ok((et / n as f64, er / n as f64, n))
}

/// Karto's link and near-chain settings.
const LINK_DIST: f64 = 10.0;
const MIN_CHAIN: usize = 10;
const MIN_LINK_RESPONSE: f64 = 0.8;
/// Karto's distance tolerance.
const TOL: f64 = 1e-6;

/// A matched scan: pose, world points, and the barycenter of those points,
/// which Karto uses for distances between scans.
struct Matched {
    pose: SE3F64,
    world: Vec<[f64; 2]>,
    center: [f64; 2],
}

impl Matched {
    fn new(pose: SE3F64, f: &Frame) -> Self {
        let world = to_world(&pose, &f.pts);
        let k = world.len().max(1) as f64;
        let center = world
            .iter()
            .fold([0.0, 0.0], |c, p| [c[0] + p[0] / k, c[1] + p[1] / k]);
        let center = if world.is_empty() {
            [pose.t.x, pose.t.y]
        } else {
            center
        };
        Self {
            pose,
            world,
            center,
        }
    }
}

fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

fn link(links: &mut [Vec<usize>], a: usize, b: usize) {
    if !links[a].contains(&b) {
        links[a].push(b);
        links[b].push(a);
    }
}

/// The scan of `ids` closest to scan `id`, if within the link distance.
fn closest(scans: &[Matched], ids: impl Iterator<Item = usize>, id: usize) -> Option<usize> {
    let c = scans[id].center;
    ids.min_by(|&x, &y| dist2(scans[x].center, c).total_cmp(&dist2(scans[y].center, c)))
        .filter(|&x| dist2(scans[x].center, c) < LINK_DIST * LINK_DIST + TOL)
}

/// `params` dividing responses by every beam of `f`, returned or not, as
/// Karto does.
fn beam_params(params: &CorrelativeParams, f: &Frame) -> CorrelativeParams {
    CorrelativeParams {
        beam_count: Some(f.beams.max(f.pts.len())),
        ..*params
    }
}

/// Matches frame `f` against the scans `ids` around `guess`, on a grid of
/// their points that face the guess.
fn match_against(
    grid: &mut Option<LikelihoodGrid2d>,
    scans: &[Matched],
    ids: &[usize],
    f: &Frame,
    guess: &SE3F64,
    params: &CorrelativeParams,
    a: &Args,
) -> Result<CorrelativeResult, CorrelativeError> {
    let grid = grid_at(grid, scans, ids, guess, a)?;
    correlative_match(grid, &f.pts, guess, &beam_params(params, f))
}

/// Matches frame `f` against each chain around `guess`, each on its own grid
/// of `grids`. The chains are independent: with the `rayon` feature they
/// match in parallel, and the results come back in chain order.
fn match_chains(
    grids: &mut Vec<Option<LikelihoodGrid2d>>,
    scans: &[Matched],
    chains: &[Vec<usize>],
    f: &Frame,
    guess: &SE3F64,
    params: &CorrelativeParams,
    a: &Args,
) -> Result<Vec<CorrelativeResult>, CorrelativeError> {
    if grids.len() < chains.len() {
        grids.resize_with(chains.len(), || None);
    }
    let one = |grid: &mut Option<LikelihoodGrid2d>, chain: &Vec<usize>| {
        match_against(grid, scans, chain, f, guess, params, a)
    };
    let grids = &mut grids[..chains.len()];
    // On the pool, not on std threads: a worker waiting on a std thread
    // that needs the pool deadlocks with one rayon thread.
    #[cfg(feature = "rayon")]
    // Collected as Vec<Result>: the first error in chain order, not
    // whichever a parallel collect into Result would pick.
    let results: Vec<_> = {
        use rayon::prelude::*;
        grids
            .par_iter_mut()
            .zip(chains)
            .map(|(g, c)| one(g, c))
            .collect()
    };
    #[cfg(not(feature = "rayon"))]
    let results: Vec<_> = grids
        .iter_mut()
        .zip(chains)
        .map(|(g, c)| one(g, c))
        .collect();
    results.into_iter().collect()
}

/// Likelihood grid of the points of scans `ids` that face `guess`, built in
/// `slot` (reusing its allocation).
fn grid_at<'g>(
    slot: &'g mut Option<LikelihoodGrid2d>,
    scans: &[Matched],
    ids: &[usize],
    guess: &SE3F64,
    a: &Args,
) -> Result<&'g LikelihoodGrid2d, CorrelativeError> {
    let view = [guess.t.x, guess.t.y];
    let map: Vec<[f64; 2]> = ids
        .iter()
        .flat_map(|&i| facing_points(&scans[i].world, view))
        .collect();
    match slot {
        Some(g) => g.rebuild(&map, view)?,
        None => *slot = Some(LikelihoodGrid2d::new(&map, a.resolution, a.sigma, view)?),
    }
    Ok(slot.as_ref().expect("built above"))
}

/// Refills each ICP map with the points of scans `ids`, one thread a map.
/// The threads must not use the rayon pool: a pool worker waits on them, and
/// with one rayon thread that deadlocks.
fn fill_maps(maps: &mut [VoxelPointMap], scans: &[Matched], ids: &[usize]) {
    std::thread::scope(|s| {
        for map in maps {
            s.spawn(move || {
                map.clear();
                for &i in ids {
                    let w: Vec<[f64; 3]> =
                        scans[i].world.iter().map(|p| [p[0], p[1], 0.0]).collect();
                    map.add_points(&w);
                }
            });
        }
    });
}

/// Refines `pose` with planar point-to-point ICP of `f`, one pass per map of
/// `maps` (coarse to fine).
fn refine(maps: &[VoxelPointMap], f: &Frame, pose: &SE3F64, a: &Args) -> SE3F64 {
    let scan: Vec<[f64; 3]> = f.pts.iter().map(|p| [p[0], p[1], 0.0]).collect();
    let params = MapIcpParams {
        planar: true,
        ..Default::default()
    };
    let mut pose = *pose;
    for map in maps {
        pose = align_to_map(&scan, map, &pose, 0.1, a.icp_kernel, &params).pose;
    }
    pose
}

/// Widened correlative search parameters with odometry penalty variance scaled
/// to the fallback window (floored at default 0.3 m / 20° scales) and mild
/// penalty floors (`0.85` / `0.90`) so displaced reverse scans are not halved.
fn fallback_params(base: &CorrelativeParams, a: &Args) -> CorrelativeParams {
    let angular_window = a.fallback_angle.to_radians();
    CorrelativeParams {
        linear_window: a.fallback_window,
        angular_window,
        distance_variance: a.fallback_window.max(0.3).powi(2),
        angle_variance: angular_window.max(0.35).powi(2),
        min_distance_penalty: 0.85,
        min_angle_penalty: 0.90,
        ..*base
    }
}

/// Retries `correlative_match` on `grid` with a wider search window when
/// `m.response` drops below `a.fallback_min_resp`, accepting the wider result
/// only when it improves response by at least `a.fallback_min_gain`.
fn maybe_fallback(
    m: CorrelativeResult,
    grid: Option<&LikelihoodGrid2d>,
    f: &Frame,
    guess: &SE3F64,
    params: &CorrelativeParams,
    a: &Args,
) -> Result<CorrelativeResult, CorrelativeError> {
    if a.fallback_min_resp <= 0.0 || m.response >= a.fallback_min_resp {
        return Ok(m);
    }
    let Some(g) = grid else {
        return Ok(m);
    };
    let wide_params = fallback_params(params, a);
    let wide = correlative_match(g, &f.pts, guess, &beam_params(&wide_params, f))?;
    if wide.response >= m.response + a.fallback_min_gain {
        Ok(wide)
    } else {
        Ok(m)
    }
}

/// Refines `m.pose` with planar map ICP unless disabled or gated by response,
/// rejecting updates that exceed `a.icp_max_shift` or `a.icp_max_rot`.
fn maybe_refine(maps: &[VoxelPointMap], f: &Frame, m: &CorrelativeResult, a: &Args) -> SE3F64 {
    if !a.icp_kernel.is_finite()
        || a.icp_kernel <= 0.0
        || (a.icp_min_resp > 0.0 && m.response < a.icp_min_resp)
    {
        return m.pose;
    }
    let refined = refine(maps, f, &m.pose, a);
    let shift = (refined.t - m.pose.t).length();
    let rot_deg = wrap_angle(yaw(&refined) - yaw(&m.pose)).abs().to_degrees();
    let within_shift = a.icp_max_shift <= 0.0 || shift <= a.icp_max_shift;
    let within_rot = a.icp_max_rot <= 0.0 || rot_deg <= a.icp_max_rot;
    if within_shift && within_rot {
        refined
    } else {
        m.pose
    }
}

/// Karto's near chains of scan `id`: runs of consecutive scans within the
/// link distance of it, seeded from the scans the link graph reaches
/// through near scans, that do not run into `id` itself.
fn near_chains(scans: &[Matched], links: &[Vec<usize>], id: usize) -> Vec<Vec<usize>> {
    let c = scans[id].center;
    let near = |i: usize| dist2(scans[i].center, c) < LINK_DIST * LINK_DIST + TOL;
    // Breadth-first over links, through scans within the distance.
    let mut seen = vec![false; scans.len()];
    let mut queue = VecDeque::from([id]);
    let mut reached = Vec::new();
    seen[id] = true;
    while let Some(v) = queue.pop_front() {
        if dist2(scans[v].center, c) > LINK_DIST * LINK_DIST - TOL {
            continue;
        }
        reached.push(v);
        for &w in &links[v] {
            if !seen[w] {
                seen[w] = true;
                queue.push_back(w);
            }
        }
    }
    let mut done = vec![false; scans.len()];
    let mut chains = Vec::new();
    for &s in &reached {
        if s == id || done[s] {
            continue;
        }
        done[s] = true;
        let mut lo = s;
        while lo > 0 && near(lo - 1) {
            lo -= 1;
            done[lo] = true;
        }
        let mut hi = s;
        let mut valid = true;
        while hi + 1 < scans.len() {
            if hi + 1 == id {
                valid = false;
            }
            if !near(hi + 1) {
                break;
            }
            hi += 1;
            done[hi] = true;
        }
        if valid {
            chains.push((lo..=hi).collect());
        }
    }
    chains
}

/// Karto's fusion of the matches: translations weighted by their inverse
/// covariances, the yaw a plain circular mean.
fn weighted_mean(fused: &[(SE3F64, [[f64; 3]; 3])]) -> SE3F64 {
    let infos: Vec<[[f64; 3]; 3]> = fused.iter().map(|(_, c)| inv3(c)).collect();
    let mut sum = [[0.0; 3]; 3];
    for m in &infos {
        for i in 0..3 {
            for j in 0..3 {
                sum[i][j] += m[i][j];
            }
        }
    }
    let total = inv3(&sum);
    let (mut acc, mut cs, mut sn) = ([0.0; 3], 0.0, 0.0);
    for ((p, _), info) in fused.iter().zip(&infos) {
        let v = [p.t.x, p.t.y, yaw(p)];
        let mut w = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                w[i][j] = (0..3).map(|k| total[i][k] * info[k][j]).sum();
            }
        }
        for i in 0..3 {
            acc[i] += (0..3).map(|k| w[i][k] * v[k]).sum::<f64>();
        }
        cs += v[2].cos();
        sn += v[2].sin();
    }
    SE3F64::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.0, sn.atan2(cs))),
        Vec3F64::new(acc[0], acc[1], 0.0),
    )
}

fn inv3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c = |i: usize, j: usize| {
        let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
        let (c0, c1) = ((j + 1) % 3, (j + 2) % 3);
        m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
    };
    let det = m[0][0] * c(0, 0) + m[0][1] * c(0, 1) + m[0][2] * c(0, 2);
    std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det))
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

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let a: Args = argh::from_env();
    run_on_pool(move || run(a))
}

/// Rejects negative or non-finite opt-in fallback and ICP gating options at startup.
fn validate_args(a: &Args) -> Result<(), Box<dyn Error + Send + Sync>> {
    let checks = [
        (a.fallback_min_resp, "--fallback-min-resp"),
        (a.fallback_window, "--fallback-window"),
        (a.fallback_angle, "--fallback-angle"),
        (a.fallback_min_gain, "--fallback-min-gain"),
        (a.icp_min_resp, "--icp-min-resp"),
        (a.icp_max_shift, "--icp-max-shift"),
        (a.icp_max_rot, "--icp-max-rot"),
    ];
    for (v, flag) in checks {
        if !v.is_finite() || v < 0.0 {
            return Err(format!("{flag} must be finite and >= 0 (got {v})").into());
        }
    }
    if a.fallback_min_resp > 0.0 {
        fallback_params(&CorrelativeParams::default(), a).validate()?;
    }
    Ok(())
}

fn run(a: Args) -> Result<(), Box<dyn Error + Send + Sync>> {
    validate_args(&a)?;
    check_out(&a.out, std::iter::once(&a.log).chain(&a.relations))?;
    if let Some(dir) = &a.viz {
        check_viz(
            dir,
            std::iter::once(&a.out).chain(&a.relations).chain([&a.log]),
        )?;
    }
    let reader = std::io::BufReader::new(std::fs::File::open(&a.log)?);
    let mut frames: Vec<Frame> = Vec::new();
    for line in reader.lines() {
        frames.extend(parse(&line?, a.max_range));
    }
    let params = CorrelativeParams::default();
    let chain_params = CorrelativeParams {
        penalize: false,
        ..params
    };
    let skip_params = CorrelativeParams {
        linear_window: 0.04,
        angular_window: 3f64.to_radians(),
        coarse_angle_step: 1f64.to_radians(),
        ..params
    };
    // Grids reused across scans; the skip grid is rebuilt once per matched scan.
    let (mut grid, mut skip_grid) = (None, None);
    // One grid per near chain, so the chains can match side by side.
    let mut chain_grids: Vec<Option<LikelihoodGrid2d>> = Vec::new();
    let mut skip_fresh = false;
    let mut icp_maps = [a.icp_voxel, a.icp_fine_voxel]
        .into_iter()
        .filter(|&v| v > 0.0)
        .map(|v| VoxelPointMap::new(v, 20))
        .collect::<Result<Vec<_>, _>>()?;
    // Every matched scan, by id, its graph links, and the running buffer.
    let mut scans: Vec<Matched> = Vec::new();
    let mut links: Vec<Vec<usize>> = Vec::new();
    let mut buffer: VecDeque<usize> = VecDeque::new();
    let (mut last_pose, mut last_odom) = (SE3F64::IDENTITY, SE3F64::IDENTITY);
    let mut ms = Vec::new();
    // Time spent on scans the gate skips, counted in the per-matched cost.
    let mut skipped_ms = 0.0;
    let mut traj: Vec<(f64, [f64; 3])> = Vec::with_capacity(frames.len());

    for (n, f) in frames.iter().enumerate() {
        let t0 = Instant::now();
        let odom = se2(f.odom);
        let pred = last_odom.inverse() * odom;
        let guess = if n == 0 { odom } else { last_pose * pred };
        // Karto's travel gate, on odometry: other scans ride on it.
        let moved = pred.t.length() >= a.min_travel || yaw(&pred).abs() >= a.min_heading;
        // A scan with no returns rides on odometry and is never matched.
        if n > 0 && (!moved || f.pts.is_empty()) {
            let mut out = guess;
            if !a.no_track_skipped && !buffer.is_empty() && !f.pts.is_empty() {
                if !skip_fresh {
                    let ids: Vec<usize> = buffer.iter().copied().collect();
                    grid_at(&mut skip_grid, &scans, &ids, &last_pose, &a)?;
                    skip_fresh = true;
                }
                if let Some(g) = &skip_grid {
                    // The skip grid is anchored on the last matched pose:
                    // match from the cell centre nearest to the guess.
                    let c = g.snap([guess.t.x, guess.t.y]);
                    let at = SE3F64::new(guess.r, Vec3F64::new(c[0], c[1], 0.0));
                    out = correlative_match(g, &f.pts, &at, &beam_params(&skip_params, f))?.pose;
                }
            }
            skipped_ms += t0.elapsed().as_secs_f64() * 1e3;
            traj.push((f.ts, [out.t.x, out.t.y, yaw(&out)]));
            continue;
        }
        skip_fresh = false;
        let id = scans.len();
        let mut fused = Vec::new();
        let ids: Vec<usize> = buffer.iter().copied().collect();
        let seq = if ids.is_empty() {
            None
        } else {
            // The ICP maps fill while the correlative search runs.
            let icp = a.icp_kernel > 0.0;
            let mut m = std::thread::scope(|s| {
                if icp {
                    s.spawn(|| fill_maps(&mut icp_maps, &scans, &ids));
                }
                match_against(&mut grid, &scans, &ids, f, &guess, &params, &a)
            })?;
            m = maybe_fallback(m, grid.as_ref(), f, &guess, &params, &a)?;
            m.pose = maybe_refine(&icp_maps, f, &m, &a);
            Some(m)
        };
        let pose = seq.as_ref().map_or(guess, |m| m.pose);
        scans.push(Matched::new(pose, f));
        links.push(Vec::new());
        if id > 0 {
            link(&mut links, id - 1, id);
            if let Some(m) = &seq {
                fused.push((m.pose, m.covariance));
            }
            if let Some(c) = closest(&scans, buffer.iter().copied(), id) {
                link(&mut links, c, id);
            }
        }
        if !a.no_near_chains && id > 0 {
            let chains: Vec<Vec<usize>> = near_chains(&scans, &links, id)
                .into_iter()
                .filter(|c| c.len() >= MIN_CHAIN)
                .collect();
            let matches = match_chains(
                &mut chain_grids,
                &scans,
                &chains,
                f,
                &pose,
                &chain_params,
                &a,
            )?;
            for (chain, m) in chains.iter().zip(matches) {
                if m.response > MIN_LINK_RESPONSE - 1e-6 {
                    fused.push((m.pose, m.covariance));
                    if let Some(c) = closest(&scans, chain.iter().copied(), id) {
                        link(&mut links, c, id);
                    }
                }
            }
        }
        let pose = if fused.len() > 1 {
            weighted_mean(&fused)
        } else {
            pose
        };
        scans[id] = Matched::new(pose, f);
        buffer.push_back(id);
        // Karto: cap the count, and drop the front while it is far from the back.
        while buffer.len() > a.buffer.max(1)
            || (scans[buffer[0]].pose.t - pose.t).length() > a.buffer_dist
        {
            buffer.pop_front();
        }
        ms.push(t0.elapsed().as_secs_f64() * 1e3);
        (last_pose, last_odom) = (pose, odom);
        traj.push((f.ts, [pose.t.x, pose.t.y, yaw(&pose)]));
    }
    // Score first: a failed run, scoring included, keeps the old output.
    let scored = match &a.relations {
        Some(rel) => {
            let mut sorted = traj.clone();
            sorted.sort_by(|x, y| x.0.total_cmp(&y.0));
            Some(score(rel, &sorted)?)
        }
        None => None,
    };
    write_trajectory(&a.out, &traj)?;
    if let Some(dir) = &a.viz {
        write_viz(dir, &frames, &traj, a.viz_every.max(1))?;
    }
    let total: f64 = ms.iter().sum::<f64>() + skipped_ms;
    ms.sort_by(f64::total_cmp);
    println!(
        "scans {} matched {} total {:.1} ms ({:.3} ms/matched, median {:.3})",
        frames.len(),
        ms.len(),
        total,
        total / ms.len().max(1) as f64,
        ms.get(ms.len() / 2).copied().unwrap_or(f64::NAN)
    );
    if let Some((et, er, n)) = scored {
        println!("relations {n}: translation {et:.3} m, rotation {er:.2} deg");
    }
    Ok(())
}

/// Refuses an output path that names one of `inputs`: writing would destroy it.
fn check_out<'p>(
    out: &Path,
    inputs: impl IntoIterator<Item = &'p PathBuf>,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    if let Ok(out_c) = std::fs::canonicalize(out) {
        for input in inputs {
            if std::fs::canonicalize(input)? == out_c {
                return Err(format!("--out {} is an input", out.display()).into());
            }
        }
    }
    Ok(())
}

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`: a symlink at `path` is replaced, never followed.
fn replace_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let tmp = path.with_file_name(format!(".{name}.tmp"));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

/// The files `write_viz` writes.
const VIZ_FILES: [&str; 4] = ["viz.json", "poses.f32", "map.f32", "scans.f32"];

/// Refuses a `--viz` directory whose files would replace `--out` or an input.
fn check_viz<'p>(
    dir: &Path,
    protected: impl IntoIterator<Item = &'p PathBuf> + Clone,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let same = |a: &Path, b: &Path| {
        a == b
            || matches!((std::fs::canonicalize(a), std::fs::canonicalize(b)), (Ok(x), Ok(y)) if x == y)
    };
    // Each file and the temporary `replace_file` writes beside it.
    for p in VIZ_FILES
        .iter()
        .flat_map(|f| [dir.join(f), dir.join(format!(".{f}.tmp"))])
    {
        if let Some(hit) = protected.clone().into_iter().find(|q| same(&p, q)) {
            return Err(
                format!("--viz {} would overwrite {}", dir.display(), hit.display()).into(),
            );
        }
    }
    Ok(())
}

/// Writes a viewer dataset (scripts/lidar/viz): `viz.json` and
/// little-endian f32 xyz rows (z = 0) in `poses.f32`, `map.f32` (every
/// scan's points at their pose, one per 5 cm voxel) and `scans.f32` (every
/// `every`th scan).
fn write_viz(
    dir: &Path,
    frames: &[Frame],
    traj: &[(f64, [f64; 3])],
    every: usize,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    std::fs::create_dir_all(dir)?;
    // The index goes last: a failed export leaves no index, never a mix.
    match std::fs::remove_file(dir.join("viz.json")) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    let flat =
        |pts: &[[f64; 2]]| -> Vec<[f64; 3]> { pts.iter().map(|p| [p[0], p[1], 0.0]).collect() };
    let (mut map, mut scans) = (Vec::new(), Vec::new());
    for (n, (f, (_, p))) in frames.iter().zip(traj).enumerate() {
        let world = flat(&to_world(&se2(*p), &f.pts));
        if n.is_multiple_of(every) {
            scans.push((n, world.clone()));
        }
        map.extend(world);
    }
    let map = first_per_voxel(&map, 0.05)?;
    let bytes = |rows: &mut dyn Iterator<Item = [f64; 3]>| -> Vec<u8> {
        rows.flat_map(|p| p.map(|v| (v as f32).to_le_bytes()))
            .flatten()
            .collect()
    };
    replace_file(
        &dir.join("poses.f32"),
        &bytes(&mut traj.iter().map(|(_, p)| [p[0], p[1], 0.0])),
    )?;
    replace_file(&dir.join("map.f32"), &bytes(&mut map.iter().copied()))?;
    replace_file(
        &dir.join("scans.f32"),
        &bytes(&mut scans.iter().flat_map(|(_, s)| s.iter().copied())),
    )?;
    let list: Vec<String> = scans
        .iter()
        .map(|(n, s)| format!("[{n},{}]", s.len()))
        .collect();
    replace_file(
        &dir.join("viz.json"),
        format!(
            r#"{{"dims":2,"poses":{},"map":{},"scans":[{}]}}"#,
            traj.len(),
            map.len(),
            list.join(",")
        )
        .as_bytes(),
    )?;
    Ok(())
}

/// Writes `timestamp x y yaw` rows to a new, uniquely named file beside
/// `out`, then renames it over `out`: a failed write keeps the old file.
fn write_trajectory(
    out: &Path,
    traj: &[(f64, [f64; 3])],
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let name = out.file_name().ok_or("--out has no file name")?;
    let mut tmp_name = std::ffi::OsString::from(".");
    tmp_name.push(name);
    tmp_name.push(format!(".{}.tmp", std::process::id()));
    let tmp = out.with_file_name(tmp_name);
    // create_new: never truncate an existing file or follow a symlink.
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let written = (|| -> Result<(), Box<dyn Error + Send + Sync>> {
        let mut w = std::io::BufWriter::new(file);
        for (ts, p) in traj {
            writeln!(w, "{ts:.6} {:.9} {:.9} {:.9}", p[0], p[1], p[2])?;
        }
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        std::fs::rename(&tmp, out)?;
        Ok(())
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("lidar2d_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn parse_reads_a_flaser_line() {
        let f = parse(
            "FLASER 3 1.0 2.0 100.0 0 0 0 0.5 0.25 0.1 12.5 host 0",
            80.0,
        )
        .unwrap();
        assert_eq!(f.beams, 3);
        assert_eq!(f.pts.len(), 2); // 100 m is past max_range
        assert_eq!(f.odom, [0.5, 0.25, 0.1]);
        assert_eq!(f.ts, 12.5);
    }

    #[test]
    fn parse_rejects_bad_lines() {
        // Too few ranges: stops at the first missing token.
        assert!(parse("FLASER 1000000000000 1.0 2.0", 80.0).is_none());
        assert!(parse("FLASER 3 1.0 x 3.0 0 0 0 0 0 0 1.0", 80.0).is_none());
        assert!(parse("FLASER 2 1.0 2.0 0 0 0 NaN 0 0 1.0", 80.0).is_none());
        assert!(parse("FLASER 2 1.0 2.0 0 0 0 0 0 0 inf", 80.0).is_none());
        assert!(parse("ODOM 0 0 0", 80.0).is_none());
    }

    #[test]
    fn score_errors_without_matches_and_is_zero_on_truth() {
        let d = dir("score");
        let rel = d.join("r.relations");
        let poses = [(1.0, [0.0, 0.0, 0.0]), (2.0, [1.0, 0.0, 0.5])];
        std::fs::write(&rel, "1.0 2.0 1.0 0.0 0 0 0 0.5\n").unwrap();
        let (et, er, n) = score(&rel, &poses).unwrap();
        assert_eq!(n, 1);
        assert!(et < 1e-12 && er < 1e-9);
        std::fs::write(&rel, "5.0 6.0 1.0 0.0 0 0 0 0.5\n").unwrap();
        assert!(score(&rel, &poses).is_err());
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn output_never_replaces_an_input() {
        let d = dir("out");
        let log = d.join("a.clf");
        std::fs::write(&log, "log").unwrap();
        assert!(check_out(&log, [&log]).is_err());
        assert!(check_out(&d.join("new.txt"), [&log]).is_ok());
        let out = d.join("t.txt");
        write_trajectory(&out, &[(1.0, [0.0, 0.0, 0.0])]).unwrap();
        assert!(std::fs::read_to_string(&out)
            .unwrap()
            .starts_with("1.000000 "));
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 2); // no temp left
        std::fs::remove_dir_all(d).unwrap();
    }

    /// Beam endpoints of a 181-beam, 180° scan from `(x, y, yaw)` inside the
    /// box `[-4, 6] x [-3, 5]`, in the sensor frame.
    fn room_frame(x: f64, y: f64, yaw: f64) -> Frame {
        let pts = (0..181)
            .filter_map(|i| {
                let b = yaw + (i as f64 - 90.0).to_radians();
                let (dx, dy) = (b.cos(), b.sin());
                let tx = if dx > 0.0 {
                    (6.0 - x) / dx
                } else {
                    (-4.0 - x) / dx
                };
                let ty = if dy > 0.0 {
                    (5.0 - y) / dy
                } else {
                    (-3.0 - y) / dy
                };
                let r = tx.min(ty);
                let a = b - yaw;
                (r < 30.0).then(|| [r * a.cos(), r * a.sin()])
            })
            .collect();
        Frame {
            ts: 0.0,
            odom: [x, y, yaw],
            pts,
            beams: 181,
        }
    }

    /// A frame with dropped beams is matched against its full beam count,
    /// as Karto does, not against its returned points.
    #[test]
    fn matches_divide_by_every_beam() {
        let a = Args::from_args(&["lidar2d_odometry"], &["--log", "l", "--out", "o"]).unwrap();
        let p = [0.4, 0.2, 0.1];
        let scans = vec![Matched::new(se2(p), &room_frame(p[0], p[1], p[2]))];
        let mut f = room_frame(0.5, 0.25, 0.12);
        f.beams = 2 * f.pts.len();
        let guess = se2([0.53, 0.22, 0.13]);
        let params = CorrelativeParams::default();
        let mut grid = None;
        let got = match_against(&mut grid, &scans, &[0], &f, &guess, &params, &a).unwrap();
        let grid = grid.unwrap();
        let full = CorrelativeParams {
            beam_count: Some(f.beams),
            ..params
        };
        let want = correlative_match(&grid, &f.pts, &guess, &full).unwrap();
        let kept = correlative_match(&grid, &f.pts, &guess, &params).unwrap();
        assert_eq!(got.response.to_bits(), want.response.to_bits());
        assert_eq!(got.covariance, want.covariance);
        assert!((got.response - kept.response / 2.0).abs() < 1e-12);
        assert_eq!(beam_params(&params, &f).beam_count, Some(f.beams));
    }

    type ChainFixture = (
        Args,
        Vec<Matched>,
        Vec<Vec<usize>>,
        Frame,
        SE3F64,
        CorrelativeParams,
    );

    /// Three chains of three scans each in the test room, a frame near them
    /// and its guess.
    fn chain_fixture() -> ChainFixture {
        let a = Args::from_args(&["lidar2d_odometry"], &["--log", "l", "--out", "o"]).unwrap();
        let scans: Vec<Matched> = (0..9)
            .map(|k| {
                let p = [0.2 * k as f64, 0.1 * (k % 3) as f64, 0.05 * k as f64];
                Matched::new(se2(p), &room_frame(p[0], p[1], p[2]))
            })
            .collect();
        let chains = vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]];
        let f = room_frame(1.0, 0.4, 0.3);
        let guess = se2([1.03, 0.37, 0.31]);
        (a, scans, chains, f, guess, CorrelativeParams::default())
    }

    /// With one rayon thread and the caller on that thread, as `main` runs,
    /// the chains still finish (std threads waiting on the pool deadlocked
    /// here). The global pool is per process, so the check runs in a child
    /// process, killed if it hangs.
    #[test]
    fn chains_finish_on_one_thread() {
        const CHILD: &str = "LIDAR2D_ONE_THREAD_CHILD";
        if std::env::var_os(CHILD).is_some() {
            #[cfg(feature = "rayon")]
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build_global()
                .unwrap();
            let (a, scans, chains, f, guess, params) = chain_fixture();
            let mut grids = Vec::new();
            let got =
                run_on_pool(|| match_chains(&mut grids, &scans, &chains, &f, &guess, &params, &a));
            assert_eq!(got.unwrap().len(), chains.len());
            return;
        }
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tests::chains_finish_on_one_thread"])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let start = std::time::Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if start.elapsed() > std::time::Duration::from_secs(60) {
                child.kill().unwrap();
                panic!("chains hung on one rayon thread");
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        };
        assert!(status.success());
    }

    /// Side-by-side chain matches equal one-by-one matches, bit for bit, and
    /// come back in chain order.
    #[test]
    fn chains_match_as_one_by_one() {
        let (a, scans, chains, f, guess, params) = chain_fixture();
        let mut grids = Vec::new();
        let got = match_chains(&mut grids, &scans, &chains, &f, &guess, &params, &a).unwrap();
        assert_eq!(got.len(), chains.len());
        assert_eq!(grids.len(), chains.len());
        let bits = |m: &CorrelativeResult| {
            (
                m.pose.matrix().to_cols_array().map(f64::to_bits),
                m.response.to_bits(),
                m.covariance.map(|r| r.map(f64::to_bits)),
            )
        };
        for (chain, m) in chains.iter().zip(&got) {
            let mut grid = None;
            let one = match_against(&mut grid, &scans, chain, &f, &guess, &params, &a).unwrap();
            assert_eq!(bits(m), bits(&one));
        }
        // A reused grid pool gives the same again.
        let again = match_chains(&mut grids, &scans, &chains, &f, &guess, &params, &a).unwrap();
        assert!(got.iter().zip(&again).all(|(x, y)| bits(x) == bits(y)));
    }

    /// --viz: every Nth scan at its pose, a map thinned to 5 cm, and file
    /// sizes that match the index.
    #[test]
    fn viz_writes_scans_at_their_poses() {
        let dir = std::env::temp_dir().join(format!("lidar2d_viz_{}", std::process::id()));
        let frames: Vec<Frame> = (0..5)
            .map(|i| Frame {
                ts: i as f64,
                odom: [0.0; 3],
                pts: vec![[1.0, 0.0], [1.01, 0.0], [0.0, 2.0]],
                beams: 3,
            })
            .collect();
        // Frame i sits at x = i, turned 90 degrees.
        let traj: Vec<(f64, [f64; 3])> = (0..5)
            .map(|i| (i as f64, [i as f64, 0.0, std::f64::consts::FRAC_PI_2]))
            .collect();
        write_viz(&dir, &frames, &traj, 2).unwrap();
        let index = std::fs::read_to_string(dir.join("viz.json")).unwrap();
        assert!(index.contains(r#""scans":[[0,3],[2,3],[4,3]]"#), "{index}");
        let read = |f: &str| -> Vec<f32> {
            std::fs::read(dir.join(f))
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        // Scan 2's first point, (1, 0) in the sensor frame, lands at (2, 1).
        let scans = read("scans.f32");
        assert_eq!(scans.len(), 9 * 3);
        let p = &scans[9..12];
        assert!((p[0] - 2.0).abs() < 1e-6 && (p[1] - 1.0).abs() < 1e-6 && p[2] == 0.0);
        assert_eq!(read("poses.f32").len(), 5 * 3);
        // (1, 0) and (1.01, 0) share a 5 cm voxel: 2 map points per frame.
        assert!(index.contains(r#""map":10"#), "{index}");
        assert_eq!(read("map.f32").len(), 10 * 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A --viz directory whose files would replace --out or an input is refused.
    #[test]
    fn viz_refuses_to_overwrite_out_or_inputs() {
        let dir = PathBuf::from("/tmp/viz_clash");
        let out = dir.join("map.f32");
        let log = PathBuf::from("/tmp/run.clf");
        assert!(check_viz(&dir, [&out, &log]).is_err());
        assert!(check_viz(&dir, [&dir.join("viz.json")]).is_err());
        assert!(check_viz(&dir, [&dir.join(".map.f32.tmp")]).is_err());
        assert!(check_viz(&dir, [&PathBuf::from("/tmp/out.txt"), &log]).is_ok());
    }

    fn args_with(extra: &[&str]) -> Args {
        let argv = [vec!["--log", "l", "--out", "o"], extra.to_vec()].concat();
        Args::from_args(&["lidar2d_odometry"], &argv).unwrap()
    }

    fn pose_bits(p: &SE3F64) -> [u64; 16] {
        p.matrix().to_cols_array().map(f64::to_bits)
    }

    fn result_bits(m: &CorrelativeResult) -> ([u64; 16], u64, [[u64; 3]; 3]) {
        (
            pose_bits(&m.pose),
            m.response.to_bits(),
            m.covariance.map(|r| r.map(f64::to_bits)),
        )
    }

    #[test]
    fn validate_args_rejects_negative_and_non_finite_options() {
        assert!(validate_args(&args_with(&[])).is_ok());
        assert!(validate_args(&args_with(&["--icp-kernel", "-0.01"])).is_ok());
        let valid = "--fallback-min-resp 0.48 --fallback-window 0.75 --fallback-angle 30 \
             --fallback-min-gain 0.05 --icp-min-resp 0.35 --icp-max-shift 0.10 --icp-max-rot 3.0";
        let argv: Vec<&str> = valid.split_whitespace().collect();
        assert!(validate_args(&args_with(&argv)).is_ok());
        for flag in [
            "--fallback-min-resp",
            "--fallback-window",
            "--fallback-angle",
            "--fallback-min-gain",
            "--icp-min-resp",
            "--icp-max-shift",
            "--icp-max-rot",
        ] {
            for bad in ["-0.01", "NaN", "inf"] {
                let err = validate_args(&args_with(&[flag, bad])).unwrap_err();
                assert!(err.to_string().contains(flag), "{flag}={bad}: {err}");
            }
        }
        assert!(validate_args(&args_with(&[
            "--fallback-min-resp",
            "0.5",
            "--fallback-angle",
            "20001"
        ]))
        .is_err());
    }

    #[test]
    fn wrap_angle_keeps_shortest_signed_delta() {
        let wrap = wrap_angle(179f64.to_radians() - (-179f64).to_radians()).to_degrees();
        assert!((wrap + 2.0).abs() < 1e-12, "wrap={wrap}");
        let unwrap = wrap_angle(-179f64.to_radians() - 179f64.to_radians()).to_degrees();
        assert!((unwrap - 2.0).abs() < 1e-12, "unwrap={unwrap}");
    }

    #[test]
    fn fallback_respects_disabled_default_recovers_shift_and_checks_min_gain() {
        let p0 = [0.0, 0.0, 0.0];
        let scans = vec![Matched::new(se2(p0), &room_frame(p0[0], p0[1], p0[2]))];
        let guess = se2([0.0, 0.0, 0.0]);
        let params = CorrelativeParams::default();
        let def_a = args_with(&[]);
        let mut fb_a = args_with(&[]);
        fb_a.fallback_min_resp = 0.85;

        // 1. Out-of-window linear displacement (-0.45 m vs ±0.15 m default).
        let truth = [-0.45, 0.05, 0.08];
        let f = room_frame(truth[0], truth[1], truth[2]);
        let mut grid = None;
        let initial = match_against(&mut grid, &scans, &[0], &f, &guess, &params, &def_a).unwrap();
        assert!(initial.response < 0.7, "initial={}", initial.response);

        let off =
            maybe_fallback(initial.clone(), grid.as_ref(), &f, &guess, &params, &def_a).unwrap();
        assert_eq!(result_bits(&off), result_bits(&initial));

        let rec =
            maybe_fallback(initial.clone(), grid.as_ref(), &f, &guess, &params, &fb_a).unwrap();
        assert!(rec.response >= initial.response + 0.05);
        assert!((rec.pose.t - se2(truth).t).length() < 0.05);

        fb_a.fallback_min_gain = 0.99;
        let kept =
            maybe_fallback(initial.clone(), grid.as_ref(), &f, &guess, &params, &fb_a).unwrap();
        assert_eq!(result_bits(&kept), result_bits(&initial));

        // 2. Out-of-window yaw rotation (25.2° vs ±20° default), recovered via --fallback-angle 30.
        let rot_truth = [0.0, 0.0, 0.44];
        let f_rot = room_frame(rot_truth[0], rot_truth[1], rot_truth[2]);
        let init_rot =
            match_against(&mut grid, &scans, &[0], &f_rot, &guess, &params, &def_a).unwrap();
        assert!(init_rot.response < 0.85, "init_rot={}", init_rot.response);
        fb_a.fallback_min_gain = 0.05;
        let rec_rot = maybe_fallback(
            init_rot.clone(),
            grid.as_ref(),
            &f_rot,
            &guess,
            &params,
            &fb_a,
        )
        .unwrap();
        assert!(rec_rot.response >= init_rot.response + 0.05);
        assert!(wrap_angle(yaw(&rec_rot.pose) - rot_truth[2]).abs() < 0.02);
    }

    /// Compact L-corner scan near sensor so small shifts stay inside `align_to_map`'s 0.1 m radius.
    fn corner_frame(x: f64, y: f64, th: f64) -> Frame {
        let mut world = Vec::new();
        for k in -20..=20 {
            let v = k as f64 * 0.025;
            world.push([0.7, v]);
            world.push([v, 0.7]);
        }
        let pts = to_world(&se2([x, y, th]).inverse(), &world);
        Frame {
            ts: 0.0,
            odom: [x, y, th],
            beams: pts.len(),
            pts,
        }
    }

    #[test]
    fn icp_gating_respects_response_and_trust_region() {
        let p0 = [0.0, 0.0, 0.0];
        let scans = vec![Matched::new(se2(p0), &corner_frame(p0[0], p0[1], p0[2]))];
        let f = corner_frame(0.04, 0.02, 0.06);
        let base_a = args_with(&[]);
        let mut icp_maps = vec![
            VoxelPointMap::new(base_a.icp_voxel, 20).unwrap(),
            VoxelPointMap::new(base_a.icp_fine_voxel, 20).unwrap(),
        ];
        fill_maps(&mut icp_maps, &scans, &[0]);

        let initial_pose = se2([0.0, 0.0, 0.0]);
        let unrefined = refine(&icp_maps, &f, &initial_pose, &base_a);
        assert!((unrefined.t - initial_pose.t).length() > 0.03);
        assert!(
            wrap_angle(yaw(&unrefined) - yaw(&initial_pose))
                .abs()
                .to_degrees()
                > 1.5
        );

        let m_low = CorrelativeResult {
            pose: initial_pose,
            response: 0.30,
            covariance: [[0.0; 3]; 3],
        };
        let m_high = CorrelativeResult {
            pose: initial_pose,
            response: 0.90,
            ..m_low
        };

        assert_eq!(
            pose_bits(&maybe_refine(&icp_maps, &f, &m_low, &base_a)),
            pose_bits(&unrefined)
        );

        let mut a = args_with(&["--icp-min-resp", "0.35"]);
        assert_eq!(
            pose_bits(&maybe_refine(&icp_maps, &f, &m_low, &a)),
            pose_bits(&initial_pose)
        );

        a.icp_max_shift = 0.01;
        assert_eq!(
            pose_bits(&maybe_refine(&icp_maps, &f, &m_high, &a)),
            pose_bits(&initial_pose)
        );

        a.icp_max_shift = 1.0;
        a.icp_max_rot = 1.0;
        assert_eq!(
            pose_bits(&maybe_refine(&icp_maps, &f, &m_high, &a)),
            pose_bits(&initial_pose)
        );

        a.icp_max_rot = 15.0;
        assert_eq!(
            pose_bits(&maybe_refine(&icp_maps, &f, &m_high, &a)),
            pose_bits(&unrefined)
        );
    }

    #[test]
    fn run_recovers_reverse_odometry_with_opt_in_flags() {
        let d = dir("reverse_fallback");
        let (log, out_def, out_fb) = (d.join("rev.clf"), d.join("def.txt"), d.join("fb.txt"));
        let spec = [
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0),
            ([0.25, 0.0, 0.0], [0.25, 0.0, 0.0], 1.0),
            ([-0.25, 0.04, 0.05], [0.46, 0.0, 0.0], 2.0),
        ];
        let lines: String = spec
            .into_iter()
            .map(|(t, o, ts)| {
                let f = room_frame(t[0], t[1], t[2]);
                let rs = f
                    .pts
                    .iter()
                    .map(|p| format!("{:.4}", p[0].hypot(p[1])))
                    .collect::<Vec<_>>()
                    .join(" ");
                format!(
                    "FLASER {} {rs} 0 0 0 {} {} {} {ts}\n",
                    f.beams, o[0], o[1], o[2]
                )
            })
            .collect();
        std::fs::write(&log, lines).unwrap();

        let run_with = |out: &Path, extra: &str| {
            let mut argv = vec![
                "--log",
                log.to_str().unwrap(),
                "--out",
                out.to_str().unwrap(),
            ];
            argv.extend(extra.split_whitespace());
            run(Args::from_args(&["lidar2d_odometry"], &argv).unwrap()).unwrap();
            let s = std::fs::read_to_string(out).unwrap();
            let c: Vec<f64> = s
                .lines()
                .last()
                .unwrap()
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect();
            [c[1], c[2], c[3]]
        };
        let p_def = run_with(&out_def, "");
        let p_fb = run_with(
            &out_fb,
            "--fallback-min-resp 0.75 --fallback-window 0.75 --fallback-angle 30 \
             --icp-min-resp 0.35 --icp-max-shift 0.10 --icp-max-rot 3.0",
        );
        assert!(
            p_def[0] > 0.0,
            "expected default to miss reverse step, got x={}",
            p_def[0]
        );
        assert!(
            (p_fb[0] + 0.25).hypot(p_fb[1] - 0.04) < 0.05,
            "got ({}, {})",
            p_fb[0],
            p_fb[1]
        );
        std::fs::remove_dir_all(d).unwrap();
    }
}
