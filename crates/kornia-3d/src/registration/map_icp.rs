//! Point-to-point ICP of a scan against a [`VoxelPointMap`], with the
//! adaptive correspondence threshold of KISS-ICP (Vizzo et al., RA-L 2023).

use crate::parallel::prelude::*;
use kornia_algebra::{Mat3F64, Mat6F64, SMatF64, SVecF64, Vec3F64, Vec6F64, SE3F64};

use crate::voxel::{NeighbourIds, VoxelPointMap};

/// Stopping rule of [`align_to_map`].
#[derive(Debug, Clone, Copy)]
pub struct MapIcpParams {
    /// Most Gauss-Newton steps.
    pub max_iterations: usize,
    /// Stop once the step's norm (`[υ; ω]`, metres and radians mixed, absolute,
    /// as KISS-ICP) drops below this.
    pub convergence: f64,
    /// Solve only `x`, `y` and yaw (a 2D lidar in the `z = 0` plane): the
    /// other rows of the step are zero and of `information` exactly zero.
    pub planar: bool,
}

impl Default for MapIcpParams {
    fn default() -> Self {
        Self {
            max_iterations: 500,
            convergence: 1e-4,
            planar: false,
        }
    }
}

/// Result of [`align_to_map`].
#[derive(Debug, Clone)]
pub struct MapIcpResult {
    /// Map-from-scan pose.
    pub pose: SE3F64,
    /// Gauss-Newton steps applied.
    pub iterations: usize,
    /// Correspondences in the last step.
    pub num_correspondences: usize,
    /// Robust-weighted `JᵀJ` of the last step, linearised at the pose before
    /// that step; tangent order `[υ; ω]` (left perturbation, map frame). Its
    /// null space is the unobserved motion.
    pub information: [[f64; 6]; 6],
}

/// Upper triangle of JᵀWJ (21), JᵀWr (6), then count: one flat accumulator.
const ACC: usize = 28;
/// Tangent rows a planar solve keeps: x, y, yaw.
const PLANAR: [bool; 6] = [true, true, false, false, false, true];
/// Scan points per parallel task.
const CHUNK: usize = 256;
/// Scans of at most this many chunks run on the calling thread.
const SERIAL_CHUNKS: usize = 2;

#[inline(always)]
fn accumulate(acc: &mut [f64; ACC], p: &[f64; 3], q: &[f64; 3], w: f64) {
    // r = p - q, J = [I, -[p]×] (left perturbation of the moved point p).
    let r = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
    let j: [[f64; 6]; 3] = [
        [1.0, 0.0, 0.0, 0.0, p[2], -p[1]],
        [0.0, 1.0, 0.0, -p[2], 0.0, p[0]],
        [0.0, 0.0, 1.0, p[1], -p[0], 0.0],
    ];
    let mut n = 0;
    for a in 0..6 {
        for b in a..6 {
            acc[n] += w * (j[0][a] * j[0][b] + j[1][a] * j[1][b] + j[2][a] * j[2][b]);
            n += 1;
        }
    }
    for a in 0..6 {
        acc[21 + a] += w * (j[0][a] * r[0] + j[1][a] * r[1] + j[2][a] * r[2]);
    }
    acc[27] += 1.0;
}

fn unpack(acc: &[f64; ACC]) -> (Mat6F64, Vec6F64) {
    let mut h = Mat6F64::zeros();
    let mut n = 0;
    for a in 0..6 {
        for b in a..6 {
            h[(a, b)] = acc[n];
            h[(b, a)] = acc[n];
            n += 1;
        }
    }
    (h, Vec6F64::from_fn(|a, _| acc[21 + a]))
}

/// Aligns `scan` (scan frame) to `map` starting from `initial` (map-from-scan).
///
/// Each step moves the scan, pairs every point with its closest map point
/// within `max_distance` ([`VoxelPointMap::closest_within`]), weights the pair
/// with the Geman-McClure weight `k² / (k + |r|²)²` with `k = kernel`, and
/// solves the 6×6 normal equations. As in KISS-ICP, `k` is added to the
/// squared residual as is (it acts as GM's squared scale), and KISS-ICP passes
/// `3σ` and `σ` of [`AdaptiveThreshold::threshold`]. Association and
/// accumulation run in one pass, parallel for scans over 512 points;
/// nothing per point is stored. The result does not depend on the thread
/// count. Called from a rayon worker of a pool with more than one thread,
/// a scan over 512 points runs on a team of up to one thread per 256-point
/// chunk that stays in place between steps (spinning, then yielding), so it
/// can occupy the pool until the alignment returns.
///
/// `kernel` must be positive: at `0` a zero residual weighs `0 / 0` and the
/// pose comes back NaN. A degenerate scan (a single plane, a corridor) still
/// returns a finite pose; read which motions were observed from
/// `information`.
///
/// # Arguments
///
/// * `scan` - Scan points in the scan frame, metres.
/// * `map` - The local map, in the map frame.
/// * `initial` - Starting map-from-scan pose.
/// * `max_distance` - Correspondence gate, metres.
/// * `kernel` - Geman-McClure `k`, positive.
/// * `params` - Stopping rule and planar mode.
///
/// # Returns
///
/// The refined pose, the steps applied, the last correspondence count and
/// `information`. An empty scan or map returns `initial` with zero steps.
///
/// # Panics
///
/// In debug builds, if `kernel` is not positive.
///
/// # Example
///
/// ```
/// use kornia_3d::registration::{align_to_map, MapIcpParams};
/// use kornia_3d::voxel::VoxelPointMap;
/// use kornia_algebra::{Vec3F64, SE3F64};
///
/// // Three walls sampled at irregular spots (a regular grid would let the
/// // scan slide by one grid step at zero cost); the scan is the map seen
/// // 5 cm further along x.
/// let mut s = 1u64;
/// let mut rnd = || {
///     s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
///     (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0
/// };
/// let mut pts = Vec::new();
/// for _ in 0..1500 {
///     pts.extend([[rnd(), rnd(), 0.0], [rnd(), 0.0, rnd()], [0.0, rnd(), rnd()]]);
/// }
/// let mut map = VoxelPointMap::new(0.5, 1000).unwrap();
/// map.add_points(&pts);
/// let scan: Vec<[f64; 3]> = pts.iter().map(|p| [p[0] - 0.05, p[1], p[2]]).collect();
/// let res = align_to_map(&scan, &map, &SE3F64::IDENTITY, 1.0, 0.3, &MapIcpParams::default());
/// assert!((res.pose.t.x - 0.05).abs() < 1e-3);
/// ```
pub fn align_to_map(
    scan: &[[f64; 3]],
    map: &VoxelPointMap,
    initial: &SE3F64,
    max_distance: f64,
    kernel: f64,
    params: &MapIcpParams,
) -> MapIcpResult {
    debug_assert!(kernel > 0.0, "kernel must be positive, got {kernel}");
    if map.is_empty() || scan.is_empty() {
        return MapIcpResult {
            pose: *initial,
            iterations: 0,
            num_correspondences: 0,
            information: [[0.0; 6]; 6],
        };
    }
    let k2 = kernel * kernel;
    // Per point, the slab ids around its last voxel and its last nearest
    // point: a point that stays in its voxel skips the hash probes, and often
    // the search.
    let mut caches = vec![NeighbourIds::EMPTY; scan.len()];
    let chunk_sums = |chunk: &[[f64; 3]], cache: &mut [NeighbourIds], r: &Mat3F64, t: Vec3F64| {
        let mut acc = [0.0; ACC];
        for (s, cache) in chunk.iter().zip(cache) {
            let v = *r * Vec3F64::from_array(*s) + t;
            let p = [v.x, v.y, v.z];
            if let Some((q, d2)) = map.closest_within_cached(&p, max_distance, cache) {
                let w = k2 / ((kernel + d2) * (kernel + d2));
                accumulate(&mut acc, &p, &q, w);
            }
        }
        acc
    };
    // Fixed chunks summed in order: bit-reproducible whatever the thread
    // count or work stealing. A few chunks run on the calling thread: a
    // round trip through the pool per iteration costs more than it saves.
    if scan.len() <= SERIAL_CHUNKS * CHUNK {
        return gauss_newton(initial, params, |r, t| {
            sum_parts(
                scan.chunks(CHUNK)
                    .zip(caches.chunks_mut(CHUNK))
                    .map(|(c, k)| chunk_sums(c, k, r, t)),
            )
        });
    }
    // Only from a pool worker: from outside the pool the caller sleeps
    // while the team runs, and per-step regions measure faster there.
    #[cfg(feature = "rayon")]
    if crate::parallel::current_num_threads() > 1
        && crate::parallel::current_thread_index().is_some()
        && (params.max_iterations as u64) < team::STOP
    {
        return team::align(scan, &mut caches, &chunk_sums, |sums| {
            gauss_newton(initial, params, sums)
        });
    }
    gauss_newton(initial, params, |r, t| {
        let parts: Vec<[f64; ACC]> = scan
            .par_chunks(CHUNK)
            .zip(caches.par_chunks_mut(CHUNK))
            .map(|(c, k)| chunk_sums(c, k, r, t))
            .collect();
        sum_parts(parts)
    })
}

/// Sums per-chunk accumulators in chunk order.
fn sum_parts(parts: impl IntoIterator<Item = [f64; ACC]>) -> [f64; ACC] {
    let mut acc = [0.0; ACC];
    for part in parts {
        for (a, b) in acc.iter_mut().zip(&part) {
            *a += b;
        }
    }
    acc
}

/// Gauss-Newton from `initial`: each step asks `sums(R, t)` for the
/// normal-equation accumulator at the current pose.
fn gauss_newton(
    initial: &SE3F64,
    params: &MapIcpParams,
    mut sums: impl FnMut(&Mat3F64, Vec3F64) -> [f64; ACC],
) -> MapIcpResult {
    let mut pose = *initial;
    let mut out = MapIcpResult {
        pose,
        iterations: 0,
        num_correspondences: 0,
        information: [[0.0; 6]; 6],
    };
    for it in 0..params.max_iterations {
        let acc = sums(&pose.r.matrix(), pose.t);
        let (mut h, g) = unpack(&acc);
        if params.planar {
            for a in 0..6 {
                for b in 0..6 {
                    if !PLANAR[a] || !PLANAR[b] {
                        h[(a, b)] = 0.0;
                    }
                }
            }
        }
        out.num_correspondences = acc[27] as usize;
        out.information = std::array::from_fn(|a| std::array::from_fn(|b| h[(a, b)]));
        let dx = if params.planar {
            let ix = [0, 1, 5];
            let h3 = SMatF64::<3, 3>::from_fn(|a, b| h[(ix[a], ix[b])]);
            let g3 = SVecF64::<3>::from_fn(|a, _| -g[ix[a]]);
            let Some(d) = h3
                .cholesky()
                .map(|c| c.solve(&g3))
                .or_else(|| h3.lu().solve(&g3))
            else {
                break;
            };
            Vec6F64::new(d[0], d[1], 0.0, 0.0, 0.0, d[2])
        } else {
            match h.cholesky() {
                Some(c) => c.solve(&(-g)),
                None => match h.lu().solve(&(-g)) {
                    Some(dx) => dx,
                    None => break,
                },
            }
        };
        let step = SE3F64::exp(
            Vec3F64::new(dx[0], dx[1], dx[2]),
            Vec3F64::new(dx[3], dx[4], dx[5]),
        );
        pose = step * pose;
        out.iterations = it + 1;
        if dx.norm() < params.convergence {
            break;
        }
    }
    out.pose = pose;
    out
}

/// One parallel region for a whole alignment: the pool's workers stay in it
/// between Gauss-Newton steps (spin, then yield) instead of being woken for
/// each step. Chunks are claimed by a ticket `(step << 32) | next chunk`, and
/// each chunk's sum lands in its own slot, summed in chunk order: the same
/// bits as the `par_chunks` path.
#[cfg(feature = "rayon")]
mod team {
    use super::{Mat3F64, NeighbourIds, Vec3F64, ACC, CHUNK};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
    use std::sync::Mutex;

    /// Ticket step that tells workers to leave.
    pub(super) const STOP: u64 = u32::MAX as u64;

    /// Spins before a waiting thread starts yielding.
    const SPINS: u32 = 20_000;

    /// Broadcasts STOP when dropped, so workers leave even if the calling
    /// thread unwinds.
    struct StopOnDrop<'a>(&'a AtomicU64);

    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(STOP << 32, Release);
        }
    }

    fn wait(spins: &mut u32) {
        if *spins < SPINS {
            *spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }

    /// Runs `solve` with a `sums(R, t)` that splits the work over the team.
    pub(super) fn align<S, R>(
        scan: &[[f64; 3]],
        caches: &mut [NeighbourIds],
        chunk_sums: &S,
        solve: impl FnOnce(&mut dyn FnMut(&Mat3F64, Vec3F64) -> [f64; ACC]) -> R + Send,
    ) -> R
    where
        S: Fn(&[[f64; 3]], &mut [NeighbourIds], &Mat3F64, Vec3F64) -> [f64; ACC] + Sync,
        R: Send,
    {
        let chunks = scan.len().div_ceil(CHUNK);
        let slots: Vec<Mutex<(&mut [NeighbourIds], [f64; ACC])>> = caches
            .chunks_mut(CHUNK)
            .map(|c| Mutex::new((c, [0.0; ACC])))
            .collect();
        // The pose of the current step, its number, and the ticket.
        let pose = Mutex::new((0u64, Mat3F64::IDENTITY, Vec3F64::ZERO));
        let ticket = AtomicU64::new(chunks as u64);
        let (done, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
        // Claims and sums chunks of the current step. The caller returns
        // when none is left; workers wait for the next step or STOP.
        let work = |caller: bool| {
            let (mut step, mut r, mut t) = *pose.lock().unwrap_or_else(|e| e.into_inner());
            let mut spins = 0;
            loop {
                let tk = ticket.load(Acquire);
                let (s, i) = (tk >> 32, (tk & 0xffff_ffff) as usize);
                if s == STOP {
                    return;
                }
                if s != step {
                    (step, r, t) = *pose.lock().unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                if i >= chunks {
                    if caller {
                        return;
                    }
                    wait(&mut spins);
                    continue;
                }
                if ticket
                    .compare_exchange(tk, tk + 1, AcqRel, Acquire)
                    .is_err()
                {
                    continue;
                }
                spins = 0;
                let mut slot = slots[i].lock().unwrap_or_else(|e| e.into_inner());
                let (cache, sum) = &mut *slot;
                *sum = chunk_sums(
                    &scan[i * CHUNK..(i * CHUNK + CHUNK).min(scan.len())],
                    cache,
                    &r,
                    t,
                );
                drop(slot);
                done.fetch_add(1, AcqRel);
            }
        };
        let worker = || {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(false))).is_err() {
                failed.store(true, Release);
            }
        };
        rayon::scope(|sc| {
            let _stop = StopOnDrop(&ticket);
            for _ in 1..rayon::current_num_threads().min(chunks) {
                sc.spawn(|_| worker());
            }
            let mut step = 0u64;
            let mut sums = |r: &Mat3F64, t: Vec3F64| {
                step += 1;
                assert!(step < STOP, "too many Gauss-Newton steps");
                *pose.lock().unwrap_or_else(|e| e.into_inner()) = (step, *r, t);
                // Reset before the ticket: a chunk counts once it is summed,
                // which covers the gap between a claim and its slot lock.
                done.store(0, Release);
                ticket.store(step << 32, Release);
                work(true);
                let mut spins = 0;
                while done.load(Acquire) < chunks {
                    assert!(!failed.load(Acquire), "a map ICP worker panicked");
                    wait(&mut spins);
                }
                super::sum_parts(
                    slots
                        .iter()
                        .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).1),
                )
            };
            solve(&mut sums)
        })
    }
}

/// KISS-ICP's adaptive correspondence threshold: the RMS of past model
/// errors (prediction vs. registration), counting only motions above
/// `min_motion`.
#[derive(Debug, Clone)]
pub struct AdaptiveThreshold {
    min_motion: f64,
    max_range: f64,
    sse: f64,
    samples: usize,
}

impl AdaptiveThreshold {
    /// Starts at `initial` metres; `max_range` turns rotation error into
    /// metres at the scan's edge.
    ///
    /// # Arguments
    ///
    /// * `initial` - First threshold, metres, positive (KISS-ICP: 2.0).
    /// * `min_motion` - Model errors at or below this are not counted, metres
    ///   (KISS-ICP: 0.1).
    /// * `max_range` - Sensor max range, metres.
    pub fn new(initial: f64, min_motion: f64, max_range: f64) -> Self {
        Self {
            min_motion,
            max_range,
            sse: initial * initial,
            samples: 1,
        }
    }

    /// Current threshold σ, metres (KISS uses `3σ` as `max_distance` and `σ`
    /// as `kernel`).
    pub fn threshold(&self) -> f64 {
        (self.sse / self.samples as f64).sqrt()
    }

    /// Records `deviation = prediction⁻¹ · registered`.
    pub fn update(&mut self, deviation: &SE3F64) {
        let theta = deviation.r.log().length();
        let err = deviation.t.length() + 2.0 * self.max_range * (0.5 * theta).sin();
        if err > self.min_motion {
            self.sse += err * err;
            self.samples += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::SO3F64;

    /// Gauss-Newton steps the known-pose cases may take (they take 10-15).
    const ITER_BOUND: usize = 30;

    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Four non-parallel surfaces sampled at random (a grid would let p2p
    /// slide by one grid step at zero cost).
    fn scene() -> VoxelPointMap {
        let mut rnd = rng(7);
        let mut world = Vec::new();
        for _ in 0..6000 {
            let (a, b) = (rnd() * 10.0 - 5.0, rnd() * 2.0);
            world.push([a, 5.0, b]);
            world.push([5.0, a, b]);
            world.push([a, -4.0 + 0.3 * a, b]);
            world.push([a, b * 4.0 - 4.0, -1.0 + 0.1 * b]);
        }
        let mut map = VoxelPointMap::new(0.5, 1000).unwrap();
        map.add_points(&world);
        map
    }

    /// `truth⁻¹ · p` for every 7th map point: `truth` is a zero-residual
    /// fixed point.
    fn scan_from(map: &VoxelPointMap, truth: &SE3F64) -> Vec<[f64; 3]> {
        let inv = truth.inverse();
        map.points()
            .iter()
            .step_by(7)
            .map(|p| (inv * Vec3F64::from_array(*p)).to_array())
            .collect()
    }

    #[test]
    fn recovers_a_known_pose() {
        let map = scene();
        for (yaw, tx) in [(0.02, 0.1), (0.05, 0.3), (-0.08, -0.25)] {
            let truth = SE3F64::new(
                SO3F64::exp(Vec3F64::new(0.01, -0.01, yaw)),
                Vec3F64::new(tx, 0.3 * tx, 0.05),
            );
            let scan = scan_from(&map, &truth);
            let res = align_to_map(
                &scan,
                &map,
                &SE3F64::IDENTITY,
                1.0,
                0.3,
                &MapIcpParams::default(),
            );
            let (u, w) = (truth.inverse() * res.pose).log();
            assert!(
                // Exact to rounding: `pose * step` (wrong side) stalls ~1e-6.
                u.length() < 1e-9 && w.length() < 1e-10,
                "yaw {yaw}: {u:?} {w:?} it {}",
                res.iterations
            );
            assert_eq!(res.num_correspondences, scan.len());
            assert!(
                res.iterations <= ITER_BOUND,
                "{} iterations",
                res.iterations
            );
            // Bit-identical whatever the thread count.
            let on = |n: usize| {
                crate::parallel::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .unwrap()
                    .install(|| {
                        align_to_map(
                            &scan,
                            &map,
                            &SE3F64::IDENTITY,
                            1.0,
                            0.3,
                            &MapIcpParams::default(),
                        )
                    })
            };
            let (a, b) = (on(1), on(5));
            assert_eq!(
                a.pose.matrix().to_cols_array(),
                b.pose.matrix().to_cols_array()
            );
            assert_eq!(a.information, b.information);
        }
    }

    /// A worker that panics makes the alignment panic instead of hang, and
    /// the team leaves the pool. The caller is slowed so the workers claim
    /// chunks; only the workers panic.
    #[cfg(feature = "rayon")]
    #[test]
    fn team_worker_panic_propagates() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let pool = crate::parallel::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            let r = pool.install(|| {
                let caller = std::thread::current().id();
                let scan: Vec<[f64; 3]> = (0..10 * CHUNK).map(|i| [i as f64, 0.0, 0.0]).collect();
                let mut caches = vec![NeighbourIds::EMPTY; scan.len()];
                let sums = |_: &[[f64; 3]], _: &mut [NeighbourIds], _: &Mat3F64, _: Vec3F64| {
                    if std::thread::current().id() == caller {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    } else {
                        panic!("a worker's chunk fails");
                    }
                    [0.0; ACC]
                };
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    super::team::align(&scan, &mut caches, &sums, |s| {
                        s(&Mat3F64::IDENTITY, Vec3F64::ZERO)
                    })
                }))
                .is_err()
            });
            // The pool is free again.
            let free = pool.install(|| 1 + 1) == 2;
            tx.send(r && free).unwrap();
        });
        let ok = rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the team hung after a worker panic");
        assert!(ok);
    }

    /// Scans on either side of the serial threshold give the same bits on
    /// one thread and on five: same chunks, summed in the same order.
    #[test]
    fn serial_threshold_keeps_the_bits() {
        let map = scene();
        let truth = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.03)),
            Vec3F64::new(0.1, -0.05, 0.0),
        );
        let mut scan = scan_from(&map, &truth);
        scan.truncate(SERIAL_CHUNKS * CHUNK);
        assert_eq!(scan.len(), SERIAL_CHUNKS * CHUNK);
        // One point far from the map: a chunk with no correspondence, which
        // takes the parallel path and adds +0.0 to every sum.
        let mut longer = scan.clone();
        longer.push([100.0, 100.0, 100.0]);
        let run = |s: &[[f64; 3]], n: usize| {
            crate::parallel::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| {
                    align_to_map(
                        s,
                        &map,
                        &SE3F64::IDENTITY,
                        1.0,
                        0.3,
                        &MapIcpParams::default(),
                    )
                })
        };
        let base = run(&scan, 1);
        for res in [run(&scan, 5), run(&longer, 1), run(&longer, 5)] {
            assert_eq!(
                base.pose.matrix().to_cols_array(),
                res.pose.matrix().to_cols_array()
            );
            assert_eq!(base.information, res.information);
            assert_eq!(base.num_correspondences, res.num_correspondences);
        }
    }

    /// A 2D scan (z = 0) of non-parallel walls: planar mode recovers x, y and
    /// yaw, never leaves the plane, and its information has exact-zero rows
    /// and columns for z, roll and pitch.
    #[test]
    fn planar_recovers_a_2d_pose() {
        let mut rnd = rng(11);
        let mut world = Vec::new();
        for _ in 0..3000 {
            let a = rnd() * 10.0 - 5.0;
            world.push([a, 5.0, 0.0]);
            world.push([5.0, a, 0.0]);
            world.push([a, -4.0 + 0.3 * a, 0.0]);
        }
        let mut map = VoxelPointMap::new(0.5, 1000).unwrap();
        map.add_points(&world);
        let truth = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.06)),
            Vec3F64::new(0.2, -0.15, 0.0),
        );
        let inv = truth.inverse();
        let scan: Vec<[f64; 3]> = map
            .points()
            .iter()
            .step_by(5)
            .map(|p| (inv * Vec3F64::from_array(*p)).to_array())
            .collect();
        let params = MapIcpParams {
            planar: true,
            ..Default::default()
        };
        let res = align_to_map(&scan, &map, &SE3F64::IDENTITY, 1.0, 0.3, &params);
        let (u, w) = (truth.inverse() * res.pose).log();
        assert!(u.length() < 1e-4 && w.length() < 1e-5, "{u:?} {w:?}");
        assert_eq!(res.pose.t.z, 0.0);
        let m = res.pose.r.matrix().to_cols_array();
        assert_eq!(
            [m[2], m[5], m[6], m[7]],
            [0.0; 4],
            "rotation left the plane"
        );
        for k in [2, 3, 4] {
            assert!(res.information[k].iter().all(|v| *v == 0.0), "row {k}");
            assert!(res.information.iter().all(|r| r[k] == 0.0), "col {k}");
        }
        for k in [0, 1, 5] {
            assert!(res.information[k][k] > 0.0);
        }
    }

    /// `H = Σ w JᵀJ` and `g = Σ w Jᵀr` against `J` by central differences of
    /// `r(ξ) = exp(ξ)·p − q` (left perturbation, `ξ = [υ; ω]`).
    #[test]
    fn normal_equations_match_finite_differences() {
        let pairs = [
            ([1.0, 2.0, 0.5], [1.1, 1.9, 0.4], 0.7),
            ([-2.0, 0.3, 1.0], [-2.2, 0.1, 1.3], 1.3),
            ([0.5, -1.5, -0.7], [0.4, -1.2, -0.9], 0.4),
        ];
        let mut acc = [0.0; ACC];
        for (p, q, w) in &pairs {
            accumulate(&mut acc, p, q, *w);
        }
        let (h, g) = unpack(&acc);
        let eps = 1e-6;
        let (mut h_fd, mut g_fd) = (Mat6F64::zeros(), Vec6F64::zeros());
        for (p, q, w) in &pairs {
            let moved = |xi: Vec6F64| {
                let t = SE3F64::exp(
                    Vec3F64::new(xi[0], xi[1], xi[2]),
                    Vec3F64::new(xi[3], xi[4], xi[5]),
                );
                t * Vec3F64::from_array(*p)
            };
            let jac: Vec<Vec3F64> = (0..6)
                .map(|a| {
                    let mut e = Vec6F64::zeros();
                    e[a] = eps;
                    (moved(e) - moved(-e)) / (2.0 * eps)
                })
                .collect();
            let r = Vec3F64::from_array(*p) - Vec3F64::from_array(*q);
            for a in 0..6 {
                g_fd[a] += w * jac[a].dot(r);
                for b in 0..6 {
                    h_fd[(a, b)] += w * jac[a].dot(jac[b]);
                }
            }
        }
        assert!((h - h_fd).abs().max() < 1e-8, "H\n{h}\nvs\n{h_fd}");
        assert!((g - g_fd).abs().max() < 1e-8, "g {g} vs {g_fd}");
        assert_eq!(acc[27], 3.0);
    }

    /// A third of the scan sits 0.4 m off the surfaces, all to one side, yet
    /// inside `max_distance`: the Geman-McClure weight must suppress them.
    /// With the kernel made flat (`w ≈ 1`) the same input is pulled away.
    #[test]
    fn outliers_are_down_weighted() {
        let map = scene();
        let truth = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.02)),
            Vec3F64::new(0.1, 0.03, 0.0),
        );
        let mut scan = scan_from(&map, &truth);
        let mut rnd = rng(3);
        for p in scan.iter_mut() {
            if rnd() < 1.0 / 3.0 {
                p[0] += 0.4;
            }
        }
        let err = |kernel: f64| {
            let res = align_to_map(
                &scan,
                &map,
                &SE3F64::IDENTITY,
                1.0,
                kernel,
                &MapIcpParams::default(),
            );
            (truth.inverse() * res.pose).log().0.length()
        };
        let (robust, flat) = (err(0.02), err(1e6));
        assert!(flat > 0.02, "flat kernel error {flat}");
        assert!(robust < 0.2 * flat, "robust {robust} vs flat {flat}");
    }

    /// Values from KISS-ICP's `AdaptiveThreshold` (threshold.cpp: sse starts at
    /// `initial²` with one sample; `|t| + 2·R·sin(θ/2)`, counted when strictly
    /// above `min_motion`), evaluated by hand in Python for R = 100 m.
    #[test]
    fn adaptive_threshold_matches_kiss() {
        let mut th = AdaptiveThreshold::new(2.0, 0.1, 100.0);
        assert_eq!(th.threshold(), 2.0);
        // |t| = 0.3, θ = 0.01: err = 0.3 + 200·sin(0.005) = 1.2999958333385415.
        let d = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.01)),
            Vec3F64::new(0.3, 0.0, 0.0),
        );
        th.update(&d);
        assert!(
            (th.threshold() - 1.686_711_173_659_789_5).abs() < 1e-12,
            "{}",
            th.threshold()
        );
        // Below and exactly at min_motion: not counted.
        th.update(&SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(0.05, 0.0, 0.0)));
        th.update(&SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(0.1, 0.0, 0.0)));
        assert!((th.threshold() - 1.686_711_173_659_789_5).abs() < 1e-12);
    }

    /// The same scene 1 km from the origin, where `-[p]×` dominates `J`.
    #[test]
    fn recovers_a_pose_far_from_the_origin() {
        let near = scene();
        let off = [1000.0, -500.0, 20.0];
        let pts: Vec<[f64; 3]> = near
            .points()
            .iter()
            .map(|p| [p[0] + off[0], p[1] + off[1], p[2] + off[2]])
            .collect();
        let mut map = VoxelPointMap::new(0.5, 1000).unwrap();
        map.add_points(&pts);
        let truth = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.01)),
            Vec3F64::new(1000.1, -499.95, 20.02),
        );
        let start = SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(1000.0, -500.0, 20.0));
        let scan = scan_from(&map, &truth);
        let res = align_to_map(&scan, &map, &start, 1.0, 0.3, &MapIcpParams::default());
        let (u, w) = (truth.inverse() * res.pose).log();
        assert!(u.length() < 1e-6 && w.length() < 1e-9, "{u:?} {w:?}");
        assert!(res.iterations <= ITER_BOUND);
    }

    /// A single plane leaves in-plane motion weakly observed: the pose stays
    /// finite and the normal offset is recovered.
    #[test]
    fn degenerate_plane_stays_finite() {
        let mut rnd = rng(5);
        let pts: Vec<[f64; 3]> = (0..4000)
            .map(|_| [rnd() * 10.0 - 5.0, rnd() * 10.0 - 5.0, 0.0])
            .collect();
        let mut map = VoxelPointMap::new(0.5, 1000).unwrap();
        map.add_points(&pts);
        let scan: Vec<[f64; 3]> = map
            .points()
            .iter()
            .step_by(3)
            .map(|p| [p[0], p[1], p[2] - 0.05])
            .collect();
        let res = align_to_map(
            &scan,
            &map,
            &SE3F64::IDENTITY,
            1.0,
            0.3,
            &MapIcpParams::default(),
        );
        assert!(res.pose.t.to_array().iter().all(|v| v.is_finite()));
        assert!(res
            .pose
            .r
            .matrix()
            .to_cols_array()
            .iter()
            .all(|v| v.is_finite()));
        // The offset along the normal is observed and recovered.
        assert!((res.pose.t.z - 0.05).abs() < 1e-3, "{:?}", res.pose.t);
    }

    /// No correspondence within the gate: the solve fails before any step,
    /// so the pose is `initial` and zero steps are reported.
    #[test]
    fn no_correspondences_takes_no_step() {
        let map = scene();
        let far: Vec<[f64; 3]> = map
            .points()
            .iter()
            .map(|p| [p[0] + 100.0, p[1], p[2]])
            .collect();
        let start = SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(0.0, 0.0, 0.0));
        let res = align_to_map(&far, &map, &start, 1.0, 0.3, &MapIcpParams::default());
        assert_eq!(res.iterations, 0);
        assert_eq!(res.num_correspondences, 0);
        assert_eq!(res.pose.t.to_array(), [0.0; 3]);
    }
}
