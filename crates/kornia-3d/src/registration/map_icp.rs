//! Point-to-point ICP of a scan against a [`VoxelPointMap`], with the
//! adaptive correspondence threshold of KISS-ICP (Vizzo et al., RA-L 2023).

use kornia_algebra::{Vec3F64, SE3F64};
use nalgebra::{Matrix3, Matrix6, Vector3, Vector6};
use rayon::prelude::*;

use crate::voxel::VoxelPointMap;

/// Stopping rule of [`align_to_map`].
#[derive(Debug, Clone, Copy)]
pub struct MapIcpParams {
    /// Most Gauss-Newton steps.
    pub max_iterations: usize,
    /// Stop once the step's norm (`[υ; ω]`) drops below this.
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
    /// Gauss-Newton steps taken.
    pub iterations: usize,
    /// Correspondences in the last step.
    pub num_correspondences: usize,
    /// Robust-weighted `JᵀJ` of the last step, tangent order `[υ; ω]` (left
    /// perturbation, map frame). Its null space is the unobserved motion.
    pub information: [[f64; 6]; 6],
}

/// Upper triangle of JᵀWJ (21), JᵀWr (6), then count: one flat accumulator.
const ACC: usize = 28;
/// Tangent rows a planar solve keeps: x, y, yaw.
const PLANAR: [bool; 6] = [true, true, false, false, false, true];
/// Scan points per parallel task.
const CHUNK: usize = 256;

#[inline(always)]
fn accumulate(acc: &mut [f64; ACC], p: &[f64; 3], q: &[f64; 3], w: f64) {
    // r = p - q, J = [I, -[p]x] (left perturbation of the moved point p).
    let r = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
    // Rows of J: J_k = [e_k, -(e_k x ... )]: J row k for omega is (p x e_k).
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

fn unpack(acc: &[f64; ACC]) -> (Matrix6<f64>, Vector6<f64>) {
    let mut h = Matrix6::zeros();
    let mut n = 0;
    for a in 0..6 {
        for b in a..6 {
            h[(a, b)] = acc[n];
            h[(b, a)] = acc[n];
            n += 1;
        }
    }
    (h, Vector6::from_fn(|a, _| acc[21 + a]))
}

/// Aligns `scan` (scan frame) to `map` starting from `initial` (map-from-scan).
///
/// Each step moves the scan, pairs every point with its closest map point
/// within `max_distance` ([`VoxelPointMap::closest_within`]), weights the pair
/// with the Geman-McClure kernel `k² / (k + |r|²)²` of scale `kernel`, and
/// solves the 6×6 normal equations. Association and accumulation run in one
/// parallel pass; nothing per point is stored. The result does not depend on
/// the thread count.
pub fn align_to_map(
    scan: &[[f64; 3]],
    map: &VoxelPointMap,
    initial: &SE3F64,
    max_distance: f64,
    kernel: f64,
    params: &MapIcpParams,
) -> MapIcpResult {
    let mut pose = *initial;
    let mut out = MapIcpResult {
        pose,
        iterations: 0,
        num_correspondences: 0,
        information: [[0.0; 6]; 6],
    };
    if map.is_empty() || scan.is_empty() {
        return out;
    }
    let k2 = kernel * kernel;
    for it in 0..params.max_iterations {
        let r = pose.r.matrix();
        let t = pose.t;
        // Fixed chunks summed in order: bit-reproducible whatever the thread
        // count or work stealing.
        let parts: Vec<[f64; ACC]> = scan
            .par_chunks(CHUNK)
            .map(|chunk| {
                let mut acc = [0.0; ACC];
                for s in chunk {
                    let v = r * Vec3F64::from_array(*s) + t;
                    let p = [v.x, v.y, v.z];
                    if let Some((q, d2)) = map.closest_within(&p, max_distance) {
                        let w = k2 / ((kernel + d2) * (kernel + d2));
                        accumulate(&mut acc, &p, &q, w);
                    }
                }
                acc
            })
            .collect();
        let mut acc = [0.0; ACC];
        for part in &parts {
            for (a, b) in acc.iter_mut().zip(part) {
                *a += b;
            }
        }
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
        out.iterations = it + 1;
        out.num_correspondences = acc[27] as usize;
        out.information = std::array::from_fn(|a| std::array::from_fn(|b| h[(a, b)]));
        let dx = if params.planar {
            let ix = [0, 1, 5];
            let h3 = Matrix3::from_fn(|a, b| h[(ix[a], ix[b])]);
            let g3 = Vector3::from_fn(|a, _| -g[ix[a]]);
            let Some(d) = h3
                .cholesky()
                .map(|c| c.solve(&g3))
                .or_else(|| h3.lu().solve(&g3))
            else {
                break;
            };
            Vector6::new(d[0], d[1], 0.0, 0.0, 0.0, d[2])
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
        if dx.norm() < params.convergence {
            break;
        }
    }
    out.pose = pose;
    out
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

    /// Non-parallel surfaces sampled at random (a grid would let p2p slide by
    /// one grid step at zero cost); the scan is a subset of the map seen from
    /// `truth`, so `truth` is a zero-residual fixed point.
    #[test]
    fn recovers_a_known_pose() {
        let mut s = 7u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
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
        let stored = map.points();
        for (yaw, tx) in [(0.02, 0.1), (0.05, 0.3), (-0.08, -0.25)] {
            let truth = SE3F64::new(
                SO3F64::exp(Vec3F64::new(0.01, -0.01, yaw)),
                Vec3F64::new(tx, 0.3 * tx, 0.05),
            );
            let inv = truth.inverse();
            let scan: Vec<[f64; 3]> = stored
                .iter()
                .step_by(7)
                .map(|p| (inv * Vec3F64::from_array(*p)).to_array())
                .collect();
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
                u.length() < 1e-4 && w.length() < 1e-5,
                "yaw {yaw}: {u:?} {w:?} it {}",
                res.iterations
            );
            assert_eq!(res.num_correspondences, scan.len());
            // Bit-identical whatever the thread count.
            let on = |n: usize| {
                rayon::ThreadPoolBuilder::new()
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

    /// A 2D scan (z = 0) of non-parallel walls: planar mode recovers x, y and
    /// yaw, never leaves the plane, and its information has exact-zero rows
    /// and columns for z, roll and pitch.
    #[test]
    fn planar_recovers_a_2d_pose() {
        let mut s = 11u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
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
}
