//! Tests of [`gp3p`], [`ransac_gp3p`] and [`generalized_dlt`] on synthetic rigs.

use super::gp3p::{polish, residual_size, Pair};
use super::*;
use crate::pnp::epnp::solve_epnp;
use crate::pnp::p3p::solve_p3p_multi;
use crate::pnp::EPnPParams;
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32, SO3F64};
use rand::{rngs::ChaCha12Rng, RngExt, SeedableRng};
use std::f64::consts::PI;

const FX: f64 = 500.0;

fn unit(rng: &mut ChaCha12Rng) -> Vec3F64 {
    loop {
        let v = Vec3F64::new(
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
        );
        if (0.01..=1.0).contains(&v.length()) {
            return v.normalize();
        }
    }
}

fn rotation(rng: &mut ChaCha12Rng) -> Mat3F64 {
    SO3F64::exp(unit(rng) * rng.random_range(0.0..PI)).matrix()
}

/// A random world-to-rig pose.
fn random_pose(rng: &mut ChaCha12Rng) -> Pose3d {
    let translation = unit(rng) * rng.random_range(0.0..5.0);
    Pose3d::new(rotation(rng), translation)
}

/// `T_rig_camera` of `n` cameras turned anywhere, 5 to 50 cm from the rig origin.
fn random_rig(rng: &mut ChaCha12Rng, n: usize) -> Vec<Pose3d> {
    (0..n)
        .map(|_| {
            let centre = unit(rng) * rng.random_range(0.05..0.5);
            Pose3d::new(rotation(rng), centre)
        })
        .collect()
}

/// A camera-frame point in a 77° field of view, 1 to 10 m away.
fn point_in_view(rng: &mut ChaCha12Rng) -> Vec3F64 {
    let depth = rng.random_range(1.0..10.0);
    Vec3F64::new(
        rng.random_range(-0.8..0.8),
        rng.random_range(-0.8..0.8),
        1.0,
    ) * depth
}

/// The match of a point at `p_camera` in the camera `T_rig_camera` of a rig at `truth`.
fn observe(truth: &Pose3d, rig_from_camera: &Pose3d, p_camera: Vec3F64) -> RayMatch {
    RayMatch {
        ray: Ray {
            origin: rig_from_camera.translation,
            direction: rig_from_camera.rotation * p_camera.normalize(),
        },
        axis: rig_from_camera.rotation * Vec3F64::new(0.0, 0.0, 1.0),
        point_world: truth
            .inverse()
            .transform_point(&rig_from_camera.transform_point(&p_camera)),
        pixel_scale: FX,
    }
}

fn pose_error(a: &Pose3d, b: &Pose3d) -> (f64, f64) {
    let turn = SO3F64::from_matrix(&(a.rotation * b.rotation.transpose()))
        .log()
        .length();
    (turn, (a.translation - b.translation).length())
}

fn closest(poses: &[Pose3d], target: &Pose3d) -> (f64, f64) {
    poses
        .iter()
        .map(|p| pose_error(p, target))
        .min_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)))
        .unwrap_or((f64::INFINITY, f64::INFINITY))
}

/// Whether `pose` is a rotation with every world point on its ray, in front of
/// the origin: what every pose of [`gp3p`] must satisfy, consistent data or not.
fn puts_points_on_rays(pose: &Pose3d, matches: &[RayMatch; 3]) -> bool {
    let r = pose.rotation;
    let rotation = (r * r.transpose() - Mat3F64::IDENTITY)
        .to_cols_array()
        .iter()
        .all(|v| v.abs() < 1e-9)
        && (r.determinant() - 1.0).abs() < 1e-9;
    rotation
        && matches.iter().all(|m| {
            let p = pose.transform_point(&m.point_world) - m.ray.origin;
            let d = m.ray.direction.normalize();
            let along = p.dot(d);
            along > 0.0 && (p - d * along).length() <= 1e-6 * (1.0 + p.length())
        })
}

/// Noise-free triples over rigs of 2 to 4 cameras, each ray from a random
/// camera: one of the poses is the true one, every pose fits the three rays.
#[test]
fn gp3p_recovers_the_pose_on_random_rigs() {
    let mut rng = ChaCha12Rng::seed_from_u64(1477);
    let trials = 1000;
    let (mut found, mut max_turn, mut max_shift, mut most_poses) = (0, 0.0f64, 0.0f64, 0);
    let mut cross_camera = 0;
    for trial in 0..trials {
        let cameras = rng.random_range(2..=4);
        let rig = random_rig(&mut rng, cameras);
        let truth = random_pose(&mut rng);
        let cameras: [usize; 3] = std::array::from_fn(|_| rng.random_range(0..rig.len()));
        cross_camera += usize::from(cameras[0] != cameras[1] || cameras[0] != cameras[2]);
        let matches = cameras.map(|c| observe(&truth, &rig[c], point_in_view(&mut rng)));
        let poses = gp3p(&matches);
        assert!(
            poses.iter().all(|pose| puts_points_on_rays(pose, &matches)),
            "trial {trial}: {poses:?}"
        );
        let (turn, shift) = closest(&poses, &truth);
        found += usize::from(turn < 1e-9 && shift < 1e-9);
        max_turn = max_turn.max(turn);
        max_shift = max_shift.max(shift);
        most_poses = most_poses.max(poses.len());
    }
    println!(
        "gp3p random rigs: {found}/{trials} within 1e-9 ({cross_camera} across cameras), \
         max error {max_turn:.2e} rad, {max_shift:.2e} m, at most {most_poses} poses"
    );
    assert!(most_poses <= 8);
    assert!(
        max_turn < 1e-8 && max_shift < 1e-8,
        "{max_turn} rad, {max_shift} m"
    );
    assert!(found >= trials * 99 / 100, "{found} of {trials}");
}

/// Three rays of one off-centre camera: the poses are those of the lifted AP3P
/// and of P3P in the camera (both in `f32`, hence the tolerance). Near a double
/// root gP3P can also return the second of two solutions about 1e-6 apart,
/// which the `f32` solvers return as one.
#[test]
fn gp3p_agrees_with_p3p_on_one_camera() {
    let mut rng = ChaCha12Rng::seed_from_u64(3);
    let trials = 300;
    let (mut same_count, mut max_error) = (0, 0.0f64);
    for trial in 0..trials {
        let camera = random_rig(&mut rng, 1)[0];
        let truth = random_pose(&mut rng);
        let p_camera: [Vec3F64; 3] = std::array::from_fn(|_| point_in_view(&mut rng));
        let matches = p_camera.map(|p| observe(&truth, &camera, p));
        let ours = gp3p(&matches);
        let (turn, shift) = closest(&ours, &truth);
        assert!(
            turn < 1e-9 && shift < 1e-9,
            "trial {trial}: {turn} rad, {shift} m"
        );

        let world = matches.map(|m| m.point_world.as_vec3af32());
        let image = p_camera.map(|p| Vec2F32::new((p.x / p.z) as f32, (p.y / p.z) as f32));
        let p3p: Vec<Pose3d> = solve_p3p_multi(&world, &image, &Mat3AF32::IDENTITY)
            .unwrap()
            .iter()
            .map(|s| {
                let (r, t) = (Mat3F64::from(s.rotation), Vec3F64::from(s.translation));
                // Rig from camera after world to camera.
                Pose3d::new(
                    camera.rotation * r,
                    camera.rotation * t + camera.translation,
                )
            })
            .collect();
        for other in p3p.iter().chain(&ap3p_lifted(&matches)) {
            let (turn, shift) = closest(&ours, other);
            max_error = max_error.max(turn).max(shift);
            assert!(
                turn < 1e-3 && shift < 1e-3,
                "trial {trial}: {turn} rad, {shift} m"
            );
        }
        same_count += usize::from(ours.len() == p3p.len());
    }
    println!(
        "gp3p on one camera: as many poses as P3P in {same_count}/{trials}, \
         max distance to a P3P or lifted AP3P pose {max_error:.2e}"
    );
    assert!(same_count >= trials * 98 / 100, "{same_count} of {trials}");
}

/// Two rays of one camera and one of another, in millimetres instead of
/// metres: the result does not depend on units.
#[test]
fn gp3p_does_not_depend_on_units() {
    let mut rng = ChaCha12Rng::seed_from_u64(5);
    let rig = random_rig(&mut rng, 2);
    let truth = random_pose(&mut rng);
    let metres = [0, 0, 1].map(|c| observe(&truth, &rig[c], point_in_view(&mut rng)));
    let millimetres = metres.map(|mut m| {
        m.ray.origin *= 1000.0;
        m.point_world *= 1000.0;
        m
    });
    let truth_mm = Pose3d::new(truth.rotation, truth.translation * 1000.0);
    let (turn, shift) = closest(&gp3p(&millimetres), &truth_mm);
    assert!(turn < 1e-9 && shift < 1e-6, "{turn} rad, {shift} mm");
    // Points and origins in tiny units, and directions of any finite length.
    for scale in [1e-9, 1e-12, 1e-30] {
        let tiny = metres.map(|mut m| {
            m.ray.origin *= scale;
            m.point_world *= scale;
            m
        });
        let truth_tiny = Pose3d::new(truth.rotation, truth.translation * scale);
        let (turn, shift) = closest(&gp3p(&tiny), &truth_tiny);
        assert!(
            turn < 1e-9 && shift < 1e-9 * scale,
            "{scale}: {turn} rad, {shift}"
        );
    }
    for length in [1e-10, 1e-100, 1e10, 1e100] {
        let scaled = metres.map(|mut m| {
            m.ray.direction *= length;
            m
        });
        let (turn, shift) = closest(&gp3p(&scaled), &truth);
        assert!(
            turn < 1e-9 && shift < 1e-9,
            "{length}: {turn} rad, {shift} m"
        );
    }
}

/// Rays of the cameras of `rig`, the first `parallel` of them turned like camera 0
/// and looking along one direction.
fn parallel_rays(truth: &Pose3d, rig: &[Pose3d], parallel: usize) -> [RayMatch; 3] {
    std::array::from_fn(|c| {
        let p = Vec3F64::new(0.1, -0.2, 1.0) * (3.0 + c as f64);
        if c < parallel {
            observe(truth, &Pose3d::new(rig[0].rotation, rig[c].translation), p)
        } else {
            observe(truth, &rig[c], Vec3F64::new(0.3, 0.1, 1.0) * 4.0)
        }
    })
}

/// Degenerate or broken input gives no pose, or only poses that fit, never a
/// panic or a NaN.
#[test]
fn gp3p_degenerate_input_gives_no_pose() {
    let mut rng = ChaCha12Rng::seed_from_u64(7);
    let rig = random_rig(&mut rng, 3);
    let truth = random_pose(&mut rng);
    let good: [RayMatch; 3] =
        std::array::from_fn(|c| observe(&truth, &rig[c], point_in_view(&mut rng)));
    let edit = |k: usize, f: &dyn Fn(&mut RayMatch)| {
        let mut m = good;
        f(&mut m[k]);
        m
    };
    let collinear = edit(2, &|m| {
        m.point_world = good[0].point_world * 2.0 - good[1].point_world;
    });
    let coincident = edit(2, &|m| m.point_world = good[0].point_world);
    let cases = [
        ("collinear points", collinear),
        ("coincident points", coincident),
        ("one match three times", [good[0]; 3]),
        (
            "zero direction",
            edit(1, &|m| m.ray.direction = Vec3F64::ZERO),
        ),
        ("NaN point", edit(0, &|m| m.point_world.y = f64::NAN)),
        (
            "infinite origin",
            edit(2, &|m| m.ray.origin.x = f64::INFINITY),
        ),
        ("NaN direction", edit(1, &|m| m.ray.direction.z = f64::NAN)),
        ("overflowing point", edit(0, &|m| m.point_world.x = 1e300)),
        // Any shift along the rays keeps the points on them.
        ("three parallel rays", parallel_rays(&truth, &rig, 3)),
    ];
    for (label, matches) in cases {
        assert!(gp3p(&matches).is_empty(), "{label}");
    }
    // Two rays on one line, or two parallel rays, still fix the pose.
    let p = point_in_view(&mut rng);
    let same_ray = [
        observe(&truth, &rig[0], p),
        observe(&truth, &rig[0], p * 1.7),
        observe(&truth, &rig[1], point_in_view(&mut rng)),
    ];
    let two_parallel = parallel_rays(&truth, &rig, 2);
    for (label, matches) in [("same ray", same_ray), ("two parallel rays", two_parallel)] {
        let poses = gp3p(&matches);
        assert!(poses.iter().all(|pose| puts_points_on_rays(pose, &matches)));
        let (turn, shift) = closest(&poses, &truth);
        assert!(
            turn < 1e-8 && shift < 1e-8,
            "{label}: {turn} rad, {shift} m"
        );
    }
}

/// Unrelated rays and points: whatever comes back is a solution.
#[test]
fn gp3p_poses_on_random_input_are_solutions() {
    let mut rng = ChaCha12Rng::seed_from_u64(11);
    let mut poses = 0;
    for _ in 0..20_000 {
        let matches: [RayMatch; 3] = std::array::from_fn(|_| RayMatch {
            ray: Ray {
                origin: unit(&mut rng) * rng.random_range(0.0..1.0),
                direction: unit(&mut rng),
            },
            axis: Vec3F64::new(0.0, 0.0, 1.0),
            point_world: unit(&mut rng) * rng.random_range(0.0..5.0),
            pixel_scale: FX,
        });
        let found = gp3p(&matches);
        assert!(found.len() <= 8);
        assert!(
            found.iter().all(|pose| puts_points_on_rays(pose, &matches)),
            "{matches:?}: {found:?}"
        );
        poses += found.len();
    }
    println!("gp3p on random input: {poses} poses over 20000 triples, all solutions");
}

/// A sample of the standard normal distribution.
fn gaussian(rng: &mut ChaCha12Rng) -> f64 {
    let radius = (-2.0 * rng.random_range(f64::MIN_POSITIVE..1.0).ln()).sqrt();
    radius * rng.random_range(-PI..PI).cos()
}

/// `n` matches spread over the cameras of `rig`, `noise_px` of pixel noise on
/// the inliers; the outliers (every match `i` with `outlier(i)`) look in a
/// random direction at least 20 px off the truth.
fn rig_scene(
    rng: &mut ChaCha12Rng,
    rig: &[Pose3d],
    truth: &Pose3d,
    n: usize,
    noise_px: f64,
    outlier: impl Fn(usize) -> bool,
) -> Vec<RayMatch> {
    (0..n)
        .map(|i| {
            let camera = &rig[i % rig.len()];
            let p = point_in_view(rng);
            let mut m = observe(truth, camera, p);
            let observed = if outlier(i) {
                loop {
                    let q = point_in_view(rng);
                    let o = RayMatch {
                        ray: Ray {
                            direction: camera.rotation * q.normalize(),
                            ..m.ray
                        },
                        ..m
                    };
                    if ray_residual_sq(truth, &o) > 400.0 {
                        break q;
                    }
                }
            } else {
                let z = p.z;
                p + Vec3F64::new(gaussian(rng), gaussian(rng), 0.0) * (noise_px * z / FX)
            };
            m.ray.direction = camera.rotation * observed.normalize();
            m
        })
        .collect()
}

/// 200 matches over three cameras, 40 % outliers, 1 px noise: the pose and
/// the inliers come back on every seed.
#[test]
fn ransac_gp3p_finds_the_pose_among_outliers_and_noise() {
    let mut rng = ChaCha12Rng::seed_from_u64(13);
    let (mut worst_turn, mut worst_shift, mut worst_recall, mut false_inliers) =
        (0.0f64, 0.0f64, 1.0f64, 0);
    let seeds = 20;
    for seed in 0..seeds {
        let rig = random_rig(&mut rng, 3);
        let truth = random_pose(&mut rng);
        let outlier = |i: usize| i % 5 < 2;
        let matches = rig_scene(&mut rng, &rig, &truth, 200, 1.0, outlier);
        let result = ransac_gp3p(&matches, 4.0, 1000, seed).unwrap().unwrap();
        let (turn, shift) = pose_error(&result.pose_world_to_rig, &truth);
        worst_turn = worst_turn.max(turn);
        worst_shift = worst_shift.max(shift);
        let kept = (0..200)
            .filter(|&i| !outlier(i) && result.inliers[i])
            .count();
        worst_recall = worst_recall.min(kept as f64 / 120.0);
        false_inliers += (0..200)
            .filter(|&i| outlier(i) && result.inliers[i])
            .count();
    }
    println!(
        "ransac_gp3p, 200 matches, 40 % outliers, 1 px noise, {seeds} seeds: worst error \
         {:.3}° and {:.1} mm, worst inlier recall {:.1} %, {false_inliers} outliers kept",
        worst_turn.to_degrees(),
        worst_shift * 1e3,
        worst_recall * 100.0
    );
    assert!(worst_turn.to_degrees() < 0.5 && worst_shift < 0.05);
    assert!(worst_recall > 0.85);
    assert_eq!(false_inliers, 0);
}

/// Noise-free with half the matches wrong: the exact pose and inlier mask, the
/// same on every run with one seed.
#[test]
fn ransac_gp3p_is_exact_and_deterministic_without_noise() {
    let mut rng = ChaCha12Rng::seed_from_u64(17);
    let rig = random_rig(&mut rng, 4);
    let truth = random_pose(&mut rng);
    let matches = rig_scene(&mut rng, &rig, &truth, 60, 0.0, |i| i % 2 == 1);
    let result = ransac_gp3p(&matches, 1.0, 1000, 5).unwrap().unwrap();
    let (turn, shift) = pose_error(&result.pose_world_to_rig, &truth);
    assert!(turn < 1e-9 && shift < 1e-9, "{turn} rad, {shift} m");
    for (i, &inlier) in result.inliers.iter().enumerate() {
        assert_eq!(inlier, i % 2 == 0, "match {i}");
    }
    let again = ransac_gp3p(&matches, 1.0, 1000, 5).unwrap().unwrap();
    assert_eq!(again.inliers, result.inliers);
    assert_eq!(
        again.pose_world_to_rig.translation,
        result.pose_world_to_rig.translation
    );
}

#[test]
fn ransac_gp3p_rejects_bad_arguments() {
    let mut rng = ChaCha12Rng::seed_from_u64(19);
    let rig = random_rig(&mut rng, 2);
    let truth = random_pose(&mut rng);
    let matches = rig_scene(&mut rng, &rig, &truth, 6, 0.0, |_| false);
    for threshold in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(
            matches!(
                ransac_gp3p(&matches, threshold, 10, 0),
                Err(PnPError::InvalidInput(_))
            ),
            "{threshold}"
        );
    }
    assert!(matches!(
        ransac_gp3p(&matches[..2], 1.0, 10, 0),
        Err(PnPError::InsufficientCorrespondences {
            required: 3,
            actual: 2
        })
    ));
    assert!(ransac_gp3p(&matches, 1.0, 0, 0).unwrap().is_none());
}

/// A fixed triple over three cameras of a rig, and the three poses with every
/// point in front of its ray that an independent implementation of generalized
/// P3P returns for it (its fourth real solution puts a point behind its ray).
#[test]
fn gp3p_matches_reference_poses() {
    let origins = [
        Vec3F64::new(0.0639263292699825, 0.14638566710841516, 0.02835156589171844),
        Vec3F64::new(
            0.16035835063904316,
            0.05199308851209292,
            -0.31237525378225744,
        ),
        Vec3F64::new(
            -0.17774996401861912,
            0.07969380774874142,
            -0.12181212824244948,
        ),
    ];
    let directions = [
        Vec3F64::new(
            -0.009124687866274121,
            0.4842371055768849,
            0.8748892305051331,
        ),
        Vec3F64::new(-0.3102495047508474, 0.03090013205997821, 0.9501528438312069),
        Vec3F64::new(-0.4654407053906931, -0.5037869724246572, 0.7277112313140506),
    ];
    let world = [
        Vec3F64::new(-0.6439808655437005, -2.9368788732085958, -0.600041541191418),
        Vec3F64::new(-0.7516035198194719, -3.170226500623658, 2.1995253511776913),
        Vec3F64::new(-0.4384312420335198, -0.466199525727503, 3.65982804041259),
    ];
    // Rotation rows, then translation.
    let reference: [([f64; 9], [f64; 3]); 3] = [
        (
            [
                -0.785245991025294,
                0.2349002632729179,
                -0.5728966747093391,
                0.45550864038505745,
                -0.4075632429437306,
                -0.7914569359957285,
                -0.4194050692507911,
                -0.88244777143778,
                0.213038303061293,
            ],
            [-0.1379650613781341, 1.0137194090539041, 1.35214182538213],
        ),
        (
            [
                -0.8225557363427445,
                0.014492529063926396,
                -0.5684998040553548,
                0.38514888102245104,
                -0.7213052388274395,
                -0.575655358602041,
                -0.41840458895284527,
                -0.692465680767951,
                0.587731980499427,
            ],
            [-0.793606157343512, -0.5165064015918654, 0.8835337962759744],
        ),
        (
            [
                0.7740470552098565,
                -0.5911055409208262,
                -0.2268157750546615,
                -0.5049760679511485,
                -0.3603002400334079,
                -0.7843359661704069,
                0.3819035573512592,
                0.7216494831457761,
                -0.5773834915875993,
            ],
            [-1.348037948366928, 0.32660920529293125, 5.722517654790076],
        ),
    ];
    let matches: [RayMatch; 3] = std::array::from_fn(|i| RayMatch {
        ray: Ray {
            origin: origins[i],
            direction: directions[i],
        },
        axis: directions[i],
        point_world: world[i],
        pixel_scale: FX,
    });
    let poses = gp3p(&matches);
    assert_eq!(poses.len(), 3, "{poses:?}");
    for (rows, t) in reference {
        let target = Pose3d::new(Mat3F64::from_rows_array(&rows), Vec3F64::from_array(t));
        // The third reference pose is itself 1.4e-9 m off its rays (ours 1e-15 m).
        let (turn, shift) = closest(&poses, &target);
        assert!(turn < 1e-8 && shift < 1e-8, "{turn} rad, {shift} m");
    }
}

/// Two triples of one camera whose true first depth is a near-double root of
/// the octic: rounding hides its sign change, so it is found from the critical
/// point between the two roots.
#[test]
fn gp3p_finds_a_near_double_root() {
    let v = Vec3F64::new;
    let cases = [
        (
            [
                v(0.7127954984596861, 0.5941585605097728, -0.37269046452594184),
                v(
                    -0.6608002703184697,
                    0.7470124670972026,
                    -0.07290663034586355,
                ),
                v(0.2350863248312099, 0.2982414776222543, 0.925087261237041),
            ],
            v(
                -0.01620546061676765,
                -0.6364359527135757,
                -0.34617390486052135,
            ),
            v(
                -0.0114597861893732,
                0.015550829162047775,
                0.003825682180281445,
            ),
            [
                v(0.6375096475907538, 0.11436190963412818, 0.761907345320642),
                v(0.5532059792407322, 0.3225480046391751, 0.768066357312693),
                v(0.5774753525090185, 0.25169671525640536, 0.7766408312558131),
            ],
            [
                v(1.2455761547690416, -1.1590621478050909, 4.192465323736883),
                v(1.48838897953359, -0.28163971029893875, 4.3577142661661545),
                v(1.3749658159816667, -0.5679522057632947, 4.331380882736774),
            ],
        ),
        (
            [
                v(0.1651878776613529, 0.3437333655064254, -0.9244243281693552),
                v(
                    -0.7533324128999663,
                    -0.5609804730869361,
                    -0.34320720343470523,
                ),
                v(-0.636555764052178, 0.7530924792167178, 0.1662783118724892),
            ],
            v(
                -0.4773215023619065,
                -0.036496470048755884,
                -0.5506534792003447,
            ),
            v(
                -0.0003896034129973253,
                0.0005934665659805507,
                -0.0008143251364312661,
            ),
            [
                v(
                    -0.5149722372614872,
                    -0.023182491933231127,
                    0.8568933229508003,
                ),
                v(-0.33892302569391664, 0.1277492560186002, 0.9321004829100643),
                v(
                    -0.43708234889925246,
                    0.04889786497315008,
                    0.8980913200124917,
                ),
            ],
            [
                v(-4.012586984200178, -0.13471188049740057, 1.6553141543359569),
                v(-3.9437166815288127, -1.118787188567317, 1.7006424928138826),
                v(-3.977125727991937, -0.5945086404568556, 1.6827077710488736),
            ],
        ),
    ];
    for (k, ([c0, c1, c2], t, origin, directions, world)) in cases.into_iter().enumerate() {
        let truth = Pose3d::new(Mat3F64::from_cols(c0, c1, c2), t);
        let matches: [RayMatch; 3] = std::array::from_fn(|i| RayMatch {
            ray: Ray {
                origin,
                direction: directions[i],
            },
            axis: directions[i],
            point_world: world[i],
            pixel_scale: FX,
        });
        let poses = gp3p(&matches);
        assert!(poses.iter().all(|pose| puts_points_on_rays(pose, &matches)));
        let (turn, shift) = closest(&poses, &truth);
        println!("near-double root case {k}: {turn:.1e} rad, {shift:.1e} m");
        assert!(
            turn < 1e-5 && shift < 1e-5,
            "case {k}: {turn} rad, {shift} m"
        );
    }
}

/// Every positive solution that Newton's method finds on the three distance
/// quadrics from many starts, over rigs with baselines up to 3 m, is a pose of
/// [`gp3p`].
#[test]
fn gp3p_returns_every_solution() {
    let mut rng = ChaCha12Rng::seed_from_u64(23);
    let (mut solutions, mut poses) = (0, 0);
    for trial in 0..60 {
        let mut rig = random_rig(&mut rng, 3);
        if trial % 2 == 1 {
            for camera in &mut rig {
                camera.translation = unit(&mut rng) * rng.random_range(0.5..3.0);
            }
        }
        let truth = random_pose(&mut rng);
        let matches: [RayMatch; 3] =
            std::array::from_fn(|c| observe(&truth, &rig[c], point_in_view(&mut rng)));
        let (o, d, x) = (
            matches.map(|m| m.ray.origin),
            matches.map(|m| m.ray.direction),
            matches.map(|m| m.point_world),
        );
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let residual = |l: [f64; 3]| {
            pairs.map(|(i, j)| {
                let gap = o[i] + d[i] * l[i] - o[j] - d[j] * l[j];
                gap.dot(gap) - (x[i] - x[j]).dot(x[i] - x[j])
            })
        };
        let mut found: Vec<[f64; 3]> = Vec::new();
        for _ in 0..150 {
            let mut l: [f64; 3] = std::array::from_fn(|_| rng.random_range(0.1..15.0));
            for _ in 0..60 {
                let r = residual(l);
                let mut rows = [Vec3F64::ZERO; 3];
                for (row, &(i, j)) in rows.iter_mut().zip(&pairs) {
                    let gap = o[i] + d[i] * l[i] - o[j] - d[j] * l[j];
                    let mut g = [0.0; 3];
                    g[i] = 2.0 * gap.dot(d[i]);
                    g[j] = -2.0 * gap.dot(d[j]);
                    *row = Vec3F64::from_array(g);
                }
                let jacobian = Mat3F64::from_cols(rows[0], rows[1], rows[2]).transpose();
                if jacobian.determinant().abs() < 1e-12 {
                    break;
                }
                let step = jacobian.inverse() * Vec3F64::from_array(r);
                l = [l[0] - step.x, l[1] - step.y, l[2] - step.z];
            }
            let converged = residual(l).iter().all(|v| v.abs() < 1e-10);
            let new = !found
                .iter()
                .any(|s| (0..3).all(|k| (s[k] - l[k]).abs() < 1e-6 * (1.0 + l[k])));
            if converged && l.iter().all(|&v| v > 0.0) && new {
                found.push(l);
            }
        }
        let ours = gp3p(&matches);
        let depths: Vec<[f64; 3]> = ours
            .iter()
            .map(|pose| std::array::from_fn(|k| (pose.transform_point(&x[k]) - o[k]).dot(d[k])))
            .collect();
        for s in &found {
            assert!(
                depths
                    .iter()
                    .any(|g| (0..3).all(|k| (g[k] - s[k]).abs() < 1e-6 * (1.0 + s[k]))),
                "trial {trial}: depths {s:?} missing from {depths:?}"
            );
        }
        solutions += found.len();
        poses += ours.len();
    }
    println!("gp3p completeness: {solutions} multi-start solutions, all among {poses} poses");
}

/// Depths that are NaN, infinite or too large to square are no solution, even
/// though `f64::max` folds their NaN residuals away.
#[test]
fn polish_rejects_depths_that_are_not_finite() {
    let o = [
        Vec3F64::ZERO,
        Vec3F64::new(0.1, 0.0, 0.0),
        Vec3F64::new(0.0, 0.1, 0.0),
    ];
    let d = [Vec3F64::new(0.0, 0.0, 1.0); 3];
    let x = [0, 1, 2].map(|i| o[i] + d[i] * (2.0 + i as f64));
    let pairs = [(0, 1), (0, 2), (1, 2)].map(|(i, j)| Pair::new(&o, &d, &x, i, j));
    assert_eq!(polish([2.0, 3.0, 4.0], &pairs, 4), Some([2.0, 3.0, 4.0]));
    for start in [
        [1e200; 3],
        [1e160, 1e160, 1.0],
        [f64::INFINITY, 3.0, 4.0],
        [f64::NAN, 3.0, 4.0],
    ] {
        assert_eq!(polish(start, &pairs, 40), None, "{start:?}");
    }
}

/// A residual that is NaN or infinite has infinite size: `f64::max` alone
/// would fold NaN to the other residuals' size and let a NaN iterate pass.
#[test]
fn residual_size_counts_non_finite_residuals_as_infinite() {
    assert_eq!(residual_size([1.0, -3.0, 2.0]), 3.0);
    assert_eq!(residual_size([0.0; 3]), 0.0);
    for r in [
        [f64::NAN, 0.0, 0.0],
        [0.0, 1.0, f64::NAN],
        [f64::INFINITY, 0.0, 0.0],
        [0.0, f64::NEG_INFINITY, 1.0],
    ] {
        assert_eq!(residual_size(r), f64::INFINITY, "{r:?}");
    }
}

/// The rotation and translation error of [`generalized_dlt`] on each of
/// `trials` scenes of `n` matches over three random cameras with `noise_px`
/// of pixel noise, `f64::INFINITY` where it returns `None`.
fn dlt_errors(rng: &mut ChaCha12Rng, n: usize, noise_px: f64, trials: usize) -> Vec<(f64, f64)> {
    (0..trials)
        .map(|_| {
            let rig = random_rig(rng, 3);
            let truth = random_pose(rng);
            let matches = rig_scene(rng, &rig, &truth, n, noise_px, |_| false);
            generalized_dlt(&matches).map_or((f64::INFINITY, f64::INFINITY), |pose| {
                pose_error(&pose, &truth)
            })
        })
        .collect()
}

/// The `p` quantile of the larger of each pair, `p` in `[0, 1]`.
fn quantile(errors: &[(f64, f64)], p: f64) -> f64 {
    let mut worst: Vec<f64> = errors
        .iter()
        .map(|&(turn, shift)| turn.max(shift))
        .collect();
    worst.sort_by(f64::total_cmp);
    worst[((worst.len() - 1) as f64 * p).round() as usize]
}

/// Noise-free rays over three cameras: the exact pose from 50 rays on every
/// scene, and from the minimal 6 on all but rare near-degenerate ones. Over
/// 2000 scenes 6 rays gave a median error of 3e-13, 99 % within 2e-9, the
/// worst 1.3e-6, and 2 ill-conditioned scenes refused; 50 rays at most 2e-14.
#[test]
fn generalized_dlt_recovers_the_pose_on_three_cameras() {
    let mut rng = ChaCha12Rng::seed_from_u64(1477);
    let six = dlt_errors(&mut rng, 6, 0.0, 500);
    let (median, p98, refused) = (
        quantile(&six, 0.5),
        quantile(&six, 0.98),
        six.iter().filter(|e| e.0.is_infinite()).count(),
    );
    println!("generalized_dlt, 6 rays: median {median:.1e}, 98 % {p98:.1e}, {refused} refused");
    assert!(median < 1e-11 && p98 < 1e-8, "{median}, {p98}");
    assert!(refused <= 5, "{refused} of 500 refused");
    let fifty = dlt_errors(&mut rng, 50, 0.0, 500);
    let worst = quantile(&fifty, 1.0);
    println!("generalized_dlt, 50 rays: worst {worst:.1e}");
    assert!(worst < 1e-12, "{worst}");
}

#[test]
fn generalized_dlt_needs_six_matches() {
    let mut rng = ChaCha12Rng::seed_from_u64(2);
    let rig = random_rig(&mut rng, 3);
    let truth = random_pose(&mut rng);
    let matches = rig_scene(&mut rng, &rig, &truth, 6, 0.0, |_| false);
    for n in 0..6 {
        assert!(generalized_dlt(&matches[..n]).is_none(), "{n} matches");
    }
    let (turn, shift) = pose_error(&generalized_dlt(&matches).unwrap(), &truth);
    assert!(turn < 1e-9 && shift < 1e-9, "{turn} rad, {shift} m");
}

/// Central rays, whose lines all pass through one point, are solved as the
/// central DLT: one camera at the rig origin or off it, rays whose origins
/// slide along the lines, and origins that differ by rounding alone. A rig
/// whose cameras are 1 µm apart is solved as a rig.
#[test]
fn generalized_dlt_solves_central_rays() {
    let mut rng = ChaCha12Rng::seed_from_u64(3);
    let (mut worst_six, mut worst_twenty) = (0.0f64, 0.0f64);
    for trial in 0..300 {
        let off_centre = random_rig(&mut rng, 1)[0];
        let at_origin = Pose3d::new(off_centre.rotation, Vec3F64::ZERO);
        let truth = random_pose(&mut rng);
        for n in [6, 20] {
            for camera in [at_origin, off_centre] {
                let matches = rig_scene(&mut rng, &[camera], &truth, n, 0.0, |_| false);
                let slid: Vec<RayMatch> = matches
                    .iter()
                    .map(|m| {
                        let mut m = *m;
                        m.ray.origin += m.ray.direction * rng.random_range(-3.0..3.0);
                        m
                    })
                    .collect();
                let rounded: Vec<RayMatch> = matches
                    .iter()
                    .map(|m| {
                        let mut m = *m;
                        m.ray.origin += unit(&mut rng) * 1e-15;
                        m
                    })
                    .collect();
                for (label, matches) in [
                    ("one origin", &matches),
                    ("slid", &slid),
                    ("rounded", &rounded),
                ] {
                    let Some(pose) = generalized_dlt(matches) else {
                        // Only a minimal set can be ill-conditioned enough to be refused.
                        assert_eq!(n, 6, "trial {trial}, {label}");
                        continue;
                    };
                    let (turn, shift) = pose_error(&pose, &truth);
                    let worst = if n == 6 {
                        &mut worst_six
                    } else {
                        &mut worst_twenty
                    };
                    *worst = worst.max(turn).max(shift);
                }
            }
        }
    }
    println!("generalized_dlt, central rays: worst {worst_six:.1e} (6), {worst_twenty:.1e} (20)");
    assert!(
        worst_six < 1e-6 && worst_twenty < 1e-12,
        "{worst_six}, {worst_twenty}"
    );

    let mut rig = random_rig(&mut rng, 3);
    for camera in &mut rig {
        camera.translation = camera.translation.normalize() * 1e-6;
    }
    let truth = random_pose(&mut rng);
    let matches = rig_scene(&mut rng, &rig, &truth, 20, 0.0, |_| false);
    let (turn, shift) = pose_error(&generalized_dlt(&matches).unwrap(), &truth);
    assert!(turn < 1e-12 && shift < 1e-12, "{turn} rad, {shift} m");
}

/// 1 px of noise on 50 rays over three cameras, points 1 to 10 m away. Over
/// 2000 scenes the worst error was 0.17° and 21 mm (99 % within 0.11° and
/// 11 mm); with 200 rays 0.063° and 8.7 mm.
#[test]
fn generalized_dlt_error_under_noise_is_bounded() {
    let mut rng = ChaCha12Rng::seed_from_u64(31);
    let errors = dlt_errors(&mut rng, 50, 1.0, 500);
    let worst_turn = errors.iter().fold(0.0f64, |m, e| m.max(e.0));
    let worst_shift = errors.iter().fold(0.0f64, |m, e| m.max(e.1));
    println!(
        "generalized_dlt, 50 rays, 1 px: worst {:.3}° and {:.1} mm over 500 scenes",
        worst_turn.to_degrees(),
        worst_shift * 1e3
    );
    assert!(worst_turn.to_degrees() < 0.25 && worst_shift < 0.03);
}

/// Moving the world frame by a rigid motion, or changing units, moves the
/// pose with it; direction lengths from 1e-150 to 1e150 do not matter, and
/// one whose square overflows gives no pose.
#[test]
fn generalized_dlt_does_not_depend_on_the_world_frame_or_units() {
    let mut rng = ChaCha12Rng::seed_from_u64(32);
    for trial in 0..200 {
        let rig = random_rig(&mut rng, 3);
        let truth = random_pose(&mut rng);
        let matches = rig_scene(&mut rng, &rig, &truth, 30, 1.0, |_| false);
        let pose = generalized_dlt(&matches).unwrap();
        let world_from_other = Pose3d::new(
            rotation(&mut rng),
            unit(&mut rng) * rng.random_range(0.0..100.0),
        );
        let other: Vec<RayMatch> = matches
            .iter()
            .map(|m| RayMatch {
                point_world: world_from_other.inverse().transform_point(&m.point_world),
                ..*m
            })
            .collect();
        let (turn, shift) = pose_error(
            &generalized_dlt(&other).unwrap(),
            &pose.compose(&world_from_other),
        );
        assert!(
            turn < 1e-12 && shift < 1e-10,
            "trial {trial}: {turn} rad, {shift} m"
        );

        let scale = [1e-9, 1e3, 1e9][trial % 3];
        let length = [1e-150, 1e-100, 7.0, 1e100, 1e150][trial % 5];
        let rescaled: Vec<RayMatch> = matches
            .iter()
            .map(|m| {
                let mut m = *m;
                m.ray.origin *= scale;
                m.ray.direction *= length;
                m.point_world *= scale;
                m
            })
            .collect();
        let (turn, shift) = pose_error(
            &generalized_dlt(&rescaled).unwrap(),
            &Pose3d::new(pose.rotation, pose.translation * scale),
        );
        assert!(
            turn < 1e-12 && shift < 1e-12 * scale,
            "trial {trial}: {turn} rad, {shift}"
        );

        // A direction whose squared length overflows is refused, not dropped.
        let mut overflowing = matches.clone();
        overflowing[trial % 30].ray.direction *= 1e155;
        assert!(generalized_dlt(&overflowing).is_none(), "trial {trial}");
    }
}

/// Every pose is finite and rigid, on noisy rig scenes and on unrelated rays and points.
#[test]
fn generalized_dlt_poses_are_finite_and_rigid() {
    let mut rng = ChaCha12Rng::seed_from_u64(33);
    let mut poses = 0;
    for trial in 0..4000 {
        let matches = if trial % 2 == 0 {
            let rig = random_rig(&mut rng, 3);
            let truth = random_pose(&mut rng);
            let n = rng.random_range(6..40);
            rig_scene(&mut rng, &rig, &truth, n, 5.0, |i| i % 4 == 0)
        } else {
            (0..rng.random_range(6..40))
                .map(|_| RayMatch {
                    ray: Ray {
                        origin: unit(&mut rng) * rng.random_range(0.0..1.0),
                        direction: unit(&mut rng),
                    },
                    axis: Vec3F64::new(0.0, 0.0, 1.0),
                    point_world: unit(&mut rng) * rng.random_range(0.0..10.0),
                    pixel_scale: FX,
                })
                .collect()
        };
        let Some(pose) = generalized_dlt(&matches) else {
            continue;
        };
        poses += 1;
        assert!(
            pose.rotation_defect() < 1e-12
                && (pose.rotation.determinant() - 1.0).abs() < 1e-12
                && pose.translation.to_array().iter().all(|v| v.is_finite()),
            "trial {trial}: {pose:?}"
        );
    }
    println!("generalized_dlt: {poses} of 4000 scenes gave a pose, all rigid");
    assert!(poses > 2000);
}

/// Degenerate or broken input gives no pose, never a panic or a NaN.
#[test]
fn generalized_dlt_degenerate_input_gives_no_pose() {
    let mut rng = ChaCha12Rng::seed_from_u64(34);
    let rig = random_rig(&mut rng, 3);
    let truth = random_pose(&mut rng);
    let good = rig_scene(&mut rng, &rig, &truth, 12, 0.0, |_| false);
    assert!(generalized_dlt(&good).is_some());
    let edit = |f: &dyn Fn(usize, &mut RayMatch)| -> Vec<RayMatch> {
        let mut matches = good.clone();
        for (i, m) in matches.iter_mut().enumerate() {
            f(i, m);
        }
        matches
    };
    // Points moved onto a plane or a line, each seen along its new ray.
    let reseen = |project: &dyn Fn(Vec3F64) -> Vec3F64| {
        edit(&|_, m| {
            m.point_world = project(m.point_world);
            let seen = truth.transform_point(&m.point_world) - m.ray.origin;
            m.ray.direction = seen.normalize();
        })
    };
    let normal = unit(&mut rng);
    let anchor = good[0].point_world;
    let coplanar = reseen(&|p| p - normal * (p - anchor).dot(normal));
    let collinear = reseen(&|p| anchor + normal * (p - anchor).dot(normal));
    let central_coplanar: Vec<RayMatch> = coplanar
        .iter()
        .map(|m| {
            let mut m = *m;
            let seen = truth.transform_point(&m.point_world);
            m.ray = Ray {
                origin: Vec3F64::ZERO,
                direction: seen.normalize(),
            };
            m
        })
        .collect();
    let parallel = edit(&|i, m| {
        m.ray.direction = normal;
        m.point_world = truth
            .inverse()
            .transform_point(&(m.ray.origin + normal * (2.0 + i as f64)));
    });
    let cases = [
        ("coplanar points", coplanar),
        ("coplanar points, one camera", central_coplanar),
        ("collinear points", collinear),
        ("parallel rays", parallel),
        // Ten equations for the pose's eleven or twelve: caught by the rank test.
        (
            "five rays, one seen twice",
            [&good[..5], &good[..1]].concat(),
        ),
        ("coincident points", edit(&|_, m| m.point_world = anchor)),
        (
            "zero direction",
            edit(&|i, m| {
                if i == 3 {
                    m.ray.direction = Vec3F64::ZERO
                }
            }),
        ),
        (
            "NaN point",
            edit(&|i, m| {
                if i == 0 {
                    m.point_world.y = f64::NAN
                }
            }),
        ),
        (
            "infinite origin",
            edit(&|i, m| {
                if i == 2 {
                    m.ray.origin.x = f64::INFINITY
                }
            }),
        ),
        (
            "NaN direction",
            edit(&|i, m| {
                if i == 1 {
                    m.ray.direction.z = f64::NAN
                }
            }),
        ),
        (
            "overflowing point",
            edit(&|i, m| {
                if i == 0 {
                    m.point_world.x = 1e300
                }
            }),
        ),
        // The same lines, but every point behind its ray.
        (
            "reversed rays",
            edit(&|_, m| m.ray.direction = -m.ray.direction),
        ),
    ];
    for (label, matches) in cases {
        assert!(generalized_dlt(&matches).is_none(), "{label}");
    }
}

/// EPnP of the same observations, as pixels of the camera, lifted to the rig.
fn epnp_on_rig(matches: &[RayMatch], camera: &Pose3d) -> Pose3d {
    let k = Mat3AF32::from_cols_array(&[FX as f32, 0.0, 0.0, 0.0, FX as f32, 0.0, 0.0, 0.0, 1.0]);
    let world: Vec<Vec3AF32> = matches
        .iter()
        .map(|m| m.point_world.as_vec3af32())
        .collect();
    let image: Vec<Vec2F32> = matches
        .iter()
        .map(|m| {
            let b = camera.rotation.transpose() * m.ray.direction;
            Vec2F32::new((FX * b.x / b.z) as f32, (FX * b.y / b.z) as f32)
        })
        .collect();
    let fit = solve_epnp(&world, &image, &k, None, &EPnPParams::default()).unwrap();
    camera.compose(&Pose3d::new(
        Mat3F64::from(fit.rotation),
        Vec3F64::from(fit.translation),
    ))
}

/// The rays of one off-centre camera against EPnP on the same observations:
/// the two agree where both apply. Over 500 scenes, noise-free with 20 rays
/// they were at most 7e-7 rad and 5.1e-6 m apart (EPnP's `f32`; the DLT was
/// within 6e-15 rad of the truth); with 1 px on 50 rays at most 0.39° and
/// 83 mm apart, 0.05° at the median, about the size of each one's own error.
#[test]
fn generalized_dlt_agrees_with_epnp_on_one_camera() {
    let mut rng = ChaCha12Rng::seed_from_u64(35);
    for (noise_px, n, max_turn, max_shift, max_median_turn) in [
        (0.0, 20, 1e-5, 2e-5, 1e-5),
        (1.0, 50, 0.6f64.to_radians(), 0.125, 0.1f64.to_radians()),
    ] {
        let mut apart: Vec<(f64, f64)> = (0..500)
            .map(|_| {
                let camera = random_rig(&mut rng, 1)[0];
                let truth = random_pose(&mut rng);
                let matches = rig_scene(&mut rng, &[camera], &truth, n, noise_px, |_| false);
                pose_error(
                    &generalized_dlt(&matches).unwrap(),
                    &epnp_on_rig(&matches, &camera),
                )
            })
            .collect();
        apart.sort_by(|a, b| a.0.total_cmp(&b.0));
        let worst_turn = apart[apart.len() - 1].0;
        let worst_shift = apart.iter().fold(0.0f64, |m, e| m.max(e.1));
        let median_turn = apart[apart.len() / 2].0;
        println!(
            "generalized_dlt against EPnP, {n} rays, {noise_px} px: at most {worst_turn:.2e} rad \
             and {worst_shift:.2e} m apart, median {median_turn:.2e} rad"
        );
        assert!(
            worst_turn < max_turn && worst_shift < max_shift && median_turn < max_median_turn,
            "{noise_px} px: {worst_turn} rad, {worst_shift} m, median {median_turn} rad"
        );
    }
}

/// The solve sees lines: sliding the origins back along their rays, all by
/// 3e5 spreads or each by its own amount up to that, gives the pose of the
/// unslid rays, on three cameras and on one. Over 300 noisy scenes each the
/// poses were at most 2e-10 apart, the rounding of lines whose origins sit
/// that far away. Sliding origins past the points turns the rays around.
#[test]
fn generalized_dlt_depends_only_on_the_lines() {
    const SLIDE: f64 = 3e5;
    let mut rng = ChaCha12Rng::seed_from_u64(36);
    let mut worst = 0.0f64;
    for cameras in [3, 1] {
        for trial in 0..300 {
            let rig = random_rig(&mut rng, cameras);
            let truth = random_pose(&mut rng);
            let matches = rig_scene(&mut rng, &rig, &truth, 30, 1.0, |_| false);
            let size = crate::ba_affine::centroid_and_rms(matches.iter().map(|m| m.point_world)).1;
            let pose = generalized_dlt(&matches).unwrap();
            let slide_by = |slide: &mut dyn FnMut() -> f64| -> Vec<RayMatch> {
                matches
                    .iter()
                    .map(|m| {
                        let mut m = *m;
                        m.ray.origin += m.ray.direction.normalize() * (slide() * size);
                        m
                    })
                    .collect()
            };
            for slid in [
                slide_by(&mut || -SLIDE),
                slide_by(&mut || -SLIDE * rng.random_range(0.0..1.0)),
            ] {
                let (turn, shift) = pose_error(&generalized_dlt(&slid).unwrap(), &pose);
                assert!(
                    turn < 1e-9 && shift < 1e-9,
                    "{cameras} cameras, trial {trial}: {turn} rad, {shift} m"
                );
                worst = worst.max(turn).max(shift);
            }
            let past = slide_by(&mut || 2.0 * SLIDE);
            assert!(
                generalized_dlt(&past).is_none(),
                "{cameras} cameras, trial {trial}"
            );
        }
    }
    println!(
        "generalized_dlt with origins slid up to {SLIDE:e} spreads: at most {worst:.1e} apart"
    );
}
