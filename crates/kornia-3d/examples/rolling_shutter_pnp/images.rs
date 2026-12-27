//! Matches of a recording made from its images: a map from the global-shutter
//! camera and its reference poses, matched with features of the rolling-shutter
//! camera.

use crate::data::{Frame, GyroTrack, Recording, LINE_DELAY, MIDDLE_ROW};
use kornia_3d::camera::FisheyeCamera;
use kornia_3d::pose::{triangulate_matched_points, Pose3d, TriangulationConfig};
use kornia_3d::rolling_shutter::Readout;
use kornia_algebra::{Mat3F64, Vec2F64, Vec3AF32, Vec3F64, SE3F64, SO3F64};
use kornia_image::Image;
use kornia_imgproc::features::{
    l2_sq, sift_detect_and_compute, sift_match_descriptors, FirstOctave, SiftConfig, SiftFeatures,
    SiftWorkspace, DESCR_LEN,
};
use kornia_imgproc::normalize::normalize_min_max;
use kornia_io::png::read_image_png_mono16;
use std::collections::hash_map::{Entry, HashMap};
use std::error::Error;
use std::path::{Path, PathBuf};

/// The global-shutter camera (`cam0`).
const GLOBAL: FisheyeCamera = FisheyeCamera {
    fx: 743.4286936207343,
    fy: 743.5545205462922,
    cx: 618.7186883884866,
    cy: 506.7275058699658,
    k1: 0.023584346301328347,
    k2: -0.006764098468377487,
    k3: 0.010259071387776937,
    k4: -0.0037561745737771414,
};
/// Rows of the rotation and the translation from the IMU to each camera.
const GLOBAL_FROM_IMU: [[f64; 4]; 3] = [
    [
        -0.00596386151962109,
        -0.9999548067377452,
        0.0074038393994521196,
        0.05250867995679271,
    ],
    [
        -0.9999628101053462,
        0.006009708608102947,
        0.006185613038727172,
        0.0077584026106338085,
    ],
    [
        -0.006229828408066805,
        -0.007366673911867888,
        -0.999953459593736,
        -0.04241050920541196,
    ],
];
const ROLLING_FROM_IMU: [[f64; 4]; 3] = [
    [
        -0.0027687291789002095,
        -0.9999872674970001,
        0.004218884048773266,
        -0.05688384754602901,
    ],
    [
        -0.9999356528558058,
        0.002814949729190873,
        0.010989367855138411,
        0.007618902284014501,
    ],
    [
        -0.011001103879489809,
        -0.004188185992194848,
        -0.9999307150055582,
        -0.042436390295094266,
    ],
];

/// Every how many images of the global-shutter camera the map takes one, and
/// every how many images of the rolling-shutter camera are solved.
const STEP: usize = 2;
/// Metres between the two views a point of the map comes from.
const BASELINE: f64 = 0.05;
/// Seconds between those views, and between an image and the views it is matched with.
const WINDOW: f64 = 0.5;
/// Views each image is matched with.
const VIEWS: usize = 4;
/// Matches a frame needs.
const MIN_MATCHES: usize = 20;

/// The map points of one view and their descriptors.
struct View {
    time: f64,
    points: Vec<Vec3AF32>,
    descriptors: Vec<f32>,
}

/// Matches the images of `dir/mav0` with a map made from them.
pub fn read(dir: &Path) -> Result<Recording, Box<dyn Error>> {
    let mav0 = dir.join("mav0");
    let global = read_images(&mav0.join("cam0"))?;
    let rolling = read_images(&mav0.join("cam1"))?;
    let start = global.first().ok_or("no images")?.0;
    let seconds = |ns: i64| (ns - start) as f64 * 1e-9;

    let mut poses = Vec::new();
    for (ns, [x, y, z, qw, qx, qy, qz]) in read_rows::<7>(&mav0.join("mocap0/data.csv"))? {
        let world_from_imu = SE3F64::from_array([qx, qy, qz, qw, x, y, z]);
        poses.push((seconds(ns), world_from_imu));
    }
    let to_camera = from_rows(ROLLING_FROM_IMU).r;
    let mut samples = Vec::new();
    for (ns, rate) in read_rows::<3>(&mav0.join("imu0/data.csv"))? {
        let w = to_camera * Vec3F64::from_array(rate);
        samples.push([seconds(ns), w.x, w.y, w.z]);
    }
    let gyro = GyroTrack::new(&samples)?;

    let mut sift = Sift::default();
    let map = build_map(&global, seconds, &poses, &mut sift)?;
    let readout = Readout::new(LINE_DELAY);
    let imu_from_rolling = from_rows(ROLLING_FROM_IMU).inverse();
    let mut frames = Vec::new();
    for (ns, path) in rolling.iter().step_by(STEP) {
        let t_stamp = seconds(*ns);
        let Some(world_from_imu) = pose_at(&poses, readout.time_at(t_stamp, MIDDLE_ROW)) else {
            continue;
        };
        let (pixels, world) = match_map(&map, t_stamp, &sift.run(&read_image(path)?)?);
        if world.len() < MIN_MATCHES {
            continue;
        }
        frames.push(Frame {
            t_stamp,
            world_from_camera: world_from_imu * imu_from_rolling,
            pixels,
            world,
        });
    }
    Ok(Recording { frames, gyro })
}

/// Triangulates the matches of each view with a later one, from the reference poses.
fn build_map(
    images: &[(i64, PathBuf)],
    seconds: impl Fn(i64) -> f64,
    poses: &[(f64, SE3F64)],
    sift: &mut Sift,
) -> Result<Vec<View>, Box<dyn Error>> {
    let from_imu = from_rows(GLOBAL_FROM_IMU);
    let camera_from_world = |i: usize| {
        let world_from_imu = pose_at(poses, seconds(images[i].0))?;
        Some(from_imu * world_from_imu.inverse())
    };
    let config = TriangulationConfig {
        max_reprojection_error: 1.0,
        ..TriangulationConfig::default()
    };
    let mut features: HashMap<usize, SiftFeatures> = HashMap::new();
    let mut map = Vec::new();
    for i in (0..images.len()).step_by(STEP) {
        let time = seconds(images[i].0);
        let Some(pose) = camera_from_world(i) else {
            continue;
        };
        let centre = pose.inverse().t;
        let later = (i + 1..images.len())
            .take_while(|&j| seconds(images[j].0) - time <= WINDOW)
            .filter_map(|j| Some((j, camera_from_world(j)?)))
            .find(|(_, other)| (other.inverse().t - centre).length() >= BASELINE);
        let Some((j, other)) = later else {
            continue;
        };
        features.retain(|&k, _| k >= i);
        for k in [i, j] {
            if let Entry::Vacant(entry) = features.entry(k) {
                entry.insert(sift.run(&read_image(&images[k].1)?)?);
            }
        }
        let (a, b) = (&features[&i], &features[&j]);
        let pairs = match_features(&a.descriptors, &b.descriptors);
        let pixels = |f: &SiftFeatures, side: usize| -> Vec<Vec2F64> {
            pairs.iter().map(|pair| pixel(f, pair[side])).collect()
        };
        let points = triangulate_matched_points(
            &pixels(a, 0),
            &pixels(b, 1),
            &Pose3d::from(pose),
            &Pose3d::from(other),
            &GLOBAL,
            &config,
        )?;
        let descriptors = points
            .iter()
            .flat_map(|p| descriptor(&a.descriptors, pairs[p.pair_index][0]))
            .copied()
            .collect();
        map.push(View {
            time,
            points: points.iter().map(|p| p.position.as_vec3af32()).collect(),
            descriptors,
        });
    }
    Ok(map)
}

/// The pixels and the map points of the matches of an image with the views
/// closest in time, one per feature.
fn match_map(map: &[View], time: f64, seen: &SiftFeatures) -> (Vec<Vec2F64>, Vec<Vec3AF32>) {
    let distance = |view: &View| (view.time - time).abs();
    let mut views: Vec<&View> = map.iter().filter(|v| distance(v) <= WINDOW).collect();
    views.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
    let mut best: Vec<Option<(f32, Vec3AF32)>> = vec![None; seen.len()];
    for view in views.into_iter().take(VIEWS) {
        for [feature, point] in match_features(&seen.descriptors, &view.descriptors) {
            let d = l2_sq(
                descriptor(&seen.descriptors, feature),
                descriptor(&view.descriptors, point),
            );
            let entry = &mut best[feature];
            if entry.is_none_or(|(least, _)| d < least) {
                *entry = Some((d, view.points[point]));
            }
        }
    }
    let matched = best.iter().enumerate();
    matched
        .filter_map(|(i, best)| best.map(|(_, point)| (pixel(seen, i), point)))
        .unzip()
}

#[derive(Default)]
struct Sift(SiftWorkspace);

impl Sift {
    fn run(&mut self, image: &Image<f32, 1>) -> Result<SiftFeatures, Box<dyn Error>> {
        let config = SiftConfig {
            n_features: 2000,
            ..SiftConfig::default()
        };
        let (width, height) = (image.cols(), image.rows());
        let (octave, data) = (FirstOctave::Native, image.as_slice());
        let all = usize::MAX;
        let workspace = &mut self.0;
        let found =
            sift_detect_and_compute(workspace, data, width, height, &config, octave, all, false)?;
        Ok(found)
    }
}

fn pixel(features: &SiftFeatures, i: usize) -> Vec2F64 {
    let k = &features.keypoints[i];
    Vec2F64::new(k.x.into(), k.y.into())
}

fn descriptor(all: &[f32], i: usize) -> &[f32] {
    &all[i * DESCR_LEN..][..DESCR_LEN]
}

/// Index pairs of the mutual nearest neighbours that pass the ratio test.
fn match_features(a: &[f32], b: &[f32]) -> Vec<[usize; 2]> {
    let (n, m) = (a.len() / DESCR_LEN, b.len() / DESCR_LEN);
    let pairs = sift_match_descriptors(a, n, b, m, 0.75, true);
    pairs.iter().map(|p| p.map(|i| i as usize)).collect()
}

/// A 16-bit image, stretched to 0 to 255.
fn read_image(path: &Path) -> Result<Image<f32, 1>, Box<dyn Error>> {
    let raw = read_image_png_mono16(path)?.into_inner();
    let raw = raw.cast_and_scale::<f32>(1.0)?;
    let mut stretched = Image::from_size_val(raw.size(), 0.0)?;
    normalize_min_max(&raw, &mut stretched, 0.0, 255.0)?;
    Ok(stretched)
}

/// The images of a camera, by the time in nanoseconds that names their files.
fn read_images(dir: &Path) -> Result<Vec<(i64, PathBuf)>, Box<dyn Error>> {
    let rows = read_rows::<0>(&dir.join("data.csv"))?;
    let file = |ns: i64| dir.join("data").join(format!("{ns}.png"));
    Ok(rows.into_iter().map(|(ns, _)| (ns, file(ns))).collect())
}

/// Rows of a CSV file: a time in nanoseconds and `N` values.
type Rows<const N: usize> = Vec<(i64, [f64; N])>;

/// The time and the first `N` values after it of each row of a CSV file.
fn read_rows<const N: usize>(path: &Path) -> Result<Rows<N>, Box<dyn Error>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let parse = |line: &str| -> Option<(i64, [f64; N])> {
        let mut fields = line.split(',');
        let time = fields.next()?.trim().parse().ok()?;
        let mut row = [0.0; N];
        for value in &mut row {
            *value = fields.next()?.trim().parse().ok()?;
        }
        Some((time, row))
    };
    let rows = text.lines().filter(|line| !line.starts_with('#'));
    rows.map(|line| parse(line).ok_or_else(|| format!("{}: {line}", path.display()).into()))
        .collect()
}

fn from_rows(rows: [[f64; 4]; 3]) -> SE3F64 {
    let column = |c: usize| Vec3F64::from_array(rows.map(|row| row[c]));
    let rotation = Mat3F64::from_cols(column(0), column(1), column(2));
    SE3F64::new(SO3F64::from_matrix(&rotation), column(3))
}

/// The reference pose at a time from the first to the last of `poses`.
fn pose_at(poses: &[(f64, SE3F64)], time: f64) -> Option<SE3F64> {
    let (last, pose) = poses.last()?;
    if time == *last {
        return Some(*pose);
    }
    let i = poses.partition_point(|(t, _)| *t <= time);
    let ((t0, a), (t1, b)) = (poses.get(i.checked_sub(1)?)?, poses.get(i)?);
    let s = (time - t0) / (t1 - t0);
    let rotation = a.r.interpolate(&b.r, s);
    Some(SE3F64::new(rotation, a.t + (b.t - a.t) * s))
}
