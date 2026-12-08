//! TSDF tests: analytic renders, determinism, weight cap, invalid input,
//! marching cubes, incremental meshing, raycast, multi-sensor order,
//! numerics of the core.

use std::collections::{BTreeSet, HashMap};

use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_image::{Image, ImageSize};
use kornia_oxide_kernels::tsdf_core::{self as tc, F32Ops};

use super::*;
use crate::camera::PinholeCamera;
use crate::depth::DepthImage;
use crate::mesh::TriangleMesh;
use crate::pose::Pose3d;
use crate::registration::RgbdPyramid;

type R = Result<(), Box<dyn std::error::Error>>;

#[cfg(feature = "cuda")]
mod cuda_tests;
mod neon;
mod pin_core;
mod pin_integrate;
mod pin_ray_mesh;
mod pin_submap;
// Asserts the touch pass runs on more than one worker.
#[cfg(feature = "rayon")]
mod touch_par;

const VOXEL: f32 = 0.02;

// ------------------------------------------------------ pin helpers ----

/// `libm` fma, the reference of the pins.
fn fma(a: f32, b: f32, c: f32) -> f32 {
    libm::fmaf(a, b, c)
}

/// Next float toward `+inf` (finite `x`).
fn succ(x: f32) -> f32 {
    if x == 0.0 {
        return f32::from_bits(1);
    }
    let b = x.to_bits();
    f32::from_bits(if x > 0.0 { b + 1 } else { b - 1 })
}

fn bits3(v: [f32; 3]) -> [u32; 3] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]
}

/// The wrong variant must have told itself apart at least once.
fn witness(name: &str, differing: usize) {
    assert!(differing > 0, "{name}: no input separates it from the spec");
}

const ID: tc::Rigid = tc::Rigid {
    r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    t: [0.0; 3],
};

// ------------------------------------------------------------ fixtures ----

/// Analytic surfaces; `sdf > 0` on the sensors' side.
#[derive(Clone, Copy, Debug)]
enum Surface {
    /// `n . p = c`, unit `n` pointing into free space.
    Plane { n: [f64; 3], c: f64 },
    /// Sphere, sensors outside.
    Sphere { centre: [f64; 3], radius: f64 },
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn f64x3(p: [f32; 3]) -> [f64; 3] {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

impl Surface {
    fn sdf(&self, p: [f64; 3]) -> f64 {
        match *self {
            Self::Plane { n, c } => dot(n, p) - c,
            Self::Sphere { centre, radius } => dot(sub(p, centre), sub(p, centre)).sqrt() - radius,
        }
    }

    fn normal(&self, p: [f64; 3]) -> [f64; 3] {
        match *self {
            Self::Plane { n, .. } => n,
            Self::Sphere { centre, .. } => unit(sub(p, centre)),
        }
    }

    /// Ray parameter of the first hit of `o + t d`, `t > 0`.
    fn hit(&self, o: [f64; 3], d: [f64; 3]) -> Option<f64> {
        match *self {
            Self::Plane { n, c } => {
                let den = dot(n, d);
                let t = (c - dot(n, o)) / den;
                (den != 0.0 && t > 0.0).then_some(t)
            }
            Self::Sphere { centre, radius } => {
                let oc = sub(o, centre);
                let (a, b, cc) = (dot(d, d), 2.0 * dot(oc, d), dot(oc, oc) - radius * radius);
                let disc = b * b - 4.0 * a * cc;
                if disc < 0.0 {
                    return None;
                }
                let t = (-b - disc.sqrt()) / (2.0 * a);
                (t > 0.0).then_some(t)
            }
        }
    }
}

fn mat(rx: f64, ry: f64, rz: f64) -> Mat3F64 {
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    let x = Mat3F64::from_cols_array(&[1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx]);
    let y = Mat3F64::from_cols_array(&[cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy]);
    let z = Mat3F64::from_cols_array(&[cz, sz, 0.0, -sz, cz, 0.0, 0.0, 0.0, 1.0]);
    z * y * x
}

fn pose(rx: f64, ry: f64, rz: f64, t: [f64; 3]) -> Pose3d {
    Pose3d::new(mat(rx, ry, rz), Vec3F64::new(t[0], t[1], t[2]))
}

/// A reflection (det -1), never a valid pose.
fn mirror_pose() -> Pose3d {
    Pose3d::new(
        Mat3F64::from_cols_array(&[-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        Vec3F64::ZERO,
    )
}

/// A sensor plus the f64 ray direction (`z = 1`) of each pixel.
struct TestSensor {
    sensor: PinholeSensor,
    dirs: Vec<[f64; 3]>,
}

fn pinhole(w: usize, h: usize, f: f64, range: (f32, f32)) -> TestSensor {
    let (cx, cy) = ((w as f64 - 1.0) / 2.0, (h as f64 - 1.0) / 2.0);
    let camera = PinholeCamera {
        fx: f,
        fy: f,
        cx,
        cy,
        ..PinholeCamera::IDENTITY
    };
    let size = ImageSize {
        width: w,
        height: h,
    };
    let s = PinholeSensor::new(&camera, size, DepthRange::new(range.0, range.1).unwrap()).unwrap();
    let dirs = (0..w * h)
        .map(|i| [((i % w) as f64 - cx) / f, ((i / w) as f64 - cy) / f, 1.0])
        .collect();
    TestSensor { sensor: s, dirs }
}

/// Renders the nearest hit (camera z) of every pixel; misses and
/// out-of-range hits are `0`.
fn render(s: &TestSensor, volume_from_sensor: &Pose3d, scene: &[Surface]) -> DepthImage<f32> {
    let size = s.sensor.size();
    let r = volume_from_sensor.rotation;
    let t = volume_from_sensor.translation;
    let o = [t.x, t.y, t.z];
    let (lo, hi) = (s.sensor.range().min, s.sensor.range().max);
    let data = s
        .dirs
        .iter()
        .map(|&d| {
            let dw = r * Vec3F64::new(d[0], d[1], d[2]);
            let dw = [dw.x, dw.y, dw.z];
            let best = scene
                .iter()
                .filter_map(|sf| sf.hit(o, dw))
                .fold(f64::INFINITY, f64::min);
            let v = best as f32;
            if v >= lo && v < hi {
                v
            } else {
                0.0
            }
        })
        .collect();
    DepthImage::new(Image::new(size, data).unwrap(), 1.0).unwrap()
}

fn color_image(size: ImageSize, seed: usize) -> Image<u8, 3> {
    let data = (0..size.width * size.height)
        .flat_map(|i| {
            let (x, y) = (i % size.width, i / size.width);
            [
                ((x * 3 + seed) % 256) as u8,
                ((y * 5 + 2 * seed) % 256) as u8,
                ((x + y + seed) % 256) as u8,
            ]
        })
        .collect();
    Image::new(size, data).unwrap()
}

fn params(capacity: usize) -> TsdfParams {
    TsdfParams {
        block_capacity: capacity,
        ..TsdfParams::default()
    }
}

fn volume(capacity: usize) -> TsdfVolume {
    TsdfVolume::new(TsdfLayout::new(VOXEL, 4.0).unwrap(), params(capacity)).unwrap()
}

fn obs_d<'a>(s: &'a TestSensor, p: Pose3d, depth: DepthRef<'a>) -> SensorObservation<'a> {
    SensorObservation {
        sensor: &s.sensor,
        volume_from_sensor: p,
        depth,
        color: None,
    }
}

fn obs<'a>(s: &'a TestSensor, p: Pose3d, d: &'a DepthImage<f32>) -> SensorObservation<'a> {
    obs_d(s, p, d.into())
}

fn tilted_plane() -> Surface {
    let a = 30f64.to_radians();
    let n = [a.sin(), 0.0, -a.cos()];
    Surface::Plane {
        n,
        c: dot(n, [0.0, 0.0, 1.2]),
    }
}

fn mesh_bits(m: &TriangleMesh) -> (Vec<u32>, Vec<u32>, Vec<u8>, Vec<u32>) {
    let f = |v: &Vec<[f32; 3]>| v.iter().flatten().map(|x| x.to_bits()).collect();
    (
        f(&m.vertices),
        f(&m.normals),
        m.colors.iter().flatten().copied().collect(),
        m.triangles.iter().flatten().copied().collect(),
    )
}

/// Every sign change between two observed, edge-adjacent voxels whose
/// surface normal is within `max_incidence` of the ray from `origin`,
/// linearly interpolated, lies within voxel/4 of the analytic surface.
fn check_zero_crossings(
    vol: &TsdfVolume,
    surface: &Surface,
    origin: [f64; 3],
    max_incidence_deg: f64,
    min_points: usize,
) {
    let cos_max = max_incidence_deg.to_radians().cos();
    let b = tc::BLOCK_DIM;
    let (mut checked, mut worst) = (0usize, 0f64);
    for key in vol.block_keys() {
        let bc = key.coords();
        for i in 0..tc::BLOCK_VOXELS as i32 {
            let l = [i % b, (i / b) % b, i / (b * b)];
            let g = [bc[0] * b + l[0], bc[1] * b + l[1], bc[2] * b + l[2]];
            let Some(va) = vol.voxel(g).filter(|v| v.weight > 0) else {
                continue;
            };
            for axis in 0..3 {
                let mut gn = g;
                gn[axis] += 1;
                let Some(vb) = vol.voxel(gn).filter(|v| v.weight > 0) else {
                    continue;
                };
                assert!(
                    va.tsdf.is_finite() && vb.tsdf.is_finite(),
                    "non-finite tsdf at {g:?}"
                );
                if (va.tsdf > 0.0) == (vb.tsdf > 0.0) {
                    continue;
                }
                let t = va.tsdf as f64 / (va.tsdf as f64 - vb.tsdf as f64);
                let mut p = f64x3(vol.layout().centre_from_voxel(g));
                p[axis] += t * VOXEL as f64;
                let ray = unit(sub(p, origin));
                if dot(ray, surface.normal(p)).abs() < cos_max {
                    continue;
                }
                worst = worst.max(surface.sdf(p).abs());
                checked += 1;
            }
        }
    }
    let tol = VOXEL as f64 / 4.0;
    assert!(checked >= min_points, "only {checked} crossings checked");
    assert!(
        worst <= tol,
        "zero crossing {worst} m off, > voxel/4 = {tol}"
    );
    eprintln!("zero crossings: {checked} checked, worst {worst:.5} m");
}

// ---------------------------------------------------- analytic renders ----

#[test]
fn tsdf_pinhole_plane_zero_crossing() -> R {
    let cam = pinhole(240, 180, 225.0, (0.1, 4.0));
    let surf = tilted_plane();
    let d = render(&cam, &Pose3d::IDENTITY, &[surf]);
    let mut vol = volume(4096);
    let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    let stats = vol.integrate(&mut ws, &[obs(&cam, Pose3d::IDENTITY, &d)])?;
    assert_eq!(stats.valid_pixels, 240 * 180);
    assert_eq!(stats.new_blocks as usize, vol.num_blocks());
    assert_eq!(stats.touched_blocks as usize, vol.num_blocks());
    check_zero_crossings(&vol, &surf, [0.0; 3], 45.0, 500);
    Ok(())
}

#[test]
fn tsdf_pinhole_sphere_zero_crossing() -> R {
    let cam = pinhole(240, 180, 225.0, (0.1, 4.0));
    let surf = Surface::Sphere {
        centre: [0.05, -0.03, 1.3],
        radius: 0.35,
    };
    let d = render(&cam, &Pose3d::IDENTITY, &[surf]);
    let mut vol = volume(4096);
    let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    vol.integrate(&mut ws, &[obs(&cam, Pose3d::IDENTITY, &d)])?;
    check_zero_crossings(&vol, &surf, [0.0; 3], 45.0, 300);
    Ok(())
}

// ------------------------------------------- determinism and allocation ----

fn scene_two_views() -> Result<TsdfVolume, Box<dyn std::error::Error>> {
    let cam = pinhole(160, 120, 150.0, (0.1, 4.0));
    let scene = [
        tilted_plane(),
        Surface::Sphere {
            centre: [0.1, 0.0, 1.0],
            radius: 0.2,
        },
    ];
    let mut vol = volume(4096);
    let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    for k in 0..2 {
        let f = k as f64;
        let p = pose(0.02 * f, -0.05 * f, 0.0, [0.05 * f, 0.0, 0.0]);
        let d = render(&cam, &p, &scene);
        let c = color_image(cam.sensor.size(), k);
        let o = SensorObservation {
            color: Some(&c),
            ..obs(&cam, p, &d)
        };
        vol.integrate(&mut ws, &[o])?;
    }
    Ok(vol)
}

#[test]
fn tsdf_bitwise_determinism_two_runs() -> R {
    let a = scene_two_views()?;
    let b = scene_two_views()?;
    assert_eq!(a.content_hash(), b.content_hash());
    assert!(a.block_keys().eq(b.block_keys()));
    let mut ws = TsdfWorkspace::default();
    let (mut ma, mut mb) = (TriangleMesh::new(), TriangleMesh::new());
    let mp = MeshParams {
        colors: true,
        ..MeshParams::default()
    };
    a.extract_mesh_into(&mut ws, &mp, &mut ma)?;
    b.extract_mesh_into(&mut ws, &mp, &mut mb)?;
    assert!(!ma.triangles.is_empty());
    assert_eq!(mesh_bits(&ma), mesh_bits(&mb));
    Ok(())
}

#[test]
fn tsdf_pool_index_ascending() -> R {
    let cam = pinhole(80, 60, 75.0, (0.1, 4.0));
    let scene = [tilted_plane()];
    let mut vol = volume(4096);
    let mut ws = TsdfWorkspace::default();
    let d = render(&cam, &Pose3d::IDENTITY, &scene);
    vol.integrate(&mut ws, &[obs(&cam, Pose3d::IDENTITY, &d)])?;
    let n1 = vol.num_blocks();
    // first step: pool index = rank of the key
    assert!(vol
        .index
        .sorted
        .iter()
        .enumerate()
        .all(|(i, &(_, p))| p as usize == i));
    let p = pose(0.0, 0.3, 0.0, [0.3, 0.0, 0.0]);
    let d = render(&cam, &p, &scene);
    vol.integrate(&mut ws, &[obs(&cam, p, &d)])?;
    let n2 = vol.num_blocks();
    assert!(n2 > n1);
    let new: Vec<u64> = (n1..n2).map(|p| vol.index.pool_keys[p]).collect();
    assert!(new.windows(2).all(|w| w[0] < w[1]));
    assert!(vol.index.sorted.windows(2).all(|w| w[0].0 < w[1].0));
    for &(k, p) in &vol.index.sorted {
        assert_eq!(vol.index.pool_keys[p as usize], k);
    }
    Ok(())
}

#[test]
fn tsdf_alloc_lookup_first_equals_full_sort() -> R {
    let cam = pinhole(80, 60, 75.0, (0.1, 4.0));
    let scene = [tilted_plane()];
    let mut vol = volume(4096);
    let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    let mut want = BTreeSet::new();
    let grid = vol.layout().grid();
    let ps = &cam.sensor;
    for k in 0..2 {
        let f = k as f64;
        let p = pose(0.0, 0.1 * f, 0.0, [0.1 * f, 0.0, 0.0]);
        let d = render(&cam, &p, &scene);
        vol.integrate(&mut ws, &[obs(&cam, p, &d)])?;
        // brute force: every key of every valid pixel's box
        let vfs = rigid_from_pose(&p)?;
        let pp = ps.params(vfs, vfs, 1.0);
        for (i, &z) in d.image().as_slice().iter().enumerate() {
            if z == 0.0 {
                continue;
            }
            let s = tc::pinhole_point(&pp, (i % 80) as u32, (i / 80) as u32, z);
            let pv = tc::xform::<StdOps>(&vfs.r, &vfs.t, s);
            let (lo, hi) = tc::touch_box(pv, &grid).unwrap();
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        want.insert(tc::pack_block_key([x, y, z]));
                    }
                }
            }
        }
        let got: BTreeSet<u64> = vol.block_keys().map(|k| k.bits()).collect();
        assert_eq!(got, want);
    }
    Ok(())
}

#[test]
fn tsdf_weight_cap_running_mean() -> R {
    let cam = pinhole(64, 48, 60.0, (0.1, 4.0));
    let size = cam.sensor.size();
    let mut vol = TsdfVolume::new(
        TsdfLayout::new(VOXEL, 4.0)?,
        TsdfParams {
            max_weight: 3,
            ..params(1024)
        },
    )?;
    let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    // voxel on the optical axis, just in front of the planes
    let g = [0, 0, 59];
    let c = vol.layout().centre_from_voxel(g);
    let trunc = vol.layout().truncation();
    let (mut t, mut w) = (0.0f32, 0u16);
    for k in 0..7 {
        let z = if k % 2 == 0 { 1.2f32 } else { 1.23 };
        let d = DepthImage::from_size_val(size, z, 1.0)?;
        vol.integrate(&mut ws, &[obs(&cam, Pose3d::IDENTITY, &d)])?;
        let tsd = tc::truncate(z - c[2], trunc, 1.0 / trunc).unwrap();
        (t, w) = tc::update_tsdf::<StdOps>(t, w, tsd, 3);
        let v = vol.voxel(g).unwrap();
        assert_eq!(v.tsdf.to_bits(), t.to_bits(), "frame {k}");
        assert_eq!(v.weight, w);
    }
    assert_eq!(w, 3);
    let max_w = vol
        .block_keys()
        .flat_map(|k| vol.block(k).unwrap().weight.to_vec())
        .max();
    assert_eq!(max_w, Some(3));
    Ok(())
}

#[test]
fn tsdf_missing_and_invalid_depth_skipped() -> R {
    let cam = pinhole(32, 24, 30.0, (0.3, 3.0));
    let size = cam.sensor.size();
    let mut vol = volume(1024);
    let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    // all missing: nothing allocated or updated
    let zero = DepthImage::from_size_val(size, 0u16, 1000.0)?;
    let s = vol.integrate(&mut ws, &[obs_d(&cam, Pose3d::IDENTITY, (&zero).into())])?;
    assert_eq!(s, IntegrateStats::default());
    assert_eq!(vol.num_blocks(), 0);
    // u16: zeros and out-of-range samples are skipped
    let raw: Vec<u16> = (0..32 * 24)
        .map(|i| match i % 4 {
            0 => 0,
            1 => 200,  // 0.2 m < range.min
            2 => 3000, // == range.max (exclusive)
            _ => 1500,
        })
        .collect();
    let d = DepthImage::new(Image::new(size, raw)?, 1000.0)?;
    let s = vol.integrate(&mut ws, &[obs_d(&cam, Pose3d::IDENTITY, (&d).into())])?;
    assert_eq!(s.valid_pixels, 32 * 24 / 4);
    // f32: NaN, +-inf, negative, subnormal and zero are skipped
    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 1e-40, 0.0];
    let raw: Vec<f32> = (0..32 * 24)
        .map(|i| if i % 7 == 0 { 1.4 } else { bad[i % 6] })
        .collect();
    let n_valid = (0..32 * 24).filter(|i| i % 7 == 0).count() as u64;
    let d = DepthImage::new(Image::new(size, raw)?, 1.0)?;
    let s = vol.integrate(&mut ws, &[obs(&cam, Pose3d::IDENTITY, &d)])?;
    assert_eq!(s.valid_pixels, n_valid);
    Ok(())
}

#[test]
fn tsdf_nan_inputs_never_stored() -> R {
    let cam = pinhole(48, 36, 45.0, (0.1, 4.0));
    let size = cam.sensor.size();
    let specials = [
        f32::NAN,
        f32::INFINITY,
        -f32::INFINITY,
        -0.0,
        1e-42,
        f32::MAX,
        1.1,
        1.3,
    ];
    let raw: Vec<f32> = (0..48 * 36)
        .map(|i| specials[(i * 7 + i / 48) % specials.len()])
        .collect();
    let d = DepthImage::new(Image::new(size, raw)?, 1.0)?;
    let mut vol = volume(4096);
    let mut ws = TsdfWorkspace::default();
    vol.integrate(&mut ws, &[obs(&cam, Pose3d::IDENTITY, &d)])?;
    assert!(vol.num_blocks() > 0);
    for k in vol.block_keys() {
        let b = vol.block(k).unwrap();
        assert_eq!(b.key, k);
        assert!(b
            .tsdf
            .iter()
            .all(|t| t.is_finite() && (-1.0..=1.0).contains(t)));
    }
    Ok(())
}

#[test]
fn tsdf_pool_full_leaves_volume_unchanged() -> R {
    let cam = pinhole(64, 48, 60.0, (0.1, 4.0));
    let d = render(&cam, &Pose3d::IDENTITY, &[tilted_plane()]);
    let mut vol = TsdfVolume::new(
        TsdfLayout::new(VOXEL, 4.0)?,
        TsdfParams {
            growth: PoolGrowth::Fixed,
            ..params(8)
        },
    )?;
    let before = vol.content_hash();
    let mut ws = TsdfWorkspace::default();
    let r = vol.integrate(&mut ws, &[obs(&cam, Pose3d::IDENTITY, &d)]);
    assert!(matches!(r, Err(TsdfError::PoolFull { capacity: 8, .. })));
    assert_eq!(vol.num_blocks(), 0);
    assert_eq!(vol.content_hash(), before);
    // Geometric growth integrates the same frame
    let mut vol = TsdfVolume::new(TsdfLayout::new(VOXEL, 4.0)?, params(8))?;
    vol.integrate(&mut ws, &[obs(&cam, Pose3d::IDENTITY, &d)])?;
    assert!(vol.num_blocks() > 8);
    Ok(())
}

// ------------------------------------------------------ marching cubes ----

type Filled = (TsdfVolume, [f64; 3]);

fn filled_sphere(r: f64) -> Result<Filled, Box<dyn std::error::Error>> {
    let centre = [0.0123, -0.0071, 0.0049];
    let mut vol = volume(4096);
    let trunc = vol.layout().truncation() as f64;
    let bsz = tc::BLOCK_DIM as f64 * VOXEL as f64;
    let reach = trunc + bsz * 3f64.sqrt() + 2.0 * VOXEL as f64;
    let n = ((r + reach) / bsz).ceil() as i32 + 1;
    let mut keys = Vec::new();
    for x in -n..=n {
        for y in -n..=n {
            for z in -n..=n {
                let c = [
                    (x as f64 + 0.5) * bsz,
                    (y as f64 + 0.5) * bsz,
                    (z as f64 + 0.5) * bsz,
                ];
                let d = (dot(sub(c, centre), sub(c, centre)).sqrt() - r).abs();
                if d < reach {
                    keys.push(BlockKey::new(x, y, z)?.bits());
                }
            }
        }
    }
    vol.fill_for_test(&mut keys, |c| {
        let p = f64x3(c);
        let sd = dot(sub(p, centre), sub(p, centre)).sqrt() - r;
        Some((sd / trunc).clamp(-1.0, 1.0) as f32)
    })?;
    Ok((vol, centre))
}

#[test]
fn tsdf_mc_sphere_closed_area() -> R {
    let r = 0.3;
    let (vol, centre) = filled_sphere(r)?;
    let mut ws = TsdfWorkspace::default();
    let mut mesh = TriangleMesh::new();
    vol.extract_mesh_into(&mut ws, &MeshParams::default(), &mut mesh)?;
    assert_eq!(mesh.normals.len(), mesh.vertices.len());
    // weld the per-block duplicates by exact position bits
    let mut ids: HashMap<[u32; 3], u32> = HashMap::new();
    let weld: Vec<u32> = mesh
        .vertices
        .iter()
        .map(|v| {
            let key = [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()];
            let n = ids.len() as u32;
            *ids.entry(key).or_insert(n)
        })
        .collect();
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    let (mut area, mut outward, mut faces) = (0f64, 0usize, 0usize);
    for t in &mesh.triangles {
        let w = [
            weld[t[0] as usize],
            weld[t[1] as usize],
            weld[t[2] as usize],
        ];
        assert!(
            w[0] != w[1] && w[1] != w[2] && w[0] != w[2],
            "degenerate triangle"
        );
        for (a, b) in [(w[0], w[1]), (w[1], w[2]), (w[2], w[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
        let v = |i: usize| f64x3(mesh.vertices[t[i] as usize]);
        let (e1, e2) = (sub(v(1), v(0)), sub(v(2), v(0)));
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        area += 0.5 * dot(cr, cr).sqrt();
        // counter-clockwise seen from outside
        outward += (dot(cr, sub(v(0), centre)) > 0.0) as usize;
        faces += 1;
    }
    assert!(edges.values().all(|&c| c == 2), "mesh not closed");
    let euler = ids.len() as i64 - edges.len() as i64 + faces as i64;
    assert_eq!(euler, 2, "sphere must have genus 0");
    assert_eq!(
        outward, faces,
        "winding is counter-clockwise from free space"
    );
    let want = 4.0 * std::f64::consts::PI * r * r;
    let rel = (area - want).abs() / want;
    assert!(rel < 0.02, "area {area} vs {want}");
    eprintln!("MC sphere: {faces} faces, area error {:.3}%", 100.0 * rel);
    // vertex normals point outward
    for (v, n) in mesh.vertices.iter().zip(&mesh.normals) {
        let radial = unit(sub(f64x3(*v), centre));
        assert!(dot(f64x3(*n), radial) > 0.9);
    }
    Ok(())
}

#[test]
fn tsdf_mc_tables_consistent() {
    for c in 0..256 {
        let used = tc::TRI_TABLE[c]
            .iter()
            .filter(|&&e| e >= 0)
            .fold(0u16, |m, &e| m | (1 << e));
        assert_eq!(used, tc::EDGE_TABLE[c], "case {c}");
        let n = tc::TRI_TABLE[c].iter().take_while(|&&e| e >= 0).count();
        assert_eq!(n % 3, 0);
        assert!(tc::TRI_TABLE[c][n..].iter().all(|&e| e == -1));
        // complementary configurations cross the same edges
        assert_eq!(tc::EDGE_TABLE[c], tc::EDGE_TABLE[255 - c]);
    }
    // edge owners are the lower end along the axis
    for k in 0..12 {
        assert_eq!(tc::EDGE_OWNER[k][tc::EDGE_AXIS[k] as usize], 0);
        // x and y edges alternate below 8, z edges are 8..12
        let axis = tc::EDGE_AXIS[k] as usize;
        assert!(if axis == 2 {
            k >= 8
        } else {
            k < 8 && k % 2 == axis
        });
    }
}

/// FNV-1a 64 of the tables (EDGE_TABLE as u16 LE, then TRI_TABLE bytes),
/// pinned so a copy or an edit cannot drift silently. The constant was
/// computed once from Paul Bourke's edgeTable/triTable listing in
/// "Polygonising a scalar field" (1994).
#[test]
fn tsdf_mc_tables_fingerprint() {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |b: &[u8]| {
        for &x in b {
            h = (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for e in tc::EDGE_TABLE {
        eat(&e.to_le_bytes());
    }
    for row in tc::TRI_TABLE {
        for v in row {
            eat(&v.to_le_bytes());
        }
    }
    assert_eq!(h, 0x5a98_ec56_0bb1_4b45);
}

fn incremental_equals_full(mp: MeshParams) -> R {
    let cam = pinhole(120, 90, 110.0, (0.1, 4.0));
    let scene = [
        tilted_plane(),
        Surface::Sphere {
            centre: [-0.1, 0.05, 0.9],
            radius: 0.15,
        },
    ];
    let mut vol = volume(4096);
    let mut ws = TsdfWorkspace::default();
    let mut cache = BlockMeshCache::new();
    let (mut inc, mut full) = (TriangleMesh::new(), TriangleMesh::new());
    for k in 0..3 {
        let f = k as f64;
        let p = pose(0.03 * f, 0.04 * f, 0.0, [0.03 * f, 0.0, -0.02 * f]);
        let d = render(&cam, &p, &scene);
        let c = color_image(cam.sensor.size(), 7 * k);
        let o = SensorObservation {
            color: Some(&c),
            ..obs(&cam, p, &d)
        };
        vol.integrate(&mut ws, &[o])?;
        vol.update_mesh_cache(&mut ws, &mp, &mut cache)?;
        cache.write_into(&mut inc)?;
        vol.extract_mesh_into(&mut ws, &mp, &mut full)?;
        // threshold 2 needs a second view
        assert!(k + 1 < mp.weight_threshold as usize || !full.triangles.is_empty());
        assert_eq!(mesh_bits(&inc), mesh_bits(&full), "frame {k}");
    }
    // a small far object touches few blocks: few are re-meshed
    let small = pinhole(8, 6, 8.0, (0.1, 4.0));
    let d = DepthImage::from_size_val(small.sensor.size(), 3.0f32, 1.0)?;
    vol.integrate(&mut ws, &[obs(&small, Pose3d::IDENTITY, &d)])?;
    let st = vol.update_mesh_cache(&mut ws, &mp, &mut cache)?;
    assert!((st.remeshed_blocks as usize) < vol.num_blocks() / 2);
    cache.write_into(&mut inc)?;
    vol.extract_mesh_into(&mut ws, &mp, &mut full)?;
    assert_eq!(mesh_bits(&inc), mesh_bits(&full));
    assert_eq!(st.vertices as usize, full.vertices.len());
    assert_eq!(st.triangles as usize, full.triangles.len());
    Ok(())
}

#[test]
fn tsdf_mesh_incremental_equals_full() -> R {
    incremental_equals_full(MeshParams {
        weight_threshold: 1,
        normals: true,
        colors: true,
    })
}

#[test]
fn tsdf_mesh_incremental_equals_full_no_normals() -> R {
    incremental_equals_full(MeshParams {
        weight_threshold: 2,
        normals: false,
        colors: false,
    })
}

// -------------------------------------------------------------- raycast ----

#[test]
fn tsdf_raycast_depth_matches_render() -> R {
    let cam = pinhole(160, 120, 150.0, (0.1, 4.0));
    let surf = tilted_plane();
    let p = pose(0.0, 0.05, 0.0, [0.02, 0.0, 0.0]);
    let d = render(&cam, &p, &[surf]);
    let mut vol = volume(4096);
    let mut ws = TsdfWorkspace::default();
    for _ in 0..3 {
        vol.integrate(&mut ws, &[obs(&cam, p, &d)])?;
    }
    let ps = &cam.sensor;
    let mut maps = RaycastMaps::new(cam.sensor.size(), false)?;
    let rp = RaycastParams::new(vol.layout(), 0.1, 4.0)?;
    vol.raycast_into(ps.camera(), &p, &rp, &mut maps)?;
    let n_cam = {
        let n = surf.normal([0.0; 3]);
        let rt = p.rotation.transpose() * Vec3F64::new(n[0], n[1], n[2]);
        [rt.x, rt.y, rt.z]
    };
    let (mut hits, mut close, mut good_n, mut valid_n, mut valid) = (0, 0, 0, 0, 0);
    let tol = VOXEL as f64;
    let depth = maps.depth().as_slice();
    for (i, (&z, &zt)) in depth.iter().zip(d.image().as_slice()).enumerate() {
        if zt == 0.0 {
            continue;
        }
        valid += 1;
        if z == 0.0 {
            // only frustum-edge rays may miss: their voxels behind the
            // surface project outside the image and are never integrated
            let (px, py) = (i % 160, i / 160);
            assert!(
                px <= 1 || px >= 158 || py <= 1 || py >= 118,
                "interior miss at ({px}, {py})"
            );
            continue;
        }
        hits += 1;
        let e = (z as f64 - zt as f64).abs();
        assert!(e <= tol, "pixel {i}: raycast {z} vs {zt}");
        close += (e <= tol / 2.0) as usize;
        let v = &maps.vertices().as_slice()[3 * i..3 * i + 3];
        assert_eq!(v[2], z);
        let nrm = &maps.normals().as_slice()[3 * i..3 * i + 3];
        if nrm != [0.0; 3] {
            valid_n += 1;
            let nn = [nrm[0] as f64, nrm[1] as f64, nrm[2] as f64];
            good_n += (dot(nn, n_cam) > 0.95) as usize;
            assert!(dot(nn, [v[0] as f64, v[1] as f64, v[2] as f64]) <= 0.0);
        }
    }
    eprintln!("raycast: {hits}/{valid} hits, {close} within voxel/2, {good_n}/{valid_n} normals");
    assert!(hits * 4 >= valid * 3, "{hits} hits of {valid}");
    // samples are the containing voxel (no trilinear interpolation), so a
    // hit is up to ~half a voxel off along the normal
    assert!(close * 100 >= hits * 85, "{close} of {hits} within voxel/2");
    assert!(good_n * 10 >= valid_n * 9 && valid_n * 2 >= hits);
    Ok(())
}

#[test]
fn tsdf_raycast_rgbd_pyramid_layout() -> R {
    let cam = pinhole(64, 48, 60.0, (0.1, 4.0));
    let d = render(&cam, &Pose3d::IDENTITY, &[tilted_plane()]);
    let mut vol = volume(2048);
    let mut ws = TsdfWorkspace::default();
    vol.integrate(&mut ws, &[obs(&cam, Pose3d::IDENTITY, &d)])?;
    let ps = &cam.sensor;
    let mut pyr = RgbdPyramid::zeroed(ps.camera(), ps.size(), 3)?;
    let reference = RgbdPyramid::from_depth_m(d.image(), ps.camera(), 3)?;
    let rp = RaycastParams::new(vol.layout(), 0.1, 4.0)?;
    vol.raycast_pyramid_into(&Pose3d::IDENTITY, &rp, &mut pyr)?;
    let mut maps = RaycastMaps::new(ps.size(), false)?;
    vol.raycast_into(ps.camera(), &Pose3d::IDENTITY, &rp, &mut maps)?;
    for (a, b) in pyr.levels().iter().zip(reference.levels()) {
        assert_eq!(a.size(), b.size());
        assert_eq!(a.camera().fx, b.camera().fx);
        assert_eq!(a.camera().cx, b.camera().cx);
        assert!(a.depth_sigmas().is_none());
    }
    let l0 = &pyr.levels()[0];
    assert_eq!(l0.vertices().as_slice(), maps.vertices().as_slice());
    assert_eq!(l0.normals().as_slice(), maps.normals().as_slice());
    assert!(l0.vertices().as_slice().iter().any(|&v| v != 0.0));
    Ok(())
}

// ------------------------------------------------- multi-sensor order ----

#[test]
fn tsdf_multi_sensor_step_equals_sequential() -> R {
    let cam_a = pinhole(96, 72, 90.0, (0.1, 4.0));
    let cam_b = pinhole(80, 60, 70.0, (0.1, 4.0));
    let cam_c = pinhole(64, 48, 55.0, (0.2, 4.0));
    let scene = [
        tilted_plane(),
        Surface::Sphere {
            centre: [0.0, 0.1, 1.0],
            radius: 0.2,
        },
    ];
    let pa = Pose3d::IDENTITY;
    let pb = pose(0.0, 0.15, 0.0, [-0.1, 0.0, 0.05]);
    let pc = pose(0.1, -0.2, 0.0, [0.0, 0.05, 0.0]);
    let da = render(&cam_a, &pa, &scene);
    let db = render(&cam_b, &pb, &scene);
    let dc = render(&cam_c, &pc, &scene);
    let ca = color_image(cam_a.sensor.size(), 1);
    let all = [
        SensorObservation {
            color: Some(&ca),
            ..obs(&cam_a, pa, &da)
        },
        obs(&cam_c, pc, &dc),
        obs(&cam_b, pb, &db),
    ];
    let mut ws = TsdfWorkspace::default();
    let mut fused = volume(8192);
    let s = fused.integrate(&mut ws, &all)?;
    let mut seq = volume(8192);
    let (mut updated, mut valid) = (0, 0);
    for o in &all {
        let s = seq.integrate(&mut ws, std::slice::from_ref(o))?;
        updated += s.updated_voxels;
        valid += s.valid_pixels;
    }
    assert!(fused.num_blocks() > 0);
    assert_eq!(fused.num_blocks(), seq.num_blocks());
    assert_eq!(fused.content_hash(), seq.content_hash());
    assert_eq!(s.updated_voxels, updated);
    assert_eq!(s.valid_pixels, valid);
    assert_eq!(s.new_blocks as usize, fused.num_blocks());
    Ok(())
}

// ------------------------------------------------- submaps and agents ----

fn submap_params(color: bool) -> SubmapParams {
    SubmapParams {
        layout: TsdfLayout::new(VOXEL, 4.0).unwrap(),
        volume: TsdfParams {
            color,
            ..params(2048)
        },
        arena_blocks: 16384,
        max_submaps: 16,
    }
}

type Rig = Vec<(SensorId, TestSensor, Pose3d)>;

struct World {
    rig_a: Rig,
    rig_b: Rig,
    scene: Vec<Surface>,
}

fn world() -> World {
    World {
        rig_a: vec![
            (
                SensorId(3),
                pinhole(56, 40, 50.0, (0.2, 4.0)),
                pose(0.05, 0.12, 0.0, [0.0, -0.05, 0.0]),
            ),
            (
                SensorId(1),
                pinhole(64, 48, 60.0, (0.1, 4.0)),
                Pose3d::IDENTITY,
            ),
        ],
        rig_b: vec![(
            SensorId(0),
            pinhole(48, 36, 45.0, (0.1, 4.0)),
            pose(0.0, -0.1, 0.0, [0.0; 3]),
        )],
        scene: vec![
            tilted_plane(),
            Surface::Sphere {
                centre: [0.2, 0.0, 1.0],
                radius: 0.25,
            },
        ],
    }
}

fn rig(sensors: &Rig) -> SensorRig {
    SensorRig::new(
        sensors
            .iter()
            .map(|(id, s, p)| RigSensor {
                id: *id,
                sensor: s.sensor.clone(),
                body_from_sensor: *p,
            })
            .collect(),
    )
    .unwrap()
}

/// Rendered frames of one agent step, owned.
struct StepData {
    agent: AgentId,
    stamp: u64,
    body: Pose3d,
    depth: Vec<(SensorId, DepthImage<f32>)>,
}

/// Agent 0: stamps 10..50 (indices 0..5); agent 1: 15, 20, 35, 45, 55
/// (indices 5..10); stamp 20 is shared.
fn steps(w: &World) -> Vec<StepData> {
    let mut out = Vec::new();
    let a_stamps = [10u64, 20, 30, 40, 50];
    let b_stamps = [15u64, 20, 35, 45, 55];
    for (agent, stamps, rig) in [
        (AgentId(0), a_stamps, &w.rig_a),
        (AgentId(1), b_stamps, &w.rig_b),
    ] {
        for (k, &stamp) in stamps.iter().enumerate() {
            let f = k as f64;
            let off = if agent.0 == 0 { 0.0 } else { 0.15 };
            let body = pose(
                0.0,
                0.03 * f - off,
                0.0,
                [0.02 * f + off, 0.01 * f, -0.01 * f],
            );
            let depth = rig
                .iter()
                .map(|(id, s, mount)| (*id, render(s, &body.compose(mount), &w.scene)))
                .collect();
            out.push(StepData {
                agent,
                stamp,
                body,
                depth,
            });
        }
    }
    out
}

fn new_map(w: &World) -> SubmapTsdf {
    let mut map = SubmapTsdf::new(submap_params(false)).unwrap();
    let spawn = SpawnPolicy {
        max_steps: 2,
        ..SpawnPolicy::default()
    };
    map.add_agent(AgentId(0), rig(&w.rig_a), spawn).unwrap();
    map.add_agent(AgentId(1), rig(&w.rig_b), spawn).unwrap();
    map
}

/// Frames in the rig's declared order (agent 0: sensors 3, 1).
fn frames(s: &StepData) -> Vec<SensorFrame<'_>> {
    s.depth
        .iter()
        .map(|(id, d)| SensorFrame {
            sensor: *id,
            depth: d.into(),
            color: None,
        })
        .collect()
}

fn agent_step<'a>(d: &StepData, f: &'a [SensorFrame<'a>]) -> AgentStep<'a> {
    AgentStep {
        agent: d.agent,
        stamp: d.stamp,
        world_from_body: d.body,
        frames: f,
    }
}

fn snapshot(map: &SubmapTsdf) -> Vec<(SubmapId, u64, Pose3d)> {
    map.submap_ids()
        .map(|id| {
            (
                id,
                map.content_hash(id).unwrap(),
                map.submap_pose(id).unwrap(),
            )
        })
        .collect()
}

#[test]
fn tsdf_multi_agent_interleave_bitwise() -> R {
    let w = world();
    let data = steps(&w);
    // the replays below get agent 0's frames as 3, 1; the reference as 1, 3
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    assert_eq!(frames[0][0].sensor, SensorId(3));
    let sorted: Vec<Vec<SensorFrame<'_>>> = frames
        .iter()
        .map(|f| {
            let mut f = f.clone();
            f.sort_by_key(|f| f.sensor);
            f
        })
        .collect();
    let step = |i: usize| agent_step(&data[i], &frames[i]);
    let mut ws = TsdfWorkspace::default();
    // serial reference in (stamp, agent, sensor) order
    let mut order: Vec<usize> = (0..data.len()).collect();
    order.sort_by_key(|&i| (data[i].stamp, data[i].agent));
    let mut serial = new_map(&w);
    let mut spawned = 0;
    for &i in &order {
        let s = agent_step(&data[i], &sorted[i]);
        spawned += serial.integrate(&mut ws, &s)?.spawned as usize;
    }
    assert_eq!(spawned, 6, "max_steps 2: 3 submaps per agent");
    // shuffled arrival in three batches, each agent's steps in order
    let batches: [&[usize]; 3] = [&[6, 1, 0, 5], &[8, 3, 2, 7], &[9, 4]];
    let mut shuffled = new_map(&w);
    let mut ws2 = TsdfWorkspace::default();
    let mut n = 0;
    for b in batches {
        let s: Vec<AgentStep<'_>> = b.iter().map(|&i| step(i)).collect();
        n += shuffled.integrate_batch(&mut ws2, &s)?.steps;
    }
    assert_eq!(n, 10);
    // agent 1 runs ahead of agent 0 (legal: stamps only increase per
    // agent), so the global order, arena pages and slots all differ
    let mut ahead = new_map(&w);
    for i in (5..10).chain(0..5) {
        ahead.integrate(&mut ws2, &step(i))?;
    }
    let (a, b) = (snapshot(&serial), snapshot(&shuffled));
    assert_eq!(a.len(), 6);
    assert_eq!(a, b);
    assert_eq!(a, snapshot(&ahead));
    let mut mesh_a = TriangleMesh::new();
    let mut mesh_b = TriangleMesh::new();
    let mp = MeshParams::default();
    serial.extract_mesh_into(&mut ws, SubmapFilter::All, &mp, &mut mesh_a)?;
    shuffled.extract_mesh_into(&mut ws, SubmapFilter::All, &mp, &mut mesh_b)?;
    assert!(!mesh_a.triangles.is_empty());
    assert_eq!(mesh_bits(&mesh_a), mesh_bits(&mesh_b));
    ahead.extract_mesh_into(&mut ws, SubmapFilter::All, &mp, &mut mesh_b)?;
    assert_eq!(mesh_bits(&mesh_a), mesh_bits(&mesh_b));
    Ok(())
}

#[test]
fn tsdf_submap_pose_update_moves_only_target_agent() -> R {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let all: Vec<AgentStep<'_>> = (0..data.len())
        .map(|i| agent_step(&data[i], &frames[i]))
        .collect();
    let mut map = new_map(&w);
    let mut ws = TsdfWorkspace::default();
    map.integrate_batch(&mut ws, &all)?;
    let mp = MeshParams::default();
    let mut cache = SubmapMeshCache::new();
    map.update_mesh_cache(&mut ws, &mp, &mut cache)?;
    let mesh = |map: &SubmapTsdf, ws: &mut TsdfWorkspace, a: u32| {
        let mut m = TriangleMesh::new();
        map.extract_mesh_into(ws, SubmapFilter::Agents(&[AgentId(a)]), &mp, &mut m)
            .unwrap();
        m
    };
    let (a0, b0) = (mesh(&map, &mut ws, 0), mesh(&map, &mut ws, 1));
    assert!(!a0.triangles.is_empty() && !b0.triangles.is_empty());
    let hashes: Vec<_> = snapshot(&map).iter().map(|s| s.1).collect();
    // move agent 1's submaps by +1 m in x
    let moved: Vec<SubmapPose> = map
        .submap_ids()
        .filter(|id| id.agent == AgentId(1))
        .map(|id| {
            let mut p = map.submap_pose(id).unwrap();
            p.translation.x += 1.0;
            SubmapPose {
                id,
                world_from_submap: p,
            }
        })
        .collect();
    assert_eq!(moved.len(), 3);
    // an unknown id rejects the whole update
    let mut bad = moved.clone();
    bad.push(SubmapPose {
        id: SubmapId {
            agent: AgentId(1),
            seq: 99,
        },
        world_from_submap: Pose3d::IDENTITY,
    });
    assert!(matches!(
        map.set_submap_poses(&bad),
        Err(TsdfError::UnknownSubmap(_))
    ));
    assert_eq!(mesh_bits(&mesh(&map, &mut ws, 1)), mesh_bits(&b0));
    map.set_submap_poses(&moved)?;
    let (a1, b1) = (mesh(&map, &mut ws, 0), mesh(&map, &mut ws, 1));
    assert_eq!(mesh_bits(&a0), mesh_bits(&a1));
    assert_eq!(b0.vertices.len(), b1.vertices.len());
    assert!(b0.vertices.iter().zip(&b1.vertices).all(|(p, q)| {
        (q[0] - p[0] - 1.0).abs() < 1e-5 && (q[1] - p[1]).abs() < 1e-5 && (q[2] - p[2]).abs() < 1e-5
    }));
    // poses never touch the voxels
    let after: Vec<_> = snapshot(&map).iter().map(|s| s.1).collect();
    assert_eq!(hashes, after);
    // the cached meshes follow the new poses without re-meshing
    let st = map.update_mesh_cache(&mut ws, &mp, &mut cache)?;
    assert_eq!(st.remeshed_blocks, 0);
    let mut cached = TriangleMesh::new();
    cache.write_into(&map, SubmapFilter::Agents(&[AgentId(1)]), &mut cached)?;
    assert_eq!(mesh_bits(&cached), mesh_bits(&b1));
    Ok(())
}

#[test]
fn tsdf_submap_cache_with_capacity_matches_new() -> R {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let all: Vec<AgentStep<'_>> = (0..data.len())
        .map(|i| agent_step(&data[i], &frames[i]))
        .collect();
    let mut map = new_map(&w);
    let mut ws = TsdfWorkspace::default();
    map.integrate_batch(&mut ws, &all)?;
    let mp = MeshParams::default();
    let mut plain = SubmapMeshCache::new();
    let mut reserved = SubmapMeshCache::with_capacity(16, 1 << 12, 1 << 12, 64);
    let (mut a, mut b) = (TriangleMesh::new(), TriangleMesh::new());
    for cache in [&mut plain, &mut reserved] {
        let st = map.update_mesh_cache(&mut ws, &mp, cache)?;
        assert!(st.remeshed_blocks > 0);
    }
    plain.write_into(&map, SubmapFilter::All, &mut a)?;
    reserved.write_into(&map, SubmapFilter::All, &mut b)?;
    assert!(!a.triangles.is_empty());
    assert_eq!(mesh_bits(&a), mesh_bits(&b));
    // a second update finds nothing to re-mesh
    let st = map.update_mesh_cache(&mut ws, &mp, &mut reserved)?;
    assert_eq!(st.remeshed_blocks, 0);
    Ok(())
}

#[test]
fn tsdf_raycast_multi_submap_nearest() -> R {
    let cam = pinhole(48, 36, 45.0, (0.1, 4.0));
    let size = cam.sensor.size();
    let mut map = SubmapTsdf::new(submap_params(false))?;
    let one = vec![(
        SensorId(0),
        pinhole(48, 36, 45.0, (0.1, 4.0)),
        Pose3d::IDENTITY,
    )];
    map.add_agent(AgentId(0), rig(&one), SpawnPolicy::default())?;
    map.add_agent(AgentId(1), rig(&one), SpawnPolicy::default())?;
    // 1.2: a fixed block skip from an unallocated sample would land behind
    // the plane; the exit jump stops at the first step inside its block
    let far = DepthImage::from_size_val(size, 1.2f32, 1.0)?;
    let near = DepthImage::from_size_val(size, 1.0f32, 1.0)?;
    let mut ws = TsdfWorkspace::default();
    for (agent, d) in [(AgentId(0), &far), (AgentId(1), &near)] {
        let f = [SensorFrame {
            sensor: SensorId(0),
            depth: d.into(),
            color: None,
        }];
        let step = AgentStep {
            agent,
            stamp: 1,
            world_from_body: Pose3d::IDENTITY,
            frames: &f,
        };
        map.integrate(&mut ws, &step)?;
    }
    let ps = &cam.sensor;
    let rp = RaycastParams::new(&submap_params(false).layout, 0.1, 4.0)?;
    let centre = (size.height / 2) * size.width + size.width / 2;
    let mut cast = |filter: SubmapFilter<'_>| -> Result<f32, TsdfError> {
        let mut maps = RaycastMaps::new(size, false)?;
        map.raycast_into(
            &mut ws,
            ps.camera(),
            &Pose3d::IDENTITY,
            filter,
            &rp,
            &mut maps,
        )?;
        Ok(maps.depth().as_slice()[centre])
    };
    let all = cast(SubmapFilter::All)?;
    let a0 = cast(SubmapFilter::Agents(&[AgentId(0)]))?;
    assert!((all - 1.0).abs() < VOXEL, "nearest submap wins: {all}");
    assert!((a0 - 1.2).abs() < VOXEL, "filtered to agent 0: {a0}");
    let unknown = SubmapId {
        agent: AgentId(0),
        seq: 7,
    };
    assert!(matches!(
        cast(SubmapFilter::Submaps(&[unknown])),
        Err(TsdfError::UnknownSubmap(_))
    ));
    Ok(())
}

#[test]
fn tsdf_submap_isolation_and_spawn() -> R {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let mut map = new_map(&w);
    let mut ws = TsdfWorkspace::default();
    // only agent 0 integrates
    for i in 0..5 {
        let r = map.integrate(&mut ws, &agent_step(&data[i], &frames[i]))?;
        assert_eq!(r.spawned, i % 2 == 0);
        assert_eq!(r.submap.seq as usize, i / 2);
        assert_eq!(r.submap.agent, AgentId(0));
    }
    assert_eq!(map.active_submap(AgentId(1)), None);
    let (m0, m1) = (
        map.memory_bytes(Some(AgentId(0))),
        map.memory_bytes(Some(AgentId(1))),
    );
    assert_eq!((m1.blocks, m1.bytes), (0, 0));
    assert!(m0.blocks > 0 && m0.bytes > 0);
    // the agent's report sums its submaps; the whole map holds at least that
    let blocks: usize = map
        .submap_ids()
        .map(|id| map.submap_blocks(id).unwrap_or(0))
        .sum();
    assert_eq!(blocks, m0.blocks);
    let all = map.memory_bytes(None);
    assert!(all.blocks == m0.blocks && all.bytes >= m0.bytes);
    // TranslationAtSpawn: identity rotation at the spawning body position
    let id = SubmapId {
        agent: AgentId(0),
        seq: 1,
    };
    let p = map.submap_pose(id).unwrap();
    assert_eq!(p.rotation, Mat3F64::IDENTITY);
    assert_eq!(p.translation, data[2].body.translation);
    Ok(())
}

#[test]
fn tsdf_stale_and_duplicate_steps_rejected() -> R {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let step = |i: usize, stamp: u64| AgentStep {
        stamp,
        ..agent_step(&data[i], &frames[i])
    };
    let mut map = new_map(&w);
    let mut ws = TsdfWorkspace::default();
    map.integrate(&mut ws, &step(0, 10))?;
    let before = snapshot(&map);
    assert!(matches!(
        map.integrate(&mut ws, &step(1, 10)),
        Err(TsdfError::StaleStamp {
            last: 10,
            got: 10,
            ..
        })
    ));
    let r = map.integrate_batch(&mut ws, &[step(1, 30), step(2, 30)]);
    assert!(
        matches!(r, Err(TsdfError::Batch { source, .. }) if matches!(*source, TsdfError::DuplicateStep { stamp: 30, .. }))
    );
    assert_eq!(snapshot(&map), before, "a rejected batch applies nothing");
    // unknown sensor and duplicated sensor
    let d = &data[0].depth[0].1;
    let f = [SensorFrame {
        sensor: SensorId(9),
        depth: d.into(),
        color: None,
    }];
    let r = map.integrate(
        &mut ws,
        &AgentStep {
            frames: &f,
            ..step(0, 99)
        },
    );
    assert!(matches!(r, Err(TsdfError::UnknownSensor(SensorId(9)))));
    let f = [frames[0][0], frames[0][0]];
    let r = map.integrate(
        &mut ws,
        &AgentStep {
            frames: &f,
            ..step(0, 99)
        },
    );
    assert!(matches!(r, Err(TsdfError::DuplicateSensor(_))));
    assert_eq!(snapshot(&map), before);
    Ok(())
}

#[test]
fn tsdf_batch_prefix_applied() -> R {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let mut p = submap_params(false);
    p.max_submaps = 1;
    p.volume.growth = PoolGrowth::Fixed;
    let mut map = SubmapTsdf::new(p)?;
    let spawn = SpawnPolicy {
        max_steps: 1,
        ..SpawnPolicy::default()
    };
    map.add_agent(AgentId(0), rig(&w.rig_a), spawn)?;
    let s0 = agent_step(&data[0], &frames[0]);
    let s1 = agent_step(&data[1], &frames[1]);
    // input order reversed: the later step (by stamp) fails, the earlier stays
    let r = map.integrate_batch(&mut TsdfWorkspace::default(), &[s1, s0]);
    assert!(
        matches!(r, Err(TsdfError::Batch { index: 0, source }) if matches!(*source, TsdfError::TooManySubmaps { max: 1 }))
    );
    assert_eq!(map.submap_ids().count(), 1);
    Ok(())
}

fn rng(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn tsdf_stdops_fma_matches_libm() {
    let n = if cfg!(debug_assertions) {
        1 << 20
    } else {
        100_000_000
    };
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut checked = 0u64;
    for _ in 0..n {
        let v = rng(&mut s);
        let w = rng(&mut s);
        let a = f32::from_bits(v as u32);
        let b = f32::from_bits((v >> 32) as u32);
        let c = f32::from_bits(w as u32);
        if !(a.is_finite() && b.is_finite() && c.is_finite()) {
            continue;
        }
        let got = StdOps::fma(a, b, c);
        let want = libm::fmaf(a, b, c);
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "{a:e} {b:e} {c:e}"
        );
        assert_eq!(
            StdOps::sqrt(a.abs()).to_bits(),
            libm::sqrtf(a.abs()).to_bits()
        );
        checked += 1;
    }
    assert!(checked > n / 2);
}

#[test]
fn tsdf_floor_i32_matches_floor() {
    let mut vals = vec![
        0.0f32, -0.0, 0.5, -0.5, 1.5, -1.5, 4194303.5, -4194303.5, -4194304.0,
    ];
    let mut s = 7u64;
    for _ in 0..100_000 {
        let v = rng(&mut s);
        vals.push(((v >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 8.0e6);
    }
    for v in vals {
        assert_eq!(tc::floor_i32(v), v.floor() as i32, "{v}");
    }
}

#[test]
fn tsdf_signed_zero_and_colour_rules() {
    // sdf == 0 stores +0; the first observation keeps tsd exactly
    let tsd = tc::truncate(0.0, 0.08, 12.5).unwrap();
    let (t, w) = tc::update_tsdf::<StdOps>(0.0, 0, tsd, 10);
    assert_eq!(t.to_bits(), 0.0f32.to_bits());
    assert_eq!(w, 1);
    assert_eq!(tc::truncate(0.08, 0.08, 12.5), Some(1.0));
    assert_eq!(tc::truncate(-0.08, 0.08, 12.5), Some(-1.0));
    assert_eq!(tc::truncate(-0.081, 0.08, 12.5), None);
    assert_eq!(tc::truncate(f32::NAN, 0.08, 12.5), None);
    // colour rounds half up and saturates explicitly at 255
    assert_eq!(tc::round_u8(254.5), 255);
    assert_eq!(tc::round_u8(254.49), 254);
    let s = tc::update_color::<StdOps>(0, [255, 0, 128], 16);
    assert_eq!(tc::unpack_rgb(s), [255, 0, 128]);
    assert_eq!(s >> 24, 1);
    let s = tc::update_color::<StdOps>(s, [0, 255, 129], 16);
    assert_eq!(tc::unpack_rgb(s), [128, 128, 129]);
}

#[test]
fn tsdf_key_packing_round_trip() -> R {
    for c in [[0, 0, 0], [-1, 2, -3], [(1 << 20) - 1, -(1 << 20), 7]] {
        assert_eq!(BlockKey::new(c[0], c[1], c[2])?.coords(), c);
    }
    assert!(BlockKey::new(1 << 20, 0, 0).is_err());
    // ascending keys = lexicographic (x, y, z)
    assert!(BlockKey::new(-1, 5, 5)? < BlockKey::new(0, -5, -5)?);
    Ok(())
}

#[test]
fn tsdf_params_validated() {
    assert!(TsdfLayout::new(0.0, 4.0).is_err());
    assert!(TsdfLayout::new(f32::NAN, 4.0).is_err());
    assert!(TsdfLayout::new(0.02, 0.5).is_err());
    assert!(DepthRange::new(0.0, 1.0).is_err());
    assert!(DepthRange::new(1.0, 1.0).is_err());
    // 1 / min overflows f32: the projection divides by z >= min
    assert!(DepthRange::new(1e-40, 1.0).is_err());
    assert!(DepthRange::new(1e-38, 1.0).is_ok());
    let bad = TsdfParams {
        max_weight: 0,
        ..params(16)
    };
    assert!(TsdfVolume::new(TsdfLayout::new(VOXEL, 4.0).unwrap(), bad).is_err());
    let camera = PinholeCamera {
        k1: 0.1,
        ..PinholeCamera::IDENTITY
    };
    let size = ImageSize {
        width: 4,
        height: 4,
    };
    let r = PinholeSensor::new(&camera, size, DepthRange::new(0.1, 1.0).unwrap());
    assert!(matches!(r, Err(TsdfError::DistortedCamera)));
    // a reflection is not a rotation
    let mirror = Pose3d::new(
        Mat3F64::from_cols_array(&[-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        Vec3F64::new(0.0, 0.0, 0.0),
    );
    assert!(matches!(
        check_pose(&mirror),
        Err(TsdfError::InvalidTransform)
    ));
}

#[cfg(target_arch = "aarch64")]
#[test]
#[allow(unsafe_code)]
fn tsdf_fp_environment_rejected() {
    std::thread::spawn(|| {
        let cam = pinhole(8, 6, 8.0, (0.1, 4.0));
        let d = DepthImage::from_size_val(cam.sensor.size(), 1.0f32, 1.0).unwrap();
        let mut vol = volume(64);
        let mut ws = TsdfWorkspace::default();
        let old: u64;
        // SAFETY: reads FPCR, then sets flush-to-zero on this thread only;
        // restored right after the call under test.
        unsafe {
            std::arch::asm!("mrs {}, fpcr", out(reg) old);
            std::arch::asm!("msr fpcr, {}", in(reg) old | (1 << 24));
        }
        let r = vol.integrate(&mut ws, &[obs(&cam, Pose3d::IDENTITY, &d)]);
        // SAFETY: restores this thread's original FPCR.
        unsafe {
            std::arch::asm!("msr fpcr, {}", in(reg) old);
        }
        assert!(matches!(r, Err(TsdfError::FpEnvironment)));
        assert_eq!(vol.num_blocks(), 0);
    })
    .join()
    .unwrap();
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[test]
#[allow(unsafe_code)]
fn tsdf_fp_environment_rejected() {
    std::thread::spawn(|| {
        let cam = pinhole(8, 6, 8.0, (0.1, 4.0));
        let d = DepthImage::from_size_val(cam.sensor.size(), 1.0f32, 1.0).unwrap();
        let mut vol = volume(64);
        let mut ws = TsdfWorkspace::default();
        let mut old = 0u32;
        // SAFETY: reads MXCSR, then sets flush-to-zero on this thread only;
        // restored right after the call under test.
        unsafe {
            std::arch::asm!("stmxcsr dword ptr [{}]", in(reg) &mut old as *mut u32);
            let ftz = old | (1 << 15);
            std::arch::asm!("ldmxcsr dword ptr [{}]", in(reg) &ftz as *const u32);
        }
        let r = vol.integrate(&mut ws, &[obs(&cam, Pose3d::IDENTITY, &d)]);
        // SAFETY: restores this thread's original MXCSR.
        unsafe {
            std::arch::asm!("ldmxcsr dword ptr [{}]", in(reg) &old as *const u32);
        }
        assert!(matches!(r, Err(TsdfError::FpEnvironment)));
        assert_eq!(vol.num_blocks(), 0);
    })
    .join()
    .unwrap();
}

/// A fresh thread has the default environment, so the checks accept it.
#[test]
fn tsdf_fp_environment_default_accepted() {
    std::thread::spawn(|| assert!(super::fp_env_is_default()))
        .join()
        .unwrap();
}

/// Pixel indices are `u32`: a size whose `w * h` reaches `2^31` (e.g.
/// exactly `2^32`, which wraps to 0) is refused up front.
#[test]
fn tsdf_image_pixel_count_fits_u32() {
    use super::sensor::check_image_size;
    let size = |width, height| ImageSize { width, height };
    assert!(check_image_size(size(1 << 24, 127)).is_ok());
    assert!(check_image_size(size(1, 1 << 24)).is_ok());
    for (w, h) in [
        (1 << 24, 128),
        (1 << 16, 1 << 16),
        (1 << 24, 256),
        (1 << 24, 1 << 24),
    ] {
        assert!(
            matches!(
                check_image_size(size(w, h)),
                Err(TsdfError::InvalidParameter { field: "size", .. })
            ),
            "{w}x{h}"
        );
    }
}

// Every pixel the full march (from depth_min) hits is hit within its range
// map span, at most a voxel away: blocks straddle the near plane (the
// sphere around z = 0.1) and leave the image (the sphere past the left edge).
// The span may also hit where the full march misses (its samples differ).
#[test]
fn tsdf_raycast_range_map_is_conservative() -> R {
    for depth_min in [0.1, 0.0] {
        range_map_is_conservative(depth_min)?;
    }
    Ok(())
}

fn range_map_is_conservative(depth_min: f32) -> R {
    let cam = pinhole(160, 120, 140.0, (0.1, 4.0));
    let scene = [
        tilted_plane(),
        Surface::Sphere {
            centre: [-0.45, 0.0, 0.9],
            radius: 0.2,
        },
        Surface::Sphere {
            centre: [0.05, 0.03, 0.12],
            radius: 0.06,
        },
    ];
    // `vol` and `twin`: same geometry, different colours.
    let (mut vol, mut twin) = (volume(16384), volume(16384));
    let mut ws = TsdfWorkspace::default();
    for p in [
        pose(0.0, 0.0, 0.0, [0.0, 0.0, -0.3]),
        pose(0.0, 0.1, 0.0, [0.05, 0.0, -0.2]),
        Pose3d::IDENTITY,
    ] {
        let d = render(&cam, &p, &scene);
        for (v, seed) in [(&mut vol, 0), (&mut twin, 7)] {
            let c = color_image(cam.sensor.size(), seed);
            let o = SensorObservation {
                color: Some(&c),
                ..obs(&cam, p, &d)
            };
            v.integrate(&mut ws, &[o])?;
        }
    }
    let ps = &cam.sensor;
    let rp = RaycastParams::new(vol.layout(), depth_min, 4.0)?;
    let mut maps = RaycastMaps::new(ps.size(), false)?;
    vol.raycast_into(ps.camera(), &Pose3d::IDENTITY, &rp, &mut maps)?;
    let k = raycast::check_raycast(ps.camera(), ps.size(), &rp, false)?;
    let core = raycast::core_params_composed(vol.layout(), &k, &Pose3d::IDENTITY, &rp)?;
    let w = ps.size().width;
    let (mut hits, mut near, mut edge) = (0, 0, 0);
    for (i, &z) in maps.depth().as_slice().iter().enumerate() {
        let (px, py) = ((i % w) as u32, (i / w) as u32);
        let Some(full) = tc::raycast_pixel::<StdOps, _>(&core, &vol.view(), px, py) else {
            continue;
        };
        assert!(
            (z - full.z).abs() <= VOXEL,
            "pixel ({px}, {py}): {z} vs {}",
            full.z
        );
        hits += 1;
        near += usize::from(full.z < 0.2);
        edge += usize::from(px == 0);
    }
    assert!(hits > 0 && near > 0 && edge > 0, "{hits} {near} {edge}");
    // The interleaved march is bit-for-bit the per-pixel serial one.
    let tw = tc::range_tiles(w as u32, 1).0;
    let normals = maps.normals().as_slice();
    for (i, &z) in maps.depth().as_slice().iter().enumerate() {
        let (px, py) = ((i % w) as u32, (i / w) as u32);
        let t = tc::range_tile_index(px, py, tw);
        let e = [maps.tiles[t], maps.tiles[t + 1]];
        let want = tc::tile_span::<StdOps>(&core, e).and_then(|(z0, z1)| {
            tc::raycast_pixel_span::<StdOps, _>(&core, &vol.view(), px, py, z0, z1)
        });
        let (wz, wn) = want.map_or((0.0, [0.0; 3]), |h| (h.z, h.normal));
        assert_eq!(z.to_bits(), wz.to_bits(), "pixel ({px}, {py})");
        for a in 0..3 {
            assert_eq!(normals[3 * i + a].to_bits(), wn[a].to_bits());
        }
    }
    // Several views: a second volume, and `twin` (ties with `vol`: the lower
    // view wins, seen in the colour).
    let mut vol2 = volume(16384);
    let p2 = pose(0.0, -0.1, 0.0, [-0.05, 0.02, -0.25]);
    vol2.integrate(&mut ws, &[obs(&cam, p2, &render(&cam, &p2, &scene[..2]))])?;
    let shift = pose(0.0, 0.0, 0.0, [0.0, 0.0, 0.03]);
    let rps = [
        core,
        raycast::core_params_composed(vol2.layout(), &k, &shift, &rp)?,
        core,
    ];
    let views = [vol.view(), vol2.view(), twin.view()];
    let rpc = RaycastParams { colors: true, ..rp };
    let mut maps = RaycastMaps::new(ps.size(), true)?;
    raycast::raycast_views(
        ps.size(),
        &rps,
        |v| views[v],
        raycast::maps_out(&rpc, &mut maps)?,
    )?;
    let (verts, normals) = (maps.vertices().as_slice(), maps.normals().as_slice());
    let colors = maps.colors().ok_or("colors")?.as_slice();
    let (mut won, mut seen) = ([0usize; 3], 0);
    for (i, &z) in maps.depth().as_slice().iter().enumerate() {
        let (px, py) = ((i % w) as u32, (i / w) as u32);
        let t = tc::range_tile_index(px, py, tw);
        let e = [maps.tiles[t], maps.tiles[t + 1]];
        let mut best: Option<(tc::RayHit, usize)> = None;
        for (v, rpv) in rps.iter().enumerate() {
            let Some((z0, z1)) = tc::tile_span::<StdOps>(rpv, e) else {
                continue;
            };
            if let Some(h) = tc::raycast_pixel_span::<StdOps, _>(rpv, &views[v], px, py, z0, z1)
                && best.as_ref().is_none_or(|(b, _)| h.z < b.z)
            {
                best = Some((h, v));
            }
        }
        let (wz, wv, wn, wc) = best.map_or((0.0, [0.0; 3], [0.0; 3], [0; 3]), |(h, v)| {
            won[v] += 1;
            let c = raycast::hit_color(&views[v], &rps[v], h.point);
            seen += usize::from(v == 0 && c != raycast::hit_color(&views[2], &rps[2], h.point));
            (h.z, h.vertex, h.normal, c)
        });
        assert_eq!(z.to_bits(), wz.to_bits(), "pixel ({px}, {py})");
        assert_eq!(colors[3 * i..3 * i + 3], wc, "pixel ({px}, {py})");
        for a in 0..3 {
            assert_eq!(verts[3 * i + a].to_bits(), wv[a].to_bits());
            assert_eq!(normals[3 * i + a].to_bits(), wn[a].to_bits());
        }
    }
    // `seen`: ties where view 2 winning would change the colour
    assert!(
        won[0] > 0 && won[1] > 0 && won[2] == 0 && seen > 0,
        "{won:?} {seen}"
    );
    // Step caps that cut rays short take `ray_step`'s limit exit.
    for cap in [1, 2, 5, 17] {
        let rps = rps.map(|mut r| {
            r.max_steps = cap;
            r
        });
        raycast::raycast_views(
            ps.size(),
            &rps,
            |v| views[v],
            raycast::maps_out(&rp, &mut maps)?,
        )?;
        for (i, &z) in maps.depth().as_slice().iter().enumerate() {
            let (px, py) = ((i % w) as u32, (i / w) as u32);
            let t = tc::range_tile_index(px, py, tw);
            let e = [maps.tiles[t], maps.tiles[t + 1]];
            let mut best: Option<f32> = None;
            for (v, rpv) in rps.iter().enumerate() {
                let Some((z0, z1)) = tc::tile_span::<StdOps>(rpv, e) else {
                    continue;
                };
                if let Some(h) = tc::raycast_pixel_span::<StdOps, _>(rpv, &views[v], px, py, z0, z1)
                    && best.is_none_or(|b| h.z < b)
                {
                    best = Some(h.z);
                }
            }
            assert_eq!(
                z.to_bits(),
                best.unwrap_or(0.0).to_bits(),
                "cap {cap} ({px}, {py})"
            );
        }
    }
    Ok(())
}

// `block_range` bounds every march sample: a sample of pixel (px, py) at
// camera z lies in a block whose footprint holds the pixel's tile and z.
// Random pixels and depths, so blocks straddle the near plane and leave the
// image; `depth_min` 0 takes the whole-image branch, and a camera on a block
// corner looking down -z gives -0 corner depths.
#[test]
fn tsdf_block_range_bounds_samples() -> R {
    for depth_min in [0.1, 0.0] {
        block_range_bounds_samples(depth_min)?;
    }
    Ok(())
}

fn block_range_bounds_samples(depth_min: f32) -> R {
    let (w, h) = (97u32, 61u32);
    let cam = pinhole(w as usize, h as usize, 70.0, (0.1, 4.0));
    let layout = TsdfLayout::new(VOXEL, 4.0)?;
    let rp = RaycastParams::new(&layout, depth_min, 3.0)?;
    let k = raycast::check_raycast(cam.sensor.camera(), cam.sensor.size(), &rp, false)?;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut checked = 0;
    for p in [
        Pose3d::IDENTITY,
        pose(0.3, -0.2, 0.1, [0.13, -0.07, 0.31]),
        pose(-0.5, 0.9, 0.2, [-0.4, 0.2, 0.05]),
        pose(3.0, 0.2, 0.1, [0.0, 0.0, 0.0]),
    ] {
        let core = raycast::core_params_composed(&layout, &k, &p, &rp)?;
        for _ in 0..20_000 {
            let (px, py) = ((rnd() * w as f32) as u32, (rnd() * h as f32) as u32);
            let z = depth_min + (3.0 - depth_min) * rnd() * rnd();
            let xn = (px as f32 - core.cx) * core.inv_fx;
            let yn = (py as f32 - core.cy) * core.inv_fy;
            let d = tc::rot::<StdOps>(&core.volume_from_camera.r, [xn, yn, 1.0]);
            let t = core.volume_from_camera.t;
            let q = [0, 1, 2].map(|a| d[a].mul_add(z, t[a]));
            let g = tc::voxel_from_point(q, core.inv_voxel).unwrap();
            let l = tc::BLOCK_LOG2;
            let key = tc::pack_block_key([g[0] >> l, g[1] >> l, g[2] >> l]);
            let (r, e) = tc::block_range::<StdOps>(&core, key, w, h).unwrap();
            let (tx, ty) = (px / tc::RANGE_TILE, py / tc::RANGE_TILE);
            assert!(
                r[0] <= tx && tx <= r[2] && r[1] <= ty && ty <= r[3],
                "{px} {py} {z}"
            );
            // the raw range, clamped to [depth_min, depth_max] (1e-4: f32
            // rounding of the sample's own camera z)
            let (lo, hi) = (f32::from_bits(!e[0]), f32::from_bits(e[1] - 1));
            assert!(lo.is_sign_positive() && hi.is_sign_positive());
            assert!(lo - 1e-4 <= z && z <= hi + 1e-4, "{z} not in [{lo}, {hi}]");
            // the span starts on the full march's lattice, below the range
            let (z0, _) = tc::tile_span::<StdOps>(&core, e).unwrap();
            let k = (z0 - depth_min) / VOXEL;
            assert!((k - k.round()).abs() < 1e-3 && z0 <= lo, "{z0} {lo}");
            checked += 1;
        }
    }
    assert_eq!(checked, 80_000);
    Ok(())
}
