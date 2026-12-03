//! TSDF tests: analytic renders, determinism, weight cap, invalid input,
//! multi-sensor order, numerics of the core.

use std::collections::BTreeSet;

use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_image::{Image, ImageSize};
use kornia_oxide_kernels::tsdf_core::{self as tc, F32Ops};

use super::*;
use crate::camera::PinholeCamera;
use crate::depth::DepthImage;
use crate::pose::Pose3d;

type R = Result<(), Box<dyn std::error::Error>>;

mod neon;
mod pin_core;
mod pin_integrate;
mod touch_par;

const VOXEL: f32 = 0.02;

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
