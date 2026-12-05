//! `TsdfKernel::Simd` (NEON plus rayon over blocks on aarch64, parallel
//! scalar elsewhere) against the serial scalar reference, bit for bit: block
//! keys, every voxel's bits, counters. Scenes: analytic renders,
//! stress inputs where fused and unfused arithmetic differ, image widths of
//! every residue mod 4, multi-sensor steps, multi-agent batches and
//! (ignored by default, needs `KORNIA_TSDF_REPLICA`) 20 Replica room0
//! frames.

use super::*;

/// The first voxel whose bits differ between `a` and `b` (labelled
/// `names`), for the failure message.
pub(super) fn first_diff(a: &TsdfVolume, b: &TsdfVolume, names: [&str; 2]) -> Option<String> {
    if !a.block_keys().eq(b.block_keys()) {
        return Some("block keys differ".into());
    }
    for key in a.block_keys() {
        let (Some(va), Some(vb)) = (a.block(key), b.block(key)) else {
            return Some(format!("block {:?} listed but not readable", key.coords()));
        };
        for i in 0..va.tsdf.len() {
            let rgb = |v: &BlockView<'_>| v.rgbw.map(|c| c[i]);
            if va.tsdf[i].to_bits() != vb.tsdf[i].to_bits()
                || va.weight[i] != vb.weight[i]
                || rgb(&va) != rgb(&vb)
            {
                return Some(format!(
                    "block {:?} voxel {i}: {} ({}, {}, {:?}) {} ({}, {}, {:?})",
                    key.coords(),
                    names[0],
                    va.tsdf[i],
                    va.weight[i],
                    rgb(&va),
                    names[1],
                    vb.tsdf[i],
                    vb.weight[i],
                    rgb(&vb)
                ));
            }
        }
    }
    None
}

/// A shared 4-worker pool: `Simd` runs one block per task inside it.
fn shared_pool() -> &'static crate::parallel::ThreadPool {
    static POOL: std::sync::OnceLock<crate::parallel::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        crate::parallel::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("rayon pool")
    })
}

/// Integrates `steps` into fresh volumes with `Scalar`, `Simd` outside a
/// pool (serial NEON) and `Simd` inside one (parallel), and checks the
/// counters of every step and the final bits match; returns the voxel
/// updates (so callers can require a non-vacuous scene).
fn same(
    label: &str,
    volume: impl Fn() -> TsdfVolume,
    steps: &[Vec<SensorObservation<'_>>],
) -> Result<u64, Box<dyn std::error::Error>> {
    let (mut a, mut b, mut c) = (volume(), volume(), volume());
    let mut wa = TsdfWorkspace::new(TsdfKernel::Scalar);
    let mut wb = TsdfWorkspace::new(TsdfKernel::Simd);
    let mut wc = TsdfWorkspace::new(TsdfKernel::Simd);
    let mut updated = 0;
    for (k, s) in steps.iter().enumerate() {
        let sa = a.integrate(&mut wa, s)?;
        let sb = b.integrate(&mut wb, s)?;
        let sc = shared_pool().install(|| c.integrate(&mut wc, s))?;
        assert_eq!(sa, sb, "{label} step {k}: counters (serial)");
        assert_eq!(sa, sc, "{label} step {k}: counters (pool)");
        updated += sa.updated_voxels;
    }
    for (name, v) in [("serial", &b), ("pool", &c)] {
        if let Some(d) = first_diff(&a, v, ["scalar", "simd"]) {
            panic!("{label} {name}: {d}");
        }
        assert_eq!(a.content_hash(), v.content_hash(), "{label} {name}");
    }
    assert!(a.num_blocks() > 0, "{label}: no blocks");
    eprintln!(
        "{label}: {} blocks, {updated} voxel updates",
        a.num_blocks()
    );
    Ok(updated)
}

pub(super) fn with_color<'a>(
    o: SensorObservation<'a>,
    c: &'a Image<u8, 3>,
) -> SensorObservation<'a> {
    SensorObservation {
        color: Some(c),
        ..o
    }
}

#[test]
fn tsdf_integrate_neon_matches_scalar_analytic() -> R {
    // three views of a plane and a sphere, colour on
    let cam = pinhole(160, 120, 150.0, (0.1, 4.0));
    let scene = [
        tilted_plane(),
        Surface::Sphere {
            centre: [0.1, 0.0, 1.0],
            radius: 0.2,
        },
    ];
    let poses: Vec<Pose3d> = (0..3)
        .map(|k| {
            let f = k as f64;
            pose(
                0.02 * f,
                -0.05 * f,
                0.01 * f,
                [0.05 * f, -0.02 * f, 0.03 * f],
            )
        })
        .collect();
    let depths: Vec<_> = poses.iter().map(|p| render(&cam, p, &scene)).collect();
    let colors: Vec<_> = (0..3).map(|k| color_image(cam.sensor.size(), k)).collect();
    let steps: Vec<Vec<_>> = (0..3)
        .map(|k| vec![with_color(obs(&cam, poses[k], &depths[k]), &colors[k])])
        .collect();
    let n = same("pinhole", || volume(4096), &steps)?;
    assert!(n > 100_000, "pinhole: {n} updates");
    Ok(())
}

/// `world_from_sensor` applied to a sensor-frame surface.
fn moved(s: Surface, p: &Pose3d) -> Surface {
    match s {
        Surface::Plane { n, c } => {
            let nw = p.rotation * Vec3F64::new(n[0], n[1], n[2]);
            let t = p.translation;
            let nw = [nw.x, nw.y, nw.z];
            Surface::Plane {
                n: nw,
                c: c + dot(nw, [t.x, t.y, t.z]),
            }
        }
        Surface::Sphere { centre, radius } => {
            let cw = p.transform_point(&Vec3F64::new(centre[0], centre[1], centre[2]));
            Surface::Sphere {
                centre: [cw.x, cw.y, cw.z],
                radius,
            }
        }
    }
}

/// Unfused `R * p + t` in `xform`'s nesting (each product rounded).
fn xform_unfused(r: &tc::Rigid, p: [f32; 3]) -> [f32; 3] {
    let row =
        |i: usize| r.r[3 * i] * p[0] + (r.r[3 * i + 1] * p[1] + (r.r[3 * i + 2] * p[2] + r.t[i]));
    [row(0), row(1), row(2)]
}

#[test]
fn tsdf_integrate_neon_matches_scalar_stress() -> R {
    // non-dyadic voxel and truncation, irrational rotation, far offset
    let layout = TsdfLayout::new(0.0137, 3.7)?;
    let new = || TsdfVolume::new(layout, params(16384)).unwrap();
    let off = [123.456, -78.9, 3.21];
    let p = pose(0.3141, -0.2718, 1.4171, off);
    let cam = pinhole(97, 61, 83.3, (0.1, 4.0));
    let local = [
        Surface::Plane {
            n: [0.0, 0.0, -1.0],
            c: -1.0,
        },
        Surface::Sphere {
            centre: [0.0, 0.0, 0.9],
            radius: 0.3,
        },
    ];
    let scene: Vec<Surface> = local.iter().map(|s| moved(*s, &p)).collect();
    let d = render(&cam, &p, &scene);
    let c = color_image(cam.sensor.size(), 7);
    let steps = vec![vec![with_color(obs(&cam, p, &d), &c)]];
    let n = same("stress", new, &steps)?;
    assert!(n > 20_000, "stress: {n} updates");

    // the inputs separate fused from unfused arithmetic
    let mut v = new();
    v.integrate(&mut TsdfWorkspace::new(TsdfKernel::Scalar), &steps[0])?;
    let sfv = rigid_from_pose(&p.inverse())?;
    let (mut total, mut differ) = (0usize, 0usize);
    for key in v.block_keys() {
        const B: usize = tc::BLOCK_DIM as usize;
        let g0 = key.coords().map(|c| c * B as i32);
        for i in 0..B * B * B {
            let g = [
                g0[0] + (i % B) as i32,
                g0[1] + (i / B % B) as i32,
                g0[2] + (i / (B * B)) as i32,
            ];
            let c = v.layout().centre_from_voxel(g);
            let fused = tc::xform::<StdOps>(&sfv.r, &sfv.t, c);
            total += 1;
            differ += (fused != xform_unfused(&sfv, c)) as usize;
        }
    }
    assert!(
        differ * 4 > total,
        "only {differ} of {total} voxel transforms differ unfused"
    );
    Ok(())
}

/// Image widths of every residue mod 4 (and odd heights): blocks straddle
/// the image border, so registers mix in-image and gated-out lanes.
#[test]
fn tsdf_integrate_neon_tails_bit_exact() -> R {
    for w in 60..64 {
        let h = 2 * (w / 3) + 1;
        let cam = pinhole(w, h, 0.9 * w as f64, (0.1, 4.0));
        let scene = [
            tilted_plane(),
            Surface::Sphere {
                centre: [0.05, 0.02, 0.8],
                radius: 0.15,
            },
        ];
        let p = pose(0.01, 0.02, 0.03, [0.003, -0.002, 0.001]);
        let d = render(&cam, &p, &scene);
        let c = color_image(cam.sensor.size(), w);
        let steps = vec![vec![with_color(obs(&cam, p, &d), &c)]];
        let label = format!("width {w}");
        assert!(same(&label, || volume(4096), &steps)? > 5_000);
    }
    Ok(())
}

#[test]
fn tsdf_integrate_neon_matches_scalar_multi_sensor() -> R {
    let cam_a = pinhole(96, 72, 90.0, (0.1, 4.0));
    let cam_b = pinhole(81, 59, 70.0, (0.1, 4.0));
    let cam_c = pinhole(67, 45, 55.0, (0.2, 4.0));
    let scene = [
        tilted_plane(),
        Surface::Sphere {
            centre: [0.0, 0.1, 1.0],
            radius: 0.2,
        },
    ];
    let mut data = Vec::new();
    for k in 0..3 {
        let f = k as f64;
        let body = pose(0.0, 0.02 * f, 0.0, [0.03 * f, 0.0, 0.01 * f]);
        let pa = body;
        let pb = body.compose(&pose(0.0, 0.15, 0.0, [-0.1, 0.0, 0.05]));
        let pc = body.compose(&pose(0.1, -0.2, 0.0, [0.0, 0.05, 0.0]));
        data.push((
            [pa, pb, pc],
            render(&cam_a, &pa, &scene),
            render(&cam_b, &pb, &scene),
            render(&cam_c, &pc, &scene),
            color_image(cam_a.sensor.size(), k),
            color_image(cam_b.sensor.size(), k + 5),
        ));
    }
    let steps: Vec<Vec<_>> = data
        .iter()
        .map(|(p, da, db, dc, ca, cb)| {
            vec![
                with_color(obs(&cam_a, p[0], da), ca),
                obs(&cam_c, p[2], dc),
                with_color(obs(&cam_b, p[1], db), cb),
            ]
        })
        .collect();
    let n = same("multi-sensor", || volume(8192), &steps)?;
    assert!(n > 50_000, "multi-sensor: {n} updates");
    Ok(())
}

/// Two agents' batches: every submap's bits and pose, per kernel.
#[test]
fn tsdf_integrate_neon_matches_scalar_multi_agent() -> R {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let all: Vec<AgentStep<'_>> = (0..data.len())
        .map(|i| agent_step(&data[i], &frames[i]))
        .collect();
    let run = |kernel| -> Result<_, TsdfError> {
        let mut map = new_map(&w);
        let mut ws = TsdfWorkspace::new(kernel);
        let r = map.integrate_batch(&mut ws, &all)?;
        Ok((snapshot(&map), r))
    };
    let (a, ra) = run(TsdfKernel::Scalar)?;
    let (b, rb) = run(TsdfKernel::Simd)?;
    let (c, rc) = shared_pool().install(|| run(TsdfKernel::Simd))?;
    assert_eq!(a.len(), 6);
    assert!(ra.stats.updated_voxels > 10_000);
    assert_eq!((&ra, &a), (&rb, &b), "serial");
    assert_eq!((&ra, &a), (&rc, &c), "pool");
    Ok(())
}

/// Root of the NICE-SLAM Replica export (holding `room0/` and
/// `cam_params.json`).
pub(super) const REPLICA_ENV: &str = "KORNIA_TSDF_REPLICA";
/// Frames used: every fifth of the first 100.
const REPLICA_FRAMES: usize = 20;
const REPLICA_STRIDE: usize = 5;

/// Room0 frame `k`: depth (u16, `scale` units per metre), colour and
/// `world_from_camera` (traj.txt is row-major camera-to-world).
pub(super) struct ReplicaFrame {
    pub(super) depth: DepthImage<u16>,
    pub(super) color: Image<u8, 3>,
    pub(super) world_from_camera: Pose3d,
}

pub(super) fn replica_frames(
    root: &std::path::Path,
    size: ImageSize,
    scale: f32,
) -> Result<Vec<ReplicaFrame>, Box<dyn std::error::Error>> {
    let room = root.join("room0");
    let traj = std::fs::read_to_string(room.join("traj.txt"))?;
    let rows: Vec<Vec<f64>> = traj
        .lines()
        .map(|l| l.split_whitespace().map(str::parse).collect())
        .collect::<Result<_, _>>()?;
    let mut out = Vec::new();
    for k in (0..REPLICA_FRAMES).map(|i| i * REPLICA_STRIDE) {
        let m = &rows[k];
        let rot =
            Mat3F64::from_cols_array(&[m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]]);
        let world_from_camera = Pose3d::new(rot, Vec3F64::new(m[3], m[7], m[11]));
        let d =
            kornia_io::png::read_image_png_mono16(room.join(format!("results/depth{k:06}.png")))?;
        let c =
            kornia_io::jpeg::read_image_jpeg_rgb8(room.join(format!("results/frame{k:06}.jpg")))?;
        if d.size() != size || c.size() != size {
            return Err(format!(
                "frame {k}: expected {size:?}, got {:?} / {:?}",
                d.size(),
                c.size()
            )
            .into());
        }
        out.push(ReplicaFrame {
            depth: DepthImage::new(Image::new(size, d.as_slice().to_vec())?, scale)?,
            color: Image::new(size, c.as_slice().to_vec())?,
            world_from_camera,
        });
    }
    Ok(out)
}

/// 20 Replica room0 frames (voxel 2 cm, colour on). Set
/// `KORNIA_TSDF_REPLICA` to the Replica root; run in release with
/// `--ignored`.
#[test]
#[ignore = "needs a local Replica room0 export (KORNIA_TSDF_REPLICA)"]
fn tsdf_integrate_neon_matches_scalar_replica() -> R {
    let root = std::env::var_os(REPLICA_ENV)
        .map(std::path::PathBuf::from)
        .ok_or("KORNIA_TSDF_REPLICA is not set")?;
    let root = root.as_path();
    // cam_params.json of the export: 1200 x 680, f = 600, depth 6553.5 / m
    let size = ImageSize {
        width: 1200,
        height: 680,
    };
    let camera = crate::camera::PinholeCamera {
        fx: 600.0,
        fy: 600.0,
        cx: 599.5,
        cy: 339.5,
        ..crate::camera::PinholeCamera::IDENTITY
    };
    let sensor = PinholeSensor::new(&camera, size, DepthRange::new(0.1, 7.0)?)?;
    let frames = replica_frames(root, size, 6553.5)?;
    let steps: Vec<Vec<_>> = frames
        .iter()
        .map(|f| {
            vec![SensorObservation {
                sensor: &sensor,
                volume_from_sensor: f.world_from_camera,
                depth: (&f.depth).into(),
                color: Some(&f.color),
            }]
        })
        .collect();
    let layout = TsdfLayout::new(0.02, 4.0)?;
    let n = same(
        "replica room0",
        || TsdfVolume::new(layout, params(1 << 16)).unwrap(),
        &steps,
    )?;
    assert!(n > 10_000_000, "replica: {n} updates");
    Ok(())
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod lanes {
    //! The core's lane functions with `NeonOps` against `StdOps`, lane by
    //! lane, on random and special inputs.

    use super::*;
    use crate::tsdf::integrate_neon::{NeonOps, Vf, Vu};

    /// xorshift64*: deterministic test inputs.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        /// Mostly uniform in `[-s, s]`, with special values mixed in.
        fn f(&mut self, s: f32) -> f32 {
            const SPECIAL: [f32; 8] = [0.0, -0.0, 1.0, -1.0, 1e-30, -1e-30, 0.5, 2.0];
            let u = self.next();
            if u.is_multiple_of(16) {
                SPECIAL[(u >> 8) as usize % SPECIAL.len()]
            } else {
                ((u >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * s
            }
        }

        fn quad(&mut self, s: f32) -> [f32; 4] {
            [self.f(s), self.f(s), self.f(s), self.f(s)]
        }
    }

    const N: usize = 1 << 16;

    #[test]
    fn tsdf_lanes_xform_neon_matches_scalar() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let r = [0.3, -0.7, 0.648, 0.9, 0.2, -0.38, -0.31, 0.68, 0.66f32];
        let t = [1.25, -0.5, 3.0f32];
        for _ in 0..N {
            let p = [rng.quad(50.0), rng.quad(50.0), rng.quad(50.0)];
            let lane = tc::xform::<NeonOps>(&r, &t, p.map(Vf::from_array)).map(Vf::to_array);
            for l in 0..4 {
                let s = tc::xform::<StdOps>(&r, &t, [p[0][l], p[1][l], p[2][l]]);
                for a in 0..3 {
                    assert_eq!(lane[a][l].to_bits(), s[a].to_bits(), "xform lane {l}");
                }
            }
        }
    }

    #[test]
    fn tsdf_lanes_update_neon_matches_scalar() {
        let mut rng = Rng(0x0123_4567_89ab_cdef);
        for _ in 0..N {
            let sdf = rng.quad(0.2);
            let (ok, tsd) = tc::truncate_lanes::<Vf>(Vf::from_array(sdf), 0.08, 12.5);
            let ok = ok.to_array();
            let tsd = tsd.to_array();
            for l in 0..4 {
                let s = tc::truncate(sdf[l], 0.08, 12.5);
                assert_eq!(ok[l] != 0, s.is_some(), "truncate gate {}", sdf[l]);
                if let Some(s) = s {
                    assert_eq!(tsd[l].to_bits(), s.to_bits(), "truncate {}", sdf[l]);
                }
            }
            let old = rng.quad(1.0);
            let w0 = [0, 1, 2, 3].map(|_| (rng.next() % 70_000).min(65_535) as u16);
            let tsd = rng.quad(1.0);
            let cap = (rng.next() % 300) as u16 + 1;
            let (t, w) = tc::update_tsdf_lanes::<NeonOps>(
                Vf::from_array(old),
                Vu::from_array(w0.map(u32::from)),
                Vf::from_array(tsd),
                cap,
            );
            let (t, w) = (t.to_array(), w.to_array());
            for l in 0..4 {
                let (st, sw) = tc::update_tsdf::<StdOps>(old[l], w0[l], tsd[l], cap);
                assert_eq!((t[l].to_bits(), w[l]), (st.to_bits(), u32::from(sw)));
            }
        }
    }
}

/// A pool of `n` workers; `start` runs on each worker thread first.
#[cfg(all(target_arch = "aarch64", feature = "rayon"))]
fn pool(
    n: usize,
    start: impl Fn(usize) + Send + Sync + 'static,
) -> Result<rayon::ThreadPool, Box<dyn std::error::Error>> {
    Ok(rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .start_handler(start)
        .build()?)
}

/// Both kernels fail alike on a page index past the allocated pages (no
/// silent 0-update).
#[test]
fn tsdf_corrupt_page_table_errors_in_both_kernels() -> R {
    let cam = pinhole(32, 24, 30.0, (0.1, 4.0));
    let d = render(&cam, &Pose3d::IDENTITY, &[tilted_plane()]);
    let pool = crate::parallel::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()?;
    for kernel in [TsdfKernel::Scalar, TsdfKernel::Simd] {
        let mut vol = volume(256);
        let mut ws = TsdfWorkspace::new(kernel);
        let o = [obs(&cam, Pose3d::IDENTITY, &d)];
        pool.install(|| vol.integrate(&mut ws, &o))?;
        vol.index.pages[0] = u32::MAX;
        let r = pool.install(|| vol.integrate(&mut ws, &o));
        assert!(
            matches!(r, Err(TsdfError::CorruptIndex)),
            "{kernel:?}: {r:?}"
        );
    }
    Ok(())
}

// Worker FP environments are set through rayon's start handler.
#[cfg(all(target_arch = "aarch64", feature = "rayon"))]
mod fp_env {
    use super::*;
    use std::sync::Mutex;

    /// Sets FPCR RMode = round-towards-zero on the calling thread.
    #[allow(unsafe_code)]
    fn round_to_zero() {
        // SAFETY: reads FPCR, then sets RMode on this (pool worker) thread only.
        unsafe {
            let old: u64;
            std::arch::asm!("mrs {}, fpcr", out(reg) old);
            std::arch::asm!("msr fpcr, {}", in(reg) old | (0b11 << 22));
        }
    }

    /// `integrate` on worker 0 of `pool` (the caller thread is default).
    fn on_worker_0(
        pool: &rayon::ThreadPool,
        vol: &mut TsdfVolume,
        ws: &mut TsdfWorkspace,
        o: &[SensorObservation<'_>],
    ) -> Option<Result<IntegrateStats, TsdfError>> {
        let cell = Mutex::new((vol, ws));
        pool.broadcast(|c| {
            (c.index() == 0).then(|| {
                let mut g = cell.lock().unwrap();
                let (v, w) = &mut *g;
                v.integrate(w, o)
            })
        })
        .into_iter()
        .flatten()
        .next()
    }

    /// A workspace that already ran outside a pool, then runs in a pool whose
    /// other workers round to zero: the workers are checked, not the
    /// workspace.
    #[test]
    fn tsdf_workers_of_a_later_pool_are_checked() -> R {
        let cam = pinhole(32, 24, 30.0, (0.1, 4.0));
        let d = render(&cam, &Pose3d::IDENTITY, &[tilted_plane()]);
        let o = [obs(&cam, Pose3d::IDENTITY, &d)];
        let mut ws = TsdfWorkspace::new(TsdfKernel::Simd);
        let mut warm = volume(256);
        warm.integrate(&mut ws, &o)?;

        let bad = pool(4, |i| {
            if i != 0 {
                round_to_zero();
            }
        })?;
        let mut vol = volume(256);
        let r = on_worker_0(&bad, &mut vol, &mut ws, &o).ok_or("worker 0 did not run")?;
        assert!(matches!(r, Err(TsdfError::FpEnvironment)), "{r:?}");
        assert_eq!(vol.num_blocks(), 0);
        // the refusal is not cached
        let r = on_worker_0(&bad, &mut vol, &mut ws, &o).ok_or("worker 0 did not run")?;
        assert!(matches!(r, Err(TsdfError::FpEnvironment)), "{r:?}");

        let good = pool(4, |_| {})?;
        let r = on_worker_0(&good, &mut vol, &mut ws, &o).ok_or("worker 0 did not run")?;
        assert!(r?.updated_voxels > 0);
        Ok(())
    }
}
