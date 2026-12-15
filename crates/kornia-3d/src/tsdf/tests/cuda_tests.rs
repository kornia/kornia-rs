//! CUDA backend against the scalar CPU reference, bit for bit: per step the
//! counters, then the whole state (block keys, the key -> pool map, epochs,
//! every voxel's bits), meshes (full and incremental), raycast maps and
//! errors. One test per kernel entry, named `<entry>_bit_exact`. Needs a CUDA
//! device and the real PTX (`cargo run -p kornia-oxide-kernels --example
//! build_ptx`).

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};

use super::neon::{first_diff, with_color};
use super::*;

fn stream() -> Arc<CudaStream> {
    CudaContext::new(0)
        .and_then(|c| c.new_stream())
        .expect("CUDA device 0")
}

fn layout() -> TsdfLayout {
    TsdfLayout::new(VOXEL, 4.0).unwrap()
}

/// A CPU (scalar) volume and its device twin with the same parameters.
struct Pair {
    cpu: TsdfVolume,
    gpu: CudaTsdfVolume,
    ws: TsdfWorkspace,
}

impl Pair {
    fn new(p: TsdfParams) -> Self {
        Self {
            cpu: TsdfVolume::new(layout(), p.clone()).unwrap(),
            gpu: CudaTsdfVolume::new(layout(), p, stream()).unwrap(),
            ws: TsdfWorkspace::new(TsdfKernel::Scalar),
        }
    }

    /// One step on both; the outcome (counters or error variant) must match.
    fn step(
        &mut self,
        label: &str,
        obs: &[SensorObservation<'_>],
    ) -> Result<IntegrateStats, String> {
        let a = self.cpu.integrate(&mut self.ws, obs);
        let b = self.gpu.integrate(obs);
        match (a, b) {
            (Ok(a), Ok(b)) => {
                assert_eq!(a, b, "{label}: counters");
                Ok(a)
            }
            (Err(a), Err(b)) => {
                assert_eq!(format!("{a:?}"), format!("{b:?}"), "{label}: error");
                Err(format!("{a:?}"))
            }
            (a, b) => panic!("{label}: cpu {a:?} vs gpu {b:?}"),
        }
    }

    /// The whole device state equals the CPU's.
    fn same(&self, label: &str) {
        let mut d = TsdfVolume::new(layout(), self.cpu.params().clone()).unwrap();
        self.gpu.download_into(&mut d).unwrap();
        let (a, b) = (&self.cpu, &d);
        assert_eq!(a.num_blocks(), b.num_blocks(), "{label}: blocks");
        assert_eq!(
            a.num_blocks(),
            self.gpu.num_blocks(),
            "{label}: device blocks"
        );
        assert!(a.block_keys().eq(b.block_keys()), "{label}: sorted keys");
        assert_eq!(a.index.pool_keys, b.index.pool_keys, "{label}: key -> pool");
        assert_eq!(a.index.modified, b.index.modified, "{label}: epochs");
        assert_eq!(a.index.epoch, b.index.epoch, "{label}: step epoch");
        assert_eq!(a.layout(), self.gpu.layout(), "{label}: layout");
        assert_eq!(a.params(), self.gpu.params(), "{label}: params");
        // at least the live voxel pages
        let page = tc::BLOCK_VOXELS * if a.params().color { 10 } else { 6 };
        assert!(
            self.gpu.memory_bytes() >= a.num_blocks() * page,
            "{label}: device bytes"
        );
        if let Some(diff) = first_diff(a, b, ["cpu", "gpu"]) {
            panic!("{label}: {diff}");
        }
        assert_eq!(a.content_hash(), b.content_hash(), "{label}: hash");
        assert_eq!(
            a.content_hash(),
            self.gpu.content_hash().unwrap(),
            "{label}: device hash"
        );
        let mut keys = Vec::new();
        self.gpu.block_keys_into(&mut keys).unwrap();
        assert!(a.block_keys().eq(keys), "{label}: device keys");
    }
}

fn u16_depth(d: &DepthImage<f32>, meter: f32) -> DepthImage<u16> {
    let data = d
        .image()
        .as_slice()
        .iter()
        .map(|&z| (z * meter).round().clamp(0.0, 65535.0) as u16)
        .collect();
    DepthImage::new(Image::new(d.size(), data).unwrap(), meter).unwrap()
}

/// Views around a sphere in front of a tilted plane.
fn views(n: usize) -> Vec<Pose3d> {
    (0..n)
        .map(|k| {
            let a = 0.15 * k as f64 - 0.2;
            pose(
                0.05 * k as f64,
                a,
                0.02 * k as f64,
                [0.3 * a, 0.05 * k as f64, -0.1 * k as f64],
            )
        })
        .collect()
}

fn scene() -> Vec<Surface> {
    vec![
        tilted_plane(),
        Surface::Sphere {
            centre: [0.05, -0.05, 0.9],
            radius: 0.2,
        },
    ]
}

/// Pinhole frames (f32 depth, u16 depth, colour) along `views`.
struct PinholeRun {
    sensor: TestSensor,
    depth: Vec<DepthImage<f32>>,
    depth_u16: Vec<DepthImage<u16>>,
    color: Vec<Image<u8, 3>>,
    poses: Vec<Pose3d>,
}

fn pinhole_run(w: usize, h: usize, n: usize) -> PinholeRun {
    let sensor = pinhole(w, h, 0.9 * w.max(h) as f64, (0.1, 4.0));
    let poses = views(n);
    let depth: Vec<_> = poses.iter().map(|p| render(&sensor, p, &scene())).collect();
    let depth_u16 = depth.iter().map(|d| u16_depth(d, 1000.0)).collect();
    let color = (0..n)
        .map(|k| color_image(sensor.sensor.size(), 7 * k))
        .collect();
    PinholeRun {
        sensor,
        depth,
        depth_u16,
        color,
        poses,
    }
}

fn pinhole_steps(label: &str, run: &PinholeRun, colour: bool) -> Pair {
    let mut pair = Pair::new(TsdfParams {
        color: colour,
        ..params(1 << 13)
    });
    for k in 0..run.poses.len() {
        let d: DepthRef<'_> = if k % 2 == 0 {
            (&run.depth[k]).into()
        } else {
            (&run.depth_u16[k]).into()
        };
        let o = obs_d(&run.sensor, run.poses[k], d);
        let o = if colour {
            with_color(o, &run.color[k])
        } else {
            o
        };
        pair.step(label, &[o]).unwrap();
        pair.same(&format!("{label} step {k}"));
    }
    pair
}

/// Pinhole integration (u16 and f32 depth, with and without colour), state
/// equal after every step.
#[test]
fn tsdf_integrate_pinhole_bit_exact() {
    let run = pinhole_run(64, 48, 5);
    for colour in [true, false] {
        let p = pinhole_steps("pinhole", &run, colour);
        assert!(p.cpu.num_blocks() > 20, "vacuous scene");
    }
}

/// Allocation of pinhole steps at edge sizes (1 x N, N x 1, odd) and with
/// samples whose band leaves the voxel domain (`out_of_range`).
#[test]
fn tsdf_touch_pinhole_bit_exact() {
    for (w, h) in [(1, 37), (41, 1), (33, 17), (7, 5)] {
        let run = pinhole_run(w, h, 3);
        pinhole_steps(&format!("touch {w}x{h}"), &run, true);
    }
    // a camera looking along +x at the voxel domain's edge: the left half of
    // the image sees 0.2 m (its band stays inside |g| < 2^22), the right
    // half 1 m (its band leaves it)
    let s = pinhole(16, 12, 14.0, (0.1, 4.0));
    let edge = (tc::G_F as f64 - 3.0) * VOXEL as f64;
    let p = pose(
        0.0,
        std::f64::consts::FRAC_PI_2,
        0.0,
        [edge - 0.5, 0.0, 0.0],
    );
    let size = s.sensor.size();
    let data = (0..size.width * size.height)
        .map(|i| {
            if i % size.width < size.width / 2 {
                0.2f32
            } else {
                1.0
            }
        })
        .collect();
    let d = DepthImage::new(Image::new(size, data).unwrap(), 1.0).unwrap();
    let mut pair = Pair::new(params(1 << 10));
    let st = pair.step("domain edge", &[obs(&s, p, &d)]).unwrap();
    assert!(
        st.out_of_range > 0 && st.out_of_range < st.valid_pixels && st.new_blocks > 0,
        "{st:?}"
    );
    pair.same("domain edge");
}

/// A miss set too small for the step: it overflows, regrows and the step
/// re-runs (growing and fixed pools); a fixed pool that is also too small
/// then fails with the exact block count.
#[test]
fn tsdf_touch_pinhole_miss_set_overflow_bit_exact() {
    let run = pinhole_run(48, 36, 2);
    for growth in [PoolGrowth::Geometric, PoolGrowth::Fixed] {
        let mut pair = Pair::new(TsdfParams {
            growth,
            ..params(1 << 13)
        });
        pair.gpu.shrink_miss_set(16).unwrap();
        for k in 0..2 {
            let o = obs(&run.sensor, run.poses[k], &run.depth[k]);
            let st = pair.step("miss overflow", &[o]).unwrap();
            assert!(k > 0 || st.new_blocks > 16, "{st:?}");
            pair.same(&format!("miss overflow {growth:?} step {k}"));
        }
        assert!(pair.gpu.miss_slots() > 16, "the miss set never regrew");
    }
    let mut small = Pair::new(TsdfParams {
        growth: PoolGrowth::Fixed,
        ..params(8)
    });
    small.gpu.shrink_miss_set(16).unwrap();
    let o = obs(&run.sensor, run.poses[0], &run.depth[0]);
    let e = small.step("miss overflow, pool full", &[o]).unwrap_err();
    assert!(e.contains("PoolFull"), "{e}");
    assert!(small.gpu.miss_slots() > 16, "the miss set never regrew");
    small.same("miss overflow, pool full");
}

/// Steps with three cameras (one coloured) in two orders, and an
/// empty step: fold order is slice order on both backends.
#[test]
fn tsdf_integrate_multi_sensor_bit_exact() {
    let run = pinhole_run(40, 30, 1);
    let cam2 = pinhole(24, 20, 20.0, (0.1, 4.0));
    let cam3 = pinhole(30, 22, 26.0, (0.2, 3.0));
    let p2 = pose(0.1, -0.1, 0.0, [0.1, 0.0, -0.05]);
    let d2 = render(&cam2, &p2, &scene());
    let p3 = pose(-0.1, 0.2, 0.05, [0.0, 0.0, -0.1]);
    let d3 = render(&cam3, &p3, &scene());
    for colour in [true, false] {
        let mut pair = Pair::new(TsdfParams {
            color: colour,
            ..params(1 << 13)
        });
        let a = with_color(obs(&run.sensor, run.poses[0], &run.depth[0]), &run.color[0]);
        let b = obs(&cam2, p2, &d2);
        let c = obs(&cam3, p3, &d3);
        pair.step("multi", &[a, b, c]).unwrap();
        pair.same("multi step 0");
        pair.step("multi", &[c, a, b]).unwrap();
        pair.same("multi step 1");
        pair.step("multi empty", &[]).unwrap();
        pair.same("multi empty step");
    }
}

/// Steps that each allocate (a camera sweeping sideways): the ranked pool
/// order and the merged sorted keys after every step.
fn sweep(p: TsdfParams, steps: usize) -> Pair {
    let s = pinhole(48, 36, 40.0, (0.1, 4.0));
    let mut pair = Pair::new(p);
    let mut allocating = 0;
    for k in 0..steps {
        let p = pose(0.0, 0.1 * k as f64, 0.0, [0.25 * k as f64, 0.0, 0.0]);
        let d = render(&s, &p, &scene());
        let st = pair.step("sweep", &[obs(&s, p, &d)]).unwrap();
        allocating += (k > 0 && st.new_blocks > 0) as usize;
        pair.same(&format!("sweep step {k}"));
    }
    assert!(
        allocating >= steps / 2,
        "sweep: {allocating} later steps allocate"
    );
    pair
}

#[test]
fn tsdf_rank_misses_bit_exact() {
    sweep(params(1 << 13), 6);
}

/// A fixed pool that overflows fails like the CPU's and leaves both
/// volumes unchanged; a fixed pool that fits allocates like the CPU's.
#[test]
fn tsdf_assign_misses_bit_exact() {
    let fixed = |capacity: usize| TsdfParams {
        growth: PoolGrowth::Fixed,
        ..params(capacity)
    };
    sweep(fixed(1 << 13), 3);
    let s = pinhole(48, 36, 40.0, (0.1, 4.0));
    let mut small = Pair::new(fixed(8));
    let p = Pose3d::IDENTITY;
    let d = render(&s, &p, &scene());
    let e = small.step("pool full", &[obs(&s, p, &d)]).unwrap_err();
    assert!(e.contains("PoolFull"), "{e}");
    small.same("pool full");
}

/// A hash too small for a step's misses fails with `HashFull`; the
/// rollback empties the hash again, so a small step after it matches the
/// CPU (a stale or full table would not).
#[test]
fn tsdf_hash_full_rolls_back() {
    let mut pair = Pair::new(TsdfParams {
        growth: PoolGrowth::Fixed,
        ..params(1 << 10)
    });
    pair.gpu.shrink_hash(16).unwrap();
    let p = Pose3d::IDENTITY;
    let s = pinhole(48, 36, 40.0, (0.1, 4.0));
    let d = render(&s, &p, &scene());
    let e = pair.gpu.integrate(&[obs(&s, p, &d)]).unwrap_err();
    assert!(matches!(e, TsdfError::HashFull { slots: 16 }), "{e:?}");
    pair.same("hash full");
    let s = pinhole(1, 1, 1.0, (0.1, 4.0));
    let d = render(&s, &p, &scene());
    let st = pair.step("after hash full", &[obs(&s, p, &d)]).unwrap();
    assert!(st.new_blocks > 0, "after hash full: no block");
    pair.same("after hash full");
}

#[test]
fn tsdf_merge_keys_bit_exact() {
    // repeated views add no block (the list is kept), a new view merges
    let run = pinhole_run(48, 36, 2);
    let mut pair = Pair::new(params(1 << 13));
    let o = obs(&run.sensor, run.poses[0], &run.depth[0]);
    for k in 0..3 {
        let st = pair.step("merge", &[o]).unwrap();
        assert_eq!(st.new_blocks == 0, k > 0, "step {k}: {st:?}");
        pair.same(&format!("merge step {k}"));
    }
    let o = obs(&run.sensor, run.poses[1], &run.depth[1]);
    pair.step("merge", &[o]).unwrap();
    pair.same("merge last");
}

/// Geometric growth from a tiny pool: the device buffers are re-laid out
/// and the hash rebuilt while the logical capacity follows the CPU.
#[test]
fn tsdf_rehash_bit_exact() {
    sweep(params(4), 5);
    let mut pair = sweep(params(16), 2);
    let bytes = pair.gpu.memory_bytes();
    pair.cpu.reserve(5000).unwrap();
    pair.gpu.reserve(5000).unwrap();
    pair.same("reserve");
    assert!(pair.gpu.memory_bytes() > bytes, "reserve: device bytes");
    let s = pinhole(48, 36, 40.0, (0.1, 4.0));
    let p = pose(0.0, -0.3, 0.0, [-0.4, 0.0, 0.0]);
    let d = render(&s, &p, &scene());
    pair.step("after reserve", &[obs(&s, p, &d)]).unwrap();
    pair.same("after reserve");
}

fn sentinel_maps(size: ImageSize, colors: bool) -> RaycastMaps {
    let mut m = RaycastMaps::new(size, colors).unwrap();
    m.depth.as_slice_mut().fill(f32::from_bits(0x7fc0_dead));
    m.vertices.as_slice_mut().fill(f32::from_bits(0x7fc0_beef));
    m.normals.as_slice_mut().fill(-1.0);
    if let Some(c) = m.colors.as_mut() {
        c.as_slice_mut().fill(0xa5);
    }
    m
}

type MapBits = (Vec<u32>, Vec<u32>, Vec<u32>, Option<Vec<u8>>);

fn maps_bits(m: &RaycastMaps) -> MapBits {
    let f = |s: &[f32]| s.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    (
        f(m.depth().as_slice()),
        f(m.vertices().as_slice()),
        f(m.normals().as_slice()),
        m.colors().map(|c| c.as_slice().to_vec()),
    )
}

fn bits(s: &[f32]) -> Vec<u32> {
    s.iter().map(|x| x.to_bits()).collect()
}

fn raycast_same(pair: &mut Pair, label: &str) {
    let colors = pair.cpu.params().color;
    for (k, (w, h)) in [(64, 48), (1, 9), (9, 1), (31, 17)].into_iter().enumerate() {
        let f = 0.9 * w.max(h) as f64;
        let cam = PinholeCamera {
            fx: f,
            fy: f,
            cx: (w as f64 - 1.0) / 2.0,
            cy: (h as f64 - 1.0) / 2.0,
            ..PinholeCamera::IDENTITY
        };
        let size = ImageSize {
            width: w,
            height: h,
        };
        let v = pose(0.03 * k as f64, 0.1, 0.0, [0.02 * k as f64, 0.0, -0.05]);
        for threshold in [1, 2] {
            let mut rp = RaycastParams::new(pair.cpu.layout(), 0.1, 3.0).unwrap();
            rp.weight_threshold = threshold;
            rp.colors = colors;
            let (mut a, mut b) = (sentinel_maps(size, colors), sentinel_maps(size, colors));
            pair.cpu.raycast_into(&cam, &v, &rp, &mut a).unwrap();
            pair.gpu.raycast_into(&cam, &v, &rp, &mut b).unwrap();
            assert_eq!(
                maps_bits(&a),
                maps_bits(&b),
                "{label} {w}x{h} threshold {threshold}"
            );
            let hits = a.depth().as_slice().iter().filter(|&&z| z > 0.0).count();
            assert!(
                w * h < 64 || threshold > 1 || hits > 0,
                "{label}: vacuous raycast"
            );
        }
    }
    // ICP pyramid: vertices and normals at each level's camera
    let cam = PinholeCamera {
        fx: 50.0,
        fy: 50.0,
        cx: 31.5,
        cy: 23.5,
        ..PinholeCamera::IDENTITY
    };
    let size = ImageSize {
        width: 64,
        height: 48,
    };
    let rp = RaycastParams::new(pair.cpu.layout(), 0.1, 3.0).unwrap();
    let mut pa = RgbdPyramid::zeroed(&cam, size, 3).unwrap();
    let mut pb = RgbdPyramid::zeroed(&cam, size, 3).unwrap();
    let v = pose(0.0, 0.05, 0.0, [0.0; 3]);
    pair.cpu.raycast_pyramid_into(&v, &rp, &mut pa).unwrap();
    pair.gpu.raycast_pyramid_into(&v, &rp, &mut pb).unwrap();
    for (la, lb) in pa.levels.iter().zip(pb.levels.iter()) {
        assert_eq!(
            bits(la.vertices.as_slice()),
            bits(lb.vertices.as_slice()),
            "{label}: level vertices"
        );
        assert_eq!(
            bits(la.normals.as_slice()),
            bits(lb.normals.as_slice()),
            "{label}: level normals"
        );
    }
}

#[test]
fn tsdf_raycast_bit_exact() {
    let run = pinhole_run(64, 48, 4);
    for colour in [true, false] {
        let mut p = pinhole_steps("raycast", &run, colour);
        raycast_same(&mut p, "raycast");
    }
    // the block-skip exit DDA: a fronto-parallel plane at
    // 1.2 m seen from 0.1 m
    let s = pinhole(32, 24, 30.0, (0.1, 4.0));
    let plane = Surface::Plane {
        n: [0.0, 0.0, -1.0],
        c: -1.2,
    };
    let d = render(&s, &Pose3d::IDENTITY, &[plane]);
    let mut pair = Pair::new(params(1 << 12));
    pair.step("back-off", &[obs(&s, Pose3d::IDENTITY, &d)])
        .unwrap();
    raycast_same(&mut pair, "back-off");
    // the reproducer's own view: every ray of the integrated camera hits
    let ph = &s.sensor;
    let rp = RaycastParams::new(pair.cpu.layout(), 0.1, 3.0).unwrap();
    let size = ph.size();
    let (mut a, mut b) = (sentinel_maps(size, false), sentinel_maps(size, false));
    let cam = ph.camera().clone();
    pair.cpu
        .raycast_into(&cam, &Pose3d::IDENTITY, &rp, &mut a)
        .unwrap();
    pair.gpu
        .raycast_into(&cam, &Pose3d::IDENTITY, &rp, &mut b)
        .unwrap();
    assert_eq!(maps_bits(&a), maps_bits(&b), "back-off view");
    let centre = a.depth().as_slice()[12 * 32 + 16];
    assert!((centre - 1.2).abs() < 0.02, "back-off centre ray: {centre}");
}

/// The range map (per tile, the camera-z span of the blocks in view) that a
/// raycast marches over: one volume at sizes with partial tiles, then several
/// submaps merged into one map. A span that is too wide can leave the rendered
/// maps equal, so `tsdf_raycast_bit_exact` may miss it.
#[test]
fn tsdf_ray_range_bit_exact() {
    let empty = |tiles: &[u32]| tiles.iter().filter(|&&t| t == 0).count();
    let run = pinhole_run(64, 48, 2);
    let mut pair = pinhole_steps("ray range", &run, false);
    let rp = RaycastParams::new(pair.cpu.layout(), 0.1, 3.0).unwrap();
    // the last view is turned until some of its tiles see no block
    for (w, h, yaw) in [
        (64, 48, 0.1),
        (1, 9, 0.1),
        (9, 1, 0.1),
        (31, 17, 0.1),
        (64, 48, 0.9),
    ] {
        let label = format!("ray range {w}x{h} yaw {yaw}");
        let view = pinhole(w, h, 0.9 * w.max(h) as f64, (0.1, 4.0)).sensor;
        let (cam, size) = (view.camera(), view.size());
        let v = pose(0.0, yaw, 0.0, [0.02, 0.0, -0.05]);
        let (mut a, mut b) = (sentinel_maps(size, false), sentinel_maps(size, false));
        pair.cpu.raycast_into(cam, &v, &rp, &mut a).unwrap();
        pair.gpu.raycast_into(cam, &v, &rp, &mut b).unwrap();
        assert_eq!(a.tiles, pair.gpu.range_map(size).unwrap(), "{label}");
        let n = empty(&a.tiles);
        assert!(n < a.tiles.len(), "{label}: no block in view");
        assert_eq!(n > 0, yaw > 0.5, "{label}: {n} empty words");
    }

    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let all: Vec<AgentStep<'_>> = data
        .iter()
        .zip(&frames)
        .map(|(d, f)| agent_step(d, f))
        .collect();
    let mut cpu = cpu_map(&w, false);
    let mut gpu = gpu_map(&w, submap_params(false));
    let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    cpu.integrate_batch(&mut ws, &all).unwrap();
    gpu.integrate_batch(&all).unwrap();
    assert!(cpu.submap_ids().count() > 1, "one submap only");
    let view = pinhole(64, 48, 50.0, (0.1, 4.0)).sensor;
    let (cam, size) = (view.camera(), view.size());
    let v = pose(0.0, 0.05, 0.0, [0.05, 0.0, -0.02]);
    let only_b = [AgentId(1)];
    let maps = [SubmapFilter::All, SubmapFilter::Agents(&only_b)].map(|filter| {
        let (mut a, mut b) = (sentinel_maps(size, false), sentinel_maps(size, false));
        cpu.raycast_into(&mut ws, cam, &v, filter, &rp, &mut a)
            .unwrap();
        gpu.raycast_into(cam, &v, filter, &rp, &mut b).unwrap();
        let at = format!("submaps, {filter:?}");
        assert_eq!(a.tiles, gpu.range_map(size).unwrap(), "{at}");
        assert!(empty(&a.tiles) < a.tiles.len(), "{at}: no block in view");
        a.tiles
    });
    assert_ne!(
        maps[0], maps[1],
        "agent 0's submaps add nothing to the view"
    );
}

/// Raycast errors match the CPU's.
#[test]
fn tsdf_raycast_rejects_bad_input_like_cpu() {
    let run = pinhole_run(32, 24, 1);
    let mut pair = pinhole_steps("bad raycast", &run, false);
    let cam = PinholeCamera {
        fx: 30.0,
        fy: 30.0,
        cx: 15.5,
        cy: 11.5,
        ..PinholeCamera::IDENTITY
    };
    let size = ImageSize {
        width: 32,
        height: 24,
    };
    let good = RaycastParams::new(pair.cpu.layout(), 0.1, 3.0).unwrap();
    let scaled = Pose3d::new(
        kornia_algebra::Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, 2.0)),
        Vec3F64::ZERO,
    );
    let distorted = PinholeCamera {
        k1: 0.1,
        ..cam.clone()
    };
    let cases = [
        ("pose", &cam, scaled, good),
        ("distortion", &distorted, Pose3d::IDENTITY, good),
        (
            "colours without storage",
            &cam,
            Pose3d::IDENTITY,
            RaycastParams {
                colors: true,
                ..good
            },
        ),
        (
            "weight threshold",
            &cam,
            Pose3d::IDENTITY,
            RaycastParams {
                weight_threshold: 0,
                ..good
            },
        ),
    ];
    for (label, c, p, rp) in cases {
        let mut a = RaycastMaps::new(size, rp.colors).unwrap();
        let mut b = RaycastMaps::new(size, rp.colors).unwrap();
        let ea = pair.cpu.raycast_into(c, &p, &rp, &mut a);
        let eb = pair.gpu.raycast_into(c, &p, &rp, &mut b);
        assert!(ea.is_err(), "{label}");
        assert_eq!(format!("{ea:?}"), format!("{eb:?}"), "{label}");
    }
}

fn junk_mesh() -> TriangleMesh {
    TriangleMesh {
        vertices: vec![[f32::NAN; 3]; 17],
        normals: vec![[7.0; 3]; 5],
        colors: vec![[1; 3]; 3],
        triangles: vec![[9; 3]; 11],
    }
}

fn mesh_same(pair: &mut Pair, label: &str) {
    let colour = pair.cpu.params().color;
    for normals in [true, false] {
        for colors in [false, colour] {
            for weight_threshold in [1, 2] {
                let mp = MeshParams {
                    weight_threshold,
                    normals,
                    colors,
                };
                let (mut a, mut b) = (junk_mesh(), junk_mesh());
                pair.cpu
                    .extract_mesh_into(&mut pair.ws, &mp, &mut a)
                    .unwrap();
                pair.gpu.extract_mesh_into(&mp, &mut b).unwrap();
                assert!(!a.triangles.is_empty(), "{label}: vacuous mesh");
                assert_eq!(mesh_bits(&a), mesh_bits(&b), "{label} {mp:?}");
            }
        }
    }
    let bad = MeshParams {
        weight_threshold: 0,
        normals: true,
        colors: false,
    };
    let mut m = TriangleMesh::new();
    let ea = pair.cpu.extract_mesh_into(&mut pair.ws, &bad, &mut m);
    let eb = pair.gpu.extract_mesh_into(&bad, &mut m);
    assert_eq!(format!("{ea:?}"), format!("{eb:?}"), "{label}: bad params");
}

#[test]
fn tsdf_mc_count_bit_exact() {
    let run = pinhole_run(64, 48, 4);
    for colour in [true, false] {
        let mut p = pinhole_steps("mesh", &run, colour);
        mesh_same(&mut p, "mesh");
    }
}

#[test]
fn tsdf_mc_emit_bit_exact() {
    let run = pinhole_run(57, 43, 3);
    let mut p = pinhole_steps("mesh plain", &run, false);
    let bytes = p.gpu.memory_bytes();
    mesh_same(&mut p, "mesh plain");
    assert!(p.gpu.memory_bytes() > bytes, "mesh: device bytes");
    let run = pinhole_run(48, 36, 3);
    let mut p = pinhole_steps("mesh colour", &run, true);
    mesh_same(&mut p, "mesh colour");
}

/// Incremental meshing on the device equals the CPU cache and the full
/// mesh after every step (normals on: 27 neighbours; off: 8).
#[test]
fn tsdf_mc_dirty_bit_exact() {
    let run = pinhole_run(48, 36, 5);
    for normals in [true, false] {
        let mp = MeshParams {
            weight_threshold: 1,
            normals,
            colors: true,
        };
        let mut pair = Pair::new(params(1 << 13));
        let (mut ca, mut cb) = (BlockMeshCache::new(), BlockMeshCache::new());
        for k in 0..run.poses.len() {
            let o = with_color(obs(&run.sensor, run.poses[k], &run.depth[k]), &run.color[k]);
            pair.step("dirty", &[o]).unwrap();
            let sa = pair
                .cpu
                .update_mesh_cache(&mut pair.ws, &mp, &mut ca)
                .unwrap();
            let sb = pair.gpu.update_mesh_cache(&mp, &mut cb).unwrap();
            assert_eq!(sa, sb, "dirty step {k}: stats");
            let (mut ma, mut mb, mut full) = (junk_mesh(), junk_mesh(), TriangleMesh::new());
            ca.write_into(&mut ma).unwrap();
            cb.write_into(&mut mb).unwrap();
            pair.gpu.extract_mesh_into(&mp, &mut full).unwrap();
            assert_eq!(mesh_bits(&ma), mesh_bits(&mb), "dirty step {k}: cache");
            assert_eq!(mesh_bits(&mb), mesh_bits(&full), "dirty step {k}: full");
            // no new step: nothing to re-mesh
            let again = pair.gpu.update_mesh_cache(&mp, &mut cb).unwrap();
            assert_eq!(again.remeshed_blocks, 0, "dirty step {k}: idle update");
        }
    }
}

/// A download keeps a fixed destination's capacity and fails, leaving it
/// unchanged, when the blocks do not fit; a growing one grows.
#[test]
fn tsdf_download_into_keeps_fixed_capacity() {
    let run = pinhole_run(48, 36, 1);
    let mut gpu = CudaTsdfVolume::new(layout(), params(1 << 13), stream()).unwrap();
    let fixed = TsdfParams {
        growth: PoolGrowth::Fixed,
        ..params(8)
    };
    let mut dst = TsdfVolume::new(layout(), fixed).unwrap();
    gpu.download_into(&mut dst).unwrap();
    assert_eq!((dst.index.capacity, dst.pools.capacity), (8, 8), "empty");
    gpu.integrate(&[obs(&run.sensor, run.poses[0], &run.depth[0])])
        .unwrap();
    let n = gpu.num_blocks();
    assert!(n > 8, "vacuous scene");
    let hash = dst.content_hash();
    let e = gpu.download_into(&mut dst).unwrap_err();
    assert!(
        matches!(e, TsdfError::PoolFull { capacity: 8, needed } if needed == n),
        "{e:?}"
    );
    assert_eq!(dst.num_blocks(), 0, "failed download: blocks");
    assert_eq!(dst.content_hash(), hash, "failed download: hash");
    assert_eq!(dst.index.capacity, 8, "failed download: capacity");
    let mut grown = TsdfVolume::new(layout(), params(8)).unwrap();
    gpu.download_into(&mut grown).unwrap();
    assert_eq!(grown.num_blocks(), n, "geometric");
}

/// A download replaces the content at the same epoch: the destination's
/// mesh cache must not keep the replaced blocks' meshes.
#[test]
fn tsdf_download_into_resets_mesh_cache() {
    let run = pinhole_run(48, 36, 2);
    let mp = MeshParams {
        weight_threshold: 1,
        normals: true,
        colors: true,
    };
    let mut dst = TsdfVolume::new(layout(), params(1 << 13)).unwrap();
    let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    let mut cache = BlockMeshCache::new();
    let mut fulls = Vec::new();
    for color in &run.color {
        let mut gpu = CudaTsdfVolume::new(layout(), params(1 << 13), stream()).unwrap();
        let o = with_color(obs(&run.sensor, run.poses[0], &run.depth[0]), color);
        gpu.integrate(&[o]).unwrap();
        gpu.download_into(&mut dst).unwrap();
        dst.update_mesh_cache(&mut ws, &mp, &mut cache).unwrap();
        let (mut cached, mut full) = (junk_mesh(), TriangleMesh::new());
        cache.write_into(&mut cached).unwrap();
        dst.extract_mesh_into(&mut ws, &mp, &mut full).unwrap();
        assert!(!full.triangles.is_empty(), "vacuous mesh");
        assert_eq!(mesh_bits(&cached), mesh_bits(&full), "cache after download");
        fulls.push(mesh_bits(&full));
    }
    assert_ne!(fulls[0], fulls[1], "the downloads must differ");
}

/// Invalid steps fail with the CPU's error and change neither volume.
#[test]
fn tsdf_integrate_rejects_bad_input_like_cpu() {
    let run = pinhole_run(32, 24, 2);
    let mut pair = pinhole_steps("bad input", &run, true);
    let five = ImageSize {
        width: 5,
        height: 5,
    };
    let wrong = DepthImage::new(Image::from_size_val(five, 1.0f32).unwrap(), 1.0).unwrap();
    let nan_pose = Pose3d::new(
        kornia_algebra::Mat3F64::IDENTITY,
        Vec3F64::new(f64::NAN, 0.0, 0.0),
    );
    let tiny_color = color_image(five, 0);
    let good = obs(&run.sensor, run.poses[0], &run.depth[0]);
    let cases = [
        ("size", obs(&run.sensor, run.poses[0], &wrong)),
        ("pose", obs(&run.sensor, nan_pose, &run.depth[0])),
        ("colour size", with_color(good, &tiny_color)),
    ];
    for (label, bad) in cases {
        let e = pair.step(label, &[good, bad]).unwrap_err();
        assert!(!e.is_empty(), "{label}");
        pair.same(label);
    }
    let coarse = TsdfLayout::new(2.0 * VOXEL, 4.0).unwrap();
    let mut other = TsdfVolume::new(coarse, pair.cpu.params().clone()).unwrap();
    let e = pair.gpu.download_into(&mut other).unwrap_err();
    let want = f64::from(2.0 * VOXEL);
    assert!(
        matches!(e, TsdfError::InvalidParameter { field: "dst.layout", value } if value == want),
        "{e:?}"
    );
    let plain = TsdfParams {
        color: !pair.cpu.params().color,
        ..pair.cpu.params().clone()
    };
    let mut other = TsdfVolume::new(layout(), plain).unwrap();
    let e = pair.gpu.download_into(&mut other).unwrap_err();
    assert!(
        matches!(
            e,
            TsdfError::InvalidParameter {
                field: "dst.params.color",
                ..
            }
        ),
        "{e:?}"
    );
}

/// 20 Replica room0 frames (2 cm, colour on): state, mesh and raycast. Set
/// `KORNIA_TSDF_REPLICA` to the Replica root; run in release with
/// `--ignored`.
#[test]
#[ignore = "needs a local Replica room0 export (KORNIA_TSDF_REPLICA)"]
fn tsdf_integrate_pinhole_bit_exact_replica() {
    let root = std::env::var_os(super::neon::REPLICA_ENV)
        .map(std::path::PathBuf::from)
        .expect("KORNIA_TSDF_REPLICA is not set");
    let size = ImageSize {
        width: 1200,
        height: 680,
    };
    let camera = PinholeCamera {
        fx: 600.0,
        fy: 600.0,
        cx: 599.5,
        cy: 339.5,
        ..PinholeCamera::IDENTITY
    };
    let range = DepthRange::new(0.1, 7.0).unwrap();
    let sensor = PinholeSensor::new(&camera, size, range).unwrap();
    let frames = super::neon::replica_frames(&root, size, 6553.5).unwrap();
    replica_run(&sensor, &camera, &frames);
}

fn replica_run(
    sensor: &PinholeSensor,
    camera: &PinholeCamera,
    frames: &[super::neon::ReplicaFrame],
) {
    let mut pair = Pair::new(params(1 << 16));
    let mut updated = 0;
    for (k, f) in frames.iter().enumerate() {
        let o = SensorObservation {
            sensor,
            volume_from_sensor: f.world_from_camera,
            depth: (&f.depth).into(),
            color: Some(&f.color),
        };
        updated += pair.step("replica", &[o]).unwrap().updated_voxels;
        if k % 5 == 4 {
            pair.same(&format!("replica frame {k}"));
        }
    }
    assert!(updated > 10_000_000, "replica: {updated} updates");
    let mp = MeshParams {
        weight_threshold: 1,
        normals: true,
        colors: true,
    };
    let (mut a, mut b) = (TriangleMesh::new(), TriangleMesh::new());
    pair.cpu
        .extract_mesh_into(&mut pair.ws, &mp, &mut a)
        .unwrap();
    pair.gpu.extract_mesh_into(&mp, &mut b).unwrap();
    assert_eq!(mesh_bits(&a), mesh_bits(&b), "replica: mesh");
    let mut rp = RaycastParams::new(pair.cpu.layout(), 0.1, 7.0).unwrap();
    rp.colors = true;
    let size = ImageSize {
        width: 1200,
        height: 680,
    };
    let (mut ma, mut mb) = (sentinel_maps(size, true), sentinel_maps(size, true));
    let v = frames[frames.len() / 2].world_from_camera;
    pair.cpu.raycast_into(camera, &v, &rp, &mut ma).unwrap();
    pair.gpu.raycast_into(camera, &v, &rp, &mut mb).unwrap();
    assert_eq!(maps_bits(&ma), maps_bits(&mb), "replica: raycast");
    eprintln!(
        "replica: {} blocks, {updated} updates, {} triangles",
        pair.cpu.num_blocks(),
        a.triangles.len()
    );
}

// ------------------------------------------------------------ submaps ----

fn spawn_every_two() -> SpawnPolicy {
    SpawnPolicy {
        max_steps: 2,
        ..SpawnPolicy::default()
    }
}

fn cpu_map(w: &World, color: bool) -> SubmapTsdf {
    let mut map = SubmapTsdf::new(submap_params(color)).unwrap();
    map.add_agent(AgentId(0), rig(&w.rig_a), spawn_every_two())
        .unwrap();
    map.add_agent(AgentId(1), rig(&w.rig_b), spawn_every_two())
        .unwrap();
    map
}

fn gpu_map(w: &World, params: SubmapParams) -> CudaSubmapTsdf {
    let mut map = CudaSubmapTsdf::new(params, stream()).unwrap();
    map.add_agent(AgentId(0), rig(&w.rig_a), spawn_every_two())
        .unwrap();
    map.add_agent(AgentId(1), rig(&w.rig_b), spawn_every_two())
        .unwrap();
    map
}

/// Colour images of every sensor of the steps.
fn step_colors(w: &World, data: &[StepData]) -> Vec<Vec<Image<u8, 3>>> {
    data.iter()
        .enumerate()
        .map(|(k, d)| {
            let rig = if d.agent == AgentId(0) {
                &w.rig_a
            } else {
                &w.rig_b
            };
            d.depth
                .iter()
                .map(|(id, _)| {
                    let (_, s, _) = rig.iter().find(|(i, _, _)| i == id).unwrap();
                    color_image(s.sensor.size(), 11 * k)
                })
                .collect()
        })
        .collect()
}

/// The frames of a step, with colour when `color` holds images.
fn step_frames<'a>(s: &'a StepData, c: &'a [Image<u8, 3>], color: bool) -> Vec<SensorFrame<'a>> {
    if !color {
        return frames(s);
    }
    s.depth
        .iter()
        .zip(c)
        .rev()
        .map(|((id, d), c)| SensorFrame {
            sensor: *id,
            depth: d.into(),
            color: Some(c),
        })
        .collect()
}

/// Every submap of the device map equals the CPU map's: ids, poses,
/// blocks, the key -> pool map, epochs and voxel bits.
fn same_maps(cpu: &SubmapTsdf, gpu: &CudaSubmapTsdf, label: &str) {
    let page = tc::BLOCK_VOXELS * if gpu.params().volume.color { 10 } else { 6 };
    let ids: Vec<_> = cpu.submap_ids().collect();
    assert_eq!(ids, gpu.submap_ids().collect::<Vec<_>>(), "{label}: ids");
    assert!(ids.len() > 1, "{label}: one submap only");
    for id in ids {
        assert_eq!(
            cpu.submap_pose(id),
            gpu.submap_pose(id),
            "{label} {id:?}: pose"
        );
        assert_eq!(
            cpu.submap_blocks(id),
            gpu.submap_blocks(id),
            "{label} {id:?}: blocks"
        );
        let a = cpu.submap_index(id).unwrap();
        let (b, pools) = gpu.download_submap(id).unwrap();
        assert_eq!(a.pool_keys, b.pool_keys, "{label} {id:?}: key -> pool");
        assert_eq!(a.sorted, b.sorted, "{label} {id:?}: sorted keys");
        assert_eq!(a.modified, b.modified, "{label} {id:?}: epochs");
        assert_eq!(a.epoch, b.epoch, "{label} {id:?}: step epoch");
        assert_eq!(
            cpu.content_hash(id),
            Some(content_hash_of(&b, &pools)),
            "{label} {id:?}: voxels"
        );
        assert_eq!(
            cpu.content_hash(id),
            gpu.content_hash(id).unwrap(),
            "{label} {id:?}: device hash"
        );
    }
    for agent in [AgentId(0), AgentId(1)] {
        assert_eq!(cpu.active_submap(agent), gpu.active_submap(agent));
        let (a, b) = (cpu.memory_bytes(Some(agent)), gpu.memory_bytes(Some(agent)));
        assert_eq!(a.blocks, b.blocks, "{label}: agent blocks");
        assert_eq!(b.bytes, b.blocks * page, "{label}: agent pages");
    }
    let (a, b) = (cpu.memory_bytes(None), gpu.memory_bytes(None));
    assert_eq!(a.blocks, b.blocks, "{label}: blocks");
    // pages plus at least the index's keys
    assert!(b.bytes >= b.blocks * (page + 8), "{label}: device bytes");
}

fn content_hash_of(
    index: &crate::tsdf::volume::BlockIndex,
    pools: &crate::tsdf::volume::Pools,
) -> u64 {
    crate::tsdf::volume::content_hash(index, pools)
}

/// Shuffled arrival as one device batch, and another interleaving over
/// several batches, equal the CPU's serial replay in `(stamp, agent)`
/// order, step reports included.
fn multi_agent(color: bool) {
    let w = world();
    let data = steps(&w);
    let colors = step_colors(&w, &data);
    let frames: Vec<Vec<SensorFrame<'_>>> = data
        .iter()
        .zip(&colors)
        .map(|(d, c)| step_frames(d, c, color))
        .collect();
    let all: Vec<AgentStep<'_>> = data
        .iter()
        .zip(&frames)
        .map(|(d, f)| agent_step(d, f))
        .collect();
    let mut sorted: Vec<usize> = (0..all.len()).collect();
    sorted.sort_by_key(|&i| (all[i].stamp, all[i].agent));
    let label = format!("multi-agent colour {color}");

    let mut cpu = cpu_map(&w, color);
    let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    let mut serial = gpu_map(&w, submap_params(color));
    let mut cpu_stats = IntegrateStats::default();
    for &i in &sorted {
        let a = cpu.integrate(&mut ws, &all[i]).unwrap();
        let b = serial.integrate(&all[i]).unwrap();
        assert_eq!(a, b, "{label} step {i}: report");
        cpu_stats.accumulate(&a.stats);
    }
    same_maps(&cpu, &serial, &format!("{label} serial"));

    let shuffled: Vec<AgentStep<'_>> = [7, 2, 9, 0, 5, 3, 8, 1, 6, 4]
        .iter()
        .map(|&i| all[i])
        .collect();
    let mut whole = gpu_map(&w, submap_params(color));
    let rep = whole.integrate_batch(&shuffled).unwrap();
    assert_eq!(rep.steps, all.len());
    assert_eq!(rep.stats, cpu_stats, "{label}: batch counters");
    same_maps(&cpu, &whole, &format!("{label} batch"));

    // agent 0: 0..5, agent 1: 5..10, each in its own stamp order
    let mut streamed = gpu_map(&w, submap_params(color));
    let mut stats = IntegrateStats::default();
    for b in [&[5, 6, 0][..], &[1, 7], &[2, 3, 8, 9], &[4]] {
        let batch: Vec<AgentStep<'_>> = b.iter().map(|&i| all[i]).collect();
        stats.accumulate(&streamed.integrate_batch(&batch).unwrap().stats);
    }
    assert_eq!(stats, cpu_stats, "{label}: streamed counters");
    same_maps(&cpu, &streamed, &format!("{label} streamed"));
}

#[test]
fn tsdf_integrate_multi_agent_bit_exact() {
    for color in [false, true] {
        multi_agent(color);
    }
}

/// Loop closure moves submaps; the union mesh (all and per agent, colours
/// with colour storage), the incremental caches and the nearest-hit
/// raycast equal the CPU's.
fn submap_queries(color: bool) {
    let w = world();
    let data = steps(&w);
    let colors = step_colors(&w, &data);
    let frames: Vec<Vec<SensorFrame<'_>>> = data
        .iter()
        .zip(&colors)
        .map(|(d, c)| step_frames(d, c, color))
        .collect();
    let all: Vec<AgentStep<'_>> = data
        .iter()
        .zip(&frames)
        .map(|(d, f)| agent_step(d, f))
        .collect();
    let label = format!("queries colour {color}");
    let mut cpu = cpu_map(&w, color);
    let mut gpu = gpu_map(&w, submap_params(color));
    let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    cpu.integrate_batch(&mut ws, &all).unwrap();
    gpu.integrate_batch(&all).unwrap();
    same_maps(&cpu, &gpu, &label);

    let mp = MeshParams {
        weight_threshold: 1,
        normals: true,
        colors: color,
    };
    let (mut ca, mut cb) = (SubmapMeshCache::new(), SubmapMeshCache::new());
    let moved: Vec<SubmapPose> = cpu
        .submap_ids()
        .filter(|id| id.agent == AgentId(1))
        .map(|id| SubmapPose {
            id,
            world_from_submap: pose(0.01, 0.02, -0.03, [0.04, -0.02, 0.01])
                .compose(&cpu.submap_pose(id).unwrap()),
        })
        .collect();
    let cam = PinholeCamera {
        fx: 50.0,
        fy: 50.0,
        cx: 31.5,
        cy: 23.5,
        ..PinholeCamera::IDENTITY
    };
    let size = ImageSize {
        width: 64,
        height: 48,
    };
    let mut rp = RaycastParams::new(&layout(), 0.1, 3.0).unwrap();
    rp.colors = color;
    let v = pose(0.0, 0.05, 0.0, [0.05, 0.0, -0.02]);
    let agents = [AgentId(1)];
    for round in 0..2 {
        if round == 1 {
            cpu.set_submap_poses(&moved).unwrap();
            gpu.set_submap_poses(&moved).unwrap();
        }
        let label = format!("{label} round {round}");
        for filter in [SubmapFilter::All, SubmapFilter::Agents(&agents)] {
            let (mut a, mut b) = (junk_mesh(), junk_mesh());
            cpu.extract_mesh_into(&mut ws, filter, &mp, &mut a).unwrap();
            gpu.extract_mesh_into(filter, &mp, &mut b).unwrap();
            assert!(!a.triangles.is_empty(), "{label}: vacuous mesh");
            let coloured = a.colors.iter().any(|c| *c != [0; 3]);
            assert!(!color || coloured, "{label}: grey mesh");
            assert_eq!(mesh_bits(&a), mesh_bits(&b), "{label}: union mesh");
        }
        let sa = cpu.update_mesh_cache(&mut ws, &mp, &mut ca).unwrap();
        let sb = gpu.update_mesh_cache(&mp, &mut cb).unwrap();
        assert_eq!(sa, sb, "{label}: cache stats");
        let (mut a, mut b) = (junk_mesh(), junk_mesh());
        ca.write_into(&cpu, SubmapFilter::All, &mut a).unwrap();
        gpu.write_mesh_cache_into(&cb, SubmapFilter::All, &mut b)
            .unwrap();
        assert_eq!(mesh_bits(&a), mesh_bits(&b), "{label}: cached union");

        let (mut a, mut b) = (sentinel_maps(size, color), sentinel_maps(size, color));
        cpu.raycast_into(&mut ws, &cam, &v, SubmapFilter::All, &rp, &mut a)
            .unwrap();
        gpu.raycast_into(&cam, &v, SubmapFilter::All, &rp, &mut b)
            .unwrap();
        assert_eq!(maps_bits(&a), maps_bits(&b), "{label}: raycast");
        let hits = a.depth().as_slice().iter().any(|&z| z > 0.0);
        assert!(hits, "{label}: vacuous raycast");
        let mut pa = RgbdPyramid::zeroed(&cam, size, 2).unwrap();
        let mut pb = RgbdPyramid::zeroed(&cam, size, 2).unwrap();
        let only_b = SubmapFilter::Agents(&agents);
        cpu.raycast_pyramid_into(&mut ws, &v, only_b, &rp, &mut pa)
            .unwrap();
        gpu.raycast_pyramid_into(&v, only_b, &rp, &mut pb).unwrap();
        for (la, lb) in pa.levels.iter().zip(pb.levels.iter()) {
            assert_eq!(bits(la.vertices.as_slice()), bits(lb.vertices.as_slice()));
            assert_eq!(bits(la.normals.as_slice()), bits(lb.normals.as_slice()));
        }
    }
}

#[test]
fn tsdf_submap_queries_bit_exact() {
    for color in [false, true] {
        submap_queries(color);
    }
}

/// Stale, duplicate and unknown steps, a full slot table and a slot table
/// that grows: the same outcome on both backends.
#[test]
fn tsdf_submap_errors_and_growth_like_cpu() {
    let w = world();
    let data = steps(&w);
    let frames: Vec<Vec<SensorFrame<'_>>> = data.iter().map(frames).collect();
    let all: Vec<AgentStep<'_>> = data
        .iter()
        .zip(&frames)
        .map(|(d, f)| agent_step(d, f))
        .collect();
    let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    let dbg = |r: Result<StepReport, TsdfError>| format!("{r:?}");
    let dbgb = |r: Result<BatchReport, TsdfError>| format!("{r:?}");

    let mut cpu = cpu_map(&w, false);
    let mut gpu = gpu_map(&w, submap_params(false));
    assert_eq!(
        dbg(cpu.integrate(&mut ws, &all[1])),
        dbg(gpu.integrate(&all[1]))
    );
    // stale stamp, duplicate step in a batch, unknown agent and sensor
    assert_eq!(
        dbg(cpu.integrate(&mut ws, &all[0])),
        dbg(gpu.integrate(&all[0]))
    );
    let dup = [all[2], all[2]];
    assert_eq!(
        dbgb(cpu.integrate_batch(&mut ws, &dup)),
        dbgb(gpu.integrate_batch(&dup))
    );
    let ghost = AgentStep {
        agent: AgentId(9),
        ..all[3]
    };
    assert_eq!(
        dbg(cpu.integrate(&mut ws, &ghost)),
        dbg(gpu.integrate(&ghost))
    );
    let wrong = [SensorFrame {
        sensor: SensorId(42),
        ..frames[3][0]
    }];
    let unknown = AgentStep {
        frames: &wrong,
        ..all[3]
    };
    assert_eq!(
        dbg(cpu.integrate(&mut ws, &unknown)),
        dbg(gpu.integrate(&unknown))
    );
    assert_eq!(snapshot(&cpu).len(), gpu.submap_ids().count());

    // two slots, every step spawning: fixed fails like the CPU, geometric
    // grows the slot table
    for growth in [PoolGrowth::Fixed, PoolGrowth::Geometric] {
        let p = SubmapParams {
            max_submaps: 2,
            volume: TsdfParams {
                growth,
                ..submap_params(false).volume
            },
            ..submap_params(false)
        };
        let mut cpu = SubmapTsdf::new(p.clone()).unwrap();
        let mut gpu = CudaSubmapTsdf::new(p, stream()).unwrap();
        let spawn = SpawnPolicy {
            max_steps: 1,
            ..SpawnPolicy::default()
        };
        cpu.add_agent(AgentId(0), rig(&w.rig_a), spawn).unwrap();
        gpu.add_agent(AgentId(0), rig(&w.rig_a), spawn).unwrap();
        for s in &all[..5] {
            assert_eq!(
                dbg(cpu.integrate(&mut ws, s)),
                dbg(gpu.integrate(s)),
                "{growth:?}"
            );
        }
        let ids: Vec<_> = cpu.submap_ids().collect();
        assert_eq!(ids, gpu.submap_ids().collect::<Vec<_>>());
        for id in ids {
            assert_eq!(
                cpu.content_hash(id),
                gpu.content_hash(id).unwrap(),
                "{growth:?} {id:?}"
            );
        }
    }
}

// ------------------------------------------------------- device errors ----

use super::cuda::MAX_EXACT_MISS_SLOTS;

/// A step that touches far more blocks than a fixed pool can ever hold
/// fails with `PoolFull` once the miss set has reached its exact-count
/// bound, without doubling it (and re-running every touch) to hold them all.
#[test]
fn tsdf_cuda_pool_full_stops_growing_the_miss_set() {
    let fine = TsdfLayout::new(0.005, 4.0).unwrap();
    let s = pinhole(640, 360, 500.0, (0.1, 7.0));
    let size = s.sensor.size();
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let data = (0..size.width * size.height)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            0.5 + 4.5 * (x >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect();
    let d = DepthImage::new(Image::new(size, data).unwrap(), 1.0).unwrap();
    let mut vol = CudaTsdfVolume::new(
        fine,
        TsdfParams {
            growth: PoolGrowth::Fixed,
            ..params(1)
        },
        stream(),
    )
    .unwrap();
    let e = vol
        .integrate(&[obs(&s, Pose3d::IDENTITY, &d)])
        .expect_err("a one-block pool took the frame");
    assert!(
        matches!(e, TsdfError::PoolFull { capacity: 1, needed } if needed > MAX_EXACT_MISS_SLOTS),
        "{e:?}"
    );
    assert_eq!(
        vol.miss_slots(),
        MAX_EXACT_MISS_SLOTS,
        "the miss set kept doubling"
    );
    assert_eq!(vol.num_blocks(), 0);
}
