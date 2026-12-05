//! The parallel CPU paths against the serial ones, bit for bit.
//! Touch (`TsdfKernel::Simd`): after every step the hit list, the new-pool
//! list (both in order), the miss set and the counters match; images span
//! several chunks with a partial last one. Raycast: rows split inside a
//! 4-thread pool, with an odd height.

use super::*;

fn sorted(v: &[u64]) -> Vec<u64> {
    let mut v = v.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

// the parallel pass runs only inside a pool of >1 thread
#[test]
fn tsdf_touch_par_matches_serial() -> R {
    let pool = crate::parallel::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()?;
    pool.install(|| -> Result<(), TsdfError> {
        let cam = pinhole(241, 173, 200.0, (0.1, 4.0));
        let small = pinhole(96, 72, 90.0, (0.1, 4.0));
        let wide = pinhole(211, 157, 180.0, (0.2, 4.0));
        let scene = [
            tilted_plane(),
            Surface::Sphere {
                centre: [0.0, 0.1, 1.0],
                radius: 0.2,
            },
        ];
        let mut data = Vec::new();
        for k in 0..4 {
            let f = k as f64;
            let body = pose(0.0, 0.05 * f, 0.0, [0.04 * f, 0.0, 0.02 * f]);
            let ps = body.compose(&pose(0.0, 0.15, 0.0, [-0.1, 0.0, 0.05]));
            let pw = body.compose(&pose(0.1, -0.2, 0.0, [0.0, 0.05, 0.0]));
            data.push((
                [body, ps, pw],
                render(&cam, &body, &scene),
                render(&small, &ps, &scene),
                render(&wide, &pw, &scene),
            ));
        }
        let (mut a, mut b) = (volume(16384), volume(16384));
        let mut wa = TsdfWorkspace::new(TsdfKernel::Scalar);
        let mut wb = TsdfWorkspace::new(TsdfKernel::Simd);
        let mut new_total = 0;
        for (k, (p, dc, ds, dw)) in data.iter().enumerate() {
            let step = [
                obs(&cam, p[0], dc),
                obs(&wide, p[2], dw),
                obs(&small, p[1], ds),
            ];
            let sa = a.integrate(&mut wa, &step)?;
            let sb = b.integrate(&mut wb, &step)?;
            assert_eq!(sa, sb, "step {k}: counters");
            assert_eq!(wa.visible, wb.visible, "step {k}: hit order");
            assert_eq!(wa.visible_new, wb.visible_new, "step {k}: new order");
            assert_eq!(
                sorted(&wa.obs_misses),
                sorted(&wb.obs_misses),
                "step {k}: misses"
            );
            for (ra, rb) in wa.ranges.iter().zip(&wb.ranges) {
                assert_eq!(
                    (ra.visible, ra.new),
                    (rb.visible, rb.new),
                    "step {k}: ranges"
                );
            }
            new_total += sa.new_blocks;
            if k > 0 {
                assert!(!wa.visible.is_empty(), "step {k}: no warm hits");
            }
        }
        assert!(new_total > 100, "{new_total} new blocks");
        assert!(a.block_keys().eq(b.block_keys()), "block keys");
        Ok(())
    })?;
    Ok(())
}

// the row-parallel raycast inside a pool against the serial one outside it:
// colour maps and an RGB-D pyramid (no depth map)
#[test]
fn tsdf_raycast_par_matches_serial() -> R {
    let cam = pinhole(241, 173, 200.0, (0.1, 4.0));
    let scene = [
        tilted_plane(),
        Surface::Sphere {
            centre: [0.0, 0.1, 1.0],
            radius: 0.2,
        },
    ];
    let p = pose(0.0, 0.05, 0.0, [0.02, 0.0, 0.0]);
    let d = render(&cam, &p, &scene);
    let c = color_image(cam.sensor.size(), 3);
    let mut vol = volume(16384);
    let mut ws = TsdfWorkspace::default();
    let o = SensorObservation {
        color: Some(&c),
        ..obs(&cam, p, &d)
    };
    vol.integrate(&mut ws, &[o])?;
    let rp = RaycastParams {
        colors: true,
        ..RaycastParams::new(vol.layout(), 0.1, 4.0)?
    };
    let view = pose(0.02, 0.0, 0.0, [0.03, -0.02, 0.0]);
    let (ps, size) = (&cam.sensor, cam.sensor.size());
    let pool = crate::parallel::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()?;
    let bits = |s: &[f32]| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>();

    let mut serial = RaycastMaps::new(size, true)?;
    vol.raycast_into(ps.camera(), &view, &rp, &mut serial)?;
    let mut par = RaycastMaps::new(size, true)?;
    pool.install(|| {
        assert!(crate::parallel::current_num_threads() > 1);
        vol.raycast_into(ps.camera(), &view, &rp, &mut par)
    })?;
    assert!(serial.depth().as_slice().iter().any(|&z| z > 0.0));
    assert_eq!(
        bits(serial.depth().as_slice()),
        bits(par.depth().as_slice())
    );
    assert_eq!(
        bits(serial.vertices().as_slice()),
        bits(par.vertices().as_slice())
    );
    assert_eq!(
        bits(serial.normals().as_slice()),
        bits(par.normals().as_slice())
    );
    let colors = |m: &RaycastMaps| m.colors().map(|c| c.as_slice().to_vec());
    assert!(colors(&serial).is_some_and(|c| c.iter().any(|&v| v > 0)));
    assert_eq!(colors(&serial), colors(&par));

    let mut ps_serial = RgbdPyramid::zeroed(ps.camera(), size, 3)?;
    vol.raycast_pyramid_into(&view, &rp, &mut ps_serial)?;
    let mut ps_par = RgbdPyramid::zeroed(ps.camera(), size, 3)?;
    pool.install(|| vol.raycast_pyramid_into(&view, &rp, &mut ps_par))?;
    for (a, b) in ps_serial.levels().iter().zip(ps_par.levels()) {
        assert_eq!(bits(a.vertices().as_slice()), bits(b.vertices().as_slice()));
        assert_eq!(bits(a.normals().as_slice()), bits(b.normals().as_slice()));
    }
    Ok(())
}
