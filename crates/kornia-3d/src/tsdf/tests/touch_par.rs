//! The parallel touch pass (`TsdfKernel::Simd`) against the serial one: after
//! every step the hit list, the new-pool list (both in order), the miss set
//! and the counters match. Images span several chunks with a partial last one.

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
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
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
