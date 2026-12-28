//! Heap-allocation guards for successful EPnP, analytic LM and rolling-shutter fits.
//!
//! The global allocator's count is per thread so the harness's other threads
//! cannot affect it.

use kornia_3d::pnp::{
    epnp::solve_epnp, refine_pose_lm_analytic, EPnPParams, LMRefineParams, PnPError,
};
use kornia_3d::ransac::RobustKernelKind;
use kornia_3d::rolling_shutter::refine_pose_velocity;
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: forwards every call to the system allocator unchanged; the counter is a plain
// thread-local `Cell` with const initialisation, so touching it never allocates or re-enters.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System` above with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocs() -> usize {
    ALLOCS.with(|c| c.get())
}

#[test]
fn refine_pose_lm_analytic_does_not_allocate() {
    let k = Mat3AF32::from_cols(
        Vec3AF32::new(450.0, 0.0, 0.0),
        Vec3AF32::new(0.0, 450.0, 0.0),
        Vec3AF32::new(376.0, 240.0, 1.0),
    );
    let mut world = Vec::new();
    let mut image = Vec::new();
    for i in 0..60 {
        let p = Vec3AF32::new(
            ((i * 37) % 17) as f32 * 0.1 - 0.8,
            ((i * 11) % 13) as f32 * 0.08 - 0.5,
            1.0 + ((i * 7) % 5) as f32 * 0.3,
        );
        // Seen from a camera at (-0.05, 0.02, -0.1) with no rotation.
        let pc = p + Vec3AF32::new(0.05, -0.02, 0.1);
        world.push(p);
        image.push(Vec2F32::new(
            450.0 * pc.x / pc.z + 376.0,
            450.0 * pc.y / pc.z + 240.0,
        ));
    }
    let params = LMRefineParams {
        robust: RobustKernelKind::Huber,
        robust_scale_sq: 25.0,
        ..LMRefineParams::default()
    };

    let before = allocs();
    let result = refine_pose_lm_analytic(
        &world,
        &image,
        &k,
        &Mat3AF32::IDENTITY,
        &Vec3AF32::ZERO,
        &params,
        false,
    );
    let used = allocs() - before;
    assert!(result.is_ok());
    assert_eq!(used, 0, "refine_pose_lm_analytic allocated {used} times");
}

#[test]
fn refine_pose_velocity_does_not_allocate() -> Result<(), PnPError> {
    let world: [Vec3AF32; 200] = std::array::from_fn(|i| {
        Vec3AF32::new(
            (i * 23 % 61) as f32 / 40.0 - 0.75,
            i as f32 / 200.0 - 0.5,
            1.5 + (i * 7 % 13) as f32 * 0.5,
        )
    });
    let times = world.map(|p| 0.03 * f64::from(p.y / p.z));
    let mut image = world.map(|p| Vec2F32::new((p.x - 0.03 * p.y / p.z) / p.z, p.y / p.z));
    // Exercise both the all-visible and filtered paths.
    for first_x in [image[0].x, f32::NAN] {
        image[0].x = first_x;
        let before = allocs();
        let fit = refine_pose_velocity(
            &world,
            &image,
            &times,
            0.0,
            &Mat3AF32::IDENTITY,
            &Vec3AF32::ZERO,
            0.5 / 800.0,
        )?;
        let used = allocs() - before;
        assert_eq!(used, 0);
        assert!((fit.velocity.x - 1.0).abs() < 0.1);
    }
    Ok(())
}

#[test]
fn unrefined_epnp_does_not_allocate() -> Result<(), PnPError> {
    let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 780.0, 0.0, 640.0, 480.0, 1.0]);
    // The first four points must not be flat: SQPnP, which solves flat points, allocates.
    let world: [Vec3AF32; 200] = std::array::from_fn(|i| {
        Vec3AF32::new(
            ((i * 11) % 17) as f32 * 0.1 - 0.8,
            ((i * 7) % 13) as f32 * 0.1 - 0.6,
            ((i * 5) % 11) as f32 * 0.1 - 0.5,
        )
    });
    let image = world.map(|p| {
        let q = p + Vec3AF32::new(0.1, -0.2, 4.0);
        Vec2F32::new(800.0 * q.x / q.z + 640.0, 780.0 * q.y / q.z + 480.0)
    });
    let params = EPnPParams::default();

    for n in [4, 20, world.len()] {
        let before = allocs();
        let pose = solve_epnp(&world[..n], &image[..n], &k, None, &params)?;
        let used = allocs() - before;
        assert!(pose.reproj_rmse.is_some_and(f32::is_finite));
        assert_eq!(
            used, 0,
            "EPnP allocated {used} times at {n} correspondences"
        );
    }
    Ok(())
}
