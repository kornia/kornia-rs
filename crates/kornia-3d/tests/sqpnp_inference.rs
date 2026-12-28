//! Calls of `solve_sqpnp` from another crate that name no type parameter, in both precisions.

use kornia_3d::pnp::{sqpnp::solve_sqpnp, PnPError, PnPResult, PnPResultF64};
use kornia_algebra::{Mat3AF32, Mat3F64, Vec3AF32, Vec3F64};

macro_rules! infers_the_precision {
    ($name:ident, $vec3:ty, $k:ty, $result:ty) => {
        #[test]
        fn $name() -> Result<(), PnPError> {
            let k = <$k>::from_cols_array(&[800., 0., 0., 0., 800., 0., 640., 480., 1.]);
            assert!(solve_sqpnp(&[], &[], &k, None).is_err());
            let corners = [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]];
            let world = corners.map(|[x, y]| <$vec3>::new(x, y, 0.0));
            let image = corners.map(|[x, y]| [400. * x + 640., 400. * y + 480.].into());
            let image = image.into_iter().collect::<Vec<_>>();
            let solver: fn(&[_], &[_], &$k, Option<&_>) -> Result<$result, _> = solve_sqpnp;
            let coerced = solver(&world, &image, &k, None)?;
            for pose in [solve_sqpnp(&world, &image, &k, None)?, coerced] {
                assert!((pose.translation - <$vec3>::new(0.0, 0.0, 2.0)).length() < 1e-4);
            }
            Ok(())
        }
    };
}

infers_the_precision!(from_f32, Vec3AF32, Mat3AF32, PnPResult);
infers_the_precision!(from_f64, Vec3F64, Mat3F64, PnPResultF64);
