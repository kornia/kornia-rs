use super::*;

#[test]
fn tukey_loss_matches_ransac_kernel() {
    use kornia_algebra::optim::{RobustLoss, TukeyLoss};
    for c_sq in [1e-12_f32, 2.0, 9.0, 1e12] {
        let loss = TukeyLoss::from_scale_sq(c_sq).unwrap();
        for ratio in [0.0, 1e-9, 0.05, 0.5, 0.99, 1.0, 1.01, 2.0, 100.0] {
            let s = c_sq * ratio;
            let w = TukeyKernel.weight(f64::from(s), f64::from(c_sq)) as f32;
            let rho = TukeyKernel.rho(f64::from(s), f64::from(c_sq)) as f32;
            assert!(
                (loss.weight(s) - w).abs() <= f32::EPSILON,
                "s={s}, c²={c_sq}"
            );
            assert!(
                (loss.rho(s) - rho).abs() <= f32::EPSILON * rho,
                "s={s}, c²={c_sq}"
            );
        }
    }
}
