//! Robust loss functions for least squares optimization.
//! [`TukeyLoss`] rejects outliers that [`HuberLoss`] and [`CauchyLoss`] downweight.

use crate::optim::FactorError;

/// Trait for robust loss functions that scale residuals by weight.
pub trait RobustLoss: Send + Sync {
    /// Compute loss weight for a squared residual norm.
    fn weight(&self, squared_norm: f32) -> f32;

    /// Evaluate the robust cost function ρ(s²).
    ///
    /// Returns the true robust loss value for the given squared residual norm.
    /// Used by the optimizer for step acceptance and termination checks.
    fn rho(&self, squared_norm: f32) -> f32 {
        squared_norm
    }
}

/// Identity loss: weight always 1.0 (L2 baseline).
#[derive(Debug, Clone, Copy)]
pub struct IdentityLoss;

impl RobustLoss for IdentityLoss {
    fn weight(&self, _squared_norm: f32) -> f32 {
        1.0
    }

    fn rho(&self, squared_norm: f32) -> f32 {
        squared_norm
    }
}

/// Huber loss: smooth transition from quadratic to linear weighting.
#[derive(Debug, Clone, Copy)]
pub struct HuberLoss {
    delta: f32,
}

impl HuberLoss {
    /// Create new Huber loss.
    ///
    /// # Errors
    ///
    /// [`FactorError::InvalidParameters`] if `delta` is NaN, infinite, zero or negative.
    pub fn new(delta: f32) -> Result<Self, FactorError> {
        if !delta.is_finite() || delta <= 0.0 {
            return Err(FactorError::InvalidParameters(
                "Huber delta must be finite and positive".into(),
            ));
        }
        Ok(HuberLoss { delta })
    }
}

impl RobustLoss for HuberLoss {
    fn weight(&self, squared_norm: f32) -> f32 {
        let delta_sq = self.delta * self.delta;
        if squared_norm <= delta_sq {
            1.0
        } else {
            self.delta / squared_norm.sqrt()
        }
    }

    fn rho(&self, squared_norm: f32) -> f32 {
        let s = squared_norm.sqrt();
        if s <= self.delta {
            squared_norm
        } else {
            2.0 * self.delta * s - self.delta * self.delta
        }
    }
}

/// Cauchy loss: aggressive outlier rejection via 1/(1 + s²/σ²).
#[derive(Debug, Clone, Copy)]
pub struct CauchyLoss {
    scale: f32,
}

impl CauchyLoss {
    /// Create new Cauchy loss.
    ///
    /// # Errors
    ///
    /// [`FactorError::InvalidParameters`] if `scale` is non-positive or
    /// if squaring it in `f32` yields zero or a non-finite value.
    pub fn new(scale: f32) -> Result<Self, FactorError> {
        let scale_sq = scale * scale;
        if scale <= 0.0 || !scale_sq.is_finite() || scale_sq == 0.0 {
            return Err(FactorError::InvalidParameters(
                "Cauchy scale must be positive and its square finite and non-zero".into(),
            ));
        }
        Ok(CauchyLoss { scale })
    }
}

impl RobustLoss for CauchyLoss {
    fn weight(&self, squared_norm: f32) -> f32 {
        let scale_sq = self.scale * self.scale;
        1.0 / (1.0 + squared_norm / scale_sq)
    }

    fn rho(&self, squared_norm: f32) -> f32 {
        let scale_sq = self.scale * self.scale;
        // `ln_1p`, not `(1.0 + x).ln()`. In f32 the sum quantises to steps of 1.19e-7 BEFORE the
        // log, so small residuals — the converged regime a step-acceptance test has to resolve —
        // lose most or all of their value: at scale=2.45, ‖r‖=1e-3 the naive form is 28.4% low,
        // and at scale=1.5, ‖r‖=1e-4 it returns exactly 0.0. `optim::core::problem` sums this
        // into the cost the LM solver compares across a trial step, so the error lands directly
        // on accept/reject.
        scale_sq * (squared_norm / scale_sq).ln_1p()
    }
}

/// Tukey's biweight assigns zero weight and cost `c²/3` to residuals with norm ≥ `c`.
/// Start near the solution (e.g. with RANSAC) so some residuals have positive weight.
///
/// ```
/// use kornia_algebra::optim::{RobustLoss, TukeyLoss};
/// let loss = TukeyLoss::new(3.0).unwrap();
/// assert_eq!(loss.weight(9.0), 0.0);
/// assert_eq!(loss.rho(16.0), 3.0);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct TukeyLoss {
    scale_sq: f32,
}

impl TukeyLoss {
    /// Create a Tukey loss from a cutoff on the residual norm.
    ///
    /// # Arguments
    /// `scale` is a positive cutoff in residual units. Its square must be finite and positive.
    /// # Returns
    /// A [`TukeyLoss`] with squared cutoff `scale * scale`.
    /// # Errors
    /// [`FactorError::InvalidParameters`] if `scale` ≤ 0 or its `f32` square is zero or non-finite.
    pub fn new(scale: f32) -> Result<Self, FactorError> {
        if scale <= 0.0 {
            return Err(FactorError::InvalidParameters(
                "Tukey scale must be positive".into(),
            ));
        }
        Self::from_scale_sq(scale * scale)
    }

    /// Create a Tukey loss directly from a squared cutoff.
    ///
    /// # Arguments
    /// `scale_sq` is a finite, positive cutoff in squared residual units.
    /// # Returns
    /// A [`TukeyLoss`] that stores `scale_sq` without a square-root round trip.
    /// # Errors
    /// [`FactorError::InvalidParameters`] if `scale_sq` is non-positive or non-finite.
    pub fn from_scale_sq(scale_sq: f32) -> Result<Self, FactorError> {
        if !scale_sq.is_finite() || scale_sq <= 0.0 {
            return Err(FactorError::InvalidParameters(
                "Tukey squared scale must be finite and positive".into(),
            ));
        }
        Ok(Self { scale_sq })
    }
}

impl RobustLoss for TukeyLoss {
    fn weight(&self, squared_norm: f32) -> f32 {
        if squared_norm >= self.scale_sq {
            return 0.0;
        }
        let u = 1.0 - squared_norm / self.scale_sq;
        u * u
    }

    fn rho(&self, squared_norm: f32) -> f32 {
        if squared_norm >= self.scale_sq {
            return self.scale_sq / 3.0;
        }
        // Expand 1 - (1 - t)³ to retain tiny residuals. Evaluate in f64 so
        // rounding near the cutoff cannot push the cost above the plateau.
        let s = f64::from(squared_norm);
        let t = s / f64::from(self.scale_sq);
        (s * (1.0 - t + t * t / 3.0)) as f32
    }
}

#[cfg(test)]
mod tests {
    mod tukey;

    use super::*;

    #[test]
    fn test_identity_loss_always_one() {
        let loss = IdentityLoss;
        assert_eq!(loss.weight(0.0), 1.0);
        assert_eq!(loss.weight(1.0), 1.0);
        assert_eq!(loss.weight(100.0), 1.0);
    }

    #[test]
    fn test_huber_loss_weights() {
        let huber = HuberLoss::new(1.0).unwrap();
        assert_eq!(huber.weight(0.0), 1.0); // Zero: quadratic region
        assert_eq!(huber.weight(1.0), 1.0); // At threshold
        assert!((huber.weight(4.0) - 0.5).abs() < 1e-6); // Large: 1/sqrt(4)
        assert!(huber.weight(10000.0).is_finite()); // Very large: no NaN
    }

    #[test]
    fn test_huber_loss_parameter_validation() {
        assert!(HuberLoss::new(0.5).is_ok());
        assert!(HuberLoss::new(2.0).is_ok());
    }

    #[test]
    fn test_huber_loss_zero_delta_error() {
        assert!(HuberLoss::new(0.0).is_err());
    }

    #[test]
    fn test_huber_loss_negative_delta_error() {
        assert!(HuberLoss::new(-1.0).is_err());
    }

    #[test]
    fn test_cauchy_loss_weights() {
        let cauchy = CauchyLoss::new(1.0).unwrap();
        assert_eq!(cauchy.weight(0.0), 1.0); // Zero: max weight
        assert!((cauchy.weight(0.01) - (1.0 / 1.01)).abs() < 1e-4); // Small
        assert!((cauchy.weight(10.0) - (1.0 / 11.0)).abs() < 1e-4); // Large
        assert!(cauchy.weight(100000.0) > 0.0 && cauchy.weight(100000.0) < 0.00002);
        // Very large
    }

    #[test]
    fn test_cauchy_loss_scales() {
        let c1 = CauchyLoss::new(1.0).unwrap();
        let c2 = CauchyLoss::new(2.0).unwrap();
        assert!(c2.weight(4.0) > c1.weight(4.0)); // Larger scale → larger weight
    }

    #[test]
    fn test_cauchy_loss_zero_scale_error() {
        assert!(CauchyLoss::new(0.0).is_err());
    }

    #[test]
    fn test_cauchy_loss_negative_scale_error() {
        assert!(CauchyLoss::new(-1.0).is_err());
    }

    #[test]
    fn non_finite_scales_return_invalid_parameters() {
        for scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                matches!(
                    HuberLoss::new(scale),
                    Err(FactorError::InvalidParameters(_))
                ),
                "Huber scale={scale}"
            );
            assert!(
                matches!(
                    CauchyLoss::new(scale),
                    Err(FactorError::InvalidParameters(_))
                ),
                "Cauchy scale={scale}"
            );
        }
    }

    #[test]
    fn huber_accepts_positive_finite_scale_extremes() {
        for scale in [f32::from_bits(1), f32::MIN_POSITIVE, f32::MAX] {
            assert!(HuberLoss::new(scale).is_ok());
        }
    }

    #[test]
    fn cauchy_rejects_scale_square_overflow() {
        let scale = f32::MAX;
        assert!((scale * scale).is_infinite());
        assert!(matches!(
            CauchyLoss::new(scale),
            Err(FactorError::InvalidParameters(_))
        ));
    }

    #[test]
    fn cauchy_rejects_scale_square_underflow_to_zero() {
        for scale in [f32::from_bits(1), f32::MIN_POSITIVE] {
            assert_eq!(scale * scale, 0.0);
            assert!(matches!(
                CauchyLoss::new(scale),
                Err(FactorError::InvalidParameters(_))
            ));
        }
    }

    #[test]
    fn cauchy_accepts_positive_finite_squared_scales() -> Result<(), FactorError> {
        for scale in [1e-22_f32, 1.0, 1e19] {
            let scale_sq = scale * scale;
            let loss = CauchyLoss::new(scale)?;
            assert_eq!(loss.weight(scale_sq).to_bits(), 0.5_f32.to_bits());
            assert_eq!(
                loss.rho(scale_sq).to_bits(),
                (scale_sq * 1.0_f32.ln_1p()).to_bits()
            );
        }
        Ok(())
    }

    #[test]
    fn test_huber_vs_cauchy_outlier_behavior() {
        let huber = HuberLoss::new(1.0).unwrap();
        let cauchy = CauchyLoss::new(1.0).unwrap();
        let squared_norm = 100.0;
        let w_huber = huber.weight(squared_norm);
        let w_cauchy = cauchy.weight(squared_norm);
        assert!((w_huber - 0.1).abs() < 1e-6);
        assert!(w_cauchy < w_huber); // Cauchy more aggressive
    }

    // --- rho() tests ---

    #[test]
    fn test_identity_rho_equals_squared_norm() {
        let loss = IdentityLoss;
        assert_eq!(loss.rho(0.0), 0.0);
        assert_eq!(loss.rho(1.0), 1.0);
        assert_eq!(loss.rho(25.0), 25.0);
    }

    #[test]
    fn test_huber_rho_quadratic_region() {
        let huber = HuberLoss::new(2.0).unwrap();
        // s = sqrt(1.0) = 1.0 <= delta=2.0 → rho = s²
        assert_eq!(huber.rho(1.0), 1.0);
        // At boundary: s² = 4.0, s = 2.0 = delta → rho = s² = 4.0
        assert_eq!(huber.rho(4.0), 4.0);
    }

    #[test]
    fn test_huber_rho_linear_region() {
        let huber = HuberLoss::new(1.0).unwrap();
        // s² = 9.0, s = 3.0 > delta=1.0 → rho = 2*1*3 - 1 = 5.0
        assert!((huber.rho(9.0) - 5.0).abs() < 1e-6);
        // s² = 100.0, s = 10.0 → rho = 2*1*10 - 1 = 19.0
        assert!((huber.rho(100.0) - 19.0).abs() < 1e-5);
    }

    #[test]
    fn test_huber_rho_less_than_l2() {
        let huber = HuberLoss::new(1.0).unwrap();
        // In linear region, rho(s²) < s²
        assert!(huber.rho(100.0) < 100.0);
    }

    #[test]
    fn test_cauchy_rho_values() {
        let cauchy = CauchyLoss::new(1.0).unwrap();
        // rho(0) = 1 * ln(1) = 0
        assert_eq!(cauchy.rho(0.0), 0.0);
        // rho(1) = 1 * ln(2) ≈ 0.6931
        assert!((cauchy.rho(1.0) - 2.0_f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn test_cauchy_rho_less_than_l2() {
        let cauchy = CauchyLoss::new(1.0).unwrap();
        assert!(cauchy.rho(10.0) < 10.0);
        assert!(cauchy.rho(100.0) < 100.0);
    }

    #[test]
    fn test_rho_ordering_identity_huber_cauchy() {
        let identity = IdentityLoss;
        let huber = HuberLoss::new(1.0).unwrap();
        let cauchy = CauchyLoss::new(1.0).unwrap();
        let s2 = 25.0;
        // For outliers: Cauchy < Huber < Identity
        assert!(cauchy.rho(s2) < huber.rho(s2));
        assert!(huber.rho(s2) < identity.rho(s2));
    }
}
