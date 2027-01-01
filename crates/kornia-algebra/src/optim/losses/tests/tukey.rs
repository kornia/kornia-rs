use super::*;

#[test]
fn tukey_rejects_invalid_scales() {
    for c in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            TukeyLoss::new(c),
            Err(FactorError::InvalidParameters(_))
        ));
        assert!(matches!(
            TukeyLoss::from_scale_sq(c),
            Err(FactorError::InvalidParameters(_))
        ));
    }
    for c in [f32::MIN_POSITIVE, f32::MAX] {
        assert!(TukeyLoss::new(c).is_err());
        assert!(TukeyLoss::from_scale_sq(c).is_ok());
    }
}

#[test]
fn tukey_preserves_small_costs_and_saturates_at_the_cutoff() {
    let loss = TukeyLoss::new(2.0).unwrap();
    assert_eq!(loss.weight(0.0), 1.0);
    assert_eq!(loss.rho(0.0), 0.0);
    assert_eq!(loss.rho(1e-12), 1e-12);
    assert_eq!(loss.weight(2.0), 0.25);
    assert_eq!(loss.rho(2.0), 7.0 / 6.0);
    assert!(loss.weight(f32::from_bits(4.0_f32.to_bits() - 1)) > 0.0);
    for s in [
        4.0,
        f32::from_bits(4.0_f32.to_bits() + 1),
        100.0,
        f32::INFINITY,
    ] {
        assert_eq!(loss.weight(s), 0.0);
        assert_eq!(loss.rho(s), 4.0 / 3.0);
    }
}

#[test]
fn tukey_weight_is_the_derivative_of_rho() {
    let loss = TukeyLoss::new(2.0).unwrap();
    let h = 0.002;
    for s in [0.01, 0.5, 2.0, 3.9, 4.0, 5.0] {
        let slope = (loss.rho(s + h) - loss.rho(s - h)) / (2.0 * h);
        assert!((slope - loss.weight(s)).abs() < 5e-5, "s={s}");
    }
}
