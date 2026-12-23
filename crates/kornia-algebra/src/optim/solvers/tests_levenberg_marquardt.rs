//! Which steps `LevenbergMarquardt` keeps, and when it reports convergence.

use crate::optim::{
    Factor, FactorResult, LevenbergMarquardt, LinearizationResult, OptimizerResult, OptimizerState,
    Problem, TerminationReason, Variable,
};

/// One factor on a scalar `x`, given as `x -> [(residual, slope)]`.
struct Residuals<const N: usize>(fn(f32) -> [(f32, f32); N]);

impl<const N: usize> Factor for Residuals<N> {
    fn linearize(&self, params: &[&[f32]], _: bool) -> FactorResult<LinearizationResult> {
        let (residual, slope) = (self.0)(params[0][0]).into_iter().unzip();
        Ok(LinearizationResult::new(residual, Some(slope), 1))
    }
    fn residual_dim(&self) -> usize {
        N
    }
    fn num_variables(&self) -> usize {
        1
    }
    fn variable_local_dim(&self, _: usize) -> usize {
        1
    }
}

/// Solves from `start`; returns the result, the final `x` and the state after each iteration.
/// The reported cost must be that of the final `x`, and no iteration may raise the cost.
fn solve<const N: usize>(
    optimizer: &LevenbergMarquardt,
    residuals: fn(f32) -> [(f32, f32); N],
    start: f32,
) -> (OptimizerResult, f32, Vec<OptimizerState>) {
    let mut problem = Problem::new();
    problem
        .add_variable(Variable::euclidean("x", 1), vec![start])
        .unwrap();
    problem
        .add_factor(Box::new(Residuals(residuals)), vec!["x".to_string()])
        .unwrap();
    let mut states = Vec::new();
    let result = optimizer
        .optimize_with_callback(&mut problem, |_, state| {
            states.push(*state);
            true
        })
        .unwrap();
    assert_eq!(result.final_cost, problem.compute_total_cost().unwrap());
    assert!(states.windows(2).all(|s| s[1].cost <= s[0].cost));
    assert!(result.final_cost <= states[0].cost);
    (result, problem.get_variables()["x"].values[0], states)
}

/// Slope zero at `x = 0`, so a start near it overshoots the minimum at 1.
fn parabola(x: f32) -> [(f32, f32); 1] {
    [(x * x - 1.0, 2.0 * x)]
}

/// Cost `2 + 2x²`: near the minimum at 0, `f32` cannot tell the costs apart.
fn offset_minimum(x: f32) -> [(f32, f32); 2] {
    [(x - 1.0, 1.0), (x + 1.0, 1.0)]
}

/// The case of the original bug: the first step raises the cost by 5.4%, less than the
/// tolerance.
#[test]
fn an_uphill_step_within_the_tolerance_is_undone() {
    let optimizer = LevenbergMarquardt {
        lambda_init: 0.11,
        cost_tolerance: 0.1,
        max_iterations: 1,
        ..Default::default()
    };
    let (result, x, states) = solve(&optimizer, parabola, 0.1);
    assert_eq!(result.termination_reason, TerminationReason::MaxIterations);
    assert_eq!(x, 0.1);
    assert_eq!(states[1].last_step_accepted, Some(false));
    assert!(states[1].lambda > states[0].lambda);
}

#[test]
fn the_solve_recovers_from_undone_steps() {
    let (result, x, states) = solve(&LevenbergMarquardt::default(), parabola, 0.1);
    assert!(states.iter().any(|s| s.last_step_accepted == Some(false)));
    assert!(result.final_cost < 1e-6 && (x - 1.0).abs() < 1e-3);
}

#[test]
fn a_small_decrease_converges_and_keeps_the_step() {
    let optimizer = LevenbergMarquardt {
        cost_tolerance: 1e-3,
        ..Default::default()
    };
    let (result, x, _) = solve(&optimizer, offset_minimum, 0.01);
    assert_eq!(result.termination_reason, TerminationReason::CostConverged);
    assert_eq!(result.iterations, 1);
    assert!(x.abs() < 1e-4);
}

/// The step to the minimum is lost in rounding, so it is undone. That is convergence for any
/// positive tolerance, also one below the `f32` resolution.
#[test]
fn a_step_lost_in_rounding_converges_unless_the_tolerance_disables_it() {
    for (cost_tolerance, expected) in [
        (1e-6, TerminationReason::CostConverged),
        (1e-8, TerminationReason::CostConverged),
        (0.0, TerminationReason::MaxIterations),
        (-1.0, TerminationReason::MaxIterations),
        (f32::NAN, TerminationReason::MaxIterations),
    ] {
        let optimizer = LevenbergMarquardt {
            cost_tolerance,
            max_iterations: 1,
            ..Default::default()
        };
        let (result, x, _) = solve(&optimizer, offset_minimum, 3e-5);
        assert_eq!(result.termination_reason, expected, "{cost_tolerance}");
        assert_eq!(x, 3e-5);
    }
}

/// The slope promises a decrease the cost never shows. At first the predicted
/// decrease is large; later damping makes it small. Neither is cost convergence.
/// `lambda_max` ends the solve here.
#[test]
fn a_rejected_step_with_decrease_left_is_not_convergence() {
    let optimizer = LevenbergMarquardt {
        lambda_max: 1e4,
        cost_tolerance: 1e-2,
        ..Default::default()
    };
    let (result, x, _) = solve(&optimizer, |_| [(1.0, 1.0)], 0.0);
    assert_eq!(
        result.termination_reason,
        TerminationReason::LambdaMaxExceeded
    );
    assert_eq!(x, 0.0);
}

/// Almost no decrease is predicted, but the cost rises by 2%: too much for rounding.
#[test]
fn a_rise_beyond_rounding_is_not_convergence() {
    let optimizer = LevenbergMarquardt {
        cost_tolerance: 0.1,
        max_iterations: 1,
        ..Default::default()
    };
    let step_up = |x: f32| [(if x == 0.0 { 1.0 } else { 1.01 }, 1.0), (-0.999, 1.0)];
    let (result, x, _) = solve(&optimizer, step_up, 0.0);
    assert_eq!(result.termination_reason, TerminationReason::MaxIterations);
    assert_eq!(x, 0.0);
}

#[test]
fn step_tolerance_controls_when_the_solve_stops() {
    let start = 5e-7_f32;

    let tight = LevenbergMarquardt {
        gradient_tolerance: 1e-12,
        cost_tolerance: 0.0,
        max_iterations: 1,
        ..Default::default()
    };

    assert_eq!(tight.step_tolerance, 1e-12);

    let loose = LevenbergMarquardt {
        step_tolerance: 1e-6,
        ..tight.clone()
    };

    let residual = |x: f32| [(x, 1.0)];

    let (loose_result, loose_x, loose_states) = solve(&loose, residual, start);

    let (tight_result, tight_x, _) = solve(&tight, residual, start);

    assert_eq!(
        loose_result.termination_reason,
        TerminationReason::CostConverged
    );
    assert_eq!(loose_result.iterations, 0);
    assert_eq!(loose_x, start);
    assert_eq!(loose_result.final_cost, loose_states[0].cost);

    assert_eq!(
        tight_result.termination_reason,
        TerminationReason::MaxIterations
    );
    assert_eq!(tight_result.iterations, 1);
    assert!(tight_x.abs() < start);
    assert!(tight_result.final_cost < loose_result.final_cost);
}
