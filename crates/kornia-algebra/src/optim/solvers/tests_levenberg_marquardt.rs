use super::*;
use crate::optim::{PriorFactor, Problem, Variable};

use crate::optim::core::{Factor, LinearizationResult};

/// Scalar residual r(x) = x² - 1 with analytic Jacobian J(x) = 2x.
/// Near zero, the small Jacobian can produce an uphill LM trial step.
struct NonlinearFactor;

impl Factor for NonlinearFactor {
    fn linearize(
        &self,
        params: &[&[f32]],
        compute_jacobian: bool,
    ) -> crate::optim::core::FactorResult<LinearizationResult> {
        let x = match params {
            [values] if values.len() == 1 => values[0],
            _ => {
                return Err(FactorError::DimensionMismatch {
                    expected: 1,
                    actual: params.first().map_or(0, |values| values.len()),
                });
            }
        };

        let residuals = vec![x * x - 1.0];
        let jacobian = compute_jacobian.then(|| vec![2.0 * x]);

        Ok(LinearizationResult::new(residuals, jacobian, 1))
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn num_variables(&self) -> usize {
        1
    }

    fn variable_local_dim(&self, _idx: usize) -> usize {
        1
    }
}

#[test]
fn test_simple_1d_optimization() {
    // Minimize (x - 5)^2
    let mut problem = Problem::new();
    let var = Variable::euclidean("x", 1);
    problem.add_variable(var, vec![0.0]).unwrap();

    let factor = PriorFactor::new(vec![5.0]);
    problem
        .add_factor(Box::new(factor), vec!["x".to_string()])
        .unwrap();

    let optimizer = LevenbergMarquardt::default();
    let result = optimizer.optimize(&mut problem).unwrap();

    assert!(result.iterations > 0);
    assert!(result.final_cost < 1e-6);
    assert!(
        result.termination_reason == TerminationReason::CostConverged
            || result.termination_reason == TerminationReason::GradientConverged
    );

    let x = problem.get_variables().get("x").unwrap();
    assert!((x.values[0] - 5.0).abs() < 1e-3);
}

#[test]
fn test_multi_variable_optimization() {
    // Minimize (x - 1)^2 + (y - 2)^2 + (z - 3)^2
    let mut problem = Problem::new();
    problem
        .add_variable(Variable::euclidean("x", 1), vec![0.0])
        .unwrap();
    problem
        .add_variable(Variable::euclidean("y", 1), vec![0.0])
        .unwrap();
    problem
        .add_variable(Variable::euclidean("z", 1), vec![0.0])
        .unwrap();

    problem
        .add_factor(Box::new(PriorFactor::new(vec![1.0])), vec!["x".to_string()])
        .unwrap();
    problem
        .add_factor(Box::new(PriorFactor::new(vec![2.0])), vec!["y".to_string()])
        .unwrap();
    problem
        .add_factor(Box::new(PriorFactor::new(vec![3.0])), vec!["z".to_string()])
        .unwrap();

    let optimizer = LevenbergMarquardt::default();
    let result = optimizer.optimize(&mut problem).unwrap();

    assert!(result.final_cost < 1e-6);

    let vars = problem.get_variables();
    assert!((vars["x"].values[0] - 1.0).abs() < 1e-3);
    assert!((vars["y"].values[0] - 2.0).abs() < 1e-3);
    assert!((vars["z"].values[0] - 3.0).abs() < 1e-3);
}

#[test]
fn test_optimizer_default() {
    let optimizer = LevenbergMarquardt::default();
    assert_eq!(optimizer.lambda_init, 1e-3);
    assert_eq!(optimizer.lambda_max, 1e10);
    assert_eq!(optimizer.lambda_factor, 10.0);
    assert_eq!(optimizer.max_iterations, 50);
}

fn nonlinear_problem(x_init: f32) -> Problem {
    let mut problem = Problem::new();
    problem
        .add_variable(Variable::euclidean("x", 1), vec![x_init])
        .unwrap();
    problem
        .add_factor(Box::new(NonlinearFactor), vec!["x".to_string()])
        .unwrap();
    problem
}

fn opposing_priors_problem(x_init: f32) -> Problem {
    let mut problem = Problem::new();
    problem
        .add_variable(Variable::euclidean("x", 1), vec![x_init])
        .unwrap();
    problem
        .add_factor(
            Box::new(PriorFactor::new(vec![-1.0])),
            vec!["x".to_string()],
        )
        .unwrap();
    problem
        .add_factor(Box::new(PriorFactor::new(vec![1.0])), vec!["x".to_string()])
        .unwrap();
    problem
}

/// Evaluates the first LM trial step and reverts it, returning
/// `(trial_cost, jtr, delta)` without altering `problem`.
fn probe_first_step(
    optimizer: &LevenbergMarquardt,
    problem: &mut Problem,
) -> (f32, DVecF32, DVecF32) {
    let layout = VariableLayout::from_problem(problem).unwrap();
    let (jtj, jtr) = LinearSystemBuilder::build(problem, &layout).unwrap();
    let delta = optimizer
        .solve_damped_system(jtj, &jtr, optimizer.lambda_init, layout.total_local_dim)
        .unwrap();
    let (trial_cost, snapshot) = optimizer
        .apply_step(problem, &layout.var_names, &delta)
        .unwrap();
    optimizer
        .revert_step(problem, &layout.var_names, snapshot)
        .unwrap();
    (trial_cost, jtr, delta)
}

#[test]
fn test_cost_converge_never_fires_on_uphill_step() {
    let optimizer = LevenbergMarquardt {
        lambda_init: 0.11,
        cost_tolerance: 0.1,
        max_iterations: 1,
        ..LevenbergMarquardt::default()
    };

    let x_init = 0.1_f32;
    let mut problem = nonlinear_problem(x_init);
    let initial_cost = problem.compute_total_cost().unwrap();

    // The first trial increases cost by about 5.4%, below the 10%
    // tolerance that previously allowed an uphill step to converge.
    let (trial_cost, jtr, delta) = probe_first_step(&optimizer, &mut problem);
    let relative_increase = (trial_cost - initial_cost) / initial_cost;

    assert!(jtr.norm() >= optimizer.gradient_tolerance);
    assert!(delta.norm() >= LevenbergMarquardt::STEP_SIZE_TOLERANCE);
    assert!(relative_increase > LevenbergMarquardt::COST_ROUNDING);
    assert!(relative_increase < optimizer.cost_tolerance);

    let mut first_step = None;
    let result = optimizer
        .optimize_with_callback(&mut problem, |_, state| {
            if state.iteration == 1 {
                first_step = Some(*state);
            }
            true
        })
        .unwrap();

    let state = first_step.expect("expected a completed first iteration");
    let expected_lambda = optimizer.lambda_init * optimizer.lambda_factor;

    assert_eq!(state.last_step_accepted, Some(false));
    assert_eq!(state.lambda, expected_lambda);
    assert_eq!(state.cost, initial_cost);

    assert_eq!(result.termination_reason, TerminationReason::MaxIterations);
    assert_eq!(result.iterations, 1);
    assert_eq!(result.final_cost, initial_cost);

    assert_eq!(problem.get_variables()["x"].values[0], x_init);
    assert_eq!(problem.compute_total_cost().unwrap(), initial_cost);
}

#[test]
fn test_cost_converges_after_accepted_step() {
    let x_init = 0.0078125_f32; // 2^-7
    let mut problem = opposing_priors_problem(x_init);
    let initial_cost = problem.compute_total_cost().unwrap();

    let optimizer = LevenbergMarquardt {
        cost_tolerance: 1e-4,
        ..LevenbergMarquardt::default()
    };

    let (trial_cost, jtr, delta) = probe_first_step(&optimizer, &mut problem);
    assert!(jtr.norm() >= optimizer.gradient_tolerance);
    assert!(delta.norm() >= LevenbergMarquardt::STEP_SIZE_TOLERANCE);
    assert!(trial_cost < initial_cost);
    assert!((initial_cost - trial_cost) / initial_cost < optimizer.cost_tolerance);

    let result = optimizer.optimize(&mut problem).unwrap();
    let x_final = problem.get_variables()["x"].values[0];
    let final_cost = problem.compute_total_cost().unwrap();

    assert_eq!(result.termination_reason, TerminationReason::CostConverged);
    assert_eq!(result.iterations, 1);
    assert!(x_final.abs() < x_init.abs());
    assert!(final_cost < initial_cost);
    assert_eq!(result.final_cost, final_cost);
}

#[test]
fn test_cost_converges_on_equal_cost_stagnation() {
    let x_init = 1.0_f32 / 32_768.0; // 2^-15 = 0.000030517578125
    let mut problem = opposing_priors_problem(x_init);
    let initial_cost = problem.compute_total_cost().unwrap();
    let optimizer = LevenbergMarquardt::default();

    let (trial_cost, jtr, delta) = probe_first_step(&optimizer, &mut problem);
    assert!(jtr.norm() >= optimizer.gradient_tolerance);
    assert!(delta.norm() >= LevenbergMarquardt::STEP_SIZE_TOLERANCE);
    assert_eq!(trial_cost, initial_cost);

    let result = optimizer.optimize(&mut problem).unwrap();
    let x_final = problem.get_variables()["x"].values[0];
    let final_cost = problem.compute_total_cost().unwrap();

    assert_eq!(result.termination_reason, TerminationReason::CostConverged);
    assert_eq!(result.iterations, 1);
    assert_eq!(x_final, x_init);
    assert_eq!(final_cost, initial_cost);
    assert_eq!(result.final_cost, initial_cost);
}

#[test]
fn test_cost_converges_on_positive_cost_noise() {
    let x_init = 6e-6_f32;
    let mut problem = opposing_priors_problem(x_init);
    let initial_cost = problem.compute_total_cost().unwrap();
    let optimizer = LevenbergMarquardt::default();

    let (trial_cost, jtr, delta) = probe_first_step(&optimizer, &mut problem);
    let noise_limit = LevenbergMarquardt::COST_ROUNDING * initial_cost;
    assert!(jtr.norm() >= optimizer.gradient_tolerance);
    assert!(delta.norm() >= LevenbergMarquardt::STEP_SIZE_TOLERANCE);
    assert!(trial_cost > initial_cost);
    assert!(trial_cost - initial_cost <= noise_limit);

    let result = optimizer.optimize(&mut problem).unwrap();
    let x_final = problem.get_variables()["x"].values[0];
    let final_cost = problem.compute_total_cost().unwrap();

    assert_eq!(result.termination_reason, TerminationReason::CostConverged);
    assert_eq!(result.iterations, 1);
    assert_eq!(x_final, x_init);
    assert_eq!(final_cost, initial_cost);
    assert_eq!(result.final_cost, initial_cost);
}

#[test]
fn test_meaningful_predicted_reduction_prevents_stagnation() {
    let x_init = 0.25_f32;
    let mut problem = nonlinear_problem(x_init);
    let initial_cost = problem.compute_total_cost().unwrap();

    // For r(x) = x^2 - 1, F(y) == F(x) at y = sqrt(2 - x^2). Stepping 1 f32 ULP
    // past y yields a small uphill increase inside COST_ROUNDING while keeping
    // lambda < J^T J and predicted_reduction >> cost_tolerance.
    let x64 = f64::from(x_init);
    let y_trial = ((2.0 - x64 * x64).sqrt() as f32).next_up();
    let delta_target = f64::from(y_trial - x_init);
    let lambda_init = ((2.0 * x64 * (1.0 - x64 * x64)) / delta_target - 4.0 * x64 * x64) as f32;

    let optimizer = LevenbergMarquardt {
        lambda_init,
        cost_tolerance: 1e-3,
        max_iterations: 1,
        ..LevenbergMarquardt::default()
    };

    let (trial_cost, jtr, delta) = probe_first_step(&optimizer, &mut problem);
    let noise_limit = LevenbergMarquardt::COST_ROUNDING * initial_cost;
    let neg_grad_dot = -jtr.dot(&delta);
    let damping_term = lambda_init * delta.dot(&delta);
    assert!(jtr.norm() >= optimizer.gradient_tolerance);
    assert!(delta.norm() >= LevenbergMarquardt::STEP_SIZE_TOLERANCE);
    assert!(trial_cost > initial_cost);
    assert!(trial_cost - initial_cost <= noise_limit);
    assert!(2.0 * damping_term <= neg_grad_dot);
    assert!(neg_grad_dot + damping_term > optimizer.cost_tolerance * initial_cost);

    let mut rejected_lambda = None;
    let result = optimizer
        .optimize_with_callback(&mut problem, |_problem, state| {
            if state.last_step_accepted == Some(false) {
                rejected_lambda = Some(state.lambda);
            }
            true
        })
        .unwrap();

    let x_final = problem.get_variables()["x"].values[0];
    let final_cost = problem.compute_total_cost().unwrap();

    assert_eq!(result.termination_reason, TerminationReason::MaxIterations);
    assert_eq!(result.iterations, 1);
    assert!(rejected_lambda.expect("expected uphill rejection") > optimizer.lambda_init);
    assert_eq!(x_final, x_init);
    assert_eq!(final_cost, initial_cost);
    assert_eq!(result.final_cost, initial_cost);
}

#[test]
fn test_optimizer_recovers_after_rejected_step() {
    let mut problem = nonlinear_problem(0.1_f32);
    let optimizer = LevenbergMarquardt::default();

    let mut saw_rejected_step = false;
    let mut saw_increased_lambda = false;
    let mut saw_accepted_after_rejection = false;

    let result = optimizer
        .optimize_with_callback(&mut problem, |_problem, state| {
            match state.last_step_accepted {
                Some(false) => {
                    saw_rejected_step = true;
                    if state.lambda > optimizer.lambda_init {
                        saw_increased_lambda = true;
                    }
                }
                Some(true) if saw_rejected_step => {
                    saw_accepted_after_rejection = true;
                }
                _ => {}
            }
            true
        })
        .unwrap();

    let x_final = problem.get_variables()["x"].values[0];
    let final_cost = problem.compute_total_cost().unwrap();

    assert!(saw_rejected_step);
    assert!(saw_increased_lambda);
    assert!(saw_accepted_after_rejection);
    assert!(matches!(
        result.termination_reason,
        TerminationReason::CostConverged | TerminationReason::GradientConverged
    ));
    assert!((x_final - 1.0).abs() < 1e-3);
    assert!(final_cost < 1e-6);
    assert_eq!(result.final_cost, final_cost);
    assert!(result.iterations < optimizer.max_iterations);
}

#[test]
fn test_large_initial_damping_does_not_report_convergence() {
    let x_init = 1_000_000.0_f32;
    let mut problem = Problem::new();
    problem
        .add_variable(Variable::euclidean("x", 1), vec![x_init])
        .unwrap();
    problem
        .add_factor(Box::new(PriorFactor::new(vec![0.0])), vec!["x".to_string()])
        .unwrap();

    let initial_cost = problem.compute_total_cost().unwrap();
    let optimizer = LevenbergMarquardt {
        lambda_init: 1e8,
        ..LevenbergMarquardt::default()
    };

    let (trial_cost, jtr, delta) = probe_first_step(&optimizer, &mut problem);
    let reduction_limit = optimizer.cost_tolerance * initial_cost;
    let neg_grad_dot = -jtr.dot(&delta);
    let damping_term = optimizer.lambda_init * delta.dot(&delta);
    assert!(jtr.norm() >= optimizer.gradient_tolerance);
    assert!(delta.norm() >= LevenbergMarquardt::STEP_SIZE_TOLERANCE);
    assert_eq!(trial_cost, initial_cost);
    assert!(neg_grad_dot + damping_term <= reduction_limit);
    assert!(2.0 * damping_term > neg_grad_dot);

    let result = optimizer.optimize(&mut problem).unwrap();
    let x_final = problem.get_variables()["x"].values[0];
    let final_cost = problem.compute_total_cost().unwrap();

    assert_eq!(
        result.termination_reason,
        TerminationReason::LambdaMaxExceeded
    );
    assert_eq!(result.iterations, 3);
    assert_eq!(x_final, x_init);
    assert_eq!(final_cost, initial_cost);
    assert_eq!(result.final_cost, initial_cost);
}

#[test]
fn test_stagnation_rejects_meaningful_actual_increase_under_loose_tolerance() {
    let optimizer = LevenbergMarquardt {
        cost_tolerance: 0.1,
        ..LevenbergMarquardt::default()
    };
    let current_cost = 1.0_f32;
    let new_cost = 1.01_f32;
    let jtr = DVecF32::from_vec(vec![-1e-4]);
    let delta = DVecF32::from_vec(vec![1e-4]);
    let lambda = 1e-3;

    let reduction_limit = optimizer.cost_tolerance * current_cost;
    let neg_grad_dot = -jtr.dot(&delta);
    let damping_term = lambda * delta.dot(&delta);
    assert!(2.0 * damping_term <= neg_grad_dot);
    assert!(neg_grad_dot + damping_term <= reduction_limit);
    assert!(new_cost - current_cost < optimizer.cost_tolerance * current_cost);
    assert!(new_cost - current_cost > LevenbergMarquardt::COST_ROUNDING * current_cost);

    assert!(!optimizer.rejection_is_rounding(current_cost, new_cost, &jtr, &delta, lambda));
    // Positive control: identical model terms with zero cost increase qualify as stagnation.
    assert!(optimizer.rejection_is_rounding(current_cost, current_cost, &jtr, &delta, lambda));
}

#[test]
fn test_cost_tolerance_that_is_not_positive_disables_cost_convergence() {
    // Already solved: a step changes the cost by rounding at most.
    for cost_tolerance in [0.0, -1.0, f32::NAN] {
        let optimizer = LevenbergMarquardt {
            cost_tolerance,
            max_iterations: 2,
            ..LevenbergMarquardt::default()
        };
        let mut problem = opposing_priors_problem(1.0 / 32_768.0);
        let result = optimizer.optimize(&mut problem).unwrap();
        assert_eq!(result.termination_reason, TerminationReason::MaxIterations);
    }
}

#[test]
fn test_cost_converges_below_f32_resolution() {
    // A tolerance no `f32` cost change can meet still ends a solved problem.
    let optimizer = LevenbergMarquardt {
        cost_tolerance: 1e-8,
        ..LevenbergMarquardt::default()
    };
    let mut problem = opposing_priors_problem(1.0 / 32_768.0);
    let result = optimizer.optimize(&mut problem).unwrap();
    assert_eq!(result.termination_reason, TerminationReason::CostConverged);
    assert_eq!(result.iterations, 1);
}
