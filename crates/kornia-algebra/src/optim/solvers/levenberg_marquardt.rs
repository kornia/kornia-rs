//! Levenberg-Marquardt optimizer for non-linear least squares optimization
//!
//! The Levenberg-Marquardt algorithm is a trust-region method that combines
//! the advantages of gradient descent and Gauss-Newton methods. It solves
//! the damped normal equations: (J^T J + λI) δ = -J^T r

use crate::param::ParamError;
use crate::{DMatF32, DVecF32};
use thiserror::Error;

use super::linear_system::{LinearSystemBuilder, VariableLayout};
use crate::optim::core::{FactorError, Problem, ProblemError};

/// Errors that can occur during optimization.
#[derive(Debug, Error)]
pub enum OptimizerError {
    /// Problem-related error
    #[error("Problem error: {0}")]
    Problem(#[from] ProblemError),

    /// Factor evaluation failed
    #[error("Factor evaluation failed: {0}")]
    Factor(#[from] FactorError),

    /// Linear system solve failed (singular matrix)
    #[error("Linear system solve failed: {0}")]
    SolveFailed(String),

    /// Maximum iterations reached
    #[error("Maximum iterations ({0}) reached")]
    MaxIterations(usize),

    /// Numerical instability detected
    #[error("Numerical instability: {0}")]
    NumericalInstability(String),

    /// Parameter update failed
    #[error("Parameter update failed: {0}")]
    Param(#[from] ParamError),
}

/// Result of an optimization run.
#[derive(Debug, Clone)]
pub struct OptimizerResult {
    /// Final cost (sum of squared residuals)
    pub final_cost: f32,
    /// Number of iterations performed
    pub iterations: usize,
    /// Reason for termination
    pub termination_reason: TerminationReason,
}

/// Reason why the optimizer terminated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TerminationReason {
    /// Converged: cost change below tolerance
    CostConverged,
    /// Converged: gradient norm below tolerance
    GradientConverged,
    /// Maximum iterations reached
    MaxIterations,
    /// Lambda exceeded maximum (likely numerical issues)
    LambdaMaxExceeded,
    /// Optimization stopped early by user callback
    Interrupted,
}

/// Levenberg-Marquardt optimizer configuration.
#[derive(Debug, Clone)]
pub struct LevenbergMarquardt {
    /// Initial damping parameter
    pub lambda_init: f32,
    /// Maximum damping parameter
    pub lambda_max: f32,
    /// Factor for lambda adaptation
    pub lambda_factor: f32,
    /// Maximum number of iterations
    pub max_iterations: usize,
    /// Convergence threshold for cost change
    pub cost_tolerance: f32,
    /// Convergence threshold for gradient norm
    pub gradient_tolerance: f32,
}

impl Default for LevenbergMarquardt {
    fn default() -> Self {
        Self {
            lambda_init: 1e-3,
            lambda_max: 1e10,
            lambda_factor: 10.0,
            max_iterations: 50,
            cost_tolerance: 1e-6,
            gradient_tolerance: 1e-6,
        }
    }
}

/// Snapshot of the optimizer state for callbacks.
#[derive(Debug, Clone, Copy)]
pub struct OptimizerState {
    pub iteration: usize,
    pub cost: f32,
    pub lambda: f32,
    pub last_step_accepted: Option<bool>,
}

impl LevenbergMarquardt {
    /// Minimum step norm threshold. Steps smaller than this are considered zero.
    const STEP_SIZE_TOLERANCE: f32 = 1e-6;
    /// Relative cost-change threshold treated as `f32` evaluation noise near an optimum.
    const COST_NOISE_TOLERANCE: f32 = 8.0 * f32::EPSILON;

    pub fn optimize(&self, problem: &mut Problem) -> Result<OptimizerResult, OptimizerError> {
        self.optimize_with_callback(problem, |_problem, _state| true)
    }

    /// Optimizes the problem using Levenberg-Marquardt iterations.
    ///
    /// Each iteration builds and solves the damped normal equations, then
    /// evaluates the resulting trial step. Finite improving steps are accepted
    /// and decrease the damping factor; non-improving or nonfinite trial steps
    /// are reverted and increase the damping factor unless numerical stagnation
    /// is detected.
    ///
    /// The callback is invoked once after initialization (`iteration == 0`,
    /// `last_step_accepted == None`) and after each non-terminating iteration.
    /// Returning `false` stops optimization with
    /// [`TerminationReason::Interrupted`]. Iterations that already satisfy a
    /// termination condition return without invoking the callback.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError`] if the problem has no variables, factors, or
    /// degrees of freedom, or if factor evaluation, linear solving, or
    /// parameter updates fail.
    pub fn optimize_with_callback<F>(
        &self,
        problem: &mut Problem,
        mut callback: F,
    ) -> Result<OptimizerResult, OptimizerError>
    where
        F: FnMut(&Problem, &OptimizerState) -> bool,
    {
        let variables = problem.get_variables();
        let factors = problem.get_factors();

        if variables.is_empty() {
            return Err(OptimizerError::NumericalInstability(
                "No variables in problem".to_string(),
            ));
        }

        if factors.is_empty() {
            return Err(OptimizerError::NumericalInstability(
                "No factors in problem".to_string(),
            ));
        }

        let layout = VariableLayout::from_problem(problem)?;
        let var_names = &layout.var_names;

        if layout.total_local_dim == 0 {
            return Err(OptimizerError::NumericalInstability(
                "Total parameter dimension is zero".to_string(),
            ));
        }

        // Compute initial cost
        let mut current_cost = problem.compute_total_cost()?;

        let mut lambda = self.lambda_init;
        let mut iterations = 0;

        let init_state = OptimizerState {
            iteration: 0,
            cost: current_cost,
            lambda,
            last_step_accepted: None,
        };
        if !callback(problem, &init_state) {
            return Ok(OptimizerResult {
                final_cost: current_cost,
                iterations,
                termination_reason: TerminationReason::Interrupted,
            });
        }

        loop {
            if iterations >= self.max_iterations {
                return Ok(OptimizerResult {
                    final_cost: current_cost,
                    iterations,
                    termination_reason: TerminationReason::MaxIterations,
                });
            }

            // Build normal equations: J^T J and J^T r
            let (jtj, jtr) = LinearSystemBuilder::build(problem, &layout)?;

            // Check gradient convergence
            let gradient_norm = jtr.norm();
            if gradient_norm < self.gradient_tolerance {
                return Ok(OptimizerResult {
                    final_cost: current_cost,
                    iterations,
                    termination_reason: TerminationReason::GradientConverged,
                });
            }
            // Solve damped system: (J^T J + λI) δ = -J^T r
            let delta = self.solve_damped_system(jtj, &jtr, lambda, layout.total_local_dim)?;

            // Compute step size
            let step_norm = delta.norm();
            if step_norm < Self::STEP_SIZE_TOLERANCE {
                // Step is essentially zero, consider converged
                return Ok(OptimizerResult {
                    final_cost: current_cost,
                    iterations,
                    termination_reason: TerminationReason::CostConverged,
                });
            }

            // Apply step and compute new cost (also returns snapshot for reverting)
            let (new_cost, snapshot) = self.apply_step(problem, var_names, &delta)?;

            let cost_change = current_cost - new_cost;

            let mut last_step_accepted = false;
            if new_cost.is_finite() && cost_change > 0.0 {
                // Compute relative change against the previous accepted cost.
                let relative_cost_change = if current_cost > 0.0 {
                    cost_change / current_cost
                } else {
                    cost_change
                };

                // Step improved cost: accept it and decrease lambda
                current_cost = new_cost;
                lambda = (lambda / self.lambda_factor).max(1e-10);
                last_step_accepted = true;
                iterations += 1;

                if relative_cost_change < self.cost_tolerance {
                    return Ok(OptimizerResult {
                        final_cost: current_cost,
                        iterations,
                        termination_reason: TerminationReason::CostConverged,
                    });
                }
            } else {
                // Step did not improve cost: revert to the last accepted state
                self.revert_step(problem, var_names, snapshot)?;
                iterations += 1;

                if self.is_numerical_stagnation(current_cost, new_cost, &jtr, &delta, lambda) {
                    return Ok(OptimizerResult {
                        final_cost: current_cost,
                        iterations,
                        termination_reason: TerminationReason::CostConverged,
                    });
                }

                lambda *= self.lambda_factor;

                if lambda > self.lambda_max {
                    return Ok(OptimizerResult {
                        final_cost: current_cost,
                        iterations,
                        termination_reason: TerminationReason::LambdaMaxExceeded,
                    });
                }
            }

            let state = OptimizerState {
                iteration: iterations,
                cost: current_cost,
                lambda,
                last_step_accepted: Some(last_step_accepted),
            };
            if !callback(problem, &state) {
                return Ok(OptimizerResult {
                    final_cost: current_cost,
                    iterations,
                    termination_reason: TerminationReason::Interrupted,
                });
            }
        }
    }

    /// Returns whether a rejected trial step represents `f32` numerical
    /// stagnation near an optimum rather than a genuine uphill or overdamped step.
    fn is_numerical_stagnation(
        &self,
        current_cost: f32,
        new_cost: f32,
        jtr: &DVecF32,
        delta: &DVecF32,
        lambda: f32,
    ) -> bool {
        if self.cost_tolerance <= 0.0
            || !current_cost.is_finite()
            || !new_cost.is_finite()
            || current_cost < 0.0
        {
            return false;
        }

        let noise_limit = Self::COST_NOISE_TOLERANCE * current_cost;
        let cost_increase = new_cost - current_cost;
        if cost_increase > noise_limit {
            return false;
        }

        // Local weighted quadratic model predicted reduction for F(x) = sum(rho(||r||^2)):
        //   pred = -2 * δ^T (J_w^T r_w) - δ^T (J_w^T J_w) δ = -δ^T (J_w^T r_w) + λ‖δ‖²
        // Since -δ^T (J_w^T r_w) = δ^T (J_w^T J_w) δ + λ‖δ‖², requiring
        // 2λ‖δ‖² <= -δ^T (J_w^T r_w) checks λ‖δ‖² <= δ^T (J_w^T J_w) δ along δ
        // without cancellation.
        let neg_grad_dot = -jtr.dot(delta);
        let damping_term = lambda * delta.dot(delta);
        let predicted_reduction = neg_grad_dot + damping_term;

        neg_grad_dot.is_finite()
            && damping_term.is_finite()
            && predicted_reduction.is_finite()
            && neg_grad_dot >= 0.0
            && damping_term >= 0.0
            && 2.0 * damping_term <= neg_grad_dot
            && predicted_reduction <= noise_limit
    }

    /// Solve the damped system (J^T J + λI) δ = -J^T r.
    fn solve_damped_system(
        &self,
        mut jtj: DMatF32,
        jtr: &DVecF32,
        lambda: f32,
        dim: usize,
    ) -> Result<DVecF32, OptimizerError> {
        // Build damped Hessian in-place: H = J^T J + λI
        // Add lambda to diagonal elements
        for i in 0..dim {
            jtj[(i, i)] += lambda;
        }

        // Solve H δ = -J^T r
        let rhs = -jtr;
        let lu = jtj.lu();
        let delta = lu
            .solve(&rhs)
            .ok_or_else(|| OptimizerError::SolveFailed("LU solve failed".to_string()))?;

        Ok(delta)
    }

    fn apply_step(
        &self,
        problem: &mut Problem,
        var_names: &[String],
        delta: &DVecF32,
    ) -> Result<(f32, Vec<Vec<f32>>), OptimizerError> {
        let variables = problem.get_variables_mut();
        let mut param_offset = 0;

        // Snapshot current values so we can revert safely on manifolds.
        let mut snapshot: Vec<Vec<f32>> = Vec::with_capacity(var_names.len());

        for var_name in var_names {
            let var =
                variables
                    .get_mut(var_name)
                    .ok_or_else(|| ProblemError::VariableNotFound {
                        name: var_name.clone(),
                    })?;

            snapshot.push(var.values.clone());

            let local = var.local_dim();
            let delta_block = &delta.as_slice()[param_offset..param_offset + local];

            var.var_type.apply_plus(&mut var.values, delta_block)?;

            param_offset += local;
        }

        // A trial step can land in an infeasible region (e.g. a reprojected
        // point behind the camera). Treat that as an infinitely bad cost so
        // the step is naturally rejected and lambda increased, rather than
        // aborting the whole optimization.
        let cost = match problem.compute_total_cost() {
            Ok(cost) => cost,
            Err(ProblemError::FactorEvaluation(
                FactorError::InvalidParameters(_) | FactorError::NumericalInstability(_),
            )) => f32::INFINITY,
            Err(e) => return Err(OptimizerError::from(e)),
        };
        Ok((cost, snapshot))
    }

    /// Revert the step to the previous values.
    fn revert_step(
        &self,
        problem: &mut Problem,
        var_names: &[String],
        snapshot: Vec<Vec<f32>>,
    ) -> Result<(), OptimizerError> {
        let variables = problem.get_variables_mut();

        debug_assert_eq!(var_names.len(), snapshot.len());

        for (var_name, old_vals) in var_names.iter().zip(snapshot) {
            let var =
                variables
                    .get_mut(var_name)
                    .ok_or_else(|| ProblemError::VariableNotFound {
                        name: var_name.clone(),
                    })?;
            var.values = old_vals;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::{PriorFactor, Problem, Variable};

    use crate::optim::core::{Factor, LinearizationResult};

    struct NonlinearFactor;

    impl Factor for NonlinearFactor {
        fn linearize(
            &self,
            params: &[&[f32]],
            compute_jacobian: bool,
        ) -> crate::optim::core::FactorResult<LinearizationResult> {
            if params.len() != 1 || params[0].len() != 1 {
                return Err(FactorError::DimensionMismatch {
                    expected: 1,
                    actual: params.first().map_or(0, |p| p.len()),
                });
            }

            let x = params[0][0];
            let residual = x * x - 1.0;

            let jacobian = if compute_jacobian {
                Some(vec![2.0 * x])
            } else {
                None
            };

            Ok(LinearizationResult::new(vec![residual], jacobian, 1))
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
        let x_init = 0.1_f32;
        let mut problem = nonlinear_problem(x_init);
        let initial_cost = problem.compute_total_cost().unwrap();

        let optimizer = LevenbergMarquardt {
            lambda_init: 0.11,
            cost_tolerance: 0.1,
            max_iterations: 1,
            ..LevenbergMarquardt::default()
        };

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
        let rejected_lambda = rejected_lambda.expect("expected uphill step rejection");

        assert!((rejected_lambda - 1.1).abs() < 1e-6);
        assert_eq!(result.termination_reason, TerminationReason::MaxIterations);
        assert_eq!(result.iterations, 1);
        assert_eq!(x_final, x_init);
        assert_eq!(final_cost, initial_cost);
        assert_eq!(result.final_cost, initial_cost);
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
        let noise_limit = LevenbergMarquardt::COST_NOISE_TOLERANCE * initial_cost;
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
        // past y yields a small uphill increase inside COST_NOISE_TOLERANCE while
        // keeping lambda < J^T J and predicted_reduction >> noise_limit.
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
        let noise_limit = LevenbergMarquardt::COST_NOISE_TOLERANCE * initial_cost;
        let neg_grad_dot = -jtr.dot(&delta);
        let damping_term = lambda_init * delta.dot(&delta);
        assert!(jtr.norm() >= optimizer.gradient_tolerance);
        assert!(delta.norm() >= LevenbergMarquardt::STEP_SIZE_TOLERANCE);
        assert!(trial_cost > initial_cost);
        assert!(trial_cost - initial_cost <= noise_limit);
        assert!(2.0 * damping_term <= neg_grad_dot);
        assert!(neg_grad_dot + damping_term > noise_limit);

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
        let noise_limit = LevenbergMarquardt::COST_NOISE_TOLERANCE * initial_cost;
        let neg_grad_dot = -jtr.dot(&delta);
        let damping_term = optimizer.lambda_init * delta.dot(&delta);
        assert!(jtr.norm() >= optimizer.gradient_tolerance);
        assert!(delta.norm() >= LevenbergMarquardt::STEP_SIZE_TOLERANCE);
        assert_eq!(trial_cost, initial_cost);
        assert!(neg_grad_dot + damping_term <= noise_limit);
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

        let noise_limit = LevenbergMarquardt::COST_NOISE_TOLERANCE * current_cost;
        let neg_grad_dot = -jtr.dot(&delta);
        let damping_term = lambda * delta.dot(&delta);
        assert!(2.0 * damping_term <= neg_grad_dot);
        assert!(neg_grad_dot + damping_term <= noise_limit);
        assert!(new_cost - current_cost < optimizer.cost_tolerance * current_cost);
        assert!(new_cost - current_cost > noise_limit);

        assert!(!optimizer.is_numerical_stagnation(current_cost, new_cost, &jtr, &delta, lambda));
        // Positive control: identical model terms with zero cost increase qualify as stagnation.
        assert!(optimizer.is_numerical_stagnation(
            current_cost,
            current_cost,
            &jtr,
            &delta,
            lambda
        ));
    }
}
