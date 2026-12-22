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
    /// Relative cost decrease below which the solve has converged.
    ///
    /// An accepted step is judged by the decrease it made. A rejected step is always undone; it
    /// ends the solve only if the linearized problem predicts a decrease below this value, damping
    /// does not dominate the step, and rounding can explain the cost increase. Zero, a negative
    /// value or NaN disables both tests; the gradient and step-size tests still apply.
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
    /// A rejected step with a smaller norm than this ends the solve.
    const STEP_SIZE_TOLERANCE: f32 = 1e-6;
    /// Largest relative cost increase that rounding can explain: about `sqrt(f32::EPSILON)`. Each
    /// residual is a small difference of large values, so its rounding error is relative to those
    /// values and not to the cost. In pose-only bundle adjustment, with its `f32` projection, image
    /// coordinates of a few hundred pixels and 20 points, the cost of a solved pose moves by up to
    /// 145 `EPSILON` for 1 px residuals and 1505 for 0.1 px.
    const COST_ROUNDING: f32 = 2896.0 * f32::EPSILON;

    pub fn optimize(&self, problem: &mut Problem) -> Result<OptimizerResult, OptimizerError> {
        self.optimize_with_callback(problem, |_problem, _state| true)
    }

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
            // A system that is singular in `f32` gives no step to try, only more damping.
            let step = match self.solve_damped_system(jtj, &jtr, lambda, layout.total_local_dim) {
                Ok(delta) => Some(delta),
                Err(OptimizerError::SolveFailed(_)) => None,
                Err(e) => return Err(e),
            };
            iterations += 1;

            let mut last_step_accepted = false;
            let mut converged = false;
            if let Some(delta) = step {
                // Apply step and compute new cost (also returns snapshot for reverting)
                let (new_cost, snapshot) = self.apply_step(problem, var_names, &delta)?;
                // An infinite or NaN trial cost is not a decrease.
                last_step_accepted = new_cost < current_cost;
                if last_step_accepted {
                    converged = (current_cost - new_cost) / current_cost < self.cost_tolerance;
                    current_cost = new_cost;
                } else {
                    self.revert_step(problem, var_names, snapshot)?;
                    // The solve is done if rounding decided the sign of the cost change and no
                    // decrease worth having is left. Both comparisons are false for NaN.
                    let stalled = new_cost - current_cost <= Self::COST_ROUNDING * current_cost
                        && undamped_decrease(&jtr, &delta, lambda)
                            .is_some_and(|left| left < self.cost_tolerance * current_cost);
                    // Only a small step that does not help ends the solve: how much a step of a
                    // given size matters depends on the units, such as the nearest point's depth.
                    converged = stalled || delta.norm() < Self::STEP_SIZE_TOLERANCE;
                }
            }
            if converged {
                return Ok(OptimizerResult {
                    final_cost: current_cost,
                    iterations,
                    termination_reason: TerminationReason::CostConverged,
                });
            }

            if last_step_accepted {
                lambda = (lambda / self.lambda_factor).max(1e-10);
            } else {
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

/// The cost decrease the linearized problem predicts for the step `δ`, or `None` if damping
/// dominates the step.
///
/// `(H + λI) δ = -g` with `H = JᵀJ` and `g = Jᵀr`, so the linearized cost falls by
/// `-2gᵀδ - δᵀHδ = -gᵀδ + λ‖δ‖²`. Damping dominates when `λ‖δ‖² > δᵀHδ`; such a step predicts a
/// small decrease wherever it starts, which says nothing about the distance to the minimum.
fn undamped_decrease(gradient: &DVecF32, step: &DVecF32, lambda: f32) -> Option<f32> {
    let descent = -gradient.dot(step);
    let damping = lambda * step.dot(step);
    (2.0 * damping <= descent).then_some(descent + damping)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::core::{Factor, FactorResult, LinearizationResult};
    use crate::optim::{PriorFactor, Problem, Variable};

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

    /// Residuals `1000 (x + y) - 1000` and 1: only the sum of the two unknowns is observed.
    struct SumFactor;

    impl Factor for SumFactor {
        fn linearize(&self, params: &[&[f32]], _: bool) -> FactorResult<LinearizationResult> {
            let residual = vec![1e3 * (params[0][0] + params[0][1]) - 1e3, 1.0];
            let jacobian = vec![1e3, 1e3, 0.0, 0.0];
            Ok(LinearizationResult::new(residual, Some(jacobian), 2))
        }
        fn residual_dim(&self) -> usize {
            2
        }
        fn num_variables(&self) -> usize {
            1
        }
        fn variable_local_dim(&self, _: usize) -> usize {
            2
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

    /// The slope promises a decrease the cost never shows. At first the predicted decrease is
    /// large; later damping makes it small. Neither is convergence.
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

    /// In these units the whole way to the minimum is shorter than the step tolerance.
    #[test]
    fn a_small_step_that_lowers_the_cost_is_kept() {
        let steep = |x: f32| [(1e7 * x - 1.0, 1e7), (1.0, 0.0)];
        let (_, x, _) = solve(&LevenbergMarquardt::default(), steep, 0.0);
        assert!((x - 1e-7).abs() < 1e-10, "{x}");
    }

    /// `JᵀJ + λI` is singular in `f32` at the first damping values.
    #[test]
    fn a_singular_system_gets_more_damping() {
        let mut problem = Problem::new();
        problem
            .add_variable(Variable::euclidean("x", 2), vec![0.0, 0.0])
            .unwrap();
        problem
            .add_factor(Box::new(SumFactor), vec!["x".to_string()])
            .unwrap();
        let result = LevenbergMarquardt::default()
            .optimize(&mut problem)
            .unwrap();
        assert_eq!(result.termination_reason, TerminationReason::CostConverged);
        assert!(result.final_cost < 1.0 + 1e-4);
    }
}
