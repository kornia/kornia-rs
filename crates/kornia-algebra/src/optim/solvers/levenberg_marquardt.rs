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
    /// Convergence threshold for cost change.
    ///
    /// Accepted-step convergence checks whether the relative cost decrease
    /// falls below this value. When positive, a rejected step also converges if
    /// the quadratic model predicts a relative decrease no larger than this
    /// value and the cost rose by no more than `f32` evaluation noise. A
    /// nonpositive value disables both cost-change checks without disabling the
    /// gradient or step-size termination conditions.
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
    /// Smallest relative predicted reduction that counts as progress, whatever
    /// `cost_tolerance` asks for.
    const COST_NOISE_TOLERANCE: f32 = 8.0 * f32::EPSILON;
    /// Largest relative cost increase treated as `f32` evaluation noise, about
    /// `sqrt(f32::EPSILON)`.
    ///
    /// The noise comes from rounding inside each residual as well as from the
    /// sum, so it grows relative to the cost as the residuals shrink. On
    /// coordinates of a few hundred px, 1 px residuals reach 145 `EPSILON` and
    /// 0.1 px residuals 1505 (20 points).
    const COST_INCREASE_NOISE_TOLERANCE: f32 = 2896.0 * f32::EPSILON;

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
    /// # Arguments
    ///
    /// * `problem` - Optimization problem whose variables are updated in place
    ///   to the last accepted state.
    /// * `callback` - Hook called once after initialization and after each
    ///   non-terminating iteration; return `false` to stop early.
    ///
    /// # Returns
    ///
    /// An [`OptimizerResult`] whose `final_cost` matches the retained problem
    /// state, along with the iteration count and [`TerminationReason`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError`] if the problem has no variables, factors, or
    /// degrees of freedom, or if factor evaluation, linear solving, or
    /// parameter updates fail.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_algebra::optim::{LevenbergMarquardt, PriorFactor, Problem, Variable};
    ///
    /// let mut problem = Problem::new();
    /// problem.add_variable(Variable::euclidean("x", 1), vec![0.0])?;
    /// problem.add_factor(Box::new(PriorFactor::new(vec![2.0])), vec!["x".to_string()])?;
    ///
    /// let mut calls = 0;
    /// let result = LevenbergMarquardt::default().optimize_with_callback(&mut problem, |_p, _s| {
    ///     calls += 1;
    ///     true
    /// })?;
    /// assert!(calls >= 1);
    /// assert!(result.final_cost < 1e-6);
    /// # Ok::<(), kornia_algebra::optim::OptimizerError>(())
    /// ```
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

        if new_cost - current_cost > Self::COST_INCREASE_NOISE_TOLERANCE * current_cost {
            return false;
        }
        let reduction_limit = self.cost_tolerance.max(Self::COST_NOISE_TOLERANCE) * current_cost;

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
            && predicted_reduction <= reduction_limit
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
#[path = "tests_levenberg_marquardt.rs"]
mod tests;
