//! Criterion benchmarks for `kornia_algebra::optim` using the 2D Rosenbrock function.

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};
use kornia_algebra::optim::{
    Factor, FactorError, FactorResult, LevenbergMarquardt, LinearizationResult, OptimizerResult,
    Problem, Variable,
};
use std::hint::black_box;

const INITIAL_X: f32 = -1.2;
const INITIAL_Y: f32 = 1.0;
const MAX_ITERATIONS_SWEEP: [usize; 7] = [1, 2, 5, 10, 25, 50, 100];
const BEST_OF_N_ROUNDS: usize = 3;
const BEST_OF_N_WARMUP: usize = 10;
const BEST_OF_N_ITERS: usize = 100;

/// Rosenbrock residual factor:
/// - `r0 = 10 * (y - x^2)`
/// - `r1 = 1 - x`
struct RosenbrockFactor;

impl Factor for RosenbrockFactor {
    /// Computes the 2D Rosenbrock residual and optional row-major 2x2 Jacobian.
    fn linearize(
        &self,
        params: &[&[f32]],
        compute_jacobian: bool,
    ) -> FactorResult<LinearizationResult> {
        if params.len() != 1 {
            return Err(FactorError::DimensionMismatch {
                expected: 1,
                actual: params.len(),
            });
        }

        let xy = params[0];
        if xy.len() != 2 {
            return Err(FactorError::DimensionMismatch {
                expected: 2,
                actual: xy.len(),
            });
        }

        let x = xy[0];
        let y = xy[1];
        let residual = vec![10.0 * (y - x * x), 1.0 - x];

        let jacobian = if compute_jacobian {
            // Row-major 2x2: [∂r0/∂x, ∂r0/∂y, ∂r1/∂x, ∂r1/∂y]
            Some(vec![-20.0 * x, 10.0, -1.0, 0.0])
        } else {
            None
        };

        Ok(LinearizationResult::new(residual, jacobian, 2))
    }

    /// Returns the residual dimension (`2`).
    fn residual_dim(&self) -> usize {
        2
    }

    /// Returns the number of connected variables (`1`).
    fn num_variables(&self) -> usize {
        1
    }

    /// Returns the local tangent dimension of the 2D Euclidean variable (`2`).
    fn variable_local_dim(&self, _idx: usize) -> usize {
        2
    }
}

/// Builds a fresh 2D Rosenbrock `Problem` initialized at `(-1.2, 1.0)`.
fn build_rosenbrock_problem() -> Problem {
    let mut problem = Problem::new();
    problem
        .add_variable(Variable::euclidean("xy", 2), vec![INITIAL_X, INITIAL_Y])
        .expect("valid initial Rosenbrock variable");
    problem
        .add_factor(Box::new(RosenbrockFactor), vec!["xy".to_string()])
        .expect("valid Rosenbrock factor");
    problem
}

/// Solves a fresh Rosenbrock problem and returns the optimizer result and final `[x, y]`.
fn solve_fresh(optimizer: &LevenbergMarquardt) -> (OptimizerResult, [f32; 2]) {
    let mut problem = build_rosenbrock_problem();
    let result = optimizer
        .optimize(&mut problem)
        .expect("Rosenbrock optimization should succeed");
    let vals = &problem.get_variables()["xy"].values;
    (result, [vals[0], vals[1]])
}

/// Measures the best-of-`BEST_OF_N_ROUNDS` per-solve time in nanoseconds outside Criterion.
///
/// Each round pre-builds fresh `Problem` instances before starting the timer so setup and
/// drop stay outside the timed loop.
fn best_of_n_ns(optimizer: &LevenbergMarquardt) -> f64 {
    for _ in 0..BEST_OF_N_WARMUP {
        let mut p = build_rosenbrock_problem();
        black_box(optimizer.optimize(black_box(&mut p)).unwrap());
    }

    let mut best_ns = f64::INFINITY;
    for _ in 0..BEST_OF_N_ROUNDS {
        let mut problems: Vec<Problem> = (0..BEST_OF_N_ITERS)
            .map(|_| build_rosenbrock_problem())
            .collect();
        let start = std::time::Instant::now();
        for problem in &mut problems {
            black_box(optimizer.optimize(black_box(problem)).unwrap());
        }
        let elapsed_ns = start.elapsed().as_secs_f64() * 1e9 / BEST_OF_N_ITERS as f64;
        best_ns = best_ns.min(elapsed_ns);
    }
    best_ns
}

/// Verifies factor residuals, finite-difference Jacobians, and solver convergence, then prints
/// untimed metrics and best-of-N timings when not listing benchmarks.
fn verify_rosenbrock_and_report() {
    let factor = RosenbrockFactor;

    // Verify residuals at independently calculated points.
    let cases = [
        ([1.0_f32, 1.0], [0.0_f32, 0.0]),
        ([INITIAL_X, INITIAL_Y], [-4.4_f32, 2.2]),
        ([2.0_f32, 3.0], [-10.0_f32, -1.0]),
    ];
    for (pt, expected) in cases {
        let res_only = factor
            .linearize(&[&pt], false)
            .expect("residual-only linearize should succeed");
        assert!(res_only.jacobian.is_none());
        assert!((res_only.residual[0] - expected[0]).abs() < 1e-5);
        assert!((res_only.residual[1] - expected[1]).abs() < 1e-5);

        let with_jac = factor
            .linearize(&[&pt], true)
            .expect("jacobian linearize should succeed");
        assert_eq!(with_jac.residual, res_only.residual);
        let jac = with_jac
            .jacobian
            .as_ref()
            .expect("jacobian should be present when requested");
        assert_eq!(jac.len(), 4);

        // Compare analytic Jacobian against central finite differences.
        let h = 1e-3_f32;
        for col in 0..2 {
            let mut p_plus = pt;
            let mut p_minus = pt;
            p_plus[col] += h;
            p_minus[col] -= h;
            let r_plus = factor.linearize(&[&p_plus], false).unwrap().residual;
            let r_minus = factor.linearize(&[&p_minus], false).unwrap().residual;
            for row in 0..2 {
                let fd = (r_plus[row] - r_minus[row]) / (2.0 * h);
                let analytic = jac[row * 2 + col];
                assert!(
                    (analytic - fd).abs() < 1e-2,
                    "Jacobian mismatch at {pt:?} ({row},{col}): analytic={analytic}, fd={fd}"
                );
            }
        }
    }

    // Verify dimension error handling.
    assert!(factor.linearize(&[], false).is_err());
    assert!(factor.linearize(&[&[1.0_f32]], false).is_err());

    // Verify solver convergence and report untimed sweep metrics.
    let print_summary = !std::env::args().any(|arg| arg == "--list");

    let default_optimizer = LevenbergMarquardt::default();
    let (default_res, default_xy) = solve_fresh(&default_optimizer);
    if print_summary {
        let best_ns = best_of_n_ns(&default_optimizer);
        println!(
            "rosenbrock_default: iterations={}, final_cost={:.6e}, xy=[{:.6}, {:.6}], reason={:?}, best_of_{BEST_OF_N_ROUNDS}={best_ns:.1} ns",
            default_res.iterations,
            default_res.final_cost,
            default_xy[0],
            default_xy[1],
            default_res.termination_reason
        );
    }

    for &max_iter in &MAX_ITERATIONS_SWEEP {
        let optimizer = LevenbergMarquardt {
            max_iterations: max_iter,
            ..Default::default()
        };
        let (res, xy) = solve_fresh(&optimizer);
        assert!(res.iterations <= max_iter);
        if max_iter == 100 {
            assert!(
                res.final_cost < 1e-6,
                "expected convergence at max_iterations=100, got cost={}",
                res.final_cost
            );
            assert!((xy[0] - 1.0).abs() < 1e-3 && (xy[1] - 1.0).abs() < 1e-3);
        }
        if print_summary {
            let best_ns = best_of_n_ns(&optimizer);
            println!(
                "rosenbrock_max_iter/{max_iter}: iterations={}, final_cost={:.6e}, xy=[{:.6}, {:.6}], reason={:?}, best_of_{BEST_OF_N_ROUNDS}={best_ns:.1} ns",
                res.iterations, res.final_cost, xy[0], xy[1], res.termination_reason
            );
        }
    }
}

/// Registers the Criterion `optim_levenberg_marquardt` benchmark group for Rosenbrock.
fn optim_benchmarks(c: &mut Criterion) {
    verify_rosenbrock_and_report();

    let mut group = c.benchmark_group("optim_levenberg_marquardt");

    // `optimize` mutates `Problem` in-place, so each iteration needs a fresh `Problem`.
    // `iter_batched` constructs each `Problem` in setup (outside the timed region), and
    // returning `(res, problem)` moves deallocation out of the timed region too.
    let default_optimizer = LevenbergMarquardt::default();
    group.bench_function("rosenbrock_default", |b| {
        b.iter_batched(
            build_rosenbrock_problem,
            |mut problem| {
                let res = default_optimizer.optimize(black_box(&mut problem)).unwrap();
                (res, problem)
            },
            BatchSize::SmallInput,
        );
    });

    for &max_iter in &MAX_ITERATIONS_SWEEP {
        let optimizer = LevenbergMarquardt {
            max_iterations: max_iter,
            ..Default::default()
        };
        group.bench_with_input(
            BenchmarkId::new("rosenbrock_max_iter", max_iter),
            &optimizer,
            |b, opt| {
                b.iter_batched(
                    build_rosenbrock_problem,
                    |mut problem| {
                        let res = opt.optimize(black_box(&mut problem)).unwrap();
                        (res, problem)
                    },
                    BatchSize::SmallInput,
                );
            },
        );
    }

    group.finish();
}

criterion_group!(benches, optim_benchmarks);
criterion_main!(benches);
