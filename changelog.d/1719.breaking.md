**Breaking:** `kornia_3d::pgo` now solves pose graphs in `f64` with analytic Jacobians and a block-sparse Levenberg–Marquardt solve.

- `PgoEdge::t_ab_meas` is `SE3F64` (was `SE3F32`); `PgoEdge::weight` and the `PgoParams` tolerance and lambda fields are `f64`.
- `PgoResult` gains `initial_cost` and `final_cost`, and is `#[non_exhaustive]` (downstream code can no longer construct it); `iterations` counts LM trials, accepted plus rejected.
- `PgoError` variants are typed and `#[non_exhaustive]`; the `Problem`, `Optimizer` and `InvalidInput` variants are gone.
- `gradient_tolerance` is relative to the initial gradient (default `1e-10`, previously an absolute `1e-6`).
- `initial_lambda` is a dimensionless fraction of `diag(H)`: the solver adds `λ · diag(H)`, not an absolute `λ · I`. A value tuned against the old solver does not carry over.
- The solver works in a local `f64` frame, so a graph translated far from the world origin converges like the same graph at the origin.
- Python: `k3d.pose_graph_optimize` keeps its arguments and return value; `iterations` counts LM trials (accepted plus rejected), and the poses are solved in `f64`.

Migration: replace `SE3F32::new(...)` with `SE3F64::new(...)`, cast weights to `f64`, and update `match`es on `PgoError`. The Cauchy/IRLS kernel is a follow-up.
