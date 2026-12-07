# kornia-3d benchmarks

Timings and accuracy of the PnP solvers, logged with the machine they were measured on, so a later
run can spot regressions. Add a new dated **Results** section when re-measuring on another machine
or after a change.

## How to run

```sh
# Speed: EPnP, EPnP + LM and SQPnP, plus solve_pnp_ransac with each kernel
# (bench_pnp is the separate A/B bench of the default solve_pnp_ransac)
cargo bench -p kornia-3d --features testing --bench bench_sqpnp

# Accuracy and failure rates, also inside solve_pnp_ransac (prints the tables below)
cargo test --release -p kornia-3d --lib -- --ignored --nocapture pnp_accuracy_report
```

## Methodology

| Parameter | Value |
|-----------|-------|
| Scenes (`bench_sqpnp`) | the accuracy report's generator (`test_utils::Scene::generate`): random points in a 2 m cube, or a 2 m square for `planar`, seen from 6 m at a random pose; Gaussian noise of σ = 1 px; fixed seed |
| Batch | each `pnp` iteration solves 20 scenes, each `pnp_ransac` iteration 5 (100 inliers + 100 outliers); times below are per single solve |
| Failing cases | every scene is solved once before timing; a case that fails is reported as skipped, never timed |
| Timing | criterion defaults (3 s warm-up, 5 s measurement, 100 samples; 20 for `pnp_ransac`), stretched by criterion when the samples do not fit; the time shown is criterion's point estimate divided by the batch size |
| Accuracy (`pnp_accuracy_report`) | 200 random scenes per row, fixed seeds; Gaussian pixel noise with the σ given in each table; failure = rotation error above 5° or no pose. The RANSAC rows add random outlier correspondences and use a 3 px threshold |

---

## Results — 2026-12-07

### Hardware / software

| Field | Value |
|-------|-------|
| Code | #1183, the commit that adds this file, on main `b26c2570`. The `pnp` rows were measured on `e008e5ab`. The main commits between them (#1680 RANSAC, #1679 an example) change nothing the `pnp` rows run |
| Machine | MacBook Air (Mac17,3), Apple M5 (4P+6E cores), 16 GB RAM |
| OS | macOS 27.2.1 (arm64) |
| Rust | 1.99.0, `--release` |

### Speed

`cargo bench -p kornia-3d --features testing --bench bench_sqpnp`, run twice. Each value is the
faster of the two criterion point estimates, per single solve, in µs. The two runs agree within
10%; the load average was 2 to 3.

| Solver | n = 4 | n = 6 | n = 20 | n = 100 | n = 500 |
|--------|-------|-------|--------|---------|---------|
| EPnP | 4.4 | 7.4 | 7.8 | 9.2 | 16.5 |
| EPnP + LM | 56 | 74 | 183 | 724 | 3232 |
| SQPnP | 54.4 | 17.9 | 11.7 | 13.4 | 20.8 |
| EPnP, planar | 5.1 | 5.4 | 5.5 | 7.0 | 14.2 |
| EPnP + LM, planar | skipped | skipped | skipped | skipped | skipped |
| SQPnP, planar | 60.3 | 44.8 | 42.8 | 40.9 | 43.8 |

EPnP + LM, planar is skipped because `refine_pose_lm` returns an error ("Point behind or too
close to camera") on at least one scene of each size.

`solve_pnp_ransac` with a 3 px threshold and seed 1 (100 inliers + 100 outliers), per scene,
re-measured on `b26c2570` (load 3.5 to 10): EPnP 742 µs, AP3P 34 µs, SQPnP 19042 µs. SQPnP and EPnP
both sample 4 points, and a 4-point SQPnP solve already takes 54 µs on clean points, 12 times
EPnP's 4.4 µs (n = 4 above).

### Accuracy

`cargo test --release -p kornia-3d --lib -- --ignored --nocapture pnp_accuracy_report`.
Median rotation error (°) and median relative translation error (%) over the scenes that returned
a pose, and failure rate (%).

#### Correspondence count (1 px noise, points in a 2 m cube 6 m away)

| n | EPnP rot° | EPnP trans % | EPnP fail % | EPnP+LM rot° | EPnP+LM trans % | EPnP+LM fail % | SQPnP rot° | SQPnP trans % | SQPnP fail % |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 1.014 | 0.729 | 17.5 | 0.833 | 0.475 | 11.0 | 0.762 | 0.442 | 0.5 |
| 6 | 0.580 | 0.397 | 0.0 | 0.510 | 0.356 | 0.0 | 0.515 | 0.354 | 0.0 |
| 10 | 0.443 | 0.263 | 0.0 | 0.375 | 0.246 | 0.0 | 0.365 | 0.240 | 0.0 |
| 20 | 0.275 | 0.183 | 0.0 | 0.241 | 0.131 | 0.0 | 0.240 | 0.139 | 0.0 |
| 50 | 0.170 | 0.103 | 0.0 | 0.152 | 0.091 | 0.0 | 0.151 | 0.098 | 0.0 |
| 100 | 0.120 | 0.068 | 0.0 | 0.101 | 0.055 | 0.0 | 0.101 | 0.055 | 0.0 |
| 500 | 0.051 | 0.034 | 0.0 | 0.047 | 0.029 | 0.0 | 0.048 | 0.035 | 0.0 |

#### Pixel noise (20 points in a 2 m cube 6 m away)

| noise px | EPnP rot° | EPnP trans % | EPnP fail % | EPnP+LM rot° | EPnP+LM trans % | EPnP+LM fail % | SQPnP rot° | SQPnP trans % | SQPnP fail % |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.000 | 0.000 | 0.0 | 0.000 | 0.000 | 0.0 | 0.000 | 0.000 | 0.0 |
| 0.5 | 0.146 | 0.075 | 0.0 | 0.121 | 0.064 | 0.0 | 0.126 | 0.067 | 0.0 |
| 1 | 0.300 | 0.192 | 0.0 | 0.252 | 0.164 | 0.0 | 0.253 | 0.155 | 0.0 |
| 2 | 0.551 | 0.365 | 0.0 | 0.469 | 0.270 | 0.0 | 0.479 | 0.274 | 0.0 |
| 5 | 1.402 | 0.890 | 0.0 | 1.119 | 0.701 | 0.0 | 1.128 | 0.739 | 0.0 |

#### Harder configurations (1 px noise)

| case | EPnP rot° | EPnP trans % | EPnP fail % | EPnP+LM rot° | EPnP+LM trans % | EPnP+LM fail % | SQPnP rot° | SQPnP trans % | SQPnP fail % |
|---|---|---|---|---|---|---|---|---|---|
| planar, n=20 | 62.859 | 100.000 | 97.5 | 0.476 | 0.190 | 52.0 | 0.412 | 0.210 | 0.0 |
| small object far (0.5 m cube at 30 m), n=20 | 6.138 | 3.129 | 65.0 | 5.606 | 3.363 | 58.5 | 5.147 | 7.123 | 52.0 |
| close range (2 m cube at 2.5 m), n=20 | 0.131 | 0.096 | 0.0 | 0.095 | 0.071 | 0.0 | 0.106 | 0.075 | 0.0 |
| minimum, n=4 (0.5 px noise) | 0.516 | 0.329 | 15.5 | 0.403 | 0.240 | 8.0 | 0.395 | 0.226 | 0.0 |

#### Inside solve_pnp_ransac (50 inliers with 1 px noise, plus random outliers)

| case | EPnP rot° | EPnP trans % | EPnP fail % | AP3P rot° | AP3P trans % | AP3P fail % | SQPnP rot° | SQPnP trans % | SQPnP fail % |
|---|---|---|---|---|---|---|---|---|---|
| no outliers | 0.149 | 0.092 | 0.0 | 0.149 | 0.092 | 0.0 | 0.149 | 0.091 | 0.0 |
| 25% outliers | 0.144 | 0.084 | 0.0 | 0.143 | 0.084 | 0.0 | 0.144 | 0.084 | 0.0 |
| 50% outliers | 0.150 | 0.088 | 0.0 | 0.150 | 0.086 | 0.0 | 0.150 | 0.086 | 0.0 |
| planar, 25% outliers | 2.232 | 0.619 | 50.5 | 0.242 | 0.134 | 0.0 | 0.244 | 0.134 | 0.0 |
