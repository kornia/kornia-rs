# SPRT verifiers on kornia's mAA-vs-time frontier (v4)

This is an evidence branch, closed without merging. It implements three SPRT hypothesis verifiers inside the kornia-rs RANSAC engine:
- the original Chum–Matas SPRT (TPAMI 2008, *Optimal Randomized RANSAC*), called **CM08** here;
- VSAC's **Adaptive SPRT (A-SPRT)** (Ivashechkin, Barath, Matas, ICCV 2021, Sec. 4);
- **Wald's SPRT** as `main` runs it today, plus `wald-fast`, which applies the same decision rule on the fast walk.

All of them are measured on the #1463 mAA-vs-time frontier against the presets without SPRT (`none`).

Every SPRT flavour here uses a SIMD walk whose cost per point is 0.84–1.16× that of the batch scorer `none` uses. An earlier run (v3) used a scalar walk that cost 2.6–9.3×, and it concluded that SPRT never pays off. **That conclusion was an implementation artefact.**

Numbers are measured unless marked *(inference)*.

## Summary

- **SPRT pays off where theory says it should: AP3P on T-LESS and YCB-V.** These sets have many correspondences (N ≈ 1,160–1,580 per record), low inlier ratios and a cheap minimal solver (fit ≈ 490 point verifications). CM08 and A-SPRT:
  - reach `none`'s seed-mean mAA in **0.65–0.75×** the time on AP3P T-LESS, and in **0.36–0.67×** on its 5–15 % inlier subset;
  - beat `none` on all 3 seeds in those cells (paired streams, see Setup);
  - take **0.49–0.60×** `none`'s time per call at 1000 fixed draws on AP3P T-LESS and YCB-V, with no accuracy loss: paired 95 % CIs include 0, apart from CM08 at 10 draws on T-LESS (−0.0035).
- **Elsewhere SPRT is neutral or slightly worse:**
  - F, E and EPnP: 0.98–1.13× to reach `none`'s mAA;
  - HPatchesSeq: 1.04–1.16×;
  - EVD has 8 pairs, so it is noise.
- **CM08 and A-SPRT are interchangeable on the curves. They differ in failures:** CM08 sometimes returns no model, and A-SPRT never does in any stage. At budgets 100 / 1000 / 10000:

  | Panel | CM08 runs without a model | A-SPRT |
  |---|---|---|
  | HPatchesSeq | 58 / 31 / 19 of 435 | 0 |
  | Low-inlier F | 443 / 279 / 171 of 1,800 | 0 |
  | Low-inlier E | 191 / 99 / 66 of 1,800 | 0 |
  | Low-inlier AP3P T-LESS | 46 of 612 (budget 100 only) | 0 |

  A-SPRT's one weak spot is its 21-model warm-up at very small budgets. For example, on HPatchesSeq at `none`'s budget-100 time it is −0.030 mAA.
- **Wald's SPRT is the worst arm. Its decision rule fails, not only its implementation.**
  - `main`'s `SprtVerifier` loses on 14 of 20 runtime cells, and on 8 of the 10 low-inlier cells where it can be compared.
  - `wald-fast` (same rule, fast walk, own visit-order RNG) removes the cost: 0.49–1.04× `none`'s time per call. It still rejects good models:
    - at equal draws, paired Δ mAA is down to −0.072 on HPatchesSeq, and the CIs exclude 0 on 6 of 10 panels;
    - on the low-inlier AP3P T-LESS subset, 493 of 612 runs fail at budget 100, against 0 for `none`.
  - The rule uses a fixed δ = 0.05 and a prior ε capped at 0.3. When that prior is above the true inlier ratio, it rejects the models it should keep.
- **The baseline got faster too.** The presets' F/E/H scorers got branchless epilogues with bit-identical outputs:
  - batch scoring is 1.3–1.7× faster on the cost-calibration harness and 2.0–2.8× faster on a realistic candidate mix;
  - `none` on HPatchesSeq takes 0.60× its v3 time per call at 1000 draws.

## Proposed follow-ups (separate, clean PRs)

1. **Remove `main`'s Wald `SprtVerifier`**, i.e. `pnp::RansacParams::sprt` / Python `use_sprt`. It is the worst arm on this frontier. It also has a pre-existing bug: until draw 16 it walks the correspondences in input order, rotated, and EPOS records are sorted by confidence.
2. **Add A-SPRT on the chunked SIMD walk** as a verifier, at least for PnP with a cheap solver (AP3P/P3P). It could go in every preset, since elsewhere it is neutral and never fails. Its warm-up cost at tiny budgets and its stop rule need a design pass.
3. **Branchless scorer epilogues** (Sampson and transfer, AVX2/NEON/scalar). These are bit-identical and give a standalone speed-up of `none`.

## Figures

The figures are in `figures/*.pdf`. The PNGs are linked from the PR description.

- `frontier_twoview`: F, E (St Peter's), and H (EVD, HPatchesSeq).
- `frontier_pnp`: AP3P and EPnP on LM-O, T-LESS and YCB-V.
- `low_twoview`, `low_pnp`: low-inlier subsets.
- `ablations_*`: stop rule and measured t_M (seed 0, paired).

How to read them:
- **Axes:** x is the median time per call (ms, log); y is mAA.
- **Markers:** marker size is the RANSAC budget.
- **Band:** the grey band is `none`'s 3-seed min–max.

## Setup

| Arm | Knob (`KORNIA_RANSAC_DRAFT=`) | What it is |
|---|---|---|
| `none` | (unset) | today's presets |
| `wald` | `verifier=wald` | today's `SprtVerifier` (scalar walk, consumes the engine RNG), `SPRTConfig::new(0.5, 0.01)`, also wired into F/E/H |
| `wald-fast` | `verifier=wald-fast` | `SprtVerifier`'s decision rule (`llr_steps` copied verbatim, same grace) on the chunked walk, with the exact count bound and its own visit-order RNG |
| `cm08` | `verifier=cm08,sprt_term=corrected` | TPAMI08 Alg. 4 (details below) |
| `cm08-std` | `verifier=cm08` | ablation: standard stop |
| `asprt` | `verifier=asprt` | VSAC Sec. 4 (details below) |
| `asprt-corr` | `verifier=asprt,sprt_term=corrected` | ablation: CM08 stop |
| `asprt-timed` | `verifier=asprt-timed` | ablation: t_M measured in the warm-up |

**CM08 (TPAMI08 Alg. 4):**
- A\* is a fixed point of A = t_M·C/m_S + 1 + ln A.
- δ̂ is the mean consistent fraction of models that SPRT rejected.
- The test is redesigned when δ̂ changes by 5 % or a new best model appears.
- The stop is η(l), with h_i from Theorem 3 and eq. 16 with its denominator corrected to ln(1 − P_g(1 − A_l^(−h_l))).

**A-SPRT (VSAC Sec. 4):**
- **Warm-up:** 21 models over 21 draws, scored fully by the SIMD scorer.
- **λ̂:** taken from the warm-up supports with the VSAC-code estimator (median parity fixed).
- **δ and ε₀:** δ = λ̂/N, frozen. ε₀ = max(I_δ, I\*)/N, with the 3.719 quantile.
- **Test:** A\* with the measured m_S.
- **Gate and stop:** the VSAC cost gate (walk_ratio·(ln A/C)/(1 − 1/A) < N); standard stop.

**The walk** (`engine/sprt_walk.rs`) is shared by `wald-fast`, CM08 and A-SPRT:
- **Layout:** once per run, the verifier builds a permuted copy of the problem's SIMD layout (SoA for F/E/H, pinhole SoA for PnP). The permutation comes from the verifier's own RNG, so the engine's minimal samples are identical to `none`'s.
- **Chunks:** each candidate is walked in contiguous 16-point chunks from a random offset, wrapping around. Each chunk is counted by branchless count-only kernels that reuse the scorer's arithmetic core (AVX2+FMA, NEON or scalar), dispatched once per walk.
- **Checks after each chunk:** the LLR step for k inliers comes from a cached 17-entry table, then the exact bound is checked (inliers + remaining < best).
- **Accepted candidates** are rescored by the preset scorer, so scores are bit-identical to `none`'s.
- **Shortcuts:** verifiers whose current test cannot reject skip the walk.

Per-point costs, x86-64 AVX2, single thread, medians of 3 runs:

| Problem | walk ns/pt | batch ns/pt | walk / batch (v3) | t_M (point verifications) | m_S |
|---|---|---|---|---|---|
| F7 | 0.569 | 0.656 | **0.87** (2.98) | 636.6 | 1.29 |
| E5 | 0.565 | 0.670 | **0.84** (3.25) | 6377.7 | 4.28 |
| H4 | 0.591 | 0.699 | **0.85** (2.58) | 313.6 | 1.0 |
| AP3P | 0.452 | 0.407 | **1.11** (9.27) | 493.4 | 1.95 |
| EPnP | 0.480 | 0.413 | **1.16** (9.32) | 10521.9 | 0.71 |

**Data:** the #1463 tutorial data (CVPR 2020 RANSAC tutorial):
- F/E: St Peter's, 600 pairs, SNN 0.8.
- H: EVD (8 pairs) and HPatchesSeq (145).
- PnP: AP3P and EPnP on EPOS LM-O, T-LESS and YCB-V (296 / 865 / 824 records).
- Thresholds are the LO-tuned ones.
- Low-inlier subsets:
  - St Peter's at SNN 0.9;
  - EPOS records with 5–15 % GT inliers: 31 / 204 / 44 records.

**Stages** (456 jobs, about 1.07 M RANSAC calls, 8 workers, `RAYON_NUM_THREADS=1`):
- **runtime:** budgets 10–10000, confidence 0.99999999. Seeds 0–2 for `none`, `cm08`, `asprt` and `wald-fast`; seed 0 for the others.
- **fixed draws:** 10 / 100 / 1000.
- **preset defaults.**
- **low-inlier:** budgets 100 / 1000 / 10000, seeds 0–2.
- **1-worker timing check:** 8-worker times are about 1.48× (1.26–1.55×) the 1-worker times; every arm runs under the same load.

**Checks:**
- **Knob unset:** all entry points are bit-identical to `main` on 500 of 500 real-data fingerprints (H, F7, F8, E, AP3P, EPnP), including the faster scorers.
- **Determinism:** every arm reproduces its own fingerprints.
- **Provenance:** every row carries the `.so` sha256 prefix, `5d4df99cdef1e0b3`.
- **Tests:** 1008 lib tests pass (1011 in release).
  - Every chunk and single position is checked against `score_full`'s inlier mask for F7, E, H, AP3P and EPnP, with threshold sweeps at each point's own residual. Mutation checks back these tests.
  - The test `never_rejecting_sprt_is_paired_with_none` now only covers random-generator pairing, because a never-rejecting verifier skips the walk.
  - Empirically, at equal draws `cm08` and `asprt` return `none`'s model on 94–100 % of F, E and PnP pairs.

## Results

### Time to reach `none`'s accuracy

The table gives t_arm / t_none to reach `none`'s seed-mean mAA at its budget-100 and budget-1000 operating points. The value is interpolated in log-time along the arm's seed-mean frontier, and < 1 is faster. "n/r" means the arm never reached `none`'s mAA. Full tables are in `results/v4/time-to-match-v4.txt`.

| Panel (N) | `cm08` | `asprt` | `wald-fast` | v3 `cm08` / `asprt` |
|---|---|---|---|---|
| AP3P T-LESS (1583) | **0.74 / 0.70** | **0.75 / 0.65** | 1.32 / n/r | 1.16 / 1.34, 1.96 / 1.52 |
| AP3P T-LESS low (b100 / b1000 / b10000) | **0.67 / 0.58 / n/r** | **≤0.75 / 0.44 / 0.36** | n/r | 1.02 / 1.40, 2.11 / 1.95 |
| AP3P YCB-V (1158) | 0.94 / n/r | 0.91 / 0.96 | 1.16 / n/r | |
| AP3P YCB-V low | 0.74 / 0.69 (b1000 / b10000) | 0.68 / 0.65 | 0.64 / n/r | |
| AP3P LM-O (335) | 1.18 / 0.93 | 1.06 / 0.88 | 1.00 / n/r | |
| EPnP T-LESS | 1.02 / 1.00 | 1.00 / 1.00 | 1.58 / 0.99 | |
| EPnP YCB-V | 1.03 / 1.03 | 1.01 / 1.01 | 1.00 / 1.01 | |
| EPnP LM-O | 1.01 / 0.81 | 1.01 / 0.81 | 1.15 / 1.00 | |
| F (207) | 1.05 / 1.07 | 1.00 / 1.12 | 1.05 / 1.03 | |
| E (207) | 1.05 / 1.02 | 1.13 / 0.99 | 1.03 / 0.98 | |
| HPatchesSeq (1557) | 1.16 / 1.15 | 1.09 / 1.04 | 1.19 / 1.13 | 1.44 / 1.23, 1.84 / 1.53 |

`wald` (`main`) is 1.11–4.06× or n/r on every panel. The single-seed ablations (`cm08-std`, `asprt-corr`, `asprt-timed`) look faster on F (0.63–0.87×), but that comes from seed 0. Against `none`'s own seed 0 they are within ±0.005 mAA (paired-seed table in `task11b-v4-sanity.txt`). Small low-inlier sets (LM-O 31, YCB-V 44 records) have flat, saturated frontiers, and ratios there are not meaningful.

### Equal draws: time per call and accuracy

Time per call is `fixed` stage, 1000 draws, median, arm / `none`. Δ mAA is a paired per-pair bootstrap at 10 / 100 / 1000 draws; only cells whose 95 % CI excludes 0 are listed.

| Panel | `wald` | `wald-fast` | `cm08` (v3) | `asprt` (v3) | `none` v4 / v3 |
|---|---|---|---|---|---|
| F | 1.40 | 1.03 | 1.03 (1.32) | 1.03 (1.20) | 0.98 |
| E | 1.36 | 1.04 | 1.05 (1.15) | 1.12 (1.19) | 1.03 |
| EVD | 1.19 | 0.51 | 0.76 (1.14) | 0.94 (0.91) | 0.83 |
| HPatchesSeq | 2.98 | 0.95 | 0.94 (1.97) | 0.90 (2.19) | **0.60** |
| AP3P LM-O | 1.53 | 0.62 | 0.72 (1.59) | 0.76 (1.66) | 1.23 |
| AP3P T-LESS | 1.76 | 0.49 | **0.49** (1.10) | **0.57** (1.41) | 0.98 |
| AP3P YCB-V | 1.96 | 0.65 | **0.59** (1.93) | **0.60** (1.79) | 0.95 |
| EPnP LM-O | 1.12 | 0.99 | 1.00 (0.97) | 1.00 (0.96) | 0.86 |
| EPnP T-LESS | 1.09 | 0.97 | 0.98 (1.11) | 0.98 (1.12) | 0.99 |
| EPnP YCB-V | 1.24 | 0.98 | 0.89 (1.23) | 0.89 (1.21) | 1.00 |

Δ mAA vs `none` with 95 % CI excluding 0:
- **`asprt`:** none.
- **`cm08`:** HPatchesSeq −0.024 at 10 draws; AP3P T-LESS −0.0035 at 10 draws.
- **`wald-fast`:**
  - HPatchesSeq −0.072 / −0.059 / −0.053;
  - AP3P T-LESS −0.036 / −0.019 / −0.021;
  - AP3P YCB-V −0.023 / −0.013 / −0.004;
  - EPnP T-LESS −0.017 / −0.009 / −0.010;
  - AP3P LM-O −0.003 at 10 draws; EPnP YCB-V −0.009 at 10 draws.
- **`wald`:** 16 cells, all negative, down to −0.077.

At equal draws, `cm08` and `asprt` return `none`'s model on 94–100 % of pairs on F, E and PnP at 100–1000 draws. On HPatchesSeq `cm08` matches 86–92 % (75 % at 10 draws) and `asprt` 97–100 %.

### Standard equal-time test (the v1–v3 test)

The test interpolates an arm's seed-mean mAA in log-time at `none`'s budget-100 and budget-1000 times. "Beat" and "lose" mean outside `none`'s per-seed min–max range. "Slower" means the arm's curve does not reach that time, so the test cannot judge it. On AP3P T-LESS this is the case where SPRT is already saturated before `none`'s budget-1000 time.

| Stage | Arm | Beat | Lose | Within | Slower |
|---|---|---|---|---|---|
| Runtime | cm08 | 1 | 3 | 15 | 1 |
| Runtime | asprt | 3 | 2 | 14 | 1 |
| Runtime | wald-fast | 0 | 4 | 13 | 3 |
| Runtime | wald | 0 | 14 | 6 | 0 |
| Low-inlier | cm08 | 0 | 0 | 12 | 4 |
| Low-inlier | asprt | 0 | 0 | 12 | 4 |
| Low-inlier | wald-fast | 0 | 6 | 7 | 3 |
| Low-inlier | wald | 0 | 8 | 2 | 6 |

For comparison, v3 had 0 of 119 runtime cells beating `none` and 58 losing. With paired seeds, `cm08` and `asprt` are above `none` on all 3 seeds on AP3P T-LESS at t100 (runtime). On the low-inlier stage that holds at both t100 and t1000.

### Failures (no model returned)

Counts are pooled over seeds, at budgets 100 / 1000 / 10000.

| Panel | `none` | `cm08` | `asprt` | `wald-fast` | `wald` |
|---|---|---|---|---|---|
| HPatchesSeq (of 435; `wald` of 145) | 0 | 58 / 31 / 19 | 0 | 89 / 59 / 37 | 28 / 19 / 12 |
| AP3P T-LESS (of 2,595; `wald` of 865) | 3 / 3 / 3 | 75 / 12 / 6 | 3 / 3 / 3 | 885 / 642 / 558 | 304 / 214 / 185 |
| Low F (of 1,800) | 0 | 443 / 279 / 171 | 0 | 812 / 611 / 472 | 866 / 614 / 470 |
| Low E (of 1,800) | 0 | 191 / 99 / 66 | 0 | 527 / 360 / 279 | 533 / 375 / 291 |
| Low AP3P T-LESS (of 612) | 0 | 46 / 1 / 0 | 0 | 493 / 434 / 411 | 488 / 437 / 410 |
| Low EPnP T-LESS (of 612) | 0 | 44 / 1 / 0 | 0 | 378 / 288 / 216 | 390 / 283 / 210 |

Of the pairs CM08 fails on, `none` solves only 6–16 % (error ≤ 10° / 10 cm / 20 px). So the mAA cost is small, but an API returning no model is worse than one returning a weak model.

### Ablations
- **Corrected vs standard stop:** the same model in 100 % of seed-0 runs. Time is 0.95–1.34× for CM08 and 0.94–1.33× for A-SPRT.
- **Measured vs constant t_M (`asprt-timed`):** no consistent difference.

## Why it pays off on AP3P and not elsewhere *(inference from the measured costs)*

The question is what each arm spends on a losing model.
- **SPRT** walks 105 points per verified model on AP3P T-LESS with CM08 (6.6 % of N) and 137 on YCB-V. A-SPRT's 144 and 195 include its warm-up full scores.
- **`none`** prunes a losing model with the exact count bound. That needs roughly (1 − ε_best)·N points, or a full pass when the model is near-tied. On T-LESS, with N ≈ 1,580, that is several hundred to over a thousand points.
- The AP3P fit costs only about 490 point verifications (m_S 1.95), so verification dominates the time per draw, and SPRT's saving shows. EPnP's fit costs about 10,500, so the saving disappears in the fit.
- **F/E:** N is only 207, and the presets' bounded two-view scorer prunes losers with a cheap upper-bound pre-pass (about 0.3 ns/pt).
- **HPatchesSeq:** inlier ratios are high, so there are fewer bad models to reject early, and CM08 also rejects good ones.

## Caveats

- **Hardware:** one machine (x86-64 AVX2, WSL2, 28 cores). NEON (Apple M1) was not measured, and walk/batch ratios may differ there.
- **Load:** times are under 8-worker load. Arm/`none` ratios within about 0.82–1.13 are timing noise, judging from earlier runs of identical arms.
- **Seeds:** single-seed ablations should only be compared with `none`'s seed 0.
- **Remaining asymmetries all cost the SPRT arms time.** None is above about 2.6 % of a call, against the 10–100 %+ gaps the conclusions rest on. Measured in the final review:
  - **Per-run setup:** a visit-order shuffle (about 1.65 ns/point) and a permuted layout copy (about 1.05 ns/point), paid even by runs that never walk. That is 1.6–2.6 % of a call at budget 10 on HPatchesSeq, EVD and AP3P T-LESS/YCB-V, and below 0.4 % on F/E.
  - **F/E pruning tier:** `none` prunes F/E losers with a division-free upper-bound pass at 0.45 ns/pt; the walk runs the exact kernel at 0.57–0.70 ns/pt. About 1–2 % of per-draw time on F7.
  - **PnP walk speed:** 1.11–1.16× the batch scorer per point (F/E/H: 0.84–0.89×).
  - **Accepted candidates** are walked fully and then rescored by the preset scorer: at most 1.1 % of a call.
- **A-SPRT's warm-up is part of the algorithm, not an implementation cost.** It fully scores 21 models where `none` would prune them. That costs 7.6–18.1 % on a synthetic easy homography (n = 300–3000) and explains A-SPRT's small-budget losses.
- **Points per model** (`SprtStats::points_evaluated` / `models_verified`) counts A-SPRT's warm-up full scores (n points each). It also counts candidates that CM08/`wald-fast` pass without walking (0 points). Compare walk cost across arms with care.
- **Chunk-end checks:** the chunk walk checks the LLR only at chunk ends (16 points). This makes it slightly more conservative than a per-point SPRT. Its false-rejection rate is pinned by an exact DP in the tests: 0.0034 and 0.0086 at ε = 0.2 and 0.3, against α from Theorem 3.

## Reproduction

- **Code:** branch `feat/sprt-variants` at the commit of this package; base `main` a8a8a85e.
- **Wheel:** `harness/build_wheels.sh branch` builds it; maturin, release.
- **Data:** the CVPR-2020 RANSAC tutorial data (github.com/ducha-aiki/ransac-tutorial-2020-data). Loaders and metrics come from github.com/ducha-aiki/pydegensac `benchmarks/{data,metrics}.py` @ 6a9641d. The EPOS PnP records are in `RANSAC-Tutorial-Data-PnP.tar.gz` (cmp.felk.cvut.cz/~mishkdmy/CVPR-RANSAC-Tutorial-2020/).
- **Run:** `harness/launch_v4.sh` regenerates the job lists (`make_jobs.py`) and runs all stages (`run_all.sh`). That takes 8 min on 28 cores.
- **Analyse:**
  - `analyze.py` writes `results/v4/summary.json` and `analyze-v4.txt`;
  - `sanity/sanity_v4.py`;
  - `sanity/compare_versions_v4.py`;
  - `time_to_match.py`;
  - `plot_report.py`.
- **Compat and determinism:** `harness/compat/run_compat.sh`.
- **Paths:** scripts carry the measuring machine's absolute paths (data, venv, experiment directory); edit them before running.
- **Raw rows:** about 1.07 M rows (700 MB of JSONL) are not committed. They regenerate from the above; the `.so` sha in every row ties them to the build.
