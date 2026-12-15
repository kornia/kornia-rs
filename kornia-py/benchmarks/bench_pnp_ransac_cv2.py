"""Benchmark kornia-rs PnP RANSAC (AP3P / EPnP, periodic-LO levels) vs OpenCV solvePnPRansac.

Synthetic scene: `--total` (default 600) 3D-2D correspondences from a known
pose. The first `round(total * ratio)` are inliers, at 10/20/30/50 % inlier
ratios; the rest are random outliers. Each solver call records:

- whether it returned a pose (a kornia "no model recovered" error and an
  OpenCV `ok=False` both count as no pose);
- the inlier count it reports, its recall (true inliers it reports / true
  inliers) and its precision (true inliers it reports / inliers it reports);
- the rotation error in degrees and the translation error in metres;
- the wall-clock time in milliseconds, calls without a pose included.

Each call is timed once, after one untimed warm-up call on the same inputs.
The summary averages time, inlier count and recall over all attempts (a call
without a pose counts as 0 inliers and 0 recall), and precision and pose errors
over the calls that returned one. `Pose` gives the calls that returned a pose
out of the attempts; a returned pose can still be wrong, which `R_err` shows.

kornia arms: `lo_every` 0, 1, 2 and 3 (`k_ap3p`, `k_ap3p_lo1`, ...). All of
them keep the default `refit=True`, so every arm runs LO-RANSAC on each new
best minimal pose from draw 25 on, and a final polish. `lo_every > 0` also refits the best pose
after every `lo_every` minimal poses that replace it; 0 disables only that.

Run from `kornia-py/`, with `kornia_rs`, `numpy` and `opencv-python` installed:
    python benchmarks/bench_pnp_ransac_cv2.py
The JSON goes to the system temp directory unless `--out` says otherwise.
"""

import argparse
import json
import tempfile
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from kornia_rs.k3d import PnPSolverMethod, solve_pnp_ransac

# ----------------------------------------------------------------------------
# Scene generation
# ----------------------------------------------------------------------------

def make_scene(n_inliers: int, n_outliers: int, seed: int):
    """Generate a synthetic 3D-2D scene with ground-truth pose.

    Returns ``(world, image, K, R_gt, t_gt)`` as numpy arrays.
    """
    rng = np.random.default_rng(seed)
    fx = fy = 800.0
    cx, cy = 640.0, 480.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    # Ground-truth rotation: a small generic orientation.
    ax, ay, az = np.deg2rad([10.0, -15.0, 30.0])
    sx, cx_ = np.sin(ax), np.cos(ax)
    sy, cy_ = np.sin(ay), np.cos(ay)
    sz, cz = np.sin(az), np.cos(az)
    Rx = np.array([[1, 0, 0], [0, cx_, -sx], [0, sx, cx_]])
    Ry = np.array([[cy_, 0, sy], [0, 1, 0], [-sy, 0, cy_]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    R_gt = Rz @ Ry @ Rx
    t_gt = np.array([0.7, -0.4, 5.0], dtype=np.float64)

    # Inlier world points in a 0.6 m cube.
    world_in = rng.uniform(-0.3, 0.3, size=(n_inliers, 3)).astype(np.float64)
    world_in[:, 2] = rng.uniform(0.5, 1.5, size=n_inliers)

    # Project inliers with light noise.
    pc_in = world_in @ R_gt.T + t_gt
    image_in = np.column_stack(
        [
            fx * pc_in[:, 0] / pc_in[:, 2] + cx,
            fy * pc_in[:, 1] / pc_in[:, 2] + cy,
        ]
    ) + rng.normal(scale=0.5, size=(n_inliers, 2))

    if n_outliers == 0:
        return world_in, image_in, K, R_gt, t_gt

    # Outliers: random world points with random pixel projections that are
    # very unlikely to be consistent with any rigid motion.
    world_out = np.column_stack(
        [
            rng.uniform(-0.5, 0.5, size=n_outliers),
            rng.uniform(-0.5, 0.5, size=n_outliers),
            rng.uniform(0.5, 1.5, size=n_outliers),
        ]
    )
    image_out = np.column_stack(
        [
            rng.uniform(0, 1280, size=n_outliers),
            rng.uniform(0, 960, size=n_outliers),
        ]
    )

    world = np.vstack([world_in, world_out])
    image = np.vstack([image_in, image_out])
    return world, image, K, R_gt, t_gt


# ----------------------------------------------------------------------------
# Error metrics
# ----------------------------------------------------------------------------

def pose_error(R_est, t_est, R_gt, t_gt):
    """Rotation error in degrees and translation error in metres."""
    r_err = np.arccos(
        np.clip((np.trace(R_est @ R_gt.T) - 1.0) / 2.0, -1.0, 1.0)
    )
    r_err_deg = float(np.degrees(r_err))
    t_err = float(np.linalg.norm(np.asarray(t_est).ravel() - t_gt))
    return r_err_deg, t_err


def mask_from_kornia(mask, total):
    """Boolean `(total,)` mask from kornia's `(N,)` uint8 inlier mask."""
    m = np.asarray(mask).reshape(-1).astype(bool)
    if m.shape[0] != total:
        raise ValueError(f"kornia mask has {m.shape[0]} entries, expected {total}")
    return m


def mask_from_opencv(inliers, total):
    """Boolean `(total,)` mask from OpenCV's `(K, 1)` inlier indices."""
    m = np.zeros(total, dtype=bool)
    if inliers is not None:
        m[np.asarray(inliers, dtype=np.int64).reshape(-1)] = True
    return m


def inlier_stats(mask, n_inliers):
    """Return `(reported, recall, precision)` of a boolean inlier mask.

    The scene puts the true inliers first, at indices `[0, n_inliers)`.
    """
    reported = int(mask.sum())
    true_found = int(mask[:n_inliers].sum())
    recall = true_found / n_inliers if n_inliers else float("nan")
    precision = true_found / reported if reported else float("nan")
    return reported, recall, precision


# ----------------------------------------------------------------------------
# Measurement
# ----------------------------------------------------------------------------

@dataclass
class Result:
    method: str
    inlier_ratio: float
    n_inliers: int
    n_outliers: int
    total: int
    inliers_found: int
    recall: float
    precision: float
    r_error_deg: float
    t_error: float
    time_ms: float
    pose_returned: bool


# The binding raises ValueError both for invalid input and for a fit that
# recovers no model; only the second is a benchmark outcome.
NO_MODEL_MESSAGE = "no model recovered"


def run_kornia(world, image, K, method, lo_every, seed):
    """Run kornia's PnP RANSAC: `(R, t, mask)`, or `None` if it recovers no model."""
    try:
        R, t, mask, _ = solve_pnp_ransac(
            world,
            image,
            K,
            method=method,
            threshold=4.0,
            max_iterations=1000,
            confidence=0.999,
            lo_every=lo_every,
            seed=seed,
        )
    except ValueError as err:
        if NO_MODEL_MESSAGE not in str(err):
            raise
        return None
    return R, t, mask


def run_opencv(world, image, K, method_flag):
    """Run OpenCV's solvePnPRansac: `(R, t, inlier_indices)`, or `None` on failure."""
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        world.astype(np.float32),
        image.astype(np.float32),
        K.astype(np.float32),
        distCoeffs=None,
        iterationsCount=1000,
        reprojectionError=4.0,
        confidence=0.999,
        flags=method_flag,
    )
    if not ok or rvec is None:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec, inliers


def timed(fn):
    """Call `fn()` once untimed (warm-up), then once timed: `(result, ms)`."""
    fn()
    t0 = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - t0) * 1000.0


def evaluate(name, call, to_mask, R_gt, t_gt, n_inliers, n_outliers):
    """Time `call()` and score its `(R, t, inliers)` against the ground truth.

    `call` returns `None` when the solver recovers no pose; `to_mask` turns
    its inlier output into a boolean `(total,)` mask.
    """
    total = n_inliers + n_outliers
    out, elapsed_ms = timed(call)
    common = {
        "method": name,
        "inlier_ratio": n_inliers / total,
        "n_inliers": n_inliers,
        "n_outliers": n_outliers,
        "total": total,
        "time_ms": elapsed_ms,
    }
    if out is None:
        return Result(
            **common,
            inliers_found=0,
            recall=0.0,
            precision=float("nan"),
            r_error_deg=float("nan"),
            t_error=float("nan"),
            pose_returned=False,
        )
    R, t, inliers = out
    found, recall, precision = inlier_stats(to_mask(inliers, total), n_inliers)
    r_err, t_err = pose_error(R, t, R_gt, t_gt)
    return Result(
        **common,
        inliers_found=found,
        recall=recall,
        precision=precision,
        r_error_deg=r_err,
        t_error=t_err,
        pose_returned=True,
    )


def method_name(method, lo_every):
    """Row label of a kornia arm: `k_<solver>`, plus `_lo<k>` for `lo_every=k > 0`."""
    if method == PnPSolverMethod.AP3P:
        base = "ap3p"
    elif method == PnPSolverMethod.EPnP:
        base = "epnp"
    elif method == PnPSolverMethod.P3P:
        base = "p3p"
    else:
        raise ValueError(f"no label for solver {method}")
    return f"k_{base}" + (f"_lo{lo_every}" if lo_every > 0 else "")


def cv2_method_name(method_flag):
    """Row label of an OpenCV arm."""
    if method_flag == cv2.SOLVEPNP_AP3P:
        return "opencv_ap3p"
    if method_flag == cv2.SOLVEPNP_EPNP:
        return "opencv_epnp"
    if method_flag == cv2.SOLVEPNP_SQPNP:
        return "opencv_sqpnp"
    return f"opencv_{method_flag}"


def mean_std(values):
    """`(mean, std)` of a list, NaN for an empty one."""
    if not values:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    """Run every arm on every scene, print the summary and write the JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=600,
                        help="fixed total correspondences per scene")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(tempfile.gettempdir()) / "bench_pnp_ransac_results.json",
    )
    args = parser.parse_args()

    total = args.total
    ratios = [0.10, 0.20, 0.30, 0.50]
    seeds = [args.seed + i for i in range(3)]

    # lo_every 0 (no periodic refit), 1, 2, 3; AP3P / EPnP.
    settings = []
    for method in (PnPSolverMethod.EPnP, PnPSolverMethod.AP3P):
        for lo_every in (0, 1, 2, 3):
            settings.append((method, lo_every))

    cv2_flags = [cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_AP3P]
    if hasattr(cv2, "SOLVEPNP_SQPNP"):
        cv2_flags.append(cv2.SOLVEPNP_SQPNP)

    results = []
    for ratio in ratios:
        n_inliers = int(round(total * ratio))
        n_outliers = total - n_inliers
        for seed in seeds:
            world, image, K, R_gt, t_gt = make_scene(n_inliers, n_outliers, seed)
            for method, lo_every in settings:
                result = evaluate(
                    method_name(method, lo_every),
                    partial(run_kornia, world, image, K, method, lo_every, seed),
                    mask_from_kornia,
                    R_gt, t_gt, n_inliers, n_outliers,
                )
                results.append(asdict(result))
            for flag in cv2_flags:
                result = evaluate(
                    cv2_method_name(flag),
                    partial(run_opencv, world, image, K, flag),
                    mask_from_opencv,
                    R_gt, t_gt, n_inliers, n_outliers,
                )
                results.append(asdict(result))

    # Aggregate by (method, inlier_ratio). Time, inlier count and recall run
    # over all attempts; precision and pose errors over the calls that
    # returned a pose.
    agg = {}
    for r in results:
        key = (r["method"], round(r["inlier_ratio"], 2))
        agg.setdefault(key, []).append(r)

    table = []
    for (method, ratio), runs in sorted(agg.items()):
        posed = [r for r in runs if r["pose_returned"]]
        inliers_mean, _ = mean_std([r["inliers_found"] for r in runs])
        recall_mean, _ = mean_std([r["recall"] for r in runs])
        precision_mean, _ = mean_std([r["precision"] for r in posed])
        r_err_mean, r_err_std = mean_std([r["r_error_deg"] for r in posed])
        t_err_mean, t_err_std = mean_std([r["t_error"] for r in posed])
        time_mean, time_std = mean_std([r["time_ms"] for r in runs])
        table.append({
            "method": method,
            "inlier_ratio": ratio,
            "total": runs[0]["total"],
            "n_runs": len(runs),
            "n_pose": len(posed),
            "pose_rate": len(posed) / len(runs),
            "inliers_mean": inliers_mean,
            "recall_mean": recall_mean,
            "precision_mean": precision_mean,
            "r_error_deg_mean": r_err_mean,
            "r_error_deg_std": r_err_std,
            "t_error_mean": t_err_mean,
            "t_error_std": t_err_std,
            "time_ms_mean": time_mean,
            "time_ms_std": time_std,
        })

    # One block per inlier ratio, solver variants stacked within the block.
    header = (
        f"{'Solver':<16} {'Inl%':>5} {'Pose':>5} {'Inliers/Tot':>13} "
        f"{'Recall':>7} {'Prec':>7} {'R_err°':>9} {'t_err':>9} {'ms':>9}"
    )
    sep = "─" * len(header)

    # Within each ratio:
    #   k_ap3p, k_ap3p_lo1, ... k_ap3p_lo3
    #   k_epnp, ...
    #   opencv_ap3p, opencv_epnp, opencv_sqpnp
    within_ratio_order = {
        "k_ap3p": 0,
        "k_ap3p_lo1": 1,
        "k_ap3p_lo2": 2,
        "k_ap3p_lo3": 3,
        "k_epnp": 4,
        "k_epnp_lo1": 5,
        "k_epnp_lo2": 6,
        "k_epnp_lo3": 7,
        "opencv_ap3p": 8,
        "opencv_epnp": 9,
        "opencv_sqpnp": 10,
    }
    rows_by_ratio = {}
    for row in table:
        rows_by_ratio.setdefault(row["inlier_ratio"], []).append(row)
    for ratio in sorted(rows_by_ratio):
        rows = sorted(
            rows_by_ratio[ratio],
            key=lambda r: within_ratio_order.get(r["method"], 99),
        )
        print(sep)
        print(f"  inlier ratio = {ratio*100:.0f}%  (total = {rows[0]['total']})")
        print(header)
        for row in rows:
            posed = f"{row['n_pose']}/{row['n_runs']}"
            print(
                f"{row['method']:<16} {row['inlier_ratio']*100:>4.0f}% {posed:>5} "
                f"{row['inliers_mean']:>7.1f}/{row['total']:<5} "
                f"{row['recall_mean']:>7.3f} {row['precision_mean']:>7.3f} "
                f"{row['r_error_deg_mean']:>9.3f} {row['t_error_mean']:>9.4f} "
                f"{row['time_ms_mean']:>9.2f}"
            )
    print(sep)

    args.out.write_text(json.dumps({"raw": results, "summary": table}, indent=2))
    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
