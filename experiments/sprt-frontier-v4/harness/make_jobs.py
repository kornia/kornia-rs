"""Write one shell command per frontier_sprt.py run, for `xargs -P`.

    python make_jobs.py smoke > jobs_smoke.txt
    python make_jobs.py runtime|fixed|preset|low > jobs_<stage>.txt
    python make_jobs.py smoke --arms cm08 --tag smoke-cm08b > jobs_smoke_cm08b.txt

Arms are interleaved round-robin within each panel (and seed), so machine load
is shared evenly. Every job writes its own JSONL under res/<stage>/.
"""
import argparse
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
PY = Path("/home/ducha/experiment-runs/kornia-rs-guided-sampling-20261207/py/venv/bin/python")
SITE = E / "py/site-branch"
PNP = [f"pnp-{m}-{d}" for m in ("ap3p", "epnp") for d in ("lmo", "tless", "ycbv")]
PANELS = ["f", "e", "evd", "hpseq"] + PNP
LOW_PANELS = ["f", "e"] + PNP  # EVD and HPatchesSeq have no low subset
MAIN_ARMS = ["none", "cm08", "asprt", "wald-fast"]
FIXED_ARMS = ["none", "wald", "wald-fast", "cm08", "asprt"]
LOW_ARMS = ["none", "wald", "wald-fast", "cm08", "cm08-std", "asprt"]
ARMS = ["none", "wald", "wald-fast", "cm08", "cm08-std", "asprt", "asprt-corr", "asprt-timed"]


def job(stage, panel, arm, seed, protocol, subset="all", split="eval", budgets=None,
        max_pairs=None):
    name = "__".join(str(x) for x in (panel, arm, seed, protocol, subset))
    out = HERE / "res" / stage / f"{name}.jsonl"
    args = [str(PY), str(HERE / "frontier_sprt.py"), panel, "--arm", arm, "--out", str(out),
            "--split", split, "--seed", str(seed), "--protocol", protocol, "--subset", subset]
    if budgets:
        args += ["--budgets", budgets]
    if max_pairs:
        args += ["--max-pairs", str(max_pairs)]
    env = f"RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH={SITE}"
    log = HERE / "res" / stage / f"{name}.log"
    return (f"mkdir -p {shlex.quote(str(out.parent))} && {env} {shlex.join(args)} "
            f"> {shlex.quote(str(log))} 2>&1 || echo FAILED {name}")


def args_or(arms, requested, default):
    """The stage's own arm list unless --arms asked for another."""
    return arms if requested else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "runtime", "fixed", "preset", "low"])
    ap.add_argument("--arms", help="comma-separated subset of arms")
    ap.add_argument("--tag", help="output directory name under res/ (default: the stage)")
    args = ap.parse_args()
    arms = args.arms.split(",") if args.arms else ARMS
    tag = args.tag or args.stage
    jobs = []
    if args.stage == "smoke":
        for panel in PANELS:
            for arm in arms:
                jobs.append(job(tag, panel, arm, 0, "runtime", split="tune", budgets="100,1000",
                                max_pairs=20))
    elif args.stage == "runtime":
        # Seeds 0-2 for none/cm08/asprt/wald-fast, seed 0 for the ablations.
        for panel in PANELS:
            for seed in (0, 1, 2):
                for arm in arms:
                    if seed == 0 or arm in MAIN_ARMS:
                        jobs.append(job(tag, panel, arm, seed, "runtime"))
    elif args.stage == "fixed":
        for panel in PANELS:
            for arm in args_or(arms, args.arms, FIXED_ARMS):
                jobs.append(job(tag, panel, arm, 0, "fixed", budgets="10,100,1000"))
    elif args.stage == "preset":
        for panel in PANELS:
            for arm in arms:
                jobs.append(job(tag, panel, arm, 0, "preset"))
    elif args.stage == "low":
        for panel in LOW_PANELS:
            for seed in (0, 1, 2):
                for arm in args_or(arms, args.arms, LOW_ARMS):
                    jobs.append(job(tag, panel, arm, seed, "runtime", subset="low",
                                    budgets="100,1000,10000"))
    print(f"{args.stage}: {len(jobs)} jobs", file=sys.stderr)
    for j in jobs:
        print(j)


if __name__ == "__main__":
    main()
