#!/bin/bash
# Task 8: compat (main vs branch, knob unset) and determinism (branch, each arm twice).
E=/home/ducha/experiment-runs/kornia-rs-sprt-20261208
V=/home/ducha/experiment-runs/kornia-rs-guided-sampling-20261207/py/venv/bin/python
C=$E/compat; OUT=$C/replay.jsonl
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
declare -A FLAGS=([wald]="verifier=wald" [cm08]="verifier=cm08,sprt_term=corrected" [cm08-std]="verifier=cm08" [asprt]="verifier=asprt" [asprt-corr]="verifier=asprt,sprt_term=corrected" [wald-fast]="verifier=wald-fast")
run() { # site label flags(or "")
  echo "=== $2 ($3) $(date +%T)"
  if [ -z "$3" ]; then env -u KORNIA_RANSAC_DRAFT PYTHONPATH=$E/py/site-$1 $V $C/replay.py --label $2 --out $OUT --n 50 --reps 1
  else env KORNIA_RANSAC_DRAFT="$3" PYTHONPATH=$E/py/site-$1 $V $C/replay.py --label $2 --out $OUT --n 50 --reps 1; fi
  echo "exit $?"
}
if [ "$1" != det ]; then
  rm -f $OUT
  { run main main ""; run branch none ""
    echo "##### COMPAT"; $V $C/compare_replay.py $OUT main none; echo "compat rc=$?"; } 2>&1 | tee $E/logs/compat.log
fi
{ for a in none wald cm08 cm08-std asprt asprt-corr wald-fast; do
    run branch $a-r2 "${FLAGS[$a]}"; done
  # first runs of SPRT arms: reuse r2-run as first run of the arm? no: run both explicitly
  for a in wald cm08 cm08-std asprt asprt-corr wald-fast; do run branch $a "${FLAGS[$a]}"; done
  echo "##### DETERMINISM"
  for a in wald cm08 cm08-std asprt asprt-corr wald-fast; do echo "--- $a"; $V $C/compare_replay.py $OUT $a $a-r2; echo "rc=$?"; done
  echo "--- none (via none vs none-r2)"; $V $C/compare_replay.py $OUT none none-r2; echo "rc=$?"
  echo "##### VS NONE (first runs)"
  for a in wald cm08 cm08-std asprt asprt-corr wald-fast; do echo "--- $a vs none"; $V $C/compare_replay.py $OUT none $a; done
} 2>&1 | tee $E/logs/determinism.log
