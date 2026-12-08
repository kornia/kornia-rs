#!/bin/bash
# v4: chunked SIMD walk for every SPRT arm + wald-fast; branchless baseline scorers.
set -e
cd /home/ducha/experiment-runs/kornia-rs-sprt-20261208/frontier
[ -d res-v3 ] || mv res res-v3
mkdir -p res
for s in runtime fixed preset low; do python3 make_jobs.py $s > jobs_$s.txt; done
exec bash run_all.sh
