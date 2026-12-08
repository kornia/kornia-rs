#!/bin/bash
# Task 10 driver: stages in sequence, 8 workers; timing-noise check with 1 worker.
cd /home/ducha/experiment-runs/kornia-rs-sprt-20261208/frontier
echo "DRIVER START $(date '+%F %T') pid $$"
for s in runtime fixed preset low; do
  echo "== stage $s $(date +%T)"
  bash run_jobs.sh jobs_$s.txt 8
done
echo "== stage noise $(date +%T)"
bash run_jobs.sh jobs_noise.txt 1
echo "DRIVER END $(date '+%F %T')"
