#!/bin/bash
# usage: build_wheels.sh [branch] [main]   (default: both)
set -euo pipefail
E=/home/ducha/experiment-runs/kornia-rs-sprt-20261208
V=/home/ducha/experiment-runs/kornia-rs-guided-sampling-20261207/py/venv
export PATH=/home/ducha/dev/kornia-rs/.pixi/envs/default/bin:$HOME/.pixi/bin:/home/ducha/.local/bin:$PATH
export LIBCLANG_PATH=/home/ducha/experiment-runs/orb-hamming-20261006/debug-tools/usr/lib/llvm-18/lib
unset CONDA_PREFIX
mkdir -p $E/py $E/logs
arms=("$@"); [ ${#arms[@]} -eq 0 ] && arms=(branch main)
for arm in "${arms[@]}"; do
  case $arm in branch) src=$E/wt;; main) src=$E/main-wt;; *) echo "bad arm $arm"; exit 2;; esac
  echo "== $arm $(git -C $src log --oneline -1) dirty=$(git -C $src status --porcelain -uno | wc -l)"
  rm -rf $E/py/wheels-$arm $E/py/site-$arm
  (cd $src/kornia-py && $V/bin/maturin build --release -m Cargo.toml -i $V/bin/python --out $E/py/wheels-$arm > $E/logs/wheel-$arm.log 2>&1; tail -n 2 $E/logs/wheel-$arm.log)
  uv pip install -q --python $V/bin/python --no-deps --target $E/py/site-$arm $E/py/wheels-$arm/*.whl
  sha256sum $E/py/site-$arm/kornia_rs/kornia_rs*.so | cut -c1-16
done
echo EXIT
