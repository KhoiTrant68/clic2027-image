#!/usr/bin/env bash
# One rdx experiment: rd 200k from scratch, then measured like B2 (Elo est. at 3 budgets). Resumable: rerun.
#   rdx/run_rdx.sh NAME GPU [MEAS_GPU=GPU]
set -o pipefail
N=$1; G=$2; MG=${3:-$2}; cd ~/gcv3/gcv3_a30; source rdx/env.sh $G
mkdir -p rdx/work/$N rdx/meas rdx/logs
if [ ! -f rdx/work/$N/rd/model.pt ]; then
  echo "[rdx] $N rd start gpu$G $(date -u)"
  $PY -m clic27.gc.train --config rdx/cfg/$N.json --work rdx/work/$N --stage rd >> rdx/logs/$N.train.log 2>&1 \
    || { echo "[rdx] $N rd stopped rc=$? (rerun to resume)"; exit 1; }
  echo "[rdx] $N rd done $(date -u)"
fi
grep -q MEASURE_DONE rdx/meas/$N/measure.log 2>/dev/null && { echo "[rdx] $N already measured"; exit 0; }
export CUDA_VISIBLE_DEVICES=$MG
echo "[rdx] $N measure start gpu$MG $(date -u)"
./measure.sh rdx/work/$N/rd/last.pt rdx/cfg/$N.json rdx/meas/$N > rdx/meas/$N.measure.log 2>&1 && cp rdx/meas/$N.measure.log rdx/meas/$N/measure.log \
  && echo "[rdx] $N measure done $(date -u)" || echo "[rdx] $N measure failed (rdx/meas/$N.measure.log)"
