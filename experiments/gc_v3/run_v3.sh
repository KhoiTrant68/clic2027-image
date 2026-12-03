#!/usr/bin/env bash
# GC v3 phase 1 on one GPU (plans/GC_v3_decoder_long_train_2026-12-01.md, P0.4 + section 3).
#   ./run_v3.sh DATA_ROOT GPU_ID PYTHON [WEIGHTS=./weights] [PARALLEL=2]
# Jobs: B1, B2 = rd 200k bases; G0..G5 = gan 100k + rate 30k from a base, then measured (Elo est. at 3 budgets).
# Up to PARALLEL jobs at once; a G job starts once its base is done (G1 needs B2, the others B1).
# Resumable: rerun the same command after any stop. Finished trainings / measurements are skipped.
set -o pipefail   # no -u: empty associative arrays trip it on bash < 5
DATA=$(realpath "$1"); GPU=$2; export PY=${3:-python}; W=$(realpath "${4:-$(dirname "$0")/weights}"); PAR=${5:-2}
H=$(cd "$(dirname "$0")" && pwd); cd "$H"
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=$H/repo/src
export TORCH_HOME=$W/torch_home CUBLAS_WORKSPACE_CONFIG=:4096:8 VRAM_GUARD=off AEIC_SHARED_SMALL=1
export VALID=$DATA/valid30
mkdir -p ~/.cache/clip && cp -n $W/clip/* ~/.cache/clip/ 2>/dev/null
$PY make_cfgs.py "$DATA" || exit 1
mkdir -p work logs meas
[ -f repo/src/clic27/gc/_rans.so ] || $PY -m clic27.gc.rans_c build || { echo "need gcc to build the rANS library"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv -i "$GPU"
$PY -c "import torch, torchvision, lpips, piq; print('torch', torch.__version__, torch.cuda.get_device_name(0))" || exit 1

train() {  # name stage [init]
  local n=$1 s=$2 init=${3:-}
  [ -f work/$n/$s/model.pt ] && return 0
  echo "[v3] $n $s start $(date -u)"
  $PY -m clic27.gc.train --config cfg/$n.json --work work/$n --stage $s ${init:+--init $init} >> logs/$n.train.log 2>&1 \
    || { echo "[v3] $n $s stopped rc=$? (rerun to resume)"; return 1; }
  echo "[v3] $n $s done $(date -u)"
}
measure() {  # name ckpt
  local n=$1
  grep -q MEASURE_DONE meas/$n/measure.log 2>/dev/null && return 0
  echo "[v3] $n measure start $(date -u)"
  ./measure.sh $2 cfg/$n.json meas/$n > meas/$n.measure.log 2>&1 && cp meas/$n.measure.log meas/$n/measure.log \
    || { echo "[v3] $n measure failed (see meas/$n.measure.log)"; return 1; }
  echo "[v3] $n measure done $(date -u)"
}
job() {
  local n=$1
  case $n in
    B*) train $n rd || return 1
        measure $n work/$n/rd/last.pt || return 1 ;;   # no-GAN control: is the GAN stage helping at all?
    G*) local b=B1; [ $n = G1 ] && b=B2
        if [ -f work/$n/gan/last.pt ] || [ -f work/$n/gan/model.pt ]; then train $n gan || return 1   # resume
        else train $n gan $H/work/$b/rd/model.pt || return 1; fi
        train $n rate || return 1
        measure $n work/$n/rate/last.pt || return 1 ;;
  esac
  touch work/$n.done
}
ready() { case $1 in B*) return 0 ;; G1) [ -f work/B2/rd/model.pt ] ;; G*) [ -f work/B1/rd/model.pt ] ;; esac; }   # G starts once its base is trained (base measurement may still run)

JOBS=(B1 B2 G0 G2 G3 G1 G4 G5); declare -A PID FAILED
while :; do
  for n in "${!PID[@]}"; do   # reap finished jobs
    kill -0 ${PID[$n]} 2>/dev/null && continue
    wait ${PID[$n]} || FAILED[$n]=1; unset "PID[$n]"
  done
  left=0
  for n in "${JOBS[@]}"; do
    [ -f work/$n.done ] && continue
    [ -n "${FAILED[$n]:-}" ] && continue
    left=1
    [ -n "${PID[$n]:-}" ] && continue
    [ ${#PID[@]} -ge $PAR ] && break
    ready $n || continue
    job $n & PID[$n]=$!
  done
  [ ${#PID[@]} -eq 0 ] && break   # nothing running and nothing could start: all done, or the rest blocked by failures
  sleep 60
done
./status.sh > status.txt 2>&1
[ ${#FAILED[@]} -eq 0 ] && echo V3_PHASE1_DONE || echo "V3_PHASE1_INCOMPLETE: ${!FAILED[*]} failed; rerun ./run_v3.sh to resume"
