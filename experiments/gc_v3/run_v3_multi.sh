#!/usr/bin/env bash
# run_v3.sh, spread over several GPUs and packed by free VRAM (written on the A30 server, not part of the lab09 bundle).
#   ./run_v3_multi.sh DATA_ROOT GPU_LIST PYTHON [WEIGHTS=./weights] [MAX_PER_GPU=3] [MIN_FREE_MIB=10000]
#   e.g. ./run_v3_multi.sh ~/stepd/data 2,3 ~/stepd/env/bin/python ./weights 3 10000
# Same jobs, configs, train/measure commands and resume rules as run_v3.sh. Differences:
#   - a job starts on the GPU with the fewest running jobs, only if that GPU has >= MIN_FREE_MIB free and the last job
#     started on it >= WARMUP s ago (so its memory is already allocated when the next check runs);
#   - a failed job (e.g. OOM when jobs share a GPU) is retried from last.pt up to MAX_TRY times.
# GPU numbers are nvidia-smi indices (CUDA_DEVICE_ORDER=PCI_BUS_ID is set here).
set -o pipefail
DATA=$(realpath "$1"); IFS=, read -ra GPUS <<< "$2"; export PY=${3:-python}; W=$(realpath "${4:-$(dirname "$0")/weights}")
MAXPER=${5:-3}; MINFREE=${6:-10000}; WARMUP=${WARMUP:-240}; MAX_TRY=${MAX_TRY:-3}
H=$(cd "$(dirname "$0")" && pwd); cd "$H"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=$H/repo/src
export TORCH_HOME=$W/torch_home CUBLAS_WORKSPACE_CONFIG=:4096:8 VRAM_GUARD=off AEIC_SHARED_SMALL=1
export VALID=$DATA/valid30
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}   # less fragmentation with 3 jobs/GPU
# no gcc on this server: the package stage gets the gcc-built _rans.so of the identical _rans.c (sha-checked)
command -v gcc >/dev/null || export CC=${CC:-$HOME/gcv3/bin/cc_prebuilt.sh}
mkdir -p ~/.cache/clip && cp -n $W/clip/* ~/.cache/clip/ 2>/dev/null
$PY make_cfgs.py "$DATA" || exit 1
mkdir -p work logs meas
[ -f repo/src/clic27/gc/_rans.so ] || $PY -m clic27.gc.rans_c build || { echo "need a C compiler (CC) to build rANS"; exit 1; }
for g in "${GPUS[@]}"; do nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader -i "$g" || exit 1; done
CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY -c "import torch, torchvision, lpips, piq; print('torch', torch.__version__, torch.cuda.get_device_name(0))" || exit 1

train() {  # name stage [init]
  local n=$1 s=$2 init=${3:-}
  [ -f work/$n/$s/model.pt ] && return 0
  echo "[v3] $n $s start gpu$CUDA_VISIBLE_DEVICES $(date -u)"
  $PY -m clic27.gc.train --config cfg/$n.json --work work/$n --stage $s ${init:+--init $init} >> logs/$n.train.log 2>&1 \
    || { echo "[v3] $n $s stopped rc=$? (rerun to resume)"; return 1; }
  echo "[v3] $n $s done $(date -u)"
}
measure() {  # name ckpt
  local n=$1
  grep -q MEASURE_DONE meas/$n/measure.log 2>/dev/null && return 0
  echo "[v3] $n measure start gpu$CUDA_VISIBLE_DEVICES $(date -u)"
  ./measure.sh $2 cfg/$n.json meas/$n > meas/$n.measure.log 2>&1 && cp meas/$n.measure.log meas/$n/measure.log \
    || { echo "[v3] $n measure failed (see meas/$n.measure.log)"; return 1; }
  echo "[v3] $n measure done $(date -u)"
}
job() {
  local n=$1
  case $n in
    B*) train $n rd || return 1
        measure $n work/$n/rd/last.pt || return 1 ;;
    G*) local b=B1; [ $n = G1 ] && b=B2
        if [ -f work/$n/gan/last.pt ] || [ -f work/$n/gan/model.pt ]; then train $n gan || return 1
        else train $n gan $H/work/$b/rd/model.pt || return 1; fi
        train $n rate || return 1
        measure $n work/$n/rate/last.pt || return 1 ;;
  esac
  touch work/$n.done
}
ready() { case $1 in B*) return 0 ;; G1) [ -f work/B2/rd/model.pt ] ;; G*) [ -f work/B1/rd/model.pt ] ;; esac; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
pick_gpu() {  # echo the GPU to start on, or nothing
  local best= bn=999 g c
  for g in "${GPUS[@]}"; do
    c=0; for n in "${!PID[@]}"; do [ "${ON[$n]}" = "$g" ] && c=$((c + 1)); done
    [ $c -ge $MAXPER ] && continue
    [ $(( $(date +%s) - ${LAST[$g]:-0} )) -lt $WARMUP ] && continue
    [ "$(free_mib $g)" -ge $MINFREE ] || continue
    [ $c -lt $bn ] && { best=$g; bn=$c; }
  done
  echo $best
}

JOBS=(B1 B2 G0 G2 G3 G1 G4 G5); declare -A PID ON TRY LAST FAILED
while :; do
  for n in "${!PID[@]}"; do
    kill -0 ${PID[$n]} 2>/dev/null && continue
    if ! wait ${PID[$n]}; then
      TRY[$n]=$(( ${TRY[$n]:-0} + 1 ))
      if [ ${TRY[$n]} -ge $MAX_TRY ]; then FAILED[$n]=1; echo "[v3] $n gave up after ${TRY[$n]} tries"
      else echo "[v3] $n failed (try ${TRY[$n]}/$MAX_TRY), will resume"; fi
    fi
    unset "PID[$n]" "ON[$n]"
  done
  left=0
  for n in "${JOBS[@]}"; do
    [ -f work/$n.done ] && continue
    [ -n "${FAILED[$n]:-}" ] && continue
    left=1
    [ -n "${PID[$n]:-}" ] && continue
    ready $n || continue
    g=$(pick_gpu); [ -n "$g" ] || break
    ( export CUDA_VISIBLE_DEVICES=$g; job $n ) & PID[$n]=$!; ON[$n]=$g; LAST[$g]=$(date +%s)
  done
  [ ${#PID[@]} -eq 0 ] && [ $left -eq 0 ] && break
  if [ ${#PID[@]} -eq 0 ]; then   # nothing running: either blocked by failures or no GPU has room (someone else's job)
    blocked=1; for n in "${JOBS[@]}"; do [ -f work/$n.done ] || [ -n "${FAILED[$n]:-}" ] || { ready $n && blocked=0; }; done
    [ $blocked -eq 1 ] && break
  fi
  sleep 60
done
./status.sh > status.txt 2>&1
[ ${#FAILED[@]} -eq 0 ] && echo V3_PHASE1_DONE || echo "V3_PHASE1_INCOMPLETE: ${!FAILED[*]} failed; rerun to resume"
