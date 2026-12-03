#!/usr/bin/env bash
# Phase 2 long run of one config on one GPU (see phase2/HUONG_DAN_P2.md). Resumable: rerun the same command.
#   phase2/run_p2.sh NAME DATA_ROOT GPU PYTHON [WEIGHTS=./weights]
#   e.g. phase2/run_p2.sh V3A ~/stepd/data 2 ~/stepd/env/bin/python
# Env knobs: MEAS_GPU (default: same GPU), REF_ELO (v1 final "1626,1821,2019"), GATE200 (40), PLATEAU (10),
#            MILESTONES ("200000,500000"), P2_IGNORE_200K=1 (go on after a failed 200k gate).
set -o pipefail
NAME=$1; DATA=$(realpath "$2"); GPU=$3; export PY=${4:-python}
H=$(cd "$(dirname "$0")/.." && pwd); W=$(realpath "${5:-$H/weights}")
cd "$H"
[ -f phase2/configs/$NAME.json ] || { echo "no phase2/configs/$NAME.json: make it with phase2/make_p2_cfg.py"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=$H/repo/src
export TORCH_HOME=$W/torch_home CUBLAS_WORKSPACE_CONFIG=:4096:8 VRAM_GUARD=off AEIC_SHARED_SMALL=1
export VALID=$DATA/valid30 PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
command -v gcc >/dev/null || export CC=${CC:-$HOME/gcv3/bin/cc_prebuilt.sh}   # no gcc here: prebuilt _rans.so
mkdir -p ~/.cache/clip && cp -n $W/clip/* ~/.cache/clip/ 2>/dev/null
[ -f repo/src/clic27/gc/_rans.so ] || $PY -m clic27.gc.rans_c build || { echo "need a C compiler (CC) to build rANS"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader -i "$GPU" || exit 1
exec $PY -u phase2/run_p2.py "$NAME" "$DATA"
