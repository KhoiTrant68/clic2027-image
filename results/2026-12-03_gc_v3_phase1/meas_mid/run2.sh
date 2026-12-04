#!/usr/bin/env bash
set -euo pipefail
H=$HOME/gcv3/gcv3_a30; W=$H/weights; DATA=$(realpath ~/stepd/data); WORK=$H/meas_mid/G0_54k; M=$H/repo/experiments/gc_v2/measure
cd $H
export PY=$HOME/stepd/env/bin/python CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-3} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=$H/repo/src
export TORCH_HOME=$W/torch_home CUBLAS_WORKSPACE_CONFIG=:4096:8 VRAM_GUARD=off AEIC_SHARED_SMALL=1
export VALID=$DATA/valid30 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
command -v gcc >/dev/null || export CC=$HOME/gcv3/bin/cc_prebuilt.sh
$PY -m clic27.gc.pipeline --config $WORK/pipeline.json --work $WORK --stages verify report
$PY $M/elo.py layout --work $WORK
$PY $H/repo/experiments/perceptual/score.py --run $WORK/qhat --data $VALID --qualities 0075 015 03 > $WORK/qhat/score.log 2>&1
$PY $M/elo.py report --work $WORK
echo MEASURE_DONE
