#!/usr/bin/env bash
H=$HOME/gcv3/gcv3_a30; W=$H/weights; DATA=$(realpath ~/stepd/data)
cd $H
export PY=$HOME/stepd/env/bin/python CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=$H/repo/src
export TORCH_HOME=$W/torch_home CUBLAS_WORKSPACE_CONFIG=:4096:8 VRAM_GUARD=off AEIC_SHARED_SMALL=1
export VALID=$DATA/valid30 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
command -v gcc >/dev/null || export CC=$HOME/gcv3/bin/cc_prebuilt.sh
./measure.sh $H/meas_mid/G0_gan.pt $H/cfg/G0.json $H/meas_mid/G0_54k
