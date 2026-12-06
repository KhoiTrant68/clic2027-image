# source rdx/env.sh GPU
H=$HOME/gcv3/gcv3_a30; W=$H/weights; export PY=$HOME/stepd/env/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=$H/repo/src
export TORCH_HOME=$W/torch_home CUBLAS_WORKSPACE_CONFIG=:4096:8 VRAM_GUARD=off AEIC_SHARED_SMALL=1
export VALID=$HOME/stepd/data/valid30 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
command -v gcc >/dev/null || export CC=$HOME/gcv3/bin/cc_prebuilt.sh
