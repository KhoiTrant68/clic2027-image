#!/usr/bin/env bash
# Blind-test crops: one study per measured G run vs G0 at one budget (default 0.15), 30 crops of 512x512, same
# positions for every study. Output: blind/<study>/ and blind.tar (send blind.tar back).
#   ./blind.sh DATA_ROOT PYTHON [BUDGET_TAG=015]   (BUDGET_TAG: 0075 | 015 | 03)
set -euo pipefail
DATA=$(realpath "$1"); PY=${2:-python}; B=${3:-015}
H=$(cd "$(dirname "$0")" && pwd); cd "$H"
export PYTHONPATH=$H/repo/src
[ -d meas/G0/qhat/q$B/recon ] || { echo "G0 not measured yet"; exit 1; }
args=()
for n in B1 G1 G2 G3 G4 G5; do   # B1 = same base without GAN
  [ -d meas/$n/qhat/q$B/recon ] && args+=(--study "$n-vs-G0-q$B=G0:meas/G0/qhat/q$B/recon,$n:meas/$n/qhat/q$B/recon")
done
[ ${#args[@]} -gt 0 ] || { echo "no G run measured besides G0"; exit 1; }
$PY repo/experiments/gc_backbone/blind_crops.py --ref "$DATA/valid30" --out blind "${args[@]}"
tar cf blind.tar --exclude=_input blind && echo "wrote $H/blind.tar"
