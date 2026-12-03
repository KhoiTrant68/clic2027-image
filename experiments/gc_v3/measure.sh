#!/usr/bin/env bash
# Measure one GC checkpoint the way it would be submitted (portable copy of experiments/gc_v2/measure/run_measure.sh):
# export EMA -> pipeline encode (quality map + knapsack at 0.075/0.15/0.3) -> package -> fresh-process decode (bit-exact
# check) -> Qhat v0 + Elo estimate -> decoder bench.   ./measure.sh CKPT CONFIG WORK   (env from run_v3.sh)
set -euo pipefail
CKPT=$1; CFG=$2; WORK=$3
H=$(cd "$(dirname "$0")" && pwd); M=$H/repo/experiments/gc_v2/measure
mkdir -p $WORK
[ -f $WORK/train/gan/model.pt ] || $PY $M/export_ema.py --ckpt $CKPT --config $CFG --out $WORK/train/gan/model.pt
$PY - "$CFG" "$WORK/pipeline.json" "$VALID" <<'PYEOF'
import json, sys
cfg, out, valid = sys.argv[1:4]
c = json.load(open(cfg))
c['pipeline'] = {'train_stages': ['rd', 'gan', 'rate'], 'valid_dir': valid, 'use_reward': False}
c.setdefault('alloc', {})['betas'] = [1.0]
json.dump(c, open(out, 'w'), indent=1)
PYEOF
$PY -m clic27.gc.pipeline --config $WORK/pipeline.json --work $WORK --stages encode package verify report
$PY $M/elo.py layout --work $WORK
$PY $H/repo/experiments/perceptual/score.py --run $WORK/qhat --data $VALID --qualities 0075 015 03 > $WORK/qhat/score.log 2>&1
$PY $M/elo.py report --work $WORK
for b in 0.075 0.15 0.3; do
  $PY -m clic27.gc.bench --decoder $WORK/package/decoder --bs $WORK/encode/bpp-$b/bs.zip --repeat 2 > $WORK/encode/bpp-$b/bench.log 2>&1 || echo "bench $b failed"
done
echo MEASURE_DONE
