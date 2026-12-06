#!/usr/bin/env bash
# peak VRAM of each rdx config: ~2 min of training on an empty GPU.   rdx/probe.sh GPU NAME...
G=$1; shift; cd ~/gcv3/gcv3_a30; source rdx/env.sh $G
for n in "$@"; do
  rm -rf rdx/probe/$n; mkdir -p rdx/probe/$n
  base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
  $PY -m clic27.gc.train --config rdx/cfg/$n.json --work rdx/probe/$n --stage rd --max-minutes 2.5 > rdx/probe/$n/log 2>&1 &
  p=$!; peak=0
  while kill -0 $p 2>/dev/null; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G); [ $u -gt $peak ] && peak=$u; sleep 2; done
  its=$(tail -1 rdx/probe/$n/log.jsonl 2>/dev/null || grep -h it_s rdx/probe/$n/*/log.jsonl 2>/dev/null | tail -1)
  echo "$n peak $((peak-base)) MiB  last: $(grep -h '"step"' rdx/probe/$n/rd/log.jsonl 2>/dev/null | tail -1 | cut -c1-120)  tail: $(tail -2 rdx/probe/$n/log | tr '\n' ' ' | cut -c1-200)"
done
