#!/usr/bin/env bash
# Progress of every job + Elo table of the measured runs (send this output back).
H=$(cd "$(dirname "$0")" && pwd); cd "$H"
python3 - <<'PY'
import json
from pathlib import Path
jobs = ['B1', 'B2', 'G0', 'G1', 'G2', 'G3', 'G4', 'G5']
print('job  stage  step      it/s   bpp     state')
for n in jobs:
    for s in (['rd'] if n.startswith('B') else ['gan', 'rate']):
        lg = Path(f'work/{n}/{s}/log.jsonl')
        if not lg.exists():
            continue
        last = json.loads(lg.read_text().strip().splitlines()[-1])
        state = 'done' if Path(f'work/{n}/{s}/model.pt').exists() else 'running/stopped'
        print(f'{n:4} {s:5} {last["step"]:>7}  {last.get("it_s", 0):6.2f}  {last.get("bpp", 0):.4f}  {state}')
    if Path(f'meas/{n}/elo.json').exists():
        print(f'{n:4} measured')
rows = {n: json.loads(Path(f'meas/{n}/elo.json').read_text()) for n in jobs if Path(f'meas/{n}/elo.json').exists()}
if rows:
    B = ['0.075', '0.15', '0.3']
    print('\nElo est. (Qhat v0) | bpp | LPIPS per budget; d = vs G0; v1 final (lab09, 30/11): 1620 / 1808 / 1999')
    print('| run | ' + ' | '.join(f'Elo {b}' for b in B) + ' | mean | d mean vs G0 | min d | bpp | LPIPS 0.15 | gate |')
    print('|---|' + '---:|' * 9)
    g0 = rows.get('G0')
    for n, r in rows.items():
        e = [r[b]['elo'] for b in B]; mean = sum(e) / 3
        if g0 and n != 'G0':
            d = [r[b]['elo'] - g0[b]['elo'] for b in B]; dm = sum(d) / 3
            gate = 'pass' if dm >= 20 and min(d) >= -10 else 'fail'
            ds, md = f'{dm:+.0f}', f'{min(d):+.0f}'
        else:
            ds = md = gate = ''
        print(f'| {n} | ' + ' | '.join(f'{x:.0f}' for x in e) + f' | {mean:.0f} | {ds} | {md} | '
              + '/'.join(f'{r[b]["bpp"]:.3f}' for b in B) + f' | {r["0.15"]["lpips"]:.4f} | {gate} |')
PY
for f in meas/*.measure.log; do [ -f "$f" ] && grep -l "Traceback\|Error" "$f" >/dev/null && echo "error in $f (send its last 50 lines)"; done
true
