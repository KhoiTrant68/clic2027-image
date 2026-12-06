"""python3 rdx/status_rdx.py : step / it/s of each rdx run + Elo table vs B2."""

import json
from pathlib import Path

H = Path(__file__).resolve().parent.parent
B = ["0.075", "0.15", "0.3"]


def elo(d):
    f = d / "elo.json"
    if not f.exists() or "MEASURE_DONE" not in (
        (d / "measure.log").read_text() if (d / "measure.log").exists() else ""
    ):
        return None
    return json.loads(f.read_text())


ref = elo(H / "meas" / "B2")
rows = [("B2 (ref)", ref)]
for c in sorted((H / "rdx" / "cfg").glob("R[1-9]*.json")):
    n = c.stem
    lg = H / "rdx" / "work" / n / "rd" / "log.jsonl"
    if lg.exists() and lg.read_text().strip():
        l = json.loads(lg.read_text().strip().splitlines()[-1])
        print(
            f"{n:11} step {l['step']:>7}/{json.loads(c.read_text())['stages']['rd']['steps']:<6} {l.get('it_s', 0):5.2f} it/s bpp {l.get('bpp', 0):.4f} lpips {l.get('lpips', 0):.4f}  {json.loads(c.read_text())['_comment']}"
        )
    else:
        print(f"{n:11} not started")
    rows.append((n, elo(H / "rdx" / "meas" / n)))
print("\n| run | Elo 0.075 | Elo 0.15 | Elo 0.3 | mean | vs B2 | LPIPS 0.15 |\n|---|---:|---:|---:|---:|---:|---:|")
rm = sum(ref[b]["elo"] for b in B) / 3
for n, r in rows:
    if r:
        e = [r[b]["elo"] for b in B]
        m = sum(e) / 3
        print(
            f"| {n} | " + " | ".join(f"{x:.0f}" for x in e) + f" | {m:.0f} | {m - rm:+.0f} | {r['0.15']['lpips']:.4f} |"
        )
