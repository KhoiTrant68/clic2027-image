"""Progress of every phase-2 run + its milestone Elo table (send this output back).   python3 phase2/status_p2.py"""

import json
from pathlib import Path

H = Path(__file__).resolve().parent.parent
B = ["0.075", "0.15", "0.3"]
REF = {"v1 final (lab09 30/11)": [1626, 1821, 2019], "Vcoder 2025": [1929, 2127, 2247]}


def elo(p):
    if not (p / "measure.log").exists() or "MEASURE_DONE" not in (p / "measure.log").read_text():
        return None
    r = json.loads((p / "elo.json").read_text())
    return r


for cfgp in sorted((H / "phase2" / "configs").glob("*.json")):
    n = cfgp.stem
    c = json.loads(cfgp.read_text())
    W, M = H / "p2work" / n, H / "p2meas" / n
    print(f"== {n}: {c['_comment']}")
    if not W.exists():
        print("   not started\n")
        continue
    for s in ("rd", "gan", "rate"):
        lg = W / s / "log.jsonl"
        if lg.exists() and lg.read_text().strip():
            last = json.loads(lg.read_text().strip().splitlines()[-1])
            st = (
                "done"
                if (W / s / "model.pt").exists()
                else ("stopped" if (W / s / "partial.json").exists() else "running/stopped")
            )
            print(
                f"   {s:4} step {last['step']:>8} / {c['stages'][s]['steps']:<8} {last.get('it_s', 0):5.2f} it/s  "
                f"bpp {last.get('bpp', 0):.4f}  {st}"
            )
    state = json.loads((W / "state.json").read_text()) if (W / "state.json").exists() else {}
    rows = []
    for p in sorted(
        M.glob("*/"),
        key=lambda p: (
            p.name == "final",
            p.name.startswith("gan"),
            int("".join(ch for ch in p.name if ch.isdigit()) or 0),
        ),
    ):
        r = elo(p)
        if r:
            rows.append((p.name, r))
    if rows:
        print(
            "\n   | point | "
            + " | ".join(f"Elo {b}" for b in B)
            + " | mean | vs v1 final | vs Vcoder | bpp | LPIPS 0.15 |"
        )
        print("   |---|" + "---:|" * 8)
        v1, vc = sum(REF["v1 final (lab09 30/11)"]) / 3, sum(REF["Vcoder 2025"]) / 3
        for tag, r in rows:
            e = [r[b]["elo"] for b in B]
            m = sum(e) / 3
            print(
                f"   | {tag} | "
                + " | ".join(f"{x:.0f}" for x in e)
                + f" | {m:.0f} | {m - v1:+.0f} | {m - vc:+.0f} | "
                + "/".join(f"{r[b]['bpp']:.3f}" for b in B)
                + f" | {r['0.15']['lpips']:.4f} |"
            )
    if state.get("decisions"):
        print("   decisions:", json.dumps(state["decisions"]))
    for f in M.glob("*.measure.log"):
        if "Traceback" in f.read_text() and not (M / f.name.split(".")[0] / "measure.log").exists():
            print(f"   error in {f.relative_to(H)} (send its last 50 lines)")
    print()
print("Decode times in bench.log are taken while training runs on the same GPU: indicative only.")
