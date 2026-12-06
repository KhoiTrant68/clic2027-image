"""Qhat v0 of a GC pipeline run at the three CLIC budgets and a rough Elo estimate, the method of
reports/CLIC2025_ket_qua_va_bai_hoc_2026-10-10.md section 4: Elo = Elo_VTM_2025 + 174 * (Qhat - Qhat_VTM), with the
VTM anchors of bake-off 2026-10-09 v0 (same qhat_v0.json, same 30 images, same byte budgets).

    python elo.py layout --work MEASURE            # verify images -> score.py layout (q0075/, q015/, q03/)
    python ../../perceptual/score.py --run MEASURE/qhat --data VALID --qualities 0075 015 03
    python elo.py report --work MEASURE [--label name]
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

BUD = {"0075": "0.075", "015": "0.15", "03": "0.3"}
VTM_ELO = {"0.075": 1405, "0.15": 1708, "0.3": 1983}  # CLIC 2025 test leaderboard (VTM row)
VCODER_ELO = {"0.075": 1929, "0.15": 2127, "0.3": 2247}  # GPU winner 2025
# Qhat v0 of the VTM anchor used in the 10/10 report (0.075: VTM 4:2:0; 0.15, 0.3: VTM-SCC) and of the old mix
VTM_Q = {"0.075": -2.5149, "0.15": -1.1020, "0.3": -0.0044}
MIX_Q = {"0.075": -0.1707, "0.15": 0.6515, "0.3": 1.4180}
K = 400 / math.log(10)


def layout(a):
    w = Path(a.work)
    q = w / "qhat"
    for tag, b in BUD.items():
        src = w / "encode" / f"bpp-{b}" / "verify"
        if not (src / "images").is_dir():
            continue
        rep = json.loads((src / "decode_report.json").read_text()) if (src / "decode_report.json").exists() else {}
        alloc = json.loads((w / "encode" / f"bpp-{b}" / "allocation.json").read_text())
        d = q / f"q{tag}" / "recon"
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        from PIL import Image

        for r in alloc["images"]:
            p = src / "images" / (r["image"] + ".png")
            t = d / p.name
            if not t.exists():
                t.symlink_to(p.resolve())
            W, H = Image.open(p).size
            rows.append(
                dict(
                    name=r["image"],
                    width=W,
                    height=H,
                    bytes=r["bytes"],
                    bpp=8 * r["bytes"] / (W * H),
                    decode_s=float("nan"),
                )
            )
        (q / f"q{tag}-decode.json").write_text(json.dumps(dict(images=rows, decode_report=rep), indent=1))
        print(f"{b}: {len(rows)} images")


def report(a):
    w = Path(a.work)
    rows = list(csv.DictReader((w / "qhat" / "metrics.csv").open()))
    lines = [
        f"# Qhat v0 / Elo estimate: {a.label or w.name}",
        "",
        "Elo = Elo VTM 2025 + 174 x (Qhat - Qhat VTM). Qhat v0 agrees with humans ~81 %: order of magnitude only.",
        "",
        "| budget | bpp (bs.zip) | Qhat v0 | VTM Qhat | old mix Qhat | Elo est. | Vcoder 2025 | gap to Vcoder | gap to old mix (Elo) | LPIPS | PSNR |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    out = {}
    for tag, b in BUD.items():
        rr = [r for r in rows if r["quality"] == tag]
        if not rr:
            continue
        qh = float(np.mean([float(r["qhat_v0"]) for r in rr]))
        bpp = sum(float(r["bytes"]) for r in rr) * 8 / sum(float(r["pixels"]) for r in rr)
        lp = float(np.mean([float(r.get("lpips_alex") or r.get("lpips")) for r in rr]))
        ps = float(
            np.mean([10 * math.log10(255**2 / float(r["mse"])) if float(r["mse"]) > 0 else 99 for r in rr])
        )  # mse on 0-255
        elo = VTM_ELO[b] + K * (qh - VTM_Q[b])
        out[b] = dict(
            n=len(rr),
            bpp=bpp,
            qhat=qh,
            elo=elo,
            gap_vcoder=elo - VCODER_ELO[b],
            gap_mix=K * (qh - MIX_Q[b]),
            lpips=lp,
            psnr=ps,
        )
        lines.append(
            f"| {b} | {bpp:.4f} | {qh:+.3f} | {VTM_Q[b]:+.3f} | {MIX_Q[b]:+.3f} | {elo:.0f} | {VCODER_ELO[b]} | "
            f"{elo - VCODER_ELO[b]:+.0f} | {K * (qh - MIX_Q[b]):+.0f} | {lp:.4f} | {ps:.2f} |"
        )
    (w / "elo.json").write_text(json.dumps(out, indent=1))
    (w / "elo.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    l = sp.add_parser("layout")
    l.add_argument("--work", required=True)
    r = sp.add_parser("report")
    r.add_argument("--work", required=True)
    r.add_argument("--label", default="")
    a = ap.parse_args()
    dict(layout=layout, report=report)[a.cmd](a)


if __name__ == "__main__":
    main()
