"""Export the EMA codec weights of a GC training checkpoint (last.pt or model.pt) as a pipeline model.pt.

python export_ema.py --ckpt WORK/gan/last.pt --config cfg_gan.json --out MEASURE/train/gan/model.pt
"""

import argparse
from pathlib import Path

import torch

from clic27.gc import config as C
from clic27.gc.model import GCodec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = C.load(a.config)
    m = GCodec(cfg["model"])
    if "state_dict" in s:  # already a model.pt (EMA weights)
        sd, step, src = s["state_dict"], s.get("step"), "model.pt"
    else:
        sd, step, src = (s.get("ema") or s["model"]), s["step"], "ema" if s.get("ema") else "model"
    m.load_state_dict(sd)
    m.update_tables()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            cfg=cfg,
            state_dict=m.state_dict(),
            stage="gan",
            step=step,
            ema=src == "ema",
            complete=True,
            exported_from=str(a.ckpt),
        ),
        a.out,
    )
    print(f"exported {src} weights of step {step} -> {a.out}")


if __name__ == "__main__":
    main()
