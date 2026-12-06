"""Build a phase-2 (long run) config from the phase-1 winners. Writes phase2/configs/NAME.json.

    python phase2/make_p2_cfg.py --name V3A --with G2 --with G5            # G0 + the G2 and G5 changes
    python phase2/make_p2_cfg.py --name V3B --with G1 --with G3            # g_s v2 base (B2) + beta_one_prob
    python phase2/make_p2_cfg.py --name V3N --gan-steps 0                  # no GAN at all (rd -> rate)

Each phase-1 job G1..G5 differs from G0 in one factor. Its "change" is the set of keys where it differs from G0
(_comment and the data paths excluded). --with merges those changes onto G0; two --with that set the same key to
different values is an error. The rd base is B2 when the merged config uses g_s v2, else B1.
Step counts default to plans/GC_v3_decoder_long_train_2026-12-01.md section 4: gan 1M, rate 100k, rd kept at the
phase-1 base (200k) unless --rd-steps is larger (continues the base from its last.pt, e.g. with new data).
"""

import argparse
import copy
import json
from pathlib import Path

H = Path(__file__).resolve().parent.parent
SKIP = {"_comment", "data.train_dirs", "data.valid_dir", "data.extra_dirs"}


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, p + k + "."))
        else:
            out[p + k] = v
    return out


def put(d, key, val):
    *path, last = key.split(".")
    for k in path:
        d = d.setdefault(k, {})
    if val is None:
        d.pop(last, None)
    else:
        d[last] = val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--with", dest="withs", action="append", default=[], choices=["G1", "G2", "G3", "G4", "G5"])
    ap.add_argument("--gan-steps", type=int, default=1_000_000)
    ap.add_argument("--rate-steps", type=int, default=100_000)
    ap.add_argument("--rd-steps", type=int, default=200_000)
    ap.add_argument("--extra-dir", action="append", default=[], help="more patch dirs (P0.3 data), absolute paths")
    ap.add_argument(
        "--set", action="append", default=[], metavar="KEY=JSON", help="any other override, e.g. loss.k_gan=0.2"
    )
    a = ap.parse_args()

    src = H / "configs"
    g0 = json.loads((src / "G0.json").read_text())
    f0 = flat(g0)
    cfg = copy.deepcopy(g0)
    changes = {}
    for n in a.withs:
        fn = flat(json.loads((src / f"{n}.json").read_text()))
        for k in sorted(set(f0) | set(fn)):
            if k in SKIP or f0.get(k) == fn.get(k):
                continue
            if k in changes and changes[k][1] != fn.get(k):
                raise SystemExit(f"{k}: {changes[k][0]} sets {changes[k][1]}, {n} sets {fn.get(k)}")
            changes[k] = (n, fn.get(k))
    for kv in a.set:
        k, v = kv.split("=", 1)
        changes[k] = ("--set", json.loads(v))
    for k, (_, v) in changes.items():
        put(cfg, k, v)

    base = "B2" if cfg.get("model", {}).get("gs_version") == 2 else "B1"
    if a.rd_steps < 200_000:
        raise SystemExit("--rd-steps below the 200k the phase-1 bases already have")
    cfg["stages"]["rd"]["steps"] = a.rd_steps
    cfg["stages"]["gan"]["steps"] = a.gan_steps
    cfg["stages"]["rate"]["steps"] = a.rate_steps
    if a.extra_dir:
        cfg["data"]["extra_dirs"] = a.extra_dir
    cfg["_comment"] = (
        f"Phase 2 {a.name}: G0 + {'+'.join(a.withs) or 'nothing'}; base {base} rd {a.rd_steps}, "
        f"gan {a.gan_steps}, rate {a.rate_steps}"
    )
    cfg["_p2"] = dict(
        name=a.name, base=base, withs=a.withs, changes={k: dict(source=s, value=v) for k, (s, v) in changes.items()}
    )
    out = H / "phase2" / "configs" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and json.loads(out.read_text()) != cfg:
        raise SystemExit(f"{out} exists with different content; pick another --name (a run is tied to its config)")
    out.write_text(json.dumps(cfg, indent=1))
    print(f"{out}: base {base}; changes vs G0:")
    for k, (s, v) in sorted(changes.items()):
        print(f"  {k} = {v!r}  ({s})")
    print(
        f"  steps rd {a.rd_steps} / gan {a.gan_steps} / rate {a.rate_steps}"
        + (f"; extra data {a.extra_dir}" if a.extra_dir else "")
    )


if __name__ == "__main__":
    main()
