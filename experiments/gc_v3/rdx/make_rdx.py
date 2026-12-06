"""rd-only experiments on top of B2 (D7 entropy + g_s v2), 200k steps each, compared with B2 at 200k."""

import json, copy
from pathlib import Path

H = Path(__file__).resolve().parent.parent
b2 = json.loads((H / "cfg" / "B2.json").read_text())
EXP = {
    "R1_bs32": ("batch 32 (B2: 16)", {"stages.rd.batch": 32}),
    "R2_crop384": ("crop 384, batch 16 (B2: 256)", {"data.crop": 384}),
    "R3_gsw256": ("g_s width 256 (B2: 192): bigger decoder", {"model.gs_width": 256}),
    "R4_enc256": (
        "g_a N 256 + 3 blocks (B2: 192/2): bigger encoder, free at decode",
        {"model.N": 256, "model.ga_blocks": 3},
    ),
    "R5_gsdeep": (
        "g_s v2 blocks [8,6,4,2] + 4 attn (B2: [6,4,2,2] + 2)",
        {"model.gs2_blocks": [8, 6, 4, 2], "model.gs2_attn": 4},
    ),
}
for n, (why, ch) in EXP.items():
    c = copy.deepcopy(b2)
    c["data"]["workers"] = 4
    for k, v in ch.items():
        d = c
        *p, last = k.split(".")
        for x in p:
            d = d.setdefault(x, {})
        d[last] = v
    c["_comment"] = f"rdx {n}: B2 + {why}"
    (H / "rdx" / "cfg" / f"{n}.json").write_text(json.dumps(c, indent=1))
    print(n, ch)
