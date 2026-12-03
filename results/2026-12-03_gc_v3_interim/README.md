# GC v3 on A30: interim snapshot (03/12/2026, ~15:00 UTC)

**These runs are not finished.** This snapshot was taken while G0–G5 were still in the `rate` stage on GPU 2/3. Replace it with the final results once `run_v3.log` reports every config done.

- **Plan:** `plans/GC_v3_decoder_long_train_2026-12-01.md`
- **Package and launch scripts:** `experiments/gc_v3/` (start with `HUONG_DAN.md`)
- **Server:** `~/gcv3/gcv3_a30`

**Status when copied:**
- B1 and B2 were trained and measured.
- G0–G5 had finished the GAN stage and were in the `rate` stage.
- G0 also had a mid-training measurement at 54k steps.

**Elo estimate** (from Q̂ v0, which agrees with human raters about 81% of the time, so only the order of magnitude is reliable):

| Run | Elo at 0.075 bpp | Elo at 0.15 bpp | Elo at 0.3 bpp | Gap to Vcoder 2025 |
|---|---:|---:|---:|---|
| v1 final (30/11, H100) | 1620 | 1808 | 1999 | −309 / −319 / −248 |
| B1 | 1669 | 1877 | 2087 | −260 / −250 / −160 |
| B2 | 1670 | 1904 | 2119 | −259 / −223 / −128 |
| G0 @ 54k (mid-train) | 1639 | 1885 | 2113 | −290 / −242 / −134 |

- **Not included:** checkpoints, `bs.zip` bitstreams, `decoder.zip` packages, recon images and the weights. They stay on the server.
- **Decode times** in `report.md` are A30 timings, not L4 timings.
