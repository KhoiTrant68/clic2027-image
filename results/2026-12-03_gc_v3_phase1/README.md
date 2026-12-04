# GC v3 phase 1 on A30: final results (03/12/2026)

Phase 1 finished at 19:43 UTC on 03/12 (`V3_PHASE1_DONE` in `run_v3.log`). All 8 configs were trained and measured. This folder replaces the earlier `2026-12-03_gc_v3_interim` snapshot.

- **Plan:** `plans/GC_v3_decoder_long_train_2026-12-01.md`
- **Scripts and configs:** `experiments/gc_v3/`
- **Server:** `~/gcv3/gcv3_a30`

## Results

**Elo** is estimated from Q̂ v0 through the real submission pipeline. Q̂ v0 agrees with human raters about 81% of the time, so read these numbers as an order of magnitude only.

**Gate:** a config passes when its mean Elo is better than G0 and no single budget is worse. "d" is the difference from G0.

| Run | Change | Elo 0.075 | Elo 0.15 | Elo 0.3 | Mean | d mean | min d | LPIPS 0.15 | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| v1 final (lab09, 30/11) | | 1620 | 1808 | 1999 | | | | | |
| B1 | rd base: D7 entropy, g_s v1 | 1669 | 1877 | 2087 | 1878 | −5 | −36 | 0.0687 | fail |
| B2 | rd base: D7 entropy + g_s v2 | 1670 | 1904 | 2119 | 1898 | +15 | −4 | 0.0641 | fail |
| **G0** | gan 100k + rate 30k from B1, v1 loss | 1641 | 1884 | 2124 | 1883 | | | 0.0731 | baseline |
| G1 | g_s v2 (from B2) | 1653 | 1898 | 2124 | 1892 | +9 | +0 | 0.0709 | fail |
| G2 | k_mse × 0.5 | 1646 | 1877 | 2087 | 1870 | −13 | −36 | 0.0717 | fail |
| G3 | 50% of samples at β = 1 | 1644 | 1892 | 2130 | 1889 | +6 | +4 | 0.0729 | fail |
| G4 | crop 384, batch 8 | 1656 | 1898 | 2129 | 1894 | +12 | +5 | 0.0710 | fail |
| G5 | k_gan 0.3 (× 2) | 1626 | 1870 | 2110 | 1869 | −14 | −15 | 0.0774 | fail |

Vcoder 2025 is at 1929 / 2127 / 2247.

**What the numbers show:**
- **No change passes the gate.** All the gains are 15 Elo or less, which is within the noise of Q̂ v0.
- **Best results:** G4 (+12) and G1 (+9) on the GAN side, and B2 (+15) on the rd side.
- **Worse results:** G2 and G5 are worse than G0. G5 is −14 and has the highest LPIPS.
- **Gap to Vcoder 2025:** about −250 / −230 / −120 Elo remains at the three budgets.
- **Next experiments:** Phase 2 (V3R, from B2 with 400k rd steps) and the `rdx` scaling runs (`R1`–`R9`) are running on the server. At its rd400k checkpoint, V3R measured 1684 / 1918 / 2133, mean 1912.

## Folder contents

- `status.txt`: per-job steps, speed and state.
- `run_v3.log`: the launcher's log.
- `logs/`: the train logs.
- `meas/<run>/`:
  - `report.md`, with bpp, PSNR, MS-SSIM, LPIPS, DISTS and decode time;
  - `elo.md` and `elo.json`;
  - per-budget `encode/` allocation, bench and verify data;
  - `qhat/` metrics.
- `meas_mid/G0_54k/`: G0 measured mid-way through training, at 54k steps.
- `blind/`: crop lists and configs for three blind studies at 0.15 bpp: B1, G2 and G3, each against G0.

## Not included

- **Blind answer keys:** each study's `private_manifest.json` was left out on purpose. It says which crop belongs to which codec, so publishing it would unblind the studies. The keys stay at `~/gcv3/gcv3_a30/blind/`.
- **Large files:** checkpoints, `bs.zip` bitstreams, `decoder.zip` packages, crop images (`blind.tar`) and weights all stay on the server.
- **Decode times:** the times in `report.md` were measured on the A30, not on an L4.
