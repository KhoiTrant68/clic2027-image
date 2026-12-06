# GC v3: rdx scaling runs and phase 2 V3R (06/12/2026)

Snapshot taken on the A30 server at 02:53 UTC on 06/12/2026.

- **rdx:** all 8 runs are trained and measured.
- **V3R:** phase 2 is finished (`P2_DONE` at 14:42 UTC on 04/12).
- **V3G:** still training. This folder has only its gan200k measurement.

Related files:
- **Plan:** `plans/GC_v3_decoder_long_train_2026-12-01.md`
- **Scripts and configs:**
  - `experiments/gc_v3/rdx/`
  - `experiments/gc_v3/phase2/` (adds the `V3R` and `V3G` configs)
- **Server:** `~/gcv3/gcv3_a30/rdx` and `~/gcv3/gcv3_a30/{phase2,p2logs,p2meas}`

**Elo** is estimated from Q̂ v0 through the real submission pipeline. Q̂ v0 agrees with human raters about 81% of the time, so read differences of about 15 Elo or less as noise.

## rdx: scaling the rd base (from B2)

Each run changes one thing in B2 and trains rd for 200k steps. The exceptions are R1 and R6: they use a larger batch and fewer steps, so they see the same number of images as B2.

| Run | Change from B2 | Elo 0.075 | Elo 0.15 | Elo 0.3 | Mean | vs B2 | LPIPS 0.15 |
|---|---|---:|---:|---:|---:|---:|---:|
| B2 (ref) | | 1670 | 1904 | 2119 | 1898 | +0 | 0.0641 |
| R7_big | R3 + R4 + R5 together | 1688 | 1915 | 2129 | **1911** | **+13** | **0.0606** |
| R2_crop384 | crop 384, batch 16 | 1675 | 1911 | 2138 | 1908 | +10 | 0.0622 |
| R4_enc256 | g_a N 256, 3 blocks: bigger encoder, no decode cost | 1675 | 1903 | 2126 | 1902 | +4 | 0.0624 |
| R9_gsw320 | g_s width 320 | 1665 | 1904 | 2125 | 1898 | +0 | 0.0636 |
| R5_gsdeep | g_s v2 blocks [8,6,4,2], 4 attention | 1678 | 1897 | 2107 | 1894 | −4 | 0.0643 |
| R3_gsw256 | g_s width 256 | 1673 | 1892 | 2112 | 1893 | −5 | 0.0648 |
| R1_bs32 | batch 32, 100k steps | 1662 | 1898 | 2112 | 1891 | −7 | 0.0664 |
| R6_bs64 | batch 64, lr 2e-4, 50k steps | 1661 | 1898 | 2107 | 1889 | −9 | 0.0677 |

**What the numbers show:**
- **No run beats B2 by more than the noise.** The best are R7_big (+13) and R2_crop384 (+10).
- **LPIPS agrees on the ranking.** R7, R2 and R4 have the lowest LPIPS.
- **Encoder vs decoder:** a bigger encoder (R4) helps a little and costs nothing at decode time. A wider or deeper decoder on its own (R3, R5, R9) does not help.
- **Larger batch with fewer steps** (R1, R6) is slightly worse.

## Phase 2

| Run | Point | Elo 0.075 | Elo 0.15 | Elo 0.3 | Mean | vs v1 final | vs Vcoder | LPIPS 0.15 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| V3R (G0 + G1, rd 400k, rate 100k, no gan) | rd400k | 1684 | 1918 | 2133 | 1912 | +90 | −189 | 0.0608 |
| | final | 1648 | 1898 | 2141 | 1896 | +74 | −205 | 0.0699 |
| V3G (G0 + G1 + G4 + G3, gan 1M), still running | gan200k | 1647 | 1888 | 2113 | 1882 | +60 | −219 | 0.0760 |

**What the numbers show:**
- **The rate stage costs V3R about 16 Elo** (1912 → 1896). The loss comes mostly from 0.075 bpp (−36), and LPIPS also gets worse.
- **V3G passed its 200k gate** (1882 ≥ 1822 + 40). Its 500k check is due around 07:00 UTC on 06/12. A later commit will add V3G's final results.

## Folder contents

- `rdx/`:
  - `status.txt`: steps, speed and the Elo table;
  - `probe.txt`: a memory/speed probe run before launch;
  - `logs/`: the train and run logs;
  - `meas/<run>/`: `report.md`, `elo.md`/`elo.json`, per-budget `encode/` data and `qhat/` metrics.
- `phase2/`:
  - `status.txt`;
  - `logs/`;
  - `meas/V3R/{rd400k,final}/`;
  - `meas/V3G/gan200k/`.

## Not included

- **Large files:** checkpoints, `package/` folders (`decoder.zip`), bitstreams and weights stay on the server. So do any file over 5 MB and any blind `private_manifest.json`.
- **Decode times:** the times in `report.md` and `bench.log` were measured on the A30 while other training jobs shared the GPU, so they are indicative only.
