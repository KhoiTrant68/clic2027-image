# Qhat v0 / Elo estimate: R1_bs32

Elo = Elo VTM 2025 + 174 x (Qhat - Qhat VTM). Qhat v0 agrees with humans ~81 %: order of magnitude only.

| budget | bpp (bs.zip) | Qhat v0 | VTM Qhat | old mix Qhat | Elo est. | Vcoder 2025 | gap to Vcoder | gap to old mix (Elo) | LPIPS | PSNR |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.075 | 0.0743 | -1.034 | -2.515 | -0.171 | 1662 | 1929 | -267 | -150 | 0.1032 | 27.88 |
| 0.15 | 0.1490 | -0.009 | -1.102 | +0.651 | 1898 | 2127 | -229 | -115 | 0.0664 | 29.63 |
| 0.3 | 0.2987 | +0.738 | -0.004 | +1.418 | 2112 | 2247 | -135 | -118 | 0.0470 | 30.97 |
