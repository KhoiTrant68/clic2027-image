# Qhat v0 / Elo estimate: R2_crop384

Elo = Elo VTM 2025 + 174 x (Qhat - Qhat VTM). Qhat v0 agrees with humans ~81 %: order of magnitude only.

| budget | bpp (bs.zip) | Qhat v0 | VTM Qhat | old mix Qhat | Elo est. | Vcoder 2025 | gap to Vcoder | gap to old mix (Elo) | LPIPS | PSNR |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.075 | 0.0743 | -0.958 | -2.515 | -0.171 | 1675 | 1929 | -254 | -137 | 0.0961 | 28.08 |
| 0.15 | 0.1492 | +0.065 | -1.102 | +0.651 | 1911 | 2127 | -216 | -102 | 0.0622 | 29.96 |
| 0.3 | 0.2988 | +0.888 | -0.004 | +1.418 | 2138 | 2247 | -109 | -92 | 0.0415 | 31.51 |
