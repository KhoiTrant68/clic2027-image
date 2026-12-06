# Qhat v0 / Elo estimate: R4_enc256

Elo = Elo VTM 2025 + 174 x (Qhat - Qhat VTM). Qhat v0 agrees with humans ~81 %: order of magnitude only.

| budget | bpp (bs.zip) | Qhat v0 | VTM Qhat | old mix Qhat | Elo est. | Vcoder 2025 | gap to Vcoder | gap to old mix (Elo) | LPIPS | PSNR |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.075 | 0.0743 | -0.959 | -2.515 | -0.171 | 1675 | 1929 | -254 | -137 | 0.0997 | 28.04 |
| 0.15 | 0.1491 | +0.021 | -1.102 | +0.651 | 1903 | 2127 | -224 | -110 | 0.0624 | 29.97 |
| 0.3 | 0.2988 | +0.821 | -0.004 | +1.418 | 2126 | 2247 | -121 | -104 | 0.0426 | 31.42 |
