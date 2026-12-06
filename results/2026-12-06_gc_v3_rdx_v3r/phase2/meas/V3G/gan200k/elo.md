# Qhat v0 / Elo estimate: gan200k

Elo = Elo VTM 2025 + 174 x (Qhat - Qhat VTM). Qhat v0 agrees with humans ~81 %: order of magnitude only.

| budget | bpp (bs.zip) | Qhat v0 | VTM Qhat | old mix Qhat | Elo est. | Vcoder 2025 | gap to Vcoder | gap to old mix (Elo) | LPIPS | PSNR |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.075 | 0.0743 | -1.123 | -2.515 | -0.171 | 1647 | 1929 | -282 | -165 | 0.1135 | 26.75 |
| 0.15 | 0.1491 | -0.068 | -1.102 | +0.651 | 1888 | 2127 | -239 | -125 | 0.0760 | 28.74 |
| 0.3 | 0.2986 | +0.743 | -0.004 | +1.418 | 2113 | 2247 | -134 | -117 | 0.0518 | 30.41 |
