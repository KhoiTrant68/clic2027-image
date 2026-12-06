# GC run report

work: `/home/jovyan/gcv3/gcv3_a30/rdx/meas/R2_crop384`

| budget | bpp | images | PSNR (pooled) | MS-SSIM | LPIPS | DISTS | decode wall (s) |
|---|---|---|---|---|---|---|---|
| bpp-0.075 | 0.07484 | 30/30 | 25.58 | 0.9219 | 0.0961 | 0.1279 | 27.2 |
| bpp-0.15 | 0.14978 | 30/30 | 27.41 | 0.9550 | 0.0622 | 0.0886 | 27.3 |
| bpp-0.3 | 0.29942 | 30/30 | 28.63 | 0.9722 | 0.0415 | 0.0572 | 27.3 |

decoder.zip: 170.8 MB, sha256 `69fe6bba291e9e2020fe0c4d5eb8636d18041ef3fb413e5462178954ca0b79cc`

Timings on this machine are not L4 timings; measure on an L4 before deciding speed.
