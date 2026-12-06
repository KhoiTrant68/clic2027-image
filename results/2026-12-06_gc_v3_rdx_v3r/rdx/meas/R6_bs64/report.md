# GC run report

work: `/home/jovyan/gcv3/gcv3_a30/rdx/meas/R6_bs64`

| budget | bpp | images | PSNR (pooled) | MS-SSIM | LPIPS | DISTS | decode wall (s) |
|---|---|---|---|---|---|---|---|
| bpp-0.075 | 0.07488 | 30/30 | 25.23 | 0.9191 | 0.1064 | 0.1282 | 37.8 |
| bpp-0.15 | 0.14980 | 30/30 | 27.00 | 0.9518 | 0.0677 | 0.0879 | 37.7 |
| bpp-0.3 | 0.29938 | 30/30 | 28.16 | 0.9700 | 0.0478 | 0.0628 | 38.1 |

decoder.zip: 170.8 MB, sha256 `b71bdc9b8c97eb5c5bfd5c52ea38d686b537087f39bbe95446097b874b315c0a`

Timings on this machine are not L4 timings; measure on an L4 before deciding speed.
