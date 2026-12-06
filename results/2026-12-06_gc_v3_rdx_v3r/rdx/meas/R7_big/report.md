# GC run report

work: `/home/jovyan/gcv3/gcv3_a30/rdx/meas/R7_big`

| budget | bpp | images | PSNR (pooled) | MS-SSIM | LPIPS | DISTS | decode wall (s) |
|---|---|---|---|---|---|---|---|
| bpp-0.075 | 0.07488 | 30/30 | 25.50 | 0.9221 | 0.0964 | 0.1236 | 30.3 |
| bpp-0.15 | 0.14976 | 30/30 | 27.37 | 0.9545 | 0.0606 | 0.0866 | 31.7 |
| bpp-0.3 | 0.29936 | 30/30 | 28.47 | 0.9711 | 0.0413 | 0.0601 | 31.9 |

decoder.zip: 373.4 MB, sha256 `a000af19df32bb17b0af1fccf405ddbb3dc30ed7befa47ebeac0308e2e37e228`

Timings on this machine are not L4 timings; measure on an L4 before deciding speed.
