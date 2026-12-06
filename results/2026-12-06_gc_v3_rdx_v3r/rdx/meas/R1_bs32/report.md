# GC run report

work: `/home/jovyan/gcv3/gcv3_a30/rdx/meas/R1_bs32`

| budget | bpp | images | PSNR (pooled) | MS-SSIM | LPIPS | DISTS | decode wall (s) |
|---|---|---|---|---|---|---|---|
| bpp-0.075 | 0.07489 | 30/30 | 25.42 | 0.9204 | 0.1032 | 0.1288 | 29.9 |
| bpp-0.15 | 0.14956 | 30/30 | 27.06 | 0.9530 | 0.0664 | 0.0904 | 27.1 |
| bpp-0.3 | 0.29928 | 30/30 | 28.09 | 0.9699 | 0.0470 | 0.0631 | 27.2 |

decoder.zip: 170.7 MB, sha256 `6be79c081b3005b17bb86fd39310d19f1a1ac413b184aa1e9485a8e8137f584e`

Timings on this machine are not L4 timings; measure on an L4 before deciding speed.
