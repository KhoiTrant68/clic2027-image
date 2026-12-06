# GC run report

work: `/home/jovyan/gcv3/gcv3_a30/rdx/meas/R4_enc256`

| budget | bpp | images | PSNR (pooled) | MS-SSIM | LPIPS | DISTS | decode wall (s) |
|---|---|---|---|---|---|---|---|
| bpp-0.075 | 0.07490 | 30/30 | 25.52 | 0.9231 | 0.0997 | 0.1271 | 36.7 |
| bpp-0.15 | 0.14972 | 30/30 | 27.34 | 0.9545 | 0.0624 | 0.0900 | 27.2 |
| bpp-0.3 | 0.29935 | 30/30 | 28.58 | 0.9718 | 0.0426 | 0.0609 | 25.9 |

decoder.zip: 170.7 MB, sha256 `1a29fcaaba0afed3ca881d01057d352d54154fec87baee19f7a23d9987157cc5`

Timings on this machine are not L4 timings; measure on an L4 before deciding speed.
