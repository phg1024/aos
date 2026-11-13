| scene | step | seeds | PSNR | SSIM | LPIPS-VGG | LPIPS-VGG, 3DGS inputs (secondary) | train s | render ms | Gaussians | peak MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drums | 7000 | 0 | 26.02 | 0.9513 | 0.0460 | 0.0408 | 55 | 2.24 | 183593 | 1130 |
| drums | 30000 | 0 | 26.78 | 0.9565 | 0.0366 | 0.0312 | 367 | 2.92 | 265318 | 1130 |
| ficus | 7000 | 0 | 31.57 | 0.9834 | 0.0162 | 0.0149 | 55 | 2.06 | 152426 | 1096 |
| ficus | 30000 | 0 | 33.23 | 0.9871 | 0.0121 | 0.0107 | 397 | 3.12 | 211159 | 1096 |
| lego | 7000 | 0,1,2 | 33.67 ± 0.06 | 0.9826 ± 0.0003 | 0.0178 ± 0.0003 | 0.0156 ± 0.0003 | 61 ± 0 | 2.44 ± 0.05 | 222677 ± 3737 | 1168 |
| lego | 30000 | 0,1,2 | 35.70 ± 0.03 | 0.9877 ± 0.0001 | 0.0112 ± 0.0001 | 0.0096 ± 0.0001 | 377 ± 5 | 2.93 ± 0.08 | 275792 ± 8981 | 1168 |
| ship | 7000 | 0 | 30.07 | 0.9050 | 0.1073 | 0.0949 | 60 | 2.49 | 184500 | 1142 |
| ship | 30000 | 0 | 31.58 | 0.9172 | 0.0826 | 0.0703 | 387 | 3.16 | 263452 | 1142 |

Where the Gaussians sit (opacity > 0.05), the widest fit per scene and step:

| scene | step | max \|p0.1, p99.9\| over axes | max \|coordinate\| |
| --- | ---: | ---: | ---: |
| drums | 7000 | 1.101 | 1.118 |
| drums | 30000 | 1.105 | 1.121 |
| ficus | 7000 | 1.116 | 1.137 |
| ficus | 30000 | 1.118 | 1.141 |
| lego | 7000 | 1.142 | 1.153 |
| lego | 30000 | 1.143 | 1.161 |
| ship | 7000 | 1.358 | 1.368 |
| ship | 30000 | 1.360 | 1.368 |

Versions: gsplat 1.5.3, torch 2.7.1+cu128, torch_cuda 12.8, lpips , driver 595.99.02, gpu NVIDIA GeForce RTX 2080 Ti, size 400, opacity_reset 3dgs, opacities_lr 0.05, loss_ssim_padding same, init_colors 3dgs, init_quats identity
