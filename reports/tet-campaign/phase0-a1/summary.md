| scene | step | seeds | PSNR | SSIM | LPIPS-VGG | LPIPS-VGG, 3DGS inputs (secondary) | train s | render ms | Gaussians | peak MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drums | 7000 | 0 | 25.02 | 0.9442 | 0.0603 | 0.0518 | 113 | 2.41 | 221655 | 2982 |
| drums | 30000 | 0 | 26.00 | 0.9539 | 0.0469 | 0.0387 | 595 | 2.97 | 335082 | 2982 |
| ficus | 7000 | 0 | 31.19 | 0.9796 | 0.0229 | 0.0204 | 100 | 1.64 | 154778 | 2864 |
| ficus | 30000 | 0 | 34.35 | 0.9866 | 0.0140 | 0.0126 | 499 | 2.16 | 224212 | 2864 |
| lego | 7000 | 0 | 33.09 | 0.9732 | 0.0354 | 0.0299 | 121 | 2.72 | 249658 | 2974 |
| lego | 30000 | 0 | 35.43 | 0.9817 | 0.0214 | 0.0171 | 602 | 2.94 | 304910 | 2974 |
| ship | 7000 | 0 | 29.76 | 0.8955 | 0.1569 | 0.1337 | 124 | 3.19 | 216260 | 2974 |
| ship | 30000 | 0 | 31.11 | 0.9071 | 0.1325 | 0.1082 | 673 | 4.01 | 309011 | 2974 |

Where the Gaussians sit (opacity > 0.05), the widest fit per scene and step:

| scene | step | max \|p0.1, p99.9\| over axes | max \|coordinate\| |
| --- | ---: | ---: | ---: |
| drums | 7000 | 1.607 | 1.869 |
| drums | 30000 | 1.715 | 1.862 |
| ficus | 7000 | 1.118 | 1.312 |
| ficus | 30000 | 1.127 | 1.140 |
| lego | 7000 | 1.177 | 1.246 |
| lego | 30000 | 1.154 | 1.166 |
| ship | 7000 | 1.362 | 1.442 |
| ship | 30000 | 1.364 | 1.397 |

Versions: gsplat 1.5.3, torch 2.7.1+cu128, torch_cuda 12.8, lpips , driver 595.99.02, gpu NVIDIA GeForce RTX 2080 Ti, size 800, opacity_reset 3dgs, opacities_lr 0.05, loss_ssim_padding valid, init_colors uniform, init_quats random
