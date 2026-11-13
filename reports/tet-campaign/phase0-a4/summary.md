| scene | step | seeds | PSNR | SSIM | LPIPS-VGG | LPIPS-VGG, 3DGS inputs (secondary) | train s | render ms | Gaussians | peak MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drums | 7000 | 0 | 25.27 | 0.9465 | 0.0574 | 0.0496 | 102 | 2.51 | 238233 | 2984 |
| drums | 30000 | 0 | 26.14 | 0.9546 | 0.0445 | 0.0371 | 595 | 3.18 | 358817 | 2984 |
| ficus | 7000 | 1,2 | 33.26 ± 0.06 | 0.9848 ± 0.0002 | 0.0174 ± 0.0001 | 0.0157 ± 0.0001 | 95 ± 0 | 2.02 ± 0.02 | 205424 ± 964 | 2994 |
| ficus | 30000 | 1,2 | 34.84 ± 0.01 | 0.9872 ± 0.0000 | 0.0128 ± 0.0000 | 0.0116 ± 0.0000 | 546 ± 2 | 2.72 ± 0.00 | 294868 ± 1989 | 2994 |
| lego | 7000 | 0 | 33.46 | 0.9758 | 0.0314 | 0.0267 | 107 | 2.68 | 257521 | 2902 |
| lego | 30000 | 0 | 35.76 | 0.9828 | 0.0195 | 0.0156 | 596 | 3.18 | 325178 | 2902 |
| ship | 7000 | 0 | 29.16 | 0.8878 | 0.1696 | 0.1479 | 109 | 2.91 | 201104 | 2974 |
| ship | 30000 | 0 | 30.86 | 0.9047 | 0.1331 | 0.1100 | 643 | 3.91 | 309382 | 2974 |

Where the Gaussians sit (opacity > 0.05), the widest fit per scene and step:

| scene | step | max \|p0.1, p99.9\| over axes | max \|coordinate\| |
| --- | ---: | ---: | ---: |
| drums | 7000 | 1.104 | 1.121 |
| drums | 30000 | 1.110 | 1.122 |
| ficus | 7000 | 1.132 | 1.142 |
| ficus | 30000 | 1.125 | 1.141 |
| lego | 7000 | 1.144 | 1.149 |
| lego | 30000 | 1.145 | 1.150 |
| ship | 7000 | 1.358 | 1.369 |
| ship | 30000 | 1.363 | 1.369 |

Versions: gsplat 1.5.3, torch 2.7.1+cu128, torch_cuda 12.8, lpips , driver 595.99.02, gpu NVIDIA GeForce RTX 2080 Ti, size 800, opacity_reset 3dgs, opacities_lr 0.05, loss_ssim_padding same, init_colors 3dgs, init_quats identity
