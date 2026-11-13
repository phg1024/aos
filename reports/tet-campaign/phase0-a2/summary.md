| scene | step | seeds | PSNR | SSIM | LPIPS-VGG | LPIPS-VGG, 3DGS inputs (secondary) | train s | render ms | Gaussians | peak MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ficus | 7000 | 1,2 | 31.02 ± 0.14 | 0.9792 ± 0.0004 | 0.0232 ± 0.0004 | 0.0207 ± 0.0003 | 100 ± 0 | 1.65 ± 0.02 | 156661 ± 3444 | 2892 |
| ficus | 30000 | 1,2 | 33.99 ± 0.02 | 0.9860 ± 0.0001 | 0.0146 ± 0.0002 | 0.0131 ± 0.0001 | 498 ± 0 | 2.11 ± 0.01 | 218134 ± 1904 | 2892 |

Where the Gaussians sit (opacity > 0.05), the widest fit per scene and step:

| scene | step | max \|p0.1, p99.9\| over axes | max \|coordinate\| |
| --- | ---: | ---: | ---: |
| ficus | 7000 | 1.132 | 1.329 |
| ficus | 30000 | 1.124 | 1.141 |

Versions: gsplat 1.5.3, torch 2.7.1+cu128, torch_cuda 12.8, lpips , driver 595.99.02, gpu NVIDIA GeForce RTX 2080 Ti, size 800, opacity_reset 3dgs, opacities_lr 0.05, loss_ssim_padding valid, init_colors uniform, init_quats random
