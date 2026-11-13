| scene | step | seeds | PSNR | SSIM | LPIPS-VGG | LPIPS-VGG, 3DGS inputs (secondary) | train s | render ms | Gaussians | peak MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ficus | 7000 | 0 | 33.24 | 0.9847 | 0.0174 | 0.0157 | 96 | 2.04 | 206658 | 2990 |
| ficus | 30000 | 0 | 34.86 | 0.9873 | 0.0128 | 0.0116 | 548 | 2.71 | 293622 | 2990 |

Where the Gaussians sit (opacity > 0.05), the widest fit per scene and step:

| scene | step | max \|p0.1, p99.9\| over axes | max \|coordinate\| |
| --- | ---: | ---: | ---: |
| ficus | 7000 | 1.124 | 1.140 |
| ficus | 30000 | 1.125 | 1.141 |

Versions: gsplat 1.5.3, torch 2.7.1+cu128, torch_cuda 12.8, lpips , driver 595.99.02, gpu NVIDIA GeForce RTX 2080 Ti, size 800, opacity_reset 3dgs, opacities_lr 0.05, loss_ssim_padding valid, init_colors 3dgs, init_quats random
