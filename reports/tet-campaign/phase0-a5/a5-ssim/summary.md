| scene | step | seeds | PSNR | SSIM | LPIPS-VGG | LPIPS-VGG, 3DGS inputs (secondary) | train s | render ms | Gaussians | peak MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ficus | 7000 | 0 | 31.31 | 0.9797 | 0.0227 | 0.0202 | 100 | 1.63 | 153215 | 2862 |
| ficus | 30000 | 0 | 34.20 | 0.9864 | 0.0144 | 0.0129 | 502 | 2.13 | 222049 | 2862 |

Where the Gaussians sit (opacity > 0.05), the widest fit per scene and step:

| scene | step | max \|p0.1, p99.9\| over axes | max \|coordinate\| |
| --- | ---: | ---: | ---: |
| ficus | 7000 | 1.122 | 1.229 |
| ficus | 30000 | 1.119 | 1.138 |

Versions: gsplat 1.5.3, torch 2.7.1+cu128, torch_cuda 12.8, lpips , driver 595.99.02, gpu NVIDIA GeForce RTX 2080 Ti, size 800, opacity_reset 3dgs, opacities_lr 0.05, loss_ssim_padding same, init_colors uniform, init_quats random
