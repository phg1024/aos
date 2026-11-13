| scene | step | seeds | PSNR | SSIM | LPIPS-VGG | LPIPS-VGG, 3DGS inputs (secondary) | train s | render ms | Gaussians | peak MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ficus | 7000 | 0 | 33.26 | 0.9848 | 0.0172 | 0.0156 | 95 | 2.01 | 203690 | 2992 |
| ficus | 30000 | 0 | 34.86 | 0.9873 | 0.0127 | 0.0116 | 546 | 2.71 | 292669 | 2992 |

Where the Gaussians sit (opacity > 0.05), the widest fit per scene and step:

| scene | step | max \|p0.1, p99.9\| over axes | max \|coordinate\| |
| --- | ---: | ---: | ---: |
| ficus | 7000 | 1.126 | 1.141 |
| ficus | 30000 | 1.126 | 1.140 |

Versions: gsplat 1.5.3, torch 2.7.1+cu128, torch_cuda 12.8, lpips , driver 595.99.02, gpu NVIDIA GeForce RTX 2080 Ti, size 800, opacity_reset 3dgs, opacities_lr 0.05, loss_ssim_padding same, init_colors 3dgs, init_quats identity
