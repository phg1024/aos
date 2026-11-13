| scene | step | seeds | PSNR | SSIM | LPIPS-VGG | LPIPS-VGG, 3DGS inputs (secondary) | train s | render ms | Gaussians | peak MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ficus | 7000 | 0 | 31.19 | 0.9798 | 0.0225 | 0.0201 | 100 | 1.68 | 157332 | 2866 |
| ficus | 30000 | 0 | 34.19 | 0.9864 | 0.0141 | 0.0127 | 506 | 2.19 | 226223 | 2866 |

Where the Gaussians sit (opacity > 0.05), the widest fit per scene and step:

| scene | step | max \|p0.1, p99.9\| over axes | max \|coordinate\| |
| --- | ---: | ---: | ---: |
| ficus | 7000 | 1.122 | 1.422 |
| ficus | 30000 | 1.120 | 1.140 |

Versions: gsplat 1.5.3, torch 2.7.1+cu128, torch_cuda 12.8, lpips , driver 595.99.02, gpu NVIDIA GeForce RTX 2080 Ti, size 800, opacity_reset 3dgs, opacities_lr 0.05, loss_ssim_padding valid, init_colors uniform, init_quats identity
