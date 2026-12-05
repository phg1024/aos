import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import cv2
import os
import math
from tqdm import tqdm
import hydra
from omegaconf import DictConfig, OmegaConf
from loguru import logger

# Local imports
from dataset import FacialKeypointDataset
from feature_extractor import DinoFeatureExtractor
from diffusion import DiffusionTransformer, DiffusionProcess, DiT
from flow_matching import FlowMatchingProcess


def get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5, last_epoch=-1
):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(
            0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
        )

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)


def draw_keypoints(image_tensor, keypoints, color=(0, 255, 0)):
    # ... (Keep existing implementation)
    img = image_tensor.cpu().permute(1, 2, 0).numpy()
    img = (img * 255).astype(np.uint8)
    img = np.ascontiguousarray(img)

    h, w, _ = img.shape

    if isinstance(keypoints, torch.Tensor):
        kpts = keypoints.cpu().numpy()
    else:
        kpts = keypoints

    kpts = (kpts + 1.0) / 2.0
    kpts[:, 0] *= w
    kpts[:, 1] *= h

    for x, y in kpts:
        cv2.circle(img, (int(x), int(y)), 2, color, -1)

    return img


def collate_fn(batch):
    # ... (Keep existing implementation)
    images = []
    keypoints = []

    for item in batch:
        img_np = np.array(item["image"])
        img_tensor = torch.from_numpy(img_np).float() / 255.0
        img_tensor = img_tensor.permute(2, 0, 1)
        images.append(img_tensor)

        kpts = torch.from_numpy(item["keypoints"]).float()
        kpts = (kpts / 224.0) * 2.0 - 1.0
        keypoints.append(kpts)

    return torch.stack(images), torch.stack(keypoints)


@hydra.main(config_path="../conf", config_name="config", version_base="1.2")
def train(cfg: DictConfig):
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Check log dir from config
    log_dir = cfg.log_dir
    logger.info(f"Logging to {log_dir}")

    # settings from cfg
    batch_size = cfg.training.batch_size
    lr = cfg.training.lr
    epochs = cfg.training.epochs
    eval_interval_steps = cfg.training.eval_interval_steps

    # Dataset
    train_ds, val_ds = FacialKeypointDataset(val_split=0.1)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=8,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=8,
    )

    # Feature Extractor
    dummy_img = torch.randn(1, 3, 224, 224).to(device)
    feature_extractor = DinoFeatureExtractor(device=device)
    with torch.no_grad():
        feats = feature_extractor.forward_images(dummy_img)
        feat_dim = feats.shape[1]

    sample_batch = next(iter(train_loader))
    num_keypoints = sample_batch[1].shape[1]

    # Generative Model
    if cfg.model.name == "diffusion":
        logger.info("Initializing Diffusion Process with DiffusionTransformer...")
        model_backbone = DiffusionTransformer(
            num_keypoints=num_keypoints, feature_dim=feat_dim
        ).to(device)

        process = DiffusionProcess(
            model=model_backbone, timesteps=cfg.model.timesteps, device=device
        )
    elif cfg.model.name == "flow_matching":
        logger.info("Initializing Flow Matching Process with DiT...")
        # Use DiT defaults or config later
        model_backbone = DiT(num_keypoints=num_keypoints, feature_dim=feat_dim).to(
            device
        )

        process = FlowMatchingProcess(model=model_backbone, device=device)
    else:
        raise ValueError(f"Unknown model name: {cfg.model.name}")

    optimizer = optim.Adam(model_backbone.parameters(), lr=lr)

    # Scheduler
    num_training_steps = epochs * len(train_loader)
    num_warmup_steps = min(
        100, int(num_training_steps * cfg.training.num_warmup_steps_ratio)
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps, num_training_steps
    )

    writer = SummaryWriter(log_dir=log_dir)
    global_step = 0

    for epoch in range(epochs):
        model_backbone.train()
        total_loss = 0

        progress_bar = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Epoch {epoch+1}/{epochs}",
        )
        for batch_idx, (images, keypoints) in progress_bar:
            images = images.to(device)
            keypoints = keypoints.to(device)

            with torch.no_grad():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    img_feats = feature_extractor.forward_images(images)

            # Loss Calculation depends on Process API
            # Diffusion: p_losses(x_start, t, feats) - expects t integer
            # Flow Matching: loss(x1, t, feats) - expects t continuous [0,1]?

            # We need to unify or handle separate cases.

            if cfg.model.name == "diffusion":
                t = torch.randint(
                    0, cfg.model.timesteps, (images.shape[0],), device=device
                ).long()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = process.p_losses(keypoints, t, img_feats)
            elif cfg.model.name == "flow_matching":
                # Sample continuous t in [0, 1] - theoretically excluding 0/1 edges slightly?
                # Usually uniform [0, 1] is fine.
                t = torch.rand((images.shape[0],), device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = process.loss(keypoints, t, img_feats)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            global_step += 1

            if global_step % 10 == 0:
                writer.add_scalar("train/loss", loss.item(), global_step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)
                progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

            if global_step % eval_interval_steps == 0:
                evaluate(
                    process,
                    feature_extractor,
                    val_loader,
                    writer,
                    global_step,
                    device,
                    cfg,
                )
                torch.save(
                    model_backbone.state_dict(),
                    os.path.join(log_dir, f"model_step_{global_step}.pth"),
                )
                model_backbone.train()

        avg_loss = total_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1}/{epochs} Loss: {avg_loss:.4f}")


def evaluate(process, feature_extractor, val_loader, writer, step, device, cfg):
    logger.info(f"Evaluating at step {step}...")
    process.model.eval()

    processed_images = 0
    vis_batch_images = None
    vis_batch_gt = None
    vis_batch_pred = None
    total_error = 0.0

    max_eval_images = 1000  # Configurable?

    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc=f"Evaluating step {step}")
        for i, (images, gt_keypoints) in enumerate(progress_bar):
            if processed_images >= max_eval_images:
                break

            images = images.to(device)
            gt_keypoints = gt_keypoints.to(device)

            img_feats = feature_extractor.forward_images(images)
            shape = gt_keypoints.shape

            # Sampling
            if cfg.model.name == "diffusion":
                # Use DDIM
                sampled_kpts = process.ddim_sample(img_feats, shape, ddim_steps=50)
            elif cfg.model.name == "flow_matching":
                # Use Euler
                steps = cfg.model.inference_steps
                sampled_kpts = process.sample(img_feats, shape, steps=steps)

            if vis_batch_images is None:
                vis_batch_images = images[:4]
                vis_batch_gt = gt_keypoints[:4]
                vis_batch_pred = sampled_kpts[:4]

            # MSE
            mse = nn.functional.mse_loss(sampled_kpts, gt_keypoints, reduction="sum")
            total_error += mse.item()
            processed_images += images.shape[0]

    avg_error = total_error / processed_images
    logger.info(f"Eval MSE: {avg_error:.6f}")
    writer.add_scalar("eval/mse", avg_error, step)

    # Visualize
    vis_images = []
    if vis_batch_images is not None:
        for i in range(len(vis_batch_images)):
            img_vis = draw_keypoints(
                vis_batch_images[i], vis_batch_gt[i], color=(255, 0, 0)
            )
            img_vis = draw_keypoints(
                torch.tensor(img_vis).permute(2, 0, 1).float() / 255.0,
                vis_batch_pred[i],
                color=(0, 255, 0),
            )
            vis_images.append(img_vis)

        vis_batch = np.array(vis_images)
        writer.add_images("eval/samples", vis_batch, step, dataformats="NHWC")


if __name__ == "__main__":
    train()
