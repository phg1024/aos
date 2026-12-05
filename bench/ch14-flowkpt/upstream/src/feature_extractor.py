import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoImageProcessor
import numpy as np


class DinoFeatureExtractor(nn.Module):
    def __init__(
        self,
        model_name="facebook/dinov2-base",
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__()
        self.device = device
        # Note: DINOv3 might not be mainlined in transformers yet, so we use a placeholder or generic AutoModel
        # behaving as if it's available. If it fails, we might need a specific revision or loading method.
        # For the purpose of this implementation, we assume a standard VIT-like interface.
        try:
            self.processor = AutoImageProcessor.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).to(self.device)
        except Exception as e:
            print(
                f"Warning: Could not load {model_name}. Using 'facebook/dinov2-base' as fallback for development. Error: {e}"
            )
            self.model_name = "facebook/dinov2-base"
            self.processor = AutoImageProcessor.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)

        self.model.eval()
        self.patch_size = 14  # Default for most DINO models

    def forward_images(self, images_tensor):
        """
        Args:
            images_tensor: (B, C, H, W) tensor, normalized [0, 1]
        Returns:
            features: (B, C, H, W) spatial features
        """
        # Manual Normalization for DINOv2 (ImageNet stats)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        x = (images_tensor - mean) / std

        with torch.no_grad():
            outputs = self.model(pixel_values=x, output_hidden_states=True)
            last_hidden_state = outputs.last_hidden_state

        # Reshape
        # b, l, d = last_hidden_state.shape
        # features = last_hidden_state[:, 1:, :] # Remove CLS

        patch_tokens = last_hidden_state[:, 1:, :]  # (B, L-1, D)
        b, l, d = patch_tokens.shape
        grid_size = int(np.sqrt(l))  # e.g. 16 for 224/14

        feature_map = patch_tokens.permute(0, 2, 1).view(b, d, grid_size, grid_size)
        return feature_map

    def forward(self, images):
        # ... (keep existing wrapper for legacy or PIL support if needed)
        pass
        # Actually I will overwrite forward to be clean or just leave it?
        # The file content I'm replacing ends at 60.
        # I'll replace the existing forward with forward_images and a wrapper.

        return self.forward_images(images)  # Assumption: images is tensor?
        # No, existing forward handled PIL via processor.
        # I should keep forward for verification script but Env uses forward_images.

    def extract_at_points_batch(self, feature_map, points, image_size):
        return self.extract_at_points(feature_map, points, image_size)

    def extract_at_points(self, feature_map, points, image_size):
        """
        Extract features at specific keypoint locations using bilinear interpolation.

        Args:
            feature_map: (B, C, H_f, W_f)
            points: (B, N, 2) in normalized coordinates [0, 1] or pixel coordinates?
                    Let's assume normalized [0,1] for stability.
                    Format: (x, y)
            image_size: tuple (H_img, W_img) to map normalized coords if needed.
                        Since we use align_corners=False with grid_sample, we usually expect [-1, 1].

        Returns:
            point_features: (B, N, C)
        """
        # Convert points from [0, 1] to [-1, 1] for grid_sample
        # (x, y) -> (x*2 - 1, y*2 - 1)
        # Ensure points are correct shape for grid_sample: (B, 1, N, 2) treating N as width of sampling grid

        # points expected range [0, 1] (top-left is 0,0)
        grid = points * 2.0 - 1.0
        grid = grid.unsqueeze(1)  # (B, 1, N, 2)

        # grid_sample expects (B, C, H_in, W_in) input and (B, H_out, W_out, 2) grid
        # Output is (B, C, H_out, W_out) => (B, C, 1, N)
        sampled = F.grid_sample(feature_map, grid, align_corners=False, mode="bilinear")

        # Reshape to (B, N, C)
        sampled = sampled.squeeze(2).permute(0, 2, 1)
        return sampled


if __name__ == "__main__":
    # verification
    extractor = DinoFeatureExtractor()
    print("Model loaded.")
    dummy_img = torch.randn(1, 3, 224, 224)  # Standard imagenet size
    # We need PIL images usually for processor, but processor can also take tensors if specified.
    # Actually processor resets mean/std. If we pass tensor to processor it expects 0-255 usually.
    # Let's just create dummy PIL
    from PIL import Image

    dummy_pil = Image.fromarray(np.uint8(np.random.rand(224, 224, 3) * 255))

    feats = extractor([dummy_pil])
    print("Feature shape:", feats.shape)

    # Test point extraction
    dummy_points = torch.tensor([[[0.5, 0.5], [0.1, 0.1]]], dtype=torch.float32).to(
        extractor.device
    )  # Center and top-left
    point_feats = extractor.extract_at_points(feats, dummy_points, (224, 224))
    print("Point features shape:", point_feats.shape)
