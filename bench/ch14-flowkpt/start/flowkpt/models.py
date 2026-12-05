"""The models, copied verbatim from upstream/src/diffusion.py at 12909448 (lines 1-248).

Architecture changes are the agents' work, not S1b's: tests/test_start_models.py checks these classes
against upstream's, parameter for parameter and output for output.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class DiffusionTransformer(nn.Module):
    def __init__(
        self, num_keypoints, feature_dim, hidden_dim=256, num_layers=4, num_heads=4
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.hidden_dim = hidden_dim

        # Keypoint embedding
        self.kpt_proj = nn.Linear(2, hidden_dim)

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Learnable position embeddings for keypoints (since they are set N)
        self.kpt_pos_embed = nn.Parameter(torch.randn(1, num_keypoints, hidden_dim))

        # Image Feature Projection
        self.feat_proj = nn.Linear(feature_dim, hidden_dim)

        # Transformer Decoder
        # We use a Decoder where 'tgt' is keypoint queries and 'memory' is image features
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=num_heads, batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )

        # Output head
        self.out_head = nn.Linear(hidden_dim, 2)

    def forward(self, x_t, t, image_features):
        """
        Args:
            x_t: (B, N, 2) Noisy keypoints
            t: (B,) Timesteps
            image_features: (B, C, H, W) Image feature map
        """
        B, N, _ = x_t.shape

        # Embed keypoints
        x = self.kpt_proj(x_t)  # (B, N, H)
        x = x + self.kpt_pos_embed

        # Embed time
        t_emb = self.time_mlp(t)  # (B, H)
        t_emb = t_emb.unsqueeze(1)  # (B, 1, H) - broadcast to all kpts

        # Add time embedding to keypoint features (or concat, or injecting via adaLN - let's just add)
        x = x + t_emb

        # Flatten image features for cross attention
        # image_features: (B, C, H, W) -> (B, H*W, C)
        B, C, H, W = image_features.shape
        memory = image_features.flatten(2).permute(0, 2, 1)  # (B, HW, C)
        memory = self.feat_proj(memory)  # (B, HW, H)

        # Transformer Decoder
        # tgt = x, memory = memory
        out = self.transformer_decoder(tgt=x, memory=memory)  # (B, N, H)

        # Predict noise/keypoints
        # Typically we predict noise epsilon
        pred = self.out_head(out)  # (B, N, 2)
        return pred


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """
    Review: DiT Block with AdaLN-Zero modulation and Cross-Attention.
    """

    def __init__(self, hidden_dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            hidden_dim, num_heads=num_heads, batch_first=True
        )

        # Cross-Attention
        self.norm2 = nn.LayerNorm(
            hidden_dim, elementwise_affine=True, eps=1e-6
        )  # Standard LN for cross-attn?
        # Actually, if we follow standard Decoder logic, we usually use LN before CrossAttn.
        # But should it be modulated?
        # For simplicity and mixing DiT (unconditional/class-cond) with Spatial Conditioning (Decoder),
        # let's keep Cross-Attn standard.
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads=num_heads, batch_first=True
        )

        self.norm3 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, int(hidden_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(hidden_dim * mlp_ratio), hidden_dim),
        )

        # AdaLN Modulation
        # 6 params: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim, bias=True)
        )

        # Zero-Init
        with torch.no_grad():
            self.adaLN_modulation[1].weight.zero_()
            self.adaLN_modulation[1].bias.zero_()

    def forward(self, x, c, image_features):
        """
        x: (B, N, D)
        c: (B, D) Time embedding
        image_features: (B, L, D) Flattened image features
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )

        # 1. Self-Attention (Modulated)
        x_norm1 = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(x_norm1, x_norm1, x_norm1)
        x = x + gate_msa.unsqueeze(1) * attn_out

        # 2. Cross-Attention (Standard)
        # We process cross-attn between Self-Attn and MLP usually.
        # Let's assume standard Transformer Decoder ordering: Self -> Cross -> MLP
        # Should we modulate this Norm? Standard DiT doesn't have cross-attn.
        # Let's do standard LN + CrossAttn.
        x_norm2 = self.norm2(x)
        cross_out, _ = self.cross_attn(
            query=x_norm2, key=image_features, value=image_features
        )
        x = (
            x + cross_out
        )  # No gate? Or learnable gate? Let's stick to standard residual.

        # 3. MLP (Modulated)
        x_norm3 = modulate(self.norm3(x), shift_mlp, scale_mlp)
        mlp_out = self.mlp(x_norm3)
        x = x + gate_mlp.unsqueeze(1) * mlp_out

        return x


class DiT(nn.Module):
    def __init__(
        self, num_keypoints, feature_dim, hidden_dim=384, num_layers=6, num_heads=6
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.hidden_dim = hidden_dim

        # 1. Input Embeddings
        self.kpt_proj = nn.Linear(2, hidden_dim)
        self.kpt_pos_embed = nn.Parameter(torch.randn(1, num_keypoints, hidden_dim))

        # 2. Time Embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),  # Time vector 'c'
        )

        # 3. Image Feature Projection
        self.feat_proj = nn.Linear(feature_dim, hidden_dim)

        # 4. Blocks
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_dim, num_heads) for _ in range(num_layers)]
        )

        # 5. Final Layer (AdaLN + Linear)
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim, bias=True)
        )
        self.final_linear = nn.Linear(hidden_dim, 2)

        # Zero-init
        with torch.no_grad():
            self.adaLN_modulation[1].weight.zero_()
            self.adaLN_modulation[1].bias.zero_()
            self.final_linear.weight.zero_()
            self.final_linear.bias.zero_()

    def forward(self, x_t, t, image_features):
        """
        x_t: (B, N, 2)
        t: (B,) Time indices or embeddings?
           DiffusionProcess passes (B,) long indices [0, 1000].
           FlowMatchingProcess passes (B,) long indices [0, 1000] (mapped from [0,1]).
        image_features: (B, C, H, W)
        """
        # Embed Inputs
        x = self.kpt_proj(x_t) + self.kpt_pos_embed  # (B, N, D)

        # Embed Time
        c = self.time_embed(t)  # (B, D)

        # Prepare Image Features
        B, C, H, W = image_features.shape
        img_feats = image_features.flatten(2).permute(0, 2, 1)  # (B, L, C)
        img_feats = self.feat_proj(img_feats)  # (B, L, D)

        # Blocks
        for block in self.blocks:
            x = block(x, c, img_feats)

        # Final Layer
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.final_norm(x), shift, scale)
        pred = self.final_linear(x)

        return pred

