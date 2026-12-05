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


class DiffusionProcess:
    def __init__(
        self, model, timesteps=1000, beta_start=0.0001, beta_end=0.02, device="cuda"
    ):
        self.model = model
        self.timesteps = timesteps
        self.device = device

        self.betas = torch.linspace(beta_start, beta_end, timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(self, x_start, t, image_features, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.model(x_noisy, t, image_features)

        loss = F.mse_loss(predicted_noise, noise)
        return loss

    @torch.no_grad()
    def sample(self, image_features, shape):
        device = self.device
        img_feats = image_features  # (B, C, H, W)
        b = shape[0]

        # Start from pure noise
        img = torch.randn(shape, device=device)

        for i in reversed(range(0, self.timesteps)):
            t = torch.full((b,), i, device=device, dtype=torch.long)
            img = self.p_sample(img, t, img_feats, i)

        return img

    @torch.no_grad()
    def p_sample(self, x, t, image_features, t_index):
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)

        # Equation 11 in the paper
        # Use our model (noise predictor)
        model_mean = sqrt_recip_alphas_t * (
            x
            - betas_t
            * self.model(x, t, image_features)
            / sqrt_one_minus_alphas_cumprod_t
        )

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            # Algorithm 2 line 4:
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def ddim_sample(self, image_features, shape, ddim_steps=50, eta=0.0):
        device = self.device
        b = shape[0]

        # Grid of time steps: [T-1, ..., 0] with stride
        # e.g. 1000 steps -> 50 steps: 999, 979, 959 ... ? Or linspace.
        # Standard approach: linspace
        times = (
            torch.linspace(0, self.timesteps - 1, steps=ddim_steps + 1)
            .long()
            .to(device)
        )
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))  # (t, t_prev)

        img = torch.randn(shape, device=device)

        for t, t_prev in time_pairs:
            t_tensor = torch.full((b,), t, device=device, dtype=torch.long)
            # t_prev_tensor = torch.full((b,), t_prev, device=device, dtype=torch.long)

            img = self.p_sample_ddim(img, t_tensor, t_prev, image_features, eta)

        return img

    @torch.no_grad()
    def p_sample_ddim(self, x, t, t_prev_val, image_features, eta):
        # Gather constants
        alpha_cumprod_t = extract(self.alphas_cumprod, t, x.shape)

        # t_prev might be -1? No, lowest is 0. If t_prev < 0 means we are at end.
        if t_prev_val < 0:
            alpha_cumprod_prev = torch.ones_like(alpha_cumprod_t)
        else:
            # We need to construct a tensor for t_prev
            t_prev = torch.full_like(t, t_prev_val)
            alpha_cumprod_prev = extract(self.alphas_cumprod, t_prev, x.shape)

        # Predict noise
        pred_noise = self.model(x, t, image_features)

        # 1. Predict x_0
        # x_0 = (x_t - sqrt(1-alpha_t) * eps) / sqrt(alpha_t)
        sqrt_one_minus_alpha_cumprod_t = torch.sqrt(1.0 - alpha_cumprod_t)
        sqrt_alpha_cumprod_t = torch.sqrt(alpha_cumprod_t)

        pred_x0 = (
            x - sqrt_one_minus_alpha_cumprod_t * pred_noise
        ) / sqrt_alpha_cumprod_t

        # 2. Direction pointing to x_t
        # sigma_t calculation for eta
        # sigma_t = eta * sqrt((1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev))
        # if eta=0, sigma_t = 0 (deterministic)

        sigma_t = 0.0  # Simplify for deterministic DDIM

        dir_xt = torch.sqrt(1.0 - alpha_cumprod_prev - sigma_t**2) * pred_noise

        # 3. x_{t-1}
        x_prev = torch.sqrt(alpha_cumprod_prev) * pred_x0 + dir_xt

        return x_prev


def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
