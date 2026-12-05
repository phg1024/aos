import torch
import torch.nn.functional as F


class FlowMatchingProcess:
    def __init__(self, model, min_t=0.0, max_t=1.0, device="cuda"):
        self.model = model
        self.min_t = min_t
        self.max_t = max_t
        self.device = device

    def get_time_embedding(self, t):
        # Model expects time embedding or time index?
        # DiffusionTransformer expects t as (B,) long for embedding lookup if sin/cos is inside.
        # But wait, DiffusionTransformer inside diffusion.py uses Sinusoidal embeddings based on integer t [0, 1000].
        # Flow Matching relies on continuous t [0, 1].
        # We need to adapt the model to take continuous t, OR we map [0,1] -> [0, 1000].
        # Let's map to [0, 1000] to reuse the exact same model architecture without changes.
        return (t * 1000).long()

    def loss(self, x1, t, image_features):
        """
        Args:
            x1: (B, N, 2) Target data (Keypoints)
            t: (B,) Continuous time [0, 1]
            image_features: (B, C, H, W)
        """
        B, N, _ = x1.shape
        x0 = torch.randn_like(x1)  # Noise

        # Rectified Flow interpolation
        # x_t = t * x_1 + (1 - t) * x_0
        # Wait, standard RF is usually x_t = t * x_1 + (1 - t) * x_0 ?
        # Or x_t = (1 - t) * x_0 + t * x_1?
        # At t=0, it should be x0 (noise). At t=1, it should be x1 (data).
        # So x_t = (1 - t) * x_0 + t * x_1.

        t_view = t.view(B, 1, 1)
        xt = (1 - t_view) * x0 + t_view * x1

        # Target velocity for this path
        # v_t = d/dt ( (1-t)x0 + t*x1 ) = -x0 + x1 = x1 - x0
        vt_target = x1 - x0

        # Predict velocity
        # Model takes (x_t, t_index, context)
        # We map continuous t to integer index for the existing model
        t_idx = self.get_time_embedding(t)

        vt_pred = self.model(xt, t_idx, image_features)

        # MSE Loss
        loss = F.mse_loss(vt_pred, vt_target)
        return loss

    @torch.no_grad()
    def sample(self, image_features, shape, steps=25):
        """
        Euler ODE Solver
        dx/dt = v(x, t)
        """
        device = self.device
        b = shape[0]

        # Start at noise (t=0)
        x = torch.randn(shape, device=device)

        dt = 1.0 / steps
        times = torch.linspace(0, 1.0, steps + 1).to(device)

        for i in range(steps):
            t_curr = times[i]
            # t_next = times[i+1] # Not strictly needed for Euler, just dt

            # Helper to broadcast t
            t_batch = torch.full((b,), t_curr, device=device)
            t_idx = self.get_time_embedding(t_batch)

            # v = model(x, t)
            v_pred = self.model(x, t_idx, image_features)

            # Euler step
            x = x + v_pred * dt

        return x
