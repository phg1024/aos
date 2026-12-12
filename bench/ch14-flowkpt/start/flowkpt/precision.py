"""Mixed precision as a config option, replacing the source's hard-coded bf16 autocast.

    fp32   no autocast
    fp16   autocast to float16, with a GradScaler for training (fp16 gradients underflow without one)
    bf16   autocast to bfloat16, no scaler (the source's choice; the campaign GPU has no bf16 tensor cores)
"""

from __future__ import annotations

import torch

from .config import PRECISIONS


def device_type(device) -> str:
    return torch.device(device).type


def autocast(device, precision: str):
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    if precision == "fp32":
        return torch.autocast(device_type=device_type(device), enabled=False)
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device_type(device), dtype=dtype)


def scaler(device, precision: str):
    """A GradScaler for fp16, None otherwise."""
    return torch.amp.GradScaler(device_type(device)) if precision == "fp16" else None
