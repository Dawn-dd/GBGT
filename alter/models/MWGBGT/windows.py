"""Per-window graph operations; no dataset loading or dataset splitting."""
import numpy as np
import torch


def window_bounds(length, ratio=.5, count=3):
    if not 0 < ratio <= 1 or count < 1:
        raise ValueError("Invalid window ratio/count")
    width = int(length * ratio)
    if width < 8:
        raise ValueError("Window has fewer than 8 time points")
    starts = np.floor(np.linspace(0, length-width, count)).astype(int)
    if len(set(starts)) != count:
        raise ValueError("Duplicate windows; reduce count or window length")
    return [(int(s), int(s+width)) for s in starts]


def pearson(x):
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite window; check data quality before training")
    centered = x - x.mean(-1, keepdim=True)
    if (centered.square().mean(-1).sqrt() < 1e-6).any():
        raise ValueError("Constant ROI inside a window; use quality-controlled time series")
    normalized = centered / centered.norm(dim=-1, keepdim=True)
    a = (normalized @ normalized.transpose(-1, -2)).clamp(-1, 1)
    eye = torch.eye(x.shape[-2], device=x.device, dtype=x.dtype)
    return a * (1-eye) + eye


def masked_pearson(x):
    """Undefined correlations are zero placeholders accompanied by a validity mask."""
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite time series; constant-ROI masking does not repair NaN/Inf")
    centered = x - x.mean(-1, keepdim=True)
    valid = centered.square().mean(-1).sqrt() >= 1e-6
    normalized = centered / centered.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    normalized = normalized * valid.unsqueeze(-1)
    corr = (normalized @ normalized.transpose(-1, -2)).clamp(-1, 1)
    eye = torch.eye(x.shape[-2], device=x.device, dtype=x.dtype)
    return corr * (1-eye) + torch.diag_embed(valid.to(x.dtype)), valid
