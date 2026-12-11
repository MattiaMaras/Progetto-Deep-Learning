"""Likelihood del decoder, log p(x|z) sommata sui pixel, in nat."""
import torch
import torch.nn.functional as F


def log_categorica(logits: torch.Tensor, x_interi: torch.Tensor) -> torch.Tensor:
    """Pixel interi 0..255, 256 logit per pixel: (B, 1, 32, 32, 256), (B, 1, 32, 32) -> (B,)."""
    ce = F.cross_entropy(logits.reshape(-1, 256), x_interi.reshape(-1).long(), reduction="none")
    return -ce.view(x_interi.size(0), -1).sum(1)
