"""Normalization layers for Transformer blocks.

Supports the original paper's :class:`torch.nn.LayerNorm` as well as
:class:`RMSNorm` (Zhang & Sennrich, 2019), which drops mean centering and
the additive bias for faster, equally stable modern LLM stacks.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    ``RMSNorm(x) = (x / sqrt(mean(x^2) + eps)) * weight``
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms).to(orig_dtype) * self.weight


def make_norm(norm_type: str, d_model: int) -> nn.Module:
    """Construct a normalization module from ``norm_type``."""
    if norm_type == "layernorm":
        return nn.LayerNorm(d_model)
    if norm_type == "rmsnorm":
        return RMSNorm(d_model)
    raise ValueError(f"unsupported norm_type: {norm_type}")
