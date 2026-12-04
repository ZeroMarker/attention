"""Mask helpers and shared numerics for the model.

All masks are boolean tensors where ``True`` means "attend" and ``False``
means "mask out" (the corresponding logit is set to ``-inf`` before softmax).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_padding_mask(tokens: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Return a ``(batch, seq)`` boolean mask, ``True`` for non-pad tokens."""
    return tokens != pad_id


def make_causal_mask(seq_len: int, device: torch.device | None = None) -> torch.Tensor:
    """Return an ``(seq_len, seq_len)`` lower-triangular boolean mask."""
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
    return mask


def build_self_attention_mask(
    tokens: torch.Tensor,
    pad_id: int,
    causal: bool,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build a ``(batch, 1, seq_q, seq_k)`` mask for a self-attention layer.

    When ``causal`` is True the mask is lower-triangular (a position may only
    attend to itself and earlier positions) and is ANDed with the padding mask.
    Defaults to the device of ``tokens`` so the padding and causal parts
    always live on the same device.
    """
    if device is None:
        device = tokens.device
    seq = tokens.size(-1)
    pad = make_padding_mask(tokens, pad_id)  # (batch, seq)
    pad = pad.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, seq)
    # materialize the (batch, 1, seq, seq) broadcast so every return value is a
    # real contiguous tensor, whichever branch is taken
    mask = pad.expand(-1, -1, seq, seq).to(device).contiguous()
    if causal:
        causal_mask = make_causal_mask(seq, device).unsqueeze(0).unsqueeze(0)
        mask = mask & causal_mask
    return mask

def build_cross_attention_mask(
    src_tokens: torch.Tensor,
    pad_id: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build a ``(batch, 1, 1, src_len)`` mask for encoder-decoder attention."""
    if device is None:
        device = src_tokens.device
    pad = make_padding_mask(src_tokens, pad_id)  # (batch, src_len)
    return pad.unsqueeze(1).unsqueeze(2).to(device)  # (batch, 1, 1, src_len)


def build_cached_self_attention_mask(
    tokens: torch.Tensor,
    pad_id: int,
    past_len: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build the mask for one cached decoding step.

    With a KV cache the query is a single new position while the keys span
    ``past_len`` cached positions plus the new ones, so the returned mask is
    ``(batch, 1, 1, past_len + new_len)`` rather than square. Causality still
    holds because the new positions are the last ones: taking the last rows of
    the lower-triangular mask gives exactly "attend to everything up to and
    including the current position".

    Args:
        tokens: ``(batch, past_len + new_len)`` — the full sequence so far,
            including cached positions, so that padding introduced in the
            prefix is still excluded.
        pad_id: Token ID treated as padding.
        past_len: Number of positions already in the cache.
    """
    if device is None:
        device = tokens.device
    seq_k = tokens.size(-1)
    new_len = seq_k - past_len
    if new_len < 1:
        raise ValueError(
            f"expected at least one new token, got {new_len} for past_len={past_len}"
        )
    if past_len < 0:
        raise ValueError(f"past_len must be non-negative, got {past_len}")
    key_mask = make_padding_mask(tokens, pad_id).unsqueeze(1).unsqueeze(2).to(device)
    causal = make_causal_mask(seq_k, device)[-new_len:]
    return (key_mask & causal.unsqueeze(0).unsqueeze(0)).contiguous()


def apply_mask(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Set masked-out logits to ``-inf`` while leaving valid ones untouched."""
    if mask is None:
        return scores
    # mask broadcasts over the head dimension: (..., seq_q, seq_k)
    return scores.masked_fill(~mask, float("-inf"))


def softmax_attention(scores: torch.Tensor) -> torch.Tensor:
    """Numerically stable softmax over the last (key) dimension.

    A completely masked query has only ``-inf`` scores, for which a regular
    softmax returns ``NaN``.  Treat that row as having zero attention instead;
    this keeps batches containing an all-padding example finite.
    """
    weights = F.softmax(scores, dim=-1)
    return torch.nan_to_num(weights, nan=0.0)


def initialize_weights(module: nn.Module) -> None:
    """Apply the paper's Xavier uniform initialization in place.

    Section 3.4 of "Attention Is All You Need" replaces the framework default
    with Xavier (Glorot) uniform for every parameter matrix, which keeps the
    scale of activations stable across the post-norm residual stream.  PyTorch's
    default for ``nn.Linear`` is Kaiming uniform, whose standard deviation
    differs measurably for these layer shapes, so the default is overridden
    here.  Biases are zeroed and ``LayerNorm`` affine parameters are left at
    their (already correct) defaults of one and zero.
    """
    for submodule in module.modules():
        if isinstance(submodule, (nn.Linear, nn.Embedding)):
            nn.init.xavier_uniform_(submodule.weight)
            if isinstance(submodule, nn.Linear) and submodule.bias is not None:
                nn.init.zeros_(submodule.bias)


def initialize_modern_weights(module: nn.Module, n_layers: int, std: float = 0.02) -> None:
    """Apply GPT-2 / LLaMA-style normal initialization with residual scaling.

    All linear and embedding weights start at ``N(0, std)`` with zero biases;
    residual output projections (``w_o``, ``w_down``, ``linear2``) are scaled
    by ``1 / sqrt(2 * n_layers)`` so residual-stream variance stays O(1) with
    depth.
    """
    resid_std = std / math.sqrt(2.0 * max(1, n_layers))
    for name, submodule in module.named_modules():
        if isinstance(submodule, nn.Linear):
            leaf = name.rsplit(".", 1)[-1]
            s = resid_std if leaf in {"w_o", "w_down", "linear2"} else std
            nn.init.normal_(submodule.weight, mean=0.0, std=s)
            if submodule.bias is not None:
                nn.init.zeros_(submodule.bias)
        elif isinstance(submodule, nn.Embedding):
            nn.init.normal_(submodule.weight, mean=0.0, std=std)
