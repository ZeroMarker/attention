"""Token embeddings and sinusoidal positional encoding."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Learned token embedding, optionally scaled by ``sqrt(d_model)`` per the 2017 paper.

    The scaling keeps the magnitude of the embeddings comparable to additive
    sinusoidal positional encodings. Modern RoPE + Pre-RMSNorm stacks pass
    ``scale=False``.
    """

    def __init__(self, vocab_size: int, d_model: int, scale: bool = True) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model
        self.scale = scale

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        out = self.embedding(tokens)
        return out * math.sqrt(self.d_model) if self.scale else out


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (not learned).

    ``PE(pos, 2i)     = sin(pos / 10000^(2i/d_model))``
    ``PE(pos, 2i + 1) = cos(pos / 10000^(2i/d_model))``

    Stored as a non-persistent buffer so the model can ship without it being
    considered a learnable parameter.
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        positions = torch.arange(max_len).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10_000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Add positional encoding to ``x`` of shape ``(batch, seq, d_model)``.

        Args:
            x: the positions to encode.
            offset: absolute index of ``x[:, 0]`` within the full sequence.
                Incremental decoding feeds one new position at a time and must
                place it at its true absolute position, not at zero.
        """
        seq_len = x.size(1)
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        end = offset + seq_len
        if end > self.pe.size(1):
            raise ValueError(
                f"sequence length {end} (offset {offset} + {seq_len}) "
                f"exceeds max_len {self.pe.size(1)}"
            )
        x = x + self.pe[:, offset:end].to(x.device)
        return self.dropout(x)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key head tensors.

    Args:
        q: ``(batch, n_head, seq, head_dim)``.
        k: ``(batch, n_kv_head, seq, head_dim)``.
        cos, sin: ``(1, 1, seq, head_dim)`` broadcastable over batch and heads.
    """
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embedding (RoPE, Su et al., 2021).

    Stores ``cos`` and ``sin`` tables as non-persistent buffers up to
    ``max_len`` and slices them by ``[offset : offset + seq_len]`` so
    incremental KV-cache decoding places each new token at its true absolute
    position.
    """

    def __init__(
        self,
        head_dim: int,
        max_len: int = 512,
        theta: float = 10_000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.max_len = max_len
        self.theta = theta

        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (max_len, head_dim // 2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (max_len, head_dim)

        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(
        self,
        seq_len: int,
        offset: int = 0,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        end = offset + seq_len
        if end > self.cos_cached.size(2):
            raise ValueError(
                f"sequence length {end} (offset {offset} + {seq_len}) "
                f"exceeds max_len {self.cos_cached.size(2)}"
            )
        cos = self.cos_cached[:, :, offset:end, :]
        sin = self.sin_cached[:, :, offset:end, :]
        if device is not None or dtype is not None:
            cos = cos.to(device=device, dtype=dtype)
            sin = sin.to(device=device, dtype=dtype)
        return cos, sin
