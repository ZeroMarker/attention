"""Encoder stack: a chain of identical encoder layers with residual
connections and post layer norm, as described in the paper.

The decoder-only path reuses this block and stack, since a decoder-only layer
is exactly an encoder layer once causality is carried by the mask.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .feedforward import PositionwiseFeedForward


class EncoderLayer(nn.Module):
    """One encoder layer: self-attention + feed-forward, each wrapped in
    ``LayerNorm(x + Sublayer(x))`` (post-norm).

    Shared by both model families. :meth:`forward` returns
    ``(output, present)``, where ``present`` is the layer's KV cache and is
    ``None`` unless ``use_cache`` is set.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_head, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout, activation)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run one post-norm block.

        Args:
            x: ``(batch, seq_q, d_model)`` — the new positions only when
                ``past_kv`` is supplied.
            mask: boolean mask broadcastable over ``(seq_q, seq_k)``.
            past_kv: cached ``(k, v)`` for this layer from the previous step.
            use_cache: return the updated ``(k, v)``.

        Returns:
            ``(output, present)``; ``present`` is ``None`` unless ``use_cache``.
        """
        attended, _, present = self.self_attn(x, x, x, mask, past_kv, use_cache)
        x = self.norm1(x + self.dropout(attended))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x, present


class Encoder(nn.Module):
    """Stack of ``n_layers`` encoder layers applied to a sequence.

    Serves both model families: the encoder–decoder source side, and the
    decoder-only causal stack.
    """

    def __init__(self, layer: EncoderLayer, n_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        """Run the stack, optionally threading per-layer KV caches.

        ``past_key_values`` must have one ``(k, v)`` entry per layer, in the
        same order as :attr:`layers`. Returns ``(output, presents)``, where
        ``presents`` is ``None`` unless ``use_cache`` is True.
        """
        if past_key_values is not None and len(past_key_values) != len(self.layers):
            raise ValueError(
                f"expected {len(self.layers)} cache entries, got {len(past_key_values)}"
            )

        presents: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for index, layer in enumerate(self.layers):
            past_kv = past_key_values[index] if past_key_values is not None else None
            x, present = layer(x, mask, past_kv, use_cache)
            if presents is not None:
                presents.append(present)
        return x, presents
