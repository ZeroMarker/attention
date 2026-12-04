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
from .norm import make_norm


class EncoderLayer(nn.Module):
    """One encoder / decoder-only block: self-attention + feed-forward.

    Defaults to the paper's post-norm layout ``norm(x + Sublayer(x))``.
    Setting ``pre_norm=True`` switches to the modern pre-norm layout
    ``x + Sublayer(norm(x))``, which pairs with ``norm_type="rmsnorm"``.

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
        norm_type: str = "layernorm",
        pre_norm: bool = False,
        n_kv_head: int | None = None,
        use_flash_attn: bool = False,
    ) -> None:
        super().__init__()
        self.pre_norm = pre_norm
        self.self_attn = MultiHeadAttention(
            d_model,
            n_head,
            dropout,
            n_kv_head=n_kv_head,
            use_flash_attn=use_flash_attn,
        )
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout, activation)
        self.norm1 = make_norm(norm_type, d_model)
        self.norm2 = make_norm(norm_type, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run one Transformer block.

        Args:
            x: ``(batch, seq_q, d_model)`` — the new positions only when
                ``past_kv`` is supplied.
            mask: boolean mask broadcastable over ``(seq_q, seq_k)``.
            past_kv: cached ``(k, v)`` for this layer from the previous step.
            use_cache: return the updated ``(k, v)``.
            rope_cos_sin: optional ``(cos, sin)`` tables for RoPE.
            is_causal: pass ``is_causal=True`` to Flash SDPA when ``mask`` is None.

        Returns:
            ``(output, present)``; ``present`` is ``None`` unless ``use_cache``.
        """
        if self.pre_norm:
            h = self.norm1(x)
            attended, _, present = self.self_attn(
                h, h, h, mask, past_kv, use_cache, rope_cos_sin=rope_cos_sin, is_causal=is_causal
            )
            x = x + self.dropout(attended)
            x = x + self.dropout(self.ffn(self.norm2(x)))
            return x, present

        attended, _, present = self.self_attn(
            x, x, x, mask, past_kv, use_cache, rope_cos_sin=rope_cos_sin, is_causal=is_causal
        )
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
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = False,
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
            x, present = layer(
                x, mask, past_kv, use_cache, rope_cos_sin=rope_cos_sin, is_causal=is_causal
            )
            if presents is not None:
                presents.append(present)
        return x, presents
