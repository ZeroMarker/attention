"""Attention primitives: scaled dot-product attention and multi-head attention.

Implements the core equations from "Attention Is All You Need":
``Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embeddings import apply_rotary_pos_emb
from .utils import apply_mask, softmax_attention


def _probe_sdpa_enable_gqa() -> bool:
    try:
        t = torch.empty(1, 1, 1, 2)
        F.scaled_dot_product_attention(t, t, t, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_HAS_ENABLE_GQA = _probe_sdpa_enable_gqa()


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute attention over ``(..., seq_q, d_k)`` queries.

    Args:
        q: ``(..., seq_q, d_k)``.
        k: ``(..., seq_k, d_k)``.
        v: ``(..., seq_k, d_v)``.
        mask: optional boolean mask, ``True`` = attend, broadcastable over keys.
        dropout: optional module applied to the attention weights.

    Returns:
        ``(output, weights)`` where ``output`` is ``(..., seq_q, d_v)`` and
        ``weights`` is the post-softmax ``(..., seq_q, seq_k)`` distribution
        (before dropout).
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    scores = apply_mask(scores, mask)
    weights = softmax_attention(scores)
    probs = weights
    if dropout is not None:
        probs = dropout(probs)
    output = torch.matmul(probs, v)
    return output, weights


class MultiHeadAttention(nn.Module):
    """Multi-head attention with a single final projection.

    The input is linearly projected into ``n_head`` separate query/key/value
    spaces, attention runs per head, and the concatenated heads are projected
    back to ``d_model``.

    Passing ``past_kv`` together with ``use_cache`` reuses the key/value states
    computed by earlier steps, so incremental decoding only projects the new
    position instead of re-running the whole prefix. The cached tensors are
    returned un-projected-by-``w_o``: they are the per-head ``k``/``v`` used for
    attention, shaped ``(batch, n_head, seq, d_k)``.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        dropout: float = 0.1,
        n_kv_head: int | None = None,
        use_flash_attn: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.d_model = d_model
        self.n_head = n_head
        self.n_kv_head = n_head if n_kv_head is None else n_kv_head
        if self.n_kv_head < 1 or n_head % self.n_kv_head != 0:
            raise ValueError("n_kv_head must be positive and divide n_head")
        self.n_rep = n_head // self.n_kv_head
        self.d_k = d_model // n_head
        self.dropout_p = dropout
        self.use_flash_attn = use_flash_attn

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, self.n_kv_head * self.d_k)
        self.w_v = nn.Linear(d_model, self.n_kv_head * self.d_k)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def _project_heads(self, x: torch.Tensor, n_heads: int) -> torch.Tensor:
        batch, seq, _ = x.size()
        return (
            x.view(batch, seq, n_heads, self.d_k)
            .transpose(1, 2)  # (batch, n_heads, seq, d_k)
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run multi-head (or grouped-query) attention.

        Args:
            query: ``(batch, seq_q, d_model)``.
            key/value: default to ``query`` for self-attention.
            mask: optional boolean mask, broadcastable over ``(seq_q, seq_k)``.
            past_kv: optional ``(k, v)`` from a previous step, each
                ``(batch, n_kv_head, past_len, d_k)``. Concatenated onto the newly
                projected keys and values so each step attends over the whole
                prefix without recomputing it. Self-attention only; cross
                attention has nothing to reuse.
            use_cache: return the concatenated ``(k, v)`` for the next step.
            rope_cos_sin: optional ``(cos, sin)`` rotary tables for the new
                query/key positions, applied before KV cache concatenation.

        Returns:
            ``(output, attention_weights, present)`` where ``output`` is
            ``(batch, seq_q, d_model)``, ``attention_weights`` is
            ``(batch, n_head, seq_q, seq_k)``, and ``present`` is the updated
            ``(k, v)`` of shape ``(batch, n_kv_head, seq_k, d_k)`` when
            ``use_cache`` is True and ``None`` otherwise.
        """
        if key is None:
            key = query
        if value is None:
            value = query

        q = self._project_heads(self.w_q(query), self.n_head)
        k = self._project_heads(self.w_k(key), self.n_kv_head)
        v = self._project_heads(self.w_v(value), self.n_kv_head)

        if rope_cos_sin is not None:
            cos, sin = rope_cos_sin
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)

        present = (k, v) if use_cache else None

        if self.use_flash_attn:
            use_native_gqa = self.n_rep > 1 and _SDPA_HAS_ENABLE_GQA
            if use_native_gqa:
                k_attn, v_attn = k, v
            elif self.n_rep > 1:
                k_attn = k.repeat_interleave(self.n_rep, dim=1)
                v_attn = v.repeat_interleave(self.n_rep, dim=1)
            else:
                k_attn, v_attn = k, v

            sdpa_kwargs: dict[str, object] = dict(
                attn_mask=None if (is_causal and mask is None) else mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=is_causal and mask is None,
            )
            if use_native_gqa:
                sdpa_kwargs["enable_gqa"] = True
            attended = F.scaled_dot_product_attention(q, k_attn, v_attn, **sdpa_kwargs)
            weights: torch.Tensor | None = None
        else:
            if self.n_rep > 1:
                k_attn = k.repeat_interleave(self.n_rep, dim=1)
                v_attn = v.repeat_interleave(self.n_rep, dim=1)
            else:
                k_attn, v_attn = k, v
            attended, weights = scaled_dot_product_attention(
                q, k_attn, v_attn, mask, self.dropout
            )

        batch, _, seq, _ = attended.size()
        attended = (
            attended.transpose(1, 2)
            .contiguous()
            .view(batch, seq, self.d_model)
        )
        return self.w_o(attended), weights, present
