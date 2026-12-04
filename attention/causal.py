"""Decoder-only causal language model (the "tiny GPT" path).

A decoder-only block is the paper's encoder block — self-attention followed by
a position-wise feed-forward, each wrapped in ``LayerNorm(x + Sublayer(x))`` —
stacked under a causal mask, with the same token embedding and output
projection. Causality lives entirely in the attention mask, so this model
reuses :class:`~attention.encoder.EncoderLayer` and
:class:`~attention.encoder.Encoder` rather than duplicating the block: while
both paths are post-norm, the encoder-decoder model and the LLM path cannot
drift apart.

``forward`` returns next-token logits for every position, which is the training
signal for the objective in ``ROADMAP.md`` §2.1 — compare ``logits[:, :-1]``
with ``tokens[:, 1:]``.

Generation decodes through a KV cache (§1.3) by default, so each step advances
one position instead of recomputing the prefix; ``use_cache=False`` selects the
full-prefix recomputation instead, and both produce identical tokens.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerConfig
from .embeddings import PositionalEncoding, RotaryEmbedding, TokenEmbedding
from .encoder import Encoder, EncoderLayer
from .norm import make_norm
from .utils import (
    build_cached_self_attention_mask,
    build_self_attention_mask,
    initialize_modern_weights,
    initialize_weights,
)


class CausalLM(nn.Module):
    """Decoder-only Transformer language model.

    Args:
        config: a :class:`TransformerConfig`; ``d_model`` must be divisible by
            ``n_head``. Dropping cross-attention needs no new configuration, so
            the decoder-only path shares the encoder-decoder config type.

    Example::

        from attention import CausalLM, TransformerConfig

        config = TransformerConfig(vocab_size=10_000, d_model=256, n_head=8,
                                   n_layers=6, d_ff=1024, max_seq_len=256)
        model = CausalLM(config)

        tokens = torch.randint(0, 10_000, (2, 32))
        logits = model(tokens)  # (2, 32, 10_000)

        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, config.vocab_size),
            tokens[:, 1:].reshape(-1),
            ignore_index=config.pad_id,
        )
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = TokenEmbedding(
            config.vocab_size,
            config.d_model,
            scale=(config.pos_encoding != "rope"),
        )
        if config.pos_encoding == "rope":
            self.positional_encoding: PositionalEncoding | None = None
            self.embed_dropout: nn.Dropout | None = nn.Dropout(config.dropout)
            self.rope: RotaryEmbedding | None = RotaryEmbedding(
                config.d_model // config.n_head,
                config.max_seq_len,
                config.rope_theta,
            )
        else:
            self.positional_encoding = PositionalEncoding(
                config.d_model, config.max_seq_len, config.dropout
            )
            self.embed_dropout = None
            self.rope = None

        block = EncoderLayer(
            config.d_model,
            config.n_head,
            config.d_ff,
            config.dropout,
            config.activation,
            norm_type=config.norm_type,
            pre_norm=config.pre_norm,
            n_kv_head=config.n_kv_head,
            use_flash_attn=config.use_flash_attn,
        )
        self.blocks = Encoder(block, config.n_layers)
        self.final_norm: nn.Module | None = (
            make_norm(config.norm_type, config.d_model) if config.pre_norm else None
        )
        self.output_proj = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.pre_norm:
            initialize_modern_weights(self, config.n_layers)
        else:
            initialize_weights(self)

        if config.tie_word_embeddings:
            self.output_proj.weight = self.token_embedding.embedding.weight

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return next-token logits of shape ``(batch, seq, vocab_size)``.

        Every position attends only to itself and earlier positions, so the
        logits at position ``i`` predict ``tokens[:, i + 1]`` without seeing it.

        This is the training path: one pass over the whole sequence, no cache.
        For incremental decoding see :meth:`forward_cached`.
        """
        return self._run(tokens, None, use_cache=False)[0]

    def forward_cached(
        self,
        tokens: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Process ``tokens`` against a KV cache, returning the updated cache.

        Call this once with no cache to *prefill* a prompt, then repeatedly with
        the growing sequence:

        .. code-block:: python

            logits, past = model.forward_cached(prompt)   # prefill
            while not done:
                logits, past = model.forward_cached(sequence, past)
                sequence = torch.cat((sequence, logits[:, -1:].argmax(-1)), dim=1)

        Args:
            tokens: ``(batch, seq)`` holding the **full** sequence so far. With a
                cache, the first ``past_len`` positions are assumed already
                processed and only the trailing positions are recomputed.
                Keeping the whole sequence is what lets padding introduced in
                the prefix still be excluded from the attention keys.
            past_key_values: per-layer ``(k, v)`` from the previous call, each
                ``(batch, n_head, past_len, d_k)``. ``None`` prefills.

        Returns:
            ``(logits, presents)`` for the newly processed positions, where
            ``presents`` holds ``past_len + new_len`` positions per layer.
        """
        return self._run(tokens, past_key_values, use_cache=True)

    def _run(
        self,
        tokens: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None,
        use_cache: bool,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        """Shared body of :meth:`forward` and :meth:`forward_cached`."""
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape (batch, seq)")

        is_causal = False
        if past_key_values is None:
            past_len = 0
            new_tokens = tokens
            # When pad_id < 0 (packed sequences with no padding) and Flash SDPA is enabled,
            # skip materializing the (B, 1, S, S) mask so PyTorch dispatches FlashAttention-2.
            if self.config.use_flash_attn and self.config.pad_id < 0:
                mask = None
                is_causal = True
            else:
                mask = build_self_attention_mask(tokens, self.config.pad_id, causal=True)
        else:
            if len(past_key_values) != len(self.blocks.layers):
                raise ValueError(
                    f"expected {len(self.blocks.layers)} cache entries, "
                    f"got {len(past_key_values)}"
                )
            # K/V are cached per layer and already carry the prefix length.
            past_len = past_key_values[0][0].size(-2)
            if past_len >= tokens.size(-1):
                raise ValueError(
                    f"cache holds {past_len} positions but only "
                    f"{tokens.size(-1)} were given: nothing new to process"
                )
            new_tokens = tokens[:, past_len:]
            mask = build_cached_self_attention_mask(
                tokens, self.config.pad_id, past_len
            )

        hidden = self.token_embedding(new_tokens)
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.rope is not None:
            if self.embed_dropout is not None:
                hidden = self.embed_dropout(hidden)
            rope_cos_sin = self.rope(
                new_tokens.size(1),
                offset=past_len,
                device=hidden.device,
                dtype=hidden.dtype,
            )
        else:
            assert self.positional_encoding is not None
            hidden = self.positional_encoding(hidden, offset=past_len)

        hidden, presents = self.blocks(
            hidden,
            mask,
            past_key_values,
            use_cache,
            rope_cos_sin=rope_cos_sin,
            is_causal=is_causal,
        )
        if self.final_norm is not None:
            hidden = self.final_norm(hidden)
        return self.output_proj(hidden), presents

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        if temperature == 0.0:
            return logits.argmax(dim=-1)
        scaled = logits / temperature
        if top_k is not None:
            k = min(top_k, scaled.size(-1))
            threshold = torch.topk(scaled, k, dim=-1).values[..., -1, None]
            scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1)
            cumprobs = torch.cumsum(probs, dim=-1)
            remove = cumprobs > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            scaled = torch.empty_like(scaled).scatter_(-1, sorted_indices, sorted_logits)
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

    @torch.no_grad()
    def generate(
        self,
        prompt: torch.Tensor,
        eos_id: int | None = None,
        max_new_tokens: int = 64,
        use_cache: bool = True,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Continue ``prompt`` token by token (greedy by default, or sampled).

        The returned tensor has shape ``(batch, prompt_len + generated)`` and
        begins with ``prompt`` unchanged. Once an item emits ``eos_id``, its
        later positions hold :attr:`TransformerConfig.pad_id`, and decoding
        stops early once every item in the batch has emitted EOS.

        Args:
            prompt: Token IDs with shape ``(batch, prompt_len)``, ``prompt_len >= 1``.
            eos_id: Optional token ID that stops an item's decoding.
            max_new_tokens: Maximum number of tokens to append to the prompt.
            use_cache: reuse each layer's K/V across steps.
            temperature: ``0.0`` (default) selects greedy ``argmax``; ``> 0``
                samples from ``softmax(logits / temperature)``.
            top_k: Optional top-k truncation applied when ``temperature > 0``.
            top_p: Optional nucleus (top-p) truncation in ``(0, 1]``.
            seed: Optional RNG seed for reproducible sampling.
        """
        if prompt.ndim != 2:
            raise ValueError("prompt must have shape (batch, prompt_len)")
        if prompt.size(0) == 0:
            raise ValueError("prompt batch must not be empty")
        if prompt.size(1) == 0:
            raise ValueError("prompt must contain at least one token")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if temperature < 0.0:
            raise ValueError("temperature must be non-negative")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be at least 1")
        if top_p is not None and not (0.0 < top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if prompt.size(1) + max_new_tokens > self.config.max_seq_len:
            raise ValueError(
                "requested sequence length exceeds config.max_seq_len "
                f"({prompt.size(1) + max_new_tokens} > {self.config.max_seq_len})"
            )
        if eos_id is not None and not 0 <= eos_id < self.config.vocab_size:
            raise ValueError(
                f"eos_id must be between 0 and {self.config.vocab_size - 1}"
            )

        generator: torch.Generator | None = None
        if seed is not None and temperature > 0.0:
            generator = torch.Generator(device=prompt.device).manual_seed(seed)

        was_training = self.training
        self.eval()
        try:
            generated = prompt
            finished = torch.zeros(prompt.size(0), dtype=torch.bool, device=prompt.device)

            # Prefill: the prompt goes through the model once, leaving a KV cache
            # per layer. Without a cache each step re-runs the full prefix.
            past_key_values = None
            logits = None
            if use_cache:
                logits, past_key_values = self._run(generated, None, use_cache=True)

            for _ in range(max_new_tokens):
                # After the prefill the cache already covers the whole prompt, so
                # the first step reuses those logits. Every later step advances
                # the cache by exactly one position before reading its logits.
                if use_cache and logits is None:
                    logits, past_key_values = self._run(
                        generated, past_key_values, use_cache=True
                    )
                step_logits = logits if use_cache else self.forward(generated)
                next_token = self._sample_next_token(
                    step_logits[:, -1], temperature, top_k, top_p, generator
                )
                logits = None

                if eos_id is not None:
                    fill_id = self.config.pad_id if self.config.pad_id >= 0 else eos_id
                    next_token = torch.where(
                        finished,
                        torch.full_like(next_token, fill_id),
                        next_token,
                    )
                    finished |= next_token.eq(eos_id)

                generated = torch.cat((generated, next_token.unsqueeze(1)), dim=1)
                if eos_id is not None and finished.all():
                    break

            return generated
        finally:
            self.train(was_training)
