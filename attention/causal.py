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

from .config import TransformerConfig
from .embeddings import PositionalEncoding, TokenEmbedding
from .encoder import Encoder, EncoderLayer
from .utils import (
    build_cached_self_attention_mask,
    build_self_attention_mask,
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

        self.token_embedding = TokenEmbedding(config.vocab_size, config.d_model)
        self.positional_encoding = PositionalEncoding(
            config.d_model, config.max_seq_len, config.dropout
        )
        block = EncoderLayer(
            config.d_model, config.n_head, config.d_ff, config.dropout, config.activation
        )
        self.blocks = Encoder(block, config.n_layers)
        self.output_proj = nn.Linear(config.d_model, config.vocab_size, bias=False)

        initialize_weights(self)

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

        if past_key_values is None:
            past_len = 0
            new_tokens = tokens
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

        hidden = self.positional_encoding(
            self.token_embedding(new_tokens), offset=past_len
        )
        hidden, presents = self.blocks(hidden, mask, past_key_values, use_cache)
        return self.output_proj(hidden), presents

    @torch.no_grad()
    def generate(
        self,
        prompt: torch.Tensor,
        eos_id: int | None = None,
        max_new_tokens: int = 64,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Greedily continue ``prompt`` token by token.

        The returned tensor has shape ``(batch, prompt_len + generated)`` and
        begins with ``prompt`` unchanged. Once an item emits ``eos_id``, its
        later positions hold :attr:`TransformerConfig.pad_id`, and decoding
        stops early once every item in the batch has emitted EOS.

        Args:
            prompt: Token IDs with shape ``(batch, prompt_len)``, ``prompt_len >= 1``.
            eos_id: Optional token ID that stops an item's decoding.
            max_new_tokens: Maximum number of tokens to append to the prompt.
            use_cache: reuse each layer's K/V across steps, so every step
                processes one new position instead of re-running the whole
                prefix. This is the default and yields identical tokens; pass
                ``False`` to fall back to the full-prefix recomputation (slower,
                but the reference path the cache is tested against).
        """
        if prompt.ndim != 2:
            raise ValueError("prompt must have shape (batch, prompt_len)")
        if prompt.size(0) == 0:
            raise ValueError("prompt batch must not be empty")
        if prompt.size(1) == 0:
            raise ValueError("prompt must contain at least one token")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if prompt.size(1) + max_new_tokens > self.config.max_seq_len:
            raise ValueError(
                "requested sequence length exceeds config.max_seq_len "
                f"({prompt.size(1) + max_new_tokens} > {self.config.max_seq_len})"
            )
        if eos_id is not None and not 0 <= eos_id < self.config.vocab_size:
            raise ValueError(
                f"eos_id must be between 0 and {self.config.vocab_size - 1}"
            )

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
                next_token = step_logits[:, -1].argmax(dim=-1)
                logits = None

                if eos_id is not None:
                    next_token = torch.where(
                        finished,
                        torch.full_like(next_token, self.config.pad_id),
                        next_token,
                    )
                    finished |= next_token.eq(eos_id)

                generated = torch.cat((generated, next_token.unsqueeze(1)), dim=1)
                if eos_id is not None and finished.all():
                    break

            return generated
        finally:
            self.train(was_training)
