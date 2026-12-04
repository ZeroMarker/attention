"""Model configuration for the Transformer.

Kept as a single dataclass so every hyperparameter lives in one place and
can be passed to :class:`attention.transformer.Transformer` or
:class:`attention.causal.CausalLM`.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TransformerConfig:
    """Hyperparameters for a Transformer model.

    The default values follow the paper's ``base`` setting
    (d_model=512, 8 heads, 6 layers, d_ff=2048).
    """

    vocab_size: int = 32_000
    d_model: int = 512
    n_head: int = 8
    n_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 512
    activation: str = "relu"
    pad_id: int = 0
    norm_type: str = "layernorm"
    pre_norm: bool = False
    pos_encoding: str = "sinusoidal"
    rope_theta: float = 10_000.0
    n_kv_head: int | None = None
    tie_word_embeddings: bool = False
    use_flash_attn: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if self.activation not in {"relu", "gelu", "swiglu"}:
            raise ValueError(f"unsupported activation: {self.activation}")
        if self.norm_type not in {"layernorm", "rmsnorm"}:
            raise ValueError(f"unsupported norm_type: {self.norm_type}")
        if self.pos_encoding not in {"sinusoidal", "rope"}:
            raise ValueError(f"unsupported pos_encoding: {self.pos_encoding}")
        if self.pos_encoding == "rope" and (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("head dimension (d_model // n_head) must be even for RoPE")
        if self.n_kv_head is not None:
            if self.n_kv_head < 1 or self.n_head % self.n_kv_head != 0:
                raise ValueError("n_kv_head must be positive and divide n_head")

    @property
    def kv_heads(self) -> int:
        """Resolved number of key/value heads (defaults to ``n_head``)."""
        return self.n_head if self.n_kv_head is None else self.n_kv_head

    @classmethod
    def micro(cls, **overrides: object) -> TransformerConfig:
        """Tiny modern decoder-only config for smoke tests and CPU experiments."""
        defaults: dict[str, object] = dict(
            vocab_size=4_096,
            d_model=128,
            n_head=4,
            n_kv_head=2,
            n_layers=4,
            d_ff=384,
            dropout=0.0,
            max_seq_len=256,
            activation="swiglu",
            norm_type="rmsnorm",
            pre_norm=True,
            pos_encoding="rope",
            tie_word_embeddings=True,
            use_flash_attn=True,
        )
        defaults.update(overrides)
        return cls(**defaults)  # type: ignore[arg-type]

    @classmethod
    def stage1(cls, **overrides: object) -> TransformerConfig:
        """~15M modern decoder-only config for Stage 1 ablation & TinyStories runs."""
        defaults: dict[str, object] = dict(
            vocab_size=8_192,
            d_model=384,
            n_head=6,
            n_kv_head=2,
            n_layers=6,
            d_ff=1024,
            dropout=0.0,
            max_seq_len=512,
            activation="swiglu",
            norm_type="rmsnorm",
            pre_norm=True,
            pos_encoding="rope",
            tie_word_embeddings=True,
            use_flash_attn=True,
        )
        defaults.update(overrides)
        return cls(**defaults)  # type: ignore[arg-type]

    @classmethod
    def mini(cls, **overrides: object) -> TransformerConfig:
        """~50M modern decoder-only config for Stage 2 1B-token pretraining."""
        defaults: dict[str, object] = dict(
            vocab_size=16_384,
            d_model=512,
            n_head=8,
            n_kv_head=4,
            n_layers=8,
            d_ff=1408,
            dropout=0.0,
            max_seq_len=1024,
            activation="swiglu",
            norm_type="rmsnorm",
            pre_norm=True,
            pos_encoding="rope",
            tie_word_embeddings=True,
            use_flash_attn=True,
        )
        defaults.update(overrides)
        return cls(**defaults)  # type: ignore[arg-type]

    @classmethod
    def small(cls, **overrides: object) -> TransformerConfig:
        """~125M-class modern decoder-only config suited for single-GPU runs."""
        defaults: dict[str, object] = dict(
            vocab_size=32_000,
            d_model=768,
            n_head=12,
            n_kv_head=4,
            n_layers=12,
            d_ff=2048,
            dropout=0.0,
            max_seq_len=1024,
            activation="swiglu",
            norm_type="rmsnorm",
            pre_norm=True,
            pos_encoding="rope",
            tie_word_embeddings=True,
            use_flash_attn=True,
        )
        defaults.update(overrides)
        return cls(**defaults)  # type: ignore[arg-type]
