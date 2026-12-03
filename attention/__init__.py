"""A from-scratch Transformer, following "Attention Is All You Need"."""
from __future__ import annotations

from .attention import MultiHeadAttention, scaled_dot_product_attention
from .causal import CausalLM
from .config import TransformerConfig
from .decoder import Decoder, DecoderLayer
from .embeddings import (
    PositionalEncoding,
    RotaryEmbedding,
    TokenEmbedding,
    apply_rotary_pos_emb,
)
from .encoder import Encoder, EncoderLayer
from .feedforward import PositionwiseFeedForward
from .norm import RMSNorm
from .tokenizer import ByteBPETokenizer
from .transformer import Transformer

__all__ = [
    "ByteBPETokenizer",
    "CausalLM",
    "Decoder",
    "DecoderLayer",
    "Encoder",
    "EncoderLayer",
    "MultiHeadAttention",
    "PositionalEncoding",
    "PositionwiseFeedForward",
    "RMSNorm",
    "RotaryEmbedding",
    "TokenEmbedding",
    "Transformer",
    "TransformerConfig",
    "apply_rotary_pos_emb",
    "scaled_dot_product_attention",
]
