# Attention Is All You Need

A readable, from-scratch PyTorch implementation of the Transformer from
[*Attention Is All You Need*](https://arxiv.org/abs/1706.03762)
(Vaswani et al., 2017): the paper's encoder–decoder model **and** the
decoder-only causal language model that the modern LLM path is built on.

> **Status: Phase 1 complete + single-GPU pretraining loop verified through Stage 2 (49.3M on Colab L4).**
> Both model families run training forward passes and batched decoding; `CausalLM`
> supports modern LLM building blocks (Pre-RMSNorm, RoPE, SwiGLU, GQA, weight
> tying, Flash SDPA `is_causal` + native GQA), KV cache, seeded sampling,
> `ByteBPETokenizer` / `tiktoken` offline sharding (`prepare_data.py`), and a
> single-GPU training loop (`train.py` with `bf16`/`fp16` AMP, `torch.compile`,
> `metrics.jsonl`, and multi-segment `--resume`). See [ROADMAP.md](ROADMAP.md).

## Model families

| Class | Family | Typical use |
|---|---|---|
| `Transformer` | encoder–decoder (the paper, T5-style) | seq2seq: translation, summarization |
| `CausalLM` | decoder-only (GPT/LLaMA-style) | next-token prediction; the LLM path |

Both are configured by the same frozen `TransformerConfig`, and they share one
implementation of the post-norm block. A decoder-only block *is* the encoder
block — self-attention plus feed-forward — because causality is carried
entirely by the attention mask, not by the block's parameters. `CausalLM`
therefore reuses `EncoderLayer` and `Encoder` instead of a second,
near-identical layer class that would have to be kept in sync.

## What is implemented

- Scaled dot-product, multi-head, and grouped-query attention (GQA)
- Fixed sinusoidal positional encoding and Rotary Position Embeddings (RoPE)
- Position-wise feed-forward networks with ReLU, GELU, or SwiGLU
- Post-norm (`LayerNorm`) and pre-norm (`RMSNorm`) stacks with optional weight tying
- Automatic source-padding, target-padding, causal, and cross-attention masks
- Batched greedy generation with optional EOS early stopping
- Decoder-only causal language model with greedy continuation
- KV cache: per-layer K/V reuse, so decoding advances one position per step
- From-scratch byte-level BPE tokenizer (`ByteBPETokenizer`) and minimal `train.py` loop
- Xavier uniform initialization (paper §3.4)
- Tests for components, masking, modern LLM blocks, training/resume, generation,
  initialization, and cache equivalence

The implementation intentionally uses explicit PyTorch tensor operations
instead of `torch.nn.Transformer`, making the model useful as a compact
educational reference.

## Architecture

`Transformer` follows the original encoder–decoder architecture:

| Component | Role |
|---|---|
| Scaled dot-product attention | Computes `softmax(QKᵀ / √dₖ)V` |
| Multi-head attention | Runs attention in parallel learned subspaces |
| Position-wise FFN | Applies two linear layers independently at each position |
| Positional encoding | Adds fixed sinusoidal position information |
| Encoder | Repeats self-attention and FFN sublayers |
| Decoder | Repeats causal self-attention, cross-attention, and FFN sublayers |
| Output projection | Maps decoder states to vocabulary logits; no softmax is applied |

Every sublayer uses a residual connection followed by layer normalization,
matching the post-norm layout in the paper.

Weight matrices use **Xavier (Glorot) uniform** initialization as specified in
§3.4 of the paper, and linear biases start at zero — see
`initialize_weights` in `attention.utils`. PyTorch's default is Kaiming
uniform, whose standard deviation is measurably smaller for these layer
shapes; in the post-norm layout that shrinks the residual stream between
layers. `LayerNorm` affine parameters keep their defaults of one and zero.

`CausalLM` drops cross-attention and the source side entirely:

```
tokens → TokenEmbedding → + PositionalEncoding → [EncoderLayer] × n_layers → Linear → logits
             ↑ self-attention runs under a causal mask on every layer
```

Two consequences worth knowing:

- Only the mask (or `is_causal=True` under Flash SDPA when `pad_id < 0`) changes
  for the LLM path, and the model has no source sequence at all — so
  `generate()` takes a prompt instead of a `src`.
- Modern LLM defaults (`Pre-RMSNorm`, `RoPE`, `SwiGLU`, `GQA`, weight tying,
  Flash SDPA) are opt-in via `TransformerConfig` presets (`.micro()`, `.stage1()`,
  `.mini()`, `.small()`), while the base `TransformerConfig()` defaults remain
  faithful to the 2017 paper. The KV cache (§1.3) works with both sinusoidal PE
  and RoPE — see [KV cache](#kv-cache).

## Installation

Python 3.10 or newer is required. The suite is verified on CPython 3.12.3 with
PyTorch 2.13.0 (CPU), and CI runs it on Python 3.10, 3.11, and 3.12.

```bash
git clone https://github.com/ZeroMarker/attention.git
cd attention
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Alternatively, install the package in editable mode with the test dependency:

```bash
pip install -e ".[dev]"
```

Run the test suite from the repository root:

```bash
python -m pytest
```

`pythonpath = ["."]` is set in `pyproject.toml`, so a bare `pytest` also works.

## Quick start

```python
import torch

from attention import Transformer, TransformerConfig

config = TransformerConfig(
    vocab_size=32_000,
    d_model=512,
    n_head=8,
    n_layers=6,
    d_ff=2048,
    dropout=0.1,
    max_seq_len=512,
    pad_id=0,
)
model = Transformer(config)

src_tokens = torch.randint(1, config.vocab_size, (2, 16))
tgt_tokens = torch.randint(1, config.vocab_size, (2, 12))

# Shape: (batch, target_length, vocab_size). Values are raw logits.
logits = model(src_tokens, tgt_tokens)

# The encoder and decoder can also be called independently.
memory = model.encode(src_tokens)           # (2, 16, 512)
decoded = model.decode(tgt_tokens, memory)  # (2, 12, 512)
```

The decoder applies a causal mask automatically. Tokens equal to `pad_id` are
excluded as attention keys in source and target padding masks.

## Training inputs

`Transformer.forward(src, tgt)` returns logits for each token in `tgt`. For
teacher-forced next-token training, pass a right-shifted target to the decoder
and compare its logits with the unshifted labels:

```python
import torch.nn.functional as F

# full_target starts with BOS and ends with EOS/padding
decoder_input = full_target[:, :-1]
labels = full_target[:, 1:]

logits = model(src_tokens, decoder_input)
loss = F.cross_entropy(
    logits.reshape(-1, config.vocab_size),
    labels.reshape(-1),
    ignore_index=config.pad_id,
)
```

For end-to-end single-GPU / CPU pretraining of `CausalLM` (decoupled AdamW,
cosine LR + warmup, `--lr-max-steps` multi-segment `--resume`, `bf16`/`fp16`
AMP, Flash SDPA, `torch.compile`, and `metrics.jsonl`), see `prepare_data.py`
and `train.py`:

```bash
# 1. Offline tokenization to int32 memmap shards (built-in BPE or tiktoken)
python prepare_data.py --input corpus.txt --out-dir data/shards --backend tiktoken

# 2. Pretrain with FlashAttention is_causal fast path (pad_id=-100)
python train.py --data-dir data/shards --preset mini --flash-attn --compile \
  --steps 1000 --lr-max-steps 5000 --batch-size 16 --grad-accum 4 --seq-len 1024 \
  --save-dir runs/mini

# 3. Resume seamlessly across segments with monotonic cosine decay
python train.py --data-dir data/shards --resume runs/mini/checkpoint.pt \
  --flash-attn --compile --steps 2000 --lr-max-steps 5000 --save-dir runs/mini
```

The decoder-only path uses the same next-token objective over a single sequence —
see [Decoder-only causal LM](#decoder-only-causal-lm).

## Greedy generation

```python
model.eval()
generated = model.generate(
    src_tokens,
    bos_id=1,
    eos_id=2,
    max_new_tokens=64,
)
```

`generate()`:

- encodes the source once, then selects `argmax` at each decoder step;
- returns shape `(batch, generated_length)` including the initial BOS token;
- stops early when every sequence emits `eos_id`, when one is supplied;
- pads positions after EOS with `config.pad_id` while other batch items finish;
- runs without gradient tracking and restores the model's previous train/eval
  mode afterward; and
- requires `max_new_tokens + 1 <= config.max_seq_len`.

For the encoder–decoder model, generation recomputes decoder attention over the
full generated prefix at each step. The decoder-only `CausalLM` decodes through
a KV cache instead — see [KV cache](#kv-cache). Alternative decoding
strategies are planned for both.

## Decoder-only causal LM

`CausalLM` is the LLM path (the "tiny GPT" of `ROADMAP.md` §1.1): the same
modules minus cross-attention, with a causal mask on self-attention everywhere.
It reuses the post-norm encoder block — a decoder-only block is self-attention
plus feed-forward, and causality is carried entirely by the mask — so the two
paths cannot drift apart.

```python
import torch
import torch.nn.functional as F

from attention import CausalLM, TransformerConfig

config = TransformerConfig(
    vocab_size=10_000,
    d_model=256,
    n_head=8,
    n_layers=6,
    d_ff=1024,
    max_seq_len=256,
    pad_id=0,
)
model = CausalLM(config)

tokens = torch.randint(0, config.vocab_size, (4, 64))
logits = model(tokens)  # (4, 64, 10000): next-token logits per position

# Teacher-forced next-token objective.
loss = F.cross_entropy(
    logits[:, :-1].reshape(-1, config.vocab_size),
    tokens[:, 1:].reshape(-1),
    ignore_index=config.pad_id,
)
```

`generate(prompt, eos_id=None, max_new_tokens=64)` greedily continues a prompt,
returning `(batch, prompt_len + generated)` with the prompt preserved verbatim.
It mirrors the encoder–decoder generation contract: early stop once every item
emits `eos_id`, `pad_id` filler for finished items, no gradient tracking, and
the previous train/eval mode restored afterward. It requires
`prompt_len + max_new_tokens <= config.max_seq_len`.

## KV cache

`generate` decodes through a per-layer K/V cache by default. The prompt goes
through the model once (the *prefill*); every later step projects only the new
token and appends to the cache, so decoding costs O(T·S) instead of O(T·S²):

```python
model.eval()
generated = model.generate(prompt, max_new_tokens=64)             # cached
same      = model.generate(prompt, max_new_tokens=64, use_cache=False)  # reference
assert torch.equal(generated, same)
```

`use_cache=False` keeps the full-prefix recomputation. It is a pure
optimization — both paths return identical tokens, which the test suite
asserts, including on the EOS/pad path.

For manual incremental decoding, `forward_cached` returns the cache to feed
back into the next call:

```python
logits, past = model.forward_cached(prompt)          # prefill, all positions
logits, past = model.forward_cached(sequence, past)  # later positions only
next_token = logits[:, -1].argmax(dim=-1)
```

Two things are easy to get wrong, and both are pinned by tests:

- **Absolute positions.** A cached step feeds one new position, so
  `PositionalEncoding` takes an `offset` and must place that token at its true
  absolute position rather than at zero.
- **Padding in the prefix.** The cache stores K/V, not which keys were padding,
  so `forward_cached` takes the **full** sequence and lets
  `build_cached_self_attention_mask` exclude padded keys — including padding
  appended after an item emitted EOS.

`CausalLM.forward` is unchanged and still returns logits alone, so the training
path and `model(tokens)` are untouched.

The encoder–decoder `Transformer.generate` still recomputes the full target
prefix each step; see [Notes on §1.3](ROADMAP.md#notes-on-13).

## Configuration

`TransformerConfig` is an immutable dataclass with the following defaults:

| Field | Default | Meaning |
|---|---:|---|
| `vocab_size` | `32000` | Number of token IDs |
| `d_model` | `512` | Embedding and hidden-state width |
| `n_head` | `8` | Number of attention heads |
| `n_layers` | `6` | Number of layers in each stack |
| `d_ff` | `2048` | Feed-forward hidden width |
| `dropout` | `0.1` | Dropout probability |
| `max_seq_len` | `512` | Maximum source or target length |
| `activation` | `"relu"` | FFN activation: `"relu"`, `"gelu"`, or `"swiglu"` |
| `pad_id` | `0` | Token ID treated as padding (use `-100` for packed pretraining to unlock Flash SDPA `is_causal=True`) |
| `norm_type` | `"layernorm"` | Normalization layer: `"layernorm"` or `"rmsnorm"` |
| `pre_norm` | `False` | Use Pre-Norm + final norm instead of 2017 Post-Norm |
| `pos_encoding` | `"sinusoidal"` | Positional encoding: `"sinusoidal"` or `"rope"` |
| `rope_theta` | `10000.0` | RoPE base frequency |
| `n_kv_head` | `None` | Key/value heads for GQA (defaults to `n_head`) |
| `tie_word_embeddings` | `False` | Share token embedding and output projection weights |
| `use_flash_attn` | `False` | Use PyTorch `F.scaled_dot_product_attention` (with native `enable_gqa` and `is_causal` fast path) |

Modern decoder-only presets are provided as classmethods: `TransformerConfig.micro()`
(~1M), `.stage1()` (~10–15M), `.mini()` (~32–50M), and `.small()` (~125M).

`d_model` must be divisible by `n_head`. The defaults match the main dimensions
of the paper's base model; all fields can be overridden directly.

For `CausalLM`, `max_seq_len` is the total context — prompt plus generation —
and `pad_id` positions are excluded as attention keys, so a padded prompt is
safe to feed in.

## Mask convention

Masks are boolean tensors where `True` means “attend” and `False` means
“masked out.” Helper functions in `attention.utils` produce:

| Helper | Shape |
|---|---|
| `make_padding_mask(tokens, pad_id)` | `(batch, sequence)` |
| `make_causal_mask(seq_len)` | `(sequence, sequence)` |
| `build_self_attention_mask(...)` | `(batch, 1, query, key)` |
| `build_cached_self_attention_mask(...)` | `(batch, 1, new, past + new)` |
| `build_cross_attention_mask(...)` | `(batch, 1, 1, source_length)` |

`build_cached_self_attention_mask` is the one cached decoding steps use: the
query is the new position while the keys span the cached prefix, so the mask is
one row deep rather than square. Causality still holds because the new positions
are the last ones.

The `build_*` helpers default to the device of the token tensor, so padding and
causal parts always agree, and return a contiguous tensor on either branch. The
same module holds the attention numerics: `apply_mask` writes `-inf` into masked
logits, and `softmax_attention` runs a numerically stable softmax that maps an
all-masked query row to zero weights instead of `NaN`, keeping batches with an
all-padding example finite. It also holds `initialize_weights`, the paper's
Xavier uniform initialization.

## Repository layout

```text
.
├── attention/
│   ├── __init__.py        # public exports
│   ├── attention.py       # scaled dot-product / MHA / GQA / Flash SDPA, KV cache
│   ├── causal.py          # decoder-only CausalLM, KV-cached & sampled generation
│   ├── config.py          # TransformerConfig and micro/stage1/mini/small presets
│   ├── decoder.py         # decoder layer and stack
│   ├── embeddings.py      # token embedding, sinusoidal PE, and RoPE
│   ├── encoder.py         # self-attention + FFN block and stack (both families)
│   ├── feedforward.py     # position-wise FFN (ReLU, GELU, SwiGLU)
│   ├── norm.py            # LayerNorm / RMSNorm
│   ├── tokenizer.py       # from-scratch ByteBPETokenizer
│   ├── transformer.py     # encoder–decoder model and greedy generation
│   └── utils.py           # mask helpers, attention numerics, initialization
├── docs/
│   ├── architecture-and-design.md # architecture decisions, trade-offs & benchmarks
│   ├── colab-l4-training-plan.md  # staged T4/L4 training plan, peak hours & logs
│   └── transformer-evolution.md   # Transformer architecture evolution & papers
├── tests/                 # 91 unit tests covering all modules and training loop
│   ├── test_attention.py
│   ├── test_causal.py
│   ├── test_embeddings.py
│   ├── test_init.py
│   ├── test_masks.py
│   ├── test_modern.py
│   ├── test_training.py
│   └── test_transformer.py
├── prepare_data.py        # offline BPE / tiktoken -> int32 memmap shard builder
├── train.py               # single-GPU / CPU pretraining loop with resume & metrics
├── .github/workflows/     # CI: test matrix on Python 3.10–3.12
├── pyproject.toml         # packaging and pytest configuration
├── ROADMAP.md             # longer-term development plan
└── requirements.txt
```

## Roadmap

- [x] Core encoder–decoder Transformer
- [x] Decoder-only causal LM with greedy continuation
- [x] Automatic attention masks
- [x] Batched greedy decoding
- [x] Component and end-to-end tests
- [x] Xavier initialization (paper §3.4)
- [x] KV cache for incremental decoding
- [x] Modern LLM building blocks (RMSNorm, RoPE, SwiGLU, GQA, weight tying)
- [x] Byte-level BPE tokenizer (`ByteBPETokenizer`) and offline sharding (`prepare_data.py`)
- [x] Minimal single-GPU / CPU training loop (`train.py` with Flash SDPA, `--compile`, `--data-dir`, `--arch classic|modern`)
- [x] Seeded sampling decoding (`temperature`, `top_k`, `top_p`)
- [ ] Beam search and streaming decoding

See [ROADMAP.md](ROADMAP.md) for the full model-development, training,
evaluation, and deployment plan,
[docs/architecture-and-design.md](docs/architecture-and-design.md) for a
detailed breakdown of the architecture and technical choices,
[docs/transformer-evolution.md](docs/transformer-evolution.md) for a curated
overview of Transformer architecture evolution and landmark papers mapped to
this repository, and
[docs/colab-l4-training-plan.md](docs/colab-l4-training-plan.md) for the
staged Colab L4 training plan and CU budget.

## License

[MIT](LICENSE) © 2026 Mark Chen
