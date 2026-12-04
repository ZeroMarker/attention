# LLM Development · Training · Deployment Roadmap

A phased plan for turning the current Transformer package (`./attention`) into
a trained and deployed LLM. Each phase lists concrete milestones, the repo work
it implies, and an exit criterion.

> Current state: **Phase 1 (§1.1–§1.6) complete + Phase 2 single-GPU pipeline verified through Stage 3 (114.1M `small` on Colab L4, 39% steady MFU)** —
> encoder–decoder Transformer plus decoder-only `CausalLM` with modern blocks
> (Pre-RMSNorm, RoPE, SwiGLU, GQA, weight tying, Flash SDPA `is_causal` + native
> GQA, residual-scaled modern init, config presets), KV cache, seeded sampling,
> `ByteBPETokenizer` + `tiktoken` offline `int32 memmap` sharding
> (`prepare_data.py`), and `train.py` (decoupled AdamW, cosine LR + warmup +
> `--lr-max-steps`, grad clip/accum, CUDA `bf16`/`fp16` AMP, `torch.compile`,
> `metrics.jsonl`, checkpoint resume; 92 unit tests passing). Distributed
> training (DDP/FSDP), full multi-billion-token Chinchilla runs, evaluation
> suites, and serving remain.

---

## Decision point: model family

The repo's original model is **encoder–decoder** (Vaswani et al., 2017). Most
modern LLMs (GPT, LLaMA, Mistral) are **decoder-only causal LMs** that do
next-token prediction.

**Track chosen: decoder-only**, implemented as `attention.CausalLM` (§1.1). The
encoder–decoder model stays in the repo as the seq2seq (T5-style) reference and
is not on the LLM path.

The original plan for §1.1 was to drop `cross_attn` from `DecoderLayer`. That
was unnecessary: a decoder-only block is *exactly* the encoder block —
self-attention plus feed-forward — because causality comes from the attention
mask, not the block's parameters. `CausalLM` therefore reuses `EncoderLayer`,
which keeps one tested post-norm block serving both paths instead of a second
near-identical `DecoderLayer` variant. It also reuses `Encoder` as the stack.

The milestones below assume **decoder-only**.

---

## Phase 1 — Model development

Goal: a scaffold that *trains stably* and generates text.

| # | Milestone | Details | Done when |
|---|---|---|---|
| 1.1 ✅ | Causal LM wrapper | `attention/causal.py`: decoder-only stack (reuses the post-norm encoder block — a decoder-only block *is* self-attention + FFN, with causality carried entirely by the mask, so both paths share one implementation), causal mask on every self-attention layer, `forward(tokens) -> logits (B, S, V)`; `generate(prompt, eos_id, max_new_tokens)` mirrors the encoder-decoder greedy API | Done — see [Notes on §1.1](#notes-on-11) |
| 1.2 ✅ | Modern building blocks | `RMSNorm`, **RoPE**, **SwiGLU**, **GQA** (`n_kv_head`), and `pre_norm` + `final_norm` (all opt-in via `TransformerConfig`) | Verified on TinyStories T4 ablation: `modern` reaches best `val_ppl 10.56` vs `classic 11.95` at equal 19.7M-token budget (see `docs/colab-l4-training-plan.md`) |
| 1.3 ✅ | KV cache | Cache K/V per layer across decode steps; `generate()` streams one token at a time | Done — see [Notes on §1.3](#notes-on-13) |
| 1.4 ✅ | Tokenizer | From-scratch byte-level BPE tokenizer (`attention/tokenizer.py`, `ByteBPETokenizer`) with `<pad>/<bos>/<eos>` and JSON save/load | Round-trip `decode(encode(x)) == x` verified on Unicode text |
| 1.5 ✅ | Weight tying | Share input embedding and output head (`tie_word_embeddings=True`) | Params drop by `vocab × d_model`; verified in `tests/test_modern.py` |
| 1.6 ✅ | Config scaling | `attention/config.py`: `norm_type`, `pre_norm`, `pos_encoding`, `rope_theta`, `n_kv_head`, `tie_word_embeddings`, plus `.micro()` / `.small()` presets | Presets and validation covered by tests |

Exit criterion: a micro causal LM trains on a small corpus and yields
decreasing loss + fluent-ish samples. Encoder–decoder code stays usable but
is not on the LLM path.

### Notes on §1.1

> **Provenance of the numbers below.** Both loss traces in this section were
> recorded under PyTorch's default Kaiming-uniform initialization, *before* the
> paper's Xavier uniform was adopted (see the Architecture section of the
> [README](README.md#architecture)). The runs were ad-hoc and the scripts were
> not committed, so the batch schedules are not specified and the figures cannot
> be reproduced from the current tree. They are kept as a historical record of
> the runs that motivated the choices below. The qualitative conclusions still
> hold on the current tree: the copy task converges far more slowly than the
> successor task, and `test_training_step_reduces_loss_on_successor_task`
> passes.

**Deviation from the plan: the acceptance task is a *successor* task, not a
copy task.** The original criterion was "loss decreases on a toy copy task".
A copy task at this scale did not converge fast enough to make a stable
regression test: with `d_model=32, n_head=4, n_layers=2, d_ff=64, vocab=100`,
Adam at `lr=1e-3`, batch 8, length 12, the held-out loss over all positions
moved `4.8254 → 4.7384` (40 steps), `→ 4.6963` (80), `→ 4.6181` (150). The
committed test `test_training_step_reduces_loss_on_successor_task` instead
uses sequences where `tokens[i+1] == tokens[i] % 99 + 1`. The next token is
then a deterministic function of the previous one, the task cannot be
memorized per batch, and the same model and learning rate reach
`4.696 → 2.5319` on held-out sequences in 60 steps. The test asserts on
held-out loss only.

**Exit-criterion evidence (ad-hoc run; the script was not committed).** A
char-level micro LM trained from scratch on a 3,560-character repeated-English
corpus (29-token vocab) with `d_model=128, n_head=4, n_layers=4, d_ff=512,
max_seq_len=64, dropout=0` — **800,512 parameters** — under `AdamW` at
`lr=3e-3`, batch 16, random crops of length 64:

| step | 0 | 25 | 50 | 75 | 100 | 125 | 150 |
|---|---|---|---|---|---|---|---|
| loss | 3.6063 | 0.5715 | 0.1693 | 0.0642 | 0.0515 | 0.0593 | 0.0651 |

Greedy continuation of the prompt `the quick` returned
`quick brown fox jumps over the lazy dog. the `. The corpus is tiny and
repetitive, so this run shows the objective optimizes and greedy decoding
emits coherent text — not that the model generalizes. The parameter count is
unaffected by the later switch to Xavier initialization; the loss trace is
not, so re-run it rather than quoting these numbers as current.

### Notes on §1.3

**Where it lives.** `MultiHeadAttention.forward` takes `past_kv`/`use_cache` and
returns `(output, weights, present)`; `EncoderLayer` and `Encoder` thread a
per-layer list through. `CausalLM.forward_cached(tokens, past_key_values)` is
the incremental entry point, and `generate(use_cache=True)` (the default)
prefills the prompt once and then advances the cache by one position per step.
`CausalLM.forward` is unchanged and still returns logits alone, so the training
path and the documented `model(tokens)` API are untouched.

`use_cache=False` keeps the old full-prefix recomputation. It is not dead code:
it is the reference the cache is tested against.

**Two details that are easy to get wrong, and are pinned by tests.**

1. *Absolute positions.* A cached step feeds one new position, so
   `PositionalEncoding` takes an `offset` and must place that token at its true
   absolute position rather than at zero. Dropping the offset leaves generation
   numerically wrong while every shape check still passes.
2. *Padding in the prefix.* The cache stores K/V, not which keys were padding,
   so `forward_cached` takes the **full** sequence and lets
   `build_cached_self_attention_mask` exclude padded keys — including padding
   appended after an item emitted EOS.

**Verification.** Cached and uncached generation are asserted to produce
identical tokens (`test_generate_with_and_without_cache_agree`, with a separate
case for the EOS/pad path), and cached per-step logits are asserted to match a
single full forward to `1e-5`, with and without padding. These tests were
mutation-checked: removing the position offset, replacing the cache
concatenation, dropping the causal constraint, and ignoring prefix padding each
make them fail.

**Measured effect** (CPU, 1 thread, greedy, 64 new tokens):

| model | prompt | no cache | cache | speedup |
|---|---|---:|---:|---:|
| d_model=128, 4 layers (1.3M) | 64 | 1354 ms | 175 ms | 7.8× |
| d_model=128, 4 layers (1.3M) | 256 | 2961 ms | 209 ms | 14.2× |
| d_model=256, 6 layers (5.8M) | 64 | 2630 ms | 350 ms | 7.5× |
| d_model=256, 6 layers (5.8M) | 256 | 6321 ms | 434 ms | 14.6× |

The speedup grows with prompt length because decoding drops from O(T·S²) to
O(T·S).

**Not covered.** The encoder–decoder path (`Transformer.generate`) still
recomputes the full target prefix each step; `DecoderLayer` was left
cache-free so the untested code stays minimal. Applying the same mechanism to
cross-attention needs a separate decision about caching encoder output.

---

## Phase 2 — Pretraining

Goal: train at scale with a reproducible, observable pipeline.

| # | Milestone | Details | Done when |
|---|---|---|---|
| 2.1 | Objective | Teacher-forced next-token prediction; `CrossEntropyLoss(ignore_index=pad)`; pack sequences with segment masks. The shape contract is already in place: `logits[:, :-1]` against `tokens[:, 1:]` (README, *Decoder-only causal LM*) | Loss matches `-log_p` on a known corpus |
| 2.2 | Data pipeline | Streaming reader → tokenize → pack to `context_len` → shuffle → dedup/filter; configurable dataset (e.g. FineWeb / The Pile) | Deterministic across runs with a seed |
| 2.3 ✅ | Optimizer | `AdamW` (decoupled weight decay on 2D+ weights only, excluding norms/biases), cosine LR + linear warmup, grad clip, CUDA `bf16`/`fp16` autocast (`train.py`) | Implemented & tested (`tests/test_training.py`) |
| 2.4 ✅ | Single-GPU train loop | `train.py` with periodic val perplexity, throughput logging, checkpoint/resume, gradient accumulation | Reproducible run & checkpoint resume tested (`tests/test_training.py`) |
| 2.5 | Distributed | DDP (single node) → **FSDP / DeepSpeed ZeRO-3** (multi-node), gradient accumulation, activation checkpointing, `FlashAttention` | Throughput scales with GPUs; loss/grad-norm identical to single-node (small run) |
| 2.6 ✅ | Compute budget | Chinchilla target ≈ `20 × params` tokens; staged T4/L4 budget & MFU plan | Recorded in `docs/colab-l4-training-plan.md` (Stage 2 v2 49.3M: 59.4k tok/s / 29.2% MFU; Stage 3 114.1M: 34.0k tok/s / **39.0% steady MFU**, 9.15 GiB VRAM, 3.15 CU for 131.1M tok) |
| 2.7 ✅ | Observability | Log loss, val perplexity, grad norm, LR, tokens/s to stdout + `metrics.jsonl`; checkpoint every `eval_interval`; fixed-prompt sampling | Implemented in `train.py` and verified on Stage 1 (T4) & Stage 2 (L4) runs |

Exit criterion: a small-model run matches reference perplexity within a few
percent at a target token budget.

---

## Phase 3 — Evaluation & alignment

Goal: a model that is both capable and safe.

| # | Milestone | Details | Done when |
|---|---|---|---|
| 3.1 | Capability evals | Perplexity + HellaSwag, WinoGrande, ARC-e, GSM8K, MMLU, HumanEval/AIME | Baseline numbers recorded per checkpoint |
| 3.2 | SFT | Instruction tuning on curated data (system/user/assistant), loss only on completions | Model follows format; loss on assistant tokens drops |
| 3.3 | Alignment | **DPO** (simpler) or RLHF (PPO + reward model); best-of-N / rejection sampling | Preference win-rate improves at equal capability |
| 3.4 | Safety | Toxicity/refusal/truthfulness/hallucination checks; red-teaming | Alignment tax quantified; safety regressions blocked |
| 3.5 | Checkpoint selection | Hold-out eval + safety gate before selection | A single promoted checkpoint with artifact hash |

Exit criterion: a checkpoint that beats the base model on the eval suite
without a safety regression.

---

## Phase 4 — Deployment / serving

Goal: a safe, efficient serving stack.

| # | Milestone | Details | Done when |
|---|---|---|---|
| 4.1 | Generation | Greedy decoding is complete for **both** families, and `CausalLM.generate` now supports KV cache (§1.3) plus seeded sampling (`temperature`, `top_k`, `top_p`, `seed`). Still to add: min-p, beam search, and token streaming. | Deterministic seeded output (done); stable streaming |
| 4.2 | Serving engine | **vLLM** (PagedAttention, continuous batching) or TGI/TensorRT-LLM; OpenAI-compatible HTTP API | Throughput/latency benchmarks (tokens/s, TTFT, TBT) |
| 4.3 | Quantization | int8 / int4 (GPTQ, AWQ, bitsandbytes), FP8; KV-cache quantization | Quality drop measured on eval suite; memory reduced |
| 4.4 | Hardware | Single → multi-GPU; tensor parallel for >7B | Cost/latency/throughput tradeoff documented |
| 4.5 | Product layer | Auth, rate limiting, request/response streaming (SSE), timeouts | API contract spec + integration test |
| 4.6 | Observability & cost | Latency, tokens/s, GPU util, error rate, cost per 1M tokens; alerting | Dashboards + alert rules |
| 4.7 | Rollout | Canary/shadow, blue-green; eval-gated promotion; rollback | Production release with rollback path |

Exit criterion: a versioned serving deployment with defined SLOs, cost per
token, and a rollback plan.

---

## Phase 5 — Maintain & iterate

- Continual: data refresh (fresh/clean subsets), eval regression gates,
  red-teaming, drift monitoring, safety updates, quant/latency tuning.
- Periodic: re-train or continue-pretrain on new data; re-align; re-eval.

---

## Cross-cutting

- **Reproducibility**: pin seeds, data version, config hash, framework versions;
  log everything; store checkpoints with metadata.
- **Safety**: treat safety as a first-class gate through Phase 3–5, not an
  afterthought; keep a red-team test suite.
- **Cost control**: record token budget, GPU-hours, and $/1M tokens at every
  phase so scaling decisions are evidence-based.

## References

- Vaswani et al., *Attention Is All You Need*, 2017.
- Hoffmann et al., *Training Compute-Optimal LLMs* (Chinchilla), 2022.
- Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, 2023.
- Su et al., *RoFormer* (RoPE) / Shazeer, *GLU Variants & GQA* / Zhang & Sennrich, *RMSNorm*.
- Huang et al., *FlashAttention*, 2022.
- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM), 2023.
- Rafailov et al., *Direct Preference Optimization*, 2023.
