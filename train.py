"""Minimal single-GPU / CPU pretraining loop for ``attention.CausalLM``.

Implements ROADMAP §2.3–§2.4:
- Byte-level BPE tokenizer (trained on the input corpus or loaded from checkpoint)
- Decoupled AdamW (weight decay on 2D+ weight matrices only, excluding norms/biases)
- Linear warmup + cosine LR decay, gradient clipping, gradient accumulation
- Automatic mixed precision on CUDA (bf16 when supported, otherwise fp16 + GradScaler)
- Periodic validation perplexity, throughput logging, and checkpoint save/resume

Example (CPU smoke test)::

    python train.py --steps 50 --eval-interval 25 --save-dir runs/smoke

Example (Kaggle T4 / Colab L4 on a local text file)::

    python train.py --data corpus.txt --preset micro --vocab-size 1024 \\
        --steps 1000 --batch-size 32 --seq-len 256 --save-dir runs/t4
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from attention import ByteBPETokenizer, CausalLM, TransformerConfig

DEFAULT_CORPUS = (
    "Attention is all you need. Transformers replace recurrence with self-attention.\n"
    "The quick brown fox jumps over the lazy dog while stars shine over the hills.\n"
    "Pre-RMSNorm, RoPE, SwiGLU, and grouped-query attention stabilize modern language models.\n"
    "Incremental decoding caches key and value projections so each step attends in linear time.\n"
    "Byte-level BPE encodes arbitrary Unicode text without unknown tokens.\n"
    "Gradient clipping, cosine decay, and decoupled weight decay keep pretraining smooth.\n"
) * 32


def configure_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Apply decoupled weight decay only to 2D+ weight matrices (not norms/biases)."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def cosine_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def sample_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = data.size(0) - seq_len - 1
    if max_start <= 0:
        raise ValueError(
            f"corpus has {data.size(0)} tokens, need at least {seq_len + 2} for seq_len={seq_len}"
        )
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    offsets = torch.arange(seq_len + 1)
    chunks = data[starts.unsqueeze(1) + offsets.unsqueeze(0)].to(
        device=device, dtype=torch.long
    )
    return chunks[:, :-1], chunks[:, 1:]


def load_memmap_bin(path: Path) -> torch.Tensor:
    """Memory-map a raw int32 binary token shard created by ``prepare_data.py``."""
    n_bytes = path.stat().st_size
    if n_bytes % 4 != 0:
        raise ValueError(f"expected int32 binary shard, got {n_bytes} bytes in {path}")
    return torch.from_file(str(path), shared=False, size=n_bytes // 4, dtype=torch.int32)


@torch.no_grad()
def estimate_loss(
    model: CausalLM,
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_batches: int = 10,
    amp_dtype: torch.dtype | None = None,
) -> float:
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(1337)
    losses: list[float] = []
    try:
        for _ in range(eval_batches):
            x, y = sample_batch(data, batch_size, seq_len, device, gen)
            if amp_dtype is not None:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    logits = model(x)
                    loss = F.cross_entropy(
                        logits.reshape(-1, model.config.vocab_size),
                        y.reshape(-1),
                        ignore_index=model.config.pad_id,
                    )
            else:
                logits = model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, model.config.vocab_size),
                    y.reshape(-1),
                    ignore_index=model.config.pad_id,
                )
            losses.append(loss.item())
    finally:
        model.train(was_training)
    return sum(losses) / len(losses)


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp_dtype(device: torch.device, precision: str) -> torch.dtype | None:
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    # Prefer native hardware bf16 on Ampere+ (sm_80+, e.g. L4/A100); use fp16 on Turing (T4)
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def save_checkpoint(
    path: Path,
    model: CausalLM,
    optimizer: torch.optim.Optimizer,
    tokenizer: ByteBPETokenizer,
    step: int,
    val_loss: float | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "val_loss": val_loss,
            "config": asdict(model.config),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "tokenizer": tokenizer.to_dict(),
        },
        path,
    )


def run_training(args: argparse.Namespace) -> dict[str, float]:
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    amp_dtype = resolve_amp_dtype(device, args.precision)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        tokenizer = ByteBPETokenizer.from_dict(ckpt["tokenizer"])
        config = TransformerConfig(**ckpt["config"])
        start_step = int(ckpt["step"])
    else:
        if args.data_dir:
            data_dir_path = Path(args.data_dir)
            tok_path = data_dir_path / "tokenizer.json"
            if tok_path.exists():
                tokenizer = ByteBPETokenizer.load(tok_path)
                vocab_size = tokenizer.vocab_size
                pad_id = tokenizer.PAD_ID
            else:
                meta = json.loads((data_dir_path / "meta.json").read_text(encoding="utf-8"))
                tokenizer = ByteBPETokenizer()  # placeholder when external backend used
                vocab_size = int(meta["vocab_size"])
                pad_id = int(meta["pad_id"])
        else:
            text = (
                Path(args.data).read_text(encoding="utf-8")
                if args.data
                else DEFAULT_CORPUS
            )
            tokenizer = ByteBPETokenizer.train(text, vocab_size=args.vocab_size)
            vocab_size = tokenizer.vocab_size
            pad_id = tokenizer.PAD_ID

        preset_map = {
            "micro": TransformerConfig.micro,
            "stage1": TransformerConfig.stage1,
            "mini": TransformerConfig.mini,
            "small": TransformerConfig.small,
        }
        overrides: dict[str, object] = dict(
            vocab_size=vocab_size,
            max_seq_len=args.seq_len,
            dropout=args.dropout,
            pad_id=args.pad_id if args.pad_id is not None else pad_id,
        )
        if args.flash_attn:
            overrides["use_flash_attn"] = True
        if args.arch == "classic":
            overrides.update(
                norm_type="layernorm",
                pre_norm=False,
                pos_encoding="sinusoidal",
                activation="relu",
                n_kv_head=None,
                tie_word_embeddings=False,
            )
        config = preset_map[args.preset](**overrides)

    if args.data_dir:
        data_dir = Path(args.data_dir)
        train_data = load_memmap_bin(data_dir / "train.bin")
        val_data = load_memmap_bin(data_dir / "val.bin")
    else:
        text = (
            Path(args.data).read_text(encoding="utf-8")
            if args.data
            else DEFAULT_CORPUS
        )
        token_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        split = max(args.seq_len + 2, int(token_ids.size(0) * 0.9))
        if token_ids.size(0) - split < args.seq_len + 2:
            train_data = token_ids
            val_data = token_ids
        else:
            train_data = token_ids[:split]
            val_data = token_ids[split:]

    model = CausalLM(config).to(device)
    optimizer = configure_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])

    train_model: torch.nn.Module = (
        torch.compile(model) if args.compile else model
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"device={device} amp={amp_dtype or 'fp32'} arch={args.arch} "
        f"flash={config.use_flash_attn} compile={args.compile} "
        f"params={n_params:,} vocab={config.vocab_size} "
        f"train_tokens={train_data.size(0):,} val_tokens={val_data.size(0):,}"
    )

    gen = torch.Generator().manual_seed(args.seed + start_step)
    last_train_loss = float("nan")
    last_val_loss = float("nan")
    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum

    lr_max_steps = args.lr_max_steps if args.lr_max_steps is not None else args.steps

    model.train()
    for step in range(start_step, args.steps):
        t0 = time.perf_counter()
        lr = cosine_lr(step, lr_max_steps, args.lr, args.min_lr, args.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = sample_batch(train_data, args.batch_size, args.seq_len, device, gen)
            if amp_dtype is not None:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    logits = train_model(x)
                    loss = F.cross_entropy(
                        logits.reshape(-1, config.vocab_size),
                        y.reshape(-1),
                        ignore_index=config.pad_id,
                    ) / args.grad_accum
                scaler.scale(loss).backward()
            else:
                logits = train_model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, config.vocab_size),
                    y.reshape(-1),
                    ignore_index=config.pad_id,
                ) / args.grad_accum
                loss.backward()
            accum_loss += loss.item()

        grad_norm = 0.0
        if args.grad_clip > 0:
            if use_scaler:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))

        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        last_train_loss = accum_loss
        dt = max(1e-6, time.perf_counter() - t0)
        tok_s = tokens_per_step / dt

        is_last = step + 1 == args.steps
        if (step + 1) % args.eval_interval == 0 or is_last:
            last_val_loss = estimate_loss(
                model,
                val_data,
                args.batch_size,
                args.seq_len,
                device,
                eval_batches=args.eval_batches,
                amp_dtype=amp_dtype,
            )
            ppl = math.exp(min(20.0, last_val_loss))
            print(
                f"step {step + 1:5d}/{args.steps} | lr {lr:.2e} | "
                f"train_loss {last_train_loss:.4f} | val_loss {last_val_loss:.4f} | "
                f"val_ppl {ppl:.2f} | gnorm {grad_norm:.2f} | {tok_s:,.0f} tok/s",
                flush=True,
            )
            if args.save_dir:
                save_dir_path = Path(args.save_dir)
                save_checkpoint(
                    save_dir_path / "checkpoint.pt",
                    model,
                    optimizer,
                    tokenizer,
                    step=step + 1,
                    val_loss=last_val_loss,
                )
                with (save_dir_path / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps(
                            {
                                "step": step + 1,
                                "lr": lr,
                                "train_loss": round(last_train_loss, 5),
                                "val_loss": round(last_val_loss, 5),
                                "val_ppl": round(ppl, 3),
                                "grad_norm": round(grad_norm, 4),
                                "tok_per_sec": round(tok_s, 1),
                            }
                        )
                        + "\n"
                    )

    if args.sample_prompt:
        prompt_ids = tokenizer.encode(args.sample_prompt)
        prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        max_new = min(args.sample_tokens, config.max_seq_len - prompt.size(1))
        if max_new >= 1:
            out = model.generate(
                prompt,
                eos_id=tokenizer.EOS_ID,
                max_new_tokens=max_new,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                seed=args.seed,
            )
            print(f"\n[sample] {tokenizer.decode(out[0].tolist())}")

    return {"train_loss": last_train_loss, "val_loss": last_val_loss}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train attention.CausalLM on a text corpus.")
    parser.add_argument("--data", type=str, default=None, help="Path to UTF-8 text corpus.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory with pre-tokenized train.bin, val.bin, and tokenizer.json.",
    )
    parser.add_argument(
        "--preset",
        choices=("micro", "stage1", "mini", "small"),
        default="micro",
    )
    parser.add_argument(
        "--arch",
        choices=("modern", "classic"),
        default="modern",
        help="modern (Pre-RMSNorm+RoPE+SwiGLU+GQA) or classic (2017 Post-LN+Sinusoidal+ReLU+MHA).",
    )
    parser.add_argument("--flash-attn", action="store_true", help="Use PyTorch F.scaled_dot_product_attention.")
    parser.add_argument("--compile", action="store_true", help="Wrap model with torch.compile.")
    parser.add_argument("--vocab-size", type=int, default=384)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument(
        "--lr-max-steps",
        type=int,
        default=None,
        help="Total steps for cosine LR schedule (defaults to --steps; fix across --resume segments).",
    )
    parser.add_argument(
        "--pad-id",
        type=int,
        default=None,
        help="Override config.pad_id (use -100 for packed pretraining to unlock FlashAttention is_causal=True).",
    )
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--min-lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-batches", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--sample-prompt", type=str, default="Attention ")
    parser.add_argument("--sample-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_training(parse_args())
