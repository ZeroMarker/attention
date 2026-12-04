"""Offline tokenization pipeline for Stage 1–3 pretraining.

Tokenizes a UTF-8 text corpus into memory-mappable binary shards
(``train.bin``, ``val.bin`` as raw int32 arrays) plus ``tokenizer.json`` and
``meta.json``, with zero external dependencies (pure Python + PyTorch).

Example::

    python prepare_data.py --input corpus.txt --out-dir data/tinystories \\
        --vocab-size 8192 --val-ratio 0.05
"""
from __future__ import annotations

import argparse
import array
import json
from pathlib import Path

from attention import ByteBPETokenizer


def write_bin(path: Path, token_ids: list[int]) -> None:
    arr = array.array("i", token_ids)
    with path.open("wb") as f:
        arr.tofile(f)


def prepare_dataset(
    input_path: Path,
    out_dir: Path,
    vocab_size: int = 8_192,
    val_ratio: float = 0.05,
    tokenizer_path: Path | None = None,
    backend: str = "bpe",
    tiktoken_encoding: str = "gpt2",
) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    text = input_path.read_text(encoding="utf-8")

    if backend == "tiktoken":
        try:
            import tiktoken  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "tiktoken backend requested but tiktoken is not installed "
                "(pip install tiktoken)"
            ) from exc
        enc = tiktoken.get_encoding(tiktoken_encoding)
        ids = enc.encode_ordinary(text)
        meta_vocab = enc.n_vocab
        pad_id = -100  # packed documents; never mask out eot_token
        bos_id = enc.eot_token
        eos_id = enc.eot_token
    elif backend == "bpe":
        if tokenizer_path is not None:
            tokenizer = ByteBPETokenizer.load(tokenizer_path)
        else:
            tokenizer = ByteBPETokenizer.train(text, vocab_size=vocab_size)
        ids = tokenizer.encode(text)
        tokenizer.save(out_dir / "tokenizer.json")
        meta_vocab = tokenizer.vocab_size
        pad_id = tokenizer.PAD_ID
        bos_id = tokenizer.BOS_ID
        eos_id = tokenizer.EOS_ID
    else:
        raise ValueError(f"unsupported backend: {backend}")

    if len(ids) < 4:
        raise ValueError(f"tokenized corpus too short ({len(ids)} tokens)")

    n_val = max(1, int(len(ids) * val_ratio))
    split = len(ids) - n_val
    train_ids = ids[:split]
    val_ids = ids[split:]

    write_bin(out_dir / "train.bin", train_ids)
    write_bin(out_dir / "val.bin", val_ids)

    meta = {
        "backend": backend,
        "vocab_size": meta_vocab,
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "dtype": "int32",
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-tokenize a text corpus into binary shards.")
    parser.add_argument("--input", type=Path, required=True, help="Input UTF-8 text file.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for shards.")
    parser.add_argument("--vocab-size", type=int, default=8_192)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--tokenizer", type=Path, default=None, help="Existing tokenizer.json to reuse.")
    parser.add_argument("--backend", choices=("bpe", "tiktoken"), default="bpe")
    parser.add_argument("--tiktoken-encoding", type=str, default="gpt2")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    meta = prepare_dataset(
        args.input,
        args.out_dir,
        vocab_size=args.vocab_size,
        val_ratio=args.val_ratio,
        tokenizer_path=args.tokenizer,
        backend=args.backend,
        tiktoken_encoding=args.tiktoken_encoding,
    )
    print(json.dumps(meta, indent=2))
