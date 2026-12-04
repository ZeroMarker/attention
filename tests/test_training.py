"""Tests for ByteBPETokenizer and the minimal training loop."""
import torch

from attention import ByteBPETokenizer, CausalLM, TransformerConfig
import train as train_mod


def test_byte_bpe_round_trip_unicode_and_serialization(tmp_path):
    corpus = "Attention is all you need! 注意力机制就是全部。🚀\n" * 10
    tok = ByteBPETokenizer.train(corpus, vocab_size=300)
    assert tok.vocab_size <= 300

    sample = "Hello 世界! Attention 🚀 (unseen chars: αβγ)"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.BOS_ID and ids[-1] == tok.EOS_ID
    assert tok.decode(ids) == sample

    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = ByteBPETokenizer.load(path)
    assert loaded.encode(sample) == tok.encode(sample)
    assert loaded.decode(loaded.encode(sample)) == sample


def test_configure_optimizer_excludes_norms_and_biases_from_weight_decay():
    model = CausalLM(TransformerConfig.micro(vocab_size=259, d_model=32, n_head=4, n_kv_head=2, n_layers=2, d_ff=64))
    opt = train_mod.configure_optimizer(model, lr=1e-3, weight_decay=0.1)
    decay_group, no_decay_group = opt.param_groups
    assert decay_group["weight_decay"] == 0.1
    assert no_decay_group["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim < 2 for p in no_decay_group["params"])


def test_train_script_reduces_loss_and_resumes_checkpoint(tmp_path):
    save_dir = tmp_path / "run"
    args1 = train_mod.parse_args(
        [
            "--steps", "15",
            "--eval-interval", "15",
            "--eval-batches", "2",
            "--batch-size", "4",
            "--seq-len", "32",
            "--vocab-size", "280",
            "--warmup-steps", "3",
            "--device", "cpu",
            "--save-dir", str(save_dir),
            "--sample-prompt", "",
        ]
    )
    res1 = train_mod.run_training(args1)
    ckpt_path = save_dir / "checkpoint.pt"
    assert ckpt_path.exists()

    args2 = train_mod.parse_args(
        [
            "--steps", "30",
            "--eval-interval", "15",
            "--eval-batches", "2",
            "--batch-size", "4",
            "--seq-len", "32",
            "--warmup-steps", "3",
            "--device", "cpu",
            "--resume", str(ckpt_path),
            "--save-dir", str(save_dir),
            "--sample-prompt", "Attention ",
            "--sample-tokens", "8",
        ]
    )
    res2 = train_mod.run_training(args2)
    assert res2["val_loss"] < res1["val_loss"]


def test_prepare_data_memmap_and_classic_ablation(tmp_path):
    import prepare_data

    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(train_mod.DEFAULT_CORPUS, encoding="utf-8")
    data_dir = tmp_path / "shards"

    meta = prepare_data.prepare_dataset(
        corpus_path, data_dir, vocab_size=280, val_ratio=0.15
    )
    assert meta["train_tokens"] > 100 and meta["val_tokens"] > 40

    args = train_mod.parse_args(
        [
            "--data-dir", str(data_dir),
            "--arch", "classic",
            "--flash-attn",
            "--steps", "6",
            "--eval-interval", "6",
            "--eval-batches", "2",
            "--batch-size", "4",
            "--seq-len", "32",
            "--device", "cpu",
            "--sample-prompt", "Attention ",
            "--sample-tokens", "6",
            "--temperature", "0.8",
            "--top-k", "16",
        ]
    )
    res = train_mod.run_training(args)
    assert res["val_loss"] > 0 and torch.isfinite(torch.tensor(res["val_loss"]))


def test_lr_max_steps_keeps_cosine_schedule_monotonic_across_resume(tmp_path):
    import json

    save_dir = tmp_path / "resume_lr"
    common = [
        "--eval-interval", "5",
        "--eval-batches", "2",
        "--batch-size", "4",
        "--seq-len", "32",
        "--vocab-size", "280",
        "--lr", "1e-3",
        "--min-lr", "1e-4",
        "--lr-max-steps", "20",
        "--warmup-steps", "2",
        "--pad-id", "-100",
        "--flash-attn",
        "--device", "cpu",
        "--save-dir", str(save_dir),
        "--sample-prompt", "",
    ]
    train_mod.run_training(train_mod.parse_args(common + ["--steps", "10"]))
    train_mod.run_training(
        train_mod.parse_args(common + ["--steps", "20", "--resume", str(save_dir / "checkpoint.pt")])
    )

    records = [
        json.loads(line)
        for line in (save_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    steps = [r["step"] for r in records]
    lrs = [r["lr"] for r in records]
    assert steps == [5, 10, 15, 20]
    assert lrs[0] > lrs[1] > lrs[2] > lrs[3]

