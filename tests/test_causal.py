"""Tests for the decoder-only causal language model."""
import pytest
import torch
import torch.nn.functional as F

from attention import CausalLM, TransformerConfig


def make_config(**overrides):
    cfg = dict(
        vocab_size=100,
        d_model=32,
        n_head=4,
        n_layers=2,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
        pad_id=0,
    )
    cfg.update(overrides)
    return TransformerConfig(**cfg)


def successor_batch(batch, length, seed):
    """Sequences where ``tokens[i + 1] == tokens[i] % 99 + 1``: the next token is
    a function of the previous one, so the task cannot be memorized per batch."""
    generator = torch.Generator().manual_seed(seed)
    start = torch.randint(1, 100, (batch, 1), generator=generator)
    return (start + torch.arange(length)) % 99 + 1


def test_forward_logits_shape():
    model = CausalLM(make_config())
    tokens = torch.randint(1, 100, (3, 9))
    logits = model(tokens)
    assert logits.shape == (3, 9, 100)


def test_position_logits_ignore_later_tokens():
    model = CausalLM(make_config())
    model.eval()
    tokens = torch.randint(1, 100, (1, 10))
    changed = tokens.clone()
    changed[0, -3:] = (changed[0, -3:] % 99) + 1  # guaranteed different IDs
    with torch.no_grad():
        base = model(tokens)
        other = model(changed)
    assert torch.allclose(base[0, :-3], other[0, :-3], atol=1e-6)


def test_appended_padding_keys_do_not_change_prefix_logits():
    model = CausalLM(make_config())
    model.eval()
    tokens = torch.randint(1, 100, (2, 6))
    padded = torch.cat((tokens, torch.zeros(2, 3, dtype=torch.long)), dim=1)
    with torch.no_grad():
        base = model(tokens)
        wide = model(padded)
    assert torch.allclose(base, wide[:, :6], atol=1e-6)


def test_padding_loss_is_finite():
    model = CausalLM(make_config())
    tokens = torch.tensor([[5, 6, 7, 0, 0], [8, 9, 0, 0, 0]])
    logits = model(tokens)
    loss = F.cross_entropy(
        logits[:, :-1].reshape(-1, 100),
        tokens[:, 1:].reshape(-1),
        ignore_index=0,
    )
    assert torch.isfinite(loss)


def test_training_step_reduces_loss_on_successor_task():
    torch.manual_seed(0)
    model = CausalLM(make_config())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    eval_batch = successor_batch(batch=8, length=12, seed=2)

    def loss_of(tokens):
        logits = model(tokens)
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, 100), tokens[:, 1:].reshape(-1)
        )

    loss0 = loss_of(eval_batch)
    for step in range(60):
        loss = loss_of(successor_batch(batch=8, length=12, seed=100 + step))
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert loss_of(eval_batch) < loss0


def test_generate_continues_prompt_and_restores_mode():
    model = CausalLM(make_config())
    model.train()
    prompt = torch.randint(1, 100, (2, 5))

    generated = model.generate(prompt, max_new_tokens=4)

    assert generated.shape == (2, 9)
    assert torch.equal(generated[:, :5], prompt)
    assert model.training


def test_generate_stops_when_every_sequence_emits_eos():
    model = CausalLM(make_config())
    model.output_proj.weight.data.zero_()  # argmax is token 0 for every item
    prompt = torch.randint(1, 100, (3, 5))

    generated = model.generate(prompt, eos_id=0, max_new_tokens=6)

    assert generated.shape == (3, 6)
    assert torch.equal(generated[:, -1], torch.zeros(3, dtype=torch.long))


def test_generate_rejects_sequence_longer_than_context():
    model = CausalLM(make_config(max_seq_len=6))
    prompt = torch.randint(1, 100, (1, 4))

    with pytest.raises(ValueError, match="max_seq_len"):
        model.generate(prompt, max_new_tokens=4)


def test_generate_is_deterministic():
    model = CausalLM(make_config())
    model.eval()
    prompt = torch.randint(1, 100, (2, 5))

    first = model.generate(prompt, max_new_tokens=4)
    second = model.generate(prompt, max_new_tokens=4)

    assert torch.equal(first, second)


def test_generate_rejects_wrongly_ranked_prompt():
    model = CausalLM(make_config())

    with pytest.raises(ValueError, match="must have shape"):
        model.generate(torch.randint(1, 100, (2, 4, 4)), max_new_tokens=2)


# --- KV cache -------------------------------------------------------------


def incremental_logits(model, tokens):
    """Run ``tokens`` through the cache one position at a time and stack the
    per-step logits into ``(batch, seq, vocab)``."""
    past, steps = None, []
    for i in range(1, tokens.size(1) + 1):
        logits, past = model.forward_cached(tokens[:, :i], past)
        steps.append(logits[:, -1])
    return torch.stack(steps, dim=1), past


def test_cached_steps_match_a_single_full_forward():
    """The cache is only correct if reusing K/V reproduces the full recompute at
    every position, including the absolute position encoding of each new token."""
    torch.manual_seed(0)
    model = CausalLM(make_config(max_seq_len=32))
    model.eval()
    tokens = torch.randint(1, 100, (3, 11))

    cached, _ = incremental_logits(model, tokens)

    assert torch.allclose(cached, model(tokens), atol=1e-5)


def test_cached_steps_match_with_padding_in_the_prefix():
    torch.manual_seed(0)
    model = CausalLM(make_config(max_seq_len=32))
    model.eval()
    tokens = torch.tensor([[5, 6, 7, 8, 0, 0], [9, 1, 2, 0, 0, 0]])

    cached, _ = incremental_logits(model, tokens)

    assert torch.allclose(cached, model(tokens), atol=1e-5)


def test_cache_grows_by_exactly_one_position_per_layer():
    torch.manual_seed(0)
    model = CausalLM(make_config(n_layers=3))
    model.eval()
    tokens = torch.randint(1, 100, (2, 7))

    past, lengths = None, []
    for i in range(1, tokens.size(1) + 1):
        _, past = model.forward_cached(tokens[:, :i], past)
        lengths.append(past[0][0].size(-2))

    assert lengths == list(range(1, 8))
    assert len(past) == 3, "one cache entry per layer"
    assert all(k.shape[-2] == 7 and v.shape[-2] == 7 for k, v in past)


def test_cache_shape_follows_the_expected_memory_formula():
    """Each entry holds 2 tensors of (batch, n_head, seq, d_k)."""
    cfg = make_config(d_model=32, n_head=4, n_layers=2)
    model = CausalLM(cfg)
    model.eval()
    tokens = torch.randint(1, 100, (2, 5))

    _, past = model.forward_cached(tokens)

    batch, seq, n_head, d_k = 2, 5, cfg.n_head, cfg.d_model // cfg.n_head
    # per layer: k and v, each (batch, n_head, seq, d_k)
    expected = cfg.n_layers * 2 * batch * n_head * seq * d_k
    actual = sum(k.numel() + v.numel() for k, v in past)
    assert actual == expected


def test_cache_is_none_unless_requested():
    model = CausalLM(make_config())
    _, presents = model._run(torch.randint(1, 100, (2, 4)), None, use_cache=False)
    assert presents is None


def test_encoder_stack_rejects_a_cache_of_the_wrong_length():
    from attention import Encoder, EncoderLayer
    from attention.utils import build_self_attention_mask

    block = EncoderLayer(32, 4, 64, 0.0, "relu")
    stack = Encoder(block, 3)
    stack.eval()
    tokens = torch.ones(2, 4, dtype=torch.long)
    x = torch.randn(2, 4, 32)
    mask = build_self_attention_mask(tokens, 0, causal=True)

    _, past = stack(x, mask, None, use_cache=True)
    assert len(past) == 3

    with pytest.raises(ValueError, match="cache entries"):
        stack(x, mask, past[:2], use_cache=True)


def test_generate_with_and_without_cache_agree():
    """``use_cache`` must be a pure optimization: identical tokens either way."""
    for seed in range(4):
        torch.manual_seed(seed)
        model = CausalLM(make_config())
        model.eval()
        prompt = torch.randint(1, 100, (3, 6))

        cached = model.generate(prompt, max_new_tokens=10, use_cache=True)
        plain = model.generate(prompt, max_new_tokens=10, use_cache=False)

        assert torch.equal(cached, plain), seed


def test_generate_with_and_without_cache_agree_when_emitting_eos():
    """The finished/pad filler path must survive caching too."""
    for seed in range(3):
        torch.manual_seed(seed)
        model = CausalLM(make_config())
        model.eval()
        model.output_proj.weight.data.zero_()  # argmax is token 0 for every item
        prompt = torch.randint(1, 100, (3, 5))

        cached = model.generate(prompt, eos_id=0, max_new_tokens=8, use_cache=True)
        plain = model.generate(prompt, eos_id=0, max_new_tokens=8, use_cache=False)

        assert torch.equal(cached, plain), seed


def test_cache_rejects_mismatched_layer_count():
    model = CausalLM(make_config(n_layers=2))
    model.eval()
    tokens = torch.randint(1, 100, (1, 4))
    _, past = model.forward_cached(tokens)

    with pytest.raises(ValueError, match="cache entries"):
        model.forward_cached(tokens, past[:1])


def test_cache_rejects_a_step_with_no_new_token():
    model = CausalLM(make_config())
    model.eval()
    tokens = torch.randint(1, 100, (1, 4))
    _, past = model.forward_cached(tokens)

    with pytest.raises(ValueError, match="nothing new"):
        model.forward_cached(tokens, past)


def test_forward_cached_rejects_wrongly_ranked_tokens():
    model = CausalLM(make_config())

    with pytest.raises(ValueError, match="must have shape"):
        model.forward_cached(torch.randint(1, 100, (2, 3, 3)))


def spy_on_use_cache(monkeypatch, model):
    """Record the ``use_cache`` flag reaching the encoder stack on every call."""
    seen = []
    original = model.blocks.forward

    def spy(*args, **kwargs):
        if "use_cache" in kwargs:
            seen.append(kwargs["use_cache"])
        else:
            seen.append(args[3] if len(args) > 3 else None)
        return original(*args, **kwargs)

    monkeypatch.setattr(model.blocks, "forward", spy)
    return seen


def test_use_cache_false_keeps_the_reference_path_cache_free(monkeypatch):
    """``use_cache=False`` must stay a genuine full recomputation, so the
    equivalence test above is not comparing the cache against itself."""
    model = CausalLM(make_config())
    model.eval()
    prompt = torch.randint(1, 100, (2, 5))

    seen = spy_on_use_cache(monkeypatch, model)
    model.generate(prompt, max_new_tokens=5, use_cache=False)
    assert seen and not any(seen), "reference path must never request a cache"

    seen.clear()
    model.generate(prompt, max_new_tokens=5, use_cache=True)
    assert seen and all(seen), "cached path must always request a cache"
