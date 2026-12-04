"""Tests for modern LLM building blocks (RMSNorm, RoPE, SwiGLU, GQA, weight tying)."""
import pytest
import torch
import torch.nn.functional as F

from attention import (
    CausalLM,
    MultiHeadAttention,
    PositionwiseFeedForward,
    RMSNorm,
    RotaryEmbedding,
    TransformerConfig,
    apply_rotary_pos_emb,
)


def make_modern_config(**overrides):
    cfg = dict(
        vocab_size=128,
        d_model=32,
        n_head=4,
        n_kv_head=2,
        n_layers=2,
        d_ff=96,
        max_seq_len=32,
        dropout=0.0,
        activation="swiglu",
        norm_type="rmsnorm",
        pre_norm=True,
        pos_encoding="rope",
        tie_word_embeddings=True,
        pad_id=0,
    )
    cfg.update(overrides)
    return TransformerConfig(**cfg)


# --- RMSNorm --------------------------------------------------------------


def test_rmsnorm_matches_formula_and_preserves_dtype():
    norm = RMSNorm(8, eps=1e-6)
    x = torch.randn(2, 4, 8, dtype=torch.float32)
    out = norm(x)
    expected = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    assert torch.allclose(out, expected, atol=1e-6)
    assert out.dtype == x.dtype

    x_half = x.to(torch.bfloat16)
    norm_bf16 = RMSNorm(8).to(torch.bfloat16)
    assert norm_bf16(x_half).dtype == torch.bfloat16


# --- RoPE -----------------------------------------------------------------


def test_rope_preserves_vector_norm_and_encodes_relative_position():
    rope = RotaryEmbedding(head_dim=8, max_len=32)
    torch.manual_seed(0)
    q_vec = torch.randn(1, 1, 1, 8)
    k_vec = torch.randn(1, 1, 1, 8)

    # Place q at position m and k at position n; dot product depends only on m - n
    cos_2, sin_2 = rope(1, offset=2)
    cos_5, sin_5 = rope(1, offset=5)
    cos_7, sin_7 = rope(1, offset=7)
    cos_10, sin_10 = rope(1, offset=10)

    q2, k5 = apply_rotary_pos_emb(q_vec, k_vec, cos_2, sin_2)[0], apply_rotary_pos_emb(
        q_vec, k_vec, cos_5, sin_5
    )[1]
    q7, k10 = apply_rotary_pos_emb(q_vec, k_vec, cos_7, sin_7)[0], apply_rotary_pos_emb(
        q_vec, k_vec, cos_10, sin_10
    )[1]

    assert torch.allclose(q2.norm(), q_vec.norm(), atol=1e-5)
    assert torch.allclose((q2 * k5).sum(), (q7 * k10).sum(), atol=1e-5)


def test_rope_rejects_bad_offsets_and_odd_dim():
    with pytest.raises(ValueError, match="even"):
        RotaryEmbedding(head_dim=7, max_len=16)

    rope = RotaryEmbedding(head_dim=8, max_len=16)
    with pytest.raises(ValueError, match="non-negative"):
        rope(4, offset=-1)
    with pytest.raises(ValueError, match="exceeds max_len"):
        rope(8, offset=10)


# --- SwiGLU ---------------------------------------------------------------


def test_swiglu_shape_and_gradients():
    ffn = PositionwiseFeedForward(d_model=16, d_ff=48, dropout=0.0, activation="swiglu")
    x = torch.randn(2, 5, 16, requires_grad=True)
    out = ffn(x)
    assert out.shape == (2, 5, 16)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


# --- GQA ------------------------------------------------------------------


def test_gqa_cache_uses_n_kv_head_and_matches_full_forward():
    mha = MultiHeadAttention(d_model=32, n_head=4, dropout=0.0, n_kv_head=2)
    torch.manual_seed(0)
    x = torch.randn(2, 6, 32)
    rope = RotaryEmbedding(head_dim=8, max_len=16)

    full_cos_sin = rope(6, offset=0)
    full_out, full_weights, full_present = mha(
        x, use_cache=True, rope_cos_sin=full_cos_sin
    )
    assert full_weights.shape == (2, 4, 6, 6)
    assert full_present[0].shape == (2, 2, 6, 8)  # n_kv_head=2, not n_head=4

    past = None
    last = None
    for i in range(6):
        step_cos_sin = rope(1, offset=i)
        out, _, past = mha(
            x[:, i : i + 1], past_kv=past, use_cache=True, rope_cos_sin=step_cos_sin
        )
        last = out
    assert past[0].shape == (2, 2, 6, 8)
    assert torch.allclose(last, full_out[:, -1:], atol=1e-5)


# --- Weight tying & full modern CausalLM ---------------------------------


def test_weight_tying_shares_tensor_and_reduces_parameter_count():
    untied = CausalLM(make_modern_config(tie_word_embeddings=False))
    tied = CausalLM(make_modern_config(tie_word_embeddings=True))

    assert tied.output_proj.weight is tied.token_embedding.embedding.weight
    untied_params = sum(p.numel() for p in untied.parameters())
    tied_params = sum(p.numel() for p in tied.parameters())
    assert untied_params - tied_params == 128 * 32


def test_modern_causal_lm_cached_forward_and_generate_match_reference():
    torch.manual_seed(0)
    model = CausalLM(make_modern_config())
    model.eval()
    tokens = torch.tensor([[5, 6, 7, 8, 0, 0], [9, 1, 2, 3, 4, 0]])

    past, steps = None, []
    for i in range(1, tokens.size(1) + 1):
        logits, past = model.forward_cached(tokens[:, :i], past)
        steps.append(logits[:, -1])
    cached_logits = torch.stack(steps, dim=1)

    assert torch.allclose(cached_logits, model(tokens), atol=1e-5)
    assert past[0][0].shape == (2, 2, 6, 8)  # GQA n_kv_head=2

    prompt = torch.randint(1, 128, (2, 5))
    gen_cached = model.generate(prompt, max_new_tokens=8, use_cache=True)
    gen_plain = model.generate(prompt, max_new_tokens=8, use_cache=False)
    assert torch.equal(gen_cached, gen_plain)


def test_modern_causal_lm_trains_on_successor_task():
    torch.manual_seed(0)
    cfg = make_modern_config(vocab_size=100)
    model = CausalLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    def batch(seed):
        g = torch.Generator().manual_seed(seed)
        start = torch.randint(1, 100, (8, 1), generator=g)
        return (start + torch.arange(12)) % 99 + 1

    def loss_of(toks):
        logits = model(toks)
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, 100), toks[:, 1:].reshape(-1)
        )

    eval_batch = batch(0)
    loss0 = loss_of(eval_batch).item()
    for step in range(40):
        loss = loss_of(batch(10 + step))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss_of(eval_batch).item() < loss0


# --- Config presets & validation -----------------------------------------


def test_config_presets_and_validation():
    micro = TransformerConfig.micro()
    stage1 = TransformerConfig.stage1()
    mini = TransformerConfig.mini()
    small = TransformerConfig.small()
    assert micro.kv_heads == 2 and micro.pos_encoding == "rope"
    assert stage1.d_model == 384 and stage1.use_flash_attn is True
    assert mini.d_model == 512 and mini.n_layers == 8
    assert small.kv_heads == 4 and small.tie_word_embeddings is True

    with pytest.raises(ValueError, match="norm_type"):
        TransformerConfig(norm_type="batchnorm")
    with pytest.raises(ValueError, match="pos_encoding"):
        TransformerConfig(pos_encoding="alibi")
    with pytest.raises(ValueError, match="even for RoPE"):
        TransformerConfig(d_model=30, n_head=6, pos_encoding="rope")
    with pytest.raises(ValueError, match="n_kv_head"):
        TransformerConfig(d_model=32, n_head=4, n_kv_head=3)


def test_flash_sdpa_matches_explicit_attention_and_kv_cache():
    torch.manual_seed(0)
    ref = CausalLM(make_modern_config(use_flash_attn=False)).eval()
    flash = CausalLM(make_modern_config(use_flash_attn=True)).eval()
    flash.load_state_dict(ref.state_dict())

    tokens = torch.randint(1, 128, (2, 10))
    with torch.no_grad():
        assert torch.allclose(flash(tokens), ref(tokens), atol=1e-5)

    prompt = torch.randint(1, 128, (2, 5))
    assert torch.equal(
        flash.generate(prompt, max_new_tokens=6, use_cache=True),
        ref.generate(prompt, max_new_tokens=6, use_cache=True),
    )


def test_sampling_decoding_is_seeded_and_validates_args():
    torch.manual_seed(0)
    model = CausalLM(make_modern_config()).eval()
    prompt = torch.randint(1, 128, (2, 5))

    s1 = model.generate(prompt, max_new_tokens=8, temperature=0.8, top_k=16, top_p=0.9, seed=7)
    s2 = model.generate(prompt, max_new_tokens=8, temperature=0.8, top_k=16, top_p=0.9, seed=7)
    s3 = model.generate(prompt, max_new_tokens=8, temperature=0.8, top_k=16, top_p=0.9, seed=99)
    assert torch.equal(s1, s2)
    assert not torch.equal(s1, s3)

    with pytest.raises(ValueError, match="temperature"):
        model.generate(prompt, max_new_tokens=2, temperature=-0.1)
    with pytest.raises(ValueError, match="top_k"):
        model.generate(prompt, max_new_tokens=2, temperature=1.0, top_k=0)
    with pytest.raises(ValueError, match="top_p"):
        model.generate(prompt, max_new_tokens=2, temperature=1.0, top_p=1.5)


def test_flash_sdpa_packed_is_causal_and_eos_generation_with_negative_pad_id():
    """Packed pretraining uses pad_id=-100 to unlock is_causal=True + native GQA."""
    torch.manual_seed(0)
    ref = CausalLM(make_modern_config(use_flash_attn=False, pad_id=-100)).eval()
    flash = CausalLM(make_modern_config(use_flash_attn=True, pad_id=-100)).eval()
    flash.load_state_dict(ref.state_dict())

    tokens = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        assert torch.allclose(flash(tokens), ref(tokens), atol=1e-5)

    prompt = torch.randint(0, 128, (2, 5))
    gen_cached = flash.generate(prompt, eos_id=0, max_new_tokens=6, use_cache=True)
    gen_plain = flash.generate(prompt, eos_id=0, max_new_tokens=6, use_cache=False)
    assert torch.equal(gen_cached, gen_plain)
    assert (gen_cached >= 0).all()


def test_modern_causal_lm_uses_residual_scaled_normal_init_and_unscaled_embedding():
    torch.manual_seed(0)
    cfg = TransformerConfig.small(vocab_size=256, d_model=128, n_head=4, n_kv_head=2, n_layers=8, d_ff=256)
    model = CausalLM(cfg)
    assert model.token_embedding.scale is False
    # Residual output projection std should be scaled by 1/sqrt(2*n_layers) = 1/4 vs w_q (std=0.02)
    wq_std = model.blocks.layers[0].self_attn.w_q.weight.std().item()
    wo_std = model.blocks.layers[0].self_attn.w_o.weight.std().item()
    wd_std = model.blocks.layers[0].ffn.w_down.weight.std().item()
    assert 0.015 < wq_std < 0.025
    assert wo_std < wq_std * 0.4
    assert wd_std < wq_std * 0.4


