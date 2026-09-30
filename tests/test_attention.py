"""Tests for scaled dot-product and multi-head attention."""
import math

import torch

from attention.attention import MultiHeadAttention, scaled_dot_product_attention


def test_sdpa_output_shapes():
    q = torch.randn(2, 4, 8, 16)  # batch, head, q_len, d_k
    k = torch.randn(2, 4, 6, 16)
    v = torch.randn(2, 4, 6, 20)
    out, weights = scaled_dot_product_attention(q, k, v)
    assert out.shape == (2, 4, 8, 20)
    assert weights.shape == (2, 4, 8, 6)


def test_sdpa_weights_sum_to_one():
    q = torch.randn(1, 1, 3, 8)
    k = torch.randn(1, 1, 5, 8)
    v = torch.randn(1, 1, 5, 8)
    _, weights = scaled_dot_product_attention(q, k, v)
    assert torch.allclose(weights.sum(-1), torch.ones(1, 1, 3), atol=1e-6)


def test_sdpa_masked_positions_get_zero_weight():
    q = torch.randn(1, 1, 1, 8)
    k = torch.randn(1, 1, 4, 8)
    v = torch.randn(1, 1, 4, 8)
    mask = torch.tensor([[[[True, False, True, False]]]])
    _, weights = scaled_dot_product_attention(q, k, v, mask)
    assert torch.allclose(weights[..., 1], torch.zeros(1), atol=1e-6)
    assert torch.allclose(weights[..., 3], torch.zeros(1), atol=1e-6)
    assert torch.allclose(weights.sum(-1), torch.ones(1, 1, 1), atol=1e-6)


def test_sdpa_fully_masked_row_is_finite_and_zero():
    q = torch.randn(1, 1, 1, 8)
    k = torch.randn(1, 1, 3, 8)
    v = torch.randn(1, 1, 3, 8)
    mask = torch.zeros(1, 1, 1, 3, dtype=torch.bool)
    output, weights = scaled_dot_product_attention(q, k, v, mask)
    assert torch.equal(weights, torch.zeros_like(weights))
    assert torch.equal(output, torch.zeros_like(output))


def test_sdpa_cache_concatenation_matches_full_key_value():
    """Passing ``past_kv`` must extend the key/value sequence rather than replace
    it, so a cached step sees the same keys as a full recomputation."""
    mha = MultiHeadAttention(32, n_head=4, dropout=0.0)
    torch.manual_seed(0)
    x = torch.randn(2, 6, 32)

    full_out, _, present_full = mha(x, use_cache=True)

    # replay the same input one position at a time against the cache
    past = None
    last = None
    for i in range(x.size(1)):
        step = x[:, i : i + 1]
        out, _, past = mha(step, past_kv=past, use_cache=True)
        last = out

    assert past[0].shape == (2, 4, 6, 8)
    assert torch.allclose(last, full_out[:, -1:], atol=1e-5)


def test_sdpa_cache_is_ignored_for_cross_attention_shape():
    """Cross attention passes no cache; the tuple must stay a plain 3-tuple."""
    mha = MultiHeadAttention(32, n_head=4, dropout=0.0)
    q = torch.randn(2, 3, 32)
    kv = torch.randn(2, 5, 32)
    out, weights, present = mha(q, kv, kv)
    assert out.shape == (2, 3, 32)
    assert weights.shape == (2, 4, 3, 5)
    assert present is None


def test_sdpa_stateful_dropout():
    q = torch.randn(2, 2, 4, 8)
    k = torch.randn(2, 2, 4, 8)
    v = torch.randn(2, 2, 4, 8)
    dropout = torch.nn.Dropout(0.5)
    dropout.train()
    out, _ = scaled_dot_product_attention(q, k, v, None, dropout)
    assert out.shape == (2, 2, 4, 8)


def test_multihead_shapes_and_dtype():
    mha = MultiHeadAttention(32, 4)
    x = torch.randn(2, 10, 32)
    out, weights, present = mha(x)
    assert out.shape == (2, 10, 32)
    assert weights.shape == (2, 4, 10, 10)
    assert out.dtype == x.dtype
    assert present is None, "cache must not be materialized unless requested"


def test_multihead_returns_cache_only_when_requested():
    mha = MultiHeadAttention(32, 4, dropout=0.0)
    x = torch.randn(2, 10, 32)

    _, _, present = mha(x, use_cache=True)

    assert present is not None
    past_k, past_v = present
    assert past_k.shape == (2, 4, 10, 8)  # batch, head, seq, d_k
    assert past_v.shape == (2, 4, 10, 8)


def test_single_head_with_identity_projections_matches_reference_attention():
    """One head with identity projections must equal ``softmax(QKᵀ/√d)V`` computed
    independently here, which pins the scaling, the softmax and both matmuls."""
    d_model, seq = 8, 5
    mha = MultiHeadAttention(d_model, n_head=1, dropout=0.0)
    torch.manual_seed(0)
    with torch.no_grad():
        for lin in (mha.w_q, mha.w_k, mha.w_v, mha.w_o):
            lin.weight.copy_(torch.eye(d_model))
            lin.bias.zero_()

    x = torch.randn(1, seq, d_model)
    out, weights, _ = mha(x)

    expected_weights = torch.softmax(
        x @ x.transpose(-2, -1) / math.sqrt(d_model), dim=-1
    )
    expected_out = expected_weights @ x

    assert torch.allclose(weights, expected_weights, atol=1e-6)
    assert torch.allclose(out, expected_out, atol=1e-6)


def test_heads_run_in_independent_subspaces_and_concatenate_back():
    """With block-diagonal projections each head sees only its own ``d_k`` slice of
    the model, so head ``h`` must equal standalone attention over that slice and
    the head outputs must reappear in the matching output slices."""
    d_model, n_head, seq, scale = 8, 2, 5, 1.5
    d_k = d_model // n_head
    mha = MultiHeadAttention(d_model, n_head=n_head, dropout=0.0)
    torch.manual_seed(0)

    block = torch.zeros(d_model, d_model)
    for h in range(n_head):
        block[h * d_k : (h + 1) * d_k, h * d_k : (h + 1) * d_k] = torch.eye(d_k) * scale
    with torch.no_grad():
        for lin in (mha.w_q, mha.w_k, mha.w_v):
            lin.weight.copy_(block)
            lin.bias.zero_()
        mha.w_o.weight.copy_(torch.eye(d_model))  # identity merges the heads
        mha.w_o.bias.zero_()

    x = torch.randn(1, seq, d_model)
    out, weights, _ = mha(x)

    for h in range(n_head):
        sl = slice(h * d_k, (h + 1) * d_k)
        q = x[..., sl] * scale
        expected_weights = torch.softmax(q @ q.transpose(-2, -1) / math.sqrt(d_k), dim=-1)
        expected_out = expected_weights @ (x[..., sl] * scale)
        assert torch.allclose(weights[0, h], expected_weights[0], atol=1e-5), h
        assert torch.allclose(out[0, :, sl], expected_out[0], atol=1e-5), h
