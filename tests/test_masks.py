"""Tests for attention-mask helpers."""
import pytest
import torch

from attention.utils import (
    build_cached_self_attention_mask,
    build_cross_attention_mask,
    build_self_attention_mask,
    make_causal_mask,
    make_padding_mask,
)


def test_make_padding_mask():
    tokens = torch.tensor([[1, 2, 0, 0], [3, 0, 0, 0]])
    mask = make_padding_mask(tokens, pad_id=0)
    expected = torch.tensor([[True, True, False, False], [True, False, False, False]])
    assert torch.equal(mask, expected)


def test_make_causal_mask_lower_triangular():
    m = make_causal_mask(4)
    assert torch.equal(m, torch.tril(torch.ones(4, 4, dtype=torch.bool)))


def test_self_attention_mask_non_causal_masks_padding_column():
    tokens = torch.tensor([[1, 2, 0]])
    m = build_self_attention_mask(tokens, 0, causal=False)
    assert m.shape == (1, 1, 3, 3)
    # key position 2 is padding -> masked out for every query
    assert not m[0, 0, :, 2].any()
    assert m[0, 0, 0, 0] and m[0, 0, 0, 1]


def test_self_attention_mask_causal_blocks_future():
    tokens = torch.tensor([[1, 2, 3]])
    m = build_self_attention_mask(tokens, 0, causal=True)
    assert m.shape == (1, 1, 3, 3)
    assert not m[0, 0, 0, 1]  # query 0 cannot attend to key 1
    assert not m[0, 0, 0, 2]
    assert not m[0, 0, 1, 2]
    assert m[0, 0, 1, 1]  # query 1 can attend to key 1
    assert m[0, 0, 2, 2]


def test_cross_attention_mask_masks_padding():
    src = torch.tensor([[1, 2, 0, 0]])
    m = build_cross_attention_mask(src, 0)
    assert m.shape == (1, 1, 1, 4)
    assert m[0, 0, 0, 0] and m[0, 0, 0, 1]
    assert not m[0, 0, 0, 2] and not m[0, 0, 0, 3]


def test_cached_mask_is_one_query_row_over_all_keys():
    tokens = torch.tensor([[1, 2, 3, 4]])
    m = build_cached_self_attention_mask(tokens, 0, past_len=3)
    # one new position, four keys in total
    assert m.shape == (1, 1, 1, 4)
    assert m[0, 0, 0].tolist() == [True, True, True, True]


def test_cached_mask_excludes_future_and_padding_keys():
    # 4 tokens with 2 cached leaves 2 new query rows (absolute positions 2 and 3)
    tokens = torch.tensor([[1, 2, 3, 4]])
    m = build_cached_self_attention_mask(tokens, 0, past_len=2)
    assert m.shape == (1, 1, 2, 4)
    # row 0 is position 2, so key 3 is still in the future
    assert m[0, 0, 0].tolist() == [True, True, True, False]
    # row 1 is position 3 and may attend to every key
    assert m[0, 0, 1].tolist() == [True, True, True, True]

    padded = torch.tensor([[1, 2, 0, 4]])
    m = build_cached_self_attention_mask(padded, 0, past_len=2)
    # key 2 is padding and stays masked for every query, past or present
    assert m[0, 0, 0].tolist() == [True, True, False, False]
    assert m[0, 0, 1].tolist() == [True, True, False, True]


def test_cached_mask_matches_the_square_mask_row_by_row():
    """The cached mask must equal the last rows of the square causal mask."""
    tokens = torch.tensor([[1, 2, 0, 4, 5]])
    square = build_self_attention_mask(tokens, 0, causal=True)
    for past_len in range(tokens.size(1)):
        cached = build_cached_self_attention_mask(tokens, 0, past_len=past_len)
        expected = square[:, :, -tokens.size(1) + past_len :, :]
        assert torch.equal(cached, expected), past_len


def test_cached_mask_rejects_bad_lengths():
    tokens = torch.tensor([[1, 2, 3]])
    with pytest.raises(ValueError, match="at least one new token"):
        build_cached_self_attention_mask(tokens, 0, past_len=3)
    with pytest.raises(ValueError, match="non-negative"):
        build_cached_self_attention_mask(tokens, 0, past_len=-1)


def test_cached_mask_defaults_to_tokens_device():
    """Using meta tensors verifies device alignment without requiring a GPU."""
    tokens = torch.empty((2, 4), dtype=torch.long, device="meta")
    mask = build_cached_self_attention_mask(tokens, 0, past_len=3)
    assert mask.device == tokens.device
    assert mask.shape == (2, 1, 1, 4)
