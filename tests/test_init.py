"""Tests for the paper's weight initialization (section 3.4).

The paper replaces PyTorch's default init with Xavier uniform. These tests
distinguish the two by their standard deviation, which differs measurably from
the Kaiming-uniform default for the layer shapes used here.
"""
import math

import pytest
import torch

from attention import CausalLM, Transformer, TransformerConfig


def make_config(**overrides):
    cfg = dict(
        vocab_size=1000,
        d_model=64,
        n_head=4,
        n_layers=2,
        d_ff=128,
        max_seq_len=32,
        dropout=0.0,
        pad_id=0,
    )
    cfg.update(overrides)
    return TransformerConfig(**cfg)


@pytest.fixture(params=["transformer", "causal"])
def model(request):
    torch.manual_seed(0)
    cls = Transformer if request.param == "transformer" else CausalLM
    return cls(make_config())


@pytest.mark.parametrize(
    "fan_in,fan_out",
    [(64, 64), (64, 128), (128, 64), (64, 1000), (1000, 64)],
)
def test_xavier_uniform_bound_is_respected(fan_in, fan_out):
    """Xavier uniform draws from U(-b, b) with b = sqrt(6 / (fan_in + fan_out))."""
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    torch.manual_seed(0)
    weight = torch.empty(fan_out, fan_in)
    torch.nn.init.xavier_uniform_(weight)
    assert weight.abs().max().item() <= bound


def test_parameter_matrices_use_xavier_scale(model):
    """Every 2-D parameter should have a std consistent with Xavier uniform,
    i.e. sqrt(2 / (fan_in + fan_out)) for U(-b, b)."""
    checked = 0
    for name, param in model.named_parameters():
        if param.ndim != 2:
            continue
        fan_in, fan_out = param.shape[1], param.shape[0]
        expected = math.sqrt(2.0 / (fan_in + fan_out))
        actual = param.detach().std().item()
        assert actual == pytest.approx(expected, rel=0.15), name
        checked += 1
    assert checked > 0, "no 2-D parameters found"


def test_layers_are_independently_initialized(model):
    """Stacked layers must not share one draw: deep-copying a single template
    layer would leave every layer with identical weights."""
    stack = getattr(model, "encoder", None) or model.blocks
    if len(stack.layers) < 2:
        pytest.skip("model has a single layer")

    first = stack.layers[0].self_attn.w_q.weight
    for layer in stack.layers[1:]:
        assert not torch.equal(first, layer.self_attn.w_q.weight)


def test_linear_biases_are_zero_initialized(model):
    biases = [(n, p) for n, p in model.named_parameters() if n.endswith(".bias")]
    assert biases, "expected bias parameters on the linear layers"
    for name, bias in biases:
        # LayerNorm biases default to zero too; all biases should start at zero
        assert torch.count_nonzero(bias.detach()).item() == 0, name


def test_layer_norm_affine_parameters_keep_their_defaults(model):
    """Xavier applies to weight matrices; LayerNorm keeps weight=1, bias=0."""
    norms = [(n, p) for n, p in model.named_parameters() if "norm" in n]
    assert norms, "expected LayerNorm parameters"
    for name, param in norms:
        if name.endswith("weight"):
            assert torch.allclose(param.detach(), torch.ones_like(param)), name
        else:
            assert torch.count_nonzero(param.detach()).item() == 0, name


def test_initialization_is_reproducible_under_a_seed():
    torch.manual_seed(123)
    a = CausalLM(make_config())
    torch.manual_seed(123)
    b = CausalLM(make_config())
    for (name, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(pa.detach(), pb.detach()), name
