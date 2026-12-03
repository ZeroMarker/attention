"""Position-wise feed-forward network used inside encoder and decoder layers."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionwiseFeedForward(nn.Module):
    """A position-wise feed-forward network applied independently per token.

    For ``"relu"`` and ``"gelu"``:
    ``FFN(x) = linear2(dropout(activation(linear1(x))))``

    For ``"swiglu"`` (Shazeer, 2020; LLaMA-style gated MLP):
    ``FFN(x) = w_down(dropout(silu(w_gate(x)) * w_up(x)))``
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.activation_name = activation
        self.dropout = nn.Dropout(dropout)
        if activation == "swiglu":
            self.w_gate = nn.Linear(d_model, d_ff, bias=False)
            self.w_up = nn.Linear(d_model, d_ff, bias=False)
            self.w_down = nn.Linear(d_ff, d_model, bias=False)
        elif activation in {"relu", "gelu"}:
            self.linear1 = nn.Linear(d_model, d_ff)
            self.linear2 = nn.Linear(d_ff, d_model)
            self.activation = {"relu": nn.ReLU(), "gelu": nn.GELU()}[activation]
        else:
            raise ValueError(f"unsupported activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "swiglu":
            return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))
        return self.linear2(self.dropout(self.activation(self.linear1(x))))
