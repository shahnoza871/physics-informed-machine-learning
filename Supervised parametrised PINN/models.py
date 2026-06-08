"""Neural-network models for the parametrized stenosis PINN.

The model maps normalized physical coordinates [x, y, s] to normalized
outputs [u, v, p].  The scaling/unscaling is handled in training.py and
prediction.py so that the same model can be trained with supervised data and
Navier-Stokes residuals.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def make_activation(name: str) -> nn.Module:
    """Create an activation module by name."""
    name = name.lower().strip()
    if name == "tanh":
        return nn.Tanh()
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation: {name}")


class MLP(nn.Module):
    """Simple fully-connected network."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int, depth: int, activation: str):
        super().__init__()
        layers: list[nn.Module] = []
        last = in_dim
        for _ in range(depth):
            layers.append(nn.Linear(last, hidden))
            layers.append(make_activation(activation))
            last = hidden
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ParamStenosisPINN(nn.Module):
    """Parametrized velocity-pressure network.

    Input:
        normalized [x, y, s]

    Output:
        normalized [u, v, p]

    Compared with the original supervised notebook, this version predicts the
    transverse velocity v as well as u and p.  That is necessary for the
    Navier-Stokes residuals and wall/inlet boundary conditions.
    """

    def __init__(self, hidden: int, depth: int, activation: str):
        super().__init__()
        self.net = MLP(3, 3, hidden, depth, activation)

    def forward(self, xys_norm: torch.Tensor) -> torch.Tensor:
        return self.net(xys_norm)

    def pred_norm(self, xys_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward(xys_norm)
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]
