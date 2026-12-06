"""Shared MLP velocity/acceleration backbone for the toy benchmark (SPEC §6.2)."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class SinusoidalTimeEmbedding(nn.Module):
    """64-dim sinusoidal time embedding matching AdaptiveStreamingFlowUnet (scale=100.0)."""

    def __init__(self, dim: int = 64, max_period: float = 10000.0, scale: float = 100.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"SinusoidalTimeEmbedding dim must be even, got {dim}.")
        self.dim = dim
        self.scale = float(scale)
        half = dim // 2
        freqs = torch.exp(
            torch.arange(half, dtype=torch.float32) * -(math.log(max_period) / max(half - 1, 1))
        )
        self.register_buffer("freqs", freqs, persistent=True)

    def forward(self, t: Tensor) -> Tensor:
        t_flat = t.reshape(-1, 1).float() * self.scale
        args = t_flat * self.freqs.to(device=t.device, dtype=torch.float32)[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ToyVelocityMLP(nn.Module):
    """Shared 3x256 Mish MLP conditioned on concatenated state features and sinusoidal time."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        time_emb_dim: int = 64,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.time_emb = SinusoidalTimeEmbedding(dim=time_emb_dim)

        layers: list[nn.Module] = []
        in_features = input_dim + time_emb_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.Mish())
            in_features = hidden_dim
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, state_feat: Tensor, t: Tensor) -> Tensor:
        if t.ndim == 0 or t.shape[0] == 1 and state_feat.shape[0] > 1:
            t = t.expand(state_feat.shape[0])
        t_feat = self.time_emb(t)
        return self.net(torch.cat([state_feat, t_feat], dim=-1))
