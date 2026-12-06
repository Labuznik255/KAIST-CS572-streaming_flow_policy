"""Synthetic crossing datasets for the toy benchmark (SPEC §6.1)."""

from __future__ import annotations

import math

import torch
from torch import Tensor

T1_NORM_CONST = 4.0 / (3.0 * math.sqrt(3.0))  # max_{t in [0,1]} |sin(2*pi*t) * sin(pi*t)|


def eval_analytical(
    task: str,
    t: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return exact ``(xi, dxi, ddxi)`` templates of shape ``(2, *t.shape, D)`` on ``t in [0, 1]``."""
    pi = math.pi
    if task == "T1":
        # xi_+(t) = (1/c) * sin(2*pi*t) * sin(pi*t) = (1/(2c)) * (cos(pi*t) - cos(3*pi*t))
        inv_2c = 0.5 / T1_NORM_CONST
        pos = inv_2c * (torch.cos(pi * t) - torch.cos(3.0 * pi * t))
        vel = inv_2c * (-pi * torch.sin(pi * t) + 3.0 * pi * torch.sin(3.0 * pi * t))
        acc = inv_2c * (-(pi**2) * torch.cos(pi * t) + 9.0 * (pi**2) * torch.cos(3.0 * pi * t))
        xi = torch.stack([pos, -pos], dim=0).unsqueeze(-1)
        dxi = torch.stack([vel, -vel], dim=0).unsqueeze(-1)
        ddxi = torch.stack([acc, -acc], dim=0).unsqueeze(-1)
        return xi, dxi, ddxi

    if task == "T1-sin":
        pos = torch.sin(2.0 * pi * t)
        vel = 2.0 * pi * torch.cos(2.0 * pi * t)
        acc = -4.0 * (pi**2) * torch.sin(2.0 * pi * t)
        xi = torch.stack([pos, -pos], dim=0).unsqueeze(-1)
        dxi = torch.stack([vel, -vel], dim=0).unsqueeze(-1)
        ddxi = torch.stack([acc, -acc], dim=0).unsqueeze(-1)
        return xi, dxi, ddxi

    if task == "T2":
        x = -1.0 + 2.0 * t
        vx = torch.full_like(t, 2.0)
        zeros = torch.zeros_like(t)
        branch0 = torch.stack([x, x], dim=-1)
        branch1 = torch.stack([x, -x], dim=-1)
        vel0 = torch.stack([vx, vx], dim=-1)
        vel1 = torch.stack([vx, -vx], dim=-1)
        acc0 = torch.stack([zeros, zeros], dim=-1)
        xi = torch.stack([branch0, branch1], dim=0)
        dxi = torch.stack([vel0, vel1], dim=0)
        ddxi = torch.stack([acc0, acc0], dim=0)
        return xi, dxi, ddxi

    if task == "T3":
        x = -1.0 + 2.0 * t
        y0 = 0.75 * torch.sin(2.0 * pi * t) + 0.25 * (1.0 - 2.0 * t)
        # Ensure crossing at t=0.5 with non-zero angles
        y0 = -0.8 * torch.cos(pi * t) * torch.sin(pi * t) * 2.0 + (-1.0 + 2.0 * t) * 0.5
        # Simpler smooth non-collinear crossing at (0, 0) at t=0.5:
        y = torch.sin(pi * (t - 0.5))
        dy = pi * torch.cos(pi * (t - 0.5))
        ddy = -(pi**2) * torch.sin(pi * (t - 0.5))
        vx = torch.full_like(t, 2.0)
        zeros = torch.zeros_like(t)
        xi = torch.stack([torch.stack([x, y], dim=-1), torch.stack([x, -y], dim=-1)], dim=0)
        dxi = torch.stack([torch.stack([vx, dy], dim=-1), torch.stack([vx, -dy], dim=-1)], dim=0)
        ddxi = torch.stack([torch.stack([zeros, ddy], dim=-1), torch.stack([zeros, -ddy], dim=-1)], dim=0)
        return xi, dxi, ddxi

    raise ValueError(f"Unknown toy task={task!r}. Expected 'T1', 'T1-sin', 'T2', or 'T3'.")


def task_action_dim(task: str) -> int:
    if task in {"T1", "T1-sin"}:
        return 1
    if task in {"T2", "T3"}:
        return 2
    raise ValueError(f"Unknown toy task={task!r}.")


def get_templates(task: str, L: int = 33, dtype: torch.dtype = torch.float32) -> Tensor:
    """Return clean templates of shape ``(2, L, D)`` on uniform grid in ``[0, 1]``."""
    t = torch.linspace(0.0, 1.0, L, dtype=dtype)
    xi, _, _ = eval_analytical(task, t)
    return xi


def sample_demo_batch(
    task: str,
    batch_size: int,
    L: int = 33,
    jitter_std: float = 0.0,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Sample a balanced batch of demonstration trajectories ``(B, L, D)`` and mode labels ``(B,)``."""
    templates = get_templates(task, L=L, dtype=dtype)
    modes = torch.randint(0, 2, (batch_size,), generator=generator)
    trajectories = templates[modes].clone()
    if jitter_std > 0.0:
        noise = torch.randn(trajectories.shape, generator=generator, dtype=dtype) * jitter_std
        trajectories = trajectories + noise
    return trajectories, modes


def sample_initial_state(
    task: str,
    n_samples: int,
    sigma_a: float,
    sigma_u: float = 0.0,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample multimodal initial state ``(a0, u0, mode_ids)`` per SPEC §5.5 & §6.2."""
    t0 = torch.zeros((), dtype=dtype)
    xi0, dxi0, _ = eval_analytical(task, t0)  # (2, D)
    modes = torch.randint(0, 2, (n_samples,), generator=generator)
    eps_a = torch.randn((n_samples, xi0.shape[-1]), generator=generator, dtype=dtype)
    a0 = xi0[modes] + sigma_a * eps_a
    eps_u = torch.randn((n_samples, dxi0.shape[-1]), generator=generator, dtype=dtype)
    u0 = dxi0[modes] + sigma_u * eps_u
    return a0, u0, modes
