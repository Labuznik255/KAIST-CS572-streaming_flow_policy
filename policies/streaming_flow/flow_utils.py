"""Flow-matching samplers, generic ODE steppers, and history buffer utilities (LeRobot-free)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import TypeVar

import torch
from torch import Tensor

StateT = TypeVar("StateT", Tensor, tuple[Tensor, ...])


def _state_add_scaled(state: StateT, deriv: StateT, scale: float) -> StateT:
    if isinstance(state, Tensor):
        return state + scale * deriv  # type: ignore[return-value]
    return tuple(s + scale * k for s, k in zip(state, deriv, strict=True))  # type: ignore[return-value]


def _rk4_combine(state: StateT, k1: StateT, k2: StateT, k3: StateT, k4: StateT, dt: float) -> StateT:
    if isinstance(state, Tensor):
        # Preserve exact FP evaluation order of original StreamingFlowModel.integrate_actions.
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)  # type: ignore[return-value]
    return tuple(
        s + (dt / 6.0) * (s1 + 2.0 * s2 + 2.0 * s3 + s4)
        for s, s1, s2, s3, s4 in zip(state, k1, k2, k3, k4, strict=True)
    )  # type: ignore[return-value]


def _rk2_combine(state: StateT, k1: StateT, k2: StateT, dt: float) -> StateT:
    if isinstance(state, Tensor):
        return state + (0.5 * dt) * (k1 + k2)  # type: ignore[return-value]
    return tuple(s + (0.5 * dt) * (s1 + s2) for s, s1, s2 in zip(state, k1, k2, strict=True))  # type: ignore[return-value]


def ode_step(
    state: StateT,
    t: float,
    dt: float,
    deriv: Callable[[StateT, float], StateT],
    integrator: str = "rk4",
) -> tuple[StateT, StateT]:
    """Advance ``state`` by ``dt`` using Euler, RK2 (Heun), or classical RK4.

    Supports ``state`` as a single ``Tensor`` or a ``tuple[Tensor, ...]`` (e.g. ``(a, u)``).
    Returns ``(next_state, k1)``.
    """
    if integrator == "rk4":
        k1 = deriv(state, t)
        if isinstance(state, Tensor):
            # Single-tensor path keeps exact arithmetic expression order for bit-for-bit regression.
            k2 = deriv(state + 0.5 * dt * k1, t + 0.5 * dt)  # type: ignore[arg-type]
            k3 = deriv(state + 0.5 * dt * k2, t + 0.5 * dt)  # type: ignore[arg-type]
            k4 = deriv(state + dt * k3, t + dt)  # type: ignore[arg-type]
            next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)  # type: ignore[operator]
            return next_state, k1  # type: ignore[return-value]
        k2 = deriv(_state_add_scaled(state, k1, 0.5 * dt), t + 0.5 * dt)
        k3 = deriv(_state_add_scaled(state, k2, 0.5 * dt), t + 0.5 * dt)
        k4 = deriv(_state_add_scaled(state, k3, dt), t + dt)
        return _rk4_combine(state, k1, k2, k3, k4, dt), k1

    if integrator == "rk2":
        # Heun / explicit trapezoid rule (SPEC §3.1).
        k1 = deriv(state, t)
        k2 = deriv(_state_add_scaled(state, k1, dt), t + dt)
        return _rk2_combine(state, k1, k2, dt), k1

    if integrator == "euler":
        k1 = deriv(state, t)
        return _state_add_scaled(state, k1, dt), k1

    raise ValueError(f"Unsupported integrator={integrator!r}. Expected 'euler', 'rk2', or 'rk4'.")


def sample_cfm_inputs_and_targets(
    xi_t: Tensor,
    dxi_dt: Tensor,
    time: Tensor,
    k: float,
    sigma0: float,
) -> tuple[Tensor, Tensor]:
    """Standard stabilized first-order CFM perturbation and velocity target."""
    sampled_error = sigma0 * torch.exp(-k * time).unsqueeze(-1) * torch.randn_like(xi_t)
    noised_action = xi_t + sampled_error
    target_velocity = -k * sampled_error + dxi_dt
    return noised_action, target_velocity


def sample_pd_cfm_inputs_and_targets(
    xi: Tensor,
    dxi: Tensor,
    ddxi: Tensor,
    time: Tensor,
    omega: float,
    sigma_a: float,
    sigma_u: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Critically damped 2nd-order PD-CFM phase-space samples and acceleration targets."""
    e0 = sigma_a * torch.randn_like(xi)
    ed0 = sigma_u * torch.randn_like(xi)

    decay = torch.exp(-omega * time).unsqueeze(-1)
    t_unsq = time.unsqueeze(-1)
    wt = omega * t_unsq

    e_t = decay * ((1.0 + wt) * e0 + t_unsq * ed0)
    ed_t = decay * (-(omega * wt) * e0 + (1.0 - wt) * ed0)

    a_t = xi + e_t
    u_t = dxi + ed_t
    f_target = ddxi - (omega * omega) * e_t - (2.0 * omega) * ed_t
    return a_t, u_t, f_target


def build_history_features(
    current_action: Tensor,
    history_actions: Tensor,
    representation: str = "absolute",
) -> Tensor:
    """Convert history tensor ``(..., m, D)`` into concatenated conditioning features ``(..., C_hist)``."""
    if history_actions.shape[-2] == 0:
        return current_action.new_zeros((*current_action.shape[:-1], 0))

    if representation == "absolute":
        return history_actions.flatten(start_dim=-2)
    if representation == "relative":
        diffs = current_action.unsqueeze(-2) - history_actions
        return diffs.flatten(start_dim=-2)
    if representation == "both":
        diffs = current_action.unsqueeze(-2) - history_actions
        return torch.cat([history_actions.flatten(start_dim=-2), diffs.flatten(start_dim=-2)], dim=-1)
    raise ValueError(
        f"Unsupported history representation={representation!r}. Expected 'absolute', 'relative', or 'both'."
    )


class HistoryBuffer:
    """Fixed-capacity ``deque(maxlen=m + 1)`` tracking executed actions without cross-chunk off-by-one.

    Stores ``[a_{-m}, ..., a_{-1}, a_0]`` so that ``init_action == a_0 == deque[-1]`` and
    the lag buffer ``B_0 == [deque[-2], ..., deque[-(m+1)]]`` left-padded with ``deque[0]``.
    """

    def __init__(self, history_len: int):
        if history_len < 0:
            raise ValueError(f"history_len must be >= 0, got {history_len}.")
        self.history_len = int(history_len)
        self._deque: deque[Tensor] = deque(maxlen=self.history_len + 1)

    def reset(self) -> None:
        self._deque.clear()

    def push_executed(self, action: Tensor) -> None:
        """Record one executed action ``(B, D)`` or chunk prefix ``(B, T, D)`` in chronological order."""
        if action.ndim == 2:
            action = action.unsqueeze(1)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor with shape (B, D) or (B, T, D), got {tuple(action.shape)}.")
        for step in range(action.shape[1]):
            self._deque.append(action[:, step : step + 1].detach().clone())

    def initial_state_and_buffer(self, fallback_init: Tensor | None = None) -> tuple[Tensor, list[Tensor]]:
        """Return ``(init_action (B, 1, D), [b_1, ..., b_m])`` ordered most-recent-first."""
        if len(self._deque) == 0:
            if fallback_init is None:
                raise RuntimeError("HistoryBuffer is empty and no fallback_init was provided.")
            init_a = fallback_init.unsqueeze(1) if fallback_init.ndim == 2 else fallback_init[:, :1]
            return init_a.detach().clone(), [init_a.detach().clone() for _ in range(self.history_len)]

        init_a = self._deque[-1].clone()
        buf: list[Tensor] = []
        items = list(self._deque)
        for lag in range(1, self.history_len + 1):
            idx = len(items) - 1 - lag
            buf.append(items[max(idx, 0)].clone())
        return init_a, buf
