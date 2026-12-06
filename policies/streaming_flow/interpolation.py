"""Trajectory interpolation and smoothing utilities (LeRobot-free, pure PyTorch)."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

_SPLINE_OPERATOR_CACHE: dict[tuple[int, str, torch.device, torch.dtype], Tensor] = {}
_SAVGOL_KERNEL_CACHE: dict[tuple[int, int, torch.device, torch.dtype], Tensor] = {}


def linearly_interpolate_trajectory(actions: Tensor, time: Tensor) -> tuple[Tensor, Tensor]:
    """Piecewise-linear interpolation on uniform knots in ``[0, 1]``."""
    batch_size, seq_len, action_dim = actions.shape
    if seq_len <= 1:
        if time.ndim == 1:
            zeros = torch.zeros((batch_size, action_dim), dtype=actions.dtype, device=actions.device)
            return actions[:, 0, :], zeros

        xi_t = actions[:, None, 0, :].expand(batch_size, time.shape[1], action_dim)
        zeros = torch.zeros_like(xi_t)
        return xi_t, zeros

    scaled_t = time * (seq_len - 1)
    lower = scaled_t.floor().long().clamp(0, seq_len - 2)
    upper = (lower + 1).clamp(0, seq_len - 1)
    lam = (scaled_t - lower.float()).unsqueeze(-1)

    batch_index = torch.arange(batch_size, device=actions.device)
    if time.ndim == 2:
        batch_index = batch_index[:, None]
    xi_lower = actions[batch_index, lower, :]
    xi_upper = actions[batch_index, upper, :]

    xi_t = xi_lower + lam * (xi_upper - xi_lower)
    dxi_dt = (xi_upper - xi_lower) * (seq_len - 1)
    return xi_t, dxi_dt


def _get_spline_moment_operator(
    seq_len: int,
    bc_type: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Return cached ``(L, L)`` matrix mapping knot values ``y`` to knot moments ``M = S''``."""
    if bc_type not in {"natural", "not-a-knot"}:
        raise ValueError(f"Unsupported bc_type={bc_type!r}. Expected 'natural' or 'not-a-knot'.")

    key = (seq_len, bc_type, device, dtype)
    if key in _SPLINE_OPERATOR_CACHE:
        return _SPLINE_OPERATOR_CACHE[key]

    h = 1.0 / (seq_len - 1)
    scale = 6.0 / (h * h)

    if seq_len == 3 and bc_type == "not-a-knot":
        # Unique quadratic interpolant through 3 points: constant second derivative M = (y2 - 2*y1 + y0)/h^2.
        row = torch.tensor([1.0, -2.0, 1.0], device=device, dtype=torch.float64) * (1.0 / (h * h))
        op = row.unsqueeze(0).expand(3, 3).to(dtype=dtype).contiguous()
        _SPLINE_OPERATOR_CACHE[key] = op
        return op

    a_mat = torch.zeros((seq_len, seq_len), device=device, dtype=torch.float64)
    b_mat = torch.zeros((seq_len, seq_len), device=device, dtype=torch.float64)

    for j in range(1, seq_len - 1):
        a_mat[j, j - 1] = 1.0
        a_mat[j, j] = 4.0
        a_mat[j, j + 1] = 1.0
        b_mat[j, j - 1] = scale
        b_mat[j, j] = -2.0 * scale
        b_mat[j, j + 1] = scale

    if bc_type == "natural":
        a_mat[0, 0] = 1.0
        a_mat[seq_len - 1, seq_len - 1] = 1.0
    else:  # not-a-knot (seq_len >= 4)
        a_mat[0, 0] = 1.0
        a_mat[0, 1] = -2.0
        a_mat[0, 2] = 1.0
        a_mat[seq_len - 1, seq_len - 3] = 1.0
        a_mat[seq_len - 1, seq_len - 2] = -2.0
        a_mat[seq_len - 1, seq_len - 1] = 1.0

    # Cached solve avoids per-step linear solves on batched spline fitting.
    op = torch.linalg.solve(a_mat, b_mat).to(dtype=dtype).contiguous()
    _SPLINE_OPERATOR_CACHE[key] = op
    return op


def cubic_spline_interpolate_trajectory(
    actions: Tensor,
    time: Tensor,
    bc_type: str = "natural",
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate C^2 cubic spline position, velocity, and acceleration on uniform knots in ``[0, 1]``.

    Args:
        actions: Knot tensor of shape ``(B, L, D)``.
        time: Query times in ``[0, 1]`` of shape ``(B,)`` or ``(B, Q)``.
        bc_type: Boundary condition, ``"natural"`` (default) or ``"not-a-knot"``.

    Returns:
        Tuple ``(xi, dxi, ddxi)`` with shape ``(B, D)`` or ``(B, Q, D)``.
    """
    if bc_type not in {"natural", "not-a-knot"}:
        raise ValueError(f"Unsupported bc_type={bc_type!r}. Expected 'natural' or 'not-a-knot'.")

    batch_size, seq_len, action_dim = actions.shape
    squeeze_query = time.ndim == 1
    if squeeze_query:
        time_q = time.unsqueeze(1)
    elif time.ndim == 2:
        time_q = time
    else:
        raise ValueError(f"`time` must have shape (B,) or (B, Q), got {tuple(time.shape)}.")

    num_queries = time_q.shape[1]
    if seq_len <= 1:
        xi = actions[:, 0:1, :].expand(batch_size, num_queries, action_dim).clone()
        zeros = torch.zeros_like(xi)
        return (xi.squeeze(1), zeros.squeeze(1), zeros.squeeze(1)) if squeeze_query else (xi, zeros, zeros)

    if seq_len == 2:
        h = 1.0
        slope = (actions[:, 1:2, :] - actions[:, 0:1, :]) / h
        tau = time_q.to(dtype=actions.dtype).unsqueeze(-1)
        xi = actions[:, 0:1, :] + slope * tau
        dxi = slope.expand(batch_size, num_queries, action_dim).clone()
        ddxi = torch.zeros_like(xi)
        return (xi.squeeze(1), dxi.squeeze(1), ddxi.squeeze(1)) if squeeze_query else (xi, dxi, ddxi)

    if bc_type == "not-a-knot" and seq_len < 3:
        raise ValueError(f"not-a-knot spline requires seq_len >= 3, got {seq_len}.")

    op = _get_spline_moment_operator(seq_len, bc_type, actions.device, actions.dtype)
    # moments M has shape (B, L, D)
    moments = torch.matmul(op, actions)

    h = 1.0 / (seq_len - 1)
    scaled_t = time_q.to(dtype=actions.dtype) * (seq_len - 1)
    seg = scaled_t.floor().long().clamp(0, seq_len - 2)
    tau = (time_q.to(dtype=actions.dtype) - seg.to(dtype=actions.dtype) * h).unsqueeze(-1)

    batch_idx = torch.arange(batch_size, device=actions.device)[:, None]
    y_lo = actions[batch_idx, seg, :]
    y_hi = actions[batch_idx, seg + 1, :]
    m_lo = moments[batch_idx, seg, :]
    m_hi = moments[batch_idx, seg + 1, :]

    b_coeff = (y_hi - y_lo) / h - (h / 6.0) * (2.0 * m_lo + m_hi)
    d_coeff = (m_hi - m_lo) / (6.0 * h)
    c_half = 0.5 * m_lo

    tau2 = tau * tau
    xi = y_lo + b_coeff * tau + c_half * tau2 + d_coeff * (tau2 * tau)
    dxi = b_coeff + m_lo * tau + (3.0 * d_coeff) * tau2
    ddxi = m_lo + (6.0 * d_coeff) * tau

    if squeeze_query:
        return xi.squeeze(1), dxi.squeeze(1), ddxi.squeeze(1)
    return xi, dxi, ddxi


def _get_savgol_kernel(window: int, polyorder: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    key = (window, polyorder, device, dtype)
    if key in _SAVGOL_KERNEL_CACHE:
        return _SAVGOL_KERNEL_CACHE[key]

    half = window // 2
    offsets = torch.arange(-half, half + 1, device=device, dtype=torch.float64)
    powers = torch.arange(polyorder + 1, device=device, dtype=torch.float64)
    vandermonde = offsets[:, None] ** powers[None, :]
    kernel = torch.linalg.pinv(vandermonde)[0].to(dtype=dtype).contiguous()
    _SAVGOL_KERNEL_CACHE[key] = kernel
    return kernel


def smooth_trajectory(
    actions: Tensor,
    method: str = "none",
    window: int = 5,
    polyorder: int = 2,
) -> Tensor:
    """Apply optional pure-PyTorch trajectory smoothing along the time dimension."""
    if method == "none":
        return actions
    if method != "savgol":
        raise ValueError(f"Unsupported smoothing method={method!r}. Expected 'none' or 'savgol'.")
    if window < 3 or window % 2 == 0:
        raise ValueError(f"Savitzky-Golay window must be an odd integer >= 3, got {window}.")
    if polyorder < 0 or polyorder >= window:
        raise ValueError(f"polyorder must satisfy 0 <= polyorder < window, got {polyorder} (window={window}).")

    seq_len = actions.shape[1]
    if seq_len < 2:
        return actions

    half = window // 2
    kernel = _get_savgol_kernel(window, polyorder, actions.device, actions.dtype)
    action_dim = actions.shape[2]
    weight = kernel.view(1, 1, window).expand(action_dim, 1, window)

    x = actions.transpose(1, 2)  # (B, D, L)
    # Replicate boundary padding supports sequences shorter than window cleanly via repeated pad if needed.
    if seq_len <= half:
        for _ in range(half):
            x = F.pad(x, (1, 1), mode="replicate")
    else:
        x = F.pad(x, (half, half), mode="replicate")
    smoothed = F.conv1d(x, weight, groups=action_dim)
    return smoothed.transpose(1, 2).contiguous()
