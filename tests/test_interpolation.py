"""Unit tests for LeRobot-free trajectory interpolation and smoothing (SPEC §3.4)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.interpolate import CubicSpline

from policies.streaming_flow.interpolation import (
    cubic_spline_interpolate_trajectory,
    linearly_interpolate_trajectory,
    smooth_trajectory,
)


def _reference_linear_interp(actions: torch.Tensor, time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, _dim = actions.shape
    scaled_t = time * (seq_len - 1)
    lower = scaled_t.floor().long().clamp(0, seq_len - 2)
    upper = (lower + 1).clamp(0, seq_len - 1)
    lam = (scaled_t - lower.float()).unsqueeze(-1)
    batch_index = torch.arange(bsz, device=actions.device)
    if time.ndim == 2:
        batch_index = batch_index[:, None]
    xi_lo = actions[batch_index, lower, :]
    xi_hi = actions[batch_index, upper, :]
    return xi_lo + lam * (xi_hi - xi_lo), (xi_hi - xi_lo) * (seq_len - 1)


@pytest.mark.parametrize("shape_mode", ["1d_time", "2d_time"])
def test_linear_interpolation_matches_knots_and_slopes(shape_mode):
    torch.manual_seed(0)
    actions = torch.randn(4, 17, 3)
    if shape_mode == "1d_time":
        time = torch.rand(4)
    else:
        time = torch.rand(4, 9)

    xi, dxi = linearly_interpolate_trajectory(actions, time)
    ref_xi, ref_dxi = _reference_linear_interp(actions, time)
    assert torch.equal(xi, ref_xi)
    assert torch.equal(dxi, ref_dxi)

    # Exact knot recovery at interior knots
    knots = torch.linspace(0.0, 1.0, 17).unsqueeze(0).expand(4, 17)
    xi_k, _ = linearly_interpolate_trajectory(actions, knots)
    assert torch.allclose(xi_k, actions, atol=1e-6)


@pytest.mark.parametrize("bc_type", ["natural", "not-a-knot"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_cubic_spline_matches_scipy_and_knots(bc_type, dtype):
    torch.manual_seed(42)
    B, L, D = 5, 33, 2
    actions = torch.randn(B, L, D, dtype=dtype)
    t_knots = np.linspace(0.0, 1.0, L)

    # Batched (B, Q) query including boundaries and interior points
    time_2d = torch.rand(B, 11, dtype=dtype)
    time_2d[:, 0] = 0.0
    time_2d[:, -1] = 1.0
    xi, dxi, ddxi = cubic_spline_interpolate_trajectory(actions, time_2d, bc_type=bc_type)

    atol = 1e-10 if dtype == torch.float64 else 2e-4
    for b in range(B):
        cs = CubicSpline(t_knots, actions[b].numpy(), axis=0, bc_type=bc_type)
        q = time_2d[b].numpy()
        assert np.allclose(xi[b].numpy(), cs(q), atol=atol)
        assert np.allclose(dxi[b].numpy(), cs(q, 1), atol=atol * 5)
        assert np.allclose(ddxi[b].numpy(), cs(q, 2), atol=atol * 50)

    # Knot values match actions
    t_k = torch.linspace(0.0, 1.0, L, dtype=dtype).unsqueeze(0).expand(B, L)
    xi_k, _, _ = cubic_spline_interpolate_trajectory(actions, t_k, bc_type=bc_type)
    assert torch.allclose(xi_k, actions, atol=atol)

    # Batched (B,) matches slice of (B, Q)
    t_1d = time_2d[:, 3]
    xi_1d, dxi_1d, ddxi_1d = cubic_spline_interpolate_trajectory(actions, t_1d, bc_type=bc_type)
    assert torch.allclose(xi_1d, xi[:, 3, :], atol=1e-7)
    assert torch.allclose(dxi_1d, dxi[:, 3, :], atol=1e-7)
    assert torch.allclose(ddxi_1d, ddxi[:, 3, :], atol=1e-7)


def test_cubic_spline_reproduces_cubic_polynomial_not_a_knot():
    B, L, D = 3, 33, 2
    t_grid = torch.linspace(0.0, 1.0, L, dtype=torch.float64)[None, :, None]
    torch.manual_seed(7)
    a0 = torch.randn(B, 1, D, dtype=torch.float64)
    a1 = torch.randn(B, 1, D, dtype=torch.float64)
    a2 = torch.randn(B, 1, D, dtype=torch.float64)
    a3 = torch.randn(B, 1, D, dtype=torch.float64)

    actions = a0 + a1 * t_grid + a2 * (t_grid**2) + a3 * (t_grid**3)
    t_query = torch.linspace(0.02, 0.98, 25, dtype=torch.float64).unsqueeze(0).expand(B, 25)
    tq = t_query.unsqueeze(-1)
    true_xi = a0 + a1 * tq + a2 * (tq**2) + a3 * (tq**3)
    true_dxi = a1 + 2.0 * a2 * tq + 3.0 * a3 * (tq**2)
    true_ddxi = 2.0 * a2 + 6.0 * a3 * tq

    xi, dxi, ddxi = cubic_spline_interpolate_trajectory(actions, t_query, bc_type="not-a-knot")
    assert torch.allclose(xi, true_xi, atol=1e-10)
    assert torch.allclose(dxi, true_dxi, atol=1e-9)
    assert torch.allclose(ddxi, true_ddxi, atol=1e-8)


@pytest.mark.parametrize("bc_type", ["natural", "not-a-knot"])
def test_cubic_spline_c2_continuity_and_finite_diff(bc_type):
    torch.manual_seed(11)
    B, L, D = 2, 17, 2
    actions = torch.randn(B, L, D, dtype=torch.float64)
    # C^2 continuity across interior knots
    eps_cont = 1e-9
    interior_knots = torch.linspace(0.0, 1.0, L, dtype=torch.float64)[1:-1]
    t_left = (interior_knots - eps_cont).unsqueeze(0).expand(B, -1)
    t_right = (interior_knots + eps_cont).unsqueeze(0).expand(B, -1)
    xi_l, dxi_l, ddxi_l = cubic_spline_interpolate_trajectory(actions, t_left, bc_type=bc_type)
    xi_r, dxi_r, ddxi_r = cubic_spline_interpolate_trajectory(actions, t_right, bc_type=bc_type)
    assert torch.allclose(xi_l, xi_r, atol=1e-6)
    assert torch.allclose(dxi_l, dxi_r, atol=1e-4)
    assert torch.allclose(ddxi_l, ddxi_r, atol=1e-3)

    # Central finite difference derivative verification at off-knot points
    eps = 1e-6
    t_mid = torch.tensor([[0.17, 0.53, 0.81], [0.22, 0.44, 0.91]], dtype=torch.float64)
    xi_p, dxi_p, _ = cubic_spline_interpolate_trajectory(actions, t_mid + eps, bc_type=bc_type)
    xi_m, dxi_m, _ = cubic_spline_interpolate_trajectory(actions, t_mid - eps, bc_type=bc_type)
    _, dxi, ddxi = cubic_spline_interpolate_trajectory(actions, t_mid, bc_type=bc_type)
    assert torch.allclose((xi_p - xi_m) / (2 * eps), dxi, atol=1e-6)
    assert torch.allclose((dxi_p - dxi_m) / (2 * eps), ddxi, atol=1e-5)


def test_smooth_trajectory_savgol():
    B, L, D = 4, 33, 2
    t = torch.linspace(0.0, 1.0, L)[None, :, None]
    quad = 1.5 - 2.0 * t + 0.7 * (t**2)
    quad = quad.expand(B, L, D).clone()

    # Identity mode
    assert torch.equal(smooth_trajectory(quad, method="none"), quad)

    # Savitzky-Golay (window=5, polyorder=2) preserves interior quadratic points exactly
    smoothed = smooth_trajectory(quad, method="savgol", window=5, polyorder=2)
    assert torch.allclose(smoothed[:, 2:-2, :], quad[:, 2:-2, :], atol=1e-5)

    # Reduces high-frequency Gaussian noise variance
    torch.manual_seed(99)
    noisy = quad + 0.1 * torch.randn_like(quad)
    denoised = smooth_trajectory(noisy, method="savgol", window=5, polyorder=2)
    mse_noisy = (noisy - quad).pow(2).mean()
    mse_denoised = (denoised - quad).pow(2).mean()
    assert mse_denoised < 0.6 * mse_noisy
