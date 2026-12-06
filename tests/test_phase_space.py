"""Unit tests for Method B PD-CFM phase-space flow (SPEC §5.6)."""

from __future__ import annotations

import torch

from policies.streaming_flow.flow_utils import ode_step, sample_pd_cfm_inputs_and_targets
from policies.streaming_flow.interpolation import cubic_spline_interpolate_trajectory, smooth_trajectory
from toy.datasets import eval_analytical, get_templates
from toy.evaluate import evaluate_rollouts
from toy.methods.phase_space import PhaseSpaceToyMethod


def _transition_matrix(t: float, omega: float) -> torch.Tensor:
    wt = omega * t
    decay = torch.exp(torch.tensor(-wt, dtype=torch.float64))
    return decay * torch.tensor(
        [
            [1.0 + wt, t],
            [-omega * omega * t, 1.0 - wt],
        ],
        dtype=torch.float64,
    )


def test_phi_identity_and_matrix_exp():
    omega = 5.0
    phi0 = _transition_matrix(0.0, omega)
    assert torch.allclose(phi0, torch.eye(2, dtype=torch.float64), atol=1e-12)

    gen = torch.tensor([[0.0, 1.0], [-omega * omega, -2.0 * omega]], dtype=torch.float64)
    for t in (0.1, 0.37, 0.5, 1.0):
        phi_t = _transition_matrix(t, omega)
        exp_t = torch.linalg.matrix_exp(gen * t)
        assert torch.allclose(phi_t, exp_t, atol=1e-10)


def test_closed_form_error_satisfies_ode_and_zero_noise_recovery():
    omega = 5.0
    t = torch.tensor([0.2, 0.5, 0.85], dtype=torch.float64)
    eps = 1e-5
    e0 = torch.tensor([[0.12], [-0.07], [0.05]], dtype=torch.float64)
    ed0 = torch.tensor([[-0.35], [0.22], [-0.11]], dtype=torch.float64)

    def eval_e(tau: torch.Tensor):
        dec = torch.exp(-omega * tau).unsqueeze(-1)
        wt = (omega * tau).unsqueeze(-1)
        tu = tau.unsqueeze(-1)
        e = dec * ((1.0 + wt) * e0 + tu * ed0)
        ed = dec * (-(omega * wt) * e0 + (1.0 - wt) * ed0)
        return e, ed

    e_t, ed_t = eval_e(t)
    e_p, ed_p = eval_e(t + eps)
    e_m, ed_m = eval_e(t - eps)
    fd_ed = (e_p - e_m) / (2 * eps)
    fd_edd = (ed_p - ed_m) / (2 * eps)
    assert torch.allclose(fd_ed, ed_t, atol=1e-6)
    assert torch.allclose(fd_edd + 2.0 * omega * ed_t + (omega**2) * e_t, torch.zeros_like(e_t), atol=1e-5)

    # Zero noise yields exact ddxi target and constant-accel / constant-vel recovery
    xi = torch.randn(4, 2)
    dxi = torch.randn(4, 2)
    ddxi = torch.randn(4, 2)
    a_t, u_t, f_tgt = sample_pd_cfm_inputs_and_targets(
        xi, dxi, ddxi, torch.rand(4), omega=omega, sigma_a=0.0, sigma_u=0.0
    )
    assert torch.allclose(a_t, xi)
    assert torch.allclose(u_t, dxi)
    assert torch.allclose(f_tgt, ddxi)


def test_empirical_covariance_matches_phi_sigma_phi_t():
    torch.manual_seed(0)
    omega = 5.0
    sigma_a = 0.08
    sigma_u = 0.40
    t_val = 0.35
    N = 20000

    xi = torch.zeros(N, 1)
    dxi = torch.zeros(N, 1)
    ddxi = torch.zeros(N, 1)
    t = torch.full((N,), t_val)
    a_t, u_t, _ = sample_pd_cfm_inputs_and_targets(
        xi, dxi, ddxi, t, omega=omega, sigma_a=sigma_a, sigma_u=sigma_u
    )
    samples = torch.cat([a_t, u_t], dim=-1).double()  # (N, 2)
    emp_cov = (samples.T @ samples) / N

    phi = _transition_matrix(t_val, omega)
    sig0 = torch.diag(torch.tensor([sigma_a**2, sigma_u**2], dtype=torch.float64))
    exact_cov = phi @ sig0 @ phi.T
    assert torch.allclose(emp_cov, exact_cov, rtol=0.06, atol=1e-4)


def test_coupled_rk4_harmonic_oscillator_and_oracle_crossing():
    # 1. Linear harmonic oscillator exactness & RK4 < RK2 < Euler error
    alpha = 4.0
    L = 33
    dt = 1.0 / (L - 1)
    errs = {}
    for integrator in ("euler", "rk2", "rk4"):
        a = torch.tensor([[1.0]], dtype=torch.float64)
        u = torch.tensor([[0.0]], dtype=torch.float64)
        state = (a, u)
        for step in range(L - 1):
            state, _ = ode_step(
                state,
                step * dt,
                dt,
                lambda pair, _t: (pair[1], -(alpha * alpha) * pair[0]),
                integrator=integrator,
            )
        exact = torch.tensor([[torch.cos(torch.tensor(alpha, dtype=torch.float64)).item()]], dtype=torch.float64)
        errs[integrator] = (state[0] - exact).abs().item()

    assert errs["rk4"] < 1e-5
    assert errs["rk4"] < errs["rk2"] < errs["euler"]

    # 2. Oracle cubic-spline PD tracking + T1 crossing invariance (fidelity == 1.0)
    torch.manual_seed(1)
    omega = 5.0
    tpl = get_templates("T1", L=33, dtype=torch.float64)
    # Branch 0 trajectory tracking from noisy initial state using oracle cubic spline PD field
    n_test = 40
    modes = torch.randint(0, 2, (n_test,))
    t0 = torch.zeros(())
    xi0, dxi0, _ = eval_analytical("T1", t0)
    a = xi0[modes] + 0.08 * torch.randn(n_test, 1, dtype=torch.float64)
    u = dxi0[modes] + 0.40 * torch.randn(n_test, 1, dtype=torch.float64)
    state = (a, u)
    traj = [a]

    def oracle_deriv(pair: tuple[torch.Tensor, torch.Tensor], t_val: float):
        a_s, u_s = pair
        t_q = torch.full((2,), t_val, dtype=torch.float64)
        xi_q, dxi_q, ddxi_q = cubic_spline_interpolate_trajectory(tpl, t_q, bc_type="not-a-knot")
        # Nearest phase-space branch selection resolves crossing cleanly at t=0.5!
        d0 = (a_s - xi_q[0:1]).pow(2) + ((u_s - dxi_q[0:1]) / omega).pow(2)
        d1 = (a_s - xi_q[1:2]).pow(2) + ((u_s - dxi_q[1:2]) / omega).pow(2)
        pick1 = d1 < d0
        xi_m = torch.where(pick1, xi_q[1:2], xi_q[0:1])
        dxi_m = torch.where(pick1, dxi_q[1:2], dxi_q[0:1])
        ddxi_m = torch.where(pick1, ddxi_q[1:2], ddxi_q[0:1])
        acc = ddxi_m - (omega**2) * (a_s - xi_m) - 2.0 * omega * (u_s - dxi_m)
        return u_s, acc

    for step in range(L - 1):
        state, _ = ode_step(state, step * dt, dt, oracle_deriv, integrator="rk4")
        traj.append(state[0])

    rollouts = torch.stack(traj, dim=1).float()
    metrics = evaluate_rollouts(rollouts, "T1", sigma0=0.08, k_or_omega=omega, sigma_u=0.4, method="phase_space")
    assert metrics["crossing_fidelity"] == 1.0


def test_scaling_round_trip_and_savgol_jitter_reduction():
    torch.manual_seed(7)
    tpl = get_templates("T1", L=33).repeat(8, 1, 1)
    model = PhaseSpaceToyMethod(action_dim=1, omega=5.0, sigma_a=0.08, sigma_u=0.4)
    model.fit_dataset_stats(tpl)
    assert model.velocity_scale.item() > 1.5
    assert model.accel_scale.item() > 10.0

    loss = model.compute_loss(tpl)
    assert torch.isfinite(loss)
    out = model.rollout("T1", 10, L=33, integrator="rk4")
    assert out["trajectories"].shape == (10, 33, 1)
    assert out["velocities"].shape == (10, 33, 1)

    # Savitzky-Golay smoothing significantly lowers spline ddxi error under jitter=0.03
    noisy = tpl + 0.03 * torch.randn_like(tpl)
    smoothed = smooth_trajectory(noisy, method="savgol", window=5, polyorder=2)
    t_eval = torch.linspace(0.05, 0.95, 25).unsqueeze(0).expand(tpl.shape[0], -1)
    _, _, ddxi_clean = cubic_spline_interpolate_trajectory(tpl, t_eval, bc_type="natural")
    _, _, ddxi_raw = cubic_spline_interpolate_trajectory(noisy, t_eval, bc_type="natural")
    _, _, ddxi_savgol = cubic_spline_interpolate_trajectory(smoothed, t_eval, bc_type="natural")
    err_raw = (ddxi_raw - ddxi_clean).pow(2).mean()
    err_savgol = (ddxi_savgol - ddxi_clean).pow(2).mean()
    assert err_savgol < 0.2 * err_raw
