"""Evaluation metrics for the toy crossing benchmark (SPEC §6.3)."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.stats import wasserstein_distance
from torch import Tensor

from toy.datasets import get_templates


def _dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Normalized point-to-point Euclidean DTW distance between two ``(L, D)`` trajectories."""
    len_a, len_b = seq_a.shape[0], seq_b.shape[0]
    diff = np.linalg.norm(seq_a[:, None, :] - seq_b[None, :, :], axis=-1)
    dp = np.full((len_a + 1, len_b + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, len_a + 1):
        for j in range(1, len_b + 1):
            dp[i, j] = diff[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[len_a, len_b] / len_a)


def classify_pre_crossing_branch(trajectories: Tensor, task: str, templates: Tensor) -> np.ndarray:
    """Assign each trajectory ``(N, L, D)`` to template index 0 or 1 by pre-crossing segment."""
    L = trajectories.shape[1]
    t = np.linspace(0.0, 1.0, L)
    if task in {"T1", "T1-sin"}:
        mask = (t >= 0.15) & (t <= 0.35)
        dist = ((trajectories[:, mask, :].unsqueeze(1) - templates[:, mask, :].unsqueeze(0)) ** 2).mean(
            dim=(2, 3)
        )
        return dist.argmin(dim=1).cpu().numpy()

    # For T2/T3 where starts differ, pre-crossing proximity near t=0..0.35 identifies entry branch.
    mask = (t >= 0.0) & (t <= 0.35)
    dist = ((trajectories[:, mask, :].unsqueeze(1) - templates[:, mask, :].unsqueeze(0)) ** 2).mean(
        dim=(2, 3)
    )
    return dist.argmin(dim=1).cpu().numpy()


def evaluate_rollouts(
    trajectories: Tensor,
    task: str,
    *,
    sigma0: float = 0.08,
    k_or_omega: float = 5.0,
    sigma_u: float = 0.0,
    method: str = "baseline",
    evals_per_action: float = 4.0,
    cpu_ms_per_action: float = 0.0,
) -> dict[str, float]:
    """Compute every metric specified in SPEC §6.3 on rolled-out trajectories ``(N, L, D)``."""
    traj = trajectories.detach().cpu().float()
    N, L, _D = traj.shape
    templates = get_templates(task, L=L, dtype=torch.float32)  # (2, L, D)
    t_np = np.linspace(0.0, 1.0, L)

    # Distance to each clean template across all timesteps
    per_t_sq_err = (traj.unsqueeze(1) - templates.unsqueeze(0)).pow(2).sum(dim=-1)  # (N, 2, L)
    rmse_to_template = torch.sqrt(per_t_sq_err.mean(dim=-1))  # (N, 2)
    max_pt_dist = torch.sqrt(per_t_sq_err.max(dim=-1).values)  # (N, 2)

    # 1. Crossing fidelity (exact definition per SPEC §6.3)
    if task in {"T1", "T1-sin"}:
        mask1 = (t_np >= 0.15) & (t_np <= 0.35)
        mask2 = (t_np >= 0.65) & (t_np <= 0.85)
        mean1 = traj[:, mask1, 0].mean(dim=1)
        mean2 = traj[:, mask2, 0].mean(dim=1)
        switched = (mean1 * mean2) < 0.0
        # Branch 0 has positive values on [0.15, 0.35]; branch 1 has negative values.
        assigned_branch = torch.where(mean1 >= 0.0, 0, 1)
        assigned_rmse = rmse_to_template[torch.arange(N), assigned_branch]
        crossing_valid = switched & (assigned_rmse <= 0.35)
        crossing_fidelity = float(crossing_valid.float().mean().item())
        pre_branch = assigned_branch.numpy()
    else:
        # T2 / T3: starting branch from a(0) closest to xi_0(0) vs xi_1(0)
        start_dist = torch.linalg.norm(traj[:, 0:1, :] - templates[:, 0:1, :].transpose(0, 1), dim=-1)
        assigned_branch = start_dist.argmin(dim=1)
        expected_end = templates[assigned_branch, -1, :]
        end_err = torch.linalg.norm(traj[:, -1, :] - expected_end, dim=-1)
        assigned_rmse = rmse_to_template[torch.arange(N), assigned_branch]
        crossing_valid = (end_err <= 0.35) & (assigned_rmse <= 0.35)
        crossing_fidelity = float(crossing_valid.float().mean().item())
        pre_branch = assigned_branch.numpy()

    # 2. Nearest-demo distance (L2, DTW, within 3*sigma0 tube)
    nearest_l2 = float(rmse_to_template.min(dim=1).values.mean().item())
    tube_thresh = 3.0 * sigma0
    within_3sigma = float((max_pt_dist.min(dim=1).values <= tube_thresh).float().mean().item())

    traj_np = traj.numpy()
    tpl_np = templates.numpy()
    dtw_vals = np.empty(N, dtype=np.float64)
    for n in range(N):
        dtw_vals[n] = min(_dtw_distance(traj_np[n], tpl_np[0]), _dtw_distance(traj_np[n], tpl_np[1]))
    nearest_dtw = float(dtw_vals.mean())

    # 3. Marginal match: clean-marginal W1 (primary) + analytical-tube W1 (diagnostic)
    clean_w1_per_t = []
    tube_w1_per_t = []
    rng = np.random.default_rng(12345)
    n_ref = 4000
    ref_modes = rng.integers(0, 2, size=n_ref)
    for j, t_val in enumerate(t_np):
        if method == "phase_space":
            wt = k_or_omega * t_val
            std_t = math.exp(-wt) * math.sqrt(((1.0 + wt) * sigma0) ** 2 + (t_val * sigma_u) ** 2)
        else:
            std_t = sigma0 * math.exp(-k_or_omega * t_val)

        dim_clean_w1 = []
        dim_tube_w1 = []
        for d in range(_D):
            samples_td = traj_np[:, j, d]
            w1_clean = wasserstein_distance(
                samples_td,
                tpl_np[:, j, d],
                v_weights=np.array([0.5, 0.5]),
            )
            dim_clean_w1.append(w1_clean)

            ref_tube = tpl_np[ref_modes, j, d] + rng.normal(0.0, std_t, size=n_ref)
            dim_tube_w1.append(wasserstein_distance(samples_td, ref_tube))
        clean_w1_per_t.append(float(np.mean(dim_clean_w1)))
        tube_w1_per_t.append(float(np.mean(dim_tube_w1)))

    clean_marginal_w1 = float(np.mean(clean_w1_per_t))
    tube_marginal_w1 = float(np.mean(tube_w1_per_t))

    # 4. Mode balance
    mode_frac0 = float((pre_branch == 0).mean())
    mode_balance_err = abs(mode_frac0 - 0.5)

    # 5. Smoothness: mean ||Delta^2 a|| and max |Delta a / Delta t| jump near t=0.5
    dt = 1.0 / max(L - 1, 1)
    d2a = traj[:, 2:, :] - 2.0 * traj[:, 1:-1, :] + traj[:, :-2, :]
    mean_d2a = float(torch.linalg.norm(d2a, dim=-1).mean().item())

    da_dt = (traj[:, 1:, :] - traj[:, :-1, :]) / dt
    speeds = torch.linalg.norm(da_dt, dim=-1)  # (N, L-1)
    mid_t = 0.5 * (t_np[:-1] + t_np[1:])
    mid_mask = (mid_t >= 0.4) & (mid_t <= 0.6)
    max_mid_speed = float(speeds[:, mid_mask].max(dim=1).values.mean().item())

    return {
        "crossing_fidelity": crossing_fidelity,
        "nearest_demo_l2": nearest_l2,
        "nearest_demo_dtw": nearest_dtw,
        "within_3sigma_frac": within_3sigma,
        "clean_marginal_w1": clean_marginal_w1,
        "tube_marginal_w1": tube_marginal_w1,
        "mode_frac0": mode_frac0,
        "mode_balance_err": mode_balance_err,
        "mean_d2a": mean_d2a,
        "max_mid_speed": max_mid_speed,
        "evals_per_action": float(evals_per_action),
        "cpu_ms_per_action": float(cpu_ms_per_action),
    }
