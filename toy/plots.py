"""Paper Fig. 4 style plotting helpers for the toy crossing benchmark (SPEC §6.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from torch import Tensor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from toy.datasets import eval_analytical, get_templates
from toy.evaluate import classify_pre_crossing_branch

BRANCH_COLORS = ["#1f77b4", "#ff7f0e"]
SLICE_TIMES = [0.25, 0.50, 0.75]


def _plot_1d_marginal_panel(ax: Any, traj_np: np.ndarray, templates_np: np.ndarray, L: int) -> None:
    """Plot marginal distributions at t in {0.25, 0.50, 0.75} against clean templates."""
    indices = [round(t * (L - 1)) for t in SLICE_TIMES]
    colors = ["#2ca02c", "#9467bd", "#d62728"]
    for idx, t_val, col in zip(indices, SLICE_TIMES, colors, strict=True):
        vals = traj_np[:, idx, 0]
        ax.hist(
            vals,
            bins=28,
            range=(-1.25, 1.25),
            density=True,
            alpha=0.35,
            color=col,
            label=f"t={t_val:.2f} sample",
        )
        for m in (0, 1):
            ax.axvline(templates_np[m, idx, 0], color=col, linestyle="--", linewidth=1.2)
    ax.set_title("Marginal Density vs Clean Demos")
    ax.set_xlabel("Action a")
    ax.set_ylabel("Density")
    ax.set_xlim(-1.25, 1.25)
    ax.legend(fontsize=7, loc="upper right")


@torch.no_grad()
def plot_toy_fig4(
    method_obj: Any,
    method_name: str,
    task: str,
    trajectories: Tensor,
    save_path: str | Path,
    *,
    sigma0: float = 0.08,
    k_or_omega: float = 5.0,
    max_plot_trajs: int = 100,
    velocities: Tensor | None = None,
    title_suffix: str = "",
) -> None:
    """Create a 4-panel Paper Fig. 4 style diagnostic figure."""
    traj = trajectories.detach().cpu().float()
    N, L, D = traj.shape
    templates = get_templates(task, L=L, dtype=torch.float32)
    t_grid = np.linspace(0.0, 1.0, L)
    tpl_np = templates.numpy()
    traj_np = traj.numpy()
    branch_ids = classify_pre_crossing_branch(traj, task, templates)

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.2), dpi=150)

    if D == 1:
        # Panel 1: Ground-truth demonstrations + tube
        ax = axes[0]
        tube = 2.0 * sigma0 * np.exp(-k_or_omega * t_grid)
        for m in (0, 1):
            curve = tpl_np[m, :, 0]
            ax.plot(t_grid, curve, color=BRANCH_COLORS[m], linewidth=2.2, label=f"Demo {m}")
            ax.fill_between(t_grid, curve - tube, curve + tube, color=BRANCH_COLORS[m], alpha=0.16)
        ax.set_title(f"{task}: Clean Demos & 2σ Tube")
        ax.set_xlabel("Time t")
        ax.set_ylabel("Action a(t)")
        ax.set_ylim(-1.3, 1.3)
        ax.legend(fontsize=8)

        # Panel 2: Marginals at {0.25, 0.50, 0.75}
        _plot_1d_marginal_panel(axes[1], traj_np, tpl_np, L)

        # Panel 3: Learned field / phase portrait
        ax = axes[2]
        if method_name == "phase_space" and velocities is not None:
            vel_np = velocities.detach().cpu().float().numpy()
            n_show = min(N, max_plot_trajs)
            for i in range(n_show):
                ax.plot(
                    traj_np[i, :, 0],
                    vel_np[i, :, 0],
                    color=BRANCH_COLORS[branch_ids[i]],
                    alpha=0.22,
                    linewidth=0.9,
                )
            t_dense = torch.linspace(0.0, 1.0, 100)
            xi_d, dxi_d, _ = eval_analytical(task, t_dense)
            for m in (0, 1):
                ax.plot(
                    xi_d[m, :, 0].numpy(),
                    dxi_d[m, :, 0].numpy(),
                    color="black",
                    linestyle="--",
                    linewidth=1.5,
                )
            ax.set_title("Phase Portrait (a, u)")
            ax.set_xlabel("Action a")
            ax.set_ylabel("Velocity u = da/dt")
        elif method_name == "history":
            t_q = torch.linspace(0.05, 0.95, 13)
            a_q = torch.linspace(-1.1, 1.1, 13)
            TT, AA = torch.meshgrid(t_q, a_q, indexing="ij")
            t_flat = TT.reshape(-1)
            a_flat = AA.reshape(-1, 1)
            v0 = method_obj.eval_conditioned_field(task, a_flat, t_flat, branch_idx=0)
            v1 = method_obj.eval_conditioned_field(task, a_flat, t_flat, branch_idx=1)
            for v_grid, col, lbl in [(v0, BRANCH_COLORS[0], "Hist Branch 0"), (v1, BRANCH_COLORS[1], "Hist Branch 1")]:
                da = v_grid.numpy()[:, 0]
                dt_arr = np.ones_like(da)
                norm = np.sqrt(dt_arr**2 + (0.15 * da) ** 2)
                ax.quiver(
                    t_flat.numpy(),
                    a_flat.numpy()[:, 0],
                    dt_arr / norm,
                    da / np.maximum(norm, 1e-6),
                    color=col,
                    alpha=0.65,
                    scale=26,
                    width=0.004,
                    label=lbl,
                )
            ax.set_title("Conditioned Velocity Fields")
            ax.set_xlabel("Time t")
            ax.set_ylabel("Action a")
            ax.set_ylim(-1.3, 1.3)
            ax.legend(fontsize=7)
        else:
            t_q = torch.linspace(0.02, 0.98, 16)
            a_q = torch.linspace(-1.15, 1.15, 15)
            TT, AA = torch.meshgrid(t_q, a_q, indexing="ij")
            t_flat = TT.reshape(-1)
            a_flat = AA.reshape(-1, 1)
            vel = method_obj.net(a_flat, t_flat).cpu().numpy()[:, 0]
            dt_arr = np.ones_like(vel)
            ax.quiver(t_flat.numpy(), a_flat.numpy()[:, 0], dt_arr, vel, color="#333333", alpha=0.75, scale=95)
            for m in (0, 1):
                ax.plot(t_grid, tpl_np[m, :, 0], color=BRANCH_COLORS[m], linestyle="--", linewidth=1.4)
            ax.set_title("Learned Vector Field v(a, t)")
            ax.set_xlabel("Time t")
            ax.set_ylabel("Action a")
            ax.set_ylim(-1.3, 1.3)

        # Panel 4: Sampled trajectories colored by pre-crossing branch
        ax = axes[3]
        n_show = min(N, max_plot_trajs)
        for i in range(n_show):
            ax.plot(t_grid, traj_np[i, :, 0], color=BRANCH_COLORS[branch_ids[i]], alpha=0.28, linewidth=1.0)
        for m in (0, 1):
            ax.plot(t_grid, tpl_np[m, :, 0], color="black", linestyle="--", linewidth=1.4)
        ax.set_title("Sampled Rollouts (by pre-cross branch)")
        ax.set_xlabel("Time t")
        ax.set_ylabel("Action a(t)")
        ax.set_ylim(-1.3, 1.3)
    else:
        # 2D tasks (T2 / T3)
        # Panel 1: 2D Clean Demos
        ax = axes[0]
        for m in (0, 1):
            ax.plot(tpl_np[m, :, 0], tpl_np[m, :, 1], color=BRANCH_COLORS[m], linewidth=2.2, label=f"Demo {m}")
            ax.scatter([tpl_np[m, 0, 0]], [tpl_np[m, 0, 1]], color=BRANCH_COLORS[m], marker="o", s=45)
        ax.set_title(f"{task}: Clean 2D Demos")
        ax.set_xlabel("a_x")
        ax.set_ylabel("a_y")
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.legend(fontsize=8)

        # Panel 2: a_y(t) marginal histograms at slices
        ax = axes[1]
        indices = [round(t * (L - 1)) for t in SLICE_TIMES]
        colors = ["#2ca02c", "#9467bd", "#d62728"]
        for idx, t_val, col in zip(indices, SLICE_TIMES, colors, strict=True):
            ax.hist(
                traj_np[:, idx, 1],
                bins=28,
                range=(-1.25, 1.25),
                density=True,
                alpha=0.35,
                color=col,
                label=f"t={t_val:.2f}",
            )
            for m in (0, 1):
                ax.axvline(tpl_np[m, idx, 1], color=col, linestyle="--", linewidth=1.2)
        ax.set_title("Marginal Density (a_y)")
        ax.set_xlabel("a_y")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)

        # Panel 3: Phase portrait / a_y(t) vs t
        ax = axes[2]
        n_show = min(N, max_plot_trajs)
        for i in range(n_show):
            ax.plot(t_grid, traj_np[i, :, 1], color=BRANCH_COLORS[branch_ids[i]], alpha=0.25, linewidth=1.0)
        for m in (0, 1):
            ax.plot(t_grid, tpl_np[m, :, 1], color="black", linestyle="--", linewidth=1.4)
        ax.set_title("a_y(t) Colored by Start Branch")
        ax.set_xlabel("Time t")
        ax.set_ylabel("a_y(t)")
        ax.set_ylim(-1.3, 1.3)

        # Panel 4: Sampled 2D trajectories in (a_x, a_y)
        ax = axes[3]
        for i in range(n_show):
            ax.plot(traj_np[i, :, 0], traj_np[i, :, 1], color=BRANCH_COLORS[branch_ids[i]], alpha=0.28, linewidth=1.0)
        for m in (0, 1):
            ax.plot(tpl_np[m, :, 0], tpl_np[m, :, 1], color="black", linestyle="--", linewidth=1.4)
        ax.set_title("2D Rollouts (a_x vs a_y)")
        ax.set_xlabel("a_x")
        ax.set_ylabel("a_y")
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)

    title = f"{method_name.replace('_', ' ').title()} on {task}"
    if title_suffix:
        title = f"{title} ({title_suffix})"
    fig.suptitle(title, fontsize=12, y=1.02)
    fig.tight_layout()
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_file, bbox_inches="tight")
    plt.close(fig)


def plot_jitter_ablation(
    results: dict[str, dict[float, dict[str, float]]],
    save_path: str | Path,
) -> None:
    """Plot crossing fidelity and clean-marginal W1 vs jitter_std across methods."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)
    styles = {
        "Baseline": ("#7f7f7f", "o--"),
        "Method A (history)": ("#1f77b4", "s-"),
        "Method B (raw spline)": ("#d62728", "^-"),
        "Method B (+ SavGol)": ("#2ca02c", "D-"),
    }

    for label, by_jitter in results.items():
        jitters = sorted(by_jitter.keys())
        fids = [by_jitter[j]["crossing_fidelity"] for j in jitters]
        w1s = [by_jitter[j]["clean_marginal_w1"] for j in jitters]
        col, fmt = styles.get(label, ("#000000", "o-"))
        axes[0].plot(jitters, fids, fmt, color=col, linewidth=2.0, markersize=6, label=label)
        axes[1].plot(jitters, w1s, fmt, color=col, linewidth=2.0, markersize=6, label=label)

    axes[0].set_title("Crossing Fidelity vs Demo Jitter (T1)")
    axes[0].set_xlabel("Jitter std σ_jitter")
    axes[0].set_ylabel("Crossing Fidelity")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Clean-Marginal W1 vs Demo Jitter (T1)")
    axes[1].set_xlabel("Jitter std σ_jitter")
    axes[1].set_ylabel("Mean Clean-Marginal W1")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_file, bbox_inches="tight")
    plt.close(fig)
