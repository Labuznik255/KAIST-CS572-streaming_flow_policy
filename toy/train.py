"""Training and evaluation runner for the CPU toy crossing benchmark."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import yaml

from toy.datasets import sample_demo_batch, task_action_dim
from toy.evaluate import evaluate_rollouts
from toy.methods.baseline import BaselineToyMethod
from toy.plots import plot_toy_fig4


def build_method(method_name: str, action_dim: int, method_kwargs: dict[str, Any]):
    if method_name == "baseline":
        return BaselineToyMethod(action_dim=action_dim, **method_kwargs)
    if method_name == "phase_space":
        from toy.methods.phase_space import PhaseSpaceToyMethod

        return PhaseSpaceToyMethod(action_dim=action_dim, **method_kwargs)
    if method_name == "history":
        from toy.methods.history import HistoryToyMethod

        return HistoryToyMethod(action_dim=action_dim, **method_kwargs)
    raise ValueError(f"Unknown toy method={method_name!r}.")


def train_and_evaluate_once(
    cfg: dict[str, Any],
    *,
    seed: int = 0,
    plot_path: str | Path | None = None,
) -> tuple[dict[str, float], Any, dict[str, Any]]:
    """Train one toy variant from config dict and return ``(metrics, model, rollout_out)``."""
    torch.manual_seed(seed)
    train_gen = torch.Generator().manual_seed(seed + 1000)
    eval_gen = torch.Generator().manual_seed(seed + 5000)

    task = cfg["task"]
    method_name = cfg["method"]
    L = int(cfg.get("L", 33))
    n_steps = int(cfg.get("n_train_steps", 4000))
    batch_size = int(cfg.get("batch_size", 256))
    lr = float(cfg.get("lr", 1e-3))
    min_lr = float(cfg.get("min_lr", 1e-5))
    jitter_std = float(cfg.get("jitter_std", 0.0))
    integrator = str(cfg.get("integrator", "rk4"))
    n_eval = int(cfg.get("n_eval", 500))
    method_kwargs = dict(cfg.get("method_kwargs", {}))

    action_dim = task_action_dim(task)
    model = build_method(method_name, action_dim=action_dim, method_kwargs=method_kwargs)

    # Fit any dataset-level buffers (e.g. Method B s_u / s_f scales) using a deterministic demo sample.
    stats_batch, _ = sample_demo_batch(task, 512, L=L, jitter_std=jitter_std, generator=train_gen)
    model.fit_dataset_stats(stats_batch)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=min_lr)

    model.train()
    last_loss = 0.0
    for _step in range(n_steps):
        batch, _ = sample_demo_batch(task, batch_size, L=L, jitter_std=jitter_std, generator=train_gen)
        loss = model.compute_loss(batch, generator=train_gen)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        last_loss = float(loss.detach().item())

    model.eval()
    rollout_out = model.rollout(task, n_eval, L=L, integrator=integrator, generator=eval_gen)

    if method_name == "phase_space":
        sigma0 = float(method_kwargs.get("sigma_a", 0.08))
        k_or_omega = float(method_kwargs.get("omega", 5.0))
        sigma_u = float(method_kwargs.get("sigma_u", sigma0 * k_or_omega))
    else:
        sigma0 = float(method_kwargs.get("sigma0", 0.08))
        k_or_omega = float(method_kwargs.get("k", 5.0))
        sigma_u = 0.0

    metrics = evaluate_rollouts(
        rollout_out["trajectories"],
        task,
        sigma0=sigma0,
        k_or_omega=k_or_omega,
        sigma_u=sigma_u,
        method=method_name,
        evals_per_action=rollout_out["evals_per_action"],
        cpu_ms_per_action=rollout_out["cpu_ms_per_action"],
    )
    metrics["final_train_loss"] = last_loss

    if plot_path is not None:
        plot_toy_fig4(
            model,
            method_name,
            task,
            rollout_out["trajectories"],
            plot_path,
            sigma0=sigma0,
            k_or_omega=k_or_omega,
            velocities=rollout_out.get("velocities"),
            title_suffix=cfg.get("title_suffix", ""),
        )

    return metrics, model, rollout_out


def aggregate_metrics(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Compute mean and std over seed runs."""
    keys = list(runs[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [r[k] for r in runs]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(len(vals), 1)
        summary[k] = {"mean": mean, "std": math.sqrt(var)}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a toy SFP experiment.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Random seeds.")
    parser.add_argument("--plot-out", type=str, default=None, help="Optional path for seed-0 Fig. 4 plot.")
    parser.add_argument("--metrics-out", type=str, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    runs = []
    for idx, seed in enumerate(args.seeds):
        plot_path = args.plot_out if idx == 0 else None
        metrics, _, _ = train_and_evaluate_once(cfg, seed=seed, plot_path=plot_path)
        runs.append(metrics)

    summary = aggregate_metrics(runs)
    print(f"Task={cfg['task']} Method={cfg['method']} Seeds={args.seeds}")
    for k, stats in summary.items():
        print(f"  {k}: {stats['mean']:.4f} +/- {stats['std']:.4f}")

    if args.metrics_out is not None:
        out_path = Path(args.metrics_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"config": cfg, "runs": runs, "summary": summary}, f, indent=2)


if __name__ == "__main__":
    main()
