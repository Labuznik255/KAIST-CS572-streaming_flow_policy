"""First-order Streaming Flow Policy baseline for the toy benchmark (SPEC §6.2)."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import Tensor, nn

from policies.streaming_flow.flow_utils import ode_step, sample_cfm_inputs_and_targets
from policies.streaming_flow.interpolation import linearly_interpolate_trajectory
from toy.datasets import sample_initial_state
from toy.models import ToyVelocityMLP


class BaselineToyMethod(nn.Module):
    """Standard first-order conditional flow matching (SFP) baseline on toy tasks."""

    def __init__(
        self,
        action_dim: int,
        *,
        k: float = 5.0,
        sigma0: float = 0.08,
        hidden_dim: int = 256,
        num_layers: int = 3,
        time_emb_dim: int = 64,
        **_unused: Any,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.k = float(k)
        self.sigma0 = float(sigma0)
        self.net = ToyVelocityMLP(
            input_dim=action_dim,
            output_dim=action_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            time_emb_dim=time_emb_dim,
        )

    def fit_dataset_stats(self, _trajectories: Tensor) -> None:
        return None

    def compute_loss(self, trajectories: Tensor, generator: torch.Generator | None = None) -> Tensor:
        batch_size = trajectories.shape[0]
        device = trajectories.device
        t = torch.rand((batch_size,), generator=generator, device=device, dtype=torch.float32)
        t = t * 0.999 + 0.001

        xi_t, dxi_dt = linearly_interpolate_trajectory(trajectories, t)
        noised_action, target_vel = sample_cfm_inputs_and_targets(
            xi_t,
            dxi_dt,
            t,
            k=self.k,
            sigma0=self.sigma0,
        )
        pred_vel = self.net(noised_action, t)
        return nn.functional.mse_loss(pred_vel, target_vel)

    @torch.no_grad()
    def rollout(
        self,
        task: str,
        n_samples: int,
        *,
        L: int = 33,
        integrator: str = "rk4",
        sigma0: float | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        sig = self.sigma0 if sigma0 is None else float(sigma0)
        device = next(self.parameters()).device
        a0, _, _ = sample_initial_state(task, n_samples, sigma_a=sig, sigma_u=0.0, generator=generator)
        action = a0.to(device=device)

        dt = 1.0 / max(L - 1, 1)
        nfe = 0
        actions = [action]

        def deriv(act: Tensor, t_val: float) -> Tensor:
            nonlocal nfe
            nfe += 1
            t_tensor = torch.full((act.shape[0],), t_val, device=act.device, dtype=torch.float32)
            return self.net(act, t_tensor)

        t_start = time.perf_counter()
        for step_idx in range(L - 1):
            action, _ = ode_step(action, step_idx * dt, dt, deriv, integrator=integrator)
            actions.append(action)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        num_steps = max(L - 1, 1)
        return {
            "trajectories": torch.stack(actions, dim=1),
            "nfe": nfe,
            "evals_per_action": nfe / num_steps,
            "cpu_ms_per_action": elapsed_ms / (num_steps * max(n_samples, 1)),
        }
