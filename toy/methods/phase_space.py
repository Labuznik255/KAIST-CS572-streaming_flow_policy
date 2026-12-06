"""Method B: 2nd-order PD-stabilized phase-space flow matching on toy tasks (SPEC §5)."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import Tensor, nn

from policies.streaming_flow.flow_utils import ode_step, sample_pd_cfm_inputs_and_targets
from policies.streaming_flow.interpolation import cubic_spline_interpolate_trajectory, smooth_trajectory
from toy.datasets import sample_initial_state
from toy.models import ToyVelocityMLP


class PhaseSpaceToyMethod(nn.Module):
    """2nd-order phase-space acceleration flow matching (Method B)."""

    def __init__(
        self,
        action_dim: int,
        *,
        omega: float = 5.0,
        sigma_a: float = 0.08,
        sigma_u: float | None = None,
        velocity_scale: float | str = "auto",
        accel_scale: float | str = "auto",
        spline_bc: str = "natural",
        smooth_method: str = "none",
        smooth_window: int = 5,
        smooth_polyorder: int = 2,
        hidden_dim: int = 256,
        num_layers: int = 3,
        time_emb_dim: int = 64,
        **_unused: Any,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.omega = float(omega)
        self.sigma_a = float(sigma_a)
        self.sigma_u = float(self.sigma_a * self.omega) if sigma_u is None else float(sigma_u)
        self.velocity_scale_cfg = velocity_scale
        self.accel_scale_cfg = accel_scale
        self.spline_bc = spline_bc
        self.smooth_method = smooth_method
        self.smooth_window = int(smooth_window)
        self.smooth_polyorder = int(smooth_polyorder)

        init_su = 1.0 if velocity_scale == "auto" else float(velocity_scale)
        init_sf = 1.0 if accel_scale == "auto" else float(accel_scale)
        self.register_buffer("velocity_scale", torch.full((action_dim,), init_su, dtype=torch.float32))
        self.register_buffer("accel_scale", torch.full((action_dim,), init_sf, dtype=torch.float32))

        self.net = ToyVelocityMLP(
            input_dim=2 * action_dim,
            output_dim=action_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            time_emb_dim=time_emb_dim,
        )

    @torch.no_grad()
    def fit_dataset_stats(self, trajectories: Tensor) -> None:
        if self.velocity_scale_cfg != "auto" and self.accel_scale_cfg != "auto":
            return
        smoothed = smooth_trajectory(
            trajectories,
            method=self.smooth_method,
            window=self.smooth_window,
            polyorder=self.smooth_polyorder,
        )
        t_eval = torch.linspace(0.0, 1.0, trajectories.shape[1], device=trajectories.device, dtype=torch.float32)
        t_batch = t_eval.unsqueeze(0).expand(trajectories.shape[0], -1)
        _, dxi, ddxi = cubic_spline_interpolate_trajectory(smoothed, t_batch, bc_type=self.spline_bc)

        if self.velocity_scale_cfg == "auto":
            su = dxi.reshape(-1, self.action_dim).pow(2).mean(dim=0).sqrt().clamp_min(1.0)
            self.velocity_scale.copy_(su.to(device=self.velocity_scale.device))
        if self.accel_scale_cfg == "auto":
            sf = ddxi.reshape(-1, self.action_dim).pow(2).mean(dim=0).sqrt().clamp_min(1.0)
            self.accel_scale.copy_(sf.to(device=self.accel_scale.device))

    def compute_loss(self, trajectories: Tensor, generator: torch.Generator | None = None) -> Tensor:
        batch_size = trajectories.shape[0]
        device = trajectories.device
        t = torch.rand((batch_size,), generator=generator, device=device, dtype=torch.float32)
        t = t * 0.999 + 0.001

        smoothed = smooth_trajectory(
            trajectories,
            method=self.smooth_method,
            window=self.smooth_window,
            polyorder=self.smooth_polyorder,
        )
        xi_t, dxi_t, ddxi_t = cubic_spline_interpolate_trajectory(smoothed, t, bc_type=self.spline_bc)
        a_t, u_t, f_target = sample_pd_cfm_inputs_and_targets(
            xi_t,
            dxi_t,
            ddxi_t,
            t,
            omega=self.omega,
            sigma_a=self.sigma_a,
            sigma_u=self.sigma_u,
        )

        # Apply velocity_scale before u enters the network (M3 requirement) and normalize target accel.
        u_scaled = u_t / self.velocity_scale.to(device=device)
        feat = torch.cat([a_t, u_scaled], dim=-1)
        pred_scaled = self.net(feat, t)
        target_scaled = f_target / self.accel_scale.to(device=device)
        return nn.functional.mse_loss(pred_scaled, target_scaled)

    @torch.no_grad()
    def rollout(
        self,
        task: str,
        n_samples: int,
        *,
        L: int = 33,
        integrator: str = "rk4",
        sigma_a: float | None = None,
        sigma_u: float | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        sig_a = self.sigma_a if sigma_a is None else float(sigma_a)
        sig_u = self.sigma_u if sigma_u is None else float(sigma_u)
        device = next(self.parameters()).device
        su = self.velocity_scale.to(device=device)
        sf = self.accel_scale.to(device=device)

        a0, u0, _ = sample_initial_state(task, n_samples, sigma_a=sig_a, sigma_u=sig_u, generator=generator)
        state = (a0.to(device=device), u0.to(device=device))

        dt = 1.0 / max(L - 1, 1)
        nfe = 0
        positions = [state[0]]
        velocities = [state[1]]

        def deriv(pair: tuple[Tensor, Tensor], t_val: float) -> tuple[Tensor, Tensor]:
            nonlocal nfe
            nfe += 1
            a_s, u_s = pair
            t_tensor = torch.full((a_s.shape[0],), t_val, device=a_s.device, dtype=torch.float32)
            feat = torch.cat([a_s, u_s / su], dim=-1)
            acc = self.net(feat, t_tensor) * sf
            return u_s, acc

        t_start = time.perf_counter()
        for step_idx in range(L - 1):
            state, _ = ode_step(state, step_idx * dt, dt, deriv, integrator=integrator)
            positions.append(state[0])
            velocities.append(state[1])
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        num_steps = max(L - 1, 1)
        return {
            "trajectories": torch.stack(positions, dim=1),
            "velocities": torch.stack(velocities, dim=1),
            "nfe": nfe,
            "evals_per_action": nfe / num_steps,
            "cpu_ms_per_action": elapsed_ms / (num_steps * max(n_samples, 1)),
        }
