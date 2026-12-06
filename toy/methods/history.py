"""Method A: Dynamic Action History Conditioning for the toy benchmark (SPEC §4)."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import Tensor, nn

from policies.streaming_flow.flow_utils import (
    build_history_features,
    ode_step,
    sample_cfm_inputs_and_targets,
)
from policies.streaming_flow.interpolation import linearly_interpolate_trajectory
from toy.datasets import get_templates, sample_initial_state
from toy.models import ToyVelocityMLP


class HistoryToyMethod(nn.Module):
    """First-order SFP conditioned on a sliding window of ``m`` lagged actions (Method A)."""

    def __init__(
        self,
        action_dim: int,
        *,
        history_len: int = 2,
        representation: str = "absolute",
        lag_dt: float | None = None,
        noise_ratio: float = 0.75,
        noise_decay: bool = False,
        dropout_p: float = 0.1,
        dropout_mode: str = "copy_current",
        k: float = 5.0,
        sigma0: float = 0.08,
        hidden_dim: int = 256,
        num_layers: int = 3,
        time_emb_dim: int = 64,
        **_unused: Any,
    ):
        super().__init__()
        if history_len < 0:
            raise ValueError(f"history_len must be >= 0, got {history_len}.")
        if representation not in {"absolute", "relative", "both"}:
            raise ValueError(f"Invalid representation={representation!r}.")
        if dropout_mode not in {"copy_current", "zeros"}:
            raise ValueError(f"Invalid dropout_mode={dropout_mode!r}.")

        self.action_dim = action_dim
        self.history_len = int(history_len)
        self.representation = representation
        self.lag_dt = lag_dt
        self.noise_ratio = float(noise_ratio)
        self.noise_decay = bool(noise_decay)
        self.dropout_p = float(dropout_p)
        self.dropout_mode = dropout_mode
        self.k = float(k)
        self.sigma0 = float(sigma0)

        hist_mult = 2 if representation == "both" else 1
        in_dim = action_dim if self.history_len == 0 else (1 + hist_mult * self.history_len) * action_dim
        self.net = ToyVelocityMLP(
            input_dim=in_dim,
            output_dim=action_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            time_emb_dim=time_emb_dim,
        )

    def fit_dataset_stats(self, _trajectories: Tensor) -> None:
        return None

    def _resolve_dt(self, seq_len: int) -> float:
        if self.lag_dt is not None:
            return float(self.lag_dt)
        return 1.0 / max(seq_len - 1, 1)

    def build_training_inputs(
        self,
        trajectories: Tensor,
        t: Tensor,
        noised_action: Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Construct ``(model_input, drop_mask)`` for training given ``(trajectories, t, noised_action)``."""
        batch_size = trajectories.shape[0]
        device = trajectories.device
        if self.history_len == 0:
            return noised_action, torch.zeros(batch_size, dtype=torch.bool, device=device)

        dt = self._resolve_dt(trajectories.shape[1])
        lags = torch.arange(1, self.history_len + 1, device=device, dtype=t.dtype) * dt
        # Clamp t_i = max(0, t - i * dt) cleanly at t=0 when pre-chunk actions are absent (SPEC §4.3)
        t_lags = (t.unsqueeze(1) - lags.unsqueeze(0)).clamp_min(0.0)  # (B, m)
        xi_hist, _ = linearly_interpolate_trajectory(trajectories, t_lags)  # (B, m, D)

        sigma_hist = self.noise_ratio * self.sigma0
        if self.noise_ratio > 0.0:
            eps = torch.randn(xi_hist.shape, generator=generator, device=device, dtype=xi_hist.dtype)
            if self.noise_decay:
                scale = sigma_hist * torch.exp(-self.k * t_lags).unsqueeze(-1)
            else:
                scale = sigma_hist
            hist_noisy = xi_hist + scale * eps
        else:
            hist_noisy = xi_hist

        if self.dropout_p > 0.0:
            drop_mask = torch.rand((batch_size,), generator=generator, device=device) < self.dropout_p
        else:
            drop_mask = torch.zeros((batch_size,), dtype=torch.bool, device=device)

        if self.dropout_mode == "copy_current" and self.dropout_p > 0.0:
            # Replace raw noisy lags BEFORE relative subtraction so relative features drop to exact 0.
            cur_exp = noised_action.unsqueeze(1).expand_as(hist_noisy)
            hist_noisy = torch.where(drop_mask[:, None, None], cur_exp, hist_noisy)

        hist_feat = build_history_features(noised_action, hist_noisy, representation=self.representation)
        if self.dropout_mode == "zeros" and self.dropout_p > 0.0:
            hist_feat = torch.where(drop_mask[:, None], torch.zeros_like(hist_feat), hist_feat)

        return torch.cat([noised_action, hist_feat], dim=-1), drop_mask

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
        model_in, _ = self.build_training_inputs(trajectories, t, noised_action, generator=generator)
        pred_vel = self.net(model_in, t)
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
        first_param = next(self.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")
        a0, _, _ = sample_initial_state(task, n_samples, sigma_a=sig, sigma_u=0.0, generator=generator)
        action = a0.to(device=device)

        dt = self._resolve_dt(L)
        nfe = 0
        actions = [action]
        hist_buf: list[Tensor] = [action.clone() for _ in range(self.history_len)]

        t_start = time.perf_counter()
        for step_idx in range(L - 1):
            # Hold B_n strictly fixed across all ODE sub-stages of this step (SPEC §4.5).
            buf_fixed = torch.stack(hist_buf, dim=1) if self.history_len > 0 else None

            def deriv(act: Tensor, t_val: float, buf: Tensor | None = buf_fixed) -> Tensor:
                nonlocal nfe
                nfe += 1
                t_tensor = torch.full((act.shape[0],), t_val, device=act.device, dtype=torch.float32)
                if buf is None:
                    feat = act
                else:
                    hist_feat = build_history_features(act, buf, representation=self.representation)
                    feat = torch.cat([act, hist_feat], dim=-1)
                return self.net(feat, t_tensor)

            prev_action = action
            action, _ = ode_step(action, step_idx * dt, dt, deriv, integrator=integrator)
            if self.history_len > 0:
                hist_buf = [prev_action.clone()] + hist_buf[:-1]
            actions.append(action)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        num_steps = max(L - 1, 1)
        return {
            "trajectories": torch.stack(actions, dim=1),
            "nfe": nfe,
            "evals_per_action": nfe / num_steps,
            "cpu_ms_per_action": elapsed_ms / (num_steps * max(n_samples, 1)),
        }

    @torch.no_grad()
    def eval_conditioned_field(
        self,
        task: str,
        a_flat: Tensor,
        t_flat: Tensor,
        branch_idx: int,
        L: int = 33,
    ) -> Tensor:
        """Evaluate velocity field on grid ``(a_flat, t_flat)`` using clean branch history (for plotting)."""
        device = next(self.parameters()).device
        a_flat = a_flat.to(device=device)
        t_flat = t_flat.to(device=device)
        if self.history_len == 0:
            return self.net(a_flat, t_flat).cpu()

        tpl = get_templates(task, L=L, dtype=torch.float32)[branch_idx : branch_idx + 1].to(device=device)
        tpl = tpl.expand(a_flat.shape[0], -1, -1)
        dt = self._resolve_dt(L)
        lags = torch.arange(1, self.history_len + 1, device=device, dtype=torch.float32) * dt
        t_lags = (t_flat.unsqueeze(1) - lags.unsqueeze(0)).clamp_min(0.0)
        xi_hist, _ = linearly_interpolate_trajectory(tpl, t_lags)
        hist_feat = build_history_features(a_flat, xi_hist, representation=self.representation)
        return self.net(torch.cat([a_flat, hist_feat], dim=-1), t_flat).cpu()
