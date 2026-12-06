"""Unit tests for Method A dynamic action history conditioning (SPEC §4.6 toy scope)."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from policies.streaming_flow.flow_utils import HistoryBuffer, build_history_features
from toy.datasets import get_templates
from toy.methods.baseline import BaselineToyMethod
from toy.methods.history import HistoryToyMethod


def test_m0_parity_with_baseline():
    torch.manual_seed(10)
    base = BaselineToyMethod(action_dim=2, k=5.0, sigma0=0.08)
    hist0 = HistoryToyMethod(action_dim=2, history_len=0, k=5.0, sigma0=0.08)
    hist0.net.load_state_dict(base.net.state_dict())

    trajectories = get_templates("T2", L=33).repeat(4, 1, 1)

    torch.manual_seed(123)
    loss_b = base.compute_loss(trajectories, generator=torch.Generator().manual_seed(77))
    torch.manual_seed(123)
    loss_h = hist0.compute_loss(trajectories, generator=torch.Generator().manual_seed(77))
    assert torch.equal(loss_b, loss_h)

    out_b = base.rollout("T2", 16, L=33, integrator="rk4", generator=torch.Generator().manual_seed(55))
    out_h = hist0.rollout("T2", 16, L=33, integrator="rk4", generator=torch.Generator().manual_seed(55))
    assert torch.equal(out_b["trajectories"], out_h["trajectories"])


@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("repr_mode,mult", [("absolute", 1), ("relative", 1), ("both", 2)])
def test_feature_shapes_for_history_lengths_and_representations(m, repr_mode, mult):
    D = 2
    model = HistoryToyMethod(action_dim=D, history_len=m, representation=repr_mode)
    assert model.net.input_dim == (1 + mult * m) * D

    cur = torch.randn(5, D)
    hist = torch.randn(5, m, D)
    feat = build_history_features(cur, hist, representation=repr_mode)
    assert feat.shape == (5, mult * m * D)


def test_history_buffer_off_by_one_and_padding():
    buf = HistoryBuffer(history_len=2)

    # Episode start with only 1 executed action: left-pads missing lag slot with x0.
    x0 = torch.tensor([[1.0, -1.0]])
    buf.push_executed(x0)
    init_a, b0 = buf.initial_state_and_buffer()
    assert torch.equal(init_a, x0.unsqueeze(1))
    assert len(b0) == 2 and torch.equal(b0[0], x0.unsqueeze(1)) and torch.equal(b0[1], x0.unsqueeze(1))

    # Execute x1, x2 step by step: init_action == x2, B_0 == [x1, x0] (NOT [x2, x1]).
    x1 = torch.tensor([[2.0, -2.0]])
    x2 = torch.tensor([[3.0, -3.0]])
    buf.push_executed(x1)
    buf.push_executed(x2)
    init_a, b0 = buf.initial_state_and_buffer()
    assert torch.equal(init_a, x2.unsqueeze(1))
    assert torch.equal(b0[0], x1.unsqueeze(1))
    assert torch.equal(b0[1], x0.unsqueeze(1))

    # Chunk execution push works identically and reset() clears cleanly.
    buf.reset()
    chunk = torch.stack([x0, x1, x2], dim=1)  # (1, 3, 2)
    buf.push_executed(chunk)
    init_c, bc = buf.initial_state_and_buffer()
    assert torch.equal(init_c, x2.unsqueeze(1))
    assert torch.equal(bc[0], x1.unsqueeze(1))
    assert torch.equal(bc[1], x0.unsqueeze(1))

    buf.reset()
    init_r, br = buf.initial_state_and_buffer(fallback_init=x0)
    assert torch.equal(init_r, x0.unsqueeze(1))
    assert all(torch.equal(item, x0.unsqueeze(1)) for item in br)


def test_rk4_buffer_invariance_and_step_shift():
    model = HistoryToyMethod(action_dim=1, history_len=2, representation="absolute", sigma0=0.08)
    recorded_inputs: list[Tensor] = []

    class SpyNet(torch.nn.Module):
        def forward(self, feat: Tensor, _t: Tensor) -> Tensor:
            recorded_inputs.append(feat.detach().clone())
            # Constant non-zero velocity = +1.0 so states strictly move every stage & step.
            return torch.ones(feat.shape[0], 1, dtype=feat.dtype, device=feat.device)

    model.net = SpyNet()  # type: ignore[assignment]
    out = model.rollout("T1", 4, L=5, integrator="rk4", generator=torch.Generator().manual_seed(0))
    traj = out["trajectories"]  # (4, 5, 1)

    # L=5 -> 4 steps x 4 RK4 stages = 16 network calls.
    assert len(recorded_inputs) == 16
    for step_idx in range(4):
        stage_slice = recorded_inputs[step_idx * 4 : (step_idx + 1) * 4]
        hist_slices = [inp[:, 1:] for inp in stage_slice]
        # Buffer must remain bit-for-bit identical across all 4 stages of the step.
        for h in hist_slices[1:]:
            assert torch.equal(h, hist_slices[0])
        # Verify exact shift: step 0 -> [a0, a0], step 1 -> [a0, a0], step 2 -> [a1, a0], step 3 -> [a2, a1]
        expected_b0 = traj[:, max(step_idx - 1, 0), :]
        expected_b1 = traj[:, max(step_idx - 2, 0), :]
        expected = torch.cat([expected_b0, expected_b1], dim=-1)
        assert torch.allclose(hist_slices[0], expected, atol=1e-6)


def test_clamping_at_zero_when_t_lt_lag():
    tpl = get_templates("T2", L=33)[0:1].repeat(4, 1, 1)  # xi(0) = (-1, -1)
    model = HistoryToyMethod(
        action_dim=2,
        history_len=2,
        representation="absolute",
        noise_ratio=0.0,
        dropout_p=0.0,
    )
    t_small = torch.full((4,), 0.005)  # < dt = 1/32 = 0.03125
    cur = torch.zeros(4, 2)
    model_in, _ = model.build_training_inputs(tpl, t_small, cur)
    expected_lag = tpl[:, 0, :]  # (-1, -1) clamped at t=0
    assert torch.allclose(model_in[:, 2:4], expected_lag, atol=1e-6)
    assert torch.allclose(model_in[:, 4:6], expected_lag, atol=1e-6)


def test_history_dropout_rate_and_values():
    tpl = get_templates("T1", L=33).repeat(5000, 1, 1)  # (10000, 33, 1)
    N = tpl.shape[0]
    t = torch.full((N,), 0.7)
    cur = torch.full((N, 1), 0.42)

    gen = torch.Generator().manual_seed(123)
    m_rel = HistoryToyMethod(action_dim=1, history_len=2, representation="relative", dropout_p=0.1, dropout_mode="copy_current")
    in_rel, mask_rel = m_rel.build_training_inputs(tpl, t, cur, generator=gen)
    rate = mask_rel.float().mean().item()
    assert 0.085 <= rate <= 0.115
    assert torch.equal(in_rel[mask_rel, 1:], torch.zeros(mask_rel.sum(), 2))

    gen_abs = torch.Generator().manual_seed(123)
    m_abs = HistoryToyMethod(action_dim=1, history_len=2, representation="absolute", dropout_p=0.1, dropout_mode="copy_current")
    in_abs, mask_abs = m_abs.build_training_inputs(tpl, t, cur, generator=gen_abs)
    assert torch.equal(in_abs[mask_abs, 1:], cur[mask_abs].expand(-1, 2))

    gen_z = torch.Generator().manual_seed(123)
    m_zeros = HistoryToyMethod(action_dim=1, history_len=2, representation="relative", dropout_p=0.1, dropout_mode="zeros")
    in_z, mask_z = m_zeros.build_training_inputs(tpl, t, cur, generator=gen_z)
    assert torch.equal(in_z[mask_z, 1:], torch.zeros(mask_z.sum(), 2))


def test_lerobot_model_m0_bit_for_bit_parity():
    from tests.test_baseline_regression import _load_modeling

    mod, StreamingFlowConfig, PolicyFeature = _load_modeling()
    common = dict(
        input_features={"observation.state": PolicyFeature("STATE", (4,))},
        output_features={"action": PolicyFeature("ACTION", (2,))},
        n_obs_steps=2,
        chunk_size=16,
        n_action_steps=8,
        down_dims=(32, 64),
        kernel_size=3,
        n_groups=4,
        embedding_dim=32,
        use_previous_action_alignment=True,
    )
    torch.manual_seed(123)
    cfg_base = StreamingFlowConfig(sfp_method="baseline", **common)
    m_base = mod.StreamingFlowModel(cfg_base)

    torch.manual_seed(123)
    cfg_h0 = StreamingFlowConfig(sfp_method="history", sfp_history_len=0, **common)
    m_h0 = mod.StreamingFlowModel(cfg_h0)

    batch = {"observation.state": torch.randn(3, 2, 4), "action": torch.randn(3, 16, 2)}
    m_base.eval()
    m_h0.eval()
    with torch.no_grad():
        c1, f1, _ = m_base.integrate_actions(batch)
        c2, f2, _ = m_h0.integrate_actions(batch)
    assert torch.equal(c1, c2)
    assert torch.equal(f1, f2)

    m_base.train()
    m_h0.train()
    torch.manual_seed(999)
    l1, _ = m_base.compute_loss(batch)
    torch.manual_seed(999)
    l2, _ = m_h0.compute_loss(batch)
    assert torch.equal(l1, l2)


@pytest.mark.parametrize("repr_mode,mult", [("absolute", 1), ("relative", 1), ("both", 2)])
@pytest.mark.parametrize("cond_mode", ["dynamic", "static"])
def test_lerobot_unet_dimensions_and_prechunk_indices(repr_mode, mult, cond_mode):
    from tests.test_baseline_regression import _load_modeling

    mod, StreamingFlowConfig, PolicyFeature = _load_modeling()
    action_dim = 2
    m_len = 2
    cfg = StreamingFlowConfig(
        input_features={"observation.state": PolicyFeature("STATE", (4,))},
        output_features={"action": PolicyFeature("ACTION", (action_dim,))},
        n_obs_steps=2,
        chunk_size=16,
        n_action_steps=8,
        down_dims=(32, 64),
        kernel_size=3,
        n_groups=4,
        embedding_dim=32,
        sfp_method="history",
        sfp_history_len=m_len,
        sfp_history_repr=repr_mode,
        sfp_history_cond_mode=cond_mode,
        sfp_history_use_past_actions=True,
        do_mask_loss_for_padding=True,
    )
    assert cfg.action_delta_indices == list(range(-3, 15))
    model = mod.StreamingFlowModel(cfg)
    assert model.velocity_model.history_len == m_len
    expected_in = action_dim + (mult * m_len * action_dim if cond_mode == "dynamic" else 0)
    assert model.velocity_model.input_dim == expected_in

    # Episode-start pre-chunk padding (action_is_pad=True on pre-chunk slots) must NOT mask out valid future chunks.
    is_pad = torch.zeros(3, 18, dtype=torch.bool)
    is_pad[:, :m_len] = True
    batch = {
        "observation.state": torch.randn(3, 2, 4),
        "action": torch.randn(3, 18, action_dim),
        "action_is_pad": is_pad,
    }
    loss, out_dict = model.compute_loss(batch)
    assert loss.item() > 0.0
    assert "history_dropout_frac" in out_dict
    assert "sigma_hist" in out_dict


def test_lerobot_policy_off_by_one_deque_and_rk4_buffer_invariance():
    from tests.test_baseline_regression import _load_modeling

    mod, StreamingFlowConfig, PolicyFeature = _load_modeling()
    cfg = StreamingFlowConfig(
        input_features={"observation.state": PolicyFeature("STATE", (4,))},
        output_features={"action": PolicyFeature("ACTION", (2,))},
        n_obs_steps=2,
        chunk_size=8,
        n_action_steps=4,
        execution_horizon=3,
        down_dims=(32, 64),
        kernel_size=3,
        n_groups=4,
        embedding_dim=32,
        use_ema=False,
        rollout_initial_action_mode="state",
        sfp_method="history",
        sfp_history_len=2,
        sfp_history_repr="absolute",
    )
    policy = mod.StreamingFlowPolicy(cfg)
    policy.eval()

    # Check chunk carry-over & off-by-one elimination
    x0 = torch.tensor([[1.0, 2.0]])
    x1 = torch.tensor([[3.0, 4.0]])
    x2 = torch.tensor([[5.0, 6.0]])
    policy.set_executed_action_state(x0)
    policy.set_executed_action_state(x1)
    policy.set_executed_action_state(x2)
    init_a, b0 = policy._history_buffer.initial_state_and_buffer()
    assert torch.equal(init_a, x2.unsqueeze(1))
    assert torch.equal(b0[0], x1.unsqueeze(1))
    assert torch.equal(b0[1], x0.unsqueeze(1))

    policy.reset()
    chunk = torch.stack([x0, x1, x2], dim=1)
    policy.set_executed_action_state(chunk)
    init_c, bc = policy._history_buffer.initial_state_and_buffer()
    assert torch.equal(init_c, x2.unsqueeze(1))
    assert torch.equal(bc[0], x1.unsqueeze(1))
    assert torch.equal(bc[1], x0.unsqueeze(1))

    # Spy velocity_model to prove RK4 buffer stays frozen across 4 stages and shifts cleanly between steps.
    recorded_samples: list[Tensor] = []

    class SpyUnet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.granularity_predictor = torch.nn.Linear(8, 1)

        def forward(self, sample: Tensor, timestep: Tensor, global_cond: Tensor, freq: Tensor) -> Tensor:
            del timestep, global_cond, freq
            recorded_samples.append(sample.squeeze(1).detach().clone())
            return torch.ones(sample.shape[0], 1, 2, dtype=sample.dtype, device=sample.device)

    policy.model.velocity_model = SpyUnet()
    batch = {"observation.state": torch.randn(1, 2, 4)}
    chunk_out, _, info = policy.model.integrate_actions(batch, init_action=x2.unsqueeze(1), history_init=[x1.unsqueeze(1), x0.unsqueeze(1)])
    assert info["history_len"] == 2.0
    assert info["integrator"] == "rk4"
    assert len(recorded_samples) == 4 * cfg.n_action_steps

    # Step 0 stages all see history [x1, x0]; Step 1 stages all see [x2, x1]; Step 2 stages all see [a1, x2]
    for stage_s in recorded_samples[0:4]:
        assert torch.allclose(stage_s[:, 2:], torch.cat([x1, x0], dim=-1))
    for stage_s in recorded_samples[4:8]:
        assert torch.allclose(stage_s[:, 2:], torch.cat([x2, x1], dim=-1))
    a1 = chunk_out[:, 0, :]
    for stage_s in recorded_samples[8:12]:
        assert torch.allclose(stage_s[:, 2:], torch.cat([a1, x2], dim=-1))
