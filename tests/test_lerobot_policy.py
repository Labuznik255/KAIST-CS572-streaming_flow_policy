"""End-to-end CPU tests for StreamingFlowPolicy (baseline + Method A, EMA, multi-chunk rollout)."""

from __future__ import annotations

import pytest
import torch

from tests.test_baseline_regression import _load_modeling


@pytest.mark.parametrize("method,cond_mode", [("baseline", "dynamic"), ("history", "dynamic"), ("history", "static")])
@pytest.mark.parametrize("integrator", ["euler", "rk2", "rk4"])
def test_policy_train_ema_and_multichunk_rollout(method, cond_mode, integrator):
    mod, StreamingFlowConfig, PolicyFeature = _load_modeling()
    torch.manual_seed(42)

    cfg = StreamingFlowConfig(
        input_features={"observation.state": PolicyFeature("STATE", (4,))},
        output_features={"action": PolicyFeature("ACTION", (2,))},
        n_obs_steps=2,
        chunk_size=12,
        n_action_steps=6,
        execution_horizon=3,
        down_dims=(32, 64),
        kernel_size=3,
        n_groups=4,
        embedding_dim=32,
        use_ema=True,
        ema_update_after_step=0,
        rollout_initial_action_mode="state",
        use_previous_action_alignment=True,
        sfp_method=method,
        sfp_integrator=integrator,
        sfp_history_len=2,
        sfp_history_repr="relative",
        sfp_history_cond_mode=cond_mode,
        sfp_history_use_past_actions=True,
    )
    policy = mod.StreamingFlowPolicy(cfg)
    policy.train()

    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=1e-3)
    action_len = 14 if (method == "history") else 12
    batch = {
        "observation.state": torch.randn(4, 2, 4),
        "action": torch.randn(4, action_len, 2),
    }

    loss, _ = policy.forward(batch)
    assert torch.isfinite(loss)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    policy.update()

    # Check rollout across multiple replans via select_action
    policy.eval()
    policy.reset()
    actions = []
    for _ in range(7):
        obs = {"observation.state": torch.randn(2, 4)}
        act = policy.select_action(obs)
        assert act.shape == (2, 2)
        assert torch.isfinite(act).all()
        actions.append(act)

    # Check state_dict save/load round-trip
    sd = policy.state_dict()
    policy2 = mod.StreamingFlowPolicy(cfg)
    policy2.load_state_dict(sd, strict=True)


def test_v2_config_defaults_and_validation():
    from policies.streaming_flow.configuration_streaming_flow import PolicyFeature, StreamingFlowV2Config

    cfg = StreamingFlowV2Config(
        input_features={"observation.images.top": PolicyFeature("VISUAL", (3, 96, 96))},
        output_features={"action": PolicyFeature("ACTION", (2,))},
        action_normalization_mode="per_dim",
        sfp_method="history",
        sfp_history_len=3,
    )
    cfg.validate_features()
    assert cfg.action_normalization_mode == "per_dim"
    assert cfg.action_delta_indices == list(range(-4, 15))
    assert cfg.get_optimizer_preset().lr == cfg.optimizer_lr
    assert cfg.get_scheduler_preset().name == cfg.scheduler_name


def test_v2_config_and_processor_if_lerobot_installed():
    pytest.importorskip("lerobot.processor")
    from policies.streaming_flow.configuration_streaming_flow import PolicyFeature, StreamingFlowV2Config
    from policies.streaming_flow.processor_streaming_flow import make_streaming_flow_pre_post_processors

    cfg = StreamingFlowV2Config(
        input_features={"observation.images.top": PolicyFeature("VISUAL", (3, 96, 96))},
        output_features={"action": PolicyFeature("ACTION", (2,))},
        action_normalization_mode="global",
        sfp_method="history",
    )
    stats = {"action": {"min": torch.tensor([0.0, 10.0]), "max": torch.tensor([512.0, 256.0])}}
    pre, post = make_streaming_flow_pre_post_processors(cfg, dataset_stats=stats)
    assert pre is not None and post is not None
