"""Bit-for-bit baseline regression tests for StreamingFlowModel.

Captures and verifies exact parity against pre-refactor fixtures generated from
the original RK4 ``modeling_streaming_flow.py``. Uses test-only ``sys.modules``
stubs when LeRobot / einops / torchvision are not installed.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "baseline_regression.pt"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_lerobot_test_stubs() -> None:
    """Register minimal test-only stubs so modeling_streaming_flow imports on CPU."""
    if "einops" not in sys.modules:
        einops_stub = types.ModuleType("einops")
        einops_stub.rearrange = lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("einops stub should not be called in state-only tests")
        )
        sys.modules["einops"] = einops_stub

    if "torchvision" not in sys.modules:
        tv_stub = types.ModuleType("torchvision")
        tv_stub.transforms = types.SimpleNamespace()
        tv_stub.models = types.SimpleNamespace()
        sys.modules["torchvision"] = tv_stub

    if "lerobot" not in sys.modules:
        lerobot_pkg = types.ModuleType("lerobot")
        lerobot_utils = types.ModuleType("lerobot.utils")
        lerobot_const = types.ModuleType("lerobot.utils.constants")
        lerobot_const.ACTION = "action"
        lerobot_const.OBS_IMAGES = "observation.images"
        lerobot_const.OBS_STATE = "observation.state"
        lerobot_pkg.utils = lerobot_utils
        lerobot_utils.constants = lerobot_const
        sys.modules["lerobot"] = lerobot_pkg
        sys.modules["lerobot.utils"] = lerobot_utils
        sys.modules["lerobot.utils.constants"] = lerobot_const

    import policies  # noqa: F401

    if "policies.pretrained" not in sys.modules:
        pretrained_mod = types.ModuleType("policies.pretrained")

        class PreTrainedPolicy(nn.Module):
            def __init__(self, config, *args, **kwargs):
                super().__init__()
                self.config = config

        pretrained_mod.PreTrainedPolicy = PreTrainedPolicy
        sys.modules["policies.pretrained"] = pretrained_mod

    if "policies.utils" not in sys.modules:
        utils_mod = types.ModuleType("policies.utils")
        utils_mod.get_output_shape = lambda module, input_shape: module(torch.zeros(input_shape)).shape

        def _populate_queues(queues, batch):
            for key, queue in queues.items():
                if key in batch:
                    queue.append(batch[key])
            return queues

        utils_mod.populate_queues = _populate_queues
        sys.modules["policies.utils"] = utils_mod


def _load_modeling():
    _ensure_lerobot_test_stubs()
    from policies.streaming_flow.configuration_streaming_flow import PolicyFeature, StreamingFlowConfig

    mod = importlib.import_module("policies.streaming_flow.modeling_streaming_flow")
    return mod, StreamingFlowConfig, PolicyFeature


def _build_fixture_case():
    mod, StreamingFlowConfig, PolicyFeature = _load_modeling()
    torch.manual_seed(12345)
    config = StreamingFlowConfig(
        input_features={"observation.state": PolicyFeature("STATE", (4,))},
        output_features={"action": PolicyFeature("ACTION", (2,))},
        n_obs_steps=2,
        chunk_size=16,
        n_action_steps=8,
        down_dims=(32, 64),
        kernel_size=3,
        n_groups=4,
        embedding_dim=32,
        updownsample_type="conv",
        frequency_embedding_scale=100.0,
        sfp_freq_min=0.25,
        sfp_freq_max=4.0,
        sfp_clamp_freq_during_training=True,
        use_previous_action_alignment=True,
        rollout_initial_action=(0.0, 0.0),
        sfp_use_adaptive_freq=True,
        sfp_use_step_scaling=True,
        sfp_num_train_points=4,
        sfp_k=10.0,
        sfp_sigma0=0.1,
    )
    config.validate_features()
    model = mod.StreamingFlowModel(config)

    torch.manual_seed(999)
    batch = {
        "observation.state": torch.randn(3, 2, 4, dtype=torch.float32),
        # Present so pre-refactor _initial_action (which reads OBS_IMAGES shape/device/dtype) succeeds.
        "observation.images": torch.zeros(3, 2, 1, 3, 4, 4, dtype=torch.float32),
        "action": torch.randn(3, 16, 2, dtype=torch.float32),
    }
    init_action = torch.randn(3, 1, 2, dtype=torch.float32)
    return model, config, batch, init_action


def capture_outputs() -> dict:
    model, _config, batch, init_action = _build_fixture_case()
    param_meta = [(name, tuple(param.shape)) for name, param in model.named_parameters()]

    model.eval()
    with torch.no_grad():
        torch.manual_seed(2026)
        chunk_init, final_init, info_init = model.integrate_actions(batch, init_action=init_action)
        torch.manual_seed(2026)
        chunk_zero, final_zero, info_zero = model.integrate_actions(batch, init_action=None)

    model.train()
    torch.manual_seed(2027)
    loss, loss_dict = model.compute_loss(batch)

    return {
        "param_meta": param_meta,
        "chunk_init": chunk_init.detach().clone(),
        "final_init": final_init.detach().clone(),
        "info_init": info_init,
        "chunk_zero": chunk_zero.detach().clone(),
        "final_zero": final_zero.detach().clone(),
        "info_zero": info_zero,
        "loss": loss.detach().clone(),
        "loss_dict": loss_dict,
    }


def save_fixture(path: Path = FIXTURE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = capture_outputs()
    torch.save(data, path)


def test_baseline_bit_for_bit_regression():
    assert FIXTURE_PATH.exists(), f"Missing baseline regression fixture at {FIXTURE_PATH}"
    expected = torch.load(FIXTURE_PATH, map_location="cpu", weights_only=False)
    actual = capture_outputs()

    assert actual["param_meta"] == expected["param_meta"]
    assert torch.equal(actual["chunk_init"], expected["chunk_init"])
    assert torch.equal(actual["final_init"], expected["final_init"])
    assert actual["info_init"] == expected["info_init"]
    assert torch.equal(actual["chunk_zero"], expected["chunk_zero"])
    assert torch.equal(actual["final_zero"], expected["final_zero"])
    assert actual["info_zero"] == expected["info_zero"]
    assert torch.equal(actual["loss"], expected["loss"])
    assert actual["loss_dict"] == expected["loss_dict"]


def test_state_only_fallback_matches_without_images():
    model, _config, batch, init_action = _build_fixture_case()
    batch_state_only = {
        "observation.state": batch["observation.state"],
        "action": batch["action"],
    }
    model.eval()
    with torch.no_grad():
        c1, f1, i1 = model.integrate_actions(batch, init_action=init_action)
        c2, f2, i2 = model.integrate_actions(batch_state_only, init_action=init_action)
        c3, f3, _ = model.integrate_actions(batch_state_only, init_action=None)
        c4, f4, _ = model.integrate_actions(batch, init_action=None)

    assert torch.equal(c1, c2)
    assert torch.equal(f1, f2)
    assert i1 == i2
    assert torch.equal(c3, c4)
    assert torch.equal(f3, f4)


def test_integrator_switch_and_method_not_implemented():
    mod, StreamingFlowConfig, PolicyFeature = _load_modeling()

    for integrator in ("euler", "rk2", "rk4"):
        torch.manual_seed(12345)
        cfg = StreamingFlowConfig(
            input_features={"observation.state": PolicyFeature("STATE", (4,))},
            output_features={"action": PolicyFeature("ACTION", (2,))},
            down_dims=(32, 64),
            kernel_size=3,
            n_groups=4,
            embedding_dim=32,
            sfp_integrator=integrator,
        )
        m = mod.StreamingFlowModel(cfg)
        m.eval()
        b = {"observation.state": torch.zeros(2, 2, 4)}
        with torch.no_grad():
            chunk, final, _ = m.integrate_actions(b)
        assert chunk.shape == (2, cfg.n_action_steps, 2)
        assert final.shape == (2, 1, 2)

    for method in ("phase_space",):
        cfg = StreamingFlowConfig(
            input_features={"observation.state": PolicyFeature("STATE", (4,))},
            output_features={"action": PolicyFeature("ACTION", (2,))},
            down_dims=(32, 64),
            kernel_size=3,
            n_groups=4,
            embedding_dim=32,
            sfp_method=method,
        )
        m = mod.StreamingFlowModel(cfg)
        b = {"observation.state": torch.zeros(2, 2, 4), "action": torch.zeros(2, 16, 2)}
        with pytest.raises(NotImplementedError):
            m.integrate_actions(b)
        with pytest.raises(NotImplementedError):
            m.compute_loss(b)


def test_install_policy_script_idempotent_and_errors(tmp_path):
    script = REPO_ROOT / "scripts" / "install_policy.sh"
    bad_root = tmp_path / "missing_lerobot"
    res_bad = subprocess.run([str(script), str(bad_root)], capture_output=True, text=True)
    assert res_bad.returncode != 0

    fake_root = tmp_path / "lerobot"
    policies_dir = fake_root / "src" / "lerobot" / "policies"
    policies_dir.mkdir(parents=True)

    res1 = subprocess.run([str(script), str(fake_root)], capture_output=True, text=True)
    assert res1.returncode == 0, res1.stderr
    link_path = policies_dir / "streaming_flow"
    assert link_path.is_symlink()
    assert link_path.resolve() == (REPO_ROOT / "policies" / "streaming_flow").resolve()

    # Running twice should be idempotent.
    res2 = subprocess.run([str(script), str(fake_root)], capture_output=True, text=True)
    assert res2.returncode == 0, res2.stderr
    assert link_path.is_symlink()

    # Pre-existing real directory triggers per-file symlink installation without deleting sibling files.
    real_root = tmp_path / "lerobot_existing"
    real_policy_dir = real_root / "src" / "lerobot" / "policies" / "streaming_flow"
    real_policy_dir.mkdir(parents=True)
    sentinel = real_policy_dir / "custom_sibling.txt"
    sentinel.write_text("keep")

    res3 = subprocess.run([str(script), str(real_root)], capture_output=True, text=True)
    assert res3.returncode == 0, res3.stderr
    assert sentinel.read_text() == "keep"
    assert (real_policy_dir / "modeling_streaming_flow.py").is_symlink()
    assert (real_policy_dir / "modeling_streaming_flow_v2.py").is_symlink()
    assert (real_policy_dir / "processor_streaming_flow.py").is_symlink()


if __name__ == "__main__":
    save_fixture()
    print(f"Saved baseline regression fixture to {FIXTURE_PATH}")
