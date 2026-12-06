# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Configuration dataclasses for Streaming Flow Policy and crossing extensions."""

from dataclasses import dataclass, field
from typing import Any

try:
    from lerobot.configs import NormalizationMode, PolicyFeature, PreTrainedConfig  # type: ignore[import-not-found]
    from lerobot.optim import AdamWConfig, DiffuserSchedulerConfig  # type: ignore[import-not-found]
    from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE  # type: ignore[import-not-found]
except ImportError:  # Standalone CPU fallback without LeRobot installed
    from enum import Enum

    ACTION = "action"
    OBS_IMAGES = "observation.images"
    OBS_STATE = "observation.state"

    class FeatureType(str, Enum):
        STATE = "STATE"
        VISUAL = "VISUAL"
        ENV = "ENV"
        ACTION = "ACTION"

    class NormalizationMode(str, Enum):
        MIN_MAX = "MIN_MAX"
        MEAN_STD = "MEAN_STD"
        IDENTITY = "IDENTITY"

    @dataclass
    class PolicyFeature:
        type: FeatureType | str
        shape: tuple[int, ...]

    @dataclass
    class AdamWConfig:
        lr: float = 1e-4
        betas: tuple[float, float] = (0.9, 0.999)
        eps: float = 1e-8
        weight_decay: float = 1e-6
        grad_clip_norm: float = 1.0

    @dataclass
    class DiffuserSchedulerConfig:
        name: str = "cosine"
        num_warmup_steps: int = 500

    @dataclass
    class PreTrainedConfig:
        input_features: dict[str, PolicyFeature] = field(default_factory=dict)
        output_features: dict[str, PolicyFeature] = field(default_factory=dict)
        device: str = "cpu"
        type: str = "streaming_flow"

        @classmethod
        def register_subclass(cls, name: str):
            def _decorator(subcls):
                subcls.type = name
                return subcls

            return _decorator

        @property
        def robot_state_feature(self) -> PolicyFeature | None:
            return self.input_features.get(OBS_STATE)

        @property
        def action_feature(self) -> PolicyFeature | None:
            return self.output_features.get(ACTION)

        @property
        def image_features(self) -> dict[str, PolicyFeature]:
            return {
                key: feat
                for key, feat in self.input_features.items()
                if str(getattr(feat.type, "value", feat.type)).upper() == "VISUAL"
                or key == OBS_IMAGES
                or key.startswith(f"{OBS_IMAGES}.")
            }


@PreTrainedConfig.register_subclass("streaming_flow")
@dataclass
class StreamingFlowConfig(PreTrainedConfig):
    """Configuration for Streaming Flow Policy (baseline + Method A / Method B)."""

    # Observation / action horizons
    n_obs_steps: int = 2
    chunk_size: int = 16
    n_action_steps: int = 8
    execution_horizon: int | None = None
    use_previous_action_alignment: bool = False

    normalization_mapping: dict[str, Any] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )
    action_normalization_mode: str = "global"
    drop_n_last_frames: int = 7

    # Vision encoder
    vision_backbone: str = "resnet18"
    resize_shape: tuple[int, int] | None = None
    crop_ratio: float = 1.0
    crop_shape: tuple[int, int] | None = None
    crop_is_random: bool = True
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    freeze_vision_encoder: bool = False
    use_group_norm: bool = True
    image_feature_dim: int = 512
    image_dropout: float = 0.1
    use_separate_rgb_encoder_per_camera: bool = True
    sfp_use_imagenet_visual_norm: bool = True

    # Streaming flow UNet backbone
    down_dims: tuple[int, ...] = (256, 512, 1024)
    kernel_size: int = 5
    n_groups: int = 8
    embedding_dim: int = 256
    updownsample_type: str = "linear"  # "linear" or "conv"
    timestep_embedding_scale: float = 100.0
    frequency_embedding_scale: float = 0.1

    # Core SFP hyperparameters
    sfp_sigma0: float = 0.4
    sfp_k: float = 10.0
    sfp_num_train_points: int = 4
    sfp_use_adaptive_freq: bool = True
    sfp_use_step_scaling: bool = True
    sfp_freq_min: float = 0.2
    sfp_freq_max: float = 5.0
    sfp_clamp_freq_during_training: bool = False
    sfp_clamp_freq_during_eval: bool = True
    sfp_freq_reg_weight: float = 0.0

    # Rollout initialization
    rollout_initial_action_mode: str = "auto"  # "auto", "zero", "constant", or "state"
    rollout_initial_action: tuple[float, ...] | None = None

    # Optional CLIP flags retained for processor/config schema compatibility
    sfp_use_clip_image_conditioning: bool = False
    sfp_use_clip_text_conditioning: bool = False
    sfp_freeze_clip: bool = True
    vision_encoder_name: str = "openai/clip-vit-base-patch16"
    text_encoder_name: str = "openai/clip-vit-base-patch16"
    tokenizer_max_length: int = 77
    tokenizer_padding: str = "max_length"
    tokenizer_padding_side: str = "right"
    tokenizer_truncation: bool = True
    clip_image_resize_shape: tuple[int, int] | None = None
    clip_image_crop_shape: tuple[int, int] | None = (224, 224)
    clip_image_crop_is_random: bool = True
    clip_text_projection_dim: int = 256

    # Loss & optimization
    do_mask_loss_for_padding: bool = False
    use_amp: bool = True
    compile_model: bool = False
    compile_mode: str = "reduce-overhead"
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.999)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6
    optimizer_grad_clip_norm: float = 1.0
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500
    use_ema: bool = True
    ema_decay: float = 0.9999
    ema_min_decay: float = 0.0
    ema_update_after_step: int = 0

    # Integrator & method selector (M1–M5)
    sfp_integrator: str = "rk4"  # "euler" | "rk2" | "rk4"
    sfp_method: str = "baseline"  # "baseline" | "history" | "phase_space"

    # Method A (dynamic action history conditioning, SPEC §4.2)
    sfp_history_len: int = 2
    sfp_history_dt: float | None = None
    sfp_history_repr: str = "absolute"  # "absolute" | "relative" | "both"
    sfp_history_cond_mode: str = "dynamic"  # "dynamic" | "static"
    sfp_history_noise_scale: float = 0.75
    sfp_history_noise_decay: bool = False
    sfp_history_dropout_p: float = 0.1
    sfp_history_dropout_mode: str = "copy_current"  # "copy_current" | "zeros"
    sfp_history_use_past_actions: bool = True
    sfp_history_eval_noise: float = 0.0

    # Method B (phase-space PD-CFM, SPEC §5.2)
    sfp_pd_omega: float | None = None
    sfp_sigma_a: float | None = None
    sfp_sigma_u: float | None = None
    sfp_velocity_scale: float | str = "auto"
    sfp_accel_scale: float | str = "auto"
    sfp_spline_bc: str = "natural"  # "natural" | "not-a-knot"
    sfp_spline_smoothing: str = "none"  # "none" | "savgol"
    sfp_smooth_window: int = 5
    sfp_smooth_polyorder: int = 2
    sfp_u0_mode: str = "zero"  # "zero" | "finite_diff"
    sfp_u_carry_mode: str = "integrated"  # "integrated" | "measured"

    def __post_init__(self) -> None:
        if hasattr(super(), "__post_init__"):
            super().__post_init__()

        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                "The chunk size is the upper bound for the number of action steps per model invocation. "
                f"Got {self.n_action_steps=} and {self.chunk_size=}."
            )
        if self.execution_horizon is not None and not 1 <= self.execution_horizon <= self.n_action_steps:
            raise ValueError(
                "`execution_horizon` must be between 1 and `n_action_steps`, inclusive. "
                f"Got {self.execution_horizon=} and {self.n_action_steps=}."
            )
        if not self.vision_backbone.startswith("resnet"):
            raise ValueError(
                f"`vision_backbone` must be one of the ResNet variants. Got {self.vision_backbone}."
            )
        if self.updownsample_type not in {"linear", "conv"}:
            raise ValueError(
                f"`updownsample_type` must be one of ['linear', 'conv']. Got {self.updownsample_type}."
            )
        if self.resize_shape is not None and (
            len(self.resize_shape) != 2 or any(d <= 0 for d in self.resize_shape)
        ):
            raise ValueError(f"`resize_shape` must be a pair of positive integers. Got {self.resize_shape}.")
        if not (0 < self.crop_ratio <= 1.0):
            raise ValueError(f"`crop_ratio` must be in (0, 1]. Got {self.crop_ratio}.")
        if self.resize_shape is not None:
            if self.crop_ratio < 1.0:
                self.crop_shape = (
                    int(self.resize_shape[0] * self.crop_ratio),
                    int(self.resize_shape[1] * self.crop_ratio),
                )
            else:
                self.crop_shape = None
        if self.crop_shape is not None and (self.crop_shape[0] <= 0 or self.crop_shape[1] <= 0):
            raise ValueError(f"`crop_shape` must have positive dimensions. Got {self.crop_shape}.")
        if self.sfp_sigma0 < 0.0:
            raise ValueError(f"`sfp_sigma0` must be non-negative. Got {self.sfp_sigma0}.")
        if self.sfp_k < 0.0:
            raise ValueError(f"`sfp_k` must be non-negative. Got {self.sfp_k}.")
        if self.sfp_num_train_points <= 0:
            raise ValueError(f"`sfp_num_train_points` must be positive. Got {self.sfp_num_train_points}.")
        if self.sfp_freq_min <= 0.0:
            raise ValueError(f"`sfp_freq_min` must be > 0. Got {self.sfp_freq_min}.")
        if self.sfp_freq_max < self.sfp_freq_min:
            raise ValueError(
                f"`sfp_freq_max` must be >= `sfp_freq_min`. Got {self.sfp_freq_min=} and {self.sfp_freq_max=}."
            )
        if self.rollout_initial_action_mode not in {"auto", "zero", "constant", "state"}:
            raise ValueError(
                "`rollout_initial_action_mode` must be one of ['auto', 'constant', 'state', 'zero']. "
                f"Got {self.rollout_initial_action_mode}."
            )
        if self.rollout_initial_action_mode == "constant" and self.rollout_initial_action is None:
            raise ValueError(
                "`rollout_initial_action` must be provided when `rollout_initial_action_mode='constant'`."
            )

        if self.sfp_integrator not in {"euler", "rk2", "rk4"}:
            raise ValueError(
                f"Invalid sfp_integrator={self.sfp_integrator!r}. Expected 'euler', 'rk2', or 'rk4'."
            )
        if self.sfp_method not in {"baseline", "history", "phase_space"}:
            raise ValueError(
                f"Invalid sfp_method={self.sfp_method!r}. Expected 'baseline', 'history', or 'phase_space'."
            )
        if self.sfp_method == "history" and self.sfp_history_len < 0:
            raise ValueError(f"sfp_history_len must be >= 0, got {self.sfp_history_len}.")
        if self.sfp_method == "phase_space" and self.chunk_size < 4:
            raise ValueError(f"phase_space requires chunk_size >= 4, got {self.chunk_size}.")
        if self.sfp_history_repr not in {"absolute", "relative", "both"}:
            raise ValueError(f"Invalid sfp_history_repr={self.sfp_history_repr!r}.")
        if self.sfp_history_cond_mode not in {"dynamic", "static"}:
            raise ValueError(f"Invalid sfp_history_cond_mode={self.sfp_history_cond_mode!r}.")
        if self.sfp_history_dropout_mode not in {"copy_current", "zeros"}:
            raise ValueError(f"Invalid sfp_history_dropout_mode={self.sfp_history_dropout_mode!r}.")
        if not 0.0 <= self.sfp_history_dropout_p <= 1.0:
            raise ValueError(
                f"`sfp_history_dropout_p` must be in [0, 1]. Got {self.sfp_history_dropout_p}."
            )
        if self.sfp_history_noise_scale < 0.0:
            raise ValueError(
                f"`sfp_history_noise_scale` must be non-negative. Got {self.sfp_history_noise_scale}."
            )
        if self.sfp_spline_bc not in {"natural", "not-a-knot"}:
            raise ValueError(f"Invalid sfp_spline_bc={self.sfp_spline_bc!r}.")
        if self.sfp_spline_smoothing not in {"none", "savgol"}:
            raise ValueError(f"Invalid sfp_spline_smoothing={self.sfp_spline_smoothing!r}.")

        if self.sfp_pd_omega is None:
            self.sfp_pd_omega = float(self.sfp_k)
        if self.sfp_sigma_a is None:
            self.sfp_sigma_a = float(self.sfp_sigma0)
        if self.sfp_sigma_u is None:
            self.sfp_sigma_u = float(self.sfp_sigma_a) * float(self.sfp_pd_omega)

        self.drop_n_last_frames = self.chunk_size - self.n_action_steps - self.n_obs_steps + 1

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> DiffuserSchedulerConfig:
        return DiffuserSchedulerConfig(
            name=self.scheduler_name,
            num_warmup_steps=self.scheduler_warmup_steps,
        )

    @property
    def effective_execution_horizon(self) -> int:
        return self.n_action_steps if self.execution_horizon is None else self.execution_horizon

    def validate_features(self) -> None:
        if not self.image_features and self.robot_state_feature is None:
            raise ValueError("StreamingFlowConfig requires at least one image or state feature.")
        if self.action_feature is None:
            raise ValueError("StreamingFlowConfig requires an action output feature (`action`).")

        if self.resize_shape is None and self.crop_shape is not None and len(self.image_features) > 0:
            for key, image_ft in self.image_features.items():
                if self.crop_shape[0] > image_ft.shape[1] or self.crop_shape[1] > image_ft.shape[2]:
                    raise ValueError(
                        f"`crop_shape` should fit within the image shapes. Got {self.crop_shape} "
                        f"and image shape {image_ft.shape} for `{key}`."
                    )

        if len(self.image_features) > 0:
            first_key, first_ft = next(iter(self.image_features.items()))
            for key, image_ft in self.image_features.items():
                if image_ft.shape != first_ft.shape:
                    raise ValueError(
                        f"`{key}` shape {image_ft.shape} does not match `{first_key}` shape {first_ft.shape}."
                    )

    @property
    def observation_delta_indices(self) -> list[int]:
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list[int]:
        base_start = 1 - self.n_obs_steps
        if (
            self.sfp_method == "history"
            and self.sfp_history_use_past_actions
            and self.sfp_history_len > 0
        ):
            return list(range(base_start - self.sfp_history_len, base_start + self.chunk_size))
        return list(range(base_start, base_start + self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None


@PreTrainedConfig.register_subclass("streaming_flow_v2")
@dataclass
class StreamingFlowV2Config(StreamingFlowConfig):
    """Streaming Flow variant with multi-point supervision and configurable action normalization."""

    action_normalization_mode: str = "global"  # "global" or "per_dim"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.action_normalization_mode not in {"global", "per_dim"}:
            raise ValueError(
                "`action_normalization_mode` must be 'global' or 'per_dim'. "
                f"Got {self.action_normalization_mode}."
            )
