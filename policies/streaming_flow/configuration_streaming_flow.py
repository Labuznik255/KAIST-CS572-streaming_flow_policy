# RECONSTRUCTED — verify against fork
"""Configuration dataclass for Streaming Flow Policy and crossing extensions."""

from dataclasses import dataclass, field
from typing import Any

try:
    from lerobot.configs.policies import PreTrainedConfig  # type: ignore[import-not-found]
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature  # type: ignore[import-not-found]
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
    class PreTrainedConfig:
        input_features: dict[str, PolicyFeature] = field(default_factory=dict)
        output_features: dict[str, PolicyFeature] = field(default_factory=dict)

        @classmethod
        def register_subclass(cls, _name: str):
            def _decorator(subcls):
                return subcls

            return _decorator


@PreTrainedConfig.register_subclass("streaming_flow")
@dataclass
class StreamingFlowConfig(PreTrainedConfig):
    """Configuration for Streaming Flow Policy (baseline + Method A / Method B)."""

    # Observation / action horizons
    n_obs_steps: int = 2
    chunk_size: int = 16
    n_action_steps: int = 8

    # Normalization & padding
    normalization_mapping: dict[str, Any] = field(
        default_factory=lambda: {
            "VISUAL": "IDENTITY",
            "STATE": "MIN_MAX",
            "ACTION": "MIN_MAX",
        }
    )
    action_normalization_mode: str = "global"
    do_mask_loss_for_padding: bool = False

    # Vision encoder
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: Any = None
    use_separate_rgb_encoder_per_camera: bool = False
    use_group_norm: bool = True
    freeze_vision_encoder: bool = False
    resize_shape: tuple[int, int] | None = None
    crop_shape: tuple[int, int] | None = (84, 84)
    crop_is_random: bool = True
    image_dropout: float = 0.0
    image_feature_dim: int = 64
    sfp_use_imagenet_visual_norm: bool = True

    # UNet / conditioning architecture
    down_dims: tuple[int, ...] = (256, 512, 1024)
    kernel_size: int = 5
    n_groups: int = 8
    embedding_dim: int = 128
    timestep_embedding_scale: float = 100.0
    frequency_embedding_scale: float = 100.0
    updownsample_type: str = "conv"
    compile_model: bool = False
    compile_mode: str = "default"

    # EMA
    use_ema: bool = True
    ema_decay: float = 0.995
    ema_min_decay: float = 0.0
    ema_update_after_step: int = 0

    # Rollout / alignment
    use_previous_action_alignment: bool = True
    rollout_initial_action_mode: str = "auto"
    rollout_initial_action: tuple[float, ...] = (0.0, 0.0)

    # Core SFP hyperparameters
    sfp_k: float = 10.0
    sfp_sigma0: float = 0.1
    sfp_num_train_points: int = 4
    sfp_use_adaptive_freq: bool = True
    sfp_use_step_scaling: bool = True
    sfp_freq_min: float = 0.25
    sfp_freq_max: float = 4.0
    sfp_freq_reg_weight: float = 0.0
    sfp_clamp_freq_during_training: bool = True
    sfp_clamp_freq_during_eval: bool = True

    # Integrator & method selector (M1)
    sfp_integrator: str = "rk4"  # "euler" | "rk2" | "rk4"
    sfp_method: str = "baseline"  # "baseline" | "history" | "phase_space"

    # Method A (history conditioning, SPEC §4.2)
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
        if self.sfp_pd_omega is None:
            self.sfp_pd_omega = float(self.sfp_k)
        if self.sfp_sigma_a is None:
            self.sfp_sigma_a = float(self.sfp_sigma0)
        if self.sfp_sigma_u is None:
            self.sfp_sigma_u = float(self.sfp_sigma_a) * float(self.sfp_pd_omega)

    @property
    def effective_execution_horizon(self) -> int:
        return int(self.n_action_steps)

    @property
    def robot_state_feature(self) -> PolicyFeature | None:
        if OBS_STATE in self.input_features:
            return self.input_features[OBS_STATE]
        return None

    @property
    def action_feature(self) -> PolicyFeature | None:
        if ACTION in self.output_features:
            return self.output_features[ACTION]
        return None

    @property
    def image_features(self) -> dict[str, PolicyFeature]:
        return {
            key: feat
            for key, feat in self.input_features.items()
            if str(getattr(feat.type, "value", feat.type)).upper() == "VISUAL"
            or key == OBS_IMAGES
            or key.startswith(f"{OBS_IMAGES}.")
        }

    @property
    def observation_delta_indices(self) -> list[int]:
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list[int]:
        if self.use_previous_action_alignment:
            return list(range(-1, self.chunk_size - 1))
        return list(range(self.chunk_size))

    def validate_features(self) -> None:
        if not self.image_features and self.robot_state_feature is None:
            raise ValueError("StreamingFlowConfig requires at least one image or state feature.")
        if self.action_feature is None:
            raise ValueError("StreamingFlowConfig requires an action output feature (`action`).")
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
        if self.sfp_spline_bc not in {"natural", "not-a-knot"}:
            raise ValueError(f"Invalid sfp_spline_bc={self.sfp_spline_bc!r}.")
        if self.sfp_spline_smoothing not in {"none", "savgol"}:
            raise ValueError(f"Invalid sfp_spline_smoothing={self.sfp_spline_smoothing!r}.")
