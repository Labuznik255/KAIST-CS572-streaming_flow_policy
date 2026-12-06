"""Streaming Flow Policy extensions package.

Keep package initialization lightweight so LeRobot-free modules
(``interpolation`` and ``flow_utils``) can be imported in standalone CPU
environments without ``lerobot``, ``einops``, or ``torchvision``.
"""

__all__ = ["configuration_streaming_flow", "flow_utils", "interpolation"]
