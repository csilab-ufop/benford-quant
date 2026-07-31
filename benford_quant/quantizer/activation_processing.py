"""
Smoothing preprocessor for activation quantization.

Computed online (per forward batch) so it does not require a separate
calibration pass.

Smoothing follows the SmoothQuant idea: a per-input-channel scale s migrates
quantization difficulty from the activation X to the weight W of the same
nn.Linear. Since linear(X, W) = linear(X / s, W * s), we divide the activation
by s before quantization and multiply the weight by s in the matmul of the
same forward call. This keeps the underlying computation mathematically
equivalent.
"""

from typing import Any, Dict, Optional, Tuple

import torch


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


class ActivationSmoother:
    """SmoothQuant-style per-input-channel scaling, computed online.

    For an input X of shape [..., C_in] and weight W of shape [C_out, C_in]:
        s[c] = max(|X[..., c]|)^alpha / max(|W[:, c]|)^(1 - alpha)
    The activation becomes X / s and the weight used in the matmul becomes
    W * s (broadcast over the output dim). The two operations cancel out
    mathematically, but X / s has a flatter per-channel range, which makes it
    easier to quantize.
    """

    def __init__(self, alpha: float = 0.5, eps: float = 1e-5):
        if not (0.0 <= float(alpha) <= 1.0):
            raise ValueError("Smoothing 'alpha' must be in [0, 1].")
        self.alpha = float(alpha)
        self.eps = float(eps)

    def compute_scale(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # Per-input-channel activation magnitude (reduce over every dim but the last).
        act_max = x.detach().abs().reshape(-1, x.shape[-1]).amax(dim=0)
        # Per-input-channel weight magnitude (reduce over the output dim).
        w_max = weight.detach().abs().amax(dim=0)

        act_max = act_max.to(torch.float32).clamp_min(self.eps)
        w_max = w_max.to(torch.float32).clamp_min(self.eps)

        scale = (act_max.pow(self.alpha) / w_max.pow(1.0 - self.alpha))
        return scale.clamp_min(self.eps)


class ActivationPreprocessor:
    """Optional smoothing wrapper for activation quantization."""

    def __init__(self, smoother: Optional[ActivationSmoother] = None):
        self.smoother = smoother

    @property
    def enabled(self) -> bool:
        return self.smoother is not None

    @property
    def smoothing_enabled(self) -> bool:
        return self.smoother is not None

    def prepare(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (x_to_quantize, weight_for_matmul).

        weight_for_matmul equals `weight` unless smoothing is active. The caller
        must use this returned weight in the linear projection (not the original
        weight stored in nn.Linear), so that the smoothing scale cancels out.
        """
        if self.smoother is None:
            return x, weight

        scale = self.smoother.compute_scale(x, weight)
        scale_x = scale.to(device=x.device, dtype=x.dtype)
        x_proc = x / scale_x
        scale_w = scale.to(device=weight.device, dtype=weight.dtype)
        weight_proc = weight * scale_w  # broadcasts over output dim
        return x_proc, weight_proc

    def describe(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"smoothing_enabled": self.smoothing_enabled}
        if self.smoother is not None:
            info["smoothing_alpha"] = self.smoother.alpha
        return info


def build_activation_preprocessor(cfg: Optional[Dict[str, Any]]) -> Optional[ActivationPreprocessor]:
    """Build an `ActivationPreprocessor` from a YAML-style config dict.

    Expected schema (all fields optional):

        activation_preprocessing:
          smoothing:
            enabled: true
            alpha: 0.5

    Returns None when smoothing is not enabled.
    """
    if not isinstance(cfg, dict):
        return None

    smooth_cfg = cfg.get("smoothing") or {}
    if not _as_bool(smooth_cfg.get("enabled"), False):
        return None

    smoother = ActivationSmoother(
        alpha=float(smooth_cfg.get("alpha", 0.5)),
        eps=float(smooth_cfg.get("eps", 1e-5)),
    )
    return ActivationPreprocessor(smoother=smoother)
