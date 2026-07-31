"""
Benford-Quant quantizer with switchable logic and bit-packing (2..8 bits per value).
"""

from typing import Any, Tuple, Dict, Optional
import torch
import numpy as np
from .base_quantizer import BaseQuantizer

# ============================================================
# Bit pack / unpack utilities
# ============================================================

def pack_bits(indices: torch.Tensor, n_bits: int) -> torch.ByteTensor:
    if n_bits < 1 or n_bits > 8:
        raise ValueError("n_bits must be in [1, 8].")
    mask_val = (1 << n_bits) - 1
    values_per_byte = 8 // n_bits
    if values_per_byte < 1:
        values_per_byte = 1

    flat = indices.reshape(-1).to(torch.int64)
    if torch.any(flat < 0) or torch.any(flat > mask_val):
        raise ValueError(f"indices out of range [0, {mask_val}] for n_bits={n_bits}")

    pad_size = (-flat.numel()) % values_per_byte
    if pad_size > 0:
        flat = torch.cat([flat, torch.zeros(pad_size, dtype=flat.dtype, device=flat.device)])
    flat = flat.view(-1, values_per_byte)

    packed = torch.zeros(flat.shape[0], dtype=torch.uint8, device=flat.device)
    mask = torch.tensor(mask_val, dtype=torch.uint8, device=flat.device)

    for i in range(values_per_byte):
        vals_uint8 = flat[:, i].to(torch.uint8) & mask
        shift = i * n_bits
        packed |= vals_uint8 << shift

    return packed


def unpack_bits(packed: torch.ByteTensor, n_bits: int, length: int) -> torch.Tensor:
    if n_bits < 1 or n_bits > 8:
        raise ValueError("n_bits must be in [1, 8].")

    values_per_byte = 8 // n_bits
    if values_per_byte < 1:
        values_per_byte = 1

    mask_val = (1 << n_bits) - 1
    mask = torch.tensor(mask_val, dtype=packed.dtype, device=packed.device)

    parts = []
    for shift_idx in range(values_per_byte):
        vals = (packed >> (shift_idx * n_bits)) & mask
        parts.append(vals.to(torch.int64))

    flat = torch.stack(parts, dim=1).reshape(-1)[:length]
    return flat.to(torch.int64)


# ============================================================
# Core Benford implementations
# ============================================================

class _BaseBenfordImplementation(BaseQuantizer):
    def __init__(
        self,
        n_bits: int,
        group_size: int = 128,
        level_distribution: str = "log-uniform",
        min_level: Optional[float] = None,
        min_exponent: Optional[int] = None,
        range: Optional[int] = None,
    ):
        super().__init__(n_bits)
        if group_size <= 0:
            raise ValueError("Group size must be positive.")
        self.group_size = group_size
        self.level_distribution = level_distribution

        if min_exponent is not None and range is not None:
            raise ValueError("Specify either 'range' or 'min_exponent', not both.")
        if range is not None:
            min_exponent = -abs(range)

        if min_exponent is not None:
            self.min_exponent = int(min_exponent)
            self.min_level = float(10.0 ** self.min_exponent)
        else:
            if min_level is None:
                min_level = 1e-3
            if min_level <= 0:
                raise ValueError("min_level must be > 0.")
            self.min_level = float(min_level)
            self.min_exponent = int(np.floor(np.log10(self.min_level)))

    @staticmethod
    def estimate_range(tensor: torch.Tensor, method: str = "percentile", value: float = 0.999) -> int:
        abs_vals = tensor.abs().reshape(-1)
        if abs_vals.numel() == 0:
            return -3
        max_val = abs_vals.max()
        if max_val == 0:
            return -3

        if method == "percentile":
            abs_vals_np = abs_vals.cpu().numpy()
            pct = np.quantile(abs_vals_np, value)
            ratio = pct / max_val.item()
        elif method == "variance":
            ratio = abs_vals.var().sqrt().item() / max_val.item()
        else:
            raise ValueError(f"Unknown calibration method: {method}")

        ratio = max(ratio, 1e-12)
        return int(np.floor(np.log10(ratio)))


class _LegacyBenfordImplementation(_BaseBenfordImplementation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.quantization_levels = self._generate_levels()

    def _generate_levels(self) -> torch.Tensor:
        num_levels = 2 ** self.n_bits
        half = num_levels // 2

        if self.level_distribution == "log-uniform":
            pos_log = torch.linspace(np.log(self.min_level), np.log(1.0), half - 1)
            pos = torch.exp(pos_log)

            neg_log = torch.linspace(np.log(self.min_level), np.log(1.0), half)
            neg = -torch.exp(neg_log).flip(0)
        elif self.level_distribution == "linear":
            pos = torch.linspace(self.min_level, 1.0, half - 1)
            neg = -torch.linspace(self.min_level, 1.0, half).flip(0)
        else:
            raise ValueError(f"Unknown level_distribution: {self.level_distribution}")

        levels = torch.cat([neg, torch.tensor([0.0]), pos])
        return levels.to(torch.float16)

    def quantize(self, fp32_tensor: torch.Tensor) -> Tuple[torch.ByteTensor, Dict[str, Any]]:
        original_shape = fp32_tensor.shape
        flat = fp32_tensor.reshape(-1)
        remainder = flat.numel() % self.group_size
        pad_size = (self.group_size - remainder) % self.group_size
        if pad_size > 0:
            pad = torch.zeros(pad_size, device=flat.device, dtype=flat.dtype)
            flat = torch.cat([flat, pad], dim=0)

        groups = flat.view(-1, self.group_size)
        scales = torch.max(torch.abs(groups), dim=1, keepdim=True)[0]
        scales = scales + 1e-12
        normalized = groups / scales

        device_levels = self.quantization_levels.to(fp32_tensor.device, normalized.dtype)
        indices = torch.bucketize(normalized, device_levels)
        left_indices = torch.clamp(indices - 1, 0, device_levels.numel() - 1)
        right_indices = torch.clamp(indices, 0, device_levels.numel() - 1)
        left_vals = device_levels[left_indices]
        right_vals = device_levels[right_indices]
        choose_right = torch.abs(normalized - right_vals) < torch.abs(normalized - left_vals)
        quantized_indices = torch.where(choose_right, right_indices, left_indices).to(torch.int64)

        max_idx = device_levels.numel() - 1
        quantized_indices = torch.clamp(quantized_indices, 0, max_idx)
        flat_indices = quantized_indices.reshape(-1)
        packed_indices = pack_bits(flat_indices, self.n_bits)

        state = {
            "scales": scales.half(),
            "original_shape": original_shape,
            "pad_size": pad_size,
            "numel": flat_indices.numel(),
            "group_size": self.group_size,
        }
        return packed_indices, state

    def dequantize(self, quantized_tensor: torch.ByteTensor, state: Dict[str, Any]) -> torch.Tensor:
        original_shape = state["original_shape"]
        pad_size = state.get("pad_size", 0)
        numel = state["numel"]
        group_size = state.get("group_size", self.group_size)

        scales = state["scales"].to(quantized_tensor.device, torch.float32)
        device_levels = self.quantization_levels.to(quantized_tensor.device, torch.float32)

        quantized_indices = unpack_bits(quantized_tensor, self.n_bits, numel).to(torch.long)
        dequantized_normalized = device_levels[quantized_indices]
        reshaped = dequantized_normalized.reshape(-1, group_size)
        rescaled = reshaped * scales

        flat = rescaled.reshape(-1)
        if pad_size > 0:
            flat = flat[:-pad_size]
        return flat.reshape(original_shape)


class _LegacyFixedImplementation(_LegacyBenfordImplementation):
    """Legacy-style quantizer that uses predefined 4-bit levels."""

    _FIXED_LEVELS = torch.tensor(
        [
            -1.0,
            -0.6961928009986877,
            -0.5250730514526367,
            -0.39491748809814453,
            -0.28444138169288635,
            -0.18477343022823334,
            -0.09105003625154495,
            0.0,
            0.07958029955625534,
            0.16093020141124725,
            0.24611230194568634,
            0.33791524171829224,
            0.44070982933044434,
            0.5626170039176941,
            0.7229568362236023,
            1.0,
        ],
        dtype=torch.float32,
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.n_bits != 4:
            raise ValueError("'legacy_fixed' logic only supports 4-bit quantization.")

    def _generate_levels(self) -> torch.Tensor:
        print("Using fixed 4-bit Benford-Quant levels. Levels:")
        print(self._FIXED_LEVELS)
        return self._FIXED_LEVELS.to(torch.float16)


class _GroupwiseBenfordImplementation(_BaseBenfordImplementation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bigmae = float("-inf")

    def generate_group_levels_from_mins_maxs(self, gmin: torch.Tensor, gmax: torch.Tensor) -> torch.Tensor:
        device = gmin.device
        G = gmin.shape[0]
        L = 2 ** self.n_bits
        half = L // 2
        eps = 1e-12

        has_neg = gmin < 0
        has_pos = gmax > 0
        all_pos = (gmin > 0) & has_pos
        all_neg = has_neg & (~has_pos)
        mixed = has_neg & has_pos

        levels = torch.zeros(G, L, device=device)

        if all_neg.any():
            idx = all_neg.nonzero(as_tuple=True)[0]
            abs_gmin = (-gmin[idx]).clamp_min(eps)
            min_mag = (abs_gmin * self.min_level).clamp_min(eps)

            t = torch.linspace(0.0, 1.0, L, device=device)[None, :]
            log_min = torch.log(min_mag)[:, None]
            log_max = torch.log(abs_gmin)[:, None]

            mags = torch.exp(log_min * (1 - t) + log_max * t)
            neg_levels = -mags.flip(1)
            levels[idx] = neg_levels

        if all_pos.any():
            idx = all_pos.nonzero(as_tuple=True)[0]
            gmin_p = gmin[idx].clamp_min(eps)
            gmax_p = gmax[idx].clamp_min(eps)

            t = torch.linspace(0.0, 1.0, L, device=device)[None, :]
            log_min = torch.log(gmin_p)[:, None]
            log_max = torch.log(gmax_p)[:, None]

            mags = torch.exp(log_min * (1 - t) + log_max * t)
            levels[idx] = mags

        if mixed.any():
            idx = mixed.nonzero(as_tuple=True)[0]

            abs_gmin = (-gmin[idx]).clamp_min(eps)
            min_mag_neg = (abs_gmin * self.min_level).clamp_min(eps)

            t_neg = torch.linspace(0.0, 1.0, half, device=device)[None, :]
            log_min = torch.log(min_mag_neg)[:, None]
            log_max = torch.log(abs_gmin)[:, None]
            mags_neg = torch.exp(log_min * (1 - t_neg) + log_max * t_neg)
            neg_levels = -mags_neg.flip(1)

            zero = torch.zeros(idx.shape[0], 1, device=device)

            pos_len = L - half - 1
            t_pos = torch.linspace(0.0, 1.0, pos_len, device=device)[None, :]
            max_g = gmax[idx].clamp_min(eps)
            min_mag_pos = (max_g * self.min_level).clamp_min(eps)

            log_min = torch.log(min_mag_pos)[:, None]
            log_max = torch.log(max_g)[:, None]
            mags_pos = torch.exp(log_min * (1 - t_pos) + log_max * t_pos)

            levels[idx] = torch.cat([neg_levels, zero, mags_pos], dim=1)

        return levels

    def quantize(self, fp32_tensor: torch.Tensor) -> Tuple[torch.ByteTensor, Dict[str, Any]]:
        flat = fp32_tensor.reshape(-1)
        remainder = flat.numel() % self.group_size
        pad_size = (self.group_size - remainder) % self.group_size
        if pad_size > 0:
            flat = torch.cat([flat, torch.zeros(pad_size, device=flat.device)], 0)

        G = flat.numel() // self.group_size
        groups = flat.reshape(G, self.group_size)

        gmin = groups.min(dim=1).values
        gmax = groups.max(dim=1).values

        group_levels = self.generate_group_levels_from_mins_maxs(gmin, gmax)
        L = group_levels.shape[1]

        pos = torch.searchsorted(group_levels, groups, right=False)
        pos = pos.clamp(1, L - 1)

        left_idx = pos - 1
        right_idx = pos

        left_val = group_levels.gather(1, left_idx)
        right_val = group_levels.gather(1, right_idx)

        choose_right = (groups - left_val).abs() > (groups - right_val).abs()
        q_idx = torch.where(choose_right, right_idx, left_idx)

        q_values = group_levels.gather(1, q_idx)
        diff = groups - q_values

        mae = diff.abs().mean()
        mse = (diff * diff).mean()
        mre = (diff.abs() / (groups.abs() + 1e-12)).mean()

        if mae.item() > self.bigmae:
            #print("New big mae:", mae.item())
            self.bigmae = mae.item()

        packed = pack_bits(q_idx.reshape(-1), self.n_bits)

        return packed, {
            "original_shape": fp32_tensor.shape,
            "pad_size": pad_size,
            "gmin": gmin,
            "gmax": gmax,
            "mae": mae.detach(),
            "mse": mse.detach(),
            "mre": mre.detach(),
        }

    def dequantize(self, qt: torch.ByteTensor, state: Dict[str, Any]) -> torch.Tensor:
        orig_shape = state["original_shape"]
        pad_size = state["pad_size"]
        gmin = state["gmin"]
        gmax = state["gmax"]

        G = gmin.shape[0]
        S = self.group_size

        group_levels = self.generate_group_levels_from_mins_maxs(gmin, gmax)
        idx = unpack_bits(qt, self.n_bits, G * S).reshape(G, S)
        out = torch.gather(group_levels, 1, idx)

        flat = out.reshape(-1)
        if pad_size > 0:
            flat = flat[:-pad_size]

        return flat.reshape(orig_shape)


# ============================================================
# Public quantizer with configurable logic
# ============================================================

class BenfordQuantizer(BaseQuantizer):
    _LOGIC_MAP = {
        "groupwise": _GroupwiseBenfordImplementation,
        "legacy": _LegacyBenfordImplementation,
        "legacy_fixed": _LegacyFixedImplementation,
    }

    def __init__(
        self,
        n_bits: int,
        group_size: int = 128,
        level_distribution: str = "log-uniform",
        min_level: Optional[float] = None,
        min_exponent: Optional[int] = None,
        range: Optional[int] = None,
        benford_logic: str = "groupwise",
    ):
        super().__init__(n_bits)

        logic_key = (benford_logic or "groupwise").lower()
        if logic_key not in self._LOGIC_MAP:
            raise ValueError(
                f"Unknown benford_logic '{benford_logic}'. Available: {list(self._LOGIC_MAP.keys())}"
            )

        impl_kwargs = {
            "n_bits": n_bits,
            "group_size": group_size,
            "level_distribution": level_distribution,
            "min_level": min_level,
            "min_exponent": min_exponent,
            "range": range,
        }

        ImplClass = self._LOGIC_MAP[logic_key]
        self._impl = ImplClass(**impl_kwargs)
        self.benford_logic = logic_key

    @staticmethod
    def estimate_range(tensor: torch.Tensor, method: str = "percentile", value: float = 0.999) -> int:
        return _BaseBenfordImplementation.estimate_range(tensor, method=method, value=value)

    def quantize(self, fp32_tensor: torch.Tensor) -> Tuple[torch.ByteTensor, Dict[str, Any]]:
        return self._impl.quantize(fp32_tensor)

    def dequantize(self, quantized_tensor: torch.ByteTensor, state: Dict[str, Any]) -> torch.Tensor:
        return self._impl.dequantize(quantized_tensor, state)
