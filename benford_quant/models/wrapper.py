import torch
import torch.nn as nn
import logging
import math
from typing import Dict, Any, Iterable, Optional, Union, List
import importlib

from benford_quant.quantizer.activation_processing import (
    ActivationPreprocessor,
    build_activation_preprocessor,
)
from benford_quant.ops import (
    cuda_extension_available,
    dequantize_groupwise_w4,
    dequantize_legacy_w4,
    linear_groupwise_w4_fp16,
    linear_legacy_w4_fp16,
)

# Configure logging
logger = logging.getLogger(__name__)

# A mapping from config names to quantizer classes
QUANTIZER_REGISTRY = {
    "benford-quant": "benford_quant.quantizer.benford_quantizer.BenfordQuantizer",
    "uniform-rtn": "benford_quant.quantizer.uniform_quantizer.UniformQuantizer",
}

MAX_GLOBAL_ERROR_SAMPLES = 1_000_000
ACTIVATION_ERROR_SAMPLE_LIMIT = 10_000


def _tensor_nbytes(t: torch.Tensor) -> int:
    """Returns the size in bytes of a tensor."""
    return t.numel() * t.element_size()


def _calc_quantized_size(packed, state, scale_dtype=torch.float32) -> int:
    """Calculates the size in bytes of a quantized representation.

    This function is agnostic to the quantization method (uniform or benford).
    It sums the bytes of the packed tensor plus any tensor-like buffers present
    in the quantizer `state` dict (e.g., per-channel scales, zero-points, gmin/gmax).
    Non-tensor entries are ignored, except raw bytes/bytearray which are counted.
    """
    # Size of the packed weights
    total_bytes = 0
    if isinstance(packed, torch.Tensor):
        total_bytes += packed.numel() * packed.element_size()
    elif isinstance(packed, (bytes, bytearray)):
        total_bytes += len(packed)

    # Size of auxiliary state (e.g., scales, zero-points, ranges)
    if isinstance(state, dict):
        for v in state.values():
            if isinstance(v, torch.Tensor):
                total_bytes += v.numel() * v.element_size()
            elif isinstance(v, (bytes, bytearray)):
                total_bytes += len(v)

    return int(total_bytes)


def _benford_adherence_score(weight: torch.Tensor, min_samples: int = 64) -> float:
    """Returns an L1-distance score to Benford's distribution (lower is better)."""
    with torch.no_grad():
        values = weight.detach().abs().flatten()
        values = values[values > 0]
        if values.numel() < min_samples:
            return float('inf')

        values = values.to(dtype=torch.float64, device='cpu')
        logs = torch.floor(torch.log10(values))
        leading = torch.floor(values / torch.pow(10.0, logs))
        valid = (leading >= 1) & (leading <= 9)
        leading = leading[valid]
        if leading.numel() < min_samples:
            return float('inf')

        counts = torch.bincount(leading.to(torch.int64), minlength=10)[1:10].to(torch.float64)
        total = counts.sum()
        if total.item() == 0:
            return float('inf')

        probs = counts / total
        benford = torch.log10(1 + 1 / torch.arange(1, 10, dtype=torch.float64))
        return torch.abs(probs - benford).sum().item()


def _finalize_error_statistics(
    total_sum: float,
    total_sum_sq: float,
    total_numel: int,
    global_min: float,
    global_max: float,
    sample_tensor: torch.Tensor,
) -> Dict[str, float]:
    if not isinstance(sample_tensor, torch.Tensor):
        sample_tensor = torch.tensor(sample_tensor, dtype=torch.float32)
    else:
        sample_tensor = sample_tensor.to(dtype=torch.float32)

    stats = {
        'mean': 0.0,
        'std': 0.0,
        'min': 0.0,
        'max': 0.0,
        'q1': 0.0,
        'q2': 0.0,
        'q3': 0.0,
    }

    if total_numel > 0:
        mean = total_sum / total_numel
        mean_sq = total_sum_sq / total_numel
        variance = mean_sq - (mean * mean)
        if variance < 0.0:
            variance = 0.0
        stats['mean'] = mean
        stats['std'] = variance ** 0.5
        stats['min'] = global_min if global_min != float('inf') else 0.0
        stats['max'] = global_max if global_max != float('-inf') else 0.0

    if sample_tensor.numel() > 0:
        quantiles = torch.quantile(
            sample_tensor.flatten(),
            torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32)
        )
        stats['q1'], stats['q2'], stats['q3'] = (float(q.item()) for q in quantiles)

    return stats


class QuantizedLinear(nn.Module):
    """
    A wrapper for a quantized linear layer with memory accounting.
    """
    def __init__(self, original_layer: nn.Linear, quantizer):
        super().__init__()
        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features
        self.quantizer = quantizer
        self.enable_cuda_dequantizer = True
        self.enable_fused_linear = True

        # Quantize the weight and store the state
        weight_fp32 = original_layer.weight.detach().clone()
        self.quantized_weight, self.quant_state = self.quantizer.quantize(weight_fp32)

        # CPU-QUANT: Uncomment the following to move to GPU after quantization. You can keep this commented if you already have device_map = 'auto' in the model loading step.
        self.quantized_weight = self.quantized_weight.to('cuda')
        self.quant_state = {k: v.to('cuda') if isinstance(v, torch.Tensor) else v for k, v in self.quant_state.items()}

        legacy_cuda_levels = None
        if (
            getattr(self.quantizer, 'benford_logic', None) == 'legacy'
            and getattr(self.quantizer, 'n_bits', None) == 4
        ):
            quantization_levels = getattr(
                getattr(self.quantizer, '_impl', None),
                'quantization_levels',
                None,
            )
            if isinstance(quantization_levels, torch.Tensor):
                legacy_cuda_levels = quantization_levels.to(
                    device=self.quantized_weight.device,
                    dtype=torch.float16,
                ).contiguous()
        self.register_buffer(
            '_legacy_cuda_levels',
            legacy_cuda_levels,
            persistent=False,
        )

        # Save memory stats for reporting
        self.original_nbytes = _tensor_nbytes(weight_fp32)
        self.quantized_nbytes = _calc_quantized_size(self.quantized_weight, self.quant_state)

        # Bias is typically not quantized and kept in high precision
        self.bias = original_layer.bias.detach().clone() if original_layer.bias is not None else None

        # Quantization error statistics (absolute error)
        try:
            with torch.no_grad():
                deq = self.quantizer.dequantize(self.quantized_weight, self.quant_state)
                # Compare in float32 on the same device as deq
                dev = deq.device
                deq = deq.to(dtype=torch.float32)
                orig = weight_fp32.to(device=dev, dtype=torch.float32)
                abs_err = (deq - orig).abs()

                # Core stats
                self.error_numel = abs_err.numel()
                self.error_sum = abs_err.sum().item()
                # Sum of squares for global std computation
                self.error_sum_sq = (abs_err * abs_err).sum().item()
                self.error_mean = (self.error_sum / self.error_numel) if self.error_numel > 0 else 0.0
                self.error_min = abs_err.min().item() if self.error_numel > 0 else 0.0
                self.error_max = abs_err.max().item() if self.error_numel > 0 else 0.0

                # Per-layer median (not used for global median)
                try:
                    self.error_median = abs_err.median().item()
                except Exception:
                    self.error_median = 0.0

                # Small sample for global median approximation
                sample_size = min(10000, self.error_numel)
                if sample_size > 0:
                    idx = torch.randint(0, self.error_numel, (sample_size,), device=dev)
                    self.error_sample = abs_err.flatten()[idx].detach().cpu()
                else:
                    self.error_sample = torch.tensor([], dtype=torch.float32)

                # Free temporary tensors
                del abs_err, deq, orig
        except Exception:
            # In case dequantization or device transfer fails, default stats
            self.error_numel = 0
            self.error_sum = 0.0
            self.error_sum_sq = 0.0
            self.error_mean = 0.0
            self.error_min = 0.0
            self.error_max = 0.0
            self.error_median = 0.0
            self.error_sample = torch.tensor([], dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scales = self.quant_state.get('scales')
        gmin = self.quant_state.get('gmin')
        gmax = self.quant_state.get('gmax')
        bias = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
        use_cuda_backend = (
            self.enable_cuda_dequantizer
            and x.is_cuda
            and cuda_extension_available()
        )
        use_legacy_cuda = (
            use_cuda_backend
            and self._legacy_cuda_levels is not None
            and x.dtype in (torch.float16, torch.float32)
            and self.quantized_weight.is_cuda
            and isinstance(scales, torch.Tensor)
            and scales.is_cuda
        )
        use_groupwise_cuda = (
            use_cuda_backend
            and getattr(self.quantizer, 'benford_logic', None) == 'groupwise'
            and getattr(self.quantizer, 'n_bits', None) == 4
            and x.is_cuda
            and x.dtype in (torch.float16, torch.float32)
            and self.quantized_weight.is_cuda
            and isinstance(gmin, torch.Tensor)
            and isinstance(gmax, torch.Tensor)
            and gmin.is_cuda
            and gmax.is_cuda
        )

        if use_legacy_cuda:
            levels = self._legacy_cuda_levels.to(self.quantized_weight.device)
            use_fused_linear = (
                x.is_cuda
                and x.device == self.quantized_weight.device
                and x.dtype == torch.float16
                and int(self.quant_state.get('group_size', 0)) == 128
                and x.numel() // self.in_features == 1
                and not x.requires_grad
                and self.enable_fused_linear
            )
            if use_fused_linear:
                return linear_legacy_w4_fp16(
                    x,
                    self.quantized_weight,
                    self.quant_state,
                    levels,
                    bias=bias,
                )

            output_dtype = (
                torch.float16 if x.dtype == torch.float16 else torch.float32
            )
            dequantized_weight = dequantize_legacy_w4(
                self.quantized_weight,
                self.quant_state,
                levels,
                output_dtype=output_dtype,
            )
        elif use_groupwise_cuda:
            implementation = self.quantizer._impl
            use_fused_linear = (
                x.device == self.quantized_weight.device
                and x.dtype == torch.float16
                and int(implementation.group_size) == 128
                and x.numel() // self.in_features == 1
                and not x.requires_grad
                and self.enable_fused_linear
            )
            if use_fused_linear:
                return linear_groupwise_w4_fp16(
                    x,
                    self.quantized_weight,
                    self.quant_state,
                    group_size=int(implementation.group_size),
                    min_level=float(implementation.min_level),
                    bias=bias,
                )

            output_dtype = (
                torch.float16 if x.dtype == torch.float16 else torch.float32
            )
            dequantized_weight = dequantize_groupwise_w4(
                self.quantized_weight,
                self.quant_state,
                group_size=int(implementation.group_size),
                min_level=float(implementation.min_level),
                output_dtype=output_dtype,
            )
        else:
            dequantized_weight = self.quantizer.dequantize(
                self.quantized_weight,
                self.quant_state,
            )

        dequantized_weight = dequantized_weight.to(
            device=x.device,
            dtype=x.dtype,
        )
        return nn.functional.linear(x, dequantized_weight, bias)

    def __repr__(self):
        return (f"QuantizedLinear(in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}, "
                f"quantizer={self.quantizer.__class__.__name__})")


class ActivationQuantizedLinear(nn.Module):
    """Wraps a linear layer to quantize its input activations on-the-fly.

    Optionally applies a per-batch smoothing preprocessor before the
    quantizer. When smoothing is enabled the per-channel scale is absorbed by
    the weight inside this forward call so the result remains mathematically
    equivalent to the unsmoothed matmul.
    """

    def __init__(
        self,
        original_layer: nn.Linear,
        quantizer,
        preprocessor: Optional[ActivationPreprocessor] = None,
    ):
        super().__init__()
        self.linear = original_layer
        self.quantizer = quantizer
        self.preprocessor = preprocessor
        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features
        self.reset_activation_error_stats()

    def reset_activation_error_stats(self):
        self.activation_error_sum = 0.0
        self.activation_error_sum_sq = 0.0
        self.activation_error_numel = 0
        self.activation_error_min = float('inf')
        self.activation_error_max = float('-inf')
        self._activation_error_samples = []

    def _update_activation_error_stats(self, dequant: torch.Tensor, reference: torch.Tensor):
        diff = (dequant - reference).abs()
        if diff.numel() == 0:
            return

        flat = diff.flatten()
        self.activation_error_sum += flat.sum().item()
        self.activation_error_sum_sq += (flat * flat).sum().item()
        self.activation_error_numel += flat.numel()

        current_min = flat.min().item()
        current_max = flat.max().item()
        self.activation_error_min = min(self.activation_error_min, current_min)
        self.activation_error_max = max(self.activation_error_max, current_max)

        remaining = ACTIVATION_ERROR_SAMPLE_LIMIT - len(self._activation_error_samples)
        if remaining <= 0:
            return

        if flat.numel() <= remaining:
            samples = flat.detach().to(device='cpu', dtype=torch.float32)
        else:
            idx = torch.randint(0, flat.numel(), (remaining,), device=flat.device)
            samples = flat[idx].detach().to(device='cpu', dtype=torch.float32)
        self._activation_error_samples.extend(samples.tolist())

    def get_activation_error_counters(self, reset: bool = False) -> Dict[str, Any]:
        sample_tensor = torch.tensor(self._activation_error_samples, dtype=torch.float32)
        counters = {
            'sum': self.activation_error_sum,
            'sum_sq': self.activation_error_sum_sq,
            'numel': self.activation_error_numel,
            'min': self.activation_error_min,
            'max': self.activation_error_max,
            'sample': sample_tensor,
        }
        if reset:
            self.reset_activation_error_stats()
        return counters

    @torch.no_grad()
    def _quantize_activation(self, x: torch.Tensor) -> torch.Tensor:
        work_tensor = x.detach().to(dtype=torch.float32)
        packed, state = self.quantizer.quantize(work_tensor)
        dequant = self.quantizer.dequantize(packed, state)
        self._update_activation_error_stats(dequant, work_tensor)
        return dequant.to(device=x.device, dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.preprocessor is None or not self.preprocessor.enabled:
            quantized_input = self._quantize_activation(x)
            return self.linear(quantized_input)

        # Smoothing absorbs a per-channel scale into the weight used in this
        # forward only — the stored nn.Linear weight is left untouched.
        x_proc, weight_proc = self.preprocessor.prepare(x, self.linear.weight)
        quantized_input = self._quantize_activation(x_proc)
        bias = self.linear.bias
        weight_proc = weight_proc.to(dtype=quantized_input.dtype, device=quantized_input.device)
        bias_arg = bias.to(dtype=quantized_input.dtype, device=quantized_input.device) if bias is not None else None
        return nn.functional.linear(quantized_input, weight_proc, bias_arg)

    def __repr__(self):
        return (f"ActivationQuantizedLinear(in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"quantizer={self.quantizer.__class__.__name__})")


def _get_quantizer_class(quantizer_name: str):
    if quantizer_name not in QUANTIZER_REGISTRY:
        raise ValueError(f"Unknown quantizer '{quantizer_name}'. Available: {list(QUANTIZER_REGISTRY.keys())}")

    module_path, class_name = QUANTIZER_REGISTRY[quantizer_name].rsplit('.', 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def apply_quantization(model: nn.Module, config: Dict[str, Any], quant_stats: Dict[str, Any] = None):
    """
    Applies quantization to all linear layers of a model in-place
    and prints memory usage savings.
    """
    logger.info("Starting model quantization...")

    q_config = config.get('quantization', {})
    method = q_config.get('method')
    if not method:
        raise ValueError("Quantization 'method' not specified in config.")

    quant_target = q_config.get('target', 'weights').lower()
    if quant_target not in {'weights', 'activations'}:
        raise ValueError("Quantization 'target' must be either 'weights' or 'activations'.")

    # Factory logic to get the quantizer class
    QuantizerClass = _get_quantizer_class(method)

    exclude_keys = {
        'method',
        'calibrate',
        'calibration_method',
        'calibration_value',
        'benford_uniform_hybrid',
        'target',
        'activation_preprocessing',
    }
    quantizer_args = {k: v for k, v in q_config.items() if k not in exclude_keys}
    if 'weight_bits' in quantizer_args:
        quantizer_args['n_bits'] = quantizer_args.pop('weight_bits')

    # Optional calibration
    if method == 'benford-quant' and q_config.get('calibrate', False):
        calib_method = q_config.get('calibration_method', 'percentile')
        calib_value = q_config.get('calibration_value', 0.999)
    
        # Only nn.Linear layers
        weights = [m.weight.detach() for m in model.modules() if isinstance(m, nn.Linear)]
    
        # Sampling
        sampled = [w.flatten()[torch.randint(0, w.numel(), (min(100_000, w.numel()),), device=w.device)] 
                   for w in weights]
    
        all_weights = torch.cat(sampled, dim=0).to(torch.float32)
    
        # Min_exp estimation
        min_exp = QuantizerClass.estimate_range(all_weights, method=calib_method, value=calib_value)
    
        quantizer_args['min_exponent'] = min_exp
        logger.info(f"Pre-calibrated min_exponent: {min_exp}")


    quantizer = QuantizerClass(**quantizer_args)
    logger.info(f"Initialized {QuantizerClass.__name__} with args: {quantizer_args}")

    hybrid_cfg = q_config.get('benford_uniform_hybrid') if method == 'benford-quant' else None
    hybrid_enabled = isinstance(hybrid_cfg, dict) and hybrid_cfg.get('enabled', False)
    uniform_quantizer = None
    hybrid_top_pct = None
    scored_layers = []

    modules_to_replace = {name: module for name, module in model.named_modules() if isinstance(module, nn.Linear) and ("lm_head" not in name) and ("emb" not in name)}

    if not modules_to_replace:
        logger.warning("No nn.Linear layers found to quantize.")
        return model

    if quant_stats is not None:
        quant_stats['quantization_target'] = quant_target

    if quant_target == 'activations':
        preprocessor = build_activation_preprocessor(q_config.get('activation_preprocessing'))
        if preprocessor is not None:
            logger.info("Activation preprocessing enabled: %s", preprocessor.describe())
        else:
            logger.info("Activation preprocessing disabled (no smoothing).")

        logger.info("Wrapping %d linear layers with activation quantization.", len(modules_to_replace))
        for name, module in modules_to_replace.items():
            if '.' in name:
                parent_name, child_name = name.rsplit('.', 1)
                parent_module = model.get_submodule(parent_name)
            else:
                parent_module = model
                child_name = name

            wrapped = ActivationQuantizedLinear(module, quantizer, preprocessor=preprocessor)
            setattr(parent_module, child_name, wrapped)
            logger.info("Wrapped layer %s with ActivationQuantizedLinear using %s.", name, quantizer.__class__.__name__)

        if quant_stats is not None:
            quant_stats['activation_layers_quantized'] = len(modules_to_replace)
            if preprocessor is not None:
                quant_stats['activation_preprocessing'] = preprocessor.describe()

        if hybrid_enabled:
            logger.warning("benford_uniform_hybrid configuration ignored when target='activations'.")

        return model

    benford_layer_names = set(modules_to_replace.keys())

    if hybrid_enabled:
        hybrid_top_pct = float(hybrid_cfg.get('top_pct', 50.0))
        if hybrid_top_pct <= 0 or hybrid_top_pct > 100:
            raise ValueError("'top_pct' in benford_uniform_hybrid must be in the range (0, 100].")

        fallback_method = hybrid_cfg.get('fallback_method', 'uniform-rtn')
        fallback_method_norm = str(fallback_method).strip().lower().replace('_', '-').replace(' ', '-')
        fallback_args = dict(hybrid_cfg.get('fallback_args', {}))
        if 'weight_bits' in fallback_args:
            fallback_args['n_bits'] = fallback_args.pop('weight_bits')
        if 'n_bits' not in fallback_args and 'n_bits' in quantizer_args:
            fallback_args['n_bits'] = quantizer_args['n_bits']
        if 'group_size' not in fallback_args and 'group_size' in quantizer_args:
            fallback_args['group_size'] = quantizer_args['group_size']

        if fallback_method_norm == 'uniform-rtn':
            fallback_registry_name = 'uniform-rtn'
        elif fallback_method_norm in {
            'legacy-fixed',
            'legacyfixed',
            'legacy-fixed-benq',
            'benq-legacy-fixed',
            'benford-legacy-fixed',
            'benford-quant-legacy-fixed',
        }:
            fallback_registry_name = 'benford-quant'
            fallback_args['benford_logic'] = 'legacy_fixed'
            fallback_bits = fallback_args.get('n_bits')
            if fallback_bits is None:
                fallback_bits = quantizer_args.get('n_bits', 4)
            fallback_bits = int(fallback_bits)
            if fallback_bits != 4:
                raise ValueError(
                    "Hybrid fallback 'legacy_fixed' only supports 4-bit quantization. "
                    "Set fallback_args.n_bits (or weight_bits) to 4."
                )
            fallback_args['n_bits'] = 4
        else:
            raise ValueError(
                "Unsupported benford_uniform_hybrid.fallback_method '%s'. "
                "Use 'uniform-rtn' or one of: 'benq-legacy-fixed', 'legacy_fixed'."
                % fallback_method
            )

        FallbackClass = _get_quantizer_class(fallback_registry_name)
        uniform_quantizer = FallbackClass(**fallback_args)
        logger.info(
            "Hybrid Benford-Uniform enabled (top_pct=%.2f). Using %s as fallback with args: %s",
            hybrid_top_pct,
            FallbackClass.__name__,
            fallback_args,
        )

        scored_layers = []
        for lname, lmodule in modules_to_replace.items():
            score = _benford_adherence_score(lmodule.weight)
            scored_layers.append((lname, score))

        scored_layers.sort(key=lambda item: item[1])
        n_layers = len(scored_layers)
        n_benford = max(1, math.ceil(n_layers * (hybrid_top_pct / 100.0)))
        benford_layer_names = {name for name, _ in scored_layers[:n_benford]}

        preview = ", ".join(
            f"{name}:{score:.4f}" if math.isfinite(score) else f"{name}:inf"
            for name, score in scored_layers[: min(5, n_layers)]
        )
        logger.info(
            "Selected %d/%d layers for Benford quantization (most adherent preview: %s)",
            len(benford_layer_names),
            n_layers,
            preview or 'n/a',
        )

    total_orig, total_quant = 0, 0
    # Accumulate error stats across layers
    total_error_sum = 0.0
    total_error_sum_sq = 0.0
    total_error_numel = 0
    global_error_min = float('inf')
    global_error_max = float('-inf')
    median_samples = []
    for name, module in modules_to_replace.items():
        layer_quantizer = quantizer if name in benford_layer_names else uniform_quantizer or quantizer
        quantizer_label = layer_quantizer.__class__.__name__
        if '.' in name:
            parent_name, child_name = name.rsplit('.', 1)
            parent_module = model.get_submodule(parent_name)
        else:
            parent_module = model
            child_name = name

        logger.info(f"Replacing layer: {name} with QuantizedLinear ({quantizer_label})")
        quantized_module = QuantizedLinear(module, layer_quantizer)
        setattr(parent_module, child_name, quantized_module)

        # accumulate memory stats
        total_orig += quantized_module.original_nbytes
        total_quant += quantized_module.quantized_nbytes

        # accumulate error stats
        total_error_sum += getattr(quantized_module, 'error_sum', 0.0)
        total_error_sum_sq += getattr(quantized_module, 'error_sum_sq', 0.0)
        total_error_numel += getattr(quantized_module, 'error_numel', 0)
        global_error_min = min(global_error_min, getattr(quantized_module, 'error_min', float('inf')))
        global_error_max = max(global_error_max, getattr(quantized_module, 'error_max', float('-inf')))
        # cap the global median sample size to ~1e6 values
        sample_tensor = getattr(quantized_module, 'error_sample', torch.tensor([], dtype=torch.float32))
        if sample_tensor.numel() > 0 and len(median_samples) < MAX_GLOBAL_ERROR_SAMPLES:
            take = min(MAX_GLOBAL_ERROR_SAMPLES - len(median_samples), sample_tensor.numel())
            median_samples.extend(sample_tensor[:take].tolist())

        logger.info(
            f"Layer {name}: "
            f"orig={quantized_module.original_nbytes/1024**2:.2f}MB, "
            f"quant={quantized_module.quantized_nbytes/1024**2:.2f}MB, "
            f"saving={quantized_module.original_nbytes/quantized_module.quantized_nbytes:.2f}x"
        )

    logger.info("Model quantization complete.")
    logger.info(
        f"Total original={total_orig/1024**2:.2f}MB, "
        f"Total quantized={total_quant/1024**2:.2f}MB, "
        f"Overall saving={total_orig/total_quant:.2f}x"
    )

    sample_tensor = (
        torch.tensor(median_samples, dtype=torch.float32)
        if median_samples else torch.tensor([], dtype=torch.float32)
    )
    stats = _finalize_error_statistics(
        total_error_sum,
        total_error_sum_sq,
        total_error_numel,
        global_error_min,
        global_error_max,
        sample_tensor,
    )
    final_error_mean = stats['mean']
    final_error_std = stats['std']
    final_error_min = stats['min']
    final_error_max = stats['max']
    final_error_q1 = stats['q1']
    final_error_q2 = stats['q2']
    final_error_q3 = stats['q3']
    final_error_median = final_error_q2

    if quant_stats is not None:
        quant_stats['total_original_megabytes'] = total_orig/1024**2
        quant_stats['total_quantized_megabytes'] = total_quant/1024**2
        quant_stats['overall_saving_times'] = total_orig / total_quant
        # Absolute quantization error stats
        quant_stats['quant_error_abs_sum_total'] = total_error_sum
        quant_stats['quant_error_abs_mean'] = final_error_mean
        quant_stats['quant_error_abs_std'] = final_error_std
        quant_stats['quant_error_abs_min'] = final_error_min
        quant_stats['quant_error_abs_max'] = final_error_max
        quant_stats['quant_error_abs_q1'] = final_error_q1
        quant_stats['quant_error_abs_q2'] = final_error_q2
        quant_stats['quant_error_abs_q3'] = final_error_q3
        quant_stats['quant_error_abs_median_approx'] = final_error_median
        if hybrid_enabled:
            quant_stats['hybrid_benford_layers'] = len(benford_layer_names)
            quant_stats['hybrid_uniform_layers'] = len(modules_to_replace) - len(benford_layer_names)
            quant_stats['hybrid_top_pct'] = hybrid_top_pct
        
    return model


def summarize_activation_quantization(
    models: Union[nn.Module, Iterable[nn.Module]],
    reset: bool = False,
    sample_limit: int = MAX_GLOBAL_ERROR_SAMPLES,
) -> Dict[str, float]:
    """Aggregates activation quantization error stats across wrapped layers."""
    if isinstance(models, nn.Module):
        model_iterable = [models]
    else:
        model_iterable = list(models)

    total_sum = 0.0
    total_sum_sq = 0.0
    total_numel = 0
    global_min = float('inf')
    global_max = float('-inf')
    samples: List[float] = []
    wrappers_tracked = 0

    for model in model_iterable:
        if model is None:
            continue
        for module in model.modules():
            if isinstance(module, ActivationQuantizedLinear):
                wrappers_tracked += 1
                counters = module.get_activation_error_counters(reset=reset)
                total_sum += counters['sum']
                total_sum_sq += counters['sum_sq']
                total_numel += counters['numel']
                global_min = min(global_min, counters['min'])
                global_max = max(global_max, counters['max'])
                sample_tensor = counters['sample']
                if sample_tensor.numel() > 0 and len(samples) < sample_limit:
                    take = min(sample_limit - len(samples), sample_tensor.numel())
                    samples.extend(sample_tensor[:take].tolist())

    sample_tensor = (
        torch.tensor(samples, dtype=torch.float32)
        if samples else torch.tensor([], dtype=torch.float32)
    )
    stats = _finalize_error_statistics(
        total_sum,
        total_sum_sq,
        total_numel,
        global_min,
        global_max,
        sample_tensor,
    )

    return {
        'activation_wrappers_tracked': wrappers_tracked,
        'quant_error_abs_sum_total': total_sum,
        'quant_error_abs_mean': stats['mean'],
        'quant_error_abs_std': stats['std'],
        'quant_error_abs_min': stats['min'],
        'quant_error_abs_max': stats['max'],
        'quant_error_abs_q1': stats['q1'],
        'quant_error_abs_q2': stats['q2'],
        'quant_error_abs_q3': stats['q3'],
        'quant_error_abs_median_approx': stats['q2'],
    }
