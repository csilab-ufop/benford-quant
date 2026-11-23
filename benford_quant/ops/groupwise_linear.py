from math import prod
from typing import Any, Mapping, Optional

import torch

from ._extension import load_benq_cuda_extension


def linear_groupwise_w4_fp16(
    inputs: torch.Tensor,
    packed_weight: torch.Tensor,
    state: Mapping[str, Any],
    *,
    group_size: int,
    min_level: float,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply the fused FP16 GEMV for groupwise BenQ-GA W4 weights.

    The first specialized version targets autoregressive decode: one input
    row and ``group_size=128``.
    """

    original_shape = tuple(int(size) for size in state["original_shape"])
    if len(original_shape) != 2:
        raise ValueError("groupwise fused GEMV requires a two-dimensional weight")

    out_features, in_features = original_shape
    if inputs.dim() == 0 or inputs.shape[-1] != in_features:
        raise ValueError("inputs.shape[-1] must equal the weight in_features")
    if int(group_size) != 128:
        raise ValueError("groupwise fused GEMV currently requires group_size=128")

    leading_shape = tuple(int(size) for size in inputs.shape[:-1])
    rows = prod(leading_shape) if leading_shape else 1
    if rows != 1:
        raise ValueError("groupwise fused GEMV currently requires one input row")
    flat_inputs = inputs.reshape(1, in_features)

    load_benq_cuda_extension()
    flat_output = torch.ops.benq.linear_groupwise_w4_fp16(
        flat_inputs,
        packed_weight,
        state["gmin"],
        state["gmax"],
        bias,
        out_features,
        in_features,
        int(group_size),
        float(min_level),
    )
    return flat_output.reshape(*leading_shape, out_features)
