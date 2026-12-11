from math import prod
from typing import Any, Mapping, Optional

import torch

from ._extension import load_benq_cuda_extension


def linear_legacy_w4_fp16(
    inputs: torch.Tensor,
    packed_weight: torch.Tensor,
    state: Mapping[str, Any],
    levels: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply a fused FP16 linear layer using packed legacy W4 weights.

    This first specialized implementation requires ``group_size=128``. The
    input may have any number of leading dimensions, with ``in_features`` in
    its final dimension.
    """

    original_shape = tuple(int(size) for size in state["original_shape"])
    if len(original_shape) != 2:
        raise ValueError("legacy fused linear requires a two-dimensional weight")

    out_features, in_features = original_shape
    if inputs.dim() == 0 or inputs.shape[-1] != in_features:
        raise ValueError("inputs.shape[-1] must equal the weight in_features")
    if int(state["group_size"]) != 128:
        raise ValueError("legacy fused linear currently requires group_size=128")

    leading_shape = tuple(int(size) for size in inputs.shape[:-1])
    rows = prod(leading_shape) if leading_shape else 1
    flat_inputs = inputs.reshape(rows, in_features)

    load_benq_cuda_extension()
    flat_output = torch.ops.benq.linear_legacy_w4_fp16(
        flat_inputs,
        packed_weight,
        state["scales"],
        levels,
        bias,
        out_features,
        in_features,
        int(state["group_size"]),
    )
    return flat_output.reshape(*leading_shape, out_features)
