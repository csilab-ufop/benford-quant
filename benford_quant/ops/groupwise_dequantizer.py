from math import prod
from typing import Any, Mapping

import torch

from ._extension import load_benq_cuda_extension


def dequantize_groupwise_w4(
    packed_indices: torch.Tensor,
    state: Mapping[str, Any],
    *,
    group_size: int,
    min_level: float,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize the packed output produced by ``benford_logic="groupwise"``.

    The CUDA implementation intentionally preserves the current PyTorch
    group-sign classification and codebook construction, including its
    boundary behavior when a group contains zero and positive values.
    """

    original_shape = tuple(int(size) for size in state["original_shape"])
    pad_size = int(state.get("pad_size", 0))
    group_count = int(state["gmin"].numel())
    numel = group_count * int(group_size)

    if numel - pad_size != prod(original_shape):
        raise ValueError(
            "state is inconsistent: group_count * group_size - pad_size "
            "must equal the number of values in original_shape"
        )

    load_benq_cuda_extension()
    if output_dtype == torch.float32:
        operator = torch.ops.benq.dequantize_groupwise_w4
    elif output_dtype == torch.float16:
        operator = torch.ops.benq.dequantize_groupwise_w4_fp16
    else:
        raise ValueError("output_dtype must be torch.float32 or torch.float16")

    flat_output = operator(
        packed_indices,
        state["gmin"],
        state["gmax"],
        numel,
        pad_size,
        int(group_size),
        float(min_level),
    )
    return flat_output.reshape(original_shape)
