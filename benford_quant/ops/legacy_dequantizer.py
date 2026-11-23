from math import prod
from typing import Any, Mapping

import torch

from ._extension import load_benq_cuda_extension


def dequantize_legacy_w4(
    packed_indices: torch.Tensor,
    state: Mapping[str, Any],
    levels: torch.Tensor,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize the packed output produced by ``benford_logic="legacy"``.

    Args:
        packed_indices: Flat CUDA ``uint8`` tensor with two indices per byte.
        state: State returned by ``BenfordQuantizer.quantize``. The interface
            consumes ``scales``, ``numel``, ``pad_size``, ``group_size`` and
            ``original_shape``.
        levels: CUDA ``float16`` tensor containing the same 16 levels used by
            the legacy quantizer.
        output_dtype: Output type. The supported values are ``torch.float32``
            and ``torch.float16``. Computation is performed in float32 in both
            cases.

    Returns:
        A CUDA tensor with ``state["original_shape"]`` and ``output_dtype``.

    """

    original_shape = tuple(int(size) for size in state["original_shape"])
    numel = int(state["numel"])
    pad_size = int(state.get("pad_size", 0))
    group_size = int(state["group_size"])

    if numel - pad_size != prod(original_shape):
        raise ValueError(
            "state is inconsistent: numel - pad_size must equal "
            "the number of values in original_shape"
        )

    load_benq_cuda_extension()
    if output_dtype == torch.float32:
        operator = torch.ops.benq.dequantize_legacy_w4
    elif output_dtype == torch.float16:
        operator = torch.ops.benq.dequantize_legacy_w4_fp16
    else:
        raise ValueError("output_dtype must be torch.float32 or torch.float16")

    flat_output = operator(
        packed_indices,
        state["scales"],
        levels,
        numel,
        pad_size,
        group_size,
    )
    return flat_output.reshape(original_shape)
