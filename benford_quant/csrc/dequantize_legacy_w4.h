#pragma once

#include <torch/extension.h>

at::Tensor dequantize_legacy_w4_cuda(
    const at::Tensor& packed_indices,
    const at::Tensor& scales,
    const at::Tensor& levels,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size);

at::Tensor dequantize_legacy_w4_cuda_fp16(
    const at::Tensor& packed_indices,
    const at::Tensor& scales,
    const at::Tensor& levels,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size);
