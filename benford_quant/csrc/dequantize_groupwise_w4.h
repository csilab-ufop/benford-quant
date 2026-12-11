#pragma once

#include <torch/extension.h>

at::Tensor dequantize_groupwise_w4_cuda(
    const at::Tensor& packed_indices,
    const at::Tensor& gmin,
    const at::Tensor& gmax,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size,
    double min_level);

at::Tensor dequantize_groupwise_w4_cuda_fp16(
    const at::Tensor& packed_indices,
    const at::Tensor& gmin,
    const at::Tensor& gmax,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size,
    double min_level);
