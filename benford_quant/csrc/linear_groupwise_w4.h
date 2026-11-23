#pragma once

#include <torch/extension.h>

#include <optional>

at::Tensor linear_groupwise_w4_fp16_cuda(
    const at::Tensor& input,
    const at::Tensor& packed_weight,
    const at::Tensor& gmin,
    const at::Tensor& gmax,
    const std::optional<at::Tensor>& bias,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size,
    double min_level);
