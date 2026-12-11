#include <torch/extension.h>

#include "dequantize_groupwise_w4.h"
#include "dequantize_legacy_w4.h"
#include "linear_groupwise_w4.h"
#include "linear_legacy_w4.h"

TORCH_LIBRARY(benq, library) {
    library.def(
        "dequantize_legacy_w4("
        "Tensor packed_indices, "
        "Tensor scales, "
        "Tensor levels, "
        "int numel, "
        "int pad_size, "
        "int group_size"
        ") -> Tensor");
    library.def(
        "dequantize_legacy_w4_fp16("
        "Tensor packed_indices, "
        "Tensor scales, "
        "Tensor levels, "
        "int numel, "
        "int pad_size, "
        "int group_size"
        ") -> Tensor");
    library.def(
        "linear_legacy_w4_fp16("
        "Tensor input, "
        "Tensor packed_weight, "
        "Tensor scales, "
        "Tensor levels, "
        "Tensor? bias, "
        "int out_features, "
        "int in_features, "
        "int group_size"
        ") -> Tensor");
    library.def(
        "dequantize_groupwise_w4("
        "Tensor packed_indices, "
        "Tensor gmin, "
        "Tensor gmax, "
        "int numel, "
        "int pad_size, "
        "int group_size, "
        "float min_level"
        ") -> Tensor");
    library.def(
        "dequantize_groupwise_w4_fp16("
        "Tensor packed_indices, "
        "Tensor gmin, "
        "Tensor gmax, "
        "int numel, "
        "int pad_size, "
        "int group_size, "
        "float min_level"
        ") -> Tensor");
    library.def(
        "linear_groupwise_w4_fp16("
        "Tensor input, "
        "Tensor packed_weight, "
        "Tensor gmin, "
        "Tensor gmax, "
        "Tensor? bias, "
        "int out_features, "
        "int in_features, "
        "int group_size, "
        "float min_level"
        ") -> Tensor");
}

TORCH_LIBRARY_IMPL(benq, CUDA, library) {
    library.impl("dequantize_legacy_w4", &dequantize_legacy_w4_cuda);
    library.impl("dequantize_legacy_w4_fp16", &dequantize_legacy_w4_cuda_fp16);
    library.impl("linear_legacy_w4_fp16", &linear_legacy_w4_fp16_cuda);
    library.impl("dequantize_groupwise_w4", &dequantize_groupwise_w4_cuda);
    library.impl(
        "dequantize_groupwise_w4_fp16",
        &dequantize_groupwise_w4_cuda_fp16);
    library.impl(
        "linear_groupwise_w4_fp16",
        &linear_groupwise_w4_fp16_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {}
