#include "dequantize_legacy_w4.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kValuesPerBlock = kThreadsPerBlock * 2;

template <typename output_t>
__device__ __forceinline__ output_t convert_output(float value);

template <>
__device__ __forceinline__ float convert_output<float>(float value) {
    return value;
}

template <>
__device__ __forceinline__ __half convert_output<__half>(float value) {
    return __float2half_rn(value);
}

template <typename output_t>
__global__ void dequantize_legacy_w4_generic_kernel(
    const uint8_t* __restrict__ packed_indices,
    const __half* __restrict__ scales,
    const __half* __restrict__ levels,
    output_t* __restrict__ output,
    int64_t output_numel,
    int64_t group_size) {
    const int64_t byte_index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t first_output_index = byte_index << 1;

    if (first_output_index >= output_numel) {
        return;
    }

    const uint8_t packed_byte = packed_indices[byte_index];
    const uint8_t first_quantized_index = packed_byte & 0x0F;
    const int64_t first_group_index = first_output_index / group_size;
    const float first_level = __half2float(levels[first_quantized_index]);
    const float first_scale = __half2float(scales[first_group_index]);
    output[first_output_index] =
        convert_output<output_t>(first_level * first_scale);

    const int64_t second_output_index = first_output_index + 1;
    if (second_output_index >= output_numel) {
        return;
    }

    const uint8_t second_quantized_index = (packed_byte >> 4) & 0x0F;
    const int64_t second_group_index = second_output_index / group_size;
    const float second_level = __half2float(levels[second_quantized_index]);
    const float second_scale = second_group_index == first_group_index
        ? first_scale
        : __half2float(scales[second_group_index]);
    output[second_output_index] =
        convert_output<output_t>(second_level * second_scale);
}

template <int GroupSize, typename output_t>
__global__ void dequantize_legacy_w4_grouped_kernel(
    const uint8_t* __restrict__ packed_indices,
    const __half* __restrict__ scales,
    const __half* __restrict__ levels,
    output_t* __restrict__ output,
    int64_t output_numel,
    int64_t active_groups) {
    static_assert(kValuesPerBlock % GroupSize == 0);
    constexpr int kGroupsPerBlock = kValuesPerBlock / GroupSize;
    __shared__ float block_scales[kGroupsPerBlock];

    if (threadIdx.x < kGroupsPerBlock) {
        const int64_t group_index =
            static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock + threadIdx.x;
        block_scales[threadIdx.x] = group_index < active_groups
            ? __half2float(scales[group_index])
            : 0.0f;
    }
    __syncthreads();

    const int local_first_index = threadIdx.x << 1;
    const int64_t first_output_index =
        static_cast<int64_t>(blockIdx.x) * kValuesPerBlock + local_first_index;

    if (first_output_index >= output_numel) {
        return;
    }

    const uint8_t packed_byte = packed_indices[first_output_index >> 1];
    const int local_group_index = local_first_index / GroupSize;
    const float scale = block_scales[local_group_index];

    const uint8_t first_quantized_index = packed_byte & 0x0F;
    const float first_level = __half2float(levels[first_quantized_index]);
    output[first_output_index] =
        convert_output<output_t>(first_level * scale);

    const int64_t second_output_index = first_output_index + 1;
    if (second_output_index >= output_numel) {
        return;
    }

    const uint8_t second_quantized_index = (packed_byte >> 4) & 0x0F;
    const float second_level = __half2float(levels[second_quantized_index]);
    output[second_output_index] =
        convert_output<output_t>(second_level * scale);
}

void check_inputs(
    const at::Tensor& packed_indices,
    const at::Tensor& scales,
    const at::Tensor& levels,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size) {
    TORCH_CHECK(packed_indices.is_cuda(), "packed_indices must be a CUDA tensor");
    TORCH_CHECK(scales.is_cuda(), "scales must be a CUDA tensor");
    TORCH_CHECK(levels.is_cuda(), "levels must be a CUDA tensor");
    TORCH_CHECK(
        packed_indices.device() == scales.device() &&
            packed_indices.device() == levels.device(),
        "packed_indices, scales and levels must be on the same CUDA device");

    TORCH_CHECK(
        packed_indices.scalar_type() == at::kByte,
        "packed_indices must have dtype torch.uint8");
    TORCH_CHECK(
        scales.scalar_type() == at::kHalf,
        "scales must have dtype torch.float16");
    TORCH_CHECK(
        levels.scalar_type() == at::kHalf,
        "levels must have dtype torch.float16");
    TORCH_CHECK(packed_indices.is_contiguous(), "packed_indices must be contiguous");
    TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
    TORCH_CHECK(levels.is_contiguous(), "levels must be contiguous");

    TORCH_CHECK(numel >= 0, "numel must be non-negative");
    TORCH_CHECK(group_size > 0, "group_size must be positive");
    TORCH_CHECK(
        pad_size >= 0 && pad_size <= numel,
        "pad_size must be in the range [0, numel]");
    TORCH_CHECK(
        numel % group_size == 0,
        "numel must be divisible by group_size");
    TORCH_CHECK(levels.numel() == 16, "levels must contain exactly 16 values");
    TORCH_CHECK(
        packed_indices.numel() == (numel + 1) / 2,
        "packed_indices has an unexpected number of bytes");
    TORCH_CHECK(
        scales.numel() == numel / group_size,
        "scales must contain exactly one value per group");
}

template <int GroupSize, typename output_t>
void launch_grouped_kernel(
    const uint8_t* packed_indices,
    const __half* scales,
    const __half* levels,
    output_t* output,
    int64_t output_numel,
    cudaStream_t stream) {
    constexpr int kGroupsPerBlock = kValuesPerBlock / GroupSize;
    const int64_t active_groups =
        (output_numel + GroupSize - 1) / GroupSize;
    const int64_t blocks =
        (active_groups + kGroupsPerBlock - 1) / kGroupsPerBlock;

    dequantize_legacy_w4_grouped_kernel<GroupSize>
        <<<blocks, kThreadsPerBlock, 0, stream>>>(
            packed_indices,
            scales,
            levels,
            output,
            output_numel,
            active_groups);
}

template <typename output_t>
at::Tensor dequantize_legacy_w4_cuda_impl(
    const at::Tensor& packed_indices,
    const at::Tensor& scales,
    const at::Tensor& levels,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size,
    at::ScalarType output_dtype) {
    check_inputs(
        packed_indices,
        scales,
        levels,
        numel,
        pad_size,
        group_size);

    const c10::cuda::CUDAGuard device_guard(packed_indices.device());
    const int64_t output_numel = numel - pad_size;
    at::Tensor output = at::empty(
        {output_numel},
        packed_indices.options().dtype(output_dtype));

    if (output_numel == 0) {
        return output;
    }

    const auto* packed_ptr = packed_indices.data_ptr<uint8_t>();
    const auto* scales_ptr =
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>());
    const auto* levels_ptr =
        reinterpret_cast<const __half*>(levels.data_ptr<at::Half>());
    auto* output_ptr = reinterpret_cast<output_t*>(output.data_ptr());
    const cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(packed_indices.get_device());

    switch (group_size) {
        case 32:
            launch_grouped_kernel<32>(
                packed_ptr,
                scales_ptr,
                levels_ptr,
                output_ptr,
                output_numel,
                stream);
            break;
        case 64:
            launch_grouped_kernel<64>(
                packed_ptr,
                scales_ptr,
                levels_ptr,
                output_ptr,
                output_numel,
                stream);
            break;
        case 128:
            launch_grouped_kernel<128>(
                packed_ptr,
                scales_ptr,
                levels_ptr,
                output_ptr,
                output_numel,
                stream);
            break;
        case 256:
            launch_grouped_kernel<256>(
                packed_ptr,
                scales_ptr,
                levels_ptr,
                output_ptr,
                output_numel,
                stream);
            break;
        default: {
            const int64_t output_bytes = (output_numel + 1) / 2;
            const int64_t blocks =
                (output_bytes + kThreadsPerBlock - 1) / kThreadsPerBlock;
            dequantize_legacy_w4_generic_kernel
                <<<blocks, kThreadsPerBlock, 0, stream>>>(
                    packed_ptr,
                    scales_ptr,
                    levels_ptr,
                    output_ptr,
                    output_numel,
                    group_size);
            break;
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}

}  // namespace

at::Tensor dequantize_legacy_w4_cuda(
    const at::Tensor& packed_indices,
    const at::Tensor& scales,
    const at::Tensor& levels,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size) {
    return dequantize_legacy_w4_cuda_impl<float>(
        packed_indices,
        scales,
        levels,
        numel,
        pad_size,
        group_size,
        at::kFloat);
}

at::Tensor dequantize_legacy_w4_cuda_fp16(
    const at::Tensor& packed_indices,
    const at::Tensor& scales,
    const at::Tensor& levels,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size) {
    return dequantize_legacy_w4_cuda_impl<__half>(
        packed_indices,
        scales,
        levels,
        numel,
        pad_size,
        group_size,
        at::kHalf);
}
