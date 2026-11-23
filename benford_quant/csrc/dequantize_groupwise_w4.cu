#include "dequantize_groupwise_w4.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kLevels = 16;
constexpr int kHalfLevels = kLevels / 2;
constexpr int kGenericThreads = 256;
constexpr int kGroupSize128 = 128;
constexpr int kBytesPerGroup128 = kGroupSize128 / 2;
constexpr float kEpsilon = 1.0e-12f;

__device__ __constant__ float kLinspace16[kLevels] = {
    0.0f,
    0.06666667014360428f,
    0.13333334028720856f,
    0.20000001788139343f,
    0.2666666805744171f,
    0.3333333432674408f,
    0.40000003576278687f,
    0.46666669845581055f,
    0.5333333015441895f,
    0.5999999642372131f,
    0.6666666269302368f,
    0.7333333492279053f,
    0.800000011920929f,
    0.8666666746139526f,
    0.9333333373069763f,
    1.0f,
};

__device__ __constant__ float kLinspace8[kHalfLevels] = {
    0.0f,
    0.1428571492433548f,
    0.2857142984867096f,
    0.4285714626312256f,
    0.5714285373687744f,
    0.7142857313156128f,
    0.8571428656578064f,
    1.0f,
};

constexpr int kPositiveLevels = kLevels - kHalfLevels - 1;
__device__ __constant__ float kLinspace7[kPositiveLevels] = {
    0.0f,
    0.1666666716337204f,
    0.3333333432674408f,
    0.5f,
    0.6666666269302368f,
    0.8333333134651184f,
    1.0f,
};

template <typename metadata_t>
__device__ __forceinline__ float load_metadata(metadata_t value);

template <>
__device__ __forceinline__ float load_metadata<float>(float value) {
    return value;
}

template <>
__device__ __forceinline__ float load_metadata<__half>(__half value) {
    return __half2float(value);
}

template <typename metadata_t>
__device__ __forceinline__ float round_metadata(float value);

template <>
__device__ __forceinline__ float round_metadata<float>(float value) {
    return value;
}

template <>
__device__ __forceinline__ float round_metadata<__half>(float value) {
    return __half2float(__float2half_rn(value));
}

template <typename metadata_t>
__device__ __forceinline__ float clamp_metadata_min(float value) {
    const float rounded_value = round_metadata<metadata_t>(value);
    const float rounded_epsilon = round_metadata<metadata_t>(kEpsilon);
    return fmaxf(rounded_value, rounded_epsilon);
}

template <typename metadata_t>
__device__ __forceinline__ float metadata_log(float value) {
    return round_metadata<metadata_t>(logf(value));
}

__device__ __forceinline__ float interpolate_exp(
    float log_min,
    float log_max,
    float t) {
    const float one_minus_t = __fsub_rn(1.0f, t);
    const float lower = __fmul_rn(log_min, one_minus_t);
    const float upper = __fmul_rn(log_max, t);
    return __expf(__fadd_rn(lower, upper));
}

template <typename metadata_t>
__device__ __forceinline__ float generate_group_level(
    int quantized_index,
    float group_min,
    float group_max,
    float min_level) {
    const bool has_negative = group_min < 0.0f;
    const bool has_positive = group_max > 0.0f;
    const bool all_positive = group_min > 0.0f && has_positive;
    const bool all_negative = has_negative && !has_positive;
    const bool mixed = has_negative && has_positive;

    if (all_negative) {
        const float abs_group_min =
            clamp_metadata_min<metadata_t>(-group_min);
        const float min_magnitude = clamp_metadata_min<metadata_t>(
            round_metadata<metadata_t>(abs_group_min * min_level));
        const float log_min = metadata_log<metadata_t>(min_magnitude);
        const float log_max = metadata_log<metadata_t>(abs_group_min);
        const float t = kLinspace16[kLevels - 1 - quantized_index];
        return -interpolate_exp(log_min, log_max, t);
    }

    if (all_positive) {
        const float positive_min =
            clamp_metadata_min<metadata_t>(group_min);
        const float positive_max =
            clamp_metadata_min<metadata_t>(group_max);
        const float log_min = metadata_log<metadata_t>(positive_min);
        const float log_max = metadata_log<metadata_t>(positive_max);
        const float t = kLinspace16[quantized_index];
        return interpolate_exp(log_min, log_max, t);
    }

    if (mixed) {
        if (quantized_index < kHalfLevels) {
            const float abs_group_min =
                clamp_metadata_min<metadata_t>(-group_min);
            const float min_magnitude = clamp_metadata_min<metadata_t>(
                round_metadata<metadata_t>(abs_group_min * min_level));
            const float log_min = metadata_log<metadata_t>(min_magnitude);
            const float log_max = metadata_log<metadata_t>(abs_group_min);
            const float t =
                kLinspace8[kHalfLevels - 1 - quantized_index];
            return -interpolate_exp(log_min, log_max, t);
        }

        if (quantized_index == kHalfLevels) {
            return 0.0f;
        }

        const int positive_index = quantized_index - kHalfLevels - 1;
        const float positive_max =
            clamp_metadata_min<metadata_t>(group_max);
        const float min_magnitude = clamp_metadata_min<metadata_t>(
            round_metadata<metadata_t>(positive_max * min_level));
        const float log_min = metadata_log<metadata_t>(min_magnitude);
        const float log_max = metadata_log<metadata_t>(positive_max);
        const float t = kLinspace7[positive_index];
        return interpolate_exp(log_min, log_max, t);
    }

    return 0.0f;
}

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
__device__ __forceinline__ void store_output_pair(
    output_t* output,
    int64_t output_index,
    float first,
    float second);

template <>
__device__ __forceinline__ void store_output_pair<float>(
    float* output,
    int64_t output_index,
    float first,
    float second) {
    *reinterpret_cast<float2*>(output + output_index) =
        make_float2(first, second);
}

template <>
__device__ __forceinline__ void store_output_pair<__half>(
    __half* output,
    int64_t output_index,
    float first,
    float second) {
    *reinterpret_cast<__half2*>(output + output_index) =
        __halves2half2(__float2half_rn(first), __float2half_rn(second));
}

template <typename metadata_t, typename output_t>
__global__ void dequantize_groupwise_w4_group128_kernel(
    const uint8_t* __restrict__ packed_indices,
    const metadata_t* __restrict__ gmin,
    const metadata_t* __restrict__ gmax,
    output_t* __restrict__ output,
    int64_t output_numel,
    float min_level) {
    __shared__ float levels[kLevels];

    const int64_t group_index = blockIdx.x;
    const float group_min = load_metadata<metadata_t>(gmin[group_index]);
    const float group_max = load_metadata<metadata_t>(gmax[group_index]);

    if (threadIdx.x < kLevels) {
        levels[threadIdx.x] = generate_group_level<metadata_t>(
            threadIdx.x,
            group_min,
            group_max,
            min_level);
    }
    __syncthreads();

    const int64_t byte_index =
        group_index * kBytesPerGroup128 + threadIdx.x;
    const int64_t first_output_index =
        group_index * kGroupSize128 + (threadIdx.x << 1);
    if (first_output_index >= output_numel) {
        return;
    }

    const uint8_t packed_byte = packed_indices[byte_index];
    const uint8_t first_index = packed_byte & 0x0F;
    const uint8_t second_index = (packed_byte >> 4) & 0x0F;
    const float first_value = levels[first_index];
    const int64_t second_output_index = first_output_index + 1;

    if (second_output_index < output_numel) {
        store_output_pair<output_t>(
            output,
            first_output_index,
            first_value,
            levels[second_index]);
    } else {
        output[first_output_index] = convert_output<output_t>(first_value);
    }
}

template <typename metadata_t, typename output_t>
__global__ void dequantize_groupwise_w4_generic_kernel(
    const uint8_t* __restrict__ packed_indices,
    const metadata_t* __restrict__ gmin,
    const metadata_t* __restrict__ gmax,
    output_t* __restrict__ output,
    int64_t output_numel,
    int64_t group_size,
    float min_level) {
    __shared__ float levels[kLevels];

    const int64_t group_index = blockIdx.x;
    const float group_min = load_metadata<metadata_t>(gmin[group_index]);
    const float group_max = load_metadata<metadata_t>(gmax[group_index]);

    if (threadIdx.x < kLevels) {
        levels[threadIdx.x] = generate_group_level<metadata_t>(
            threadIdx.x,
            group_min,
            group_max,
            min_level);
    }
    __syncthreads();

    const int64_t group_start = group_index * group_size;
    for (
        int64_t local_index = threadIdx.x;
        local_index < group_size;
        local_index += blockDim.x) {
        const int64_t output_index = group_start + local_index;
        if (output_index >= output_numel) {
            continue;
        }

        const uint8_t packed_byte = packed_indices[output_index >> 1];
        const int shift = static_cast<int>((output_index & 1) << 2);
        const uint8_t quantized_index = (packed_byte >> shift) & 0x0F;
        output[output_index] =
            convert_output<output_t>(levels[quantized_index]);
    }
}

void check_inputs(
    const at::Tensor& packed_indices,
    const at::Tensor& gmin,
    const at::Tensor& gmax,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size,
    double min_level) {
    TORCH_CHECK(packed_indices.is_cuda(), "packed_indices must be a CUDA tensor");
    TORCH_CHECK(gmin.is_cuda(), "gmin must be a CUDA tensor");
    TORCH_CHECK(gmax.is_cuda(), "gmax must be a CUDA tensor");
    TORCH_CHECK(
        packed_indices.device() == gmin.device() &&
            packed_indices.device() == gmax.device(),
        "packed_indices, gmin and gmax must be on the same CUDA device");
    TORCH_CHECK(
        packed_indices.scalar_type() == at::kByte,
        "packed_indices must have dtype torch.uint8");
    TORCH_CHECK(
        gmin.scalar_type() == at::kHalf || gmin.scalar_type() == at::kFloat,
        "gmin must have dtype torch.float16 or torch.float32");
    TORCH_CHECK(
        gmax.scalar_type() == gmin.scalar_type(),
        "gmin and gmax must have the same dtype");
    TORCH_CHECK(packed_indices.is_contiguous(), "packed_indices must be contiguous");
    TORCH_CHECK(gmin.is_contiguous(), "gmin must be contiguous");
    TORCH_CHECK(gmax.is_contiguous(), "gmax must be contiguous");
    TORCH_CHECK(numel >= 0, "numel must be non-negative");
    TORCH_CHECK(group_size > 0, "group_size must be positive");
    TORCH_CHECK(
        pad_size >= 0 && pad_size <= numel,
        "pad_size must be in the range [0, numel]");
    TORCH_CHECK(
        numel % group_size == 0,
        "numel must be divisible by group_size");
    TORCH_CHECK(
        packed_indices.numel() == (numel + 1) / 2,
        "packed_indices has an unexpected number of bytes");
    TORCH_CHECK(
        gmin.numel() == numel / group_size,
        "gmin must contain exactly one value per group");
    TORCH_CHECK(
        gmax.numel() == gmin.numel(),
        "gmax must contain exactly one value per group");
    TORCH_CHECK(
        std::isfinite(min_level) && min_level > 0.0,
        "min_level must be finite and positive");
}

template <typename metadata_t, typename output_t>
void launch_groupwise_kernel(
    const uint8_t* packed_indices,
    const metadata_t* gmin,
    const metadata_t* gmax,
    output_t* output,
    int64_t output_numel,
    int64_t group_count,
    int64_t group_size,
    float min_level,
    cudaStream_t stream) {
    if (group_size == kGroupSize128) {
        dequantize_groupwise_w4_group128_kernel
            <<<group_count, kBytesPerGroup128, 0, stream>>>(
                packed_indices,
                gmin,
                gmax,
                output,
                output_numel,
                min_level);
        return;
    }

    dequantize_groupwise_w4_generic_kernel
        <<<group_count, kGenericThreads, 0, stream>>>(
            packed_indices,
            gmin,
            gmax,
            output,
            output_numel,
            group_size,
            min_level);
}

template <typename output_t>
at::Tensor dequantize_groupwise_w4_cuda_impl(
    const at::Tensor& packed_indices,
    const at::Tensor& gmin,
    const at::Tensor& gmax,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size,
    double min_level,
    at::ScalarType output_dtype) {
    check_inputs(
        packed_indices,
        gmin,
        gmax,
        numel,
        pad_size,
        group_size,
        min_level);

    const c10::cuda::CUDAGuard device_guard(packed_indices.device());
    const int64_t output_numel = numel - pad_size;
    at::Tensor output = at::empty(
        {output_numel},
        packed_indices.options().dtype(output_dtype));
    if (output_numel == 0) {
        return output;
    }

    const auto* packed_ptr = packed_indices.data_ptr<uint8_t>();
    auto* output_ptr = reinterpret_cast<output_t*>(output.data_ptr());
    const int64_t group_count = numel / group_size;
    const cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(packed_indices.get_device());

    if (gmin.scalar_type() == at::kHalf) {
        launch_groupwise_kernel<__half, output_t>(
            packed_ptr,
            reinterpret_cast<const __half*>(gmin.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(gmax.data_ptr<at::Half>()),
            output_ptr,
            output_numel,
            group_count,
            group_size,
            static_cast<float>(min_level),
            stream);
    } else {
        launch_groupwise_kernel<float, output_t>(
            packed_ptr,
            gmin.data_ptr<float>(),
            gmax.data_ptr<float>(),
            output_ptr,
            output_numel,
            group_count,
            group_size,
            static_cast<float>(min_level),
            stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

}  // namespace

at::Tensor dequantize_groupwise_w4_cuda(
    const at::Tensor& packed_indices,
    const at::Tensor& gmin,
    const at::Tensor& gmax,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size,
    double min_level) {
    return dequantize_groupwise_w4_cuda_impl<float>(
        packed_indices,
        gmin,
        gmax,
        numel,
        pad_size,
        group_size,
        min_level,
        at::kFloat);
}

at::Tensor dequantize_groupwise_w4_cuda_fp16(
    const at::Tensor& packed_indices,
    const at::Tensor& gmin,
    const at::Tensor& gmax,
    int64_t numel,
    int64_t pad_size,
    int64_t group_size,
    double min_level) {
    return dequantize_groupwise_w4_cuda_impl<__half>(
        packed_indices,
        gmin,
        gmax,
        numel,
        pad_size,
        group_size,
        min_level,
        at::kHalf);
}
