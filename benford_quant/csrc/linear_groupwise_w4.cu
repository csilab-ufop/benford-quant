#include "linear_groupwise_w4.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kLevels = 16;
constexpr int kHalfLevels = 8;
constexpr int kPositiveLevels = 7;
constexpr int kGroupSize = 128;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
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
        const float positive_min = clamp_metadata_min<metadata_t>(group_min);
        const float positive_max = clamp_metadata_min<metadata_t>(group_max);
        const float log_min = metadata_log<metadata_t>(positive_min);
        const float log_max = metadata_log<metadata_t>(positive_max);
        return interpolate_exp(
            log_min,
            log_max,
            kLinspace16[quantized_index]);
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
        return interpolate_exp(
            log_min,
            log_max,
            kLinspace7[positive_index]);
    }

    // Preserve the current groupwise PyTorch behavior for zero-positive and
    // all-zero groups: their codebook remains initialized with zeros.
    return 0.0f;
}

template <typename metadata_t>
__global__ void linear_groupwise_w4_fp16_gemv_kernel(
    const __half* __restrict__ input,
    const uint8_t* __restrict__ packed_weight,
    const metadata_t* __restrict__ gmin,
    const metadata_t* __restrict__ gmax,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t out_features,
    int64_t in_features,
    float min_level,
    bool has_bias) {
    __shared__ float levels[kWarpsPerBlock][kLevels];

    const int warp_index = threadIdx.x / kWarpSize;
    const int lane_index = threadIdx.x % kWarpSize;
    const int64_t output_row =
        static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_index;
    if (output_row >= out_features) {
        return;
    }

    const int64_t row_begin = output_row * in_features;
    const int64_t row_end = row_begin + in_features;
    const int64_t first_group = row_begin / kGroupSize;
    const int64_t last_group = (row_end - 1) / kGroupSize;
    float thread_sum = 0.0f;

    for (
        int64_t group_index = first_group;
        group_index <= last_group;
        ++group_index) {
        const float group_min = load_metadata<metadata_t>(gmin[group_index]);
        const float group_max = load_metadata<metadata_t>(gmax[group_index]);
        if (lane_index < kLevels) {
            levels[warp_index][lane_index] =
                generate_group_level<metadata_t>(
                    lane_index,
                    group_min,
                    group_max,
                    min_level);
        }
        __syncwarp();

        const int64_t group_begin = group_index * kGroupSize;
        #pragma unroll
        for (int offset = lane_index; offset < kGroupSize; offset += kWarpSize) {
            const int64_t weight_index = group_begin + offset;
            if (weight_index >= row_begin && weight_index < row_end) {
                const uint8_t packed_byte = packed_weight[weight_index >> 1];
                const int shift = static_cast<int>((weight_index & 1) << 2);
                const uint8_t quantized_index =
                    (packed_byte >> shift) & 0x0F;
                const __half weight = __float2half_rn(
                    levels[warp_index][quantized_index]);
                const int64_t input_index = weight_index - row_begin;
                thread_sum +=
                    __half2float(input[input_index]) * __half2float(weight);
            }
        }
        __syncwarp();
    }

    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        thread_sum += __shfl_down_sync(0xFFFFFFFF, thread_sum, offset);
    }

    if (lane_index == 0) {
        if (has_bias) {
            thread_sum += __half2float(bias[output_row]);
        }
        output[output_row] = __float2half_rn(thread_sum);
    }
}

void check_inputs(
    const at::Tensor& input,
    const at::Tensor& packed_weight,
    const at::Tensor& gmin,
    const at::Tensor& gmax,
    const std::optional<at::Tensor>& bias,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size,
    double min_level) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(packed_weight.is_cuda(), "packed_weight must be a CUDA tensor");
    TORCH_CHECK(gmin.is_cuda(), "gmin must be a CUDA tensor");
    TORCH_CHECK(gmax.is_cuda(), "gmax must be a CUDA tensor");
    TORCH_CHECK(
        input.device() == packed_weight.device() &&
            input.device() == gmin.device() &&
            input.device() == gmax.device(),
        "input, packed_weight, gmin and gmax must be on the same device");
    TORCH_CHECK(input.scalar_type() == at::kHalf, "input must be torch.float16");
    TORCH_CHECK(
        packed_weight.scalar_type() == at::kByte,
        "packed_weight must be torch.uint8");
    TORCH_CHECK(
        gmin.scalar_type() == at::kHalf || gmin.scalar_type() == at::kFloat,
        "gmin must be torch.float16 or torch.float32");
    TORCH_CHECK(
        gmax.scalar_type() == gmin.scalar_type(),
        "gmin and gmax must have the same dtype");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(packed_weight.is_contiguous(), "packed_weight must be contiguous");
    TORCH_CHECK(gmin.is_contiguous(), "gmin must be contiguous");
    TORCH_CHECK(gmax.is_contiguous(), "gmax must be contiguous");
    TORCH_CHECK(input.dim() == 2, "input must be a two-dimensional tensor");
    TORCH_CHECK(input.size(0) == 1, "fused groupwise GEMV requires one input row");
    TORCH_CHECK(out_features > 0, "out_features must be positive");
    TORCH_CHECK(in_features > 0, "in_features must be positive");
    TORCH_CHECK(
        input.size(1) == in_features,
        "input.size(1) must equal in_features");
    TORCH_CHECK(
        group_size == kGroupSize,
        "fused groupwise GEMV currently requires group_size=128");
    TORCH_CHECK(
        std::isfinite(min_level) && min_level > 0.0,
        "min_level must be finite and positive");

    const int64_t weight_numel = out_features * in_features;
    const int64_t padded_numel =
        ((weight_numel + group_size - 1) / group_size) * group_size;
    TORCH_CHECK(
        packed_weight.numel() == (padded_numel + 1) / 2,
        "packed_weight has an unexpected number of bytes");
    TORCH_CHECK(
        gmin.numel() == padded_numel / group_size,
        "gmin must contain exactly one value per weight group");
    TORCH_CHECK(
        gmax.numel() == gmin.numel(),
        "gmax must contain exactly one value per weight group");

    if (bias.has_value()) {
        TORCH_CHECK(bias->is_cuda(), "bias must be a CUDA tensor");
        TORCH_CHECK(
            bias->device() == input.device(),
            "bias must be on the input device");
        TORCH_CHECK(
            bias->scalar_type() == at::kHalf,
            "bias must be torch.float16");
        TORCH_CHECK(bias->is_contiguous(), "bias must be contiguous");
        TORCH_CHECK(
            bias->numel() == out_features,
            "bias must have out_features values");
    }
}

template <typename metadata_t>
void launch_groupwise_gemv(
    const __half* input,
    const uint8_t* packed_weight,
    const metadata_t* gmin,
    const metadata_t* gmax,
    const __half* bias,
    __half* output,
    int64_t out_features,
    int64_t in_features,
    float min_level,
    bool has_bias,
    cudaStream_t stream) {
    const int64_t blocks =
        (out_features + kWarpsPerBlock - 1) / kWarpsPerBlock;
    linear_groupwise_w4_fp16_gemv_kernel<metadata_t>
        <<<blocks, kWarpsPerBlock * kWarpSize, 0, stream>>>(
            input,
            packed_weight,
            gmin,
            gmax,
            bias,
            output,
            out_features,
            in_features,
            min_level,
            has_bias);
}

}  // namespace

at::Tensor linear_groupwise_w4_fp16_cuda(
    const at::Tensor& input,
    const at::Tensor& packed_weight,
    const at::Tensor& gmin,
    const at::Tensor& gmax,
    const std::optional<at::Tensor>& bias,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size,
    double min_level) {
    check_inputs(
        input,
        packed_weight,
        gmin,
        gmax,
        bias,
        out_features,
        in_features,
        group_size,
        min_level);

    const c10::cuda::CUDAGuard device_guard(input.device());
    at::Tensor output = at::empty(
        {1, out_features},
        input.options().dtype(at::kHalf));

    const auto* input_ptr =
        reinterpret_cast<const __half*>(input.data_ptr<at::Half>());
    const auto* packed_ptr = packed_weight.data_ptr<uint8_t>();
    const auto* bias_ptr = bias.has_value()
        ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
        : nullptr;
    auto* output_ptr =
        reinterpret_cast<__half*>(output.data_ptr<at::Half>());
    const cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(input.get_device());

    if (gmin.scalar_type() == at::kHalf) {
        launch_groupwise_gemv<__half>(
            input_ptr,
            packed_ptr,
            reinterpret_cast<const __half*>(gmin.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(gmax.data_ptr<at::Half>()),
            bias_ptr,
            output_ptr,
            out_features,
            in_features,
            static_cast<float>(min_level),
            bias.has_value(),
            stream);
    } else {
        launch_groupwise_gemv<float>(
            input_ptr,
            packed_ptr,
            gmin.data_ptr<float>(),
            gmax.data_ptr<float>(),
            bias_ptr,
            output_ptr,
            out_features,
            in_features,
            static_cast<float>(min_level),
            bias.has_value(),
            stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
