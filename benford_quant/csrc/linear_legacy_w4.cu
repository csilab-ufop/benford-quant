#include "linear_legacy_w4.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>

namespace {

namespace wmma = nvcuda::wmma;

constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;
constexpr int kGroupSize = 128;
constexpr int kWarpSize = 32;

template <int WarpsPerBlock>
struct __align__(32) FusedLinearSharedStorage {
    static constexpr int kStageK = WarpsPerBlock == 1 ? 128 : 16;
    __half weight[kWmmaN * kStageK];
    __half input[WarpsPerBlock * kWmmaM * kStageK];
    float output[WarpsPerBlock * kWmmaM * kWmmaN];
};

template <int WarpsPerBlock>
__device__ __forceinline__ void synchronize_loader_warps() {
    if constexpr (WarpsPerBlock == 1) {
        __syncwarp();
    } else {
        __syncthreads();
    }
}

__global__ void linear_legacy_w4_fp16_gemv_kernel(
    const __half* __restrict__ input,
    const uint8_t* __restrict__ packed_weight,
    const __half* __restrict__ scales,
    const __half* __restrict__ levels,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t out_features,
    int64_t in_features,
    bool has_bias) {
    __shared__ float warp_sums[kWarpSize / 4];

    const int64_t output_col = blockIdx.x;
    if (output_col >= out_features) {
        return;
    }

    float thread_sum = 0.0f;
    const int64_t weight_row_start = output_col * in_features;
    for (int64_t k = threadIdx.x; k < in_features; k += blockDim.x) {
        const int64_t weight_index = weight_row_start + k;
        const uint8_t packed_byte = packed_weight[weight_index >> 1];
        const int shift = static_cast<int>((weight_index & 1) * 4);
        const uint8_t quantized_index = (packed_byte >> shift) & 0x0F;
        const int64_t group_index = weight_index >> 7;
        const float level = __half2float(levels[quantized_index]);
        const float scale = __half2float(scales[group_index]);
        const __half weight = __float2half_rn(level * scale);
        thread_sum += __half2float(input[k]) * __half2float(weight);
    }

    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        thread_sum += __shfl_down_sync(0xFFFFFFFF, thread_sum, offset);
    }

    const int lane_index = threadIdx.x % kWarpSize;
    const int warp_index = threadIdx.x / kWarpSize;
    if (lane_index == 0) {
        warp_sums[warp_index] = thread_sum;
    }
    __syncthreads();

    if (warp_index == 0) {
        thread_sum = lane_index < blockDim.x / kWarpSize
            ? warp_sums[lane_index]
            : 0.0f;
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            thread_sum += __shfl_down_sync(0xFFFFFFFF, thread_sum, offset);
        }
        if (lane_index == 0) {
            if (has_bias) {
                thread_sum += __half2float(bias[output_col]);
            }
            output[output_col] = __float2half_rn(thread_sum);
        }
    }
}

template <int WarpsPerBlock>
__global__ void linear_legacy_w4_fp16_kernel(
    const __half* __restrict__ input,
    const uint8_t* __restrict__ packed_weight,
    const __half* __restrict__ scales,
    const __half* __restrict__ levels,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t rows,
    int64_t out_features,
    int64_t in_features,
    bool has_bias) {
    __shared__ FusedLinearSharedStorage<WarpsPerBlock> shared;
    constexpr int kStageK =
        FusedLinearSharedStorage<WarpsPerBlock>::kStageK;

    const int thread_index = threadIdx.x;
    const int warp_index = thread_index / kWarpSize;
    const int64_t output_col_start =
        static_cast<int64_t>(blockIdx.x) * kWmmaN;
    const int64_t output_row_block_start =
        static_cast<int64_t>(blockIdx.y) * WarpsPerBlock * kWmmaM;
    const int64_t output_row_start =
        output_row_block_start + static_cast<int64_t>(warp_index) * kWmmaM;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float>
        accumulator;
    wmma::fill_fragment(accumulator, 0.0f);

    for (int64_t k_start = 0; k_start < in_features; k_start += kStageK) {
        for (
            int index = thread_index;
            index < kWmmaN * kStageK;
            index += blockDim.x) {
            const int local_output_col = index / kStageK;
            const int local_k = index % kStageK;
            const int64_t output_col = output_col_start + local_output_col;
            const int64_t k = k_start + local_k;

            __half weight_value = __float2half_rn(0.0f);
            if (output_col < out_features && k < in_features) {
                const int64_t weight_index = output_col * in_features + k;
                const uint8_t packed_byte = packed_weight[weight_index >> 1];
                const int shift = static_cast<int>((weight_index & 1) * 4);
                const uint8_t quantized_index =
                    (packed_byte >> shift) & 0x0F;
                const int64_t group_index = weight_index / kGroupSize;
                const float level = __half2float(levels[quantized_index]);
                const float scale = __half2float(scales[group_index]);
                weight_value = __float2half_rn(level * scale);
            }
            shared.weight[index] = weight_value;
        }

        constexpr int kInputValuesPerBlock =
            WarpsPerBlock * kWmmaM * kStageK;
        for (
            int index = thread_index;
            index < kInputValuesPerBlock;
            index += blockDim.x) {
            const int local_warp = index / (kWmmaM * kStageK);
            const int tile_index = index % (kWmmaM * kStageK);
            const int local_row = tile_index / kStageK;
            const int local_k = tile_index % kStageK;
            const int64_t row = output_row_block_start +
                static_cast<int64_t>(local_warp) * kWmmaM + local_row;
            const int64_t k = k_start + local_k;

            shared.input[index] = row < rows && k < in_features
                ? input[row * in_features + k]
                : __float2half_rn(0.0f);
        }
        synchronize_loader_warps<WarpsPerBlock>();

        #pragma unroll 1
        for (int k_offset = 0; k_offset < kStageK; k_offset += kWmmaK) {
            wmma::fragment<
                wmma::matrix_a,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::row_major> input_fragment;
            wmma::fragment<
                wmma::matrix_b,
                kWmmaM,
                kWmmaN,
                kWmmaK,
                __half,
                wmma::col_major> weight_fragment;

            const __half* input_tile = shared.input +
                warp_index * kWmmaM * kStageK + k_offset;
            const __half* weight_tile = shared.weight + k_offset;
            wmma::load_matrix_sync(input_fragment, input_tile, kStageK);
            wmma::load_matrix_sync(weight_fragment, weight_tile, kStageK);
            wmma::mma_sync(
                accumulator,
                input_fragment,
                weight_fragment,
                accumulator);
        }
        synchronize_loader_warps<WarpsPerBlock>();
    }

    float* warp_output =
        shared.output + warp_index * kWmmaM * kWmmaN;
    wmma::store_matrix_sync(
        warp_output,
        accumulator,
        kWmmaN,
        wmma::mem_row_major);
    __syncthreads();

    constexpr int kOutputValuesPerBlock =
        WarpsPerBlock * kWmmaM * kWmmaN;
    for (
        int index = thread_index;
        index < kOutputValuesPerBlock;
        index += blockDim.x) {
        const int local_warp = index / (kWmmaM * kWmmaN);
        const int tile_index = index % (kWmmaM * kWmmaN);
        const int local_row = tile_index / kWmmaN;
        const int local_col = tile_index % kWmmaN;
        const int64_t row = output_row_block_start +
            static_cast<int64_t>(local_warp) * kWmmaM + local_row;
        const int64_t col = output_col_start + local_col;

        if (row < rows && col < out_features) {
            float value = shared.output[index];
            if (has_bias) {
                value += __half2float(bias[col]);
            }
            output[row * out_features + col] = __float2half_rn(value);
        }
    }
}

void check_inputs(
    const at::Tensor& input,
    const at::Tensor& packed_weight,
    const at::Tensor& scales,
    const at::Tensor& levels,
    const std::optional<at::Tensor>& bias,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(packed_weight.is_cuda(), "packed_weight must be a CUDA tensor");
    TORCH_CHECK(scales.is_cuda(), "scales must be a CUDA tensor");
    TORCH_CHECK(levels.is_cuda(), "levels must be a CUDA tensor");
    TORCH_CHECK(
        input.device() == packed_weight.device() &&
            input.device() == scales.device() &&
            input.device() == levels.device(),
        "input, packed_weight, scales and levels must be on the same device");
    TORCH_CHECK(input.scalar_type() == at::kHalf, "input must be torch.float16");
    TORCH_CHECK(
        packed_weight.scalar_type() == at::kByte,
        "packed_weight must be torch.uint8");
    TORCH_CHECK(scales.scalar_type() == at::kHalf, "scales must be torch.float16");
    TORCH_CHECK(levels.scalar_type() == at::kHalf, "levels must be torch.float16");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(packed_weight.is_contiguous(), "packed_weight must be contiguous");
    TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
    TORCH_CHECK(levels.is_contiguous(), "levels must be contiguous");
    TORCH_CHECK(input.dim() == 2, "input must be a two-dimensional tensor");
    TORCH_CHECK(out_features > 0, "out_features must be positive");
    TORCH_CHECK(in_features > 0, "in_features must be positive");
    TORCH_CHECK(
        input.size(1) == in_features,
        "input.size(1) must equal in_features");
    TORCH_CHECK(
        group_size == kGroupSize,
        "fused linear currently requires group_size=128");
    TORCH_CHECK(levels.numel() == 16, "levels must contain exactly 16 values");

    const int64_t weight_numel = out_features * in_features;
    const int64_t padded_numel =
        ((weight_numel + group_size - 1) / group_size) * group_size;
    TORCH_CHECK(
        packed_weight.numel() == (padded_numel + 1) / 2,
        "packed_weight has an unexpected number of bytes");
    TORCH_CHECK(
        scales.numel() == padded_numel / group_size,
        "scales must contain exactly one value per weight group");

    if (bias.has_value()) {
        TORCH_CHECK(bias->is_cuda(), "bias must be a CUDA tensor");
        TORCH_CHECK(bias->device() == input.device(), "bias must be on the input device");
        TORCH_CHECK(bias->scalar_type() == at::kHalf, "bias must be torch.float16");
        TORCH_CHECK(bias->is_contiguous(), "bias must be contiguous");
        TORCH_CHECK(bias->numel() == out_features, "bias must have out_features values");
    }
}

template <int WarpsPerBlock>
void launch_fused_linear(
    const __half* input,
    const uint8_t* packed_weight,
    const __half* scales,
    const __half* levels,
    const __half* bias,
    __half* output,
    int64_t rows,
    int64_t out_features,
    int64_t in_features,
    bool has_bias,
    cudaStream_t stream) {
    const dim3 blocks(
        (out_features + kWmmaN - 1) / kWmmaN,
        (rows + WarpsPerBlock * kWmmaM - 1) /
            (WarpsPerBlock * kWmmaM));
    const dim3 threads(WarpsPerBlock * kWarpSize);
    linear_legacy_w4_fp16_kernel<WarpsPerBlock><<<blocks, threads, 0, stream>>>(
        input,
        packed_weight,
        scales,
        levels,
        bias,
        output,
        rows,
        out_features,
        in_features,
        has_bias);
}

}  // namespace

at::Tensor linear_legacy_w4_fp16_cuda(
    const at::Tensor& input,
    const at::Tensor& packed_weight,
    const at::Tensor& scales,
    const at::Tensor& levels,
    const std::optional<at::Tensor>& bias,
    int64_t out_features,
    int64_t in_features,
    int64_t group_size) {
    check_inputs(
        input,
        packed_weight,
        scales,
        levels,
        bias,
        out_features,
        in_features,
        group_size);

    const c10::cuda::CUDAGuard device_guard(input.device());
    const int64_t rows = input.size(0);
    at::Tensor output = at::empty(
        {rows, out_features},
        input.options().dtype(at::kHalf));
    if (rows == 0) {
        return output;
    }

    const auto* input_ptr =
        reinterpret_cast<const __half*>(input.data_ptr<at::Half>());
    const auto* packed_ptr = packed_weight.data_ptr<uint8_t>();
    const auto* scales_ptr =
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>());
    const auto* levels_ptr =
        reinterpret_cast<const __half*>(levels.data_ptr<at::Half>());
    const auto* bias_ptr = bias.has_value()
        ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
        : nullptr;
    auto* output_ptr =
        reinterpret_cast<__half*>(output.data_ptr<at::Half>());
    const cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(input.get_device());

    if (rows <= kWmmaM) {
        if (rows == 1) {
            linear_legacy_w4_fp16_gemv_kernel
                <<<out_features, 256, 0, stream>>>(
                    input_ptr,
                    packed_ptr,
                    scales_ptr,
                    levels_ptr,
                    bias_ptr,
                    output_ptr,
                    out_features,
                    in_features,
                    bias.has_value());
        } else {
            launch_fused_linear<1>(
                input_ptr,
                packed_ptr,
                scales_ptr,
                levels_ptr,
                bias_ptr,
                output_ptr,
                rows,
                out_features,
                in_features,
                bias.has_value(),
                stream);
        }
    } else {
        launch_fused_linear<4>(
            input_ptr,
            packed_ptr,
            scales_ptr,
            levels_ptr,
            bias_ptr,
            output_ptr,
            rows,
            out_features,
            in_features,
            bias.has_value(),
            stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
