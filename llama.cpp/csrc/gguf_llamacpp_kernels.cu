#include "gpu_compat.h"
#if !defined(GGML_USE_HIP)
#include "short_batch_mma.h"
#endif
#include "gguf_llamacpp_ops.h"

#ifdef small
#undef small
#endif
#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdarg>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "_vendor/llama.cpp/ggml/src/ggml-cuda/common.cuh"
#include "_vendor/llama.cpp/ggml/src/ggml-cuda/convert.cuh"
#include "_vendor/llama.cpp/ggml/src/ggml-cuda/dequantize.cuh"
#include "_vendor/llama.cpp/ggml/src/ggml-cuda/mmq.cuh"
#include "_vendor/llama.cpp/ggml/src/ggml-cuda/mmvq.cuh"
#include "_vendor/llama.cpp/ggml/src/ggml-cuda/quantize.cuh"
#include "quantize_mmq_typed.cuh"
#if !defined(GGML_USE_HIP)
#include "mmq_chunked.cuh"
void gguf_cuda_mul_mat_q_bf16_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);   // mmq_typed.cu
#endif

namespace {

size_t g_runtime_buffer_sizes[GGML_CUDA_MAX_DEVICES] = {};

size_t gguf_type_size_local(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return sizeof(float);
        case GGML_TYPE_F16:
            return sizeof(ggml_fp16_t);
        case GGML_TYPE_BF16:
            return sizeof(ggml_bf16_t);
        case GGML_TYPE_Q4_0:
            return sizeof(block_q4_0);
        case GGML_TYPE_Q4_1:
            return sizeof(block_q4_1);
        case GGML_TYPE_Q5_0:
            return sizeof(block_q5_0);
        case GGML_TYPE_Q5_1:
            return sizeof(block_q5_1);
        case GGML_TYPE_Q8_0:
            return sizeof(block_q8_0);
        case GGML_TYPE_Q2_K:
            return sizeof(block_q2_K);
        case GGML_TYPE_Q3_K:
            return sizeof(block_q3_K);
        case GGML_TYPE_Q4_K:
            return sizeof(block_q4_K);
        case GGML_TYPE_Q5_K:
            return sizeof(block_q5_K);
        case GGML_TYPE_Q6_K:
            return sizeof(block_q6_K);
        case GGML_TYPE_IQ2_XXS:
            return sizeof(block_iq2_xxs);
        case GGML_TYPE_IQ2_XS:
            return sizeof(block_iq2_xs);
        case GGML_TYPE_IQ3_XXS:
            return sizeof(block_iq3_xxs);
        case GGML_TYPE_IQ1_S:
            return sizeof(block_iq1_s);
        case GGML_TYPE_IQ4_NL:
            return sizeof(block_iq4_nl);
        case GGML_TYPE_IQ3_S:
            return sizeof(block_iq3_s);
        case GGML_TYPE_IQ2_S:
            return sizeof(block_iq2_s);
        case GGML_TYPE_IQ4_XS:
            return sizeof(block_iq4_xs);
        case GGML_TYPE_Q8_1:
            return sizeof(block_q8_1);
        case GGML_TYPE_PTQ1_0:
            return sizeof(block_ptq1_0);
        default:
            throw std::runtime_error("Unsupported ggml type in local size helper");
    }
}

int64_t gguf_blck_size_local(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return 1;
        case GGML_TYPE_Q4_0:
            return QK4_0;
        case GGML_TYPE_Q4_1:
            return QK4_1;
        case GGML_TYPE_Q5_0:
            return QK5_0;
        case GGML_TYPE_Q5_1:
            return QK5_1;
        case GGML_TYPE_Q8_0:
            return QK8_0;
        case GGML_TYPE_IQ4_NL:
            return QK4_NL;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
            return QK_K;
        case GGML_TYPE_Q8_1:
            return QK8_1;
        case GGML_TYPE_PTQ1_0:
            return QK_PTQ1_0;
        default:
            throw std::runtime_error("Unsupported ggml type in local block-size helper");
    }
}

struct gguf_cuda_pool_simple : public ggml_cuda_pool {
    static constexpr size_t max_stream_k_tile_bytes = 256 * 128 * sizeof(float);

    int device;
    at::Tensor buffer;
    size_t capacity = 0;
    bool active = false;

    explicit gguf_cuda_pool_simple(int device_id) : device(device_id) {
    }

    cudaStream_t reserve(size_t size) {
        ggml_cuda_set_device(device);
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
        TORCH_CHECK(!active, "GGUF CUDA scratch arena does not support overlapping allocations");
        if (size > capacity) {
            TORCH_CHECK(capture_status == cudaStreamCaptureStatusNone,
                "GGUF CUDA Stream-K scratch arena was not prepared before CUDA graph capture (required ", size,
                " bytes, available ", capacity, " bytes)");
            int multiprocessor_count = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessor_count, cudaDevAttrMultiProcessorCount, device));
            const size_t device_max_size = static_cast<size_t>(multiprocessor_count) * max_stream_k_tile_bytes;
            const size_t reserve_size = std::max<size_t>({size, device_max_size, g_runtime_buffer_sizes[device]});
            buffer = at::empty({static_cast<int64_t>(reserve_size)}, at::TensorOptions().device(at::Device(at::kCUDA, device)).dtype(at::kByte));
            capacity = reserve_size;
        }
        return stream;
    }

    void * alloc(size_t size, size_t * actual_size) override {
        const cudaStream_t stream = reserve(size);
        void * ptr = buffer.data_ptr();
        CUDA_CHECK(cudaMemsetAsync(ptr, 0, size, stream));
        active = true;
        if (actual_size != nullptr) {
            *actual_size = size;
        }
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        GGML_UNUSED(ptr);
        GGML_UNUSED(size);
        active = false;
    }
};

std::mutex g_cuda_info_mutex;
std::unique_ptr<ggml_cuda_device_info> g_cuda_info;
std::mutex g_backend_ctx_mutex;
std::unique_ptr<ggml_backend_cuda_context> g_backend_contexts[GGML_CUDA_MAX_DEVICES];

std::string format_message(const char * fmt, va_list args) {
    char buffer[4096];
    vsnprintf(buffer, sizeof(buffer), fmt, args);
    return std::string(buffer);
}

at::ScalarType scalar_type_from_name(const std::string & name) {
    if (name == "float16" || name == "half") {
        return at::kHalf;
    }
    if (name == "bfloat16") {
        return at::kBFloat16;
    }
    if (name == "float32" || name == "float") {
        return at::kFloat;
    }
    throw std::runtime_error("Unsupported GGUF CUDA output dtype: " + name);
}

ggml_backend_cuda_context & get_backend_ctx(int device, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_backend_ctx_mutex);
    auto & holder = g_backend_contexts[device];
    if (holder == nullptr) {
        holder = std::make_unique<ggml_backend_cuda_context>(device);
    }
    holder->curr_stream_no = 0;
    holder->streams[device][0] = stream;
    return *holder;
}

ggml_type ggml_type_from_qtype_name(const std::string & qtype_name) {
    if (qtype_name == "PTQ1_0") { return GGML_TYPE_PTQ1_0; }
    if (qtype_name == "Q4_0") {
        return GGML_TYPE_Q4_0;
    }
    if (qtype_name == "Q4_1") {
        return GGML_TYPE_Q4_1;
    }
    if (qtype_name == "Q5_0") {
        return GGML_TYPE_Q5_0;
    }
    if (qtype_name == "Q5_1") {
        return GGML_TYPE_Q5_1;
    }
    if (qtype_name == "Q8_0") {
        return GGML_TYPE_Q8_0;
    }
    if (qtype_name == "Q2_K") {
        return GGML_TYPE_Q2_K;
    }
    if (qtype_name == "Q3_K") {
        return GGML_TYPE_Q3_K;
    }
    if (qtype_name == "Q4_K") {
        return GGML_TYPE_Q4_K;
    }
    if (qtype_name == "Q5_K") {
        return GGML_TYPE_Q5_K;
    }
    if (qtype_name == "Q6_K") {
        return GGML_TYPE_Q6_K;
    }
    if (qtype_name == "IQ2_XXS") {
        return GGML_TYPE_IQ2_XXS;
    }
    if (qtype_name == "IQ2_XS") {
        return GGML_TYPE_IQ2_XS;
    }
    if (qtype_name == "IQ3_XXS") {
        return GGML_TYPE_IQ3_XXS;
    }
    if (qtype_name == "IQ1_S") {
        return GGML_TYPE_IQ1_S;
    }
    if (qtype_name == "IQ4_NL") {
        return GGML_TYPE_IQ4_NL;
    }
    if (qtype_name == "IQ3_S") {
        return GGML_TYPE_IQ3_S;
    }
    if (qtype_name == "IQ2_S") {
        return GGML_TYPE_IQ2_S;
    }
    if (qtype_name == "IQ4_XS") {
        return GGML_TYPE_IQ4_XS;
    }
    if (qtype_name == "F16") {
        return GGML_TYPE_F16;
    }
    if (qtype_name == "BF16") {
        return GGML_TYPE_BF16;
    }
    if (qtype_name == "F32") {
        return GGML_TYPE_F32;
    }
    throw std::runtime_error("Unsupported GGUF CUDA qtype: " + qtype_name);
}

ggml_type ggml_type_from_scalar_type(at::ScalarType scalar_type) {
    switch (scalar_type) {
        case at::kFloat:
            return GGML_TYPE_F32;
        case at::kHalf:
            return GGML_TYPE_F16;
        case at::kBFloat16:
            return GGML_TYPE_BF16;
        default:
            throw std::runtime_error("Unsupported scalar dtype for GGUF CUDA conversion");
    }
}

void check_cuda_tensor(const at::Tensor & tensor, const char * name) {
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(tensor.is_cuda(), name, " must be on CUDA");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

ggml_tensor make_quantized_src0(const at::Tensor & raw_weight, ggml_type type, int64_t rows, int64_t cols) {
    ggml_tensor tensor = {};
    tensor.type = type;
    tensor.buffer = nullptr;
    tensor.ne[0] = cols;
    tensor.ne[1] = rows;
    tensor.ne[2] = 1;
    tensor.ne[3] = 1;
    tensor.nb[0] = ggml_type_size(type);
    tensor.nb[1] = ggml_row_size(type, cols);
    tensor.nb[2] = tensor.nb[1] * rows;
    tensor.nb[3] = tensor.nb[2];
    tensor.data = raw_weight.data_ptr();
    return tensor;
}

bool gguf_cuda_should_use_mmq_local(ggml_type type, int cc, int64_t batch_rows) {
    if (type == GGML_TYPE_PTQ1_0) { return turing_mma_available(cc); }
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            break;
        default:
            return false;
    }
    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        return false;
    }
#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || batch_rows < MMQ_DP4A_MAX_BATCH_SIZE;
    }
    if (turing_mma_available(cc)) {
        return true;
    }
    if (amd_mfma_available(cc)) {
        if (GGML_CUDA_CC_IS_CDNA3(cc) || batch_rows <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (batch_rows <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }
    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return batch_rows <= 128;
                case GGML_TYPE_Q6_K:
                    return batch_rows <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || batch_rows <= 128;
                default:
                    return true;
            }
        }
        return true;
    }
    return (!GGML_CUDA_CC_IS_CDNA(cc)) || batch_rows < MMQ_DP4A_MAX_BATCH_SIZE;
}

at::Tensor convert_contiguous_cuda(const void * src, ggml_type src_type, at::ScalarType dst_type, int64_t ne, const at::TensorOptions & options, cudaStream_t stream) {
    at::Tensor dst = at::empty({ne}, options.dtype(dst_type));
    if (src_type == ggml_type_from_scalar_type(dst_type)) {
        const size_t itemsize = dst.element_size();
        CUDA_CHECK(cudaMemcpyAsync(dst.data_ptr(), src, static_cast<size_t>(ne) * itemsize, cudaMemcpyDeviceToDevice, stream));
        return dst;
    }
    if (dst_type == at::kFloat) {
        const to_fp32_cuda_t convert = ggml_get_to_fp32_cuda(src_type);
        TORCH_CHECK(convert != nullptr, "Missing fp32 converter for GGUF CUDA source type");
        convert(src, dst.data_ptr<float>(), ne, stream);
        return dst;
    }
    if (dst_type == at::kHalf) {
        const to_fp16_cuda_t convert = ggml_get_to_fp16_cuda(src_type);
        TORCH_CHECK(convert != nullptr, "Missing fp16 converter for GGUF CUDA source type");
        convert(src, reinterpret_cast<half *>(dst.data_ptr<at::Half>()), ne, stream);
        return dst;
    }
    if (dst_type == at::kBFloat16) {
        const to_bf16_cuda_t convert = ggml_get_to_bf16_cuda(src_type);
        TORCH_CHECK(convert != nullptr, "Missing bf16 converter for GGUF CUDA source type");
        convert(src, reinterpret_cast<nv_bfloat16 *>(dst.data_ptr<at::BFloat16>()), ne, stream);
        return dst;
    }
    TORCH_CHECK(false, "Unsupported GGUF CUDA destination dtype");
}

at::Tensor cast_tensor_cuda(const at::Tensor & input, at::ScalarType dst_type, cudaStream_t stream) {
    at::Tensor src = input.is_contiguous() ? input : input.contiguous();
    if (src.scalar_type() == dst_type) {
        return src;
    }
    switch (src.scalar_type()) {
        case at::kFloat:
        case at::kHalf:
        case at::kBFloat16:
            return convert_contiguous_cuda(src.data_ptr(), ggml_type_from_scalar_type(src.scalar_type()), dst_type, src.numel(), src.options(), stream).reshape(src.sizes());
        default:
            return src.to(dst_type);
    }
}

std::string normalize_linear_mode(const std::string & linear_mode_name) {
    if (linear_mode_name == "mmq" || linear_mode_name == "legacy" || linear_mode_name == "v3" || linear_mode_name == "mmq_v3" || linear_mode_name == "v4_mmq") {
        return "mmq";
    }
    if (linear_mode_name == "cublas" || linear_mode_name == "dequant" || linear_mode_name == "v4_cublas") {
        return "cublas";
    }
    return "auto";
}

void maybe_cast_bias_inplace(at::Tensor & output, const c10::optional<at::Tensor> & bias) {
    if (!bias.has_value() || !bias->defined()) {
        return;
    }
    at::Tensor bias_tensor = *bias;
    if (bias_tensor.device() != output.device() || bias_tensor.scalar_type() != output.scalar_type()) {
        bias_tensor = bias_tensor.to(output.device(), output.scalar_type());
    }
    output.add_(bias_tensor);
}

template <typename dst_t>
__global__ void gguf_dequantize_rows_q4_k_kernel(
    const block_q4_K * __restrict__ weight,
    const int32_t * __restrict__ rows,
    float * __restrict__ output,
    const int64_t num_rows,
    const int64_t row_stride,
    const int64_t num_embeddings) {
    const int row_index = blockIdx.x;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (row_index >= num_rows || col >= row_stride) {
        return;
    }

    const int32_t lookup = rows[row_index];
    if (lookup < 0 || lookup >= num_embeddings) {
        output[row_index * row_stride + col] = 0.0f;
        return;
    }

    const block_q4_K * row_ptr = weight + (static_cast<int64_t>(lookup) * row_stride) / QK_K;
    const int block_index = col / QK_K;
    const int offset = col % QK_K;
    const block_q4_K & block = row_ptr[block_index];

    const float d = __half2float(block.data.d);
    const float dmin = __half2float(block.data.dmin);

    const int scale_index = offset / 32;
    uint8_t sc;
    uint8_t m;
    if (scale_index < 4) {
        sc = block.scales[scale_index] & 63;
        m = block.scales[scale_index + 4] & 63;
    } else {
        sc = (block.scales[scale_index + 4] & 0xF) | ((block.scales[scale_index - 4] >> 6) << 4);
        m = (block.scales[scale_index + 4] >> 4) | ((block.scales[scale_index] >> 6) << 4);
    }

    const int q_pair = offset / 64;
    const int q_byte = q_pair * 32 + (offset % 32);
    const uint8_t packed = block.qs[q_byte];
    const int q = (offset & 32) ? (packed >> 4) : (packed & 0xF);
    output[row_index * row_stride + col] = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(m);
}

__global__ void gguf_dequantize_rows_q6_k_kernel(
    const block_q6_K * __restrict__ weight,
    const int32_t * __restrict__ rows,
    float * __restrict__ output,
    const int64_t num_rows,
    const int64_t row_stride,
    const int64_t num_embeddings) {
    const int row_index = blockIdx.x;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (row_index >= num_rows || col >= row_stride) {
        return;
    }

    const int32_t lookup = rows[row_index];
    if (lookup < 0 || lookup >= num_embeddings) {
        output[row_index * row_stride + col] = 0.0f;
        return;
    }

    const block_q6_K * row_ptr = weight + (static_cast<int64_t>(lookup) * row_stride) / QK_K;
    const int block_index = col / QK_K;
    const int offset = col % QK_K;
    const block_q6_K & block = row_ptr[block_index];

    const float d = __half2float(block.d);
    const int chunk128 = offset / 128;
    const int chunk_offset = offset % 128;
    const int group = chunk_offset / 32;
    const int l = chunk_offset % 32;
    const int is = l / 16;
    const int scale_index = chunk128 * 8 + is + 2 * group;
    const int8_t scale = block.scales[scale_index];

    const uint8_t high = block.qh[chunk128 * 32 + l];
    const int ql_base = chunk128 * 64 + ((group & 1) ? 32 : 0) + l;
    const uint8_t packed = block.ql[ql_base];
    const int shift = (group >= 2) ? 4 : 0;
    const int low = (packed >> shift) & 0xF;
    const int high2 = (high >> (2 * group)) & 0x3;
    const int q = (low | (high2 << 4)) - 32;
    output[row_index * row_stride + col] = d * static_cast<float>(scale) * static_cast<float>(q);
}

void gguf_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_PTQ1_0:
            mul_mat_q_case<GGML_TYPE_PTQ1_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("Unsupported GGUF CUDA qtype in mmq switch");
    }
}

template <typename src_t, mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_q8_1_typed(
        const src_t * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2) {
    quantize_mmq_q8_1_block<src_t, ds_layout>(blockIdx, gridDim, threadIdx, blockDim,
        x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
}

template <typename src_t>
void quantize_mmq_q8_1_typed_cuda(
        const src_t * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % (4 * QK8_1) == 0);

    const int64_t block_num_y = (ne0 + 4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2 * ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1_typed<src_t, MMQ_Q8_1_DS_LAYOUT_D4><<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1_typed<src_t, MMQ_Q8_1_DS_LAYOUT_DS4><<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1_typed<src_t, MMQ_Q8_1_DS_LAYOUT_D2S6><<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

// Match llama.cpp's Q8_1 quantization arithmetic, loading the original dtype
// directly instead of materializing an FP32 activation matrix first.
template <typename src_t, bool SILU_MUL = false>
__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_mmvq_q8_1_typed(const src_t * x, block_q8_1 * y, int64_t cols, int64_t padded_cols) {
    ggml_cuda_pdl_lc();
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= padded_cols) {
        return;
    }
    const int64_t index = static_cast<int64_t>(blockIdx.y) * padded_cols + col;
    const int64_t ib = index / QK8_1;
    const int iqs = index % QK8_1;
    ggml_cuda_pdl_sync();
    float xi = 0.0f;
    if (col < cols) {
        if constexpr (SILU_MUL) {
            const int64_t source = static_cast<int64_t>(blockIdx.y) * (2 * cols) + col;
            const float gate = ggml_cuda_cast<float>(x[source]);
            const float value = ggml_cuda_cast<float>(x[source + cols]);
            // Match SiluAndMul: round SiLU, then round its product before Q8.
            const float activated = ggml_cuda_cast<float>(ggml_cuda_cast<src_t>(__fdiv_rn(gate, 1.0f + expf(-gate))));
            xi = ggml_cuda_cast<float>(ggml_cuda_cast<src_t>(activated * value));
        } else {
            xi = ggml_cuda_cast<float>(x[static_cast<int64_t>(blockIdx.y) * cols + col]);
        }
    }
    const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
    const float sum = warp_reduce_sum<QK8_1>(xi);
    const float d = amax / 127.0f;
    y[ib].qs[iqs] = amax == 0.0f ? 0 : roundf(xi / d);
    if (iqs == 0) {
        y[ib].ds = make_half2(d, sum);
    }
}

template <typename src_t>
void quantize_mmvq_q8_1_typed_cuda(const src_t * x, void * y, int64_t cols, int64_t padded_cols, int64_t rows, cudaStream_t stream, bool silu_mul = false) {
    const dim3 grid((padded_cols + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE, rows, 1);
    const ggml_cuda_kernel_launch_params launch(grid, dim3(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1), 0, stream);
    if (silu_mul) {
        ggml_cuda_kernel_launch(quantize_mmvq_q8_1_typed<src_t, true>, launch, x, static_cast<block_q8_1 *>(y), cols, padded_cols);
    } else {
        ggml_cuda_kernel_launch(quantize_mmvq_q8_1_typed<src_t>, launch, x, static_cast<block_q8_1 *>(y), cols, padded_cols);
    }
}

// Whether MMQ can write this output type itself: BF16 through the MMA-layout write-back of the stream-k kernels (mmq_typed.cu), so a
// prefill-sized linear has no FP32 product to convert. PTQ1_0 widths that are not a multiple of MMQ_ITER_K run bounded MMVQ batches.
bool gguf_cuda_mmq_typed_output(ggml_type type, int64_t in_features, int cc, at::ScalarType output_dtype) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(type, in_features, cc, output_dtype);
    return false;
#else
    if (output_dtype != at::kBFloat16 || (type == GGML_TYPE_PTQ1_0 && in_features % MMQ_ITER_K != 0)) {
        return false;
    }
    // the typed write-back follows the MMA data layout, which Turing and later use for every tile width the launch may select
    return ggml_cuda_mmq_get_config(type, 8, false, cc).type != GGML_TYPE_COUNT && turing_mma_available(cc);
#endif
}

// prequantized: the Q8_1 activations of input_2d (gguf_cuda_quantize_mmvq), shared by linears of one input; read by the MMVQ dispatch only (bit-identical to quantizing here).
at::Tensor run_linear_cuda(at::Tensor raw_weight, ggml_type type, std::vector<int64_t> tensor_shape, at::Tensor input_2d, at::ScalarType output_dtype = at::kFloat, bool silu_mul = false,
                           const at::Tensor * prequantized = nullptr) {
    const int64_t out_features = tensor_shape.at(0);
    const int64_t in_features = tensor_shape.at(1);
    TORCH_CHECK(input_2d.dim() == 2, "Expected 2D input matrix");
    TORCH_CHECK(input_2d.size(1) == in_features * (silu_mul ? 2 : 1), "Input width does not match GGUF tensor shape");

    at::Tensor input = input_2d.is_contiguous() ? input_2d : input_2d.contiguous();
    const int64_t batch_rows = input.size(0);
    at::Tensor output = at::empty({batch_rows, out_features}, input.options().dtype(output_dtype));
    ggml_tensor src0 = make_quantized_src0(raw_weight, type, out_features, in_features);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.device().index()).stream();
    ggml_backend_cuda_context & ctx = get_backend_ctx(input.device().index(), stream);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int64_t padded_row = GGML_PAD(in_features, MATRIX_ROW_PADDING);
#if !defined(GGML_USE_HIP)
    const int short_batch = type == GGML_TYPE_Q4_K ? kKindQ4K : type == GGML_TYPE_PTQ1_0 ? kKindPtq1 : -1;
    if (short_batch >= 0 && short_batch_mma_selected(cc, short_batch, batch_rows, out_features, in_features)) {
        // Short speculative batches: coalesced tile staging and INT8 tensor cores.
        short_batch_mma_linear(raw_weight, short_batch, out_features, in_features, input, silu_mul, output);
        return output;
    }
#endif
    // PTQ1 MMQ consumes two 128-value blocks per K iteration. Odd block
    // counts use bounded MMVQ batches, avoiding reads into the next row.
    const int64_t ptq_step = turing_mma_available(cc) ? 7 : 1;
    if (type == GGML_TYPE_PTQ1_0 && in_features % MMQ_ITER_K != 0 && batch_rows > ptq_step) {
        const int64_t step = ptq_step;
        for (int64_t start = 0; start < batch_rows; start += step) {
            const int64_t count = std::min<int64_t>(step, batch_rows - start);
            output.narrow(0, start, count).copy_(run_linear_cuda(raw_weight, type, tensor_shape, input.narrow(0, start, count), output_dtype, silu_mul));
        }
        return output;
    }
    if (ggml_cuda_should_use_mmvq(type, cc, batch_rows)) {
        // Decode and short speculative batches are matrix-vector workloads.
        // Use llama.cpp's portable, architecture-aware dispatch for these rows.
        const size_t q8_bytes = batch_rows * padded_row * sizeof(block_q8_1) / QK8_1;
        at::Tensor quantized_input;
        if (prequantized != nullptr) {
            TORCH_CHECK(!silu_mul && prequantized->scalar_type() == at::kByte && prequantized->device() == input.device() && prequantized->numel() == static_cast<int64_t>(q8_bytes),
                "The prequantized activations do not match the input");
            quantized_input = *prequantized;
        } else {
            quantized_input = at::empty({static_cast<int64_t>(q8_bytes)}, input.options().dtype(at::kByte));
            switch (input.scalar_type()) {
                case at::kFloat:
                    quantize_mmvq_q8_1_typed_cuda(input.data_ptr<float>(), quantized_input.data_ptr(), in_features, padded_row, batch_rows, stream, silu_mul);
                    break;
                case at::kHalf:
                    quantize_mmvq_q8_1_typed_cuda(reinterpret_cast<const half *>(input.data_ptr<at::Half>()), quantized_input.data_ptr(), in_features, padded_row, batch_rows, stream, silu_mul);
                    break;
                case at::kBFloat16:
                    quantize_mmvq_q8_1_typed_cuda(reinterpret_cast<const nv_bfloat16 *>(input.data_ptr<at::BFloat16>()), quantized_input.data_ptr(), in_features, padded_row, batch_rows, stream, silu_mul);
                    break;
                default:
                    TORCH_CHECK(false, "Unsupported GGUF CUDA input dtype for linear: ", input.scalar_type());
            }
        }
        if (output_dtype == at::kFloat) {
            // The prequantized MMVQ entry point uses only src1's shape, not its data.
            ggml_tensor src1 = make_quantized_src0(input, GGML_TYPE_F32, batch_rows, in_features);
            ggml_tensor dst = make_quantized_src0(output, GGML_TYPE_F32, batch_rows, out_features);
            ggml_cuda_op_mul_mat_vec_q(ctx, &src0, &src1, &dst, static_cast<const char *>(src0.data),
                nullptr, static_cast<const char *>(quantized_input.data_ptr()), output.data_ptr<float>(),
                0, out_features, batch_rows, padded_row, stream);
        } else {
            ggml_cuda_mmvq_typed(raw_weight.data_ptr(), type, quantized_input.data_ptr(), output.data_ptr(),
                output_dtype == at::kHalf ? GGML_TYPE_F16 : GGML_TYPE_BF16,
                in_features, out_features, batch_rows, padded_row, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return output;
    }
    const bool fallback = out_features % 128 != 0;
    TORCH_CHECK(!silu_mul, "Fused SiLU requires MMVQ dispatch");
    const bool typed = output_dtype != at::kFloat;   // BF16 written by the kernels (gguf_cuda_mmq_typed_output)
#if defined(GGML_USE_HIP)
    TORCH_CHECK(!typed, "16-bit MMQ output requires CUDA");
#else
    TORCH_CHECK(!typed || output_dtype == at::kBFloat16, "MMQ output must be FP32 or BF16");
#endif

    // The MMQ tile loader intentionally performs vectorized reads beyond the
    // logical final activation row. llama.cpp's CUDA pool supplies allocation
    // slack; an exact-sized torch allocation does not, so reserve one maximum
    // J tile explicitly.
    const size_t q8_bytes = static_cast<size_t>(batch_rows * padded_row) * sizeof(block_q8_1_mmq) / QK8_1_MMQ
        + static_cast<size_t>(ggml_cuda_mmq_get_J_max(type, fallback, cc, 128)) * sizeof(block_q8_1_mmq);
    at::Tensor quantized_input = at::empty({static_cast<int64_t>(q8_bytes)}, input.options().dtype(at::kByte));
    switch (input.scalar_type()) {
        case at::kFloat:
            quantize_mmq_q8_1_typed_cuda<float>(input.data_ptr<float>(), nullptr, quantized_input.data_ptr(), type, in_features, in_features, batch_rows * in_features, batch_rows * in_features, padded_row, batch_rows, 1, 1, stream);
            break;
        case at::kHalf:
            quantize_mmq_q8_1_typed_cuda<half>(reinterpret_cast<const half *>(input.data_ptr<at::Half>()), nullptr, quantized_input.data_ptr(), type, in_features, in_features, batch_rows * in_features, batch_rows * in_features, padded_row, batch_rows, 1, 1, stream);
            break;
        case at::kBFloat16:
            quantize_mmq_q8_1_typed_cuda<nv_bfloat16>(reinterpret_cast<const nv_bfloat16 *>(input.data_ptr<at::BFloat16>()), nullptr, quantized_input.data_ptr(), type, in_features, in_features, batch_rows * in_features, batch_rows * in_features, padded_row, batch_rows, 1, 1, stream);
            break;
        default:
            TORCH_CHECK(false, "Unsupported GGUF CUDA input dtype for linear: ", input.scalar_type());
    }
    CUDA_CHECK(cudaGetLastError());

    const int64_t s01 = src0.nb[1] / ggml_type_size(src0.type);
    const mmq_args args = {
        static_cast<const char *>(src0.data),
        src0.type,
        reinterpret_cast<const int *>(quantized_input.data_ptr()),
        nullptr,
        nullptr,
        typed ? nullptr : output.data_ptr<float>(),
        nullptr,
        in_features,
        out_features,
        batch_rows,
        s01,
        batch_rows,
        out_features,
        1,
        1,
        0,
        0,
        0,
        1,
        1,
        0,
        0,
        0,
        batch_rows,
        typed ? output.data_ptr() : nullptr,
    };
#if !defined(GGML_USE_HIP)
    if (typed) {
        gguf_cuda_mul_mat_q_bf16_switch_type(ctx, args, stream);
    } else
#endif
    {
        gguf_cuda_mul_mat_q_switch_type(ctx, args, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return output;
}

at::Tensor run_linear_cuda_cublas(const at::Tensor & raw_weight, ggml_type type, const std::vector<int64_t> & tensor_shape, const at::Tensor & input_2d, at::ScalarType output_dtype) {
    const int64_t out_features = tensor_shape.at(0);
    const int64_t in_features = tensor_shape.at(1);
    at::Tensor input = input_2d.is_contiguous() ? input_2d : input_2d.contiguous();
    const int64_t batch_rows = input.size(0);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.device().index()).stream();
    ggml_backend_cuda_context & ctx = get_backend_ctx(input.device().index(), stream);
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    if (fast_fp16_hardware_available(cc)) {
        at::Tensor weight_f16 = convert_contiguous_cuda(raw_weight.data_ptr(), type, at::kHalf, out_features * in_features, raw_weight.options(), stream).reshape({out_features, in_features});
        at::Tensor input_f16 = cast_tensor_cuda(input, at::kHalf, stream);
        at::Tensor output_f16 = at::empty({batch_rows, out_features}, input.options().dtype(at::kHalf));
        const half alpha = 1.0f;
        const half beta = 0.0f;
        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
        CUBLAS_CHECK(cublasGemmEx(
            ctx.cublas_handle(),
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            out_features,
            batch_rows,
            in_features,
            &alpha,
            weight_f16.data_ptr<at::Half>(),
            CUDA_R_16F,
            in_features,
            input_f16.data_ptr<at::Half>(),
            CUDA_R_16F,
            in_features,
            &beta,
            output_f16.data_ptr<at::Half>(),
            CUDA_R_16F,
            out_features,
            CUBLAS_COMPUTE_16F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (output_dtype == at::kHalf) {
            return output_f16;
        }
        if (output_dtype == at::kBFloat16 || output_dtype == at::kFloat) {
            return cast_tensor_cuda(output_f16, output_dtype, stream);
        }
        return output_f16.to(output_dtype);
    }

    at::Tensor weight_f32 = convert_contiguous_cuda(raw_weight.data_ptr(), type, at::kFloat, out_features * in_features, raw_weight.options(), stream).reshape({out_features, in_features});
    at::Tensor input_f32 = cast_tensor_cuda(input, at::kFloat, stream);
    at::Tensor output_f32 = at::empty({batch_rows, out_features}, input.options().dtype(at::kFloat));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    CUBLAS_CHECK(cublasSgemm(
        ctx.cublas_handle(),
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        out_features,
        batch_rows,
        in_features,
        &alpha,
        weight_f32.data_ptr<float>(),
        in_features,
        input_f32.data_ptr<float>(),
        in_features,
        &beta,
        output_f32.data_ptr<float>(),
        out_features));
    if (output_dtype == at::kFloat) {
        return output_f32;
    }
    return output_f32.to(output_dtype);
}

// Prism get-rows indexing and pair dequantization, adapted to the torch API.
static __global__ void gguf_dequantize_rows_ptq1_0_kernel(
        const block_ptq1_0 * weights, const int32_t * indices, float * output,
        int64_t columns, int64_t num_embeddings) {
    const int64_t lookup = indices[blockIdx.x];
    const int64_t col = 2 * (int64_t(blockIdx.y) * blockDim.x + threadIdx.x);
    if (col >= columns) { return; }
    float2 value = make_float2(0.0f, 0.0f);
    if (lookup >= 0 && lookup < num_embeddings) {
        dequantize_ptq1_0(weights + lookup * (columns / QK_PTQ1_0), col / QK_PTQ1_0, col % QK_PTQ1_0, value);
    }
    output[int64_t(blockIdx.x) * columns + col] = value.x;
    output[int64_t(blockIdx.x) * columns + col + 1] = value.y;
}

at::Tensor run_embedding_cuda(at::Tensor raw_weight, ggml_type type, std::vector<int64_t> tensor_shape, at::Tensor indices) {
    const int64_t num_embeddings = tensor_shape.at(0);
    const int64_t embedding_dim = tensor_shape.at(1);
    at::Tensor flat_indices = indices.reshape({-1});
    if (flat_indices.scalar_type() != at::kInt) {
        flat_indices = flat_indices.to(at::kInt);
    }
    if (!flat_indices.is_contiguous()) {
        flat_indices = flat_indices.contiguous();
    }

    at::Tensor output = at::empty({flat_indices.numel(), embedding_dim}, raw_weight.options().dtype(at::kFloat));
    const dim3 block(256);
    const dim3 grid(flat_indices.numel(), (embedding_dim + block.x - 1) / block.x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(raw_weight.device().index()).stream();

    if (type == GGML_TYPE_PTQ1_0) {
        if (flat_indices.numel() == 0) { return output; }
        const dim3 ptq_grid(flat_indices.numel(), (embedding_dim + 2 * block.x - 1) / (2 * block.x));
        gguf_dequantize_rows_ptq1_0_kernel<<<ptq_grid, block, 0, stream>>>(
            reinterpret_cast<const block_ptq1_0 *>(raw_weight.data_ptr()), flat_indices.data_ptr<int32_t>(),
            output.data_ptr<float>(), embedding_dim, num_embeddings);
    } else if (type == GGML_TYPE_Q4_K) {
        gguf_dequantize_rows_q4_k_kernel<float><<<grid, block, 0, stream>>>(
            reinterpret_cast<const block_q4_K *>(raw_weight.data_ptr()),
            flat_indices.data_ptr<int32_t>(),
            output.data_ptr<float>(),
            flat_indices.numel(),
            embedding_dim,
            num_embeddings);
    } else if (type == GGML_TYPE_Q6_K) {
        gguf_dequantize_rows_q6_k_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const block_q6_K *>(raw_weight.data_ptr()),
            flat_indices.data_ptr<int32_t>(),
            output.data_ptr<float>(),
            flat_indices.numel(),
            embedding_dim,
            num_embeddings);
    } else {
        GGML_ABORT("Unsupported GGUF CUDA qtype in embedding kernel");
    }
    CUDA_CHECK(cudaGetLastError());
    return output;
}

#if !defined(GGML_USE_HIP)
// Launch of the cooperative row loop for one kernel and device. Only structural limits decide: tensor-core MMQ data layout, cooperative
// launch, shared memory and occupancy. Whether it beats the sliced path on a given GPU is measured by the caller.
struct linear_chunked_plan {
    bool checked   = false;
    bool supported = false;
    int grid       = 0;
    int threads    = 0;
    size_t shared  = 0;
};

template <ggml_type type, typename scalar_t, bool biased>
const linear_chunked_plan & plan_linear_chunked(const int device) {
    static std::mutex mutex;
    static linear_chunked_plan plans[GGML_CUDA_MAX_DEVICES];
    std::lock_guard<std::mutex> lock(mutex);
    linear_chunked_plan & plan = plans[device];
    if (plan.checked) {
        return plan;
    }
    plan.checked = true;
    const auto & info = ggml_cuda_info().devices[device];
    const auto config = ggml_cuda_mmq_get_config(type, 128, false, info.cc);
    int cooperative = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
    if (config.type == GGML_TYPE_COUNT || !config.use_mma_data_layout(info.cc) || !cooperative ||
            mmq_get_q8_1_ds_layout(type) != mmq_chunked_ds_layout(type)) {
        return plan;
    }
    const auto kernel = mmq_chunked<type, scalar_t, biased>;
    cudaFuncAttributes attributes;
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    const size_t shared = mmq_get_nbytes_shared(config, info.cc);
    if (shared + attributes.sharedSizeBytes > info.smpbo) {
        return plan;
    }
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    int occupancy = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel, config.nthreads, shared));
    if (occupancy < 1) {
        return plan;
    }
    plan.supported = true;
    plan.grid      = info.nsm * occupancy;
    plan.threads   = config.nthreads;
    plan.shared    = shared;
    return plan;
}

struct linear_chunked_call {
    const at::Tensor * weight;   // nullptr: eligibility query only
    const at::Tensor * input;
    const at::Tensor * bias;
    int64_t rows, k, n, scratch_bytes;
    int device;
};

template <ggml_type type, typename scalar_t, bool biased>
c10::optional<at::Tensor> run_linear_chunked(const linear_chunked_call & call) {
    const auto config = ggml_cuda_mmq_get_config(type, 128, false, ggml_cuda_info().devices[call.device].cc);
    const linear_chunked_plan & plan = plan_linear_chunked<type, scalar_t, biased>(call.device);
    if (!plan.supported || call.n % config.I || call.k % config.K_vram) {
        return c10::nullopt;
    }
    if (call.weight == nullptr) {
        return at::Tensor();
    }
    // The Q8 ring, padding blocks included, stays within scratch_bytes: chunks of whole row tiles, no larger than the call.
    const int padded = GGML_PAD(int(call.k), MATRIX_ROW_PADDING);
    const int64_t row_bytes = int64_t(padded) / (4*QK8_1) * int64_t(sizeof(block_q8_1_mmq));
    const int64_t slot_rows = (call.scratch_bytes / mmq_pipe_slots - 4*QK8_1 * int64_t(sizeof(block_q8_1_mmq))) / row_bytes / 128 * 128;
    int step = int(std::min<int64_t>(GGML_PAD(call.rows, 128), std::max<int64_t>(128, slot_rows)));
    const int64_t items = ((call.rows + step - 1) / step + 1) * (step / 128) * ((padded + 4*config.nthreads - 1) / (4*config.nthreads) + call.n / config.I);
    if (items >= INT_MAX) {
        return c10::nullopt;
    }
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(call.device).stream();
    auto & pool = static_cast<gguf_cuda_pool_simple &>(get_backend_ctx(call.device, stream).pool(call.device));
    pool.reserve(mmq_pipe_sync_words * sizeof(unsigned int));
    unsigned int * sync = static_cast<unsigned int *>(pool.buffer.data_ptr());
    CUDA_CHECK(cudaMemsetAsync(sync, 0, mmq_pipe_sync_words * sizeof(unsigned int), stream));
    // Output first, as the sliced path allocates it: graph pools can reuse its chunks before placing the short-lived Q8 ring.
    at::Tensor output = at::empty({call.rows, call.n}, call.input->options());
    at::Tensor q8_ring = at::empty({mmq_pipe_slots * mmq_pipe_slot_ints(step, padded) * int64_t(sizeof(int))}, call.input->options().dtype(at::kByte));
    const char * w = static_cast<const char *>(call.weight->data_ptr());
    const scalar_t * x = static_cast<const scalar_t *>(call.input->data_ptr());
    scalar_t * y = static_cast<scalar_t *>(output.data_ptr());
    const scalar_t * b = biased ? static_cast<const scalar_t *>(call.bias->data_ptr()) : nullptr;
    int * q8 = static_cast<int *>(q8_ring.data_ptr());
    int rows = int(call.rows), k = int(call.k), n = int(call.n);
    void * args[] = {&w, &x, &y, &b, &q8, &sync, &rows, &k, &n, &step};
    CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(mmq_chunked<type, scalar_t, biased>), dim3(plan.grid), dim3(32, plan.threads/32), args, plan.shared, stream));
    return output;
}

template <ggml_type type>
c10::optional<at::Tensor> run_linear_chunked_variant(const linear_chunked_call & call, const at::ScalarType dtype, const bool biased) {
    if (dtype == at::kHalf) {
        return biased ? run_linear_chunked<type, half, true>(call) : run_linear_chunked<type, half, false>(call);
    }
    return biased ? run_linear_chunked<type, nv_bfloat16, true>(call) : run_linear_chunked<type, nv_bfloat16, false>(call);
}

// Matrices, output types and sizes the row loop takes (16-bit input = output type, 32-bit offsets); nullopt otherwise.
c10::optional<at::Tensor> linear_chunked_dispatch(const ggml_type type, const at::ScalarType dtype, const bool biased, const linear_chunked_call & call) {
    if ((dtype != at::kHalf && dtype != at::kBFloat16) || call.rows < 1 || call.rows > INT_MAX || call.n > INT_MAX || call.k > INT_MAX ||
            call.k % ggml_blck_size(type) || call.n * (call.k / ggml_blck_size(type)) > INT_MAX) {
        return c10::nullopt;
    }
    switch (type) {
        case GGML_TYPE_Q4_K: return run_linear_chunked_variant<GGML_TYPE_Q4_K>(call, dtype, biased);
        case GGML_TYPE_Q5_K: return run_linear_chunked_variant<GGML_TYPE_Q5_K>(call, dtype, biased);
        case GGML_TYPE_Q6_K: return run_linear_chunked_variant<GGML_TYPE_Q6_K>(call, dtype, biased);
        case GGML_TYPE_Q8_0: return run_linear_chunked_variant<GGML_TYPE_Q8_0>(call, dtype, biased);
        default: return c10::nullopt;
    }
}
#endif

} // namespace

extern "C" GGML_API ggml_abort_callback_t ggml_set_abort_callback(ggml_abort_callback_t callback) {
    GGML_UNUSED(callback);
    return nullptr;
}

extern "C" GGML_API size_t ggml_type_size(enum ggml_type type) {
    return gguf_type_size_local(type);
}

extern "C" GGML_API int64_t ggml_blck_size(enum ggml_type type) {
    return gguf_blck_size_local(type);
}

extern "C" GGML_API bool ggml_is_quantized(enum ggml_type type) {
    return gguf_blck_size_local(type) > 1;
}

extern "C" GGML_API bool ggml_is_contiguous(const struct ggml_tensor * tensor) {
    size_t next_nb = ggml_type_size(tensor->type);
    if (tensor->ne[0] != ggml_blck_size(tensor->type) && tensor->nb[0] != next_nb) {
        return false;
    }
    next_nb *= tensor->ne[0] / ggml_blck_size(tensor->type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] != 1 && tensor->nb[i] != next_nb) {
            return false;
        }
        next_nb *= tensor->ne[i];
    }
    return true;
}

extern "C" GGML_API size_t ggml_nbytes(const struct ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return 0;
        }
    }

    const size_t blck_size = ggml_blck_size(tensor->type);
    size_t nbytes = 0;
    if (blck_size == 1) {
        nbytes = ggml_type_size(tensor->type);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            nbytes += (tensor->ne[i] - 1) * tensor->nb[i];
        }
        return nbytes;
    }

    nbytes = tensor->ne[0] * tensor->nb[0] / blck_size;
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        nbytes += (tensor->ne[i] - 1) * tensor->nb[i];
    }
    return nbytes;
}

extern "C" GGML_API int64_t ggml_nelements(const struct ggml_tensor * tensor) {
    int64_t count = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return 0;
        }
        count *= tensor->ne[i];
    }
    return count;
}

extern "C" GGML_API size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    const int64_t blck = gguf_blck_size_local(type);
    GGML_ASSERT(ne % blck == 0);
    return gguf_type_size_local(type) * ne / blck;
}

extern "C" GGML_API bool ggml_is_contiguously_allocated(const struct ggml_tensor * tensor) {
    return ggml_nbytes(tensor) == ggml_nelements(tensor) * ggml_type_size(tensor->type) / ggml_blck_size(tensor->type);
}

extern "C" GGML_API bool ggml_are_same_stride(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t0->nb[i] != t1->nb[i]) {
            return false;
        }
    }
    return true;
}

extern "C" GGML_API size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    GGML_UNUSED(buffer);
    return ggml_nbytes(tensor);
}

extern "C" GGML_API enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return GGML_BACKEND_BUFFER_USAGE_ANY;
}

extern "C" GGML_API void ggml_log_callback_default(enum ggml_log_level level, const char * text, void * user_data) {
    GGML_UNUSED(level);
    GGML_UNUSED(user_data);
    if (text != nullptr) {
        fputs(text, stderr);
    }
}

extern "C" GGML_API void ggml_log_internal(enum ggml_log_level level, const char * format, ...) {
    GGML_UNUSED(level);
    va_list args;
    va_start(args, format);
    std::string message = format_message(format, args);
    va_end(args);
    fputs(message.c_str(), stderr);
}

extern "C" GGML_API void ggml_abort(const char * file, int line, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::string message = format_message(fmt, args);
    va_end(args);
    throw std::runtime_error(std::string("ggml abort at ") + file + ":" + std::to_string(line) + ": " + message);
}

[[noreturn]] void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    throw std::runtime_error(
        std::string("llama.cpp CUDA error: ") + msg + " | stmt=" + stmt + " | func=" + func + " | file=" + file + ":" + std::to_string(line));
}

void ggml_cuda_set_device(int device) {
    int current_device = -1;
    CUDA_CHECK(cudaGetDevice(&current_device));
    if (current_device != device) {
        CUDA_CHECK(cudaSetDevice(device));
    }
}

int ggml_cuda_get_device() {
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    return device;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    std::lock_guard<std::mutex> lock(g_cuda_info_mutex);
    if (g_cuda_info != nullptr) {
        return *g_cuda_info;
    }

    auto info = std::make_unique<ggml_cuda_device_info>();
    CUDA_CHECK(cudaGetDeviceCount(&info->device_count));
    int64_t total_vram = 0;
    for (int id = 0; id < info->device_count; ++id) {
        cudaDeviceProp prop = {};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        info->default_tensor_split[id] = total_vram;
        total_vram += prop.totalGlobalMem;
#ifdef GGML_USE_HIP
        // GGML dispatch uses its AMD architecture namespace, not CUDA major/minor.
        info->devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + int(std::strtoul(prop.gcnArchName + 3, nullptr, 16));
#else
        info->devices[id].cc = 100 * prop.major + 10 * prop.minor;
#endif
        info->devices[id].nsm = prop.multiProcessorCount;
        info->devices[id].smpb = prop.sharedMemPerBlock;
#ifdef GGML_USE_HIP
        info->devices[id].smpbo = prop.sharedMemPerBlock;
#else
        info->devices[id].smpbo = prop.sharedMemPerBlockOptin;
#endif
        info->devices[id].integrated = false;
        info->devices[id].vmm = false;
        info->devices[id].vmm_granularity = 0;
        info->devices[id].total_vram = prop.totalGlobalMem;
        info->devices[id].warp_size = prop.warpSize;
        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, id));
        info->devices[id].supports_cooperative_launch = !!supports_coop_launch;
    }
    if (total_vram > 0) {
        for (int id = 0; id < info->device_count; ++id) {
            info->default_tensor_split[id] /= total_vram;
        }
    }
    g_cuda_info = std::move(info);
    return *g_cuda_info;
}

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
        for (int stream = 0; stream < GGML_CUDA_MAX_STREAMS; ++stream) {
            if (cublas_handles[dev][stream] != nullptr) {
                cublasDestroy(cublas_handles[dev][stream]);
                cublas_handles[dev][stream] = nullptr;
            }
            if (cublas_workspaces[dev][stream] != nullptr) {
                cudaFree(cublas_workspaces[dev][stream]);
                cublas_workspaces[dev][stream] = nullptr;
            }
        }
    }
    if (copy_event != nullptr) {
        cudaEventDestroy(copy_event);
        copy_event = nullptr;
    }
}

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int device, int stream_no) {
    GGML_UNUSED(stream_no);
    return std::make_unique<gguf_cuda_pool_simple>(device);
}

template void mul_mat_q_case<GGML_TYPE_PTQ1_0>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q2_K>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q3_K>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q4_0>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q4_1>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q4_K>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q5_0>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q5_1>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q5_K>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q6_K>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q8_0>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ1_S>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ2_S>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ2_XS>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ3_S>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ4_NL>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ4_XS>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);

bool gguf_cuda_supports_linear_qtype_name(const std::string & qtype_name) {
    return qtype_name == "PTQ1_0" || qtype_name == "Q2_K" || qtype_name == "Q3_K" || qtype_name == "Q4_0" || qtype_name == "Q4_1" || qtype_name == "Q4_K" || qtype_name == "Q5_0" || qtype_name == "Q5_1" || qtype_name == "Q5_K" || qtype_name == "Q6_K" || qtype_name == "Q8_0" || qtype_name == "IQ1_S" || qtype_name == "IQ2_S" || qtype_name == "IQ2_XS" || qtype_name == "IQ2_XXS" || qtype_name == "IQ3_S" || qtype_name == "IQ3_XXS" || qtype_name == "IQ4_NL" || qtype_name == "IQ4_XS";
}

bool gguf_cuda_supports_embedding_qtype_name(const std::string & qtype_name) {
    return qtype_name == "PTQ1_0" || qtype_name == "Q4_K" || qtype_name == "Q6_K";
}

bool gguf_cuda_supports_qtype_name(const std::string & qtype_name) {
    return gguf_cuda_supports_linear_qtype_name(qtype_name);
}

void gguf_cuda_release_runtime_buffers() {
    std::lock_guard<std::mutex> lock(g_backend_ctx_mutex);
    for (auto & context : g_backend_contexts) {
        context.reset();
    }
}

void gguf_cuda_prepare_runtime_buffers(int64_t device, int64_t size) {
    TORCH_CHECK(device >= 0 && device < GGML_CUDA_MAX_DEVICES, "Invalid CUDA device index: ", device);
    TORCH_CHECK(size > 0, "CUDA runtime scratch-buffer size must be positive");
    std::lock_guard<std::mutex> lock(g_backend_ctx_mutex);
    g_runtime_buffer_sizes[device] = static_cast<size_t>(size);
    auto & context = g_backend_contexts[device];
    if (context == nullptr) {
        context = std::make_unique<ggml_backend_cuda_context>(device);
    }
    static_cast<gguf_cuda_pool_simple &>(context->pool(device)).reserve(static_cast<size_t>(size));
}

at::Tensor gguf_cuda_linear(
    at::Tensor raw_weight,
    const std::string & qtype_name,
    std::vector<int64_t> tensor_shape,
    at::Tensor input,
    c10::optional<at::Tensor> bias,
    const std::string & output_dtype_name,
    const std::string & linear_mode_name, bool fused_output, bool silu_mul, c10::optional<at::Tensor> prequantized) {
    TORCH_CHECK(tensor_shape.size() == 2, "GGUF CUDA linear expects a 2D tensor shape");
    check_cuda_tensor(raw_weight, "raw_weight");
    check_cuda_tensor(input, "input");
    TORCH_CHECK(raw_weight.device() == input.device(), "raw_weight and input must be on the same CUDA device");

    const at::cuda::CUDAGuard guard(input.device());
    const ggml_type type = ggml_type_from_qtype_name(qtype_name);
    if (type == GGML_TYPE_PTQ1_0) {
        TORCH_CHECK(raw_weight.scalar_type() == at::kByte, "PTQ1_0 weights must be packed uint8");
        TORCH_CHECK(tensor_shape[0] > 0 && tensor_shape[1] > 0 && tensor_shape[1] % QK_PTQ1_0 == 0,
            "PTQ1_0 requires positive dimensions and a width divisible by 128");
        TORCH_CHECK(raw_weight.numel() == tensor_shape[0] * (tensor_shape[1] / QK_PTQ1_0) * sizeof(block_ptq1_0),
            "PTQ1_0 packed size does not match tensor shape");
    }
    const at::ScalarType output_dtype = scalar_type_from_name(output_dtype_name);
    at::Tensor input_2d = input.reshape({-1, input.size(-1)});
    if (!input_2d.is_contiguous()) {
        input_2d = input_2d.contiguous();
    }

    const std::string linear_mode = normalize_linear_mode(linear_mode_name);
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool use_mmq = linear_mode == "mmq" || (linear_mode == "auto" && gguf_cuda_should_use_mmq_local(type, cc, input_2d.size(0)));
    const bool use_fusion = fused_output && use_mmq && gguf_cuda_supports_linear_fusions(qtype_name, input_2d.size(0), input.device().index());
    TORCH_CHECK(!silu_mul || use_fusion, "Fused SiLU requires packed CUDA MMVQ");
    at::Tensor output;
    if (use_fusion) {
        TORCH_CHECK(output_dtype == at::kHalf || output_dtype == at::kBFloat16 || output_dtype == at::kFloat, "Unsupported fused output dtype");
        TORCH_CHECK(input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kFloat, "Unsupported fused input dtype");
        TORCH_CHECK(tensor_shape[0] > 0 && tensor_shape[1] > 0 && tensor_shape[1] % ggml_blck_size(type) == 0, "Invalid packed matrix shape");
        TORCH_CHECK(raw_weight.scalar_type() == at::kByte && raw_weight.is_contiguous() && raw_weight.numel() == tensor_shape[0] * (tensor_shape[1] / ggml_blck_size(type)) * ggml_type_size(type), "Invalid packed weight layout");
        output = run_linear_cuda(raw_weight, type, tensor_shape, input_2d, output_dtype, silu_mul, prequantized.has_value() ? &*prequantized : nullptr);
    } else {
        // MMQ rows (beyond the MMVQ batch sizes) write a BF16 output themselves where the kernels support it
        const bool typed = use_mmq && gguf_cuda_mmq_typed_output(type, tensor_shape[1], cc, output_dtype) && !ggml_cuda_should_use_mmvq(type, cc, input_2d.size(0));
        output = use_mmq ? run_linear_cuda(raw_weight, type, tensor_shape, input_2d, typed ? output_dtype : at::kFloat) : run_linear_cuda_cublas(raw_weight, type, tensor_shape, input_2d, output_dtype);
    }
    if (output.scalar_type() != output_dtype) {
        output = output.to(output_dtype);
    }
    maybe_cast_bias_inplace(output, bias);

    std::vector<int64_t> output_shape(input.sizes().begin(), input.sizes().end() - 1);
    output_shape.push_back(tensor_shape.at(0));
    return output.reshape(output_shape);
}

int ggml_cuda_mmvq_swiglu_rows(ggml_type type);

// The most input rows gguf_cuda_linear_swiglu takes for a format now (see ggml_cuda_mmvq_swiglu_rows).
int64_t gguf_cuda_linear_swiglu_rows(const std::string & qtype_name) {
    return ggml_cuda_mmvq_swiglu_rows(ggml_type_from_qtype_name(qtype_name));
}

// up . x * silu(gate . x) of two GGUF weights of one format and shape in one MMVQ launch (ggml's SwiGLU fusion), 1 to 4 input rows (1 to 8 with row invariance set, Q8_0 / Q5_K / Q6_K), the formats MMVQ serves
// (not Q4_K / PTQ1_0, which short batches take to tensor cores). prequantized: gguf_cuda_quantize_mmvq of the input.
at::Tensor gguf_cuda_linear_swiglu(at::Tensor raw_up, at::Tensor raw_gate, const std::string & qtype_name, std::vector<int64_t> tensor_shape, at::Tensor input,
                                   const std::string & output_dtype_name, c10::optional<at::Tensor> prequantized) {
    TORCH_CHECK(tensor_shape.size() == 2, "GGUF CUDA linear expects a 2D tensor shape");
    check_cuda_tensor(raw_up, "raw_up");
    check_cuda_tensor(raw_gate, "raw_gate");
    check_cuda_tensor(input, "input");
    const at::cuda::CUDAGuard guard(input.device());
    const ggml_type type = ggml_type_from_qtype_name(qtype_name);
    const int64_t out_features = tensor_shape[0], in_features = tensor_shape[1];
    at::Tensor input_2d = input.reshape({-1, in_features});
    if (!input_2d.is_contiguous()) {
        input_2d = input_2d.contiguous();
    }
    const int64_t rows = input_2d.size(0);
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    TORCH_CHECK(rows >= 1 && rows <= ggml_cuda_mmvq_swiglu_rows(type) && type != GGML_TYPE_Q4_K && type != GGML_TYPE_PTQ1_0 && ggml_cuda_should_use_mmvq(type, cc, rows),
                "SwiGLU linear: 1 to 4 rows of an MMVQ format (1 to 8 with row invariance set, Q8_0 / Q5_K / Q6_K)");
    const size_t weight_bytes = static_cast<size_t>(out_features) * (in_features / ggml_blck_size(type)) * ggml_type_size(type);
    TORCH_CHECK(raw_up.numel() * raw_up.element_size() == static_cast<int64_t>(weight_bytes) && raw_gate.numel() * raw_gate.element_size() == static_cast<int64_t>(weight_bytes), "SwiGLU linear: weights of the shape");
    const at::ScalarType output_dtype = scalar_type_from_name(output_dtype_name);
    const int64_t padded_row = GGML_PAD(in_features, MATRIX_ROW_PADDING);
    const size_t q8_bytes = rows * padded_row * sizeof(block_q8_1) / QK8_1;
    at::Tensor quantized_input = prequantized.has_value() ? *prequantized : gguf_cuda_quantize_mmvq(input_2d, in_features);
    TORCH_CHECK(quantized_input.numel() == static_cast<int64_t>(q8_bytes), "The prequantized activations do not match the input");
    at::Tensor output = at::empty({rows, out_features}, input_2d.options().dtype(output_dtype));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(input_2d.device().index()).stream();
    ggml_cuda_mmvq_swiglu(raw_up.data_ptr(), raw_gate.data_ptr(), type, quantized_input.data_ptr(), output.data_ptr(),
        output_dtype == at::kFloat ? GGML_TYPE_F32 : output_dtype == at::kHalf ? GGML_TYPE_F16 : GGML_TYPE_BF16, in_features, out_features, rows, padded_row, stream);
    CUDA_CHECK(cudaGetLastError());
    std::vector<int64_t> output_shape(input.sizes().begin(), input.sizes().end() - 1);
    output_shape.push_back(out_features);
    return output.reshape(output_shape);
}

// The Q8_1 activations the MMVQ dispatch reads for input rows [rows, in_features], quantized once for linears sharing the input (linear's prequantized).
at::Tensor gguf_cuda_quantize_mmvq(at::Tensor input, int64_t in_features) {
    check_cuda_tensor(input, "input");
    const at::cuda::CUDAGuard guard(input.device());
    at::Tensor input_2d = input.reshape({-1, in_features});
    if (!input_2d.is_contiguous()) {
        input_2d = input_2d.contiguous();
    }
    const int64_t batch_rows = input_2d.size(0);
    const int64_t padded_row = GGML_PAD(in_features, MATRIX_ROW_PADDING);
    const size_t q8_bytes = batch_rows * padded_row * sizeof(block_q8_1) / QK8_1;
    at::Tensor quantized_input = at::empty({static_cast<int64_t>(q8_bytes)}, input_2d.options().dtype(at::kByte));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(input_2d.device().index()).stream();
    switch (input_2d.scalar_type()) {
        case at::kFloat:
            quantize_mmvq_q8_1_typed_cuda(input_2d.data_ptr<float>(), quantized_input.data_ptr(), in_features, padded_row, batch_rows, stream, false);
            break;
        case at::kHalf:
            quantize_mmvq_q8_1_typed_cuda(reinterpret_cast<const half *>(input_2d.data_ptr<at::Half>()), quantized_input.data_ptr(), in_features, padded_row, batch_rows, stream, false);
            break;
        case at::kBFloat16:
            quantize_mmvq_q8_1_typed_cuda(reinterpret_cast<const nv_bfloat16 *>(input_2d.data_ptr<at::BFloat16>()), quantized_input.data_ptr(), in_features, padded_row, batch_rows, stream, false);
            break;
        default:
            TORCH_CHECK(false, "Unsupported GGUF CUDA input dtype for quantize_mmvq: ", input_2d.scalar_type());
    }
    CUDA_CHECK(cudaGetLastError());
    return quantized_input;
}

c10::optional<at::Tensor> gguf_cuda_linear_chunked(
    at::Tensor raw_weight, const std::string & qtype_name, std::vector<int64_t> tensor_shape,
    at::Tensor input, c10::optional<at::Tensor> bias, const std::string & output_dtype_name, int64_t scratch_bytes) {
    TORCH_CHECK(tensor_shape.size() == 2 && tensor_shape[0] > 0 && tensor_shape[1] > 0, "Expected a positive GGUF matrix shape");
    check_cuda_tensor(raw_weight, "raw_weight");
    check_cuda_tensor(input, "input");
    TORCH_CHECK(input.dim() > 0 && input.size(-1) == tensor_shape[1], "Input width does not match GGUF matrix");
    TORCH_CHECK(raw_weight.device() == input.device(), "Weights and input must share a CUDA device");
    TORCH_CHECK(scratch_bytes > 0, "scratch_bytes must be positive");
#if defined(GGML_USE_HIP)
    return c10::nullopt;
#else
    const at::cuda::CUDAGuard guard(input.device());
    const ggml_type type = ggml_type_from_qtype_name(qtype_name);
    const auto dtype = scalar_type_from_name(output_dtype_name);
    const int64_t n = tensor_shape[0], k = tensor_shape[1];
    if (input.scalar_type() != dtype || !input.is_contiguous()) {
        return c10::nullopt;
    }
    TORCH_CHECK(raw_weight.scalar_type() == at::kByte && raw_weight.is_contiguous() &&
        raw_weight.numel() == n * (k / ggml_blck_size(type)) * ggml_type_size(type), "Invalid packed weight layout");
    // The sliced path adds the bias in the output type: the kernel does the same arithmetic in its write-back.
    at::Tensor bias_tensor;
    if (bias.has_value() && bias->defined()) {
        TORCH_CHECK(bias->numel() == n, "Bias size does not match GGUF matrix");
        bias_tensor = bias->to(input.device(), dtype).contiguous();
    }
    const at::Tensor x = input.reshape({-1, k});
    const linear_chunked_call call = {&raw_weight, &x, &bias_tensor, x.size(0), k, n, scratch_bytes, int(input.device().index())};
    c10::optional<at::Tensor> result = linear_chunked_dispatch(type, dtype, bias_tensor.defined(), call);
    if (!result) {
        return c10::nullopt;
    }
    std::vector<int64_t> shape(input.sizes().begin(), input.sizes().end() - 1);
    shape.push_back(n);
    return result->reshape(shape);
#endif
}

bool gguf_cuda_linear_chunked_supported(
    const std::string & qtype_name, int64_t out_features, int64_t in_features, const std::string & output_dtype_name, bool biased, int64_t device) {
#if defined(GGML_USE_HIP)
    return false;
#else
    TORCH_CHECK(device >= 0 && device < GGML_CUDA_MAX_DEVICES, "Invalid CUDA device index: ", device);
    const at::cuda::CUDAGuard guard(int(device));
    const linear_chunked_call call = {nullptr, nullptr, nullptr, 1, in_features, out_features, 1, int(device)};
    return linear_chunked_dispatch(ggml_type_from_qtype_name(qtype_name), scalar_type_from_name(output_dtype_name), biased, call).has_value();
#endif
}

bool gguf_cuda_has_typed_mmq() {
#if defined(GGML_USE_HIP)
    return false;
#else
    return true;
#endif
}

at::Tensor gguf_cuda_embedding(
    at::Tensor raw_weight,
    const std::string & qtype_name,
    std::vector<int64_t> tensor_shape,
    at::Tensor indices,
    const std::string & output_dtype_name) {
    TORCH_CHECK(tensor_shape.size() == 2, "GGUF CUDA embedding expects a 2D tensor shape");
    check_cuda_tensor(raw_weight, "raw_weight");
    check_cuda_tensor(indices, "indices");

    const at::cuda::CUDAGuard guard(raw_weight.device());
    const ggml_type type = ggml_type_from_qtype_name(qtype_name);
    if (type == GGML_TYPE_PTQ1_0) {
        TORCH_CHECK(raw_weight.scalar_type() == at::kByte, "PTQ1_0 weights must be packed uint8");
        TORCH_CHECK(tensor_shape[0] > 0 && tensor_shape[1] > 0 && tensor_shape[1] % QK_PTQ1_0 == 0,
            "PTQ1_0 requires positive dimensions and a width divisible by 128");
        TORCH_CHECK(raw_weight.numel() == tensor_shape[0] * (tensor_shape[1] / QK_PTQ1_0) * sizeof(block_ptq1_0),
            "PTQ1_0 packed size does not match tensor shape");
    }
    at::Tensor output = run_embedding_cuda(raw_weight, type, tensor_shape, indices);
    const at::ScalarType output_dtype = scalar_type_from_name(output_dtype_name);
    if (output.scalar_type() != output_dtype) {
        output = output.to(output_dtype);
    }

    std::vector<int64_t> output_shape(indices.sizes().begin(), indices.sizes().end());
    output_shape.push_back(tensor_shape.at(1));
    return output.reshape(output_shape);
}

bool gguf_cuda_supports_linear_fusions(const std::string & qtype_name, int64_t tokens, int64_t device) {
#ifdef GGML_USE_HIP
    return false;
#else
    if (tokens < 1 || tokens > MMVQ_MAX_BATCH_SIZE || !gguf_cuda_supports_linear_qtype_name(qtype_name)) return false;
    const at::cuda::CUDAGuard guard(at::Device(at::kCUDA, device));
    return ggml_cuda_should_use_mmvq(ggml_type_from_qtype_name(qtype_name), ggml_cuda_info().devices[device].cc, tokens);
#endif
}
