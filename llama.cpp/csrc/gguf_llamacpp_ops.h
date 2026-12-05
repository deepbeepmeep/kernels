#pragma once

#include <string>
#include <vector>

#include <ATen/ATen.h>
#include <c10/util/Optional.h>

bool gguf_cuda_supports_linear_qtype_name(const std::string & qtype_name);
bool gguf_cuda_supports_embedding_qtype_name(const std::string & qtype_name);
bool gguf_cuda_supports_qtype_name(const std::string & qtype_name);
void gguf_cuda_release_runtime_buffers();
void gguf_cuda_prepare_runtime_buffers(int64_t device, int64_t size);

at::Tensor gguf_cuda_linear(
    at::Tensor raw_weight,
    const std::string & qtype_name,
    std::vector<int64_t> tensor_shape,
    at::Tensor input,
    c10::optional<at::Tensor> bias,
    const std::string & output_dtype_name,
    const std::string & linear_mode_name, bool fused_output = false, bool silu_mul = false, c10::optional<at::Tensor> prequantized = c10::nullopt);

at::Tensor gguf_cuda_quantize_mmvq(at::Tensor input, int64_t in_features);

at::Tensor gguf_cuda_linear_swiglu(at::Tensor raw_up, at::Tensor raw_gate, const std::string & qtype_name, std::vector<int64_t> tensor_shape, at::Tensor input,
                                   const std::string & output_dtype_name, c10::optional<at::Tensor> prequantized);

at::Tensor gguf_cuda_embedding(
    at::Tensor raw_weight,
    const std::string & qtype_name,
    std::vector<int64_t> tensor_shape,
    at::Tensor indices,
    const std::string & output_dtype_name);

bool gguf_cuda_supports_linear_fusions(const std::string & qtype_name, int64_t tokens, int64_t device);
bool gguf_cuda_has_typed_mmq();

c10::optional<at::Tensor> gguf_cuda_linear_chunked(
    at::Tensor raw_weight, const std::string & qtype_name, std::vector<int64_t> tensor_shape,
    at::Tensor input, c10::optional<at::Tensor> bias, const std::string & output_dtype_name, int64_t scratch_bytes);

bool gguf_cuda_linear_chunked_supported(
    const std::string & qtype_name, int64_t out_features, int64_t in_features, const std::string & output_dtype_name, bool biased, int64_t device);
