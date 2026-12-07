#include <torch/extension.h>

#include "gguf_llamacpp_ops.h"
#if !defined(GGML_USE_HIP)
#include "short_batch_mma.h"
#endif

#include <pybind11/stl.h>

at::Tensor prism_hadamard(at::Tensor, at::Tensor, bool, int64_t, int64_t, int64_t);
void ggml_cuda_set_mmvq_row_invariant(bool enabled);
bool ggml_cuda_mmvq_row_invariant();
void ggml_cuda_set_mmvq_max_rows(int rows);
int ggml_cuda_mmvq_max_rows();
int64_t gguf_cuda_linear_swiglu_rows(const std::string & qtype_name);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("supports_linear_fusions", &gguf_cuda_supports_linear_fusions);
    m.def("has_typed_mmq", &gguf_cuda_has_typed_mmq, "Whether MMQ linears (beyond the MMVQ batch sizes) write BF16 outputs in the kernel, without an FP32 product.");
    m.def("prism_hadamard", &prism_hadamard, "Prism signed block Hadamard transform.");
    m.def("supports_linear_qtype_name", &gguf_cuda_supports_linear_qtype_name, "Return whether the CUDA GGUF linear fast path supports the qtype.");
    m.def("supports_embedding_qtype_name", &gguf_cuda_supports_embedding_qtype_name, "Return whether the CUDA GGUF embedding fast path supports the qtype.");
    m.def("supports_qtype_name", &gguf_cuda_supports_qtype_name, "Return whether the CUDA GGUF fast path supports the qtype.");
    m.def("release_runtime_buffers", &gguf_cuda_release_runtime_buffers, "Release reusable CUDA runtime scratch buffers after graph teardown.");
    m.def("prepare_runtime_buffers", &gguf_cuda_prepare_runtime_buffers, "Set the reusable CUDA scratch-buffer size before graph capture.");
    m.def(
        "linear",
        &gguf_cuda_linear,
        "GGUF linear using llama.cpp CUDA kernels.",
        pybind11::arg("raw_weight"),
        pybind11::arg("qtype_name"),
        pybind11::arg("tensor_shape"),
        pybind11::arg("input"),
        pybind11::arg("bias"),
        pybind11::arg("output_dtype_name"),
        pybind11::arg("linear_mode_name") = "auto",
        pybind11::arg("fused_output") = false,
        pybind11::arg("silu_mul") = false,
        pybind11::arg("prequantized") = pybind11::none()
    );
    m.def("quantize_mmvq", &gguf_cuda_quantize_mmvq, "The Q8_1 activations MMVQ reads, quantized once for linears sharing an input (linear's prequantized).",
        pybind11::arg("input"), pybind11::arg("in_features"));
    m.def("linear_swiglu", &gguf_cuda_linear_swiglu, "up . x * silu(gate . x) of two GGUF weights in one MMVQ launch, 1 to 4 rows.",
        pybind11::arg("raw_up"), pybind11::arg("raw_gate"), pybind11::arg("qtype_name"), pybind11::arg("tensor_shape"), pybind11::arg("input"),
        pybind11::arg("output_dtype_name"), pybind11::arg("prequantized") = pybind11::none());
    m.def("linear_swiglu_rows", &gguf_cuda_linear_swiglu_rows, "The most rows linear_swiglu takes for a format now: 4, or 8 with row invariance set for Q8_0, Q5_K and Q6_K.", pybind11::arg("qtype_name"));
    m.def("set_mmvq_row_invariant", &ggml_cuda_set_mmvq_row_invariant, "MMVQ at 2-8 rows: each row summed as when computed alone (off by default; captured CUDA graphs keep their setting).");
    m.def("mmvq_row_invariant", &ggml_cuda_mmvq_row_invariant, "Whether MMVQ at 2-8 rows is row-invariant.");
    m.def("set_mmvq_max_rows", &ggml_cuda_set_mmvq_max_rows, "The most rows (1-8) MMVQ takes on NVIDIA GPUs instead of the per-format tables; 0: the tables (captured CUDA graphs keep their kernels).");
    m.def("mmvq_max_rows", &ggml_cuda_mmvq_max_rows, "The MMVQ row limit set by set_mmvq_max_rows (0: the tables).");
    m.def("embedding", &gguf_cuda_embedding, "GGUF embedding lookup using CUDA row dequantization.");
    m.def("linear_chunked", &gguf_cuda_linear_chunked,
        "Linear over many rows in one cooperative launch, its Q8 ring bounded by scratch_bytes; None when unsupported.");
    m.def("linear_chunked_supported", &gguf_cuda_linear_chunked_supported,
        "Whether linear_chunked takes this qtype, matrix shape, output type and bias on the device.");
#if !defined(GGML_USE_HIP)
    m.def("set_short_batch_mode", &short_batch_set_mode, "Short-batch Q4_K/PTQ1_0 tensor-core policy: auto, native or mma.");
    m.def("short_batch_mode", &short_batch_mode, "Current short-batch tensor-core policy.");
    m.def("set_short_batch_decision", &short_batch_set_decision, "Enable or disable the tensor-core path for one (qtype, rows, out, in) shape under the auto policy.");
    m.def("clear_short_batch_decisions", &short_batch_clear_decisions, "Forget per-shape short-batch decisions.");
#endif
}
