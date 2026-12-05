# GGUF 1.0.33

## Fixes

- **IQ1_S, IQ2_S and IQ3_S on Linux with PyTorch 2.10 (CUDA 13).** The Linux CUDA 13 wheels of earlier releases computed wrong results for
  linears in these formats. IQ2_M checkpoints store most of their weights as IQ2_S, so their output was wrong too. CUDA 13.2, the toolkit
  of those wheels, generates wrong code for two ggml kernels of these formats: the dot products of short batches, when their pointer
  parameters carry `__restrict__`, and the tile loaders of larger batches, which lose an iteration of an unrolled loop. When compiled with
  CUDA 13.2 or later, these functions now take plain pointers and their loaders keep that loop rolled. Other toolkits compile the original
  code. The other wheels were not affected (CUDA 12.8 and 13.1 compile it correctly), and other formats were not affected.

## New

- **Precise routed experts** (`routed_iq.forward_precise`): routed SwiGLU experts in Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS computed with
  float32 activations and products. A token's result does not depend on the other
  tokens of the pass, so greedy decoding gives the same tokens with or without speculative drafts.
- **Routed experts without soft caps** in these five formats on the integer-dot path (`routed_iq.forward` with `caps=None`).
- **Shared activation quantization** (`quantize_mmvq`, `linear(..., prequantized=...)`): linears reading one input quantize it once. The
  results are bit-identical to each linear quantizing its own input.
- **Fused SwiGLU linear** (`linear_swiglu`): `up . x * silu(gate . x)` in one launch for 1 to 4 rows (llama.cpp's gate fusion, extended
  from one row to four), each row computed as when alone.

## Build

- The Linux HIP routed library links the C++ runtime statically, as the 1.0.31 release did. HIP.md now records the toolchain flag it needs.
- The routed library's build helper is loaded by file, so an installed package named `scripts` no longer breaks a source build.

## Wheels

The four CUDA wheels target PyTorch 2.7.1 with CUDA 12.8 and PyTorch 2.10 with CUDA 13. The two ROCm 10 wheels target PyTorch 2.13 on
RDNA3 (gfx1100 to gfx1103) and RDNA4 (gfx1200, gfx1201). All six wheels are built from this source.

## Validation

The four CUDA wheels were tested on SM120 with the full release suite, including two new test files: `tests/test_routed_iq.py` under
pytest and `tests/test_qwen4_paths.py`. The new file covers 25 routed format combinations: the integer-dot path against llama.cpp's own
linears chained the same way, and the precise path against float64 references, row by row and in graph replay. It also covers the shared
quantization (bit-identical) and the fused SwiGLU linear. Every CUDA wheel passed. Their outputs for the formats of the compatibility
snapshot are bit-identical to 1.0.32, except IQ1_S, IQ2_S and IQ3_S on the Linux CUDA 13 wheel, which this release fixes. On that wheel,
these formats are now within 0.5 to 1 % of float64 references at 1 to 512 rows. Decoding sizes run at the speed of the CUDA 12.8 build;
batches of 512 rows are 13 to 21 % slower.

Both ROCm 10 wheels load in their PyTorch 2.13 environments with the new entry points present. They were not executed on AMD hardware for
this release. The validation record lists each wheel and its digests.
