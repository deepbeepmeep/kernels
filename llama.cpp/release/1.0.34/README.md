# GGUF 1.0.34

This release serves the decoding windows of language models: a decoding step and the verification of speculative drafts, 1 to 8 rows at a time.

## New

- **Row limit of the short-batch kernels** (`set_mmvq_max_rows(rows)`, NVIDIA, off by default). Linears of up to `rows` activation rows (1 to 8) stay
  on the per-row kernels in every format they serve. Without it, llama.cpp's per-format tables send K-quants to the batch kernels from 5 to 7 rows.
  With `set_mmvq_row_invariant(True)`, every row of a window of up to 8 rows then has the bits of a one-row pass, so greedy decoding gives the same
  tokens with long speculative drafts as without drafts. Set both before CUDA graphs are recorded.
- **Fused SwiGLU linear for 1 to 8 rows** (`linear_swiglu`) under row invariance, for Q8_0, Q5_K and Q6_K (NVIDIA): the formats of the shared experts
  it serves in decoding windows. The other formats keep 1 to 4 rows, as before; `linear_swiglu_rows(format)` gives the limit.
- **Precise routed experts, several rows per warp** (`routed_iq.forward_precise` with a negative down value in `warps`, `supports_down_many()`).
  The down kernel reads the routing, the expert address and the activations once per token and slot, then decodes consecutive rows of the expert.
  Its results are bit-identical to the one-row-per-warp kernel.
- **Dependent launches** on compute capability 9.0 and later. The precise routed kernels start while the kernel before them in the stream ends.
  They and the short-batch linears load their weight rows into the cache during that wait. Results are unchanged.
- **NVFP4 routed experts of decoding windows** (`routed_iq.nvfp4_moe`, `nvfp4_moe_stage`, CUDA wheels). SwiGLU experts stored as NVFP4 rows,
  hidden 2048, intermediate 512, 8 experts per token, up to 8 tokens per launch; each distinct expert of the window is read once and a token's result
  does not depend on the other tokens. They run from compute capability 8.9 and use the hardware's FP4 conversions on compute capability 10.0, 12.0
  and 12.1. Ported from qwengine (Apache 2.0): `LICENSE-qwengine.txt` and `NOTICE-qwengine.txt` are in the wheels and the source.
  WGPKernels 1.6.0 ships the same kernels in its `moe` library.
- **Precise routed experts shared with a host** (`routed_iq.forward_precise_stage`, `supports_precise_stages()`). The gate / up and the down launches
  can be issued apart, and the down launch takes a `pairs` input for the experts that have an id but no address: their weighted down rows, computed
  elsewhere, are read in their slots of each token's sum. A host that follows the kernels' operations gives a token the bits of a pass whose experts
  are all on the GPU, wherever each expert is computed: chains of fused multiply-adds per 8 columns, 32 lanes, a fixed tree of additions, and the
  exponential of `csrc/exact_math.h` (float64 steps in a fixed order, exposed as `routed_iq.precise_exp`). To make that possible, the K-quant weights
  are now decoded with one fused multiply-add and the SwiGLU uses that exponential: the precise kernels' results differ from 1.0.33's in the last bits.
- **NVFP4 rows with the precise sums** (`routed_iq.forward_precise_nvfp4_stage`, `supports_precise_nvfp4()`). The NVFP4 row banks of `nvfp4_moe`
  computed with float32 chains instead of the tensor cores, by the same stages and with the same `pairs` input: for passes whose experts are not
  all on the GPU, where the sums of the tensor cores cannot be reproduced by a host.
- **Precise routed experts in the 2- and 3-bit grid formats.** `forward_precise` and `forward_precise_stage` now take IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and
  IQ3_S rows, in any mix for the gate / up and the down projections (`PRECISE_GRID_TYPES`, for libraries that export `iq_exact_grid_formats`). Each
  weight is decoded to ggml's float32 value, an exact product in these formats, and summed with the precise kernels' fixed-order float32 arithmetic,
  so a host can reproduce the experts it computes bit for bit. This serves 2-bit dynamic quantizations of routed experts (IQ2_XS / IQ2_S gate and up,
  IQ2_S / IQ3_XXS down).

## Build

- The routed library's images for compute capability 10.0, 12.0 and 12.1 are built with their architecture's feature set (`sm_100a`, `sm_120a`,
  `sm_121a`), which the NVFP4 expert kernels need.
- `LLAMACPP_GGUF_ROUTED_TMPDIR` sets the folder of the compiler's temporary files for the routed library. Under WSL, the link step fails when they
  are on a Windows drive.
- `scripts/validate_wheel.py` also runs `tests/test_mmvq_row_invariant.py` and the new `tests/test_decode_windows.py`.

## Wheels

The four CUDA wheels target PyTorch 2.7.1 with CUDA 12.8 and PyTorch 2.10 with CUDA 13. The two ROCm 10 wheels target PyTorch 2.13 on RDNA3
(gfx1100 to gfx1103) and RDNA4 (gfx1200, gfx1201). In each CUDA wheel only the main extension, the routed library and the Python package changed: the
attention and Prism extensions, the precompiled SM120 kernels and the run-time compiled sources are the files of 1.0.33, byte for byte. The ROCm wheels
also keep the main extension of 1.0.33: the row limit and the wider fused SwiGLU are for NVIDIA GPUs. Their routed library and Python package are new.

## Validation

The four CUDA wheels were tested on SM120 with the full release suite, including the row-invariance test and the new
`tests/test_decode_windows.py` (33 tests): the row limit and its effect on every row of 2 to 8 row linears in Q8_0, Q4_K, Q5_K, Q6_K and
IQ4_XS, the fused SwiGLU linear of 5 to 8 rows in Q8_0, Q5_K and Q6_K, the multi-row down kernel against the one-row kernel and float64 references, and the NVFP4 experts
against a float64 computation decoded from the same bytes, row by row and in two stages; the staged precise experts with part of the experts given as
pairs against the pass that has every expert (bit for bit, GGUF formats and NVFP4 rows) and the precise exponential against the rounded float64 one. Every CUDA wheel passed, and their 870 outputs for
the formats of the compatibility snapshot are bit-identical to 1.0.33.

The routed library's code for compute capability 8.9 (RTX 40xx) was also built alone and run on SM120 through its portable form, where the new
tests and the routed tests passed. It was not executed on a GPU of compute capability 8.9.

Both ROCm 10 wheels load in their PyTorch 2.13 environments with the multi-row down kernel present, and report the row limit and the NVFP4
experts as unsupported, as they must. They were not executed on AMD hardware for this release. The validation record lists each wheel and its digests.
