# llamacpp-gguf-cuda 1.0.34

## 1.0.34 additions: decoding windows of language models

- **Row limit of the short-batch kernels** (`set_mmvq_max_rows(rows)`, NVIDIA, off by default): linears of up to `rows` activation rows (1-8) stay on the
  per-row kernels in every format they serve, instead of llama.cpp's per-format tables, which send K-quants to the batch kernels from 5-7 rows. With
  `set_mmvq_row_invariant(True)`, a verification window of any size up to 8 rows then gives each row the bits of a one-row pass. The fused SwiGLU linear
  (`linear_swiglu`) takes 1-8 rows under row invariance for Q8_0, Q5_K and Q6_K, the formats of the shared experts it serves (1-4 otherwise:
  `linear_swiglu_rows`). Set both before CUDA graphs are recorded: graphs keep their kernels.
- **Precise routed experts, several rows per warp** (`routed_iq.forward_precise` with a negative `down` value in `warps`, `supports_down_many()`): the down
  kernel reads the routing, the expert address and the activations once per token and slot and decodes consecutive rows of the expert. Same bits as the
  one-row-per-warp kernel.
- **Dependent launches** (compute capability 9.0 and later): the precise routed kernels start while the kernel before them in the stream ends. They and the
  short-batch linears load their weight rows into the cache during that wait. Results are unchanged.
- **NVFP4 routed experts of decoding windows** (`routed_iq.nvfp4_moe`, `nvfp4_moe_stage`; CUDA wheels, compute capability 8.9 and later, the hardware's
  FP4 conversions on 10.0, 12.0 and 12.1): SwiGLU experts stored as NVFP4 rows, up to 8 tokens a pass, each distinct expert of the window read once. Ported from qwengine
  (Apache 2.0, see `NOTICE-qwengine.txt`).
- **Precise routed experts shared with a host** (`routed_iq.forward_precise_stage`, `supports_precise_stages()`): the gate / up and the down launches apart,
  and a `pairs` input for the experts that have an id but no address: their weighted down rows, computed elsewhere, are read in their slots of each token's
  sum. A host that follows the kernels' operations (chains of fused multiply-adds per 8 columns, 32 lanes, a fixed tree of additions, and the exponential of
  `csrc/exact_math.h`, which `routed_iq.precise_exp` exposes) gives a token the bits of a pass whose experts are all on the GPU, wherever each expert is
  computed. The K-quant weights are decoded with one fused multiply-add and the SwiGLU uses that exponential, so 1.0.34 results differ from 1.0.33's in the
  last bits.
- **NVFP4 rows with the precise sums** (`routed_iq.forward_precise_nvfp4_stage`, `supports_precise_nvfp4()`): the NVFP4 row banks of `nvfp4_moe` computed
  with float32 chains instead of the tensor cores, by the same stages and with the same `pairs` input, for passes whose experts are not all on the GPU.
- **Precise routed experts in the 2- and 3-bit grid formats** (`routed_iq.forward_precise` / `forward_precise_stage` with IQ2_XXS, IQ2_XS, IQ2_S,
  IQ3_XXS and IQ3_S rows, `PRECISE_GRID_TYPES`, libraries exporting `iq_exact_grid_formats`): the gate / up and down rows of these formats decoded to
  ggml's float32 values (every weight an exact product) with the precise kernels' float32 sums, any mix of them per projection. Used for unsloth's
  UD-IQ2_XS Qwen4-35B-A3B experts (IQ2_XS / IQ2_S gate and up, IQ2_S / IQ3_XXS down).

## Routed IQ experts for Inkling 2 Mini

The six CUDA and ROCm wheels include an ahead-of-time compiled library for the
mixed-format experts in GSQ-RCO Q2_K_XL. Each expert supplies gate, up and down
addresses. The gate and up rows use IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S or
IQ3_XXS. Down rows use Q2_0 or IQ4_NL. A zero address skips the expert so the
host can compute the remaining part of a token.

Short passes use packed integer dot products and FP32 accumulation. Dense
routing groups in prompts reuse each decoded weight tile over 16 tokens with
NVIDIA tensor cores or AMD wave matrix instructions. The gate kernel applies
the separate gate and up soft caps. The decode entry point supports CUDA graph
replay. The ROCm builds contain device code for gfx1100–gfx1103 and
gfx1200–gfx1201.

Run `python -m pytest tests/test_routed_iq.py` in the installed wheel's GPU
environment to compare every expert-format combination with gguf-py.

## 1.0.30 additions: multi-row IQ3_S / IQ2_S kernels, draft-head candidates, bounded batched reads

All three are in the Python package and in kernels compiled at first use with NVRTC
(the run-time compiler PyTorch installs), like the Turing kernels: the native
extensions are those of 1.0.29, byte for byte, and no compiler is needed on the
user's machine. The two new kernels are eligible only where NVRTC loads.

**IQ3_S / IQ2_S with 1 to 8 rows** (`_iq_rows.cu`). llama.cpp's MMVQ decodes
each block of these formats (grid lookups, signs) once per activation row, so the
rows of a speculative verification cost almost as much as separate passes. The
new kernels decode each block once for all the rows of a call: a DP4A variant
from compute capability 6.1 and INT8 tensor-core variants with `cp.async` staging
from 8.0 (`mma`, `mma2`, `mma2x2`). A row does not depend on the other rows of
its call, and the error against an FP64 reference is within 1% of MMVQ's on
ordinary inputs and far below it at the extremes (the activation scale stays in
FP32). Which variant serves a weight shape and a row count is the caller's
measured decision (`iq_rows_variants`, `set_iq_rows_decision`,
`iq_rows_revision`); without one the package uses a tensor-core variant on
compute capability 12.0 and MMVQ elsewhere. `LLAMACPP_GGUF_IQ_ROWS=0` turns the
kernels off.

**Draft-head candidates** (`_head_candidates.cu`, compute capability 5.0+).
`head_sign_bits` makes a one-bit copy of an output head (a sign per weight and a
scale per row), `head_group_bits` lays it out for the kernel, and
`head_candidates` returns, for one hidden state, the best rows of each group of
rows by that copy. A caller that drafts tokens scores only those rows exactly
with the regular kernels instead of the whole head. `has_head_candidates(device)`
tells whether the GPU is served.

**Bounded batched reads.** The batched kernel (MMQ) takes a weight row by steps
of 256 values; a row of 32-value blocks (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL)
whose width is not a multiple of 256 was read past its end, and for the last
rows past the end of the weight: a value that is not finite or an illegal
access, depending on the memory that follows. `linear` now serves the last rows
of such a weight from a copy followed by zero blocks (same kernel, same
results) and `linear_chunked` leaves these weights to `linear`.
`has_bounded_batched_reads()` tells callers the package does this itself.
Formats of 256-value blocks and widths that are multiples of 256 were never
affected.

## 1.0.29 additions: BF16 output of the MMQ kernels, PTQ1_0 tiles up to 128 columns

`linear(..., output_dtype=bfloat16)` with more rows than the MMVQ batch sizes
used to run llama.cpp's stream-k MMQ into an FP32 product and convert it
afterwards. The MMQ kernels now write BF16 themselves: complete tiles are rounded
once in the kernel; the FP32 partial sums of tiles split between blocks keep two
fixup slots per block and the fixup kernel rounds their sum once, in the order of
the FP32 path, so the results are bit for bit those of the FP32 product rounded
to BF16 (`tests/test_mmq_typed_output.py`: 18 quantization types plus PTQ1_0,
complete, split and edge tiles). FP16 outputs and the HIP builds keep the FP32
product; `has_typed_mmq()` tells callers whether the path exists. The Ampere MMQ
configuration of PTQ1_0 gains the 80, 96, 112 and 128 column tiles of Q8_0 (it
stopped at 64), so each weight tile is decoded for as many rows as the other
Q8_0-layout formats. The HIP wheels reuse the 1.0.28 native extensions.

## 1.0.28 additions: PTQ1_0 rows on Turing (SM75)

On SM75 GPUs (RTX 20XX, GTX 16XX, T4) `linear` runs PTQ1_0 weights with 1 to 7
activation rows, as in token-by-token decoding and speculative verifications,
through a kernel compiled at run time with NVRTC (`_ptq1_turing.cu`, like the
packed-row Turing kernel). llama.cpp's MMVQ decodes the ternary weights of each
block again for every row on these GPUs, and the tensor-core short-batch path
needs SM80. The new kernel keeps MMVQ's Q8_1 activation quantization, base-3
decoding, DP4A products and per-block float operations, decodes each weight
block once for all the rows, and computes every row in the same order whatever
the row count, so the rows of a verification equal single-row results bit for
bit. Its launch configuration is tuned once per shape and cached. Other GPUs,
formats and the HIP builds keep their kernels; the native extensions are those
of 1.0.27.

## 1.0.27 additions: single-launch row loop for large linears

`linear_chunked(raw_weight, qtype_name, tensor_shape, input, bias, output_dtype, scratch_bytes)`
runs a linear over many rows in one cooperative launch. Row chunks are quantized
into a ring of three Q8 slots, at most `scratch_bytes` in total, while other SMs
multiply earlier chunks: there is no FP32 product, no 16-bit copy kernel and no
grid barrier, and only the last wave of the whole linear can be partial. Each
output tile accumulates its full K range in one block (no stream-K split), so
results do not depend on the chunk size or the GPU and match ordinary MMQ tiles
bit for bit. The bias is added in the output type in the tile write-back, with
the same rounding as a separate add. In a CUDA graph a linear becomes one kernel
node plus one memset node.

`linear_chunked_supported(qtype_name, tensor_shape, output_dtype, biased, device_index)`
reports eligibility from structural limits only: Q4_K, Q5_K, Q6_K and Q8_0;
FP16/BF16 input and output; the tensor-core MMQ data layout (SM75 and newer);
cooperative launch, shared memory and occupancy. There is no GPU or shape list:
callers decide where it is faster (WanGP times it against its row slices once
per layer shape, row range and GPU). HIP builds report it unsupported and keep
the existing kernels.

Validation: 126 cases (four formats, BF16/FP16, no/16-bit/FP32 bias,
9,999-93,840 rows at LTX-2 shapes) are bit-identical to sliced MMQ except in
slices where llama.cpp itself chose stream-K, where the error against an FP64
product stays within 0.2% of the slices'; CUDA graph capture and replay match
eager execution. Graph-replay timings against the row slices: 5-10% faster
without bias and 7-19% faster with bias on Q4_K/Q6_K layers of 23k-94k rows,
with a per-call memory peak 2-6 MiB lower. LLM prefill shapes are mostly faster;
one long-K narrow shape (25600->5120) is up to 8% slower between about 2k and
8k rows, which is why callers keep the choice.

The HIP build now targets Python 3.12 / PyTorch 2.13.0+rocm10.0.0 (ROCm 10)
on Windows and Linux for gfx1200 and gfx1201 (see `HIP.md`). Linux wheels are
built against a glibc 2.28 sysroot with GCC 13 and need glibc 2.28 or newer.
The WanGP source overlay is no longer part of the repository.

## 1.0.26 additions: packed logical rows crossing GGUF blocks

The package now owns the packed row kernels previously implemented in WanGP.
`linear` handles restored matrix rows that cross quantization blocks, including
MiniMax H3's reference-image vision projections. `supports_linear_layout`
lets callers check a layout before launching. Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 are supported with FP16/BF16/FP32 outputs.
Weights stay packed: tiles decode into registers/shared memory, with no dense
weight allocation and no padding of the matrix. IQ/PTQ1 crossing-row layouts
remain unsupported; aligned native dispatch and explicit cuBLAS mode are unchanged.

RTX 20 (SM75) uses header-free NVRTC compilation and FP16 WMMA with FP32
accumulation. BF16's range is preserved inside tiles, including a bounded SIMT
path for exceptional values. RTX 30/40/50 (SM86/89/120) share a Triton kernel.
Triton must already be installed for that path; SM75 requires only the NVRTC
runtime supplied by CUDA PyTorch. First use compiles/tunes kernels; subsequent
calls reuse caches. Existing cache names are retained to preserve measured
launch configurations. Hardware measurements use RTX 5090; SM75 assembly and
dispatch checks do not substitute for timing on RTX 20/30/40 hardware.

All four CUDA wheels reuse the verified 1.0.25 native extensions and bundled
GPU binaries byte-for-byte. Only Python/source packaging changes; no full CUDA
rebuild is needed. See `release/1.0.26/README.md` for validation and reproduction.

## 1.0.25 additions: faster PTQ1_0 short-batch path

The PTQ1_0 (Bonsai ternary) tensor-core path for 2-8 activation rows is instruction-bound, so 1.0.25 removes per-trit work: the tensor cores take the raw base-3 digits {0, 1, 2} and the exact integer activation sum of each 32-value block is subtracted afterwards; each thread extracts only the shared-byte digits its fragments use; and PTQ1_0 activations are quantized in fragment order, so each thread reads its activations and scales with 16-byte loads. Outputs are bit-identical to 1.0.24. On an RTX 5090, PTQ1_0 verification linears take 28% less time and Bonsai speculative decoding runs about 15% faster; Q4_K and all other paths are unchanged.

## 1.0.24 additions: short-batch tensor-core linear

Q4_K and PTQ1_0 linears with 2-8 activation rows (speculative verification) can run on INT8 tensor cores (`csrc/short_batch_mma.cu`, compute capability 8.0+). Blocks stream 16/32-row weight tiles into shared memory with coalesced 16-byte `cp.async` copies and form one exact integer dot product per 32-value activation block with `mma.sync.m16n8k32`; each packed weight byte is decoded once for all rows. Activation quantization matches the MMVQ Q8_1 arithmetic, including fused SiLU-multiply rounding. Weights stay packed; only the Q8 activations are allocated. One row, 9+ rows, other formats and HIP keep the existing dispatch.

Policy (`set_short_batch_mode`, or `LLAMACPP_GGUF_SHORT_BATCH=auto|native|mma`): `auto` (default) applies per-shape decisions recorded with `set_short_batch_decision`, and otherwise enables the path only on compute capability 12.0 (RTX 50 / RTX PRO Blackwell), where tiles were tuned and validated on an RTX 5090. WanGP records decisions after measuring both kernels on the model's own weights before CUDA graph capture. `native` always uses MMVQ; `mma` forces tensor cores on 8.0+. Architectures below 8.0 compile trapping stubs that dispatch never selects.

Row-invariant MMVQ (`set_mmvq_row_invariant(True)`, NVIDIA, off by default): MMVQ products of 2-8 rows split each row's K loop as a one-row product does, so every row's result is bit-identical to computing it alone and greedy decoding with speculative drafts gives the same tokens as decoding without them. Upstream's choice, kept by default, gives 5-8 rows fewer warps per row: faster (up to about a fifth on an RTX 5090) but summed in another order. Set it before CUDA graph capture; captured graphs keep the kernels of their setting.

## 1.0.23 additions

This release adds a native short-batch GGUF linear path that writes FP16/BF16 outputs directly and can fuse SiLU-and-multiply into activation quantization. The existing FP32-output path remains available. CUDA dispatch enables the new path only when the quantization format, token count and device support it; the HIP implementation retains its established dispatch. The source tree includes the native CUDA/HIP kernels, vendored GGML changes, the Gluon source and build script for the bundled SM120 binaries, and a hashed WanGP integration overlay.

GGUF CUDA linear, embedding and paged-attention kernels for WanGP. The source tree contains the complete vendored llama.cpp/GGML implementation and the sources needed to reproduce the wheels.

## PTQ1_0 additions in 1.0.22

Prism's PTQ1_0 kernels are merged into the existing dispatch. The original 18 formats retain their kernels, dispatch thresholds, activation quantization, scratch pools and attention implementation. PTQ1_0 adds SIMD base-3 decoding with DP4A, decoded-weight reuse for two/three-column MMVQ, short-batch dispatch through seven tokens, tensor-core MMQ with D4 activation scales and StreamK, and packed embedding lookup. Odd 128-value block counts use bounded MMVQ batches because MMQ consumes 256 input values per iteration.

`prism_hadamard(input, signs, inverse=False, grouped_shape=(0, 0, 0))` applies normalized 1024-wide signed Sylvester transforms with FP32 accumulation. It supports forward/inverse transforms, the Prism GDN head permutation, FP16/BF16/FP32 inputs, PyTorch streams and CUDA graph capture. Signs are caller-owned tensors; the kernel retains no model weights or graph buffers. WanGP also needs its matching Prism GGUF metadata/loader integration: decoding ternary bytes alone does not correctly run a folded checkpoint.

The release builds cover Windows and Linux on both stacks in the target table below. All three native extensions contain the toolkit-wide SASS targets and highest-target PTX. Compilation coverage is not hardware testing on every GPU model. See `release/1.0.29/README.md` for the build and validation records of the 1.0.29 wheels (CUDA native extensions rebuilt, HIP
extensions of 1.0.28), and `release/1.0.27/README.md` / `release/1.0.28/README.md` for the earlier ones.

The separate native `_prism` extension fuses signed FWHT, Q8 activation preparation and PTQ1 matrix-vector decoding. It is built for the same architecture set as the other extensions. WanGP enables automatic fused-decode selection on SM120, with a numerical check and launch comparison before CUDA graph capture. Other architectures use the packed PTQ1 path.

Validation scripts: `tests/test_quant_compatibility.py` compares saved old-format outputs bit-for-bit; `tests/test_ptq1.py` checks independent base-3 references, shape tails, bias, three dtypes and graph replay; `tests/test_prism_hadamard.py` checks independent signed FWHT references and GDN permutation. `tests/benchmark_quant_compatibility.py` measures unchanged formats before/after in separate processes.

## AMD HIP build

The maintained kernels also have a HIP build covering the local GGUF/PTQ1,
Prism and paged-attention changes. See [HIP.md](HIP.md) for the Windows and
Linux builds, hardware validation command and current limitations. The HIP
wheels target Python 3.12 / PyTorch 2.13.0+rocm10.0.0 for RDNA3 (gfx1100-gfx1103)
and RDNA4 (gfx1200, gfx1201);
they have been compiled and imported, and AMD inference has not yet been
hardware-validated. CUDA packed-row and row-loop additions are not included.

## What is included

- Packed MMVQ for decoding and short speculative batches, using llama.cpp's architecture-aware selection; packed MMQ for larger batches. Neither requires dense weight materialization.
- MMVQ row-loop reuse and direct FP16/BF16/FP32 activation quantization, avoiding a temporary FP32 input matrix.
- Maximum-tile MMQ activation padding for safe CUDA-graph replay. Output and scratch buffers avoid unnecessary zero fills.
- Native Q8 paged attention and experimental dense FP16/BF16 paged attention. The Q8 vector path selects up to 64 automatic splits on SM120-class devices and 32 on other devices.
- **Precompiled SM120 asynchronous-copy attention** for Q8 prefill and grouped decode/verification. Four cubins per CUDA major cover FP16/BF16 and prefill/grouped operation. Runtime query counts, heads, pages, context lengths and splits do not compile new variants. These use `cp.async`, not TMA. Native C++ launches the binaries on PyTorch's current CUDA stream, including during graph capture. This path has no runtime Triton dependency.
- WanGP's dispatch enables the new async path only in the vLLM backend on compute capability 12.0, with head dimension 256. Other GPUs retain the shared implementations; legacy/cg retain their existing native/PyTorch paths.

The GPU binaries contain the same high/low tensor-core arithmetic as the validated Gluon source. This release does not change checkpoint quantization or sampling settings. Only an RTX5090 was available for hardware validation; fatbin coverage is not a claim of testing on every GPU.

## Release targets

| Python | PyTorch | Toolkit used | Native SASS architectures |
|---|---|---|---|
| 3.10 | 2.7.1+cu128 | CUDA 12.8 | 50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90, 100, 101, 120 |
| 3.11 | 2.10.0+cu130 | CUDA 13.1 | 75, 80, 86, 87, 88, 89, 90, 100, 103, 110, 120, 121 |

Both targets have Windows x86-64 and Linux x86-64 wheels, with PTX for the highest toolkit architecture. CUDA 13 no longer compiles pre-SM75 targets; use the CUDA 12.8 stack for those devices, subject to PyTorch's own GPU support. SM120 async binaries are separately bundled for CUDA 12 and 13 and are never selected on other architectures.

## Reproduce a wheel

Install the matching CUDA-enabled PyTorch, setuptools, wheel and ninja in the target Python environment, plus the indicated CUDA toolkit. Linux needs a compatible C++ compiler and Python development headers. Windows needs MSVC and the Windows SDK; setup configures their paths without calling vcvars64.bat.

Run the helper with the target environment's Python. Build workspaces must be outside the source directory. It records compiler versions, architectures, source hashes, timing and wheel checksums in `build_manifest.json` and compiler output in `build.log`.

```powershell
# Windows, Python 3.11 / PyTorch 2.10
python scripts/build_release.py --target py311 --cuda-home "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1" --work-dir D:\gguf-build\win311 --dist-dir D:\gguf-build\dist
# Windows, Python 3.10 / PyTorch 2.7 (run with that environment's Python)
python scripts/build_release.py --target py310 --cuda-home "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8" --work-dir D:\gguf-build\win310 --dist-dir D:\gguf-build\dist
```

```bash
# Linux / WSL; use the matching Python for each command
python scripts/build_release.py --target py310 --cuda-home /usr/local/cuda-12.8 --work-dir /tmp/gguf-build/linux310 --dist-dir /tmp/gguf-build/dist
python scripts/build_release.py --target py311 --cuda-home /path/to/cuda-13.1 --work-dir /tmp/gguf-build/linux311 --dist-dir /tmp/gguf-build/dist
```

Release Linux wheels are compiled with conda-forge GCC 13 against a glibc 2.28
sysroot, so they also load on distributions older than the build machine. The
extensions link libstdc++ statically and carry no build-machine RPATH:

```bash
mamba create -p /opt/gcc13-sysroot228 -c conda-forge gcc_linux-64=13 gxx_linux-64=13 sysroot_linux-64=2.28
export CC=/opt/gcc13-sysroot228/bin/x86_64-conda-linux-gnu-g++ CXX=/opt/gcc13-sysroot228/bin/x86_64-conda-linux-gnu-g++
export LDSHARED="$CXX -shared"
```

The conda-forge compiler's `specs` file (under `lib/gcc/x86_64-conda-linux-gnu/13.*`)
appends `%{!static:-rpath <environment>/lib}` to every link; delete that entry
before building. Check the result with `objdump -p` (only `$ORIGIN` RPATHs) and
`objdump -T` (highest `GLIBC_` symbol version).

The release helper intentionally clears `TORCH_CUDA_ARCH_LIST` to include every code reported by `nvcc --list-gpu-code`. Default compilation concurrency is one job with two NVCC threads; increase `--max-jobs` only if sufficient RAM is available. For a private, architecture-limited build, use `TORCH_CUDA_ARCH_LIST` with `python -m pip wheel . --no-build-isolation --no-deps` directly instead.

### Recompile the SM120 GPU programs

Ordinary wheel builds package the checked-in cubins and do not need Triton. To regenerate them after changing `csrc/sm120_async.py`, use a separate Python environment with Triton 3.6.0 (Gluon), and run both commands before building the wheels:

```bash
python scripts/compile_sm120.py --cuda-major 12 --ptxas /path/to/cuda-12.8/bin/ptxas
python scripts/compile_sm120.py --cuda-major 13 --ptxas /path/to/cuda-13.1/bin/ptxas
```

On Windows, use the toolkit's `ptxas.exe`. The script writes four cubins, their PTX, signatures, launch metadata and SHA-256 checksums under `src/llamacpp_gguf_cuda/kernels/sm120_cu12` and `sm120_cu13`. The cubins are GPU programs shared by Windows and Linux; the native launcher is built separately for each Python/PyTorch/platform ABI. The emitted programs require no global/profile scratch allocation.

## Install and validate

Install the wheel matching the existing environment without replacing PyTorch:

```bash
python -m pip install --force-reinstall --no-deps /path/to/matching.whl
python tests/validate_release.py --output validation.json --checkpoint /path/to/Qwen3.8-Q4_K_M.gguf
```

The checkpoint argument is optional. Tests cover 18 qtypes with nonzero weights, FP16/BF16 inputs, decoding through prefill batch sizes, embeddings, attention and repeated CUDA-graph replays with changed data. On SM120 they also exercise the precompiled path without importing Triton. The WanGP integration tests and real-model benchmark are included in the overlay. `scripts/validate_wheel.py` runs old-format bit-exact comparisons, the standard suite, PTQ1, signed FWHT and fused decode checks against an isolated wheel. `scripts/inspect_wheel.py` verifies every native extension's SASS/PTX inventory.

## Runtime controls

`WGP_GGUF_LLAMACPP_CUDA_MATMUL_MODE` takes precedence over `WGP_GGUF_LLAMACPP_CUDA_LINEAR_MODE`:

- `fast`, `mmq`, `packed`, `low_vram`: packed MMVQ/MMQ.
- `materialized`, `dense`, `cublas`: explicitly materialize weights for cuBLAS.
- With no override, the packed path is selected. The older LINEAR_MODE variable accepts `mmq` or `cublas`; `auto` selects packed operation.

The Python wrapper reads these variables at each eager call. Changes affect new graph captures; existing graphs must be rebuilt to change their recorded operations. There is no `refresh_env()` API and no configurable Stream-K environment variable in this implementation.

Packed operations accumulate into an FP32 output and cast to the requested dtype. MMQ keeps a reusable Stream-K workspace, sized from the device's SM count and rounded to 16 MiB; `prepare_runtime_buffers()` allocates it before graph capture, and `release_runtime_buffers()` releases it only when no graph using it remains live. It does not allocate a dense weight cache.

`q8_paged_attention` consumes INT8 K/V pages with one FP16 scale per 32 values, supports grouped-query attention and causal speculative verification. Its original vector path uses Q8_1 query quantization and dp4a products. The separate `sm120` interface supplies async tensor-core prefill and grouped partials; WanGP applies the shared reduction afterward.
