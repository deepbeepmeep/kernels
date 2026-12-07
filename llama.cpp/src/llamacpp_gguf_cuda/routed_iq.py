"""Packed routed expert projections with device-resident addresses and routing.

The pointer table has one int64 gate, up and down address per expert. A zero
address represents an expert computed elsewhere. All allocations follow the
caller's stream. Only the model's SwiGLU with separate gate/up soft caps uses
these entry points.
"""
import ctypes
from functools import cache
import os
from pathlib import Path

import numpy as np
import torch

GATE_TYPES = (16, 17, 18, 19, 22, 29)
DOWN_TYPES = (20, 42)
ROLE_TYPES = (8, 12, 13, 14, 23)  # Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS: gate / up or down rows (iq_rows_role), with the plain SwiGLU or capped
BLOCK_VALUES = {8: 32, 12: 256, 13: 256, 14: 256, 20: 32, 23: 256, 42: 64}  # values per quantization block of the down formats
PRECISE_TYPES = (8, 12, 13, 14, 23)  # forward_precise: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS
PRECISE_GRID_TYPES = (16, 17, 22, 18, 21)  # forward_precise of libraries exporting iq_exact_grid_formats: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S
PRECISE_WARPS = (4, 1)  # forward_precise: warps (rows) per block of the gate / up kernel, rows per block of the down kernel (topk warps each); results do not depend on them


@cache
def _library():
    lib = ctypes.CDLL(str(Path(__file__).with_name("routed_iq.dll" if os.name == "nt" else "librouted_iq.so")))
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    lib.iq_pack.argtypes = [pointer, pointer, integer, integer, pointer]
    lib.iq_rows.argtypes = [pointer] * 6 + [integer] * 6 + [ctypes.c_float] * 2 + [pointer]
    lib.iq_grouped_gate.argtypes = [pointer] * 6 + [integer] * 6 + [ctypes.c_float] * 2 + [pointer]
    if hasattr(lib, "iq_rows_role"):
        lib.iq_rows_role.argtypes = [pointer] * 6 + [integer] * 7 + [ctypes.c_float] * 2 + [pointer]
    if hasattr(lib, "iq_exact_forward"):
        lib.iq_exact_forward.argtypes = [pointer, integer] + [pointer] * 5 + [integer] * 8 + [pointer]
    return lib


def require_native():
    """Load the wheel's routed expert library, reporting a loader error immediately."""
    _library()


def supported_precise(types):
    """Whether forward_precise computes experts of these (gate, up, down) ggml types."""
    gate, up, down = types
    types = PRECISE_TYPES + (PRECISE_GRID_TYPES if hasattr(_library(), "iq_exact_grid_formats") else ())
    return gate == up and gate in types and down in types and hasattr(_library(), "iq_exact_forward")


def supports_nvfp4_moe():
    """Whether nvfp4_moe computes NVFP4 experts of decoding windows on the tensor cores (Qwen4's shapes, compute capability 8.9 or later)."""
    return hasattr(_library(), "iq_nvfp4_moe") and torch.version.hip is None and torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)


def supports_nvfp4_moe_bf16_rows():
    """Whether nvfp4_moe takes bf16_rows (rows holding BF16 values read as one part)."""
    return hasattr(_library(), "iq_nvfp4_moe_bf16_rows")


def nvfp4_moe(x, ids, probabilities, pointers, intermediate, out=None, parts=3, act=None, bf16_rows=False):
    """NVFP4 SwiGLU routed experts of up to 8 tokens a group on the tensor cores (qwengine's kernels on the pointer table of shared/kernels/expert_rows_triton.py), each
    distinct expert of a window read once: float32 [tokens, hidden]. x float32 [tokens, hidden]; ids [tokens, 8]; probabilities [tokens, 8]; pointers int64 [experts, 6].
    parts 3: float32 activations as three exact BF16 parts; 1: rounded to BF16. bf16_rows: the rows of x hold BF16 values (a float32 copy of BF16 rows): read as one part,
    the same results for less work. Each row's result depends only on its own token. No host read: graph-safe."""
    tokens, hidden = x.shape
    topk = ids.shape[-1]
    x = x.float().contiguous()
    ids = ids.to(device=x.device, dtype=torch.int32).contiguous()
    probabilities = probabilities.to(device=x.device, dtype=torch.float32).contiguous()
    act = torch.empty((8 * topk, parts, intermediate), device=x.device, dtype=torch.bfloat16) if act is None else act
    out = torch.empty((tokens, hidden), device=x.device, dtype=torch.float32) if out is None else out
    lib = _library()
    lib.iq_nvfp4_moe.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] + [ctypes.c_void_p] * 2 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    _check(lib.iq_nvfp4_moe(x.data_ptr(), ids.data_ptr(), probabilities.data_ptr(), pointers.data_ptr(), pointers.shape[1], act.data_ptr(), out.data_ptr(),
                            tokens, hidden, intermediate, topk, parts + (10 if bf16_rows else 0), torch.cuda.current_stream(x.device).cuda_stream))
    return out


def supports_nvfp4_moe_stages():
    """Whether nvfp4_moe_stage exists (the two launches of nvfp4_moe apart, BF16 rows, the routing counts and the write into the residual streams)."""
    return hasattr(_library(), "iq_nvfp4_moe_stage")


def nvfp4_moe_stage(stage, x, ids, probabilities, pointers, intermediate, act, out=None, parts=3, bf16_rows=False, counts=None, state=None, weights=None, shared=None):
    """One stage of nvfp4_moe for a pass of at most 8 tokens: 1 the gate / up launch, 2 the down launch, 3 both; the caller may queue between them what the second reads.
    x: float32 [tokens, hidden] (bf16_rows: holding BF16 values) or BF16 [tokens, hidden], read as it is; ids int32 [tokens, 8] and probabilities float32 [tokens, 8],
    contiguous; act: BF16 scratch [64, parts, intermediate] shared by the two stages. counts (stage 1): int32 [experts], counts[expert] += the pairs routed to it.
    state (stage 2): float32 [tokens, streams * hidden] with weights float32 [tokens, streams] and shared float32 [tokens, hidden]: state += (the experts' sum + shared) *
    weights in place, nothing written to out. No host read: graph-safe."""
    tokens, hidden = x.shape
    rows = 2 if x.dtype == torch.bfloat16 else int(bf16_rows)
    lib = _library()
    lib.iq_nvfp4_moe_stage.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] + [ctypes.c_void_p] * 2 + [ctypes.c_int] * 6 + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
    address = lambda tensor: None if tensor is None else tensor.data_ptr()
    _check(lib.iq_nvfp4_moe_stage(x.data_ptr(), ids.data_ptr(), probabilities.data_ptr(), pointers.data_ptr(), pointers.shape[1], act.data_ptr(), address(out), tokens, hidden, intermediate,
                                  ids.shape[-1], parts + 10 * rows, stage, address(counts), address(state), address(weights), address(shared), 0 if weights is None else weights.shape[1],
                                  torch.cuda.current_stream(x.device).cuda_stream))
    return out


def supports_precise_stages():
    """Whether forward_precise_stage exists (the gate / up and down launches apart, pairs computed elsewhere read in their slot of each token's sum)."""
    return hasattr(_library(), "iq_exact_stage")


def forward_precise_stage(stage, x, ids, probabilities, pointers, intermediate, types, out, mid, warps=PRECISE_WARPS, pairs=None):
    """One stage of forward_precise for a caller that queues work between the two launches: 1 the gate / up launch (into mid), 2 the down launch (into out), 3 both.
    x BF16 or float32 [tokens, hidden], ids int32 [tokens, topk], probabilities float32 [tokens, topk], mid float32 [tokens * topk, intermediate] and out float32
    [tokens, hidden]: contiguous, x and mid 16-byte aligned, read and written as they are. pairs (stage 2, or None): float32 [tokens * topk, hidden], for the pairs
    whose expert has an id but a zero address in pointers: their down rows times their probability, computed elsewhere with the same arithmetic (a CPU). Each is
    read in its slot of the token's sum, so that the result is the one of a pass whose experts all have addresses, bit for bit. No host read: graph-safe."""
    tokens, hidden = x.shape
    lib = _library()
    lib.iq_exact_stage.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_int] * 9 + [ctypes.c_void_p] * 2
    _check(lib.iq_exact_stage(x.data_ptr(), int(x.dtype == torch.bfloat16), ids.data_ptr(), probabilities.data_ptr(), pointers.data_ptr(), mid.data_ptr(), out.data_ptr(),
                              tokens, hidden, intermediate, ids.shape[-1], types[0], types[2], *warps, stage, None if pairs is None else pairs.data_ptr(),
                              torch.cuda.current_stream(x.device).cuda_stream))
    return out


def supports_precise_nvfp4():
    """Whether forward_precise_nvfp4_stage exists (the NVFP4 row banks with the sums of forward_precise instead of the tensor cores')."""
    return hasattr(_library(), "iq_exact_nvfp4_stage")


def forward_precise_nvfp4_stage(stage, x, ids, probabilities, pointers, intermediate, out, mid, warps=(4, 1), pairs=None):
    """The routed experts of NVFP4 row banks (the pointer table of nvfp4_moe: int64 [experts, 6 or more]) with float32 activations and the chains and sums of
    forward_precise: a weight is its E2M1 value times its block scale, a row's sum is multiplied by its expert's factor. stage: 1 the gate / up launch (into mid),
    2 the down launch (into out), 3 both. x BF16 or float32 [tokens, hidden], ids int32 [tokens, topk], probabilities float32 [tokens, topk], mid float32
    [tokens * topk, intermediate], out float32 [tokens, hidden]: contiguous, x and mid 16-byte aligned. warps: rows per block of each launch. pairs (stage 2, or
    None): float32 [tokens * topk, hidden], the weighted down rows of the pairs whose expert has no address, computed elsewhere with the same operations (a CPU)
    and read in their slots: for passes whose experts are not all in VRAM, where the tensor-core kernels' sums cannot be reproduced. No host read: graph-safe."""
    tokens, hidden = x.shape
    lib = _library()
    lib.iq_exact_nvfp4_stage.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_void_p] * 2 + [ctypes.c_int] * 7 + [ctypes.c_void_p] * 2
    _check(lib.iq_exact_nvfp4_stage(x.data_ptr(), int(x.dtype == torch.bfloat16), ids.data_ptr(), probabilities.data_ptr(), pointers.data_ptr(), pointers.shape[1], mid.data_ptr(), out.data_ptr(),
                                    tokens, hidden, intermediate, ids.shape[-1], *warps, stage, None if pairs is None else pairs.data_ptr(), torch.cuda.current_stream(x.device).cuda_stream))
    return out


def precise_exp(values, out=None):
    """exp of float32 values as the SwiGLU of forward_precise computes it: float64 steps in a fixed order, so the same bits on every GPU and on a CPU that
    runs the same steps (csrc/exact_math.h). values float32, contiguous."""
    out = torch.empty_like(values) if out is None else out
    lib = _library()
    lib.iq_exact_exp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    _check(lib.iq_exact_exp(values.data_ptr(), out.data_ptr(), values.numel(), torch.cuda.current_stream(values.device).cuda_stream))
    return out


def supports_down_many():
    """Whether forward_precise takes a negative down value in warps: the down kernel with that many consecutive rows per warp."""
    return hasattr(_library(), "iq_exact_down_many")


def forward_precise(x, ids, probabilities, pointers, intermediate, types, out=None, mid=None, warps=PRECISE_WARPS):
    """The routed experts with float32 activations (each weight decoded to float32 by ggml's dequantization, float32 products and sums): float32 [tokens, hidden].
    x BF16 or float32 [tokens, hidden], ids [tokens, topk], probabilities [tokens, topk], pointers int64 [experts, 3] (zero: an expert computed elsewhere, which adds
    nothing). Each row's result depends only on its own token. No host read: graph-safe."""
    tokens, hidden = x.shape
    topk = ids.shape[-1]
    if x.dtype not in (torch.bfloat16, torch.float32):
        x = x.float()
    x = x.contiguous()
    ids = ids.to(device=x.device, dtype=torch.int32).contiguous()
    probabilities = probabilities.to(device=x.device, dtype=torch.float32).contiguous()
    mid = torch.empty((tokens * topk, intermediate), device=x.device, dtype=torch.float32) if mid is None else mid
    out = torch.empty((tokens, hidden), device=x.device, dtype=torch.float32) if out is None else out
    if x.data_ptr() % 16 or mid.data_ptr() % 16 or (hidden * x.element_size()) % 16 or not mid.is_contiguous() or not out.is_contiguous():
        raise ValueError("forward_precise reads the activations and the scratch by 16 bytes: 16-byte aligned contiguous rows")
    stream = torch.cuda.current_stream(x.device).cuda_stream
    _check(_library().iq_exact_forward(x.data_ptr(), int(x.dtype == torch.bfloat16), ids.data_ptr(), probabilities.data_ptr(), pointers.data_ptr(), mid.data_ptr(), out.data_ptr(),
                                       tokens, hidden, intermediate, topk, types[0], types[2], *warps, stream))
    return out


def supported(types):
    """Whether the library computes experts of these (gate, up, down) ggml types: gate and up of one format."""
    gate, up, down = types
    roles = hasattr(_library(), "iq_rows_role")
    return gate == up and (gate in GATE_TYPES or roles and gate in ROLE_TYPES) and (down in DOWN_TYPES or roles and down in ROLE_TYPES)


def _check(status):
    if status:
        raise RuntimeError(f"Routed IQ kernel launch failed ({status})")


def _pack(x, stream):
    if x.dtype not in (torch.float32, torch.bfloat16):
        x = x.float()
    x = x.contiguous()
    blocks = x.numel() // 32
    packed = torch.empty((blocks, 36), dtype=torch.uint8, device=x.device)
    if not blocks:
        return packed
    _check(_library().iq_pack(x.data_ptr(), packed.data_ptr(), blocks, x.dtype == torch.bfloat16, stream))
    return packed


@cache
def _widths(device, grouped):
    prop = torch.cuda.get_device_properties(device)
    if grouped:
        # Consecutive pairs of an expert keep the weight rows hot. Two reduced
        # rows per wave lower the number of resident waves at the Inkling widths.
        return 16, 16
    if torch.version.hip:
        return 32, 16
    # A full warp for the wider gate on Ampere+, two independent rows per warp
    # for the narrow down projection. Turing uses smaller reductions for both.
    return (32 if prop.major >= 8 else 16), 16


class _Pass:
    def __init__(self, x, ids, probs, intermediate, types, caps, mid, zero, grouped=False, use_matrix=False):
        if x.device.type != "cuda" or x.ndim != 2 or ids.ndim != 2 or x.shape[0] != ids.shape[0] or ids.shape != probs.shape:
            raise ValueError("Expected GPU activations [tokens, hidden] and matching routing IDs and probabilities [tokens, topk]")
        if caps is None:
            caps = (0.0, 0.0)  # the plain SwiGLU
        elif len(caps) != 2 or min(caps) <= 0:
            raise ValueError("Gate and up caps must be positive")
        self.tokens, self.hidden = x.shape
        self.topk = ids.shape[1]
        self.count = self.tokens * self.topk
        self.intermediate, self.types, self.caps = intermediate, types, caps
        if not supported(types):
            raise ValueError(f"Unsupported routed IQ formats {types}")
        if self.hidden % 256 or intermediate % BLOCK_VALUES[types[2]]:
            raise ValueError("Routed IQ rows must contain whole quantization blocks")
        self.ids = ids.to(device=x.device, dtype=torch.int32).contiguous()
        self.probs = probs.to(device=x.device, dtype=torch.float32).contiguous()
        self.stream = torch.cuda.current_stream(x.device).cuda_stream
        self.x = None if use_matrix else _pack(x, self.stream)
        self.mid = torch.empty((self.count, intermediate), device=x.device, dtype=torch.float32) if mid is None else mid
        if self.mid.shape != (self.count, intermediate) or self.mid.dtype != torch.float32 or self.mid.device != x.device or not self.mid.is_contiguous():
            raise ValueError("Expected contiguous FP32 intermediate scratch on the activation device")
        self.parts = (torch.zeros if zero else torch.empty)((self.count, self.hidden), device=x.device, dtype=torch.float32)
        self.widths = _widths(x.device, grouped)

    def project(self, pointers, pairs=None, tiles=None, first=0):
        if pointers.dtype != torch.int64 or pointers.device != self.mid.device or not pointers.is_contiguous() or pointers.numel() % 3:
            raise ValueError("Expected contiguous device int64 addresses in gate, up and down order")
        count = self.count if pairs is None else pairs.numel()
        if not count:
            return
        ids, probs, table = self.ids.data_ptr(), self.probs.data_ptr(), pointers.data_ptr()
        ptr = pairs.data_ptr() if pairs is not None else 0
        gate, _, down = self.types
        common = (ids, ptr, table, probs)
        if tiles is None and gate in ROLE_TYPES:
            _check(_library().iq_rows_role(self.x.data_ptr(), *common, self.mid.data_ptr(), count, self.hidden, self.intermediate, self.topk, gate, self.widths[0], 1, *self.caps, self.stream))
        elif tiles is None:
            _check(_library().iq_rows(self.x.data_ptr(), *common, self.mid.data_ptr(), count, self.hidden, self.intermediate, self.topk, gate, self.widths[0], *self.caps, self.stream))
        else:
            _check(_library().iq_grouped_gate(self.half_input.data_ptr(), ids, ptr, tiles.data_ptr(), table, self.mid.data_ptr(),
                                              first, len(tiles), self.hidden, self.intermediate, self.topk, gate, *self.caps, self.stream))
        mid = _pack(self.mid[:count], self.stream)
        if down in ROLE_TYPES:
            _check(_library().iq_rows_role(mid.data_ptr(), *common, self.parts.data_ptr(), count, self.intermediate, self.hidden, self.topk, down, self.widths[1], 0, 0., 0., self.stream))
        else:
            _check(_library().iq_rows(mid.data_ptr(), *common, self.parts.data_ptr(), count, self.intermediate, self.hidden, self.topk, down, self.widths[1], 0., 0., self.stream))

    def finish(self, out=None):
        return torch.sum(self.parts.view(self.tokens, self.topk, self.hidden), dim=1, out=out)


def forward(x, ids, probabilities, pointers, intermediate, types, caps, out=None, mid=None):
    with torch.cuda.device(x.device):
        job = _Pass(x, ids, probabilities, intermediate, types, caps, mid, False)
        job.project(pointers)
        return job.finish(out)


class GroupedPass(_Pass):
    """Run only the routed pairs whose expert weights are available in each stream slot."""
    def __init__(self, x, ids, probabilities, intermediate, types, caps, order, zero=False):
        flat = ids.contiguous().numpy().reshape(-1)
        # A nearly empty matrix tile loses to packed dots. At the production
        # widths on SM120 the crossover is 16-32 routed pairs per expert.
        wave_matrix = bool(torch.version.hip) or torch.cuda.get_device_capability(x.device)[0] >= 7
        use_matrix = wave_matrix and intermediate % 32 == 0 and flat.size >= 24 * max(1, len(order)) and types[0] in GATE_TYPES  # the matrix kernel decodes IQ tiles
        super().__init__(x, ids, probabilities, intermediate, types, caps, None, zero or (flat < 0).any(),
                         grouped=True, use_matrix=use_matrix)
        sorted_pairs = np.argsort(flat, kind="stable")
        first = np.searchsorted(flat[sorted_pairs], np.arange(int(flat.max(initial=-1)) + 2))
        groups = [sorted_pairs[first[e]:first[e + 1]] if e < len(first) - 1 else sorted_pairs[:0] for e in order]
        self.first = np.cumsum([0] + [len(group) for group in groups])
        self.tiles = None
        if use_matrix:
            batches = [[(offset, min(16, end - offset)) for offset in range(int(begin), int(end), 16)] for begin, end in zip(self.first, self.first[1:])]
            self.tile_offsets = np.cumsum([0] + [len(batch) for batch in batches])
            self.tiles = torch.tensor([tile for batch in batches for tile in batch], dtype=torch.int32, device=x.device).reshape(-1, 2)
            self.half_input = x.to(dtype=torch.float16).contiguous()
        ordered = np.concatenate(groups) if groups else np.empty(0, dtype=np.int32)
        self.pairs = torch.from_numpy(ordered.astype(np.int32, copy=False)).to(x.device)

    def run(self, pointers, start, stop):
        begin, end = int(self.first[start]), int(self.first[stop])
        tiles = None if self.tiles is None else self.tiles[self.tile_offsets[start]:self.tile_offsets[stop]]
        self.project(pointers, self.pairs[begin:end], tiles, begin)
