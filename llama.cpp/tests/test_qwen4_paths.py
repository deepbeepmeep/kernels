# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE-WanGP.txt)
"""The 1.0.33 paths of Qwen4-class models against independent gguf-py references on random finite blocks:
- routed experts with plain SwiGLU (no soft caps) for Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_XS gate, up and down rows: forward (Q8_1 activations)
  against llama.cpp's own MMVQ linears chained the same way (gate, up, SwiGLU, down: the same 8-bit activations; a float64 tolerance
  would test the format, not the kernel: on random K-quant blocks their minimums make a row's 8-bit error reach 20 %), forward_precise
  (float32 activations and products) against float64, its results row by row as each row alone and in graph replay;
- Q8_1 activations shared by linears of one input (quantize_mmvq, linear's prequantized): bit-identical to each linear quantizing its own;
- the fused SwiGLU linear of 1 to 4 rows: close to the separate linears, each row bit-identical to the row alone.
Run on the target GPU: python tests/test_qwen4_paths.py (or with pytest)."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

gguf = pytest.importorskip("gguf")
import llamacpp_gguf_cuda as kernels  # noqa: E402
from llamacpp_gguf_cuda import routed_iq as iq  # noqa: E402

TYPES = (8, 12, 13, 14, 23)  # Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS
NAMES = {8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 23: "IQ4_XS"}
F16 = {8: (0,), 12: (0, 2), 13: (0, 2), 14: (208,), 23: (0,)}  # byte offsets of each block's float16 scales
EXPERTS, HIDDEN, INTER, TOPK = 4, 512, 256, 2


def blocks(rows, columns, kind, rng):
    """Random blocks with small finite float16 scales: raw rows (uint8, CUDA) and their float64 values."""
    qtype = gguf.GGMLQuantizationType(kind)
    width, size = gguf.GGML_QUANT_SIZES[qtype]
    raw = rng.integers(0, 256, size=(rows * columns // width, size), dtype=np.uint8)
    for offset in F16[kind]:
        raw[:, offset:offset + 2] = (0.004 * rng.uniform(.4, 1.2, len(raw))).astype(np.float16).view(np.uint8).reshape(-1, 2)
    dense = gguf.quants.dequantize(raw, qtype).astype(np.float64).reshape(rows, columns)
    return torch.from_numpy(raw.reshape(rows, -1)).cuda(), torch.from_numpy(dense).cuda()


def bank(gate, down, rng):
    weights, dense = [], []
    for _ in range(EXPERTS):
        (g, gd), (u, ud), (d, dd) = blocks(INTER, HIDDEN, gate, rng), blocks(INTER, HIDDEN, gate, rng), blocks(HIDDEN, INTER, down, rng)
        weights.append((g, u, d))
        dense.append((gd, ud, dd))
    pointers = torch.tensor([[w.data_ptr() for w in expert] for expert in weights], dtype=torch.int64, device="cuda")
    return weights, dense, pointers


def reference(dense, x, ids, probabilities):
    out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float64, device="cuda")
    xd = x.double()
    for expert, (g, u, d) in enumerate(dense):
        weight = ((ids == expert) * probabilities).sum(1).double()
        out += ((F.silu(xd @ g.T) * (xd @ u.T)) @ d.T) * weight[:, None]
    return out


def mmvq_chain(weights, kinds, x, ids, probabilities):
    """The routed computation through llama.cpp's MMVQ linears, one token and slot at a time (Q8_1 activations at each stage)."""
    gate, down = kinds
    linear = lambda w, rows, columns, v, kind: kernels.linear(w.reshape(-1), NAMES[kind], (rows, columns), v, None, torch.float32, fused_output=True)
    out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float64, device="cuda")
    for token in range(x.shape[0]):
        for slot in range(TOPK):
            g, u, d = weights[int(ids[token, slot])]
            mid = F.silu(linear(g, INTER, HIDDEN, x[token:token + 1], gate)) * linear(u, INTER, HIDDEN, x[token:token + 1], gate)
            out[token] += float(probabilities[token, slot]) * linear(d, HIDDEN, INTER, mid, down)[0].double()
    return out


def relative(out, ref):
    return float((out.double() - ref).norm() / ref.norm().clamp_min(1e-30))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an NVIDIA or AMD GPU")
@pytest.mark.parametrize("gate", TYPES)
@pytest.mark.parametrize("down", TYPES)
def test_routed_plain_swiglu(gate, down):
    types = (gate, gate, down)
    if not iq.supported(types) and not iq.supported_precise(types):
        pytest.skip(f"routed library without {types}")
    rng = np.random.default_rng(1033)
    torch.manual_seed(1033)
    weights, dense, pointers = bank(gate, down, rng)
    for tokens in (1, 3, 9):
        x = torch.randn(tokens, HIDDEN, device="cuda").to(torch.bfloat16)
        ids = torch.tensor(np.stack([rng.permutation(EXPERTS)[:TOPK] for _ in range(tokens)]), dtype=torch.int32, device="cuda")
        probabilities = torch.softmax(torch.randn(tokens, TOPK, device="cuda"), -1)
        ref = reference(dense, x, ids, probabilities)
        if iq.supported(types):
            out = iq.forward(x, ids, probabilities, pointers, INTER, types, None)
            chain = mmvq_chain(weights, (gate, down), x, ids, probabilities)
            assert torch.isfinite(out).all() and relative(out, chain) < 1e-2, (types, tokens, relative(out, chain))  # SwiGLU rounding flips a few 8-bit codes: 0.3-0.4 %; a structural error is of order 1
        if iq.supported_precise(types):
            precise = iq.forward_precise(x, ids, probabilities, pointers, INTER, types)
            assert relative(precise, ref) < 2e-5, (types, tokens, relative(precise, ref))
            for row in range(tokens):  # a row's result does not depend on the other rows of the pass
                alone = iq.forward_precise(x[row:row + 1], ids[row:row + 1], probabilities[row:row + 1], pointers, INTER, types)
                assert torch.equal(alone[0], precise[row]), (types, tokens, row)
            if tokens == 3:
                out, mid = torch.empty(tokens, HIDDEN, device="cuda"), torch.empty(tokens * TOPK, INTER, device="cuda")
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    iq.forward_precise(x, ids, probabilities, pointers, INTER, types, out=out, mid=mid)
                x.mul_(.5)
                graph.replay()
                assert torch.equal(out, iq.forward_precise(x, ids, probabilities, pointers, INTER, types))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an NVIDIA or AMD GPU")
@pytest.mark.parametrize("kind", (8, 13, 14, 23))
def test_shared_quantization_and_swiglu(kind):
    if not kernels.has_quantize_mmvq():
        pytest.skip("package without quantize_mmvq")
    name = gguf.GGMLQuantizationType(kind).name
    rng = np.random.default_rng(kind)
    (gate, _), (up, _) = blocks(INTER, HIDDEN, kind, rng), blocks(INTER, HIDDEN, kind, rng)
    gate, up, shape = gate.reshape(-1), up.reshape(-1), (INTER, HIDDEN)
    device = torch.cuda.current_device()
    for dtype in (torch.bfloat16, torch.float16):
        for rows in (1, 2, 3, 4):
            if not kernels.supports_linear_fusions(name, rows, device):
                continue
            x = (torch.randn(rows, HIDDEN, device="cuda") * .5).to(dtype)
            shared = kernels.quantize_mmvq(x, HIDDEN)
            for weight in (gate, up):
                assert torch.equal(kernels.linear(weight, name, shape, x, None, dtype, fused_output=True, prequantized=shared),
                                   kernels.linear(weight, name, shape, x, None, dtype, fused_output=True)), (name, dtype, rows)
            if not kernels.linear_swiglu_supported(name, rows, device):
                continue
            fused = kernels.linear_swiglu(up, gate, name, shape, x, dtype)
            assert torch.equal(fused, kernels.linear_swiglu(up, gate, name, shape, x, dtype, prequantized=shared)), (name, dtype, rows)
            separate = F.silu(kernels.linear(gate, name, shape, x, None, torch.float32, fused_output=True)) * kernels.linear(up, name, shape, x, None, torch.float32, fused_output=True)
            torch.testing.assert_close(fused.float(), separate, atol=2e-2 * float(separate.abs().max()), rtol=2e-2)
            for row in range(rows):
                assert torch.equal(fused[row], kernels.linear_swiglu(up, gate, name, shape, x[row:row + 1], dtype)[0]), (name, dtype, rows, row)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
