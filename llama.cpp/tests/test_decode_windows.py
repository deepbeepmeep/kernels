# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE-WanGP.txt)
"""The 1.0.34 paths of decoding windows (a decoding step, the verification of speculative drafts: 1 to 8 rows), on random finite blocks:
- the row limit of the short-batch kernels (set_mmvq_max_rows) with row invariance: every row of a 2 to 8 row linear equals that row computed alone, bit for
  bit, in the formats whose tables send 5 to 8 rows to the batch kernels as in the others; the fused SwiGLU linear of 5 to 8 rows likewise, in the formats
  that have it (Q8_0, Q5_K, Q6_K), the others keeping 1 to 4 rows;
- the precise routed experts with several rows per warp (a negative down value in warps): the bits of the one-row-per-warp kernel;
- the NVFP4 routed experts (nvfp4_moe, nvfp4_moe_stage) against a float64 computation decoded here from the same bytes, each row as the row alone, the
  two stages as the single call.
The short-batch kernels are forced (LLAMACPP_GGUF_SHORT_BATCH=native). Run on the target GPU: python tests/test_decode_windows.py (or with pytest)."""
import os

os.environ["LLAMACPP_GGUF_SHORT_BATCH"] = "native"
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

gguf = pytest.importorskip("gguf")
import llamacpp_gguf_cuda as kernels  # noqa: E402
from llamacpp_gguf_cuda import routed_iq as iq  # noqa: E402

NAMES = {8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 23: "IQ4_XS"}
F16 = {8: (0,), 12: (0, 2), 13: (0, 2), 14: (208,), 23: (0,), 16: (0,), 17: (0,), 22: (0,), 18: (0,), 21: (0,)}  # byte offsets of each block's float16 scales
NVIDIA = torch.cuda.is_available() and torch.version.hip is None
same = lambda a, b: a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16 if a.element_size() == 2 else torch.int32), b.contiguous().view(torch.int16 if b.element_size() == 2 else torch.int32))


def blocks(rows, columns, kind, rng):
    """Random blocks with small finite float16 scales: raw rows (uint8, CUDA) and their float64 values."""
    qtype = gguf.GGMLQuantizationType(kind)
    width, size = gguf.GGML_QUANT_SIZES[qtype]
    raw = rng.integers(0, 256, size=(rows * columns // width, size), dtype=np.uint8)
    for offset in F16[kind]:
        raw[:, offset:offset + 2] = (0.004 * rng.uniform(.4, 1.2, len(raw))).astype(np.float16).view(np.uint8).reshape(-1, 2)
    dense = gguf.quants.dequantize(raw, qtype).astype(np.float64).reshape(rows, columns)
    return torch.from_numpy(raw.reshape(rows, -1)).cuda(), torch.from_numpy(dense).cuda()


@pytest.fixture
def windows():
    """The settings of a model that decodes windows of up to 8 rows, restored afterwards (they are the process')."""
    if not NVIDIA or not kernels.has_mmvq_max_rows() or not kernels.has_mmvq_row_invariance():
        pytest.skip("needs an NVIDIA GPU and a build with the row limit")
    kernels.set_mmvq_max_rows(8)
    kernels.set_mmvq_row_invariant(True)
    yield
    kernels.set_mmvq_max_rows(0)
    kernels.set_mmvq_row_invariant(False)


@pytest.mark.skipif(not NVIDIA, reason="requires an NVIDIA GPU")
def test_row_limit_setting():
    if not kernels.has_mmvq_max_rows():
        pytest.skip("build without the row limit")
    assert kernels.mmvq_max_rows() == 0, "the row limit must be off by default"
    for asked, kept in ((5, 5), (20, 8), (-3, 0), (0, 0)):
        kernels.set_mmvq_max_rows(asked)
        assert kernels.mmvq_max_rows() == kept


@pytest.mark.parametrize("kind", (8, 12, 13, 14, 23))
def test_rows_as_alone(windows, kind):
    rng, name = np.random.default_rng(1034 + kind), NAMES[kind]
    torch.manual_seed(kind)
    for out, inp in ((1024, 2048), (2048, 512), (768, 4096)):
        raw = blocks(out, inp, kind, rng)[0].reshape(-1)
        for dtype in (torch.bfloat16, torch.float32):
            x = (torch.randn(8, inp, device="cuda") * .5).to(torch.bfloat16)
            alone = torch.cat([kernels.linear(raw, name, (out, inp), x[r:r + 1], None, dtype) for r in range(8)])
            assert torch.isfinite(alone).all() and float(alone.float().abs().max()) > 0
            for rows in range(2, 9):
                assert same(kernels.linear(raw, name, (out, inp), x[:rows], None, dtype), alone[:rows]), (name, out, inp, dtype, rows)


@pytest.mark.parametrize("kind", (8, 13, 14, 23))
def test_swiglu_rows_as_alone(windows, kind):
    rng, name, device = np.random.default_rng(2034 + kind), NAMES[kind], torch.cuda.current_device()
    torch.manual_seed(kind)
    inter, hidden = 512, 2048
    gate, up = blocks(inter, hidden, kind, rng)[0].reshape(-1), blocks(inter, hidden, kind, rng)[0].reshape(-1)
    checked, wide = 0, name in ("Q8_0", "Q5_K", "Q6_K")
    assert kernels.linear_swiglu_rows(name) == (8 if wide else 4)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        x = (torch.randn(8, hidden, device="cuda") * .5).to(torch.bfloat16)
        for rows in range(1, 9):
            if not kernels.linear_swiglu_supported(name, rows, device):
                assert rows > 4 and not wide, (name, rows)
                continue
            fused = kernels.linear_swiglu(up, gate, name, (inter, hidden), x[:rows], dtype)
            assert torch.isfinite(fused).all()
            for row in range(rows):
                assert same(fused[row:row + 1], kernels.linear_swiglu(up, gate, name, (inter, hidden), x[row:row + 1], dtype)), (name, dtype, rows, row)
            separate = F.silu(kernels.linear(gate, name, (inter, hidden), x[:rows], None, torch.float32, fused_output=True)) * kernels.linear(up, name, (inter, hidden), x[:rows], None, torch.float32, fused_output=True)
            torch.testing.assert_close(fused.float(), separate, atol=2e-2 * float(separate.abs().max()), rtol=2e-2)
            checked += rows > 4
    assert bool(checked) == wide, f"SwiGLU linears of 5 to 8 rows for {name}: {checked} served"


@pytest.mark.skipif(not NVIDIA, reason="requires an NVIDIA GPU")
@pytest.mark.parametrize("kind", (8, 12, 13, 14, 23, 16, 17, 22, 18, 21))  # the grid formats: libraries with iq_exact_grid_formats
def test_down_rows_per_warp(kind):
    types = (kind, kind, kind)
    if not iq.supports_down_many() or not iq.supported_precise(types):
        pytest.skip("routed library without the multi-row down kernel")
    rng = np.random.default_rng(3034 + kind)
    torch.manual_seed(kind)
    for hidden, inter, topk, experts in ((512, 256, 2, 4), (1024, 512, 8, 12), (512, 1024, 4, 6)):
        weights = [(blocks(inter, hidden, kind, rng), blocks(inter, hidden, kind, rng), blocks(hidden, inter, kind, rng)) for _ in range(experts)]
        pointers = torch.tensor([[w[0].data_ptr() for w in expert] for expert in weights], dtype=torch.int64, device="cuda")
        dense = [tuple(w[1] for w in expert) for expert in weights]
        for tokens in (1, 3, 8):
            x = torch.randn(tokens, hidden, device="cuda").to(torch.bfloat16)
            ids = torch.tensor(np.stack([rng.permutation(experts)[:topk] for _ in range(tokens)]), dtype=torch.int32, device="cuda")
            probabilities = torch.softmax(torch.randn(tokens, topk, device="cuda"), -1)
            plain = iq.forward_precise(x, ids, probabilities, pointers, inter, types)
            ref = torch.zeros(tokens, hidden, dtype=torch.float64, device="cuda")
            for expert, (g, u, d) in enumerate(dense):
                ref += ((F.silu(x.double() @ g.T) * (x.double() @ u.T)) @ d.T) * ((ids == expert) * probabilities).sum(1).double()[:, None]
            assert float((plain.double() - ref).norm() / ref.norm()) < 2e-5
            for rows in (1, 2, 4, 8, 13):
                many = iq.forward_precise(x, ids, probabilities, pointers, inter, types, warps=(4, -rows))
                assert same(many, plain), (NAMES[kind], hidden, inter, topk, tokens, rows)
            if tokens == 3:  # graph replay
                out, mid = torch.empty(tokens, hidden, device="cuda"), torch.empty(tokens * topk, inter, device="cuda")
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    iq.forward_precise(x, ids, probabilities, pointers, inter, types, out=out, mid=mid, warps=(4, -4))
                x.mul_(.5)
                graph.replay()
                assert same(out, iq.forward_precise(x, ids, probabilities, pointers, inter, types))


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_nvfp4(codes, scales, factor):
    """float64 [rows, columns] of one matrix: two E2M1 codes per byte (the even column in the low nibble), an E4M3 scale per 16 columns, a factor."""
    values = torch.tensor(E2M1 + tuple(-value for value in E2M1), dtype=torch.float64, device=codes.device)
    values = torch.stack((values[(codes & 15).long()], values[(codes >> 4).long()]), dim=-1).flatten(-2)
    return values * scales.view(torch.float8_e4m3fn).double().repeat_interleave(16, dim=-1) * factor.double()


@pytest.mark.skipif(not NVIDIA or torch.cuda.get_device_capability() < (8, 9), reason="requires an NVIDIA GPU of compute capability 8.9 or later")
def test_nvfp4_experts():
    if not iq.supports_nvfp4_moe():
        pytest.skip("routed library without the NVFP4 experts")
    hidden, intermediate, topk, experts, device = 2048, 512, 8, 24, torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(1034)
    block_scales = lambda shape: (torch.randint(4, 10, shape, generator=generator, device=device) << 3 | torch.randint(0, 8, shape, generator=generator, device=device)).to(torch.uint8)
    codes_in = torch.randint(0, 256, (experts, 2 * intermediate, hidden // 2), dtype=torch.uint8, generator=generator, device=device)  # gate and up rows interleaved
    codes_down = torch.randint(0, 256, (experts, hidden, intermediate // 2), dtype=torch.uint8, generator=generator, device=device)
    scales_in, scales_down = block_scales((experts, 2 * intermediate, hidden // 16)), block_scales((experts, hidden, intermediate // 16))
    factors = (torch.rand(experts, 2, generator=generator, device=device) * 0.02 + 0.005).float()
    factors_in, factors_down = factors[:, 0].contiguous(), factors[:, 1].contiguous()
    pointers = torch.tensor([[t[e].data_ptr() for t in (codes_in, codes_down, scales_in, scales_down, factors_in, factors_down)] for e in range(experts)], dtype=torch.int64, device=device)

    def reference(x, ids, probabilities):
        out = torch.zeros(x.shape[0], hidden, dtype=torch.float64, device=device)
        for token in range(x.shape[0]):
            for slot in range(topk):
                expert = int(ids[token, slot])
                projected = decode_nvfp4(codes_in[expert], scales_in[expert], factors[expert, 0]) @ x[token].double()
                gate, up = projected[0::2], projected[1::2]
                out[token] += probabilities[token, slot].double() * (decode_nvfp4(codes_down[expert], scales_down[expert], factors[expert, 1]) @ (gate * torch.sigmoid(gate) * up))
        return out

    def routing(rows):
        ids = torch.stack([torch.randperm(experts // 2, generator=generator, device=device)[:topk] for _ in range(rows)]).to(torch.int32)  # experts shared by the rows of a window
        return ids, torch.softmax(torch.randn(rows, topk, generator=generator, device=device), -1)

    worst = lambda got, want: float((got.double() - want).abs().max() / want.abs().max())
    for rows in (1, 3, 4, 8, 11):
        x = torch.randn(rows, hidden, generator=generator, device=device) * 0.7
        ids, probabilities = routing(rows)
        want = reference(x, ids, probabilities)
        for parts, bound in ((1, 2e-2), (2, 1e-4), (3, 5e-6)):  # float32 activations carried as 1, 2 or 3 BF16 parts
            got = iq.nvfp4_moe(x, ids, probabilities, pointers, intermediate, parts=parts)
            assert torch.isfinite(got).all() and worst(got, want) < bound, (rows, parts, worst(got, want))
            alone = torch.cat([iq.nvfp4_moe(x[r:r + 1], ids[r:r + 1], probabilities[r:r + 1], pointers, intermediate, parts=parts) for r in range(rows)])
            assert same(got, alone), (rows, parts)
        if rows > 8 or not iq.supports_nvfp4_moe_stages():
            continue
        x16 = x.to(torch.bfloat16)
        for parts in (1, 3):
            scratch = lambda: torch.zeros(8 * topk, parts, intermediate, dtype=torch.bfloat16, device=device)
            one_call = iq.nvfp4_moe(x16.float(), ids, probabilities, pointers, intermediate, parts=parts, bf16_rows=iq.supports_nvfp4_moe_bf16_rows())
            both = iq.nvfp4_moe_stage(3, x16, ids, probabilities, pointers, intermediate, scratch(), torch.zeros(rows, hidden, device=device), parts=parts)
            act, counts = scratch(), torch.zeros(experts, dtype=torch.int32, device=device)
            iq.nvfp4_moe_stage(1, x16, ids, probabilities, pointers, intermediate, act, parts=parts, counts=counts)
            second = iq.nvfp4_moe_stage(2, x16, ids, probabilities, pointers, intermediate, act, torch.zeros(rows, hidden, device=device), parts=parts)
            assert same(both, one_call) and same(second, both), (rows, parts)
            assert torch.equal(counts, torch.bincount(ids.flatten().long(), minlength=experts).to(torch.int32))
    torch.cuda.synchronize()


@pytest.mark.skipif(not NVIDIA, reason="requires an NVIDIA GPU")
@pytest.mark.parametrize("kind", (8, 12, 13, 14, 23, 16, 17, 22, 18, 21))  # the grid formats: libraries with iq_exact_grid_formats
def test_precise_stages_with_pairs(kind):
    """The gate / up and down launches apart, part of the experts computed elsewhere: their pairs, read in their slots, give the bits of the pass that has every expert."""
    types = (kind, kind, kind)
    if not iq.supports_precise_stages() or not iq.supported_precise(types):
        pytest.skip("routed library without the staged precise experts")
    rng = np.random.default_rng(4034 + kind)
    torch.manual_seed(kind)
    for hidden, inter, topk, experts in ((512, 256, 2, 4), (1024, 512, 8, 12)):
        weights = [(blocks(inter, hidden, kind, rng), blocks(inter, hidden, kind, rng), blocks(hidden, inter, kind, rng)) for _ in range(experts)]
        pointers = torch.tensor([[w[0].data_ptr() for w in expert] for expert in weights], dtype=torch.int64, device="cuda")
        for tokens in (1, 3, 8):
            x = torch.randn(tokens, hidden, device="cuda").to(torch.bfloat16)
            ids = torch.tensor(np.stack([rng.permutation(experts)[:topk] for _ in range(tokens)]), dtype=torch.int32, device="cuda")
            probabilities = torch.softmax(torch.randn(tokens, topk, device="cuda"), -1).contiguous()
            whole = iq.forward_precise(x, ids, probabilities, pointers, inter, types)
            elsewhere = torch.from_numpy(rng.random(experts) < .5).cuda()
            partial = pointers.clone()
            partial[elsewhere] = 0
            pairs = torch.zeros(tokens * topk, hidden, device="cuda")
            for token in range(tokens):  # a pair alone: its down rows times its probability
                for slot in range(topk):
                    if elsewhere[ids[token, slot]]:
                        pairs[token * topk + slot] = iq.forward_precise(x[token:token + 1], ids[token:token + 1, slot:slot + 1], probabilities[token:token + 1, slot:slot + 1], pointers, inter, types)[0]
            for address, rows in ((pointers, None), (partial, pairs)):
                for warps in ((4, 1), (4, -4)):
                    if warps[1] < 0 and not iq.supports_down_many():
                        continue
                    out, mid = torch.empty(tokens, hidden, device="cuda"), torch.empty(tokens * topk, inter, device="cuda")
                    iq.forward_precise_stage(1, x, ids, probabilities, address, inter, types, out, mid, warps)
                    iq.forward_precise_stage(2, x, ids, probabilities, address, inter, types, out, mid, warps, pairs=rows)
                    assert same(out, whole), (NAMES[kind], hidden, inter, topk, tokens, warps, rows is not None)


@pytest.mark.skipif(not NVIDIA, reason="requires an NVIDIA GPU")
def test_precise_exp():
    """The exp of the precise experts: the float64 exp rounded to float32, for every value tried."""
    if not iq.supports_precise_stages():
        pytest.skip("routed library without the staged precise experts")
    rng = np.random.default_rng(34)
    edges = np.array([0.0, -0.0, 88.7, 88.75, 88.8, -103.9, -104.0, -104.1, 1e-30, -1e-30, np.inf, -np.inf], dtype=np.float32)
    values = np.concatenate([rng.uniform(-110, 95, 1_000_000).astype(np.float32), rng.normal(0, 4, 1_000_000).astype(np.float32), edges])
    with np.errstate(over="ignore"):
        expected = np.exp(values.astype(np.float64)).astype(np.float32)
    result = iq.precise_exp(torch.from_numpy(values).cuda()).cpu().numpy()
    assert np.array_equal(result.view(np.int32), expected.view(np.int32))


@pytest.mark.skipif(not NVIDIA, reason="requires an NVIDIA GPU")
def test_precise_nvfp4_rows():
    """NVFP4 row banks with the precise sums: against float64, and with part of the experts given as pairs (the bits of the pass that has every expert)."""
    if not getattr(iq, "supports_precise_nvfp4", lambda: False)():
        pytest.skip("routed library without the precise NVFP4 rows")
    rng = np.random.default_rng(1034)
    torch.manual_seed(34)
    hidden, inter, topk, experts = 512, 256, 4, 6
    scales = lambda *shape: torch.from_numpy(((rng.integers(4, 9, shape) << 3) | rng.integers(0, 8, shape)).astype(np.uint8)).cuda()  # 2^-3 to 2^1
    w13, w2 = torch.randint(0, 256, (experts, 2 * inter, hidden // 2), dtype=torch.uint8, device="cuda"), torch.randint(0, 256, (experts, hidden, inter // 2), dtype=torch.uint8, device="cuda")
    s13, s2 = scales(experts, 2 * inter, hidden // 16), scales(experts, hidden, inter // 16)
    f13, f2 = torch.rand(experts, 1, device="cuda") * .02 + .01, torch.rand(experts, 1, device="cuda") * .02 + .01
    pointers = torch.tensor([[t[e].data_ptr() for t in (w13, w2, s13, s2, f13, f2)] for e in range(experts)], dtype=torch.int64, device="cuda")
    dense = [(decode_nvfp4(w13[e], s13[e], f13[e]), decode_nvfp4(w2[e], s2[e], f2[e])) for e in range(experts)]
    run = lambda stage, x, ids, p, table, out, mid, warps=(4, 1), pairs=None: iq.forward_precise_nvfp4_stage(stage, x, ids.contiguous(), p.contiguous(), table, inter, out, mid, warps, pairs)
    for tokens in (1, 3, 8):
        x = torch.randn(tokens, hidden, device="cuda").to(torch.bfloat16)
        ids = torch.tensor(np.stack([rng.permutation(experts)[:topk] for _ in range(tokens)]), dtype=torch.int32, device="cuda")
        probabilities = torch.softmax(torch.randn(tokens, topk, device="cuda"), -1)
        scratch = lambda rows=tokens, slots=topk: (torch.empty(rows, hidden, device="cuda"), torch.empty(rows * slots, inter, device="cuda"))
        whole = run(3, x, ids, probabilities, pointers, *scratch()).clone()
        ref = torch.zeros(tokens, hidden, dtype=torch.float64, device="cuda")
        for expert, (gate_up, down) in enumerate(dense):
            ref += ((F.silu(x.double() @ gate_up[0::2].T) * (x.double() @ gate_up[1::2].T)) @ down.T) * ((ids == expert) * probabilities).sum(1).double()[:, None]
        assert float((whole.double() - ref).norm() / ref.norm()) < 2e-5
        elsewhere = torch.from_numpy(rng.random(experts) < .5).cuda()
        partial = pointers.clone()
        partial[elsewhere] = 0
        pairs = torch.zeros(tokens * topk, hidden, device="cuda")
        for token in range(tokens):  # a pair alone: its down rows times its factor and its probability
            for slot in range(topk):
                if elsewhere[ids[token, slot]]:
                    pairs[token * topk + slot] = run(3, x[token:token + 1], ids[token:token + 1, slot:slot + 1], probabilities[token:token + 1, slot:slot + 1], pointers, *scratch(1, 1))[0]
        for inputs in (x, x.float()):
            for warps in ((4, 1), (8, 2)):
                out, mid = scratch()
                run(1, inputs, ids, probabilities, partial, out, mid, warps)
                run(2, inputs, ids, probabilities, partial, out, mid, warps, pairs)
                assert same(out, whole), (tokens, warps, inputs.dtype)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
