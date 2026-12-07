// Copyright (c) 2026 DeepBeepMeep. See LICENSE-WanGP.txt.
// Port of qwengine's NVFP4 MoE decode / verify kernels (Apache-2.0, https://github.com/satellitedown/qwengine, src/kernels/moe/moe_decode.cu, itself adapted
// from ingine) to WanGP's NVFP4 row banks (shared/kernels/expert_rows_triton.py: a pointer table per expert, codes + E4M3 scales + float32 factors, gate and up
// rows interleaved). Same structure: a gate / up kernel per (16-row tile, slot) whose duplicate slots end at once (each distinct expert of a window computed once,
// for every token routed to it, the tokens as the N dimension of BF16 MMAs, a per-lane permutation of K), and a down kernel per 16 output rows that builds the
// window's list of distinct experts itself, reads the routing and stages its first weights before its PDL wait, walks the experts 4 at a time with the next
// ones loading, and sums each token's slots by their weights in its epilogue. Differences: the expert addresses come from the pointer table (MMGP's placement);
// E2M1 is converted through FP16 (CUDA 13.1 has no BF16 form), and PARTS = 3 carries the float32 activations as their three exact BF16 parts (split as the gate / up kernel loads them), each step summed
// from zero on the tensor cores then in float32 (WanGP's float32 contract); PARTS = 1 rounds them to BF16 as qwengine does. Each token is an MMA column of its
// own and its slots are added in order: a token's results do not depend on the window.
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
namespace nvfp4_moe {

constexpr int H = 2048, I = 512, TOPK = 8, MAXM = 8, TILE = 16;
constexpr int UP_WARPS = 4, UP_ITERS = (H / 128) / UP_WARPS;
constexpr int DOWN_GROUPS = I / 128, DOWN_PAR = 4, DOWN_WARPS = DOWN_GROUPS * DOWN_PAR;

__device__ __forceinline__ uint64_t evict_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint4 ld_stream(const void * p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint16_t ld_scale2(const void * p, uint64_t pol) {
    uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint4 ld_dep(const void * p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ int ld_settled(const int * p) {  // written by a grid complete before this one could launch: past L1
    int v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

struct Chunk { uint4 q; uint16_t s; };  // 32 E2M1 codes (the even column in the low nibble), 2 E4M3 block scales

__device__ __forceinline__ Chunk load_chunk(const uint8_t * codes, const uint8_t * scales, int c, uint64_t pol) {
    return Chunk{ld_stream(codes + 16 * c, pol), ld_scale2(scales + 2 * c, pol)};
}

// a chunk's 32 values times their block scales as 16 BF16 pairs, exact (E2M1 x E4M3: at most 7 significant bits)
__device__ __forceinline__ void decode(const Chunk & ch, uint32_t (&o)[16]) {
    uint32_t s2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(s2) : "h"(ch.s));
    const float2 sf = __half22float2(*reinterpret_cast<const __half2 *>(&s2));
    const uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    const __half2 slo = __float2half2_rn(sf.x), shi = __float2half2_rn(sf.y);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t h[4];
        asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %4;\n"
            "cvt.rn.f16x2.e2m1x2 %0, b0;\ncvt.rn.f16x2.e2m1x2 %1, b1;\ncvt.rn.f16x2.e2m1x2 %2, b2;\ncvt.rn.f16x2.e2m1x2 %3, b3;\n}"
            : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(words[w]));
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float2 f = __half22float2(__hmul2(*reinterpret_cast<const __half2 *>(&h[b]), w < 2 ? slo : shi));
            const __nv_bfloat162 p = __floats2bfloat162_rn(f.x, f.y);
            o[4 * w + b] = *reinterpret_cast<const uint32_t *>(&p);
        }
    }
#else  // a byte permutation looks up 4 codes' BF16 bytes at once (magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6), the signs moved to the high bytes
    const __nv_bfloat162 slo = __float2bfloat162_rn(sf.x), shi = __float2bfloat162_rn(sf.y);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t codes = (words[w] >> (16 * half)) & 0xFFFF, selector = codes & 0x7777;
            const uint32_t low = __byte_perm(0xC0800000u, 0xC0804000u, selector), signs = ((codes & 0x8) << 4) | ((codes & 0x80) << 8) | ((codes & 0x800) << 12) | ((codes & 0x8000) << 16);
            const uint32_t high = __byte_perm(0x3F3F3F00u, 0x40404040u, selector) | signs;
            const uint32_t pairs[2] = {__byte_perm(low, high, 0x5140), __byte_perm(low, high, 0x7362)};
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const __nv_bfloat162 p = __hmul2(*reinterpret_cast<const __nv_bfloat162 *>(&pairs[b]), w < 2 ? slo : shi);
                o[4 * w + 2 * half + b] = *reinterpret_cast<const uint32_t *>(&p);
            }
        }
    }
#endif
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<int PARTS> struct Frag {
    Chunk r0, r1;            // rows g and g + 8
    uint32_t x[PARTS][16];   // token g's 32 activations (each part)
};

template<int K, int PARTS> __device__ __forceinline__ void load_w(Frag<PARTS> & f, const uint8_t * codes, const uint8_t * scales, int c, uint64_t pol) {
    f.r0 = load_chunk(codes, scales, c, pol);
    f.r1 = load_chunk(codes + 8 * (K / 2), scales + 8 * (K / 16), c, pol);
}

// token g's 32 activations of chunk c, each part a plane of `stride` BF16 values (nullptr: zeros)
template<int PARTS> __device__ __forceinline__ void load_x(Frag<PARTS> & f, const __nv_bfloat16 * row, int stride, int c) {
#pragma unroll
    for (int p = 0; p < PARTS; ++p) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = row ? ld_dep(reinterpret_cast<const uint8_t *>(row + int64_t(p) * stride + 32 * c) + 16 * v) : make_uint4(0, 0, 0, 0);
            f.x[p][4 * v] = q.x; f.x[p][4 * v + 1] = q.y; f.x[p][4 * v + 2] = q.z; f.x[p][4 * v + 3] = q.w;
        }
    }
}

// ZERO: the step's products summed from zero on the tensor cores, then added in float32 (always for several parts; for one part, the same sums as several parts whose
// others are zero: activations that hold BF16 values under the float32 contract)
template<int PARTS, bool ZERO = (PARTS > 1)> __device__ __forceinline__ void mma_frag(const Frag<PARTS> & f, float (&d)[4]) {
    uint32_t a[16], b[16];
    decode(f.r0, a);
    decode(f.r1, b);
    if constexpr (!ZERO) {
#pragma unroll
        for (int i = 0; i < 8; ++i) mma_bf16(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], f.x[0][2 * i], f.x[0][2 * i + 1]);
    } else {  // the parts summed from zero (smallest first), then added in float32
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = PARTS - 1; p >= 0; --p)
#pragma unroll
            for (int i = 0; i < 8; ++i) mma_bf16(c, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], f.x[p][2 * i], f.x[p][2 * i + 1]);
#pragma unroll
        for (int v = 0; v < 4; ++v) d[v] += c[v];
    }
}

__device__ __forceinline__ uint64_t slot_mask(int e, int lo, int hi) {
    const uint32_t m0 = __ballot_sync(0xffffffffu, lo == e), m1 = __ballot_sync(0xffffffffu, hi == e);
    return uint64_t(m0) | (uint64_t(m1) << 32);
}

// a float32 value as PARTS BF16 values (their sum: the value exactly for PARTS = 3)
template<int PARTS> __device__ __forceinline__ void parts_of(float v, __nv_bfloat16 (&out)[PARTS]) {
#pragma unroll
    for (int p = 0; p < PARTS; ++p) {
        out[p] = __float2bfloat16_rn(v);
        v -= __bfloat162float(out[p]);
    }
}

// token g's 32 float32 activations of chunk c, each split into its PARTS BF16 values on the way (nullptr: zeros)
template<int PARTS> __device__ __forceinline__ void load_xf(Frag<PARTS> & f, const float * row, int c) {
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const uint4 q = row ? ld_dep(reinterpret_cast<const uint8_t *>(row + 32 * c) + 16 * v) : make_uint4(0, 0, 0, 0);
        const float values[4] = {__uint_as_float(q.x), __uint_as_float(q.y), __uint_as_float(q.z), __uint_as_float(q.w)};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __nv_bfloat16 a[PARTS], b[PARTS];
            parts_of<PARTS>(values[2 * h], a);
            parts_of<PARTS>(values[2 * h + 1], b);
#pragma unroll
            for (int p = 0; p < PARTS; ++p) {
                const __nv_bfloat162 pair = __halves2bfloat162(a[p], b[p]);
                f.x[p][2 * v + h] = *reinterpret_cast<const uint32_t *>(&pair);
            }
        }
    }
}

// token g's activations of chunk c: 32 float32 values split into parts, or (B16, one part) 32 BF16 values as they are
template<int PARTS, bool B16> __device__ __forceinline__ void load_xr(Frag<PARTS> & f, const float * row, int c) {
    if constexpr (B16) load_x<PARTS>(f, reinterpret_cast<const __nv_bfloat16 *>(row), 0, c);
    else load_xf<PARTS>(f, row, c);
}

// Gate and up rows [16 tile, 16 tile + 16) of the expert of a slot, for every token routed to it (its first slot only): act[(token, slot)] = silu(gate) * up.
// XPARTS: the BF16 parts the input rows are read as (1 when they hold BF16 values: the same sums as PARTS parts, half or a third of the tensor-core work);
// XB16: x is a BF16 array (XPARTS 1). counts: when given, counts[expert] += the (token, slot) pairs routed to it (integer adds: any order).
template<int PARTS, int XPARTS = PARTS, bool XB16 = false>
__global__ void __launch_bounds__(UP_WARPS * 32, 6) up(const float * x, const int * ids, const uint64_t * ptr, int stride, int M, __nv_bfloat16 * act, int * counts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    return;  // images of older GPUs: never launched (the entry points refuse compute capabilities below 8.9)
#else
    __shared__ float red[UP_WARPS][32][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, tile = blockIdx.x, slot = blockIdx.y, nslots = M * TOPK;
    wgp_pdl_wait();
    wgp_pdl_launch();  // after the wait: the routing is complete when the down kernel reads it early
    const int lo = lane < nslots ? ids[lane] : -1, hi = lane + 32 < nslots ? ids[lane + 32] : -1, e = ids[slot];
    const uint64_t mask = slot_mask(e, lo, hi);
    if (e < 0 || __ffsll((long long)mask) - 1 != slot) return;
    if (counts && tile == 0 && threadIdx.x == 0) atomicAdd(counts + e, __popcll(mask));
    const uint64_t * entry = ptr + int64_t(e) * stride;
    const uint8_t * codes = (const uint8_t *)entry[0], * scales = (const uint8_t *)entry[2];
    if (!codes) return;  // no GPU copy: computed elsewhere (the down kernel skips it)
    const float factor = *(const float *)entry[4];
    const int64_t row = int64_t(tile) * TILE + g;
    const bool on = g < M && ((mask >> (8 * g)) & 0xffu);
    const float * xrow = on ? x + int64_t(g) * (XB16 ? H / 2 : H) : nullptr;
    const uint64_t pol = evict_first();
    const uint8_t * wrow = codes + row * (H / 2), * wsrow = scales + row * (H / 16);
    Frag<XPARTS> nxt;
    load_w<H, XPARTS>(nxt, wrow, wsrow, 4 * warp + t, pol);
    load_xr<XPARTS, XB16>(nxt, xrow, 4 * warp + t);
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int it = 0; it < UP_ITERS; ++it) {
        const Frag<XPARTS> cur = nxt;
        if (it + 1 < UP_ITERS) {
            const int cn = 4 * (warp + (it + 1) * UP_WARPS) + t;
            load_w<H, XPARTS>(nxt, wrow, wsrow, cn, pol);
            load_xr<XPARTS, XB16>(nxt, xrow, cn);
        }
        mma_frag<XPARTS, (PARTS > 1)>(cur, d);
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < UP_WARPS; ++w)
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += red[w][lane][v];
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] *= factor;
        float u[4];
#pragma unroll
        for (int v = 0; v < 4; ++v) u[v] = __shfl_xor_sync(0xffffffffu, s[v], 4);
        if ((g & 1) == 0) {
            const int p0 = tile * (TILE / 2) + (g >> 1), p1 = p0 + 4;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int token = 2 * t + n;
                uint32_t km = token < M ? uint32_t(mask >> (8 * token)) & 0xffu : 0u;
                if (!km) continue;
                __nv_bfloat16 a0[PARTS], a1[PARTS];
                parts_of<PARTS>(__fdiv_rn(s[n], 1.f + expf(-s[n])) * u[n], a0);
                parts_of<PARTS>(__fdiv_rn(s[2 + n], 1.f + expf(-s[2 + n])) * u[2 + n], a1);
                while (km) {
                    const int k = __ffs(km) - 1;
                    km &= km - 1;
                    __nv_bfloat16 * base = act + int64_t(token * TOPK + k) * PARTS * I;
#pragma unroll
                    for (int p = 0; p < PARTS; ++p) { base[p * I + p0] = a0[p]; base[p * I + p1] = a1[p]; }
                }
            }
        }
    }
#endif
}

// Output rows [16 tile, 16 tile + 16) of every token: the sum over its slots of their weights times the down rows' dots with their activations, the window's
// distinct experts DOWN_PAR at a time. state: when given, the sum is not written to out but added into the residual streams with the shared expert's output:
// state[token][stream][row] += (sum + shared[token][row]) * weights[token][stream] (one fused multiply-add a stream, as WanGP's combine kernel).
template<int MaxM, int PARTS>
__global__ void __launch_bounds__(DOWN_WARPS * 32) down(const __nv_bfloat16 * act, const int * ids, const float * probs, const uint64_t * ptr, int stride, int M, float * out,
                                                        float * state, const float * weights, const float * shared, int streams) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    return;  // images of older GPUs: never launched (the entry points refuse compute capabilities below 8.9)
#else
    constexpr int STAGES = 2, YSTRIDE = TILE + 2;
    __shared__ float part[STAGES][DOWN_WARPS][32][4];
    __shared__ float ybuf[MaxM][TOPK][YSTRIDE];
    __shared__ int uexp[TOPK * MaxM];
    __shared__ unsigned long long umask[TOPK * MaxM];
    __shared__ int nuniq;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, tile = blockIdx.x, nslots = M * TOPK;
    for (int i = threadIdx.x; i < MaxM * TOPK * YSTRIDE; i += blockDim.x) (&ybuf[0][0][0])[i] = 0.f;  // slots of experts without a GPU copy add nothing
    if (warp == 0) {
        // the routing read before the wait: the gate / up kernel lets this one launch only after its own wait for it
        const int lo = lane < nslots ? ld_settled(ids + lane) : -1, hi = (MaxM > 4 && lane + 32 < nslots) ? ld_settled(ids + lane + 32) : -1;
        uint64_t remaining = nslots == 64 ? ~0ull : ((1ull << nslots) - 1);
        int u = 0;
        while (remaining) {
            const int s = __ffsll((long long)remaining) - 1;
            const int e = __shfl_sync(0xffffffffu, s < 32 ? lo : hi, s & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            remaining &= ~mask;
            if (e >= 0) {
                if (lane == 0) { uexp[u] = e; umask[u] = mask; }
                ++u;
            }
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();
    const int U = nuniq, p = warp / DOWN_GROUPS, c = 4 * (warp % DOWN_GROUPS) + t;
    const uint64_t pol = evict_first();
    auto xrow = [&](int u) -> const __nv_bfloat16 * {
        const uint32_t km = g < M ? uint32_t(umask[u] >> (8 * g)) & 0xffu : 0u;
        return km ? act + int64_t(g * TOPK + __ffs(km) - 1) * PARTS * I : nullptr;
    };
    auto load = [&](int u, Frag<PARTS> & f) {
        const uint64_t * entry = ptr + int64_t(uexp[u]) * stride;
        const uint8_t * codes = (const uint8_t *)entry[1], * scales = (const uint8_t *)entry[3];
        const int64_t row = int64_t(tile) * TILE + g;
        if (codes) load_w<I, PARTS>(f, codes + row * (I / 2), scales + row * (I / 16), c, pol);
        else f.r0 = f.r1 = Chunk{make_uint4(0, 0, 0, 0), 0};
    };
    Frag<PARTS> nxt;
    if (p < U) load(p, nxt);
    wgp_pdl_wait();
    wgp_pdl_launch();
    if (p < U) load_x<PARTS>(nxt, xrow(p), I, c);
    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const Frag<PARTS> cur = nxt;
        const int u = base + p;
        if (u + DOWN_PAR < U) { load(u + DOWN_PAR, nxt); load_x<PARTS>(nxt, xrow(u + DOWN_PAR), I, c); }
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < U) mma_frag<PARTS>(cur, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[stage][warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < DOWN_PAR * 32 && base + (threadIdx.x >> 5) < U) {
            const int pp = threadIdx.x >> 5, uu = base + pp;
            const uint64_t * entry = ptr + int64_t(uexp[uu]) * stride;
            const float wf = entry[1] ? *(const float *)entry[5] : 0.f;
            const uint64_t um = entry[1] ? umask[uu] : 0ull;  // an expert without a GPU copy writes nothing: its act rows were never written (their bits may be NaN, and NaN * 0 is NaN)
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < DOWN_GROUPS; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[stage][pp * DOWN_GROUPS + j][lane][v];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int token = 2 * t + n;
                if (token < MaxM) {
                    uint32_t km = uint32_t(um >> (8 * token)) & 0xffu;
                    while (km) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1;
                        ybuf[token][k][g] = s[n] * wf;
                        ybuf[token][k][g + 8] = s[2 + n] * wf;
                    }
                }
            }
        }
        stage ^= 1;
    }
    __syncthreads();
    if (threadIdx.x < TILE * M) {
        const int r = threadIdx.x & (TILE - 1), n = threadIdx.x / TILE;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) acc = fmaf(probs[n * TOPK + k], ybuf[n][k][r], acc);
        const int64_t column = tile * TILE + r;
        if (state) {
            const float value = __fadd_rn(acc, shared[int64_t(n) * H + column]);
            for (int s = 0; s < streams; ++s) {
                float * place = state + (int64_t(n) * streams + s) * H + column;
                *place = fmaf(value, weights[n * streams + s], *place);
            }
        } else out[int64_t(n) * H + column] = acc;
    }
#endif
}

}  // namespace nvfp4_moe
#endif

// NVFP4 SwiGLU routed experts of a decoding pass or a verification window (see nvfp4_moe), Qwen4's shapes (hidden 2048, intermediate 512, top 8): x float32 [tokens,
// hidden]; ids int32 [tokens, 8]; probs float32 [tokens, 8]; ptr: the expert pointer table [experts, stride] (stride >= 6);
// act BF16 scratch [8 * 8, parts, intermediate]; out float32 [tokens, hidden]. parts: 3 (float32 activations, exact) or 1 (BF16, as qwengine); + 10 when the rows of x
// hold BF16 values: they are read as one part (the same results, less tensor-core work). Windows of more than 8 tokens run by groups of 8. Compute capability 8.9 or later.
IQ_API int iq_nvfp4_moe_bf16_rows() { return 1; }  // this library takes parts + 10
IQ_API int iq_nvfp4_moe(const float * x, const int * ids, const float * probs, const uint64_t * ptr, int stride, void * act, float * out,
                        int tokens, int hidden, int intermediate, int topk, int parts, cudaStream_t stream) {
#if defined(__HIP_PLATFORM_AMD__)
    return -1;
#else
    using namespace nvfp4_moe;
    if (!tokens) return 0;
    int device = 0, major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess
        || cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess || major * 10 + minor < 89) return -1;
    const bool bf16_rows = parts >= 10;
    parts %= 10;
    if (hidden != H || intermediate != I || topk != TOPK || stride < 6 || (parts < 1 || parts > 3)) return -1;
    for (int first = 0; first < tokens; first += MAXM) {
        const int M = tokens - first < MAXM ? tokens - first : MAXM;
        const float * xg = x + int64_t(first) * H;
        const int * ig = ids + first * TOPK;
        const float * pg = probs + first * TOPK;
        float * og = out + int64_t(first) * H;
        __nv_bfloat16 * ac = static_cast<__nv_bfloat16 *>(act);
#define MOE_LAUNCH(P) \
        if (bf16_rows) wgp_launch(up<P, 1>, dim3(2 * I / TILE, M * TOPK), dim3(UP_WARPS * 32), 0, stream, xg, ig, ptr, stride, M, ac, (int *)nullptr); \
        else wgp_launch(up<P>, dim3(2 * I / TILE, M * TOPK), dim3(UP_WARPS * 32), 0, stream, xg, ig, ptr, stride, M, ac, (int *)nullptr); \
        if (M <= 4) wgp_launch(down<4, P>, dim3(H / TILE), dim3(DOWN_WARPS * 32), 0, stream, (const __nv_bfloat16 *)ac, ig, pg, ptr, stride, M, og, (float *)nullptr, (const float *)nullptr, (const float *)nullptr, 0); \
        else wgp_launch(down<MAXM, P>, dim3(H / TILE), dim3(DOWN_WARPS * 32), 0, stream, (const __nv_bfloat16 *)ac, ig, pg, ptr, stride, M, og, (float *)nullptr, (const float *)nullptr, (const float *)nullptr, 0);
        if (parts == 3) { MOE_LAUNCH(3) } else if (parts == 2) { MOE_LAUNCH(2) } else { MOE_LAUNCH(1) }
#undef MOE_LAUNCH
    }
    return (int)cudaGetLastError();
#endif
}

#if !defined(__HIP_PLATFORM_AMD__)
namespace nvfp4_moe {
// the launches of one stage of a pass of M <= 8 tokens; rows: 0 float32 values, 1 float32 copies of BF16 values, 2 BF16 values
template<int P> void launch_stage(int stage, int rows, const float * x, const int * ids, const float * probs, const uint64_t * ptr, int stride, __nv_bfloat16 * act, float * out, int M,
                                  int * counts, float * state, const float * weights, const float * shared, int streams, cudaStream_t stream) {
    const dim3 grid(2 * I / TILE, M * TOPK), block(UP_WARPS * 32);
    if (stage & 1) {
        if (rows == 2) wgp_launch(up<P, 1, true>, grid, block, 0, stream, x, ids, ptr, stride, M, act, counts);
        else if (rows == 1) wgp_launch(up<P, 1>, grid, block, 0, stream, x, ids, ptr, stride, M, act, counts);
        else wgp_launch(up<P>, grid, block, 0, stream, x, ids, ptr, stride, M, act, counts);
    }
    if (stage & 2) {
        if (M <= 4) wgp_launch(down<4, P>, dim3(H / TILE), dim3(DOWN_WARPS * 32), 0, stream, (const __nv_bfloat16 *)act, ids, probs, ptr, stride, M, out, state, weights, shared, streams);
        else wgp_launch(down<MAXM, P>, dim3(H / TILE), dim3(DOWN_WARPS * 32), 0, stream, (const __nv_bfloat16 *)act, ids, probs, ptr, stride, M, out, state, weights, shared, streams);
    }
}
}  // namespace nvfp4_moe
#endif

// One stage of iq_nvfp4_moe for a pass of at most 8 tokens, so that the caller can queue work between the two launches (what the second reads): stage 1 the gate / up
// launch, 2 the down launch, 3 both. parts as iq_nvfp4_moe, + 20 when x is a BF16 array [tokens, hidden] (read as it is). counts (stage 1, or null): int32 [experts],
// counts[expert] += the (token, slot) pairs routed to it. state (stage 2, or null): float32 [tokens, streams, hidden]; the experts' sum is then added into it with the
// shared expert's output instead of written to out: state += (sum + shared [tokens, hidden]) * weights [tokens, streams].
IQ_API int iq_nvfp4_moe_stages() { return 1; }
IQ_API int iq_nvfp4_moe_stage(const void * x, const int * ids, const float * probs, const uint64_t * ptr, int stride, void * act, float * out, int tokens, int hidden, int intermediate,
                              int topk, int parts, int stage, int * counts, float * state, const float * weights, const float * shared, int streams, cudaStream_t stream) {
#if defined(__HIP_PLATFORM_AMD__)
    return -1;
#else
    using namespace nvfp4_moe;
    if (!tokens) return 0;
    int device = 0, major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess
        || cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess || major * 10 + minor < 89) return -1;
    const int rows = parts / 10;
    parts %= 10;
    if (hidden != H || intermediate != I || topk != TOPK || stride < 6 || parts < 1 || parts > 3 || rows > 2 || tokens > MAXM || stage < 1 || stage > 3) return -1;
    const float * xf = static_cast<const float *>(x);
    __nv_bfloat16 * ac = static_cast<__nv_bfloat16 *>(act);
    if (parts == 3) launch_stage<3>(stage, rows, xf, ids, probs, ptr, stride, ac, out, tokens, counts, state, weights, shared, streams, stream);
    else if (parts == 2) launch_stage<2>(stage, rows, xf, ids, probs, ptr, stride, ac, out, tokens, counts, state, weights, shared, streams, stream);
    else launch_stage<1>(stage, rows, xf, ids, probs, ptr, stride, ac, out, tokens, counts, state, weights, shared, streams, stream);
    return (int)cudaGetLastError();
#endif
}
