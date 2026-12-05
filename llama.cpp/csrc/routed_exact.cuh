// Copyright (c) 2026 DeepBeepMeep. See LICENSE-WanGP.txt.
// Block layouts and dequantization formulas are ggml's (MIT, _vendor/llama.cpp/ggml/LICENSE).
//
// Routed experts with float32 activations: each weight decoded to float32 by ggml's dequantization (value = scale * code - offset), float32 products and sums.
// The precision of a dequantized float32 matrix product, without a dequantized copy. One warp per output row; a row's 32-value units are taken by the lanes in
// turn, each unit summed in order, then a fixed butterfly over the lanes: a row's result depends only on its own token, never on the other rows of a pass
// (the rows of a verification window compute as a pass of one row does).
#pragma once

namespace routed_exact {

__device__ __forceinline__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(WGP_WARP_MASK, x, d, 32);
    return x;
}

__device__ __forceinline__ float half_at(const uint8_t * p) { return __half2float(*(const half *)p); }
__device__ __forceinline__ uint32_t word_at(const uint8_t * p) { return *(const uint32_t *)p; }  // 4-byte aligned in the formats that use it
__device__ __forceinline__ uint32_t pair_at(const uint8_t * p) { return *(const uint16_t *)p; }  // formats whose blocks are 2-byte aligned only

template<ggml_type T> struct layout;
template<> struct layout<GGML_TYPE_Q8_0> { static constexpr int values = 32, bytes = 34; };
template<> struct layout<GGML_TYPE_Q4_K> { static constexpr int values = 256, bytes = 144; };
template<> struct layout<GGML_TYPE_Q5_K> { static constexpr int values = 256, bytes = 176; };
template<> struct layout<GGML_TYPE_Q6_K> { static constexpr int values = 256, bytes = 210; };
template<> struct layout<GGML_TYPE_IQ4_XS> { static constexpr int values = 256, bytes = 136; };

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t * q, int & d, int & m) {  // ggml get_scale_min_k4
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

__constant__ float iq4nl_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ float dot8(const float (&w)[8], const float * x) {  // in column order; x: 8 floats, 16-byte aligned, in shared memory
    const float4 a = *(const float4 *)x, b = *(const float4 *)(x + 4);
    float acc = 0.0f;
    acc = fmaf(w[0], a.x, acc); acc = fmaf(w[1], a.y, acc); acc = fmaf(w[2], a.z, acc); acc = fmaf(w[3], a.w, acc);
    acc = fmaf(w[4], b.x, acc); acc = fmaf(w[5], b.y, acc); acc = fmaf(w[6], b.z, acc); acc = fmaf(w[7], b.w, acc);
    return acc;
}

// The 8 float32 values of chunk c of a row (columns 8c to 8c + 7) as ggml's dequantization gives them. A warp's 32 lanes take the 32 chunks of a 256-value block
// together: their loads are contiguous. table: the IQ4_NL values in shared memory (lanes index it freely: constant memory would serialize them).
template<ggml_type T> __device__ __forceinline__ void chunk(const uint8_t * row, int c, const float * table, float (&w)[8]);

template<> __device__ __forceinline__ void chunk<GGML_TYPE_Q8_0>(const uint8_t * row, int c, const float * table, float (&w)[8]) {
    const uint8_t * b = row + (c >> 2) * 34;  // 2-byte aligned blocks
    const float d = half_at(b);
    const uint8_t * q = b + 2 + 8 * (c & 3);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = pair_at(q + 2 * i);
        w[2 * i] = d * float(int8_t(v & 0xFF));
        w[2 * i + 1] = d * float(int8_t(v >> 8));
    }
}

template<bool FIFTH> __device__ __forceinline__ void k4_chunk(const uint8_t * row, int c, float (&w)[8]) {  // Q4_K, Q5_K
    constexpr int bytes = FIFTH ? 176 : 144, quants = FIFTH ? 48 : 16;
    const uint8_t * b = row + (c >> 5) * bytes;
    const int j = (c >> 2) & 7, p = c & 3;  // unit j (32 values), part p of it
    int sc, m;
    scale_min_k4(j, b + 4, sc, m);
    const float d1 = half_at(b) * float(sc), m1 = half_at(b + 2) * float(m);
    const uint2 q = *(const uint2 *)(b + quants + (j >> 1) * 32 + 8 * p);
    const int shift = (j & 1) * 4;
    uint2 h = make_uint2(0, 0);
    if constexpr (FIFTH) h = *(const uint2 *)(b + 16 + 8 * p);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t word = i < 4 ? q.x : q.y, high = i < 4 ? h.x : h.y;
        int code = (word >> (8 * (i & 3) + shift)) & 0xF;
        if constexpr (FIFTH) code |= ((high >> (8 * (i & 3) + j)) & 1) << 4;
        w[i] = d1 * float(code) - m1;
    }
}
template<> __device__ __forceinline__ void chunk<GGML_TYPE_Q4_K>(const uint8_t * row, int c, const float * table, float (&w)[8]) { k4_chunk<false>(row, c, w); }
template<> __device__ __forceinline__ void chunk<GGML_TYPE_Q5_K>(const uint8_t * row, int c, const float * table, float (&w)[8]) { k4_chunk<true>(row, c, w); }

template<> __device__ __forceinline__ void chunk<GGML_TYPE_Q6_K>(const uint8_t * row, int c, const float * table, float (&w)[8]) {
    // ggml: two halves of 128 values; in a half, unit k reads the low (k < 2) or high nibbles of ql[l + 32 (k & 1)] and bits 2k of qh[l]; scale index l / 16
    const uint8_t * b = row + (c >> 5) * 210;  // 2-byte aligned blocks
    const int j = (c >> 2) & 7, p = c & 3, n = j >> 2, k = j & 3;
    const uint8_t * ql = b + 64 * n + 32 * (k & 1) + 8 * p, * qh = b + 128 + 32 * n + 8 * p;
    const float scale = half_at(b + 208) * float(((const int8_t *)(b + 192))[8 * n + 2 * k + (p >> 1)]);
    const int low_shift = (k >> 1) * 4, high_shift = 2 * k;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t l2 = pair_at(ql + 2 * i), h2 = pair_at(qh + 2 * i);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int code = int((((l2 >> (8 * e)) >> low_shift) & 0xF) | ((((h2 >> (8 * e)) >> high_shift) & 3) << 4)) - 32;
            w[2 * i + e] = scale * float(code);
        }
    }
}

template<> __device__ __forceinline__ void chunk<GGML_TYPE_IQ4_XS>(const uint8_t * row, int c, const float * table, float (&w)[8]) {
    const uint8_t * b = row + (c >> 5) * 136;  // 8-byte aligned blocks
    const int ib = (c >> 2) & 7, p = c & 3;  // values 0-15 of a unit are the low nibbles of its 16 bytes, 16-31 the high ones
    const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((pair_at(b + 2) >> (2 * ib)) & 3) << 4);
    const float dl = half_at(b) * float(ls - 32);
    const uint2 q = *(const uint2 *)(b + 8 + 16 * ib + 8 * (p & 1));
    const int shift = (p >> 1) * 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = dl * table[((i < 4 ? q.x : q.y) >> (8 * (i & 3) + shift)) & 0xF];
}

// The bytes chunk c of a row needs, loaded together (wide aligned loads), then decoded: the next chunk's bytes are loaded while a chunk is decoded. Q4_K / Q5_K:
// the 16-byte head (d, dmin, 12 scale bytes) and 8 quant bytes (+ 8 bytes of fifth bits); IQ4_XS: the 8-byte head (d, high and low scale bits) and 8 quant
// bytes. Formats whose blocks are 2-byte aligned only (Q8_0, Q6_K) keep chunk(). The values are chunk()'s, bit for bit.
template<ggml_type T> struct raw { const uint8_t * row; int c; };
template<> struct raw<GGML_TYPE_Q4_K> { uint4 head; uint2 q; int c; };
template<> struct raw<GGML_TYPE_Q5_K> { uint4 head; uint2 q, h; int c; };
template<> struct raw<GGML_TYPE_IQ4_XS> { uint2 head, q; int c; };

template<ggml_type T> __device__ __forceinline__ raw<T> fetch(const uint8_t * row, int c) {
    raw<T> r;
    if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K) {
        constexpr int bytes = T == GGML_TYPE_Q5_K ? 176 : 144, quants = T == GGML_TYPE_Q5_K ? 48 : 16;
        const uint8_t * b = row + (c >> 5) * bytes;
        const int j = (c >> 2) & 7, p = c & 3;
        r.head = *(const uint4 *)b;
        r.q = *(const uint2 *)(b + quants + (j >> 1) * 32 + 8 * p);
        if constexpr (T == GGML_TYPE_Q5_K) r.h = *(const uint2 *)(b + 16 + 8 * p);
    } else if constexpr (T == GGML_TYPE_IQ4_XS) {
        const uint8_t * b = row + (c >> 5) * 136;
        const int ib = (c >> 2) & 7, p = c & 3;
        r.head = *(const uint2 *)b;
        r.q = *(const uint2 *)(b + 8 + 16 * ib + 8 * (p & 1));
    } else {
        r.row = row;
    }
    r.c = c;
    return r;
}

__device__ __forceinline__ int byte_of(uint32_t a, uint32_t b, uint32_t c, int i) { return ((i < 4 ? a : i < 8 ? b : c) >> (8 * (i & 3))) & 0xFF; }
__device__ __forceinline__ float half_bits(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short)bits)); }

template<ggml_type T> __device__ __forceinline__ void decode(const raw<T> & r, const float * table, float (&w)[8]) {
    if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K) {
        const int j = (r.c >> 2) & 7;
        int sc, m;  // ggml get_scale_min_k4 on the scale bytes in head.y, head.z, head.w
        if (j < 4) { sc = byte_of(r.head.y, r.head.z, r.head.w, j) & 63; m = byte_of(r.head.y, r.head.z, r.head.w, j + 4) & 63; }
        else {
            sc = (byte_of(r.head.y, r.head.z, r.head.w, j + 4) & 0xF) | ((byte_of(r.head.y, r.head.z, r.head.w, j - 4) >> 6) << 4);
            m = (byte_of(r.head.y, r.head.z, r.head.w, j + 4) >> 4) | ((byte_of(r.head.y, r.head.z, r.head.w, j) >> 6) << 4);
        }
        const float d1 = half_bits(r.head.x & 0xFFFF) * float(sc), m1 = half_bits(r.head.x >> 16) * float(m);
        const int shift = (j & 1) * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t word = i < 4 ? r.q.x : r.q.y;
            int code = (word >> (8 * (i & 3) + shift)) & 0xF;
            if constexpr (T == GGML_TYPE_Q5_K) code |= (((i < 4 ? r.h.x : r.h.y) >> (8 * (i & 3) + j)) & 1) << 4;
            w[i] = d1 * float(code) - m1;
        }
    } else if constexpr (T == GGML_TYPE_IQ4_XS) {
        const int ib = (r.c >> 2) & 7, p = r.c & 3;
        const int ls = ((((r.head.y >> (8 * (ib / 2))) & 0xFF) >> (4 * (ib % 2))) & 0xF) | ((((r.head.x >> 16) >> (2 * ib)) & 3) << 4);
        const float dl = half_bits(r.head.x & 0xFFFF) * float(ls - 32);
        const int shift = (p >> 1) * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = dl * table[((i < 4 ? r.q.x : r.q.y) >> (8 * (i & 3) + shift)) & 0xF];
    } else {
        chunk<T>(r.row, r.c, table, w);
    }
}

__device__ __forceinline__ void load_table(float * table) {
    if (threadIdx.x < 16) table[threadIdx.x] = iq4nl_values[threadIdx.x];
}

__device__ __forceinline__ float dot8_global(const float (&w)[8], const float * x) {  // x: 8 float32 in global memory, 16-byte aligned (L1)
    const float4 a = __ldg((const float4 *)x), b = __ldg((const float4 *)(x + 4));
    float acc = 0.0f;
    acc = fmaf(w[0], a.x, acc); acc = fmaf(w[1], a.y, acc); acc = fmaf(w[2], a.z, acc); acc = fmaf(w[3], a.w, acc);
    acc = fmaf(w[4], b.x, acc); acc = fmaf(w[5], b.y, acc); acc = fmaf(w[6], b.z, acc); acc = fmaf(w[7], b.w, acc);
    return acc;
}

__device__ __forceinline__ float dot8_bf16(const float (&w)[8], const uint16_t * x) {  // x: 8 BF16 in global memory, 16-byte aligned: exact float32 values
    const uint4 v = __ldg((const uint4 *)x);
    float acc = 0.0f;
    acc = fmaf(w[0], __uint_as_float(v.x << 16), acc); acc = fmaf(w[1], __uint_as_float(v.x & 0xFFFF0000u), acc);
    acc = fmaf(w[2], __uint_as_float(v.y << 16), acc); acc = fmaf(w[3], __uint_as_float(v.y & 0xFFFF0000u), acc);
    acc = fmaf(w[4], __uint_as_float(v.z << 16), acc); acc = fmaf(w[5], __uint_as_float(v.z & 0xFFFF0000u), acc);
    acc = fmaf(w[6], __uint_as_float(v.w << 16), acc); acc = fmaf(w[7], __uint_as_float(v.w & 0xFFFF0000u), acc);
    return acc;
}

// Gate and up rows of a pair into mid: silu(gate) * up. A warp per intermediate row; the activations read from global memory (L1), so that the weight loads start at once.
template<ggml_type T, bool BF16>
__global__ void gate_up(const void * x, const int * ids, const uint64_t * ptr, float * mid, int hidden, int intermediate, int topk) {
    __shared__ float table[16];
    const int pair = blockIdx.y, token = pair / topk;
    const int warps = blockDim.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * warps + threadIdx.x / 32;
    const int expert = ids[pair];
    const uint64_t g = expert >= 0 && row < intermediate ? ptr[3 * expert] : 0, u = expert >= 0 && row < intermediate ? ptr[3 * expert + 1] : 0;
    const int64_t row_bytes = int64_t(hidden / layout<T>::values) * layout<T>::bytes;
    const uint8_t * gr = (const uint8_t *)g + row * row_bytes, * ur = (const uint8_t *)u + row * row_bytes;
    const int chunks = hidden / 8;
    raw<T> g_now, u_now;
    if (g && u) { g_now = fetch<T>(gr, lane); u_now = fetch<T>(ur, lane); }
    load_table(table);
    __syncthreads();
    if (row >= intermediate) return;
    float gate = 0.0f, up = 0.0f;
    if (g && u) {
        float w[8];
        const float * xf = (const float *)x + int64_t(token) * hidden;
        const uint16_t * xb = (const uint16_t *)x + int64_t(token) * hidden;
        for (int c = lane; c < chunks; c += 32) {
            raw<T> g_next = g_now, u_next = u_now;
            if (c + 32 < chunks) { g_next = fetch<T>(gr, c + 32); u_next = fetch<T>(ur, c + 32); }
            decode<T>(g_now, table, w);
            gate += BF16 ? dot8_bf16(w, xb + 8 * c) : dot8_global(w, xf + 8 * c);
            decode<T>(u_now, table, w);
            up += BF16 ? dot8_bf16(w, xb + 8 * c) : dot8_global(w, xf + 8 * c);
            g_now = g_next;
            u_now = u_next;
        }
        gate = warp_sum(gate);
        up = warp_sum(up);
    }
    if (!lane) mid[int64_t(pair) * intermediate + row] = gate / (1.0f + expf(-gate)) * up;
}

// Down rows of a token: out[token, h] = sum over its pairs of probability * (down row h . mid of the pair). A block per (rows, token), a warp per (row, pair): each
// warp's dot summed in chunk order then over its lanes, the block adding the pairs in their order: one fixed order for every row count. The mids read from global
// memory (L1). Absent experts (address 0) add nothing.
template<ggml_type T>
__global__ void down(const float * mid, const int * ids, const float * probs, const uint64_t * ptr, float * out, int hidden, int intermediate, int topk, int rows) {
    __shared__ float table[16];
    extern __shared__ float partial[];  // [rows][topk]
    const int token = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int slot = warp % topk, r = warp / topk, row = blockIdx.x * rows + r;
    const int expert = ids[token * topk + slot];
    const uint64_t address = expert >= 0 && row < hidden ? ptr[3 * expert + 2] : 0;
    const int chunks = intermediate / 8;
    const int64_t row_bytes = int64_t(intermediate / layout<T>::values) * layout<T>::bytes;
    const uint8_t * w_row = (const uint8_t *)address + row * row_bytes;
    raw<T> now;
    if (address && lane < chunks) now = fetch<T>(w_row, lane);
    load_table(table);
    __syncthreads();
    float acc = 0.0f;
    if (address) {
        const float * m = mid + (int64_t(token) * topk + slot) * intermediate;
        float w[8];
        for (int c = lane; c < chunks; c += 32) {
            raw<T> next = now;
            if (c + 32 < chunks) next = fetch<T>(w_row, c + 32);
            decode<T>(now, table, w);
            acc += dot8_global(w, m + 8 * c);
            now = next;
        }
        acc = warp_sum(acc) * probs[token * topk + slot];
    }
    if (!lane) partial[r * topk + slot] = acc;
    __syncthreads();
    if (threadIdx.x < rows && blockIdx.x * rows + threadIdx.x < hidden) {
        float total = 0.0f;
        for (int s = 0; s < topk; ++s) total += partial[threadIdx.x * topk + s];
        out[int64_t(token) * hidden + blockIdx.x * rows + threadIdx.x] = total;
    }
}

}  // namespace routed_exact

// Routed experts with float32 activations (routed_exact): gate / up of gate_type, down of down_type; x BF16 or float32 [tokens, hidden]; mid float32
// [tokens * topk, intermediate] scratch; out float32 [tokens, hidden], every row written. gate_warps: warps (rows) per block of the gate / up kernel; down_warps: rows per block of the down kernel (topk warps
// each). The results do not depend on them. Experts with a zero address add nothing.
IQ_API int iq_exact_forward(const void * x, int x_bf16, const int * ids, const float * probs, const uint64_t * ptr, float * mid, float * out,
                            int tokens, int hidden, int intermediate, int topk, int gate_type, int down_type, int gate_warps, int down_warps, cudaStream_t stream) {
    using namespace routed_exact;
    if (!tokens) return 0;
    if (gate_warps < 1 || gate_warps > 32 || down_warps < 1 || down_warps > 32 || hidden % 256 || intermediate % 32 || topk > 32 || tokens * topk > 65535) return -1;
    const int down_rows = down_warps;  // rows per block of the down kernel: topk warps each
    if (topk * down_rows > 32) return -1;
    const dim3 gate_grid((intermediate + gate_warps - 1) / gate_warps, tokens * topk), down_grid((hidden + down_rows - 1) / down_rows, tokens);
#define EXACT_GATE(t) case GGML_TYPE_##t: if (hidden % layout<GGML_TYPE_##t>::values) return -1; \
    if (x_bf16) gate_up<GGML_TYPE_##t, true><<<gate_grid, 32 * gate_warps, 0, stream>>>(x, ids, ptr, mid, hidden, intermediate, topk); \
    else gate_up<GGML_TYPE_##t, false><<<gate_grid, 32 * gate_warps, 0, stream>>>(x, ids, ptr, mid, hidden, intermediate, topk); break;
#define EXACT_DOWN(t) case GGML_TYPE_##t: if (intermediate % layout<GGML_TYPE_##t>::values) return -1; \
    down<GGML_TYPE_##t><<<down_grid, 32 * topk * down_rows, size_t(down_rows) * topk * sizeof(float), stream>>>(mid, ids, probs, ptr, out, hidden, intermediate, topk, down_rows); break;
    switch (gate_type) {
        EXACT_GATE(Q8_0) EXACT_GATE(Q4_K) EXACT_GATE(Q5_K) EXACT_GATE(Q6_K) EXACT_GATE(IQ4_XS)
        default: return -1;
    }
    switch (down_type) {
        EXACT_DOWN(Q8_0) EXACT_DOWN(Q4_K) EXACT_DOWN(Q5_K) EXACT_DOWN(Q6_K) EXACT_DOWN(IQ4_XS)
        default: return -1;
    }
#undef EXACT_GATE
#undef EXACT_DOWN
    return (int)cudaGetLastError();
}
