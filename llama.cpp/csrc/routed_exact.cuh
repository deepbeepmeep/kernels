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
template<> struct layout<GGML_TYPE_IQ2_XXS> { static constexpr int values = 256, bytes = 66; };
template<> struct layout<GGML_TYPE_IQ2_XS> { static constexpr int values = 256, bytes = 74; };
template<> struct layout<GGML_TYPE_IQ2_S> { static constexpr int values = 256, bytes = 82; };
template<> struct layout<GGML_TYPE_IQ3_XXS> { static constexpr int values = 256, bytes = 98; };
template<> struct layout<GGML_TYPE_IQ3_S> { static constexpr int values = 256, bytes = 110; };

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
        w[i] = fmaf(d1, float(code), -m1);  // (explicit: what the compiler contracts d1 * code - m1 to; the host's kernels compute the same)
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

// The grid formats (ggml dequantize_row_iq2_xxs / iq2_xs / iq2_s / iq3_xxs / iq3_s): chunk c is grid entry l = c & 3 of unit ib = (c >> 2) & 7 of its block, a
// weight (unit scale * grid byte) with its sign bit. The unit scales hold at most 16 significant bits and the grid bytes 6, so every product is exact in float32:
// any order of the operations gives ggml's values (the host's decoders too). Blocks are 2-byte aligned (66, 74, 82, 98 and 110 bytes).
__device__ __forceinline__ void grid_chunk(float dl, const uint8_t * grid, uint32_t signs, float (&w)[8]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) { const float v = dl * float(grid[j]); w[j] = (signs >> j) & 1 ? -v : v; }
}
__device__ __forceinline__ void grid_chunk(float dl, const uint8_t * low, const uint8_t * high, uint32_t signs, float (&w)[8]) {  // 4 + 4 values (IQ3)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = dl * float(low[j]), b = dl * float(high[j]);
        w[j] = (signs >> j) & 1 ? -a : a;
        w[j + 4] = (signs >> (j + 4)) & 1 ? -b : b;
    }
}

template<> __device__ __forceinline__ void chunk<GGML_TYPE_IQ2_XXS>(const uint8_t * row, int c, const float * table, float (&w)[8]) {
    const uint8_t * b = row + (c >> 5) * 66, * unit = b + 2 + 8 * ((c >> 2) & 7);  // 4 grid indices, then 4 x 7 sign bits and the 4-bit scale
    const int l = c & 3;
    const uint32_t aux = pair_at(unit + 4) | (pair_at(unit + 6) << 16);
    const float dl = half_at(b) * (0.5f + float(aux >> 28)) * 0.25f;
    grid_chunk(dl, (const uint8_t *)(iq2xxs_grid + unit[l]), ksigns_iq2xs[(aux >> (7 * l)) & 127], w);
}

template<> __device__ __forceinline__ void chunk<GGML_TYPE_IQ2_XS>(const uint8_t * row, int c, const float * table, float (&w)[8]) {
    const uint8_t * b = row + (c >> 5) * 74;
    const int ib = (c >> 2) & 7, l = c & 3;
    const uint32_t q = pair_at(b + 2 + 2 * (4 * ib + l));  // 9-bit grid index, 7 sign bits
    const float dl = half_at(b) * (0.5f + float((b[66 + ib] >> (4 * (l >> 1))) & 0xF)) * 0.25f;
    grid_chunk(dl, (const uint8_t *)(iq2xs_grid + (q & 511)), ksigns_iq2xs[q >> 9], w);
}

template<> __device__ __forceinline__ void chunk<GGML_TYPE_IQ2_S>(const uint8_t * row, int c, const float * table, float (&w)[8]) {
    const uint8_t * b = row + (c >> 5) * 82;  // d, 32 low index bytes, 32 sign bytes, 8 high-bit bytes, 8 scale bytes
    const int ib = (c >> 2) & 7, l = c & 3;
    const float dl = half_at(b) * (0.5f + float((b[74 + ib] >> (4 * (l >> 1))) & 0xF)) * 0.25f;
    const int index = b[2 + 4 * ib + l] | ((b[66 + ib] << (8 - 2 * l)) & 0x300);
    grid_chunk(dl, (const uint8_t *)(iq2s_grid + index), b[34 + 4 * ib + l], w);
}

template<> __device__ __forceinline__ void chunk<GGML_TYPE_IQ3_XXS>(const uint8_t * row, int c, const float * table, float (&w)[8]) {
    const uint8_t * b = row + (c >> 5) * 98;  // d, 64 grid index bytes, 8 x (4 x 7 sign bits and the 4-bit scale)
    const int ib = (c >> 2) & 7, l = c & 3;
    const uint32_t aux = pair_at(b + 66 + 4 * ib) | (pair_at(b + 68 + 4 * ib) << 16);
    const float dl = half_at(b) * (0.5f + float(aux >> 28)) * 0.5f;
    const uint8_t * q = b + 2 + 8 * ib + 2 * l;
    grid_chunk(dl, (const uint8_t *)(iq3xxs_grid + q[0]), (const uint8_t *)(iq3xxs_grid + q[1]), ksigns_iq2xs[(aux >> (7 * l)) & 127], w);
}

template<> __device__ __forceinline__ void chunk<GGML_TYPE_IQ3_S>(const uint8_t * row, int c, const float * table, float (&w)[8]) {
    const uint8_t * b = row + (c >> 5) * 110;  // d, 64 low index bytes, 8 high-bit bytes, 32 sign bytes, 4 scale bytes
    const int ib = (c >> 2) & 7, l = c & 3;
    const float dl = half_at(b) * float(1 + 2 * ((b[106 + ib / 2] >> (4 * (ib & 1))) & 0xF));
    const int high = b[66 + ib];
    const uint8_t * q = b + 2 + 8 * ib + 2 * l;
    grid_chunk(dl, (const uint8_t *)(iq3s_grid + (q[0] | ((high << (8 - 2 * l)) & 256))), (const uint8_t *)(iq3s_grid + (q[1] | ((high << (7 - 2 * l)) & 256))), b[74 + 4 * ib + l], w);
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
            w[i] = fmaf(d1, float(code), -m1);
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
    wgp_pdl_wait();  // the routing of this pass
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
        wgp_pdl_launch();
        gate = warp_sum(gate);
        up = warp_sum(up);
    }
    if (!lane) mid[int64_t(pair) * intermediate + row] = gate / (1.0f + wgp_exact_expf(-gate)) * up;  // (exact_math.h: the bits a host computes too)
}

// Down rows of a token: out[token, h] = sum over its pairs of probability * (down row h . mid of the pair). A block per (rows, token), a warp per (row, pair): each
// warp's dot summed in chunk order then over its lanes, the block adding the pairs in their order: one fixed order for every row count. The mids read from global
// memory (L1). Absent experts (address 0) add nothing.
template<ggml_type T>
__global__ void down(const float * mid, const int * ids, const float * probs, const uint64_t * ptr, float * out, int hidden, int intermediate, int topk, int rows, const float * pairs) {
    __shared__ float table[16];
    extern __shared__ float partial[];  // [rows][topk]
    // Before the wait: the routing, the expert addresses and the first two chunks of each lane. gate_up, the kernel before, lets this one start only once all its
    // blocks have passed their own wait for the routing (its trigger follows its wait): the routing is complete here, only the mids are not.
    const int token = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int slot = warp % topk, r = warp / topk, row = blockIdx.x * rows + r;
    const int expert = ids[token * topk + slot];
    const uint64_t address = expert >= 0 && row < hidden ? ptr[3 * expert + 2] : 0;
    const int chunks = intermediate / 8;
    const int64_t row_bytes = int64_t(intermediate / layout<T>::values) * layout<T>::bytes;
    const uint8_t * w_row = (const uint8_t *)address + row * row_bytes;
    raw<T> now, after;
    if (address && lane < chunks) now = fetch<T>(w_row, lane);
    if (address && lane + 32 < chunks) after = fetch<T>(w_row, lane + 32);
    load_table(table);
    __syncthreads();
    wgp_pdl_wait();  // the mids of this pass
    float acc = 0.0f;
    if (address) {
        const float * m = mid + (int64_t(token) * topk + slot) * intermediate;
        float w[8];
        for (int c = lane; c < chunks; c += 32) {
            raw<T> next = after;
            if (c + 64 < chunks) next = fetch<T>(w_row, c + 64);
            decode<T>(now, table, w);
            acc += dot8_global(w, m + 8 * c);
            now = after;
            after = next;
        }
        wgp_pdl_launch();
        acc = warp_sum(acc) * probs[token * topk + slot];
    } else if (pairs != nullptr && expert >= 0 && row < hidden && !lane) {
        acc = pairs[(int64_t(token) * topk + slot) * hidden + row];  // computed elsewhere with this arithmetic, weighted: it takes its slot in the sum
    }
    if (!lane) partial[r * topk + slot] = acc;
    __syncthreads();
    if (threadIdx.x < rows && blockIdx.x * rows + threadIdx.x < hidden) {
        float total = 0.0f;
        for (int s = 0; s < topk; ++s) total += partial[threadIdx.x * topk + s];
        out[int64_t(token) * hidden + blockIdx.x * rows + threadIdx.x] = total;
    }
}

// down() with `rows` consecutive output rows per warp (an expert's rows lie one after the other): a warp per pair (slot) of the token, the routing, the address and
// the pair's mids read once, the next row's bytes loaded while a row is decoded. Each row's sums are down()'s, in its order: the same bits.
template<ggml_type T, int CHUNKS>
__global__ void down_many(const float * mid, const int * ids, const float * probs, const uint64_t * ptr, float * out, int hidden, int intermediate, int topk, int rows, const float * pairs) {
    __shared__ float table[16];
    extern __shared__ float partial[];  // [rows][topk]
    const int token = blockIdx.y, slot = threadIdx.x / 32, lane = threadIdx.x % 32, first = blockIdx.x * rows;
    const int expert = ids[token * topk + slot];  // before the wait: see down()
    const uint64_t address = expert >= 0 ? ptr[3 * expert + 2] : 0;
    const int chunks = intermediate / 8;
    const int64_t row_bytes = int64_t(intermediate / layout<T>::values) * layout<T>::bytes;
    const uint8_t * base = (const uint8_t *)address;
    raw<T> now[CHUNKS];
#pragma unroll
    for (int k = 0; k < CHUNKS; ++k) if (address && first < hidden && lane + 32 * k < chunks) now[k] = fetch<T>(base + first * row_bytes, lane + 32 * k);
    load_table(table);
    __syncthreads();
    wgp_pdl_wait();  // the mids of this pass
    float x[CHUNKS][8];
    const float probability = address ? probs[token * topk + slot] : 0.0f;
    if (address) {
        const float * m = mid + (int64_t(token) * topk + slot) * intermediate;
#pragma unroll
        for (int k = 0; k < CHUNKS; ++k) {
            if (lane + 32 * k < chunks) {
                const float4 a = __ldg((const float4 *)(m + 8 * (lane + 32 * k))), b = __ldg((const float4 *)(m + 8 * (lane + 32 * k) + 4));
                x[k][0] = a.x; x[k][1] = a.y; x[k][2] = a.z; x[k][3] = a.w; x[k][4] = b.x; x[k][5] = b.y; x[k][6] = b.z; x[k][7] = b.w;
            }
        }
    }
    for (int r = 0; r < rows && first + r < hidden; ++r) {
        float acc = 0.0f;
        if (address) {
            raw<T> next[CHUNKS];
            if (r + 1 < rows && first + r + 1 < hidden) {
#pragma unroll
                for (int k = 0; k < CHUNKS; ++k) if (lane + 32 * k < chunks) next[k] = fetch<T>(base + (first + r + 1) * row_bytes, lane + 32 * k);
            }
            float w[8];
#pragma unroll
            for (int k = 0; k < CHUNKS; ++k) {
                if (lane + 32 * k < chunks) {
                    decode<T>(now[k], table, w);
                    float d = 0.0f;  // dot8_global's order
                    d = fmaf(w[0], x[k][0], d); d = fmaf(w[1], x[k][1], d); d = fmaf(w[2], x[k][2], d); d = fmaf(w[3], x[k][3], d);
                    d = fmaf(w[4], x[k][4], d); d = fmaf(w[5], x[k][5], d); d = fmaf(w[6], x[k][6], d); d = fmaf(w[7], x[k][7], d);
                    acc += d;
                }
            }
#pragma unroll
            for (int k = 0; k < CHUNKS; ++k) now[k] = next[k];
            acc = warp_sum(acc) * probability;
        } else if (pairs != nullptr && expert >= 0 && !lane) {
            acc = pairs[(int64_t(token) * topk + slot) * hidden + first + r];  // (see down())
        }
        if (!lane) partial[r * topk + slot] = acc;
    }
    wgp_pdl_launch();
    __syncthreads();
    if (threadIdx.x < rows && first + threadIdx.x < hidden) {
        float total = 0.0f;
        for (int s = 0; s < topk; ++s) total += partial[threadIdx.x * topk + s];
        out[int64_t(token) * hidden + first + threadIdx.x] = total;
    }
}

}  // namespace routed_exact

// Routed experts with float32 activations (routed_exact): gate / up of gate_type, down of down_type; x BF16 or float32 [tokens, hidden]; mid float32
// [tokens * topk, intermediate] scratch; out float32 [tokens, hidden], every row written. gate_warps: warps (rows) per block of the gate / up kernel; down_warps: rows per block of the down kernel (topk warps
// each). The results do not depend on them. Experts with a zero address add nothing.
// stage: 1 the gate / up launch, 2 the down launch, 3 both. pairs (stage 2, or null): float32 [tokens * topk, hidden]: for the pairs whose expert has an id but
// no address, their weighted down rows computed elsewhere with this file's arithmetic (a host: WanGP's CPU kernels), each read in its slot of the token's sum:
// the token's result is then the one of a pass whose experts all have addresses, bit for bit.
static int exact_launch(const void * x, int x_bf16, const int * ids, const float * probs, const uint64_t * ptr, float * mid, float * out,
                        int tokens, int hidden, int intermediate, int topk, int gate_type, int down_type, int gate_warps, int down_warps, int stage, const float * pairs, cudaStream_t stream) {
    using namespace routed_exact;
    const int rows_per_warp = down_warps < 0 ? -down_warps : 0;  // a negative down_warps: down_many() with that many rows per warp (iq_exact_down_many)
    if (!tokens) return 0;
    if (rows_per_warp) down_warps = 1;
    if (gate_warps < 1 || gate_warps > 32 || down_warps < 1 || down_warps > 32 || rows_per_warp > 64 || (rows_per_warp && (intermediate > 1024 || 32 * topk > 1024)) || hidden % 256 || intermediate % 32 || topk > 32 || tokens * topk > 65535) return -1;
    const int down_rows = down_warps;  // rows per block of the down kernel: topk warps each
    if (topk * down_rows > 32) return -1;
    const dim3 gate_grid((intermediate + gate_warps - 1) / gate_warps, tokens * topk), down_grid((hidden + down_rows - 1) / down_rows, tokens);
#define EXACT_GATE(t) case GGML_TYPE_##t: if (hidden % layout<GGML_TYPE_##t>::values) return -1; \
    if (x_bf16) wgp_launch(gate_up<GGML_TYPE_##t, true>, gate_grid, dim3(32 * gate_warps), 0, stream, x, ids, ptr, mid, hidden, intermediate, topk); \
    else wgp_launch(gate_up<GGML_TYPE_##t, false>, gate_grid, dim3(32 * gate_warps), 0, stream, x, ids, ptr, mid, hidden, intermediate, topk); break;
#define EXACT_DOWN(t) case GGML_TYPE_##t: if (intermediate % layout<GGML_TYPE_##t>::values) return -1; \
    if (rows_per_warp) { \
        const dim3 many_grid((hidden + rows_per_warp - 1) / rows_per_warp, tokens); const size_t many_shared = size_t(rows_per_warp) * topk * sizeof(float); \
        if (intermediate <= 256) wgp_launch(down_many<GGML_TYPE_##t, 1>, many_grid, dim3(32 * topk), many_shared, stream, mid, ids, probs, ptr, out, hidden, intermediate, topk, rows_per_warp, pairs); \
        else if (intermediate <= 512) wgp_launch(down_many<GGML_TYPE_##t, 2>, many_grid, dim3(32 * topk), many_shared, stream, mid, ids, probs, ptr, out, hidden, intermediate, topk, rows_per_warp, pairs); \
        else wgp_launch(down_many<GGML_TYPE_##t, 4>, many_grid, dim3(32 * topk), many_shared, stream, mid, ids, probs, ptr, out, hidden, intermediate, topk, rows_per_warp, pairs); \
    } else wgp_launch(down<GGML_TYPE_##t>, down_grid, dim3(32 * topk * down_rows), size_t(down_rows) * topk * sizeof(float), stream, mid, ids, probs, ptr, out, hidden, intermediate, topk, down_rows, pairs); break;
    if (stage < 1 || stage > 3) return -1;
    if (stage & 1) switch (gate_type) {
        EXACT_GATE(Q8_0) EXACT_GATE(Q4_K) EXACT_GATE(Q5_K) EXACT_GATE(Q6_K) EXACT_GATE(IQ4_XS)
        EXACT_GATE(IQ2_XXS) EXACT_GATE(IQ2_XS) EXACT_GATE(IQ2_S) EXACT_GATE(IQ3_XXS) EXACT_GATE(IQ3_S)
        default: return -1;
    }
    if (stage & 2) switch (down_type) {
        EXACT_DOWN(Q8_0) EXACT_DOWN(Q4_K) EXACT_DOWN(Q5_K) EXACT_DOWN(Q6_K) EXACT_DOWN(IQ4_XS)
        EXACT_DOWN(IQ2_XXS) EXACT_DOWN(IQ2_XS) EXACT_DOWN(IQ2_S) EXACT_DOWN(IQ3_XXS) EXACT_DOWN(IQ3_S)
        default: return -1;
    }
#undef EXACT_GATE
#undef EXACT_DOWN
    return (int)cudaGetLastError();
}

IQ_API int iq_exact_forward(const void * x, int x_bf16, const int * ids, const float * probs, const uint64_t * ptr, float * mid, float * out,
                            int tokens, int hidden, int intermediate, int topk, int gate_type, int down_type, int gate_warps, int down_warps, cudaStream_t stream) {
    return exact_launch(x, x_bf16, ids, probs, ptr, mid, out, tokens, hidden, intermediate, topk, gate_type, down_type, gate_warps, down_warps, 3, nullptr, stream);
}

// iq_exact_forward by stages, with the pairs computed elsewhere (see exact_launch): the caller queues between the two launches what the second one reads.
IQ_API int iq_exact_stage(const void * x, int x_bf16, const int * ids, const float * probs, const uint64_t * ptr, float * mid, float * out, int tokens, int hidden, int intermediate,
                          int topk, int gate_type, int down_type, int gate_warps, int down_warps, int stage, const float * pairs, cudaStream_t stream) {
    return exact_launch(x, x_bf16, ids, probs, ptr, mid, out, tokens, hidden, intermediate, topk, gate_type, down_type, gate_warps, down_warps, stage, pairs, stream);
}

// iq_exact_forward takes a negative down_warps (rows per warp of the multi-row down kernel)
IQ_API int iq_exact_down_many() { return 1; }

// iq_exact_forward / iq_exact_stage also take the grid formats IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S
IQ_API int iq_exact_grid_formats() { return 1; }

// wgp_exact_expf over an array: a host's copy of exact_math.h is checked against the device's on any set of float32 values (all of them, if wanted).
namespace routed_exact {
__global__ void exp_values(const float * x, float * out, int64_t count) {
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n < count) out[n] = wgp_exact_expf(x[n]);
}
}  // namespace routed_exact
IQ_API int iq_exact_exp(const float * x, float * out, int64_t count, cudaStream_t stream) {
    if (count > 0) routed_exact::exp_values<<<(unsigned)((count + 255) / 256), 256, 0, stream>>>(x, out, count);
    return (int)cudaGetLastError();
}

// ---- NVFP4 rows with this file's arithmetic --------------------------------------------------------------------------------------------------------------------
// WanGP's NVFP4 row banks (nvfp4_moe.cuh reads them on the tensor cores): an expert's entry of the pointer table [experts, stride >= 6] holds the addresses of its
// w13 codes (rows alternate gate and up; hidden / 2 bytes a row: two E2M1 codes per byte, the even column in the low nibble), its w2 codes (down rows), its w13
// and w2 block scales (E4M3, one per 16 columns of a row), and its w13 and w2 float32 factors. Here a weight is its E2M1 value times its block scale (exact: 7
// bits), a row's chunks, lanes and butterfly are the GGUF formats', and the row's sum is multiplied by the expert's factor (gate and up: before the SwiGLU; down:
// before the pair's probability). For the passes whose experts are not all in VRAM: a host computes the others with the same operations (pairs), which the sums
// of the tensor cores do not allow. An expert without a GPU copy has a zero w2 address (and a zero w13 address).
namespace routed_exact {

__constant__ float e2m1_values[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

__device__ __forceinline__ float e4m3_value(uint32_t b) {  // exact: 2^(e - 7) (1 + m / 8), or m 2^-9 for e = 0
    const uint32_t e = (b >> 3) & 15, m = b & 7;
    const float magnitude = e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : float(m) * 0.001953125f;
    return (b & 0x80) ? -magnitude : magnitude;
}

struct nv_raw { uint32_t q; float s; };  // the 8 codes of a chunk and their block's scale

__device__ __forceinline__ nv_raw nv_fetch(const uint8_t * codes, const uint8_t * scales, int c) { return nv_raw{*(const uint32_t *)(codes + 4 * c), e4m3_value(scales[c >> 1])}; }

__device__ __forceinline__ void nv_decode(const nv_raw & r, const float * table, float (&w)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = r.s * table[(r.q >> (4 * i)) & 0xF];
}

// gate_up() on NVFP4 rows.
template<bool BF16>
__global__ void gate_up_nv(const void * x, const int * ids, const uint64_t * ptr, int stride, float * mid, int hidden, int intermediate, int topk) {
    __shared__ float table[16];
    wgp_pdl_wait();  // the routing of this pass
    const int pair = blockIdx.y, token = pair / topk;
    const int warps = blockDim.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * warps + threadIdx.x / 32;
    const int expert = ids[pair];
    const uint64_t * entry = ptr + int64_t(expert < 0 ? 0 : expert) * stride;
    const bool here = expert >= 0 && row < intermediate && entry[0] != 0;
    const int64_t code_bytes = hidden / 2, scale_bytes = hidden / 16;
    const uint8_t * gc = (const uint8_t *)entry[0] + 2 * row * code_bytes, * uc = gc + code_bytes;
    const uint8_t * gs = (const uint8_t *)entry[2] + 2 * row * scale_bytes, * us = gs + scale_bytes;
    const int chunks = hidden / 8;
    nv_raw g_now, u_now;
    if (here) { g_now = nv_fetch(gc, gs, lane); u_now = nv_fetch(uc, us, lane); }
    if (threadIdx.x < 16) table[threadIdx.x] = e2m1_values[threadIdx.x];
    __syncthreads();
    if (row >= intermediate) return;
    float gate = 0.0f, up = 0.0f;
    if (here) {
        float w[8];
        const float * xf = (const float *)x + int64_t(token) * hidden;
        const uint16_t * xb = (const uint16_t *)x + int64_t(token) * hidden;
        for (int c = lane; c < chunks; c += 32) {
            nv_raw g_next = g_now, u_next = u_now;
            if (c + 32 < chunks) { g_next = nv_fetch(gc, gs, c + 32); u_next = nv_fetch(uc, us, c + 32); }
            nv_decode(g_now, table, w);
            gate += BF16 ? dot8_bf16(w, xb + 8 * c) : dot8_global(w, xf + 8 * c);
            nv_decode(u_now, table, w);
            up += BF16 ? dot8_bf16(w, xb + 8 * c) : dot8_global(w, xf + 8 * c);
            g_now = g_next;
            u_now = u_next;
        }
        wgp_pdl_launch();
        const float factor = *(const float *)entry[4];
        gate = warp_sum(gate) * factor;
        up = warp_sum(up) * factor;
    }
    if (!lane) mid[int64_t(pair) * intermediate + row] = gate / (1.0f + wgp_exact_expf(-gate)) * up;
}

// down() on NVFP4 rows.
__global__ void down_nv(const float * mid, const int * ids, const float * probs, const uint64_t * ptr, int stride, float * out, int hidden, int intermediate, int topk, int rows, const float * pairs) {
    __shared__ float table[16];
    extern __shared__ float partial[];  // [rows][topk]
    const int token = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int slot = warp % topk, r = warp / topk, row = blockIdx.x * rows + r;
    const int expert = ids[token * topk + slot];  // before the wait: see down()
    const uint64_t * entry = ptr + int64_t(expert < 0 ? 0 : expert) * stride;
    const bool here = expert >= 0 && row < hidden && entry[1] != 0;
    const int chunks = intermediate / 8;
    const uint8_t * codes = (const uint8_t *)entry[1] + int64_t(row) * (intermediate / 2), * scales = (const uint8_t *)entry[3] + int64_t(row) * (intermediate / 16);
    nv_raw now, after;
    if (here && lane < chunks) now = nv_fetch(codes, scales, lane);
    if (here && lane + 32 < chunks) after = nv_fetch(codes, scales, lane + 32);
    if (threadIdx.x < 16) table[threadIdx.x] = e2m1_values[threadIdx.x];
    __syncthreads();
    wgp_pdl_wait();  // the mids of this pass
    float acc = 0.0f;
    if (here) {
        const float * m = mid + (int64_t(token) * topk + slot) * intermediate;
        float w[8];
        for (int c = lane; c < chunks; c += 32) {
            nv_raw next = after;
            if (c + 64 < chunks) next = nv_fetch(codes, scales, c + 64);
            nv_decode(now, table, w);
            acc += dot8_global(w, m + 8 * c);
            now = after;
            after = next;
        }
        wgp_pdl_launch();
        acc = warp_sum(acc) * *(const float *)entry[5];
        acc = acc * probs[token * topk + slot];
    } else if (pairs != nullptr && expert >= 0 && row < hidden && !lane) {
        acc = pairs[(int64_t(token) * topk + slot) * hidden + row];  // computed elsewhere with this arithmetic, weighted: it takes its slot in the sum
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

// The routed experts of NVFP4 row banks with float32 activations and this file's sums: x BF16 or float32 [tokens, hidden]; ptr [experts, stride]; mid float32
// [tokens * topk, intermediate] scratch; out float32 [tokens, hidden], every row written. stage: 1 the gate / up launch, 2 the down launch, 3 both. gate_warps:
// rows per block of the gate / up kernel; down_rows: rows per block of the down kernel (topk warps each). pairs (stage 2, or null): as iq_exact_stage.
IQ_API int iq_exact_nvfp4_stage(const void * x, int x_bf16, const int * ids, const float * probs, const uint64_t * ptr, int stride, float * mid, float * out, int tokens, int hidden,
                                int intermediate, int topk, int gate_warps, int down_rows, int stage, const float * pairs, cudaStream_t stream) {
    using namespace routed_exact;
    if (!tokens) return 0;
    if (stride < 6 || gate_warps < 1 || gate_warps > 32 || down_rows < 1 || topk * down_rows > 32 || hidden % 256 || intermediate % 32 || topk > 32 || tokens * topk > 65535 || stage < 1 || stage > 3) return -1;
    const dim3 gate_grid((intermediate + gate_warps - 1) / gate_warps, tokens * topk), down_grid((hidden + down_rows - 1) / down_rows, tokens);
    if (stage & 1) {
        if (x_bf16) wgp_launch(gate_up_nv<true>, gate_grid, dim3(32 * gate_warps), 0, stream, x, ids, ptr, stride, mid, hidden, intermediate, topk);
        else wgp_launch(gate_up_nv<false>, gate_grid, dim3(32 * gate_warps), 0, stream, x, ids, ptr, stride, mid, hidden, intermediate, topk);
    }
    if (stage & 2) wgp_launch(down_nv, down_grid, dim3(32 * topk * down_rows), size_t(down_rows) * topk * sizeof(float), stream, mid, ids, probs, ptr, stride, out, hidden, intermediate, topk, down_rows, pairs);
    return (int)cudaGetLastError();
}
