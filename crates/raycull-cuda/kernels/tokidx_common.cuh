#pragma once
// Utilidades compartidas entre el índice del motor (`tokidx.cu`) y los kernels del benchmark B6 (`tokidx_bench.cu`).
#include "common.cuh"

#define S 16

__device__ __forceinline__ unsigned fkey(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ int pack4(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}
// Nibbles con signo de las posiciones pares (lo) / impares (hi) de una palabra → 4 bytes int8.
__device__ __forceinline__ int s4lo(unsigned w) { return (int)__vsub4((w & 0x0F0F0F0Fu) ^ 0x08080808u, 0x08080808u); }
__device__ __forceinline__ int s4hi(unsigned w) { return (int)__vsub4(((w >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u, 0x08080808u); }

// Top-K exacto por consulta: un CTA por consulta, 4 pasadas de histograma de 8 bits (MSB→LSB) para
// hallar la clave del K-ésimo mayor; una pasada final escribe los K índices (sin ordenar).
__device__ __forceinline__ void radix_body(const float* __restrict__ sc, int NB, int K, int* __restrict__ out_idx,
                                           unsigned* __restrict__ out_thr, int ostride) {
    const int qi = blockIdx.x;
    const float* s = sc + (size_t)qi * NB;
    const int lane = threadIdx.x & 31;
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_mask, s_krem;
    __shared__ int s_gt, s_eq;
    if (threadIdx.x == 0) { s_prefix = 0; s_mask = 0; s_krem = K; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask;
        for (int i = threadIdx.x; i < NB; i += blockDim.x) {
            const unsigned k = fkey(s[i]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned krem = s_krem;
            unsigned cum = 0;
            int d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= krem) break;
                cum += hist[d];
            }
            s_prefix = prefix | ((unsigned)d << shift);
            s_mask = mask | (255u << shift);
            s_krem = krem - cum;
            s_gt = 0;
            s_eq = 0;
        }
        __syncthreads();
    }
    const unsigned T = s_prefix;
    const int need_eq = (int)s_krem;
    int* out = out_idx + (size_t)qi * ostride;
    const unsigned lt = (1u << lane) - 1u;
    for (int base = 0; base < NB; base += blockDim.x) {
        const int i = base + threadIdx.x;
        const unsigned k = i < NB ? fkey(s[i]) : 0u;
        const bool gt = i < NB && k > T, eq = i < NB && k == T;
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        int og = 0, oe = 0;
        if (lane == 0) {
            if (bg) og = atomicAdd(&s_gt, __popc(bg));
            if (be) oe = atomicAdd(&s_eq, __popc(be));
        }
        og = __shfl_sync(0xffffffffu, og, 0);
        oe = __shfl_sync(0xffffffffu, oe, 0);
        if (gt) out[og + __popc(bg & lt)] = i;
        if (eq) {
            const int p = oe + __popc(be & lt);
            if (p < need_eq) out[K - need_eq + p] = i;
        }
    }
    if (threadIdx.x == 0) out_thr[qi] = T;
}
