// B5: atención de decode (flash-decoding split-K) sobre KV en bloques.
//
// Disposición del KV (idéntica en CPU y GPU), en half:
//   kv[bloque_global][H][2][S][D]   (K y luego V de cada cabeza KV, contiguos)
//   bloque_global = f * flow_stride + (sel ? sel[f*nb + i] : i)
// Cada CTA (4 warps) procesa `tok_per_split` tokens de una cabeza KV de un flujo y sus G cabezas de
// consulta (GQA). Cada lane lleva 4 dimensiones (D = 128). `attn_reduce` fusiona los trozos (LSE).
// `kv` puede ser memoria de dispositivo o memoria host mapeada (zero-copy por PCIe).
#include "common.cuh"

#define D 128
#define G 4
#define WARPS 4

extern "C" __global__ void __launch_bounds__(WARPS * 32)
attn_partial(const __half* __restrict__ kv, const float* __restrict__ q, const int* __restrict__ sel,
             int H, int S, int nb, long long flow_stride, int tok_per_split, float* __restrict__ part_m,
             float* __restrict__ part_l, float* __restrict__ part_acc) {
    const int split = blockIdx.x, h = blockIdx.y, f = blockIdx.z, splits = gridDim.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int total = nb * S;
    const int t0 = split * tok_per_split;
    const int t1 = min(total, t0 + tok_per_split);

    float qr[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4 v = *reinterpret_cast<const float4*>(q + (((size_t)f * H + h) * G + g) * D + lane * 4);
        qr[g][0] = v.x; qr[g][1] = v.y; qr[g][2] = v.z; qr[g][3] = v.w;
    }
    float m[G], l[G], acc[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -1e30f; l[g] = 0.f;
        acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.f;
    }

    const int per_warp = (t1 - t0 + WARPS - 1) / WARPS;
    const int w0 = t0 + warp * per_warp;
    const int w1 = min(t1, w0 + per_warp);
    const size_t tile = (size_t)2 * S * D;  // halves por (bloque, cabeza)

#pragma unroll 2
    for (int t = w0; t < w1; ++t) {
        const int bi = t / S, off = t - bi * S;
        const long long blk = (long long)f * flow_stride + (sel ? sel[(size_t)f * nb + bi] : bi);
        const __half* kp = kv + ((size_t)blk * H + h) * tile + (size_t)off * D + lane * 4;
        const uint2 kr = *reinterpret_cast<const uint2*>(kp);
        const uint2 vr = *reinterpret_cast<const uint2*>(kp + (size_t)S * D);
        const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
        const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
        const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
        const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
        float s[G];
#pragma unroll
        for (int g = 0; g < G; ++g)
            s[g] = qr[g][0] * k01.x + qr[g][1] * k01.y + qr[g][2] * k23.x + qr[g][3] * k23.y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int g = 0; g < G; ++g) s[g] += __shfl_xor_sync(0xffffffffu, s[g], o);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float mn = fmaxf(m[g], s[g]);
            const float c = __expf(m[g] - mn);
            const float p = __expf(s[g] - mn);
            l[g] = l[g] * c + p;
            acc[g][0] = acc[g][0] * c + p * v01.x;
            acc[g][1] = acc[g][1] * c + p * v01.y;
            acc[g][2] = acc[g][2] * c + p * v23.x;
            acc[g][3] = acc[g][3] * c + p * v23.y;
            m[g] = mn;
        }
    }

    __shared__ float sm[WARPS][G], sl[WARPS][G];
    __shared__ float sa[WARPS][G][D];
    if (lane == 0)
#pragma unroll
        for (int g = 0; g < G; ++g) { sm[warp][g] = m[g]; sl[warp][g] = l[g]; }
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int j = 0; j < 4; ++j) sa[warp][g][lane * 4 + j] = acc[g][j];
    __syncthreads();

    const int d = threadIdx.x;  // 128 hilos == D
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float M = -1e30f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) M = fmaxf(M, sm[w][g]);
        float L = 0.f, A = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            const float e = __expf(sm[w][g] - M);
            L += sl[w][g] * e;
            A += sa[w][g][d] * e;
        }
        const size_t o = (((size_t)f * H + h) * G + g) * splits + split;
        part_acc[o * D + d] = A;
        if (d == 0) { part_m[o] = M; part_l[o] = L; }
    }
}

// grid (H*G, B), block D. out: [B][H*G][D]; lse: [B][H*G]
extern "C" __global__ void attn_reduce(const float* __restrict__ part_m, const float* __restrict__ part_l,
                                       const float* __restrict__ part_acc, int splits, float* __restrict__ out,
                                       float* __restrict__ lse) {
    const int hg = blockIdx.x, f = blockIdx.y, HG = gridDim.x, d = threadIdx.x;
    const size_t base = ((size_t)f * HG + hg) * splits;
    float M = -1e30f;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, part_m[base + s]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float e = __expf(part_m[base + s] - M);
        L += part_l[base + s] * e;
        A += part_acc[(base + s) * D + d] * e;
    }
    out[((size_t)f * HG + hg) * D + d] = A / L;
    if (d == 0) lse[(size_t)f * HG + hg] = M + logf(L);
}
