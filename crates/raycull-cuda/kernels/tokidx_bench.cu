// B6: kernels exclusivos de micro-benchmark del índice por token (raycull-bench).
// Se compilan una sola vez a tokidx_bench.cubin (sin duplicarse por geometría del motor).
#include "tokidx_common.cuh"

template <int D>
__device__ __forceinline__ float dot_i8(const int8_t* c, const float* z) {
    float acc = 0.f;
    if (D == 16) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(c));
        const char4* v = reinterpret_cast<const char4*>(&raw);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            acc += v[k].x * z[4 * k] + v[k].y * z[4 * k + 1] + v[k].z * z[4 * k + 2] + v[k].w * z[4 * k + 3];
    } else {  // D == 8
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(c));
        const char4* v = reinterpret_cast<const char4*>(&raw);
#pragma unroll
        for (int k = 0; k < 2; ++k)
            acc += v[k].x * z[4 * k] + v[k].y * z[4 * k + 1] + v[k].z * z[4 * k + 2] + v[k].w * z[4 * k + 3];
    }
    return acc;
}

template <int D>
__device__ __forceinline__ void block_scores_i8(const int8_t* __restrict__ codes, const __half* __restrict__ scales,
                                                const float* __restrict__ z, int N, float* __restrict__ out) {
    const int qi = blockIdx.y;
    const int NB = N / S;
    __shared__ float sz[D];
    if (threadIdx.x < D) sz[threadIdx.x] = z[(size_t)qi * D + threadIdx.x];
    __syncthreads();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= NB) return;
    float zr[D];
#pragma unroll
    for (int d = 0; d < D; ++d) zr[d] = sz[d];
    const size_t t0 = (size_t)qi * N + (size_t)b * S;
    const int8_t* c = codes + t0 * D;
    __half sh[S];
    *reinterpret_cast<uint4*>(&sh[0]) = __ldg(reinterpret_cast<const uint4*>(scales + t0));
    *reinterpret_cast<uint4*>(&sh[8]) = __ldg(reinterpret_cast<const uint4*>(scales + t0 + 8));
    float best = -FLT_MAX;
#pragma unroll
    for (int t = 0; t < S; ++t) best = fmaxf(best, dot_i8<D>(c + t * D, zr) * __half2float(sh[t]));
    out[(size_t)qi * NB + b] = best;
}

extern "C" __global__ void __launch_bounds__(256)
tok_scores_i8_d16(const int8_t* codes, const __half* scales, const float* z, int N, float* out) {
    block_scores_i8<16>(codes, scales, z, N, out);
}

extern "C" __global__ void __launch_bounds__(256)
tok_scores_i8_d8(const int8_t* codes, const __half* scales, const float* z, int N, float* out) {
    block_scores_i8<8>(codes, scales, z, N, out);
}

extern "C" __global__ void __launch_bounds__(256)
tok_scores_i4_d16(const uint8_t* __restrict__ codes, const __half* __restrict__ scales, const float* __restrict__ z,
                  int N, float* __restrict__ out) {
    const int qi = blockIdx.y;
    const int NB = N / S;
    __shared__ float sz[16];
    if (threadIdx.x < 16) sz[threadIdx.x] = z[(size_t)qi * 16 + threadIdx.x];
    __syncthreads();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= NB) return;
    float zr[16];
#pragma unroll
    for (int d = 0; d < 16; ++d) zr[d] = sz[d];
    const size_t t0 = (size_t)qi * N + (size_t)b * S;
    const uint8_t* c = codes + t0 * 8;
    __half sh[S];
    *reinterpret_cast<uint4*>(&sh[0]) = __ldg(reinterpret_cast<const uint4*>(scales + t0));
    *reinterpret_cast<uint4*>(&sh[8]) = __ldg(reinterpret_cast<const uint4*>(scales + t0 + 8));
    float best = -FLT_MAX;
#pragma unroll
    for (int t = 0; t < S; ++t) {
        const uint2 w = __ldg(reinterpret_cast<const uint2*>(c + t * 8));
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc += (float)(((int)(w.x << (28 - 4 * k))) >> 28) * zr[k];
            acc += (float)(((int)(w.y << (28 - 4 * k))) >> 28) * zr[8 + k];
        }
        best = fmaxf(best, acc * __half2float(sh[t]));
    }
    out[(size_t)qi * NB + b] = best;
}

extern "C" __global__ void __launch_bounds__(256)
tok_scores_f16_d16(const __half* __restrict__ codes, const __half* __restrict__ unused, const float* __restrict__ z,
                   int N, float* __restrict__ out) {
    const int qi = blockIdx.y;
    const int NB = N / S;
    __shared__ float sz[16];
    if (threadIdx.x < 16) sz[threadIdx.x] = z[(size_t)qi * 16 + threadIdx.x];
    __syncthreads();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= NB) return;
    float zr[16];
#pragma unroll
    for (int d = 0; d < 16; ++d) zr[d] = sz[d];
    const __half* c = codes + ((size_t)qi * N + (size_t)b * S) * 16;
    float best = -FLT_MAX;
#pragma unroll 4
    for (int t = 0; t < S; ++t) {
        const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(c + t * 16));
        const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(c + t * 16 + 8));
        const __half2* h0 = reinterpret_cast<const __half2*>(&r0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&r1);
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 a = __half22float2(h0[k]);
            const float2 bb = __half22float2(h1[k]);
            acc += a.x * zr[2 * k] + a.y * zr[2 * k + 1] + bb.x * zr[8 + 2 * k] + bb.y * zr[8 + 2 * k + 1];
        }
        best = fmaxf(best, acc);
    }
    out[(size_t)qi * NB + b] = best;
}

extern "C" __global__ void __launch_bounds__(512)
radix_topk(const float* __restrict__ sc, int NB, int K, int* __restrict__ out_idx, unsigned* __restrict__ out_thr) {
    radix_body(sc, NB, K, out_idx, out_thr, K);
}

extern "C" __global__ void fill_i8(int8_t* p, unsigned long long n, unsigned seed) {
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        p[i] = (int8_t)((int)(u01(i, seed) * 255.f) - 127);
}

__device__ __forceinline__ void quant_z16(const float* z, int* sq, float* s_scale, bool order_i4) {
    if (threadIdx.x < 32) {
        const float v = threadIdx.x < 16 ? z[threadIdx.x] : 0.f;
        float m = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float sc = fmaxf(m, 1e-12f) / 127.f;
        const int q = __float2int_rn(v / sc);
        __shared__ int qv[16];
        if (threadIdx.x < 16) qv[threadIdx.x] = q;
        __syncwarp();
        if (threadIdx.x == 0) {
            *s_scale = sc;
            if (order_i4) {
                sq[0] = pack4(qv[0], qv[2], qv[4], qv[6]);
                sq[1] = pack4(qv[1], qv[3], qv[5], qv[7]);
                sq[2] = pack4(qv[8], qv[10], qv[12], qv[14]);
                sq[3] = pack4(qv[9], qv[11], qv[13], qv[15]);
            } else {
                for (int k = 0; k < 4; ++k) sq[k] = pack4(qv[4 * k], qv[4 * k + 1], qv[4 * k + 2], qv[4 * k + 3]);
            }
        }
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(256)
tok_scores_i4_d16_v2(const uint8_t* __restrict__ codes, const __half* __restrict__ scales, const float* __restrict__ z,
                     int N, float* __restrict__ out) {
    const int qi = blockIdx.y;
    const int NB = N / S;
    __shared__ int sq[4];
    __shared__ float szs;
    quant_z16(z + (size_t)qi * 16, sq, &szs, true);
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= NB) return;
    const int zx_lo = sq[0], zx_hi = sq[1], zy_lo = sq[2], zy_hi = sq[3];
    const size_t t0 = (size_t)qi * N + (size_t)b * S;
    const uint4* c = reinterpret_cast<const uint4*>(codes + t0 * 8);
    __half sh[S];
    *reinterpret_cast<uint4*>(&sh[0]) = __ldg(reinterpret_cast<const uint4*>(scales + t0));
    *reinterpret_cast<uint4*>(&sh[8]) = __ldg(reinterpret_cast<const uint4*>(scales + t0 + 8));
    float best = -FLT_MAX;
#pragma unroll
    for (int p = 0; p < S / 2; ++p) {
        const uint4 w = __ldg(c + p);
        int a0 = __dp4a(s4lo(w.x), zx_lo, 0);
        a0 = __dp4a(s4hi(w.x), zx_hi, a0);
        a0 = __dp4a(s4lo(w.y), zy_lo, a0);
        a0 = __dp4a(s4hi(w.y), zy_hi, a0);
        int a1 = __dp4a(s4lo(w.z), zx_lo, 0);
        a1 = __dp4a(s4hi(w.z), zx_hi, a1);
        a1 = __dp4a(s4lo(w.w), zy_lo, a1);
        a1 = __dp4a(s4hi(w.w), zy_hi, a1);
        best = fmaxf(best, fmaxf((float)a0 * __half2float(sh[2 * p]), (float)a1 * __half2float(sh[2 * p + 1])));
    }
    out[(size_t)qi * NB + b] = best * szs;
}

extern "C" __global__ void __launch_bounds__(256)
tok_scores_i8_d16_v2(const int8_t* __restrict__ codes, const __half* __restrict__ scales, const float* __restrict__ z,
                     int N, float* __restrict__ out) {
    const int qi = blockIdx.y;
    const int NB = N / S;
    __shared__ int sq[4];
    __shared__ float szs;
    quant_z16(z + (size_t)qi * 16, sq, &szs, false);
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= NB) return;
    const int z0 = sq[0], z1 = sq[1], z2 = sq[2], z3 = sq[3];
    const size_t t0 = (size_t)qi * N + (size_t)b * S;
    const int4* c = reinterpret_cast<const int4*>(codes + t0 * 16);
    __half sh[S];
    *reinterpret_cast<uint4*>(&sh[0]) = __ldg(reinterpret_cast<const uint4*>(scales + t0));
    *reinterpret_cast<uint4*>(&sh[8]) = __ldg(reinterpret_cast<const uint4*>(scales + t0 + 8));
    float best = -FLT_MAX;
#pragma unroll
    for (int t = 0; t < S; ++t) {
        const int4 w = __ldg(c + t);
        int a = __dp4a(w.x, z0, 0);
        a = __dp4a(w.y, z1, a);
        a = __dp4a(w.z, z2, a);
        a = __dp4a(w.w, z3, a);
        best = fmaxf(best, (float)a * __half2float(sh[t]));
    }
    out[(size_t)qi * NB + b] = best * szs;
}

__device__ __forceinline__ void hist_add_warp(unsigned* hist, bool active, unsigned bucket) {
    const unsigned key = active ? bucket : 0xFFFFFFFFu;
    const unsigned peers = __match_any_sync(0xffffffffu, key);
    const int lane = threadIdx.x & 31;
    if (active && lane == __ffs(peers) - 1) atomicAdd(&hist[bucket], (unsigned)__popc(peers));
}

__device__ __forceinline__ void warp_append(int* counter, int* out, int offset, bool take, int value) {
    const unsigned m = __ballot_sync(0xffffffffu, take);
    if (!m) return;
    const int lane = threadIdx.x & 31;
    int base = 0;
    if (lane == __ffs(m) - 1) base = atomicAdd(counter, __popc(m));
    base = __shfl_sync(0xffffffffu, base, __ffs(m) - 1);
    if (take) out[offset + base + __popc(m & ((1u << lane) - 1))] = value;
}

extern "C" __global__ void __launch_bounds__(1024)
radix_topk_v2(const float* __restrict__ sc, int NB, int K, int* __restrict__ out_idx, unsigned* __restrict__ out_thr) {
    const int qi = blockIdx.x;
    const float* s = sc + (size_t)qi * NB;
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_mask, s_krem;
    __shared__ int s_gt, s_eq;
    if (threadIdx.x == 0) { s_prefix = 0; s_mask = 0; s_krem = K; s_gt = 0; s_eq = 0; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask;
        for (int base = 0; base < NB; base += blockDim.x) {
            const int i = base + threadIdx.x;
            const unsigned k = i < NB ? fkey(s[i]) : 0u;
            hist_add_warp(hist, i < NB && (k & mask) == prefix, (k >> shift) & 255u);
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
        }
        __syncthreads();
    }
    const unsigned T = s_prefix;
    const int need_eq = (int)s_krem;
    int* out = out_idx + (size_t)qi * K;
    for (int base = 0; base < NB; base += blockDim.x) {
        const int i = base + threadIdx.x;
        const unsigned k = i < NB ? fkey(s[i]) : 0u;
        warp_append(&s_gt, out, 0, i < NB && k > T, i);
        if (i < NB && k == T) {
            const int p = atomicAdd(&s_eq, 1);
            if (p < need_eq) out[K - need_eq + p] = i;
        }
    }
    if (threadIdx.x == 0) out_thr[qi] = T;
}

struct TopkState {
    unsigned prefix, mask, krem, gt, eq, pad[3];
};

extern "C" __global__ void __launch_bounds__(512)
topk_hist_multi(const float* __restrict__ sc, int NB, int shift, const TopkState* __restrict__ st,
                unsigned* __restrict__ ghist) {
    const int qi = blockIdx.y;
    const float* s = sc + (size_t)qi * NB;
    __shared__ unsigned hist[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const unsigned prefix = shift == 24 ? 0u : st[qi].prefix, mask = shift == 24 ? 0u : st[qi].mask;
    const int chunk = (NB + gridDim.x - 1) / gridDim.x;
    const int lo = blockIdx.x * chunk, hi = min(NB, lo + chunk);
    for (int base = lo; base < hi; base += blockDim.x) {
        const int i = base + threadIdx.x;
        const unsigned k = i < hi ? fkey(s[i]) : 0u;
        hist_add_warp(hist, i < hi && (k & mask) == prefix, (k >> shift) & 255u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        if (hist[i]) atomicAdd(&ghist[(size_t)qi * 256 + i], hist[i]);
}

extern "C" __global__ void topk_pick_multi(int shift, int K, TopkState* __restrict__ st, unsigned* __restrict__ ghist) {
    const int qi = blockIdx.x;
    unsigned* h = ghist + (size_t)qi * 256;
    if (threadIdx.x == 0) {
        TopkState s = st[qi];
        if (shift == 24) { s.prefix = 0; s.mask = 0; s.krem = K; }
        unsigned cum = 0;
        int d = 255;
        for (; d > 0; --d) {
            if (cum + h[d] >= s.krem) break;
            cum += h[d];
        }
        s.prefix |= (unsigned)d << shift;
        s.mask |= 255u << shift;
        s.krem -= cum;
        s.gt = 0;
        s.eq = 0;
        st[qi] = s;
    }
    __syncwarp();
    for (int i = threadIdx.x; i < 256; i += 32) h[i] = 0;
}

extern "C" __global__ void __launch_bounds__(512)
topk_gather_multi(const float* __restrict__ sc, int NB, int K, TopkState* __restrict__ st, int* __restrict__ out_idx,
                  unsigned* __restrict__ out_thr) {
    const int qi = blockIdx.y;
    const float* s = sc + (size_t)qi * NB;
    const unsigned T = st[qi].prefix;
    const int need_eq = (int)st[qi].krem;
    int* out = out_idx + (size_t)qi * K;
    const int chunk = (NB + gridDim.x - 1) / gridDim.x;
    const int lo = blockIdx.x * chunk, hi = min(NB, lo + chunk);
    for (int base = lo; base < hi; base += blockDim.x) {
        const int i = base + threadIdx.x;
        const unsigned k = i < hi ? fkey(s[i]) : 0u;
        warp_append(reinterpret_cast<int*>(&st[qi].gt), out, 0, i < hi && k > T, i);
        if (i < hi && k == T) {
            const int p = atomicAdd(reinterpret_cast<int*>(&st[qi].eq), 1);
            if (p < need_eq) out[K - need_eq + p] = i;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out_thr[qi] = T;
}
