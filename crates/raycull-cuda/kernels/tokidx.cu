// B6: índice por token de las capas de memoria (Fase 1, diseño recomendado).
//
//   puntuación(t)      = escala_t · (z · c_t)        c_t ∈ int8^D (o half^D), escala_t half
//   puntuación(bloque) = max_{t ∈ bloque} puntuación(t)        bloques de S = 16 tokens
//   selección          = top-K exacto de bloques por consulta (radix select de 4 pasadas, sin ordenar)
//
// Disposición: codes [BH][N][D], scales [BH][N] (half), z [BH][D] (float), block_scores [BH][NB].
#include "common.cuh"
#include "step.cuh"

#define S 16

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

// Un hilo por bloque de 16 tokens.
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

// Variante int4: 16 dims empaquetadas en 8 bytes por token (nibbles con signo, complemento a 2).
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

// Variante fp16 (sin escala): codes half [BH][N][16].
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

__device__ __forceinline__ unsigned fkey(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Top-K exacto por consulta: un CTA por consulta, 4 pasadas de histograma de 8 bits (MSB→LSB) para
// hallar la clave del K-ésimo mayor; una pasada final escribe los K índices (sin ordenar).
__device__ __forceinline__ void radix_body(const float* __restrict__ sc, int NB, int K, int* __restrict__ out_idx, unsigned* __restrict__ out_thr,
                                           int ostride) {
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

extern "C" __global__ void __launch_bounds__(512)
radix_topk(const float* __restrict__ sc, int NB, int K, int* __restrict__ out_idx, unsigned* __restrict__ out_thr) {
    radix_body(sc, NB, K, out_idx, out_thr, K);
}

// Top-K exacto para el decode estático: selección por cubetas en tres pasadas sobre las puntuaciones
// (mín/máx, histograma de 2048 cubetas lineales en [mín, máx], recogida). Lo que cae por encima de la
// cubeta frontera entra directamente; dentro de ella se ordena exactamente por (valor, índice) entre los
// candidatos (≤ CMAX). Con empates masivos (más candidatos) recurre al radix. Salida con stride `kmax`.
#define NBK 2048
#define CMAX 2048
__device__ __forceinline__ void bucket_body(const float* __restrict__ sc, int NB, int K, int* __restrict__ out_idx,
                                            unsigned* __restrict__ out_thr, int kmax) {
    const int qi = blockIdx.x;
    const float* s = sc + (size_t)qi * NB;
    int* out = out_idx + (size_t)qi * kmax;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __shared__ int hist[NBK];
    __shared__ float cv[CMAX];
    __shared__ int ci[CMAX];
    __shared__ float rmn[32], rmx[32];
    __shared__ int s_b, s_need, s_cnt, s_gt;
    float mn = FLT_MAX, mx = -FLT_MAX;
    for (int i = threadIdx.x; i < NB; i += blockDim.x) {
        const float v = s[i];
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    if (lane == 0) { rmn[warp] = mn; rmx[warp] = mx; }
    for (int i = threadIdx.x; i < NBK; i += blockDim.x) hist[i] = 0;
    if (threadIdx.x == 0) { s_cnt = 0; s_gt = 0; s_b = 0; s_need = K; }
    __syncthreads();
    mn = rmn[0]; mx = rmx[0];
    for (int w = 1; w < nw; ++w) { mn = fminf(mn, rmn[w]); mx = fmaxf(mx, rmx[w]); }
    const float scale = mx > mn ? (float)NBK / (mx - mn) : 0.f;
#define BUCKET(v) min(NBK - 1, (int)(((v) - mn) * scale))
    for (int i = threadIdx.x; i < NB; i += blockDim.x) atomicAdd(&hist[BUCKET(s[i])], 1);
    __syncthreads();
    if (warp == 0) {  // cubeta frontera: suma desde arriba, 64 cubetas por hilo
        const int top = NBK - 1 - lane * (NBK / 32);
        int tot = 0;
        for (int r = 0; r < NBK / 32; ++r) tot += hist[top - r];
        int incl = tot;
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += n;
        }
        const int excl = incl - tot;
        if (excl < K && K <= incl) {
            int cum = excl;
            for (int r = 0; r < NBK / 32; ++r) {
                const int d = top - r;
                if (cum + hist[d] >= K) { s_b = d; s_need = K - cum; break; }
                cum += hist[d];
            }
        }
    }
    __syncthreads();
    const int bstar = s_b, need = s_need, cnt_b = hist[bstar];
    if (cnt_b > CMAX) {  // empates masivos: radix exacto
        radix_body(sc, NB, K, out_idx, out_thr, kmax);
        return;
    }
    const unsigned lt = (1u << lane) - 1u;
    for (int base = 0; base < NB; base += blockDim.x) {
        const int i = base + threadIdx.x;
        float v = 0.f;
        int b = -1;
        if (i < NB) { v = s[i]; b = BUCKET(v); }
        const bool gt = b > bstar, eq = b == bstar;
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        int og = 0, oe = 0;
        if (lane == 0) {
            if (bg) og = atomicAdd(&s_gt, __popc(bg));
            if (be) oe = atomicAdd(&s_cnt, __popc(be));
        }
        og = __shfl_sync(0xffffffffu, og, 0);
        oe = __shfl_sync(0xffffffffu, oe, 0);
        if (gt) out[og + __popc(bg & lt)] = i;
        if (eq) { const int p = oe + __popc(be & lt); cv[p] = v; ci[p] = i; }
    }
#undef BUCKET
    __syncthreads();
    for (int c = threadIdx.x; c < cnt_b; c += blockDim.x) {
        const float v = cv[c];
        const int idx = ci[c];
        int r = 0;
        for (int j = 0; j < cnt_b; ++j) {
            const float w = cv[j];
            r += (w > v) || (w == v && ci[j] < idx);
        }
        if (r < need) out[K - need + r] = idx;
    }
    if (threadIdx.x == 0) out_thr[qi] = (unsigned)bstar;
}

extern "C" __global__ void __launch_bounds__(1024)
radix_topk_dyn(const float* __restrict__ sc, const StepDyn* __restrict__ dyn, int* __restrict__ out_idx, unsigned* __restrict__ out_thr,
               int kmax, int kl) {
    if (!dyn->pruned) return;
    // kl > 0: presupuesto propio de la capa (≤ el global dyn->K, que dimensiona los búferes)
    bucket_body(sc, dyn->nb, kl > 0 ? min(kl, dyn->K) : dyn->K, out_idx, out_thr, kmax);
}

// Top-K exacto por filas (prefill disperso): fila r = sc[r·NB ..], salida out[r·kstride ..]. grid filas.
extern "C" __global__ void __launch_bounds__(1024)
bucket_topk_rows(const float* __restrict__ sc, int NB, int K, int* __restrict__ out_idx, unsigned* __restrict__ out_thr, int kstride) {
    bucket_body(sc, NB, K, out_idx, out_thr, kstride);
}

// Relleno de códigos int8 aleatorios en [-127, 127].
extern "C" __global__ void fill_i8(int8_t* p, unsigned long long n, unsigned seed) {
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        p[i] = (int8_t)((int)(u01(i, seed) * 255.f) - 127);
}

// =====================================================================================================
// v2 — puntuación con __dp4a (consulta cuantizada a int8 dentro del kernel) y top-K con histogramas
// agregados por warp (__match_any_sync) + recogida agregada por warp. Variante multi-CTA para N grandes.
// =====================================================================================================

__device__ __forceinline__ int pack4(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}
// Nibbles con signo de las posiciones pares (lo) / impares (hi) de una palabra → 4 bytes int8.
__device__ __forceinline__ int s4lo(unsigned w) { return (int)__vsub4((w & 0x0F0F0F0Fu) ^ 0x08080808u, 0x08080808u); }
__device__ __forceinline__ int s4hi(unsigned w) { return (int)__vsub4(((w >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u, 0x08080808u); }

// Cuantiza z (16 dims) a int8 simétrico; deja en shared las 4 palabras empaquetadas y la escala.
// order_i4: empaquetado para int4 (pares/impares por palabra); si no, consecutivo (int8).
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
            if (order_i4) {  // palabra x: dims 0..7 (lo = 0,2,4,6 ; hi = 1,3,5,7) ; palabra y: dims 8..15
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
    const uint4* c = reinterpret_cast<const uint4*>(codes + t0 * 8);  // 2 tokens por uint4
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
    const int4* c = reinterpret_cast<const int4*>(codes + t0 * 16);  // 1 token por int4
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

// Suma agregada por warp en un histograma de shared: una atómica por cubo distinto del warp.
__device__ __forceinline__ void hist_add_warp(unsigned* hist, bool active, unsigned bucket) {
    const unsigned key = active ? bucket : 0xFFFFFFFFu;
    const unsigned peers = __match_any_sync(0xffffffffu, key);
    const int lane = threadIdx.x & 31;
    if (active && lane == __ffs(peers) - 1) atomicAdd(&hist[bucket], (unsigned)__popc(peers));
}

// Escritura agregada por warp en out[] con un contador en shared/global.
__device__ __forceinline__ void warp_append(int* counter, int* out, int offset, bool take, int value) {
    const unsigned m = __ballot_sync(0xffffffffu, take);
    if (!m) return;
    const int lane = threadIdx.x & 31;
    int base = 0;
    if (lane == __ffs(m) - 1) base = atomicAdd(counter, __popc(m));
    base = __shfl_sync(0xffffffffu, base, __ffs(m) - 1);
    if (take) out[offset + base + __popc(m & ((1u << lane) - 1))] = value;
}

// Top-K exacto, un CTA (1024 hilos) por consulta.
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
        // empates en T: rara vez más de uno; se recogen sin agregar
        if (i < NB && k == T) {
            const int p = atomicAdd(&s_eq, 1);
            if (p < need_eq) out[K - need_eq + p] = i;
        }
    }
    if (threadIdx.x == 0) out_thr[qi] = T;
}

// ---- multi-CTA: estado por consulta en global ----
struct TopkState {
    unsigned prefix, mask, krem, gt, eq, pad[3];
};

// Pasada de histograma repartida en gridDim.x CTAs por consulta.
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

// Elige el dígito de la pasada, actualiza el estado y limpia el histograma. Un CTA de 32 hilos por consulta.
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

// Recogida final repartida en CTAs: contadores globales por consulta.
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

// =====================================================================================================
// Índice por token dentro del motor: escritura de códigos (φ), consulta (ψ) y puntuación con stride.
// Pesos por unidad (fp32): w1 [in][256], b1 [256], w2 [256][16], b2 [16], mu/sd [in].
// =====================================================================================================
#define HID 256
// Dimensión del índice (se compila una variante por dimensión: 16 o 32). Códigos int4 de DIDX/2 bytes por token,
// en palabras de 32 bits con 8 dimensiones cada una (dimensión d en el nibble d % 8 de la palabra d / 8).
#ifndef DIDX
#define DIDX 16
#endif
#define CB (DIDX / 2)      // bytes por código
#define NW (DIDX / 8)      // palabras por código
#define NSEG (256 / DIDX)  // segmentos de la segunda capa con 256 hilos
#define NKVH NKV
#define GQ (NQ / NKV)
#define QB (16 * 64 / HD)  // filas por CTA en tok_query_batch (cabe en 48 KB de shared)

__device__ __forceinline__ float gelu_erf(float a) { return 0.5f * a * (1.f + erff(a * 0.70710678118f)); }

// Cuantiza c[DIDX] a int4 simétrico (absmax/7) y escribe el código del token en dst (CB bytes) y su escala.
__device__ __forceinline__ void store_code(const float* c, uint8_t* dst, __half* scale) {
    float am = 0.f;
    for (int d = 0; d < DIDX; ++d) am = fmaxf(am, fabsf(c[d]));
    const float sc = fmaxf(am, 1e-6f) / 7.f;
    unsigned w[NW];
#pragma unroll
    for (int k = 0; k < NW; ++k) w[k] = 0;
    for (int d = 0; d < DIDX; ++d) {
        const int q = (int)fminf(fmaxf(rintf(c[d] / sc), -7.f), 7.f);
        w[d >> 3] |= (unsigned)(q & 0xF) << (4 * (d & 7));
    }
#if DIDX == 16
    *reinterpret_cast<uint2*>(dst) = make_uint2(w[0], w[1]);
#else
    *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
#endif
    *scale = __float2half(sc);
}

// Palabras del código de un token.
__device__ __forceinline__ void load_code(const uint8_t* p, unsigned* w) {
#if DIDX == 16
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
    w[0] = v.x; w[1] = v.y;
#else
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
    w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
#endif
}

// z (DIDX dims) → int8 simétrico empaquetado en el orden de los códigos int4: sq[2k] = dims pares de la palabra k,
// sq[2k+1] = impares. Un warp; deja sq y la escala en shared.
__device__ __forceinline__ void quant_zd(const float* z, int* sq, float* s_scale) {
    if (threadIdx.x < 32) {
        const float v = threadIdx.x < DIDX ? z[threadIdx.x] : 0.f;
        float m = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float sc = fmaxf(m, 1e-12f) / 127.f;
        __shared__ int qv[DIDX];
        if (threadIdx.x < DIDX) qv[threadIdx.x] = __float2int_rn(v / sc);
        __syncwarp();
        if (threadIdx.x == 0) {
            *s_scale = sc;
#pragma unroll
            for (int k = 0; k < NW; ++k) {
                sq[2 * k] = pack4(qv[8 * k], qv[8 * k + 2], qv[8 * k + 4], qv[8 * k + 6]);
                sq[2 * k + 1] = pack4(qv[8 * k + 1], qv[8 * k + 3], qv[8 * k + 5], qv[8 * k + 7]);
            }
        }
    }
    __syncthreads();
}

// z_q·c_t en enteros (dp4a sobre los nibbles con signo).
__device__ __forceinline__ int dot_code(const unsigned* w, const int* zq) {
    int a = 0;
#pragma unroll
    for (int k = 0; k < NW; ++k) {
        a = __dp4a(s4lo(w[k]), zq[2 * k], a);
        a = __dp4a(s4hi(w[k]), zq[2 * k + 1], a);
    }
    return a;
}

// Códigos int4 de los tokens [start, start+C) de una cabeza KV: x = [k_t, k_{t-1}] (pre-RoPE, normalizado).
// kpre [C][NKV][64]; carry [NKV][64] = k_pre del token start-1. grid ceil(C/16), block 256.
extern "C" __global__ void __launch_bounds__(256)
tok_codes_i4(const float* __restrict__ kpre, const float* __restrict__ carry, int C, int g, int start,
             const float* __restrict__ w1, const float* __restrict__ b1, const float* __restrict__ w2, const float* __restrict__ b2,
             const float* __restrict__ mu, const float* __restrict__ sd, uint8_t* __restrict__ codes, __half* __restrict__ scales,
             const StepDyn* __restrict__ dyn) {
    if (dyn) start = dyn->pos;
    const int r0 = blockIdx.x * 16;
    const int nt = min(16, C - r0);
    __shared__ float xs[16][2 * HD];
    __shared__ float hs[16][HID];
    __shared__ float cs[16][DIDX];
    for (int idx = threadIdx.x; idx < 16 * 2 * HD; idx += blockDim.x) {
        const int t = idx / (2 * HD), i = idx % (2 * HD);
        float v = 0.f;
        if (t < nt) {
            const int r = r0 + t;
            if (i < HD) v = kpre[((size_t)r * NKVH + g) * HD + i];
            else v = r > 0 ? kpre[((size_t)(r - 1) * NKVH + g) * HD + i - HD] : carry[g * HD + i - HD];
            v = (v - mu[i]) / sd[i];
        }
        xs[t][i] = v;
    }
    __syncthreads();
    {
        const int j = threadIdx.x;
        float acc[16];
#pragma unroll
        for (int t = 0; t < 16; ++t) acc[t] = b1[j];
        for (int i = 0; i < 2 * HD; ++i) {
            const float w = w1[i * HID + j];
#pragma unroll
            for (int t = 0; t < 16; ++t) acc[t] += xs[t][i] * w;
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) hs[t][j] = gelu_erf(acc[t]);
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < 16 * DIDX; idx += blockDim.x) {
        const int t = idx / DIDX, d = idx % DIDX;
        float c = b2[d];
        for (int j = 0; j < HID; ++j) c += hs[t][j] * w2[j * DIDX + d];
        cs[t][d] = c;
    }
    __syncthreads();
    if (threadIdx.x < nt) {
        const size_t pos = (size_t)start + r0 + threadIdx.x;
        store_code(cs[threadIdx.x], codes + pos * CB, scales + pos);
    }
}

// Consulta del índice: z[g] = ψ(q_pre del grupo g). q_pre [1][NQ][64]. grid NKV, block 256.
extern "C" __global__ void __launch_bounds__(256)
tok_query(const float* __restrict__ qpre, const float* __restrict__ w1, const float* __restrict__ b1, const float* __restrict__ w2,
          const float* __restrict__ b2, const float* __restrict__ mu, const float* __restrict__ sd, long long unit_stride_w1,
          long long unit_stride_mu, float* __restrict__ z, const StepDyn* __restrict__ dyn) {
    if (dyn && !dyn->pruned) return;
    const int g = blockIdx.x;
    const float* W1 = w1 + g * unit_stride_w1;
    const float* B1 = b1 + g * HID;
    const float* W2 = w2 + g * HID * DIDX;
    const float* B2 = b2 + g * DIDX;
    const float* MU = mu + g * unit_stride_mu;
    const float* SD = sd + g * unit_stride_mu;
    const int IN = GQ * HD;
    __shared__ float xs[GQ * HD];
    __shared__ float hs[HID];
    __shared__ float part[HID];
    for (int i = threadIdx.x; i < IN; i += blockDim.x) xs[i] = (qpre[(size_t)(g * GQ) * HD + i] - MU[i]) / SD[i];
    __syncthreads();
    const int j = threadIdx.x;
    float a = B1[j];
    for (int i = 0; i < IN; ++i) a += xs[i] * W1[i * HID + j];
    hs[j] = gelu_erf(a);
    __syncthreads();
    const int d = threadIdx.x % DIDX, seg = threadIdx.x / DIDX;  // NSEG segmentos de HID/NSEG ocultas
    float p = 0.f;
    for (int jj = seg * (HID / NSEG); jj < (seg + 1) * (HID / NSEG); ++jj) p += hs[jj] * W2[jj * DIDX + d];
    part[threadIdx.x] = p;
    __syncthreads();
    if (threadIdx.x < DIDX) {
        float c = B2[threadIdx.x];
        for (int s2 = 0; s2 < NSEG; ++s2) c += part[s2 * DIDX + threadIdx.x];
        z[g * DIDX + threadIdx.x] = c;
    }
}

// Puntuación int4 (dp4a) con stride `ld` (tokens) entre consultas: codes [Q][ld][CB], scales [Q][ld], z [Q][DIDX].
extern "C" __global__ void __launch_bounds__(256)
tok_scores_i4_ld(const uint8_t* __restrict__ codes, const __half* __restrict__ scales, const float* __restrict__ z,
                 int N, long long ld, float* __restrict__ out, const StepDyn* __restrict__ dyn) {
    if (dyn) {
        if (!dyn->pruned) return;
        N = dyn->nfar;
    }
    const int qi = blockIdx.y;
    const int NB = N / S;
    __shared__ int sq[2 * NW];
    __shared__ float szs;
    quant_zd(z + (size_t)qi * DIDX, sq, &szs);
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= NB) return;
    int zq[2 * NW];
#pragma unroll
    for (int k = 0; k < 2 * NW; ++k) zq[k] = sq[k];
    const size_t t0 = (size_t)qi * ld + (size_t)b * S;
    __half sh[S];
    *reinterpret_cast<uint4*>(&sh[0]) = __ldg(reinterpret_cast<const uint4*>(scales + t0));
    *reinterpret_cast<uint4*>(&sh[8]) = __ldg(reinterpret_cast<const uint4*>(scales + t0 + 8));
    float best = -FLT_MAX;
#pragma unroll
    for (int t = 0; t < S; ++t) {
        unsigned w[NW];
        load_code(codes + (t0 + t) * CB, w);
        best = fmaxf(best, (float)dot_code(w, zq) * __half2float(sh[t]));
    }
    out[(size_t)qi * NB + b] = best * szs;
}

// ----------------------------------------------------------------------------- MLP del índice para un token (decode)
// Primera capa repartida en muchos CTAs: hid[g][j] = gelu(b1[j] + Σ_i xn[i]·W1[i][j]), xn = (x - mu)/sd,
// x = [xa[0..na), xb[0..IN-na)] de la unidad g. grid (HID/32, NKV), block 256 (32 ocultas × 8 trozos).
extern "C" __global__ void __launch_bounds__(256)
tok_mlp1(const float* __restrict__ xa, long long xa_g, int na, const float* __restrict__ xb, long long xb_g, int IN,
         const float* __restrict__ w1, long long w1_g, const float* __restrict__ b1, const float* __restrict__ mu,
         const float* __restrict__ sd, long long mu_g, float* __restrict__ hid, const StepDyn* __restrict__ dyn, int need_pruned) {
    if (need_pruned && !dyn->pruned) return;
    const int g = blockIdx.y, lane = threadIdx.x & 31, sl = threadIdx.x >> 5;
    const int j = blockIdx.x * 32 + lane;
    const float* W1 = w1 + g * w1_g;
    const float* MU = mu + g * mu_g;
    const float* SD = sd + g * mu_g;
    __shared__ float xs[GQ * HD];
    __shared__ float part[8][32];
    for (int i = threadIdx.x; i < IN; i += blockDim.x) {
        const float x = i < na ? xa[g * xa_g + i] : xb[g * xb_g + i - na];
        xs[i] = (x - MU[i]) / SD[i];
    }
    __syncthreads();
    const int per = (IN + 7) / 8, i0 = sl * per, i1 = min(IN, i0 + per);
    float a = 0.f;
    for (int i = i0; i < i1; ++i) a += xs[i] * W1[(size_t)i * HID + j];
    part[sl][lane] = a;
    __syncthreads();
    if (sl == 0) {
        float s = b1[g * HID + j];
#pragma unroll
        for (int k = 0; k < 8; ++k) s += part[k][lane];
        hid[g * HID + j] = gelu_erf(s);
    }
}

// Segunda capa: c = b2 + W2ᵀ·hid. Si z no es nulo escribe z[g] (consulta); si no, cuantiza c a int4 y lo
// escribe como código del token dyn->pos. grid NKV, block 256.
extern "C" __global__ void __launch_bounds__(256)
tok_mlp2(const float* __restrict__ hid, const float* __restrict__ w2, long long w2_g, const float* __restrict__ b2,
         float* __restrict__ z, uint8_t* __restrict__ codes, long long codes_g, __half* __restrict__ scales, long long scales_g,
         const StepDyn* __restrict__ dyn, int need_pruned) {
    if (need_pruned && !dyn->pruned) return;
    const int g = blockIdx.x;
    const float* W2 = w2 + g * w2_g;
    __shared__ float hs[HID];
    __shared__ float part[HID];
    __shared__ float cs[DIDX];
    hs[threadIdx.x] = hid[g * HID + threadIdx.x];
    __syncthreads();
    const int d = threadIdx.x % DIDX, seg = threadIdx.x / DIDX;
    float p = 0.f;
    for (int jj = seg * (HID / NSEG); jj < (seg + 1) * (HID / NSEG); ++jj) p += hs[jj] * W2[jj * DIDX + d];
    part[threadIdx.x] = p;
    __syncthreads();
    if (threadIdx.x < DIDX) {
        float c = b2[g * DIDX + threadIdx.x];
        for (int s2 = 0; s2 < NSEG; ++s2) c += part[s2 * DIDX + threadIdx.x];
        cs[threadIdx.x] = c;
        if (z) z[g * DIDX + threadIdx.x] = c;
    }
    __syncthreads();
    if (!z && threadIdx.x == 0) {
        const size_t pos = (size_t)dyn->pos;
        store_code(cs, codes + g * codes_g + pos * CB, scales + g * scales_g + pos);
    }
}

// ----------------------------------------------------------------------------- prefill disperso
// ψ de C consultas (QB por CTA): z[g][r][16] = ψ_g(q_pre del grupo g en la fila r). qpre [C][NQ][64].
// grid (ceil(C/QB), NKV), block 256.
extern "C" __global__ void __launch_bounds__(256)
tok_query_batch(const float* __restrict__ qpre, int C, const float* __restrict__ w1, long long w1_g, const float* __restrict__ b1,
                const float* __restrict__ w2, long long w2_g, const float* __restrict__ b2, const float* __restrict__ mu,
                const float* __restrict__ sd, long long mu_g, float* __restrict__ z) {
    const int g = blockIdx.y, r0 = blockIdx.x * QB, nt = min(QB, C - r0);
    const float* W1 = w1 + g * w1_g;
    const float* W2 = w2 + g * w2_g;
    const float* MU = mu + g * mu_g;
    const float* SD = sd + g * mu_g;
    const int IN = GQ * HD;
    __shared__ float xs[QB][GQ * HD];
    __shared__ float hs[QB][HID];
    for (int idx = threadIdx.x; idx < QB * IN; idx += blockDim.x) {
        const int t = idx / IN, i = idx % IN;
        xs[t][i] = t < nt ? (qpre[((size_t)(r0 + t) * (NKVH * GQ) + g * GQ) * HD + i] - MU[i]) / SD[i] : 0.f;
    }
    __syncthreads();
    {
        const int j = threadIdx.x;
        float acc[QB];
#pragma unroll
        for (int t = 0; t < QB; ++t) acc[t] = b1[g * HID + j];
        for (int i = 0; i < IN; ++i) {
            const float w = W1[(size_t)i * HID + j];
#pragma unroll
            for (int t = 0; t < QB; ++t) acc[t] += xs[t][i] * w;
        }
#pragma unroll
        for (int t = 0; t < QB; ++t) hs[t][j] = gelu_erf(acc[t]);
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < QB * DIDX; idx += blockDim.x) {
        const int t = idx / DIDX, d = idx % DIDX;
        float c = b2[g * DIDX + d];
        for (int j = 0; j < HID; ++j) c += hs[t][j] * W2[j * DIDX + d];
        if (t < nt) z[((size_t)g * C + r0 + t) * DIDX + d] = c;
    }
}

// Puntuación de los bloques lejanos para cada tesela de 64 consultas del trozo:
// sc[g][tile][b] = max_{q ∈ tile} max_{t ∈ b} z_q·c_t (códigos int4 desde el sumidero, stride ld entre unidades).
// Cada hilo desempaqueta los 16 códigos de su bloque una vez y recorre todas las consultas (z int8 en shared).
// grid (ceil(nb/128), NKV), block 128.
// QMAXB: consultas por trozo que caben en shared (z int8 empaquetado): 2048 con d = 16, 1024 con d = 32.
#define QMAXB (DIDX == 32 ? 1024 : 2048)
extern "C" __global__ void __launch_bounds__(128)
tok_scores_tiles(const uint8_t* __restrict__ codes, const __half* __restrict__ scales, long long ld, const float* __restrict__ z,
                 int C, int nb, float* __restrict__ sc) {
    const int g = blockIdx.y;
    __shared__ int zq[QMAXB][2 * NW];
    __shared__ float zs[QMAXB];
    for (int q = threadIdx.x; q < C; q += blockDim.x) {
        const float* zp = z + ((size_t)g * C + q) * DIDX;
        float am = 0.f;
        for (int d = 0; d < DIDX; ++d) am = fmaxf(am, fabsf(zp[d]));
        const float s = fmaxf(am, 1e-12f) / 127.f;
        int w[2 * NW];
#pragma unroll
        for (int k = 0; k < 2 * NW; ++k) w[k] = 0;
        for (int d = 0; d < DIDX; ++d) {  // mismo orden que los códigos int4: pares (lo) / impares (hi) por palabra
            const int v = (int)rintf(zp[d] / s);
            w[(d >> 3) * 2 + (d & 1)] |= (v & 0xFF) << (8 * ((d & 7) >> 1));
        }
#pragma unroll
        for (int k = 0; k < 2 * NW; ++k) zq[q][k] = w[k];
        zs[q] = s;
    }
    __syncthreads();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const size_t t0 = (size_t)g * ld + (size_t)b * S;
    int cw[S][2 * NW];
    float cs[S];
#pragma unroll
    for (int t = 0; t < S; ++t) {
        unsigned w[NW];
        load_code(codes + (t0 + t) * CB, w);
#pragma unroll
        for (int k = 0; k < NW; ++k) { cw[t][2 * k] = s4lo(w[k]); cw[t][2 * k + 1] = s4hi(w[k]); }
        cs[t] = __half2float(scales[t0 + t]);
    }
    const int ntiles = (C + 63) / 64;
    for (int tile = 0; tile < ntiles; ++tile) {
        float best = -FLT_MAX;
        const int q1 = min(C, tile * 64 + 64);
        for (int q = tile * 64; q < q1; ++q) {
            int zr[2 * NW];
#pragma unroll
            for (int k = 0; k < 2 * NW; ++k) zr[k] = zq[q][k];
            float bq = -FLT_MAX;
#pragma unroll
            for (int t = 0; t < S; ++t) {
                int a = 0;
#pragma unroll
                for (int k = 0; k < 2 * NW; ++k) a = __dp4a(cw[t][k], zr[k], a);
                bq = fmaxf(bq, (float)a * cs[t]);
            }
            best = fmaxf(best, bq * zs[q]);
        }
        sc[((size_t)g * ntiles + tile) * nb + b] = best;
    }
}
