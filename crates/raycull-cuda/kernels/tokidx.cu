// Índice por token del motor (escritura de códigos int4 φ, consultas ψ, puntuación dp4a y top-K exacto).
// Los kernels exclusivos del micro-benchmark B6 viven en `tokidx_bench.cu`.
#include "step.cuh"
#include "tokidx_common.cuh"

extern "C" __global__ void __launch_bounds__(512)
radix_topk(const float* __restrict__ sc, int NB, int K, int* __restrict__ out_idx, unsigned* __restrict__ out_thr) {
    radix_body(sc, NB, K, out_idx, out_thr, K);
}

// Top-K exacto para el decode estático y el prefill disperso: selección por cubetas en tres pasadas sobre las
// puntuaciones (mín/máx, histograma de 2048 cubetas lineales en [mín, máx], recogida). Lo que cae por encima de
// la cubeta frontera entra directamente; dentro de ella se ordena exactamente por (valor, índice) entre los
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
#define BUCKET(v) max(0, min(NBK - 1, (int)(((v) - mn) * scale)))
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
    // kl > 0: presupuesto propio de la capa (acotado a nb y kmax); 0 = el global dyn->K
    bucket_body(sc, dyn->nb, kl > 0 ? min(kl, min(dyn->nb, kmax)) : dyn->K, out_idx, out_thr, kmax);
}

// Top-K exacto por filas (prefill disperso): fila r = sc[r·NB ..], salida out[r·kstride ..]. grid filas.
extern "C" __global__ void __launch_bounds__(1024)
bucket_topk_rows(const float* __restrict__ sc, int NB, int K, int* __restrict__ out_idx, unsigned* __restrict__ out_thr, int kstride) {
    bucket_body(sc, NB, K, out_idx, out_thr, kstride);
}

// Relleno de códigos int8 aleatorios en [-127, 127] (usado por fill_synthetic).
extern "C" __global__ void fill_i8(int8_t* p, unsigned long long n, unsigned seed) {
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        p[i] = (int8_t)((int)(u01(i, seed) * 255.f) - 127);
}

// =====================================================================================================
// Índice por token dentro del motor: escritura de códigos (φ), consulta (ψ) y puntuación con stride.
// Pesos por unidad (fp32): w1 [in][256], b1 [256], w2 [256][DIDX], b2 [DIDX], mu/sd [in].
// =====================================================================================================
#define HID 256
#ifndef DIDX
#define DIDX 16
#endif
#define CB (DIDX / 2)      // bytes por código int4
#define NW (DIDX / 8)      // palabras de 32 bits por código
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
// kpre [C][NKV][HD]; carry [NKV][HD] = k_pre del token start-1. grid ceil(C/16), block 256.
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

// Consulta del índice: z[g] = ψ(q_pre del grupo g). q_pre [1][NQ][HD]. grid NKV, block 256.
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
    const int d = threadIdx.x % DIDX, seg = threadIdx.x / DIDX;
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
        for (int d = 0; d < DIDX; ++d) {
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
