// Forward de Qwen2 (Qwen2.5-0.5B: H=896, 14 cabezas de consulta, 2 KV, D=64, G=7).
// Flujo residual en fp32; entradas de GEMM en bf16 (cuBLAS, acumulación fp32); caché KV en bf16.
#include "common.cuh"
#include "step.cuh"
#include <cuda_bf16.h>

#define D HD
#define G (NQ / NKV)
#define PL (D / 32)  // dimensiones por lane en el decode
typedef __nv_bfloat16 bf16;

// ---------------------------------------------------------------- embedding / normas / activaciones
extern "C" __global__ void embed_gather(const int* __restrict__ ids, const bf16* __restrict__ emb, float* __restrict__ x, int H) {
    const int r = blockIdx.x;
    const bf16* e = emb + (size_t)ids[r] * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) x[(size_t)r * H + i] = __bfloat162float(e[i]);
}

// out = bf16(bf16(x·rsqrt(mean(x²)+eps)) · w)   (mismo redondeo que la referencia de PyTorch)
extern "C" __global__ void rmsnorm_bf16(const float* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ out, int H, float eps) {
    const int r = blockIdx.x;
    const float* xr = x + (size_t)r * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float rs = rsqrtf(red[0] / H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float n = __bfloat162float(__float2bfloat16(xr[i] * rs));
        out[(size_t)r * H + i] = __float2bfloat16(n * __bfloat162float(w[i]));
    }
}

// gu [rows, 2I] (gate | up) -> act bf16 [rows, I] = silu(g)·u
extern "C" __global__ void silu_mul(const float* __restrict__ gu, bf16* __restrict__ act, int I, int rows) {
    const size_t n = (size_t)rows * I;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / I, c = i % I;
        const float g = __bfloat162float(__float2bfloat16(gu[r * 2 * I + c]));
        const float u = __bfloat162float(__float2bfloat16(gu[r * 2 * I + I + c]));
        act[i] = __float2bfloat16((g / (1.f + __expf(-g))) * u);
    }
}

// argmax de un vector (un CTA de 1024 hilos)
extern "C" __global__ void argmax_f32(const float* __restrict__ v, int n, int* __restrict__ out) {
    float best = -FLT_MAX;
    int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (v[i] > best) { best = v[i]; bi = i; }
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
    }
    __shared__ float sb[32];
    __shared__ int si[32];
    if ((threadIdx.x & 31) == 0) { sb[threadIdx.x >> 5] = best; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x >> 5); ++w)
            if (sb[w] > best || (sb[w] == best && si[w] < bi)) { best = sb[w]; bi = si[w]; }
        *out = bi;
    }
}

// ---------------------------------------------------------------- arena (RAM, zero-copy), tesela v4
// V: rota (signos de la unidad `su` + Walsh-Hadamard) y cuantiza a 3 bits un vector de D valores (un valor por hilo,
// CTA de D hilos) y lo escribe en la tesela de (pos, unidad u) del arena. K va por grupos (kgroup_put).
__device__ __forceinline__ void arena_put_v(uint8_t* arena, int nu, int u, int pos, float v, int apos0, int su) {
    __shared__ float rv[D];
    __shared__ unsigned char cd[D];
    __shared__ float ws[D / 32];
    const int i = threadIdx.x;
    rv[i] = v * tq_sign(su, i);
    __syncthreads();
    for (int h = 1; h < D; h <<= 1) {
        const float a = rv[i], b = rv[i ^ h];
        __syncthreads();
        rv[i] = (i & h) ? b - a : a + b;
        __syncthreads();
    }
    const float x = rv[i] * rsqrtf((float)D);
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((i & 31) == 0) ws[i >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < D / 32; ++w) tot += ws[w];
    uint8_t* t = arena + ((size_t)((pos - apos0) >> 4) * nu + u) * TILE_BYTES;
    const int tt = pos & 15;
    const float sc = fmaxf(sqrtf(tot / D), 1e-8f);
    cd[i] = (unsigned char)tq_code(x / sc);
    __syncthreads();
    if (i < D / 8) {
        unsigned w = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) w |= (unsigned)cd[8 * i + j] << (3 * j);
        uint8_t* dst = t + TILE_V + tt * QB3 + 3 * i;
        dst[0] = (uint8_t)w; dst[1] = (uint8_t)(w >> 8); dst[2] = (uint8_t)(w >> 16);
    }
    if (i == 0) reinterpret_cast<__half*>(t + TILE_SC)[tt] = __float2half(sc);
}

// K de grupos completos de KGRP tokens → códigos int4 por canal en las teselas + estadísticas (mín, esc) f16.
// Lee las filas bf16 de la caché de la capa ck [NKV][ld][D] (anillo si ring > 0, por posición si ring = 0).
// Grupos absolutos g0 .. g0+ng−1; teselas contadas desde la posición tpos0 y estadísticas desde el grupo gpos0
// (el prefill escribe en búferes de VRAM del trozo; el decode y la migración directamente en el arena mapeado).
// Decode estático: con `dyn`, solo actúa si dyn->pos cierra un grupo (pos+1 múltiplo de KGRP) y ese es el grupo.
// grid (ng, NKV), block D (un hilo por canal).
extern "C" __global__ void __launch_bounds__(128)
kgroup_put(const bf16* __restrict__ ck, int ld, int sink, int ring, int g0, const StepDyn* __restrict__ dyn,
           uint8_t* __restrict__ tiles, int nu, int u0, int tpos0, uint8_t* __restrict__ kst, int gpos0,
           uint8_t* __restrict__ klo, int nu_k8, int u0_k8) {
    if (dyn) {
        const int p1 = dyn->pos + 1;
        if (p1 % KGRP) return;
        g0 = p1 / KGRP - 1;
    }
    const int grp = g0 + blockIdx.x, hv = blockIdx.y, c = threadIdx.x;
    __shared__ unsigned char cs[KGRP][D];
    const bf16* kb = ck + (size_t)hv * ld * D;
    float lo = 3.4e38f, hi = -3.4e38f;
    for (int r = 0; r < KGRP; ++r) {
        const int p = grp * KGRP + r;
        const float x = __bfloat162float(kb[(size_t)(ring ? ring_slot(p, sink, ring) : p) * D + c]);
        lo = fminf(lo, x); hi = fmaxf(hi, x);
    }
    // estadísticas redondeadas a f16 antes de cuantizar (las mismas que usará el decodificador)
    const float qdiv = klo ? 255.f : 15.f;
    const __half lo_h = __float2half(lo);
    const float lo_f = __half2float(lo_h);
    const __half sc_h = __float2half(fmaxf(hi - lo_f, 1e-6f) / qdiv);
    const float sc_f = fmaxf(__half2float(sc_h), 1e-8f);
    for (int r = 0; r < KGRP; ++r) {
        const int p = grp * KGRP + r;
        const float x = __bfloat162float(kb[(size_t)(ring ? ring_slot(p, sink, ring) : p) * D + c]);
        cs[r][c] = (unsigned char)fminf(fmaxf(rintf((x - lo_f) / sc_f), 0.f), qdiv);
    }
    __half* st = reinterpret_cast<__half*>(kst + ((size_t)(grp - gpos0) * nu + u0 + hv) * KST_BYTES);
    st[c] = lo_h;
    st[D + c] = sc_h;
    __syncthreads();
    // KGRP filas × D/2 bytes: cada hilo escribe bytes de canales consecutivos (en K8: 4 bits altos en tiles, 4 bajos en klo)
    if (klo) {
        for (int i = c; i < KGRP * KB4; i += D) {
            const int r = i / KB4, j = i % KB4;
            const int p = grp * KGRP + r;
            const int ab = (p - tpos0) >> 4;
            const unsigned c0 = cs[r][2 * j], c1 = cs[r][2 * j + 1];
            uint8_t* t = tiles + ((size_t)ab * nu + u0 + hv) * TILE_BYTES;
            t[(p & 15) * KB4 + j] = (uint8_t)((c0 >> 4) | ((c1 >> 4) << 4));
            uint8_t* kl = klo + ((size_t)ab * nu_k8 + u0_k8 + hv) * KLO_BYTES;
            kl[(p & 15) * KB4 + j] = (uint8_t)((c0 & 15u) | ((c1 & 15u) << 4));
        }
    } else {
        for (int i = c; i < KGRP * KB4; i += D) {
            const int r = i / KB4, j = i % KB4;
            const int p = grp * KGRP + r;
            uint8_t* t = tiles + ((size_t)((p - tpos0) >> 4) * nu + u0 + hv) * TILE_BYTES;
            t[(p & 15) * KB4 + j] = (uint8_t)(cs[r][2 * j] | (cs[r][2 * j + 1] << 4));
        }
    }
}

// ---------------------------------------------------------------- QKV: sesgo + RoPE (+YaRN) + escritura en caché
// qkv [C, (NQ+2·NKV)·D] f32 sin sesgo; bias bf16 [(NQ+2NKV)·D].
// Salidas: q_rot f32 [NQ][C][D]; caché K/V bf16 [NKV][Nmax][D] (puntero de la capa) en posiciones start..;
// opcionales (si no nulos): q_pre f32 [C][NQ][D], k_pre f32 [C][NKV][D] (para el índice por token).
// Decode estático: si `dyn` no es nulo, start = dyn->pos. KV de dos niveles: si ring > 0 la caché es un
// anillo (sumidero + ring) y la posición p va a ring_slot(p); si `arena` no es nulo, V (rotada, 3 bits) se
// copia además al arena en RAM (unidades u0.. de nu), con las teselas contadas desde la posición `apos0`
// (múltiplo de 16; el prefill las construye en VRAM y las copia al arena por trozos). K va por grupos: kgroup_put.
extern "C" __global__ void qkv_rope(const float* __restrict__ qkv, const bf16* __restrict__ bias, const float* __restrict__ inv_freq,
                                    float att, int C, int start, int Nmax, float* __restrict__ q_rot, bf16* __restrict__ ck,
                                    bf16* __restrict__ cv, float* __restrict__ q_pre, float* __restrict__ k_pre,
                                    const StepDyn* __restrict__ dyn, int ring, int sink, uint8_t* __restrict__ arena, int nu, int u0,
                                    int apos0, int dca_L, int dca_cs, float qtemp, int sgn_u0) {
    const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;  // h: 0..13 q, 14..15 k, 16..17 v
    if (dyn) start = dyn->pos;
    const int col = h * D + i;
    const float bval = bias ? __bfloat162float(bias[col]) : 0.f;
    const float x = __bfloat162float(__float2bfloat16(qkv[(size_t)r * (NQ + 2 * NKV) * D + col] + bval));
    const int pos = start + r;
    const int slot = ring > 0 ? ring_slot(pos, sink, ring) : pos;
    if (h >= NQ + NKV) {  // V
        const int hv = h - NQ - NKV;
        cv[((size_t)hv * Nmax + slot) * D + i] = __float2bfloat16(x);
        if (arena) arena_put_v(arena, nu, u0 + hv, pos, x, apos0, sgn_u0 + hv);
        return;
    }
    __shared__ float sx[D];
    sx[i] = x;
    __syncthreads();
    // ángulo en fp32 como PyTorch, coseno/seno exactos en doble: con --use_fast_math cosf/sinf son __cosf/__sinf,
    // que pierden precisión con ángulos grandes (posición × inv_freq llega a ~1e5–1e6 rad en contexto largo)
    const float inv = inv_freq[i & (D / 2 - 1)];
    const float rot = i < D / 2 ? -sx[i + D / 2] : sx[i - D / 2];
    auto rope = [&](int p) {
        double sd, cd;
        sincos((double)((float)p * inv), &sd, &cd);
        return x * ((float)cd * att) + rot * ((float)sd * att);
    };
    if (h < NQ) {
        // Dual Chunk Attention (vLLM): variantes de q para las claves del mismo trozo, del anterior y de los demás,
        // en q_rot [3][NQ][C][D]; la temperatura escala las tres
        if (dyn && dca_L) qtemp = dyn->qscale;
        if (dca_L) {
            const int pm = pos % dca_L;
            const size_t vs = (size_t)NQ * C * D, o = ((size_t)h * C + r) * D + i;
            q_rot[o] = rope(pm) * qtemp;
            q_rot[vs + o] = rope(min(pm + dca_L, dca_cs)) * qtemp;
            q_rot[2 * vs + o] = rope(dca_cs) * qtemp;
        } else {
            q_rot[((size_t)h * C + r) * D + i] = rope(pos) * qtemp;
        }
        if (q_pre) q_pre[((size_t)r * NQ + h) * D + i] = x;
    } else {
        const float y = rope(dca_L ? pos % dca_L : pos);
        ck[((size_t)(h - NQ) * Nmax + slot) * D + i] = __float2bfloat16(y);
        if (k_pre) k_pre[((size_t)r * NKV + (h - NQ)) * D + i] = x;
    }
}

// ---------------------------------------------------------------- atención de prefill (causal, fp32)
// Un hilo por consulta (64 por CTA), teselas de 64 claves en shared. grid (ceil(C/64), NQ).
// out: bf16 [C, NQ·D] (entrada de o_proj).
extern "C" __global__ void __launch_bounds__(64)
attn_prefill(const float* __restrict__ q_rot, const bf16* __restrict__ ck, const bf16* __restrict__ cv, int C, int start, int Nmax,
             bf16* __restrict__ out) {
    const int h = blockIdx.y, g = h / G;
    const int r = blockIdx.x * 64 + threadIdx.x;
    const bool valid = r < C;
    const int pos = start + (valid ? r : C - 1);
    float q[D], acc[D];
    const float sc = rsqrtf((float)D);
#pragma unroll
    for (int d = 0; d < D; ++d) { q[d] = valid ? q_rot[((size_t)h * C + r) * D + d] * sc : 0.f; acc[d] = 0.f; }
    float m = -1e30f, l = 0.f;
#define TK (64 * 64 / D)  // claves por tesela (cabe en 48 KB de shared)
    __shared__ float sk[TK][D + 1], sv[TK][D + 1];
    const int last = start + min(C, (int)(blockIdx.x + 1) * 64) - 1;  // posición máxima del CTA
    const bf16* kb = ck + (size_t)g * Nmax * D;
    const bf16* vb = cv + (size_t)g * Nmax * D;
    for (int t0 = 0; t0 <= last; t0 += TK) {
        const int tr = t0 + threadIdx.x;
        if (threadIdx.x < TK && tr <= last) {
            for (int d = 0; d < D; ++d) { sk[threadIdx.x][d] = __bfloat162float(kb[(size_t)tr * D + d]); sv[threadIdx.x][d] = __bfloat162float(vb[(size_t)tr * D + d]); }
        }
        __syncthreads();
        const int tend = min(TK, last - t0 + 1);
        for (int j = 0; j < tend; ++j) {
            if (t0 + j > pos) break;
            float s = 0.f;
#pragma unroll
            for (int d = 0; d < D; ++d) s += q[d] * sk[j][d];
            const float mn = fmaxf(m, s);
            const float cf = __expf(m - mn), p = __expf(s - mn);
            l = l * cf + p;
#pragma unroll
            for (int d = 0; d < D; ++d) acc[d] = acc[d] * cf + p * sv[j][d];
            m = mn;
        }
        __syncthreads();
    }
    if (valid) {
        const float inv = 1.f / l;
#pragma unroll
        for (int d = 0; d < D; ++d) out[(size_t)r * NQ * D + h * D + d] = __float2bfloat16(acc[d] * inv);
    }
}

// ---------------------------------------------------------------- atención de decode (split-K, lista de tokens opcional)
// q_rot f32 [NQ][1][D] (C = 1). Tokens de la cabeza g: toks_all[g·tok_stride + i] (si no es nulo) o i, i < ntok.
// grid (splits, NKV), block 128. Parciales: pm, pl [NQ][splits], pacc [NQ][splits][D]; los trozos vacíos
// dejan m = -1e30, l = 0.
template <class RowF>
__device__ __forceinline__ void decode_core(const float* __restrict__ q_rot, const bf16* __restrict__ ck, const bf16* __restrict__ cv, int Nmax,
                                            int ntok, int tok_per_split, float* __restrict__ pm, float* __restrict__ pl,
                                            float* __restrict__ pacc, RowF row, int split_off = 0, int split_stride = 0,
                                            const int8_t* __restrict__ hk8 = nullptr, const int8_t* __restrict__ hv8 = nullptr,
                                            const float* __restrict__ hks = nullptr, const float* __restrict__ hvs = nullptr,
                                            int hot0 = 0, int hrows = 0, int hot_u = 0) {
    const int split = blockIdx.x, g = blockIdx.y;
    const int splits = split_stride ? split_stride : gridDim.x;  // stride de los parciales (todos los pases)
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float sc = rsqrtf((float)D);
    float qv[G][PL], m[G], l[G], ac[G][PL];
#pragma unroll
    for (int j = 0; j < G; ++j) {
        const float* qp = q_rot + (size_t)(g * G + j) * D + PL * lane;
#pragma unroll
        for (int e = 0; e < PL; ++e) { qv[j][e] = qp[e] * sc; ac[j][e] = 0.f; }
        m[j] = -1e30f; l[j] = 0.f;
    }
    // caché caliente en el espacio rotado del arena (y = H·diag(s)·x): q rotada para puntuar sus filas y un
    // acumulador de V rotado aparte, que se des-rota una vez al final
    float qh[G][PL], ah[G][PL];
    const bool hot = hk8 != nullptr;
    auto fwht_lanes = [&](float* x) {  // Walsh-Hadamard (sin normalizar) del vector repartido en PL dims por lane
#pragma unroll
        for (int h = 1; h < PL; h <<= 1)
#pragma unroll
            for (int e = 0; e < PL; ++e)
                if ((e & h) == 0) { const float a = x[e], b = x[e + h]; x[e] = a + b; x[e + h] = a - b; }
#pragma unroll
        for (int h = 1; h < 32; h <<= 1)
#pragma unroll
            for (int e = 0; e < PL; ++e) {
                const float o = __shfl_xor_sync(0xffffffffu, x[e], h);
                x[e] = (lane & h) ? o - x[e] : x[e] + o;
            }
    };
    const bool hot_k8 = hot && hks != nullptr;
    if (hot) {
        const float nrm = rsqrtf((float)D);
#pragma unroll
        for (int j = 0; j < G; ++j) {
#pragma unroll
            for (int e = 0; e < PL; ++e) ah[j][e] = 0.f;
            if (hot_k8) {
#pragma unroll
                for (int e = 0; e < PL; ++e) qh[j][e] = qv[j][e] * tq_sign(hot_u + g, PL * lane + e);
                fwht_lanes(qh[j]);
#pragma unroll
                for (int e = 0; e < PL; ++e) qh[j][e] *= nrm;
            }
        }
    }
    const int t0 = split * tok_per_split, t1 = min(ntok, t0 + tok_per_split);
    const int per_warp = (t1 - t0 + 3) / 4;
    const int w0 = t0 + warp * per_warp, w1 = min(t1, w0 + per_warp);
    const bf16* kb = ck + (size_t)g * Nmax * D + PL * lane;
    const bf16* vb = cv + (size_t)g * Nmax * D + PL * lane;
    for (int i = w0; i < w1; ++i) {
        const int t = row(i);
        if (t < 0) continue;  // token fuera de la región de este pase (uniforme en el warp)
        float kx[PL], vx[PL];
        const bool hrow = hot && t >= hot0;
        if (hrow) {  // ranura de la caché caliente: K int8 rotado (si hks != 0) o K bf16 sin rotar (si hks == 0); V int8 rotado
            const size_t r = (size_t)g * hrows + (t - hot0);
            const int8_t* vr = hv8 + r * D + PL * lane;
            const float vsc = hvs[r];
            if (hot_k8) {
                const int8_t* kr = hk8 + r * D + PL * lane;
                const float ksc = hks[r];
#pragma unroll
                for (int e = 0; e < PL; ++e) { kx[e] = (float)kr[e] * ksc; vx[e] = (float)vr[e] * vsc; }
            } else {
                const bf16* kr = reinterpret_cast<const bf16*>(hk8) + r * D + PL * lane;
#pragma unroll
                for (int e = 0; e < PL; e += 2) {
                    const float2 k2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + e));
                    kx[e] = k2.x; kx[e + 1] = k2.y;
                }
#pragma unroll
                for (int e = 0; e < PL; ++e) vx[e] = (float)vr[e] * vsc;
            }
        } else {
#pragma unroll
            for (int e = 0; e < PL; e += 2) {
                const float2 k2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kb + (size_t)t * D + e));
                const float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vb + (size_t)t * D + e));
                kx[e] = k2.x; kx[e + 1] = k2.y; vx[e] = v2.x; vx[e + 1] = v2.y;
            }
        }
        float s[G];
#pragma unroll
        for (int j = 0; j < G; ++j) {
            s[j] = 0.f;
#pragma unroll
            for (int e = 0; e < PL; ++e) s[j] += ((hrow && hot_k8) ? qh[j][e] : qv[j][e]) * kx[e];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int j = 0; j < G; ++j) s[j] += __shfl_xor_sync(0xffffffffu, s[j], o);
#pragma unroll
        for (int j = 0; j < G; ++j) {
            const float mn = fmaxf(m[j], s[j]);
            const float cf = __expf(m[j] - mn), p = __expf(s[j] - mn);
            l[j] = l[j] * cf + p;
            if (hot) {
#pragma unroll
                for (int e = 0; e < PL; ++e) {
                    ac[j][e] = ac[j][e] * cf + (hrow ? 0.f : p * vx[e]);
                    ah[j][e] = ah[j][e] * cf + (hrow ? p * vx[e] : 0.f);
                }
            } else {
#pragma unroll
                for (int e = 0; e < PL; ++e) ac[j][e] = ac[j][e] * cf + p * vx[e];
            }
            m[j] = mn;
        }
    }
    if (hot) {  // des-rota el acumulador de las filas calientes y lo suma al del espacio original
        const float nrm = rsqrtf((float)D);
#pragma unroll
        for (int j = 0; j < G; ++j) {
            fwht_lanes(ah[j]);
#pragma unroll
            for (int e = 0; e < PL; ++e) ac[j][e] += ah[j][e] * nrm * tq_sign(hot_u + g, PL * lane + e);
        }
    }
    __shared__ float sm[4][G], sl[4][G], sa[4][G][D];
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < G; ++j) { sm[warp][j] = m[j]; sl[warp][j] = l[j]; }
#pragma unroll
    for (int j = 0; j < G; ++j)
#pragma unroll
        for (int e = 0; e < PL; ++e) sa[warp][j][PL * lane + e] = ac[j][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < G * D; idx += blockDim.x) {
        const int j = idx / D, d = idx % D;
        float M = -1e30f;
        for (int w = 0; w < 4; ++w) M = fmaxf(M, sm[w][j]);
        float L = 0.f, A = 0.f;
        for (int w = 0; w < 4; ++w) {
            const float e = __expf(sm[w][j] - M);
            L += sl[w][j] * e;
            A += sa[w][j][d] * e;
        }
        const size_t o = (size_t)(g * G + j) * splits + split_off + split;
        pacc[o * D + d] = A;
        if (d == 0) { pm[o] = M; pl[o] = L; }
    }
}

extern "C" __global__ void __launch_bounds__(128)
attn_decode(const float* __restrict__ q_rot, const bf16* __restrict__ ck, const bf16* __restrict__ cv, int Nmax,
            const int* __restrict__ toks_all, int tok_stride, int ntok, int tok_per_split, float* __restrict__ pm,
            float* __restrict__ pl, float* __restrict__ pacc) {
    const int* toks = toks_all ? toks_all + (size_t)blockIdx.y * tok_stride : nullptr;  // una lista por cabeza KV
    decode_core(q_rot, ck, cv, Nmax, ntok, tok_per_split, pm, pl, pacc, [&](int i) { return toks ? toks[i] : i; });
}

// Decode estático (grafo): los tokens de la cabeza g se derivan de la selección sin lista intermedia:
// sumidero [0, sink) + bloques blist[g][0..nb) (fila = badd + 16·blist + desplazamiento) + región local
// [local0, t]. Con ring > 0 la región local está en un anillo. Sin poda (o blist nulo, capa densa): 0..t.
// nb = nblk[g] si no es nulo, si no dyn->K. grid (splits, NKV), block 128.
// Dual Chunk Attention: con region ≥ 0 solo atiende las claves de esa región (dca_region con trozos de dca_L) y
// escribe sus parciales en [split_off, split_off + gridDim.x) de un total de split_stride; q_rot es la variante de
// la región. bpos (si no es nulo) da el bloque lejano de cada entrada de blist cuando blist guarda ranuras calientes.
extern "C" __global__ void __launch_bounds__(128)
attn_decode_blk(const float* __restrict__ q_rot, const bf16* __restrict__ ck, const bf16* __restrict__ cv, int Nmax,
                const int* __restrict__ blist, int bstride, const int* __restrict__ nblk, int badd, int sink, int ring,
                const StepDyn* __restrict__ dyn, float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc,
                int region, int dca_L, const int* __restrict__ bpos, int split_off, int split_stride,
                const int8_t* __restrict__ hk8, const int8_t* __restrict__ hv8, const float* __restrict__ hks,
                const float* __restrict__ hvs, int hrows, int hot_u, int kl) {
    const int g = blockIdx.y, t = dyn->pos;
    const bool pr = blist && dyn->pruned;
    const int nbk = pr ? (nblk ? nblk[g] : (kl > 0 ? min(kl, min(dyn->nb, bstride)) : dyn->K)) : 0, local0 = pr ? dyn->local0 : 0;
    const int ntok = pr ? sink + nbk * 16 + t - local0 + 1 : t + 1;
    const int tps = max((ntok + gridDim.x - 1) / gridDim.x, 64);
    const int* bl = blist ? blist + (size_t)g * bstride : nullptr;
    const int* bp = bpos ? bpos + (size_t)g * bstride : bl;
    auto keep = [&](int p) { return region < 0 || dca_region(t, p, dca_L) == region; };
    decode_core(q_rot, ck, cv, Nmax, ntok, tps, pm, pl, pacc, [&](int i) {
        if (!pr) return keep(i) ? (ring ? ring_slot(i, sink, ring) : i) : -1;
        if (i < sink) return keep(i) ? i : -1;
        const int j = i - sink;
        if (j < nbk * 16) {
            if (!keep(sink + bp[j >> 4] * 16)) return -1;
            return badd + bl[j >> 4] * 16 + (j & 15);
        }
        const int p = local0 + j - nbk * 16;
        return keep(p) ? (ring ? ring_slot(p, sink, ring) : p) : -1;
    }, split_off, split_stride, hk8, hv8, hks, hvs, badd, hrows, hot_u);
}

// Fusiona los trozos: grid NQ, block D. out bf16 [1, NQ·D]; lse f32 [NQ].
extern "C" __global__ void attn_decode_reduce(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                                              int splits, bf16* __restrict__ out, float* __restrict__ lse) {
    const int h = blockIdx.x, d = threadIdx.x;
    const size_t base = (size_t)h * splits;
    float M = -1e30f;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, pm[base + s]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float e = __expf(pm[base + s] - M);
        L += pl[base + s] * e;
        A += pacc[(base + s) * D + d] * e;
    }
    out[h * D + d] = __float2bfloat16(L > 0.f ? A / L : 0.f);
    if (d == 0 && lse) lse[h] = M + logf(L);
}

// Lista de tokens de una capa Memory para la consulta en la posición t: sumidero [0, sink) + bloques
// elegidos (sel_base + sel[k]·S, bloques de S tokens) + región local [local0, t]. Un CTA de 256 hilos.
extern "C" __global__ void build_toklist(const int* __restrict__ sel, int K, int S, int sel_base, int sink, int local0, int t,
                                         int* __restrict__ toks, int* __restrict__ ntok) {
    const int nloc = t - local0 + 1;
    for (int i = threadIdx.x; i < sink; i += blockDim.x) toks[i] = i;
    for (int i = threadIdx.x; i < K * S; i += blockDim.x) toks[sink + i] = sel_base + sel[i / S] * S + (i % S);
    for (int i = threadIdx.x; i < nloc; i += blockDim.x) toks[sink + K * S + i] = local0 + i;
    if (threadIdx.x == 0) *ntok = sink + K * S + nloc;
}

// =====================================================================================================
// Decode estático (CUDA Graphs) y KV de dos niveles
// =====================================================================================================

// Lee (token, pos, seq) de memoria host mapeada y calcula los parámetros del paso. 1 hilo.
// K = kfix bloques fijos por cabeza KV si kfix > 0; si no, la fracción `keep` de los bloques lejanos.
extern "C" __global__ void step_setup(const volatile int* __restrict__ in, int W, int S, int sink, double keep, int kmax,
                                      StepDyn* __restrict__ dyn, int* __restrict__ ids, int kfix, int temp_orig) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int token = in[0], t = in[1], seq = in[2];
    const int local0 = (max(t + 1 - W, 0) / S) * S;
    const int pr = local0 > sink;
    const int nfar = pr ? local0 - sink : 0, nb = nfar / S;
    int K = 0;
    if (pr) K = min(kfix > 0 ? kfix : max((int)floor(nb * keep + 0.5), 1), min(nb, kmax));
    dyn->pos = t; dyn->token = token; dyn->seq = seq; dyn->pruned = pr; dyn->local0 = local0;
    dyn->nfar = nfar; dyn->nb = nb; dyn->K = K;
    dyn->qscale = temp_orig > 0 ? fmaxf(1.f, 0.1f * logf((float)(t + 1) / (float)temp_orig) + 1.f) : 1.f;
    ids[0] = token;
}

// Publica el token elegido: out[0] = token, después out[1] = seq (la CPU sondea out[1]).
extern "C" __global__ void step_finish(const int* __restrict__ amax, const StepDyn* __restrict__ dyn, volatile int* __restrict__ out) {
    if (threadIdx.x != 0) return;
    out[0] = *amax;
    __threadfence_system();
    out[1] = dyn->seq;
}

// KV de dos niveles, capa Memory: reparte la selección en aciertos de la caché caliente (VRAM, según
// blk2slot) y fallos (los atiende la CPU). Escribe la lista compacta de ranuras calientes por cabeza
// (hlist [NKV][kmax], nh [NKV]) para attn_decode_blk y publica el pedido para la CPU. Un CTA de 1024 hilos.
// Pedido (host mapeado): req_i[0] = K; q_rot en req[16 .. 16+NQ·D); selección [NKV][kmax] i32 a continuación.
// sel: [NKV][kmax] (radix_topk_dyn).
extern "C" __global__ void __launch_bounds__(1024)
tier_post(const int* __restrict__ sel, const StepDyn* __restrict__ dyn, const int* __restrict__ blk2slot, int nbmax,
          const float* __restrict__ q_rot, float* __restrict__ req, int kmax, volatile int* __restrict__ req_flag,
          int* __restrict__ hlist, int* __restrict__ nh, int nqv, int kl) {
    // pedido: [0] K, [1] t, [2] nº de variantes de q; q_rot [nqv][NQ][D]; selección [NKV][kmax]
    // hlist [NKV][kmax] ranuras calientes y, a continuación, hblk [NKV][kmax] sus bloques (para DCA)
    // kl > 0: presupuesto propio de la capa (acotado a nb y kmax); 0 = el global dyn->K
    const int K = dyn->pruned ? (kl > 0 ? min(kl, min(dyn->nb, kmax)) : dyn->K) : 0;
    int* reqi = reinterpret_cast<int*>(req);
    int* hblk = hlist + (size_t)NKV * kmax;
    for (int i = threadIdx.x; i < nqv * NQ * D; i += blockDim.x) req[16 + i] = q_rot[i];
    __shared__ int cnt[NKV];
    if (threadIdx.x < NKV) cnt[threadIdx.x] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const unsigned lt = (1u << lane) - 1u;
    for (int g = 0; g < NKV; ++g) {
        for (int base = 0; base < K; base += blockDim.x) {
            const int i = base + threadIdx.x;
            int s = -1, b = 0;
            if (i < K) {
                b = sel[(size_t)g * kmax + i];
                reqi[16 + (size_t)nqv * NQ * D + (size_t)g * kmax + i] = b;
                s = blk2slot[(size_t)g * nbmax + b];
            }
            const unsigned bal = __ballot_sync(0xffffffffu, s >= 0);
            int o = 0;
            if (lane == 0 && bal) o = atomicAdd(&cnt[g], __popc(bal));
            o = __shfl_sync(0xffffffffu, o, 0);
            if (s >= 0) {
                hlist[(size_t)g * kmax + o + __popc(bal & lt)] = s;
                hblk[(size_t)g * kmax + o + __popc(bal & lt)] = b;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < NKV) nh[threadIdx.x] = cnt[threadIdx.x];
    if (threadIdx.x == 0) { reqi[0] = K; reqi[1] = dyn->pos; reqi[2] = nqv; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *req_flag = dyn->seq;
}

// Fusión de los trozos de la GPU con el parcial de la CPU (fallos de caché, nivel en RAM) por LSE.
// cpu (host mapeado): [NQ][2 + D] = (m, l, acc[D]) sin normalizar, en las mismas unidades que pm/pl/pacc.
// Espera a que la CPU publique flag == dyn->seq (con tiempo límite; si vence, marca dyn_err y sigue sin
// el parcial de la CPU). grid NQ, block D.
extern "C" __global__ void attn_reduce_tier(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                                            int splits, bf16* __restrict__ out, const volatile float* __restrict__ cpu,
                                            const volatile int* __restrict__ flag, const StepDyn* __restrict__ dyn, int* __restrict__ err) {
    const int h = blockIdx.x, d = threadIdx.x;
    __shared__ int ok;
    if (d == 0) {
        const int seq = dyn->seq;
        int good = *(volatile int*)err == 0;
        const long long t0 = clock64();
        while (good && *flag != seq) {
            if (clock64() - t0 > (1LL << 31)) { good = 0; atomicExch(err, 1); }
            __nanosleep(256);
        }
        ok = good;
    }
    __syncthreads();
    const size_t base = (size_t)h * splits;
    float M = -1e30f;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, pm[base + s]);
    float mc = -1e30f, lc = 0.f, ac = 0.f;
    if (ok) {
        mc = cpu[h * (2 + D)];
        lc = cpu[h * (2 + D) + 1];
        ac = cpu[h * (2 + D) + 2 + d];
        if (lc > 0.f) M = fmaxf(M, mc);
    }
    float L = 0.f, A = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float e = __expf(pm[base + s] - M);
        L += pl[base + s] * e;
        A += pacc[(base + s) * D + d] * e;
    }
    if (lc > 0.f) {
        const float e = __expf(mc - M);
        L += lc * e;
        A += ac * e;
    }
    out[h * D + d] = __float2bfloat16(L > 0.f ? A / L : 0.f);
}

// Aplica las promociones que decidió la LRU de la CPU: copia el bloque del arena (RAM, zero-copy) a su ranura de
// la caché caliente (int8 por fila, en el espacio rotado) y actualiza blk2slot. promo (host mapeado): [0] = n,
// entradas desde [4]: (g, bloque lejano, ranura, bloque expulsado o -1). Un CTA por entrada (grid ≥ n): cada uno
// trae su tesela con cargas de 16 B emitidas a la vez (una sola latencia de PCIe por CTA). block 256.
// K (int4 por canal) se descuantiza con las estadísticas de su grupo, se rota (signos + Walsh-Hadamard) y se
// cuantiza a int8 por fila; V (3 bits rotada) se recuantiza a int8 por fila sin des-rotar.
extern "C" __global__ void __launch_bounds__(256)
tier_promote(const int* __restrict__ promo, const uint8_t* __restrict__ arena, const uint8_t* __restrict__ kst, int nu, int u0,
             int sinkb, int8_t* __restrict__ hk8, int8_t* __restrict__ hv8, float* __restrict__ hks, float* __restrict__ hvs,
             int hrows, int* __restrict__ blk2slot, int nbmax,
             const uint8_t* __restrict__ klo, int nu_k8, int u0_k8) {
    const int e = blockIdx.x;
    if (e >= promo[0]) return;
    const int4 ent = reinterpret_cast<const int4*>(promo)[1 + e];  // (g, b, s, old)
    const int g = ent.x, b = ent.y, s = ent.z, old = ent.w;
    const int ab = sinkb + b;  // bloque absoluto
    const uint4* tile = reinterpret_cast<const uint4*>(arena + ((size_t)ab * nu + u0 + g) * TILE_BYTES);
    const uint4* stp = reinterpret_cast<const uint4*>(kst + ((size_t)(ab / 4) * nu + u0 + g) * KST_BYTES);
    __shared__ uint4 st[(TILE_BYTES + 15) / 16];
    __shared__ uint4 ss[KST_BYTES / 16];
    __shared__ uint4 sklo[KLO_BYTES / 16];
    __shared__ float kb[16][D];
    __shared__ float vb[16][D];
    __shared__ float rk[16], rs[16];
    for (int i = threadIdx.x; i < TILE_BYTES / 16; i += blockDim.x) st[i] = tile[i];
    for (int i = threadIdx.x; i < KST_BYTES / 16; i += blockDim.x) ss[i] = stp[i];
    if (klo) {
        const uint4* kp = reinterpret_cast<const uint4*>(klo + ((size_t)ab * nu_k8 + u0_k8 + g) * KLO_BYTES);
        for (int i = threadIdx.x; i < KLO_BYTES / 16; i += blockDim.x) sklo[i] = kp[i];
    }
    __syncthreads();
    const uint8_t* qu = reinterpret_cast<const uint8_t*>(st);
    const uint8_t* klp = reinterpret_cast<const uint8_t*>(sklo);
    const __half* sc = reinterpret_cast<const __half*>(qu + TILE_SC);
    const __half* kst_h = reinterpret_cast<const __half*>(ss);
    const bool kbf16 = (hks == nullptr);
    for (int i = threadIdx.x; i < 16 * D; i += blockDim.x) {
        const int t = i / D, c = i % D;
        const unsigned hi = (qu[t * KB4 + c / 2] >> (4 * (c & 1))) & 15u;
        const unsigned code = klo ? ((hi << 4) | ((klp[t * KB4 + c / 2] >> (4 * (c & 1))) & 15u)) : hi;
        const float kv = __half2float(kst_h[c]) + (float)code * __half2float(kst_h[D + c]);
        kb[t][c] = kbf16 ? kv : kv * tq_sign(u0 + g, c);
    }
    for (int gi = threadIdx.x; gi < 16 * (D / 8); gi += blockDim.x) {
        const int tt = gi / (D / 8), grp = gi % (D / 8);
        const unsigned w = tq_word(qu + TILE_V + tt * QB3, grp);
        const float scale = __half2float(sc[tt]);
#pragma unroll
        for (int j = 0; j < 8; ++j) vb[tt][8 * grp + j] = tq_level(w >> (3 * j)) * scale;
    }
    __syncthreads();
    // Walsh-Hadamard de las 16 filas de K solo si la caché caliente de K es int8 rotado (hks != nullptr)
    if (!kbf16) {
        for (int h = 1; h < D; h <<= 1) {
            for (int i = threadIdx.x; i < 16 * D / 2; i += blockDim.x) {
                const int t = i / (D / 2), j = i % (D / 2);
                const int i0 = (j / h) * 2 * h + j % h;
                const float a = kb[t][i0], c2 = kb[t][i0 + h];
                kb[t][i0] = a + c2;
                kb[t][i0 + h] = a - c2;
            }
            __syncthreads();
        }
    }
    const size_t r0 = (size_t)g * hrows + s * 16;
    if (threadIdx.x < 32) {
        const int t = threadIdx.x & 15;
        const bool isk = threadIdx.x < 16;
        if (isk && !kbf16) {
            float am = 0.f;
            for (int c = 0; c < D; ++c) am = fmaxf(am, fabsf(kb[t][c]));
            rk[t] = fmaxf(am, 1e-8f) / 127.f;
            hks[r0 + t] = rk[t] * rsqrtf((float)D);
        } else if (!isk) {
            float am = 0.f;
            for (int c = 0; c < D; ++c) am = fmaxf(am, fabsf(vb[t][c]));
            rs[t] = fmaxf(am, 1e-8f) / 127.f;
            hvs[r0 + t] = rs[t];
        }
    }
    __syncthreads();
    if (kbf16) {
        bf16* hk16 = reinterpret_cast<bf16*>(hk8);
        for (int i = threadIdx.x; i < 16 * D; i += blockDim.x) {
            hk16[r0 * D + i] = __float2bfloat16(kb[i / D][i % D]);
            hv8[r0 * D + i] = (int8_t)fminf(fmaxf(rintf(vb[i / D][i % D] / rs[i / D]), -127.f), 127.f);
        }
    } else {
        for (int i = threadIdx.x; i < 16 * D; i += blockDim.x) {
            hk8[r0 * D + i] = (int8_t)fminf(fmaxf(rintf(kb[i / D][i % D] / rk[i / D]), -127.f), 127.f);
            hv8[r0 * D + i] = (int8_t)fminf(fmaxf(rintf(vb[i / D][i % D] / rs[i / D]), -127.f), 127.f);
        }
    }
    if (threadIdx.x == 0) {
        if (old >= 0) blk2slot[(size_t)g * nbmax + old] = -1;
        blk2slot[(size_t)g * nbmax + b] = s;
    }
}

// Pasa la caché completa de una capa (tras el prefill) a dos niveles: V de todas las posiciones < n al arena y las
// residentes (sumidero + últimas `ring`) al anillo; K de los grupos completos se escribe después con kgroup_put (el
// grupo incompleto del final lo cierra el decode desde el anillo). grid (n, 2·NKV: K0..K(NKV-1) V0..), block D.
extern "C" __global__ void tier_migrate(const bf16* __restrict__ ck, const bf16* __restrict__ cv, int Nmax, int n, bf16* __restrict__ tk,
                                        bf16* __restrict__ tv, int ld, int sink, int ring, uint8_t* __restrict__ arena, int nu, int u0) {
    const int p = blockIdx.x, hv = blockIdx.y % NKV, isv = blockIdx.y / NKV, i = threadIdx.x;
    const bf16* src = (isv ? cv : ck) + ((size_t)hv * Nmax + p) * D;
    const bf16 x = src[i];
    if (isv) arena_put_v(arena, nu, u0 + hv, p, __bfloat162float(x), 0, u0 + hv);
    if (p < sink || p >= max(sink, n - ring)) (isv ? tv : tk)[((size_t)hv * ld + ring_slot(p, sink, ring)) * D + i] = x;
}

// =====================================================================================================
// Prefill con tensor cores (estilo FlashAttention-2, mma.sync m16n8k16 bf16 → f32)
// =====================================================================================================
__device__ __forceinline__ void mma16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&v);
}

#define PF_ROWS 64   // filas de consulta por CTA (4 warps × 16)
#define PF_STR (D + 8)  // stride en bf16 de las filas de K en shared (sin conflictos de banco)
#define PF_VSTR 72      // stride de las filas de Vᵀ ([dim][64 tokens + 8])

// Atención causal de un trozo de prefill [start, start+C) sobre una lista virtual de bloques de 16 tokens:
//   sumidero [0, sink) · lejanos [sink, F) (todos, o los `kt` elegidos por tesela en `sel`) · locales [max(F,sink), fila].
// Por segmentos: cada llamada recorre los bloques virtuales [vb_lo, vb_hi) (vb_hi < 0: hasta el final) cuyas
// posiciones caen en [kp_lo, kp_hi), y acumula el estado online (o, m, l) en `st` [C][NQ][D+2] entre llamadas
// (ini: empieza de cero; fin: normaliza y escribe `out`). Así la VRAM del lejano no depende del contexto y las
// tres regiones de Dual Chunk Attention se atienden con su variante de q (el puntero q_rot de cada llamada).
// Copia del lejano: stg_mode 0 = [fb − stg_base][NKV][TILE] (segmento contiguo) con estadísticas de K
// kstg [grupo − grupo del primer bloque][NKV][KST]; 1 = compacta [g][tesela][kt][TILE] y kstg [g][tesela][kt][KST]
// (solo los bloques elegidos, reunidos con gather_tiles).
// Los bloques del sumidero y locales se leen de la caché bf16 (anillo si ring > 0, por posición si ring = 0).
// Los lejanos, de las teselas int8 de `stg` ([b][NKV][TILE_BYTES], copia del arena) o, si stg es nulo, de la caché
// por posición. q_rot f32 [NQ][C][D]; out bf16 [C][NQ·D]. grid (ceil(C/64), NQ), block 128.
extern "C" __global__ void __launch_bounds__(128)
attn_prefill_tc(const float* __restrict__ q_rot, int C, int start, const bf16* __restrict__ ck, const bf16* __restrict__ cv, int ld,
                int ring, int sink, const uint8_t* __restrict__ stg, int F, const int* __restrict__ sel, int kt, int ntiles,
                bf16* __restrict__ out, int stg_mode, int stg_base, int vb_lo, int vb_hi, int kp_lo, int kp_hi,
                float* __restrict__ st, int ini, int fin, int sgn_u0, const uint8_t* __restrict__ kstg,
                const uint8_t* __restrict__ klostg) {
    const int tile = blockIdx.x, h = blockIdx.y, g = h / G;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int r0 = tile * PF_ROWS;
    const int last = start + min(C, r0 + PF_ROWS) - 1;
    const int Feff = max(F, sink);
    const int nsink = sink / 16;
    const int nfar = F > sink ? (sel ? kt : (F - sink) / 16) : 0;
    const int ring0 = Feff / 16;
    const int nring = max(last / 16 - ring0 + 1, 0);
    const int nblk = nsink + nfar + nring;
    const int* selt = sel ? sel + ((size_t)g * ntiles + tile) * kt : nullptr;
    const bf16* kb = ck + (size_t)g * ld * D;
    const bf16* vb = cv + (size_t)g * ld * D;

    // Q de las 16 filas del warp en fragmentos A (bf16), escalada por log2(e)/sqrt(D)
    const float qs = 1.4426950408889634f * rsqrtf((float)D);
    const int rA = r0 + warp * 16 + gid, rB = rA + 8;
    const int posA = start + rA, posB = start + rB;
    unsigned qa[D / 16][4];
    {
        const float* qA = q_rot + ((size_t)h * C + min(rA, C - 1)) * D;
        const float* qB = q_rot + ((size_t)h * C + min(rB, C - 1)) * D;
        const float mA = rA < C ? qs : 0.f, mB = rB < C ? qs : 0.f;
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
            const int c0 = kk * 16 + tig * 2;
            qa[kk][0] = pack_bf16(qA[c0] * mA, qA[c0 + 1] * mA);
            qa[kk][1] = pack_bf16(qB[c0] * mB, qB[c0 + 1] * mB);
            qa[kk][2] = pack_bf16(qA[c0 + 8] * mA, qA[c0 + 9] * mA);
            qa[kk][3] = pack_bf16(qB[c0 + 8] * mB, qB[c0 + 9] * mB);
        }
    }
    float o[D / 8][4];
#pragma unroll
    for (int n = 0; n < D / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;
    if (!ini && st) {  // continúa el estado de la llamada anterior (l completo solo en el lane tig == 0)
        if (rA < C) {
            const float* sa = st + ((size_t)rA * NQ + h) * (D + 2);
#pragma unroll
            for (int n = 0; n < D / 8; ++n) { o[n][0] = sa[8 * n + tig * 2]; o[n][1] = sa[8 * n + tig * 2 + 1]; }
            mA = sa[D]; lA = tig == 0 ? sa[D + 1] : 0.f;
        }
        if (rB < C) {
            const float* sb = st + ((size_t)rB * NQ + h) * (D + 2);
#pragma unroll
            for (int n = 0; n < D / 8; ++n) { o[n][2] = sb[8 * n + tig * 2]; o[n][3] = sb[8 * n + tig * 2 + 1]; }
            mB = sb[D]; lB = tig == 0 ? sb[D + 1] : 0.f;
        }
    }
    const int vb_end = vb_hi < 0 ? nblk : min(vb_hi, nblk);

    __shared__ __align__(16) bf16 sK[64][PF_STR];
    __shared__ __align__(16) bf16 sV[D][PF_VSTR];  // traspuesta: [dim][token]
    __shared__ int spos[64];
    

    const int ltok = threadIdx.x >> 1, half = threadIdx.x & 1;  // carga: un token, D/2 dims por hilo
    for (int ib = max(vb_lo, 0); ib < vb_end; ib += 4) {
        int any_in = 0;
        {
            const int vbk = ib + (ltok >> 4), ti = ltok & 15;
            int pos = 0x7fffffff;
            int kind = 0;  // 0 nada, 1 caché bf16, 2 tesela del arena
            int slot = 0, fb = 0, pb = 0;
            if (vbk < vb_end) {
                if (vbk < nsink) { pb = vbk; kind = 1; }
                else if (vbk < nsink + nfar) {
                    fb = selt ? selt[vbk - nsink] : vbk - nsink;
                    pb = nsink + fb;
                    kind = stg ? 2 : 1;
                } else { pb = ring0 + (vbk - nsink - nfar); kind = 1; }
                pos = pb * 16 + ti;
                if (pos > last || pos < kp_lo || pos >= kp_hi) { kind = 0; pos = 0x7fffffff; }
                slot = ring ? ring_slot(pos, sink, ring) : pos;
            }
            const int d0 = half * (D / 2);
            if (kind == 1) {
                const uint4* ks = reinterpret_cast<const uint4*>(kb + (size_t)slot * D + d0);
                uint4* kd = reinterpret_cast<uint4*>(&sK[ltok][d0]);
#pragma unroll
                for (int j = 0; j < D / 16; ++j) kd[j] = ks[j];
                const bf16* vs = vb + (size_t)slot * D + d0;
#pragma unroll
                for (int j = 0; j < D / 2; ++j) sV[d0 + j][ltok] = vs[j];
            } else if (kind == 2) {
                const size_t li = stg_mode ? (((size_t)g * ntiles + tile) * kt + (vbk - nsink)) : 0;
                const uint8_t* tl = stg_mode ? stg + li * TILE_BYTES : stg + ((size_t)(fb - stg_base) * NKV + g) * TILE_BYTES;
                // estadísticas de K del grupo del bloque: compacta [g][tesela][kt]; por segmento, desde el grupo del
                // primer bloque del segmento
                const __half* kss = reinterpret_cast<const __half*>(
                    stg_mode ? kstg + li * KST_BYTES
                             : kstg + ((size_t)((pb >> 2) - ((nsink + stg_base) >> 2)) * NKV + g) * KST_BYTES);
                // tesela v4: K int4 por canal (o int8 si klostg != nullptr) → mín + código·esc
                {
                    const uint8_t* row = tl + ti * KB4 + d0 / 2;
                    const uint8_t* lrow = klostg
                        ? (stg_mode ? klostg + li * KLO_BYTES : klostg + ((size_t)(fb - stg_base) * NKV + g) * KLO_BYTES) + ti * KB4 + d0 / 2
                        : nullptr;
#pragma unroll
                    for (int e = 0; e < D / 2; e += 2) {
                        const unsigned hb = row[e / 2];
                        const unsigned lb = lrow ? lrow[e / 2] : 0u;
                        const unsigned c0 = lrow ? (((hb & 15u) << 4) | (lb & 15u)) : (hb & 15u);
                        const unsigned c1 = lrow ? (((hb >> 4) << 4) | (lb >> 4)) : (hb >> 4);
                        sK[ltok][d0 + e] = __float2bfloat16(__half2float(kss[d0 + e]) + (float)c0 * __half2float(kss[D + d0 + e]));
                        sK[ltok][d0 + e + 1] = __float2bfloat16(__half2float(kss[d0 + e + 1]) + (float)c1 * __half2float(kss[D + d0 + e + 1]));
                    }
                }
                // V: descomprime la mitad [d0, d0+D/2) de la fila del token, des-rota (Walsh-Hadamard: las etapas
                // h < D/2 en registros, la h = D/2 con la otra mitad vía shfl, que está en el lane vecino) y aplica los
                // signos de la unidad. Todo el warp carga el mismo bloque: el shfl es uniforme.
                {
                    const __half* tsc = reinterpret_cast<const __half*>(tl + TILE_SC);
                    const float nrm = rsqrtf((float)D);
                    float r[D / 2];
                    const float scale = __half2float(tsc[ti]);
                    const uint8_t* row = tl + TILE_V + ti * QB3;
#pragma unroll
                    for (int gq = 0; gq < D / 16; ++gq) {
                        const unsigned w = tq_word(row, d0 / 8 + gq);
#pragma unroll
                        for (int j = 0; j < 8; ++j) r[8 * gq + j] = tq_level(w >> (3 * j)) * scale;
                    }
#pragma unroll
                    for (int hh = 1; hh < D / 2; hh <<= 1)
#pragma unroll
                        for (int e = 0; e < D / 2; ++e)
                            if ((e & hh) == 0) { const float a = r[e], b = r[e + hh]; r[e] = a + b; r[e + hh] = a - b; }
#pragma unroll
                    for (int e = 0; e < D / 2; ++e) {
                        const float o = __shfl_xor_sync(0xffffffffu, r[e], 1);
                        const float y = (half == 0 ? r[e] + o : o - r[e]) * tq_sign(sgn_u0 + g, d0 + e) * nrm;
                        sV[d0 + e][ltok] = __float2bfloat16(y);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < D / 2; ++j) { sK[ltok][d0 + j] = __float2bfloat16(0.f); sV[d0 + j][ltok] = __float2bfloat16(0.f); }
            }
            if (half == 0) spos[ltok] = pos;
            any_in = pos != 0x7fffffff;
        }
        // grupo vacío (fuera del rango de esta llamada): sin cálculo
        if (!__syncthreads_or(any_in)) continue;
        // S = Q·Kᵀ (16 filas × 64 tokens por warp)
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                const unsigned b0 = *reinterpret_cast<const unsigned*>(&sK[8 * j + gid][kk * 16 + tig * 2]);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(&sK[8 * j + gid][kk * 16 + tig * 2 + 8]);
                mma16816(s[j], qa[kk], b0, b1);
            }
        }
        // máscara causal + softmax online (base 2)
        float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p0 = spos[8 * j + tig * 2], p1 = spos[8 * j + tig * 2 + 1];
            s[j][0] = p0 <= posA ? s[j][0] : -INFINITY;
            s[j][1] = p1 <= posA ? s[j][1] : -INFINITY;
            s[j][2] = p0 <= posB ? s[j][2] : -INFINITY;
            s[j][3] = p1 <= posB ? s[j][3] : -INFINITY;
            mxA = fmaxf(mxA, fmaxf(s[j][0], s[j][1]));
            mxB = fmaxf(mxB, fmaxf(s[j][2], s[j][3]));
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
        const float nA = fmaxf(mA, mxA), nB = fmaxf(mB, mxB);
        const float uA = nA == -INFINITY ? 0.f : nA, uB = nB == -INFINITY ? 0.f : nB;
        const float cA = mA == -INFINITY ? 0.f : exp2f(mA - uA), cB = mB == -INFINITY ? 0.f : exp2f(mB - uB);
        mA = nA; mB = nB;
        float sA = 0.f, sB = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j][0] = exp2f(s[j][0] - uA); s[j][1] = exp2f(s[j][1] - uA);
            s[j][2] = exp2f(s[j][2] - uB); s[j][3] = exp2f(s[j][3] - uB);
            sA += s[j][0] + s[j][1];
            sB += s[j][2] + s[j][3];
        }
        lA = lA * cA + sA;
        lB = lB * cB + sB;
#pragma unroll
        for (int n = 0; n < D / 8; ++n) { o[n][0] *= cA; o[n][1] *= cA; o[n][2] *= cB; o[n][3] *= cB; }
        // O += P·V
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            unsigned pa[4];
            pa[0] = pack_bf16(s[2 * kk][0], s[2 * kk][1]);
            pa[1] = pack_bf16(s[2 * kk][2], s[2 * kk][3]);
            pa[2] = pack_bf16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[3] = pack_bf16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int n = 0; n < D / 8; ++n) {
                const unsigned b0 = *reinterpret_cast<const unsigned*>(&sV[8 * n + gid][kk * 16 + tig * 2]);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(&sV[8 * n + gid][kk * 16 + tig * 2 + 8]);
                mma16816(o[n], pa, b0, b1);
            }
        }
        __syncthreads();
    }
    lA += __shfl_xor_sync(0xffffffffu, lA, 1);
    lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1);
    lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    if (!fin) {  // guarda el estado para la llamada siguiente
        if (rA < C) {
            float* sa = st + ((size_t)rA * NQ + h) * (D + 2);
#pragma unroll
            for (int n = 0; n < D / 8; ++n) { sa[8 * n + tig * 2] = o[n][0]; sa[8 * n + tig * 2 + 1] = o[n][1]; }
            if (tig == 0) { sa[D] = mA; sa[D + 1] = lA; }
        }
        if (rB < C) {
            float* sb = st + ((size_t)rB * NQ + h) * (D + 2);
#pragma unroll
            for (int n = 0; n < D / 8; ++n) { sb[8 * n + tig * 2] = o[n][2]; sb[8 * n + tig * 2 + 1] = o[n][3]; }
            if (tig == 0) { sb[D] = mB; sb[D + 1] = lB; }
        }
        return;
    }
    const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
#pragma unroll
    for (int n = 0; n < D / 8; ++n) {
        const int d = 8 * n + tig * 2;
        if (rA < C) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)rA * NQ * D + h * D + d) = __floats2bfloat162_rn(o[n][0] * iA, o[n][1] * iA);
        if (rB < C) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)rB * NQ * D + h * D + d) = __floats2bfloat162_rn(o[n][2] * iB, o[n][3] * iB);
    }
}

// =====================================================================================================
// Pesos int4 por grupos de 128 a lo largo de k (asimétricos: w = q·s + m, q ∈ [0, 15])
// q [n][k/8] u32 (el nibble j de la palabra w es la columna 8w + j), s y m [n][k/128] f16.
// =====================================================================================================

// GEMV de una fila (decode): y[r] = beta·y[r] + Σ_k w[r][k]·x[k], x bf16 [k]. Un warp por fila (palabras
// consecutivas por lane: lectura coalescente de 128 B). grid ceil(n/8), block 256.
extern "C" __global__ void __launch_bounds__(256)
gemv_q4(const unsigned* __restrict__ q, const __half* __restrict__ s, const __half* __restrict__ m, const bf16* __restrict__ x,
        float* __restrict__ y, int n, int k, float beta) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= n) return;
    const int k8 = k >> 3, kg = k >> 7;
    const unsigned* qr = q + (size_t)r * k8;
    const __half* sr = s + (size_t)r * kg;
    const __half* mr = m + (size_t)r * kg;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    float acc = 0.f;
    for (int w = lane; w < k8; w += 32) {
        const unsigned word = __ldg(qr + w);
        const uint4 xr = __ldg(xv + w);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
        float dot = 0.f, sx = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(xp[j]);
            dot += (float)((word >> (8 * j)) & 15u) * f.x + (float)((word >> (8 * j + 4)) & 15u) * f.y;
            sx += f.x + f.y;
        }
        const int g = w >> 4;
        acc += __half2float(sr[g]) * dot + __half2float(mr[g]) * sx;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r] = beta == 0.f ? acc : acc + beta * y[r];
}

// Descuantiza a bf16 fila mayor [n][k] (para las GEMM de cuBLAS del prefill). Una palabra (8 pesos) por hilo.
extern "C" __global__ void dequant_q4(const unsigned* __restrict__ q, const __half* __restrict__ s, const __half* __restrict__ m,
                                      bf16* __restrict__ out, int n, int k) {
    const int k8 = k >> 3, kg = k >> 7;
    const size_t words = (size_t)n * k8;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / k8;
        const int w = (int)(i - r * k8);
        const unsigned word = q[i];
        const float sc = __half2float(s[r * kg + (w >> 4)]), mn = __half2float(m[r * kg + (w >> 4)]);
        __nv_bfloat162 o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            o[j] = __floats2bfloat162_rn((float)((word >> (8 * j)) & 15u) * sc + mn, (float)((word >> (8 * j + 4)) & 15u) * sc + mn);
        *reinterpret_cast<uint4*>(out + i * 8) = *reinterpret_cast<const uint4*>(o);
    }
}

// Reúne las teselas de los bloques elegidos por tesela de consultas (prefill disperso): stg [g][tesela][kt][TILE]
// y kstg [g][tesela][kt][KST] (estadísticas de K del grupo de cada bloque)
// ← arena (RAM mapeada) del bloque lejano sel[g][tesela][j]. grid (kt, teselas, NKV), block 128. La VRAM que
// ocupa solo depende de kt y del trozo, no del contexto.
extern "C" __global__ void __launch_bounds__(128)
gather_tiles(const int* __restrict__ sel, int kt, int ntiles, const uint8_t* __restrict__ arena, int nu, int u0, int sinkb,
             uint8_t* __restrict__ stg, const uint8_t* __restrict__ kst, uint8_t* __restrict__ kstg,
             const uint8_t* __restrict__ klo, int nu_k8, int u0_k8, uint8_t* __restrict__ klocstg) {
    const int j = blockIdx.x, tile = blockIdx.y, g = blockIdx.z;
    const size_t li = ((size_t)g * ntiles + tile) * kt + j;
    const int b = sel[li];
    const uint4* src = reinterpret_cast<const uint4*>(arena + ((size_t)(sinkb + b) * nu + u0 + g) * TILE_BYTES);
    uint4* dst = reinterpret_cast<uint4*>(stg + li * TILE_BYTES);
    for (int i = threadIdx.x; i < TILE_BYTES / 16; i += blockDim.x) dst[i] = src[i];
    // estadísticas de K del grupo del bloque (una copia por tesela reunida)
    const uint4* ks = reinterpret_cast<const uint4*>(kst + ((size_t)((sinkb + b) / 4) * nu + u0 + g) * KST_BYTES);
    uint4* kd = reinterpret_cast<uint4*>(kstg + li * KST_BYTES);
    for (int i = threadIdx.x; i < KST_BYTES / 16; i += blockDim.x) kd[i] = ks[i];
    if (klo) {
        const uint4* ls = reinterpret_cast<const uint4*>(klo + ((size_t)(sinkb + b) * nu_k8 + u0_k8 + g) * KLO_BYTES);
        uint4* ld = reinterpret_cast<uint4*>(klocstg + li * KLO_BYTES);
        for (int i = threadIdx.x; i < KLO_BYTES / 16; i += blockDim.x) ld[i] = ls[i];
    }
}
