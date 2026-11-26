// B3: kernels de ping. Un CTA por (consulta = flujo×volumen, trozo del índice).
// Cada CTA recorre su trozo, mantiene un top-K en memoria compartida (búfer de candidatos con umbral
// + compactación bitónica) y cuenta los "hits" dentro del radio (para la detección de ping vacío).
// `ping_merge` fusiona los top-K de los trozos.
#include "common.cuh"

#define TPB 256
#define ITEMS 4
#define STEP (TPB * ITEMS)
#define CAND 2048  // CAND - STEP >= K máximo (128)

// Ordena descendente los P primeros elementos (P potencia de 2, P <= CAND).
__device__ __forceinline__ void bitonic_desc(float* s, int* id, int P) {
    for (int size = 2; size <= P; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int t = threadIdx.x; t < P / 2; t += TPB) {
                int i = 2 * t - (t & (stride - 1));
                int j = i + stride;
                bool desc = (i & size) == 0;
                float a = s[i], b = s[j];
                if (desc ? (a < b) : (a > b)) {
                    s[i] = b; s[j] = a;
                    int x = id[i]; id[i] = id[j]; id[j] = x;
                }
            }
            __syncthreads();
        }
    }
}

// Ordena los `c` candidatos (tamaño de red = siguiente potencia de 2) y conserva los K mejores.
__device__ __forceinline__ void compact(float* s, int* id, int* s_count, float* s_th, int K) {
    __syncthreads();
    int c = *s_count;
    int P = 32;
    while (P < c || P < K) P <<= 1;
    for (int t = c + threadIdx.x; t < P; t += TPB) { s[t] = -FLT_MAX; id[t] = -1; }
    __syncthreads();
    bitonic_desc(s, id, P);
    if (threadIdx.x == 0) {
        *s_count = c < K ? c : K;
        if (c >= K) *s_th = s[K - 1];
    }
    __syncthreads();
}

// Top-K de [begin, end) en dos pasadas:
//  A) cada hilo calcula el máximo de sus puntos; el K-ésimo mayor de esos TPB máximos es una cota
//     inferior garantizada del K-ésimo mayor global (hay ≥ K elementos distintos por encima).
//  B) solo se insertan los puntos ≥ esa cota (≈ K–2K para datos no adversariales); si el búfer se
//     llena, se compacta y la cota sube. Al final, una ordenación pequeña.
// La pasada A usa solo una muestra (SAMPLE puntos por hilo): la cota sigue siendo válida porque
// los K elementos que la garantizan pertenecen al conjunto completo. Así el índice se lee ~una vez.
#define SAMPLE 16
template <class F>
__device__ __forceinline__ void scan_topk(const F& score, int begin, int end, int K, float* s, int* id,
                                          int* s_count, float* s_th, int* hits_out) {
    float tmax = -FLT_MAX;
    int hits = 0;
    const int send = min(end, begin + TPB * SAMPLE);
    for (int i = begin + threadIdx.x; i < send; i += TPB) {
        bool hit;
        tmax = fmaxf(tmax, score(i, hit));
    }
    s[threadIdx.x] = tmax;
    id[threadIdx.x] = 0;
    __syncthreads();
    bitonic_desc(s, id, TPB);
    const float th0 = s[K - 1];  // K <= TPB
    __syncthreads();
    if (threadIdx.x == 0) { *s_count = 0; *s_th = th0; }
    __syncthreads();
    for (int base = begin; base < end; base += STEP) {
        int c = *s_count;
        __syncthreads();  // todos leen c antes de que nadie inserte
        if (c > CAND - STEP) compact(s, id, s_count, s_th, K);
        float th = *s_th;
#pragma unroll
        for (int it = 0; it < ITEMS; ++it) {
            int i = base + it * TPB + threadIdx.x;
            if (i < end) {
                bool hit;
                float v = score(i, hit);
                hits += hit ? 1 : 0;
                if (v >= th) {
                    int p = atomicAdd(s_count, 1);
                    s[p] = v;
                    id[p] = i;
                }
            }
        }
        __syncthreads();
    }
    compact(s, id, s_count, s_th, K);
    if (hits_out) {
        for (int o = 16; o > 0; o >>= 1) hits += __shfl_xor_sync(0xffffffffu, hits, o);
        if ((threadIdx.x & 31) == 0 && hits) atomicAdd(hits_out, hits);
    }
}

__device__ __forceinline__ void unpack4(uint2 raw, float2& a, float2& b) {
    a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
}

// Esfera: punto (x,y,z,rb) frente a ping (p, r). score = rb - |c - p|.
struct Sphere {
    const uint2* pts;
    float px, py, pz, r;
    __device__ __forceinline__ float operator()(int i, bool& hit) const {
        float2 a, b;
        unpack4(__ldg(pts + i), a, b);
        float dx = a.x - px, dy = a.y - py, dz = b.x - pz;
        float d = sqrtf(dx * dx + dy * dy + dz * dz);
        hit = d <= r + b.y;
        return b.y - d;
    }
};

// Cápsula: distancia del punto al segmento p + t·v, t∈[0,1].
struct Capsule {
    const uint2* pts;
    float px, py, pz, r, vx, vy, vz, inv_vv;
    __device__ __forceinline__ float operator()(int i, bool& hit) const {
        float2 a, b;
        unpack4(__ldg(pts + i), a, b);
        float wx = a.x - px, wy = a.y - py, wz = b.x - pz;
        float t = fminf(fmaxf((wx * vx + wy * vy + wz * vz) * inv_vv, 0.f), 1.f);
        float dx = wx - t * vx, dy = wy - t * vy, dz = wz - t * vz;
        float d = sqrtf(dx * dx + dy * dy + dz * dz);
        hit = d <= r + b.y;
        return b.y - d;
    }
};

// Indexador de producto escalar de dimensión D (claves half) — referencia "d = 16 / 64".
template <int D>
struct Dot {
    const uint4* keys;  // D/8 uint4 por clave
    const float* q;     // memoria compartida
    float thr;
    __device__ __forceinline__ float operator()(int i, bool& hit) const {
        const uint4* k = keys + (size_t)i * (D / 8);
        float acc = 0.f;
#pragma unroll
        for (int c = 0; c < D / 8; ++c) {
            uint4 raw = __ldg(k + c);
            const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(h[j]);
                acc = fmaf(f.x, q[c * 8 + 2 * j], acc);
                acc = fmaf(f.y, q[c * 8 + 2 * j + 1], acc);
            }
        }
        hit = acc >= thr;
        return acc;
    }
};

__device__ __forceinline__ void write_top(const float* s, const int* id, int K, int* out_idx, float* out_s) {
    for (int j = threadIdx.x; j < K; j += TPB) { out_idx[j] = id[j]; out_s[j] = s[j]; }
}

#define PING_SHARED                 \
    __shared__ float s_s[CAND];     \
    __shared__ int s_id[CAND];      \
    __shared__ int s_count;         \
    __shared__ float s_th;

// Firma común: pts, q, N (puntos por volumen), chunk, K, thr, cand_idx, cand_s, hits
// q: esfera/cápsula -> [BH][8] = (px,py,pz,r,vx,vy,vz,_); dot -> [BH][D]
extern "C" __global__ void __launch_bounds__(TPB)
ping_sphere3(const uint2* pts, const float* q, int N, int chunk, int K, float thr, int* cand_idx,
             float* cand_s, int* hits) {
    PING_SHARED
    int qi = blockIdx.x, sp = blockIdx.y;
    int begin = sp * chunk, end = min(N, begin + chunk);
    const float* qq = q + (size_t)qi * 8;
    Sphere sc{pts + (size_t)qi * N, qq[0], qq[1], qq[2], qq[3]};
    scan_topk(sc, begin, end, K, s_s, s_id, &s_count, &s_th, hits + qi);
    size_t o = ((size_t)qi * gridDim.y + sp) * K;
    write_top(s_s, s_id, K, cand_idx + o, cand_s + o);
}

extern "C" __global__ void __launch_bounds__(TPB)
ping_capsule3(const uint2* pts, const float* q, int N, int chunk, int K, float thr, int* cand_idx,
              float* cand_s, int* hits) {
    PING_SHARED
    int qi = blockIdx.x, sp = blockIdx.y;
    int begin = sp * chunk, end = min(N, begin + chunk);
    const float* qq = q + (size_t)qi * 8;
    float vv = qq[4] * qq[4] + qq[5] * qq[5] + qq[6] * qq[6];
    Capsule sc{pts + (size_t)qi * N, qq[0], qq[1], qq[2], qq[3], qq[4], qq[5], qq[6], vv > 0.f ? 1.f / vv : 0.f};
    scan_topk(sc, begin, end, K, s_s, s_id, &s_count, &s_th, hits + qi);
    size_t o = ((size_t)qi * gridDim.y + sp) * K;
    write_top(s_s, s_id, K, cand_idx + o, cand_s + o);
}

template <int D>
__device__ __forceinline__ void ping_dot_impl(const void* pts, const float* q, int N, int chunk, int K,
                                              float thr, int* cand_idx, float* cand_s, int* hits) {
    PING_SHARED
    __shared__ float s_q[D];
    int qi = blockIdx.x, sp = blockIdx.y;
    if (threadIdx.x < D) s_q[threadIdx.x] = q[(size_t)qi * D + threadIdx.x];
    __syncthreads();
    int begin = sp * chunk, end = min(N, begin + chunk);
    Dot<D> sc{reinterpret_cast<const uint4*>(pts) + (size_t)qi * N * (D / 8), s_q, thr};
    scan_topk(sc, begin, end, K, s_s, s_id, &s_count, &s_th, hits + qi);
    size_t o = ((size_t)qi * gridDim.y + sp) * K;
    write_top(s_s, s_id, K, cand_idx + o, cand_s + o);
}

extern "C" __global__ void __launch_bounds__(TPB)
ping_dot16(const void* pts, const float* q, int N, int chunk, int K, float thr, int* cand_idx, float* cand_s,
           int* hits) {
    ping_dot_impl<16>(pts, q, N, chunk, K, thr, cand_idx, cand_s, hits);
}

extern "C" __global__ void __launch_bounds__(TPB)
ping_dot64(const void* pts, const float* q, int N, int chunk, int K, float thr, int* cand_idx, float* cand_s,
           int* hits) {
    ping_dot_impl<64>(pts, q, N, chunk, K, thr, cand_idx, cand_s, hits);
}

struct Cand {
    const float* s;
    __device__ __forceinline__ float operator()(int i, bool& hit) const {
        hit = false;
        return s[i];
    }
};

// Fusiona M = splits*K candidatos por consulta en el top-K final. out_idx = índice dentro del volumen.
extern "C" __global__ void __launch_bounds__(TPB)
ping_merge(const int* cand_idx, const float* cand_s, int M, int K, int* out_idx, float* out_s) {
    PING_SHARED
    int qi = blockIdx.x;
    Cand sc{cand_s + (size_t)qi * M};
    scan_topk(sc, 0, M, K, s_s, s_id, &s_count, &s_th, nullptr);
    for (int j = threadIdx.x; j < K; j += TPB) {
        int p = s_id[j];
        out_idx[(size_t)qi * K + j] = p >= 0 ? cand_idx[(size_t)qi * M + p] : -1;
        out_s[(size_t)qi * K + j] = s_s[j];
    }
}
