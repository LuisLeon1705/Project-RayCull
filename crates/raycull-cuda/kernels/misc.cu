// Kernels auxiliares: relleno de datos y micro-benchmarks de latencia PCIe (B2).
#include "common.cuh"

extern "C" __global__ void noop_kernel() {}

// "La GPU produce el payload": out[i] = in[i] + seq (memoria de dispositivo).
extern "C" __global__ void touch_kernel(const unsigned* __restrict__ in, unsigned* __restrict__ out,
                                        int n, unsigned seq) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = in[i] + seq;
}

// Ciclo zero-copy: lee la respuesta de la CPU (memoria host mapeada), escribe el payload en memoria
// host mapeada y, cuando termina el último bloque, publica `flag = seq` para que la CPU lo vea por
// sondeo (sin cuStreamSynchronize).
extern "C" __global__ void mapped_cycle(const unsigned* resp, unsigned* payload, int n,
                                        volatile unsigned* flag, unsigned seq, unsigned* counter) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        payload[i] = resp[i] + seq;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1) {
            *counter = 0;
            __threadfence_system();
            *flag = seq;
            __threadfence_system();
        }
    }
}

// Kernel persistente acotado (suelo físico de latencia): un hilo hace `iters` idas y vueltas con la
// CPU sobre memoria host mapeada. `spin_limit` evita colgar la GPU (TDR de WDDM = 2 s).
extern "C" __global__ void pingpong_kernel(volatile unsigned* to_host, volatile unsigned* from_host,
                                           int iters, unsigned long long spin_limit,
                                           volatile unsigned* status) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 1; i <= iters; ++i) {
        to_host[0] = (unsigned)i;
        __threadfence_system();
        unsigned long long spins = 0;
        while (from_host[0] != (unsigned)i) {
            if (++spins > spin_limit) {
                status[0] = (unsigned)i;
                __threadfence_system();
                return;
            }
        }
    }
    status[0] = 0xFFFFFFFFu;
    __threadfence_system();
}

extern "C" __global__ void fill_uniform_half(__half* p, unsigned long long n, float lo, float hi,
                                             unsigned seed) {
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        p[i] = __float2half(lo + (hi - lo) * u01(i, seed));
}

// Puntos 3D (x,y,z,rb) en half: coordenadas uniformes en [-1,1]^3 y radio de bloque fijo `rb`.
extern "C" __global__ void fill_points3(__half* p, unsigned long long npts, unsigned seed, float rb) {
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < npts; i += stride) {
        p[4 * i + 0] = __float2half(2.f * u01(3 * i + 0, seed) - 1.f);
        p[4 * i + 1] = __float2half(2.f * u01(3 * i + 1, seed) - 1.f);
        p[4 * i + 2] = __float2half(2.f * u01(3 * i + 2, seed) - 1.f);
        p[4 * i + 3] = __float2half(rb);
    }
}
