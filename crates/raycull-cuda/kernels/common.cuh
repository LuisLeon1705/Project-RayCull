#pragma once
#include <cuda_fp16.h>
#include <float.h>
#include <stdint.h>

__device__ __forceinline__ unsigned hash32(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

// Uniforme en [0,1) determinista a partir de (índice, semilla).
__device__ __forceinline__ float u01(unsigned long long i, unsigned seed) {
    unsigned h = hash32((unsigned)i ^ hash32(seed ^ ((unsigned)(i >> 32) * 0x9e3779b9U)));
    return (h >> 8) * (1.0f / 16777216.0f);
}
