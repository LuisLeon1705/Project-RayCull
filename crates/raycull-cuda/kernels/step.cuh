#pragma once
// Parámetros dinámicos de un paso de decode, en memoria de dispositivo. El grafo CUDA capturado es fijo
// (punteros y rejillas); los kernels leen de aquí la posición, K, etc. Lo escribe `step_setup` al empezar
// cada paso a partir de (token, pos, seq) en memoria host mapeada.
struct StepDyn {
    int pos;            // posición t del token que se procesa
    int token;
    int seq;            // número de paso (bandera del buzón GPU↔CPU)
    int pruned;         // 1 si existe región lejana [sink, local0)
    int local0;         // inicio de la región local (múltiplo de S)
    int nfar;           // local0 - sink
    int nb;             // bloques lejanos
    int K;              // bloques elegidos por cabeza KV
    int ntok_dense[2];  // t + 1 (una entrada por cabeza KV)
    int err;            // 1 si un kernel agotó la espera al buzón
    float qscale;       // temperatura de Dual Chunk Attention: max(1, 0,1·ln((t+1)/orig) + 1)
    int pad[4];
};

// Geometría del modelo (se compila una variante por geometría: -DHD=64 -DNQ=14 -DNKV=2 o -DHD=128 -DNQ=28 -DNKV=4).
#ifndef HD
#define HD 64
#endif
#ifndef NQ
#define NQ 14
#endif
#ifndef NKV
#define NKV 2
#endif

// Arena del nivel en RAM: tesela (bloque absoluto, unidad) = Kᵀ[HD][16] int8 | V[16][HD/2] int4 con signo
// (dos dimensiones por byte, la par en el nibble bajo) | escK[16] f16 | escV[16] f16.
// K traspuesta: la CPU puntúa 8 tokens por vector sin sumas horizontales. K en int8 (decide qué se atiende);
// V en int4 para que el arena del 7B a 1M quepa en la memoria bloqueada que admite el driver (~30 GB).
#define TILE_BYTES (24 * HD + 64)
#define TILE_V (16 * HD)        // inicio de V en la tesela
#define TILE_SC (24 * HD)       // inicio de las escalas (f16: K en [0,16), V en [16,32))

// nibble con signo (int4 en complemento a 2)
__device__ __forceinline__ int s4(unsigned b, int hi) { return hi ? ((int)(b << 24) >> 28) : ((int)(b << 28) >> 28); }

// Región de Dual Chunk Attention de la clave en `pk` para la consulta en `pq` (trozos de L posiciones):
// 0 = mismo trozo (intra), 1 = trozo anterior (succ), 2 = anteriores (inter).
__device__ __forceinline__ int dca_region(int pq, int pk, int L) {
    const int d = pq / L - pk / L;
    return d <= 0 ? 0 : (d == 1 ? 1 : 2);
}

// `ring` debe ser potencia de 2.
__device__ __forceinline__ int ring_slot(int p, int sink, int ring) { return p < sink ? p : sink + ((p - sink) & (ring - 1)); }
