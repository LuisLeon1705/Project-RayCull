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
    int pad[5];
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

// Arena int8 del nivel en RAM: tesela (bloque absoluto, unidad) = Kᵀ[HD][16] i8 | V[16][HD] i8 | escK[16] f32 | escV[16] f32
// (K traspuesta: la CPU puntúa 8 tokens por vector sin sumas horizontales).
#define TILE_BYTES (2 * 16 * HD + 8 * 16)
#define TILE_V (16 * HD)        // inicio de V en la tesela
#define TILE_SC (32 * HD)       // inicio de las escalas

// `ring` debe ser potencia de 2.
__device__ __forceinline__ int ring_slot(int p, int sink, int ring) { return p < sink ? p : sink + ((p - sink) & (ring - 1)); }
