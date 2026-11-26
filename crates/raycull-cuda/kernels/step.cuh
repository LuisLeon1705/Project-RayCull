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

// Arena int8 del nivel en RAM: tesela (bloque absoluto, unidad) = Kᵀ[64][16] i8 | V[16][64] i8 | escK[16] f32 | escV[16] f32
// (K traspuesta: la CPU puntúa 8 tokens por vector sin sumas horizontales).
#define TILE_BYTES (2 * 16 * 64 + 8 * 16)

// `ring` debe ser potencia de 2.
__device__ __forceinline__ int ring_slot(int p, int sink, int ring) { return p < sink ? p : sink + ((p - sink) & (ring - 1)); }
