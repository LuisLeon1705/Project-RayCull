#pragma once
#include "common.cuh"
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
    int K;              // bloques elegidos por cabeza KV (global)
    float qscale;       // temperatura de Dual Chunk Attention: max(1, 0,1·ln((t+1)/orig) + 1)
    int pad[7];
};
static_assert(sizeof(StepDyn) == 64, "StepDyn debe ocupar exactamente 64 bytes");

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

// Arena del nivel en RAM, tesela v4 (K por canal estilo KIVI, V estilo TurboQuant), por unidad (capa × cabeza KV):
// - K (con RoPE, sin rotar) en códigos int4 asimétricos por canal: k_c ≈ mín_c + código·esc_c, con mín/esc en f16
//   por canal y grupo de KGRP = 64 tokens, en una tabla aparte `kst` [grupo][unidad][mín HD | esc HD]. Medido en el
//   7B (py/tq_emulate.py): KL 0,0021 frente a 0,0015 de la v3 (K int8 rotada); K rotada a 3–4 bits por token rompe
//   el modelo (las capas 0 y 27 tienen canales enormes que la rotación reparte por todo el vector).
// - V rotada y = H·diag(s)·x (Walsh-Hadamard normalizada, signos ±1 deterministas por unidad y dimensión) en códigos
//   de 3 bits del cuantizador de Lloyd-Max para N(0,1) con escala = RMS del vector. La CPU acumula V en el espacio
//   rotado y des-rota la salida una vez.
// Tesela (bloque absoluto de 16 tokens, unidad) = K[16][HD/2] (2 códigos por byte, canal par en el nibble bajo)
// | V[16][3·HD/8] (8 códigos por 3 bytes) | escV[16] f16  →  con la tabla de K, 122 B por token y unidad (HD = 128).
// K se escribe por grupos completos (kgroup_put): el prefill al acabar cada trozo, el decode al cerrar cada grupo
// de 64 (las filas salen del anillo de VRAM; un bloque solo se lee del arena fuera de la ventana local, ≥ 64).
#define KGRP 64
#define QB3 (3 * HD / 8)        // bytes por vector de V
#define KB4 (HD / 2)            // bytes por vector de K (4 bits altos en arena; 4 bajos opcionales en klo)
#define KLO_BYTES (16 * KB4)    // bytes por tesela de los 4 bits bajos de K en capas K8
#define TILE_V (16 * KB4)       // inicio de V en la tesela
#define TILE_SC (TILE_V + 16 * QB3)  // inicio de las escalas de V (f16)
#define TILE_BYTES (TILE_SC + 32)
#define KST_BYTES (4 * HD)      // estadísticas de K de un grupo y una unidad: mín[HD] f16 | esc[HD] f16

// Signo ±1 de la dimensión i de la unidad u (el mismo hash en la CPU: tier.rs::tq_sign).
__device__ __forceinline__ float tq_sign(int u, int i) {
    return (hash32((unsigned)u * 0x9E3779B1u ^ (unsigned)i * 0x85EBCA77u ^ 0x2545F491u) & 1u) ? -1.f : 1.f;
}
// Niveles de Lloyd-Max (8) para N(0,1) y sus umbrales.
// Niveles ±{0.2451, 0.7560, 1.3440, 2.1520} (códigos 0..7 de menor a mayor) con un cúbico exacto en m = 0..3
// (sin tablas: un índice variable en un array local iría a memoria local).
__device__ __forceinline__ float tq_level(unsigned c) {
    c &= 7u;
    const float m = (float)(c >= 4u ? c - 4u : 3u - c);
    const float mag = 0.2451f + m * (0.5109f + (m - 1.f) * (0.03855f + (m - 2.f) * 0.023816667f));
    return c >= 4u ? mag : -mag;
}
__device__ __forceinline__ unsigned tq_code(float z) {
    return (z > -1.7479f) + (z > -1.0500f) + (z > -0.5005f) + (z > 0.f) + (z > 0.5005f) + (z > 1.0500f) + (z > 1.7479f);
}
// Los 8 códigos del grupo `grp` del vector que empieza en p.
__device__ __forceinline__ unsigned tq_word(const uint8_t* p, int grp) {
    const uint8_t* b = p + 3 * grp;
    return (unsigned)b[0] | ((unsigned)b[1] << 8) | ((unsigned)b[2] << 16);
}

// Región de Dual Chunk Attention de la clave en `pk` para la consulta en `pq` (trozos de L posiciones):
// 0 = mismo trozo (intra), 1 = trozo anterior (succ), 2 = anteriores (inter).
__device__ __forceinline__ int dca_region(int pq, int pk, int L) {
    const int d = pq / L - pk / L;
    return d <= 0 ? 0 : (d == 1 ? 1 : 2);
}

// `ring` debe ser potencia de 2.
__device__ __forceinline__ int ring_slot(int p, int sink, int ring) { return p < sink ? p : sink + ((p - sink) & (ring - 1)); }
