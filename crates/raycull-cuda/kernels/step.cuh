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

// Arena del nivel en RAM, tesela v3 (estilo TurboQuant): cada vector K/V de una unidad (capa × cabeza KV) se
// rota y = H·diag(s)·x (Walsh-Hadamard normalizada, signos ±1 deterministas por unidad y dimensión) y cada
// rotado se cuantiza: K en int8 simétrico (absmax/127) y V en códigos de 3 bits del cuantizador de Lloyd-Max para
// N(0,1) con escala = RMS del vector. (Medido con claves reales del 7B: K a 3–4 bits da KL de atención de
// 0,06–0,22 nats por capa, inutilizable; K int8 rotado, 0,0002. V a 3 bits rotado iguala al int4 sin rotar.)
// La rotación conserva los productos punto: la CPU atiende en el espacio rotado (rota q una vez y des-rota la
// salida una vez). Tesela (bloque absoluto, unidad) = K[16][HD] int8 | V[16][3·HD/8] (8 códigos por 3 bytes)
// | escK[16] f16 | escV[16] f16  →  180 B por token y unidad con HD = 128.
#define QB3 (3 * HD / 8)        // bytes por vector de V
#define TILE_V (16 * HD)        // inicio de V en la tesela
#define TILE_SC (16 * HD + 16 * QB3)  // inicio de las escalas (f16: K en [0,16), V en [16,32))
#define TILE_BYTES (TILE_SC + 64)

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
