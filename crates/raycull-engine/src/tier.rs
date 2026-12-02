//! KV de dos niveles para las capas Memory (hito E5).
//!
//! Por capa con dos niveles (`ti`) y cabeza KV `g` (unidad `u = 2·ti + g`):
//! - **VRAM**: anillo (sumidero 64 + `RING` posiciones, cubre la ventana local) y `slots` ranuras de 16
//!   tokens de caché caliente, en bf16; `blk2slot[u][bloque]` dice qué bloques lejanos están en VRAM.
//! - **RAM**: arena con todas las posiciones (tesela v4: K int4 por canal con estadísticas por grupo de 64 tokens
//!   en `kst`, V rotada a 3 bits), en memoria host bloqueada y mapeada: la GPU escribe ahí V de cada token nuevo y K
//!   de cada grupo que se cierra (zero-copy), y lee los bloques que promueve.
//! - En cada paso la GPU elige los bloques (índice int4), atiende anillo + aciertos y publica la selección y
//!   q en el buzón; este módulo (hilo coordinador + pool AVX2) atiende los fallos sobre el arena, decide
//!   las promociones con la LRU (`kv::HotCache`) y responde con el parcial (m, l, acc) que la GPU fusiona
//!   por LSE. La GPU aplica las promociones en un stream lateral, fuera de la ruta crítica.
use crate::kv::{HotCache, StepPlan, NIL};
use crate::model::Dims;
use crate::pool::{chunk, Pool};
use raycull_cuda::*;
use std::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Posiciones del anillo además del sumidero: ≥ trozo de prefill + ventana + S − 1 (potencia de 2).
pub const RING: usize = 4096;
/// Tesela v4 (bloque de 16 tokens, una unidad): K[16][D/2] (códigos int4 por canal, canal par en el nibble bajo)
/// | V[16][3D/8] (rotada con Walsh-Hadamard + signos de la unidad, códigos de 3 bits de Lloyd-Max N(0,1), escala =
/// RMS) | escV[16] f16. Ver step.cuh.
pub const fn tile_bytes(d: usize) -> usize {
    8 * d + 6 * d + 32
}
/// Tokens por grupo de estadísticas de K.
pub const KGRP: usize = 64;
/// Estadísticas de K de un grupo y una unidad: mín[D] f16 | esc[D] f16 (k_c ≈ mín_c + código·esc_c).
pub const fn kst_bytes(d: usize) -> usize {
    4 * d
}
/// Bytes por tesela de los 4 bits bajos de K en capas con alta precisión (`--k8-layers`): 16 × D/2.
pub const fn klo_bytes(d: usize) -> usize {
    8 * d
}
/// Bytes de arena por token y unidad (tesela + su parte de la tabla de K).
pub const fn bytes_per_token(d: usize) -> usize {
    tile_bytes(d) / 16 + kst_bytes(d) / KGRP
}

/// Desplazamiento en bytes de la tesela `(bloque absoluto ab, unidad u)` dentro del arena (aritmética de 64 bits
/// segura para contextos ≥ 2M tokens donde el arena supera los 4 GiB).
#[inline]
pub fn arena_tile_offset(ab: usize, nu: usize, u: usize, d: usize) -> usize {
    ab.checked_mul(nu)
        .and_then(|x| x.checked_add(u))
        .and_then(|x| x.checked_mul(tile_bytes(d)))
        .expect("desbordamiento en arena_tile_offset")
}

/// Desplazamiento en bytes de las estadísticas de K `(grupo absoluto grp, unidad u)` dentro de `kst`.
#[inline]
pub fn kst_group_offset(grp: usize, nu: usize, u: usize, d: usize) -> usize {
    grp.checked_mul(nu)
        .and_then(|x| x.checked_add(u))
        .and_then(|x| x.checked_mul(kst_bytes(d)))
        .expect("desbordamiento en kst_group_offset")
}

/// Desplazamiento en bytes de la extensión `klo4` `(bloque absoluto ab, unidad K8 u_k8)` dentro de `arena_klo`.
#[inline]
pub fn klo_tile_offset(ab: usize, nu_k8: usize, u_k8: usize, d: usize) -> usize {
    ab.checked_mul(nu_k8)
        .and_then(|x| x.checked_add(u_k8))
        .and_then(|x| x.checked_mul(klo_bytes(d)))
        .expect("desbordamiento en klo_tile_offset")
}

/// Niveles de Lloyd-Max para N(0,1) (código 0..7).
pub const TQ_LEVELS: [f32; 8] = [-2.1520, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1520];

fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Signo ±1 de la dimensión i de la unidad u (el mismo hash que `tq_sign` en step.cuh).
pub fn tq_sign(u: usize, i: usize) -> f32 {
    if hash32((u as u32).wrapping_mul(0x9E37_79B1) ^ (i as u32).wrapping_mul(0x85EB_CA77) ^ 0x2545_F491) & 1 != 0 { -1.0 } else { 1.0 }
}

/// Walsh-Hadamard normalizada en el sitio (longitud potencia de 2); es su propia inversa.
pub fn fwht(x: &mut [f32]) {
    let n = x.len();
    let mut h = 1;
    while h < n {
        for i0 in (0..n).step_by(2 * h) {
            for i in i0..i0 + h {
                let (a, b) = (x[i], x[i + h]);
                x[i] = a + b;
                x[i + h] = a - b;
            }
        }
        h *= 2;
    }
    let s = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// Rotación del arena para la unidad u: y = H·diag(s)·x.
pub fn tq_rotate(u: usize, x: &mut [f32]) {
    for (i, v) in x.iter_mut().enumerate() {
        *v *= tq_sign(u, i);
    }
    fwht(x);
}

/// Inversa: x = diag(s)·H·y.
pub fn tq_unrotate(u: usize, y: &mut [f32]) {
    fwht(y);
    for (i, v) in y.iter_mut().enumerate() {
        *v *= tq_sign(u, i);
    }
}
/// Cabecera del pedido (floats) antes de q.
pub const REQ_HDR: usize = 16;
/// Grupos `G = NQ / NKV` soportados por los núcleos AVX2 del nivel en RAM.
pub const SUPPORTED_G: [usize; 5] = [4, 5, 6, 7, 8];

#[derive(Clone, Debug)]
pub struct TierCfg {
    /// Tokens de caché caliente por unidad (capa × cabeza KV).
    pub hot_tokens: usize,
    /// Máximo de bloques promovidos a VRAM por unidad y paso.
    pub promote_max: usize,
    /// Hilos del pool AVX2 (además del coordinador).
    pub threads: usize,
}

impl Default for TierCfg {
    fn default() -> Self {
        Self { hot_tokens: 65536, promote_max: 256, threads: 6 }
    }
}

/// Contadores del hilo de la CPU (acumulados desde `start_worker`).
#[derive(Default)]
pub struct TierStats {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub promoted: AtomicU64,
    pub cpu_ns: AtomicU64,
    pub layers: AtomicU64,
    /// Parte de `cpu_ns` en la atención AVX2 (pool).
    pub attend_ns: AtomicU64,
    /// Parte de `cpu_ns` en leer el pedido y planificar la LRU.
    pub plan_ns: AtomicU64,
}

impl TierStats {
    pub fn snapshot(&self) -> [u64; 7] {
        [&self.hits, &self.misses, &self.promoted, &self.cpu_ns, &self.layers, &self.attend_ns, &self.plan_ns].map(|a| a.load(Ordering::Relaxed))
    }
}

struct Worker {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

pub struct Tier {
    pub cfg: TierCfg,
    pub nt: usize,
    pub nu: usize,
    pub d: usize,
    pub nq: usize,
    pub nkv: usize,
    pub g: usize,
    /// Bytes por tesela.
    pub tile: usize,
    /// Floats del parcial al principio de la respuesta (NQ·(2+D), alineado); la lista de promociones va detrás.
    pub resp_part: usize,
    /// Variantes de q en el pedido (3 con Dual Chunk Attention) y longitud de trozo de DCA (0 = sin DCA).
    pub nqv: usize,
    pub dca_l: usize,
    pub sink: usize,
    /// Inicio de las ranuras calientes (= sumidero + anillo), en tokens.
    pub near: usize,
    /// Tokens por cabeza en el búfer de la capa (anillo + ranuras).
    pub ld: usize,
    pub slots: usize,
    pub nbmax: usize,
    pub kmax: usize,
    pub nblk_abs: usize,
    pub kv: DevBuf,       // anillo [nt][K|V][NKV][ld][D] bf16
    /// Caché caliente de V en int8 rotado [nt][NKV][hrows][D] y escalas [nt][NKV][hrows] f32.
    pub hot8_v: DevBuf,
    pub hsc_v: DevBuf,
    /// Caché caliente de K en int8 rotado para capas v4 [nt - nk8][NKV][hrows][D] y escalas [nt - nk8][NKV][hrows] f32.
    pub hot8_k: Option<DevBuf>,
    pub hsc_k: Option<DevBuf>,
    /// Caché caliente de K en bf16 sin rotar para capas K8 [nk8][NKV][hrows][D] bf16.
    pub hot16_k: Option<DevBuf>,
    /// Mapeo por capa del nivel `ti`: `Some(k8_i)` si es capa K8 (índice en `hot16_k` y `arena_klo`), `None` si es v4 (`k4_slot[ti]`).
    pub k8_slot: Vec<Option<usize>>,
    k4_slot: Vec<Option<usize>>,
    pub nk8: usize,
    pub nu_k8: usize,
    pub klo_tile: usize,
    pub hrows: usize,
    pub blk2slot: DevBuf, // [nt][NKV][nbmax] i32
    pub arena: HostBuf,   // [nblk_abs][nu] teselas
    pub kst: HostBuf,     // [grupos de 64][nu] estadísticas de K
    /// 4 bits bajos de K por canal para las capas K8 (`[nblk_abs][nu_k8][KLO_BYTES]`, RAM pinned zero-copy).
    pub arena_klo: Option<HostBuf>,
    pub req: HostBuf,
    pub resp: HostBuf,
    pub flags: HostBuf, // por capa: [32·ti] pedido, [32·ti + 16] respuesta (u32)
    pub req_stride: usize,
    pub resp_stride: usize,
    pub stats: Arc<TierStats>,
    worker: Option<Worker>,
}

fn mapped(gpu: &Gpu, bytes: usize) -> Result<HostBuf> {
    let mut b = gpu.alloc_host(bytes, HOST_PORTABLE | HOST_MAPPED)?;
    b.as_mut_slice::<u8>().fill(0);
    Ok(b)
}

impl Tier {
    #[allow(clippy::too_many_arguments)]
    pub fn new(gpu: &Gpu, nt: usize, dm: Dims, sink: usize, nmax: usize, kmax: usize, cfg: TierCfg, dca_l: usize, k8_flags: &[bool]) -> Result<Self> {
        let nqv = if dca_l > 0 { 3 } else { 1 };
        let (d, nq, nkv, g) = (dm.d, dm.nq, dm.nkv, dm.g);
        if !SUPPORTED_G.contains(&g) || nq != nkv * g {
            return Err(format!("nivel en RAM: G = {g} (NQ={nq}, NKV={nkv}) no soportado; soportados: {SUPPORTED_G:?}").into());
        }
        let tile = tile_bytes(d);
        let klo_tile = klo_bytes(d);
        let slots = cfg.hot_tokens.div_ceil(16);
        let near = sink + RING;
        let ld = near; // el búfer bf16 solo guarda el anillo; las ranuras calientes van aparte
        let hrows = slots * 16;
        let nbmax = nmax / 16;
        let nblk_abs = nmax.div_ceil(16);
        let nu = nkv * nt;
        let mut k8_slot = vec![None; nt];
        let mut k4_slot = vec![None; nt];
        let (mut nk8, mut nk4) = (0usize, 0usize);
        for ti in 0..nt {
            if k8_flags.get(ti).copied().unwrap_or(false) {
                k8_slot[ti] = Some(nk8);
                nk8 += 1;
            } else {
                k4_slot[ti] = Some(nk4);
                nk4 += 1;
            }
        }
        let nu_k8 = nk8 * nkv;
        let resp_part = (nq * (2 + d)).next_multiple_of(64);
        let req_stride = ((REQ_HDR + nqv * nq * d + nkv * kmax) * 4).next_multiple_of(256);
        let resp_stride = ((resp_part + 4 + 4 * nkv * cfg.promote_max) * 4).next_multiple_of(256);
        let arena_bytes = nblk_abs
            .checked_mul(nu)
            .and_then(|x| x.checked_mul(tile))
            .ok_or("desbordamiento al calcular bytes del arena")?;
        let arena = gpu
            .alloc_host(arena_bytes, HOST_PORTABLE | HOST_MAPPED)
            .map_err(|e| format!("arena en RAM de {:.2} GiB: {e}", arena_bytes as f64 / (1u64 << 30) as f64))?;
        let kst_bytes_all = (nblk_abs.div_ceil(KGRP / 16) + 1)
            .checked_mul(nu)
            .and_then(|x| x.checked_mul(kst_bytes(d)))
            .ok_or("desbordamiento al calcular bytes de kst")?;
        let kst = gpu
            .alloc_host(kst_bytes_all, HOST_PORTABLE | HOST_MAPPED)
            .map_err(|e| format!("estadísticas de K en RAM de {:.2} GiB: {e}", kst_bytes_all as f64 / (1u64 << 30) as f64))?;
        let arena_klo = if nk8 > 0 {
            let klo_all = nblk_abs
                .checked_mul(nu_k8)
                .and_then(|x| x.checked_mul(klo_tile))
                .ok_or("desbordamiento al calcular bytes de arena_klo")?;
            Some(gpu.alloc_host(klo_all, HOST_PORTABLE | HOST_MAPPED)
                .map_err(|e| format!("extensión K8 en RAM de {:.2} GiB: {e}", klo_all as f64 / (1u64 << 30) as f64))?)
        } else {
            None
        };
        let per = nkv * hrows;
        let hot8_k = if nk4 > 0 { Some(gpu.alloc(nk4 * per * d)?) } else { None };
        let hsc_k = if nk4 > 0 { Some(gpu.alloc(nk4 * per * 4)?) } else { None };
        let hot16_k = if nk8 > 0 { Some(gpu.alloc(nk8 * per * d * 2)?) } else { None };
        Ok(Self {
            kv: gpu.alloc(nt * 2 * nkv * ld * d * 2)?,
            hot8_v: gpu.alloc(nt * per * d)?,
            hsc_v: gpu.alloc(nt * per * 4)?,
            hot8_k,
            hsc_k,
            hot16_k,
            k8_slot,
            k4_slot,
            nk8,
            nu_k8,
            klo_tile,
            hrows,
            blk2slot: gpu.alloc(nt * nkv * nbmax * 4)?,
            arena,
            kst,
            arena_klo,
            req: mapped(gpu, nt * req_stride)?,
            resp: mapped(gpu, nt * resp_stride)?,
            flags: mapped(gpu, nt * 128)?,
            cfg,
            nt,
            nu,
            d,
            nq,
            nkv,
            g,
            tile,
            resp_part,
            nqv,
            dca_l,
            sink,
            near,
            ld,
            slots,
            nbmax,
            kmax,
            nblk_abs,
            req_stride,
            resp_stride,
            stats: Arc::new(TierStats::default()),
            worker: None,
        })
    }

    /// Bytes de VRAM propios del nivel (anillo + caché caliente + blk2slot).
    pub fn vram_bytes(&self) -> usize {
        self.kv.bytes
            + self.hot8_v.bytes
            + self.hsc_v.bytes
            + self.hot8_k.as_ref().map(|b| b.bytes).unwrap_or(0)
            + self.hsc_k.as_ref().map(|b| b.bytes).unwrap_or(0)
            + self.hot16_k.as_ref().map(|b| b.bytes).unwrap_or(0)
            + self.blk2slot.bytes
    }

    /// Bytes totales de RAM bloqueada (pinned) del nivel: arena + estadísticas K + extensión K8 + buzón.
    pub fn pinned_bytes(&self) -> usize {
        self.arena.bytes
            + self.kst.bytes
            + self.arena_klo.as_ref().map(|b| b.bytes).unwrap_or(0)
            + self.req.bytes
            + self.resp.bytes
            + self.flags.bytes
    }

    /// Punteros de la caché caliente de la capa `ti`: `(K, V, escalas K o 0 si K bf16 sin rotar, escalas V)`.
    pub fn hot_ptrs(&self, ti: usize) -> (u64, u64, u64, u64) {
        let per = self.nkv * self.hrows;
        let hv = self.hot8_v.at(ti * per * self.d);
        let hvs = self.hsc_v.at(ti * per * 4);
        if let Some(k8i) = self.k8_slot[ti] {
            let hk16 = self.hot16_k.as_ref().unwrap().at(k8i * per * self.d * 2);
            (hk16, hv, 0u64, hvs)
        } else {
            let k4i = self.k4_slot[ti].unwrap();
            let hk8 = self.hot8_k.as_ref().unwrap().at(k4i * per * self.d);
            let hks = self.hsc_k.as_ref().unwrap().at(k4i * per * 4);
            (hk8, hv, hks, hvs)
        }
    }

    /// Parámetros de la extensión K8 (`klo_dptr, nu_k8, u0_k8`) para la capa `ti`, o `(0, 0, 0)` si es v4.
    pub fn klo_args(&self, ti: usize) -> (u64, i32, i32) {
        match (self.k8_slot[ti], &self.arena_klo) {
            (Some(k8i), Some(buf)) => (buf.dptr, self.nu_k8 as i32, (k8i * self.nkv) as i32),
            _ => (0u64, 0i32, 0i32),
        }
    }

    /// (K, V) de la capa `ti` en VRAM; la cabeza g empieza en `g·ld` tokens.
    pub fn kv_ptrs(&self, ti: usize) -> (u64, u64) {
        let per = self.nkv * self.ld * self.d * 2;
        (self.kv.at(ti * 2 * per), self.kv.at(ti * 2 * per + per))
    }
    pub fn blk2slot_ptr(&self, ti: usize) -> u64 {
        self.blk2slot.at(ti * self.nkv * self.nbmax * 4)
    }
    pub fn req_dptr(&self, ti: usize) -> u64 {
        self.req.dptr + (ti * self.req_stride) as u64
    }
    pub fn resp_dptr(&self, ti: usize) -> u64 {
        self.resp.dptr + (ti * self.resp_stride) as u64
    }
    pub fn promo_dptr(&self, ti: usize) -> u64 {
        self.resp_dptr(ti) + (self.resp_part * 4) as u64
    }
    pub fn req_flag_dptr(&self, ti: usize) -> u64 {
        self.flags.dptr + (ti * 128) as u64
    }
    pub fn resp_flag_dptr(&self, ti: usize) -> u64 {
        self.flags.dptr + (ti * 128 + 64) as u64
    }

    /// Rellena el arena con int8 y escalas aleatorias (medidas sin prefill), en paralelo.
    pub fn fill_synthetic_arena(&mut self) {
        let tile = self.tile;
        let n = self.arena.bytes / tile;
        let base = self.arena.ptr as usize;
        let th = 8;
        std::thread::scope(|sc| {
            for w in 0..th {
                sc.spawn(move || {
                    let (s, e) = chunk(w, th, n, 1);
                    let mut x = 0x9e37_79b9u32 ^ (w as u32 * 7919 + 1);
                    for t in s..e {
                        let p = (base + t * tile) as *mut u8;
                        unsafe {
                            let words = p as *mut u32;
                            for i in 0..(tile - 32) / 4 {
                                x ^= x << 13;
                                x ^= x >> 17;
                                x ^= x << 5;
                                *words.add(i) = x;
                            }
                            let sc = p.add(tile - 32) as *mut u16;
                            for i in 0..16 {
                                *sc.add(i) = half::f16::from_f32(0.06 + (i as f32) * 1e-4).to_bits();
                            }
                        }
                    }
                });
            }
        });
        // estadísticas de K: mín −1, escala 2/15 (códigos aleatorios → valores en [−1, 1])
        let d = self.d;
        let (mn, es) = (half::f16::from_f32(-1.0).to_bits(), half::f16::from_f32(2.0 / 15.0).to_bits());
        for (i, v) in self.kst.as_mut_slice::<u16>().iter_mut().enumerate() {
            *v = if i % (2 * d) < d { mn } else { es };
        }
    }

    /// Arranca el hilo coordinador de la CPU con cachés LRU vacías (blk2slot debe estar a -1).
    pub fn start_worker(&mut self) {
        self.stop_worker();
        let stop = Arc::new(AtomicBool::new(false));
        let ctx = WorkerCtx {
            nt: self.nt,
            nu: self.nu,
            d: self.d,
            nq: self.nq,
            nkv: self.nkv,
            g: self.g,
            tile: self.tile,
            resp_part: self.resp_part,
            nqv: self.nqv,
            dca_l: self.dca_l,
            sink: self.sink,
            sinkb: self.sink / 16,
            slots: self.slots,
            nbmax: self.nbmax,
            kmax: self.kmax,
            promote_max: self.cfg.promote_max,
            threads: self.cfg.threads,
            arena: self.arena.ptr as usize,
            kst: self.kst.ptr as usize,
            arena_klo: self.arena_klo.as_ref().map(|b| b.ptr as usize).unwrap_or(0),
            nu_k8: self.nu_k8,
            klo_tile: self.klo_tile,
            k8_slot: self.k8_slot.clone(),
            req: self.req.ptr as usize,
            resp: self.resp.ptr as usize,
            flags: self.flags.ptr as usize,
            req_stride: self.req_stride,
            resp_stride: self.resp_stride,
            stats: self.stats.clone(),
            stop: stop.clone(),
        };
        // los contadores empiezan de cero con el hilo nuevo
        for a in [&self.stats.hits, &self.stats.misses, &self.stats.promoted, &self.stats.cpu_ns, &self.stats.layers, &self.stats.attend_ns, &self.stats.plan_ns] {
            a.store(0, Ordering::Relaxed);
        }
        let flags = self.flags.ptr as *mut u32;
        for i in 0..self.nt * 32 {
            unsafe { std::ptr::write_volatile(flags.add(i), 0) };
        }
        let handle = std::thread::Builder::new()
            .name("raycull-tier".into())
            .spawn(move || match (ctx.d, ctx.g) {
                (64, 4) => ctx.run::<64, 4>(),
                (64, 5) => ctx.run::<64, 5>(),
                (64, 6) => ctx.run::<64, 6>(),
                (64, 7) => ctx.run::<64, 7>(),
                (64, 8) => ctx.run::<64, 8>(),
                (128, 4) => ctx.run::<128, 4>(),
                (128, 5) => ctx.run::<128, 5>(),
                (128, 6) => ctx.run::<128, 6>(),
                (128, 7) => ctx.run::<128, 7>(),
                (128, 8) => ctx.run::<128, 8>(),
                (d, g) => panic!("nivel en RAM sin núcleo AVX2 para (head_dim={d}, G={g})"),
            })
            .expect("hilo del nivel en RAM");
        self.worker = Some(Worker { stop, handle: Some(handle) });
    }

    pub fn stop_worker(&mut self) {
        if let Some(mut w) = self.worker.take() {
            w.stop.store(true, Ordering::Release);
            if let Some(h) = w.handle.take() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for Tier {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

// ------------------------------------------------------------------------------------------- hilo de la CPU

struct WorkerCtx {
    nt: usize,
    nu: usize,
    d: usize,
    nq: usize,
    nkv: usize,
    g: usize,
    tile: usize,
    resp_part: usize,
    nqv: usize,
    dca_l: usize,
    sink: usize,
    sinkb: usize,
    slots: usize,
    nbmax: usize,
    kmax: usize,
    promote_max: usize,
    threads: usize,
    arena: usize,
    kst: usize,
    arena_klo: usize,
    nu_k8: usize,
    klo_tile: usize,
    k8_slot: Vec<Option<usize>>,
    req: usize,
    resp: usize,
    flags: usize,
    req_stride: usize,
    resp_stride: usize,
    stats: Arc<TierStats>,
    stop: Arc<AtomicBool>,
}

/// Estado online-softmax de las `G` consultas de una cabeza KV (sin normalizar).
#[repr(C, align(32))]
#[derive(Clone)]
pub struct PState<const D: usize, const G: usize = 7> {
    pub acc: [[f32; D]; G],
    pub m: [f32; G],
    pub l: [f32; G],
}

impl<const D: usize, const G: usize> PState<D, G> {
    pub fn new() -> Self {
        Self { acc: [[0.0; D]; G], m: [-1e30; G], l: [0.0; G] }
    }
}

impl<const D: usize, const G: usize> Default for PState<D, G> {
    fn default() -> Self {
        Self::new()
    }
}

struct SyncPtr<T>(*mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

impl WorkerCtx {
    fn wait_flag(&self, p: *const u32, pred: impl Fn(u32) -> bool) -> Option<u32> {
        let mut spins = 0u32;
        loop {
            let v = unsafe { std::ptr::read_volatile(p) };
            if pred(v) {
                return Some(v);
            }
            spins = spins.wrapping_add(1);
            if spins & 1023 == 0 && self.stop.load(Ordering::Acquire) {
                return None;
            }
            if spins < (1 << 20) {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    fn run<const D: usize, const G: usize>(self) {
        // hilo principal en el núcleo físico 0, coordinador en el 1, trabajadores en núcleos físicos 2.. y luego SMT
        let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        crate::pool::pin_current_thread(2.min(avail.saturating_sub(1)));
        let want = self.threads.max(1).min(avail);
        let mut cpus = Vec::with_capacity(want);
        for c in (4..avail).step_by(2) {
            if cpus.len() == want { break; }
            cpus.push(c);
        }
        for c in (5..avail).step_by(2) {
            if cpus.len() == want { break; }
            cpus.push(c);
        }
        for c in [3usize, 1, 0, 2] {
            if cpus.len() == want { break; }
            if c < avail && !cpus.contains(&c) {
                cpus.push(c);
            }
        }
        let mut pool = Pool::new(&cpus);
        let mut hot: Vec<HotCache> = (0..self.nu).map(|_| HotCache::new(self.slots, self.nbmax)).collect();
        let mut states: Vec<Vec<PState<D, G>>> = vec![vec![PState::new(); self.nkv]; pool.n];
        let mut items: Vec<(u8, u32)> = Vec::new();
        let mut plans: Vec<StepPlan> = (0..self.nkv).map(|_| StepPlan::default()).collect();
        let mut q: Vec<Vec<[[f32; D]; G]>> = vec![vec![[[0f32; D]; G]; self.nkv]; self.nqv];
        let flags = self.flags as *mut u32;
        let mut last = 0u32;
        loop {
            // la capa 0 del paso fija seq; el resto de capas del paso esperan ese mismo seq
            let Some(seq) = self.wait_flag(flags, |v| v != last && v != 0) else { return };
            last = seq;
            for ti in 0..self.nt {
                let rf = unsafe { flags.add(ti * 32) };
                if ti > 0 && self.wait_flag(rf, |v| v == seq).is_none() {
                    return;
                }
                fence(Ordering::Acquire);
                let t0 = Instant::now();
                self.layer::<D, G>(ti, &mut hot, &mut pool, &mut states, &mut items, &mut plans, &mut q);
                fence(Ordering::Release);
                unsafe { std::ptr::write_volatile(flags.add(ti * 32 + 16), seq) };
                self.stats.cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                self.stats.layers.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn layer<const D: usize, const G: usize>(&self, ti: usize, hot: &mut [HotCache], pool: &mut Pool, states: &mut [Vec<PState<D, G>>],
                                             items: &mut Vec<(u8, u32)>, plans: &mut [StepPlan], q: &mut [Vec<[[f32; D]; G]>]) {
        let (nq, nkv, tile) = (self.nq, self.nkv, self.tile);
        let tp = Instant::now();
        let reqf = (self.req + ti * self.req_stride) as *const f32;
        let reqi = reqf as *const i32;
        let k = unsafe { std::ptr::read_volatile(reqi) } as usize;
        let tq = unsafe { std::ptr::read_volatile(reqi.add(1)) } as usize;
        let nqv = self.nqv;
        // q[variante][cabeza KV]: con Dual Chunk Attention la variante depende de la región del bloque
        let sc = 1.0 / (D as f32).sqrt();
        for (v, qv) in q.iter_mut().enumerate() {
            for h in 0..nq {
                for d in 0..D {
                    qv[h / G][h % G][d] = unsafe { std::ptr::read_volatile(reqf.add(REQ_HDR + (v * nq + h) * D + d)) } * sc;
                }
            }
        }
        let respf = (self.resp + ti * self.resp_stride) as *mut f32;
        let promo = unsafe { respf.add(self.resp_part) } as *mut i32;
        items.clear();
        // planificación de las cabezas KV en paralelo (cachés independientes; cubre todas las cabezas aunque pool.n < nkv)
        {
            let hp = SyncPtr(hot.as_mut_ptr());
            let pp = SyncPtr(plans.as_mut_ptr());
            let (kmax, pmax, nth) = (self.kmax, self.promote_max, pool.n);
            let rq = reqi as usize;
            pool.run(&|w| {
                for g in (w..nkv).step_by(nth) {
                    let sel = unsafe { std::slice::from_raw_parts((rq as *const i32).add(REQ_HDR + nqv * nq * D + g * kmax) as *const u32, k) };
                    unsafe { (*hp.get().add(ti * nkv + g)).plan_into(sel, pmax, &mut *pp.get().add(g)) };
                }
            });
        }
        let mut np = 0usize;
        let (mut nh, mut nm) = (0u64, 0u64);
        for (g, plan) in plans.iter().enumerate() {
            nh += plan.hits.len() as u64;
            for &(b, s, old) in &plan.fetch {
                items.push((g as u8, b));
                let e = unsafe { promo.add(4 + 4 * np) };
                unsafe {
                    *e = g as i32;
                    *e.add(1) = b as i32;
                    *e.add(2) = s as i32;
                    *e.add(3) = if old == NIL { -1 } else { old as i32 };
                }
                np += 1;
            }
            for &b in &plan.cpu {
                items.push((g as u8, b));
            }
            nm += (plan.fetch.len() + plan.cpu.len()) as u64;
        }
        unsafe { *promo = np as i32 };
        self.stats.hits.fetch_add(nh, Ordering::Relaxed);
        self.stats.misses.fetch_add(nm, Ordering::Relaxed);
        self.stats.promoted.fetch_add(np as u64, Ordering::Relaxed);

        // atención sobre los fallos, repartida entre el pool
        let n = items.len();
        self.stats.plan_ns.fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let ta = Instant::now();
        if n > 0 {
            let st = SyncPtr(states.as_mut_ptr());
            let it = &items[..];
            let (arena, kst, nu, sinkb, nth) = (self.arena, self.kst, self.nu, self.sinkb, pool.n);
            let (arena_klo, nu_k8, klo_tile) = (self.arena_klo, self.nu_k8, self.klo_tile);
            let k8_u0 = self.k8_slot.get(ti).copied().flatten().map(|k8i| k8i * nkv);
            let kstb = kst_bytes(D);
            let (dca_l, sink) = (self.dca_l, self.sink);
            // variante de q del bloque: 0 mismo trozo, 1 trozo anterior, 2 anteriores
            let var = move |blk: u32| -> usize {
                if dca_l == 0 {
                    return 0;
                }
                let d = (tq / dca_l).saturating_sub((sink + 16 * blk as usize) / dca_l);
                d.min(2)
            };
            let qr = &*q;
            pool.run(&|w| {
                let s = unsafe { &mut *st.get().add(w) };
                for x in s.iter_mut() {
                    *x = PState::new();
                }
                let (a, b) = chunk(w, nth, n, 1);
                let tile_of = |i: usize| {
                    let (g, blk) = it[i];
                    (arena + ((sinkb + blk as usize) * nu + ti * nkv + g as usize) * tile) as *const u8
                };
                let kst_of = |i: usize| {
                    let (g, blk) = it[i];
                    (kst + (((sinkb + blk as usize) / 4) * nu + ti * nkv + g as usize) * kstb) as *const u8
                };
                let klo_of = |i: usize| -> *const u8 {
                    match k8_u0 {
                        Some(u0_k8) if arena_klo != 0 => {
                            let (g, blk) = it[i];
                            (arena_klo + ((sinkb + blk as usize) * nu_k8 + u0_k8 + g as usize) * klo_tile) as *const u8
                        }
                        _ => std::ptr::null(),
                    }
                };
                for i in a..b {
                    if i + 2 < b {
                        unsafe {
                            prefetch_tile(tile_of(i + 2), tile);
                            prefetch_tile(kst_of(i + 2), kstb);
                            let kp = klo_of(i + 2);
                            if !kp.is_null() {
                                prefetch_tile(kp, klo_tile);
                            }
                        }
                    }
                    let (g, blk) = (it[i].0 as usize, it[i].1);
                    unsafe { attend_block_klo(&qr[var(blk)][g], tile_of(i), kst_of(i), klo_of(i), &mut s[g]) };
                }
            });
        }
        self.stats.attend_ns.fetch_add(ta.elapsed().as_nanos() as u64, Ordering::Relaxed);
        for g in 0..nkv {
            for j in 0..G {
                let mut m = -1e30f32;
                if n > 0 {
                    for s in states.iter() {
                        if s[g].l[j] > 0.0 {
                            m = m.max(s[g].m[j]);
                        }
                    }
                }
                let mut l = 0f32;
                let mut acc = [0f32; D];
                if n > 0 {
                    for s in states.iter() {
                        if s[g].l[j] > 0.0 {
                            let e = (s[g].m[j] - m).exp();
                            l += s[g].l[j] * e;
                            for d in 0..D {
                                acc[d] += s[g].acc[j][d] * e;
                            }
                        }
                    }
                }
                let h = g * G + j;
                // acc está en el espacio rotado (V rotado): una sola des-rotación por cabeza
                tq_unrotate(ti * nkv + g, &mut acc);
                unsafe {
                    let o = respf.add(h * (2 + D));
                    *o = m;
                    *o.add(1) = l;
                    std::ptr::copy_nonoverlapping(acc.as_ptr(), o.add(2), D);
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------- AVX2

use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hmax(v: __m256) -> f32 {
    let s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_max_ss(s, _mm_shuffle_ps::<1>(s, s));
    _mm_cvtss_f32(s)
}

/// exp(x) vectorial (Cephes, error relativo ~1e-7).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp256(x: __m256) -> __m256 {
    let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0)), _mm256_set1_ps(-87.0));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
    let mut p = _mm256_set1_ps(1.987_569_1e-4);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.398_199_9e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_452e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_579_6e-2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_5e-1));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.000_000_1e-1));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0)));
    let e = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)));
    _mm256_mul_ps(p, _mm256_castsi256_ps(e))
}

#[repr(C, align(32))]
struct Rows<const D: usize>([[f32; D]; 16]);

/// Pide a la caché las líneas de una tesela (el acceso a teselas es aleatorio: sin esto cada una paga la
/// latencia de DRAM).
#[inline]
unsafe fn prefetch_tile(p: *const u8, tile: usize) {
    let mut o = 0;
    while o < tile {
        _mm_prefetch::<_MM_HINT_T0>(p.add(o) as *const i8);
        o += 64;
    }
}

/// Descomprime una fila de la tesela v3 (D códigos de 3 bits) a `out` × escala: 8 códigos por 3 bytes,
/// desplazados con srlv y traducidos con permutevar sobre los 8 niveles en un registro.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_row<const D: usize>(p: *const u8, scale: f32, out: *mut f32) {
    let lv = _mm256_loadu_ps(TQ_LEVELS.as_ptr());
    let sh = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    let m7 = _mm256_set1_epi32(7);
    let sv = _mm256_set1_ps(scale);
    for g in 0..D / 8 {
        let w = (p.add(3 * g) as *const u32).read_unaligned() & 0x00ff_ffff;
        let idx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w as i32), sh), m7);
        _mm256_storeu_ps(out.add(8 * g), _mm256_mul_ps(_mm256_permutevar8x32_ps(lv, idx), sv));
    }
}

/// Actualiza el estado de las `G` consultas `q` con un bloque de 16 tokens del arena (tesela v4). `q` debe venir
/// escalada por 1/√D (sin rotar: K está sin rotar); el acumulador queda en el espacio rotado de V (se des-rota una
/// vez al final con `tq_unrotate`). Con K int4 por canal, q·k = Σ_c (q_c·esc_c)·código_c + q·mín.
///
/// # Safety
/// `tile` debe apuntar a una tesela válida de `tile_bytes(D)` bytes y `kst` a las estadísticas de su grupo
/// (`kst_bytes(D)` bytes); requiere AVX2 + FMA + F16C. D múltiplo de 8, ≤ 128.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn attend_block<const D: usize, const G: usize>(q: &[[f32; D]; G], tile: *const u8, kst: *const u8, st: &mut PState<D, G>) {
    attend_block_klo(q, tile, kst, std::ptr::null(), st);
}

/// Variante de `attend_block` con soporte opcional de K en int8 por canal (`klo`: 4 bits bajos de K, o nulo para v4).
///
/// # Safety
/// Mismos requisitos que `attend_block`; si `klo` no es nulo, debe apuntar a `klo_bytes(D)` bytes válidos.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn attend_block_klo<const D: usize, const G: usize>(q: &[[f32; D]; G], tile: *const u8, kst: *const u8, klo: *const u8, st: &mut PState<D, G>) {
    let (kb4, qb3) = (D / 2, 3 * D / 8);
    let v = tile.add(16 * kb4);
    // escalas de V y estadísticas de K, f16 → f32
    let sch = tile.add(16 * kb4 + 16 * qb3) as *const __m128i;
    let mut scv = [0f32; 16];
    for i in 0..2 {
        _mm256_storeu_ps(scv.as_mut_ptr().add(8 * i), _mm256_cvtph_ps(_mm_loadu_si128(sch.add(i))));
    }
    let ksh = kst as *const __m128i;
    let mut qs = [[0f32; D]; G];
    let mut bias = [0f32; G];
    for c in 0..D / 8 {
        let lo = _mm256_cvtph_ps(_mm_loadu_si128(ksh.add(c)));
        let es = _mm256_cvtph_ps(_mm_loadu_si128(ksh.add(D / 8 + c)));
        for j in 0..G {
            let qj = _mm256_loadu_ps(q[j].as_ptr().add(8 * c));
            _mm256_storeu_ps(qs[j].as_mut_ptr().add(8 * c), _mm256_mul_ps(qj, es));
            bias[j] += hsum(_mm256_mul_ps(qj, lo));
        }
    }
    let mut kf = Rows([[0f32; D]; 16]);
    let mut vf = Rows([[0f32; D]; 16]);
    let sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let m15 = _mm256_set1_epi32(15);
    if klo.is_null() {
        for t in 0..16 {
            for c in 0..D / 8 {
                let w = (tile.add(t * kb4 + 4 * c) as *const u32).read_unaligned();
                let idx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w as i32), sh), m15);
                _mm256_store_ps(kf.0[t].as_mut_ptr().add(8 * c), _mm256_cvtepi32_ps(idx));
            }
            decode_row::<D>(v.add(t * qb3), scv[t], vf.0[t].as_mut_ptr());
        }
    } else {
        for t in 0..16 {
            for c in 0..D / 8 {
                let wh = (tile.add(t * kb4 + 4 * c) as *const u32).read_unaligned();
                let wl = (klo.add(t * kb4 + 4 * c) as *const u32).read_unaligned();
                let hi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(wh as i32), sh), m15);
                let lo = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(wl as i32), sh), m15);
                let idx = _mm256_or_si256(_mm256_slli_epi32::<4>(hi), lo);
                _mm256_store_ps(kf.0[t].as_mut_ptr().add(8 * c), _mm256_cvtepi32_ps(idx));
            }
            decode_row::<D>(v.add(t * qb3), scv[t], vf.0[t].as_mut_ptr());
        }
    }
    let q = &qs;
    // puntuaciones q_j·k_t = sesgo_j + (q_j ∘ esc)·códigos_t
    let mut s = [[0f32; 16]; G];
    for t in 0..16 {
        let kr = kf.0[t].as_ptr();
        for j in 0..G {
            let qj = q[j].as_ptr();
            let mut a = _mm256_mul_ps(_mm256_loadu_ps(qj), _mm256_load_ps(kr));
            for c in 1..D / 8 {
                a = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(8 * c)), _mm256_load_ps(kr.add(8 * c)), a);
            }
            s[j][t] = hsum(a) + bias[j];
        }
    }
    for j in 0..G {
        let s0 = _mm256_loadu_ps(s[j].as_ptr());
        let s1 = _mm256_loadu_ps(s[j].as_ptr().add(8));
        let mb = hmax(_mm256_max_ps(s0, s1));
        let mn = st.m[j].max(mb);
        let cf = (st.m[j] - mn).exp();
        let mnv = _mm256_set1_ps(mn);
        let p0 = exp256(_mm256_sub_ps(s0, mnv));
        let p1 = exp256(_mm256_sub_ps(s1, mnv));
        let mut p = [0f32; 16];
        _mm256_storeu_ps(p.as_mut_ptr(), p0);
        _mm256_storeu_ps(p.as_mut_ptr().add(8), p1);
        st.l[j] = st.l[j] * cf + hsum(_mm256_add_ps(p0, p1));
        st.m[j] = mn;
        let cfv = _mm256_set1_ps(cf);
        let ap = st.acc[j].as_mut_ptr();
        // D/8 acumuladores de 8 (hasta 16 registros con D = 128)
        let mut acc = [_mm256_setzero_ps(); 16];
        let na = D / 8;
        for (c, a) in acc.iter_mut().enumerate().take(na) {
            *a = _mm256_mul_ps(_mm256_loadu_ps(ap.add(c * 8)), cfv);
        }
        for (t, &pt) in p.iter().enumerate() {
            let pv = _mm256_set1_ps(pt);
            for (c, a) in acc.iter_mut().enumerate().take(na) {
                *a = _mm256_fmadd_ps(pv, _mm256_load_ps(vf.0[t].as_ptr().add(c * 8)), *a);
            }
        }
        for (c, a) in acc.iter().enumerate().take(na) {
            _mm256_storeu_ps(ap.add(c * 8), *a);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Codifica V como arena_put_v en la GPU (rotación + 3 bits + escala RMS en f16).
    fn encode(u: usize, x: &[f32], out: &mut [u8]) -> f32 {
        let mut y = x.to_vec();
        tq_rotate(u, &mut y);
        let d = y.len();
        let sc = half::f16::from_f32(((y.iter().map(|v| v * v).sum::<f32>() / d as f32).sqrt()).max(1e-8)).to_f32();
        let th = [-1.7479f32, -1.0500, -0.5005, 0.0, 0.5005, 1.0500, 1.7479];
        let codes: Vec<u32> = y.iter().map(|v| th.iter().filter(|&&t| v / sc > t).count() as u32).collect();
        for g in 0..d / 8 {
            let w: u32 = (0..8).map(|j| codes[8 * g + j] << (3 * j)).sum();
            out[3 * g..3 * g + 3].copy_from_slice(&w.to_le_bytes()[..3]);
        }
        sc
    }

    /// Codifica K de un grupo de 64 tokens como kgroup_put en la GPU (int4 por canal, mín/esc en f16). Escribe los
    /// códigos en las 4 teselas y las estadísticas en `st`; devuelve las claves reconstruidas.
    fn encode_kgroup<const D: usize>(keys: &[Vec<f32>], tiles: &mut [u8], tile: usize, st: &mut [u8]) -> Vec<Vec<f32>> {
        let f16 = |x: f32| half::f16::from_f32(x);
        let mut rec = vec![vec![0f32; D]; KGRP];
        for c in 0..D {
            let lo = keys.iter().map(|k| k[c]).fold(f32::INFINITY, f32::min);
            let hi = keys.iter().map(|k| k[c]).fold(f32::NEG_INFINITY, f32::max);
            let (lo_h, sc_h) = (f16(lo), f16(((hi - f16(lo).to_f32()).max(1e-6)) / 15.0));
            st[2 * c..2 * c + 2].copy_from_slice(&lo_h.to_le_bytes());
            st[2 * (D + c)..2 * (D + c) + 2].copy_from_slice(&sc_h.to_le_bytes());
            let (lo_f, sc_f) = (lo_h.to_f32(), sc_h.to_f32().max(1e-8));
            for (r, k) in keys.iter().enumerate() {
                let code = ((k[c] - lo_f) / sc_f).round().clamp(0.0, 15.0) as u8;
                let b = &mut tiles[(r / 16) * tile + (r % 16) * (D / 2) + c / 2];
                *b |= code << (4 * (c & 1));
                rec[r][c] = lo_f + code as f32 * sc_f;
            }
        }
        rec
    }

    fn check<const D: usize, const G: usize>() {
        let tile = tile_bytes(D);
        let qb3 = 3 * D / 8;
        let u = 5;
        let mut x = 7u32;
        let mut r = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % 2000) as f32 / 1000.0 - 1.0
        };
        let nblk = KGRP / 16;
        let mut tiles = vec![0u8; nblk * tile];
        let mut st = vec![0u8; kst_bytes(D)];
        // K con canales de magnitud muy distinta (como las capas 0 y 27 de Qwen) y un desplazamiento por canal
        let raw_k: Vec<Vec<f32>> = (0..KGRP)
            .map(|_| (0..D).map(|i| r() * if i % 7 == 0 { 3.0 } else { 1.0 } + if i % 13 == 0 { 20.0 } else { 0.0 }).collect())
            .collect();
        let keys = encode_kgroup::<D>(&raw_k, &mut tiles, tile, &mut st);
        let mut vals = Vec::new();
        let mut errs = (0f32, 0f32);
        for t in 0..KGRP {
            let p = &mut tiles[(t / 16) * tile..(t / 16 + 1) * tile];
            let tt = t % 16;
            let vec: Vec<f32> = (0..D).map(|i| r() * if i % 7 == 0 { 3.0 } else { 1.0 }).collect();
            let off = 16 * (D / 2) + tt * qb3;
            let sc = encode(u, &vec, &mut p[off..off + qb3]);
            let so = 16 * (D / 2) + 16 * qb3 + 2 * tt;
            p[so..so + 2].copy_from_slice(&half::f16::from_f32(sc).to_le_bytes());
            let mut y: Vec<f32> = (0..D)
                .map(|i| {
                    let g = i / 8;
                    let w = u32::from_le_bytes([p[off + 3 * g], p[off + 3 * g + 1], p[off + 3 * g + 2], 0]);
                    TQ_LEVELS[((w >> (3 * (i % 8))) & 7) as usize] * sc
                })
                .collect();
            tq_unrotate(u, &mut y);
            errs.0 += vec.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum::<f32>();
            errs.1 += vec.iter().map(|a| a * a).sum::<f32>();
            vals.push(y);
        }
        // error de reconstrucción de V a 3 bits tras la rotación (~0,18) y de K int4 por canal (pequeño)
        assert!((errs.0 / errs.1).sqrt() < 0.2, "error relativo de V {}", (errs.0 / errs.1).sqrt());
        let ek: f32 = raw_k.iter().zip(&keys).map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>()).sum();
        let nk: f32 = raw_k.iter().map(|a| a.iter().map(|x| x * x).sum::<f32>()).sum();
        assert!((ek / nk).sqrt() < 0.05, "error relativo de K {}", (ek / nk).sqrt());
        let mut q = [[0f32; D]; G];
        for qj in q.iter_mut() {
            for v in qj.iter_mut() {
                *v = r() * 0.5 * (64.0 / D as f32).sqrt();
            }
        }
        let mut stt = PState::<D, G>::new();
        for t in 0..nblk {
            unsafe { attend_block(&q, tiles[t * tile..].as_ptr(), st.as_ptr(), &mut stt) };
        }
        for j in 0..G {
            let sc: Vec<f32> = keys.iter().map(|k| (0..D).map(|d| q[j][d] * k[d]).sum::<f32>()).collect();
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let w: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
            let l: f32 = w.iter().sum();
            let o: Vec<f32> = (0..D).map(|d| vals.iter().zip(&w).map(|(v, wi)| v[d] * wi).sum::<f32>() / l).collect();
            assert!((stt.m[j] - m).abs() < 1e-3 * (1.0 + m.abs()), "m {} vs {}", stt.m[j], m);
            assert!((stt.l[j] - l).abs() / l < 1e-3);
            let mut got: Vec<f32> = stt.acc[j].iter().map(|a| a / stt.l[j]).collect();
            tq_unrotate(u, &mut got);
            for d in 0..D {
                assert!((got[d] - o[d]).abs() < 2e-3 * (1.0 + o[d].abs()), "o[{d}] {} vs {}", got[d], o[d]);
            }
        }
    }

    #[test]
    fn avx2_block_matches_scalar() {
        check::<64, 7>();
        check::<128, 4>();
        check::<128, 5>();
        check::<128, 6>();
        check::<128, 7>();
        check::<128, 8>();
    }

    #[test]
    fn addressing_2m_exceeds_4gib_without_overflow() {
        // 2M tokens (2,097,152) en Qwen2.5-7B (112 unidades), Llama-3.1-8B (256) y Qwen2.5-14B (384)
        let n_2m = 2_097_152usize;
        let last_ab = n_2m / 16 - 1; // 131,071
        let last_grp = n_2m / KGRP - 1; // 32,767
        for nu in [112usize, 256, 384] {
            let off_tile = arena_tile_offset(last_ab, nu, nu - 1, 128);
            let expected_tile = ((last_ab as u128) * (nu as u128) + (nu as u128 - 1)) * (tile_bytes(128) as u128);
            assert_eq!(off_tile as u128, expected_tile);
            assert!(off_tile > (u32::MAX as usize), "el desplazamiento 2M debe superar 4 GiB");

            let off_kst = kst_group_offset(last_grp, nu, nu - 1, 128);
            let expected_kst = ((last_grp as u128) * (nu as u128) + (nu as u128 - 1)) * (kst_bytes(128) as u128);
            assert_eq!(off_kst as u128, expected_kst);
        }
        // Extensión K8 en 9 capas de 8 KV (nu_k8 = 72) a 2M supera también 4 GiB
        let off_klo = klo_tile_offset(last_ab, 72, 71, 128);
        let expected_klo = ((last_ab as u128) * 72 + 71) * (klo_bytes(128) as u128);
        assert_eq!(off_klo as u128, expected_klo);
        assert!(off_klo > (u32::MAX as usize));
    }

    #[test]
    fn rotation_is_orthogonal() {
        let mut x: Vec<f32> = (0..128).map(|i| (i as f32 * 0.37).sin()).collect();
        let y0 = x.clone();
        let n0: f32 = x.iter().map(|v| v * v).sum();
        tq_rotate(3, &mut x);
        let n1: f32 = x.iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() < 1e-3);
        tq_unrotate(3, &mut x);
        for (a, b) in x.iter().zip(&y0) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn worker_layer_plans_all_heads_when_threads_lt_nkv() {
        // Verifica WorkerCtx::layer con threads = 1 y 2 < nkv = 4 en 2 capas consecutivas:
        // ninguna cabeza KV queda sin planificar ni reutiliza planes obsoletos de la capa previa.
        const D: usize = 128;
        const G: usize = 7;
        let (nt, nkv, nq) = (2usize, 4usize, 4 * G);
        let nu = nt * nkv;
        let tile = tile_bytes(D);
        let kstb = kst_bytes(D);
        let (sink, slots, nbmax, kmax, promote_max) = (64usize, 4usize, 32usize, 6usize, 2usize);
        let sinkb = sink / 16;
        let nblk_abs = sinkb + nbmax;
        let nqv = 1usize;
        let resp_part = (nq * (2 + D)).next_multiple_of(64);
        let req_stride = ((REQ_HDR + nqv * nq * D + nkv * kmax) * 4).next_multiple_of(256);
        let resp_stride = ((resp_part + 4 + 4 * nkv * promote_max) * 4).next_multiple_of(256);

        let mut arena = vec![0u8; nblk_abs * nu * tile];
        let mut kst = vec![0u8; (nblk_abs.div_ceil(4) + 1) * nu * kstb];
        let mut req = vec![0u8; nt * req_stride];
        let mut resp = vec![0u8; nt * resp_stride];
        let flags = vec![0u8; nt * 128];

        // Rellena 2 grupos completos (bloques lejanos 0..8 -> bloques absolutos 4..12) para todas las unidades.
        let mut x = 19u32;
        let mut rng = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % 2000) as f32 / 1000.0 - 1.0
        };
        let mut rec_k = vec![vec![vec![0f32; D]; 8 * 16]; nu];
        let mut rec_v = vec![vec![vec![0f32; D]; 8 * 16]; nu];
        for u in 0..nu {
            for grp in 0..2 {
                let raw_k: Vec<Vec<f32>> = (0..KGRP).map(|_| (0..D).map(|_| rng()).collect()).collect();
                let mut gtiles = vec![0u8; 4 * tile];
                let mut gst = vec![0u8; kstb];
                let rk = encode_kgroup::<D>(&raw_k, &mut gtiles, tile, &mut gst);
                let ab_base = sinkb + grp * 4;
                let g_abs = ab_base / 4;
                kst[(g_abs * nu + u) * kstb..(g_abs * nu + u + 1) * kstb].copy_from_slice(&gst);
                for b in 0..4 {
                    let ab = ab_base + b;
                    let td = &mut arena[(ab * nu + u) * tile..(ab * nu + u + 1) * tile];
                    td[..16 * (D / 2)].copy_from_slice(&gtiles[b * tile..b * tile + 16 * (D / 2)]);
                    for tt in 0..16 {
                        let tok = grp * KGRP + b * 16 + tt;
                        rec_k[u][tok] = rk[b * 16 + tt].clone();
                        let v_orig: Vec<f32> = (0..D).map(|_| rng()).collect();
                        let qb3 = 3 * D / 8;
                        let off = 16 * (D / 2) + tt * qb3;
                        let sc = encode(u, &v_orig, &mut td[off..off + qb3]);
                        let so = 16 * (D / 2) + 16 * qb3 + 2 * tt;
                        td[so..so + 2].copy_from_slice(&half::f16::from_f32(sc).to_le_bytes());
                        let mut y: Vec<f32> = (0..D)
                            .map(|i| {
                                let g8 = i / 8;
                                let w = u32::from_le_bytes([td[off + 3 * g8], td[off + 3 * g8 + 1], td[off + 3 * g8 + 2], 0]);
                                TQ_LEVELS[((w >> (3 * (i % 8))) & 7) as usize] * sc
                            })
                            .collect();
                        tq_unrotate(u, &mut y);
                        rec_v[u][tok] = y;
                    }
                }
            }
        }

        // Selecciones distintas por capa y cabeza KV (k = 3 bloques por cabeza)
        let sels: [[[u32; 3]; 4]; 2] = [
            [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]],
            [[4, 5, 6], [5, 6, 7], [0, 6, 7], [1, 5, 7]],
        ];
        let mut q_raw = vec![vec![0f32; nq * D]; nt];
        for ti in 0..nt {
            for v in q_raw[ti].iter_mut() {
                *v = rng();
            }
            let base = unsafe { req.as_mut_ptr().add(ti * req_stride) };
            let reqi = base as *mut i32;
            let reqf = base as *mut f32;
            unsafe {
                *reqi = 3; // k
                *reqi.add(1) = 255; // tq
                *reqi.add(2) = 1; // nqv
                std::ptr::copy_nonoverlapping(q_raw[ti].as_ptr(), reqf.add(REQ_HDR), nq * D);
                for g in 0..nkv {
                    for (j, &b) in sels[ti][g].iter().enumerate() {
                        *reqi.add(REQ_HDR + nq * D + g * kmax + j) = b as i32;
                    }
                }
            }
        }

        for nth in [1usize, 2usize] {
            let ctx = WorkerCtx {
                nt, nu, d: D, nq, nkv, g: G, tile, resp_part, nqv, dca_l: 0, sink, sinkb, slots, nbmax, kmax, promote_max,
                threads: nth,
                arena: arena.as_ptr() as usize,
                kst: kst.as_ptr() as usize,
                arena_klo: 0,
                nu_k8: 0,
                klo_tile: klo_bytes(D),
                k8_slot: vec![None; nt],
                req: req.as_ptr() as usize,
                resp: resp.as_mut_ptr() as usize,
                flags: flags.as_ptr() as usize,
                req_stride, resp_stride,
                stats: Arc::new(TierStats::default()),
                stop: Arc::new(AtomicBool::new(false)),
            };
            let cpus: Vec<usize> = (0..nth).collect();
            let mut pool = Pool::new(&cpus);
            let mut hot: Vec<HotCache> = (0..nu).map(|_| HotCache::new(slots, nbmax)).collect();
            let mut states: Vec<Vec<PState<D, G>>> = vec![vec![PState::new(); nkv]; pool.n];
            let mut items: Vec<(u8, u32)> = Vec::new();
            let mut plans: Vec<StepPlan> = (0..nkv).map(|_| StepPlan::default()).collect();
            let mut qbuf = vec![vec![[[0f32; D]; G]; nkv]; nqv];

            for ti in 0..nt {
                ctx.layer::<D, G>(ti, &mut hot, &mut pool, &mut states, &mut items, &mut plans, &mut qbuf);
                // Todas las cabezas KV (incluidas g >= nth) deben haberse planificado con la selección de esta capa
                for g in 0..nkv {
                    let got_all: Vec<u32> = plans[g].fetch.iter().map(|x| x.0).chain(plans[g].cpu.iter().copied()).collect();
                    assert_eq!(got_all, sels[ti][g], "nth={nth} ti={ti} g={g}: selección incorrecta/obsoleta");
                    assert_eq!(plans[g].fetch.len(), promote_max);
                    assert_eq!(plans[g].cpu.len(), 3 - promote_max);
                }
                // Verifica la salida numérica (m, l, acc/l) de las 28 cabezas Q frente a referencia f64
                let respf = unsafe { resp.as_ptr().add(ti * resp_stride) as *const f32 };
                let promo = unsafe { respf.add(resp_part) as *const i32 };
                assert_eq!(unsafe { *promo } as usize, nkv * promote_max);
                let sc = 1.0 / (D as f64).sqrt();
                for g in 0..nkv {
                    let u = ti * nkv + g;
                    for j in 0..G {
                        let h = g * G + j;
                        let qh: Vec<f64> = (0..D).map(|d| q_raw[ti][h * D + d] as f64 * sc).collect();
                        let mut scores = Vec::new();
                        let mut vs = Vec::new();
                        for &b in &sels[ti][g] {
                            for tt in 0..16 {
                                let tok = b as usize * 16 + tt;
                                scores.push((0..D).map(|d| qh[d] * rec_k[u][tok][d] as f64).sum::<f64>());
                                vs.push(&rec_v[u][tok]);
                            }
                        }
                        let m_ref = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let ws: Vec<f64> = scores.iter().map(|s| (s - m_ref).exp()).collect();
                        let l_ref: f64 = ws.iter().sum();
                        let o_ref: Vec<f64> = (0..D)
                            .map(|d| vs.iter().zip(&ws).map(|(v, w)| v[d] as f64 * w).sum::<f64>() / l_ref)
                            .collect();
                        let o_ptr = unsafe { respf.add(h * (2 + D)) };
                        let (m_got, l_got) = unsafe { (*o_ptr, *o_ptr.add(1)) };
                        assert!((m_got as f64 - m_ref).abs() < 2e-3 * (1.0 + m_ref.abs()), "m {m_got} vs {m_ref}");
                        assert!((l_got as f64 - l_ref).abs() / l_ref < 2e-3, "l {l_got} vs {l_ref}");
                        for d in 0..D {
                            let got = unsafe { *o_ptr.add(2 + d) } as f64 / l_got as f64;
                            assert!((got - o_ref[d]).abs() < 3e-3 * (1.0 + o_ref[d].abs()), "nth={nth} ti={ti} h={h} d={d}: {got} vs {}", o_ref[d]);
                        }
                    }
                }
            }
        }
    }
}
