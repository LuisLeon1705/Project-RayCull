//! KV de dos niveles para las capas Memory (hito E5).
//!
//! Por capa con dos niveles (`ti`) y cabeza KV `g` (unidad `u = 2·ti + g`):
//! - **VRAM**: anillo (sumidero 64 + `RING` posiciones, cubre la ventana local) y `slots` ranuras de 16
//!   tokens de caché caliente, en bf16; `blk2slot[u][bloque]` dice qué bloques lejanos están en VRAM.
//! - **RAM**: arena int8 con todas las posiciones (tesela de B4: K|V int8 + escalas por token), en memoria
//!   host bloqueada y mapeada: la GPU escribe ahí cada token nuevo (zero-copy) y lee los bloques que promueve.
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
/// Tesela (bloque de 16 tokens, una unidad): Kᵀ[D][16] int8 | V[16][D/2] int4 con signo | escK[16] f16 | escV[16] f16.
/// Bytes de una tesela para head_dim `d`.
pub const fn tile_bytes(d: usize) -> usize {
    24 * d + 64
}
/// Cabecera del pedido (floats) antes de q.
pub const REQ_HDR: usize = 16;
/// Consultas por cabeza KV (los kernels de atención asumen G = 7).
const G: usize = 7;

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
    pub kv: DevBuf,       // [nt][K|V][NKV][ld][D] bf16
    pub blk2slot: DevBuf, // [nt][NKV][nbmax] i32
    pub arena: HostBuf,   // [nblk_abs][nu] teselas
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
    pub fn new(gpu: &Gpu, nt: usize, dm: Dims, sink: usize, nmax: usize, kmax: usize, cfg: TierCfg, dca_l: usize) -> Result<Self> {
        let nqv = if dca_l > 0 { 3 } else { 1 };
        let (d, nq, nkv) = (dm.d, dm.nq, dm.nkv);
        assert_eq!(dm.g, G);
        let tile = tile_bytes(d);
        let slots = cfg.hot_tokens.div_ceil(16);
        let near = sink + RING;
        let ld = near + slots * 16;
        let nbmax = nmax / 16;
        let nblk_abs = nmax.div_ceil(16);
        let nu = nkv * nt;
        let resp_part = (nq * (2 + d)).next_multiple_of(64);
        let req_stride = ((REQ_HDR + nqv * nq * d + nkv * kmax) * 4).next_multiple_of(256);
        let resp_stride = ((resp_part + 4 + 4 * nkv * cfg.promote_max) * 4).next_multiple_of(256);
        let arena_bytes = nblk_abs * nu * tile;
        let arena = gpu
            .alloc_host(arena_bytes, HOST_PORTABLE | HOST_MAPPED)
            .map_err(|e| format!("arena en RAM de {:.2} GiB: {e}", arena_bytes as f64 / (1u64 << 30) as f64))?;
        Ok(Self {
            kv: gpu.alloc(nt * 2 * nkv * ld * d * 2)?,
            blk2slot: gpu.alloc(nt * nkv * nbmax * 4)?,
            arena,
            req: mapped(gpu, nt * req_stride)?,
            resp: mapped(gpu, nt * resp_stride)?,
            flags: mapped(gpu, nt * 128)?,
            cfg,
            nt,
            nu,
            d,
            nq,
            nkv,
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
        self.kv.bytes + self.blk2slot.bytes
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
                            for i in 0..(tile - 64) / 4 {
                                x ^= x << 13;
                                x ^= x >> 17;
                                x ^= x << 5;
                                *words.add(i) = x;
                            }
                            let sc = p.add(tile - 64) as *mut u16;
                            for i in 0..32 {
                                *sc.add(i) = half::f16::from_f32(if i < 16 { 0.004 } else { 0.06 } + (i as f32) * 1e-4).to_bits();
                            }
                        }
                    }
                });
            }
        });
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
            .spawn(move || match ctx.d {
                64 => ctx.run::<64>(),
                128 => ctx.run::<128>(),
                d => panic!("nivel en RAM sin núcleo AVX2 para head_dim {d}"),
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
    req: usize,
    resp: usize,
    flags: usize,
    req_stride: usize,
    resp_stride: usize,
    stats: Arc<TierStats>,
    stop: Arc<AtomicBool>,
}

/// Estado online-softmax de las 7 consultas de una cabeza KV (sin normalizar).
#[repr(C, align(32))]
#[derive(Clone)]
pub struct PState<const D: usize> {
    pub acc: [[f32; D]; G],
    pub m: [f32; G],
    pub l: [f32; G],
}

impl<const D: usize> PState<D> {
    pub fn new() -> Self {
        Self { acc: [[0.0; D]; G], m: [-1e30; G], l: [0.0; G] }
    }
}

impl<const D: usize> Default for PState<D> {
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

    fn run<const D: usize>(self) {
        // hilo principal en el núcleo físico 0, coordinador en el 1, un trabajador por núcleo 2..7
        crate::pool::pin_current_thread(2);
        let cpus: Vec<usize> = (0..self.threads).map(|i| 4 + 2 * i).filter(|&c| c < 16).collect();
        let pool = Pool::new(&cpus);
        let mut hot: Vec<HotCache> = (0..self.nu).map(|_| HotCache::new(self.slots, self.nbmax)).collect();
        let mut states: Vec<Vec<PState<D>>> = vec![vec![PState::new(); self.nkv]; pool.n];
        let mut items: Vec<(u8, u32)> = Vec::new();
        let mut plans: Vec<StepPlan> = (0..self.nkv).map(|_| StepPlan::default()).collect();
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
                self.layer::<D>(ti, &mut hot, &pool, &mut states, &mut items, &mut plans);
                fence(Ordering::Release);
                unsafe { std::ptr::write_volatile(flags.add(ti * 32 + 16), seq) };
                self.stats.cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                self.stats.layers.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn layer<const D: usize>(&self, ti: usize, hot: &mut [HotCache], pool: &Pool, states: &mut [Vec<PState<D>>],
                             items: &mut Vec<(u8, u32)>, plans: &mut [StepPlan]) {
        let (nq, nkv, tile) = (self.nq, self.nkv, self.tile);
        let tp = Instant::now();
        let reqf = (self.req + ti * self.req_stride) as *const f32;
        let reqi = reqf as *const i32;
        let k = unsafe { std::ptr::read_volatile(reqi) } as usize;
        let tq = unsafe { std::ptr::read_volatile(reqi.add(1)) } as usize;
        let nqv = self.nqv;
        // q[variante][cabeza KV]: con Dual Chunk Attention la variante depende de la región del bloque
        let mut q = vec![vec![[[0f32; D]; G]; nkv]; nqv];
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
        // planificación de las cabezas KV en paralelo (cachés independientes)
        {
            let hp = SyncPtr(hot.as_mut_ptr());
            let pp = SyncPtr(plans.as_mut_ptr());
            let (kmax, pmax) = (self.kmax, self.promote_max);
            let rq = reqi as usize;
            pool.run(&|w| {
                if w < nkv {
                    let sel = unsafe { std::slice::from_raw_parts((rq as *const i32).add(REQ_HDR + nqv * nq * D + w * kmax) as *const u32, k) };
                    unsafe { (*hp.get().add(ti * nkv + w)).plan_into(sel, pmax, &mut *pp.get().add(w)) };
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
            let (arena, nu, sinkb, nth) = (self.arena, self.nu, self.sinkb, pool.n);
            let (dca_l, sink) = (self.dca_l, self.sink);
            // variante de q del bloque: 0 mismo trozo, 1 trozo anterior, 2 anteriores
            let var = move |blk: u32| -> usize {
                if dca_l == 0 {
                    return 0;
                }
                let d = tq / dca_l - (sink + 16 * blk as usize) / dca_l;
                d.min(2)
            };
            let qr = &q;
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
                for i in a..b {
                    if i + 2 < b {
                        unsafe { prefetch_tile(tile_of(i + 2), tile) };
                    }
                    let (g, blk) = (it[i].0 as usize, it[i].1);
                    unsafe { attend_block(&qr[var(blk)][g], tile_of(i), &mut s[g]) };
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

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn ld_i8(p: *const i8) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)))
}

#[repr(C, align(32))]
struct Rows<const D: usize>([[f32; D]; 16]);

/// Byte de V int4 → (dimensión par, impar) como f32 con signo.
static NIB: [[f32; 2]; 256] = {
    let mut t = [[0f32; 2]; 256];
    let mut b = 0;
    while b < 256 {
        let lo = (b & 15) as i32;
        let hi = (b >> 4) as i32;
        t[b] = [(if lo >= 8 { lo - 16 } else { lo }) as f32, (if hi >= 8 { hi - 16 } else { hi }) as f32];
        b += 1;
    }
    t
};

/// Pide a la caché las 34 líneas de una tesela (el acceso a teselas es aleatorio: sin esto cada una
/// paga la latencia de DRAM).
#[inline]
unsafe fn prefetch_tile(p: *const u8, tile: usize) {
    let mut o = 0;
    while o < tile {
        _mm_prefetch::<_MM_HINT_T0>(p.add(o) as *const i8);
        o += 64;
    }
}

/// Actualiza el estado de las 7 consultas `q` (ya escaladas por 1/√D) con un bloque de 16 tokens del arena.
///
/// # Safety
/// `tile` debe apuntar a una tesela válida de `tile_bytes(D)` bytes; requiere AVX2 + FMA + F16C. D múltiplo de 8, ≤ 128.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn attend_block<const D: usize>(q: &[[f32; D]; G], tile: *const u8, st: &mut PState<D>) {
    let k = tile as *const i8; // Kᵀ [D][16]
    let v = tile.add(16 * D); // V int4 [16][D/2]
    // escalas f16 → f32
    let sch = tile.add(24 * D) as *const __m128i;
    let mut scf = [0f32; 32];
    for i in 0..4 {
        _mm256_storeu_ps(scf.as_mut_ptr().add(8 * i), _mm256_cvtph_ps(_mm_loadu_si128(sch.add(i))));
    }
    let sc = scf.as_ptr();
    // puntuaciones de 16 tokens por cabeza: dos vectores de 8 tokens, sin sumas horizontales
    let mut slo = [_mm256_setzero_ps(); G];
    let mut shi = [_mm256_setzero_ps(); G];
    for (j0, j1) in [(0usize, 4usize), (4, G)] {
        for c in 0..D {
            let col = k.add(c * 16);
            let (klo, khi) = (ld_i8(col), ld_i8(col.add(8)));
            for j in j0..j1 {
                let qv = _mm256_broadcast_ss(&q[j][c]);
                slo[j] = _mm256_fmadd_ps(qv, klo, slo[j]);
                shi[j] = _mm256_fmadd_ps(qv, khi, shi[j]);
            }
        }
    }
    let (kslo, kshi) = (_mm256_loadu_ps(sc), _mm256_loadu_ps(sc.add(8)));
    let mut vf = Rows([[0f32; D]; 16]);
    for t in 0..16 {
        let vs = *sc.add(16 + t);
        let row = vf.0[t].as_mut_ptr();
        let vb = v.add(t * D / 2);
        for c in 0..D / 2 {
            let [lo, hi] = NIB[*vb.add(c) as usize];
            *row.add(2 * c) = lo * vs;
            *row.add(2 * c + 1) = hi * vs;
        }
    }
    for j in 0..G {
        let s0 = _mm256_mul_ps(slo[j], kslo);
        let s1 = _mm256_mul_ps(shi[j], kshi);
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

    fn check<const D: usize>() {
        let tile = tile_bytes(D);
        let mut x = 7u32;
        let mut r = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let nblk = 3;
        let mut tiles = vec![0u8; nblk * tile];
        for t in 0..nblk {
            let p = &mut tiles[t * tile..(t + 1) * tile];
            for b in p[..24 * D].iter_mut() {
                *b = (r() % 255) as u8;
            }
            for i in 0..32 {
                let f = half::f16::from_f32(0.003 + (r() % 100) as f32 * 1e-4 + if i >= 16 { 0.05 } else { 0.0 });
                p[24 * D + 2 * i..24 * D + 2 * i + 2].copy_from_slice(&f.to_le_bytes());
            }
        }
        let mut q = [[0f32; D]; G];
        for row in q.iter_mut() {
            for v in row.iter_mut() {
                *v = ((r() % 2000) as f32 / 1000.0 - 1.0) * 0.5 * (64.0 / D as f32).sqrt();
            }
        }
        let mut st = PState::<D>::new();
        for t in 0..nblk {
            unsafe { attend_block(&q, tiles[t * tile..].as_ptr(), &mut st) };
        }
        // referencia escalar
        for j in 0..G {
            let mut sc = Vec::new();
            let mut vals = Vec::new();
            for t in 0..nblk {
                let p = &tiles[t * tile..(t + 1) * tile];
                let f = |i: usize| half::f16::from_le_bytes(p[24 * D + 2 * i..24 * D + 2 * i + 2].try_into().unwrap()).to_f32();
                let nib = |b: u8, hi: bool| -> f32 {
                    let x = if hi { b >> 4 } else { b & 15 } as i32;
                    (if x >= 8 { x - 16 } else { x }) as f32
                };
                for tt in 0..16 {
                    let k: f32 = (0..D).map(|d| q[j][d] * (p[d * 16 + tt] as i8) as f32).sum::<f32>() * f(tt);
                    sc.push(k);
                    vals.push((0..D).map(|d| nib(p[16 * D + tt * D / 2 + d / 2], d % 2 == 1) * f(16 + tt)).collect::<Vec<f32>>());
                }
            }
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let w: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
            let l: f32 = w.iter().sum();
            let o: Vec<f32> = (0..D).map(|d| vals.iter().zip(&w).map(|(v, wi)| v[d] * wi).sum::<f32>() / l).collect();
            assert!((st.m[j] - m).abs() < 1e-4 * (1.0 + m.abs()), "m {} vs {}", st.m[j], m);
            assert!((st.l[j] - l).abs() / l < 1e-4);
            for d in 0..D {
                let got = st.acc[j][d] / st.l[j];
                assert!((got - o[d]).abs() < 1e-3 * (1.0 + o[d].abs()), "o[{d}] {got} vs {}", o[d]);
            }
        }
    }

    #[test]
    fn avx2_block_matches_scalar() {
        check::<64>();
        check::<128>();
    }
}
