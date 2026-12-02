//! Forward de Qwen2 en GPU: prefill por trozos y decode, con política de atención por capa.
//!
//! - Geometría desde config.json (capas, cabezas Q/KV, head_dim, rope_theta). Los kernels se compilan para
//!   cada geometría de cabeza soportada (`raycull_cuda::engine_cubins`): 0,5B (D=64, 14/2) y 7B (D=128, 28/4).
//! - Pesos lineales bf16 (checkpoint de HF, `model.safetensors`) o int4 por grupos de 128
//!   (`raycull_q4g128.safetensors`, de `py/quantize_q4.py`): GEMV int4 en el decode y descuantización a bf16 +
//!   cuBLAS en el prefill. Con int4 el embedding vive en RAM mapeada (solo se lee una fila por token).
//! - QKV y gate/up fusionados (una GEMM cada uno). Flujo residual fp32; o_proj y down_proj acumulan sobre el
//!   residual (beta = 1).
//! - Atención: prefill causal (fp32 original o tensor cores, ver `prefill`) y decode split-K (ver `decode`).
use crate::config::{EngineConfig, LayerPolicy, ModelConfig};
use crate::tier::Tier;
use raycull_cuda::*;
use safetensors::SafeTensors;
use std::path::Path;

mod decode;
mod prefill;
mod probe;
mod sector_sim;
pub use prefill::{PrefillMode, PrefillStats};
pub use probe::{HeadProbe, LayerProbe, ProbeTarget, StepProbe, TargetEval};
pub use sector_sim::{NeedleCapture, SectorBank, StepTokidx};

/// Fichero de pesos int4 de `py/quantize_q4.py`.
pub const Q4_FILE: &str = "raycull_q4g128.safetensors";

/// Dual Chunk Attention activa: trozos de `l` = chunk_size − local_size posiciones; la consulta se rota con
/// pos mod l (intra), min(pos mod l + l, cs) (trozo anterior) o cs (anteriores); temperatura desde `orig`.
#[derive(Clone, Copy, Debug)]
pub struct Dca {
    pub l: usize,
    pub cs: usize,
    pub orig: usize,
}

impl Dca {
    /// Temperatura de la consulta para una secuencia de n tokens (vLLM: max(1, 0,1·ln(n/orig) + 1)).
    pub fn temp(&self, n: usize) -> f32 {
        if self.orig == 0 { 1.0 } else { (0.1 * (n as f64 / self.orig as f64).ln() + 1.0).max(1.0) as f32 }
    }
}

/// Dimensiones del modelo que usan los kernels.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub h: usize,
    pub nq: usize,
    pub nkv: usize,
    pub d: usize,
    pub g: usize,
    pub i: usize,
    pub v: usize,
    pub nl: usize,
}

impl Dims {
    pub fn of(c: &ModelConfig) -> Self {
        Self {
            h: c.hidden_size,
            nq: c.num_attention_heads,
            nkv: c.num_key_value_heads,
            d: c.head_dim(),
            g: c.group(),
            i: c.intermediate_size,
            v: c.vocab_size,
            nl: c.num_hidden_layers,
        }
    }
    /// Columnas de la salida QKV fusionada.
    pub fn qkv(&self) -> usize {
        (self.nq + 2 * self.nkv) * self.d
    }
    /// Entrada de φ: [k_t, k_{t-1}].
    pub fn dphi(&self) -> usize {
        2 * self.d
    }
    /// Entrada de ψ: las G consultas del grupo.
    pub fn dpsi(&self) -> usize {
        self.g * self.d
    }
}

/// Pesos de una proyección lineal y [rows, n] = x [rows, k] · Wᵀ.
pub enum Lin {
    Bf16(DevBuf),
    Q4 { q: DevBuf, s: DevBuf, m: DevBuf },
}

pub struct LinW {
    pub lin: Lin,
    pub n: usize,
    pub k: usize,
}

impl LinW {
    pub fn bytes(&self) -> usize {
        match &self.lin {
            Lin::Bf16(b) => b.bytes,
            Lin::Q4 { q, s, m } => q.bytes + s.bytes + m.bytes,
        }
    }
}

pub struct LayerW {
    pub wqkv: LinW,
    /// Sesgo QKV fusionado (`None` en arquitecturas sin sesgo como Llama-3 o Gemma).
    pub bqkv: Option<DevBuf>,
    pub wo: LinW,
    pub wgu: LinW,
    pub wd: LinW,
    pub ln1: DevBuf,
    pub ln2: DevBuf,
}

impl LayerW {
    #[inline]
    pub fn bqkv_ptr(&self) -> u64 {
        self.bqkv.as_ref().map(|b| b.ptr).unwrap_or(0)
    }

    pub fn bytes(&self) -> usize {
        self.wqkv.bytes()
            + self.bqkv.as_ref().map(|b| b.bytes).unwrap_or(0)
            + self.wo.bytes()
            + self.wgu.bytes()
            + self.wd.bytes()
            + self.ln1.bytes
            + self.ln2.bytes
    }
}

/// Proyección lineal residente en RAM pinned (para streaming por capa con `--vram-layers=N`).
pub enum HostLin {
    Bf16(HostBuf),
    Q4 { q: HostBuf, s: HostBuf, m: HostBuf },
}

pub struct HostLinW {
    pub lin: HostLin,
    pub n: usize,
    pub k: usize,
}

impl HostLinW {
    pub fn bytes(&self) -> usize {
        match &self.lin {
            HostLin::Bf16(b) => b.bytes,
            HostLin::Q4 { q, s, m } => q.bytes + s.bytes + m.bytes,
        }
    }

    fn copy_to_async(&self, dst: &LinW, s: &Stream) -> Result<()> {
        debug_assert_eq!((self.n, self.k), (dst.n, dst.k));
        match (&self.lin, &dst.lin) {
            (HostLin::Bf16(src), Lin::Bf16(d)) => unsafe { htod_async(d.ptr, src.ptr, src.bytes, s) },
            (HostLin::Q4 { q, s: sc, m }, Lin::Q4 { q: dq, s: dsc, m: dm }) => unsafe {
                htod_async(dq.ptr, q.ptr, q.bytes, s)?;
                htod_async(dsc.ptr, sc.ptr, sc.bytes, s)?;
                htod_async(dm.ptr, m.ptr, m.bytes, s)
            },
            _ => Err("incompatibilidad de formato HostLinW → LinW".into()),
        }
    }
}

/// Pesos completos de una capa transformer residentes en RAM pinned (`--vram-layers=N`).
pub struct HostLayerW {
    pub wqkv: HostLinW,
    pub bqkv: Option<HostBuf>,
    pub wo: HostLinW,
    pub wgu: HostLinW,
    pub wd: HostLinW,
    pub ln1: HostBuf,
    pub ln2: HostBuf,
}

impl HostLayerW {
    pub fn bytes(&self) -> usize {
        self.wqkv.bytes()
            + self.bqkv.as_ref().map(|b| b.bytes).unwrap_or(0)
            + self.wo.bytes()
            + self.wgu.bytes()
            + self.wd.bytes()
            + self.ln1.bytes
            + self.ln2.bytes
    }

    fn alloc_vram_slot(&self, gpu: &Gpu) -> Result<LayerW> {
        let alloc_lin = |h: &HostLinW| -> Result<LinW> {
            let lin = match &h.lin {
                HostLin::Bf16(b) => Lin::Bf16(gpu.alloc(b.bytes)?),
                HostLin::Q4 { q, s, m } => Lin::Q4 {
                    q: gpu.alloc(q.bytes)?,
                    s: gpu.alloc(s.bytes)?,
                    m: gpu.alloc(m.bytes)?,
                },
            };
            Ok(LinW { lin, n: h.n, k: h.k })
        };
        Ok(LayerW {
            wqkv: alloc_lin(&self.wqkv)?,
            bqkv: match &self.bqkv {
                Some(b) => Some(gpu.alloc(b.bytes)?),
                None => None,
            },
            wo: alloc_lin(&self.wo)?,
            wgu: alloc_lin(&self.wgu)?,
            wd: alloc_lin(&self.wd)?,
            ln1: gpu.alloc(self.ln1.bytes)?,
            ln2: gpu.alloc(self.ln2.bytes)?,
        })
    }

    fn copy_to_async(&self, dst: &LayerW, s: &Stream) -> Result<()> {
        self.wqkv.copy_to_async(&dst.wqkv, s)?;
        if let (Some(src), Some(d)) = (&self.bqkv, &dst.bqkv) {
            unsafe {
                htod_async(d.ptr, src.ptr, src.bytes, s)?;
            }
        }
        self.wo.copy_to_async(&dst.wo, s)?;
        self.wgu.copy_to_async(&dst.wgu, s)?;
        self.wd.copy_to_async(&dst.wd, s)?;
        unsafe {
            htod_async(dst.ln1.ptr, self.ln1.ptr, self.ln1.bytes, s)?;
            htod_async(dst.ln2.ptr, self.ln2.ptr, self.ln2.bytes, s)?;
        }
        Ok(())
    }
}

/// Doble búfer en VRAM + stream DMA dedicado para streamear capas residentes en RAM pinned.
/// Compatible con captura en CUDA Graph (bifurcación/unión estricta mediante eventos y punteros fijos).
pub(super) struct WeightStage {
    pub(super) slots: Vec<LayerW>, // 1 ranura si solo hay 1 capa en RAM, 2 ranuras en caso general
    pub(super) copy: Stream,
    ev_ready: [Event; 2],
    ev_free: [Event; 2],
    ev_join: Event,
}

/// Tabla de embeddings: en VRAM, o en RAM normal (no bloqueada: la memoria bloqueada se reserva para el arena);
/// en ese caso el host copia las filas del trozo a un búfer mapeado pequeño antes de cada lanzamiento.
enum Embed {
    Dev(DevBuf),
    Host { data: Vec<u8>, stage: HostBuf, row: usize },
}

impl Embed {
    fn ptr(&self) -> u64 {
        match self {
            Embed::Dev(b) => b.ptr,
            Embed::Host { stage, .. } => stage.dptr,
        }
    }
    /// Deja listas las filas de `ids` y devuelve (puntero de índices, tabla) para `embed_gather`.
    fn prepare(&mut self, ids: &[u32], ids_dev: u64, iota: u64) -> (u64, u64) {
        match self {
            Embed::Dev(b) => (ids_dev, b.ptr),
            Embed::Host { data, stage, row } => {
                let dst = stage.as_mut_slice::<u8>();
                for (r, &t) in ids.iter().enumerate() {
                    let t = t as usize;
                    dst[r * *row..(r + 1) * *row].copy_from_slice(&data[t * *row..(t + 1) * *row]);
                }
                (iota, stage.dptr)
            }
        }
    }
}

struct Kern {
    embed: Func,
    rms: Func,
    silu: Func,
    argmax: Func,
    qkv: Func,
    prefill: Func,
    decode: Func,
    reduce: Func,
    toklist: Func,
    // paso de decode estático (E4) y KV de dos niveles (E5)
    setup: Func,
    finish: Func,
    decode_blk: Func,
    tier_post: Func,
    reduce_tier: Func,
    promote: Func,
    migrate: Func,
    kgroup: Func,
    gather: Func,
    prefill_tc: Func,
    // pesos int4
    gemv_q4: Func,
    dequant_q4: Func,
}

/// Índice por token en GPU (pesos exportados por `py/phase1.py export-tok`, formato raycull-tokidx-v1).
/// Elementos máximos del búfer de descuantización del prefill (bf16): 136 Mi = 272 MB (gate+up del 7B de una vez).
const DEQ_MAX: usize = 136 << 20;

/// Índice auxiliar (p. ej. d=32) usado solo para construir y consultar los tickets bbox por sector en modo híbrido
/// (sin tabla por token `[Nmax]` en VRAM: solo pesos MLP y un búfer de trozo de `cmax` tokens).
pub struct TicketIndexGpu {
    pub di: usize,
    pub cb: usize,
    w: std::collections::HashMap<String, DevBuf>,
    chunk_codes: DevBuf,  // [NKV][cmax][cb] (streaming durante el prefill)
    chunk_scales: DevBuf, // [NKV][cmax] f16
    hid: DevBuf,          // [NKV][256] f32
    z: DevBuf,            // [NKV][di] f32 (salida φ en f32 o consulta ψ)
    f_codes: Func,
    f_mlp1: Func,
    f_mlp2: Func,
}

impl TicketIndexGpu {
    fn wp(&self, name: &str, u: usize, per_unit: usize) -> u64 {
        self.w[name].at(u * per_unit * 4)
    }

    pub fn bytes(&self) -> usize {
        self.w.values().map(|b| b.bytes).sum::<usize>()
            + self.chunk_codes.bytes
            + self.chunk_scales.bytes
            + self.hid.bytes
            + self.z.bytes
    }
}

/// Índice jerárquico por sectores ("Tickets / Carpetas") con caja delimitadora bbox `[lo, hi]` en int8.
pub struct SectorIndexGpu {
    pub sec_size: usize,
    pub blks_per_sec: usize,
    pub sec_topk: usize,
    pub nsecmax: usize,
    pub mmax: usize,
    pub ncand_max: usize,
    /// Dimensión de los tickets (`ix.di` en modo puro, o `ticket.di` en modo híbrido).
    pub di: usize,
    pub ticket: Option<TicketIndexGpu>,
    // Tickets compactos en VRAM: [Lidx][NKV][nsecmax][di] int8 y [Lidx][NKV][nsecmax] f32
    pub(super) sec_lo: DevBuf,
    pub(super) sec_hi: DevBuf,
    pub(super) sec_sc: DevBuf,
    // Temporales de decode (rejilla fija para CUDA Graph)
    pub(super) sec_scores: DevBuf, // [NKV][nsecmax] f32
    pub(super) sec_sel: DevBuf,    // [NKV][mmax] i32
    pub(super) sec_thr: DevBuf,    // [NKV] u32
    pub(super) bs_cand: DevBuf,    // [NKV][ncand_max] f32
    pub(super) cand_blk: DevBuf,   // [NKV][ncand_max] i32
    // Kernels Etapa 1 (del módulo de tickets: `di = sec.di`)
    pub(super) f_build_sec: Func,
    pub(super) f_upd_sec: Func,
    pub(super) f_sec_score: Func,
    pub(super) f_sec_topk: Func,
    // Kernels Etapa 2 (del módulo primario: `di = ix.di`)
    pub(super) f_blk_sec: Func,
    pub(super) f_top_sec: Func,
}

impl SectorIndexGpu {
    pub fn ticket_bytes(&self) -> usize {
        self.sec_lo.bytes + self.sec_hi.bytes + self.sec_sc.bytes
    }

    pub fn bytes(&self) -> usize {
        self.ticket_bytes()
            + self.sec_scores.bytes
            + self.sec_sel.bytes
            + self.sec_thr.bytes
            + self.bs_cand.bytes
            + self.cand_blk.bytes
            + self.ticket.as_ref().map(|t| t.bytes()).unwrap_or(0)
    }
}

pub struct TokIndexGpu {
    pub layers: Vec<usize>,
    /// Geometría con la que se entrenó (head_dim, cabezas KV, G).
    pub d: usize,
    pub nkv: usize,
    pub g: usize,
    /// Dimensión del índice (16 o 32) y bytes por código int4 (di/2).
    pub di: usize,
    pub cb: usize,
    pub cmax: usize,
    w: std::collections::HashMap<String, DevBuf>,
    codes: DevBuf,  // [Lidx][NKV][Nmax][cb B]
    scales: DevBuf, // [Lidx][NKV][Nmax] f16
    carry: DevBuf,  // [Lidx][NKV][D] f32 (k pre-RoPE del token anterior al trozo)
    kpre: DevBuf,   // [cmax][NKV][D]
    qpre: DevBuf,   // [cmax][NQ][D] (decode: fila 0; prefill disperso: el trozo)
    z: DevBuf,      // [NKV][di]
    bs: DevBuf,     // [NKV][Nmax/16]
    sel: DevBuf,    // [NKV][kmax]
    thr: DevBuf,
    kmax: usize,
    f_codes: Func,
    f_query: Func,
    f_score: Func,
    f_radix: Func,
    f_radix_dyn: Func,
    f_mlp1: Func,
    f_mlp2: Func,
    hid: DevBuf, // [NKV][256] capa oculta de φ/ψ (decode)
    f_qbatch: Func,
    f_tscore: Func,
    f_toprows: Func,
    /// Índice jerárquico por sectores opcional (None = búsqueda plana original).
    pub sectors: Option<SectorIndexGpu>,
}

impl TokIndexGpu {
    /// Lee la dimensión `d` del índice (16 o 32) desde la cabecera safetensors sin cargar los pesos a VRAM.
    pub fn peek_dim(file: &Path) -> Result<usize> {
        let f = std::fs::File::open(file)?;
        let mmap = unsafe { memmap2::Mmap::map(&f)? };
        let (_, meta) = SafeTensors::read_metadata(&mmap)?;
        if let Some(d) = meta.metadata().as_ref().and_then(|m| m.get("d")).and_then(|s| s.parse::<usize>().ok()) {
            return Ok(d);
        }
        let st = SafeTensors::deserialize(&mmap)?;
        Ok(st.tensor("phi_w2").map_err(|e| format!("phi_w2: {e}"))?.shape()[2])
    }

    pub fn load(gpu: &Gpu, file: &Path, nmax: usize, cmax: usize, keep: f64) -> Result<Self> {
        let nbmax = (nmax / 16).max(1);
        Self::load_kmax(gpu, file, nmax, cmax, (((nmax / 16) as f64 * keep).ceil() as usize + 2).min(nbmax))
    }

    /// Como `load`, con el máximo de bloques elegidos por cabeza dado (para un presupuesto fijo de bloques).
    pub fn load_kmax(gpu: &Gpu, file: &Path, nmax: usize, cmax: usize, kmax: usize) -> Result<Self> {
        let f = std::fs::File::open(file)?;
        let mmap = unsafe { memmap2::Mmap::map(&f)? };
        let (_, meta) = SafeTensors::read_metadata(&mmap)?;
        let md = meta.metadata().clone().unwrap_or_default();
        if md.get("format").map(|s| s.as_str()) != Some("raycull-tokidx-v1") {
            return Err("índice: formato desconocido (se espera raycull-tokidx-v1)".into());
        }
        let layers: Vec<usize> = serde_json::from_str(md.get("layers").ok_or("índice sin 'layers'")?)?;
        let st = SafeTensors::deserialize(&mmap)?;
        // geometría a partir de las formas: phi_w1 [U, 2D, 256], psi_w1 [U, G·D, 256]
        let shape = |n: &str| -> Result<Vec<usize>> { Ok(st.tensor(n).map_err(|e| format!("{n}: {e}"))?.shape().to_vec()) };
        let (pw, qw) = (shape("phi_w1")?, shape("psi_w1")?);
        let (units, d) = (pw[0], pw[1] / 2);
        let g = qw[1] / d;
        let di = shape("phi_w2")?[2];
        let nkv = units / layers.len();
        let mut w = std::collections::HashMap::new();
        for n in ["phi_w1", "phi_b1", "phi_w2", "phi_b2", "psi_w1", "psi_b1", "psi_w2", "psi_b2", "k_mu", "k_sd", "q_mu", "q_sd"] {
            w.insert(n.to_string(), upload(gpu, bytes(&st, n)?)?);
        }
        let li = layers.len();
        let tok_cubin = tokidx_cubin(d, g * nkv, nkv, di)?;
        let cmax_lim = if di == 32 { 1024 } else { 2048 };
        if cmax > cmax_lim {
            return Err(format!("el índice d={di} admite trozos de prefill de hasta {cmax_lim} tokens (--cmax={cmax})").into());
        }
        let m = gpu.module(tok_cubin)?;
        Ok(Self {
            codes: gpu.alloc(li * nkv * nmax * (di / 2))?,
            scales: gpu.alloc(li * nkv * nmax * 2)?,
            carry: gpu.alloc(li * nkv * d * 4)?,
            kpre: gpu.alloc(cmax * nkv * d * 4)?,
            qpre: gpu.alloc(cmax.max(1) * g * nkv * d * 4)?,
            z: gpu.alloc(nkv * di * 4)?,
            bs: gpu.alloc(nkv * (nmax / 16) * 4)?,
            sel: gpu.alloc(nkv * kmax * 4)?,
            thr: gpu.alloc(nkv * 4)?,
            kmax,
            f_codes: m.func("tok_codes_i4")?,
            f_query: m.func("tok_query")?,
            f_score: m.func("tok_scores_i4_ld")?,
            f_radix: m.func("radix_topk")?,
            f_radix_dyn: m.func("radix_topk_dyn")?,
            f_mlp1: m.func("tok_mlp1")?,
            f_mlp2: m.func("tok_mlp2")?,
            hid: gpu.alloc(nkv * 256 * 4)?,
            f_qbatch: m.func("tok_query_batch")?,
            f_tscore: m.func("tok_scores_tiles")?,
            f_toprows: m.func("bucket_topk_rows")?,
            sectors: None,
            layers,
            d,
            nkv,
            g,
            di,
            cb: di / 2,
            cmax,
            w,
        })
    }

    /// Activa el índice jerárquico por sectores (`bbox [lo, hi]` int8) en 2 etapas.
    /// Si `ticket_path` es `Some`, los tickets de la Etapa 1 se construyen en streaming durante el prefill
    /// usando ese índice auxiliar (p. ej. `d=32`) sin reservar tabla por token `[Nmax]`, mientras la Etapa 2
    /// usa los códigos del índice primario (p. ej. `d=16`).
    pub fn enable_sectors(
        &mut self,
        gpu: &Gpu,
        nmax: usize,
        sink: usize,
        sec_size: usize,
        sec_topk: usize,
        ticket_path: Option<&Path>,
    ) -> Result<()> {
        if sec_size < 64 || sec_size % 16 != 0 {
            return Err(format!("--sector-size={sec_size} debe ser múltiplo de 16 y >= 64").into());
        }
        if sec_topk == 0 {
            return Err("--sector-topk debe ser >= 1".into());
        }
        let blks_per_sec = sec_size / 16;
        let nbmax = nmax.saturating_sub(sink) / 16;
        let nsecmax = nbmax.div_ceil(blks_per_sec).max(1);
        if sec_topk < nsecmax && (sec_topk - 1) * blks_per_sec + 1 < self.kmax {
            let min_m = self.kmax.saturating_sub(1).div_ceil(blks_per_sec) + 1;
            return Err(format!(
                "--sector-topk={sec_topk} con --sector-size={sec_size} ({blks_per_sec} blks/sec) no garantiza kmax={} bloques válidos en el sector parcial final (mínimo --sector-topk={min_m})",
                self.kmax
            )
            .into());
        }
        let mmax = sec_topk.min(nsecmax).max(1);
        let ncand_max = mmax * blks_per_sec;
        let nu = self.layers.len() * self.nkv;
        let nq = self.g * self.nkv;

        let ix_mod = gpu.module(tokidx_cubin(self.d, nq, self.nkv, self.di)?)?;
        let f_blk_sec = ix_mod.func("tok_scores_i4_sectors")?;
        let f_top_sec = ix_mod.func("radix_topk_sectors")?;

        let (sec_di, ticket, tk_mod) = if let Some(path) = ticket_path {
            let f = std::fs::File::open(path)?;
            let mmap = unsafe { memmap2::Mmap::map(&f)? };
            let (_, meta) = SafeTensors::read_metadata(&mmap)?;
            let md = meta.metadata().clone().unwrap_or_default();
            if md.get("format").map(|s| s.as_str()) != Some("raycull-tokidx-v1") {
                return Err("ticket-index: formato desconocido (se espera raycull-tokidx-v1)".into());
            }
            let tk_layers: Vec<usize> = serde_json::from_str(md.get("layers").ok_or("ticket-index sin 'layers'")?)?;
            if tk_layers != self.layers {
                return Err("ticket-index: la lista de capas difiere del índice primario".into());
            }
            let st = SafeTensors::deserialize(&mmap)?;
            let shape = |n: &str| -> Result<Vec<usize>> { Ok(st.tensor(n).map_err(|e| format!("{n}: {e}"))?.shape().to_vec()) };
            let (pw, qw) = (shape("phi_w1")?, shape("psi_w1")?);
            let (units, d) = (pw[0], pw[1] / 2);
            let g = qw[1] / d;
            let tk_di = shape("phi_w2")?[2];
            let nkv = units / tk_layers.len();
            if (d, nkv, g) != (self.d, self.nkv, self.g) {
                return Err(format!("ticket-index: geometría {:?} != primaria {:?}", (d, nkv, g), (self.d, self.nkv, self.g)).into());
            }
            let mut w = std::collections::HashMap::new();
            for n in ["phi_w1", "phi_b1", "phi_w2", "phi_b2", "psi_w1", "psi_b1", "psi_w2", "psi_b2", "k_mu", "k_sd", "q_mu", "q_sd"] {
                w.insert(n.to_string(), upload(gpu, bytes(&st, n)?)?);
            }
            let m = gpu.module(tokidx_cubin(d, nq, nkv, tk_di)?)?;
            let tk = TicketIndexGpu {
                di: tk_di,
                cb: tk_di / 2,
                w,
                chunk_codes: gpu.alloc(nkv * self.cmax.max(1) * (tk_di / 2))?,
                chunk_scales: gpu.alloc(nkv * self.cmax.max(1) * 2)?,
                hid: gpu.alloc(nkv * 256 * 4)?,
                z: gpu.alloc(nkv * tk_di * 4)?,
                f_codes: m.func("tok_codes_i4")?,
                f_mlp1: m.func("tok_mlp1")?,
                f_mlp2: m.func("tok_mlp2")?,
            };
            (tk_di, Some(tk), m)
        } else {
            (self.di, None, ix_mod)
        };

        let sec_lo = gpu.alloc(nu * nsecmax * sec_di)?;
        let sec_hi = gpu.alloc(nu * nsecmax * sec_di)?;
        let sec_sc = gpu.alloc(nu * nsecmax * 4)?;
        htod(sec_sc.ptr, &vec![0f32; nu * nsecmax])?;

        self.sectors = Some(SectorIndexGpu {
            sec_size,
            blks_per_sec,
            sec_topk,
            nsecmax,
            mmax,
            ncand_max,
            di: sec_di,
            ticket,
            sec_lo,
            sec_hi,
            sec_sc,
            sec_scores: gpu.alloc(self.nkv * nsecmax * 4)?,
            sec_sel: gpu.alloc(self.nkv * mmax * 4)?,
            sec_thr: gpu.alloc(self.nkv * 4)?,
            bs_cand: gpu.alloc(self.nkv * ncand_max * 4)?,
            cand_blk: gpu.alloc(self.nkv * ncand_max * 4)?,
            f_build_sec: tk_mod.func("tok_build_sectors_bbox")?,
            f_upd_sec: tk_mod.func("tok_update_sector_bbox_dyn")?,
            f_sec_score: tk_mod.func("tok_sector_scores_bbox")?,
            f_sec_topk: tk_mod.func("radix_topk_sec")?,
            f_blk_sec,
            f_top_sec,
        });
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        self.w.values().map(|b| b.bytes).sum::<usize>()
            + self.codes.bytes
            + self.scales.bytes
            + self.carry.bytes
            + self.kpre.bytes
            + self.qpre.bytes
            + self.z.bytes
            + self.bs.bytes
            + self.sel.bytes
            + self.thr.bytes
            + self.hid.bytes
            + self.sectors.as_ref().map(|s| s.bytes()).unwrap_or(0)
    }

    fn wp(&self, name: &str, u: usize, per_unit: usize) -> u64 {
        self.w[name].at(u * per_unit * 4)
    }
}

pub struct Qwen2 {
    pub cfg: ModelConfig,
    pub dims: Dims,
    pub ecfg: EngineConfig,
    pub stream: Stream,
    blas: Blas,
    k: Kern,
    embed: Embed,
    iota: DevBuf, // 0..cmax (índices de las filas del búfer de embeddings en RAM)
    lm_head: Option<LinW>,
    norm: DevBuf,
    pub layers: Vec<LayerW>,
    /// Capas restantes (`vram_layers..nl`) residentes en RAM pinned cuando `--vram-layers=N` está activo.
    pub host_layers: Vec<HostLayerW>,
    pub(super) weight_stage: Option<WeightStage>,
    /// Bytes de pesos en VRAM (capas residentes + ranuras de staging + lm_head + normas).
    pub weight_bytes: usize,
    /// Bytes de pesos en RAM pinned (capas en streaming; 0 si todas residen en VRAM).
    pub host_weight_bytes: usize,
    /// Dual Chunk Attention (None: RoPE normal en todas las posiciones).
    pub dca: Option<Dca>,
    deq: Option<DevBuf>, // bf16 [n·k] máx., reservado solo durante el prefill (int4 con varias filas)
    deq_elems: usize,
    /// Caché KV completa [capa][NKV][Nmax][D] (None si todas las capas usan los dos niveles).
    pub cache_k: Option<DevBuf>,
    pub cache_v: Option<DevBuf>,
    pub nmax: usize,
    inv_freq: DevBuf,
    att: f32,
    cmax: usize,
    ids: DevBuf,
    pub x: DevBuf,
    xn: DevBuf,
    qkv: DevBuf,
    pub qrot: DevBuf,
    attn_o: DevBuf,
    gu: DevBuf,
    act: DevBuf,
    pub logits: DevBuf,
    amax: DevBuf,
    pm: DevBuf,
    pl: DevBuf,
    pacc: DevBuf,
    pub lse: DevBuf,
    toks: DevBuf,
    ntok: DevBuf,
    max_splits: usize,
    /// Fracción media de tokens atendidos por las capas Memory en el último paso de decode.
    pub last_attended: f64,
    pub index: Option<TokIndexGpu>,
    // ---- paso de decode estático (E4)
    dynb: DevBuf,    // StepDyn
    io_in: HostBuf,  // mapeado: token, pos, seq
    io_out: HostBuf, // mapeado: token, seq, error del buzón
    ntok2: DevBuf,   // nº de bloques/tokens por cabeza KV de la capa en curso
    seq: u32,
    graph: Option<Graph>,
    /// Capturar el paso de decode en un CUDA Graph (si no, se lanza kernel a kernel).
    pub use_graph: bool,
    _ws: DevBuf,
    side: Stream,
    evs: Vec<Event>,
    ev_join: Event,
    // ---- KV de dos niveles (E5)
    pub tier: Option<Tier>,
    tier_layer: Vec<Option<usize>>,
    pf: Option<prefill::PrefillBufs>,
}

fn bytes<'a>(st: &'a SafeTensors, name: &str) -> Result<&'a [u8]> {
    Ok(st.tensor(name).map_err(|e| format!("{name}: {e}"))?.data())
}

fn upload(gpu: &Gpu, data: &[u8]) -> Result<DevBuf> {
    let b = gpu.alloc(data.len())?;
    htod(b.ptr, data)?;
    Ok(b)
}

fn upload_host(gpu: &Gpu, data: &[u8]) -> Result<HostBuf> {
    let mut b = gpu.alloc_host(data.len(), HOST_PORTABLE)?;
    b.as_mut_slice::<u8>().copy_from_slice(data);
    Ok(b)
}

/// Lee una proyección int4 (`{p}.q/.s/.m`) del fichero q4 a VRAM.
fn load_q4(gpu: &Gpu, st: &SafeTensors, p: &str) -> Result<LinW> {
    let t = st.tensor(&format!("{p}.q")).map_err(|e| format!("{p}.q: {e}"))?;
    let (n, k) = (t.shape()[0], t.shape()[1] * 8);
    Ok(LinW {
        lin: Lin::Q4 { q: upload(gpu, t.data())?, s: upload(gpu, bytes(st, &format!("{p}.s"))?)?, m: upload(gpu, bytes(st, &format!("{p}.m"))?)? },
        n,
        k,
    })
}

/// Lee una proyección int4 (`{p}.q/.s/.m`) del fichero q4 a RAM pinned (para streaming por capa).
fn load_q4_host(gpu: &Gpu, st: &SafeTensors, p: &str) -> Result<HostLinW> {
    let t = st.tensor(&format!("{p}.q")).map_err(|e| format!("{p}.q: {e}"))?;
    let (n, k) = (t.shape()[0], t.shape()[1] * 8);
    Ok(HostLinW {
        lin: HostLin::Q4 {
            q: upload_host(gpu, t.data())?,
            s: upload_host(gpu, bytes(st, &format!("{p}.s"))?)?,
            m: upload_host(gpu, bytes(st, &format!("{p}.m"))?)?,
        },
        n,
        k,
    })
}

impl Qwen2 {
    /// Carga el modelo y reserva la caché KV para `nmax` posiciones y trozos de prefill de `cmax` tokens.
    pub fn load(gpu: &Gpu, dir: &Path, ecfg: EngineConfig, nmax: usize, cmax: usize) -> Result<Self> {
        Self::load_opts(gpu, dir, ecfg, nmax, cmax, true)
    }

    /// Como `load`; con `alloc_cache = false` no reserva la caché completa (para usar solo los dos niveles).
    pub fn load_opts(gpu: &Gpu, dir: &Path, ecfg: EngineConfig, nmax: usize, cmax: usize, alloc_cache: bool) -> Result<Self> {
        let cfg = ModelConfig::load(dir)?;
        let dm = Dims::of(&cfg);
        if !crate::tier::SUPPORTED_G.contains(&dm.g) || dm.nq != dm.nkv * dm.g {
            return Err(format!(
                "los kernels soportan G ∈ {:?} (el modelo tiene NQ={}, NKV={}, G={})",
                crate::tier::SUPPORTED_G, dm.nq, dm.nkv, dm.g
            )
            .into());
        }
        let (model_cubin, _) = engine_cubins(dm.d, dm.nq, dm.nkv)?;
        let q4 = dir.join(Q4_FILE).exists();
        let f = std::fs::File::open(dir.join(if q4 { Q4_FILE } else { "model.safetensors" }))?;
        let mmap = unsafe { memmap2::Mmap::map(&f)? };
        let st = SafeTensors::deserialize(&mmap)?;
        let vram_n = ecfg.vram_layers.unwrap_or(dm.nl).min(dm.nl);
        let mut layers = Vec::with_capacity(vram_n);
        let mut host_layers = Vec::with_capacity(dm.nl - vram_n);
        for l in 0..dm.nl {
            let on_vram = l < vram_n;
            if q4 {
                let p = format!("l.{l}.");
                if on_vram {
                    let bqkv = match st.tensor(&format!("{p}qkv.b")) {
                        Ok(t) => Some(upload(gpu, t.data())?),
                        Err(_) => None,
                    };
                    layers.push(LayerW {
                        wqkv: load_q4(gpu, &st, &format!("{p}qkv"))?,
                        bqkv,
                        wo: load_q4(gpu, &st, &format!("{p}o"))?,
                        wgu: load_q4(gpu, &st, &format!("{p}gu"))?,
                        wd: load_q4(gpu, &st, &format!("{p}d"))?,
                        ln1: upload(gpu, bytes(&st, &format!("{p}ln1"))?)?,
                        ln2: upload(gpu, bytes(&st, &format!("{p}ln2"))?)?,
                    });
                } else {
                    let bqkv = match st.tensor(&format!("{p}qkv.b")) {
                        Ok(t) => Some(upload_host(gpu, t.data())?),
                        Err(_) => None,
                    };
                    host_layers.push(HostLayerW {
                        wqkv: load_q4_host(gpu, &st, &format!("{p}qkv"))?,
                        bqkv,
                        wo: load_q4_host(gpu, &st, &format!("{p}o"))?,
                        wgu: load_q4_host(gpu, &st, &format!("{p}gu"))?,
                        wd: load_q4_host(gpu, &st, &format!("{p}d"))?,
                        ln1: upload_host(gpu, bytes(&st, &format!("{p}ln1"))?)?,
                        ln2: upload_host(gpu, bytes(&st, &format!("{p}ln2"))?)?,
                    });
                }
            } else {
                let p = format!("model.layers.{l}.");
                let cat = |names: &[&str]| -> Result<Vec<u8>> {
                    let mut v = Vec::new();
                    for n in names {
                        v.extend_from_slice(bytes(&st, &format!("{p}{n}"))?);
                    }
                    Ok(v)
                };
                if on_vram {
                    let bf = |data: Vec<u8>, n: usize, k: usize| -> Result<LinW> { Ok(LinW { lin: Lin::Bf16(upload(gpu, &data)?), n, k }) };
                    let bqkv = match cat(&["self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"]) {
                        Ok(b) => Some(upload(gpu, &b)?),
                        Err(_) => None,
                    };
                    layers.push(LayerW {
                        wqkv: bf(cat(&["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"])?, dm.qkv(), dm.h)?,
                        bqkv,
                        wo: bf(bytes(&st, &format!("{p}self_attn.o_proj.weight"))?.to_vec(), dm.h, dm.nq * dm.d)?,
                        wgu: bf(cat(&["mlp.gate_proj.weight", "mlp.up_proj.weight"])?, 2 * dm.i, dm.h)?,
                        wd: bf(bytes(&st, &format!("{p}mlp.down_proj.weight"))?.to_vec(), dm.h, dm.i)?,
                        ln1: upload(gpu, bytes(&st, &format!("{p}input_layernorm.weight"))?)?,
                        ln2: upload(gpu, bytes(&st, &format!("{p}post_attention_layernorm.weight"))?)?,
                    });
                } else {
                    let bf_h = |data: Vec<u8>, n: usize, k: usize| -> Result<HostLinW> {
                        Ok(HostLinW { lin: HostLin::Bf16(upload_host(gpu, &data)?), n, k })
                    };
                    let bqkv = match cat(&["self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"]) {
                        Ok(b) => Some(upload_host(gpu, &b)?),
                        Err(_) => None,
                    };
                    host_layers.push(HostLayerW {
                        wqkv: bf_h(cat(&["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"])?, dm.qkv(), dm.h)?,
                        bqkv,
                        wo: bf_h(bytes(&st, &format!("{p}self_attn.o_proj.weight"))?.to_vec(), dm.h, dm.nq * dm.d)?,
                        wgu: bf_h(cat(&["mlp.gate_proj.weight", "mlp.up_proj.weight"])?, 2 * dm.i, dm.h)?,
                        wd: bf_h(bytes(&st, &format!("{p}mlp.down_proj.weight"))?.to_vec(), dm.h, dm.i)?,
                        ln1: upload_host(gpu, bytes(&st, &format!("{p}input_layernorm.weight"))?)?,
                        ln2: upload_host(gpu, bytes(&st, &format!("{p}post_attention_layernorm.weight"))?)?,
                    });
                }
            }
        }
        let weight_stage = if !host_layers.is_empty() {
            let n_slots = host_layers.len().min(2);
            let mut slots = Vec::with_capacity(n_slots);
            for _ in 0..n_slots {
                slots.push(host_layers[0].alloc_vram_slot(gpu)?);
            }
            Some(WeightStage {
                slots,
                copy: Stream::new()?,
                ev_ready: [Event::new(false)?, Event::new(false)?],
                ev_free: [Event::new(false)?, Event::new(false)?],
                ev_join: Event::new(false)?,
            })
        } else {
            None
        };
        let (embed, norm, lm_head) = if q4 {
            // embedding en RAM normal: solo se copian las filas de cada trozo a un búfer mapeado
            let e = bytes(&st, "embed")?;
            let row = dm.h * 2;
            let stage = gpu.alloc_host(cmax.max(1) * row, HOST_PORTABLE | HOST_MAPPED)?;
            let lm = if cfg.tie_word_embeddings { None } else { Some(load_q4(gpu, &st, "lm_head")?) };
            (Embed::Host { data: e.to_vec(), stage, row }, upload(gpu, bytes(&st, "norm")?)?, lm)
        } else {
            let lm = if cfg.tie_word_embeddings {
                None
            } else {
                Some(LinW { lin: Lin::Bf16(upload(gpu, bytes(&st, "lm_head.weight")?)?), n: dm.v, k: dm.h })
            };
            (Embed::Dev(upload(gpu, bytes(&st, "model.embed_tokens.weight")?)?), upload(gpu, bytes(&st, "model.norm.weight")?)?, lm)
        };
        if lm_head.is_none() && matches!(embed, Embed::Host { .. }) {
            return Err("embedding atado en RAM: no soportado (el lm_head necesita los pesos en VRAM)".into());
        }
        let stage_bytes = weight_stage.as_ref().map(|ws| ws.slots.iter().map(|s| s.bytes()).sum::<usize>()).unwrap_or(0);
        let mut weight_bytes = layers.iter().map(|l| l.bytes()).sum::<usize>()
            + stage_bytes
            + norm.bytes
            + lm_head.as_ref().map(|w| w.bytes()).unwrap_or(0);
        if let Embed::Dev(b) = &embed {
            weight_bytes += b.bytes;
        }
        let host_weight_bytes: usize = host_layers.iter().map(|l| l.bytes()).sum();
        // tamaño del búfer bf16 de descuantización del prefill (solo capas; se reserva bajo demanda en prefill_with
        // y se libera al terminar para devolver hasta 272 MB de VRAM al decode)
        let deq_elems = layers
            .iter()
            .flat_map(|l| [&l.wqkv, &l.wo, &l.wgu, &l.wd])
            .filter(|w| matches!(w.lin, Lin::Q4 { .. }))
            .map(|w| w.n * w.k)
            .chain(
                host_layers
                    .iter()
                    .flat_map(|l| [&l.wqkv, &l.wo, &l.wgu, &l.wd])
                    .filter(|w| matches!(w.lin, HostLin::Q4 { .. }))
                    .map(|w| w.n * w.k),
            )
            .max()
            .map(|nk| nk.min(DEQ_MAX))
            .unwrap_or(0);
        let m = gpu.module(model_cubin)?;
        let k = Kern {
            embed: m.func("embed_gather")?,
            rms: m.func("rmsnorm_bf16")?,
            silu: m.func("silu_mul")?,
            argmax: m.func("argmax_f32")?,
            qkv: m.func("qkv_rope")?,
            prefill: m.func("attn_prefill")?,
            decode: m.func("attn_decode")?,
            reduce: m.func("attn_decode_reduce")?,
            toklist: m.func("build_toklist")?,
            setup: m.func("step_setup")?,
            finish: m.func("step_finish")?,
            decode_blk: m.func("attn_decode_blk")?,
            tier_post: m.func("tier_post")?,
            reduce_tier: m.func("attn_reduce_tier")?,
            promote: m.func("tier_promote")?,
            migrate: m.func("tier_migrate")?,
            kgroup: m.func("kgroup_put")?,
            gather: m.func("gather_tiles")?,
            prefill_tc: m.func("attn_prefill_tc")?,
            gemv_q4: m.func("gemv_q4")?,
            dequant_q4: m.func("dequant_q4")?,
        };
        let stream = Stream::new()?;
        let blas = Blas::new(&stream)?;
        let ws = gpu.alloc(32 << 20)?;
        blas.set_workspace(&ws)?;
        let (h, nq, nkv, d, i_sz, v, nl) = (dm.h, dm.nq, dm.nkv, dm.d, dm.i, dm.v, dm.nl);
        let kv_bytes = if alloc_cache { nl * nkv * nmax * d * 2 } else { 0 };
        let toks_bytes = if alloc_cache { nkv * nmax * 4 } else { 2 * nkv * (nmax / 16).max(4096) * 4 };
        let max_splits = 128;
        let io = |b: usize| -> Result<HostBuf> {
            let mut h = gpu.alloc_host(b, HOST_PORTABLE | HOST_MAPPED)?;
            h.as_mut_slice::<u8>().fill(0);
            Ok(h)
        };
        let s = Self {
            cache_k: if alloc_cache { Some(gpu.alloc(kv_bytes)?) } else { None },
            cache_v: if alloc_cache { Some(gpu.alloc(kv_bytes)?) } else { None },
            dynb: gpu.alloc(64)?,
            io_in: io(64)?,
            io_out: io(64)?,
            ntok2: gpu.alloc(nkv * 4)?,
            seq: 0,
            graph: None,
            use_graph: true,
            _ws: ws,
            side: Stream::new()?,
            evs: (0..nl).map(|_| Event::new(false)).collect::<Result<Vec<_>>>()?,
            ev_join: Event::new(false)?,
            tier: None,
            tier_layer: vec![None; nl],
            pf: None,
            inv_freq: gpu.alloc(d / 2 * 4)?,
            ids: gpu.alloc(cmax * 4)?,
            iota: {
                let v: Vec<i32> = (0..cmax.max(1) as i32).collect();
                let b = gpu.alloc(v.len() * 4)?;
                htod(b.ptr, &v)?;
                b
            },
            x: gpu.alloc(cmax * h * 4)?,
            xn: gpu.alloc(cmax * h * 2)?,
            qkv: gpu.alloc(cmax * dm.qkv() * 4)?,
            qrot: gpu.alloc(3 * cmax * nq * d * 4)?, // 3 variantes de q con Dual Chunk Attention
            attn_o: gpu.alloc(cmax * nq * d * 2)?,
            gu: gpu.alloc(cmax * 2 * i_sz * 4)?,
            act: gpu.alloc(cmax * i_sz * 2)?,
            logits: gpu.alloc(v * 4)?,
            amax: gpu.alloc(4)?,
            pm: gpu.alloc(nq * max_splits * 4)?,
            pl: gpu.alloc(nq * max_splits * 4)?,
            pacc: gpu.alloc(nq * max_splits * d * 4)?,
            lse: gpu.alloc(nq * 4)?,
            toks: gpu.alloc(toks_bytes)?,
            ntok: gpu.alloc(4)?,
            max_splits,
            cfg,
            dims: dm,
            ecfg,
            stream,
            blas,
            k,
            embed,
            lm_head,
            norm,
            layers,
            host_layers,
            weight_stage,
            weight_bytes,
            host_weight_bytes,
            dca: None,
            deq: None,
            deq_elems,
            nmax,
            att: 1.0,
            cmax,
            last_attended: 1.0,
            index: None,
        };
        let mut me = s;
        me.apply_config_rope()?;
        Ok(me)
    }

    /// Activa Dual Chunk Attention con la configuración del modelo (o con trozos de `chunk`/`local` para pruebas).
    pub fn enable_dca(&mut self, chunk_local: Option<(usize, usize)>) -> Result<()> {
        let (cs, ls, orig) = match (chunk_local, self.cfg.dca()) {
            (Some((c, l)), Some((_, _, o))) => (c, l, o),
            (Some((c, l)), None) => (c, l, 0),
            (None, Some(x)) => x,
            (None, None) => return Err("el modelo no declara dual_chunk_attention_config".into()),
        };
        if self.tier.is_some() {
            return Err("activa Dual Chunk Attention antes del nivel en RAM (el pedido de la CPU depende de ello)".into());
        }
        let l = cs - ls;
        if l % self.cmax != 0 || l % 64 != 0 {
            return Err(format!("chunk_size − local_size = {l} debe ser múltiplo del trozo de prefill ({}) y de 64", self.cmax).into());
        }
        self.dca = Some(Dca { l, cs, orig });
        self.graph = None;
        Ok(())
    }

    /// Reserva el búfer temporal de descuantización bf16 para el prefill int4 (si hace falta).
    pub(super) fn ensure_deq(&mut self, gpu: &Gpu) -> Result<()> {
        if self.deq.is_none() && self.deq_elems > 0 && self.cmax > 1 {
            self.deq = Some(gpu.alloc(self.deq_elems * 2)?);
        }
        Ok(())
    }

    /// Activa el índice jerárquico por sectores (`bbox [lo, hi]` int8) sobre el índice cargado.
    pub fn enable_sectors(&mut self, gpu: &Gpu, sec_size: usize, sec_topk: usize, ticket_path: Option<&Path>) -> Result<()> {
        let ix = self.index.as_mut().ok_or("los sectores requieren un índice por token")?;
        ix.enable_sectors(gpu, self.nmax, self.ecfg.sink, sec_size, sec_topk, ticket_path)?;
        self.graph = None;
        Ok(())
    }

    /// Construye en GPU los tickets bbox por sector a partir de los códigos ya escritos en `ix.codes` (modo puro).
    pub(super) fn build_sectors_from_codes(&self, n_tokens: usize) -> Result<()> {
        let Some(ix) = &self.index else { return Ok(()); };
        let Some(sec) = &ix.sectors else { return Ok(()); };
        if sec.ticket.is_some() {
            return Ok(());
        }
        memset_async(sec.sec_sc.ptr, 0, sec.sec_sc.bytes, &self.stream)?;
        let sink = self.ecfg.sink;
        if n_tokens <= sink {
            return Ok(());
        }
        let n_toks = n_tokens - sink;
        let nsec = n_toks.div_ceil(sec.sec_size).min(sec.nsecmax);
        let nu = ix.layers.len() * self.dims.nkv;
        let codes0 = ix.codes.at(sink * ix.cb);
        let scales0 = ix.scales.at(sink * 2);
        let (ld, tok_base, n_toks_i, sec0, sec_sz_i, nsecmax_i, merge) =
            (self.nmax as i64, 0i32, n_toks as i32, 0i32, sec.sec_size as i32, sec.nsecmax as i32, 0i32);
        unsafe {
            launch(
                &sec.f_build_sec,
                (nsec as u32, nu as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                kargs![
                    codes0, scales0, ld, tok_base, n_toks_i, sec0, sec_sz_i, nsecmax_i,
                    sec.sec_lo.ptr, sec.sec_hi.ptr, sec.sec_sc.ptr, merge
                ],
            )
        }
    }

    /// Comprueba que el índice se entrenó para esta geometría.
    fn check_index(&self) -> Result<()> {
        if let Some(ix) = &self.index {
            if (ix.d, ix.nkv, ix.g) != (self.dims.d, self.dims.nkv, self.dims.g) {
                return Err(format!("índice para (D, KV, G) = {:?} y modelo con {:?}", (ix.d, ix.nkv, ix.g),
                    (self.dims.d, self.dims.nkv, self.dims.g)).into());
            }
        }
        Ok(())
    }

    /// y [rows, n] (+)= x [rows, k] · Wᵀ (x bf16, y f32). int4: GEMV propio con 1 fila; si no, descuantiza a bf16 y cuBLAS.
    fn linear(&self, w: &LinW, x: u64, y: u64, rows: usize, beta: f32) -> Result<()> {
        match &w.lin {
            Lin::Bf16(b) => self.blas.gemm_bf16(x, b.ptr, y, rows, w.n, w.k, beta),
            Lin::Q4 { q, s, m } => {
                let (n_i, k_i) = (w.n as i32, w.k as i32);
                if rows == 1 {
                    unsafe {
                        launch(&self.k.gemv_q4, (w.n.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &self.stream,
                            kargs![q.ptr, s.ptr, m.ptr, x, y, n_i, k_i, beta])
                    }
                } else {
                    let deq = self.deq.as_ref().ok_or("sin búfer de descuantización")?;
                    // franjas de filas de W (columnas de y) que caben en el búfer; q [n][k/8] u32, s/m [n][k/128] f16
                    let ns = (deq.bytes / 2 / w.k).min(w.n);
                    let mut n0 = 0;
                    while n0 < w.n {
                        let nn = ns.min(w.n - n0);
                        let nn_i = nn as i32;
                        let (qp, sp, mp) = (q.at(n0 * w.k / 2), s.at(n0 * (w.k / 128) * 2), m.at(n0 * (w.k / 128) * 2));
                        unsafe {
                            launch(&self.k.dequant_q4, (2048, 1, 1), (256, 1, 1), 0, &self.stream, kargs![qp, sp, mp, deq.ptr, nn_i, k_i])?;
                        }
                        self.blas.gemm_bf16_ld(x, deq.ptr, y + (n0 * 4) as u64, rows, nn, w.k, w.n, beta)?;
                        n0 += nn;
                    }
                    let _ = n_i;
                    Ok(())
                }
            }
        }
    }

    /// lm_head sobre la última fila normalizada (xn) → logits.
    fn lm_head(&self) -> Result<()> {
        match &self.lm_head {
            Some(w) => self.linear(w, self.xn.ptr, self.logits.ptr, 1, 0.0),
            None => self.blas.gemm_bf16(self.xn.ptr, self.embed.ptr(), self.logits.ptr, 1, self.dims.v, self.dims.h, 0.0),
        }
    }

    /// RoPE con YaRN (factor 1 = sin escalar). Misma fórmula que transformers / py/raycull/qwen.py.
    pub fn set_yarn(&mut self, factor: f64) -> Result<()> {
        self.set_yarn_opts(factor, self.cfg.max_position_embeddings, 32.0, 1.0)
    }

    pub fn set_yarn_opts(&mut self, factor: f64, orig_max: usize, beta_fast: f64, beta_slow: f64) -> Result<()> {
        let (dim, base, orig) = (self.dims.d, self.cfg.rope_theta, orig_max as f64);
        let pos_freqs: Vec<f64> = (0..dim / 2).map(|i| base.powf((2 * i) as f64 / dim as f64)).collect();
        let (inv, att): (Vec<f32>, f64) = if factor <= 1.0 {
            (pos_freqs.iter().map(|p| (1.0 / p) as f32).collect(), 1.0)
        } else {
            let corr = |n_rot: f64| (dim as f64 * (orig / (n_rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln());
            let low = corr(beta_fast).floor().max(0.0);
            let mut high = corr(beta_slow).ceil().min(dim as f64 - 1.0);
            if low == high {
                high += 0.001;
            }
            let inv = pos_freqs
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                    let extra = 1.0 - ramp;
                    ((1.0 / (factor * p)) * (1.0 - extra) + (1.0 / p) * extra) as f32
                })
                .collect();
            (inv, 0.1 * factor.ln() + 1.0)
        };
        self.att = att as f32;
        self.graph = None; // `att` va como argumento escalar de los kernels capturados
        htod(self.inv_freq.ptr, &inv)
    }

    /// RoPE estilo Llama-3 (`rope_type = "llama3"`): conserva altas frecuencias, escala bajas por `factor`
    /// e interpola suavemente entre `orig_max / high_freq_factor` y `orig_max / low_freq_factor`.
    pub fn set_llama3_rope(&mut self, factor: f64, low_freq_factor: f64, high_freq_factor: f64, orig_max: usize) -> Result<()> {
        let (dim, base) = (self.dims.d, self.cfg.rope_theta);
        let low_wavelen = orig_max as f64 / low_freq_factor;
        let high_wavelen = orig_max as f64 / high_freq_factor;
        let inv: Vec<f32> = (0..dim / 2)
            .map(|i| {
                let f = 1.0 / base.powf((2 * i) as f64 / dim as f64);
                let wavelen = 2.0 * std::f64::consts::PI / f;
                let scaled = if wavelen < high_wavelen {
                    f
                } else if wavelen > low_wavelen {
                    f / factor
                } else {
                    let smooth = (orig_max as f64 / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
                    (1.0 - smooth) * (f / factor) + smooth * f
                };
                scaled as f32
            })
            .collect();
        self.att = 1.0;
        self.graph = None;
        htod(self.inv_freq.ptr, &inv)
    }

    /// Aplica el escalado RoPE declarado en `config.json` (`llama3`, `yarn`, `linear` o sin escalar).
    pub fn apply_config_rope(&mut self) -> Result<()> {
        match self.cfg.rope_scaling_parsed() {
            crate::config::RopeScaling::None => self.set_yarn(1.0),
            crate::config::RopeScaling::Linear { factor } => {
                let (dim, base) = (self.dims.d, self.cfg.rope_theta);
                let f = factor.max(1.0);
                let inv: Vec<f32> = (0..dim / 2)
                    .map(|i| (1.0 / (f * base.powf((2 * i) as f64 / dim as f64))) as f32)
                    .collect();
                self.att = 1.0;
                self.graph = None;
                htod(self.inv_freq.ptr, &inv)
            }
            crate::config::RopeScaling::Yarn { factor, orig_max, beta_fast, beta_slow } => {
                self.set_yarn_opts(factor, orig_max, beta_fast, beta_slow)
            }
            crate::config::RopeScaling::Llama3 { factor, low_freq_factor, high_freq_factor, orig_max } => {
                self.set_llama3_rope(factor, low_freq_factor, high_freq_factor, orig_max)
            }
        }
    }

    /// Inicia la prelectura doble búfer de las primeras capas residentes en RAM pinned (`--vram-layers`).
    /// Sin efecto (coste cero) cuando todas las capas residen en VRAM.
    pub(super) fn stage_begin(&self) -> Result<()> {
        let Some(st) = &self.weight_stage else { return Ok(()); };
        for (slot, hl) in self.host_layers.iter().take(st.slots.len()).enumerate() {
            st.ev_free[slot].record(&self.stream)?;
            st.copy.wait(&st.ev_free[slot])?;
            hl.copy_to_async(&st.slots[slot], &st.copy)?;
            st.ev_ready[slot].record(&st.copy)?;
        }
        Ok(())
    }

    /// Devuelve los pesos en VRAM de la capa `l` (residentes o en su ranura de staging tras esperar `ev_ready`).
    #[inline]
    pub(super) fn layer_prepare(&self, l: usize) -> Result<&LayerW> {
        if l < self.layers.len() {
            return Ok(&self.layers[l]);
        }
        let st = self.weight_stage.as_ref().expect("weight_stage activo para capas en RAM");
        let hi = l - self.layers.len();
        let slot = hi % st.slots.len();
        self.stream.wait(&st.ev_ready[slot])?;
        Ok(&st.slots[slot])
    }

    /// Libera la ranura de staging de la capa `l` y lanza la copia DMA de la capa `l + slots.len()` en el stream auxiliar.
    #[inline]
    pub(super) fn layer_release(&self, l: usize) -> Result<()> {
        if l < self.layers.len() {
            return Ok(());
        }
        let st = self.weight_stage.as_ref().expect("weight_stage activo para capas en RAM");
        let hi = l - self.layers.len();
        let n_slots = st.slots.len();
        let next_hi = hi + n_slots;
        if next_hi < self.host_layers.len() {
            let slot = hi % n_slots;
            st.ev_free[slot].record(&self.stream)?;
            st.copy.wait(&st.ev_free[slot])?;
            self.host_layers[next_hi].copy_to_async(&st.slots[slot], &st.copy)?;
            st.ev_ready[slot].record(&st.copy)?;
        }
        Ok(())
    }

    /// Une el stream DMA de pesos con el stream principal al final del bucle de capas (obligatorio para CUDA Graph).
    pub(super) fn stage_end(&self) -> Result<()> {
        let Some(st) = &self.weight_stage else { return Ok(()); };
        st.ev_join.record(&st.copy)?;
        self.stream.wait(&st.ev_join)
    }

    fn layer_cache(&self, l: usize) -> (u64, u64) {
        let per = self.dims.nkv * self.nmax * self.dims.d * 2;
        let (k, v) = (self.cache_k.as_ref().expect("caché completa"), self.cache_v.as_ref().expect("caché completa"));
        (k.at(l * per), v.at(l * per))
    }

    /// Procesa `ids` en las posiciones [start, start+C) con los kernels originales (prefill fp32 y decode con
    /// listas de tokens; referencia de E2). Devuelve el token siguiente (argmax).
    pub fn forward(&mut self, ids: &[u32], start: usize) -> Result<u32> {
        let c = ids.len();
        assert!(c <= self.cmax && start + c <= self.nmax);
        if self.cache_k.is_none() {
            return Err("forward necesita la caché completa (haz el prefill antes de activar los dos niveles)".into());
        }
        self.check_index()?;
        if self.dca.is_some() {
            return Err("forward (kernels originales) no implementa Dual Chunk Attention: usa prefill_with + step".into());
        }
        let dm = self.dims;
        let (h, nq, nkv, d, i_sz, v) = (dm.h, dm.nq, dm.nkv, dm.d, dm.i, dm.v);
        let (h_i, i_i, nmax_i, c_i, start_i) = (h as i32, i_sz as i32, self.nmax as i32, c as i32, start as i32);
        let eps = self.cfg.rms_norm_eps as f32;
        let ids_i: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
        htod(self.ids.ptr, &ids_i)?;
        let (idp, embp) = self.embed.prepare(ids, self.ids.ptr, self.iota.ptr);
        let s = &self.stream;
        let mut att_sum = (0f64, 0usize);
        unsafe {
            launch(&self.k.embed, (c as u32, 1, 1), (256, 1, 1), 0, s, kargs![idp, embp, self.x.ptr, h_i])?;
        }
        self.stage_begin()?;
        for l in 0..dm.nl {
            let lw = self.layer_prepare(l)?;
            let (ck, cv) = self.layer_cache(l);
            let null = 0u64;
            unsafe {
                launch(&self.k.rms, (c as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.x.ptr, lw.ln1.ptr, self.xn.ptr, h_i, eps])?;
            }
            self.linear(&lw.wqkv, self.xn.ptr, self.qkv.ptr, c, 0.0)?;
            let li = self.index.as_ref().and_then(|ix| ix.layers.iter().position(|&x| x == l));
            let (qpre_p, kpre_p) = match (&self.index, li) {
                (Some(ix), Some(_)) => (if c == 1 { ix.qpre.ptr } else { null }, ix.kpre.ptr),
                _ => (null, null),
            };
            let bqkv_p = lw.bqkv_ptr();
            unsafe {
                launch(&self.k.qkv, (c as u32, (nq + 2 * nkv) as u32, 1), (d as u32, 1, 1), 0, s,
                    kargs![self.qkv.ptr, bqkv_p, self.inv_freq.ptr, self.att, c_i, start_i, nmax_i, self.qrot.ptr, ck, cv, qpre_p, kpre_p,
                           null, 0i32, 0i32, null, 0i32, 0i32, 0i32, 0i32, 0i32, 1.0f32, 0i32])?;
            }
            if let (Some(ix), Some(li)) = (&self.index, li) {
                // códigos int4 de los tokens nuevos (todas las cabezas KV) y arrastre de k_{t-1}
                let carry = ix.carry.at(li * nkv * d * 4);
                for g in 0..nkv {
                    let u = li * nkv + g;
                    let (gi, codes, scales) = (g as i32, ix.codes.at(u * self.nmax * ix.cb), ix.scales.at(u * self.nmax * 2));
                    unsafe {
                        launch(&ix.f_codes, (c.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, s,
                            kargs![ix.kpre.ptr, carry, c_i, gi, start_i, ix.wp("phi_w1", u, dm.dphi() * 256), ix.wp("phi_b1", u, 256),
                                   ix.wp("phi_w2", u, 256 * ix.di), ix.wp("phi_b2", u, ix.di), ix.wp("k_mu", u, dm.dphi()), ix.wp("k_sd", u, dm.dphi()),
                                   codes, scales, null])?;
                    }
                }
                dtod_async(carry, ix.kpre.at((c - 1) * nkv * d * 4), nkv * d * 4, s)?;
            }
            if c > 1 {
                unsafe {
                    launch(&self.k.prefill, (c.div_ceil(64) as u32, nq as u32, 1), (64, 1, 1), 0, s,
                        kargs![self.qrot.ptr, ck, cv, c_i, start_i, nmax_i, self.attn_o.ptr])?;
                }
            } else {
                let t = start;
                let policy = self.ecfg.layers[l];
                let e = self.ecfg.clone();
                let nf = (t + 1).saturating_sub(e.window) / e.block;
                let local0 = nf * e.block;
                let pruned = local0 > e.sink
                    && (policy == LayerPolicy::Local || (policy == LayerPolicy::Memory && li.is_some()));
                let (toks, ntok) = if !pruned {
                    (0u64, t + 1)
                } else {
                    // selección por el índice: z = ψ(q), puntuación de los bloques lejanos [sink, local0), top-K
                    let (mut selp, mut k) = (0u64, 0usize);
                    if policy == LayerPolicy::Memory {
                        let ix = self.index.as_ref().unwrap();
                        let li = li.unwrap();
                        let u0 = li * nkv;
                        let n_far = local0 - e.sink;
                        let nb = n_far / e.block;
                        k = e.k_for_layer(l, nb).min(ix.kmax);
                        let (st_w1, st_mu) = ((dm.dpsi() * 256) as i64, dm.dpsi() as i64);
                        let (nf_i, ld, nb_i, k_i) = (n_far as i32, self.nmax as i64, nb as i32, k as i32);
                        unsafe {
                            launch(&ix.f_query, (nkv as u32, 1, 1), (256, 1, 1), 0, s,
                                kargs![ix.qpre.ptr, ix.wp("psi_w1", u0, dm.dpsi() * 256), ix.wp("psi_b1", u0, 256), ix.wp("psi_w2", u0, 256 * ix.di),
                                       ix.wp("psi_b2", u0, ix.di), ix.wp("q_mu", u0, dm.dpsi()), ix.wp("q_sd", u0, dm.dpsi()), st_w1, st_mu, ix.z.ptr, 0u64])?;
                            let codes0 = ix.codes.at((u0 * self.nmax + e.sink) * ix.cb);
                            let scales0 = ix.scales.at((u0 * self.nmax + e.sink) * 2);
                            launch(&ix.f_score, (nb.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, s,
                                kargs![codes0, scales0, ix.z.ptr, nf_i, ld, ix.bs.ptr, 0u64])?;
                            launch(&ix.f_radix, (nkv as u32, 1, 1), (512, 1, 1), 0, s, kargs![ix.bs.ptr, nb_i, k_i, ix.sel.ptr, ix.thr.ptr])?;
                        }
                        selp = ix.sel.ptr;
                    }
                    // una lista de tokens por cabeza KV: sumidero + bloques elegidos + región local
                    for g in 0..nkv {
                        let selg = if selp != 0 { selp + (g * k * 4) as u64 } else { 0 };
                        let (k_i, s_i, base_i, sink_i, l0_i, t_i) = (k as i32, e.block as i32, e.sink as i32, e.sink as i32, local0 as i32, t as i32);
                        let dst = self.toks.at(g * self.nmax * 4);
                        unsafe {
                            launch(&self.k.toklist, (1, 1, 1), (256, 1, 1), 0, s, kargs![selg, k_i, s_i, base_i, sink_i, l0_i, t_i, dst, self.ntok.ptr])?;
                        }
                    }
                    let n = e.sink + k * e.block + (t + 1 - local0);
                    att_sum.0 += n as f64 / (t + 1) as f64;
                    att_sum.1 += 1;
                    (self.toks.ptr, n)
                };
                let tps = (ntok.div_ceil(self.max_splits)).max(64);
                let splits = ntok.div_ceil(tps);
                let (ntok_i, tps_i, sp_i, stride_i) = (ntok as i32, tps as i32, splits as i32, self.nmax as i32);
                let lse_null = 0u64;
                unsafe {
                    launch(&self.k.decode, (splits as u32, nkv as u32, 1), (128, 1, 1), 0, s,
                        kargs![self.qrot.ptr, ck, cv, nmax_i, toks, stride_i, ntok_i, tps_i, self.pm.ptr, self.pl.ptr, self.pacc.ptr])?;
                    launch(&self.k.reduce, (nq as u32, 1, 1), (d as u32, 1, 1), 0, s,
                        kargs![self.pm.ptr, self.pl.ptr, self.pacc.ptr, sp_i, self.attn_o.ptr, lse_null])?;
                }
            }
            self.linear(&lw.wo, self.attn_o.ptr, self.x.ptr, c, 1.0)?;
            unsafe {
                launch(&self.k.rms, (c as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.x.ptr, lw.ln2.ptr, self.xn.ptr, h_i, eps])?;
            }
            self.linear(&lw.wgu, self.xn.ptr, self.gu.ptr, c, 0.0)?;
            let rows = c as i32;
            unsafe {
                launch(&self.k.silu, (((c * i_sz).div_ceil(256)).min(4096) as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.gu.ptr, self.act.ptr, i_i, rows])?;
            }
            self.linear(&lw.wd, self.act.ptr, self.x.ptr, c, 1.0)?;
            self.layer_release(l)?;
        }
        self.stage_end()?;
        if att_sum.1 > 0 {
            self.last_attended = att_sum.0 / att_sum.1 as f64;
        }
        let last = self.x.at((c - 1) * h * 4);
        let v_i = v as i32;
        unsafe {
            launch(&self.k.rms, (1, 1, 1), (256, 1, 1), 0, s, kargs![last, self.norm.ptr, self.xn.ptr, h_i, eps])?;
        }
        self.lm_head()?;
        unsafe {
            launch(&self.k.argmax, (1, 1, 1), (1024, 1, 1), 0, s, kargs![self.logits.ptr, v_i, self.amax.ptr])?;
        }
        s.sync()?;
        let mut out = [0i32; 1];
        dtoh(&mut out, self.amax.ptr)?;
        Ok(out[0] as u32)
    }

    /// Prefill por trozos de `cmax` tokens desde la posición 0 (kernels originales). Devuelve el primer token.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<u32> {
        let mut next = 0;
        for (i, ch) in ids.chunks(self.cmax).enumerate() {
            next = self.forward(ch, i * self.cmax)?;
        }
        Ok(next)
    }

    /// Rellena la caché KV (y el índice, si lo hay) con datos sintéticos, para medir el decode a contexto
    /// largo sin pagar el prefill (el coste del decode no depende de los valores).
    pub fn fill_synthetic(&mut self, gpu: &Gpu) -> Result<()> {
        let misc = gpu.module(MISC_CUBIN)?;
        let tok = gpu.module(TOKIDX_CUBIN)?;
        let (fh, fi) = (misc.func("fill_uniform_half")?, tok.func("fill_i8")?);
        let s = &self.stream;
        unsafe {
            if let (Some(ck), Some(cv)) = (&self.cache_k, &self.cache_v) {
                let nh = (ck.bytes / 2) as u64;
                launch(&fh, (4096, 1, 1), (256, 1, 1), 0, s, kargs![ck.ptr, nh, -1.0f32, 1.0f32, 1u32])?;
                launch(&fh, (4096, 1, 1), (256, 1, 1), 0, s, kargs![cv.ptr, nh, -1.0f32, 1.0f32, 2u32])?;
            }
            if let Some(t) = &self.tier {
                let nh = (t.kv.bytes / 2) as u64;
                launch(&fh, (4096, 1, 1), (256, 1, 1), 0, s, kargs![t.kv.ptr, nh, -1.0f32, 1.0f32, 5u32])?;
                let n8v = t.hot8_v.bytes as u64;
                launch(&fi, (4096, 1, 1), (256, 1, 1), 0, s, kargs![t.hot8_v.ptr, n8v, 6u32])?;
                memset_async(t.hsc_v.ptr, 0, t.hsc_v.bytes, s)?;
                if let (Some(hk8), Some(hsk)) = (&t.hot8_k, &t.hsc_k) {
                    let n8k = hk8.bytes as u64;
                    launch(&fi, (4096, 1, 1), (256, 1, 1), 0, s, kargs![hk8.ptr, n8k, 7u32])?;
                    memset_async(hsk.ptr, 0, hsk.bytes, s)?;
                }
                if let Some(hk16) = &t.hot16_k {
                    let n16 = (hk16.bytes / 2) as u64;
                    launch(&fh, (4096, 1, 1), (256, 1, 1), 0, s, kargs![hk16.ptr, n16, -1.0f32, 1.0f32, 8u32])?;
                }
            }
            if let Some(ix) = &self.index {
                let nc = ix.codes.bytes as u64;
                let ns = (ix.scales.bytes / 2) as u64;
                launch(&fi, (4096, 1, 1), (256, 1, 1), 0, s, kargs![ix.codes.ptr, nc, 3u32])?;
                launch(&fh, (4096, 1, 1), (256, 1, 1), 0, s, kargs![ix.scales.ptr, ns, 0.005f32, 0.02f32, 4u32])?;
                if let Some(sec) = &ix.sectors {
                    if sec.ticket.is_some() {
                        let nlo = sec.sec_lo.bytes as u64;
                        launch(&fi, (4096, 1, 1), (256, 1, 1), 0, s, kargs![sec.sec_lo.ptr, nlo, 9u32])?;
                        launch(&fi, (4096, 1, 1), (256, 1, 1), 0, s, kargs![sec.sec_hi.ptr, nlo, 10u32])?;
                        let sc_host = vec![0.01f32; sec.sec_sc.bytes / 4];
                        htod(sec.sec_sc.ptr, &sc_host)?;
                    }
                }
            }
        }
        if self.index.as_ref().and_then(|ix| ix.sectors.as_ref()).is_some() {
            self.build_sectors_from_codes(self.nmax)?;
        }
        s.sync()?;
        if let Some(t) = &mut self.tier {
            t.fill_synthetic_arena();
        }
        Ok(())
    }

    /// Copia del arrastre del índice (k_{t-1} pre-RoPE por capa y cabeza), para rebobinar a una posición
    /// (varias preguntas sobre el mismo documento: las posiciones siguientes se reescriben, el arrastre no).
    pub fn index_carry_save(&self) -> Result<Vec<u8>> {
        let ix = self.index.as_ref().ok_or("sin índice")?;
        self.stream.sync()?;
        self.side.sync()?;
        let mut v = vec![0u8; ix.carry.bytes];
        dtoh(&mut v, ix.carry.ptr)?;
        Ok(v)
    }

    pub fn index_carry_restore(&self, v: &[u8]) -> Result<()> {
        let ix = self.index.as_ref().ok_or("sin índice")?;
        self.stream.sync()?;
        self.side.sync()?;
        htod(ix.carry.ptr, v)
    }

    /// Bytes de la tabla de embeddings residentes en RAM normal (0 si vive en VRAM).
    pub fn embed_ram_bytes(&self) -> usize {
        match &self.embed {
            Embed::Dev(_) => 0,
            Embed::Host { data, .. } => data.len(),
        }
    }

    /// Bytes totales de RAM bloqueada (pinned): nivel frío en RAM + capas de pesos en streaming.
    pub fn pinned_ram_bytes(&self) -> usize {
        self.tier.as_ref().map(|t| t.pinned_bytes()).unwrap_or(0) + self.host_weight_bytes
    }

    /// Logits del último forward (f32, vocabulario completo).
    pub fn read_logits(&self) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.dims.v];
        dtoh(&mut v, self.logits.ptr)?;
        Ok(v)
    }
}
