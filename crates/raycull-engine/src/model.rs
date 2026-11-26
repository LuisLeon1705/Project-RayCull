//! Forward de Qwen2 en GPU (hito E2): prefill por trozos y decode, con política de atención por capa.
//!
//! - Pesos bf16 desde safetensors; QKV y gate/up fusionados al cargar (una GEMM cada uno).
//! - Flujo residual fp32; o_proj y down_proj acumulan sobre el residual (beta = 1 en cuBLAS).
//! - Atención: prefill causal (kernel propio, fp32) y decode split-K sobre una lista de tokens opcional
//!   (densa = todos; Memory = sumidero + bloques elegidos + ventana local).
use crate::config::{EngineConfig, LayerPolicy, ModelConfig};
use crate::tier::Tier;
use raycull_cuda::*;
use safetensors::SafeTensors;
use std::path::Path;

mod decode;
mod prefill;
pub use prefill::{PrefillMode, PrefillStats};

pub struct LayerW {
    pub wqkv: DevBuf,
    pub bqkv: DevBuf,
    pub wo: DevBuf,
    pub wgu: DevBuf,
    pub wd: DevBuf,
    pub ln1: DevBuf,
    pub ln2: DevBuf,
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
    prefill_tc: Func,
}

/// Índice por token en GPU (pesos exportados por `py/phase1.py export-tok`, formato raycull-tokidx-v1).
pub struct TokIndexGpu {
    pub layers: Vec<usize>,
    w: std::collections::HashMap<String, DevBuf>,
    codes: DevBuf,  // [Lidx][NKV][Nmax][8 B]
    scales: DevBuf, // [Lidx][NKV][Nmax] f16
    carry: DevBuf,  // [Lidx][NKV][64] f32 (k pre-RoPE del token anterior al trozo)
    kpre: DevBuf,   // [cmax][NKV][64]
    qpre: DevBuf,   // [cmax][NQ][64] (decode: fila 0; prefill disperso: el trozo)
    z: DevBuf,      // [NKV][16]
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
}

impl TokIndexGpu {
    pub fn load(gpu: &Gpu, file: &Path, nmax: usize, cmax: usize, keep: f64) -> Result<Self> {
        let f = std::fs::File::open(file)?;
        let mmap = unsafe { memmap2::Mmap::map(&f)? };
        let (_, meta) = SafeTensors::read_metadata(&mmap)?;
        let md = meta.metadata().clone().unwrap_or_default();
        if md.get("format").map(|s| s.as_str()) != Some("raycull-tokidx-v1") {
            return Err("índice: formato desconocido (se espera raycull-tokidx-v1)".into());
        }
        let layers: Vec<usize> = serde_json::from_str(md.get("layers").ok_or("índice sin 'layers'")?)?;
        let st = SafeTensors::deserialize(&mmap)?;
        let mut w = std::collections::HashMap::new();
        for n in ["phi_w1", "phi_b1", "phi_w2", "phi_b2", "psi_w1", "psi_b1", "psi_w2", "psi_b2", "k_mu", "k_sd", "q_mu", "q_sd"] {
            w.insert(n.to_string(), upload(gpu, bytes(&st, n)?)?);
        }
        let li = layers.len();
        let kmax = ((nmax / 16) as f64 * keep).ceil() as usize + 2;
        let m = gpu.module(TOKIDX_CUBIN)?;
        Ok(Self {
            codes: gpu.alloc(li * 2 * nmax * 8)?,
            scales: gpu.alloc(li * 2 * nmax * 2)?,
            carry: gpu.alloc(li * 2 * 64 * 4)?,
            kpre: gpu.alloc(cmax * 2 * 64 * 4)?,
            qpre: gpu.alloc(cmax.max(1) * 14 * 64 * 4)?,
            z: gpu.alloc(2 * 16 * 4)?,
            bs: gpu.alloc(2 * (nmax / 16) * 4)?,
            sel: gpu.alloc(2 * kmax * 4)?,
            thr: gpu.alloc(2 * 4)?,
            kmax,
            f_codes: m.func("tok_codes_i4")?,
            f_query: m.func("tok_query")?,
            f_score: m.func("tok_scores_i4_ld")?,
            f_radix: m.func("radix_topk")?,
            f_radix_dyn: m.func("radix_topk_dyn")?,
            f_mlp1: m.func("tok_mlp1")?,
            f_mlp2: m.func("tok_mlp2")?,
            hid: gpu.alloc(2 * 256 * 4)?,
            f_qbatch: m.func("tok_query_batch")?,
            f_tscore: m.func("tok_scores_tiles")?,
            f_toprows: m.func("bucket_topk_rows")?,
            layers,
            w,
        })
    }
    fn wp(&self, name: &str, u: usize, per_unit: usize) -> u64 {
        self.w[name].at(u * per_unit * 4)
    }
}

pub struct Qwen2 {
    pub cfg: ModelConfig,
    pub ecfg: EngineConfig,
    pub stream: Stream,
    blas: Blas,
    k: Kern,
    embed: DevBuf,
    norm: DevBuf,
    pub layers: Vec<LayerW>,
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
    dynb: DevBuf,      // StepDyn
    io_in: HostBuf,    // mapeado: token, pos, seq
    io_out: HostBuf,   // mapeado: token, seq, error del buzón
    ntok2: DevBuf,     // nº de tokens por cabeza KV de la capa en curso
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

impl Qwen2 {
    /// Carga el modelo y reserva la caché KV para `nmax` posiciones y trozos de prefill de `cmax` tokens.
    pub fn load(gpu: &Gpu, dir: &Path, ecfg: EngineConfig, nmax: usize, cmax: usize) -> Result<Self> {
        Self::load_opts(gpu, dir, ecfg, nmax, cmax, true)
    }

    /// Como `load`; con `alloc_cache = false` no reserva la caché completa (para usar solo los dos niveles).
    pub fn load_opts(gpu: &Gpu, dir: &Path, ecfg: EngineConfig, nmax: usize, cmax: usize, alloc_cache: bool) -> Result<Self> {
        let cfg = ModelConfig::load(dir)?;
        assert_eq!((cfg.head_dim(), cfg.num_key_value_heads, cfg.group()), (64, 2, 7), "kernels compilados para D=64, 2 KV, G=7");
        let f = std::fs::File::open(dir.join("model.safetensors"))?;
        let mmap = unsafe { memmap2::Mmap::map(&f)? };
        let st = SafeTensors::deserialize(&mmap)?;
        let mut layers = Vec::new();
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}.");
            let cat = |names: &[&str]| -> Result<Vec<u8>> {
                let mut v = Vec::new();
                for n in names {
                    v.extend_from_slice(bytes(&st, &format!("{p}{n}"))?);
                }
                Ok(v)
            };
            layers.push(LayerW {
                wqkv: upload(gpu, &cat(&["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"])?)?,
                bqkv: upload(gpu, &cat(&["self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"])?)?,
                wo: upload(gpu, bytes(&st, &format!("{p}self_attn.o_proj.weight"))?)?,
                wgu: upload(gpu, &cat(&["mlp.gate_proj.weight", "mlp.up_proj.weight"])?)?,
                wd: upload(gpu, bytes(&st, &format!("{p}mlp.down_proj.weight"))?)?,
                ln1: upload(gpu, bytes(&st, &format!("{p}input_layernorm.weight"))?)?,
                ln2: upload(gpu, bytes(&st, &format!("{p}post_attention_layernorm.weight"))?)?,
            });
        }
        let embed = upload(gpu, bytes(&st, "model.embed_tokens.weight")?)?;
        let norm = upload(gpu, bytes(&st, "model.norm.weight")?)?;
        let m = gpu.module(MODEL_CUBIN)?;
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
            prefill_tc: m.func("attn_prefill_tc")?,
        };
        let stream = Stream::new()?;
        let blas = Blas::new(&stream)?;
        let ws = gpu.alloc(32 << 20)?;
        blas.set_workspace(&ws)?;
        let (h, nq, d, i_sz, v) = (cfg.hidden_size, cfg.num_attention_heads, 64usize, cfg.intermediate_size, cfg.vocab_size);
        let nl = cfg.num_hidden_layers;
        let kv_bytes = nl * 2 * nmax * d * 2;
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
            ntok2: gpu.alloc(16)?,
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
            inv_freq: gpu.alloc(32 * 4)?,
            ids: gpu.alloc(cmax * 4)?,
            x: gpu.alloc(cmax * h * 4)?,
            xn: gpu.alloc(cmax * i_sz.max(h) * 2)?,
            qkv: gpu.alloc(cmax * (nq + 4) * d * 4)?,
            qrot: gpu.alloc(cmax * nq * d * 4)?,
            attn_o: gpu.alloc(cmax * nq * d * 2)?,
            gu: gpu.alloc(cmax * 2 * i_sz * 4)?,
            act: gpu.alloc(cmax * i_sz * 2)?,
            logits: gpu.alloc(v * 4)?,
            amax: gpu.alloc(4)?,
            pm: gpu.alloc(nq * max_splits * 4)?,
            pl: gpu.alloc(nq * max_splits * 4)?,
            pacc: gpu.alloc(nq * max_splits * d * 4)?,
            lse: gpu.alloc(nq * 4)?,
            toks: gpu.alloc(2 * nmax * 4)?,
            ntok: gpu.alloc(4)?,
            max_splits,
            cfg,
            ecfg,
            stream,
            blas,
            k,
            embed,
            norm,
            layers,
            nmax,
            att: 1.0,
            cmax,
            last_attended: 1.0,
            index: None,
        };
        let mut me = s;
        me.set_yarn(1.0)?;
        Ok(me)
    }

    /// RoPE con YaRN (factor 1 = sin escalar). Misma fórmula que transformers / py/raycull/qwen.py.
    pub fn set_yarn(&mut self, factor: f64) -> Result<()> {
        let (dim, base, orig) = (64usize, self.cfg.rope_theta, self.cfg.max_position_embeddings as f64);
        let pos_freqs: Vec<f64> = (0..dim / 2).map(|i| base.powf((2 * i) as f64 / dim as f64)).collect();
        let (inv, att): (Vec<f32>, f64) = if factor <= 1.0 {
            (pos_freqs.iter().map(|p| (1.0 / p) as f32).collect(), 1.0)
        } else {
            let corr = |n_rot: f64| (dim as f64 * (orig / (n_rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln());
            let low = corr(32.0).floor().max(0.0);
            let mut high = corr(1.0).ceil().min(dim as f64 - 1.0);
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

    fn layer_cache(&self, l: usize) -> (u64, u64) {
        let per = 2 * self.nmax * 64 * 2;
        let (k, v) = (self.cache_k.as_ref().expect("caché completa"), self.cache_v.as_ref().expect("caché completa"));
        (k.at(l * per), v.at(l * per))
    }

    /// Procesa `ids` en las posiciones [start, start+C). Devuelve el token siguiente (argmax).
    pub fn forward(&mut self, ids: &[u32], start: usize) -> Result<u32> {
        let c = ids.len();
        assert!(c <= self.cmax && start + c <= self.nmax);
        if self.cache_k.is_none() {
            return Err("forward necesita la caché completa (haz el prefill antes de activar los dos niveles)".into());
        }
        let (h, nq, i_sz, v) = (self.cfg.hidden_size, self.cfg.num_attention_heads, self.cfg.intermediate_size, self.cfg.vocab_size);
        let (h_i, i_i, nmax_i, c_i, start_i) = (h as i32, i_sz as i32, self.nmax as i32, c as i32, start as i32);
        let eps = self.cfg.rms_norm_eps as f32;
        let ids_i: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
        htod(self.ids.ptr, &ids_i)?;
        let s = &self.stream;
        let mut att_sum = (0f64, 0usize);
        unsafe {
            launch(&self.k.embed, (c as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.ids.ptr, self.embed.ptr, self.x.ptr, h_i])?;
        }
        for l in 0..self.cfg.num_hidden_layers {
            let lw = &self.layers[l];
            let (ck, cv) = self.layer_cache(l);
            let null = 0u64;
            unsafe {
                launch(&self.k.rms, (c as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.x.ptr, lw.ln1.ptr, self.xn.ptr, h_i, eps])?;
            }
            self.blas.gemm_bf16(self.xn.ptr, lw.wqkv.ptr, self.qkv.ptr, c, (nq + 4) * 64, h, 0.0)?;
            let li = self.index.as_ref().and_then(|ix| ix.layers.iter().position(|&x| x == l));
            let (qpre_p, kpre_p) = match (&self.index, li) {
                (Some(ix), Some(_)) => (if c == 1 { ix.qpre.ptr } else { null }, ix.kpre.ptr),
                _ => (null, null),
            };
            unsafe {
                launch(&self.k.qkv, (c as u32, (nq + 4) as u32, 1), (64, 1, 1), 0, s,
                    kargs![self.qkv.ptr, lw.bqkv.ptr, self.inv_freq.ptr, self.att, c_i, start_i, nmax_i, self.qrot.ptr, ck, cv, qpre_p, kpre_p,
                           null, 0i32, 0i32, null, 0i32, 0i32, 0i32])?;
            }
            if let (Some(ix), Some(li)) = (&self.index, li) {
                // códigos int4 de los tokens nuevos (ambas cabezas) y arrastre de k_{t-1}
                let carry = ix.carry.at(li * 2 * 64 * 4);
                for g in 0..2usize {
                    let u = li * 2 + g;
                    let (gi, codes, scales) = (g as i32, ix.codes.at(u * self.nmax * 8), ix.scales.at(u * self.nmax * 2));
                    unsafe {
                        launch(&ix.f_codes, (c.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, s,
                            kargs![ix.kpre.ptr, carry, c_i, gi, start_i, ix.wp("phi_w1", u, 128 * 256), ix.wp("phi_b1", u, 256),
                                   ix.wp("phi_w2", u, 256 * 16), ix.wp("phi_b2", u, 16), ix.wp("k_mu", u, 128), ix.wp("k_sd", u, 128), codes, scales, null])?;
                    }
                }
                dtod_async(carry, ix.kpre.at((c - 1) * 2 * 64 * 4), 2 * 64 * 4, s)?;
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
                        let u0 = li * 2;
                        let n_far = local0 - e.sink;
                        let nb = n_far / e.block;
                        k = ((nb as f64 * e.keep).round() as usize).clamp(1, nb.min(ix.kmax));
                        let (st_w1, st_mu) = ((448 * 256) as i64, 448i64);
                        let (nf_i, ld, nb_i, k_i) = (n_far as i32, self.nmax as i64, nb as i32, k as i32);
                        unsafe {
                            launch(&ix.f_query, (2, 1, 1), (256, 1, 1), 0, s,
                                kargs![ix.qpre.ptr, ix.wp("psi_w1", u0, 448 * 256), ix.wp("psi_b1", u0, 256), ix.wp("psi_w2", u0, 256 * 16),
                                       ix.wp("psi_b2", u0, 16), ix.wp("q_mu", u0, 448), ix.wp("q_sd", u0, 448), st_w1, st_mu, ix.z.ptr, 0u64])?;
                            let codes0 = ix.codes.at((u0 * self.nmax + e.sink) * 8);
                            let scales0 = ix.scales.at((u0 * self.nmax + e.sink) * 2);
                            launch(&ix.f_score, (nb.div_ceil(256) as u32, 2, 1), (256, 1, 1), 0, s,
                                kargs![codes0, scales0, ix.z.ptr, nf_i, ld, ix.bs.ptr, 0u64])?;
                            launch(&ix.f_radix, (2, 1, 1), (512, 1, 1), 0, s, kargs![ix.bs.ptr, nb_i, k_i, ix.sel.ptr, ix.thr.ptr])?;
                        }
                        selp = ix.sel.ptr;
                    }
                    // una lista de tokens por cabeza KV: sumidero + bloques elegidos + región local
                    for g in 0..self.cfg.num_key_value_heads {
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
                    launch(&self.k.decode, (splits as u32, 2, 1), (128, 1, 1), 0, s,
                        kargs![self.qrot.ptr, ck, cv, nmax_i, toks, stride_i, ntok_i, tps_i, self.pm.ptr, self.pl.ptr, self.pacc.ptr])?;
                    launch(&self.k.reduce, (nq as u32, 1, 1), (64, 1, 1), 0, s,
                        kargs![self.pm.ptr, self.pl.ptr, self.pacc.ptr, sp_i, self.attn_o.ptr, lse_null])?;
                }
            }
            self.blas.gemm_bf16(self.attn_o.ptr, lw.wo.ptr, self.x.ptr, c, h, nq * 64, 1.0)?;
            unsafe {
                launch(&self.k.rms, (c as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.x.ptr, lw.ln2.ptr, self.xn.ptr, h_i, eps])?;
            }
            self.blas.gemm_bf16(self.xn.ptr, lw.wgu.ptr, self.gu.ptr, c, 2 * i_sz, h, 0.0)?;
            let rows = c as i32;
            unsafe {
                launch(&self.k.silu, (((c * i_sz).div_ceil(256)).min(4096) as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.gu.ptr, self.act.ptr, i_i, rows])?;
            }
            self.blas.gemm_bf16(self.act.ptr, lw.wd.ptr, self.x.ptr, c, h, i_sz, 1.0)?;
        }
        if att_sum.1 > 0 {
            self.last_attended = att_sum.0 / att_sum.1 as f64;
        }
        let last = self.x.at((c - 1) * h * 4);
        let v_i = v as i32;
        unsafe {
            launch(&self.k.rms, (1, 1, 1), (256, 1, 1), 0, s, kargs![last, self.norm.ptr, self.xn.ptr, h_i, eps])?;
        }
        self.blas.gemm_bf16(self.xn.ptr, self.embed.ptr, self.logits.ptr, 1, v, h, 0.0)?;
        unsafe {
            launch(&self.k.argmax, (1, 1, 1), (1024, 1, 1), 0, s, kargs![self.logits.ptr, v_i, self.amax.ptr])?;
        }
        s.sync()?;
        let mut out = [0i32; 1];
        dtoh(&mut out, self.amax.ptr)?;
        Ok(out[0] as u32)
    }

    /// Prefill por trozos de `cmax` tokens desde la posición 0. Devuelve el primer token generado.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<u32> {
        let mut next = 0;
        for (i, ch) in ids.chunks(self.cmax).enumerate() {
            next = self.forward(ch, i * self.cmax)?;
        }
        Ok(next)
    }

    /// Rellena la caché KV (y el índice, si lo hay) con datos sintéticos hasta la posición `n`, para medir
    /// el decode a contexto largo sin pagar el prefill (el coste del decode no depende de los valores).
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
            }
            if let Some(ix) = &self.index {
                let nc = ix.codes.bytes as u64;
                let ns = (ix.scales.bytes / 2) as u64;
                launch(&fi, (4096, 1, 1), (256, 1, 1), 0, s, kargs![ix.codes.ptr, nc, 3u32])?;
                launch(&fh, (4096, 1, 1), (256, 1, 1), 0, s, kargs![ix.scales.ptr, ns, 0.005f32, 0.02f32, 4u32])?;
            }
        }
        s.sync()?;
        if let Some(t) = &mut self.tier {
            t.fill_synthetic_arena();
        }
        Ok(())
    }

    /// Logits del último forward (f32, vocabulario completo).
    pub fn read_logits(&self) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.cfg.vocab_size];
        dtoh(&mut v, self.logits.ptr)?;
        Ok(v)
    }
}
