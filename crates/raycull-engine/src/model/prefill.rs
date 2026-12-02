//! Prefill por trozos con tensor cores y VRAM acotada.
//!
//! Cada trozo de `cmax` tokens pasa por todas las capas. K/V se escriben en la caché completa (VRAM) o, con dos
//! niveles, en el anillo (VRAM) y el arena (RAM; las teselas del trozo se construyen en VRAM y se copian con una
//! copia 2D por capa). Los códigos int4 del índice se escriben a la vez en VRAM.
//!
//! La atención del trozo (`attn_prefill_tc`, mma bf16) recorre una lista virtual de bloques de 16 tokens:
//!   sumidero · lejanos [sink, F) · locales [F, fila],  F = inicio de la región local del primer token.
//! - `Dense`: todos los lejanos. Con dos niveles se traen del arena por segmentos de `SEG` bloques a un búfer
//!   fijo; el estado online (o, m, l) se acumula entre segmentos (fusión LSE): VRAM constante a cualquier contexto.
//! - `Sparse`: en las capas Memory con índice, cada tesela de 64 consultas atiende solo los bloques lejanos con
//!   mayor max_{q∈tesela} max_{t∈bloque} z_q·c_t (`prefill_top_blocks` fijos, o la fracción `pkeep`). Con dos
//!   niveles solo esos bloques se reúnen del arena (`gather_tiles`): VRAM constante y tráfico lineal en N.
//! - Dual Chunk Attention (si está activa): cada región (mismo trozo / anterior / anteriores) se atiende con su
//!   variante de q, en llamadas que acumulan el mismo estado.
use super::*;
use crate::tier::{arena_tile_offset, klo_bytes, klo_tile_offset, kst_bytes, kst_group_offset, tile_bytes, KGRP, RING};

/// Bloques lejanos por segmento en el prefill denso con dos niveles (64K tokens; RAYCULL_SEG lo cambia en pruebas).
fn seg_blocks() -> usize {
    std::env::var("RAYCULL_SEG").ok().and_then(|v| v.parse().ok()).unwrap_or(4096)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PrefillMode {
    /// Kernel fp32 original (E2), solo con caché completa.
    Fp32,
    /// Tensor cores, atención causal completa.
    Dense,
    /// Tensor cores, bloques lejanos elegidos por el índice en las capas Memory.
    Sparse,
}

impl PrefillMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "fp32" => Some(Self::Fp32),
            "dense" | "densa" => Some(Self::Dense),
            "sparse" | "dispersa" => Some(Self::Sparse),
            _ => None,
        }
    }
}

pub(super) struct PrefillBufs {
    sparse: bool,
    seg: Vec<DevBuf>,      // 2 × [SEG][NKV][TILE]: segmentos del lejano (solo denso con dos niveles)
    cstg: Option<DevBuf>,  // [NKV][teselas][ktmax][TILE]: bloques elegidos reunidos (solo disperso con dos niveles)
    tiles: Option<DevBuf>, // teselas del trozo [cmax/16][NKV][TILE], se copian al arena por capa
    // estadísticas de K (tesela v4) que acompañan a seg / cstg / tiles: [grupo][NKV][KST] y [NKV][teselas][ktmax][KST]
    kseg: Vec<DevBuf>,
    kcstg: Option<DevBuf>,
    ktiles: Option<DevBuf>,
    // 4 bits bajos de K para capas K8 (solo si el nivel tiene alguna capa K8): [SEG|teselas·ktmax|cmax/16][NKV][KLO_BYTES]
    kloseg: Vec<DevBuf>,
    klocstg: Option<DevBuf>,
    klotiles: Option<DevBuf>,
    st: Option<DevBuf>,    // estado online [cmax][NQ][D+2] entre llamadas (DCA o segmentos)
    zb: Option<DevBuf>,    // [NKV][cmax][di] (solo disperso)
    tsc: Option<DevBuf>,   // [NKV][teselas][nbmax] (solo disperso)
    tsel: Option<DevBuf>,  // [NKV][teselas][ktmax] (solo disperso)
    tthr: Option<DevBuf>,  // [NKV][teselas] (solo disperso)
    ids_stage: HostBuf,    // [cmax] i32 pinned para htod_async sin cuCtxSynchronize
    ktmax: usize,
    copy: Stream,
    ev_copied: [Event; 2],
    ev_free: [Event; 2],
    ev_chunk: Event,
    ev_embed: Event,
}

impl PrefillBufs {
    fn bytes(&self) -> usize {
        let opt = |b: &Option<DevBuf>| b.as_ref().map(|x| x.bytes).unwrap_or(0);
        self.seg.iter().map(|b| b.bytes).sum::<usize>()
            + self.kseg.iter().map(|b| b.bytes).sum::<usize>()
            + self.kloseg.iter().map(|b| b.bytes).sum::<usize>()
            + opt(&self.cstg)
            + opt(&self.kcstg)
            + opt(&self.klocstg)
            + opt(&self.tiles)
            + opt(&self.ktiles)
            + opt(&self.klotiles)
            + opt(&self.st)
            + opt(&self.zb)
            + opt(&self.tsc)
            + opt(&self.tsel)
            + opt(&self.tthr)
    }
}

/// Estadísticas del último prefill.
#[derive(Clone, Debug, Default)]
pub struct PrefillStats {
    pub tokens: usize,
    pub seconds: f64,
    /// Fracción media de bloques lejanos atendidos por las teselas (1 en denso).
    pub far_kept: f64,
    /// VRAM de los búferes del prefill (bytes).
    pub buf_bytes: usize,
}

/// Una llamada al kernel de atención: rango de bloques virtuales, rango de posiciones de clave y variante de q.
struct Call {
    vb: (i32, i32),
    kp: (i32, i32),
    qv: usize,
    seg: Option<usize>, // segmento del lejano que necesita copiado (denso con dos niveles)
}

impl Qwen2 {
    fn ensure_prefill_bufs(&mut self, gpu: &Gpu, sparse: bool, pkeep: f64) -> Result<()> {
        let nbmax = (self.nmax / 16).max(1);
        let ktmax = if sparse { self.ecfg.prefill_kmax_for(self.nmax, pkeep) } else { 0 };
        let tiles = self.cmax.div_ceil(64);
        let dm = self.dims;
        let (nkv, tile, kst, klob) = (dm.nkv, tile_bytes(dm.d), kst_bytes(dm.d), klo_bytes(dm.d));
        let tiered = self.tier.is_some();
        let has_k8 = self.tier.as_ref().map(|t| t.nk8 > 0).unwrap_or(false);
        let dense_tiered = tiered && !sparse;
        let sparse_tiered = tiered && sparse;
        let need_st = self.dca.is_some() || dense_tiered;
        assert!(!tiered || self.cmax % KGRP == 0, "con dos niveles el trozo de prefill debe ser múltiplo de {KGRP}");
        if let Some(pf) = &self.pf {
            if pf.sparse == sparse
                && pf.ktmax >= ktmax
                && pf.seg.is_empty() != dense_tiered
                && pf.cstg.is_some() == sparse_tiered
                && pf.tiles.is_some() == tiered
                && pf.klotiles.is_some() == (tiered && has_k8)
                && pf.st.is_some() == need_st
            {
                return Ok(());
            }
        }
        self.pf = None; // libera los anteriores antes de reservar
        let di = self.index.as_ref().map(|ix| ix.di).unwrap_or(16);
        self.pf = Some(PrefillBufs {
            sparse,
            seg: if dense_tiered { vec![gpu.alloc(seg_blocks() * nkv * tile)?, gpu.alloc(seg_blocks() * nkv * tile)?] } else { Vec::new() },
            cstg: if sparse_tiered { Some(gpu.alloc(nkv * tiles * ktmax * tile)?) } else { None },
            tiles: if tiered { Some(gpu.alloc(self.cmax.div_ceil(16) * nkv * tile)?) } else { None },
            kseg: if dense_tiered {
                let n = (seg_blocks() / 4 + 2) * nkv * kst;
                vec![gpu.alloc(n)?, gpu.alloc(n)?]
            } else {
                Vec::new()
            },
            kcstg: if sparse_tiered { Some(gpu.alloc(nkv * tiles * ktmax * kst)?) } else { None },
            ktiles: if tiered { Some(gpu.alloc((self.cmax / KGRP + 1) * nkv * kst)?) } else { None },
            kloseg: if dense_tiered && has_k8 {
                let n = seg_blocks() * nkv * klob;
                vec![gpu.alloc(n)?, gpu.alloc(n)?]
            } else {
                Vec::new()
            },
            klocstg: if sparse_tiered && has_k8 { Some(gpu.alloc(nkv * tiles * ktmax * klob)?) } else { None },
            klotiles: if tiered && has_k8 { Some(gpu.alloc(self.cmax.div_ceil(16) * nkv * klob)?) } else { None },
            st: if need_st { Some(gpu.alloc(self.cmax * dm.nq * (dm.d + 2) * 4)?) } else { None },
            zb: if sparse { Some(gpu.alloc(nkv * self.cmax * di * 4)?) } else { None },
            tsc: if sparse { Some(gpu.alloc(nkv * tiles * nbmax * 4)?) } else { None },
            tsel: if sparse { Some(gpu.alloc(nkv * tiles * ktmax * 4)?) } else { None },
            tthr: if sparse { Some(gpu.alloc(nkv * tiles * 4)?) } else { None },
            ids_stage: gpu.alloc_host(self.cmax * 4, HOST_PORTABLE)?,
            ktmax,
            copy: Stream::new()?,
            ev_copied: [Event::new(false)?, Event::new(false)?],
            ev_free: [Event::new(false)?, Event::new(false)?],
            ev_chunk: Event::new(false)?,
            ev_embed: Event::new(false)?,
        });
        Ok(())
    }

    /// Libera los búferes temporales exclusivos del prefill (`pf` y `deq`) tras sincronizar sus streams.
    fn release_prefill_bufs(&mut self) {
        let _ = self.stream.sync();
        if let Some(pf) = &self.pf {
            let _ = pf.copy.sync();
        }
        self.pf = None;
        self.deq = None;
    }

    /// Prefill de `ids` desde la posición 0 con el modo dado (`pkeep`: fracción de bloques lejanos por tesela
    /// en `Sparse` si no hay presupuesto fijo). Devuelve el primer token generado y deja la caché lista para `step`.
    pub fn prefill_with(&mut self, gpu: &Gpu, ids: &[u32], mode: PrefillMode, pkeep: f64) -> Result<(u32, PrefillStats)> {
        let t0 = std::time::Instant::now();
        if ids.is_empty() {
            return Err("prefill: prompt vacío".into());
        }
        if mode == PrefillMode::Fp32 {
            if self.index.as_ref().and_then(|ix| ix.sectors.as_ref()).and_then(|s| s.ticket.as_ref()).is_some() {
                return Err("modo híbrido --ticket-index requiere --prefill=dense o sparse (no fp32)".into());
            }
            self.ensure_deq(gpu)?;
            let deq_bytes = self.deq.as_ref().map(|b| b.bytes).unwrap_or(0);
            let res = self.prefill(ids);
            self.release_prefill_bufs();
            let next = res?;
            self.build_sectors_from_codes(ids.len())?;
            self.stream.sync()?;
            return Ok((next, PrefillStats { tokens: ids.len(), seconds: t0.elapsed().as_secs_f64(), far_kept: 1.0, buf_bytes: deq_bytes }));
        }
        if ids.len() > self.nmax {
            return Err(format!("{} tokens no caben en la caché ({})", ids.len(), self.nmax).into());
        }
        if self.tier.is_some() && RING < self.cmax + self.ecfg.window + self.ecfg.block {
            return Err(format!("trozo de prefill {} demasiado grande para el anillo ({RING})", self.cmax).into());
        }
        if self.tier.is_none() && self.cache_k.is_none() {
            return Err("sin caché completa ni dos niveles".into());
        }
        self.check_index()?;
        let sparse = mode == PrefillMode::Sparse;
        let run = (|| -> Result<(u32, f64, usize)> {
            self.ensure_deq(gpu)?;
            self.ensure_prefill_bufs(gpu, sparse, pkeep)?;
            self.graph = None;
            if let Some(sec) = self.index.as_ref().and_then(|ix| ix.sectors.as_ref()) {
                memset_async(sec.sec_sc.ptr, 0, sec.sec_sc.bytes, &self.stream)?;
            }
            let buf_bytes = self.pf.as_ref().unwrap().bytes() + self.deq.as_ref().map(|b| b.bytes).unwrap_or(0);
            let mut next = 0;
            let mut kept = (0f64, 0usize);
            let n = ids.len();
            let every = (65536 / self.cmax).max(1);
            for (i, ch) in ids.chunks(self.cmax).enumerate() {
                let start = i * self.cmax;
                let is_last = start + ch.len() >= n;
                next = self.prefill_chunk(ch, start, n, sparse, pkeep, i == 0, is_last, &mut kept)?;
                if n >= 262144 && (i + 1) % every == 0 {
                    let done = (start + ch.len()).min(n);
                    eprintln!("  prefill {done}/{n} tokens · {:.0} s · {:.0} tok/s", t0.elapsed().as_secs_f64(), done as f64 / t0.elapsed().as_secs_f64());
                }
            }
            self.build_sectors_from_codes(n)?;
            let far_kept = if kept.1 > 0 { kept.0 / kept.1 as f64 } else { 1.0 };
            Ok((next, far_kept, buf_bytes))
        })();
        self.release_prefill_bufs();
        let (next, far_kept, buf_bytes) = run?;
        Ok((next, PrefillStats { tokens: ids.len(), seconds: t0.elapsed().as_secs_f64(), far_kept, buf_bytes }))
    }

    /// Copia al búfer `buf` los bloques lejanos [b0, b0+nb) de la capa `l` desde el arena (copia 2D asíncrona).
    fn copy_segment(&self, l: usize, buf: usize, b0: usize, nb: usize) -> Result<()> {
        let (pf, t) = (self.pf.as_ref().unwrap(), self.tier.as_ref().unwrap());
        let ti = self.tier_layer[l].expect("capa con dos niveles");
        pf.copy.wait(&pf.ev_free[buf])?;
        let sinkb = self.ecfg.sink / 16;
        unsafe {
            let (nkv, tile) = (t.nkv, t.tile);
            let src = t.arena.ptr.add(arena_tile_offset(sinkb + b0, t.nu, ti * nkv, t.d));
            memcpy2d_htod_async(pf.seg[buf].ptr, nkv * tile, src, t.nu * tile, nkv * tile, nb, &pf.copy)?;
            // estadísticas de K de los grupos que tocan el segmento (desde el grupo de su primer bloque)
            let kst = kst_bytes(t.d);
            let (g0, g1) = ((sinkb + b0) / 4, (sinkb + b0 + nb - 1) / 4);
            let ksrc = t.kst.ptr.add(kst_group_offset(g0, t.nu, ti * nkv, t.d));
            memcpy2d_htod_async(pf.kseg[buf].ptr, nkv * kst, ksrc, t.nu * kst, nkv * kst, g1 - g0 + 1, &pf.copy)?;
            if let (Some(k8i), Some(aklo)) = (t.k8_slot[ti], &t.arena_klo) {
                let klob = t.klo_tile;
                let lsrc = aklo.ptr.add(klo_tile_offset(sinkb + b0, t.nu_k8, k8i * nkv, t.d));
                memcpy2d_htod_async(pf.kloseg[buf].ptr, nkv * klob, lsrc, t.nu_k8 * klob, nkv * klob, nb, &pf.copy)?;
            }
        }
        pf.ev_copied[buf].record(&pf.copy)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_chunk(&mut self, ids: &[u32], start: usize, n_total: usize, sparse: bool, pkeep: f64,
                     first_chunk: bool, is_last: bool, kept: &mut (f64, usize)) -> Result<u32> {
        let c = ids.len();
        let dm = self.dims;
        let (h, nq, nkv, d, i_sz, v) = (dm.h, dm.nq, dm.nkv, dm.d, dm.i, dm.v);
        let tile = tile_bytes(d);
        let (h_i, i_i, c_i, start_i) = (h as i32, i_sz as i32, c as i32, start as i32);
        let eps = self.cfg.rms_norm_eps as f32;
        let e = self.ecfg.clone();
        // espera solo a que embed_gather del trozo anterior termine de leer ids / embed.stage
        if !first_chunk {
            self.pf.as_ref().unwrap().ev_embed.sync()?;
        }
        let (idp, embp) = match &mut self.embed {
            Embed::Dev(b) => {
                let pf = self.pf.as_mut().unwrap();
                let dst = pf.ids_stage.as_mut_slice::<i32>();
                for (r, &t) in ids.iter().enumerate() {
                    dst[r] = t as i32;
                }
                unsafe { htod_async(self.ids.ptr, pf.ids_stage.ptr, c * 4, &self.stream)? };
                (self.ids.ptr, b.ptr)
            }
            Embed::Host { .. } => self.embed.prepare(ids, self.ids.ptr, self.iota.ptr),
        };
        let s = &self.stream;
        let pf = self.pf.as_ref().unwrap();
        let null = 0u64;
        let f = ((start + 1).saturating_sub(e.window) / e.block) * e.block;
        let far = f > e.sink;
        let nb_far = if far { (f - e.sink) / e.block } else { 0 };
        let nsink = e.sink / 16;
        let ntiles = c.div_ceil(64);
        let sink_i = e.sink as i32;
        #[allow(non_snake_case)]
        let SEG = seg_blocks();
        // Dual Chunk Attention: regiones (rango de posiciones de clave, variante de q) para este trozo
        let (dca_l, dca_cs, qtemp) = match self.dca {
            Some(x) => (x.l as i32, x.cs as i32, x.temp(n_total)),
            None => (0, 0, 1.0),
        };
        let regions: Vec<((i32, i32), usize)> = match self.dca {
            Some(x) => {
                let cq = start / x.l;
                let p = (cq * x.l) as i32;
                let mut r = vec![((p, i32::MAX), 0)];
                if cq >= 1 {
                    r.push(((p - x.l as i32, p), 1));
                }
                if cq >= 2 {
                    r.push(((0, p - x.l as i32), 2));
                }
                r
            }
            None => vec![((0, i32::MAX), 0)],
        };
        pf.copy.wait(&pf.ev_chunk)?;
        unsafe {
            launch(&self.k.embed, (c as u32, 1, 1), (256, 1, 1), 0, s, kargs![idp, embp, self.x.ptr, h_i])?;
        }
        pf.ev_embed.record(s)?;
        self.stage_begin()?;
        for l in 0..dm.nl {
            let lw = self.layer_prepare(l)?;
            unsafe {
                launch(&self.k.rms, (c as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.x.ptr, lw.ln1.ptr, self.xn.ptr, h_i, eps])?;
            }
            self.linear(&lw.wqkv, self.xn.ptr, self.qkv.ptr, c, 0.0)?;
            let li = self.index.as_ref().and_then(|ix| ix.layers.iter().position(|&x| x == l));
            let memory = self.ecfg.layers[l] == LayerPolicy::Memory && li.is_some();
            let ti = self.tier_layer[l];
            let tiered_l = ti.is_some();
            // con dos niveles las teselas del trozo se construyen en VRAM y se copian al arena
            let (ck, cv, ld, ring, arena, nu, u0) = match (ti, &self.tier) {
                (Some(ti), Some(t)) => {
                    let (ck, cv) = t.kv_ptrs(ti);
                    (ck, cv, t.ld, RING as i32, pf.tiles.as_ref().unwrap().ptr, nkv as i32, 0i32)
                }
                _ => {
                    let (ck, cv) = self.layer_cache(l);
                    (ck, cv, self.nmax, 0i32, 0u64, 0i32, 0i32)
                }
            };
            let ld_i = ld as i32;
            let sgn_i = ti.map(|t| (t * nkv) as i32).unwrap_or(0); // unidad global (signos de la rotación del arena)
            let sel_layer = sparse && memory && far;
            let (qpre_p, kpre_p) = match (&self.index, li) {
                (Some(ix), Some(_)) => (if sel_layer { ix.qpre.ptr } else { null }, ix.kpre.ptr),
                _ => (null, null),
            };
            let bqkv_p = lw.bqkv_ptr();
            unsafe {
                launch(&self.k.qkv, (c as u32, (nq + 2 * nkv) as u32, 1), (d as u32, 1, 1), 0, s,
                    kargs![self.qkv.ptr, bqkv_p, self.inv_freq.ptr, self.att, c_i, start_i, ld_i, self.qrot.ptr, ck, cv, qpre_p, kpre_p,
                           null, ring, sink_i, arena, nu, u0, start_i, dca_l, dca_cs, qtemp, sgn_i])?;
            }
            if let (Some(ti), Some(t)) = (ti, &self.tier) {
                // K de los grupos completos del trozo (el incompleto del final lo cierra el decode desde el anillo)
                assert_eq!(start % KGRP, 0);
                let ng = c / KGRP;
                let kt_buf = pf.ktiles.as_ref().unwrap().ptr;
                let kst = kst_bytes(d);
                let is_k8 = t.k8_slot[ti].is_some();
                let klo_buf = if is_k8 { pf.klotiles.as_ref().unwrap().ptr } else { 0u64 };
                if ng > 0 {
                    let (g0, nkv_i) = ((start / KGRP) as i32, nkv as i32);
                    let nu_k8_t = if is_k8 { nkv_i } else { 0i32 };
                    unsafe {
                        launch(&self.k.kgroup, (ng as u32, nkv as u32, 1), (d as u32, 1, 1), 0, s,
                            kargs![ck, ld_i, sink_i, ring, g0, null, arena, nkv_i, 0i32, start_i, kt_buf, g0, klo_buf, nu_k8_t, 0i32])?;
                    }
                }
                let blocks = c.div_ceil(16);
                unsafe {
                    let dst = t.arena.ptr.add(arena_tile_offset(start / 16, t.nu, ti * nkv, d));
                    memcpy2d_dtoh_async(dst, t.nu * tile, arena, nkv * tile, nkv * tile, blocks, s)?;
                    if ng > 0 {
                        let kdst = t.kst.ptr.add(kst_group_offset(start / KGRP, t.nu, ti * nkv, d));
                        memcpy2d_dtoh_async(kdst, t.nu * kst, kt_buf, nkv * kst, nkv * kst, ng, s)?;
                        if let (Some(k8i), Some(aklo)) = (t.k8_slot[ti], &t.arena_klo) {
                            let klob = t.klo_tile;
                            let ldst = aklo.ptr.add(klo_tile_offset(start / 16, t.nu_k8, k8i * nkv, d));
                            memcpy2d_dtoh_async(ldst, t.nu_k8 * klob, klo_buf, nkv * klob, nkv * klob, ng * (KGRP / 16), s)?;
                        }
                    }
                }
            }
            if let (Some(ix), Some(li)) = (&self.index, li) {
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
                // Modo híbrido (--ticket-index): calcula códigos del índice auxiliar en el búfer del trozo
                // y los fusiona directamente en los tickets bbox sin reservar tabla por token [Nmax].
                if let Some(sec) = &ix.sectors {
                    if let Some(tk) = &sec.ticket {
                        let zero_start = 0i32;
                        for g in 0..nkv {
                            let u = li * nkv + g;
                            let (gi, codes, scales) = (
                                g as i32,
                                tk.chunk_codes.at(g * self.cmax * tk.cb),
                                tk.chunk_scales.at(g * self.cmax * 2),
                            );
                            unsafe {
                                launch(&tk.f_codes, (c.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, s,
                                    kargs![ix.kpre.ptr, carry, c_i, gi, zero_start, tk.wp("phi_w1", u, dm.dphi() * 256), tk.wp("phi_b1", u, 256),
                                           tk.wp("phi_w2", u, 256 * tk.di), tk.wp("phi_b2", u, tk.di), tk.wp("k_mu", u, dm.dphi()), tk.wp("k_sd", u, dm.dphi()),
                                           codes, scales, null])?;
                            }
                        }
                        if start + c > e.sink {
                            let p0 = start.max(e.sink);
                            let n_toks = start + c - p0;
                            let off = p0 - start;
                            let tok_base = p0 - e.sink;
                            let sec0 = tok_base / sec.sec_size;
                            let sec1 = (tok_base + n_toks - 1) / sec.sec_size;
                            let nsec_ch = (sec1 - sec0 + 1).min(sec.nsecmax.saturating_sub(sec0));
                            if nsec_ch > 0 {
                                let sec_off = (li * nkv) * sec.nsecmax;
                                let (ld_ch, tb_i, nt_i, s0_i, ss_i, nsm_i, merge_i) = (
                                    self.cmax as i64, tok_base as i32, n_toks as i32,
                                    sec0 as i32, sec.sec_size as i32, sec.nsecmax as i32, 1i32,
                                );
                                unsafe {
                                    launch(&sec.f_build_sec, (nsec_ch as u32, nkv as u32, 1), (256, 1, 1), 0, s,
                                        kargs![tk.chunk_codes.at(off * tk.cb), tk.chunk_scales.at(off * 2), ld_ch,
                                               tb_i, nt_i, s0_i, ss_i, nsm_i,
                                               sec.sec_lo.at(sec_off * sec.di), sec.sec_hi.at(sec_off * sec.di), sec.sec_sc.at(sec_off * 4), merge_i])?;
                                }
                            }
                        }
                    }
                }
                dtod_async(carry, ix.kpre.at((c - 1) * nkv * d * 4), nkv * d * 4, s)?;
            }
            // selección por tesela (prefill disperso)
            let (mut sel_p, mut kt) = (null, 0usize);
            if sel_layer {
                let ix = self.index.as_ref().unwrap();
                let u0i = li.unwrap() * nkv;
                let ptop = self.ecfg.pk_layer(l);
                kt = (if ptop > 0 { ptop } else { (nb_far as f64 * pkeep).round() as usize }).clamp(1, nb_far.min(pf.ktmax));
                kept.0 += kt as f64 / nb_far as f64;
                kept.1 += 1;
                let dpsi = dm.dpsi();
                let (gpsi, gw1q, gw2) = (dpsi as i64, (dpsi * 256) as i64, (256 * ix.di) as i64);
                let qb = 16 * 64 / d; // filas por CTA de tok_query_batch
                let (nb_i, kt_i, ldn) = (nb_far as i32, kt as i32, self.nmax as i64);
                let zb_p = pf.zb.as_ref().unwrap().ptr;
                let tsc_p = pf.tsc.as_ref().unwrap().ptr;
                let tsel_p = pf.tsel.as_ref().unwrap().ptr;
                let tthr_p = pf.tthr.as_ref().unwrap().ptr;
                unsafe {
                    launch(&ix.f_qbatch, (c.div_ceil(qb) as u32, nkv as u32, 1), (256, 1, 1), 0, s,
                        kargs![ix.qpre.ptr, c_i, ix.wp("psi_w1", u0i, dpsi * 256), gw1q, ix.wp("psi_b1", u0i, 256),
                               ix.wp("psi_w2", u0i, 256 * ix.di), gw2, ix.wp("psi_b2", u0i, ix.di), ix.wp("q_mu", u0i, dpsi), ix.wp("q_sd", u0i, dpsi),
                               gpsi, zb_p])?;
                    let codes0 = ix.codes.at((u0i * self.nmax + e.sink) * ix.cb);
                    let scales0 = ix.scales.at((u0i * self.nmax + e.sink) * 2);
                    launch(&ix.f_tscore, (nb_far.div_ceil(128) as u32, nkv as u32, 1), (128, 1, 1), 0, s,
                        kargs![codes0, scales0, ldn, zb_p, c_i, nb_i, tsc_p])?;
                    launch(&ix.f_toprows, ((nkv * ntiles) as u32, 1, 1), (1024, 1, 1), 0, s,
                        kargs![tsc_p, nb_i, kt_i, tsel_p, tthr_p, kt_i])?;
                }
                sel_p = tsel_p;
            } else if far && memory && tiered_l {
                kept.0 += 1.0;
                kept.1 += 1;
            }
            // fuente del lejano y lista de llamadas (rango de bloques × región)
            let mut calls: Vec<Call> = Vec::new();
            let (mut stg_p, mut stg_mode, mut kstg_p, mut klostg_p) = (null, 0i32, null, null);
            let f_k = if tiered_l || sel_layer { f as i32 } else { 0 };
            let all = (0i32, -1i32);
            let push = |vb: (i32, i32), seg: Option<usize>, calls: &mut Vec<Call>| {
                for &(kp, qv) in &regions {
                    calls.push(Call { vb, kp, qv, seg });
                }
            };
            let mut nseg = 0usize;
            let layer_is_k8 = match (ti, &self.tier) {
                (Some(ti_l), Some(t)) => t.k8_slot[ti_l].is_some(),
                _ => false,
            };
            if tiered_l && far && sel_layer {
                // disperso: se reúnen del arena solo los bloques elegidos
                let t = self.tier.as_ref().unwrap();
                let cstg = pf.cstg.as_ref().unwrap();
                let kcstg = pf.kcstg.as_ref().unwrap();
                let (kt_i, nt_i, nu_i, u0_i, sinkb) = (kt as i32, ntiles as i32, t.nu as i32, (ti.unwrap() * nkv) as i32, (e.sink / 16) as i32);
                let (klo_p, nu_k8, u0_k8) = t.klo_args(ti.unwrap());
                let klocstg_p = if layer_is_k8 { pf.klocstg.as_ref().unwrap().ptr } else { null };
                unsafe {
                    launch(&self.k.gather, (kt as u32, ntiles as u32, nkv as u32), (128, 1, 1), 0, s,
                        kargs![sel_p, kt_i, nt_i, t.arena.dptr, nu_i, u0_i, sinkb, cstg.ptr, t.kst.dptr, kcstg.ptr,
                               klo_p, nu_k8, u0_k8, klocstg_p])?;
                }
                stg_p = cstg.ptr;
                kstg_p = kcstg.ptr;
                klostg_p = klocstg_p;
                stg_mode = 1;
                push(all, None, &mut calls);
            } else if tiered_l && far {
                // denso: sumidero, lejano por segmentos de SEG bloques (doble búfer con prelectura) y región local
                nseg = nb_far.div_ceil(SEG);
                push((0, nsink as i32), None, &mut calls);
                for sgi in 0..nseg {
                    let (b0, b1) = (sgi * SEG, ((sgi + 1) * SEG).min(nb_far));
                    push(((nsink + b0) as i32, (nsink + b1) as i32), Some(sgi), &mut calls);
                }
                push(((nsink + nb_far) as i32, -1), None, &mut calls);
            } else {
                push(all, None, &mut calls);
            }
            // prelectura del segmento 0 en el stream de copia mientras el stream principal atiende el sumidero
            if nseg > 0 {
                self.copy_segment(l, 0, 0, SEG.min(nb_far))?;
            }
            let ncall = calls.len();
            let (kt_i, nt_i) = (kt as i32, ntiles as i32);
            let st_p = pf.st.as_ref().map(|b| b.ptr).unwrap_or(null);
            let mut cur_seg: Option<usize> = None;
            for (ci, call) in calls.iter().enumerate() {
                let (mut stg_c, mut base, mut kstg_c, mut klostg_c) = (stg_p, 0i32, kstg_p, klostg_p);
                if let Some(sgi) = call.seg {
                    if cur_seg != Some(sgi) {
                        if let Some(prev) = cur_seg {
                            pf.ev_free[prev % 2].record(s)?;
                        }
                        s.wait(&pf.ev_copied[sgi % 2])?;
                        if sgi + 1 < nseg {
                            let b0 = (sgi + 1) * SEG;
                            let b1 = ((sgi + 2) * SEG).min(nb_far);
                            self.copy_segment(l, (sgi + 1) % 2, b0, b1 - b0)?;
                        }
                        cur_seg = Some(sgi);
                    }
                    stg_c = pf.seg[sgi % 2].ptr;
                    kstg_c = pf.kseg[sgi % 2].ptr;
                    klostg_c = if layer_is_k8 { pf.kloseg[sgi % 2].ptr } else { null };
                    base = (sgi * SEG) as i32;
                }
                let qv = self.qrot.at(call.qv * nq * c * d * 4);
                let (ini, fin) = ((ci == 0) as i32, (ci + 1 == ncall) as i32);
                let (vb0, vb1, kp0, kp1) = (call.vb.0, call.vb.1, call.kp.0, call.kp.1);
                unsafe {
                    launch(&self.k.prefill_tc, (ntiles as u32, nq as u32, 1), (128, 1, 1), 0, s,
                        kargs![qv, c_i, start_i, ck, cv, ld_i, ring, sink_i, stg_c, f_k, sel_p, kt_i, nt_i, self.attn_o.ptr,
                               stg_mode, base, vb0, vb1, kp0, kp1, st_p, ini, fin, sgn_i, kstg_c, klostg_c])?;
                }
            }
            if let Some(prev) = cur_seg {
                pf.ev_free[prev % 2].record(s)?;
            }
            self.linear(&lw.wo, self.attn_o.ptr, self.x.ptr, c, 1.0)?;
            unsafe {
                launch(&self.k.rms, (c as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.x.ptr, lw.ln2.ptr, self.xn.ptr, h_i, eps])?;
            }
            self.linear(&lw.wgu, self.xn.ptr, self.gu.ptr, c, 0.0)?;
            unsafe {
                launch(&self.k.silu, (((c * i_sz).div_ceil(256)).min(4096) as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.gu.ptr, self.act.ptr, i_i, c_i])?;
            }
            self.linear(&lw.wd, self.act.ptr, self.x.ptr, c, 1.0)?;
            self.layer_release(l)?;
        }
        self.stage_end()?;
        pf.ev_chunk.record(s)?;
        if !is_last {
            return Ok(0);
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
}
