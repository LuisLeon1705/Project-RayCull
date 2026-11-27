//! Prefill por trozos con tensor cores.
//!
//! Cada trozo de `cmax` tokens pasa por las 24 capas. K/V se escriben en la caché: completa en VRAM, o en
//! el anillo (VRAM) y el arena int8 (RAM, zero-copy) si están activos los dos niveles. Los códigos int4 del
//! índice se escriben a la vez en VRAM. La atención del trozo (`attn_prefill_tc`, mma bf16) recorre:
//!   sumidero · lejanos [sink, F) · locales [F, fila],  con F = inicio de la región local del primer token.
//! - `Dense`: todos los bloques lejanos (atención causal completa, como el prefill validado en Python).
//! - `Sparse`: en las capas Memory con índice, cada tesela de 64 consultas atiende solo los `pkeep` bloques
//!   lejanos con mayor max_{q∈tesela} max_{t∈bloque} z_q·c_t.
//! Con dos niveles, lo lejano solo existe en el arena: por capa se copia a un búfer de VRAM con una copia 2D
//! asíncrona en un stream propio, con doble búfer para solaparla con la capa anterior.
use super::*;
use crate::tier::{tile_bytes, RING};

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
    stg: Vec<DevBuf>, // 2 × [nb][NKV][TILE] (solo con dos niveles)
    stg_blocks: usize,
    tiles: Option<DevBuf>, // teselas int8 del trozo [cmax/16][NKV][TILE], se copian al arena por capa
    zb: DevBuf,       // [NKV][cmax][16]
    tsc: DevBuf,      // [NKV][tiles][nbmax]
    tsel: DevBuf,     // [NKV][tiles][ktmax]
    tthr: DevBuf,
    ktmax: usize,
    copy: Stream,
    ev_copied: [Event; 2],
    ev_free: [Event; 2],
    ev_chunk: Event,
}

/// Estadísticas del último prefill.
#[derive(Clone, Debug, Default)]
pub struct PrefillStats {
    pub tokens: usize,
    pub seconds: f64,
    /// Fracción media de bloques lejanos atendidos por las teselas (1 en denso).
    pub far_kept: f64,
}

impl Qwen2 {
    fn ensure_prefill_bufs(&mut self, gpu: &Gpu, pkeep: f64, n: usize) -> Result<()> {
        let nbmax = self.nmax / 16;
        // bloques lejanos que puede necesitar un prompt de n tokens (búferes de copia del arena)
        let nb_need = n.saturating_sub(self.ecfg.sink).div_ceil(16).max(1);
        let ktmax = ((nbmax as f64 * pkeep).ceil() as usize + 2).min(nbmax.max(1));
        let tiles = self.cmax.div_ceil(64);
        let (nkv, tile) = (self.dims.nkv, tile_bytes(self.dims.d));
        if let Some(pf) = &self.pf {
            if pf.ktmax >= ktmax && pf.stg.is_empty() == self.tier.is_none() && pf.stg_blocks >= nb_need {
                return Ok(());
            }
        }
        let stg = if self.tier.is_some() {
            vec![gpu.alloc(nb_need * nkv * tile)?, gpu.alloc(nb_need * nkv * tile)?]
        } else {
            Vec::new()
        };
        let tbuf = if self.tier.is_some() { Some(gpu.alloc(self.cmax.div_ceil(16) * nkv * tile)?) } else { None };
        self.pf = None; // libera los anteriores antes de reservar
        self.pf = Some(PrefillBufs {
            stg_blocks: if self.tier.is_some() { nb_need } else { 0 },
            stg,
            tiles: tbuf,
            zb: gpu.alloc(nkv * self.cmax * 16 * 4)?,
            tsc: gpu.alloc(nkv * tiles * nbmax * 4)?,
            tsel: gpu.alloc(nkv * tiles * ktmax * 4)?,
            tthr: gpu.alloc(nkv * tiles * 4)?,
            ktmax,
            copy: Stream::new()?,
            ev_copied: [Event::new(false)?, Event::new(false)?],
            ev_free: [Event::new(false)?, Event::new(false)?],
            ev_chunk: Event::new(false)?,
        });
        Ok(())
    }

    /// Prefill de `ids` desde la posición 0 con el modo dado (`pkeep`: fracción de bloques lejanos por tesela
    /// en `Sparse`). Devuelve el primer token generado y deja la caché lista para `step`.
    pub fn prefill_with(&mut self, gpu: &Gpu, ids: &[u32], mode: PrefillMode, pkeep: f64) -> Result<(u32, PrefillStats)> {
        let t0 = std::time::Instant::now();
        if mode == PrefillMode::Fp32 {
            let next = self.prefill(ids)?;
            return Ok((next, PrefillStats { tokens: ids.len(), seconds: t0.elapsed().as_secs_f64(), far_kept: 1.0 }));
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
        self.ensure_prefill_bufs(gpu, pkeep, ids.len())?;
        self.graph = None;
        let mut next = 0;
        let mut kept = (0f64, 0usize);
        for (i, ch) in ids.chunks(self.cmax).enumerate() {
            next = self.prefill_chunk(ch, i * self.cmax, mode == PrefillMode::Sparse, pkeep, &mut kept)?;
        }
        let far_kept = if kept.1 > 0 { kept.0 / kept.1 as f64 } else { 1.0 };
        Ok((next, PrefillStats { tokens: ids.len(), seconds: t0.elapsed().as_secs_f64(), far_kept }))
    }

    fn issue_stage_copy(&self, l: usize, buf: usize, nb_far: usize) -> Result<()> {
        let (pf, t) = (self.pf.as_ref().unwrap(), self.tier.as_ref().unwrap());
        let ti = self.tier_layer[l].expect("capa con dos niveles");
        pf.copy.wait(&pf.ev_free[buf])?;
        let sinkb = self.ecfg.sink / 16;
        unsafe {
            let (nkv, tile) = (t.nkv, t.tile);
            let src = t.arena.ptr.add((sinkb * t.nu + ti * nkv) * tile);
            memcpy2d_htod_async(pf.stg[buf].ptr, nkv * tile, src, t.nu * tile, nkv * tile, nb_far, &pf.copy)?;
        }
        pf.ev_copied[buf].record(&pf.copy)
    }

    fn prefill_chunk(&mut self, ids: &[u32], start: usize, sparse: bool, pkeep: f64, kept: &mut (f64, usize)) -> Result<u32> {
        let c = ids.len();
        let dm = self.dims;
        let (h, nq, nkv, d, i_sz, v) = (dm.h, dm.nq, dm.nkv, dm.d, dm.i, dm.v);
        let tile = tile_bytes(d);
        let (h_i, i_i, c_i, start_i) = (h as i32, i_sz as i32, c as i32, start as i32);
        let eps = self.cfg.rms_norm_eps as f32;
        let e = self.ecfg.clone();
        let ids_i: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
        htod(self.ids.ptr, &ids_i)?;
        let s = &self.stream;
        let pf = self.pf.as_ref().unwrap();
        let null = 0u64;
        let tiered = self.tier.is_some();
        let f = ((start + 1).saturating_sub(e.window) / e.block) * e.block;
        let far = f > e.sink;
        let nb_far = if far { (f - e.sink) / e.block } else { 0 };
        let stage = tiered && far;
        let ntiles = c.div_ceil(64);
        let sink_i = e.sink as i32;
        pf.copy.wait(&pf.ev_chunk)?;
        if stage {
            self.issue_stage_copy(0, 0, nb_far)?;
        }
        unsafe {
            launch(&self.k.embed, (c as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.ids.ptr, self.embed.ptr(), self.x.ptr, h_i])?;
        }
        let nl = dm.nl;
        for l in 0..nl {
            let lw = &self.layers[l];
            unsafe {
                launch(&self.k.rms, (c as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.x.ptr, lw.ln1.ptr, self.xn.ptr, h_i, eps])?;
            }
            self.linear(&lw.wqkv, self.xn.ptr, self.qkv.ptr, c, 0.0)?;
            let li = self.index.as_ref().and_then(|ix| ix.layers.iter().position(|&x| x == l));
            let memory = self.ecfg.layers[l] == LayerPolicy::Memory && li.is_some();
            let ti = self.tier_layer[l];
            // con dos niveles las teselas int8 del trozo se construyen en VRAM (2 unidades) y se copian al arena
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
            let sel_layer = sparse && memory && far;
            let (qpre_p, kpre_p) = match (&self.index, li) {
                (Some(ix), Some(_)) => (if sel_layer { ix.qpre.ptr } else { null }, ix.kpre.ptr),
                _ => (null, null),
            };
            unsafe {
                launch(&self.k.qkv, (c as u32, (nq + 2 * nkv) as u32, 1), (d as u32, 1, 1), 0, s,
                    kargs![self.qkv.ptr, lw.bqkv.ptr, self.inv_freq.ptr, self.att, c_i, start_i, ld_i, self.qrot.ptr, ck, cv, qpre_p, kpre_p,
                           null, ring, sink_i, arena, nu, u0, start_i])?;
            }
            if let (Some(ti), Some(t)) = (ti, &self.tier) {
                let blocks = c.div_ceil(16);
                unsafe {
                    let dst = t.arena.ptr.add(((start / 16) * t.nu + ti * nkv) * tile);
                    memcpy2d_dtoh_async(dst, t.nu * tile, arena, nkv * tile, nkv * tile, blocks, s)?;
                }
            }
            if let (Some(ix), Some(li)) = (&self.index, li) {
                let carry = ix.carry.at(li * nkv * d * 4);
                for g in 0..nkv {
                    let u = li * nkv + g;
                    let (gi, codes, scales) = (g as i32, ix.codes.at(u * self.nmax * 8), ix.scales.at(u * self.nmax * 2));
                    unsafe {
                        launch(&ix.f_codes, (c.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, s,
                            kargs![ix.kpre.ptr, carry, c_i, gi, start_i, ix.wp("phi_w1", u, dm.dphi() * 256), ix.wp("phi_b1", u, 256),
                                   ix.wp("phi_w2", u, 256 * 16), ix.wp("phi_b2", u, 16), ix.wp("k_mu", u, dm.dphi()), ix.wp("k_sd", u, dm.dphi()),
                                   codes, scales, null])?;
                    }
                }
                dtod_async(carry, ix.kpre.at((c - 1) * nkv * d * 4), nkv * d * 4, s)?;
            }
            // copia del lejano de la capa siguiente mientras se calcula esta
            if stage && l + 1 < nl {
                self.issue_stage_copy(l + 1, (l + 1) % 2, nb_far)?;
            }
            // selección por tesela (prefill disperso)
            let (mut sel_p, mut kt) = (null, 0usize);
            if sel_layer {
                let ix = self.index.as_ref().unwrap();
                let u0i = li.unwrap() * nkv;
                kt = ((nb_far as f64 * pkeep).round() as usize).clamp(1, nb_far.min(pf.ktmax));
                kept.0 += kt as f64 / nb_far as f64;
                kept.1 += 1;
                let dpsi = dm.dpsi();
                let (gpsi, gw1q, gw2) = (dpsi as i64, (dpsi * 256) as i64, (256 * 16) as i64);
                let qb = 16 * 64 / d; // filas por CTA de tok_query_batch
                let (nb_i, kt_i, ldn) = (nb_far as i32, kt as i32, self.nmax as i64);
                unsafe {
                    launch(&ix.f_qbatch, (c.div_ceil(qb) as u32, nkv as u32, 1), (256, 1, 1), 0, s,
                        kargs![ix.qpre.ptr, c_i, ix.wp("psi_w1", u0i, dpsi * 256), gw1q, ix.wp("psi_b1", u0i, 256),
                               ix.wp("psi_w2", u0i, 256 * 16), gw2, ix.wp("psi_b2", u0i, 16), ix.wp("q_mu", u0i, dpsi), ix.wp("q_sd", u0i, dpsi),
                               gpsi, pf.zb.ptr])?;
                    let codes0 = ix.codes.at((u0i * self.nmax + e.sink) * 8);
                    let scales0 = ix.scales.at((u0i * self.nmax + e.sink) * 2);
                    launch(&ix.f_tscore, (nb_far.div_ceil(128) as u32, nkv as u32, 1), (128, 1, 1), 0, s,
                        kargs![codes0, scales0, ldn, pf.zb.ptr, c_i, nb_i, pf.tsc.ptr])?;
                    launch(&ix.f_toprows, ((nkv * ntiles) as u32, 1, 1), (1024, 1, 1), 0, s,
                        kargs![pf.tsc.ptr, nb_i, kt_i, pf.tsel.ptr, pf.tthr.ptr, kt_i])?;
                }
                sel_p = pf.tsel.ptr;
            } else if far && memory && tiered {
                kept.0 += 1.0;
                kept.1 += 1;
            }
            // lejano: con dos niveles siempre desde el búfer copiado del arena; con caché completa, en denso todo
            // es "local" (F = 0) y en disperso lo lejano se lee de la caché por posición
            let (stg_p, f_k) = if tiered {
                (if far { pf.stg[l % 2].ptr } else { null }, f as i32)
            } else {
                (null, if sel_layer { f as i32 } else { 0 })
            };
            if stage {
                s.wait(&pf.ev_copied[l % 2])?;
            }
            let (kt_i, nt_i) = (kt as i32, ntiles as i32);
            unsafe {
                launch(&self.k.prefill_tc, (ntiles as u32, nq as u32, 1), (128, 1, 1), 0, s,
                    kargs![self.qrot.ptr, c_i, start_i, ck, cv, ld_i, ring, sink_i, stg_p, f_k, sel_p, kt_i, nt_i, self.attn_o.ptr])?;
            }
            if stage {
                pf.ev_free[l % 2].record(s)?;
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
        }
        pf.ev_chunk.record(s)?;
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
