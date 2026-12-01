//! Inspección quirúrgica de un paso de decode sin modificar la ruta caliente (`decode.rs` / CUDA Graph).
//!
//! Dado un conjunto de bloques objetivo (p. ej. todas las agujas de una prueba multi-aguja), `Qwen2::step_probe`
//! ejecuta el mismo forward capa a capa de forma síncrona y, tras `tok_scores_i4_ld` + `radix_topk_dyn` en cada
//! capa `Memory`, lee `ix.bs`, `ix.sel` y `q_rot` para medir por (capa, cabeza KV):
//!   a) si cada bloque objetivo entró en el Top-K de `tokidx` y su posición exacta en el ranking (`1..=nb`);
//!   b) su puntuación exacta de atención `q_j · k_t / √D` usando las claves reales de la Tesela v4 en RAM
//!      (o caché bf16 en VRAM) y la variante de consulta de Dual Chunk Attention correspondiente a su región.
use super::*;
use crate::tier::{klo_bytes, kst_bytes, tile_bytes, RING};
use half::f16;
use std::ptr::{read_volatile, write_volatile};
use std::time::{Duration, Instant};

const PROBE_G_MAX: usize = 8;

/// Rango inclusivo de bloques lejanos `[b0..=b1]` (relativos a `sink`) que cubre una aguja.
#[derive(Clone, Debug)]
pub struct ProbeTarget {
    pub name: String,
    pub b0: usize,
    pub b1: usize,
}

/// Resultado de un objetivo en una `(capa, cabeza KV)`.
#[derive(Clone, Copy, Debug)]
pub struct TargetEval {
    /// Bloque del rango `[b0..=b1]` mejor posicionado en `tokidx`.
    pub best_blk: usize,
    /// `true` si algún bloque del rango entró en `ix.sel[..k]`.
    pub in_topk: bool,
    /// Posición 1-based en `tokidx` (`1` = mayor puntuación entre los `nb` bloques lejanos).
    pub rank: usize,
    /// Puntuación `tokidx` de `best_blk`.
    pub idx_score: f32,
    /// Máximo `q_j · k_t / √D` (Tesela v4 + DCA) dentro del rango `[b0..=b1]` entre todas las cabezas Q del grupo.
    pub qk_max: f32,
    /// Índice local `j ∈ 0..G` de la cabeza Q que alcanzó `qk_max`.
    pub qk_head: usize,
    /// Bloque lejano dentro de `[b0..=b1]` que alcanzó `qk_max`.
    pub qk_blk: usize,
    /// Máximo `q_j · k_t / √D` por cabeza Q local `j ∈ 0..G` dentro del rango `[b0..=b1]`.
    pub qk_by_q: [f32; PROBE_G_MAX],
}

/// Resumen de una cabeza KV en una capa `Memory`.
#[derive(Clone, Debug)]
pub struct HeadProbe {
    pub kv_head: usize,
    pub k: usize,
    pub nb: usize,
    /// Puntuación `tokidx` de corte (la mínima entre los `k` bloques seleccionados).
    pub thr_score: f32,
    /// Máximo `q_j · k_t / √D` entre todos los `k` bloques seleccionados en Top-K.
    pub topk_max_qk: f32,
    pub topk_max_blk: usize,
    pub topk_max_by_q: [f32; PROBE_G_MAX],
    pub targets: Vec<TargetEval>,
}

/// Resumen de una capa `Memory`.
#[derive(Clone, Debug)]
pub struct LayerProbe {
    pub layer: usize,
    pub heads: Vec<HeadProbe>,
}

/// Informe completo de un paso inspeccionado.
#[derive(Clone, Debug)]
pub struct StepProbe {
    pub pos: usize,
    pub nb: usize,
    pub layers: Vec<LayerProbe>,
}

/// Variante de consulta de DCA (`0` intra, `1` succ, `2` inter) para el bloque lejano `blk`.
#[inline]
fn dca_var(pos: usize, sink: usize, blk: usize, dca_l: usize) -> usize {
    if dca_l == 0 {
        0
    } else {
        (pos / dca_l).saturating_sub((sink + blk * 16) / dca_l).min(2)
    }
}

/// Calcula `max_{t ∈ bloque} (q_j · k_t / √D)` para cada cabeza Q `j ∈ 0..g` usando la Tesela v4 del arena en RAM.
#[allow(clippy::too_many_arguments)]
fn block_qk_v4(
    qrot: &[f32],
    nq: usize,
    d: usize,
    g: usize,
    hv: usize,
    v: usize,
    arena: &[u8],
    kst: &[u8],
    nu: usize,
    u: usize,
    ab: usize,
    klo: Option<(&[u8], usize, usize)>,
    out_by_q: &mut [f32; PROBE_G_MAX],
) {
    let tile = tile_bytes(d);
    let kstb = kst_bytes(d);
    let klob = klo_bytes(d);
    let kb4 = d / 2;
    let tp = (ab * nu + u) * tile;
    let kp = ((ab / 4) * nu + u) * kstb;
    let lp = klo.map(|(buf, nu_k8, u_k8)| (buf, (ab * nu_k8 + u_k8) * klob));
    let sc = 1.0f32 / (d as f32).sqrt();
    let mut lo = [0f32; 128];
    let mut es = [0f32; 128];
    for c in 0..d {
        let lo_bits = u16::from_le_bytes([kst[kp + 2 * c], kst[kp + 2 * c + 1]]);
        let es_bits = u16::from_le_bytes([kst[kp + 2 * (d + c)], kst[kp + 2 * (d + c) + 1]]);
        lo[c] = f16::from_bits(lo_bits).to_f32();
        es[c] = f16::from_bits(es_bits).to_f32();
    }
    let mut q_lo = [0f32; PROBE_G_MAX];
    let mut q_es = [[0f32; 128]; PROBE_G_MAX];
    for j in 0..g {
        let qo = (v * nq + hv * g + j) * d;
        let mut b = 0f32;
        for c in 0..d {
            let qv = qrot[qo + c] * sc;
            b += qv * lo[c];
            q_es[j][c] = qv * es[c];
        }
        q_lo[j] = b;
        out_by_q[j] = f32::NEG_INFINITY;
    }
    for t in 0..16 {
        let row = tp + t * kb4;
        let mut codes = [0f32; 128];
        if let Some((lbuf, loff)) = lp {
            let lrow = loff + t * kb4;
            for c in 0..kb4 {
                let hb = arena[row + c];
                let lb = lbuf[lrow + c];
                codes[2 * c] = ((((hb & 0x0f) as u32) << 4) | ((lb & 0x0f) as u32)) as f32;
                codes[2 * c + 1] = ((((hb >> 4) as u32) << 4) | ((lb >> 4) as u32)) as f32;
            }
        } else {
            for c in 0..kb4 {
                let byte = arena[row + c];
                codes[2 * c] = (byte & 0x0f) as f32;
                codes[2 * c + 1] = (byte >> 4) as f32;
            }
        }
        for j in 0..g {
            let mut acc = q_lo[j];
            for c in 0..d {
                acc += q_es[j][c] * codes[c];
            }
            if acc > out_by_q[j] {
                out_by_q[j] = acc;
            }
        }
    }
}

/// Versión alternativa para modo solo-VRAM (lee un bloque de 16 filas bf16 de la caché K).
fn block_qk_vram(
    qrot: &[f32],
    nq: usize,
    d: usize,
    g: usize,
    hv: usize,
    v: usize,
    ck_layer: u64,
    nmax: usize,
    sink: usize,
    blk: usize,
    out_by_q: &mut [f32; PROBE_G_MAX],
) -> Result<()> {
    let mut kbuf = vec![half::bf16::ZERO; 16 * d];
    let p0 = sink + blk * 16;
    let off = ((hv * nmax + p0) * d * 2) as u64;
    dtoh(&mut kbuf, ck_layer + off)?;
    let sc = 1.0f32 / (d as f32).sqrt();
    for j in 0..g {
        out_by_q[j] = f32::NEG_INFINITY;
    }
    for t in 0..16 {
        for j in 0..g {
            let qo = (v * nq + hv * g + j) * d;
            let mut acc = 0f32;
            for c in 0..d {
                acc += qrot[qo + c] * kbuf[t * d + c].to_f32();
            }
            acc *= sc;
            if acc > out_by_q[j] {
                out_by_q[j] = acc;
            }
        }
    }
    Ok(())
}

impl Qwen2 {
    /// Ejecuta un paso de decode idéntico a `step` pero capa a capa de forma síncrona para inspeccionar
    /// la selección de `tokidx` y la atención real `q · k / √D` sobre `targets` sin tocar el grafo CUDA.
    pub fn step_probe(&mut self, token: u32, pos: usize, targets: &[ProbeTarget]) -> Result<(u32, StepProbe)> {
        if pos >= self.nmax {
            return Err(format!("posición {pos} fuera de la caché ({})", self.nmax).into());
        }
        self.check_index()?;
        if self.cache_k.is_none() && self.tier_layer.iter().any(|t| t.is_none()) {
            return Err("sin caché completa todas las capas deben usar los dos niveles".into());
        }
        let dm = self.dims;
        assert!(dm.g <= PROBE_G_MAX, "grupo G={} excede PROBE_G_MAX", dm.g);

        self.seq = self.seq.wrapping_add(1).max(1);
        let seq = self.seq as i32;
        let p = self.io_in.ptr as *mut i32;
        let o_mut = self.io_out.ptr as *mut i32;
        unsafe {
            write_volatile(o_mut.add(2), 0);
            write_volatile(p, token as i32);
            write_volatile(p.add(1), pos as i32);
            write_volatile(p.add(2), seq);
        }
        if let Embed::Host { .. } = self.embed {
            let (ids_dev, iota) = (self.ids.ptr, self.iota.ptr);
            self.embed.prepare(&[token], ids_dev, iota);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);

        let s = &self.stream;
        let e = &self.ecfg;
        let (h, nq, nkv, d, i_sz, v) = (dm.h, dm.nq, dm.nkv, dm.d, dm.i, dm.v);
        let (h_i, i_i, v_i) = (h as i32, i_sz as i32, v as i32);
        let eps = self.cfg.rms_norm_eps as f32;
        let dynp = self.dynb.ptr;
        let null = 0u64;
        let (w_i, s_i, sink_i) = (e.window as i32, e.block as i32, e.sink as i32);
        let kmax = self.index.as_ref().map(|ix| ix.kmax).unwrap_or(1);
        let (keep, kmax_i) = (e.keep, kmax as i32);
        let one = 1i32;
        let (npass, dca_l, dca_cs, temp_orig) = match self.dca {
            Some(c) => (3usize, c.l as i32, c.cs as i32, c.orig as i32),
            None => (1, 0, 0, 0),
        };
        let dca_lu = dca_l as usize;
        let spp = self.max_splits / npass;
        let splits = spp * npass;
        let sp_i = splits as i32;
        let nqv = npass as i32;

        let local0 = ((pos + 1).saturating_sub(e.window) / e.block) * e.block;
        let nb = if local0 > e.sink { (local0 - e.sink) / e.block } else { 0 };
        let sinkb = e.sink / e.block;

        let mut bs_h = vec![0f32; nkv * nb.max(1)];
        let mut sel_h = vec![0i32; nkv * kmax];
        let mut qrot_h = vec![0f32; npass * nq * d];
        let mut layers_out = Vec::with_capacity(dm.nl);

        unsafe {
            let kfix = e.top_blocks as i32;
            launch(&self.k.setup, (1, 1, 1), (32, 1, 1), 0, s,
                kargs![self.io_in.dptr, w_i, s_i, sink_i, keep, kmax_i, dynp, self.ids.ptr, kfix, temp_orig])?;
            let idp = if matches!(self.embed, Embed::Host { .. }) { self.iota.ptr } else { self.ids.ptr };
            launch(&self.k.embed, (1, 1, 1), (256, 1, 1), 0, s, kargs![idp, self.embed.ptr(), self.x.ptr, h_i])?;
        }

        for l in 0..dm.nl {
            let lw = &self.layers[l];
            unsafe {
                launch(&self.k.rms, (1, 1, 1), (256, 1, 1), 0, s, kargs![self.x.ptr, lw.ln1.ptr, self.xn.ptr, h_i, eps])?;
            }
            self.linear(&lw.wqkv, self.xn.ptr, self.qkv.ptr, 1, 0.0)?;
            let li = self.index.as_ref().and_then(|ix| ix.layers.iter().position(|&x| x == l));
            let ti = self.tier_layer[l];
            let kl_i = e.layer_top_blocks.get(l).copied().unwrap_or(0) as i32;
            let (ck, cv, ld, ring, arena, nu, u0) = match (ti, &self.tier) {
                (Some(ti), Some(t)) => {
                    let (ck, cv) = t.kv_ptrs(ti);
                    (ck, cv, t.ld, RING as i32, t.arena.dptr, t.nu as i32, (ti * nkv) as i32)
                }
                _ => {
                    let (ck, cv) = self.layer_cache(l);
                    (ck, cv, self.nmax, 0i32, 0u64, 0i32, 0i32)
                }
            };
            let ld_i = ld as i32;
            let (qpre_p, kpre_p) = match (&self.index, li) {
                (Some(ix), Some(_)) => (ix.qpre.ptr, ix.kpre.ptr),
                _ => (null, null),
            };
            let (c_i, z_i) = (1i32, 0i32);
            unsafe {
                launch(&self.k.qkv, (1, (nq + 2 * nkv) as u32, 1), (d as u32, 1, 1), 0, s,
                    kargs![self.qkv.ptr, lw.bqkv.ptr, self.inv_freq.ptr, self.att, c_i, z_i, ld_i, self.qrot.ptr, ck, cv, qpre_p, kpre_p,
                           dynp, ring, sink_i, arena, nu, u0, 0i32, dca_l, dca_cs, 1.0f32, u0])?;
            }
            if let (Some(ti_l), Some(t)) = (ti, &self.tier) {
                let (klo_p, nu_k8, u0_k8) = t.klo_args(ti_l);
                unsafe {
                    launch(&self.k.kgroup, (1, nkv as u32, 1), (d as u32, 1, 1), 0, s,
                        kargs![ck, ld_i, sink_i, ring, 0i32, dynp, arena, nu, u0, 0i32, t.kst.dptr, 0i32, klo_p, nu_k8, u0_k8])?;
                }
            }
            let pruned = self.ecfg.layers[l] == LayerPolicy::Memory && li.is_some();
            if let (Some(ix), Some(li)) = (&self.index, li) {
                let carry = ix.carry.at(li * nkv * d * 4);
                let u0_ix = li * nkv;
                let (dphi, dpsi) = (dm.dphi(), dm.dpsi());
                let (nd, nphi, npsi, zero_l) = (d as i32, dphi as i32, dpsi as i32, 0i64);
                let (gd, gphi, gpsi, gw1k, gw1q, gw2) = (d as i64, dphi as i64, dpsi as i64, (dphi * 256) as i64, (dpsi * 256) as i64, (256 * ix.di) as i64);
                let (codes_g, scales_g) = ((self.nmax * ix.cb) as i64, self.nmax as i64);
                let (no, yes) = (0i32, 1i32);
                unsafe {
                    launch(&ix.f_mlp1, (8, nkv as u32, 1), (256, 1, 1), 0, s,
                        kargs![ix.kpre.ptr, gd, nd, carry, gd, nphi, ix.wp("phi_w1", u0_ix, dphi * 256), gw1k, ix.wp("phi_b1", u0_ix, 256),
                               ix.wp("k_mu", u0_ix, dphi), ix.wp("k_sd", u0_ix, dphi), gphi, ix.hid.ptr, dynp, no])?;
                    launch(&ix.f_mlp2, (nkv as u32, 1, 1), (256, 1, 1), 0, s,
                        kargs![ix.hid.ptr, ix.wp("phi_w2", u0_ix, 256 * ix.di), gw2, ix.wp("phi_b2", u0_ix, ix.di), null,
                               ix.codes.at(u0_ix * self.nmax * ix.cb), codes_g, ix.scales.at(u0_ix * self.nmax * 2), scales_g, dynp, no])?;
                }
                dtod_async(carry, ix.kpre.ptr, nkv * d * 4, s)?;
                if pruned {
                    let nbmax = (self.nmax - e.sink) / e.block;
                    let (zero_n, ldn) = (0i32, self.nmax as i64);
                    unsafe {
                        launch(&ix.f_mlp1, (8, nkv as u32, 1), (256, 1, 1), 0, s,
                            kargs![ix.qpre.ptr, gpsi, npsi, ix.qpre.ptr, zero_l, npsi, ix.wp("psi_w1", u0_ix, dpsi * 256), gw1q,
                                   ix.wp("psi_b1", u0_ix, 256), ix.wp("q_mu", u0_ix, dpsi), ix.wp("q_sd", u0_ix, dpsi), gpsi, ix.hid.ptr, dynp, yes])?;
                        launch(&ix.f_mlp2, (nkv as u32, 1, 1), (256, 1, 1), 0, s,
                            kargs![ix.hid.ptr, ix.wp("psi_w2", u0_ix, 256 * ix.di), gw2, ix.wp("psi_b2", u0_ix, ix.di), ix.z.ptr,
                                   null, zero_l, null, zero_l, dynp, yes])?;
                        let codes0 = ix.codes.at((u0_ix * self.nmax + e.sink) * ix.cb);
                        let scales0 = ix.scales.at((u0_ix * self.nmax + e.sink) * 2);
                        launch(&ix.f_score, (nbmax.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, s,
                            kargs![codes0, scales0, ix.z.ptr, zero_n, ldn, ix.bs.ptr, dynp])?;
                        launch(&ix.f_radix_dyn, (nkv as u32, 1, 1), (1024, 1, 1), 0, s, kargs![ix.bs.ptr, dynp, ix.sel.ptr, ix.thr.ptr, kmax_i, kl_i])?;
                    }
                    // Punto de inspección: sincroniza ANTES de `tier_post` (el worker CPU sigue dormido para esta capa)
                    if nb > 0 {
                        s.sync()?;
                        dtoh(&mut bs_h[..nkv * nb], ix.bs.ptr)?;
                        dtoh(&mut sel_h, ix.sel.ptr)?;
                        dtoh(&mut qrot_h, self.qrot.ptr)?;
                        let k_eff = e.k_for_layer(l, nb).min(kmax);
                        let mut heads = Vec::with_capacity(nkv);
                        for hv in 0..nkv {
                            let bs = &bs_h[hv * nb..(hv + 1) * nb];
                            let sel = &sel_h[hv * kmax..hv * kmax + k_eff];
                            let mut thr_score = f32::INFINITY;
                            let mut topk_max_qk = f32::NEG_INFINITY;
                            let mut topk_max_blk = 0usize;
                            let mut topk_max_by_q = [f32::NEG_INFINITY; PROBE_G_MAX];
                            let mut tmp_q = [f32::NEG_INFINITY; PROBE_G_MAX];

                            let eval_blk = |blk: usize, out: &mut [f32; PROBE_G_MAX]| -> Result<()> {
                                let var = dca_var(pos, e.sink, blk, dca_lu);
                                if let (Some(ti_l), Some(t)) = (ti, &self.tier) {
                                    let klo_opt = match (t.k8_slot[ti_l], &t.arena_klo) {
                                        (Some(k8i), Some(buf)) => Some((buf.as_slice::<u8>(), t.nu_k8, k8i * nkv + hv)),
                                        _ => None,
                                    };
                                    block_qk_v4(
                                        &qrot_h, nq, d, dm.g, hv, var,
                                        t.arena.as_slice::<u8>(), t.kst.as_slice::<u8>(),
                                        t.nu, ti_l * nkv + hv, sinkb + blk, klo_opt, out,
                                    );
                                    Ok(())
                                } else {
                                    let (ck_l, _) = self.layer_cache(l);
                                    block_qk_vram(&qrot_h, nq, d, dm.g, hv, var, ck_l, self.nmax, e.sink, blk, out)
                                }
                            };

                            for &sb in sel {
                                let b = sb as usize;
                                if b < nb {
                                    if bs[b] < thr_score {
                                        thr_score = bs[b];
                                    }
                                    eval_blk(b, &mut tmp_q)?;
                                    for j in 0..dm.g {
                                        if tmp_q[j] > topk_max_by_q[j] {
                                            topk_max_by_q[j] = tmp_q[j];
                                        }
                                        if tmp_q[j] > topk_max_qk {
                                            topk_max_qk = tmp_q[j];
                                            topk_max_blk = b;
                                        }
                                    }
                                }
                            }
                            if !thr_score.is_finite() {
                                thr_score = f32::NEG_INFINITY;
                            }

                            let mut t_evals = Vec::with_capacity(targets.len());
                            for tgt in targets {
                                let b_lo = tgt.b0.min(nb - 1);
                                let b_hi = tgt.b1.min(nb - 1).max(b_lo);
                                let mut best_blk = b_lo;
                                let mut best_rank = usize::MAX;
                                let mut best_sc = f32::NEG_INFINITY;
                                let mut in_topk = false;
                                let mut qk_max = f32::NEG_INFINITY;
                                let mut qk_head = 0usize;
                                let mut qk_blk = b_lo;
                                let mut qk_by_q = [f32::NEG_INFINITY; PROBE_G_MAX];

                                for b in b_lo..=b_hi {
                                    let sc_b = bs[b];
                                    let rank_b = 1 + bs.iter().enumerate()
                                        .filter(|&(ob, &ov)| ov > sc_b || (ov == sc_b && ob < b))
                                        .count();
                                    if sel.contains(&(b as i32)) {
                                        in_topk = true;
                                    }
                                    if rank_b < best_rank {
                                        best_rank = rank_b;
                                        best_blk = b;
                                        best_sc = sc_b;
                                    }
                                    eval_blk(b, &mut tmp_q)?;
                                    for j in 0..dm.g {
                                        if tmp_q[j] > qk_by_q[j] {
                                            qk_by_q[j] = tmp_q[j];
                                        }
                                        if tmp_q[j] > qk_max {
                                            qk_max = tmp_q[j];
                                            qk_head = j;
                                            qk_blk = b;
                                        }
                                    }
                                }
                                t_evals.push(TargetEval {
                                    best_blk,
                                    in_topk,
                                    rank: best_rank,
                                    idx_score: best_sc,
                                    qk_max,
                                    qk_head,
                                    qk_blk,
                                    qk_by_q,
                                });
                            }
                            heads.push(HeadProbe {
                                kv_head: hv,
                                k: k_eff,
                                nb,
                                thr_score,
                                topk_max_qk,
                                topk_max_blk,
                                topk_max_by_q,
                                targets: t_evals,
                            });
                        }
                        layers_out.push(LayerProbe { layer: l, heads });
                    }
                }
            }

            let blist = match (pruned, ti, &self.tier) {
                (true, Some(ti), Some(t)) => {
                    let ix = self.index.as_ref().unwrap();
                    let nbm = t.nbmax as i32;
                    unsafe {
                        launch(&self.k.tier_post, (1, 1, 1), (1024, 1, 1), 0, s,
                            kargs![ix.sel.ptr, dynp, t.blk2slot_ptr(ti), nbm, self.qrot.ptr, t.req_dptr(ti), kmax_i, t.req_flag_dptr(ti),
                                   self.toks.ptr, self.ntok2.ptr, nqv, kl_i])?;
                    }
                    (self.toks.ptr, self.ntok2.ptr, t.near as i32, self.toks.at(nkv * kmax * 4))
                }
                (true, _, _) => (self.index.as_ref().unwrap().sel.ptr, null, sink_i, null),
                _ => (null, null, 0i32, null),
            };
            let (blist, nblk, badd, bpos) = blist;
            for pass in 0..npass {
                let region = if npass == 1 { -1i32 } else { pass as i32 };
                let qv = self.qrot.at(pass * nq * d * 4);
                let (soff, sstr) = ((pass * spp) as i32, splits as i32);
                let (hk, hv, hks, hvs, hrows, hot_u) = match (ti, &self.tier) {
                    (Some(ti), Some(t)) => {
                        let (a, b, c, d2) = t.hot_ptrs(ti);
                        (a, b, c, d2, t.hrows as i32, (ti * nkv) as i32)
                    }
                    _ => (null, null, null, null, 0i32, 0i32),
                };
                unsafe {
                    launch(&self.k.decode_blk, (spp as u32, nkv as u32, 1), (128, 1, 1), 0, s,
                        kargs![qv, ck, cv, ld_i, blist, kmax_i, nblk, badd, sink_i, ring, dynp, self.pm.ptr, self.pl.ptr, self.pacc.ptr,
                               region, dca_l, bpos, soff, sstr, hk, hv, hks, hvs, hrows, hot_u, kl_i])?;
                }
            }
            match (ti, &self.tier, pruned) {
                (Some(ti), Some(t), true) => unsafe {
                    let err = self.io_out.dptr + 8;
                    launch(&self.k.reduce_tier, (nq as u32, 1, 1), (d as u32, 1, 1), 0, s,
                        kargs![self.pm.ptr, self.pl.ptr, self.pacc.ptr, sp_i, self.attn_o.ptr, t.resp_dptr(ti), t.resp_flag_dptr(ti), dynp, err])?;
                    self.evs[l].record(s)?;
                    self.side.wait(&self.evs[l])?;
                    let (nu_i, u0_i, sinkb_i, hrows, nbm) = (t.nu as i32, (ti * nkv) as i32, (e.sink / 16) as i32, t.hrows as i32, t.nbmax as i32);
                    let (hk, hv, hks, hvs) = t.hot_ptrs(ti);
                    let (klo_p, nu_k8, u0_k8) = t.klo_args(ti);
                    launch(&self.k.promote, ((nkv * t.cfg.promote_max).max(1) as u32, 1, 1), (256, 1, 1), 0, &self.side,
                        kargs![t.promo_dptr(ti), t.arena.dptr, t.kst.dptr, nu_i, u0_i, sinkb_i, hk, hv, hks, hvs, hrows, t.blk2slot_ptr(ti), nbm,
                               klo_p, nu_k8, u0_k8])?;
                },
                _ => unsafe {
                    launch(&self.k.reduce, (nq as u32, 1, 1), (d as u32, 1, 1), 0, s,
                        kargs![self.pm.ptr, self.pl.ptr, self.pacc.ptr, sp_i, self.attn_o.ptr, null])?;
                },
            }
            self.linear(&lw.wo, self.attn_o.ptr, self.x.ptr, 1, 1.0)?;
            unsafe {
                launch(&self.k.rms, (1, 1, 1), (256, 1, 1), 0, s, kargs![self.x.ptr, lw.ln2.ptr, self.xn.ptr, h_i, eps])?;
            }
            self.linear(&lw.wgu, self.xn.ptr, self.gu.ptr, 1, 0.0)?;
            unsafe {
                launch(&self.k.silu, (i_sz.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, s, kargs![self.gu.ptr, self.act.ptr, i_i, one])?;
            }
            self.linear(&lw.wd, self.act.ptr, self.x.ptr, 1, 1.0)?;
        }

        unsafe {
            launch(&self.k.rms, (1, 1, 1), (256, 1, 1), 0, s, kargs![self.x.ptr, self.norm.ptr, self.xn.ptr, h_i, eps])?;
        }
        self.lm_head()?;
        unsafe {
            launch(&self.k.argmax, (1, 1, 1), (1024, 1, 1), 0, s, kargs![self.logits.ptr, v_i, self.amax.ptr])?;
        }
        if self.tier.is_some() {
            self.ev_join.record(&self.side)?;
            s.wait(&self.ev_join)?;
        }
        unsafe {
            launch(&self.k.finish, (1, 1, 1), (32, 1, 1), 0, s, kargs![self.amax.ptr, dynp, self.io_out.dptr])?;
        }
        s.query()?;
        let o = self.io_out.ptr as *const i32;
        let t0 = Instant::now();
        let mut spins = 0u32;
        while unsafe { read_volatile(o.add(1)) } != seq {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins & 0xffff == 0 {
                s.query()?;
                if t0.elapsed() > Duration::from_secs(20) {
                    return Err(format!("step_probe {seq} no terminó en 20 s").into());
                }
            }
        }
        if unsafe { read_volatile(o.add(2)) } != 0 {
            return Err("buzón: la CPU no respondió a tiempo (step_probe)".into());
        }
        Ok((unsafe { read_volatile(o) } as u32, StepProbe { pos, nb, layers: layers_out }))
    }
}
