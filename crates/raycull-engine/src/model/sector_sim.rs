//! Simulador offline / por sonda del Índice Jerárquico por Sectores ("Tickets / Carpetas").
//!
//! Construye tickets jerárquicamente desde la base de 64 tokens (`64 → 128 → 256 → 512 → 1024`) a partir de los
//! códigos int4 (`ix.codes` + `ix.scales`) generados en el prefill (sin re-ejecutar el MLP y sin tocar la ruta
//! caliente ni el CUDA Graph), y mide recall de carpeta y poda de distractores para 7 agregadores:
//!   - `centroid`      : media μ_r de los códigos del sector (z · μ_r)
//!   - `centroid_n`    : centroide L2-normalizado (z · μ̂_r)
//!   - `maxpool`       : máximo por coordenada u_r = max_t c_t (z · u_r)
//!   - `signed_max`    : extremo por magnitud con signo argmax_t |c_{t,i}| (z · s_r)
//!   - `bbox[min,max]` : caja [min, max] por coordenada (cota superior exacta Σ_i max(z_i l_i, z_i u_i))
//!   - `ball(μ+‖z‖R)`  : bola L2 (z · μ_r + ‖z‖ · R_r, cota Cauchy-Schwarz)
//!   - `oracle_max`    : cota teórica max_{b ∈ sector} bs[b]
use super::*;
use crate::tier::RING;
use half::f16;
use std::ptr::{read_volatile, write_volatile};
use std::time::{Duration, Instant};

const MAX_DI: usize = 32;

#[derive(Clone, Copy, Debug)]
pub enum TicketAgg {
    Centroid,
    CentroidNorm,
    MaxPool,
    SignedMax,
    BBox,
    Ball,
    Oracle,
}

impl TicketAgg {
    pub const ALL: [Self; 7] = [
        Self::Centroid,
        Self::CentroidNorm,
        Self::MaxPool,
        Self::SignedMax,
        Self::BBox,
        Self::Ball,
        Self::Oracle,
    ];
    pub const FAST_BBOX: [Self; 4] = [Self::MaxPool, Self::SignedMax, Self::BBox, Self::Oracle];

    pub fn name(self) -> &'static str {
        match self {
            Self::Centroid => "centroid",
            Self::CentroidNorm => "centroid_n",
            Self::MaxPool => "maxpool",
            Self::SignedMax => "signed_max",
            Self::BBox => "bbox[min,max]",
            Self::Ball => "ball(μ+‖z‖R)",
            Self::Oracle => "oracle_max",
        }
    }
}

struct SectorGrid {
    sector_tokens: usize,
    blks_per_sec: usize,
    n_sec: usize,
    /// `mean` y `radius` solo se guardan si `with_stats == true` (sectores ≥ 256) para contener la RAM a 1M.
    with_stats: bool,
    mean: Vec<Vec<f32>>,
    lo: Vec<Vec<f32>>,
    hi: Vec<Vec<f32>>,
    radius: Vec<Vec<f32>>,
}

pub struct SectorBank {
    pub di: usize,
    pub nkv: usize,
    pub nb: usize,
    pub layers: Vec<usize>,
    grids: Vec<SectorGrid>,
}

pub struct StepTokidx {
    pub nb: usize,
    pub layers: Vec<(usize, usize, Vec<f32>, Vec<f32>)>,
}

pub struct NeedleCapture {
    pub needle_idx: usize,
    pub hit: bool,
    pub winning_distractor: Option<usize>,
    pub tokidx: StepTokidx,
}

/// Construye el nivel base (`base_toks = 64`) en una sola pasada sobre los códigos int4 de una unidad.
fn build_base_unit(codes: &[u8], scales: &[u16], di: usize, cb: usize, nfar: usize, base_toks: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<u32>) {
    let n_sec = nfar.div_ceil(base_toks);
    let mut sum = vec![0f32; n_sec * di];
    let mut lo = vec![f32::INFINITY; n_sec * di];
    let mut hi = vec![f32::NEG_INFINITY; n_sec * di];
    let mut cnts = vec![0u32; n_sec];
    for s in 0..n_sec {
        let t0 = s * base_toks;
        let t1 = (t0 + base_toks).min(nfar);
        cnts[s] = (t1 - t0) as u32;
        let off = s * di;
        for t in t0..t1 {
            let sc = f16::from_bits(scales[t]).to_f32();
            let row = &codes[t * cb..(t + 1) * cb];
            for j in 0..cb {
                let b = row[j];
                let lo_n = (b & 0x0f) as i32;
                let hi_n = (b >> 4) as i32;
                let q0 = if lo_n >= 8 { lo_n - 16 } else { lo_n };
                let q1 = if hi_n >= 8 { hi_n - 16 } else { hi_n };
                let v0 = q0 as f32 * sc;
                let v1 = q1 as f32 * sc;
                let d0 = 2 * j;
                let d1 = d0 + 1;
                sum[off + d0] += v0;
                sum[off + d1] += v1;
                if v0 < lo[off + d0] { lo[off + d0] = v0; }
                if v0 > hi[off + d0] { hi[off + d0] = v0; }
                if v1 < lo[off + d1] { lo[off + d1] = v1; }
                if v1 > hi[off + d1] { hi[off + d1] = v1; }
            }
        }
    }
    (sum, lo, hi, cnts)
}

/// Fusiona pares contiguos de sectores (`size → 2 * size`).
fn merge_2x(sum: &[f32], lo: &[f32], hi: &[f32], cnts: &[u32], di: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<u32>) {
    let n_in = cnts.len();
    let n_out = n_in.div_ceil(2);
    let mut osum = vec![0f32; n_out * di];
    let mut olo = vec![f32::INFINITY; n_out * di];
    let mut ohi = vec![f32::NEG_INFINITY; n_out * di];
    let mut ocnt = vec![0u32; n_out];
    for s in 0..n_out {
        let a = 2 * s;
        let b = a + 1;
        ocnt[s] = cnts[a] + if b < n_in { cnts[b] } else { 0 };
        let oo = s * di;
        let ao = a * di;
        if b < n_in {
            let bo = b * di;
            for d in 0..di {
                osum[oo + d] = sum[ao + d] + sum[bo + d];
                olo[oo + d] = lo[ao + d].min(lo[bo + d]);
                ohi[oo + d] = hi[ao + d].max(hi[bo + d]);
            }
        } else {
            for d in 0..di {
                osum[oo + d] = sum[ao + d];
                olo[oo + d] = lo[ao + d];
                ohi[oo + d] = hi[ao + d];
            }
        }
    }
    (osum, olo, ohi, ocnt)
}

fn compute_radius(codes: &[u8], scales: &[u16], mean: &[f32], di: usize, cb: usize, nfar: usize, sector_tokens: usize) -> Vec<f32> {
    let n_sec = nfar.div_ceil(sector_tokens);
    let mut rad = vec![0f32; n_sec];
    let mut tok = [0f32; MAX_DI];
    for s in 0..n_sec {
        let t0 = s * sector_tokens;
        let t1 = (t0 + sector_tokens).min(nfar);
        let off = s * di;
        let mut r2_max = 0f32;
        for t in t0..t1 {
            let sc = f16::from_bits(scales[t]).to_f32();
            let row = &codes[t * cb..(t + 1) * cb];
            for j in 0..cb {
                let b = row[j];
                let lo_n = (b & 0x0f) as i32;
                let hi_n = (b >> 4) as i32;
                let q0 = if lo_n >= 8 { lo_n - 16 } else { lo_n };
                let q1 = if hi_n >= 8 { hi_n - 16 } else { hi_n };
                tok[2 * j] = q0 as f32 * sc;
                tok[2 * j + 1] = q1 as f32 * sc;
            }
            let mut r2 = 0f32;
            for d in 0..di {
                let diff = tok[d] - mean[off + d];
                r2 += diff * diff;
            }
            if r2 > r2_max { r2_max = r2; }
        }
        rad[s] = r2_max.sqrt();
    }
    rad
}

impl Qwen2 {
    /// Construye la jerarquía de tickets `64 → 128 → 256 → 512 → 1024` tokens leyendo `ix.codes` unidad a unidad.
    pub fn build_sector_bank(&self, pos_limit: usize) -> Result<SectorBank> {
        let ix = self.index.as_ref().ok_or("build_sector_bank requiere índice cargado")?;
        let e = &self.ecfg;
        let local0 = ((pos_limit + 1).saturating_sub(e.window) / e.block) * e.block;
        let nfar = local0.saturating_sub(e.sink);
        let nb = nfar / e.block;
        if nb == 0 {
            return Err("build_sector_bank: sin bloques lejanos".into());
        }
        let (di, cb, nkv) = (ix.di, ix.cb, ix.nkv);
        let nu = ix.layers.len() * nkv;
        let sizes = [64usize, 128, 256, 512, 1024];
        let mut grids: Vec<SectorGrid> = sizes
            .iter()
            .map(|&st| SectorGrid {
                sector_tokens: st,
                blks_per_sec: st / 16,
                n_sec: nfar.div_ceil(st),
                with_stats: st >= 256,
                mean: Vec::with_capacity(if st >= 256 { nu } else { 0 }),
                lo: Vec::with_capacity(nu),
                hi: Vec::with_capacity(nu),
                radius: Vec::with_capacity(if st >= 256 { nu } else { 0 }),
            })
            .collect();

        let mut codes_u = vec![0u8; nfar * cb];
        let mut scales_u = vec![0u16; nfar];
        for u in 0..nu {
            let c_ptr = ix.codes.at((u * self.nmax + e.sink) * cb);
            let s_ptr = ix.scales.at((u * self.nmax + e.sink) * 2);
            dtoh(&mut codes_u, c_ptr)?;
            dtoh(&mut scales_u, s_ptr)?;
            let (mut sum, mut lo, mut hi, mut cnts) = build_base_unit(&codes_u, &scales_u, di, cb, nfar, 64);
            for (gi, g) in grids.iter_mut().enumerate() {
                if gi > 0 {
                    (sum, lo, hi, cnts) = merge_2x(&sum, &lo, &hi, &cnts, di);
                }
                g.lo.push(lo.clone());
                g.hi.push(hi.clone());
                if g.with_stats {
                    let mut mean = vec![0f32; sum.len()];
                    for (s, &c) in cnts.iter().enumerate() {
                        let inv = 1.0 / (c.max(1) as f32);
                        for d in 0..di { mean[s * di + d] = sum[s * di + d] * inv; }
                    }
                    let rad = compute_radius(&codes_u, &scales_u, &mean, di, cb, nfar, g.sector_tokens);
                    g.mean.push(mean);
                    g.radius.push(rad);
                }
            }
        }
        Ok(SectorBank { di, nkv, nb, layers: ix.layers.clone(), grids })
    }

    /// Ejecuta un paso síncrono idéntico a `step` capturando únicamente `ix.z` y `ix.bs` en cada capa `Memory`.
    pub fn step_capture_tokidx(&mut self, token: u32, pos: usize) -> Result<(u32, StepTokidx)> {
        if pos >= self.nmax {
            return Err(format!("posición {pos} fuera de la caché ({})", self.nmax).into());
        }
        self.check_index()?;
        if self.cache_k.is_none() && self.tier_layer.iter().any(|t| t.is_none()) {
            return Err("sin caché completa todas las capas deben usar los dos niveles".into());
        }
        let dm = self.dims;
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
        let di = self.index.as_ref().map(|ix| ix.di).unwrap_or(16);
        let (keep, kmax_i) = (e.keep, kmax as i32);
        let one = 1i32;
        let (npass, dca_l, dca_cs, temp_orig) = match self.dca {
            Some(c) => (3usize, c.l as i32, c.cs as i32, c.orig as i32),
            None => (1, 0, 0, 0),
        };
        let spp = self.max_splits / npass;
        let splits = spp * npass;
        let sp_i = splits as i32;
        let nqv = npass as i32;

        let local0 = ((pos + 1).saturating_sub(e.window) / e.block) * e.block;
        let nb = if local0 > e.sink { (local0 - e.sink) / e.block } else { 0 };
        let mut cap_layers = Vec::with_capacity(dm.nl);

        unsafe {
            let kfix = e.top_blocks as i32;
            launch(&self.k.setup, (1, 1, 1), (32, 1, 1), 0, s,
                kargs![self.io_in.dptr, w_i, s_i, sink_i, keep, kmax_i, dynp, self.ids.ptr, kfix, temp_orig])?;
            let idp = if matches!(self.embed, Embed::Host { .. }) { self.iota.ptr } else { self.ids.ptr };
            launch(&self.k.embed, (1, 1, 1), (256, 1, 1), 0, s, kargs![idp, self.embed.ptr(), self.x.ptr, h_i])?;
        }

        self.stage_begin()?;
        for l in 0..dm.nl {
            let lw = self.layer_prepare(l)?;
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
            let (c_i, z_i, bqkv_p) = (1i32, 0i32, lw.bqkv_ptr());
            unsafe {
                launch(&self.k.qkv, (1, (nq + 2 * nkv) as u32, 1), (d as u32, 1, 1), 0, s,
                    kargs![self.qkv.ptr, bqkv_p, self.inv_freq.ptr, self.att, c_i, z_i, ld_i, self.qrot.ptr, ck, cv, qpre_p, kpre_p,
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
                    if nb > 0 {
                        s.sync()?;
                        let mut zh = vec![0f32; nkv * di];
                        let mut bsh = vec![0f32; nkv * nb];
                        dtoh(&mut zh, ix.z.ptr)?;
                        dtoh(&mut bsh, ix.bs.ptr)?;
                        let k_eff = e.k_for_layer(l, nb).min(kmax);
                        cap_layers.push((l, k_eff, zh, bsh));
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
            self.layer_release(l)?;
        }
        self.stage_end()?;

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
                    return Err(format!("step_capture_tokidx {seq} no terminó en 20 s").into());
                }
            }
        }
        if unsafe { read_volatile(o.add(2)) } != 0 {
            return Err("buzón: la CPU no respondió a tiempo (step_capture_tokidx)".into());
        }
        Ok((unsafe { read_volatile(o) } as u32, StepTokidx { nb, layers: cap_layers }))
    }
}

fn score_sectors(g: &SectorGrid, u: usize, di: usize, z: &[f32], bs: &[f32], agg: TicketAgg, out: &mut [f32]) {
    let n_sec = g.n_sec;
    let lo = &g.lo[u];
    let hi = &g.hi[u];
    match agg {
        TicketAgg::Centroid => {
            let mean = &g.mean[u];
            for s in 0..n_sec {
                let off = s * di;
                let mut acc = 0f32;
                for d in 0..di { acc += z[d] * mean[off + d]; }
                out[s] = acc;
            }
        }
        TicketAgg::CentroidNorm => {
            let mean = &g.mean[u];
            for s in 0..n_sec {
                let off = s * di;
                let (mut acc, mut n2) = (0f32, 0f32);
                for d in 0..di {
                    let m = mean[off + d];
                    acc += z[d] * m;
                    n2 += m * m;
                }
                out[s] = acc / n2.sqrt().max(1e-8);
            }
        }
        TicketAgg::MaxPool => {
            for s in 0..n_sec {
                let off = s * di;
                let mut acc = 0f32;
                for d in 0..di { acc += z[d] * hi[off + d]; }
                out[s] = acc;
            }
        }
        TicketAgg::SignedMax => {
            for s in 0..n_sec {
                let off = s * di;
                let mut acc = 0f32;
                for d in 0..di {
                    let a = lo[off + d];
                    let b = hi[off + d];
                    let v = if b.abs() >= a.abs() { b } else { a };
                    acc += z[d] * v;
                }
                out[s] = acc;
            }
        }
        TicketAgg::BBox => {
            for s in 0..n_sec {
                let off = s * di;
                let mut acc = 0f32;
                for d in 0..di {
                    let zd = z[d];
                    acc += (zd * lo[off + d]).max(zd * hi[off + d]);
                }
                out[s] = acc;
            }
        }
        TicketAgg::Ball => {
            let mean = &g.mean[u];
            let rad = &g.radius[u];
            let zn = z.iter().map(|&v| v * v).sum::<f32>().sqrt();
            for s in 0..n_sec {
                let off = s * di;
                let mut acc = 0f32;
                for d in 0..di { acc += z[d] * mean[off + d]; }
                out[s] = acc + zn * rad[s];
            }
        }
        TicketAgg::Oracle => {
            let bps = g.blks_per_sec;
            let nb = bs.len();
            for s in 0..n_sec {
                let b0 = s * bps;
                let b1 = (b0 + bps).min(nb);
                let mut mx = f32::NEG_INFINITY;
                for &v in &bs[b0..b1] {
                    if v > mx { mx = v; }
                }
                out[s] = mx;
            }
        }
    }
}

impl SectorBank {
    pub fn evaluate_and_print(&self, captures: &[NeedleCapture], targets: &[ProbeTarget]) {
        let hard_needles = [4usize, 8, 12, 15];
        let n_needles = targets.len();
        println!("\n==================== SIMULACIÓN DE ÍNDICE POR SECTORES (d={}) ====================", self.di);
        println!("bloques lejanos nb={} ({} tokens) · {} agujas evaluadas · fallos en plano: {}",
            self.nb, self.nb * 16, captures.len(), captures.iter().filter(|c| !c.hit).count());

        for g in &self.grids {
            let bps = g.blks_per_sec;
            let n_sec = g.n_sec;
            let (aggs, topks): (&[TicketAgg], &[usize]) = if g.with_stats {
                (&TicketAgg::ALL, &[8, 16, 32, 64, 128, 256])
            } else {
                (&TicketAgg::FAST_BBOX, &[64, 128, 256, 512, 1024])
            };
            println!("\n--- sector_size = {} tokens ({} bloques/sector, {} sectores totales) ---", g.sector_tokens, bps, n_sec);
            println!("{:<14} {:>4} {:>6} | {:>8} {:>9} {:>9} {:>8} | {:>10} | {:>11} {:>11}",
                "agregador", "TopM", "reducc", "L12-24", "cond|flat", "cond|top20", "L16-19", "4duras12-24", "podaDist16", "podaGanad16");

            let mut scores = vec![0f32; n_sec];
            let mut order: Vec<usize> = (0..n_sec).collect();
            let mut in_m = vec![false; n_sec];
            let sec_ranges: Vec<(usize, usize)> = targets
                .iter()
                .map(|t| ((t.b0 / bps).min(n_sec - 1), (t.b1 / bps).min(n_sec - 1)))
                .collect();

            for &agg in aggs {
                let nm = topks.len();
                let mut l12_tot = vec![0usize; nm];
                let mut l12_hit = vec![0usize; nm];
                let mut l12_flat = vec![0usize; nm];
                let mut l12_cond = vec![0usize; nm];
                let mut l12_t20 = vec![0usize; nm];
                let mut l12_t20_hit = vec![0usize; nm];
                let mut l16_tot = vec![0usize; nm];
                let mut l16_hit = vec![0usize; nm];
                let mut h12_tot = vec![0usize; nm];
                let mut h12_hit = vec![0usize; nm];
                let mut dist16_tot = vec![0usize; nm];
                let mut dist16_pruned = vec![0usize; nm];
                let mut wdist_tot = vec![0usize; nm];
                let mut wdist_pruned_while_tgt_in = vec![0usize; nm];

                for cap in captures {
                    let ni = cap.needle_idx;
                    let is_hard = hard_needles.contains(&ni);
                    let (ts0, ts1) = sec_ranges[ni];
                    let tb0 = targets[ni].b0.min(self.nb - 1);
                    let tb1 = targets[ni].b1.min(self.nb - 1).max(tb0);

                    for &(l, k_eff, ref z_all, ref bs_all) in &cap.tokidx.layers {
                        if !(12..=24).contains(&l) { continue; }
                        let is_l16 = (16..=19).contains(&l);
                        let Some(li) = self.layers.iter().position(|&x| x == l) else { continue };
                        let nb_cap = cap.tokidx.nb;

                        for hv in 0..self.nkv {
                            let u = li * self.nkv + hv;
                            let z = &z_all[hv * self.di..(hv + 1) * self.di];
                            let bs = &bs_all[hv * nb_cap..hv * nb_cap + self.nb.min(nb_cap)];

                            let mut best_flat_rank = usize::MAX;
                            for b in tb0..=tb1 {
                                let sb = bs[b];
                                let rk = 1 + bs.iter().enumerate().filter(|&(ob, &ov)| ov > sb || (ov == sb && ob < b)).count();
                                if rk < best_flat_rank { best_flat_rank = rk; }
                            }
                            let flat_in = best_flat_rank <= k_eff;
                            let top20_in = best_flat_rank <= 20;

                            score_sectors(g, u, self.di, z, bs, agg, &mut scores);
                            for (i, slot) in order.iter_mut().enumerate() { *slot = i; }
                            order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));

                            for (mi, &m) in topks.iter().enumerate() {
                                let meff = m.min(n_sec);
                                in_m.fill(false);
                                for &s in &order[..meff] { in_m[s] = true; }
                                let tgt_in = (ts0..=ts1).any(|s| in_m[s]);

                                l12_tot[mi] += 1;
                                if tgt_in { l12_hit[mi] += 1; }
                                if flat_in {
                                    l12_flat[mi] += 1;
                                    if tgt_in { l12_cond[mi] += 1; }
                                }
                                if top20_in {
                                    l12_t20[mi] += 1;
                                    if tgt_in { l12_t20_hit[mi] += 1; }
                                }
                                if is_hard {
                                    h12_tot[mi] += 1;
                                    if tgt_in { h12_hit[mi] += 1; }
                                }
                                if is_l16 {
                                    l16_tot[mi] += 1;
                                    if tgt_in { l16_hit[mi] += 1; }
                                    for j in 0..n_needles {
                                        if j == ni { continue; }
                                        let (ds0, ds1) = sec_ranges[j];
                                        dist16_tot[mi] += 1;
                                        if !(ds0..=ds1).any(|s| in_m[s]) {
                                            dist16_pruned[mi] += 1;
                                        }
                                    }
                                    if let Some(dj) = cap.winning_distractor {
                                        let (ds0, ds1) = sec_ranges[dj];
                                        wdist_tot[mi] += 1;
                                        if tgt_in && !(ds0..=ds1).any(|s| in_m[s]) {
                                            wdist_pruned_while_tgt_in[mi] += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                for (mi, &m) in topks.iter().enumerate() {
                    let pct = |a: usize, b: usize| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
                    let cand_blks = (m.min(n_sec) * bps).min(self.nb);
                    let red = self.nb as f64 / cand_blks.max(1) as f64;
                    println!(
                        "{:<14} {:>4} {:>5.1}x | {:>7.1}% {:>8.1}% {:>9.1}% {:>7.1}% | {:>9.1}% | {:>10.1}% {:>10.1}%",
                        agg.name(), m, red,
                        pct(l12_hit[mi], l12_tot[mi]),
                        pct(l12_cond[mi], l12_flat[mi]),
                        pct(l12_t20_hit[mi], l12_t20[mi]),
                        pct(l16_hit[mi], l16_tot[mi]),
                        pct(h12_hit[mi], h12_tot[mi]),
                        pct(dist16_pruned[mi], dist16_tot[mi]),
                        pct(wdist_pruned_while_tgt_in[mi], wdist_tot[mi]),
                    );
                }
            }
        }
    }
}
