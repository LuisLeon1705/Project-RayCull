//! Paso de decode estático (hito E4) y KV de dos niveles (hito E5).
//!
//! Todos los kernels del paso tienen rejilla y punteros fijos; lo que cambia de un paso a otro (posición,
//! K, inicio de la región local, nº de tokens por cabeza) lo calcula `step_setup` en la GPU a partir de
//! (token, pos, seq) en memoria host mapeada. Así el paso entero se captura una vez en un CUDA Graph y
//! cada token cuesta un solo lanzamiento. El resultado vuelve por zero-copy (sin memcpy ni eventos).
//!
//! Con los dos niveles activos, cada capa Memory publica su selección en el buzón, la CPU atiende los
//! fallos (`crate::tier`) y la GPU fusiona por LSE; las promociones a la caché caliente se aplican en un
//! stream lateral que se une al final del paso.
use super::*;
use crate::tier::{TierCfg, RING};
use std::ptr::{read_volatile, write_volatile};
use std::time::{Duration, Instant};

impl Qwen2 {
    /// Actualiza el código del token actual y, si `pruned`, selecciona los Top-K bloques lejanos
    /// de la capa `li` del índice (ruta plana original o jerárquica de 2 etapas si `ix.sectors` está activo).
    /// Con `also_full_bs = true` (solo diagnóstico `--probe`) además rellena `ix.bs` completo.
    pub(super) fn enqueue_index_layer(&self, li: usize, pruned: bool, kl_i: i32, also_full_bs: bool) -> Result<()> {
        let Some(ix) = &self.index else { return Ok(()); };
        let s = &self.stream;
        let e = &self.ecfg;
        let dm = self.dims;
        let (nkv, d) = (dm.nkv, dm.d);
        let dynp = self.dynb.ptr;
        let null = 0u64;
        let kmax_i = ix.kmax as i32;
        let carry = ix.carry.at(li * nkv * d * 4);
        let u0 = li * nkv;
        let (dphi, dpsi) = (dm.dphi(), dm.dpsi());
        let (nd, nphi, npsi, zero_l) = (d as i32, dphi as i32, dpsi as i32, 0i64);
        let (gd, gphi, gpsi, gw1k, gw1q, gw2) = (
            d as i64, dphi as i64, dpsi as i64,
            (dphi * 256) as i64, (dpsi * 256) as i64, (256 * ix.di) as i64,
        );
        let (codes_g, scales_g) = ((self.nmax * ix.cb) as i64, self.nmax as i64);
        let (no, yes) = (0i32, 1i32);
        unsafe {
            // código int4 del token nuevo (todas las cabezas KV): φ([k_t, k_{t-1}])
            launch(&ix.f_mlp1, (8, nkv as u32, 1), (256, 1, 1), 0, s,
                kargs![ix.kpre.ptr, gd, nd, carry, gd, nphi, ix.wp("phi_w1", u0, dphi * 256), gw1k, ix.wp("phi_b1", u0, 256),
                       ix.wp("k_mu", u0, dphi), ix.wp("k_sd", u0, dphi), gphi, ix.hid.ptr, dynp, no])?;
            launch(&ix.f_mlp2, (nkv as u32, 1, 1), (256, 1, 1), 0, s,
                kargs![ix.hid.ptr, ix.wp("phi_w2", u0, 256 * ix.di), gw2, ix.wp("phi_b2", u0, ix.di), null,
                       ix.codes.at(u0 * self.nmax * ix.cb), codes_g, ix.scales.at(u0 * self.nmax * 2), scales_g, dynp, no])?;
        }
        if let Some(sec) = &ix.sectors {
            let sec_off = u0 * sec.nsecmax;
            let (sink_i, sec_sz_i, nsecmax_i) = (e.sink as i32, sec.sec_size as i32, sec.nsecmax as i32);
            if let Some(tk) = &sec.ticket {
                let gw2_tk = (256 * tk.di) as i64;
                unsafe {
                    launch(&tk.f_mlp1, (8, nkv as u32, 1), (256, 1, 1), 0, s,
                        kargs![ix.kpre.ptr, gd, nd, carry, gd, nphi, tk.wp("phi_w1", u0, dphi * 256), gw1k, tk.wp("phi_b1", u0, 256),
                               tk.wp("k_mu", u0, dphi), tk.wp("k_sd", u0, dphi), gphi, tk.hid.ptr, dynp, no])?;
                    launch(&tk.f_mlp2, (nkv as u32, 1, 1), (256, 1, 1), 0, s,
                        kargs![tk.hid.ptr, tk.wp("phi_w2", u0, 256 * tk.di), gw2_tk, tk.wp("phi_b2", u0, tk.di), tk.z.ptr,
                               null, zero_l, null, zero_l, dynp, no])?;
                    launch(&sec.f_upd_sec, (nkv as u32, 1, 1), (32, 1, 1), 0, s,
                        kargs![null, null, zero_l, tk.z.ptr, sink_i, sec_sz_i, nsecmax_i,
                               sec.sec_lo.at(sec_off * sec.di), sec.sec_hi.at(sec_off * sec.di), sec.sec_sc.at(sec_off * 4), dynp])?;
                }
            } else {
                let ldn = self.nmax as i64;
                unsafe {
                    launch(&sec.f_upd_sec, (nkv as u32, 1, 1), (32, 1, 1), 0, s,
                        kargs![ix.codes.at(u0 * self.nmax * ix.cb), ix.scales.at(u0 * self.nmax * 2), ldn, null,
                               sink_i, sec_sz_i, nsecmax_i,
                               sec.sec_lo.at(sec_off * sec.di), sec.sec_hi.at(sec_off * sec.di), sec.sec_sc.at(sec_off * 4), dynp])?;
                }
            }
        }
        dtod_async(carry, ix.kpre.ptr, nkv * d * 4, s)?;
        if pruned {
            let nbmax = (self.nmax - e.sink) / e.block;
            let (zero_n, ldn) = (0i32, self.nmax as i64);
            let codes0 = ix.codes.at((u0 * self.nmax + e.sink) * ix.cb);
            let scales0 = ix.scales.at((u0 * self.nmax + e.sink) * 2);
            unsafe {
                // consulta z = ψ(q del grupo)
                launch(&ix.f_mlp1, (8, nkv as u32, 1), (256, 1, 1), 0, s,
                    kargs![ix.qpre.ptr, gpsi, npsi, ix.qpre.ptr, zero_l, npsi, ix.wp("psi_w1", u0, dpsi * 256), gw1q,
                           ix.wp("psi_b1", u0, 256), ix.wp("q_mu", u0, dpsi), ix.wp("q_sd", u0, dpsi), gpsi, ix.hid.ptr, dynp, yes])?;
                launch(&ix.f_mlp2, (nkv as u32, 1, 1), (256, 1, 1), 0, s,
                    kargs![ix.hid.ptr, ix.wp("psi_w2", u0, 256 * ix.di), gw2, ix.wp("psi_b2", u0, ix.di), ix.z.ptr,
                           null, zero_l, null, zero_l, dynp, yes])?;
            }
            if let Some(sec) = &ix.sectors {
                let sec_off = u0 * sec.nsecmax;
                let z_sec = if let Some(tk) = &sec.ticket {
                    let gw2_tk = (256 * tk.di) as i64;
                    unsafe {
                        launch(&tk.f_mlp1, (8, nkv as u32, 1), (256, 1, 1), 0, s,
                            kargs![ix.qpre.ptr, gpsi, npsi, ix.qpre.ptr, zero_l, npsi, tk.wp("psi_w1", u0, dpsi * 256), gw1q,
                                   tk.wp("psi_b1", u0, 256), tk.wp("q_mu", u0, dpsi), tk.wp("q_sd", u0, dpsi), gpsi, tk.hid.ptr, dynp, yes])?;
                        launch(&tk.f_mlp2, (nkv as u32, 1, 1), (256, 1, 1), 0, s,
                            kargs![tk.hid.ptr, tk.wp("psi_w2", u0, 256 * tk.di), gw2_tk, tk.wp("psi_b2", u0, tk.di), tk.z.ptr,
                                   null, zero_l, null, zero_l, dynp, yes])?;
                    }
                    tk.z.ptr
                } else {
                    ix.z.ptr
                };
                let (nsecmax_i, bps_i, topk_i, mmax_i, ncand_max_i) = (
                    sec.nsecmax as i32,
                    sec.blks_per_sec as i32,
                    sec.sec_topk as i32,
                    sec.mmax as i32,
                    sec.ncand_max as i32,
                );
                unsafe {
                    // Etapa 1: cota superior bbox por sector → Top-M sectores
                    launch(&sec.f_sec_score, (sec.nsecmax.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, s,
                        kargs![sec.sec_lo.at(sec_off * sec.di), sec.sec_hi.at(sec_off * sec.di), sec.sec_sc.at(sec_off * 4),
                               z_sec, nsecmax_i, bps_i, sec.sec_scores.ptr, dynp])?;
                    launch(&sec.f_sec_topk, (nkv as u32, 1, 1), (1024, 1, 1), 0, s,
                        kargs![sec.sec_scores.ptr, dynp, bps_i, topk_i, sec.sec_sel.ptr, sec.sec_thr.ptr, mmax_i])?;
                    // Etapa 2: puntuación int4 solo en los bloques de los Top-M sectores → Top-K bloques
                    launch(&sec.f_blk_sec, (sec.ncand_max.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, s,
                        kargs![codes0, scales0, ix.z.ptr, ldn, sec.sec_sel.ptr, mmax_i, bps_i, topk_i,
                               sec.bs_cand.ptr, sec.cand_blk.ptr, ncand_max_i, dynp])?;
                    launch(&sec.f_top_sec, (nkv as u32, 1, 1), (1024, 1, 1), 0, s,
                        kargs![sec.bs_cand.ptr, sec.cand_blk.ptr, ncand_max_i, bps_i, topk_i, mmax_i, dynp,
                               ix.sel.ptr, ix.thr.ptr, kmax_i, kl_i])?;
                    if also_full_bs {
                        launch(&ix.f_score, (nbmax.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, s,
                            kargs![codes0, scales0, ix.z.ptr, zero_n, ldn, ix.bs.ptr, dynp])?;
                    }
                }
            } else {
                unsafe {
                    launch(&ix.f_score, (nbmax.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, s,
                        kargs![codes0, scales0, ix.z.ptr, zero_n, ldn, ix.bs.ptr, dynp])?;
                    launch(&ix.f_radix_dyn, (nkv as u32, 1, 1), (1024, 1, 1), 0, s,
                        kargs![ix.bs.ptr, dynp, ix.sel.ptr, ix.thr.ptr, kmax_i, kl_i])?;
                }
            }
        }
        Ok(())
    }

    /// Encola un paso de decode completo (sin sincronizar). No depende de la posición: se puede capturar.
    fn enqueue_step(&self) -> Result<()> {
        let s = &self.stream;
        let e = &self.ecfg;
        let dm = self.dims;
        let (h, nq, nkv, d, i_sz, v) = (dm.h, dm.nq, dm.nkv, dm.d, dm.i, dm.v);
        let (h_i, i_i, v_i) = (h as i32, i_sz as i32, v as i32);
        let eps = self.cfg.rms_norm_eps as f32;
        let dynp = self.dynb.ptr;
        let null = 0u64;
        let (w_i, s_i, sink_i) = (e.window as i32, e.block as i32, e.sink as i32);
        let kmax = self.index.as_ref().map(|ix| ix.kmax).unwrap_or(1);
        let (keep, kmax_i) = (e.keep, kmax as i32);
        let one = 1i32;
        // con Dual Chunk Attention, un pase de atención por región, cada uno con su tercio de los trozos split-K
        let (npass, dca_l, dca_cs, temp_orig) = match self.dca {
            Some(c) => (3usize, c.l as i32, c.cs as i32, c.orig as i32),
            None => (1, 0, 0, 0),
        };
        let spp = self.max_splits / npass;
        let splits = spp * npass;
        let sp_i = splits as i32;
        let nqv = npass as i32;
        unsafe {
            let kfix = e.top_blocks as i32;
            launch(&self.k.setup, (1, 1, 1), (32, 1, 1), 0, s,
                kargs![self.io_in.dptr, w_i, s_i, sink_i, keep, kmax_i, dynp, self.ids.ptr, kfix, temp_orig])?;
            // tabla en VRAM: fila ids[0] (la escribe step_setup); en RAM: fila 0 del búfer mapeado (la copia `step`)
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
            // presupuesto propio de la capa (0 = el global de step_setup)
            let kl_i = e.layer_top_blocks.get(l).copied().unwrap_or(0) as i32;
            // caché de la capa: completa [NKV][nmax] o dos niveles (anillo + caliente) [NKV][ld]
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
                // K del grupo que cierra este paso (si pos+1 es múltiplo de 64), desde el anillo al arena
                let (klo_p, nu_k8, u0_k8) = t.klo_args(ti_l);
                unsafe {
                    launch(&self.k.kgroup, (1, nkv as u32, 1), (d as u32, 1, 1), 0, s,
                        kargs![ck, ld_i, sink_i, ring, 0i32, dynp, arena, nu, u0, 0i32, t.kst.dptr, 0i32, klo_p, nu_k8, u0_k8])?;
                }
            }
            let pruned = self.ecfg.layers[l] == LayerPolicy::Memory && li.is_some();
            if let Some(li) = li {
                self.enqueue_index_layer(li, pruned, kl_i, false)?;
            }
            // lista de bloques que atiende la GPU: selección completa (KV en VRAM) o solo aciertos calientes
            let blist = match (pruned, ti, &self.tier) {
                (true, Some(ti), Some(t)) => {
                    let ix = self.index.as_ref().unwrap();
                    let nbm = t.nbmax as i32;
                    unsafe {
                        launch(&self.k.tier_post, (1, 1, 1), (1024, 1, 1), 0, s,
                            kargs![ix.sel.ptr, dynp, t.blk2slot_ptr(ti), nbm, self.qrot.ptr, t.req_dptr(ti), kmax_i, t.req_flag_dptr(ti),
                                   self.toks.ptr, self.ntok2.ptr, nqv, kl_i])?;
                    }
                    // hblk (bloques de los aciertos) va detrás de hlist: posiciones para las regiones de DCA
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
                    // promociones a la caché caliente en el stream lateral (fuera de la ruta crítica)
                    self.evs[l].record(s)?;
                    self.side.wait(&self.evs[l])?;
                    let (nu_i, u0_i, sinkb, hrows, nbm) = (t.nu as i32, (ti * nkv) as i32, (e.sink / 16) as i32, t.hrows as i32, t.nbmax as i32);
                    let (hk, hv, hks, hvs) = t.hot_ptrs(ti);
                    let (klo_p, nu_k8, u0_k8) = t.klo_args(ti);
                    launch(&self.k.promote, ((nkv * t.cfg.promote_max).max(1) as u32, 1, 1), (256, 1, 1), 0, &self.side,
                        kargs![t.promo_dptr(ti), t.arena.dptr, t.kst.dptr, nu_i, u0_i, sinkb, hk, hv, hks, hvs, hrows, t.blk2slot_ptr(ti), nbm,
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
        Ok(())
    }

    /// Un paso de decode: procesa `token` en la posición `pos` y devuelve el siguiente (argmax).
    /// Con `use_graph` la primera llamada captura el grafo y las siguientes lo relanzan.
    pub fn step(&mut self, token: u32, pos: usize) -> Result<u32> {
        if pos >= self.nmax {
            return Err(format!("posición {pos} fuera de la caché ({})", self.nmax).into());
        }
        self.check_index()?;
        if self.cache_k.is_none() && self.tier_layer.iter().any(|t| t.is_none()) {
            return Err("sin caché completa todas las capas deben usar los dos niveles".into());
        }
        self.seq = self.seq.wrapping_add(1).max(1);
        let seq = self.seq as i32;
        let p = self.io_in.ptr as *mut i32;
        let o_mut = self.io_out.ptr as *mut i32;
        unsafe {
            write_volatile(o_mut.add(2), 0); // limpia la bandera de error del buzón antes de cada paso
            write_volatile(p, token as i32);
            write_volatile(p.add(1), pos as i32);
            write_volatile(p.add(2), seq);
        }
        if let Embed::Host { .. } = self.embed {
            let (ids_dev, iota) = (self.ids.ptr, self.iota.ptr);
            self.embed.prepare(&[token], ids_dev, iota);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if self.use_graph {
            if self.graph.is_none() {
                self.stream.begin_capture()?;
                let r = self.enqueue_step();
                let g = self.stream.end_capture();
                r?;
                self.graph = Some(g?);
            }
            self.graph.as_ref().unwrap().launch(&self.stream)?;
        } else {
            self.enqueue_step()?;
        }
        self.stream.query()?; // en WDDM fuerza el envío del lote
        let o = self.io_out.ptr as *const i32;
        let t0 = Instant::now();
        let mut spins = 0u32;
        while unsafe { read_volatile(o.add(1)) } != seq {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins & 0xffff == 0 {
                self.stream.query()?;
                if t0.elapsed() > Duration::from_secs(20) {
                    return Err(format!("el paso {seq} no terminó en 20 s").into());
                }
            }
        }
        if unsafe { read_volatile(o.add(2)) } != 0 {
            return Err("buzón: la CPU no respondió a tiempo (nivel en RAM)".into());
        }
        // fracción media atendida por las capas Memory (analítica, teniendo en cuenta presupuestos por capa)
        let e = &self.ecfg;
        let local0 = ((pos + 1).saturating_sub(e.window) / e.block) * e.block;
        if local0 > e.sink {
            if let Some(ix) = &self.index {
                let nb = (local0 - e.sink) / e.block;
                let (mut sum, mut cnt) = (0f64, 0usize);
                for (l, &pol) in e.layers.iter().enumerate() {
                    if pol == LayerPolicy::Memory && ix.layers.contains(&l) {
                        let k = e.k_for_layer(l, nb).min(ix.kmax);
                        sum += (e.sink + k * e.block + pos + 1 - local0) as f64 / (pos + 1) as f64;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    self.last_attended = sum / cnt as f64;
                }
            }
        }
        Ok(unsafe { read_volatile(o) } as u32)
    }

    /// Activa el KV de dos niveles en las capas Memory con índice. Con `migrate = Some(n)` pasa a los dos
    /// niveles las n posiciones ya escritas en la caché completa (tras un prefill); si todas las capas
    /// quedan en dos niveles libera la caché completa.
    pub fn enable_tier(&mut self, gpu: &Gpu, cfg: TierCfg, migrate: Option<usize>) -> Result<()> {
        let ix = self.index.as_ref().ok_or("los dos niveles necesitan el índice por token")?;
        let mut tl = vec![None; self.cfg.num_hidden_layers];
        let mut nt = 0;
        for (l, slot) in tl.iter_mut().enumerate() {
            if self.ecfg.layers[l] == LayerPolicy::Memory && ix.layers.contains(&l) {
                *slot = Some(nt);
                nt += 1;
            }
        }
        if nt == 0 {
            return Err("ninguna capa Memory con índice".into());
        }
        if self.cache_k.is_none() && nt < self.cfg.num_hidden_layers {
            return Err("sin caché completa todas las capas deben ser Memory con índice (preset sparse-all)".into());
        }
        let mut k8_flags = Vec::with_capacity(nt);
        for (l, ti) in tl.iter().enumerate() {
            if ti.is_some() {
                k8_flags.push(self.ecfg.is_k8(l));
            }
        }
        let dm = self.dims;
        let mut t = Tier::new(gpu, nt, dm, self.ecfg.sink, self.nmax, ix.kmax, cfg, self.dca.map(|c| c.l).unwrap_or(0), &k8_flags)?;
        memset_async(t.blk2slot.ptr, 0xff, t.blk2slot.bytes, &self.stream)?;
        if let Some(n) = migrate {
            let (n_i, nmax_i, ld_i, sink_i, ring_i, nu_i) = (n as i32, self.nmax as i32, t.ld as i32, self.ecfg.sink as i32, RING as i32, t.nu as i32);
            for (l, ti) in tl.iter().enumerate() {
                if let Some(ti) = *ti {
                    let (ck, cv) = self.layer_cache(l);
                    let (tk, tv) = t.kv_ptrs(ti);
                    let u0 = (ti * dm.nkv) as i32;
                    let (klo_p, nu_k8, u0_k8) = t.klo_args(ti);
                    unsafe {
                        launch(&self.k.migrate, (n as u32, (2 * dm.nkv) as u32, 1), (dm.d as u32, 1, 1), 0, &self.stream,
                            kargs![ck, cv, nmax_i, n_i, tk, tv, ld_i, sink_i, ring_i, t.arena.dptr, nu_i, u0])?;
                        // K de los grupos completos desde la caché completa (por posición); el incompleto del final
                        // lo cierra el decode desde el anillo
                        let ng = n / crate::tier::KGRP;
                        if ng > 0 {
                            launch(&self.k.kgroup, (ng as u32, dm.nkv as u32, 1), (dm.d as u32, 1, 1), 0, &self.stream,
                                kargs![ck, nmax_i, sink_i, 0i32, 0i32, 0u64, t.arena.dptr, nu_i, u0, 0i32, t.kst.dptr, 0i32,
                                       klo_p, nu_k8, u0_k8])?;
                        }
                    }
                }
            }
        }
        self.stream.sync()?;
        if nt == self.cfg.num_hidden_layers {
            self.cache_k = None;
            self.cache_v = None;
        }
        // el hilo que lanza los pasos sondea el resultado: núcleo 0, fuera del coordinador y del pool
        crate::pool::pin_current_thread(0);
        t.start_worker();
        self.tier = Some(t);
        self.tier_layer = tl;
        self.graph = None;
        Ok(())
    }
}

impl Drop for Qwen2 {
    fn drop(&mut self) {
        let _ = self.stream.sync();
        let _ = self.side.sync();
        if let Some(st) = &self.weight_stage {
            let _ = st.copy.sync();
        }
        if let Some(t) = &mut self.tier {
            t.stop_worker();
        }
    }
}
