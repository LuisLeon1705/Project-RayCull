//! Tests de integración en GPU (marcados `#[ignore]`; ejecutar con `cargo test --workspace -- --ignored`).
//!
//! Validan directamente los kernels compilados de `raycull-cuda` frente a referencias escalares en `f64`:
//!  1. Tesela v4 GPU↔CPU (`D=64` y `D=128`): `tier_migrate` + `kgroup_put` → `tier::attend_block` y
//!     `tier_promote` → `attn_decode_blk` + `attn_decode_reduce`.
//!  2. Prefill con tensor cores + fusión LSE multi-segmento (`SEG=1` vs `SEG=8` vs referencia bf16/f64).
//!  3. Dual Chunk Attention en las 3 regiones (`intra` / `succ` / `inter`) en prefill TC, decode GPU y CPU tier.
//!  4. Índice por token (`d=16` y `d=32`, `D=64` y `D=128`): `tok_codes_i4`, `tok_query_batch`,
//!     `tok_scores_tiles`, `tok_mlp1`/`tok_mlp2`, `tok_scores_i4_ld` y `radix_topk_dyn` (empates y límites).
//!  5. Precisión selectiva de `K` (`--k8-layers`): `kgroup_put(klo4)` → `attend_block_klo`, `tier_promote(bf16)` y `gather_tiles(klo4)`.
//!  6. Índice jerárquico por sectores (`bbox [lo, hi]` int8): construcción, fusión por trozos, actualización
//!     incremental, cota superior `2× __dp4a`, equivalencia plena y búsqueda selectiva en 2 etapas.
//!  7. Geometrías generalizadas `G=4` (Llama-3.1-8B: 32Q/8KV) y `G=5` (Qwen2.5-14B: 40Q/8KV): Tesela v4, `K8`,
//!     `qkv_rope` sin sesgos QKV (`bias = nullptr`) y sectores híbridos (`tickets d=32 → blks d=16`).
//!  8. Streaming de pesos por capa (`--vram-layers`) con doble búfer DMA (`HostBuf` → 2 ranuras VRAM) capturado
//!     en CUDA Graph: paridad exacta bit a bit frente a pesos residentes en VRAM.
use half::{bf16, f16};
use raycull_cuda::*;
use raycull_engine::tier::{attend_block, attend_block_klo, klo_bytes, kst_bytes, tile_bytes, tq_unrotate, PState, KGRP, TQ_LEVELS};
use std::sync::Mutex;

static GPU_LOCK: Mutex<()> = Mutex::new(());

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StepDyn {
    pos: i32,
    token: i32,
    seq: i32,
    pruned: i32,
    local0: i32,
    nfar: i32,
    nb: i32,
    k: i32,
    qscale: f32,
    pad: [i32; 7],
}

struct Rng(u32);
impl Rng {
    fn new(seed: u32) -> Self {
        Self(seed.max(1))
    }
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn sym(&mut self) -> f32 {
        (self.next() % 20000) as f32 / 10000.0 - 1.0
    }
}

fn read_f16(b: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32()
}

/// Reconstruye K y V de la posición absoluta `p` y unidad `u` desde el arena tesela v4 y `kst`.
fn decode_v4_token(arena: &[u8], kst: &[u8], nu: usize, u: usize, p: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let tile = tile_bytes(d);
    let kstb = kst_bytes(d);
    let (kb4, qb3) = (d / 2, 3 * d / 8);
    let t = &arena[((p / 16) * nu + u) * tile..];
    let ks = &kst[((p / KGRP) * nu + u) * kstb..];
    let tt = p % 16;
    let k: Vec<f64> = (0..d)
        .map(|c| {
            let lo = read_f16(ks, c) as f64;
            let es = read_f16(ks, d + c) as f64;
            let code = ((t[tt * kb4 + c / 2] >> (4 * (c & 1))) & 15) as f64;
            lo + code * es
        })
        .collect();
    let off = 16 * kb4 + tt * qb3;
    let sc = read_f16(&t[16 * kb4 + 16 * qb3..], tt);
    let mut vf: Vec<f32> = (0..d)
        .map(|i| {
            let g8 = i / 8;
            let w = u32::from_le_bytes([t[off + 3 * g8], t[off + 3 * g8 + 1], t[off + 3 * g8 + 2], 0]);
            TQ_LEVELS[((w >> (3 * (i % 8))) & 7) as usize] * sc
        })
        .collect();
    tq_unrotate(u, &mut vf);
    let v: Vec<f64> = vf.into_iter().map(|x| x as f64).collect();
    (k, v)
}

/// Atención exacta escalar en f64 de una consulta `q` (sin escalar) sobre `(keys, vals)`. Devuelve `(out, lse)`.
fn attend_f64(q: &[f64], keys: &[Vec<f64>], vals: &[Vec<f64>]) -> (Vec<f64>, f64) {
    let d = q.len();
    let sc = 1.0 / (d as f64).sqrt();
    let s: Vec<f64> = keys.iter().map(|k| (0..d).map(|i| q[i] * k[i]).sum::<f64>() * sc).collect();
    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
    let l: f64 = w.iter().sum();
    let o: Vec<f64> = (0..d).map(|i| vals.iter().zip(&w).map(|(v, wi)| v[i] * wi).sum::<f64>() / l).collect();
    (o, m + l.ln())
}

// =================================================================================================
// 1. Tesela v4 GPU↔CPU (D=64 y D=128): tier_migrate + kgroup_put → attend_block y tier_promote → decode
// =================================================================================================

fn check_tesela_v4<const D: usize, const G: usize>(gpu: &Gpu, nq: usize, nkv: usize) -> Result<()> {
    assert_eq!(nq, nkv * G);
    let (model_cubin, _) = engine_cubins(D, nq, nkv)?;
    let m = gpu.module(model_cubin)?;
    let f_mig = m.func("tier_migrate")?;
    let f_kg = m.func("kgroup_put")?;
    let f_prom = m.func("tier_promote")?;
    let f_dec = m.func("attn_decode_blk")?;
    let f_red = m.func("attn_decode_reduce")?;
    let s = Stream::new()?;

    let (sink, ring) = (64usize, 4096usize);
    let ld = sink + ring;
    let n = 4 * KGRP; // 256 tokens: [0..64) sumidero, [64..192) lejanos (8 bloques), [192..256) locales
    let (nu, tile, kstb) = (nkv, tile_bytes(D), kst_bytes(D));

    let mut rng = Rng::new(101 + D as u32);
    // K con canales atípicos y desplazamiento por canal (como capas 0 y 27 de Qwen); V uniforme
    let mut k_h = vec![bf16::ZERO; nkv * n * D];
    let mut v_h = vec![bf16::ZERO; nkv * n * D];
    for hv in 0..nkv {
        for p in 0..n {
            for c in 0..D {
                let idx = (hv * n + p) * D + c;
                let kval = rng.sym() * if c % 7 == 0 { 3.0 } else { 1.0 } + if c % 13 == 0 { 12.0 } else { 0.0 };
                k_h[idx] = bf16::from_f32(kval);
                v_h[idx] = bf16::from_f32(rng.sym() * if c % 5 == 0 { 2.0 } else { 1.0 });
            }
        }
    }
    let ck = gpu.alloc(k_h.len() * 2)?;
    let cv = gpu.alloc(v_h.len() * 2)?;
    htod(ck.ptr, &k_h)?;
    htod(cv.ptr, &v_h)?;

    let tk = gpu.alloc(nkv * ld * D * 2)?;
    let tv = gpu.alloc(nkv * ld * D * 2)?;
    let mut arena = gpu.alloc_host((n / 16) * nu * tile, HOST_PORTABLE | HOST_MAPPED)?;
    arena.as_mut_slice::<u8>().fill(0);
    let mut kst = gpu.alloc_host((n / KGRP) * nu * kstb, HOST_PORTABLE | HOST_MAPPED)?;
    kst.as_mut_slice::<u8>().fill(0);

    let (nmax_i, n_i, ld_i, sink_i, ring_i, nu_i, z_i) = (n as i32, n as i32, ld as i32, sink as i32, ring as i32, nu as i32, 0i32);
    unsafe {
        launch(&f_mig, (n as u32, (2 * nkv) as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![ck.ptr, cv.ptr, nmax_i, n_i, tk.ptr, tv.ptr, ld_i, sink_i, ring_i, arena.dptr, nu_i, z_i])?;
        launch(&f_kg, ((n / KGRP) as u32, nkv as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![ck.ptr, nmax_i, sink_i, z_i, z_i, 0u64, arena.dptr, nu_i, z_i, z_i, kst.dptr, z_i, 0u64, z_i, z_i])?;
    }
    s.sync()?;

    // 1A) Comprueba error de reconstrucción GPU → CPU y compara CPU attend_block::<D> contra f64
    let (abuf, kbuf) = (arena.as_slice::<u8>(), kst.as_slice::<u8>());
    let mut worst_k = 0f64;
    let mut worst_v = 0f64;
    let mut sum_ek2 = 0f64;
    let mut sum_ev2 = 0f64;
    let mut rec_k = vec![vec![Vec::new(); n]; nkv];
    let mut rec_v = vec![vec![Vec::new(); n]; nkv];
    for hv in 0..nkv {
        for p in 0..n {
            let (rk, rv) = decode_v4_token(abuf, kbuf, nu, hv, p, D);
            let ok: Vec<f64> = (0..D).map(|c| k_h[(hv * n + p) * D + c].to_f32() as f64).collect();
            let ov: Vec<f64> = (0..D).map(|c| v_h[(hv * n + p) * D + c].to_f32() as f64).collect();
            let ek = (ok.iter().zip(&rk).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / ok.iter().map(|a| a * a).sum::<f64>()).sqrt();
            let ev = (ov.iter().zip(&rv).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / ov.iter().map(|a| a * a).sum::<f64>()).sqrt();
            worst_k = worst_k.max(ek);
            worst_v = worst_v.max(ev);
            sum_ek2 += ek * ek;
            sum_ev2 += ev * ev;
            rec_k[hv][p] = rk;
            rec_v[hv][p] = rv;
        }
    }
    let rms_k = (sum_ek2 / (nkv * n) as f64).sqrt();
    let rms_v = (sum_ev2 / (nkv * n) as f64).sqrt();
    eprintln!("  [tesela v4 D={D}] K rel-RMSE={rms_k:.4} (max {worst_k:.4}), V rel-RMSE={rms_v:.4} (max {worst_v:.4})");
    assert!(rms_k < 0.045 && worst_k < 0.06, "D={D}: error de reconstrucción de K demasiado alto (rms={rms_k:.4}, max={worst_k:.4})");
    // Lloyd-Max 3 bits en N(0,1): RMSE teórico = sqrt(0.03454) ≈ 0.1858; en D=64 el peor de 512 vectores puede rozar ~0.26
    assert!(rms_v < 0.205 && worst_v < 0.30, "D={D}: error de reconstrucción de V demasiado alto (rms={rms_v:.4}, max={worst_v:.4})");

    // Consultas de prueba [NQ][D]
    let mut q_all = vec![0f32; nq * D];
    for x in q_all.iter_mut() {
        *x = rng.sym() * 0.4;
    }
    let sc = 1.0 / (D as f32).sqrt();
    for hv in 0..nkv {
        let mut qg = [[0f32; D]; G];
        for j in 0..G {
            for c in 0..D {
                qg[j][c] = q_all[(hv * G + j) * D + c] * sc;
            }
        }
        let mut st = PState::<D, G>::new();
        for blk in 0..8usize {
            let ab = sink / 16 + blk;
            let tp = unsafe { arena.ptr.add((ab * nu + hv) * tile) };
            let kp = unsafe { kst.ptr.add(((ab / 4) * nu + hv) * kstb) };
            unsafe { attend_block(&qg, tp, kp, &mut st) };
        }
        for j in 0..G {
            let q64: Vec<f64> = (0..D).map(|c| q_all[(hv * G + j) * D + c] as f64).collect();
            let (o_ref, lse_ref) = attend_f64(&q64, &rec_k[hv][64..192], &rec_v[hv][64..192]);
            let lse_got = st.m[j] as f64 + (st.l[j] as f64).ln();
            assert!((lse_got - lse_ref).abs() < 2e-3 * (1.0 + lse_ref.abs()), "D={D} hv={hv} j={j}: lse {lse_got} vs {lse_ref}");
            let mut got: Vec<f32> = st.acc[j].iter().map(|a| a / st.l[j]).collect();
            tq_unrotate(hv, &mut got);
            for c in 0..D {
                assert!((got[c] as f64 - o_ref[c]).abs() < 3e-3 * (1.0 + o_ref[c].abs()),
                    "D={D} hv={hv} j={j} c={c}: CPU attend_block {} vs {}", got[c], o_ref[c]);
            }
        }
    }

    // 1B) GPU tier_promote (arena v4 → hot8 int8 rotado) → attn_decode_blk + attn_decode_reduce vs f64
    let sel_blks = [0i32, 2, 5, 7]; // bloques lejanos (absolutos 4, 6, 9, 11)
    let (hslots, nbmax) = (8usize, 16usize);
    let hrows = hslots * 16;
    let hk8 = gpu.alloc(nkv * hrows * D)?;
    let hv8 = gpu.alloc(nkv * hrows * D)?;
    let hks = gpu.alloc(nkv * hrows * 4)?;
    let hvs = gpu.alloc(nkv * hrows * 4)?;
    let blk2slot = gpu.alloc(nkv * nbmax * 4)?;
    memset_async(blk2slot.ptr, 0xff, blk2slot.bytes, &s)?;

    let np = nkv * sel_blks.len();
    let mut promo = gpu.alloc_host((4 + 4 * np) * 4, HOST_PORTABLE | HOST_MAPPED)?;
    {
        let p = promo.as_mut_slice::<i32>();
        p[0] = np as i32;
        let mut idx = 0;
        for hv in 0..nkv {
            for (slot, &b) in sel_blks.iter().enumerate() {
                p[4 + 4 * idx] = hv as i32;
                p[4 + 4 * idx + 1] = b;
                p[4 + 4 * idx + 2] = slot as i32;
                p[4 + 4 * idx + 3] = -1;
                idx += 1;
            }
        }
    }
    let (sinkb_i, hrows_i, nbm_i) = ((sink / 16) as i32, hrows as i32, nbmax as i32);
    unsafe {
        launch(&f_prom, (np as u32, 1, 1), (256, 1, 1), 0, &s,
            kargs![promo.dptr, arena.dptr, kst.dptr, nu_i, z_i, sinkb_i, hk8.ptr, hv8.ptr, hks.ptr, hvs.ptr, hrows_i, blk2slot.ptr, nbm_i,
                   0u64, z_i, z_i])?;
    }
    s.sync()?;

    // Verifica blk2slot actualizado por tier_promote
    let mut b2s = vec![0i32; nkv * nbmax];
    dtoh(&mut b2s, blk2slot.ptr)?;
    for hv in 0..nkv {
        for (slot, &b) in sel_blks.iter().enumerate() {
            assert_eq!(b2s[hv * nbmax + b as usize], slot as i32, "D={D} hv={hv} blk2slot[{b}]");
        }
        assert_eq!(b2s[hv * nbmax + 1], -1);
    }

    // Ejecuta attn_decode_blk (anillo [0..64) + [192..256) y ranuras calientes 0..4) + attn_decode_reduce
    let q_dev = gpu.alloc(q_all.len() * 4)?;
    htod(q_dev.ptr, &q_all)?;
    let dyn_val = StepDyn { pos: (n - 1) as i32, pruned: 1, local0: 192, nfar: 128, nb: 8, k: sel_blks.len() as i32, qscale: 1.0, ..Default::default() };
    let dyn_dev = gpu.alloc(std::mem::size_of::<StepDyn>())?;
    htod(dyn_dev.ptr, std::slice::from_ref(&dyn_val))?;
    let mut blist_h = vec![0i32; nkv * sel_blks.len()];
    for hv in 0..nkv {
        for slot in 0..sel_blks.len() {
            blist_h[hv * sel_blks.len() + slot] = slot as i32;
        }
    }
    let blist = gpu.alloc(blist_h.len() * 4)?;
    htod(blist.ptr, &blist_h)?;

    let splits = 8usize;
    let pm = gpu.alloc(nq * splits * 4)?;
    let pl = gpu.alloc(nq * splits * 4)?;
    let pacc = gpu.alloc(nq * splits * D * 4)?;
    let out_dev = gpu.alloc(nq * D * 2)?;
    let lse_dev = gpu.alloc(nq * 4)?;
    let (bstride_i, badd_i, reg_i, sp_i) = (sel_blks.len() as i32, ld as i32, -1i32, splits as i32);
    unsafe {
        launch(&f_dec, (splits as u32, nkv as u32, 1), (128, 1, 1), 0, &s,
            kargs![q_dev.ptr, tk.ptr, tv.ptr, ld_i, blist.ptr, bstride_i, 0u64, badd_i, sink_i, ring_i, dyn_dev.ptr,
                   pm.ptr, pl.ptr, pacc.ptr, reg_i, z_i, 0u64, z_i, sp_i, hk8.ptr, hv8.ptr, hks.ptr, hvs.ptr, hrows_i, z_i, z_i])?;
        launch(&f_red, (nq as u32, 1, 1), (D as u32, 1, 1), 0, &s,
            kargs![pm.ptr, pl.ptr, pacc.ptr, sp_i, out_dev.ptr, lse_dev.ptr])?;
    }
    s.sync()?;

    let mut out_gpu = vec![bf16::ZERO; nq * D];
    let mut lse_gpu = vec![0f32; nq];
    dtoh(&mut out_gpu, out_dev.ptr)?;
    dtoh(&mut lse_gpu, lse_dev.ptr)?;

    let mut max_o_err = 0f64;
    let mut max_lse_err = 0f64;
    for hv in 0..nkv {
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for p in 0..sink {
            ks.push((0..D).map(|c| k_h[(hv * n + p) * D + c].to_f32() as f64).collect());
            vs.push((0..D).map(|c| v_h[(hv * n + p) * D + c].to_f32() as f64).collect());
        }
        for &b in &sel_blks {
            for tt in 0..16 {
                let p = sink + b as usize * 16 + tt;
                ks.push(rec_k[hv][p].clone());
                vs.push(rec_v[hv][p].clone());
            }
        }
        for p in 192..n {
            ks.push((0..D).map(|c| k_h[(hv * n + p) * D + c].to_f32() as f64).collect());
            vs.push((0..D).map(|c| v_h[(hv * n + p) * D + c].to_f32() as f64).collect());
        }
        for j in 0..G {
            let h = hv * G + j;
            let q64: Vec<f64> = (0..D).map(|c| q_all[h * D + c] as f64).collect();
            let (o_ref, lse_ref) = attend_f64(&q64, &ks, &vs);
            max_lse_err = max_lse_err.max((lse_gpu[h] as f64 - lse_ref).abs());
            for c in 0..D {
                max_o_err = max_o_err.max((out_gpu[h * D + c].to_f32() as f64 - o_ref[c]).abs());
            }
        }
    }
    assert!(max_lse_err < 3e-2, "D={D}: error LSE tier_promote→decode = {max_lse_err:.4}");
    assert!(max_o_err < 3e-2, "D={D}: error salida tier_promote→decode = {max_o_err:.4}");
    Ok(())
}

#[test]
#[ignore = "requiere GPU CUDA"]
fn gpu_tesela_v4_roundtrip_and_promote_decode() -> Result<()> {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new(0)?;
    check_tesela_v4::<64, 7>(&gpu, 14, 2)?;
    check_tesela_v4::<128, 7>(&gpu, 28, 4)?;
    Ok(())
}

// =================================================================================================
// 2. Prefill TC + fusión LSE multi-segmento (SEG=1 vs SEG=8 vs referencia bf16/f64)
// =================================================================================================

#[test]
#[ignore = "requiere GPU CUDA"]
fn gpu_prefill_tc_multisegment_lse() -> Result<()> {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const D: usize = 128;
    const NQ: usize = 28;
    const NKV: usize = 4;
    const G: usize = 7;
    let gpu = Gpu::new(0)?;
    let m = gpu.module(MODEL_CUBIN_D128)?;
    let f_mig = m.func("tier_migrate")?;
    let f_kg = m.func("kgroup_put")?;
    let f_tc = m.func("attn_prefill_tc")?;
    let s = Stream::new()?;

    let (sink, ring) = (64usize, 4096usize);
    let ld = sink + ring;
    let (n, start, c_len) = (256usize, 192usize, 64usize); // sumidero [0..64), lejanos [64..192) = 8 bloques, trozo [192..256)
    let (nsink, nb_far) = (sink / 16, (start - sink) / 16);
    let (tile, kstb) = (tile_bytes(D), kst_bytes(D));

    let mut rng = Rng::new(777);
    let mut k_h = vec![bf16::ZERO; NKV * n * D];
    let mut v_h = vec![bf16::ZERO; NKV * n * D];
    let mut q_h = vec![0f32; NQ * c_len * D];
    for x in k_h.iter_mut() { *x = bf16::from_f32(rng.sym()); }
    for x in v_h.iter_mut() { *x = bf16::from_f32(rng.sym()); }
    for x in q_h.iter_mut() { *x = rng.sym() * 0.5; }

    let ck = gpu.alloc(k_h.len() * 2)?;
    let cv = gpu.alloc(v_h.len() * 2)?;
    let q_dev = gpu.alloc(q_h.len() * 4)?;
    htod(ck.ptr, &k_h)?;
    htod(cv.ptr, &v_h)?;
    htod(q_dev.ptr, &q_h)?;

    let tk = gpu.alloc(NKV * ld * D * 2)?;
    let tv = gpu.alloc(NKV * ld * D * 2)?;
    let mut arena = gpu.alloc_host((n / 16) * NKV * tile, HOST_PORTABLE | HOST_MAPPED)?;
    arena.as_mut_slice::<u8>().fill(0);
    let mut kst = gpu.alloc_host((n / KGRP) * NKV * kstb, HOST_PORTABLE | HOST_MAPPED)?;
    kst.as_mut_slice::<u8>().fill(0);

    let (n_i, ld_i, sink_i, ring_i, nu_i, z_i) = (n as i32, ld as i32, sink as i32, ring as i32, NKV as i32, 0i32);
    unsafe {
        launch(&f_mig, (n as u32, (2 * NKV) as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![ck.ptr, cv.ptr, n_i, n_i, tk.ptr, tv.ptr, ld_i, sink_i, ring_i, arena.dptr, nu_i, z_i])?;
        launch(&f_kg, ((n / KGRP) as u32, NKV as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![ck.ptr, n_i, sink_i, z_i, z_i, 0u64, arena.dptr, nu_i, z_i, z_i, kst.dptr, z_i, 0u64, z_i, z_i])?;
    }
    s.sync()?;

    let out_vram = gpu.alloc(c_len * NQ * D * 2)?;
    let out_seg1 = gpu.alloc(c_len * NQ * D * 2)?;
    let out_seg8 = gpu.alloc(c_len * NQ * D * 2)?;
    let st = gpu.alloc(c_len * NQ * (D + 2) * 4)?;
    let (c_i, start_i, f_i, kp_max) = (c_len as i32, start as i32, start as i32, i32::MAX);

    // Modo 1: VRAM bf16 en una sola llamada
    unsafe {
        launch(&f_tc, (1, NQ as u32, 1), (128, 1, 1), 0, &s,
            kargs![q_dev.ptr, c_i, start_i, ck.ptr, cv.ptr, n_i, z_i, sink_i, 0u64, z_i, 0u64, z_i, 1i32,
                   out_vram.ptr, z_i, z_i, z_i, -1i32, z_i, kp_max, 0u64, 1i32, 1i32, z_i, 0u64, 0u64])?;
    }

    // Helper para ejecutar prefill denso en dos niveles con tamaño de segmento `seg` bloques
    let run_tiered = |seg: usize, out_ptr: u64| -> Result<()> {
        let seg_buf = gpu.alloc(seg * NKV * tile)?;
        let kseg_buf = gpu.alloc((seg / 4 + 2) * NKV * kstb)?;
        let nseg = nb_far.div_ceil(seg);
        let total_calls = 2 + nseg;
        // Llamada 0: sumidero [0, nsink)
        unsafe {
            launch(&f_tc, (1, NQ as u32, 1), (128, 1, 1), 0, &s,
                kargs![q_dev.ptr, c_i, start_i, tk.ptr, tv.ptr, ld_i, ring_i, sink_i, 0u64, f_i, 0u64, z_i, 1i32,
                       out_ptr, z_i, z_i, z_i, nsink as i32, z_i, kp_max, st.ptr, 1i32, z_i, z_i, 0u64, 0u64])?;
        }
        // Llamadas de segmentos lejanos
        for sgi in 0..nseg {
            let b0 = sgi * seg;
            let nb = ((sgi + 1) * seg).min(nb_far) - b0;
            let g0 = (nsink + b0) / 4;
            let g1 = (nsink + b0 + nb - 1) / 4;
            unsafe {
                let src = arena.ptr.add((nsink + b0) * NKV * tile);
                htod_async(seg_buf.ptr, src, nb * NKV * tile, &s)?;
                let ksrc = kst.ptr.add(g0 * NKV * kstb);
                htod_async(kseg_buf.ptr, ksrc, (g1 - g0 + 1) * NKV * kstb, &s)?;
                launch(&f_tc, (1, NQ as u32, 1), (128, 1, 1), 0, &s,
                    kargs![q_dev.ptr, c_i, start_i, tk.ptr, tv.ptr, ld_i, ring_i, sink_i, seg_buf.ptr, f_i, 0u64, z_i, 1i32,
                           out_ptr, z_i, b0 as i32, (nsink + b0) as i32, (nsink + b0 + nb) as i32, z_i, kp_max,
                           st.ptr, z_i, z_i, z_i, kseg_buf.ptr, 0u64])?;
            }
        }
        // Última llamada: región local [nsink + nb_far, -1)
        let _ = total_calls;
        unsafe {
            launch(&f_tc, (1, NQ as u32, 1), (128, 1, 1), 0, &s,
                kargs![q_dev.ptr, c_i, start_i, tk.ptr, tv.ptr, ld_i, ring_i, sink_i, 0u64, f_i, 0u64, z_i, 1i32,
                       out_ptr, z_i, z_i, (nsink + nb_far) as i32, -1i32, z_i, kp_max, st.ptr, z_i, 1i32, z_i, 0u64, 0u64])?;
        }
        s.sync()
    };

    run_tiered(nb_far, out_seg8.ptr)?; // 1 segmento único
    run_tiered(1, out_seg1.ptr)?;      // 8 segmentos de 1 bloque (RAYCULL_SEG=1)

    let mut v_out = vec![bf16::ZERO; c_len * NQ * D];
    let mut s8_out = vec![bf16::ZERO; c_len * NQ * D];
    let mut s1_out = vec![bf16::ZERO; c_len * NQ * D];
    dtoh(&mut v_out, out_vram.ptr)?;
    dtoh(&mut s8_out, out_seg8.ptr)?;
    dtoh(&mut s1_out, out_seg1.ptr)?;

    // 2A) Fusión LSE exacta: 8 segmentos (SEG=1) frente a 1 segmento (SEG=8)
    let max_seg_diff = s1_out.iter().zip(&s8_out).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0f32, f32::max);
    assert!(max_seg_diff < 1.5e-2, "divergencia entre SEG=1 y SEG=8 en fusión LSE: {max_seg_diff:.5}");

    // 2B) Referencia escalar f64 sobre varias filas (bf16 exacta y tesela v4 reconstruida)
    let (abuf, kbuf) = (arena.as_slice::<u8>(), kst.as_slice::<u8>());
    let mut max_vram_err = 0f64;
    let mut max_v4_err = 0f64;
    for r in [0usize, 17, 63] {
        let pos = start + r;
        for h in 0..NQ {
            let hv = h / G;
            let q64: Vec<f64> = (0..D).map(|d| q_h[(h * c_len + r) * D + d] as f64).collect();
            let mut k_bf = Vec::with_capacity(pos + 1);
            let mut v_bf = Vec::with_capacity(pos + 1);
            let mut k_v4 = Vec::with_capacity(pos + 1);
            let mut v_v4 = Vec::with_capacity(pos + 1);
            for p in 0..=pos {
                let kb: Vec<f64> = (0..D).map(|d| k_h[(hv * n + p) * D + d].to_f32() as f64).collect();
                let vb: Vec<f64> = (0..D).map(|d| v_h[(hv * n + p) * D + d].to_f32() as f64).collect();
                if p >= sink && p < start {
                    let (rk, rv) = decode_v4_token(abuf, kbuf, NKV, hv, p, D);
                    k_v4.push(rk);
                    v_v4.push(rv);
                } else {
                    k_v4.push(kb.clone());
                    v_v4.push(vb.clone());
                }
                k_bf.push(kb);
                v_bf.push(vb);
            }
            let (o_bf, _) = attend_f64(&q64, &k_bf, &v_bf);
            let (o_v4, _) = attend_f64(&q64, &k_v4, &v_v4);
            for d in 0..D {
                let idx = (r * NQ + h) * D + d;
                max_vram_err = max_vram_err.max((v_out[idx].to_f32() as f64 - o_bf[d]).abs());
                max_v4_err = max_v4_err.max((s1_out[idx].to_f32() as f64 - o_v4[d]).abs());
            }
        }
    }
    assert!(max_vram_err < 2.5e-2, "prefill TC VRAM vs f64: {max_vram_err:.4}");
    assert!(max_v4_err < 2.5e-2, "prefill TC SEG=1 vs f64 v4: {max_v4_err:.4}");
    Ok(())
}

// =================================================================================================
// 3. Dual Chunk Attention en las 3 regiones (intra / succ / inter): prefill TC, decode GPU y CPU tier
// =================================================================================================

fn rope_cpu(x: &[f64], inv_freq: &[f32], pos: usize) -> Vec<f64> {
    let d = x.len();
    let half = d / 2;
    let mut out = vec![0f64; d];
    for i in 0..d {
        let ang = (pos as f32 * inv_freq[i & (half - 1)]) as f64;
        let (sd, cd) = ang.sin_cos();
        let rot = if i < half { -x[i + half] } else { x[i - half] };
        out[i] = x[i] * cd + rot * sd;
    }
    out
}

#[test]
#[ignore = "requiere GPU CUDA"]
fn gpu_dual_chunk_attention_three_regions() -> Result<()> {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const D: usize = 128;
    const NQ: usize = 28;
    const NKV: usize = 4;
    const G: usize = 7;
    let gpu = Gpu::new(0)?;
    let m = gpu.module(MODEL_CUBIN_D128)?;
    let f_qkv = m.func("qkv_rope")?;
    let f_tc = m.func("attn_prefill_tc")?;
    let f_setup = m.func("step_setup")?;
    let f_dec = m.func("attn_decode_blk")?;
    let f_red = m.func("attn_decode_reduce")?;
    let f_mig = m.func("tier_migrate")?;
    let f_kg = m.func("kgroup_put")?;
    let s = Stream::new()?;

    // 3 trozos DCA de L = 128, cs = 192, orig = 128: [0..128) inter, [128..256) succ, [256..320) intra
    let (dca_l, dca_cs, orig) = (128usize, 192usize, 128usize);
    let (n, start, c_len) = (320usize, 256usize, 64usize);
    let qtemp = (0.1 * (n as f64 / orig as f64).ln() + 1.0).max(1.0) as f32;

    let inv_freq: Vec<f32> = (0..D / 2).map(|i| (1.0 / 1e6f64.powf((2 * i) as f64 / D as f64)) as f32).collect();
    let inv_dev = gpu.alloc(inv_freq.len() * 4)?;
    htod(inv_dev.ptr, &inv_freq)?;

    let qkv_cols = (NQ + 2 * NKV) * D;
    let mut rng = Rng::new(31415);
    let qkv_h: Vec<f32> = (0..n * qkv_cols).map(|_| rng.sym() * 0.5).collect();
    let bias_h: Vec<bf16> = (0..qkv_cols).map(|_| bf16::from_f32(rng.sym() * 0.1)).collect();
    let qkv_dev = gpu.alloc(qkv_h.len() * 4)?;
    let bias_dev = gpu.alloc(bias_h.len() * 2)?;
    htod(qkv_dev.ptr, &qkv_h)?;
    htod(bias_dev.ptr, &bias_h)?;

    let ck = gpu.alloc(NKV * n * D * 2)?;
    let cv = gpu.alloc(NKV * n * D * 2)?;
    let qrot_all = gpu.alloc(3 * n * NQ * D * 4)?;
    let (z_i, n_i, l_i, cs_i) = (0i32, n as i32, dca_l as i32, dca_cs as i32);

    // Rellena toda la caché K/V [0..320) con RoPE DCA (pos mod L)
    unsafe {
        launch(&f_qkv, (n as u32, (NQ + 2 * NKV) as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![qkv_dev.ptr, bias_dev.ptr, inv_dev.ptr, 1.0f32, n_i, z_i, n_i, qrot_all.ptr, ck.ptr, cv.ptr,
                   0u64, 0u64, 0u64, z_i, z_i, 0u64, z_i, z_i, z_i, l_i, cs_i, qtemp, z_i])?;
    }
    // Genera q_rot [3][NQ][C][D] para el trozo [256..320)
    let qrot_ch = gpu.alloc(3 * c_len * NQ * D * 4)?;
    let (c_i, start_i) = (c_len as i32, start as i32);
    unsafe {
        launch(&f_qkv, (c_len as u32, (NQ + 2 * NKV) as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![qkv_dev.at(start * qkv_cols * 4), bias_dev.ptr, inv_dev.ptr, 1.0f32, c_i, start_i, n_i, qrot_ch.ptr,
                   ck.ptr, cv.ptr, 0u64, 0u64, 0u64, z_i, z_i, 0u64, z_i, z_i, z_i, l_i, cs_i, qtemp, z_i])?;
    }

    // 3A) Prefill TC en 3 llamadas (región 0 intra, 1 succ, 2 inter) acumulando en `st`
    let st = gpu.alloc(c_len * NQ * (D + 2) * 4)?;
    let out_pf = gpu.alloc(c_len * NQ * D * 2)?;
    let regions = [(256i32, i32::MAX, 0usize), (128, 256, 1), (0, 128, 2)];
    for (ci, &(kp0, kp1, qv)) in regions.iter().enumerate() {
        let (ini, fin) = ((ci == 0) as i32, (ci + 1 == regions.len()) as i32);
        unsafe {
            launch(&f_tc, (1, NQ as u32, 1), (128, 1, 1), 0, &s,
                kargs![qrot_ch.at(qv * NQ * c_len * D * 4), c_i, start_i, ck.ptr, cv.ptr, n_i, z_i, 64i32, 0u64, z_i,
                       0u64, z_i, 1i32, out_pf.ptr, z_i, z_i, z_i, -1i32, kp0, kp1, st.ptr, ini, fin, z_i, 0u64, 0u64])?;
        }
    }
    s.sync()?;
    let mut pf_gpu = vec![bf16::ZERO; c_len * NQ * D];
    dtoh(&mut pf_gpu, out_pf.ptr)?;

    // Referencia exacta f64 en CPU de DCA en las 3 regiones
    let raw_head = |pos: usize, h: usize| -> Vec<f64> {
        (0..D)
            .map(|i| {
                let col = h * D + i;
                bf16::from_f32(qkv_h[pos * qkv_cols + col] + bias_h[col].to_f32()).to_f32() as f64
            })
            .collect()
    };
    let mut k_dca = vec![vec![Vec::new(); n]; NKV];
    let mut v_dca = vec![vec![Vec::new(); n]; NKV];
    for p in 0..n {
        for hv in 0..NKV {
            let kr = rope_cpu(&raw_head(p, NQ + hv), &inv_freq, p % dca_l);
            k_dca[hv][p] = kr.into_iter().map(|x| bf16::from_f32(x as f32).to_f32() as f64).collect();
            v_dca[hv][p] = raw_head(p, NQ + NKV + hv);
        }
    }
    let dca_ref = |pos: usize, h: usize| -> Vec<f64> {
        let hv = h / G;
        let qpre = raw_head(pos, h);
        let pm = pos % dca_l;
        let qv = [
            rope_cpu(&qpre, &inv_freq, pm).into_iter().map(|x| x * qtemp as f64).collect::<Vec<_>>(),
            rope_cpu(&qpre, &inv_freq, (pm + dca_l).min(dca_cs)).into_iter().map(|x| x * qtemp as f64).collect::<Vec<_>>(),
            rope_cpu(&qpre, &inv_freq, dca_cs).into_iter().map(|x| x * qtemp as f64).collect::<Vec<_>>(),
        ];
        let sc = 1.0 / (D as f64).sqrt();
        let mut logits = Vec::with_capacity(pos + 1);
        for p in 0..=pos {
            let reg = (pos / dca_l).saturating_sub(p / dca_l).min(2);
            logits.push((0..D).map(|i| qv[reg][i] * k_dca[hv][p][i]).sum::<f64>() * sc);
        }
        let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ws: Vec<f64> = logits.iter().map(|x| (x - mx).exp()).collect();
        let l: f64 = ws.iter().sum();
        (0..D).map(|i| (0..=pos).map(|p| ws[p] * v_dca[hv][p][i]).sum::<f64>() / l).collect()
    };

    let mut max_pf_err = 0f64;
    for r in [0usize, 31, 63] {
        for h in 0..NQ {
            let o_ref = dca_ref(start + r, h);
            for d in 0..D {
                max_pf_err = max_pf_err.max((pf_gpu[(r * NQ + h) * D + d].to_f32() as f64 - o_ref[d]).abs());
            }
        }
    }
    assert!(max_pf_err < 2.5e-2, "prefill DCA 3 regiones vs f64: {max_pf_err:.4}");

    // 3B) Decode GPU con step_setup + qkv_rope (dyn) + 3 pases attn_decode_blk + attn_decode_reduce en pos = 319
    let pos_dec = n - 1;
    let mut io_in = gpu.alloc_host(64, HOST_PORTABLE | HOST_MAPPED)?;
    io_in.as_mut_slice::<i32>()[..3].copy_from_slice(&[7, pos_dec as i32, 1]);
    let dyn_dev = gpu.alloc(64)?;
    let ids_dev = gpu.alloc(4)?;
    unsafe {
        launch(&f_setup, (1, 1, 1), (32, 1, 1), 0, &s,
            kargs![io_in.dptr, 1024i32, 16i32, 64i32, 0.05f64, 64i32, dyn_dev.ptr, ids_dev.ptr, 0i32, orig as i32])?;
    }
    let qrot_1 = gpu.alloc(3 * NQ * D * 4)?;
    unsafe {
        launch(&f_qkv, (1, (NQ + 2 * NKV) as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![qkv_dev.at(pos_dec * qkv_cols * 4), bias_dev.ptr, inv_dev.ptr, 1.0f32, 1i32, z_i, n_i, qrot_1.ptr,
                   ck.ptr, cv.ptr, 0u64, 0u64, dyn_dev.ptr, z_i, z_i, 0u64, z_i, z_i, z_i, l_i, cs_i, 1.0f32, z_i])?;
    }
    let spp = 42usize;
    let splits = 3 * spp;
    let pm = gpu.alloc(NQ * splits * 4)?;
    let pl = gpu.alloc(NQ * splits * 4)?;
    let pacc = gpu.alloc(NQ * splits * D * 4)?;
    let out_dec = gpu.alloc(NQ * D * 2)?;
    for pass in 0..3usize {
        unsafe {
            launch(&f_dec, (spp as u32, NKV as u32, 1), (128, 1, 1), 0, &s,
                kargs![qrot_1.at(pass * NQ * D * 4), ck.ptr, cv.ptr, n_i, 0u64, 1i32, 0u64, z_i, 64i32, z_i, dyn_dev.ptr,
                       pm.ptr, pl.ptr, pacc.ptr, pass as i32, l_i, 0u64, (pass * spp) as i32, splits as i32,
                       0u64, 0u64, 0u64, 0u64, z_i, z_i, z_i])?;
        }
    }
    unsafe {
        launch(&f_red, (NQ as u32, 1, 1), (D as u32, 1, 1), 0, &s,
            kargs![pm.ptr, pl.ptr, pacc.ptr, splits as i32, out_dec.ptr, 0u64])?;
    }
    s.sync()?;
    let mut dec_gpu = vec![bf16::ZERO; NQ * D];
    dtoh(&mut dec_gpu, out_dec.ptr)?;
    let mut max_dec_err = 0f64;
    for h in 0..NQ {
        let o_ref = dca_ref(pos_dec, h);
        for d in 0..D {
            max_dec_err = max_dec_err.max((dec_gpu[h * D + d].to_f32() as f64 - o_ref[d]).abs());
        }
    }
    assert!(max_dec_err < 1.5e-2, "decode GPU DCA 3 regiones vs f64: {max_dec_err:.4}");

    // 3C) CPU tier DCA: bloques [0..256) (mitad región 2 inter, mitad región 1 succ) con tesela v4
    let (tile, kstb) = (tile_bytes(D), kst_bytes(D));
    let mut arena = gpu.alloc_host((n / 16) * NKV * tile, HOST_PORTABLE | HOST_MAPPED)?;
    arena.as_mut_slice::<u8>().fill(0);
    let mut kst = gpu.alloc_host((n / KGRP) * NKV * kstb, HOST_PORTABLE | HOST_MAPPED)?;
    kst.as_mut_slice::<u8>().fill(0);
    let tk = gpu.alloc(NKV * 4160 * D * 2)?;
    let tv = gpu.alloc(NKV * 4160 * D * 2)?;
    unsafe {
        launch(&f_mig, (n as u32, (2 * NKV) as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![ck.ptr, cv.ptr, n_i, n_i, tk.ptr, tv.ptr, 4160i32, 64i32, 4096i32, arena.dptr, NKV as i32, z_i])?;
        launch(&f_kg, ((n / KGRP) as u32, NKV as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![ck.ptr, n_i, 64i32, z_i, z_i, 0u64, arena.dptr, NKV as i32, z_i, z_i, kst.dptr, z_i, 0u64, z_i, z_i])?;
    }
    s.sync()?;
    let mut q3 = vec![0f32; 3 * NQ * D];
    dtoh(&mut q3, qrot_1.ptr)?;
    let sc = 1.0 / (D as f32).sqrt();
    let (abuf, kbuf) = (arena.as_slice::<u8>(), kst.as_slice::<u8>());
    for hv in 0..NKV {
        let mut qv_cpu = vec![[[0f32; D]; G]; 3];
        for v in 0..3 {
            for j in 0..G {
                for d in 0..D {
                    qv_cpu[v][j][d] = q3[(v * NQ + hv * G + j) * D + d] * sc;
                }
            }
        }
        let mut st_cpu = PState::<D>::new();
        for ab in 0..16usize {
            let var = (pos_dec / dca_l).saturating_sub((16 * ab) / dca_l).min(2);
            let tp = unsafe { arena.ptr.add((ab * NKV + hv) * tile) };
            let kp = unsafe { kst.ptr.add(((ab / 4) * NKV + hv) * kstb) };
            unsafe { attend_block(&qv_cpu[var], tp, kp, &mut st_cpu) };
        }
        for j in 0..G {
            let mut logits = Vec::with_capacity(256);
            let mut vals = Vec::with_capacity(256);
            for p in 0..256 {
                let reg = (pos_dec / dca_l).saturating_sub(p / dca_l).min(2);
                let (rk, rv) = decode_v4_token(abuf, kbuf, NKV, hv, p, D);
                logits.push((0..D).map(|d| qv_cpu[reg][j][d] as f64 * rk[d]).sum::<f64>());
                vals.push(rv);
            }
            let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let ws: Vec<f64> = logits.iter().map(|x| (x - mx).exp()).collect();
            let l: f64 = ws.iter().sum();
            let o_ref: Vec<f64> = (0..D).map(|d| vals.iter().zip(&ws).map(|(v, w)| v[d] * w).sum::<f64>() / l).collect();
            let mut got: Vec<f32> = st_cpu.acc[j].iter().map(|a| a / st_cpu.l[j]).collect();
            tq_unrotate(hv, &mut got);
            for d in 0..D {
                assert!((got[d] as f64 - o_ref[d]).abs() < 3e-3 * (1.0 + o_ref[d].abs()),
                    "CPU tier DCA hv={hv} j={j} d={d}: {} vs {}", got[d], o_ref[d]);
            }
        }
    }
    Ok(())
}

// =================================================================================================
// 4. Índice por token (d=16 y d=32, D=64 y D=128): tok_codes_i4, tok_scores_tiles, tok_scores_i4_ld, radix_topk_dyn
// =================================================================================================

fn check_tokidx(gpu: &Gpu, d: usize, nq: usize, nkv: usize, di: usize) -> Result<()> {
    let gq = nq / nkv;
    let cubin = tokidx_cubin(d, nq, nkv, di)?;
    let m = gpu.module(cubin)?;
    let f_codes = m.func("tok_codes_i4")?;
    let f_qbatch = m.func("tok_query_batch")?;
    let f_tscore = m.func("tok_scores_tiles")?;
    let f_score = m.func("tok_scores_i4_ld")?;
    let f_mlp1 = m.func("tok_mlp1")?;
    let f_mlp2 = m.func("tok_mlp2")?;
    let f_topk = m.func("radix_topk_dyn")?;
    let s = Stream::new()?;

    let (hid, cb) = (256usize, di / 2);
    let (dphi, dpsi) = (2 * d, gq * d);
    let (n, c_q) = (256usize, 128usize); // 16 bloques de 16 tokens; 2 teselas de 64 consultas
    let (nb, ntiles) = (n / 16, c_q / 64);

    let mut rng = Rng::new(42 + d as u32 + di as u32 * 7);
    let mk = |len: usize, sc: f32, r: &mut Rng| -> Vec<f32> { (0..len).map(|_| r.sym() * sc).collect() };
    let phi_w1 = mk(nkv * dphi * hid, 0.08, &mut rng);
    let phi_b1 = mk(nkv * hid, 0.05, &mut rng);
    let phi_w2 = mk(nkv * hid * di, 0.08, &mut rng);
    let phi_b2 = mk(nkv * di, 0.05, &mut rng);
    let k_mu = mk(nkv * dphi, 0.1, &mut rng);
    let k_sd: Vec<f32> = (0..nkv * dphi).map(|_| 0.8 + 0.4 * rng.sym().abs()).collect();
    let psi_w1 = mk(nkv * dpsi * hid, 0.05, &mut rng);
    let psi_b1 = mk(nkv * hid, 0.05, &mut rng);
    let psi_w2 = mk(nkv * hid * di, 0.08, &mut rng);
    let psi_b2 = mk(nkv * di, 0.05, &mut rng);
    let q_mu = mk(nkv * dpsi, 0.1, &mut rng);
    let q_sd: Vec<f32> = (0..nkv * dpsi).map(|_| 0.8 + 0.4 * rng.sym().abs()).collect();
    let kpre = mk(n * nkv * d, 1.0, &mut rng);
    let carry = mk(nkv * d, 1.0, &mut rng);
    let qpre = mk(c_q * nq * d, 1.0, &mut rng);

    let up = |v: &[f32]| -> Result<DevBuf> {
        let b = gpu.alloc(v.len() * 4)?;
        htod(b.ptr, v)?;
        Ok(b)
    };
    let (pw1, pb1, pw2, pb2, kmu, ksd) = (up(&phi_w1)?, up(&phi_b1)?, up(&phi_w2)?, up(&phi_b2)?, up(&k_mu)?, up(&k_sd)?);
    let (qw1, qb1, qw2, qb2, qmu, qsd) = (up(&psi_w1)?, up(&psi_b1)?, up(&psi_w2)?, up(&psi_b2)?, up(&q_mu)?, up(&q_sd)?);
    let (kp_d, car_d, qp_d) = (up(&kpre)?, up(&carry)?, up(&qpre)?);

    let codes = gpu.alloc(nkv * n * cb)?;
    let scales = gpu.alloc(nkv * n * 2)?;
    let zb = gpu.alloc(nkv * c_q * di * 4)?;
    let tsc = gpu.alloc(nkv * ntiles * nb * 4)?;
    let bs = gpu.alloc(nkv * nb * 4)?;
    let hid_d = gpu.alloc(nkv * hid * 4)?;
    let z1 = gpu.alloc(nkv * di * 4)?;

    // 4A) tok_codes_i4 para todas las cabezas KV
    for g in 0..nkv {
        let (n_i, g_i, z_i) = (n as i32, g as i32, 0i32);
        unsafe {
            launch(&f_codes, (n.div_ceil(16) as u32, 1, 1), (256, 1, 1), 0, &s,
                kargs![kp_d.ptr, car_d.ptr, n_i, g_i, z_i, pw1.at(g * dphi * hid * 4), pb1.at(g * hid * 4),
                       pw2.at(g * hid * di * 4), pb2.at(g * di * 4), kmu.at(g * dphi * 4), ksd.at(g * dphi * 4),
                       codes.at(g * n * cb), scales.at(g * n * 2), 0u64])?;
        }
    }
    // 4B) tok_query_batch + tok_scores_tiles
    let qb = 16 * 64 / d;
    let (cq_i, nb_i, ldn) = (c_q as i32, nb as i32, n as i64);
    let (gpsi, gw1q, gw2) = (dpsi as i64, (dpsi * hid) as i64, (hid * di) as i64);
    unsafe {
        launch(&f_qbatch, (c_q.div_ceil(qb) as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![qp_d.ptr, cq_i, qw1.ptr, gw1q, qb1.ptr, qw2.ptr, gw2, qb2.ptr, qmu.ptr, qsd.ptr, gpsi, zb.ptr])?;
        launch(&f_tscore, (nb.div_ceil(128) as u32, nkv as u32, 1), (128, 1, 1), 0, &s,
            kargs![codes.ptr, scales.ptr, ldn, zb.ptr, cq_i, nb_i, tsc.ptr])?;
    }
    // 4C) tok_mlp1 + tok_mlp2 + tok_scores_i4_ld sobre la consulta 0 (decode)
    let dyn_val = StepDyn { pos: n as i32, pruned: 1, nfar: n as i32, nb: nb as i32, k: 4, ..Default::default() };
    let dyn_d = gpu.alloc(64)?;
    htod(dyn_d.ptr, std::slice::from_ref(&dyn_val))?;
    let (npsi_i, yes_i, zero_l) = (dpsi as i32, 1i32, 0i64);
    unsafe {
        launch(&f_mlp1, (8, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![qp_d.ptr, gpsi, npsi_i, qp_d.ptr, zero_l, npsi_i, qw1.ptr, gw1q, qb1.ptr, qmu.ptr, qsd.ptr, gpsi,
                   hid_d.ptr, dyn_d.ptr, yes_i])?;
        launch(&f_mlp2, (nkv as u32, 1, 1), (256, 1, 1), 0, &s,
            kargs![hid_d.ptr, qw2.ptr, gw2, qb2.ptr, z1.ptr, 0u64, zero_l, 0u64, zero_l, dyn_d.ptr, yes_i])?;
        launch(&f_score, (nb.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![codes.ptr, scales.ptr, z1.ptr, 0i32, ldn, bs.ptr, dyn_d.ptr])?;
    }
    s.sync()?;

    // Compara tok_mlp1/2 (z1) con tok_query_batch fila 0 (zb[g][0])
    let mut zb_h = vec![0f32; nkv * c_q * di];
    let mut z1_h = vec![0f32; nkv * di];
    dtoh(&mut zb_h, zb.ptr)?;
    dtoh(&mut z1_h, z1.ptr)?;
    for g in 0..nkv {
        for i in 0..di {
            let a = z1_h[g * di + i];
            let b = zb_h[(g * c_q) * di + i];
            assert!((a - b).abs() < 1e-4, "D={d} di={di} g={g} i={i}: tok_mlp vs tok_query_batch {a} vs {b}");
        }
    }

    // Decodifica los códigos int4 y escalas escritos por tok_codes_i4 y verifica tok_scores_i4_ld y tok_scores_tiles
    let mut codes_h = vec![0u8; nkv * n * cb];
    let mut scales_h = vec![0u16; nkv * n];
    let mut bs_h = vec![0f32; nkv * nb];
    let mut tsc_h = vec![0f32; nkv * ntiles * nb];
    dtoh(&mut codes_h, codes.ptr)?;
    dtoh(&mut scales_h, scales.ptr)?;
    dtoh(&mut bs_h, bs.ptr)?;
    dtoh(&mut tsc_h, tsc.ptr)?;

    let decode_code = |g: usize, t: usize| -> Vec<i32> {
        let off = (g * n + t) * cb;
        (0..di)
            .map(|i| {
                let byte = codes_h[off + i / 2];
                let nib = (byte >> (4 * (i & 1))) & 0xF;
                if nib >= 8 { nib as i32 - 16 } else { nib as i32 }
            })
            .collect()
    };
    let quant_z = |z: &[f32]| -> (Vec<i32>, f32) {
        let am = z.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
        let sc = am / 127.0;
        (z.iter().map(|&x| (x / sc).round_ties_even() as i32).collect(), sc)
    };
    for g in 0..nkv {
        let (zq0, zs0) = quant_z(&z1_h[g * di..(g + 1) * di]);
        for b in 0..nb {
            let mut best0 = f32::NEG_INFINITY;
            for tt in 0..16 {
                let t = b * 16 + tt;
                let c = decode_code(g, t);
                let dot: i32 = c.iter().zip(&zq0).map(|(a, b)| a * b).sum();
                let sc = f16::from_bits(scales_h[g * n + t]).to_f32();
                best0 = best0.max(dot as f32 * sc);
            }
            let want = best0 * zs0;
            let got = bs_h[g * nb + b];
            assert!((got - want).abs() < 1e-3 * (1.0 + want.abs()), "D={d} di={di} g={g} b={b}: score_ld {got} vs {want}");
        }
        for tile in 0..ntiles {
            for b in 0..nb {
                let mut best = f32::NEG_INFINITY;
                for q in tile * 64..(tile + 1) * 64 {
                    let (zq, zs) = quant_z(&zb_h[(g * c_q + q) * di..(g * c_q + q + 1) * di]);
                    let mut bq = f32::NEG_INFINITY;
                    for tt in 0..16 {
                        let t = b * 16 + tt;
                        let c = decode_code(g, t);
                        let dot: i32 = c.iter().zip(&zq).map(|(a, b)| a * b).sum();
                        let sc = f16::from_bits(scales_h[g * n + t]).to_f32();
                        bq = bq.max(dot as f32 * sc);
                    }
                    best = best.max(bq * zs);
                }
                let got = tsc_h[(g * ntiles + tile) * nb + b];
                assert!((got - best).abs() < 2e-3 * (1.0 + best.abs()),
                    "D={d} di={di} g={g} tile={tile} b={b}: score_tiles {got} vs {best}");
            }
        }
    }

    // 4D) radix_topk_dyn: distribución normal, override por capa (kl < K y kl > K), empates masivos (> CMAX=2048) y extremos
    let nb_big = 4096usize;
    let kmax = 300usize;
    let sc_d = gpu.alloc(nkv * nb_big * 4)?;
    let sel_d = gpu.alloc(nkv * kmax * 4)?;
    let thr_d = gpu.alloc(nkv * 4)?;
    let mut sc_h = vec![0f32; nkv * nb_big];
    for g in 0..nkv {
        for i in 0..nb_big {
            sc_h[g * nb_big + i] = match g {
                0 => rng.sym() * 50.0,                                      // normal
                1 => if i < 3000 { 1.0 } else { rng.sym() * 5.0 },          // empates masivos (> CMAX=2048 → fallback radix)
                2 => if i % 2 == 0 { -1e20 } else { 1e20 },                 // extremos enormes (limites BUCKET)
                _ => 42.0,                                                  // todos exactamente iguales
            };
        }
    }
    htod(sc_d.ptr, &sc_h)?;

    for (dyn_k, kl, expect_k) in [(128usize, 0i32, 128usize), (128, 64, 64), (128, 256, 256)] {
        let dyn_t = StepDyn { pos: 70000, pruned: 1, nfar: (nb_big * 16) as i32, nb: nb_big as i32, k: dyn_k as i32, ..Default::default() };
        htod(dyn_d.ptr, std::slice::from_ref(&dyn_t))?;
        unsafe {
            launch(&f_topk, (nkv as u32, 1, 1), (1024, 1, 1), 0, &s,
                kargs![sc_d.ptr, dyn_d.ptr, sel_d.ptr, thr_d.ptr, kmax as i32, kl])?;
        }
        s.sync()?;
        let mut sel_h = vec![0i32; nkv * kmax];
        dtoh(&mut sel_h, sel_d.ptr)?;
        for g in 0..nkv {
            let row = &sc_h[g * nb_big..(g + 1) * nb_big];
            let mut sorted = row.to_vec();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let kth = sorted[expect_k - 1];
            let mut got: Vec<i32> = sel_h[g * kmax..g * kmax + expect_k].to_vec();
            got.sort_unstable();
            got.dedup();
            assert_eq!(got.len(), expect_k, "D={d} di={di} g={g} kl={kl}: índices duplicados");
            for &idx in &got {
                assert!((0..nb_big as i32).contains(&idx), "D={d} di={di} g={g}: índice fuera de rango {idx}");
                assert!(row[idx as usize] >= kth, "D={d} di={di} g={g} kl={kl}: {} < umbral {kth}", row[idx as usize]);
            }
            // Todos los estrictamente mayores que kth deben estar incluidos
            let gt_want = row.iter().filter(|&&v| v > kth).count();
            let gt_got = got.iter().filter(|&&idx| row[idx as usize] > kth).count();
            assert_eq!(gt_got, gt_want, "D={d} di={di} g={g} kl={kl}: faltan elementos > umbral");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requiere GPU CUDA"]
fn gpu_tokidx_d16_and_d32_scoring_and_topk() -> Result<()> {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new(0)?;
    check_tokidx(&gpu, 128, 28, 4, 16)?;
    check_tokidx(&gpu, 128, 28, 4, 32)?;
    check_tokidx(&gpu, 64, 14, 2, 32)?;
    Ok(())
}

// =================================================================================================
// 5. Alta precisión K8 por capa: kgroup_put(klo) → attend_block_klo, tier_promote(hk16 bf16) →
//    attn_decode_blk y gather_tiles(klo) → attn_prefill_tc(klostg) frente a referencia escalar f64
// =================================================================================================

fn check_k8_layer<const D: usize, const G: usize>(gpu: &Gpu, nq: usize, nkv: usize) -> Result<()> {
    assert_eq!(nq, nkv * G);
    let (model_cubin, _) = engine_cubins(D, nq, nkv)?;
    let m = gpu.module(model_cubin)?;
    let f_mig = m.func("tier_migrate")?;
    let f_kg = m.func("kgroup_put")?;
    let f_prom = m.func("tier_promote")?;
    let f_dec = m.func("attn_decode_blk")?;
    let f_red = m.func("attn_decode_reduce")?;
    let f_gath = m.func("gather_tiles")?;
    let f_tc = m.func("attn_prefill_tc")?;
    let s = Stream::new()?;

    let (sink, ring) = (64usize, 4096usize);
    let ld = sink + ring;
    let n = 4 * KGRP; // 256 tokens: [0..64) sumidero, [64..192) lejanos (8 bloques), [192..256) locales
    let (nu, tile, kstb, klob) = (nkv, tile_bytes(D), kst_bytes(D), klo_bytes(D));

    let mut rng = Rng::new(777 + D as u32);
    let mut k_h = vec![bf16::ZERO; nkv * n * D];
    let mut v_h = vec![bf16::ZERO; nkv * n * D];
    for hv in 0..nkv {
        for p in 0..n {
            for c in 0..D {
                let idx = (hv * n + p) * D + c;
                k_h[idx] = bf16::from_f32(rng.sym() * if c % 7 == 0 { 3.5 } else { 1.0 } + if c % 13 == 0 { 15.0 } else { 0.0 });
                v_h[idx] = bf16::from_f32(rng.sym() * if c % 5 == 0 { 2.0 } else { 1.0 });
            }
        }
    }
    let ck = gpu.alloc(k_h.len() * 2)?;
    let cv = gpu.alloc(v_h.len() * 2)?;
    htod(ck.ptr, &k_h)?;
    htod(cv.ptr, &v_h)?;

    let tk = gpu.alloc(nkv * ld * D * 2)?;
    let tv = gpu.alloc(nkv * ld * D * 2)?;
    let mut arena = gpu.alloc_host((n / 16) * nu * tile, HOST_PORTABLE | HOST_MAPPED)?;
    arena.as_mut_slice::<u8>().fill(0);
    let mut kst = gpu.alloc_host((n / KGRP) * nu * kstb, HOST_PORTABLE | HOST_MAPPED)?;
    kst.as_mut_slice::<u8>().fill(0);
    let mut klo = gpu.alloc_host((n / 16) * nu * klob, HOST_PORTABLE | HOST_MAPPED)?;
    klo.as_mut_slice::<u8>().fill(0);

    let (nmax_i, n_i, ld_i, sink_i, ring_i, nu_i, z_i) = (n as i32, n as i32, ld as i32, sink as i32, ring as i32, nu as i32, 0i32);
    unsafe {
        launch(&f_mig, (n as u32, (2 * nkv) as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![ck.ptr, cv.ptr, nmax_i, n_i, tk.ptr, tv.ptr, ld_i, sink_i, ring_i, arena.dptr, nu_i, z_i])?;
        launch(&f_kg, ((n / KGRP) as u32, nkv as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![ck.ptr, nmax_i, sink_i, z_i, z_i, 0u64, arena.dptr, nu_i, z_i, z_i, kst.dptr, z_i, klo.dptr, nu_i, z_i])?;
    }
    s.sync()?;

    // 5A) Error de reconstrucción de K en modo K8 (debe ser >10× menor que int4: rel-RMSE < 0.002)
    let (abuf, kbuf, lbuf) = (arena.as_slice::<u8>(), kst.as_slice::<u8>(), klo.as_slice::<u8>());
    let kb4 = D / 2;
    let mut rec_k = vec![vec![Vec::new(); n]; nkv];
    let mut rec_v = vec![vec![Vec::new(); n]; nkv];
    let mut sum_ek2 = 0f64;
    let mut worst_k = 0f64;
    for hv in 0..nkv {
        for p in 0..n {
            let (_, rv) = decode_v4_token(abuf, kbuf, nu, hv, p, D);
            let ab = p / 16;
            let tt = p % 16;
            let tp = &abuf[(ab * nu + hv) * tile..];
            let lp = &lbuf[(ab * nu + hv) * klob..];
            let kp = &kbuf[((ab / 4) * nu + hv) * kstb..];
            let rd_f16 = |b: &[u8], i: usize| f16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32() as f64;
            let rk: Vec<f64> = (0..D)
                .map(|c| {
                    let hi = ((tp[tt * kb4 + c / 2] >> (4 * (c & 1))) & 15) as u32;
                    let lo = ((lp[tt * kb4 + c / 2] >> (4 * (c & 1))) & 15) as u32;
                    let code = (hi << 4) | lo;
                    rd_f16(kp, c) + code as f64 * rd_f16(kp, D + c)
                })
                .collect();
            let ok: Vec<f64> = (0..D).map(|c| k_h[(hv * n + p) * D + c].to_f32() as f64).collect();
            let ek = (ok.iter().zip(&rk).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / ok.iter().map(|a| a * a).sum::<f64>()).sqrt();
            sum_ek2 += ek * ek;
            worst_k = worst_k.max(ek);
            rec_k[hv][p] = rk;
            rec_v[hv][p] = rv;
        }
    }
    let rms_k = (sum_ek2 / (nkv * n) as f64).sqrt();
    eprintln!("  [tesela K8 D={D}] K rel-RMSE={rms_k:.5} (max {worst_k:.5})");
    assert!(rms_k < 2e-3 && worst_k < 5e-3, "D={D}: error K8 demasiado alto (rms={rms_k:.5}, max={worst_k:.5})");

    // 5B) CPU AVX2 attend_block_klo frente a referencia escalar f64
    let mut q_all = vec![0f32; nq * D];
    for x in q_all.iter_mut() { *x = rng.sym() * 0.4; }
    let sc = 1.0 / (D as f32).sqrt();
    for hv in 0..nkv {
        let mut qg = [[0f32; D]; G];
        for j in 0..G {
            for c in 0..D { qg[j][c] = q_all[(hv * G + j) * D + c] * sc; }
        }
        let mut st = PState::<D, G>::new();
        for blk in 0..8usize {
            let ab = sink / 16 + blk;
            let tp = unsafe { arena.ptr.add((ab * nu + hv) * tile) };
            let kp = unsafe { kst.ptr.add(((ab / 4) * nu + hv) * kstb) };
            let lp = unsafe { klo.ptr.add((ab * nu + hv) * klob) };
            unsafe { attend_block_klo(&qg, tp, kp, lp, &mut st) };
        }
        for j in 0..G {
            let q64: Vec<f64> = (0..D).map(|c| q_all[(hv * G + j) * D + c] as f64).collect();
            let (o_ref, lse_ref) = attend_f64(&q64, &rec_k[hv][64..192], &rec_v[hv][64..192]);
            let lse_got = st.m[j] as f64 + (st.l[j] as f64).ln();
            assert!((lse_got - lse_ref).abs() < 2e-3 * (1.0 + lse_ref.abs()), "D={D} K8 CPU lse {lse_got} vs {lse_ref}");
            let mut got: Vec<f32> = st.acc[j].iter().map(|a| a / st.l[j]).collect();
            tq_unrotate(hv, &mut got);
            for c in 0..D {
                assert!((got[c] as f64 - o_ref[c]).abs() < 3e-3 * (1.0 + o_ref[c].abs()), "D={D} K8 CPU out {} vs {}", got[c], o_ref[c]);
            }
        }
    }

    // 5C) GPU tier_promote(klo, hks=0 → hk16 bf16 sin rotar) → attn_decode_blk + reduce frente a f64
    let sel_blks = [0i32, 3, 5, 7];
    let (hslots, nbmax) = (8usize, 16usize);
    let hrows = hslots * 16;
    let hk16 = gpu.alloc(nkv * hrows * D * 2)?;
    let hv8 = gpu.alloc(nkv * hrows * D)?;
    let hvs = gpu.alloc(nkv * hrows * 4)?;
    let blk2slot = gpu.alloc(nkv * nbmax * 4)?;
    memset_async(blk2slot.ptr, 0xff, blk2slot.bytes, &s)?;
    let np = nkv * sel_blks.len();
    let mut promo = gpu.alloc_host((4 + 4 * np) * 4, HOST_PORTABLE | HOST_MAPPED)?;
    {
        let p = promo.as_mut_slice::<i32>();
        p[0] = np as i32;
        let mut idx = 0;
        for hv in 0..nkv {
            for (slot, &b) in sel_blks.iter().enumerate() {
                p[4 + 4 * idx] = hv as i32;
                p[4 + 4 * idx + 1] = b;
                p[4 + 4 * idx + 2] = slot as i32;
                p[4 + 4 * idx + 3] = -1;
                idx += 1;
            }
        }
    }
    let (sinkb_i, hrows_i, nbm_i) = ((sink / 16) as i32, hrows as i32, nbmax as i32);
    unsafe {
        launch(&f_prom, (np as u32, 1, 1), (256, 1, 1), 0, &s,
            kargs![promo.dptr, arena.dptr, kst.dptr, nu_i, z_i, sinkb_i, hk16.ptr, hv8.ptr, 0u64, hvs.ptr, hrows_i, blk2slot.ptr, nbm_i,
                   klo.dptr, nu_i, z_i])?;
    }
    let q_dev = gpu.alloc(q_all.len() * 4)?;
    htod(q_dev.ptr, &q_all)?;
    let dyn_val = StepDyn { pos: (n - 1) as i32, pruned: 1, local0: 192, nfar: 128, nb: 8, k: sel_blks.len() as i32, qscale: 1.0, ..Default::default() };
    let dyn_dev = gpu.alloc(std::mem::size_of::<StepDyn>())?;
    htod(dyn_dev.ptr, std::slice::from_ref(&dyn_val))?;
    let mut blist_h = vec![0i32; nkv * sel_blks.len()];
    for hv in 0..nkv {
        for slot in 0..sel_blks.len() { blist_h[hv * sel_blks.len() + slot] = slot as i32; }
    }
    let blist = gpu.alloc(blist_h.len() * 4)?;
    htod(blist.ptr, &blist_h)?;
    let splits = 8usize;
    let pm = gpu.alloc(nq * splits * 4)?;
    let pl = gpu.alloc(nq * splits * 4)?;
    let pacc = gpu.alloc(nq * splits * D * 4)?;
    let out_dev = gpu.alloc(nq * D * 2)?;
    let lse_dev = gpu.alloc(nq * 4)?;
    unsafe {
        launch(&f_dec, (splits as u32, nkv as u32, 1), (128, 1, 1), 0, &s,
            kargs![q_dev.ptr, tk.ptr, tv.ptr, ld_i, blist.ptr, sel_blks.len() as i32, 0u64, ld as i32, sink_i, ring_i, dyn_dev.ptr,
                   pm.ptr, pl.ptr, pacc.ptr, -1i32, z_i, 0u64, z_i, splits as i32, hk16.ptr, hv8.ptr, 0u64, hvs.ptr, hrows_i, z_i, z_i])?;
        launch(&f_red, (nq as u32, 1, 1), (D as u32, 1, 1), 0, &s,
            kargs![pm.ptr, pl.ptr, pacc.ptr, splits as i32, out_dev.ptr, lse_dev.ptr])?;
    }
    s.sync()?;
    let mut out_gpu = vec![bf16::ZERO; nq * D];
    let mut lse_gpu = vec![0f32; nq];
    dtoh(&mut out_gpu, out_dev.ptr)?;
    dtoh(&mut lse_gpu, lse_dev.ptr)?;
    let (mut max_o_err, mut max_lse_err) = (0f64, 0f64);
    for hv in 0..nkv {
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for p in 0..sink {
            ks.push((0..D).map(|c| k_h[(hv * n + p) * D + c].to_f32() as f64).collect());
            vs.push((0..D).map(|c| v_h[(hv * n + p) * D + c].to_f32() as f64).collect());
        }
        for &b in &sel_blks {
            for tt in 0..16 {
                let p = sink + b as usize * 16 + tt;
                ks.push(rec_k[hv][p].clone());
                vs.push(rec_v[hv][p].clone());
            }
        }
        for p in 192..n {
            ks.push((0..D).map(|c| k_h[(hv * n + p) * D + c].to_f32() as f64).collect());
            vs.push((0..D).map(|c| v_h[(hv * n + p) * D + c].to_f32() as f64).collect());
        }
        for j in 0..G {
            let h = hv * G + j;
            let q64: Vec<f64> = (0..D).map(|c| q_all[h * D + c] as f64).collect();
            let (o_ref, lse_ref) = attend_f64(&q64, &ks, &vs);
            max_lse_err = max_lse_err.max((lse_gpu[h] as f64 - lse_ref).abs());
            for c in 0..D { max_o_err = max_o_err.max((out_gpu[h * D + c].to_f32() as f64 - o_ref[c]).abs()); }
        }
    }
    assert!(max_lse_err < 1.5e-2, "D={D}: error LSE K8 hk16→decode = {max_lse_err:.4}");
    assert!(max_o_err < 2e-2, "D={D}: error salida K8 hk16→decode = {max_o_err:.4}");

    // 5D) GPU gather_tiles(klo) → attn_prefill_tc(klostg) frente a referencia escalar f64
    let c_len = 64usize;
    let start = 192usize;
    let kt = sel_blks.len();
    let mut sel_pf_h = vec![0i32; nkv * kt];
    for hv in 0..nkv {
        for (j, &b) in sel_blks.iter().enumerate() { sel_pf_h[hv * kt + j] = b; }
    }
    let sel_pf = gpu.alloc(sel_pf_h.len() * 4)?;
    htod(sel_pf.ptr, &sel_pf_h)?;
    let cstg = gpu.alloc(nkv * kt * tile)?;
    let kcstg = gpu.alloc(nkv * kt * kstb)?;
    let klocstg = gpu.alloc(nkv * kt * klob)?;
    let mut q_pf_h = vec![0f32; nq * c_len * D];
    for x in q_pf_h.iter_mut() { *x = rng.sym() * 0.4; }
    let q_pf = gpu.alloc(q_pf_h.len() * 4)?;
    htod(q_pf.ptr, &q_pf_h)?;
    let out_pf = gpu.alloc(c_len * nq * D * 2)?;
    unsafe {
        launch(&f_gath, (kt as u32, 1, nkv as u32), (128, 1, 1), 0, &s,
            kargs![sel_pf.ptr, kt as i32, 1i32, arena.dptr, nu_i, z_i, sinkb_i, cstg.ptr, kst.dptr, kcstg.ptr,
                   klo.dptr, nu_i, z_i, klocstg.ptr])?;
        launch(&f_tc, (1, nq as u32, 1), (128, 1, 1), 0, &s,
            kargs![q_pf.ptr, c_len as i32, start as i32, tk.ptr, tv.ptr, ld_i, ring_i, sink_i, cstg.ptr, start as i32,
                   sel_pf.ptr, kt as i32, 1i32, out_pf.ptr, 1i32, z_i, z_i, -1i32, z_i, i32::MAX, 0u64, 1i32, 1i32, z_i,
                   kcstg.ptr, klocstg.ptr])?;
    }
    s.sync()?;
    let mut pf_gpu = vec![bf16::ZERO; c_len * nq * D];
    dtoh(&mut pf_gpu, out_pf.ptr)?;
    let mut max_pf_err = 0f64;
    for r in [0usize, 31, 63] {
        let pos = start + r;
        for hv in 0..nkv {
            let mut ks = Vec::new();
            let mut vs = Vec::new();
            for p in 0..sink {
                ks.push((0..D).map(|c| k_h[(hv * n + p) * D + c].to_f32() as f64).collect());
                vs.push((0..D).map(|c| v_h[(hv * n + p) * D + c].to_f32() as f64).collect());
            }
            for &b in &sel_blks {
                for tt in 0..16 {
                    let p = sink + b as usize * 16 + tt;
                    ks.push(rec_k[hv][p].clone());
                    vs.push(rec_v[hv][p].clone());
                }
            }
            for p in start..=pos {
                ks.push((0..D).map(|c| k_h[(hv * n + p) * D + c].to_f32() as f64).collect());
                vs.push((0..D).map(|c| v_h[(hv * n + p) * D + c].to_f32() as f64).collect());
            }
            for j in 0..G {
                let h = hv * G + j;
                let q64: Vec<f64> = (0..D).map(|c| q_pf_h[(h * c_len + r) * D + c] as f64).collect();
                let (o_ref, _) = attend_f64(&q64, &ks, &vs);
                for c in 0..D { max_pf_err = max_pf_err.max((pf_gpu[(r * nq + h) * D + c].to_f32() as f64 - o_ref[c]).abs()); }
            }
        }
    }
    assert!(max_pf_err < 2.5e-2, "D={D}: error prefill_tc K8 gather→tc = {max_pf_err:.4}");
    Ok(())
}

#[test]
#[ignore = "requiere GPU CUDA"]
fn gpu_k8_arena_and_hot_bf16_roundtrip() -> Result<()> {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new(0)?;
    check_k8_layer::<64, 7>(&gpu, 14, 2)?;
    check_k8_layer::<128, 7>(&gpu, 28, 4)?;
    Ok(())
}

// =================================================================================================
// 6. Índice jerárquico por sectores ("Tickets / Carpetas" bbox int8): construcción, fusión por
//    trozos, actualización incremental, cota superior 2×dp4a, equivalencia plena y búsqueda 2-etapas
// =================================================================================================

fn check_sector_bbox(gpu: &Gpu, d: usize, nq: usize, nkv: usize, di: usize, sec_size: usize) -> Result<()> {
    let cubin = tokidx_cubin(d, nq, nkv, di)?;
    let m = gpu.module(cubin)?;
    let f_build = m.func("tok_build_sectors_bbox")?;
    let f_upd = m.func("tok_update_sector_bbox_dyn")?;
    let f_sec_sc = m.func("tok_sector_scores_bbox")?;
    let f_sec_top = m.func("radix_topk_sec")?;
    let f_blk_sec = m.func("tok_scores_i4_sectors")?;
    let f_top_sec = m.func("radix_topk_sectors")?;
    let f_flat_sc = m.func("tok_scores_i4_ld")?;
    let f_flat_top = m.func("radix_topk_dyn")?;
    let s = Stream::new()?;

    let cb = di / 2;
    let sink = 64usize;
    let bps = sec_size / 16;
    // 35 bloques lejanos (560 tokens): no múltiplo de 4 ni de 8 → último sector parcial con huecos -FLT_MAX
    let nb = 35usize;
    let nfar = nb * 16;
    let nmax = 768usize; // [0..64) sumidero, [64..624) lejanos, [624..768) margen para decode
    let nbmax = (nmax - sink) / 16;
    let nsecmax = nbmax.div_ceil(bps);
    let nsec = nb.div_ceil(bps);

    let mut rng = Rng::new(909 + d as u32 + di as u32 * 13 + sec_size as u32);
    // Genera códigos int4 [-7, 7] y escalas f16 directamente en host para control exacto
    let mut codes_h = vec![0u8; nkv * nmax * cb];
    let mut scales_h = vec![f16::ZERO; nkv * nmax];
    let mut c_real = vec![0f32; nkv * nmax * di];
    for g in 0..nkv {
        for t in 0..nmax {
            let sc = f16::from_f32(0.05 + 0.15 * rng.sym().abs());
            scales_h[g * nmax + t] = sc;
            let scf = sc.to_f32();
            // Inyecta picos sintéticos en 3 sectores para variar la distribución de puntuaciones
            let boost = if t >= sink && ((t - sink) / sec_size == 2 || (t - sink) / sec_size == nsec - 1) && (t % 16 == 3) {
                3.0f32
            } else {
                1.0f32
            };
            let sc2 = f16::from_f32((scf * boost).min(1.5));
            scales_h[g * nmax + t] = sc2;
            let scf2 = sc2.to_f32();
            for dim in 0..di {
                let q = ((rng.next() % 15) as i32) - 7; // [-7, 7]
                c_real[(g * nmax + t) * di + dim] = q as f32 * scf2;
                let byte_i = (g * nmax + t) * cb + (dim / 2);
                let nib = (q & 0xF) as u8;
                if dim & 1 == 0 {
                    codes_h[byte_i] = (codes_h[byte_i] & 0xF0) | nib;
                } else {
                    codes_h[byte_i] = (codes_h[byte_i] & 0x0F) | (nib << 4);
                }
            }
        }
    }
    let z_h: Vec<f32> = (0..nkv * di).map(|_| rng.sym() * 1.5).collect();

    let codes_d = gpu.alloc(codes_h.len())?;
    let scales_d = gpu.alloc(scales_h.len() * 2)?;
    let z_d = gpu.alloc(z_h.len() * 4)?;
    htod(codes_d.ptr, &codes_h)?;
    htod(scales_d.ptr, &scales_h)?;
    htod(z_d.ptr, &z_h)?;

    let sec_lo = gpu.alloc(nkv * nsecmax * di)?;
    let sec_hi = gpu.alloc(nkv * nsecmax * di)?;
    let sec_sc = gpu.alloc(nkv * nsecmax * 4)?;
    let sec_lo_m = gpu.alloc(nkv * nsecmax * di)?;
    let sec_hi_m = gpu.alloc(nkv * nsecmax * di)?;
    let sec_sc_m = gpu.alloc(nkv * nsecmax * 4)?;
    memset_async(sec_sc.ptr, 0, sec_sc.bytes, &s)?;
    memset_async(sec_sc_m.ptr, 0, sec_sc_m.bytes, &s)?;

    // 6A) Construcción en una sola pasada (merge=0) vs streaming por trozos desalineados de 80 tokens (merge=1)
    let codes0 = codes_d.at(sink * cb);
    let scales0 = scales_d.at(sink * 2);
    unsafe {
        launch(&f_build, (nsec as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![codes0, scales0, nmax as i64, 0i32, nfar as i32, 0i32, sec_size as i32, nsecmax as i32,
                   sec_lo.ptr, sec_hi.ptr, sec_sc.ptr, 0i32])?;
    }
    let chunk_sz = 80usize; // desalineado frente a 64 y 128
    let mut tb = 0usize;
    while tb < nfar {
        let nt = chunk_sz.min(nfar - tb);
        let s0 = tb / sec_size;
        let s1 = (tb + nt - 1) / sec_size;
        unsafe {
            launch(&f_build, ((s1 - s0 + 1) as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
                kargs![codes_d.at((sink + tb) * cb), scales_d.at((sink + tb) * 2), nmax as i64,
                       tb as i32, nt as i32, s0 as i32, sec_size as i32, nsecmax as i32,
                       sec_lo_m.ptr, sec_hi_m.ptr, sec_sc_m.ptr, 1i32])?;
        }
        tb += nt;
    }
    s.sync()?;

    // Verifica que ambos (single-pass y chunk-merged) encierran estrictamente todos los vectores c_real
    let mut lo_h = vec![0i8; nkv * nsecmax * di];
    let mut hi_h = vec![0i8; nkv * nsecmax * di];
    let mut sc_h = vec![0f32; nkv * nsecmax];
    let mut lo_m = vec![0i8; nkv * nsecmax * di];
    let mut hi_m = vec![0i8; nkv * nsecmax * di];
    let mut sc_m = vec![0f32; nkv * nsecmax];
    dtoh(&mut lo_h, sec_lo.ptr)?;
    dtoh(&mut hi_h, sec_hi.ptr)?;
    dtoh(&mut sc_h, sec_sc.ptr)?;
    dtoh(&mut lo_m, sec_lo_m.ptr)?;
    dtoh(&mut hi_m, sec_hi_m.ptr)?;
    dtoh(&mut sc_m, sec_sc_m.ptr)?;
    for g in 0..nkv {
        for sec in 0..nsec {
            let s_idx = g * nsecmax + sec;
            assert!(sc_h[s_idx] > 0.0 && sc_m[s_idx] > 0.0, "escala cero en g={g} sec={sec}");
            let t0 = sec * sec_size;
            let t1 = ((sec + 1) * sec_size).min(nfar);
            for t in t0..t1 {
                for dim in 0..di {
                    let v = c_real[(g * nmax + sink + t) * di + dim];
                    let lo1 = lo_h[s_idx * di + dim] as f32 * sc_h[s_idx];
                    let hi1 = hi_h[s_idx * di + dim] as f32 * sc_h[s_idx];
                    let lo2 = lo_m[s_idx * di + dim] as f32 * sc_m[s_idx];
                    let hi2 = hi_m[s_idx * di + dim] as f32 * sc_m[s_idx];
                    assert!(v >= lo1 - 1e-5 && v <= hi1 + 1e-5, "single-pass bbox fallo g={g} s={sec} t={t} d={dim}: {v} fuera de [{lo1}, {hi1}]");
                    assert!(v >= lo2 - 1e-5 && v <= hi2 + 1e-5, "merged bbox fallo g={g} s={sec} t={t} d={dim}: {v} fuera de [{lo2}, {hi2}]");
                }
            }
        }
    }

    // 6B) Cota superior exacta de Etapa 1 frente a puntuación plana tok_scores_i4_ld
    let kmax = 12usize;
    let k_req = 10usize;
    let dyn_val = StepDyn {
        pos: (sink + nfar + 16) as i32,
        pruned: 1,
        local0: (sink + nfar) as i32,
        nfar: nfar as i32,
        nb: nb as i32,
        k: k_req as i32,
        qscale: 1.0,
        ..Default::default()
    };
    let dyn_d = gpu.alloc(std::mem::size_of::<StepDyn>())?;
    htod(dyn_d.ptr, std::slice::from_ref(&dyn_val))?;

    let bs_flat = gpu.alloc(nkv * nb * 4)?;
    let sel_flat = gpu.alloc(nkv * kmax * 4)?;
    let thr_flat = gpu.alloc(nkv * 4)?;
    let sec_scores = gpu.alloc(nkv * nsecmax * 4)?;
    unsafe {
        launch(&f_flat_sc, (nb.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![codes0, scales0, z_d.ptr, 0i32, nmax as i64, bs_flat.ptr, dyn_d.ptr])?;
        launch(&f_flat_top, (nkv as u32, 1, 1), (1024, 1, 1), 0, &s,
            kargs![bs_flat.ptr, dyn_d.ptr, sel_flat.ptr, thr_flat.ptr, kmax as i32, 0i32])?;
        launch(&f_sec_sc, (nsecmax.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![sec_lo.ptr, sec_hi.ptr, sec_sc.ptr, z_d.ptr, nsecmax as i32, bps as i32, sec_scores.ptr, dyn_d.ptr])?;
    }
    s.sync()?;

    let mut flat_bs_h = vec![0f32; nkv * nb];
    let mut flat_sel_h = vec![0i32; nkv * kmax];
    let mut sec_sc_out = vec![0f32; nkv * nsec];
    dtoh(&mut flat_bs_h, bs_flat.ptr)?;
    dtoh(&mut flat_sel_h, sel_flat.ptr)?;
    dtoh(&mut sec_sc_out, sec_scores.ptr)?;
    for g in 0..nkv {
        for b in 0..nb {
            let sec = b / bps;
            let b_sc = flat_bs_h[g * nb + b];
            let s_sc = sec_sc_out[g * nsec + sec];
            assert!(s_sc + 1e-4 >= b_sc, "cota superior bbox violada (d={di} ss={sec_size}) g={g} b={b} s={sec}: sec={s_sc} < blk={b_sc}");
        }
    }

    // 6C) Equivalencia exacta con la búsqueda plana cuando sec_topk >= nsec (incluyendo último sector parcial)
    let mmax_full = nsecmax;
    let ncand_full = mmax_full * bps;
    let sec_sel = gpu.alloc(nkv * mmax_full * 4)?;
    let sec_thr = gpu.alloc(nkv * 4)?;
    let bs_cand = gpu.alloc(nkv * ncand_full * 4)?;
    let cand_blk = gpu.alloc(nkv * ncand_full * 4)?;
    let sel_2s = gpu.alloc(nkv * kmax * 4)?;
    let thr_2s = gpu.alloc(nkv * 4)?;
    unsafe {
        launch(&f_sec_top, (nkv as u32, 1, 1), (1024, 1, 1), 0, &s,
            kargs![sec_scores.ptr, dyn_d.ptr, bps as i32, (nsec + 4) as i32, sec_sel.ptr, sec_thr.ptr, mmax_full as i32])?;
        launch(&f_blk_sec, (ncand_full.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![codes0, scales0, z_d.ptr, nmax as i64, sec_sel.ptr, mmax_full as i32, bps as i32, (nsec + 4) as i32,
                   bs_cand.ptr, cand_blk.ptr, ncand_full as i32, dyn_d.ptr])?;
        launch(&f_top_sec, (nkv as u32, 1, 1), (1024, 1, 1), 0, &s,
            kargs![bs_cand.ptr, cand_blk.ptr, ncand_full as i32, bps as i32, (nsec + 4) as i32, mmax_full as i32,
                   dyn_d.ptr, sel_2s.ptr, thr_2s.ptr, kmax as i32, 0i32])?;
    }
    s.sync()?;
    let mut sel_full_h = vec![0i32; nkv * kmax];
    dtoh(&mut sel_full_h, sel_2s.ptr)?;
    for g in 0..nkv {
        let mut a: Vec<i32> = flat_sel_h[g * kmax..g * kmax + k_req].to_vec();
        let mut b: Vec<i32> = sel_full_h[g * kmax..g * kmax + k_req].to_vec();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "d={di} ss={sec_size} g={g}: equivalencia plana cuando sec_topk >= nsec");
    }

    // 6D) Búsqueda selectiva en 2 etapas (sec_topk = 4 < nsec) con presupuesto de capa kl = 12
    let sec_topk = 4usize.min(nsec - 1);
    let kl_req = ((sec_topk - 1) * bps + 1).min(kmax);
    let ncand_sel = sec_topk * bps;
    unsafe {
        launch(&f_sec_top, (nkv as u32, 1, 1), (1024, 1, 1), 0, &s,
            kargs![sec_scores.ptr, dyn_d.ptr, bps as i32, sec_topk as i32, sec_sel.ptr, sec_thr.ptr, mmax_full as i32])?;
        launch(&f_blk_sec, (ncand_sel.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![codes0, scales0, z_d.ptr, nmax as i64, sec_sel.ptr, mmax_full as i32, bps as i32, sec_topk as i32,
                   bs_cand.ptr, cand_blk.ptr, ncand_full as i32, dyn_d.ptr])?;
        launch(&f_top_sec, (nkv as u32, 1, 1), (1024, 1, 1), 0, &s,
            kargs![bs_cand.ptr, cand_blk.ptr, ncand_full as i32, bps as i32, sec_topk as i32, mmax_full as i32,
                   dyn_d.ptr, sel_2s.ptr, thr_2s.ptr, kmax as i32, kl_req as i32])?;
    }
    s.sync()?;
    let mut sec_sel_h = vec![0i32; nkv * mmax_full];
    let mut sel_part_h = vec![0i32; nkv * kmax];
    dtoh(&mut sec_sel_h, sec_sel.ptr)?;
    dtoh(&mut sel_part_h, sel_2s.ptr)?;
    for g in 0..nkv {
        let chosen_secs: Vec<usize> = sec_sel_h[g * mmax_full..g * mmax_full + sec_topk].iter().map(|&x| x as usize).collect();
        let mut ref_cands: Vec<(f32, usize)> = Vec::new();
        for &sec in &chosen_secs {
            assert!(sec < nsec, "sector fuera de rango: {sec}");
            for off in 0..bps {
                let blk = sec * bps + off;
                if blk < nb {
                    ref_cands.push((flat_bs_h[g * nb + blk], blk));
                }
            }
        }
        ref_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut want_blks: Vec<usize> = ref_cands[..kl_req].iter().map(|x| x.1).collect();
        want_blks.sort_unstable();
        let mut got_blks: Vec<usize> = sel_part_h[g * kmax..g * kmax + kl_req].iter().map(|&x| x as usize).collect();
        for &blk in &got_blks {
            assert!(blk < nb, "bloque fuera de rango en 2 etapas: {blk} >= {nb}");
            assert!(chosen_secs.contains(&(blk / bps)), "bloque {blk} no pertenece a los Top-{sec_topk} sectores");
        }
        got_blks.sort_unstable();
        got_blks.dedup();
        assert_eq!(got_blks.len(), kl_req, "bloques duplicados en salida de 2 etapas");
        assert_eq!(got_blks, want_blks, "d={di} ss={sec_size} g={g}: top-K de 2 etapas vs referencia exacta");
    }

    // 6E) Actualización incremental tok_update_sector_bbox_dyn: expansión int4 + reinicio en frontera vía f32 (híbrido)
    let pos_mid = sink + nfar; // cae dentro del último sector parcial (rel % sec_size != 0)
    let sec_mid = (pos_mid - sink) / sec_size;
    let dyn_mid = StepDyn { pos: pos_mid as i32, pruned: 1, ..Default::default() };
    htod(dyn_d.ptr, std::slice::from_ref(&dyn_mid))?;
    unsafe {
        launch(&f_upd, (nkv as u32, 1, 1), (32, 1, 1), 0, &s,
            kargs![codes_d.ptr, scales_d.ptr, nmax as i64, 0u64, sink as i32, sec_size as i32, nsecmax as i32,
                   sec_lo.ptr, sec_hi.ptr, sec_sc.ptr, dyn_d.ptr])?;
    }
    // Frontera de sector nuevo con c_f32 (modo híbrido)
    let pos_new = sink + nsec * sec_size; // rel % sec_size == 0 → debe reiniciar sin mezclar basura previa
    let c_f32_h: Vec<f32> = (0..nkv * di).map(|i| if i % 2 == 0 { 4.25 } else { -3.75 }).collect();
    let c_f32_d = gpu.alloc(c_f32_h.len() * 4)?;
    htod(c_f32_d.ptr, &c_f32_h)?;
    let dyn_new = StepDyn { pos: pos_new as i32, pruned: 1, ..Default::default() };
    htod(dyn_d.ptr, std::slice::from_ref(&dyn_new))?;
    unsafe {
        launch(&f_upd, (nkv as u32, 1, 1), (32, 1, 1), 0, &s,
            kargs![0u64, 0u64, 0i64, c_f32_d.ptr, sink as i32, sec_size as i32, nsecmax as i32,
                   sec_lo.ptr, sec_hi.ptr, sec_sc.ptr, dyn_d.ptr])?;
    }
    s.sync()?;
    dtoh(&mut lo_h, sec_lo.ptr)?;
    dtoh(&mut hi_h, sec_hi.ptr)?;
    dtoh(&mut sc_h, sec_sc.ptr)?;
    for g in 0..nkv {
        let s_mid = g * nsecmax + sec_mid;
        let s_new = g * nsecmax + nsec;
        for dim in 0..di {
            let v_mid = c_real[(g * nmax + pos_mid) * di + dim];
            let lo1 = lo_h[s_mid * di + dim] as f32 * sc_h[s_mid];
            let hi1 = hi_h[s_mid * di + dim] as f32 * sc_h[s_mid];
            assert!(v_mid >= lo1 - 1e-4 && v_mid <= hi1 + 1e-4, "update int4 g={g} d={dim}: {v_mid} fuera de [{lo1}, {hi1}]");
            let v_new = c_f32_h[g * di + dim];
            let lo2 = lo_h[s_new * di + dim] as f32 * sc_h[s_new];
            let hi2 = hi_h[s_new * di + dim] as f32 * sc_h[s_new];
            assert!(v_new >= lo2 - 1e-4 && v_new <= hi2 + 1e-4 && (hi2 - lo2) < 0.1,
                "update híbrido frontera g={g} d={dim}: {v_new} en [{lo2}, {hi2}]");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requiere GPU CUDA"]
fn gpu_sector_tickets_bbox_two_stage() -> Result<()> {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new(0)?;
    check_sector_bbox(&gpu, 64, 14, 2, 16, 64)?;
    check_sector_bbox(&gpu, 64, 14, 2, 32, 128)?;
    check_sector_bbox(&gpu, 128, 28, 4, 16, 64)?;
    check_sector_bbox(&gpu, 128, 28, 4, 32, 64)?;
    check_sector_bbox(&gpu, 128, 28, 4, 32, 128)?;
    Ok(())
}

// =================================================================================================
// 7. Geometrías generalizadas G=4 (Llama-3.1-8B: 32Q/8KV) y G=5 (Qwen2.5-14B: 40Q/8KV):
//    Tesela v4 + K8 + qkv_rope sin sesgos QKV (en posición ~2M) + sectores híbridos d=32→d=16
// =================================================================================================

fn check_hybrid_sectors_d32_to_d16(gpu: &Gpu, d: usize, nq: usize, nkv: usize, sec_size: usize) -> Result<()> {
    let m32 = gpu.module(tokidx_cubin(d, nq, nkv, 32)?)?;
    let m16 = gpu.module(tokidx_cubin(d, nq, nkv, 16)?)?;
    let f_build32 = m32.func("tok_build_sectors_bbox")?;
    let f_sec_sc32 = m32.func("tok_sector_scores_bbox")?;
    let f_sec_top32 = m32.func("radix_topk_sec")?;
    let f_blk_sec16 = m16.func("tok_scores_i4_sectors")?;
    let f_top_sec16 = m16.func("radix_topk_sectors")?;
    let f_flat_sc16 = m16.func("tok_scores_i4_ld")?;
    let s = Stream::new()?;

    let (sink, bps) = (64usize, sec_size / 16);
    let (nb, nmax) = (35usize, 768usize);
    let nfar = nb * 16;
    let nsecmax = ((nmax - sink) / 16).div_ceil(bps);
    let nsec = nb.div_ceil(bps);
    let mut rng = Rng::new(404 + nq as u32 + nkv as u32 * 17);

    let gen_codes = |di: usize, r: &mut Rng| -> (Vec<u8>, Vec<f16>, Vec<f32>) {
        let cb = di / 2;
        let mut codes = vec![0u8; nkv * nmax * cb];
        let mut scales = vec![f16::ZERO; nkv * nmax];
        for g in 0..nkv {
            for t in 0..nmax {
                scales[g * nmax + t] = f16::from_f32(0.05 + 0.15 * r.sym().abs());
                for dim in 0..di {
                    let q = ((r.next() % 15) as i32) - 7;
                    let bi = (g * nmax + t) * cb + (dim / 2);
                    let nib = (q & 0xF) as u8;
                    if dim & 1 == 0 {
                        codes[bi] = (codes[bi] & 0xF0) | nib;
                    } else {
                        codes[bi] = (codes[bi] & 0x0F) | (nib << 4);
                    }
                }
            }
        }
        let z: Vec<f32> = (0..nkv * di).map(|_| r.sym() * 1.4).collect();
        (codes, scales, z)
    };
    let (c32_h, s32_h, z32_h) = gen_codes(32, &mut rng);
    let (c16_h, s16_h, z16_h) = gen_codes(16, &mut rng);

    let c32_d = gpu.alloc(c32_h.len())?;
    let s32_d = gpu.alloc(s32_h.len() * 2)?;
    let z32_d = gpu.alloc(z32_h.len() * 4)?;
    let c16_d = gpu.alloc(c16_h.len())?;
    let s16_d = gpu.alloc(s16_h.len() * 2)?;
    let z16_d = gpu.alloc(z16_h.len() * 4)?;
    htod(c32_d.ptr, &c32_h)?;
    htod(s32_d.ptr, &s32_h)?;
    htod(z32_d.ptr, &z32_h)?;
    htod(c16_d.ptr, &c16_h)?;
    htod(s16_d.ptr, &s16_h)?;
    htod(z16_d.ptr, &z16_h)?;

    let sec_lo = gpu.alloc(nkv * nsecmax * 32)?;
    let sec_hi = gpu.alloc(nkv * nsecmax * 32)?;
    let sec_sc = gpu.alloc(nkv * nsecmax * 4)?;
    memset_async(sec_sc.ptr, 0, sec_sc.bytes, &s)?;

    let sec_topk = 4usize;
    let kmax = 12usize;
    let k_req = 10usize;
    let ncand = sec_topk * bps;
    let dyn_val = StepDyn {
        pos: (sink + nfar + 16) as i32,
        pruned: 1,
        local0: (sink + nfar) as i32,
        nfar: nfar as i32,
        nb: nb as i32,
        k: k_req as i32,
        qscale: 1.0,
        ..Default::default()
    };
    let dyn_d = gpu.alloc(std::mem::size_of::<StepDyn>())?;
    htod(dyn_d.ptr, std::slice::from_ref(&dyn_val))?;

    let sec_scores = gpu.alloc(nkv * nsecmax * 4)?;
    let sec_sel = gpu.alloc(nkv * sec_topk * 4)?;
    let sec_thr = gpu.alloc(nkv * 4)?;
    let bs_cand = gpu.alloc(nkv * ncand * 4)?;
    let cand_blk = gpu.alloc(nkv * ncand * 4)?;
    let sel_out = gpu.alloc(nkv * kmax * 4)?;
    let thr_out = gpu.alloc(nkv * 4)?;
    let bs_flat16 = gpu.alloc(nkv * nb * 4)?;

    unsafe {
        // Etapa 1 (cubin d=32): construye tickets bbox y elige Top-M sectores
        launch(&f_build32, (nsec as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![c32_d.at(sink * 16), s32_d.at(sink * 2), nmax as i64, 0i32, nfar as i32, 0i32,
                   sec_size as i32, nsecmax as i32, sec_lo.ptr, sec_hi.ptr, sec_sc.ptr, 0i32])?;
        launch(&f_sec_sc32, (nsecmax.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![sec_lo.ptr, sec_hi.ptr, sec_sc.ptr, z32_d.ptr, nsecmax as i32, bps as i32, sec_scores.ptr, dyn_d.ptr])?;
        launch(&f_sec_top32, (nkv as u32, 1, 1), (1024, 1, 1), 0, &s,
            kargs![sec_scores.ptr, dyn_d.ptr, bps as i32, sec_topk as i32, sec_sel.ptr, sec_thr.ptr, sec_topk as i32])?;
        // Etapa 2 (cubin d=16): puntúa y selecciona bloques d=16 solo dentro de los Top-M sectores elegidos por d=32
        let (c16_0, s16_0) = (c16_d.at(sink * 8), s16_d.at(sink * 2));
        launch(&f_blk_sec16, (ncand.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![c16_0, s16_0, z16_d.ptr, nmax as i64, sec_sel.ptr, sec_topk as i32, bps as i32, sec_topk as i32,
                   bs_cand.ptr, cand_blk.ptr, ncand as i32, dyn_d.ptr])?;
        launch(&f_top_sec16, (nkv as u32, 1, 1), (1024, 1, 1), 0, &s,
            kargs![bs_cand.ptr, cand_blk.ptr, ncand as i32, bps as i32, sec_topk as i32, sec_topk as i32,
                   dyn_d.ptr, sel_out.ptr, thr_out.ptr, kmax as i32, 0i32])?;
        // Referencia plana d=16 para comprobar el Top-K exacto dentro de los sectores elegidos
        launch(&f_flat_sc16, (nb.div_ceil(256) as u32, nkv as u32, 1), (256, 1, 1), 0, &s,
            kargs![c16_0, s16_0, z16_d.ptr, 0i32, nmax as i64, bs_flat16.ptr, dyn_d.ptr])?;
    }
    s.sync()?;

    let mut sec_sel_h = vec![0i32; nkv * sec_topk];
    let mut sel_h = vec![0i32; nkv * kmax];
    let mut flat16_h = vec![0f32; nkv * nb];
    dtoh(&mut sec_sel_h, sec_sel.ptr)?;
    dtoh(&mut sel_h, sel_out.ptr)?;
    dtoh(&mut flat16_h, bs_flat16.ptr)?;
    for g in 0..nkv {
        let chosen: Vec<usize> = sec_sel_h[g * sec_topk..(g + 1) * sec_topk].iter().map(|&x| x as usize).collect();
        let mut cands: Vec<(f32, usize)> = Vec::new();
        for &sec in &chosen {
            assert!(sec < nsec);
            for off in 0..bps {
                let blk = sec * bps + off;
                if blk < nb {
                    cands.push((flat16_h[g * nb + blk], blk));
                }
            }
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut want: Vec<usize> = cands[..k_req].iter().map(|x| x.1).collect();
        want.sort_unstable();
        let mut got: Vec<usize> = sel_h[g * kmax..g * kmax + k_req].iter().map(|&x| x as usize).collect();
        got.sort_unstable();
        got.dedup();
        assert_eq!(got, want, "híbrido d=32→d=16 (NQ={nq}, NKV={nkv}) g={g}: divergencia en Top-K");
    }
    Ok(())
}

#[test]
#[ignore = "requiere GPU CUDA"]
fn gpu_generalized_g4_g5_v4_k8_hybrid_sectors() -> Result<()> {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new(0)?;
    // 7A) Llama-3.1-8B (D=128, NQ=32, NKV=8, G=4): Tesela v4 + K8 + sectores híbridos
    check_tesela_v4::<128, 4>(&gpu, 32, 8)?;
    check_k8_layer::<128, 4>(&gpu, 32, 8)?;
    check_hybrid_sectors_d32_to_d16(&gpu, 128, 32, 8, 64)?;

    // 7B) Qwen2.5-14B (D=128, NQ=40, NKV=8, G=5): Tesela v4 + K8 + sectores híbridos
    check_tesela_v4::<128, 5>(&gpu, 40, 8)?;
    check_k8_layer::<128, 5>(&gpu, 40, 8)?;
    check_hybrid_sectors_d32_to_d16(&gpu, 128, 40, 8, 64)?;

    // 7C) qkv_rope sin sesgos QKV (bias = nullptr, estilo Llama-3) con RoPE llama3 en posición ~2M (2,097,000)
    const D: usize = 128;
    const NQ: usize = 32;
    const NKV: usize = 8;
    let m = gpu.module(MODEL_CUBIN_D128_Q32_K8)?;
    let f_qkv = m.func("qkv_rope")?;
    let s = Stream::new()?;
    let (sink, ring) = (64usize, 4096usize);
    let ld = sink + ring;
    let pos_2m = 2_097_000usize;
    let inv_freq: Vec<f32> = (0..D / 2)
        .map(|i| {
            let f = 1.0 / 500_000f64.powf((2 * i) as f64 / D as f64);
            let wl = 2.0 * std::f64::consts::PI / f;
            let (low_wl, high_wl) = (8192.0 / 1.0, 8192.0 / 4.0);
            let sc = if wl < high_wl {
                f
            } else if wl > low_wl {
                f / 8.0
            } else {
                let sm = (8192.0 / wl - 1.0) / 3.0;
                (1.0 - sm) * (f / 8.0) + sm * f
            };
            sc as f32
        })
        .collect();
    let mut rng = Rng::new(2097152);
    let qkv_cols = (NQ + 2 * NKV) * D;
    let qkv_h: Vec<f32> = (0..qkv_cols).map(|_| rng.sym() * 0.7).collect();
    let qkv_d = gpu.alloc(qkv_h.len() * 4)?;
    let inv_d = gpu.alloc(inv_freq.len() * 4)?;
    let qrot_d = gpu.alloc(NQ * D * 4)?;
    let ck_d = gpu.alloc(NKV * ld * D * 2)?;
    let cv_d = gpu.alloc(NKV * ld * D * 2)?;
    htod(qkv_d.ptr, &qkv_h)?;
    htod(inv_d.ptr, &inv_freq)?;
    let z = 0i32;
    unsafe {
        launch(&f_qkv, (1, (NQ + 2 * NKV) as u32, 1), (D as u32, 1, 1), 0, &s,
            kargs![qkv_d.ptr, 0u64, inv_d.ptr, 1.0f32, 1i32, pos_2m as i32, ld as i32, qrot_d.ptr,
                   ck_d.ptr, cv_d.ptr, 0u64, 0u64, 0u64, ring as i32, sink as i32, 0u64, z, z, z, z, z, 1.0f32, z])?;
    }
    s.sync()?;
    let mut qrot_gpu = vec![0f32; NQ * D];
    dtoh(&mut qrot_gpu, qrot_d.ptr)?;
    let mut max_err = 0f64;
    for h in 0..NQ {
        let raw: Vec<f64> = (0..D).map(|i| bf16::from_f32(qkv_h[h * D + i]).to_f32() as f64).collect();
        let ref_q = rope_cpu(&raw, &inv_freq, pos_2m);
        for i in 0..D {
            max_err = max_err.max((qrot_gpu[h * D + i] as f64 - ref_q[i]).abs());
        }
    }
    assert!(max_err < 1e-4, "qkv_rope sin sesgo a pos={pos_2m}: error={max_err:.6}");
    Ok(())
}

// =================================================================================================
// 8. Streaming de pesos por capa (--vram-layers) con doble búfer DMA capturado en CUDA Graph
// =================================================================================================

#[test]
#[ignore = "requiere GPU CUDA"]
fn gpu_vram_layers_double_buffered_streaming_cuda_graph() -> Result<()> {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new(0)?;
    let m = gpu.module(MODEL_CUBIN_D128_Q40_K8)?; // geometría Qwen2.5-14B
    let f_gemv = m.func("gemv_q4")?;
    let s = Stream::new()?;
    let copy = Stream::new()?;
    let ev_ready = [Event::new(false)?, Event::new(false)?];
    let ev_free = [Event::new(false)?, Event::new(false)?];
    let ev_join = Event::new(false)?;

    let (nl, n, k) = (6usize, 512usize, 512usize);
    let (q_bytes, sm_bytes) = (n * (k / 2), n * (k / 128) * 2);
    let mut rng = Rng::new(14_000);

    // Pesos sintéticos Q4 g128 para 6 capas: copias en VRAM (referencia) y en RAM pinned (streaming)
    let mut vram_w = Vec::with_capacity(nl);
    let mut host_w = Vec::with_capacity(nl);
    for _ in 0..nl {
        let qh: Vec<u8> = (0..q_bytes).map(|_| (rng.next() & 0xff) as u8).collect();
        let sh: Vec<f16> = (0..sm_bytes / 2).map(|_| f16::from_f32(0.01 + 0.02 * rng.sym().abs())).collect();
        let mh: Vec<f16> = (0..sm_bytes / 2).map(|_| f16::from_f32(rng.sym() * 0.05)).collect();

        let (dq, ds, dm) = (gpu.alloc(q_bytes)?, gpu.alloc(sm_bytes)?, gpu.alloc(sm_bytes)?);
        htod(dq.ptr, &qh)?;
        htod(ds.ptr, &sh)?;
        htod(dm.ptr, &mh)?;
        vram_w.push((dq, ds, dm));

        let mut hq = gpu.alloc_host(q_bytes, HOST_PORTABLE)?;
        hq.as_mut_slice::<u8>().copy_from_slice(&qh);
        let mut hs = gpu.alloc_host(sm_bytes, HOST_PORTABLE)?;
        hs.as_mut_slice::<f16>().copy_from_slice(&sh);
        let mut hm = gpu.alloc_host(sm_bytes, HOST_PORTABLE)?;
        hm.as_mut_slice::<f16>().copy_from_slice(&mh);
        host_w.push((hq, hs, hm));
    }

    let slots = [
        (gpu.alloc(q_bytes)?, gpu.alloc(sm_bytes)?, gpu.alloc(sm_bytes)?),
        (gpu.alloc(q_bytes)?, gpu.alloc(sm_bytes)?, gpu.alloc(sm_bytes)?),
    ];
    let x_dev = gpu.alloc(k * 2)?;
    let y_ref = gpu.alloc(n * 4)?;
    let y_got = gpu.alloc(n * 4)?;
    let (n_i, k_i) = (n as i32, k as i32);

    // Probamos vram_layers = 0 (todas en RAM, 2 ranuras), 2 (mixto, 2 ranuras) y 5 (1 sola capa en RAM, 1 ranura)
    for vram_n in [0usize, 2, 5] {
        let n_host = nl - vram_n;
        let n_slots = n_host.min(2);
        let enqueue_streamed = |y_ptr: u64| -> Result<()> {
            // stage_begin
            for slot in 0..n_slots {
                ev_free[slot].record(&s)?;
                copy.wait(&ev_free[slot])?;
                let (hq, hs, hm) = &host_w[vram_n + slot];
                let (dq, ds, dm) = &slots[slot];
                unsafe {
                    htod_async(dq.ptr, hq.ptr, hq.bytes, &copy)?;
                    htod_async(ds.ptr, hs.ptr, hs.bytes, &copy)?;
                    htod_async(dm.ptr, hm.ptr, hm.bytes, &copy)?;
                }
                ev_ready[slot].record(&copy)?;
            }
            for l in 0..nl {
                let (qp, sp, mp) = if l < vram_n {
                    let (dq, ds, dm) = &vram_w[l];
                    (dq.ptr, ds.ptr, dm.ptr)
                } else {
                    let slot = (l - vram_n) % n_slots;
                    s.wait(&ev_ready[slot])?;
                    let (dq, ds, dm) = &slots[slot];
                    (dq.ptr, ds.ptr, dm.ptr)
                };
                let beta = if l == 0 { 0.0f32 } else { 1.0f32 };
                unsafe {
                    launch(&f_gemv, (n.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &s,
                        kargs![qp, sp, mp, x_dev.ptr, y_ptr, n_i, k_i, beta])?;
                }
                if l >= vram_n {
                    let hi = l - vram_n;
                    let next_hi = hi + n_slots;
                    if next_hi < n_host {
                        let slot = hi % n_slots;
                        ev_free[slot].record(&s)?;
                        copy.wait(&ev_free[slot])?;
                        let (hq, hs, hm) = &host_w[vram_n + next_hi];
                        let (dq, ds, dm) = &slots[slot];
                        unsafe {
                            htod_async(dq.ptr, hq.ptr, hq.bytes, &copy)?;
                            htod_async(ds.ptr, hs.ptr, hs.bytes, &copy)?;
                            htod_async(dm.ptr, hm.ptr, hm.bytes, &copy)?;
                        }
                        ev_ready[slot].record(&copy)?;
                    }
                }
            }
            // stage_end (unión limpia del stream auxiliar antes de cerrar el grafo)
            ev_join.record(&copy)?;
            s.wait(&ev_join)
        };

        // Captura el pipeline entero en un único CUDA Graph y relánzalo 3 veces con entradas distintas
        s.begin_capture()?;
        let cap_r = enqueue_streamed(y_got.ptr);
        let graph = s.end_capture();
        cap_r?;
        let graph = graph?;

        for iter in 0..3usize {
            let xh: Vec<bf16> = (0..k).map(|_| bf16::from_f32(rng.sym())).collect();
            htod(x_dev.ptr, &xh)?;

            // Referencia todo-VRAM
            for l in 0..nl {
                let (dq, ds, dm) = &vram_w[l];
                let beta = if l == 0 { 0.0f32 } else { 1.0f32 };
                unsafe {
                    launch(&f_gemv, (n.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &s,
                        kargs![dq.ptr, ds.ptr, dm.ptr, x_dev.ptr, y_ref.ptr, n_i, k_i, beta])?;
                }
            }
            // Streaming capturado en CUDA Graph
            graph.launch(&s)?;
            s.sync()?;

            let mut out_ref = vec![0f32; n];
            let mut out_got = vec![0f32; n];
            dtoh(&mut out_ref, y_ref.ptr)?;
            dtoh(&mut out_got, y_got.ptr)?;
            assert_eq!(out_got, out_ref, "vram_layers={vram_n} iter={iter}: streaming CUDA Graph difiere de VRAM");

            // Streaming eager directo
            enqueue_streamed(y_got.ptr)?;
            s.sync()?;
            dtoh(&mut out_got, y_got.ptr)?;
            assert_eq!(out_got, out_ref, "vram_layers={vram_n} iter={iter}: streaming eager difiere de VRAM");
        }
    }
    copy.sync()?;
    Ok(())
}
