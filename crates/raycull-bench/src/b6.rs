//! B6 — Índice por token de las capas de memoria (diseño de la Fase 1): puntuación por token,
//! máximo por bloque de 16 tokens y top-K exacto de bloques.
//!
//! Puntuación: v1 (FMA en fp32) frente a v2 (__dp4a con la consulta cuantizada a int8 en el kernel).
//! Selección: v1 (1 CTA/consulta, atómicas directas), v2 (1 CTA de 1024 hilos, histograma y recogida
//! agregados por warp) y multi-CTA (4 pasadas de histograma repartidas + recogida repartida).
//! BH = flujos × 3 capas de memoria × 2 cabezas KV. Todo validado contra CPU.
use crate::util::{stats, us_since, Csv, Rng};
use raycull_cuda::*;
use std::time::Instant;

const S: usize = 16;
const VOLS_PER_FLOW: usize = 6; // 3 capas de memoria × 2 cabezas KV (Qwen2.5-0.5B)

#[derive(Clone, Copy, PartialEq)]
enum Enc {
    I8,
    I4,
    F16,
}

struct Variant {
    name: &'static str,
    kernel: &'static str,
    d: usize,
    enc: Enc,
    qz: bool, // la consulta se cuantiza a int8 dentro del kernel (v2)
}

const VARIANTS: [Variant; 6] = [
    Variant { name: "i4_d16_v2", kernel: "tok_scores_i4_d16_v2", d: 16, enc: Enc::I4, qz: true },
    Variant { name: "i4_d16", kernel: "tok_scores_i4_d16", d: 16, enc: Enc::I4, qz: false },
    Variant { name: "i8_d16_v2", kernel: "tok_scores_i8_d16_v2", d: 16, enc: Enc::I8, qz: true },
    Variant { name: "i8_d16", kernel: "tok_scores_i8_d16", d: 16, enc: Enc::I8, qz: false },
    Variant { name: "f16_d16", kernel: "tok_scores_f16_d16", d: 16, enc: Enc::F16, qz: false },
    Variant { name: "i8_d8", kernel: "tok_scores_i8_d8", d: 8, enc: Enc::I8, qz: false },
];

impl Variant {
    fn code_bytes_per_token(&self) -> usize {
        match self.enc {
            Enc::I8 => self.d,
            Enc::I4 => self.d / 2,
            Enc::F16 => self.d * 2,
        }
    }
    fn bytes_per_token(&self) -> usize {
        self.code_bytes_per_token() + if self.enc == Enc::F16 { 0 } else { 2 }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Sel {
    V1,
    V2,
    Multi,
}
const SELS: [Sel; 3] = [Sel::V1, Sel::V2, Sel::Multi];

struct Bufs {
    codes: DevBuf,
    scales: DevBuf,
    z: DevBuf,
    bs: DevBuf,
    idx: DevBuf,
    thr: DevBuf,
    state: DevBuf,
    ghist: DevBuf,
}

struct Kern {
    fill_i8: Func,
    fill_half: Func,
    radix_v1: Func,
    radix_v2: Func,
    hist_m: Func,
    pick_m: Func,
    gather_m: Func,
}

fn multi_ctas(nb: usize) -> usize {
    (nb / 4096).clamp(1, 32)
}

fn alloc_fill(gpu: &Gpu, kn: &Kern, v: &Variant, s: &Stream, n: usize, bh: usize, k: usize, rng: &mut Rng) -> Result<(Bufs, Vec<f32>)> {
    let code_bytes = bh * n * v.code_bytes_per_token();
    let b = Bufs {
        codes: gpu.alloc(code_bytes)?,
        scales: gpu.alloc(if v.enc == Enc::F16 { 64 } else { bh * n * 2 })?,
        z: gpu.alloc(bh * v.d * 4)?,
        bs: gpu.alloc(bh * (n / S) * 4)?,
        idx: gpu.alloc(bh * k.max(1) * 4)?,
        thr: gpu.alloc(bh * 4)?,
        state: gpu.alloc(bh * 32)?,
        ghist: gpu.alloc(bh * 256 * 4)?,
    };
    memset_async(b.state.ptr, 0, bh * 32, s)?;
    memset_async(b.ghist.ptr, 0, bh * 256 * 4, s)?;
    unsafe {
        if v.enc == Enc::F16 {
            let ne = (bh * n * v.d) as u64;
            launch(&kn.fill_half, (2048, 1, 1), (256, 1, 1), 0, s, kargs![b.codes.ptr, ne, -1.0f32, 1.0f32, 5u32])?;
        } else {
            let nbytes = code_bytes as u64;
            launch(&kn.fill_i8, (2048, 1, 1), (256, 1, 1), 0, s, kargs![b.codes.ptr, nbytes, 3u32])?;
            let ns = (bh * n) as u64;
            launch(&kn.fill_half, (2048, 1, 1), (256, 1, 1), 0, s, kargs![b.scales.ptr, ns, 0.005f32, 0.02f32, 4u32])?;
        }
    }
    s.sync()?;
    let z: Vec<f32> = (0..bh * v.d).map(|_| rng.sym()).collect();
    htod(b.z.ptr, &z)?;
    Ok((b, z))
}

fn launch_scores(f: &Func, b: &Bufs, s: &Stream, n: usize, bh: usize) -> Result<()> {
    let nb = n / S;
    let n_i = n as i32;
    unsafe {
        launch(f, (nb.div_ceil(256) as u32, bh as u32, 1), (256, 1, 1), 0, s, kargs![b.codes.ptr, b.scales.ptr, b.z.ptr, n_i, b.bs.ptr])
    }
}

fn launch_select(kn: &Kern, sel: Sel, b: &Bufs, s: &Stream, n: usize, bh: usize, k: usize) -> Result<()> {
    let nb = n / S;
    let (nb_i, k_i) = (nb as i32, k as i32);
    unsafe {
        match sel {
            Sel::V1 => launch(&kn.radix_v1, (bh as u32, 1, 1), (512, 1, 1), 0, s, kargs![b.bs.ptr, nb_i, k_i, b.idx.ptr, b.thr.ptr]),
            Sel::V2 => launch(&kn.radix_v2, (bh as u32, 1, 1), (1024, 1, 1), 0, s, kargs![b.bs.ptr, nb_i, k_i, b.idx.ptr, b.thr.ptr]),
            Sel::Multi => {
                let c = multi_ctas(nb) as u32;
                for shift in [24i32, 16, 8, 0] {
                    launch(&kn.hist_m, (c, bh as u32, 1), (512, 1, 1), 0, s, kargs![b.bs.ptr, nb_i, shift, b.state.ptr, b.ghist.ptr])?;
                    launch(&kn.pick_m, (bh as u32, 1, 1), (32, 1, 1), 0, s, kargs![shift, k_i, b.state.ptr, b.ghist.ptr])?;
                }
                launch(&kn.gather_m, (c, bh as u32, 1), (512, 1, 1), 0, s, kargs![b.bs.ptr, nb_i, k_i, b.state.ptr, b.idx.ptr, b.thr.ptr])
            }
        }
    }
}

/// Decodifica los códigos a f32 (para la referencia en CPU).
fn host_codes(v: &Variant, b: &Bufs, bh: usize, n: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut sc = vec![1.0f32; bh * n];
    if v.enc != Enc::F16 {
        let mut s16 = vec![0u16; bh * n];
        dtoh(&mut s16, b.scales.ptr)?;
        sc = s16.iter().map(|&h| half::f16::from_bits(h).to_f32()).collect();
    }
    let codes = match v.enc {
        Enc::F16 => {
            let mut c = vec![0u16; bh * n * v.d];
            dtoh(&mut c, b.codes.ptr)?;
            c.iter().map(|&h| half::f16::from_bits(h).to_f32()).collect()
        }
        Enc::I8 => {
            let mut c = vec![0i8; bh * n * v.d];
            dtoh(&mut c, b.codes.ptr)?;
            c.iter().map(|&x| x as f32).collect()
        }
        Enc::I4 => {
            let mut c = vec![0u8; bh * n * 8];
            dtoh(&mut c, b.codes.ptr)?;
            c.chunks(8)
                .flat_map(|t| {
                    let wx = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                    let wy = u32::from_le_bytes([t[4], t[5], t[6], t[7]]);
                    let nib = |w: u32, k: u32| (((w << (28 - 4 * k)) as i32) >> 28) as f32;
                    (0..8).map(move |k| nib(wx, k)).chain((0..8).map(move |k| nib(wy, k))).collect::<Vec<_>>()
                })
                .collect()
        }
    };
    Ok((codes, sc))
}

/// z tal como lo usa el kernel (cuantizado a int8 y reescalado en las variantes v2).
fn effective_z(v: &Variant, z: &[f32]) -> Vec<f32> {
    if !v.qz {
        return z.to_vec();
    }
    z.chunks(v.d)
        .flat_map(|q| {
            let s = q.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12) / 127.0;
            q.iter().map(move |x| (x / s).round_ties_even() * s).collect::<Vec<_>>()
        })
        .collect()
}

fn validate(gpu: &Gpu, kn: &Kern, f: &Func, v: &Variant, s: &Stream, rng: &mut Rng) -> Result<()> {
    let (n, bh) = (65536usize, 6usize);
    let nb = n / S;
    let k = ((nb as f64) * 0.05).round() as usize;
    let (b, z) = alloc_fill(gpu, kn, v, s, n, bh, k, rng)?;
    launch_scores(f, &b, s, n, bh)?;
    s.sync()?;
    let mut gbs = vec![0f32; bh * nb];
    dtoh(&mut gbs, b.bs.ptr)?;
    let (codes, scales) = host_codes(v, &b, bh, n)?;
    let ze = effective_z(v, &z);
    let mut err = 0f32;
    for q in 0..bh {
        let zq = &ze[q * v.d..(q + 1) * v.d];
        let mut mx = 1e-9f32;
        let cpu: Vec<f32> = (0..nb)
            .map(|blk| {
                (0..S)
                    .map(|t| {
                        let tok = q * n + blk * S + t;
                        (0..v.d).map(|d| codes[tok * v.d + d] * zq[d]).sum::<f32>() * scales[tok]
                    })
                    .fold(f32::MIN, f32::max)
            })
            .collect();
        for x in &cpu {
            mx = mx.max(x.abs());
        }
        for (i, x) in cpu.iter().enumerate() {
            err = err.max((x - gbs[q * nb + i]).abs() / mx);
        }
    }
    // selección: cada selector frente al top-K exacto (CPU) de las puntuaciones de la GPU
    let mut sel_ok = Vec::new();
    for sel in SELS {
        launch_select(kn, sel, &b, s, n, bh, k)?;
        s.sync()?;
        let mut gidx = vec![0i32; bh * k];
        dtoh(&mut gidx, b.idx.ptr)?;
        let mut ok = true;
        for q in 0..bh {
            let mut ord: Vec<usize> = (0..nb).collect();
            ord.sort_by(|&a, &c| gbs[q * nb + c].partial_cmp(&gbs[q * nb + a]).unwrap());
            let mut want: Vec<usize> = ord[..k].to_vec();
            let mut got: Vec<usize> = gidx[q * k..(q + 1) * k].iter().map(|&x| x as usize).collect();
            want.sort_unstable();
            got.sort_unstable();
            ok &= want == got;
        }
        sel_ok.push((sel, ok));
    }
    let all = err < 1e-3 && sel_ok.iter().all(|x| x.1);
    println!(
        "validación {:<10} err puntuación = {err:.1e}; top-K idéntico: {} -> {}",
        v.name,
        sel_ok.iter().map(|(s, o)| format!("{s:?}={o}")).collect::<Vec<_>>().join(" "),
        if all { "OK" } else { "FALLO" }
    );
    if all { Ok(()) } else { Err(format!("validación B6 fallida ({})", v.name).into()) }
}

fn time_dev(e0: &Event, e1: &Event, s: &Stream, reps: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    for _ in 0..3 {
        f()?;
    }
    s.sync()?;
    e0.record(s)?;
    for _ in 0..reps {
        f()?;
    }
    e1.record(s)?;
    e1.sync()?;
    Ok(e1.since_ms(e0)? as f64 * 1000.0 / reps as f64)
}

pub fn run(gpu: &Gpu, quick: bool) -> Result<()> {
    println!("\n== B6 · Índice por token (puntuación + máx. por bloque S={S} + top-K exacto) ==");
    let m = gpu.module(TOKIDX_BENCH_CUBIN)?;
    let misc = gpu.module(MISC_CUBIN)?;
    let kn = Kern {
        fill_i8: m.func("fill_i8")?,
        fill_half: misc.func("fill_uniform_half")?,
        radix_v1: m.func("radix_topk")?,
        radix_v2: m.func("radix_topk_v2")?,
        hist_m: m.func("topk_hist_multi")?,
        pick_m: m.func("topk_pick_multi")?,
        gather_m: m.func("topk_gather_multi")?,
    };
    let stream = Stream::new()?;
    let (e0, e1) = (Event::new(true)?, Event::new(true)?);
    let mut rng = Rng::new(21);
    for v in &VARIANTS {
        validate(gpu, &kn, &m.func(v.kernel)?, v, &stream, &mut rng)?;
    }
    let ns: Vec<usize> = if quick { vec![16384, 131072] } else { vec![16384, 65536, 131072, 262144, 524288, 1048576] };
    let bhs: Vec<usize> = if quick { vec![6, 48] } else { vec![6, 24, 48, 96] };
    let keep = 0.05f64;
    let budget: usize = 1536 << 20;
    let mut csv = Csv::new(
        "results/b6.csv",
        "variant,N,BH,flows,keep,K,score_us,sel_v1_us,sel_v2_us,sel_multi_us,best_sel,best_total_us,host_p50_us,us_per_flow,index_gbps,bytes_per_token_per_flow",
    )?;
    println!(
        "{:<10} {:>8} {:>4} {:>5} {:>5} {:>8} {:>8} {:>8} {:>8} {:>9} {:>9} {:>10} {:>7}",
        "variante", "N", "BH", "flujos", "K", "punt.µs", "sel.v1", "sel.v2", "sel.mCTA", "total µs", "host p50", "µs/flujo", "GB/s"
    );
    for v in &VARIANTS {
        let f = m.func(v.kernel)?;
        for &n in &ns {
            for &bh in &bhs {
                if bh * n * v.code_bytes_per_token() > budget {
                    continue;
                }
                let nb = n / S;
                let k = ((nb as f64) * keep).round().max(1.0) as usize;
                let (b, _) = alloc_fill(gpu, &kn, v, &stream, n, bh, k, &mut rng)?;
                let reps = if quick { 10 } else { 30 };
                let score_us = time_dev(&e0, &e1, &stream, reps, || launch_scores(&f, &b, &stream, n, bh))?;
                let mut sel_us = Vec::new();
                for sel in SELS {
                    sel_us.push(time_dev(&e0, &e1, &stream, reps, || launch_select(&kn, sel, &b, &stream, n, bh, k))?);
                }
                let (bi, best) = sel_us.iter().enumerate().fold((0, f64::MAX), |a, (i, &x)| if x < a.1 { (i, x) } else { a });
                let best_sel = SELS[bi];
                let total = score_us + best;
                let mut hv = Vec::new();
                for _ in 0..if quick { 10 } else { 30 } {
                    let t = Instant::now();
                    launch_scores(&f, &b, &stream, n, bh)?;
                    launch_select(&kn, best_sel, &b, &stream, n, bh, k)?;
                    stream.sync()?;
                    hv.push(us_since(t));
                }
                let hs = stats(&hv);
                let flows = bh as f64 / VOLS_PER_FLOW as f64;
                let per_flow = total / flows;
                let gbps = (bh * n * v.bytes_per_token()) as f64 / score_us / 1e3;
                println!(
                    "{:<10} {:>8} {:>4} {:>5.0} {:>5} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>9.1} {:>9.1} {:>10.1} {:>7.1}",
                    v.name, n, bh, flows, k, score_us, sel_us[0], sel_us[1], sel_us[2], total, hs.p50, per_flow, gbps
                );
                csv.row(format!(
                    "{},{n},{bh},{flows},{keep},{k},{score_us:.2},{:.2},{:.2},{:.2},{best_sel:?},{total:.2},{:.2},{per_flow:.2},{gbps:.2},{}",
                    v.name, sel_us[0], sel_us[1], sel_us[2], hs.p50, VOLS_PER_FLOW * v.bytes_per_token()
                ));
            }
        }
    }
    Ok(())
}
