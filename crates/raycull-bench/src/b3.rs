//! B3 — Kernel de ping: esfera 3D y cápsula 3D frente a indexadores de producto escalar d = 16 / 64.
//! Mide el tiempo de dispositivo (eventos, lanzamientos encadenados) y la latencia de host
//! (lanzar + sincronizar), y valida el top-K contra la CPU.
use crate::util::{stats, us_since, Csv, Rng};
use raycull_cuda::*;
use std::time::Instant;

struct Variant {
    name: &'static str,
    kernel: &'static str,
    bpp: usize,     // bytes por punto del índice
    qstride: usize, // floats por consulta
    dim: usize,     // 3 o D
}

const VARIANTS: [Variant; 4] = [
    Variant { name: "sphere3", kernel: "ping_sphere3", bpp: 8, qstride: 8, dim: 3 },
    Variant { name: "capsule3", kernel: "ping_capsule3", bpp: 8, qstride: 8, dim: 3 },
    Variant { name: "dot16", kernel: "ping_dot16", bpp: 32, qstride: 16, dim: 16 },
    Variant { name: "dot64", kernel: "ping_dot64", bpp: 128, qstride: 64, dim: 64 },
];

struct Bufs {
    pts: DevBuf,
    q: DevBuf,
    cand_idx: DevBuf,
    cand_s: DevBuf,
    out_idx: DevBuf,
    out_s: DevBuf,
    hits: DevBuf,
}

fn make_queries(v: &Variant, bh: usize, rng: &mut Rng) -> (Vec<f32>, f32) {
    let mut q = vec![0f32; bh * v.qstride];
    for qi in 0..bh {
        let r = &mut q[qi * v.qstride..(qi + 1) * v.qstride];
        if v.dim == 3 {
            for x in r[0..3].iter_mut() {
                *x = rng.sym();
            }
            r[3] = if v.name == "sphere3" { 0.08 } else { 0.03 };
            if v.name == "capsule3" {
                for x in r[4..7].iter_mut() {
                    *x = 0.5 * rng.sym();
                }
            }
        } else {
            let sc = 1.0 / (v.dim as f32).sqrt();
            for x in r.iter_mut() {
                *x = rng.sym() * sc;
            }
        }
    }
    (q, 0.35)
}

/// Puntuación de referencia en CPU (misma fórmula que el kernel).
fn cpu_score(v: &Variant, pts: &[u16], q: &[f32], i: usize) -> (f32, bool) {
    let h = |k: usize| half::f16::from_bits(pts[k]).to_f32();
    if v.dim == 3 {
        let (x, y, z, rb) = (h(4 * i), h(4 * i + 1), h(4 * i + 2), h(4 * i + 3));
        let (wx, wy, wz) = (x - q[0], y - q[1], z - q[2]);
        let (dx, dy, dz) = if v.name == "capsule3" {
            let vv = q[4] * q[4] + q[5] * q[5] + q[6] * q[6];
            let t = ((wx * q[4] + wy * q[5] + wz * q[6]) / vv).clamp(0.0, 1.0);
            (wx - t * q[4], wy - t * q[5], wz - t * q[6])
        } else {
            (wx, wy, wz)
        };
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        (rb - d, d <= q[3] + rb)
    } else {
        let s: f32 = (0..v.dim).map(|k| h(i * v.dim + k) * q[k]).sum();
        (s, s >= 0.35)
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_ping(
    f: &Func,
    merge: &Func,
    b: &Bufs,
    s: &Stream,
    n: usize,
    bh: usize,
    splits: usize,
    k: usize,
    thr: f32,
) -> Result<()> {
    let chunk = n.div_ceil(splits) as i32;
    let (n_i, k_i, m_i) = (n as i32, k as i32, (splits * k) as i32);
    unsafe {
        launch(
            f,
            (bh as u32, splits as u32, 1),
            (256, 1, 1),
            0,
            s,
            kargs![b.pts.ptr, b.q.ptr, n_i, chunk, k_i, thr, b.cand_idx.ptr, b.cand_s.ptr, b.hits.ptr],
        )?;
        launch(
            merge,
            (bh as u32, 1, 1),
            (256, 1, 1),
            0,
            s,
            kargs![b.cand_idx.ptr, b.cand_s.ptr, m_i, k_i, b.out_idx.ptr, b.out_s.ptr],
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn alloc_fill(
    gpu: &Gpu,
    v: &Variant,
    fill_half: &Func,
    fill_pts: &Func,
    s: &Stream,
    n: usize,
    bh: usize,
    splits: usize,
    k: usize,
    seed: u32,
) -> Result<Bufs> {
    let b = Bufs {
        pts: gpu.alloc(bh * n * v.bpp)?,
        q: gpu.alloc(bh * v.qstride * 4)?,
        cand_idx: gpu.alloc(bh * splits * k * 4)?,
        cand_s: gpu.alloc(bh * splits * k * 4)?,
        out_idx: gpu.alloc(bh * k * 4)?,
        out_s: gpu.alloc(bh * k * 4)?,
        hits: gpu.alloc(bh * 4)?,
    };
    unsafe {
        if v.dim == 3 {
            let npts = (bh * n) as u64;
            launch(fill_pts, (2048, 1, 1), (256, 1, 1), 0, s, kargs![b.pts.ptr, npts, seed, 0.01f32])?;
        } else {
            let nh = (bh * n * v.dim) as u64;
            launch(fill_half, (2048, 1, 1), (256, 1, 1), 0, s, kargs![b.pts.ptr, nh, -1.0f32, 1.0f32, seed])?;
        }
    }
    memset_async(b.hits.ptr, 0, bh * 4, s)?;
    s.sync()?;
    Ok(b)
}

pub fn run(gpu: &Gpu, quick: bool) -> Result<()> {
    println!("\n== B3 · Kernel de ping (top-K por flujo×volumen) ==");
    let ping = gpu.module(PING_CUBIN)?;
    let misc = gpu.module(MISC_CUBIN)?;
    let fill_half = misc.func("fill_uniform_half")?;
    let fill_pts = misc.func("fill_points3")?;
    let merge = ping.func("ping_merge")?;
    let sms = gpu.sm_count()? as usize;
    let stream = Stream::new()?;
    let (e0, e1) = (Event::new(true)?, Event::new(true)?);
    let mut rng = Rng::new(3);

    // --- Validación contra CPU (N=4096, BH=8, K=32, 2 trozos para ejercitar la fusión) ---
    for v in &VARIANTS {
        let f = ping.func(v.kernel)?;
        let (n, bh, k, splits) = (4096usize, 8usize, 32usize, 2usize);
        let b = alloc_fill(gpu, v, &fill_half, &fill_pts, &stream, n, bh, splits, k, 11)?;
        let (q, thr) = make_queries(v, bh, &mut rng);
        htod(b.q.ptr, &q)?;
        launch_ping(&f, &merge, &b, &stream, n, bh, splits, k, thr)?;
        stream.sync()?;
        let mut pts = vec![0u16; bh * n * v.bpp / 2];
        dtoh(&mut pts, b.pts.ptr)?;
        let mut gi = vec![0i32; bh * k];
        let mut gs = vec![0f32; bh * k];
        let mut gh = vec![0i32; bh];
        dtoh(&mut gi, b.out_idx.ptr)?;
        dtoh(&mut gs, b.out_s.ptr)?;
        dtoh(&mut gh, b.hits.ptr)?;
        let (mut max_err, mut hit_err) = (0f32, 0i64);
        for qi in 0..bh {
            let qq = &q[qi * v.qstride..(qi + 1) * v.qstride];
            let vol = &pts[qi * n * v.bpp / 2..(qi + 1) * n * v.bpp / 2];
            let mut all: Vec<(f32, bool)> = (0..n).map(|i| cpu_score(v, vol, qq, i)).collect();
            let hits = all.iter().filter(|x| x.1).count() as i64;
            hit_err = hit_err.max((hits - gh[qi] as i64).abs());
            for j in 0..k {
                let idx = gi[qi * k + j];
                if idx < 0 {
                    return Err(format!("{}: índice -1 en top-K", v.name).into());
                }
                max_err = max_err.max((all[idx as usize].0 - gs[qi * k + j]).abs());
            }
            all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            for j in 0..k {
                max_err = max_err.max((all[j].0 - gs[qi * k + j]).abs());
            }
        }
        let ok = max_err < 2e-3 && hit_err <= 2;
        println!(
            "validación {:<9} top-K err máx = {max_err:.2e}, |Δhits| máx = {hit_err} -> {}",
            v.name,
            if ok { "OK" } else { "FALLO" }
        );
        if !ok {
            return Err(format!("validación de ping fallida en {}", v.name).into());
        }
    }

    let ns: Vec<usize> = if quick { vec![4096, 65536] } else { vec![1024, 4096, 16384, 65536, 262144, 1048576] };
    let bhs: Vec<usize> = if quick { vec![8, 256] } else { vec![8, 64, 256, 1024] };
    let ks: Vec<usize> = if quick { vec![32] } else { vec![32, 64] };
    let budget: usize = 1536 << 20;
    let mut csv = Csv::new(
        "results/b3.csv",
        "variant,N,BH,K,splits,dev_us,host_p50_us,host_p99_us,index_gbps,gpts_s",
    )?;
    println!(
        "{:<9} {:>8} {:>5} {:>3} {:>6} {:>10} {:>10} {:>10} {:>9} {:>8}",
        "variante", "N", "BH", "K", "trozos", "disp µs", "host p50", "host p99", "GB/s idx", "Gpts/s"
    );
    let target_ctas = sms * 12;
    for v in &VARIANTS {
        let f = ping.func(v.kernel)?;
        for &n in &ns {
            for &bh in &bhs {
                if bh * n * v.bpp > budget {
                    continue;
                }
                for &k in &ks {
                    let splits = target_ctas.div_ceil(bh).clamp(1, (n / 4096).max(1));
                    let b = alloc_fill(gpu, v, &fill_half, &fill_pts, &stream, n, bh, splits, k, 5)?;
                    let (q, thr) = make_queries(v, bh, &mut rng);
                    htod(b.q.ptr, &q)?;
                    for _ in 0..3 {
                        launch_ping(&f, &merge, &b, &stream, n, bh, splits, k, thr)?;
                    }
                    stream.sync()?;
                    let reps = if quick { 10 } else { 40 };
                    e0.record(&stream)?;
                    for _ in 0..reps {
                        launch_ping(&f, &merge, &b, &stream, n, bh, splits, k, thr)?;
                    }
                    e1.record(&stream)?;
                    e1.sync()?;
                    let dev_us = e1.since_ms(&e0)? as f64 * 1000.0 / reps as f64;
                    let mut hv = Vec::new();
                    for _ in 0..if quick { 10 } else { 30 } {
                        let t = Instant::now();
                        launch_ping(&f, &merge, &b, &stream, n, bh, splits, k, thr)?;
                        stream.sync()?;
                        hv.push(us_since(t));
                    }
                    let hs = stats(&hv);
                    let bytes = (bh * n * v.bpp) as f64;
                    let gbps = bytes / dev_us / 1e3;
                    let gpts = (bh * n) as f64 / dev_us / 1e3;
                    println!(
                        "{:<9} {:>8} {:>5} {:>3} {:>6} {:>10.1} {:>10.1} {:>10.1} {:>9.1} {:>8.2}",
                        v.name, n, bh, k, splits, dev_us, hs.p50, hs.p99, gbps, gpts
                    );
                    csv.row(format!(
                        "{},{n},{bh},{k},{splits},{dev_us:.2},{:.2},{:.2},{gbps:.2},{gpts:.3}",
                        v.name, hs.p50, hs.p99
                    ));
                }
            }
        }
    }
    Ok(())
}
