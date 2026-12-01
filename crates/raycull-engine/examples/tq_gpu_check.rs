//! Comprueba que el codificador de la GPU (tesela v4: V con tier_migrate, K con kgroup_put) y el decodificador de la
//! CPU coinciden: reconstruye K y V del arena y mide el error relativo frente a los valores originales.
use raycull_cuda::*;
use raycull_engine::tier::{kst_bytes, tile_bytes, tq_unrotate, KGRP, TQ_LEVELS};
fn main() -> Result<()> {
    let gpu = Gpu::new(0)?;
    let (d, nkv, n) = (64usize, 2usize, 2 * KGRP);
    let m = gpu.module(MODEL_CUBIN)?;
    let (fm, fk) = (m.func("tier_migrate")?, m.func("kgroup_put")?);
    // K/V [NKV][Nmax][D] bf16 con valores conocidos (canales de magnitud muy distinta y desplazados, como en Qwen)
    let mut kv = vec![half::bf16::ZERO; nkv * n * d];
    for (i, x) in kv.iter_mut().enumerate() {
        let c = i % d;
        *x = half::bf16::from_f32(((i * 37 % 101) as f32 / 50.0 - 1.0) * if c % 7 == 0 { 3.0 } else { 1.0 } + if c % 13 == 0 { 20.0 } else { 0.0 });
    }
    let ck = gpu.alloc(kv.len() * 2)?;
    htod(ck.ptr, &kv)?;
    let ring = gpu.alloc(nkv * 4160 * d * 2)?;
    let (tile, kst) = (tile_bytes(d), kst_bytes(d));
    let nu = nkv;
    let mut arena = gpu.alloc_host((n / 16) * nu * tile, HOST_PORTABLE | HOST_MAPPED)?;
    arena.as_mut_slice::<u8>().fill(0);
    let mut stats = gpu.alloc_host((n / KGRP) * nu * kst, HOST_PORTABLE | HOST_MAPPED)?;
    stats.as_mut_slice::<u8>().fill(0);
    let s = Stream::new()?;
    let (nmax_i, n_i, ld_i, sink_i, ring_i, nu_i, z) = (n as i32, n as i32, 4160i32, 64i32, 4096i32, nu as i32, 0i32);
    unsafe {
        launch(&fm, (n as u32, (2 * nkv) as u32, 1), (d as u32, 1, 1), 0, &s,
            kargs![ck.ptr, ck.ptr, nmax_i, n_i, ring.ptr, ring.ptr, ld_i, sink_i, ring_i, arena.dptr, nu_i, z])?;
        launch(&fk, ((n / KGRP) as u32, nkv as u32, 1), (d as u32, 1, 1), 0, &s,
            kargs![ck.ptr, nmax_i, sink_i, z, z, 0u64, arena.dptr, nu_i, z, z, stats.dptr, z, 0u64, z, z])?;
    }
    s.sync()?;
    let (a, st) = (arena.as_slice::<u8>(), stats.as_slice::<u8>());
    let (kb4, qb3) = (d / 2, 3 * d / 8);
    let f16 = |b: &[u8], i: usize| half::f16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32();
    let mut worst = [0f32; 2];
    for p in 0..n {
        for hv in 0..nkv {
            let t = &a[((p / 16) * nu + hv) * tile..];
            let tt = p % 16;
            let ks = &st[((p / KGRP) * nu + hv) * kst..];
            for isv in 0..2 {
                let y: Vec<f32> = if isv == 0 {
                    (0..d).map(|c| f16(ks, c) + ((t[tt * kb4 + c / 2] >> (4 * (c & 1))) & 15) as f32 * f16(ks, d + c)).collect()
                } else {
                    let off = 16 * kb4 + tt * qb3;
                    let sc = f16(&t[16 * kb4 + 16 * qb3..], tt);
                    let mut y: Vec<f32> = (0..d)
                        .map(|i| {
                            let g = i / 8;
                            let w = u32::from_le_bytes([t[off + 3 * g], t[off + 3 * g + 1], t[off + 3 * g + 2], 0]);
                            TQ_LEVELS[((w >> (3 * (i % 8))) & 7) as usize] * sc
                        })
                        .collect();
                    tq_unrotate(hv, &mut y);
                    y
                };
                let orig: Vec<f32> = (0..d).map(|i| kv[(hv * n + p) * d + i].to_f32()).collect();
                let e = (orig.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / orig.iter().map(|a| a * a).sum::<f32>()).sqrt();
                worst[isv] = worst[isv].max(e);
                if p == 0 && hv == 0 {
                    println!("{} orig[0..4]={:?} dec[0..4]={:?} err={e:.3}", if isv == 0 { "K" } else { "V" }, &orig[..4], &y[..4]);
                }
            }
        }
    }
    println!("peor error relativo de reconstrucción: K {:.3} · V {:.3}", worst[0], worst[1]);
    Ok(())
}
