//! Comprueba que el codificador de la GPU (arena_put vía tier_migrate) y el decodificador de la CPU coinciden.
use raycull_cuda::*;
use raycull_engine::tier::{tile_bytes, tq_unrotate, TQ_LEVELS};
fn main() -> Result<()> {
    let gpu = Gpu::new(0)?;
    let (d, nkv, n) = (64usize, 2usize, 32usize);
    let m = gpu.module(MODEL_CUBIN)?;
    let f = m.func("tier_migrate")?;
    // K/V [NKV][Nmax][D] bf16 con valores conocidos
    let mut kv = vec![half::bf16::ZERO; nkv * n * d];
    for (i, x) in kv.iter_mut().enumerate() { *x = half::bf16::from_f32(((i * 37 % 101) as f32 / 50.0 - 1.0) * if i % 7 == 0 { 3.0 } else { 1.0 }); }
    let ck = gpu.alloc(kv.len() * 2)?; htod(ck.ptr, &kv)?;
    let ring = gpu.alloc(nkv * 4160 * d * 2)?;
    let tile = tile_bytes(d);
    let nu = 2usize;
    let mut arena = gpu.alloc_host(2 * nu * tile, HOST_PORTABLE | HOST_MAPPED)?;
    arena.as_mut_slice::<u8>().fill(0);
    let s = Stream::new()?;
    let (nmax_i, n_i, ld_i, sink_i, ring_i, nu_i, u0) = (n as i32, n as i32, 4160i32, 64i32, 4096i32, nu as i32, 0i32);
    unsafe { launch(&f, (n as u32, (2 * nkv) as u32, 1), (d as u32, 1, 1), 0, &s, kargs![ck.ptr, ck.ptr, nmax_i, n_i, ring.ptr, ring.ptr, ld_i, sink_i, ring_i, arena.dptr, nu_i, u0])?; }
    s.sync()?;
    let a = arena.as_slice::<u8>();
    let qb3 = 3 * d / 8;
    let mut worst = 0f32;
    for p in 0..n { for hv in 0..nkv { for isv in 0..2 {
        let t = &a[((p / 16) * nu + hv) * tile..];
        let tt = p % 16;
        let off = if isv == 0 { tt * d } else { 16 * d + tt * qb3 };
        let so = 16 * d + 16 * qb3 + 2 * (isv * 16 + tt);
        let sc = half::f16::from_le_bytes([t[so], t[so + 1]]).to_f32();
        let mut y: Vec<f32> = (0..d).map(|i| { if isv == 0 { return (t[off + i] as i8) as f32 * sc; } let g = i / 8; let w = u32::from_le_bytes([t[off + 3*g], t[off + 3*g + 1], t[off + 3*g + 2], 0]); TQ_LEVELS[((w >> (3 * (i % 8))) & 7) as usize] * sc }).collect();
        tq_unrotate(hv, &mut y);
        let orig: Vec<f32> = (0..d).map(|i| kv[(hv * n + p) * d + i].to_f32()).collect();
        let e = (orig.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / orig.iter().map(|a| a * a).sum::<f32>()).sqrt();
        worst = worst.max(e);
        if p == 0 && hv == 0 { println!("isv={isv} sc={sc} orig[0..4]={:?} dec[0..4]={:?} err={e:.3}", &orig[..4], &y[..4]); }
    }}}
    println!("peor error relativo de reconstrucción: {worst:.3}");
    Ok(())
}
