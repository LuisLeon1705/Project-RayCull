//! ¿Cuánta memoria pinned + mapeada admite el driver? (el arena del 7B a 1M ocupa ~31 GB)
use raycull_cuda::*;
fn main() -> Result<()> {
    let gpu = Gpu::new(0)?;
    for gb in [8usize, 12, 16, 20, 24, 28, 32] {
        match gpu.alloc_host(gb << 30, HOST_PORTABLE | HOST_MAPPED) {
            Ok(b) => { println!("{gb} GB en una reserva: OK"); drop(b); }
            Err(e) => { println!("{gb} GB en una reserva: falla ({e})"); break; }
        }
    }
    // en trozos de 2 GB
    let mut v = Vec::new();
    for i in 0..20 {
        match gpu.alloc_host(2 << 30, HOST_PORTABLE | HOST_MAPPED) {
            Ok(b) => v.push(b),
            Err(e) => { println!("trozos de 2 GB: {} GB y falla ({e})", 2 * i); break; }
        }
    }
    if v.len() == 20 { println!("trozos de 2 GB: 40 GB OK"); }
    Ok(())
}
