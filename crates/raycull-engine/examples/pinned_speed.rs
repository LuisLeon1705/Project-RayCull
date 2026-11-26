use raycull_cuda::*;
fn bench(name: &str, p: *const u32, n: usize) {
    let mut s = 0u64;
    let t = std::time::Instant::now();
    let reps = 200;
    for _ in 0..reps {
        for i in 0..n { s = s.wrapping_add(unsafe { std::ptr::read_volatile(p.add(i)) } as u64); }
    }
    let dt = t.elapsed().as_secs_f64() / reps as f64;
    println!("{name:<28} {:8.1} µs por {} KB ({:.2} GB/s) [{s}]", dt * 1e6, n * 4 / 1024, (n * 4) as f64 / dt / 1e9);
}
fn main() -> Result<()> {
    let gpu = Gpu::new(0)?;
    let n = 4096; // 16 KB, como pedido + selección
    let heap = vec![1u32; n];
    bench("heap", heap.as_ptr(), n);
    for (name, f) in [("pinned", HOST_PORTABLE), ("pinned+mapped", HOST_PORTABLE | HOST_MAPPED), ("pinned+mapped+WC", HOST_PORTABLE | HOST_MAPPED | HOST_WC)] {
        let mut b = gpu.alloc_host(n * 4, f)?;
        b.as_mut_slice::<u32>().fill(1);
        bench(name, b.ptr as *const u32, n);
    }
    // grande (arena): 64 MB
    let big = 16 << 20;
    let mut b = gpu.alloc_host(big * 4, HOST_PORTABLE | HOST_MAPPED)?;
    b.as_mut_slice::<u32>().fill(1);
    let t = std::time::Instant::now();
    let s: u64 = b.as_slice::<u32>().iter().map(|&x| x as u64).sum();
    println!("arena mapeada 64 MB lineal: {:.2} GB/s [{s}]", (big * 4) as f64 / t.elapsed().as_secs_f64() / 1e9);
    Ok(())
}
