use raycull_engine::kv::HotCache;
fn main() {
    let (cap, nb, k) = (2048usize, 16384usize, 819usize);
    let mut c = HotCache::new(cap, nb);
    let mut x = 1u32;
    let mut sel = vec![0u32; k];
    let t = std::time::Instant::now();
    let iters = 2000;
    for _ in 0..iters {
        let mut seen = std::collections::HashSet::new();
        let mut i = 0;
        while i < k {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            let b = x % nb as u32;
            if seen.insert(b) { sel[i] = b; i += 1; }
        }
        let _ = c.plan_step_budget(&sel, 256);
    }
    println!("con generación: {:.1} µs/plan", t.elapsed().as_secs_f64() * 1e6 / iters as f64);
    let t = std::time::Instant::now();
    for it in 0..iters {
        for v in sel.iter_mut() { *v = (*v + it as u32 * 7) % nb as u32; }
        let _ = c.plan_step_budget(&sel, 256);
    }
    println!("solo plan (aprox): {:.1} µs/plan", t.elapsed().as_secs_f64() * 1e6 / iters as f64);
}
