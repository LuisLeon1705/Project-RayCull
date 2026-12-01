//! B4 — Atención dispersa en CPU: K bloques aleatorios de un arena de varios GB (≫ L3), fp16 e int8,
//! hilos fijados a núcleos físicos, páginas normales y (si el SO lo permite) páginas grandes.
use crate::cpu_attn::{attend, max_rel_err, reference, tile_f16_elems, tile_i8_bytes, Kv, QHead, D, G};
use crate::sys::{cpus_for, BigBuf};
use crate::util::{gib, stats, Csv, Rng, SyncPtr};
use raycull_cuda::Result;
use raycull_engine::pool::{chunk, Pool};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub const H: usize = 8;

#[derive(Clone, Copy, PartialEq)]
enum Dt {
    F16,
    I8,
}
impl Dt {
    fn name(self) -> &'static str {
        match self {
            Dt::F16 => "f16",
            Dt::I8 => "i8",
        }
    }
    fn bytes_per_token(self) -> usize {
        match self {
            Dt::F16 => H * 2 * D * 2,
            Dt::I8 => H * (2 * D + 8),
        }
    }
    fn kv(self, p: *const u8) -> Kv {
        match self {
            Dt::F16 => Kv::F16(p as *const u16),
            Dt::I8 => Kv::I8(p),
        }
    }
}

/// Rellena el arena en paralelo. f16: valores ±[0.5,1). i8: bytes cuyo reinterpretado como f32
/// (escalas) es finito y pequeño, válido para cualquier tamaño de bloque S.
fn fill(pool: &mut Pool, buf: &BigBuf, dt: Dt) {
    let p = SyncPtr(buf.ptr);
    let n = buf.bytes;
    let t = pool.n;
    pool.run(&|w| {
        let (s, e) = chunk(w, t, n, 4096);
        let mut r = Rng::new(w as u64 + 1);
        match dt {
            Dt::F16 => {
                let mut i = s;
                while i + 2 <= e {
                    let x = r.next_u64() as u16;
                    unsafe { (p.get().add(i) as *mut u16).write((x & 0x83FF) | 0x3800) };
                    i += 2;
                }
            }
            Dt::I8 => {
                for i in s..e {
                    let x = r.next_u64() as u8;
                    unsafe { *p.get().add(i) = (x & 0x83) | 0x3C };
                }
            }
        }
    });
}

fn make_q(rng: &mut Rng, n: usize) -> Vec<QHead> {
    let sc = 1.0 / (D as f32).sqrt();
    (0..n)
        .map(|_| {
            let mut q = [[0f32; D]; G];
            for row in q.iter_mut() {
                for x in row.iter_mut() {
                    *x = rng.sym() * sc;
                }
            }
            q
        })
        .collect()
}

struct Cfg {
    dt: Dt,
    s: usize,
    ktok: usize,
    b: usize,
}

/// Mide un paso (B flujos × H cabezas, K bloques cada uno). Devuelve (stats µs, bytes por paso).
fn measure(pool: &mut Pool, base: *const u8, tokens: usize, c: &Cfg, qs: &[QHead], reps: usize) -> (crate::util::Stats, usize) {
    let nsel = c.ktok / c.s;
    let nblocks = tokens / c.s;
    let warm = 3;
    let mut rng = Rng::new(42 + c.b as u64);
    let sels: Vec<Vec<u32>> =
        (0..reps + warm).map(|_| (0..c.b * nsel).map(|_| rng.below(nblocks) as u32).collect()).collect();
    let items = c.b * H;
    let mut out = vec![0f32; items * G * D];
    let mut lse = vec![0f32; items * G];
    let (po, pl) = (SyncPtr(out.as_mut_ptr()), SyncPtr(lse.as_mut_ptr()));
    let kv = c.dt.kv(base);
    let mut v = Vec::with_capacity(reps);
    for (r, sel) in sels.iter().enumerate() {
        let next = AtomicUsize::new(0);
        let t0 = Instant::now();
        pool.run(&|_w| loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= items {
                break;
            }
            let (f, h) = (i / H, i % H);
            unsafe {
                attend(&qs[f * H + h], kv, h, H, c.s, &sel[f * nsel..(f + 1) * nsel], po.get().add(i * G * D), pl.get().add(i * G));
            }
        });
        if r >= warm {
            v.push(t0.elapsed().as_secs_f64() * 1e6);
        }
    }
    std::hint::black_box(&out);
    (stats(&v), items * nsel * kv.tile_bytes(c.s))
}

fn validate(base: *const u8, tokens: usize, dt: Dt, qs: &[QHead]) -> Result<()> {
    for &s in &[16usize, 64] {
        let mut rng = Rng::new(9);
        let blocks: Vec<u32> = (0..2048 / s).map(|_| rng.below(tokens / s) as u32).collect();
        let kv = dt.kv(base);
        let h = 3;
        let mut out = vec![0f32; G * D];
        let mut lse = [0f32; G];
        unsafe { attend(&qs[h], kv, h, H, s, &blocks, out.as_mut_ptr(), lse.as_mut_ptr()) };
        let (ro, rl) = reference(&qs[h], kv, h, H, s, &blocks);
        let e = max_rel_err(&out, &ro);
        let el = max_rel_err(&lse, &rl);
        let ok = e < 2e-3 && el < 2e-3;
        println!("validación CPU {} S={s}: err salida = {e:.1e}, err lse = {el:.1e} -> {}", dt.name(), if ok { "OK" } else { "FALLO" });
        if !ok {
            return Err(format!("validación de atención CPU fallida ({}, S={s})", dt.name()).into());
        }
    }
    Ok(())
}

fn print_row(csv: &mut Csv, c: &Cfg, threads: usize, large: bool, st: &crate::util::Stats, bytes: usize) {
    let gbps = bytes as f64 / st.p50 / 1e3;
    let per_flow = st.p50 / c.b as f64;
    println!(
        "{:<4} {:>3} {:>5} {:>3} {:>5} {:>6} {:>9.1} {:>9.1} {:>8.1} {:>9.1}",
        c.dt.name(), c.s, c.ktok, c.b, threads, if large { "sí" } else { "no" }, st.p50, st.p99, gbps, per_flow
    );
    csv.row(format!(
        "{},{},{},{},{threads},{},{:.2},{:.2},{gbps:.2},{per_flow:.2}",
        c.dt.name(), c.s, c.ktok, c.b, large as u8, st.p50, st.p99
    ));
}

pub fn run(quick: bool, arena_gb: f64) -> Result<()> {
    let tokens = ((arena_gb * (1u64 << 30) as f64) as usize / Dt::F16.bytes_per_token()) / 128 * 128;
    println!(
        "\n== B4 · Atención dispersa en CPU (H={H}, G={G}, D={D}; arena = {tokens} tokens ≈ {:.1} GiB f16 / {:.1} GiB i8) ==",
        gib(tokens * Dt::F16.bytes_per_token()),
        gib(tokens * Dt::I8.bytes_per_token())
    );
    let mut rng = Rng::new(7);
    let qs = make_q(&mut rng, 16 * H);
    let reps = if quick { 10 } else { 40 };
    let mut csv = Csv::new("results/b4.csv", "dtype,S,ktok,B,threads,large_pages,p50_us,p99_us,gbps,us_per_flow")?;
    let shapes: Vec<(usize, usize)> =
        if quick { vec![(64, 2048)] } else { vec![(16, 2048), (32, 2048), (64, 2048), (64, 1024), (64, 4096)] };
    let bs: Vec<usize> = if quick { vec![1, 8] } else { vec![1, 4, 8, 16] };
    let hdr = || {
        println!(
            "{:<4} {:>3} {:>5} {:>3} {:>5} {:>6} {:>9} {:>9} {:>8} {:>9}",
            "tipo", "S", "K·S", "B", "hilos", "pág.gr", "p50 µs", "p99 µs", "GB/s", "µs/flujo"
        )
    };

    {
        let mut pool = Pool::new(&cpus_for(8));
        for dt in [Dt::F16, Dt::I8] {
            let buf = BigBuf::normal(tokens * dt.bytes_per_token())?;
            let t0 = Instant::now();
            fill(&mut pool, &buf, dt);
            println!("arena {} rellenado en {:.2} s", dt.name(), t0.elapsed().as_secs_f64());
            validate(buf.ptr, tokens, dt, &qs)?;
            hdr();
            for &(s, ktok) in &shapes {
                for &b in &bs {
                    let c = Cfg { dt, s, ktok, b };
                    let (st, bytes) = measure(&mut pool, buf.ptr, tokens, &c, &qs, reps);
                    print_row(&mut csv, &c, 8, false, &st, bytes);
                }
            }
        }
    }

    // Escalado con hilos (f16, S=64, K·S=2048, B=8).
    println!("-- escalado con hilos (f16, S=64, K·S=2048, B=8) --");
    let buf = BigBuf::normal(tokens * Dt::F16.bytes_per_token())?;
    {
        let mut pool = Pool::new(&cpus_for(16));
        fill(&mut pool, &buf, Dt::F16);
    }
    hdr();
    let threads_list: &[usize] = if quick { &[4, 8, 16] } else { &[1, 2, 4, 6, 8, 16] };
    for &t in threads_list {
        let mut pool = Pool::new(&cpus_for(t));
        let c = Cfg { dt: Dt::F16, s: 64, ktok: 2048, b: 8 };
        let (st, bytes) = measure(&mut pool, buf.ptr, tokens, &c, &qs, reps);
        print_row(&mut csv, &c, t, false, &st, bytes);
    }
    drop(buf);

    // Páginas grandes (2 MB), si la cuenta tiene SeLockMemoryPrivilege.
    println!("-- páginas grandes (f16, S=64, K·S=2048) --");
    match BigBuf::large(tokens * Dt::F16.bytes_per_token()) {
        Ok(buf) => {
            let mut pool = Pool::new(&cpus_for(8));
            fill(&mut pool, &buf, Dt::F16);
            hdr();
            for &b in &bs {
                let c = Cfg { dt: Dt::F16, s: 64, ktok: 2048, b };
                let (st, bytes) = measure(&mut pool, buf.ptr, tokens, &c, &qs, reps);
                print_row(&mut csv, &c, 8, true, &st, bytes);
            }
        }
        Err(e) => println!("páginas grandes no disponibles: {e}"),
    }
    let _ = tile_f16_elems(64) + tile_i8_bytes(64);
    Ok(())
}
