//! B1 — Ancho de banda real de la DDR4 (lectura, triada STREAM y triada con stores no temporales).
use crate::sys::{cpus_for, BigBuf};
use crate::util::{stats, Csv, SyncPtr};
use raycull_cuda::Result;
use raycull_engine::pool::{chunk, Pool};
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

#[target_feature(enable = "avx2,fma")]
unsafe fn k_read(p: *const f32, s: usize, e: usize) -> f32 {
    let (mut a0, mut a1, mut a2, mut a3) =
        (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = s;
    while i + 32 <= e {
        a0 = _mm256_add_ps(a0, _mm256_load_ps(p.add(i)));
        a1 = _mm256_add_ps(a1, _mm256_load_ps(p.add(i + 8)));
        a2 = _mm256_add_ps(a2, _mm256_load_ps(p.add(i + 16)));
        a3 = _mm256_add_ps(a3, _mm256_load_ps(p.add(i + 24)));
        i += 32;
    }
    let v = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let mut t = [0f32; 8];
    _mm256_storeu_ps(t.as_mut_ptr(), v);
    t.iter().sum()
}

#[target_feature(enable = "avx2,fma")]
unsafe fn k_triad(a: *mut f32, b: *const f32, c: *const f32, s: usize, e: usize, nt: bool) {
    let k = _mm256_set1_ps(3.0);
    let mut i = s;
    if nt {
        while i + 8 <= e {
            _mm256_stream_ps(a.add(i), _mm256_fmadd_ps(_mm256_load_ps(c.add(i)), k, _mm256_load_ps(b.add(i))));
            i += 8;
        }
        _mm_sfence();
    } else {
        while i + 8 <= e {
            _mm256_store_ps(a.add(i), _mm256_fmadd_ps(_mm256_load_ps(c.add(i)), k, _mm256_load_ps(b.add(i))));
            i += 8;
        }
    }
}

pub fn run(quick: bool) -> Result<()> {
    let n: usize = if quick { 64 << 20 } else { 128 << 20 }; // floats por array (256/512 MiB)
    println!("\n== B1 · Ancho de banda DDR4 (3 arrays × {} MiB, páginas normales) ==", n * 4 >> 20);
    let a = BigBuf::normal(n * 4)?;
    let b = BigBuf::normal(n * 4)?;
    let c = BigBuf::normal(n * 4)?;
    let (pa, pb, pc) = (SyncPtr(a.ptr as *mut f32), SyncPtr(b.ptr as *mut f32), SyncPtr(c.ptr as *mut f32));
    {
        let mut pool = Pool::new(&cpus_for(16));
        pool.run(&|w| {
            let (s, e) = chunk(w, 16, n, 64);
            for i in s..e {
                unsafe {
                    *pa.get().add(i) = 0.0;
                    *pb.get().add(i) = (i % 7) as f32;
                    *pc.get().add(i) = (i % 5) as f32;
                }
            }
        });
    }
    let sink = AtomicU32::new(0);
    let mut csv = Csv::new("results/b1.csv", "kernel,threads,gbps_best,gbps_median")?;
    println!("{:<10} {:>7} {:>12} {:>12}", "kernel", "hilos", "GB/s mejor", "GB/s mediana");
    let reps = if quick { 3 } else { 7 };
    for &t in &[1usize, 2, 4, 6, 8, 16] {
        let mut pool = Pool::new(&cpus_for(t));
        for kernel in ["read", "triad", "triad_nt"] {
            let mut v = Vec::new();
            for _ in 0..reps + 1 {
                let t0 = Instant::now();
                pool.run(&|w| {
                    let (s, e) = chunk(w, t, n, 64);
                    unsafe {
                        match kernel {
                            "read" => {
                                let x = k_read(pb.get(), s, e);
                                sink.fetch_xor(x.to_bits(), Ordering::Relaxed);
                            }
                            "triad" => k_triad(pa.get(), pb.get(), pc.get(), s, e, false),
                            _ => k_triad(pa.get(), pb.get(), pc.get(), s, e, true),
                        }
                    }
                });
                v.push(t0.elapsed().as_secs_f64());
            }
            v.remove(0); // calentamiento
            // Convención STREAM: lectura = 1 array; triada = 3 arrays (sin contar write-allocate).
            let bytes = if kernel == "read" { n * 4 } else { 3 * n * 4 } as f64;
            let st = stats(&v);
            let (best, med) = (bytes / st.min / 1e9, bytes / st.p50 / 1e9);
            println!("{kernel:<10} {t:>7} {best:>12.1} {med:>12.1}");
            csv.row(format!("{kernel},{t},{best:.2},{med:.2}"));
        }
    }
    let _ = sink.load(Ordering::Relaxed);
    Ok(())
}
