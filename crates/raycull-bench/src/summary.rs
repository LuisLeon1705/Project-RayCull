//! Resumen: combina B1–B5 (desde results/*.csv) y calcula el punto de cruce N* entre la atención
//! densa en GPU y el camino RayCull (ping GPU + ida y vuelta PCIe + atención dispersa en CPU).
use raycull_cuda::Result;
use std::collections::HashMap;
use std::fmt::Write as _;

type Row = HashMap<String, String>;

fn read(path: &str) -> Vec<Row> {
    let Ok(txt) = std::fs::read_to_string(path) else { return Vec::new() };
    let mut lines = txt.lines();
    let Some(hdr) = lines.next() else { return Vec::new() };
    let keys: Vec<&str> = hdr.split(',').collect();
    lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| keys.iter().map(|k| k.to_string()).zip(l.split(',').map(|v| v.to_string())).collect())
        .collect()
}

fn num(r: &Row, k: &str) -> f64 {
    r.get(k).and_then(|v| v.parse().ok()).unwrap_or(f64::NAN)
}

fn find<'a>(rows: &'a [Row], conds: &[(&str, &str)]) -> Option<&'a Row> {
    rows.iter().find(|r| conds.iter().all(|(k, v)| r.get(*k).map(|x| x == v).unwrap_or(false)))
}

/// Mínimos cuadrados y = a + b·x.
fn fit(pts: &[(f64, f64)]) -> Option<(f64, f64)> {
    if pts.len() < 2 {
        return None;
    }
    let n = pts.len() as f64;
    let (sx, sy) = pts.iter().fold((0.0, 0.0), |(a, b), (x, y)| (a + x, b + y));
    let (mx, my) = (sx / n, sy / n);
    let sxx: f64 = pts.iter().map(|(x, _)| (x - mx) * (x - mx)).sum();
    let sxy: f64 = pts.iter().map(|(x, y)| (x - mx) * (y - my)).sum();
    let b = sxy / sxx;
    Some((my - b * mx, b))
}

pub fn run() -> Result<()> {
    let (b1, b2, b3, b4, b5) = (
        read("results/b1.csv"),
        read("results/b2.csv"),
        read("results/b3.csv"),
        read("results/b4.csv"),
        read("results/b5.csv"),
    );
    let mut md = String::new();
    macro_rules! out {
        ($($t:tt)*) => {{ let s = format!($($t)*); println!("{s}"); let _ = writeln!(md, "{s}"); }};
    }
    out!("\n== RESUMEN (RTX 3070 + Ryzen 7 5800X; una capa de memoria, H=8, G=4, D=128, S=64, K·S=2048) ==");

    if !b1.is_empty() {
        let best = |k: &str| b1.iter().filter(|r| r["kernel"] == k).map(|r| num(r, "gbps_best")).fold(0.0, f64::max);
        out!("DDR4: lectura {:.1} GB/s · triada {:.1} GB/s · triada NT {:.1} GB/s (máximos)", best("read"), best("triad"), best("triad_nt"));
    }
    out!("Ida y vuelta GPU→CPU→GPU con 16 KiB (p50 / p99 µs):");
    for v in ["cycle_evsync", "cycle_evspin", "cycle_evspin_flush", "cycle_mapped"] {
        if let Some(r) = find(&b2, &[("variant", v), ("bytes", "16384")]) {
            out!("  {v:<20} {:>7.1} / {:>7.1}", num(r, "p50_us"), num(r, "p99_us"));
        }
    }
    // Ida y vuelta del diseño recomendado (zero-copy mapeado) con payload ≈ 16 KiB por flujo
    // (q de 32 cabezas × 128 × f32 a la ida; o + lse a la vuelta), redondeado al tamaño medido.
    let rt_for = |b: usize| -> (f64, f64, usize) {
        let want = b * 16384;
        let mut best: Option<(usize, f64, f64)> = None;
        for r in b2.iter().filter(|r| r["variant"] == "cycle_mapped") {
            let by = num(r, "bytes") as usize;
            if by >= want && best.map(|x| by < x.0).unwrap_or(true) {
                best = Some((by, num(r, "p50_us"), num(r, "p99_us")));
            }
        }
        best.map(|x| (x.1, x.2, x.0)).unwrap_or((f64::NAN, f64::NAN, 0))
    };
    if let Some(r) = find(&b2, &[("variant", "pingpong_persistent")]) {
        out!("  suelo (kernel persistente): p50 {:.1} µs · p99 {:.1} µs", num(r, "p50_us"), num(r, "p99_us"));
    }

    // Ping: cápsula 3D, K=32; BH = 8·B (cota superior en la rejilla medida), puntos = N/S.
    let ping_us = |b: usize, n_ctx: usize| -> f64 {
        let pts = (n_ctx / 64).max(1);
        let mut best: Option<(usize, usize, f64)> = None;
        for r in b3.iter().filter(|r| r["variant"] == "capsule3" && r["K"] == "32") {
            let (n, bh) = (num(r, "N") as usize, num(r, "BH") as usize);
            if n >= pts && bh >= 8 * b {
                let cand = (n, bh, num(r, "dev_us"));
                if best.map(|x| (cand.0, cand.1) < (x.0, x.1)).unwrap_or(true) {
                    best = Some(cand);
                }
            }
        }
        best.map(|x| x.2).unwrap_or(f64::NAN)
    };
    let cpu = |dt: &str, b: usize| {
        find(&b4, &[("dtype", dt), ("S", "64"), ("ktok", "2048"), ("B", &b.to_string()), ("threads", "8"), ("large_pages", "0")])
            .map(|r| num(r, "p50_us"))
            .unwrap_or(f64::NAN)
    };
    let mode = |m: &str, b: usize| find(&b5, &[("mode", m), ("B", &b.to_string())]).map(|r| num(r, "p50_us")).unwrap_or(f64::NAN);
    let vram_tokens = find(&b5, &[("mode", "sparse_vram")]).map(|r| num(r, "N") as usize).unwrap_or(0);

    for b in [1usize, 4, 8] {
        let pts: Vec<(f64, f64)> = b5
            .iter()
            .filter(|r| r["mode"] == "dense" && r["B"] == b.to_string())
            .map(|r| (num(r, "N"), num(r, "p50_us")))
            .collect();
        let Some((a, slope)) = fit(&pts) else { continue };
        let nmax_meas = pts.iter().map(|p| p.0).fold(0.0, f64::max) as usize;
        let (c16, c8) = (cpu("f16", b), cpu("i8", b));
        let (zc, sv, mg) = (mode("zerocopy_host", b), mode("sparse_vram", b), mode("memcpy_gather", b));
        let (rt_p50, rt_p99, rt_bytes) = rt_for(b);
        out!("\n-- B = {b} flujo(s) por paso · densa ≈ {a:.1} µs + {:.3} µs/Ktok (ajuste lineal) --", slope * 1000.0);
        out!("   ida y vuelta zero-copy ({} KiB): p50 {rt_p50:.1} µs · p99 {rt_p99:.1} µs", rt_bytes / 1024);
        out!("   atención K·S=2048 por paso → CPU f16 {c16:.0} µs · CPU i8 {c8:.0} µs · GPU zero-copy {zc:.0} µs · GPU memcpy {mg:.0} µs · GPU VRAM dispersa {sv:.0} µs");
        out!(
            "{:>8} {:>11} {:>8} {:>13} {:>13} {:>14} {:>14}",
            "N", "densa GPU", "ping", "RC CPU f16", "RC CPU i8", "RC GPU 0-copy", "RC VRAM disp."
        );
        for &n in &[8192usize, 16384, 32768, 65536, 131072, 262144, 524288, 1048576] {
            let dense = a + slope * n as f64;
            let tag = if b * n > vram_tokens {
                " (no cabe)"
            } else if n > nmax_meas {
                " (extrap.)"
            } else {
                ""
            };
            let p = ping_us(b, n);
            out!(
                "{n:>8} {:>8.0}{tag:<3} {p:>8.1} {:>13.0} {:>13.0} {:>14.0} {:>14.0}",
                dense,
                p + rt_p50 + c16,
                p + rt_p50 + c8,
                p + zc,
                p + sv
            );
        }
        // N*: primer N con densa > camino CPU (resuelto con el ping evaluado en ese N).
        for (name, extra) in [("CPU f16", c16), ("CPU i8", c8), ("GPU zero-copy", zc - rt_p50)] {
            let mut n = 4096f64;
            for _ in 0..8 {
                let t = ping_us(b, n as usize) + rt_p50 + extra;
                n = ((t - a) / slope).max(1024.0);
            }
            let flag = if (n as usize) * b > vram_tokens { " — por encima del límite de VRAM para densa" } else { "" };
            out!("   N* (densa = RayCull {name}) ≈ {:.0}K tokens{flag}", n / 1024.0);
        }
    }
    std::fs::write("results/summary.md", md)?;
    println!("\n(resumen guardado en results/summary.md)");
    Ok(())
}
