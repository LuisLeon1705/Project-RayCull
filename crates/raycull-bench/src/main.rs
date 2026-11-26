//! raycull-bench — Fase 0, Día 1: micro-benchmarks de hardware para RayCull.
//!
//! Uso: raycull-bench [b1|b2|b3|b4|b5|b6|summary|all]... [--quick] [--arena-gb=N]
//! Escribe CSV en results/ y un resumen en results/summary.md.
mod b1;
mod b2;
mod b3;
mod b4;
mod b5;
mod b6;
mod cpu_attn;
mod pool;
mod summary;
mod sys;
mod util;

use raycull_cuda::{Gpu, Result};

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn real_main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let quick = args.iter().any(|a| a == "--quick");
    let arena_gb: f64 = args
        .iter()
        .find_map(|a| a.strip_prefix("--arena-gb=").and_then(|v| v.parse().ok()))
        .unwrap_or(8.0);
    let mut what: Vec<&str> = args.iter().filter(|a| !a.starts_with("--")).map(|s| s.as_str()).collect();
    if what.is_empty() || what.contains(&"all") {
        what = vec!["b1", "b2", "b3", "b4", "b5", "b6", "summary"];
    }
    std::fs::create_dir_all("results")?;
    println!("RayCull · Fase 0 · Día 1 · benchmarks{}", if quick { " (rápido)" } else { "" });

    let needs_gpu = what.iter().any(|w| matches!(*w, "b2" | "b3" | "b5" | "b6"));
    let gpu = if needs_gpu {
        let g = Gpu::new(0)?;
        let (free, total) = g.mem_info()?;
        println!(
            "GPU: {} · {} SM · VRAM libre {:.2}/{:.2} GiB",
            g.name()?,
            g.sm_count()?,
            util::gib(free),
            util::gib(total)
        );
        Some(g)
    } else {
        None
    };

    for w in &what {
        match *w {
            "b1" => b1::run(quick)?,
            "b2" => b2::run(gpu.as_ref().unwrap(), quick)?,
            "b3" => b3::run(gpu.as_ref().unwrap(), quick)?,
            "b4" => b4::run(quick, arena_gb)?,
            "b5" => b5::run(gpu.as_ref().unwrap(), quick)?,
            "b6" => b6::run(gpu.as_ref().unwrap(), quick)?,
            "summary" => summary::run()?,
            other => return Err(format!("benchmark desconocido: {other}").into()),
        }
    }
    Ok(())
}
