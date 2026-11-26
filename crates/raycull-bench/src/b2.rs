//! B2 — Latencia de ida y vuelta GPU↔CPU por PCIe.
//!
//! Variantes:
//! - `h2d_sync` / `d2h_sync`: una copia asíncrona desde/hacia memoria pinned + cuStreamSynchronize.
//! - `cycle_evsync` / `cycle_evspin`: el ciclo del motor. La GPU produce un payload (kernel), D2H,
//!   la CPU espera el evento (bloqueante o sondeando), toca los datos y devuelve una respuesta H2D
//!   que consume el siguiente kernel. Se mide el intervalo entre llegadas consecutivas a la CPU.
//! - `cycle_evspin_flush`: como `cycle_evspin` pero forzando el envío del lote WDDM tras cada encolado.
//! - `cycle_mapped`: igual pero zero-copy: el kernel lee/escribe memoria host mapeada y publica una
//!   bandera que la CPU sondea (sin memcpy ni eventos).
//! - `pingpong_persistent`: un kernel persistente acotado hace idas y vueltas con la CPU por memoria
//!   mapeada: el suelo físico (sin lanzamientos de kernel).
use crate::util::{stats, us_since, Csv};
use raycull_cuda::*;
use std::ptr::{read_volatile, write_volatile};
use std::time::Instant;

fn report(csv: &mut Csv, variant: &str, bytes: usize, v: &[f64]) {
    let s = stats(v);
    println!(
        "{variant:<22} {:>8} {:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>9.1}",
        bytes, s.p50, s.p90, s.p99, s.max, s.mean
    );
    csv.row(format!(
        "{variant},{bytes},{:.2},{:.2},{:.2},{:.2},{:.2}",
        s.p50, s.p90, s.p99, s.max, s.mean
    ));
}

pub fn run(gpu: &Gpu, quick: bool) -> Result<()> {
    println!("\n== B2 · Ida y vuelta PCIe (µs) ==");
    let misc = gpu.module(MISC_CUBIN)?;
    let touch = misc.func("touch_kernel")?;
    let mapped = misc.func("mapped_cycle")?;
    let pp = misc.func("pingpong_kernel")?;
    let stream = Stream::new()?;
    let ev = Event::new(false)?;
    // Calentamiento (~0,3 s de carga) para sacar a la GPU y al enlace PCIe de los estados de reposo.
    {
        let fill = misc.func("fill_uniform_half")?;
        let warm_buf = gpu.alloc(256 << 20)?;
        let nh = (128u64) << 20;
        let t = Instant::now();
        while t.elapsed().as_millis() < 300 {
            unsafe { launch(&fill, (2048, 1, 1), (256, 1, 1), 0, &stream, kargs![warm_buf.ptr, nh, -1.0f32, 1.0f32, 1u32])? };
            stream.sync()?;
        }
    }
    let iters = if quick { 500 } else { 3000 };
    let warm = 100;
    let mut csv = Csv::new("results/b2.csv", "variant,bytes,p50_us,p90_us,p99_us,max_us,mean_us")?;
    println!(
        "{:<22} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "variante", "bytes", "p50", "p90", "p99", "max", "media"
    );

    for &bytes in &[4096usize, 16384, 65536, 262144] {
        let n = (bytes / 4) as i32;
        let grid = ((n as u32).div_ceil(256)).min(128);
        let h_out = gpu.alloc_host(bytes, HOST_PORTABLE)?;
        let mut h_in = gpu.alloc_host(bytes, HOST_PORTABLE)?;
        h_in.as_mut_slice::<u32>().fill(1);
        let d_a = gpu.alloc(bytes)?;
        let d_b = gpu.alloc(bytes)?;
        memset_async(d_b.ptr, 0, bytes, &stream)?;

        let mut v = Vec::with_capacity(iters);
        for i in 0..iters + warm {
            let t = Instant::now();
            unsafe { htod_async(d_a.ptr, h_in.ptr, bytes, &stream)? };
            stream.sync()?;
            if i >= warm {
                v.push(us_since(t));
            }
        }
        report(&mut csv, "h2d_sync", bytes, &v);

        v.clear();
        for i in 0..iters + warm {
            let t = Instant::now();
            unsafe { dtoh_async(h_out.ptr, d_a.ptr, bytes, &stream)? };
            stream.sync()?;
            if i >= warm {
                v.push(us_since(t));
            }
        }
        report(&mut csv, "d2h_sync", bytes, &v);

        for mode in ["cycle_evsync", "cycle_evspin", "cycle_evspin_flush"] {
            let spin = mode != "cycle_evsync";
            let flush = mode == "cycle_evspin_flush";
            v.clear();
            let mut last = Instant::now();
            for i in 0..iters + warm {
                let seq = i as u32;
                unsafe {
                    launch(&touch, (grid, 1, 1), (256, 1, 1), 0, &stream, kargs![d_b.ptr, d_a.ptr, n, seq])?;
                    dtoh_async(h_out.ptr, d_a.ptr, bytes, &stream)?;
                }
                ev.record(&stream)?;
                if flush {
                    let _ = stream.query()?;
                }
                if spin {
                    while !ev.query()? {
                        std::hint::spin_loop();
                    }
                } else {
                    ev.sync()?;
                }
                let now = Instant::now();
                if i >= warm {
                    v.push((now - last).as_secs_f64() * 1e6);
                }
                last = now;
                // "Trabajo" de CPU mínimo: leer el payload y escribir la respuesta.
                let o = h_out.as_slice::<u32>();
                let x = o[0] ^ o[o.len() - 1];
                let inp = h_in.as_mut_slice::<u32>();
                let l = inp.len();
                inp[0] = x;
                inp[l - 1] = x;
                unsafe { htod_async(d_b.ptr, h_in.ptr, bytes, &stream)? };
                if flush {
                    let _ = stream.query()?; // fuerza el envío del lote WDDM ya
                }
            }
            report(&mut csv, mode, bytes, &v);
        }

        // Zero-copy: payload y respuesta en memoria host mapeada, bandera sondeada por la CPU.
        let h_pay = gpu.alloc_host(bytes, HOST_PORTABLE | HOST_MAPPED)?;
        let mut h_resp = gpu.alloc_host(bytes, HOST_PORTABLE | HOST_MAPPED)?;
        h_resp.as_mut_slice::<u32>().fill(1);
        let mut h_flag = gpu.alloc_host(64, HOST_PORTABLE | HOST_MAPPED)?;
        h_flag.as_mut_slice::<u32>().fill(0);
        let d_counter = gpu.alloc(64)?;
        memset_async(d_counter.ptr, 0, 64, &stream)?;
        stream.sync()?;
        let grid_m = ((n as u32).div_ceil(256)).min(64);
        let flag = h_flag.ptr as *const u32;
        v.clear();
        let mut last = Instant::now();
        for i in 0..iters + warm {
            let seq = (i + 1) as u32;
            unsafe {
                launch(
                    &mapped,
                    (grid_m, 1, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    kargs![h_resp.dptr, h_pay.dptr, n, h_flag.dptr, seq, d_counter.ptr],
                )?;
            }
            let _ = stream.query()?; // en WDDM fuerza el envío del lote
            let t_wait = Instant::now();
            while unsafe { read_volatile(flag) } != seq {
                std::hint::spin_loop();
                if t_wait.elapsed().as_secs() > 5 {
                    return Err("cycle_mapped: la GPU no publicó la bandera en 5 s".into());
                }
            }
            let now = Instant::now();
            if i >= warm {
                v.push((now - last).as_secs_f64() * 1e6);
            }
            last = now;
            let o = h_pay.as_slice::<u32>();
            let x = unsafe { read_volatile(&o[0]) ^ read_volatile(&o[o.len() - 1]) };
            let r = h_resp.as_mut_slice::<u32>();
            let l = r.len();
            unsafe {
                write_volatile(&mut r[0], x);
                write_volatile(&mut r[l - 1], x);
            }
        }
        stream.sync()?;
        report(&mut csv, "cycle_mapped", bytes, &v);
    }

    // Suelo físico: kernel persistente acotado (≪ 2 s para no disparar el TDR).
    let pp_iters: i32 = if quick { 5000 } else { 20000 };
    let mut h_to = gpu.alloc_host(64, HOST_PORTABLE | HOST_MAPPED)?;
    let mut h_from = gpu.alloc_host(64, HOST_PORTABLE | HOST_MAPPED)?;
    let mut h_status = gpu.alloc_host(64, HOST_PORTABLE | HOST_MAPPED)?;
    h_to.as_mut_slice::<u32>().fill(0);
    h_from.as_mut_slice::<u32>().fill(0);
    h_status.as_mut_slice::<u32>().fill(0);
    let spin_limit: u64 = 400_000;
    unsafe {
        launch(
            &pp,
            (1, 1, 1),
            (32, 1, 1),
            0,
            &stream,
            kargs![h_to.dptr, h_from.dptr, pp_iters, spin_limit, h_status.dptr],
        )?;
    }
    let _ = stream.query()?;
    let to = h_to.ptr as *const u32;
    let from = h_from.ptr as *mut u32;
    let status = h_status.ptr as *const u32;
    let mut v = Vec::with_capacity(pp_iters as usize);
    let mut last = Instant::now();
    let mut failed = false;
    'outer: for i in 1..=pp_iters as u32 {
        let t_wait = Instant::now();
        while unsafe { read_volatile(to) } != i {
            std::hint::spin_loop();
            if unsafe { read_volatile(status) } != 0 || t_wait.elapsed().as_secs() > 3 {
                failed = true;
                break 'outer;
            }
        }
        let now = Instant::now();
        if i > 200 {
            v.push((now - last).as_secs_f64() * 1e6);
        }
        last = now;
        unsafe { write_volatile(from, i) };
    }
    stream.sync()?;
    let st = unsafe { read_volatile(status) };
    if failed || st != 0xFFFF_FFFF {
        println!("pingpong_persistent: abortado (status={st:#x}); posible preempción/TDR de WDDM");
    } else {
        report(&mut csv, "pingpong_persistent", 4, &v);
    }
    Ok(())
}
