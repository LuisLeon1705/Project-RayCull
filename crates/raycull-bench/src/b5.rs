//! B5 — Líneas base de atención en GPU para una capa de memoria (H=8, G=4, D=128, S=64):
//! - `dense`         : atención de decode densa sobre N tokens en VRAM (flash-decoding split-K).
//! - `sparse_vram`   : la misma atención sobre K·S tokens seleccionados, con el KV en VRAM (ideal).
//! - `zerocopy_host` : la GPU lee los bloques seleccionados directamente de RAM pinned (PCIe).
//! - `memcpy_gather` : copia H2D de los bloques seleccionados (1 memcpy por bloque) + atención en VRAM.
use crate::cpu_attn::{max_rel_err, reference, Kv, QHead, D, G};
use crate::util::{gib, stats, Csv, Rng, Stats};
use raycull_cuda::*;

const H: usize = 8;
const S: usize = 64;
const TOK_BYTES: usize = H * 2 * D * 2; // 4 KiB por token y capa
const BLK_BYTES: usize = S * TOK_BYTES; // 256 KiB por bloque (todas las cabezas)
const MAXB: usize = 16;
const MAX_SPLITS: usize = 256;

struct Ctx<'a> {
    partial: Func,
    reduce: Func,
    stream: Stream,
    e0: Event,
    e1: Event,
    q: DevBuf,
    pm: DevBuf,
    pl: DevBuf,
    pacc: DevBuf,
    out: DevBuf,
    lse: DevBuf,
    _gpu: &'a Gpu,
}

impl Ctx<'_> {
    /// Encola partial + reduce. `sel` = 0 para modo denso.
    fn attn(&self, kv: u64, sel: u64, b: usize, nb: usize, flow_stride: i64, tps: usize) -> Result<()> {
        let splits = (nb * S).div_ceil(tps);
        assert!(splits <= MAX_SPLITS && b <= MAXB);
        let (h_i, s_i, nb_i, tps_i, sp_i) = (H as i32, S as i32, nb as i32, tps as i32, splits as i32);
        unsafe {
            launch(
                &self.partial,
                (splits as u32, H as u32, b as u32),
                (128, 1, 1),
                0,
                &self.stream,
                kargs![kv, self.q.ptr, sel, h_i, s_i, nb_i, flow_stride, tps_i, self.pm.ptr, self.pl.ptr, self.pacc.ptr],
            )?;
            launch(
                &self.reduce,
                ((H * G) as u32, b as u32, 1),
                (D as u32, 1, 1),
                0,
                &self.stream,
                kargs![self.pm.ptr, self.pl.ptr, self.pacc.ptr, sp_i, self.out.ptr, self.lse.ptr],
            )?;
        }
        Ok(())
    }

    /// Tiempo de dispositivo por repetición (eventos alrededor de cada una).
    fn time(&self, reps: usize, mut f: impl FnMut(usize) -> Result<()>) -> Result<Stats> {
        for r in 0..3 {
            f(r)?;
        }
        self.stream.sync()?;
        let mut v = Vec::with_capacity(reps);
        for r in 0..reps {
            self.e0.record(&self.stream)?;
            f(r)?;
            self.e1.record(&self.stream)?;
            self.e1.sync()?;
            v.push(self.e1.since_ms(&self.e0)? as f64 * 1000.0);
        }
        Ok(stats(&v))
    }
}

fn row(csv: &mut Csv, mode: &str, n: usize, b: usize, ktok: usize, st: &Stats, bytes: usize) {
    let gbps = bytes as f64 / st.p50 / 1e3;
    let per_flow = st.p50 / b as f64;
    println!(
        "{mode:<14} {n:>8} {b:>3} {ktok:>5} {:>9.1} {:>9.1} {gbps:>8.1} {per_flow:>9.1}",
        st.p50, st.p99
    );
    csv.row(format!("{mode},{n},{b},{ktok},{:.2},{:.2},{gbps:.2},{per_flow:.2}", st.p50, st.p99));
}

fn validate(cx: &Ctx, kv: &DevBuf, qh: &[f32], sel_dev: &DevBuf) -> Result<()> {
    // Densa: B=1, N=8192 (128 bloques).
    let nb = 128;
    cx.attn(kv.ptr, 0, 1, nb, nb as i64, 512)?;
    cx.stream.sync()?;
    let mut host_kv = vec![0u16; nb * BLK_BYTES / 2];
    dtoh(&mut host_kv, kv.ptr)?;
    let mut out = vec![0f32; H * G * D];
    let mut lse = vec![0f32; H * G];
    let check = |name: &str, out: &[f32], lse: &[f32], blocks: &[u32]| -> Result<()> {
        let (mut e, mut el) = (0f32, 0f32);
        for h in 0..H {
            let mut q: QHead = [[0f32; D]; G];
            for g in 0..G {
                q[g].copy_from_slice(&qh[(h * G + g) * D..(h * G + g + 1) * D]);
            }
            let (ro, rl) = reference(&q, Kv::F16(host_kv.as_ptr()), h, H, S, blocks);
            e = e.max(max_rel_err(&out[h * G * D..(h + 1) * G * D], &ro));
            el = el.max(max_rel_err(&lse[h * G..(h + 1) * G], &rl));
        }
        let ok = e < 5e-3 && el < 5e-3;
        println!("validación GPU {name}: err salida = {e:.1e}, err lse = {el:.1e} -> {}", if ok { "OK" } else { "FALLO" });
        if ok {
            Ok(())
        } else {
            Err(format!("validación de atención GPU fallida ({name})").into())
        }
    };
    dtoh(&mut out, cx.out.ptr)?;
    dtoh(&mut lse, cx.lse.ptr)?;
    let all: Vec<u32> = (0..nb as u32).collect();
    check("densa", &out, &lse, &all)?;
    // Dispersa: 32 bloques aleatorios de los 128.
    let mut rng = Rng::new(5);
    let sel: Vec<i32> = (0..32).map(|_| rng.below(nb) as i32).collect();
    htod(sel_dev.ptr, &sel)?;
    cx.attn(kv.ptr, sel_dev.ptr, 1, 32, 0, 64)?;
    cx.stream.sync()?;
    dtoh(&mut out, cx.out.ptr)?;
    dtoh(&mut lse, cx.lse.ptr)?;
    let selu: Vec<u32> = sel.iter().map(|&x| x as u32).collect();
    check("dispersa", &out, &lse, &selu)
}

pub fn run(gpu: &Gpu, quick: bool) -> Result<()> {
    println!("\n== B5 · Atención de decode en GPU (una capa de memoria; H={H}, G={G}, D={D}, S={S}) ==");
    let attn = gpu.module(ATTN_CUBIN)?;
    let misc = gpu.module(MISC_CUBIN)?;
    let fill = misc.func("fill_uniform_half")?;
    let reps = if quick { 10 } else { 40 };

    let entries = MAXB * H * G * MAX_SPLITS;
    let cx = Ctx {
        partial: attn.func("attn_partial")?,
        reduce: attn.func("attn_reduce")?,
        stream: Stream::new()?,
        e0: Event::new(true)?,
        e1: Event::new(true)?,
        q: gpu.alloc(MAXB * H * G * D * 4)?,
        pm: gpu.alloc(entries * 4)?,
        pl: gpu.alloc(entries * 4)?,
        pacc: gpu.alloc(entries * D * 4)?,
        out: gpu.alloc(MAXB * H * G * D * 4)?,
        lse: gpu.alloc(MAXB * H * G * 4)?,
        _gpu: gpu,
    };
    let mut rng = Rng::new(1);
    let sc = 1.0 / (D as f32).sqrt();
    let qh: Vec<f32> = (0..MAXB * H * G * D).map(|_| rng.sym() * sc).collect();
    htod(cx.q.ptr, &qh)?;

    let (free, total) = gpu.mem_info()?;
    let budget = ((free as f64 * 0.8) as usize).saturating_sub(512 << 20).min(5 << 30) / BLK_BYTES * BLK_BYTES;
    let max_tokens = budget / TOK_BYTES;
    println!(
        "VRAM libre {:.2} / {:.2} GiB -> arena KV en VRAM = {:.2} GiB ({} tokens de una capa)",
        gib(free),
        gib(total),
        gib(budget),
        max_tokens
    );
    let kv = gpu.alloc(budget)?;
    let nh = (budget / 2) as u64;
    unsafe { launch(&fill, (4096, 1, 1), (256, 1, 1), 0, &cx.stream, kargs![kv.ptr, nh, -1.0f32, 1.0f32, 77u32])? };
    cx.stream.sync()?;

    let ktok = 2048usize;
    let nsel = ktok / S;
    let max_reps = reps + 3;
    let sel_dev = gpu.alloc(max_reps * MAXB * nsel * 4)?;
    validate(&cx, &kv, &qh, &sel_dev)?;

    let mut csv = Csv::new("results/b5.csv", "mode,N,B,ktok,p50_us,p99_us,gbps,us_per_flow")?;
    println!(
        "{:<14} {:>8} {:>3} {:>5} {:>9} {:>9} {:>8} {:>9}",
        "modo", "N", "B", "K·S", "p50 µs", "p99 µs", "GB/s", "µs/flujo"
    );

    // --- Densa ---
    let ns: Vec<usize> = if quick { vec![8192, 32768, 131072] } else { vec![8192, 16384, 32768, 65536, 131072] };
    let bs_dense: Vec<usize> = if quick { vec![1, 8] } else { vec![1, 4, 8] };
    for &b in &bs_dense {
        for &n in &ns {
            if b * n > max_tokens {
                println!("{:<14} {n:>8} {b:>3} {:>5}  (no cabe en VRAM: {:.2} GiB)", "dense", "-", gib(b * n * TOK_BYTES));
                continue;
            }
            let nb = n / S;
            let st = cx.time(reps, |_| cx.attn(kv.ptr, 0, b, nb, nb as i64, 512))?;
            row(&mut csv, "dense", n, b, 0, &st, b * n * TOK_BYTES);
        }
    }

    let bs: Vec<usize> = if quick { vec![1, 8] } else { vec![1, 4, 8, 16] };
    let gen_sel = |rng: &mut Rng, nblocks: usize| -> Result<()> {
        let sel: Vec<i32> = (0..max_reps * MAXB * nsel).map(|_| rng.below(nblocks) as i32).collect();
        htod(sel_dev.ptr, &sel)
    };
    let sel_at = |r: usize| sel_dev.at(r * MAXB * nsel * 4);

    // --- Dispersa en VRAM (bloques elegidos de todo el arena) ---
    gen_sel(&mut rng, max_tokens / S)?;
    for &b in &bs {
        let st = cx.time(reps, |r| cx.attn(kv.ptr, sel_at(r), b, nsel, 0, 64))?;
        row(&mut csv, "sparse_vram", max_tokens, b, ktok, &st, b * nsel * BLK_BYTES);
    }
    drop(kv);

    // --- Host pinned mapeada: zero-copy y memcpy por bloque ---
    let host_bytes: usize = if quick { 1 << 30 } else { 2 << 30 };
    let host = gpu.alloc_host(host_bytes, HOST_PORTABLE | HOST_MAPPED)?;
    let host_blocks = host_bytes / BLK_BYTES;
    let nhh = (host_bytes / 2) as u64;
    unsafe { launch(&fill, (4096, 1, 1), (256, 1, 1), 0, &cx.stream, kargs![host.dptr, nhh, -1.0f32, 1.0f32, 99u32])? };
    cx.stream.sync()?;
    println!("arena host pinned+mapeado: {:.1} GiB ({} bloques)", gib(host_bytes), host_blocks);
    gen_sel(&mut rng, host_blocks)?;
    let mut sel_host = vec![0i32; max_reps * MAXB * nsel];
    dtoh(&mut sel_host, sel_dev.ptr)?;

    for &b in &bs {
        let st = cx.time(reps, |r| cx.attn(host.dptr, sel_at(r), b, nsel, 0, 64))?;
        row(&mut csv, "zerocopy_host", host_blocks * S, b, ktok, &st, b * nsel * BLK_BYTES);
    }

    let staging = gpu.alloc(MAXB * nsel * BLK_BYTES)?;
    for &b in &bs {
        let st = cx.time(reps, |r| {
            let sel = &sel_host[r * MAXB * nsel..];
            for f in 0..b {
                for k in 0..nsel {
                    let src = sel[f * nsel + k] as usize * BLK_BYTES;
                    unsafe {
                        htod_async(staging.at((f * nsel + k) * BLK_BYTES), host.ptr.add(src), BLK_BYTES, &cx.stream)?;
                    }
                }
            }
            cx.attn(staging.ptr, 0, b, nsel, nsel as i64, 64)
        })?;
        row(&mut csv, "memcpy_gather", host_blocks * S, b, ktok, &st, b * nsel * BLK_BYTES);
    }
    Ok(())
}
