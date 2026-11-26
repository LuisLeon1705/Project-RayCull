//! Pool de hilos fijados a núcleos con despacho por espera activa (latencia de despacho ~µs, sin
//! condvars). Pensado para pasos de decode de ~0,1–10 ms.
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

type Job = dyn Fn(usize) + Sync;

struct Shared {
    gen: AtomicU64,
    done: AtomicUsize,
    stop: AtomicBool,
    job: UnsafeCell<Option<*const Job>>,
}
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    pub n: usize,
}

impl Pool {
    /// Un trabajador por procesador lógico de `cpus` (el índice de trabajador es la posición).
    pub fn new(cpus: &[usize]) -> Self {
        let shared = Arc::new(Shared {
            gen: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            job: UnsafeCell::new(None),
        });
        let handles = cpus
            .iter()
            .enumerate()
            .map(|(wid, &cpu)| {
                let sh = shared.clone();
                std::thread::spawn(move || {
                    pin_current_thread(cpu);
                    let mut seen = 0u64;
                    loop {
                        let mut spins = 0u32;
                        loop {
                            let g = sh.gen.load(Ordering::Acquire);
                            if g != seen {
                                seen = g;
                                break;
                            }
                            if sh.stop.load(Ordering::Relaxed) {
                                return;
                            }
                            spins = spins.saturating_add(1);
                            if spins < (1 << 16) {
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                            }
                        }
                        let job = unsafe { (*sh.job.get()).unwrap() };
                        unsafe { (*job)(wid) };
                        sh.done.fetch_add(1, Ordering::AcqRel);
                    }
                })
            })
            .collect();
        Self { shared, handles, n: cpus.len() }
    }

    /// Ejecuta `f(worker_id)` en todos los trabajadores y espera a que terminen.
    pub fn run<F: Fn(usize) + Sync>(&self, f: &F) {
        let p: *const (dyn Fn(usize) + Sync + '_) = f;
        // Seguro: `run` no vuelve hasta que todos los trabajadores han terminado con `f`.
        let p: *const Job = unsafe { std::mem::transmute(p) };
        unsafe { *self.shared.job.get() = Some(p) };
        self.shared.done.store(0, Ordering::Release);
        self.shared.gen.fetch_add(1, Ordering::AcqRel);
        // Con más de 8 trabajadores (SMT completo) el hilo principal no tiene núcleo propio: cede.
        let spin_limit: u32 = if self.n > 8 { 0 } else { 1 << 20 };
        let mut spins = 0u32;
        while self.shared.done.load(Ordering::Acquire) < self.n {
            spins = spins.saturating_add(1);
            if spins < spin_limit {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Reparto estático [s, e) de `n` elementos entre `t` trabajadores, alineado a `align`.
pub fn chunk(w: usize, t: usize, n: usize, align: usize) -> (usize, usize) {
    let per = (n / t) / align * align;
    let s = w * per;
    let e = if w == t - 1 { n } else { s + per };
    (s, e)
}

/// Fija el hilo actual a un procesador lógico.
pub fn pin_current_thread(cpu: usize) {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
        SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
    }
    #[cfg(not(windows))]
    let _ = cpu;
}
