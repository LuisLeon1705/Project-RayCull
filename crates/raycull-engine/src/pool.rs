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
    panicked: AtomicBool,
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
        assert!(!cpus.is_empty(), "el pool necesita al menos un trabajador");
        let shared = Arc::new(Shared {
            gen: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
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
                        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job)(wid) })).is_err() {
                            sh.panicked.store(true, Ordering::Release);
                        }
                        sh.done.fetch_add(1, Ordering::AcqRel);
                    }
                })
            })
            .collect();
        Self { shared, handles, n: cpus.len() }
    }

    /// Ejecuta `f(worker_id)` en todos los trabajadores y espera a que terminen.
    /// Requiere `&mut self` para evitar carreras sobre el slot de trabajo compartido.
    pub fn run<F: Fn(usize) + Sync>(&mut self, f: &F) {
        let p: *const (dyn Fn(usize) + Sync + '_) = f;
        // Seguro: `&mut self` garantiza exclusión mutua y `run` no vuelve hasta que todos los trabajadores terminan.
        let p: *const Job = unsafe { std::mem::transmute(p) };
        self.shared.panicked.store(false, Ordering::Relaxed);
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
        unsafe { *self.shared.job.get() = None };
        assert!(!self.shared.panicked.load(Ordering::Acquire), "un trabajador del pool falló con panic");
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
    if cpu < usize::BITS as usize {
        unsafe {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
            SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
        }
    }
    #[cfg(not(windows))]
    let _ = cpu;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn pool_runs_and_recovers_from_worker_panic() {
        let mut pool = Pool::new(&[0, 1]);
        let sum = AtomicUsize::new(0);
        pool.run(&|w| {
            sum.fetch_add(w + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 3);

        // Un panic en un trabajador no debe colgar al coordinador y debe propagarse limpiamente.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(&|w| {
                if w == 1 {
                    panic!("fallo controlado en worker");
                }
            });
        }));
        assert!(r.is_err());

        // Tras propagar el panic, el pool sigue operativo para trabajos posteriores.
        let ok = AtomicUsize::new(0);
        pool.run(&|_| {
            ok.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ok.load(Ordering::Relaxed), 2);
    }
}
