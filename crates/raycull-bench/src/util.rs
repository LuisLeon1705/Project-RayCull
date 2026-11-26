//! Estadísticas, CSV, RNG y punteros compartibles entre hilos.
use std::io::Write;

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    #[allow(dead_code)]
    pub n: usize,
    pub min: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
    pub mean: f64,
}

pub fn stats(v: &[f64]) -> Stats {
    assert!(!v.is_empty());
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    let pct = |p: f64| s[((p * (n - 1) as f64).round() as usize).min(n - 1)];
    Stats {
        n,
        min: s[0],
        p50: pct(0.5),
        p90: pct(0.9),
        p99: pct(0.99),
        max: s[n - 1],
        mean: s.iter().sum::<f64>() / n as f64,
    }
}

pub struct Csv(std::fs::File);
impl Csv {
    pub fn new(path: &str, header: &str) -> std::io::Result<Self> {
        let mut f = std::fs::File::create(path)?;
        writeln!(f, "{header}")?;
        Ok(Self(f))
    }
    pub fn row(&mut self, line: String) {
        let _ = writeln!(self.0, "{line}");
    }
}

/// xorshift64* — determinista y rápido.
#[derive(Clone)]
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    /// Uniforme en [-1, 1).
    #[inline]
    pub fn sym(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() >> 32) * n as u64 >> 32) as usize
    }
}

/// Puntero crudo que se puede compartir entre hilos (cada hilo escribe en regiones disjuntas).
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    /// Usar dentro de closures (captura el `SyncPtr` entero, no el campo `*mut`).
    #[inline]
    pub fn get(self) -> *mut T {
        self.0
    }
}

pub fn us_since(t: std::time::Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e6
}

pub fn gib(b: usize) -> f64 {
    b as f64 / (1u64 << 30) as f64
}
