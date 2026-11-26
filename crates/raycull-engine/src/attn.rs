//! Fusión de atenciones parciales (flash-decoding): la salida de cada parte se combina con su log-sum-exp.
//!
//! En una capa de memoria la consulta atiende en paralelo a: (1) sumidero + ventana local (GPU),
//! (2) bloques de la caché caliente (GPU) y (3) bloques del nivel en RAM (CPU, AVX2). Cada parte devuelve
//! (o, lse) por cabeza de consulta y aquí se fusionan sin volver a tocar el KV.

/// Una atención parcial de una cabeza: salida normalizada `o` y `lse = log Σ exp(s)`.
#[derive(Clone, Debug)]
pub struct Partial {
    pub o: Vec<f32>,
    pub lse: f32,
}

/// Fusiona parciales disjuntos: o = Σ_i exp(lse_i - L) o_i, L = log Σ_i exp(lse_i).
pub fn merge(parts: &[Partial]) -> Partial {
    let m = parts.iter().map(|p| p.lse).fold(f32::NEG_INFINITY, f32::max);
    let w: Vec<f32> = parts.iter().map(|p| (p.lse - m).exp()).collect();
    let z: f32 = w.iter().sum();
    let d = parts[0].o.len();
    let o = (0..d).map(|j| parts.iter().zip(&w).map(|(p, wi)| wi * p.o[j]).sum::<f32>() / z).collect();
    Partial { o, lse: m + z.ln() }
}

/// Atención exacta de una cabeza sobre (k, v) (referencia para pruebas).
pub fn attend(q: &[f32], keys: &[Vec<f32>], vals: &[Vec<f32>]) -> Partial {
    let s: Vec<f32> = keys.iter().map(|k| k.iter().zip(q).map(|(a, b)| a * b).sum()).collect();
    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let w: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
    let z: f32 = w.iter().sum();
    let d = vals[0].len();
    let o = (0..d).map(|j| vals.iter().zip(&w).map(|(v, wi)| wi * v[j]).sum::<f32>() / z).collect();
    Partial { o, lse: m + z.ln() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_equals_full_attention() {
        let mut x = 1u32;
        let mut r = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % 2000) as f32 / 1000.0 - 1.0
        };
        let q: Vec<f32> = (0..8).map(|_| r()).collect();
        let keys: Vec<Vec<f32>> = (0..30).map(|_| (0..8).map(|_| r()).collect()).collect();
        let vals: Vec<Vec<f32>> = (0..30).map(|_| (0..8).map(|_| r()).collect()).collect();
        let full = attend(&q, &keys, &vals);
        let parts = [
            attend(&q, &keys[..7], &vals[..7]),
            attend(&q, &keys[7..19], &vals[7..19]),
            attend(&q, &keys[19..], &vals[19..]),
        ];
        let m = merge(&parts);
        assert!((m.lse - full.lse).abs() < 1e-5);
        for (a, b) in m.o.iter().zip(&full.o) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
