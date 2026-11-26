//! Atención dispersa de decode en CPU (AVX2 + FMA + F16C), estilo flash-decoding por bloque.
//!
//! Disposición del KV (igual que en GPU), por tesela (bloque, cabeza KV):
//! - f16: K[S][D] u16, V[S][D] u16                       -> 2·S·D halves
//! - i8 : K[S][D] i8, V[S][D] i8, escK[S] f32, escV[S] f32 -> 2·S·D + 8·S bytes
//! Tesela global = bloque · H + cabeza.
use std::arch::x86_64::*;

pub const D: usize = 128;
pub const G: usize = 4;
pub const SMAX: usize = 128;

/// Las G consultas (GQA) de una cabeza KV, ya escaladas por 1/sqrt(D).
pub type QHead = [[f32; D]; G];

pub fn tile_f16_elems(s: usize) -> usize {
    2 * s * D
}
pub fn tile_i8_bytes(s: usize) -> usize {
    2 * s * D + 8 * s
}

#[derive(Clone, Copy)]
pub enum Kv {
    F16(*const u16),
    I8(*const u8),
}
unsafe impl Send for Kv {}
unsafe impl Sync for Kv {}

impl Kv {
    pub fn tile_bytes(&self, s: usize) -> usize {
        match self {
            Kv::F16(_) => tile_f16_elems(s) * 2,
            Kv::I8(_) => tile_i8_bytes(s),
        }
    }
}

#[repr(C, align(32))]
struct State {
    acc: [[f32; D]; G],
    m: [f32; G],
    l: [f32; G],
}

#[repr(C, align(32))]
struct Scores([[f32; SMAX]; G]);

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

/// exp(x) vectorial (Cephes, error relativo ~1e-7).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp256(x: __m256) -> __m256 {
    let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0)), _mm256_set1_ps(-87.0));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
    ));
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
    let mut p = _mm256_set1_ps(1.987_569_1e-4);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.398_199_9e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_452e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_579_6e-2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_5e-1));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.000_000_1e-1));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0)));
    let e = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)));
    _mm256_mul_ps(p, _mm256_castsi256_ps(e))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ld_f16(p: *const u16) -> __m256 {
    _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn ld_i8(p: *const i8) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)))
}

/// sc[g][t] = q_g · k_t   (2 acumuladores por cabeza → 8 cadenas FMA independientes)
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn scores<const I8: bool>(q: &QHead, k: *const u8, ks: *const f32, s: usize, sc: &mut Scores) {
    for t in 0..s {
        let mut a = [_mm256_setzero_ps(); 2 * G];
        let mut c = 0;
        while c < D {
            let (k0, k1) = if I8 {
                let row = (k as *const i8).add(t * D);
                (ld_i8(row.add(c)), ld_i8(row.add(c + 8)))
            } else {
                let row = (k as *const u16).add(t * D);
                (ld_f16(row.add(c)), ld_f16(row.add(c + 8)))
            };
            for g in 0..G {
                a[2 * g] = _mm256_fmadd_ps(_mm256_loadu_ps(q[g].as_ptr().add(c)), k0, a[2 * g]);
                a[2 * g + 1] = _mm256_fmadd_ps(_mm256_loadu_ps(q[g].as_ptr().add(c + 8)), k1, a[2 * g + 1]);
            }
            c += 16;
        }
        let scale = if I8 { ks.add(t).read_unaligned() } else { 1.0 };
        for g in 0..G {
            sc.0[g][t] = hsum(_mm256_add_ps(a[2 * g], a[2 * g + 1])) * scale;
        }
    }
}

/// Actualización online-softmax del bloque: sc pasa a contener p = exp(s - m_nuevo).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_update(st: &mut State, sc: &mut Scores, s: usize) {
    for g in 0..G {
        let row = &mut sc.0[g];
        let mut mb = f32::NEG_INFINITY;
        for &x in &row[..s] {
            mb = mb.max(x);
        }
        let mn = st.m[g].max(mb);
        let corr = (st.m[g] - mn).exp();
        if corr != 1.0 {
            let cv = _mm256_set1_ps(corr);
            for d in (0..D).step_by(8) {
                let p = st.acc[g].as_mut_ptr().add(d);
                _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), cv));
            }
        }
        let mv = _mm256_set1_ps(mn);
        let mut lsum = _mm256_setzero_ps();
        let mut t = 0;
        while t < s {
            let p = exp256(_mm256_sub_ps(_mm256_loadu_ps(row.as_ptr().add(t)), mv));
            _mm256_storeu_ps(row.as_mut_ptr().add(t), p);
            lsum = _mm256_add_ps(lsum, p);
            t += 8;
        }
        st.l[g] = st.l[g] * corr + hsum(lsum);
        st.m[g] = mn;
    }
}

/// acc[g] += Σ_t p[g][t] · v_t   (fragmento de 8 dims fuera, tokens dentro: acc en registros)
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn accum_v<const I8: bool>(st: &mut State, p: &Scores, v: *const u8, s: usize) {
    let mut c = 0;
    while c < D {
        let mut a = [_mm256_setzero_ps(); G];
        for g in 0..G {
            a[g] = _mm256_loadu_ps(st.acc[g].as_ptr().add(c));
        }
        for t in 0..s {
            let vv = if I8 {
                ld_i8((v as *const i8).add(t * D + c))
            } else {
                ld_f16((v as *const u16).add(t * D + c))
            };
            for g in 0..G {
                a[g] = _mm256_fmadd_ps(_mm256_set1_ps(p.0[g][t]), vv, a[g]);
            }
        }
        for g in 0..G {
            _mm256_storeu_ps(st.acc[g].as_mut_ptr().add(c), a[g]);
        }
        c += 8;
    }
}

/// Atención de las G consultas de la cabeza `h` sobre los bloques `blocks`.
/// Escribe `out[G*D]` (salida normalizada) y `lse[G]` (para fusionar con la atención local de la GPU).
///
/// # Safety
/// `kv` debe cubrir todas las teselas referenciadas; `out`/`lse` deben ser escribibles.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn attend(q: &QHead, kv: Kv, h: usize, hkv: usize, s: usize, blocks: &[u32], out: *mut f32, lse: *mut f32) {
    debug_assert!(s % 8 == 0 && s <= SMAX);
    let mut st = State { acc: [[0.0; D]; G], m: [f32::NEG_INFINITY; G], l: [0.0; G] };
    let mut sc = Scores([[0.0; SMAX]; G]);
    for &b in blocks {
        let tile = b as usize * hkv + h;
        match kv {
            Kv::F16(base) => {
                let k = base.add(tile * tile_f16_elems(s)) as *const u8;
                let v = (k as *const u16).add(s * D) as *const u8;
                scores::<false>(q, k, std::ptr::null(), s, &mut sc);
                softmax_update(&mut st, &mut sc, s);
                accum_v::<false>(&mut st, &sc, v, s);
            }
            Kv::I8(base) => {
                let tb = base.add(tile * tile_i8_bytes(s));
                let v = tb.add(s * D);
                let ks = tb.add(2 * s * D) as *const f32;
                let vs = ks.add(s);
                scores::<true>(q, tb, ks, s, &mut sc);
                softmax_update(&mut st, &mut sc, s);
                for g in 0..G {
                    for t in 0..s {
                        sc.0[g][t] *= vs.add(t).read_unaligned();
                    }
                }
                accum_v::<true>(&mut st, &sc, v, s);
            }
        }
    }
    for g in 0..G {
        let inv = 1.0 / st.l[g];
        for d in 0..D {
            *out.add(g * D + d) = st.acc[g][d] * inv;
        }
        *lse.add(g) = st.m[g] + st.l[g].ln();
    }
}

/// Referencia escalar en f64 (para validar AVX2 y los kernels de GPU).
pub fn reference(q: &QHead, kv: Kv, h: usize, hkv: usize, s: usize, blocks: &[u32]) -> (Vec<f32>, [f32; G]) {
    let mut out = vec![0f32; G * D];
    let mut lse = [0f32; G];
    for g in 0..G {
        let mut sc: Vec<f64> = Vec::new();
        let mut vals: Vec<Vec<f64>> = Vec::new();
        for &b in blocks {
            let tile = b as usize * hkv + h;
            for t in 0..s {
                let (kx, vx): (Vec<f64>, Vec<f64>) = unsafe {
                    match kv {
                        Kv::F16(base) => {
                            let k = base.add(tile * tile_f16_elems(s) + t * D);
                            let v = base.add(tile * tile_f16_elems(s) + s * D + t * D);
                            (
                                (0..D).map(|d| half::f16::from_bits(*k.add(d)).to_f64()).collect(),
                                (0..D).map(|d| half::f16::from_bits(*v.add(d)).to_f64()).collect(),
                            )
                        }
                        Kv::I8(base) => {
                            let tb = base.add(tile * tile_i8_bytes(s));
                            let ks = (tb.add(2 * s * D) as *const f32).add(t).read_unaligned() as f64;
                            let vs = (tb.add(2 * s * D) as *const f32).add(s + t).read_unaligned() as f64;
                            let k = tb.add(t * D) as *const i8;
                            let v = tb.add(s * D + t * D) as *const i8;
                            (
                                (0..D).map(|d| *k.add(d) as f64 * ks).collect(),
                                (0..D).map(|d| *v.add(d) as f64 * vs).collect(),
                            )
                        }
                    }
                };
                sc.push((0..D).map(|d| q[g][d] as f64 * kx[d]).sum());
                vals.push(vx);
            }
        }
        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
        let l: f64 = w.iter().sum();
        for d in 0..D {
            out[g * D + d] = (w.iter().zip(&vals).map(|(wi, v)| wi * v[d]).sum::<f64>() / l) as f32;
        }
        lse[g] = (m + l.ln()) as f32;
    }
    (out, lse)
}

/// Error relativo máximo (normalizado por el máximo |ref|).
pub fn max_rel_err(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(1e-6f32, |m, x| m.max(x.abs()));
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}
