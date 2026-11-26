//! Índice por token de las capas de memoria (kernels de `tokidx.cu`).
//!
//! Por cada token nuevo se escribe c_t = φ([k_t, k_{t-1}]) en int4 (16 dims, 8 B) + escala fp16.
//! En cada paso: puntuación por token con __dp4a, máximo por bloque de 16 y top-K exacto de bloques.
//! El selector se elige según el tamaño (medido en B6).
use raycull_cuda::{kargs, launch, DevBuf, Func, Gpu, Result, Stream, TOKIDX_CUBIN};

/// Algoritmo de selección top-K.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selector {
    /// Un CTA por consulta (4 pasadas de histograma en shared).
    SingleCta,
    /// Histogramas repartidos en varios CTAs por consulta (9 lanzamientos).
    MultiCta { ctas: u32 },
}

/// Regla medida en B6 (RTX 3070, WDDM): el reparto solo compensa con ≥ 32K bloques (≥ 512K tokens)
/// y pocas consultas (BH ≤ 24); con más consultas ya hay CTAs de sobra.
pub fn choose_selector(blocks: usize, queries: usize) -> Selector {
    if blocks >= 32 * 1024 && queries <= 24 {
        Selector::MultiCta { ctas: (blocks / 4096).clamp(1, 32) as u32 }
    } else {
        Selector::SingleCta
    }
}

pub struct IndexKernels {
    score_i4: Func,
    radix: Func,
    hist_m: Func,
    pick_m: Func,
    gather_m: Func,
}

/// Búferes de selección para `queries` consultas (BH = flujos × capas de memoria × cabezas KV).
pub struct SelectBufs {
    pub block_scores: DevBuf,
    pub idx: DevBuf,
    pub thr: DevBuf,
    pub state: DevBuf,
    pub ghist: DevBuf,
    pub max_blocks: usize,
    pub max_k: usize,
}

impl IndexKernels {
    pub fn load(gpu: &Gpu) -> Result<Self> {
        let m = gpu.module(TOKIDX_CUBIN)?;
        Ok(Self {
            score_i4: m.func("tok_scores_i4_d16_v2")?,
            radix: m.func("radix_topk")?,
            hist_m: m.func("topk_hist_multi")?,
            pick_m: m.func("topk_pick_multi")?,
            gather_m: m.func("topk_gather_multi")?,
        })
    }

    pub fn alloc(gpu: &Gpu, queries: usize, max_blocks: usize, max_k: usize, s: &Stream) -> Result<SelectBufs> {
        let b = SelectBufs {
            block_scores: gpu.alloc(queries * max_blocks * 4)?,
            idx: gpu.alloc(queries * max_k * 4)?,
            thr: gpu.alloc(queries * 4)?,
            state: gpu.alloc(queries * 32)?,
            ghist: gpu.alloc(queries * 256 * 4)?,
            max_blocks,
            max_k,
        };
        raycull_cuda::memset_async(b.state.ptr, 0, queries * 32, s)?;
        raycull_cuda::memset_async(b.ghist.ptr, 0, queries * 256 * 4, s)?;
        Ok(b)
    }

    /// Puntúa `n` tokens por consulta (códigos int4 [Q][N][8 B], escalas [Q][N] fp16, z [Q][16] f32) y
    /// deja en `b.idx` los `k` mejores bloques de 16 tokens de cada consulta.
    #[allow(clippy::too_many_arguments)]
    pub fn select(&self, s: &Stream, codes: u64, scales: u64, z: u64, n: usize, queries: usize, k: usize, b: &SelectBufs) -> Result<Selector> {
        let nb = n / 16;
        assert!(nb <= b.max_blocks && k <= b.max_k && k <= nb);
        let (n_i, nb_i, k_i) = (n as i32, nb as i32, k as i32);
        unsafe {
            launch(&self.score_i4, (nb.div_ceil(256) as u32, queries as u32, 1), (256, 1, 1), 0, s, kargs![codes, scales, z, n_i, b.block_scores.ptr])?;
        }
        let sel = choose_selector(nb, queries);
        unsafe {
            match sel {
                Selector::SingleCta => {
                    launch(&self.radix, (queries as u32, 1, 1), (512, 1, 1), 0, s, kargs![b.block_scores.ptr, nb_i, k_i, b.idx.ptr, b.thr.ptr])?
                }
                Selector::MultiCta { ctas } => {
                    for shift in [24i32, 16, 8, 0] {
                        launch(&self.hist_m, (ctas, queries as u32, 1), (512, 1, 1), 0, s, kargs![b.block_scores.ptr, nb_i, shift, b.state.ptr, b.ghist.ptr])?;
                        launch(&self.pick_m, (queries as u32, 1, 1), (32, 1, 1), 0, s, kargs![shift, k_i, b.state.ptr, b.ghist.ptr])?;
                    }
                    launch(&self.gather_m, (ctas, queries as u32, 1), (512, 1, 1), 0, s, kargs![b.block_scores.ptr, nb_i, k_i, b.state.ptr, b.idx.ptr, b.thr.ptr])?;
                }
            }
        }
        Ok(sel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_rule() {
        assert_eq!(choose_selector(8192, 6), Selector::SingleCta); // 128K, 1 flujo
        assert_eq!(choose_selector(65536, 6), Selector::MultiCta { ctas: 16 }); // 1M, 1 flujo
        assert_eq!(choose_selector(65536, 48), Selector::SingleCta); // 1M, 8 flujos
    }
}
