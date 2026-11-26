//! Planificador de memoria y estimación de bytes leídos por paso de decode.
//!
//! Convierte (modelo, política por capa, contexto, flujos) en un presupuesto de VRAM y RAM y en una cota
//! de tokens/s por ancho de banda (decode limitado por memoria). Las cifras de hardware vienen de B1–B6.
use crate::config::{EngineConfig, LayerPolicy, ModelConfig};

/// Constantes medidas en la RTX 3070 + Ryzen 7 5800X (Fase 0).
pub mod hw {
    /// Ancho de banda efectivo de la VRAM en decode (B5: ~400 GB/s denso).
    pub const VRAM_GBPS: f64 = 400.0;
    /// Lectura del índice por token int4 con dp4a (B6: ~350 GB/s).
    pub const INDEX_GBPS: f64 = 350.0;
    /// Atención dispersa en VRAM sobre bloques elegidos (B5: ~300 GB/s).
    pub const SPARSE_GBPS: f64 = 300.0;
    /// Selección top-K por consulta y capa (B6: ~25–40 µs hasta 256K, repartido entre consultas).
    pub const SELECT_US_PER_STEP: f64 = 35.0;
}

#[derive(Clone, Debug)]
pub struct Item {
    pub name: String,
    pub vram: f64,
    pub ram: f64,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub ctx: usize,
    pub flows: usize,
    pub items: Vec<Item>,
    /// Bytes leídos de VRAM por paso de decode (todos los flujos).
    pub step_bytes: f64,
    /// Estimación del tiempo por paso (µs) y tokens/s agregados.
    pub step_us: f64,
}

impl Plan {
    pub fn vram(&self) -> f64 {
        self.items.iter().map(|i| i.vram).sum()
    }
    pub fn ram(&self) -> f64 {
        self.items.iter().map(|i| i.ram).sum()
    }
    pub fn tokens_per_s(&self) -> f64 {
        self.flows as f64 * 1e6 / self.step_us
    }
}

pub fn plan(m: &ModelConfig, c: &EngineConfig, weights_bytes: f64, ctx: usize, flows: usize) -> Plan {
    let f = flows as f64;
    let n = ctx as f64;
    let kv = m.kv_bytes_per_token_layer() as f64;
    let resident = (c.window + c.sink) as f64;
    let nd = c.count(LayerPolicy::Dense) as f64;
    let nl = c.count(LayerPolicy::Local) as f64;
    let nm = c.count(LayerPolicy::Memory) as f64;
    let heads = m.num_key_value_heads as f64;
    let far = (n - resident).max(0.0);
    let mut items = vec![Item { name: "pesos".into(), vram: weights_bytes, ram: 0.0 }];
    items.push(Item { name: format!("KV denso ({nd} capas)"), vram: nd * n * kv * f, ram: 0.0 });
    items.push(Item { name: format!("KV local ({} capas)", nl + nm), vram: (nl + nm) * resident * kv * f, ram: 0.0 });
    let idx = nm * heads * c.index_bytes_per_token_head() as f64 * n * f;
    items.push(Item { name: format!("índice por token ({nm} capas)"), vram: idx, ram: 0.0 });
    if c.cold_tier {
        let hot = c.hot_tokens.min(ctx) as f64;
        items.push(Item { name: "caché caliente (VRAM)".into(), vram: nm * hot * kv * f, ram: 0.0 });
        // arena int8: K y V a 1 byte + escala f32 por token, cabeza y K/V
        let cold = nm * far * (kv / 2.0 + 2.0 * heads * 4.0) * f;
        items.push(Item { name: "arena lejana int8 (RAM)".into(), vram: 0.0, ram: cold });
    } else {
        items.push(Item { name: "KV lejano en VRAM".into(), vram: nm * far * kv * f, ram: 0.0 });
    }
    let logits = (m.vocab_size * 4) as f64 * f;
    items.push(Item { name: "activaciones + logits".into(), vram: 64e6 + logits, ram: 0.0 });

    // bytes leídos por paso: pesos una vez por paso (compartidos entre flujos) + KV por flujo
    let attn_dense = nd * n * kv * f;
    let attn_local = (nl + nm) * resident * kv * f;
    let attn_idx = idx;
    let attn_sel = nm * far * c.keep * kv * f;
    let step_bytes = weights_bytes + attn_dense + attn_local + attn_idx + attn_sel;
    let us = |b: f64, gbps: f64| b / (gbps * 1e3);
    let mut step_us = us(weights_bytes + attn_dense + attn_local, hw::VRAM_GBPS)
        + us(attn_idx, hw::INDEX_GBPS)
        + us(attn_sel, hw::SPARSE_GBPS);
    if nm > 0.0 {
        step_us += hw::SELECT_US_PER_STEP;
    }
    Plan { ctx, flows, items, step_bytes, step_us }
}

/// Plan de referencia: todas las capas densas.
pub fn dense_reference(m: &ModelConfig, weights_bytes: f64, ctx: usize, flows: usize) -> Plan {
    let mut c = EngineConfig::preset(crate::config::Preset::RetrofitMem3, m.num_hidden_layers, &[]);
    c.layers = vec![LayerPolicy::Dense; m.num_hidden_layers];
    plan(m, &c, weights_bytes, ctx, flows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Preset;

    #[test]
    fn dense_kv_size() {
        let m = ModelConfig::qwen25_05b();
        let p = dense_reference(&m, 1e9, 262144, 1);
        let kv = p.items.iter().find(|i| i.name.starts_with("KV denso")).unwrap().vram;
        assert!((kv - 24.0 * 262144.0 * 512.0).abs() < 1.0); // 3 GiB
    }

    #[test]
    fn sparse_all_reads_less() {
        let m = ModelConfig::qwen25_05b();
        let c = EngineConfig::preset(Preset::SparseAll, 24, &[11, 13, 16]);
        let d = dense_reference(&m, 1e9, 262144, 1);
        let s = plan(&m, &c, 1e9, 262144, 1);
        assert!(s.step_bytes < d.step_bytes / 2.0);
        assert!(s.vram() < d.vram());
    }
}
