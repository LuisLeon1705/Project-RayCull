//! Planificador de memoria y estimación de bytes leídos por paso de decode.
//!
//! Convierte (modelo, política por capa, contexto, flujos) en un presupuesto de VRAM y RAM (tesela v4,
//! caché caliente int8 rotada e índice int4 d=16/32) y en una cota de tokens/s por ancho de banda.
use crate::config::{EngineConfig, LayerPolicy, ModelConfig};
use crate::tier;

/// Constantes medidas en la RTX 3070 + Ryzen 7 5800X (Fase 0 y hitos de 1M).
pub mod hw {
    /// Ancho de banda efectivo de la VRAM en decode (B5: ~400 GB/s denso).
    pub const VRAM_GBPS: f64 = 400.0;
    /// Lectura del índice por token int4 con dp4a (B6: ~350 GB/s).
    pub const INDEX_GBPS: f64 = 350.0;
    /// Atención dispersa en VRAM sobre bloques elegidos (B5: ~300 GB/s).
    pub const SPARSE_GBPS: f64 = 300.0;
    /// Transferencia PCIe H2D desde RAM pinned para streaming de pesos (`--vram-layers`, medido en 7B Q4 WDDM: ~20 GB/s).
    pub const PCIE_GBPS: f64 = 20.0;
    /// Selección top-K por consulta y capa (cubetas en 1 CTA: ~35 µs por paso plano, ~55 µs en 2 etapas).
    pub const SELECT_US_PER_STEP: f64 = 35.0;
    pub const SELECT_US_PER_STEP_SECTORS: f64 = 55.0;
    /// Umbral útil de VRAM bajo Windows WDDM en GPU de 8 GiB antes de paginar.
    pub const VRAM_WDDM_LIMIT_BYTES: f64 = 7.4 * (1u64 << 30) as f64;
    /// Umbral útil de RAM total del sistema (48 GiB físicos → 42 GiB útiles para el proceso).
    pub const RAM_USABLE_LIMIT_BYTES: f64 = 42.0 * (1u64 << 30) as f64;
    /// Aviso de margen para memoria host bloqueada (pinned) bajo WDDM (~30 GiB).
    pub const RAM_WDDM_PINNED_WARN_BYTES: f64 = 30.0 * (1u64 << 30) as f64;
}

/// Bytes de pesos MLP (fp32) del índice por unidad `(capa × cabeza KV)`: φ (`2D→256→di`) + ψ (`G·D→256→di`) + normas.
pub fn index_mlp_bytes_per_unit(d: usize, g: usize, di: usize) -> f64 {
    let dphi = 2 * d;
    let dpsi = g * d;
    let floats = (dphi + dpsi) * 256 + 2 * 256 + 2 * 256 * di + 2 * di + 2 * (dphi + dpsi);
    (floats * 4) as f64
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
    /// Alertas respecto a los techos físicos del equipo (`7,4 GiB` VRAM WDDM, `42 GiB` RAM útil, aviso `30 GiB` pinned).
    pub fn alerts(&self, embed_ram_bytes: f64) -> Vec<String> {
        let gib = |b: f64| b / (1u64 << 30) as f64;
        let mut out = Vec::new();
        let v = self.vram();
        let rp = self.ram();
        let rt = rp + embed_ram_bytes;
        if v > hw::VRAM_WDDM_LIMIT_BYTES {
            out.push(format!("ALERTA VRAM {:.2} > 7.40 GiB (WDDM)", gib(v)));
        }
        if rt > hw::RAM_USABLE_LIMIT_BYTES {
            out.push(format!("ALERTA RAM {:.2} > 42.00 GiB", gib(rt)));
        } else if rp > hw::RAM_WDDM_PINNED_WARN_BYTES {
            out.push(format!("AVISO pinned {:.2} > 30.00 GiB", gib(rp)));
        }
        out
    }
}

pub fn plan(m: &ModelConfig, c: &EngineConfig, weights_bytes: f64, ctx: usize, flows: usize) -> Plan {
    let f = flows as f64;
    let n = ctx as f64;
    let d = m.head_dim();
    let kv = m.kv_bytes_per_token_layer() as f64;
    let resident_local = (c.window + c.sink) as f64;
    let resident_ring = if c.cold_tier { (c.sink + tier::RING) as f64 } else { resident_local };
    let nd = c.count(LayerPolicy::Dense) as f64;
    let nl = c.count(LayerPolicy::Local) as f64;
    let nm = c.count(LayerPolicy::Memory) as f64;
    let heads = m.num_key_value_heads as f64;
    let far = (n - resident_local).max(0.0);
    // Reparto opcional de pesos entre VRAM y RAM pinned (--vram-layers=N) con doble búfer de staging
    let nl_tot = m.num_hidden_layers.max(1);
    let vram_l = c.vram_layers.unwrap_or(nl_tot).min(nl_tot);
    let host_l = nl_tot - vram_l;
    let is_bf16 = weights_bytes > 1.8 * m.estimated_q4_vram_bytes();
    let per_layer_w = weights_bytes * m.layer_weight_fraction(is_bf16) / nl_tot as f64;
    let fixed_w = (weights_bytes - per_layer_w * nl_tot as f64).max(0.0);
    let mut items = if host_l > 0 {
        let slots = host_l.min(2) as f64;
        vec![
            Item { name: format!("pesos residentes ({vram_l}/{nl_tot} capas + lm_head)"), vram: fixed_w + vram_l as f64 * per_layer_w, ram: 0.0 },
            Item { name: format!("staging pesos doble búfer ({} ranuras)", host_l.min(2)), vram: slots * per_layer_w, ram: 0.0 },
            Item { name: format!("pesos streaming ({host_l} capas, RAM pinned)"), vram: 0.0, ram: host_l as f64 * per_layer_w },
        ]
    } else {
        vec![Item { name: "pesos".into(), vram: weights_bytes, ram: 0.0 }]
    };
    items.push(Item { name: format!("KV denso ({nd} capas)"), vram: nd * n * kv * f, ram: 0.0 });
    items.push(Item {
        name: format!("KV local/anillo ({} capas)", nl + nm),
        vram: (nl * resident_local + nm * resident_ring) * kv * f,
        ram: 0.0,
    });
    let idx_codes = nm * heads * c.index_bytes_per_token_head() as f64 * n * f;
    let idx_mlp = if nm > 0.0 {
        nm * heads * index_mlp_bytes_per_unit(d, m.group(), c.index_dim)
    } else {
        0.0
    };
    items.push(Item {
        name: format!("índice int{} d={} ({nm} capas)", c.index_bits, c.index_dim),
        vram: idx_codes + idx_mlp,
        ram: 0.0,
    });
    // Índice jerárquico por sectores opcional (puro o híbrido --ticket-index)
    let nb = (far as usize) / c.block.max(1);
    let mut ticket_mlp = 0.0f64;
    let attn_idx = if c.sector_size > 0 && nm > 0.0 {
        let sec_di = if c.ticket_dim > 0 { c.ticket_dim } else { c.index_dim };
        let hybrid = c.ticket_dim > 0 && c.ticket_dim != c.index_dim;
        let bps = (c.sector_size / c.block.max(1)).max(1);
        let nsec_max = (ctx.saturating_sub(c.sink) / c.block.max(1)).div_ceil(bps).max(1) as f64;
        let sec_b = (2 * sec_di + 4) as f64; // sec_lo[di] + sec_hi[di] int8 + sec_sc f32
        let tickets_vram = nm * heads * nsec_max * sec_b * f;
        if hybrid {
            ticket_mlp = nm * heads * index_mlp_bytes_per_unit(d, m.group(), sec_di);
        }
        items.push(Item {
            name: if hybrid {
                format!("tickets bbox {}/top{} híbrido (d={}→d={})", c.sector_size, c.sector_topk, sec_di, c.index_dim)
            } else {
                format!("tickets bbox {}/top{} (d={})", c.sector_size, c.sector_topk, sec_di)
            },
            vram: tickets_vram + ticket_mlp,
            ram: 0.0,
        });
        let nsec_far = nb.div_ceil(bps);
        let m_eff = c.sector_topk.min(nsec_far) as f64;
        let stage1 = nm * heads * (nsec_far as f64) * sec_b * f;
        let stage2 = nm * heads * (m_eff * c.sector_size as f64) * c.index_bytes_per_token_head() as f64 * f;
        stage1 + stage2 + idx_mlp + ticket_mlp
    } else {
        idx_codes + idx_mlp
    };
    // caché caliente en VRAM: K+V int8 rotado (capas v4) o K bf16 sin rotar + V int8 rotado (capas K8)
    let nk8 = c.layers.iter().enumerate().filter(|&(l, &p)| p == LayerPolicy::Memory && c.is_k8(l)).count() as f64;
    let nk4 = nm - nk8;
    let hot_bpt_v4 = 2.0 * heads * (d as f64 + 4.0);
    let hot_bpt_k8 = heads * (3.0 * d as f64 + 4.0); // K bf16 (2D) + V int8 (D) + escV f32 (4)
    // arena tesela v4 en RAM (arena + tabla kst) + extensión K8 opcional (D/2 B/tok/unidad)
    let cold_bpt = heads * tier::bytes_per_token(d) as f64;
    let klo_bpt = heads * (d as f64 / 2.0);
    if c.cold_tier {
        let hot = c.hot_tokens.min(ctx) as f64;
        let blk2slot = nm * heads * (ctx / c.block.max(1)) as f64 * 4.0 * f;
        items.push(Item {
            name: if nk8 > 0.0 { format!("caché caliente (int8 + {nk8:.0} capas K bf16, VRAM)") } else { "caché caliente int8 (VRAM)".into() },
            vram: (nk4 * hot_bpt_v4 + nk8 * hot_bpt_k8) * hot * f + blk2slot,
            ram: 0.0,
        });
        items.push(Item {
            name: if nk8 > 0.0 { format!("arena tesela v4 + kst + {nk8:.0} capas K8 (RAM pinned)") } else { "arena tesela v4 + kst (RAM pinned)".into() },
            vram: 0.0,
            ram: (nm * cold_bpt + nk8 * klo_bpt) * n * f,
        });
    } else {
        items.push(Item { name: "KV lejano en VRAM".into(), vram: nm * far * kv * f, ram: 0.0 });
    }
    let logits = (m.vocab_size * 4) as f64 * f;
    items.push(Item { name: "activaciones + logits".into(), vram: 64e6 + logits, ram: 0.0 });

    // bytes leídos por paso: pesos una vez por paso (compartidos entre flujos) + KV por flujo
    let attn_dense = nd * n * kv * f;
    let attn_local = (nl + nm) * resident_local * kv * f;
    let mut attn_sel = 0.0f64;
    if nb > 0 {
        for (l, &pol) in c.layers.iter().enumerate() {
            if pol == LayerPolicy::Memory {
                let bpt = if !c.cold_tier { kv } else if c.is_k8(l) { hot_bpt_k8 } else { hot_bpt_v4 };
                attn_sel += (c.k_for_layer(l, nb) * c.block) as f64 * bpt * f;
            }
        }
    }
    let step_bytes = weights_bytes + attn_dense + attn_local + attn_idx + attn_sel;
    let us = |b: f64, gbps: f64| b / (gbps * 1e3);
    let mut gpu_us = us(weights_bytes + attn_dense + attn_local, hw::VRAM_GBPS)
        + us(attn_idx, hw::INDEX_GBPS)
        + us(attn_sel, hw::SPARSE_GBPS);
    if nm > 0.0 {
        gpu_us += if c.sector_size > 0 { hw::SELECT_US_PER_STEP_SECTORS } else { hw::SELECT_US_PER_STEP };
    }
    let step_us = if host_l > 0 {
        // Streaming doble búfer por PCIe H2D solapado con cómputo GPU; las capas residentes pre-cargan hasta 2 ranuras
        let pcie_per_layer = us(per_layer_w, hw::PCIE_GBPS);
        let fixed_us = us(fixed_w, hw::VRAM_GBPS);
        let gpu_per_layer = ((gpu_us - fixed_us) / nl_tot as f64).max(0.0);
        let t_res = vram_l as f64 * gpu_per_layer;
        let prefetched_us = t_res.min(host_l.min(2) as f64 * pcie_per_layer);
        let rem_pcie_us = (host_l as f64 * pcie_per_layer - prefetched_us).max(0.0);
        let t_host = if vram_l == 0 {
            pcie_per_layer + ((host_l - 1) as f64 * gpu_per_layer.max(pcie_per_layer)) + gpu_per_layer
        } else {
            (host_l as f64 * gpu_per_layer).max(rem_pcie_us)
        };
        t_res + t_host + fixed_us
    } else {
        gpu_us
    };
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
    fn sparse_all_reads_less_and_v4_ram() {
        let m = ModelConfig::qwen25_05b();
        let mut c = EngineConfig::preset(Preset::SparseAll, 24, &[11, 13, 16]);
        let d = dense_reference(&m, 1e9, 262144, 1);
        let s = plan(&m, &c, 1e9, 262144, 1);
        assert!(s.step_bytes < d.step_bytes / 2.0);
        assert!(s.vram() < d.vram());
        // tesela v4 para D=64: tile=928 (58 B/tok) + kst=256/64 (4 B/tok) = 62 B/tok/unidad
        assert_eq!(tier::bytes_per_token(64), 62);
        assert!((s.ram() - 24.0 * 2.0 * 62.0 * 262144.0).abs() < 1.0);
        // índice d=32 aumenta la VRAM del índice en 8 B/tok/cabeza + delta de pesos MLP w2/b2
        let vram16 = s.vram();
        c.index_dim = 32;
        let s32 = plan(&m, &c, 1e9, 262144, 1);
        let mlp_delta = 24.0 * 2.0 * (index_mlp_bytes_per_unit(64, 7, 32) - index_mlp_bytes_per_unit(64, 7, 16));
        assert!((s32.vram() - vram16 - (24.0 * 2.0 * 8.0 * 262144.0 + mlp_delta)).abs() < 1.0);
    }

    #[test]
    fn plan_2m_hybrid_sectors_saves_vram_and_flags_limits() {
        let ctx_2m = 2_097_152usize;
        // Qwen2.5-7B a 2M: plano d=32 supera 7.4 GiB VRAM; híbrido d=32→d=16 (64/top512) cabe en < 7.4 GiB y < 42 GiB RAM
        let m7 = ModelConfig::qwen25_7b();
        let w7 = m7.estimated_q4_vram_bytes();
        let emb7 = m7.estimated_embed_ram_bytes();
        let mut flat32 = EngineConfig::preset(Preset::SparseAll, m7.num_hidden_layers, &[]);
        flat32.hot_tokens = 4096;
        flat32.top_blocks = 128;
        flat32.index_dim = 32;
        let pf32 = plan(&m7, &flat32, w7, ctx_2m, 1);
        assert!(pf32.alerts(emb7).iter().any(|a| a.contains("ALERTA VRAM")), "7B plano d=32 a 2M debe alertar VRAM");

        let mut hyb = flat32.clone();
        hyb.index_dim = 16;
        hyb.sector_size = 64;
        hyb.sector_topk = 512;
        hyb.ticket_dim = 32;
        let phyb = plan(&m7, &hyb, w7, ctx_2m, 1);
        assert!(phyb.vram() < pf32.vram() - 1.2 * (1u64 << 30) as f64, "híbrido debe ahorrar > 1.2 GiB a 2M");
        assert!(phyb.step_bytes < pf32.step_bytes / 1.5, "sectores debe reducir tráfico/paso a 2M");
        assert!(phyb.alerts(emb7).is_empty(), "7B híbrido 64/top512 con hot=4096 a 2M debe caber sin alertas: {:?}", phyb.alerts(emb7));

        // Qwen2.5-14B a 2M debe disparar tanto ALERTA VRAM (>7.4 GiB) como ALERTA RAM (>42 GiB)
        let m14 = ModelConfig::qwen25_14b();
        let mut c14 = EngineConfig::preset(Preset::SparseAll, m14.num_hidden_layers, &[]);
        c14.hot_tokens = 4096;
        c14.top_blocks = 128;
        c14.index_dim = 16;
        c14.sector_size = 64;
        c14.sector_topk = 512;
        c14.ticket_dim = 32;
        let p14 = plan(&m14, &c14, m14.estimated_q4_vram_bytes(), ctx_2m, 1);
        let a14 = p14.alerts(m14.estimated_embed_ram_bytes());
        assert!(a14.iter().any(|a| a.contains("ALERTA VRAM")), "14B a 2M debe alertar VRAM");
        assert!(a14.iter().any(|a| a.contains("ALERTA RAM")), "14B a 2M debe alertar RAM");
    }

    #[test]
    fn plan_vram_layers_streaming_14b_and_8b() {
        let m14 = ModelConfig::qwen25_14b();
        let w14 = m14.estimated_q4_vram_bytes();
        let emb14 = m14.estimated_embed_ram_bytes();
        let mut c14 = EngineConfig::preset(Preset::SparseAll, m14.num_hidden_layers, &[]);
        c14.hot_tokens = 2048;
        c14.top_blocks = 128;
        c14.index_dim = 16;
        c14.sector_size = 128;
        c14.sector_topk = 512;
        c14.ticket_dim = 32;

        // Sin streaming vs --vram-layers=24 a 1M: debe ahorrar ~3.00 GiB de VRAM (22 capas netas tras 2 ranuras staging)
        // y mover ~3.27 GiB de pesos a RAM pinned
        let p_all = plan(&m14, &c14, w14, 1_048_576, 1);
        let mut c14_24 = c14.clone();
        c14_24.vram_layers = Some(24);
        let p_24 = plan(&m14, &c14_24, w14, 1_048_576, 1);
        let vram_saved = p_all.vram() - p_24.vram();
        let ram_added = p_24.ram() - p_all.ram();
        assert!(vram_saved > 2.9 * (1u64 << 30) as f64 && vram_saved < 3.1 * (1u64 << 30) as f64,
            "ahorro VRAM inesperado: {:.2} GiB", vram_saved / (1u64 << 30) as f64);
        assert!(ram_added > 3.2 * (1u64 << 30) as f64 && ram_added < 3.4 * (1u64 << 30) as f64,
            "pesos en RAM pinned inesperados: {:.2} GiB", ram_added / (1u64 << 30) as f64);
        assert!(p_24.step_us > p_all.step_us, "streaming PCIe debe reflejar latencia adicional");

        // 14B a 512K con --vram-layers=20 cabe íntegro en 8 GiB VRAM y 48 GiB RAM (con aviso pinned <= 30 GiB)
        let mut c14_512 = c14.clone();
        c14_512.vram_layers = Some(20);
        let p_512 = plan(&m14, &c14_512, w14, 524_288, 1);
        assert!(p_512.alerts(emb14).is_empty(), "14B 512K con --vram-layers=20 debe caber sin alertas: {:?}", p_512.alerts(emb14));

        // Llama-3.1-8B a 1M con --vram-layers=20 cabe en < 7.40 GiB VRAM y < 42 GiB RAM
        let m8 = ModelConfig::llama31_8b();
        let mut c8 = EngineConfig::preset(Preset::SparseAll, m8.num_hidden_layers, &[]);
        c8.hot_tokens = 2048;
        c8.top_blocks = 128;
        c8.index_dim = 16;
        c8.sector_size = 128;
        c8.sector_topk = 512;
        c8.ticket_dim = 32;
        c8.vram_layers = Some(20);
        let p8 = plan(&m8, &c8, m8.estimated_q4_vram_bytes(), 1_048_576, 1);
        assert!(p8.vram() < hw::VRAM_WDDM_LIMIT_BYTES, "8B 1M --vram-layers=20 VRAM={:.2}", p8.vram() / (1u64 << 30) as f64);
        assert!(p8.ram() + m8.estimated_embed_ram_bytes() < hw::RAM_USABLE_LIMIT_BYTES);
    }
}
