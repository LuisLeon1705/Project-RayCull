//! Configuración del modelo (config.json de Hugging Face) y del motor (política de atención por capa).
use serde::Deserialize;
use std::path::Path;

pub type Result<T> = raycull_cuda::Result<T>;

#[derive(Deserialize, Clone, Debug)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// head_dim explícito (Llama-3 y otros); si falta, hidden_size / num_attention_heads.
    #[serde(default, rename = "head_dim")]
    pub head_dim_cfg: Option<usize>,
    /// Escalado de RoPE declarado en config.json (yarn, llama3, ...), tal cual.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    pub model_type: String,
    /// Dual Chunk Attention (Qwen2.5-1M): chunk_size, local_size, original_max_position_embeddings.
    #[serde(default)]
    pub dual_chunk_attention_config: Option<serde_json::Value>,
}

impl ModelConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let txt = std::fs::read_to_string(dir.join("config.json"))?;
        Ok(serde_json::from_str(&txt)?)
    }
    pub fn head_dim(&self) -> usize {
        self.head_dim_cfg.unwrap_or(self.hidden_size / self.num_attention_heads)
    }
    /// (chunk_size, local_size, original_max_position_embeddings) de Dual Chunk Attention, si el modelo lo usa.
    pub fn dca(&self) -> Option<(usize, usize, usize)> {
        let c = self.dual_chunk_attention_config.as_ref()?;
        let g = |k: &str| c.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        Some((g("chunk_size")?, g("local_size")?, g("original_max_position_embeddings").unwrap_or(0)))
    }
    pub fn group(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }
    /// Bytes de KV (K+V, fp16) por token y capa.
    pub fn kv_bytes_per_token_layer(&self) -> usize {
        2 * self.num_key_value_heads * self.head_dim() * 2
    }
    /// Qwen2.5-0.5B (para pruebas sin el fichero).
    pub fn qwen25_05b() -> Self {
        Self {
            hidden_size: 896,
            intermediate_size: 4864,
            num_hidden_layers: 24,
            num_attention_heads: 14,
            num_key_value_heads: 2,
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            max_position_embeddings: 32768,
            vocab_size: 151936,
            tie_word_embeddings: true,
            head_dim_cfg: None,
            rope_scaling: None,
            model_type: "qwen2".into(),
            dual_chunk_attention_config: None,
        }
    }
}

/// Cómo atiende cada capa al historial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerPolicy {
    /// Atención causal completa; KV entero en VRAM.
    Dense,
    /// Solo sumidero + ventana local (requiere un modelo entrenado así).
    Local,
    /// Sumidero + ventana local + bloques lejanos elegidos por el índice por token
    /// (KV lejano en dos niveles: caché caliente en VRAM y arena int8 en RAM).
    Memory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    /// 21 capas densas + capas de memoria podadas. Validado en la Fase 1 con Qwen2.5-0.5B sin reentrenar.
    RetrofitMem3,
    /// Índice por token en todas las capas. Requiere índices entrenados para las 24 capas (pendiente).
    SparseAll,
    /// Variante B: capas normales solo locales + capas de memoria. Requiere ajustar el modelo (Fase 3).
    VariantB,
}

impl Preset {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "retrofit" | "retrofit-mem3" => Some(Self::RetrofitMem3),
            "sparse-all" => Some(Self::SparseAll),
            "varb" | "variant-b" => Some(Self::VariantB),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::RetrofitMem3 => "retrofit-mem3",
            Self::SparseAll => "sparse-all",
            Self::VariantB => "variant-b",
        }
    }
    pub const ALL: [Preset; 3] = [Preset::RetrofitMem3, Preset::SparseAll, Preset::VariantB];
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub layers: Vec<LayerPolicy>,
    /// Ventana local residente (tokens).
    pub window: usize,
    /// Tokens sumidero iniciales, siempre residentes.
    pub sink: usize,
    /// Granularidad de selección (tokens por bloque).
    pub block: usize,
    /// Fracción de bloques lejanos que se atienden.
    pub keep: f64,
    /// Presupuesto fijo de bloques lejanos por cabeza KV y paso de decode (0 = usar `keep`).
    pub top_blocks: usize,
    /// Presupuesto fijo de bloques lejanos por tesela de 64 consultas en el prefill disperso (0 = fracción).
    pub prefill_top_blocks: usize,
    /// Presupuestos por capa (vacío o 0 = usar el presupuesto global / fracción `keep`). Ver `set_layer_budget`.
    pub layer_top_blocks: Vec<usize>,
    pub layer_prefill_top_blocks: Vec<usize>,
    /// Capas con K en int8 por canal en el arena (`klo4`) y K bf16 sin rotar en caché caliente VRAM (vacío = todas v4).
    pub k8_layers: Vec<bool>,
    /// Dimensión y bits del índice por token.
    pub index_dim: usize,
    pub index_bits: usize,
    /// Capacidad de la caché caliente en VRAM, en tokens por capa de memoria y flujo.
    pub hot_tokens: usize,
    /// Si false, el KV lejano de las capas de memoria vive entero en VRAM (sin nivel en RAM).
    pub cold_tier: bool,
}

impl EngineConfig {
    /// Bloques lejanos elegidos por cabeza KV con `nb` candidatos (presupuesto fijo o fracción `keep`).
    pub fn k_for(&self, nb: usize) -> usize {
        let k = if self.top_blocks > 0 { self.top_blocks } else { ((nb as f64 * self.keep).round() as usize).max(1) };
        k.min(nb)
    }

    /// Bloques lejanos elegidos por la capa `l` con `nb` candidatos.
    pub fn k_for_layer(&self, l: usize, nb: usize) -> usize {
        let kl = self.k_layer(l);
        let k = if kl > 0 { kl } else { ((nb as f64 * self.keep).round() as usize).max(1) };
        k.min(nb)
    }

    /// Presupuesto de decode de la capa `l` (0 = fracción `keep`).
    pub fn k_layer(&self, l: usize) -> usize {
        self.layer_top_blocks.get(l).copied().filter(|&k| k > 0).unwrap_or(self.top_blocks)
    }

    /// Presupuesto de prefill disperso de la capa `l` (0 = fracción).
    pub fn pk_layer(&self, l: usize) -> usize {
        self.layer_prefill_top_blocks.get(l).copied().filter(|&k| k > 0).unwrap_or(self.prefill_top_blocks)
    }

    /// Fija `k` bloques en las capas `layers` (decode o prefill) sin alterar el presupuesto base global.
    pub fn set_layer_budget(&mut self, layers: std::ops::RangeInclusive<usize>, k: usize, prefill: bool) {
        let n = self.layers.len();
        let v = if prefill { &mut self.layer_prefill_top_blocks } else { &mut self.layer_top_blocks };
        if v.len() != n {
            *v = vec![0; n];
        }
        for l in layers {
            if l < n {
                v[l] = k;
            }
        }
    }

    /// Indica si la capa `l` guarda K en int8 por canal en RAM (`klo4`) y K bf16 sin rotar en caché caliente.
    pub fn is_k8(&self, l: usize) -> bool {
        self.k8_layers.get(l).copied().unwrap_or(false)
    }

    /// Activa alta precisión de K (int8 en arena + bf16 en caché caliente) para las capas `layers`.
    pub fn set_k8_layers(&mut self, layers: std::ops::RangeInclusive<usize>) {
        let n = self.layers.len();
        if self.k8_layers.len() != n {
            self.k8_layers = vec![false; n];
        }
        for l in layers {
            if l < n {
                self.k8_layers[l] = true;
            }
        }
    }

    /// Máximo de bloques elegidos por cabeza para una caché de `nmax` tokens (tamaño de los búferes de selección).
    pub fn kmax_for(&self, nmax: usize) -> usize {
        let nbmax = (nmax / 16).max(1);
        let fixed_max = self.top_blocks.max(self.layer_top_blocks.iter().copied().max().unwrap_or(0));
        let need = if self.top_blocks > 0 {
            fixed_max
        } else {
            (((nmax / 16) as f64 * self.keep).ceil() as usize).max(fixed_max)
        };
        (need + 2).min(nbmax).max(1)
    }

    /// Máximo de bloques por tesela de 64 consultas en el prefill disperso para una caché de `nmax` tokens.
    pub fn prefill_kmax_for(&self, nmax: usize, pkeep: f64) -> usize {
        let nbmax = (nmax / 16).max(1);
        let fixed_max = self.prefill_top_blocks.max(self.layer_prefill_top_blocks.iter().copied().max().unwrap_or(0));
        let need = if self.prefill_top_blocks > 0 {
            fixed_max
        } else {
            ((nbmax as f64 * pkeep).ceil() as usize).max(fixed_max)
        };
        (need + 2).min(nbmax).max(1)
    }

    pub fn preset(p: Preset, n_layers: usize, memory_layers: &[usize]) -> Self {
        let layers = (0..n_layers)
            .map(|l| match p {
                Preset::SparseAll => LayerPolicy::Memory,
                _ if memory_layers.contains(&l) => LayerPolicy::Memory,
                Preset::RetrofitMem3 => LayerPolicy::Dense,
                Preset::VariantB => LayerPolicy::Local,
            })
            .collect();
        Self {
            layers,
            window: 1024,
            sink: 64,
            block: 16,
            keep: 0.05,
            top_blocks: 0,
            prefill_top_blocks: 0,
            layer_top_blocks: Vec::new(),
            layer_prefill_top_blocks: Vec::new(),
            k8_layers: Vec::new(),
            index_dim: 16,
            index_bits: 4,
            hot_tokens: 32 * 1024,
            cold_tier: true,
        }
    }

    pub fn count(&self, p: LayerPolicy) -> usize {
        self.layers.iter().filter(|&&x| x == p).count()
    }

    /// Bytes del índice por token y cabeza KV (códigos + escala fp16).
    pub fn index_bytes_per_token_head(&self) -> usize {
        self.index_dim * self.index_bits / 8 + 2
    }

    /// Comprueba la configuración frente a lo que el modelo puede hacer. Devuelve errores bloqueantes
    /// y avisos. `local_trained`: el modelo fue ajustado para capas solo locales.
    pub fn validate(&self, model: &ModelConfig, local_trained: bool, indexed_layers: &[usize]) -> (Vec<String>, Vec<String>) {
        let (mut err, mut warn) = (Vec::new(), Vec::new());
        if self.layers.len() != model.num_hidden_layers {
            err.push(format!("{} políticas para {} capas", self.layers.len(), model.num_hidden_layers));
        }
        if self.count(LayerPolicy::Local) > 0 && !local_trained {
            err.push(
                "capas solo locales con un modelo no ajustado: en la Fase 1 la Variante B sin ajuste fino dio NIAH 0 %".into(),
            );
        }
        for (l, p) in self.layers.iter().enumerate() {
            if *p == LayerPolicy::Memory && !indexed_layers.contains(&l) {
                warn.push(format!("capa {l}: política Memory sin índice entrenado"));
            }
        }
        if self.window % self.block != 0 || self.sink % self.block != 0 {
            err.push("ventana y sumidero deben ser múltiplos del bloque".into());
        }
        if !(0.0..=1.0).contains(&self.keep) {
            err.push("keep fuera de [0, 1]".into());
        }
        (err, warn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets() {
        let m = ModelConfig::qwen25_05b();
        let mem = [11, 13, 16];
        let r = EngineConfig::preset(Preset::RetrofitMem3, 24, &mem);
        assert_eq!((r.count(LayerPolicy::Dense), r.count(LayerPolicy::Memory)), (21, 3));
        let s = EngineConfig::preset(Preset::SparseAll, 24, &mem);
        assert_eq!(s.count(LayerPolicy::Memory), 24);
        let b = EngineConfig::preset(Preset::VariantB, 24, &mem);
        assert_eq!((b.count(LayerPolicy::Local), b.count(LayerPolicy::Memory)), (21, 3));
        assert!(b.validate(&m, false, &mem).0.iter().any(|e| e.contains("NIAH 0 %")));
        assert!(r.validate(&m, false, &mem).0.is_empty());
        assert_eq!(s.validate(&m, false, &mem).1.len(), 21);
        assert_eq!(r.index_bytes_per_token_head(), 10);
        assert_eq!(m.kv_bytes_per_token_layer(), 512);
    }

    #[test]
    fn layer_budget_and_kmax_clamp() {
        let mut s = EngineConfig::preset(Preset::SparseAll, 28, &[]);
        // base 0 (fracción keep): fijar presupuesto en capas 8..=22 no debe sobreescribir top_blocks ni otras capas
        s.set_layer_budget(8..=22, 256, false);
        assert_eq!(s.top_blocks, 0);
        assert_eq!(s.k_layer(0), 0);
        assert_eq!(s.k_layer(8), 256);
        assert_eq!(s.k_layer(22), 256);
        assert_eq!(s.k_layer(27), 0);
        // kmax_for debe cubrir 256+2 cuando nmax es grande y acotarse a nmax/16 cuando nmax es pequeño
        assert_eq!(s.kmax_for(1_048_576), (((1_048_576 / 16) as f64 * 0.05).ceil() as usize + 2));
        assert_eq!(s.kmax_for(1024), 64);
        // con presupuesto base fijo
        s.top_blocks = 128;
        assert_eq!(s.k_layer(0), 128);
        assert_eq!(s.k_layer(10), 256);
        assert_eq!(s.kmax_for(1_048_576), 258);
        assert_eq!(s.kmax_for(1024), 64);
        // lo mismo para prefill
        s.set_layer_budget(14..=20, 512, true);
        assert_eq!(s.prefill_top_blocks, 0);
        assert_eq!(s.pk_layer(0), 0);
        assert_eq!(s.pk_layer(15), 512);
        assert_eq!(s.prefill_kmax_for(16384, 0.05), 514);
        assert_eq!(s.prefill_kmax_for(1024, 0.05), 64);
    }
}
