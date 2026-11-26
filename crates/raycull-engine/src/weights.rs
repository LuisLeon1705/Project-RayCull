//! Carga de pesos safetensors (mmap) a VRAM, tensor a tensor, conservando el tipo original (bf16 en Qwen).
use raycull_cuda::{htod, DevBuf, Gpu, Result};
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::path::Path;

pub struct GpuTensor {
    pub buf: DevBuf,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

pub struct Weights {
    pub tensors: HashMap<String, GpuTensor>,
    pub bytes: usize,
}

impl Weights {
    pub fn load(gpu: &Gpu, file: &Path) -> Result<Self> {
        let f = std::fs::File::open(file)?;
        // Seguro: el fichero no se modifica mientras está mapeado (lo controlamos nosotros).
        let mmap = unsafe { memmap2::Mmap::map(&f)? };
        let st = SafeTensors::deserialize(&mmap)?;
        let mut tensors = HashMap::new();
        let mut bytes = 0usize;
        for (name, view) in st.tensors() {
            let data = view.data();
            let buf = gpu.alloc(data.len())?;
            htod(buf.ptr, data)?;
            bytes += data.len();
            tensors.insert(name.to_string(), GpuTensor { buf, shape: view.shape().to_vec(), dtype: view.dtype() });
        }
        Ok(Self { tensors, bytes })
    }

    pub fn get(&self, name: &str) -> Option<&GpuTensor> {
        self.tensors.get(name)
    }
}

/// Nombres de tensores que espera el forward de Qwen2 (para validar el fichero antes de ejecutar).
pub fn qwen2_expected(n_layers: usize, tied: bool) -> Vec<String> {
    let mut v = vec!["model.embed_tokens.weight".to_string(), "model.norm.weight".to_string()];
    if !tied {
        v.push("lm_head.weight".into());
    }
    for l in 0..n_layers {
        let p = format!("model.layers.{l}.");
        for s in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.weight",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.weight",
            "self_attn.v_proj.bias",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            v.push(format!("{p}{s}"));
        }
    }
    v
}
