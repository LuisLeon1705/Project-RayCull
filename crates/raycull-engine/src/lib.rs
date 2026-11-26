//! raycull-engine — motor de inferencia de RayCull (Fase 2). Ver `DESIGN.md` en la raíz del crate.
//!
//! Estado: forward de Qwen2 en GPU (E2/E3), paso de decode estático capturado en CUDA Graphs (E4) y KV
//! de dos niveles para las capas Memory: caché caliente LRU en VRAM + arena int8 en RAM atendido por la
//! CPU (AVX2) vía buzón zero-copy, con fusión LSE en la GPU (E5).
pub mod attn;
pub mod config;
pub mod index;
pub mod kv;
pub mod mailbox;
pub mod model;
pub mod plan;
pub mod pool;
pub mod tier;
pub mod weights;

pub use config::{EngineConfig, LayerPolicy, ModelConfig, Preset};

/// Capas de memoria elegidas por la sonda de la Fase 1 para Qwen2.5-0.5B.
pub const QWEN05_MEMORY_LAYERS: [usize; 3] = [11, 13, 16];
