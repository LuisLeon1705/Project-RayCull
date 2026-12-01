//! raycull-engine — motor de inferencia de RayCull para contextos de 1M+ tokens. Ver `DESIGN.md`.
//!
//! Forward de Qwen2 en GPU (bf16 e int4 g128), paso de decode estático capturado en CUDA Graphs, Dual Chunk
//! Attention y KV de dos niveles para las capas Memory: caché caliente CLOCK (int8 rotada) en VRAM + arena
//! tesela v4 en RAM (K int4 por canal g64 + V 3 bits rotada) atendido por la CPU (AVX2) vía buzón zero-copy,
//! con fusión LSE en GPU.
pub mod config;
pub mod kv;
pub mod model;
pub mod plan;
pub mod pool;
pub mod tier;
pub mod weights;

pub use config::{EngineConfig, LayerPolicy, ModelConfig, Preset};

/// Capas de memoria elegidas por la sonda de la Fase 1 para Qwen2.5-0.5B.
pub const QWEN05_MEMORY_LAYERS: [usize; 3] = [11, 13, 16];
