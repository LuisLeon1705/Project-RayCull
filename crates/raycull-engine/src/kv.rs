//! Memoria KV de las capas de memoria en dos niveles + anillo local.
//!
//! - `LocalRing`: sumidero + ventana local por capa (siempre en VRAM).
//! - `HotCache`: caché de bloques de S tokens en VRAM con reemplazo CLOCK (por capa, cabeza KV y flujo).
//!   Cada paso recibe la selección del índice; los aciertos se atienden en GPU, los fallos se traen a
//!   ranuras libres (expulsando LRU no fijadas) y lo que no cabe se atiende en la CPU (nivel 2).
//! - `ColdLayout`: disposición del arena int8 en RAM (la de B4: [bloque][cabeza][K|V][S][D] + escalas).

/// Anillo para sumidero + ventana: posición absoluta -> ranura.
#[derive(Clone, Debug)]
pub struct LocalRing {
    pub sink: usize,
    pub window: usize,
}

impl LocalRing {
    pub fn slots(&self) -> usize {
        self.sink + self.window
    }
    /// Ranura de la posición `t` (los `sink` primeros tokens son fijos).
    pub fn slot(&self, t: usize) -> usize {
        if t < self.sink { t } else { self.sink + (t - self.sink) % self.window }
    }
    /// ¿Sigue residente la posición `t` cuando la última escrita es `last`?
    pub fn resident(&self, t: usize, last: usize) -> bool {
        t < self.sink || (t <= last && last - t < self.window)
    }
}

pub const NIL: u32 = u32::MAX;

/// Resultado de planificar un paso contra la caché caliente.
#[derive(Debug, Default, PartialEq)]
pub struct StepPlan {
    /// (bloque, ranura) ya residentes.
    pub hits: Vec<(u32, u32)>,
    /// (bloque, ranura, bloque expulsado o NIL) que pasan a la caché (se traen a VRAM tras el paso).
    pub fetch: Vec<(u32, u32, u32)>,
    /// Fallos que no entran este paso (sin ranura libre o fuera del presupuesto de promoción).
    pub cpu: Vec<u32>,
}

/// Caché de bloques en ranuras de VRAM con reemplazo CLOCK (segunda oportunidad, aproxima LRU).
/// Tablas planas sin hash ni lista enlazada: un acierto toca 2 posiciones (bloque -> ranura y bit de uso),
/// lo que importa porque con 48 unidades las tablas no caben en L2 y cada acceso aleatorio va a L3.
pub struct HotCache {
    cap: usize,
    slot_block: Vec<u32>,
    map: Vec<u32>, // bloque -> ranura (NIL = no residente)
    refb: Vec<u8>, // bit de uso
    pin: Vec<u32>, // ranura fijada si pin == step
    hand: usize,
    used: usize,
    step: u32,
    pub stats: (u64, u64, u64), // aciertos, promovidos, fallos sin promover
}

impl HotCache {
    /// `cap` ranuras para bloques con índice < `nblocks`.
    pub fn new(cap: usize, nblocks: usize) -> Self {
        Self {
            cap,
            slot_block: vec![NIL; cap],
            map: vec![NIL; nblocks],
            refb: vec![0; cap],
            pin: vec![0; cap],
            hand: 0,
            used: 0,
            step: 0,
            stats: (0, 0, 0),
        }
    }

    pub fn contains(&self, b: u32) -> bool {
        self.map[b as usize] != NIL
    }

    /// Planifica un paso sin límite de promoción.
    pub fn plan_step(&mut self, blocks: &[u32]) -> StepPlan {
        self.plan_step_budget(blocks, usize::MAX)
    }

    /// Planifica un paso: los bloques seleccionados quedan fijados (no se expulsan entre sí); como mucho
    /// `max_fetch` fallos pasan a la caché, el resto queda solo en el nivel en RAM.
    pub fn plan_step_budget(&mut self, blocks: &[u32], max_fetch: usize) -> StepPlan {
        let mut plan = StepPlan::default();
        self.plan_into(blocks, max_fetch, &mut plan);
        plan
    }

    /// Como `plan_step_budget`, reutilizando los vectores de `plan` (se vacían).
    pub fn plan_into(&mut self, blocks: &[u32], max_fetch: usize, plan: &mut StepPlan) {
        plan.hits.clear();
        plan.fetch.clear();
        plan.cpu.clear();
        self.step = self.step.wrapping_add(1).max(1);
        let step = self.step;
        for &b in blocks {
            let s = self.map[b as usize];
            if s != NIL {
                self.refb[s as usize] = 1;
                self.pin[s as usize] = step;
                plan.hits.push((b, s));
            }
        }
        for &b in blocks {
            if self.map[b as usize] != NIL {
                continue;
            }
            if plan.fetch.len() >= max_fetch {
                plan.cpu.push(b);
                continue;
            }
            let slot = if self.used < self.cap {
                self.used += 1;
                Some((self.used as u32 - 1, NIL))
            } else {
                let mut found = None;
                for _ in 0..2 * self.cap {
                    let s = self.hand;
                    self.hand = if s + 1 == self.cap { 0 } else { s + 1 };
                    if self.pin[s] == step {
                        continue;
                    }
                    if self.refb[s] != 0 {
                        self.refb[s] = 0;
                        continue;
                    }
                    found = Some(s as u32);
                    break;
                }
                found.map(|s| {
                    let old = self.slot_block[s as usize];
                    self.map[old as usize] = NIL;
                    (s, old)
                })
            };
            match slot {
                Some((s, old)) => {
                    self.slot_block[s as usize] = b;
                    self.map[b as usize] = s;
                    self.refb[s as usize] = 1;
                    self.pin[s as usize] = step;
                    plan.fetch.push((b, s, old));
                }
                None => plan.cpu.push(b),
            }
        }
        self.stats.0 += plan.hits.len() as u64;
        self.stats.1 += plan.fetch.len() as u64;
        self.stats.2 += plan.cpu.len() as u64;
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }
    pub fn len(&self) -> usize {
        self.used
    }
    pub fn is_empty(&self) -> bool {
        self.used == 0
    }
}

/// Disposición del arena lejano int8 en RAM (B4): por tesela (bloque, cabeza) K[S][D] i8, V[S][D] i8,
/// escalas K[S] f32 y V[S] f32.
#[derive(Clone, Copy, Debug)]
pub struct ColdLayout {
    pub block: usize,
    pub heads: usize,
    pub head_dim: usize,
}

impl ColdLayout {
    pub fn tile_bytes(&self) -> usize {
        2 * self.block * self.head_dim + 8 * self.block
    }
    pub fn offset(&self, block: usize, head: usize) -> usize {
        (block * self.heads + head) * self.tile_bytes()
    }
    pub fn bytes_for_tokens(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.block) * self.heads * self.tile_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring() {
        let r = LocalRing { sink: 64, window: 1024 };
        assert_eq!(r.slot(10), 10);
        assert_eq!(r.slot(64), 64);
        assert_eq!(r.slot(64 + 1024), 64);
        assert!(r.resident(5, 100_000));
        assert!(r.resident(100_000 - 1023, 100_000));
        assert!(!r.resident(100_000 - 1024, 100_000));
    }

    #[test]
    fn lru_hits_fetch_cpu() {
        let mut c = HotCache::new(4, 64);
        let p = c.plan_step(&[1, 2, 3]);
        assert_eq!((p.hits.len(), p.fetch.len(), p.cpu.len()), (0, 3, 0));
        let p = c.plan_step(&[2, 3, 4, 5]); // 2,3 aciertos; 4 a ranura libre; 5 expulsa al 1
        assert_eq!(p.hits.len(), 2);
        assert_eq!(p.fetch.iter().map(|x| x.0).collect::<Vec<_>>(), vec![4, 5]);
        assert_eq!(p.fetch[1].2, 1); // el 5 expulsó al 1
        assert!(!c.contains(1));
        let p = c.plan_step(&[6, 7, 8, 9, 10]); // 5 bloques > 4 ranuras: el sobrante va a CPU
        assert_eq!((p.fetch.len(), p.cpu.len()), (4, 1));
        assert_eq!(c.len(), 4);
        let p = c.plan_step_budget(&[1, 2, 3, 6], 1); // 6 acierto; 1 promovido; 2 y 3 fuera de presupuesto
        assert_eq!((p.hits.len(), p.fetch.len(), p.cpu.len()), (1, 1, 2));
    }

    #[test]
    fn cold_layout() {
        let l = ColdLayout { block: 16, heads: 2, head_dim: 64 };
        assert_eq!(l.tile_bytes(), 2 * 16 * 64 + 128);
        assert_eq!(l.offset(1, 1), 3 * l.tile_bytes());
    }
}
