//! Caché caliente CLOCK en VRAM para bloques de 16 tokens de las capas `Memory`.
//!
//! Cada unidad (capa × cabeza KV) mantiene una `HotCache`: cada paso recibe la selección del índice; los
//! aciertos se atienden en GPU, hasta `max_fetch` fallos se promueven a ranuras libres/expulsadas (fijando
//! los bloques del paso para no expulsarlos entre sí) y el resto queda en el nivel en RAM (CPU AVX2).

pub const NIL: u32 = u32::MAX;
const CPU_SEEN: u32 = u32::MAX - 1;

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
/// lo que importa porque con decenas de unidades las tablas no caben en L2 y cada acceso aleatorio va a L3.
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
        self.map.get(b as usize).is_some_and(|&s| s < CPU_SEEN)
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

    /// Como `plan_step_budget`, reutilizando los vectores de `plan` (se vacían). Deduplica bloques repetidos.
    pub fn plan_into(&mut self, blocks: &[u32], max_fetch: usize, plan: &mut StepPlan) {
        plan.hits.clear();
        plan.fetch.clear();
        plan.cpu.clear();
        self.step = self.step.wrapping_add(1).max(1);
        let step = self.step;
        for &b in blocks {
            let s = self.map[b as usize];
            if s < CPU_SEEN {
                if self.pin[s as usize] == step {
                    continue;
                }
                self.refb[s as usize] = 1;
                self.pin[s as usize] = step;
                plan.hits.push((b, s));
            }
        }
        for &b in blocks {
            if self.map[b as usize] != NIL {
                continue;
            }
            if plan.fetch.len() >= max_fetch || self.cap == 0 {
                self.map[b as usize] = CPU_SEEN;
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
                None => {
                    self.map[b as usize] = CPU_SEEN;
                    plan.cpu.push(b);
                }
            }
        }
        for &b in &plan.cpu {
            self.map[b as usize] = NIL;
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn hot_cache_cap_zero_and_duplicates() {
        // cap = 0: nunca promueve y deduplica bloques repetidos en `cpu`
        let mut c0 = HotCache::new(0, 64);
        let p = c0.plan_step(&[5, 5, 2, 7, 2, 5]);
        assert!(p.hits.is_empty());
        assert!(p.fetch.is_empty());
        assert_eq!(p.cpu, vec![5, 2, 7]);
        assert_eq!(c0.len(), 0);
        assert!(!c0.contains(5));
        assert_eq!(c0.stats, (0, 0, 3));

        // cap > 0 con duplicados tanto en hits, como en fetch y en cpu (límite de promoción)
        let mut c = HotCache::new(4, 64);
        let p1 = c.plan_step(&[1, 1, 2, 2]);
        assert_eq!(p1.hits.len(), 0);
        assert_eq!(p1.fetch.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2]);
        assert!(p1.cpu.is_empty());

        let p2 = c.plan_step_budget(&[1, 1, 2, 3, 3, 4, 4, 5, 5], 1);
        assert_eq!(p2.hits.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(p2.fetch.iter().map(|x| x.0).collect::<Vec<_>>(), vec![3]);
        assert_eq!(p2.cpu, vec![4, 5]);
        assert!(c.contains(1) && c.contains(2) && c.contains(3));
        assert!(!c.contains(4) && !c.contains(5));
        assert_eq!(c.stats, (2, 3, 2));
    }
}
