//! CLI del motor.
//!   raycull plan [--ctx=262144] [--flows=1]       presupuesto de VRAM/RAM y cota de tokens/s por preset
//!   raycull load [--model=DIR]                     carga los pesos a VRAM y valida los nombres de tensores
//!   raycull generate --ref=results/ref_N.json [--dense=1|--preset=P] [--mode=graph|eager|legacy] [--tier=1]
//!   raycull compare --ref=results/ref_N.json [--a=vram:fp32[:full]] [--b=tier:fp32]   dos configuraciones con los mismos tokens
//!                    (KV vram|tier : prefill fp32|dense|sparse; tiercheck = alias con los valores por defecto)
//!   raycull longctx --file=py/data/long/niah_N_S.json [--prefill=sparse|dense] [--pkeep=0.05] [--vram=1] [--gen=24]
//!   raycull multineedle --file=py/data/long/multi_N_K_S.json [...]   una ingesta y una pregunta por aguja (rebobinando)
//!   raycull bench [--ctx=a,b] [--configs=densa,sparse-all,tier] [--modes=legacy,graph] [--hot=32768]
use raycull_cuda::{Gpu, Result};
use raycull_engine::model::{NeedleCapture, PrefillMode, ProbeTarget, Qwen2, StepProbe, TokIndexGpu, Q4_FILE};
use raycull_engine::tier::TierCfg;
use raycull_engine::{config::ModelConfig, plan, weights, EngineConfig, Preset, QWEN05_MEMORY_LAYERS};
use std::path::{Path, PathBuf};

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter().find_map(|a| a.strip_prefix(&format!("--{key}=")).map(|s| s.to_string()))
}

fn default_model() -> PathBuf {
    let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
    PathBuf::from(home).join(".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987")
}

/// Presupuestos fijos de bloques (--top-blocks en el decode, --ptop-blocks en el prefill disperso) y por capa:
/// --layer-blocks=8-22:256[,a-b:k…] (decode) y --layer-pblocks=… (prefill).
fn apply_budget(args: &[String], e: &mut EngineConfig) {
    if let Some(v) = arg(args, "top-blocks").and_then(|v| v.parse().ok()) { e.top_blocks = v; }
    if let Some(v) = arg(args, "ptop-blocks").and_then(|v| v.parse().ok()) { e.prefill_top_blocks = v; }
    for (key, prefill) in [("layer-blocks", false), ("layer-pblocks", true)] {
        if let Some(spec) = arg(args, key) {
            for part in spec.split(',') {
                let (r, k) = part.split_once(':').expect("--layer-blocks=a-b:k");
                let (a, b) = r.split_once('-').unwrap_or((r, r));
                e.set_layer_budget(a.parse().unwrap()..=b.parse().unwrap(), k.parse().unwrap(), prefill);
            }
        }
    }
    if let Some(spec) = arg(args, "k8-layers") {
        for part in spec.split(',').filter(|s| !s.is_empty()) {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            e.set_k8_layers(a.parse().unwrap()..=b.parse().unwrap());
        }
    }
    if let Some(v) = arg(args, "vram-layers").and_then(|v| v.parse().ok()) {
        e.vram_layers = Some(v);
    }
}

/// Dual Chunk Attention: --dca=on|off|auto (auto: si el modelo lo declara y el contexto pasa de un trozo);
/// --dca-chunk/--dca-local cambian los trozos (pruebas a escala pequeña).
fn apply_dca(args: &[String], q: &mut Qwen2, n_total: usize) -> raycull_cuda::Result<bool> {
    let mode = arg(args, "dca").unwrap_or_else(|| "auto".into());
    let over = match (arg(args, "dca-chunk"), arg(args, "dca-local")) {
        (Some(c), Some(l)) => Some((c.parse()?, l.parse()?)),
        _ => None,
    };
    let on = match mode.as_str() {
        "on" => true,
        "off" => false,
        _ => match (over, q.cfg.dca()) {
            (Some((c, l)), _) => n_total > c - l,
            (None, Some((c, l, _))) => n_total > c - l,
            _ => false,
        },
    };
    if on {
        q.enable_dca(over)?;
    }
    Ok(on)
}

/// Tokens por trozo de prefill (--cmax; 1024 por defecto con índice d=32, 2048 en otro caso).
fn cmax_arg(args: &[String], use_index: bool) -> usize {
    if let Some(v) = arg(args, "cmax").and_then(|v| v.parse().ok()) {
        return v;
    }
    if use_index && TokIndexGpu::peek_dim(&index_path(args)).unwrap_or(16) == 32 {
        1024
    } else {
        2048
    }
}

fn tier_cfg(args: &[String]) -> TierCfg {
    let d = TierCfg::default();
    TierCfg {
        hot_tokens: arg(args, "hot").and_then(|v| v.parse().ok()).unwrap_or(d.hot_tokens),
        promote_max: arg(args, "promote").and_then(|v| v.parse().ok()).unwrap_or(d.promote_max),
        threads: arg(args, "threads").and_then(|v| v.parse().ok()).unwrap_or(d.threads),
    }
}

fn index_path(args: &[String]) -> PathBuf {
    arg(args, "index").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("models/raycull_tokidx_qwen05_all24_d16.safetensors"))
}

/// Activa el índice jerárquico por sectores si se pasó `--sector-size=S` (> 0).
/// Opcionales: `--sector-topk=M` (512 por defecto) y `--ticket-index=PATH` (modo híbrido).
fn apply_sectors(args: &[String], gpu: &Gpu, q: &mut Qwen2) -> Result<Option<String>> {
    let sec_size: usize = match arg(args, "sector-size") {
        Some(v) => v.parse()?,
        None => {
            if arg(args, "sector-topk").is_some() || arg(args, "ticket-index").is_some() {
                return Err("--sector-topk / --ticket-index requieren --sector-size=S".into());
            }
            return Ok(None);
        }
    };
    if sec_size == 0 {
        return Ok(None);
    }
    let sec_topk: usize = arg(args, "sector-topk").and_then(|v| v.parse().ok()).unwrap_or(512);
    let ticket_path = arg(args, "ticket-index").map(PathBuf::from);
    q.enable_sectors(gpu, sec_size, sec_topk, ticket_path.as_deref())?;
    let ix = q.index.as_ref().unwrap();
    let sec = ix.sectors.as_ref().unwrap();
    let kind = if sec.ticket.is_some() {
        format!("híbrido tickets d={}→blks d={}", sec.di, ix.di)
    } else {
        format!("puro d={}", ix.di)
    };
    Ok(Some(format!(
        "sectores bbox {}/top{} ({kind}, tickets {:.1} MiB, índice {:.2} GiB)",
        sec.sec_size,
        sec.sec_topk,
        sec.ticket_bytes() as f64 / (1u64 << 20) as f64,
        gib(ix.vram_bytes() as f64),
    )))
}

/// Imprime aciertos de la caché caliente y coste de la CPU desde la última instantánea.
fn tier_report(q: &Qwen2, before: [u64; 7]) -> String {
    let Some(t) = &q.tier else { return String::new() };
    let a = t.stats.snapshot();
    let d: Vec<u64> = (0..7).map(|i| a[i] - before[i]).collect();
    let sel = (d[0] + d[1]).max(1);
    let nl = d[4].max(1) as f64;
    format!("aciertos {:.1} % · fallos a CPU {:.0}/capa · promovidos {:.0}/capa · CPU {:.0} µs/capa (pedido+LRU {:.0}, atención {:.0})",
        100.0 * d[0] as f64 / sel as f64, d[1] as f64 / nl, d[2] as f64 / nl, d[3] as f64 / 1e3 / nl, d[6] as f64 / 1e3 / nl, d[5] as f64 / 1e3 / nl)
}

/// Factor YaRN para un contexto de n tokens con un modelo de `native` posiciones (criterio de py/day2.py con
/// native = 32768): sin escalado si cabe; si no, la potencia de 2 que lo cubre.
fn yarn_for(n: usize, native: usize) -> f64 {
    if n <= native { 1.0 } else { 2f64.powi((usize::BITS - ((n - 1) / native).leading_zeros()) as i32) }
}

/// Cifras (tokens 15..24 de Qwen) de una secuencia generada.
fn digits(toks: &[u32]) -> String {
    toks.iter().filter(|&&t| (15..=24).contains(&t)).map(|&t| char::from(b'0' + (t - 15) as u8)).collect()
}

fn read_ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

/// Imprime el diagnóstico por capa/cabeza de un paso inspeccionado (`--probe=...` en `multineedle`).
fn print_needle_probe(
    ni: usize,
    needles: &[serde_json::Value],
    targets: &[ProbeTarget],
    got_digits: &str,
    hit: bool,
    sp: &StepProbe,
    g: usize,
) {
    let nd = &needles[ni];
    let want = nd["value"].as_str().unwrap_or("");
    let key = nd["key"].as_str().unwrap_or("?");
    let depth = 100.0 * nd["depth"].as_f64().unwrap_or(0.0);
    // Identifica qué otra aguja coincide con las cifras generadas (si falló); si acertó, usa el distractor
    // con mayor puntuación `q·k` medio en capas 12..=24.
    let dist_idx = needles.iter().enumerate()
        .find(|&(j, x)| j != ni && got_digits.starts_with(x["value"].as_str().unwrap_or("___")))
        .map(|(j, _)| j)
        .unwrap_or_else(|| {
            let mut best_j = (ni + 1) % needles.len();
            let mut best_s = f32::NEG_INFINITY;
            for j in 0..needles.len() {
                if j == ni { continue; }
                let mut sum = 0f32;
                for lp in &sp.layers {
                    if (12..=24).contains(&lp.layer) {
                        for hp in &lp.heads {
                            sum += hp.targets[j].qk_max;
                        }
                    }
                }
                if sum > best_s {
                    best_s = sum;
                    best_j = j;
                }
            }
            best_j
        });
    let dnd = &needles[dist_idx];
    let dkey = dnd["key"].as_str().unwrap_or("?");
    let dval = dnd["value"].as_str().unwrap_or("?");
    let ddepth = 100.0 * dnd["depth"].as_f64().unwrap_or(0.0);
    println!("  [PROBE aguja #{ni} '{key}' {depth:.1}% esperado={want} generado={got_digits} ({}) | blks={}..={}]",
        if hit { "OK" } else { "FALLO" }, targets[ni].b0, targets[ni].b1);
    println!("  [vs distractor #{dist_idx} '{dkey}' {ddepth:.1}% val={dval} | blks={}..={} | nb_far={}]",
        targets[dist_idx].b0, targets[dist_idx].b1, sp.nb);

    let mut total_h = 0usize;
    let mut tgt_in = 0usize;
    let mut dst_in = 0usize;
    let mut mid_h = 0usize;
    let mut mid_tgt_in = 0usize;
    let mut mid_dst_in = 0usize;
    let mut tgt_ranks = Vec::new();
    let mut dst_ranks = Vec::new();
    let mut mid_tgt_ranks = Vec::new();
    let mut mid_dst_ranks = Vec::new();
    // Contadores sobre cabezas activas sobre aguja/distractor (max(tgt_qk, dst_qk) >= topk_max - 2.0 en la misma q_head)
    let (mut c_miss_win, mut c_miss_low, mut c_in_loss, mut c_in_win) = (0usize, 0usize, 0usize, 0usize);

    println!("    L  hv   K | objetivo (tokidx + q·k)                      | distractor (tokidx + q·k)              | topK_max | veredicto");
    for lp in &sp.layers {
        let mid = (12..=24).contains(&lp.layer);
        for hp in &lp.heads {
            let te = &hp.targets[ni];
            let de = &hp.targets[dist_idx];
            total_h += 1;
            if te.in_topk { tgt_in += 1; }
            if de.in_topk { dst_in += 1; }
            tgt_ranks.push(te.rank);
            dst_ranks.push(de.rank);
            if mid {
                mid_h += 1;
                if te.in_topk { mid_tgt_in += 1; }
                if de.in_topk { mid_dst_in += 1; }
                mid_tgt_ranks.push(te.rank);
                mid_dst_ranks.push(de.rank);
            }
            // Cabeza Q local `best_j` con mayor ventaja de aguja o distractor respecto al fondo topK_max_by_q[j]
            let mut best_j = 0usize;
            let mut best_rel = f32::NEG_INFINITY;
            for j in 0..g {
                let rel = te.qk_by_q[j].max(de.qk_by_q[j]) - hp.topk_max_by_q[j];
                if rel > best_rel {
                    best_rel = rel;
                    best_j = j;
                }
            }
            let t_qk = te.qk_by_q[best_j];
            let d_qk = de.qk_by_q[best_j];
            let m_qk = hp.topk_max_by_q[best_j];
            let active = best_rel >= -2.0;
            let verdict = match (te.in_topk, t_qk >= d_qk) {
                (false, true) => { if active { c_miss_win += 1; } "INDEX_MISS_WOULD_WIN" }
                (false, false) => { if active { c_miss_low += 1; } "INDEX_MISS_LOWER_QK" }
                (true, false) => { if active { c_in_loss += 1; } "IN_TOPK_ATTN_LOSS" }
                (true, true) => { if active { c_in_win += 1; } "IN_TOPK_TARGET_WIN" }
            };
            if active || (12..=20).contains(&lp.layer) {
                println!(
                    "    L{:02} h{} {:>3} | {:>3} rk={:>5} idx={:+6.2}({:+6.2}) qk={:+6.2}(q{}) | {:>3} rk={:>5} qk={:+6.2}(mx {:+6.2}) | {:+7.2} | {}{}",
                    lp.layer, hp.kv_head, hp.k,
                    if te.in_topk { "IN" } else { "OUT" }, te.rank, te.idx_score, hp.thr_score, t_qk, best_j,
                    if de.in_topk { "IN" } else { "OUT" }, de.rank, d_qk, de.qk_max,
                    m_qk, verdict, if active { " *" } else { "" },
                );
            }
        }
    }
    tgt_ranks.sort_unstable();
    dst_ranks.sort_unstable();
    mid_tgt_ranks.sort_unstable();
    mid_dst_ranks.sort_unstable();
    let med = |v: &[usize]| if v.is_empty() { 0 } else { v[v.len() / 2] };
    println!("  [RESUMEN #{ni}] global: tgt IN {tgt_in}/{total_h} (rk med={}, mín={}), dst IN {dst_in}/{total_h} (rk med={}, mín={})",
        med(&tgt_ranks), tgt_ranks.first().copied().unwrap_or(0), med(&dst_ranks), dst_ranks.first().copied().unwrap_or(0));
    println!("  [RESUMEN #{ni}] capas 12–24: tgt IN {mid_tgt_in}/{mid_h} (rk med={}, mín={}), dst IN {mid_dst_in}/{mid_h} (rk med={}, mín={})",
        med(&mid_tgt_ranks), mid_tgt_ranks.first().copied().unwrap_or(0), med(&mid_dst_ranks), mid_dst_ranks.first().copied().unwrap_or(0));
    println!("  [RESUMEN #{ni}] cabezas activas (*, ΔtopK ≥ -2): INDEX_MISS_WOULD_WIN={c_miss_win} · INDEX_MISS_LOWER_QK={c_miss_low} · IN_TOPK_ATTN_LOSS={c_in_loss} · IN_TOPK_TARGET_WIN={c_in_win}");
}

/// Capas de memoria por defecto para RetrofitMem3/VariantB: las sondadas en Qwen2.5-0.5B o 3 capas centrales.
fn memory_layers_for(m: &ModelConfig) -> Vec<usize> {
    if m.num_hidden_layers == 24 && m.hidden_size == 896 {
        QWEN05_MEMORY_LAYERS.to_vec()
    } else {
        let mid = m.num_hidden_layers / 2;
        vec![mid.saturating_sub(2), mid, (mid + 2).min(m.num_hidden_layers.saturating_sub(1))]
    }
}

/// Bytes de pesos en VRAM para `raycull plan`: del fichero en disco (q4 descontando embed en RAM, o bf16)
/// o estimados en Q4 g128 desde `config.json` (o bf16 si `--bf16=1`). Devuelve `(vram_pesos, ram_embed)`.
fn weight_bytes_for(m: &ModelConfig, dir: &Path, force_bf16: bool) -> (f64, f64) {
    let q4p = dir.join(Q4_FILE);
    if !force_bf16 {
        if let Ok(md) = std::fs::metadata(&q4p) {
            let embed_bytes = m.estimated_embed_ram_bytes();
            return ((md.len() as f64 - embed_bytes).max(0.0), embed_bytes);
        }
    }
    if let Ok(md) = std::fs::metadata(dir.join("model.safetensors")) {
        return (md.len() as f64, 0.0);
    }
    if force_bf16 {
        let (h, i, l, v, d, nq, nkv) = (
            m.hidden_size as f64,
            m.intermediate_size as f64,
            m.num_hidden_layers as f64,
            m.vocab_size as f64,
            m.head_dim() as f64,
            m.num_attention_heads as f64,
            m.num_key_value_heads as f64,
        );
        let per_layer = h * (nq + 2.0 * nkv) * d + h * nq * d + 3.0 * h * i;
        let emb = v * h * if m.tie_word_embeddings { 1.0 } else { 2.0 };
        ((l * per_layer + emb) * 2.0, 0.0)
    } else {
        (m.estimated_q4_vram_bytes(), m.estimated_embed_ram_bytes())
    }
}

/// Informe de RAM real: pinned (arena + kst + klo opcional + pesos streaming + buzón) y, aparte, embedding en RAM normal si aplica.
fn ram_report(q: &Qwen2) -> String {
    let emb = q.embed_ram_bytes();
    let hw = q.host_weight_bytes;
    let total_pin = q.pinned_ram_bytes();
    let base = match &q.tier {
        Some(t) => {
            let mut parts = vec![
                format!("arena {:.2}", gib(t.arena.bytes as f64)),
                format!("kst {:.2}", gib(t.kst.bytes as f64)),
            ];
            if let Some(klo) = &t.arena_klo {
                parts.push(format!("k8 {:.2}", gib(klo.bytes as f64)));
            }
            if hw > 0 {
                parts.push(format!("pesos {:.2}", gib(hw as f64)));
            }
            format!("{:.2} GiB pinned ({})", gib(total_pin as f64), parts.join(" + "))
        }
        None if hw > 0 => format!("{:.2} GiB pinned (pesos streaming)", gib(hw as f64)),
        None => "0.00 GiB pinned".into(),
    };
    if emb > 0 {
        format!("{base} + embed {:.2} GiB", gib(emb as f64))
    } else {
        base
    }
}

fn gib(b: f64) -> f64 {
    b / (1u64 << 30) as f64
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn real_main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("plan");
    let model_arg = arg(&args, "model");
    let model_dir = model_arg.as_deref().map(PathBuf::from).unwrap_or_else(default_model);
    let m = model_arg
        .as_deref()
        .and_then(ModelConfig::by_name)
        .or_else(|| ModelConfig::load(&model_dir).ok())
        .unwrap_or_else(ModelConfig::qwen25_05b);
    let mem_layers = memory_layers_for(&m);
    match cmd {
        "plan" => {
            let flows: usize = arg(&args, "flows").and_then(|v| v.parse().ok()).unwrap_or(1);
            let ctxs: Vec<usize> = match arg(&args, "ctx") {
                Some(v) => v.split(',').map(|x| x.parse()).collect::<std::result::Result<Vec<_>, _>>()?,
                None => vec![16384, 65536, 262144, 1048576, 2097152],
            };
            let force_bf16 = arg(&args, "bf16").is_some();
            let (wbytes, emb_ram) = weight_bytes_for(&m, &model_dir, force_bf16);
            let idx_dim = arg(&args, "index")
                .and_then(|p| TokIndexGpu::peek_dim(Path::new(&p)).ok())
                .or_else(|| arg(&args, "index-dim").and_then(|v| v.parse().ok()))
                .unwrap_or(16);
            let hot_opt: Option<usize> = arg(&args, "hot").and_then(|v| v.parse().ok());
            let sec_sz_opt: usize = arg(&args, "sector-size").and_then(|v| v.parse().ok()).unwrap_or(0);
            let sec_topk_opt: usize = arg(&args, "sector-topk").and_then(|v| v.parse().ok()).unwrap_or(512);
            let tk_dim_opt: usize = arg(&args, "ticket-index")
                .and_then(|p| TokIndexGpu::peek_dim(Path::new(&p)).ok())
                .or_else(|| arg(&args, "ticket-dim").and_then(|v| v.parse().ok()))
                .unwrap_or(0);
            let vram_layers_opt: Option<usize> = arg(&args, "vram-layers").and_then(|v| v.parse().ok());
            let model_label = model_arg.as_deref().unwrap_or("default");
            let vl_note = match vram_layers_opt {
                Some(nv) if nv < m.num_hidden_layers => format!(" · --vram-layers={nv}/{}", m.num_hidden_layers),
                _ => String::new(),
            };
            println!(
                "Modelo ({model_label}): {} capas · {}Q/{}KV (G={}) × {} dims · pesos Q4/bf16 {:.2} GiB (+ embed RAM {:.2} GiB){} · {} flujo(s)",
                m.num_hidden_layers, m.num_attention_heads, m.num_key_value_heads, m.group(), m.head_dim(),
                gib(wbytes), gib(emb_ram), vl_note, flows
            );
            println!("Límites del equipo: VRAM WDDM ≤ 7.40 GiB · RAM útil ≤ 42.00 GiB (aviso pinned > 30.00 GiB)");
            let fmt_status = |p: &plan::Plan| -> String {
                let al = p.alerts(emb_ram);
                if al.is_empty() { "OK".into() } else { al.join(" | ") }
            };
            println!(
                "\n{:<30} {:>8} {:>9} {:>10} {:>10} {:>11} {:>8}  {}",
                "preset / modo índice", "ctx", "VRAM GiB", "RAM pin", "RAM tot", "lect./paso", "tok/s", "estado (8G VRAM / 48G RAM)"
            );
            for &ctx in &ctxs {
                let d = plan::dense_reference(&m, wbytes, ctx, flows);
                println!(
                    "{:<30} {:>8} {:>9.2} {:>10.2} {:>10.2} {:>9.0}MB {:>8.1}  {}",
                    "densa", ctx, gib(d.vram()), gib(d.ram()), gib(d.ram() + emb_ram),
                    d.step_bytes / 1e6, d.tokens_per_s(), fmt_status(&d)
                );
                // Base config común para sparse-all y variantes de índice
                let mut base = EngineConfig::preset(Preset::SparseAll, m.num_hidden_layers, &mem_layers);
                if let Some(h) = hot_opt { base.hot_tokens = h; }
                if let Some(k) = arg(&args, "keep") { base.keep = k.parse()?; }
                apply_budget(&args, &mut base);

                let mut variants: Vec<(String, EngineConfig)> = Vec::new();
                let mut detail_plan: Option<(String, plan::Plan)> = None;
                if sec_sz_opt > 0 {
                    let mut custom = base.clone();
                    custom.index_dim = idx_dim;
                    custom.sector_size = sec_sz_opt;
                    custom.sector_topk = sec_topk_opt;
                    custom.ticket_dim = tk_dim_opt;
                    let lbl = if tk_dim_opt > 0 && tk_dim_opt != idx_dim {
                        format!("sparse-all híb {sec_sz_opt}/{sec_topk_opt} d{tk_dim_opt}→{idx_dim}")
                    } else {
                        format!("sparse-all sec {sec_sz_opt}/{sec_topk_opt} (d={idx_dim})")
                    };
                    variants.push((lbl, custom));
                    if tk_dim_opt == 0 {
                        let mut custom_hyb = base.clone();
                        custom_hyb.index_dim = 16;
                        custom_hyb.sector_size = sec_sz_opt;
                        custom_hyb.sector_topk = sec_topk_opt;
                        custom_hyb.ticket_dim = 32;
                        variants.push((format!("sparse-all híb {sec_sz_opt}/{sec_topk_opt} d32→16"), custom_hyb));
                    }
                }
                let mut f16 = base.clone();
                f16.index_dim = 16;
                variants.push(("sparse-all plano d=16".into(), f16));

                let mut f32 = base.clone();
                f32.index_dim = 32;
                variants.push(("sparse-all plano d=32".into(), f32));

                let mut s32 = base.clone();
                s32.index_dim = 32;
                s32.sector_size = 64;
                s32.sector_topk = 512;
                variants.push(("sparse-all puro d=32 64/512".into(), s32));

                let mut hyb = base.clone();
                hyb.index_dim = 16;
                hyb.sector_size = 64;
                hyb.sector_topk = 512;
                hyb.ticket_dim = 32;
                variants.push(("sparse-all híbrido 64/512".into(), hyb));

                for (vi, (label, cfg_v)) in variants.into_iter().enumerate() {
                    let r = plan::plan(&m, &cfg_v, wbytes, ctx, flows);
                    println!(
                        "{:<30} {:>8} {:>9.2} {:>10.2} {:>10.2} {:>9.0}MB {:>8.1}  {}",
                        label, ctx, gib(r.vram()), gib(r.ram()), gib(r.ram() + emb_ram),
                        r.step_bytes / 1e6, r.tokens_per_s(), fmt_status(&r)
                    );
                    if vi == 0 && (vram_layers_opt.is_some() || arg(&args, "detail").is_some()) {
                        detail_plan = Some((label, r));
                    }
                }
                if let Some((lbl, dp)) = detail_plan {
                    println!("  Desglose [{lbl} @ ctx={ctx}]:");
                    for it in &dp.items {
                        if it.vram > 0.0 || it.ram > 0.0 {
                            println!("    - {:<48} VRAM {:>6.2} GiB · RAM pin {:>6.2} GiB", it.name, gib(it.vram), gib(it.ram));
                        }
                    }
                }
            }
            println!("\nValidación de presets (capas de memoria por defecto: {mem_layers:?}):");
            for p in Preset::ALL {
                let c = EngineConfig::preset(p, m.num_hidden_layers, &mem_layers);
                let (err, warn) = c.validate(&m, false, &mem_layers);
                let estado = if !err.is_empty() { format!("BLOQUEADO: {}", err.join("; ")) } else if !warn.is_empty() { format!("{} avisos (p.ej. {})", warn.len(), warn[0]) } else { "listo".into() };
                println!("  {:<15} {estado}", p.name());
            }
        }
        "load" => {
            let gpu = Gpu::new(0)?;
            let (free0, total) = gpu.mem_info()?;
            let t = std::time::Instant::now();
            let w = weights::Weights::load(&gpu, &model_dir.join("model.safetensors"))?;
            let dt = t.elapsed().as_secs_f64();
            let (free1, _) = gpu.mem_info()?;
            let missing: Vec<String> = weights::qwen2_expected(m.num_hidden_layers, m.tie_word_embeddings)
                .into_iter()
                .filter(|n| w.get(n).is_none())
                .collect();
            println!("{} tensores, {:.2} GiB en {:.2} s; VRAM usada {:.2} GiB (libre {:.2}/{:.2} GiB)",
                w.tensors.len(), gib(w.bytes as f64), dt, gib((free0 - free1) as f64), gib(free1 as f64), gib(total as f64));
            let dtype = w.get("model.embed_tokens.weight").map(|t| format!("{:?}", t.dtype)).unwrap_or_default();
            println!("tipo de los pesos: {dtype}; tensores esperados que faltan: {}", if missing.is_empty() { "ninguno".into() } else { missing.join(", ") });
        }
        "generate" => {
            // Valida el forward frente a una referencia de PyTorch (py/ref_dump.py) y mide el decode.
            let refp = arg(&args, "ref").ok_or("falta --ref=results/ref_N.json")?;
            let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&refp)?)?;
            let ids: Vec<u32> = r["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
            let want: Vec<u32> = r["gen"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
            let preset = arg(&args, "preset").and_then(|p| Preset::parse(&p)).unwrap_or(Preset::RetrofitMem3);
            let mut ecfg = EngineConfig::preset(preset, m.num_hidden_layers, &mem_layers);
            if arg(&args, "dense").is_some() {
                ecfg.layers = vec![raycull_engine::LayerPolicy::Dense; m.num_hidden_layers];
            }
            let gpu = Gpu::new(0)?;
            let (free0, _) = gpu.mem_info()?;
            let nmax = (ids.len() + 64).div_ceil(64) * 64;
            if let Some(k) = arg(&args, "keep") { ecfg.keep = k.parse()?; }
            apply_budget(&args, &mut ecfg);
            let keep = ecfg.keep;
            let kmax_ix = ecfg.kmax_for(nmax);
            let mode = arg(&args, "mode").unwrap_or_else(|| "graph".into());
            let pmode = arg(&args, "prefill").and_then(|p| PrefillMode::parse(&p)).unwrap_or(PrefillMode::Dense);
            let pkeep: f64 = arg(&args, "pkeep").and_then(|v| v.parse().ok()).unwrap_or(keep);
            let use_ix = arg(&args, "dense").is_none();
            let cmax = cmax_arg(&args, use_ix);
            let mut q = Qwen2::load(&gpu, &model_dir, ecfg, nmax, cmax)?;
            q.use_graph = mode == "graph";
            if use_ix {
                q.index = Some(TokIndexGpu::load_kmax(&gpu, &index_path(&args), nmax, cmax, kmax_ix)?);
                if let Some(info) = apply_sectors(&args, &gpu, &mut q)? {
                    println!("índice jerárquico: {info}");
                }
            }
            apply_dca(&args, &mut q, ids.len())?;
            let (free1, _) = gpu.mem_info()?;
            let t0 = std::time::Instant::now();
            let (mut next, _) = q.prefill_with(&gpu, &ids, pmode, pkeep)?;
            let t_pre = t0.elapsed().as_secs_f64();
            let logits = q.read_logits()?;
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
            let top: Vec<(usize, f32)> = idx[..5].iter().map(|&i| (i, logits[i])).collect();
            let rtop: Vec<(u64, f64)> = r["top5"].as_array().unwrap().iter().map(|x| (x[0].as_u64().unwrap(), x[1].as_f64().unwrap())).collect();
            let tiered = arg(&args, "tier").is_some();
            if tiered {
                q.enable_tier(&gpu, tier_cfg(&args), Some(ids.len()))?;
            }
            let st0 = q.tier.as_ref().map(|t| t.stats.snapshot()).unwrap_or_default();
            let mut got = vec![next];
            let t1 = std::time::Instant::now();
            for i in 0..want.len() - 1 {
                next = if mode == "legacy" && !tiered { q.forward(&[next], ids.len() + i)? } else { q.step(next, ids.len() + i)? };
                got.push(next);
            }
            let t_dec = t1.elapsed().as_secs_f64();
            if tiered {
                println!("dos niveles: {}", tier_report(&q, st0));
            }
            let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            println!("{} tokens de prompt · VRAM del modelo + caché {:.2} GiB · prefill {:.2} s ({:.0} tok/s) · decode {:.1} tok/s",
                ids.len(), gib((free0 - free1) as f64), t_pre, ids.len() as f64 / t_pre, (want.len() - 1) as f64 / t_dec);
            println!("top-5 Rust   : {:?}", top.iter().map(|(i, v)| format!("{i}:{v:.3}")).collect::<Vec<_>>());
            println!("top-5 PyTorch: {:?}", rtop.iter().map(|(i, v)| format!("{i}:{v:.3}")).collect::<Vec<_>>());
            println!("tokens voraces coincidentes con PyTorch: {same}/{} (respuesta esperada {}) · tokens atendidos en capas Memory: {:.1} %",
                want.len(), r["answer"], 100.0 * q.last_attended);
            if arg(&args, "print").is_some() {
                println!("tokens: {got:?}");
            }
        }
        "compare" | "tiercheck" => {
            // Dos configuraciones con los mismos tokens (continuación de PyTorch, forzada): coincidencia del
            // argmax, KL y diferencia de logits paso a paso. Configuración = "vram|tier:fp32|dense|sparse".
            let refp = arg(&args, "ref").ok_or("falta --ref=results/ref_N.json")?;
            let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&refp)?)?;
            let ids = read_ids(&r["ids"]);
            let want = read_ids(&r["gen"]);
            let gpu = Gpu::new(0)?;
            let nmax = (ids.len() + want.len() + 64).div_ceil(64) * 64;
            let cfgs = [arg(&args, "a").unwrap_or_else(|| "vram:fp32".into()), arg(&args, "b").unwrap_or_else(|| "tier:fp32".into())];
            let mut runs: Vec<(Vec<u32>, Vec<Vec<f32>>)> = Vec::new();
            for cfg in &cfgs {
                // kv:prefill[:full] — «full» = todas las capas densas (atención completa, la referencia del índice)
                let mut parts = cfg.split(':');
                let (kv, pm) = (parts.next().unwrap(), parts.next().ok_or("configuración: kv:prefill[:full]")?);
                let full = parts.next() == Some("full");
                let tiered = kv == "tier";
                let pmode = PrefillMode::parse(pm).ok_or("prefill: fp32|dense|sparse")?;
                let preset = arg(&args, "preset").and_then(|p| Preset::parse(&p)).unwrap_or(Preset::SparseAll);
                let mut ecfg = EngineConfig::preset(preset, m.num_hidden_layers, &mem_layers);
                if let Some(k) = arg(&args, "keep") { ecfg.keep = k.parse()?; }
                apply_budget(&args, &mut ecfg);
                if full {
                    ecfg.layers = vec![raycull_engine::LayerPolicy::Dense; m.num_hidden_layers];
                }
                let keep = ecfg.keep;
                let kmax_ix = ecfg.kmax_for(nmax);
                let pkeep: f64 = arg(&args, "pkeep").and_then(|v| v.parse().ok()).unwrap_or(keep);
                // con dos niveles y prefill de tensor cores el KV va directo al anillo + arena (sin caché completa)
                let native = tiered && pmode != PrefillMode::Fp32;
                let cmax = cmax_arg(&args, true);
                let mut q = Qwen2::load_opts(&gpu, &model_dir, ecfg, nmax, cmax, !native)?;
                q.index = Some(TokIndexGpu::load_kmax(&gpu, &index_path(&args), nmax, cmax, kmax_ix)?);
                apply_sectors(&args, &gpu, &mut q)?;
                apply_dca(&args, &mut q, ids.len())?;
                if native {
                    q.enable_tier(&gpu, tier_cfg(&args), None)?;
                }
                let (first, ps) = q.prefill_with(&gpu, &ids, pmode, pkeep)?;
                if tiered && !native {
                    q.enable_tier(&gpu, tier_cfg(&args), Some(ids.len()))?;
                }
                let st0 = q.tier.as_ref().map(|t| t.stats.snapshot()).unwrap_or_default();
                let (mut toks, mut logits) = (vec![first], Vec::new());
                for i in 0..want.len() - 1 {
                    toks.push(q.step(want[i], ids.len() + i)?);
                    logits.push(q.read_logits()?);
                }
                println!("{cfg:<14} prefill {:.2} s ({:.0} tok/s, lejano atendido {:.1} %) {}", ps.seconds, ps.tokens as f64 / ps.seconds,
                    100.0 * ps.far_kept, if tiered { tier_report(&q, st0) } else { String::new() });
                runs.push((toks, logits));
            }
            let (a, b) = (&runs[0], &runs[1]);
            let same = a.0.iter().zip(&b.0).filter(|(x, y)| x == y).count();
            let mut maxd = 0f32;
            let mut maxtop = 0f32;
            let (mut kl, mut dnll) = (0f64, 0f64);
            let mut kls = Vec::new();
            let lsm = |l: &[f32]| -> Vec<f64> {
                let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let z = l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
                l.iter().map(|&x| x as f64 - z).collect()
            };
            for (i, (la, lb)) in a.1.iter().zip(&b.1).enumerate() {
                let d = la.iter().zip(lb).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                maxd = maxd.max(d);
                let ia = la.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap().0;
                maxtop = maxtop.max((la[ia] - lb[ia]).abs());
                let (pa, pb) = (lsm(la), lsm(lb));
                let k1 = pa.iter().zip(&pb).map(|(x, y)| x.exp() * (x - y)).sum::<f64>();
                kls.push(k1);
                kl += k1;
                let next = want[i + 1] as usize;
                dnll += pa[next] - pb[next];
            }
            let n = a.1.len() as f64;
            println!("{} tokens de prompt · argmax igual en {same}/{} pasos (continuación forzada) · |Δlogit| máx {maxd:.3} (en el top-1: {maxtop:.3})",
                ids.len(), a.0.len());
            println!("KL(A‖B) media {:.5} nats · ΔNLL del token de referencia (B − A) {:+.4} nats/token", kl / n, dnll / n);
            println!("KL por paso: {}", kls.iter().map(|k| format!("{k:.3}")).collect::<Vec<_>>().join(" "));
            println!("A {:<12}: {:?}", cfgs[0], a.0);
            println!("B {:<12}: {:?}", cfgs[1], b.0);
        }
        "longctx" => {
            // Ingesta de un documento largo de texto real (py/long_prompt.py) y generación voraz con dos niveles.
            let file = arg(&args, "file").ok_or("falta --file=py/data/long/niah_N_S.json")?;
            let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file)?)?;
            let ids = read_ids(&r["ids"]);
            let answer = r["answer"].as_str().unwrap_or("").to_string();
            let ngen: usize = arg(&args, "gen").and_then(|v| v.parse().ok()).unwrap_or(24);
            let pmode = arg(&args, "prefill").and_then(|p| PrefillMode::parse(&p)).unwrap_or(PrefillMode::Sparse);
            let dense = arg(&args, "dense").is_some();
            let tiered = arg(&args, "vram").is_none() && !dense;
            let preset = arg(&args, "preset").and_then(|p| Preset::parse(&p)).unwrap_or(Preset::SparseAll);
            let mut ecfg = EngineConfig::preset(preset, m.num_hidden_layers, &mem_layers);
            if dense {
                ecfg.layers = vec![raycull_engine::LayerPolicy::Dense; m.num_hidden_layers];
            }
            if let Some(k) = arg(&args, "keep") { ecfg.keep = k.parse()?; }
            apply_budget(&args, &mut ecfg);
            let keep = ecfg.keep;
            let pkeep: f64 = arg(&args, "pkeep").and_then(|v| v.parse().ok()).unwrap_or(keep);
            let gpu = Gpu::new(0)?;
            // --nmax reserva la caché para más contexto que el prompt (prueba de que caben los búferes de 1M)
            let nmax = arg(&args, "nmax").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0).max((ids.len() + ngen + 64).div_ceil(64) * 64);
            let kmax_ix = ecfg.kmax_for(nmax);
            let (free0, _) = gpu.mem_info()?;
            let cmax = cmax_arg(&args, !dense);
            let mut q = Qwen2::load_opts(&gpu, &model_dir, ecfg, nmax, cmax, !tiered)?;
            if !dense {
                q.index = Some(TokIndexGpu::load_kmax(&gpu, &index_path(&args), nmax, cmax, kmax_ix)?);
                if let Some(info) = apply_sectors(&args, &gpu, &mut q)? {
                    println!("índice jerárquico: {info}");
                }
            }
            let dca_on = apply_dca(&args, &mut q, ids.len())?;
            // Con DCA sin YaRN; si el modelo trae rope_scaling propio (p. ej. llama3) y cabe en su contexto nativo, se conserva.
            let yarn = if let Some(y) = arg(&args, "yarn").and_then(|v| v.parse::<f64>().ok()) {
                q.set_yarn(y)?;
                y
            } else if dca_on {
                q.set_yarn(1.0)?;
                1.0
            } else if !matches!(q.cfg.rope_scaling_parsed(), raycull_engine::config::RopeScaling::None) && ids.len() <= m.max_position_embeddings {
                1.0
            } else {
                let y = yarn_for(ids.len(), m.max_position_embeddings);
                q.set_yarn(y)?;
                y
            };
            if tiered {
                q.enable_tier(&gpu, tier_cfg(&args), None)?;
            }
            let (free1, _) = gpu.mem_info()?;
            let (mut next, ps) = q.prefill_with(&gpu, &ids, pmode, pkeep)?;
            let (free2, _) = gpu.mem_info()?;
            let vram_dec = free0.saturating_sub(free2);
            let vram_peak = free0.saturating_sub(free1) + ps.buf_bytes;
            println!("{} tokens (aguja en {:.0} %) · YaRN ×{} · DCA {} · prefill {:?} {:.1} s ({:.0} tok/s, lejano atendido {:.1} %) · VRAM decode {:.2} GiB (pico ingesta {:.2}) · RAM {}",
                ids.len(), 100.0 * r["depth"].as_f64().unwrap_or(0.0), yarn, if dca_on { "sí" } else { "no" }, pmode, ps.seconds,
                ps.tokens as f64 / ps.seconds, 100.0 * ps.far_kept, gib(vram_dec as f64), gib(vram_peak as f64), ram_report(&q));
            let st0 = q.tier.as_ref().map(|t| t.stats.snapshot()).unwrap_or_default();
            let mut got = vec![next];
            let t1 = std::time::Instant::now();
            for i in 0..ngen - 1 {
                next = q.step(next, ids.len() + i)?;
                got.push(next);
            }
            let dt = t1.elapsed().as_secs_f64();
            let d = digits(&got);
            println!("decode {:.1} tok/s · {}", (ngen - 1) as f64 / dt, tier_report(&q, st0));
            println!("respuesta esperada {answer} · cifras generadas {d:?} · {}", if d.starts_with(&answer) { "RECUPERADA" } else { "fallo" });
            println!("tokens: {got:?}");
        }
        "multineedle" => {
            // Varias agujas en un mismo documento (py/long_multi.py): una sola ingesta y, por aguja, la pregunta
            // forzada token a token + generación voraz, rebobinando después a la posición final del documento.
            let file = arg(&args, "file").ok_or("falta --file=py/data/long/multi_N_K_S.json")?;
            let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file)?)?;
            let ids = read_ids(&r["ids"]);
            let needles = r["needles"].as_array().ok_or("sin 'needles'")?.clone();
            let questions: Vec<Vec<u32>> = r["questions"].as_array().ok_or("sin 'questions'")?.iter().map(read_ids).collect();
            let ngen: usize = arg(&args, "gen").and_then(|v| v.parse().ok()).unwrap_or(12);
            let pmode = arg(&args, "prefill").and_then(|p| PrefillMode::parse(&p)).unwrap_or(PrefillMode::Sparse);
            let mut ecfg = EngineConfig::preset(Preset::SparseAll, m.num_hidden_layers, &mem_layers);
            if let Some(k) = arg(&args, "keep") { ecfg.keep = k.parse()?; }
            apply_budget(&args, &mut ecfg);
            let pkeep: f64 = arg(&args, "pkeep").and_then(|v| v.parse().ok()).unwrap_or(ecfg.keep);
            let gpu = Gpu::new(0)?;
            let (free0, total_vram) = gpu.mem_info()?;
            let qmax = questions.iter().map(|q| q.len()).max().unwrap_or(0);
            let nmax = (ids.len() + qmax + ngen + 64).div_ceil(64) * 64;
            let kmax_ix = ecfg.kmax_for(nmax);
            let cmax = cmax_arg(&args, true);
            let mut q = Qwen2::load_opts(&gpu, &model_dir, ecfg, nmax, cmax, false)?;
            q.index = Some(TokIndexGpu::load_kmax(&gpu, &index_path(&args), nmax, cmax, kmax_ix)?);
            let sec_info = apply_sectors(&args, &gpu, &mut q)?;
            let dca_on = apply_dca(&args, &mut q, ids.len())?;
            let yarn = if let Some(y) = arg(&args, "yarn").and_then(|v| v.parse::<f64>().ok()) {
                q.set_yarn(y)?;
                y
            } else if dca_on {
                q.set_yarn(1.0)?;
                1.0
            } else if !matches!(q.cfg.rope_scaling_parsed(), raycull_engine::config::RopeScaling::None) && ids.len() <= m.max_position_embeddings {
                1.0
            } else {
                let y = yarn_for(ids.len(), m.max_position_embeddings);
                q.set_yarn(y)?;
                y
            };
            q.enable_tier(&gpu, tier_cfg(&args), None)?;
            let (free1, _) = gpu.mem_info()?;
            let (_, ps) = q.prefill_with(&gpu, &ids, pmode, pkeep)?;
            let (free2, _) = gpu.mem_info()?;
            let vram_dec = free0.saturating_sub(free2);
            let vram_peak = free0.saturating_sub(free1) + ps.buf_bytes;
            if let Some(info) = &sec_info {
                println!("índice jerárquico: {info}");
            }
            println!("{} tokens · {} agujas · DCA {} · YaRN ×{yarn} · ingesta {:.1} s ({:.0} tok/s) · VRAM decode {:.2} GiB (pico ingesta {:.2}, libre {:.2}/{:.2}) · RAM {}",
                ids.len(), needles.len(), if dca_on { "sí" } else { "no" }, ps.seconds, ps.tokens as f64 / ps.seconds,
                gib(vram_dec as f64), gib(vram_peak as f64), gib(free2 as f64), gib(total_vram as f64), ram_report(&q));
            let carry = q.index_carry_save()?;
            let n = ids.len();
            let sink = q.ecfg.sink;
            let block = q.ecfg.block;
            let probe_spec = arg(&args, "probe");
            let sector_sim = arg(&args, "sector-sim").is_some();
            let (only_probed, probe_all, probe_fail, probe_idxs): (bool, bool, bool, Vec<usize>) = match &probe_spec {
                None => (false, false, false, Vec::new()),
                Some(s) => {
                    let (only, rest) = match s.strip_prefix("only:") {
                        Some(r) => (true, r),
                        None => (false, s.as_str()),
                    };
                    let mut all = false;
                    let mut fail = false;
                    let mut idxs = Vec::new();
                    for tok in rest.split(',').filter(|x| !x.is_empty()) {
                        match tok {
                            "all" => all = true,
                            "fail" => fail = true,
                            _ => idxs.push(tok.parse::<usize>()?),
                        }
                    }
                    (only, all, fail, idxs)
                }
            };
            let targets: Vec<ProbeTarget> = if probe_spec.is_some() || sector_sim {
                needles.iter().enumerate().map(|(ni, nd)| {
                    let p = nd["pos"].as_u64().unwrap_or(0) as usize;
                    let b0 = p.saturating_sub(5).saturating_sub(sink) / block;
                    let b1 = (p + 7).saturating_sub(sink) / block;
                    ProbeTarget {
                        name: format!("#{ni} {}", nd["key"].as_str().unwrap_or("?")),
                        b0,
                        b1,
                    }
                }).collect()
            } else {
                Vec::new()
            };
            let sector_bank = if sector_sim {
                let t_sb = std::time::Instant::now();
                let bank = q.build_sector_bank(n)?;
                eprintln!("  [sector-sim] banco jerárquico (64/128/256/512/1024) construido en {:.2} s", t_sb.elapsed().as_secs_f64());
                Some(bank)
            } else {
                None
            };
            let mut sector_caps: Vec<NeedleCapture> = Vec::new();
            let (mut ok, mut run_cnt, mut steps, mut tsteps) = (0usize, 0usize, 0usize, 0f64);
            let st0 = q.tier.as_ref().map(|t| t.stats.snapshot()).unwrap_or_default();
            for (ni, (nd, qs)) in needles.iter().zip(&questions).enumerate() {
                let explicit_probe = probe_all || probe_idxs.contains(&ni);
                if only_probed && !explicit_probe {
                    continue;
                }
                run_cnt += 1;
                q.index_carry_restore(&carry)?;
                let t0 = std::time::Instant::now();
                let mut pos = n;
                let mut next = 0;
                for &t in qs {
                    next = q.step(t, pos)?;
                    pos += 1;
                }
                let first_out = next;
                let mut got = vec![next];
                let mut sp = None;
                let mut cap_tokidx = None;
                for gi in 0..ngen - 1 {
                    if gi == 0 && explicit_probe {
                        let (tok, rep) = q.step_probe(next, pos, &targets)?;
                        next = tok;
                        sp = Some(rep);
                    } else if gi == 0 && sector_sim {
                        let (tok, cap) = q.step_capture_tokidx(next, pos)?;
                        next = tok;
                        cap_tokidx = Some(cap);
                    } else {
                        next = q.step(next, pos)?;
                    }
                    pos += 1;
                    got.push(next);
                }
                let dt = t0.elapsed().as_secs_f64();
                steps += qs.len() + ngen - 1;
                tsteps += dt;
                let want = nd["value"].as_str().unwrap_or("");
                let d = digits(&got);
                let hit = d.starts_with(want);
                ok += hit as usize;
                println!("  profundidad {:>5.1} % · esperado {want} · cifras {d:<12} · {}", 100.0 * nd["depth"].as_f64().unwrap_or(0.0),
                    if hit { "RECUPERADA" } else { "fallo" });
                if let Some(tokidx) = cap_tokidx {
                    let winning_distractor = if hit {
                        None
                    } else {
                        needles.iter().enumerate()
                            .find(|&(j, x)| j != ni && d.starts_with(x["value"].as_str().unwrap_or("___")))
                            .map(|(j, _)| j)
                    };
                    sector_caps.push(NeedleCapture { needle_idx: ni, hit, winning_distractor, tokidx });
                }
                if probe_fail && !hit && sp.is_none() {
                    q.index_carry_restore(&carry)?;
                    let mut p2 = n;
                    for &t in qs {
                        q.step(t, p2)?;
                        p2 += 1;
                    }
                    let (_, rep) = q.step_probe(first_out, p2, &targets)?;
                    sp = Some(rep);
                }
                if let Some(rep) = &sp {
                    print_needle_probe(ni, &needles, &targets, &d, hit, rep, q.dims.g);
                }
            }
            println!("aciertos {ok}/{run_cnt} · {:.1} tok/s en preguntas y respuestas · {}", steps as f64 / tsteps, tier_report(&q, st0));
            if let Some(bank) = &sector_bank {
                bank.evaluate_and_print(&sector_caps, &targets);
            }
        }
        "bench" => {
            // Velocidad de decode a contexto largo con KV sintético (sin prefill).
            //   configs: densa | retrofit-mem3 | sparse-all | tier (sparse-all con KV en dos niveles)
            //   modes:   legacy (forward kernel a kernel, E2) | eager (paso estático sin grafo) | graph (E4)
            let ctxs: Vec<usize> = match arg(&args, "ctx") {
                Some(v) => v.split(',').map(|x| x.parse().unwrap()).collect(),
                None => vec![16384, 131072, 262144],
            };
            let configs: Vec<String> = arg(&args, "configs").unwrap_or_else(|| "densa,sparse-all".into()).split(',').map(String::from).collect();
            let modes: Vec<String> = arg(&args, "modes").unwrap_or_else(|| "legacy,graph".into()).split(',').map(String::from).collect();
            let steps: usize = arg(&args, "steps").and_then(|v| v.parse().ok()).unwrap_or(32);
            let warm: usize = arg(&args, "warm").and_then(|v| v.parse().ok()).unwrap_or(8);
            let gpu = Gpu::new(0)?;
            println!("{:<15} {:<7} {:>8} {:>9} {:>9} {:>9} {:>8}  {}", "configuración", "modo", "ctx", "tok/s", "ms/paso", "VRAM GiB", "RAM GiB", "nivel en RAM");
            for &ctx in &ctxs {
                for name in &configs {
                    for mode in &modes {
                        let tiered = name == "tier";
                        if tiered && mode == "legacy" {
                            continue;
                        }
                        let pname = if tiered { "sparse-all" } else { name.as_str() };
                        let mut ecfg = EngineConfig::preset(Preset::parse(pname).unwrap_or(Preset::RetrofitMem3), m.num_hidden_layers, &mem_layers);
                        if name == "densa" {
                            ecfg.layers = vec![raycull_engine::LayerPolicy::Dense; m.num_hidden_layers];
                        }
                        if let Some(k) = arg(&args, "keep") { ecfg.keep = k.parse()?; }
                        let nmax = (ctx + warm + steps + 64).div_ceil(64) * 64;
                        let (free0, _) = gpu.mem_info()?;
                        apply_budget(&args, &mut ecfg);
                        let kmax_ix = ecfg.kmax_for(nmax);
                        let mut q = match Qwen2::load_opts(&gpu, &model_dir, ecfg, nmax, 64, !tiered) {
                            Ok(q) => q,
                            Err(e) => {
                                println!("{name:<15} {mode:<7} {ctx:>8}  no cabe: {e}");
                                continue;
                            }
                        };
                        q.use_graph = mode == "graph";
                        if name != "densa" {
                            q.index = Some(TokIndexGpu::load_kmax(&gpu, &index_path(&args), nmax, 64, kmax_ix)?);
                            if mode != "legacy" {
                                apply_sectors(&args, &gpu, &mut q)?;
                            }
                        }
                        if mode != "legacy" {
                            apply_dca(&args, &mut q, ctx)?;
                        }
                        if tiered {
                            if let Err(e) = q.enable_tier(&gpu, tier_cfg(&args), None) {
                                println!("{name:<15} {mode:<7} {ctx:>8}  no cabe: {e}");
                                continue;
                            }
                        }
                        q.fill_synthetic(&gpu)?;
                        let (free1, _) = gpu.mem_info()?;
                        let ram = q.pinned_ram_bytes() as f64;
                        let emb_note = if q.embed_ram_bytes() > 0 { format!(" (+emb {:.2})", gib(q.embed_ram_bytes() as f64)) } else { String::new() };
                        let vl_note = if !q.host_layers.is_empty() {
                            format!(" [vram {}/{}]", q.layers.len(), q.dims.nl)
                        } else {
                            String::new()
                        };
                        let mut t = 1234u32;
                        let run = |q: &mut Qwen2, pos: usize, t: u32| -> raycull_cuda::Result<u32> {
                            if mode == "legacy" { q.forward(&[t % 50000 + 100], pos) } else { q.step(t % 50000 + 100, pos) }
                        };
                        for i in 0..warm {
                            t = run(&mut q, ctx + i, t)?;
                        }
                        let st0 = q.tier.as_ref().map(|t| t.stats.snapshot()).unwrap_or_default();
                        let t0 = std::time::Instant::now();
                        for i in 0..steps {
                            t = run(&mut q, ctx + warm + i, t)?;
                        }
                        let dt = t0.elapsed().as_secs_f64() / steps as f64;
                        println!("{name:<15} {mode:<7} {ctx:>8} {:>9.1} {:>9.2} {:>9.2} {:>8.2}{}  {}{}", 1.0 / dt, dt * 1e3,
                            gib(free0.saturating_sub(free1) as f64), gib(ram), emb_note, tier_report(&q, st0), vl_note);
                    }
                }
            }
        }
        other => return Err(format!("subcomando desconocido: {other}").into()),
    }
    Ok(())
}
