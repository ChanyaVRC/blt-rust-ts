//! `blt-cli` / `blt-rust-ts` CLI library: pack, inspect, verify, and pure-Rust native code repair.

#![forbid(unsafe_code)]

pub mod anticheat;
pub mod api_guard;
pub mod config;
pub mod hunk;
pub mod repair;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use blt_bytes::decode_bytes;
use blt_infer::{NoopBanMode, QuantMode};
use blt_packer::{
    BltShard, FilterConfig, MultiShardConfig, PackerConfig, build_samples_from_files,
    collect_source_files, inspect_directory, pack_dataset_to_dir,
};
use blt_verifier::{Language, SystemCommandRunner, VerifyConfig, verify_workspace};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;

use crate::api_guard::ApiGuardMode;
use crate::config::{render_doctor_human, run_doctor};
use crate::hunk::SpanSnapMode;
use crate::repair::{
    ModelPreset, RepairOptions, render_batch_human, render_single_human, run_eval_jsonl,
    run_repair_targets,
};

#[derive(Debug, Parser)]
#[command(
    name = "blt-cli",
    version,
    about = "BLT-RustTS pure-Rust CLI: static-shape packing, .bltshard inspection, RLVR verification, and native 500M code repair"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Collect Rust/TS files, format <|file|> & FIM samples, and write static-shape `.bltshard` file(s).
    Pack {
        /// Input repository or directory containing Rust/TypeScript source files (repeatable).
        #[arg(long, required = true)]
        input: Vec<PathBuf>,
        /// Output path for a single `.bltshard` file (mutually exclusive with `--output-dir`).
        #[arg(
            long,
            conflicts_with = "output_dir",
            required_unless_present = "output_dir"
        )]
        output: Option<PathBuf>,
        /// Output directory for multi-shard `shard_00000.bltshard` files and `manifest.json`.
        #[arg(long, conflicts_with = "output", required_unless_present = "output")]
        output_dir: Option<PathBuf>,
        /// Maximum number of samples per `.bltshard` file in `--output-dir` mode.
        #[arg(long, default_value_t = 512)]
        max_samples_per_shard: usize,
        /// Deterministic repository-level validation split ratio in `[0.0, 1.0)` (for `--output-dir`).
        #[arg(long, default_value_t = 0.0)]
        val_ratio: f64,
        /// Fixed byte sequence length per sample (`L_bytes`).
        #[arg(long, default_value_t = 16_384)]
        l_bytes: usize,
        /// Fixed patch capacity per sample (`L_patches <= 65535`).
        #[arg(long, default_value_t = 3_072)]
        l_patches: usize,
        /// Maximum bytes per patch (`1..=16`).
        #[arg(long, default_value_t = 16)]
        max_patch_len: usize,
        /// Fraction of files formatted as Fill-in-the-Middle (`0.0..=1.0`).
        #[arg(long, default_value_t = 0.2)]
        fim_ratio: f64,
        /// Deterministic PRNG seed for FIM sampling and train/val splitting.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Minimum source file byte length filter.
        #[arg(long, default_value_t = 32)]
        min_bytes: usize,
        /// Entropy threshold `tau` for fallback/external patching.
        #[arg(long, default_value_t = 1.6)]
        entropy_threshold: f32,
        /// Monotonic entropy delta threshold `delta_tau`.
        #[arg(long, default_value_t = 0.8)]
        delta_threshold: f32,
    },
    /// Inspect a `.bltshard` file or directory of shards and verify all XLA static-shape invariants.
    Inspect {
        /// Path to a `.bltshard` file or directory containing `.bltshard` files.
        path: PathBuf,
        /// Output inspection report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Run RLVR verification (`cargo check/clippy/test` or `tsc/oxlint/vitest`) and output JSON + `<|diag|>`.
    Verify {
        /// Workspace root directory.
        #[arg(long)]
        workspace: PathBuf,
        /// Target language (`rust`, `ts`, or `auto`).
        #[arg(long, value_enum, default_value_t = LangArg::Auto)]
        lang: LangArg,
        /// Per-command timeout in seconds.
        #[arg(long, default_value_t = 120)]
        timeout_secs: u64,
        /// Optional baseline warning count before edits (for reward delta).
        #[arg(long)]
        warnings_before: Option<usize>,
        /// Optional number of changed diff lines (for minimal-diff reward).
        #[arg(long)]
        diff_lines: Option<usize>,
        /// Optional output file path to write raw `<|diag|>` protocol bytes.
        #[arg(long)]
        diag_out: Option<PathBuf>,
    },
    /// Native pure-Rust 500M BLT `LoomFormer` automatic code repair (zero Python, zero WSL, 0 MiB VRAM).
    Repair {
        /// Path(s) to `.rs`/`.ts` file(s) or directory(ies) to diagnose and repair.
        #[arg(required_unless_present = "eval_jsonl")]
        files: Vec<PathBuf>,
        /// Built-in 500M model preset (`phase10` [default], `phase7b`, `phase9`, `rft-r2`, `surgery`, `ortho`, or `phase7`).
        #[arg(long, value_enum, default_value_t = PresetArg::Phase10)]
        preset: PresetArg,
        /// Weight quantization mode (`q8` [default], `bf16`, or `q4`; auto-caches `.bltq` alongside `.bltw`).
        #[arg(long, value_enum, default_value_t = QuantArg::Q8)]
        quant: QuantArg,
        /// CPU inference worker threads (defaults to physical single-CCD sweet spot, capped at 8).
        #[arg(long)]
        threads: Option<usize>,
        /// Explicit path to a 500M `.bltw` weights archive (overrides `--preset`).
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Path to 30M entropy patcher `.bltw` archive (auto-detected by default; pass `none` to disable).
        #[arg(long)]
        entropy_weights: Option<String>,
        /// Directory containing `.bltw`/`.bltq` fast-weights caches (auto-resolved via CLI -> env -> config.toml -> CWD).
        #[arg(long = "cache-dir", alias = "fast-weights-dir")]
        fast_weights_dir: Option<PathBuf>,
        /// Number of candidates (`1` = greedy; `>1` = KV-shared Best-of-K with seeded temperature sampling + verifier rerank; default: Adaptive `4`).
        #[arg(long, default_value_t = 4)]
        k: usize,
        /// Enable Adaptive Best-of-K early exit (default ON: stop after candidate 0 if clean pass).
        #[arg(long, conflicts_with = "no_adaptive_k")]
        adaptive_k: bool,
        /// Disable Adaptive Best-of-K early exit (always generate all `k` candidates).
        #[arg(long, conflicts_with = "adaptive_k")]
        no_adaptive_k: bool,
        /// Public API signature guard (`prefer` [default], `strict`, or `off`).
        #[arg(long, value_enum, default_value_t = ApiGuardArg::Prefer)]
        api_guard: ApiGuardArg,
        /// Safe unique intra-line span snap mode (`edge` [default], `auto`, or `off`).
        #[arg(long, value_enum, conflicts_with = "no_span_snap")]
        span_snap: Option<SpanSnapArg>,
        /// Disable safe unique intra-line span snapping (equivalent to `--span-snap off`).
        #[arg(long, conflicts_with = "span_snap")]
        no_span_snap: bool,
        /// Number of `<|diag|>` feedback repair turns (`1` = single-turn; `2`+ = iterative compiler-feedback repair).
        #[arg(long, default_value_t = 1)]
        turns: usize,
        /// Enable decoder-side `noop_span` ban constraint (uses `--noop-ban-strategy` if specified, else default).
        #[arg(long, conflicts_with = "no_ban_noop")]
        ban_noop: bool,
        /// Disable decoder-side `noop_span` ban constraint (unconstrained baseline decoding).
        #[arg(long, conflicts_with = "ban_noop")]
        no_ban_noop: bool,
        /// Decoder-side `noop_span` ban strategy (`off`, `fsm`, `rollback`, `rollback-fsm`).
        #[arg(long, value_enum)]
        noop_ban_strategy: Option<NoopBanArg>,
        /// Sampling temperature for candidates `2..=k` when `--k > 1`.
        #[arg(long, default_value_t = 0.65)]
        temperature: f32,
        /// Nucleus sampling `top-p` for candidates `2..=k`.
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// Base PRNG seed for Best-of-K sampling.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Maximum generated Hunk Diff bytes per candidate.
        #[arg(long, default_value_t = 160)]
        max_new_bytes: usize,
        /// Preview verified patch and diff without modifying files (default).
        #[arg(long, conflicts_with = "apply")]
        dry_run: bool,
        /// Atomically apply verified 0-cheat patches to target file(s).
        #[arg(long, conflicts_with = "dry_run")]
        apply: bool,
        /// Save `<file>.bak` before modifying target file(s) with `--apply`.
        #[arg(long)]
        backup: bool,
        /// Stop Best-of-K early once a clean 0-cheat passing candidate (`min_diff >= 0.85`) is found.
        #[arg(long)]
        early_stop: bool,
        /// Custom compiler/check command (`{file}` is replaced with checked temp copy path).
        #[arg(long)]
        check_cmd: Option<String>,
        /// Per-invocation compiler timeout in seconds.
        #[arg(long, default_value_t = 20)]
        compile_timeout_secs: u64,
        /// Emit machine-readable JSON output to stdout.
        #[arg(long)]
        json: bool,
        /// Optional held-out `RepairTask` JSONL file (e.g. Existing 64) for native benchmark evaluation.
        #[arg(long)]
        eval_jsonl: Option<PathBuf>,
        /// Optional path to write JSON report (especially useful with `--eval-jsonl`).
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    /// Inspect `blt-cli` version, defaults, resolved weights/.bltq caches, and `rustc`/`tsc` availability.
    Doctor {
        /// Built-in 500M model preset to check (`phase10` [default], `phase7b`, `phase9`, `rft-r2`, `surgery`, `ortho`, or `phase7`).
        #[arg(long, value_enum, default_value_t = PresetArg::Phase10)]
        preset: PresetArg,
        /// Weight quantization mode to check (`q8` [default], `bf16`, or `q4`).
        #[arg(long, value_enum, default_value_t = QuantArg::Q8)]
        quant: QuantArg,
        /// Explicit path to a 500M `.bltw` weights archive (overrides `--preset`).
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Path to 30M entropy patcher `.bltw` archive (auto-detected by default; pass `none` to disable).
        #[arg(long)]
        entropy_weights: Option<String>,
        /// Explicit directory containing `.bltw`/`.bltq` fast-weights caches.
        #[arg(long = "cache-dir", alias = "fast-weights-dir")]
        cache_dir: Option<PathBuf>,
        /// Emit machine-readable JSON output to stdout.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum LangArg {
    Rust,
    Ts,
    Auto,
}

impl From<LangArg> for Language {
    fn from(value: LangArg) -> Self {
        match value {
            LangArg::Rust => Self::Rust,
            LangArg::Ts => Self::TypeScript,
            LangArg::Auto => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PresetArg {
    #[value(name = "phase10")]
    Phase10,
    #[value(name = "phase7b")]
    Phase7b,
    #[value(name = "phase9")]
    Phase9,
    #[value(name = "rft-r2")]
    RftR2,
    #[value(name = "surgery")]
    Surgery,
    #[value(name = "ortho")]
    Ortho,
    #[value(name = "phase7")]
    Phase7,
}

impl From<PresetArg> for ModelPreset {
    fn from(value: PresetArg) -> Self {
        match value {
            PresetArg::Phase10 => Self::Phase10,
            PresetArg::Phase7b => Self::Phase7b,
            PresetArg::Phase9 => Self::Phase9,
            PresetArg::RftR2 => Self::RftR2,
            PresetArg::Surgery => Self::Surgery,
            PresetArg::Ortho => Self::Ortho,
            PresetArg::Phase7 => Self::Phase7,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum QuantArg {
    #[value(name = "bf16")]
    Bf16,
    #[value(name = "q8")]
    Q8,
    #[value(name = "q4")]
    Q4,
}

impl From<QuantArg> for QuantMode {
    fn from(value: QuantArg) -> Self {
        match value {
            QuantArg::Bf16 => Self::Bf16,
            QuantArg::Q8 => Self::Q8,
            QuantArg::Q4 => Self::Q4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ApiGuardArg {
    #[value(name = "prefer")]
    Prefer,
    #[value(name = "strict")]
    Strict,
    #[value(name = "off")]
    Off,
}

impl From<ApiGuardArg> for ApiGuardMode {
    fn from(value: ApiGuardArg) -> Self {
        match value {
            ApiGuardArg::Prefer => Self::Prefer,
            ApiGuardArg::Strict => Self::Strict,
            ApiGuardArg::Off => Self::Off,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SpanSnapArg {
    #[value(name = "off")]
    Off,
    #[value(name = "edge")]
    Edge,
    #[value(name = "auto")]
    Auto,
}

impl From<SpanSnapArg> for SpanSnapMode {
    fn from(value: SpanSnapArg) -> Self {
        match value {
            SpanSnapArg::Off => Self::Off,
            SpanSnapArg::Edge => Self::Edge,
            SpanSnapArg::Auto => Self::Auto,
        }
    }
}

/// Default safe unique intra-line span snap mode when neither `--span-snap` nor `--no-span-snap` is passed.
pub const DEFAULT_SPAN_SNAP_MODE: SpanSnapMode = SpanSnapMode::Edge;

fn resolve_span_snap_mode(no_span_snap: bool, span_snap: Option<SpanSnapArg>) -> SpanSnapMode {
    if no_span_snap {
        return SpanSnapMode::Off;
    }
    span_snap.map_or(DEFAULT_SPAN_SNAP_MODE, SpanSnapMode::from)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum NoopBanArg {
    #[value(name = "off")]
    Off,
    #[value(name = "fsm")]
    Fsm,
    #[value(name = "rollback")]
    Rollback,
    #[value(name = "rollback-fsm")]
    RollbackFsm,
}

impl From<NoopBanArg> for NoopBanMode {
    fn from(value: NoopBanArg) -> Self {
        match value {
            NoopBanArg::Off => Self::Off,
            NoopBanArg::Fsm => Self::FsmTerminatorBan,
            NoopBanArg::Rollback => Self::MinMarginRollback,
            NoopBanArg::RollbackFsm => Self::RollbackWithFsm,
        }
    }
}

/// Default `noop_span` ban strategy when `--ban-noop` is active.
pub const DEFAULT_NOOP_BAN_STRATEGY: NoopBanMode = NoopBanMode::MinMarginRollback;
/// Default `noop_span` ban mode when neither `--ban-noop` nor `--no-ban-noop` is passed.
/// Promoted to Strategy B (`MinMarginRollback`) per 128-task local ablation (`68 -> 69/128` Full Behavioral,
/// `79 -> 80/128` Compile+AC, `noop_span 24 -> 0`, `0/128` cheat). Pass `--no-ban-noop` to disable.
pub const DEFAULT_NOOP_BAN_MODE: NoopBanMode = NoopBanMode::MinMarginRollback;

fn resolve_noop_ban_mode(
    ban_noop: bool,
    no_ban_noop: bool,
    strategy: Option<NoopBanArg>,
) -> NoopBanMode {
    if no_ban_noop {
        return NoopBanMode::Off;
    }
    if let Some(s) = strategy {
        return s.into();
    }
    if ban_noop {
        return DEFAULT_NOOP_BAN_STRATEGY;
    }
    DEFAULT_NOOP_BAN_MODE
}

#[derive(Debug, Serialize)]
struct VerifyCliOutput {
    report: blt_verifier::VerificationReport,
    diag_protocol_text: String,
    diag_byte_len: usize,
}

/// Shared CLI entry point invoked by both `blt-rust-ts` and `blt-cli`.
pub fn main_entry() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(2)
        }
    }
}

#[allow(clippy::too_many_lines)]
fn run(cli: Cli) -> Result<ExitCode, String> {
    match cli.command {
        Commands::Pack {
            input,
            output,
            output_dir,
            max_samples_per_shard,
            val_ratio,
            l_bytes,
            l_patches,
            max_patch_len,
            fim_ratio,
            seed,
            min_bytes,
            entropy_threshold,
            delta_threshold,
        } => {
            let filter_cfg = FilterConfig {
                min_bytes,
                ..FilterConfig::default()
            };
            let packer_cfg = PackerConfig {
                l_bytes,
                l_patches,
                max_patch_len,
                entropy_threshold,
                delta_threshold,
            };
            if let Some(dir) = output_dir {
                let multi_cfg = MultiShardConfig {
                    max_samples_per_shard,
                    fim_ratio,
                    val_ratio,
                    seed,
                };
                run_pack_dir(&input, &dir, &filter_cfg, &packer_cfg, &multi_cfg)
            } else if let Some(out_file) = output {
                if val_ratio > 0.0 {
                    return Err("--val-ratio is only supported with --output-dir".to_string());
                }
                run_pack_single(&input, &out_file, &filter_cfg, &packer_cfg, fim_ratio, seed)
            } else {
                Err("either --output or --output-dir must be specified".to_string())
            }
        }
        Commands::Inspect { path, json } => run_inspect(&path, json),
        Commands::Verify {
            workspace,
            lang,
            timeout_secs,
            warnings_before,
            diff_lines,
            diag_out,
        } => run_verify(
            &workspace,
            lang.into(),
            timeout_secs,
            warnings_before,
            diff_lines,
            diag_out,
        ),
        Commands::Repair {
            files,
            preset,
            quant,
            threads,
            weights,
            entropy_weights,
            fast_weights_dir,
            k,
            adaptive_k: _,
            no_adaptive_k,
            api_guard,
            span_snap,
            no_span_snap,
            turns,
            ban_noop,
            no_ban_noop,
            noop_ban_strategy,
            temperature,
            top_p,
            seed,
            max_new_bytes,
            dry_run: _,
            apply,
            backup,
            early_stop,
            check_cmd,
            compile_timeout_secs,
            json,
            eval_jsonl,
            out_json,
        } => {
            configure_rayon_threads(threads);
            let opts = RepairOptions {
                preset: preset.into(),
                quant: quant.into(),
                weights,
                entropy_weights,
                fast_weights_dir,
                k,
                adaptive_k: !no_adaptive_k,
                api_guard: api_guard.into(),
                span_snap: resolve_span_snap_mode(no_span_snap, span_snap),
                turns,
                noop_ban: resolve_noop_ban_mode(ban_noop, no_ban_noop, noop_ban_strategy),
                temperature,
                top_p,
                seed,
                max_new_bytes,
                apply,
                backup,
                early_stop,
                check_cmd,
                compile_timeout_secs,
            };
            if let Some(jsonl_path) = eval_jsonl {
                let report = run_eval_jsonl(&jsonl_path, &opts)?;
                let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
                if let Some(out_p) = out_json {
                    if let Some(parent) = out_p.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    fs::write(&out_p, &text).map_err(|e| e.to_string())?;
                }
                if json {
                    println!("{text}");
                } else {
                    println!(
                        "[blt-cli eval-jsonl] tasks={} k={} (adaptive={}) api_guard={} span_snap={} (sel={}, cands={}) turns={} | load={:.3}s | prefill={:.3}s | gen={:.3}s ({}B, {:.2} B/s) | \
                         verify={:.3}s | total={:.3}s | {:.1} tasks/min | apply={}/{} ({:.1}%) | \
                         pass={}/{} ({:.1}%: Rust {}/{}, TS {}/{}; T1={}, T2_trig={}, T2_rec=+{}) | api_brk={} stub={} | cheat={}/{}",
                        report.num_tasks,
                        report.k,
                        report.adaptive_k,
                        report.api_guard,
                        report.span_snap,
                        report.span_snap_selected_count,
                        report.span_snap_candidates_total,
                        report.turns,
                        report.load_weights_s,
                        report.prefill_s,
                        report.generate_s,
                        report.total_generated_bytes,
                        report.bytes_per_sec,
                        report.verify_s,
                        report.total_wall_s,
                        report.tasks_per_min,
                        report.apply_count,
                        report.num_tasks,
                        100.0 * (report.apply_count as f64) / (report.num_tasks as f64),
                        report.pass_count,
                        report.num_tasks,
                        100.0 * (report.pass_count as f64) / (report.num_tasks as f64),
                        report.rust_pass,
                        report.rust_total,
                        report.ts_pass,
                        report.ts_total,
                        report.turn1_pass_count,
                        report.turn2_triggered,
                        report.turn2_recovered,
                        report.api_break_count,
                        report.unnatural_stub_count,
                        report.cheat_count,
                        report.num_tasks,
                    );
                }
                return Ok(ExitCode::SUCCESS);
            }

            let is_single_file = files.len() == 1 && files[0].is_file();
            let batch = run_repair_targets(&files, &opts)?;
            if is_single_file {
                let single = &batch.files[0];
                let text = serde_json::to_string_pretty(single).map_err(|e| e.to_string())?;
                if let Some(out_p) = out_json {
                    fs::write(&out_p, &text).map_err(|e| e.to_string())?;
                }
                if json {
                    println!("{text}");
                } else {
                    println!("{}", render_single_human(single));
                }
                Ok(if single.repaired {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                })
            } else {
                let text = serde_json::to_string_pretty(&batch).map_err(|e| e.to_string())?;
                if let Some(out_p) = out_json {
                    fs::write(&out_p, &text).map_err(|e| e.to_string())?;
                }
                if json {
                    println!("{text}");
                } else {
                    println!("{}", render_batch_human(&batch));
                }
                Ok(if batch.failed == 0 {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                })
            }
        }
        Commands::Doctor {
            preset,
            quant,
            weights,
            entropy_weights,
            cache_dir,
            json,
        } => {
            let report = run_doctor(
                preset.into(),
                quant.into(),
                1,
                DEFAULT_NOOP_BAN_MODE,
                DEFAULT_SPAN_SNAP_MODE,
                weights,
                entropy_weights,
                cache_dir.as_deref(),
            );
            if json {
                let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
                println!("{text}");
            } else {
                println!("{}", render_doctor_human(&report));
            }
            Ok(if report.healthy {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            })
        }
    }
}

fn configure_rayon_threads(explicit: Option<usize>) {
    let target = if let Some(n) = explicit {
        n.max(1)
    } else if std::env::var("RAYON_NUM_THREADS").is_ok() {
        return;
    } else {
        std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(1, 8))
    };
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(target)
        .build_global();
}

fn run_pack_single(
    inputs: &[PathBuf],
    output: &Path,
    filter_cfg: &FilterConfig,
    packer_cfg: &PackerConfig,
    fim_ratio: f64,
    seed: u64,
) -> Result<ExitCode, String> {
    packer_cfg.validate().map_err(|e| e.to_string())?;
    let mut files = Vec::new();
    for input in inputs {
        let collected = collect_source_files(input, filter_cfg).map_err(|e| e.to_string())?;
        files.extend(collected);
    }
    if files.is_empty() {
        return Err("no eligible Rust/TypeScript source files found in inputs".to_string());
    }

    let samples = build_samples_from_files(&files, fim_ratio, seed, packer_cfg.l_bytes);
    let shard =
        BltShard::pack_raw_sequences(&samples, None, packer_cfg).map_err(|e| e.to_string())?;
    shard.write_to_file(output).map_err(|e| e.to_string())?;

    let inspection = shard.inspect();
    println!(
        "Packed {} files -> {} samples into {} (L_bytes={}, L_patches={}, avg_patch_len={:.2}, max_patch_len={}, control_violations={})",
        files.len(),
        inspection.header.num_samples,
        output.display(),
        inspection.header.l_bytes,
        inspection.header.l_patches,
        inspection.avg_patch_len,
        inspection.observed_max_patch_len,
        inspection.control_boundary_violations,
    );
    if !inspection.valid {
        return Err("generated shard failed invariant inspection".to_string());
    }
    Ok(ExitCode::SUCCESS)
}

fn run_pack_dir(
    inputs: &[PathBuf],
    output_dir: &Path,
    filter_cfg: &FilterConfig,
    packer_cfg: &PackerConfig,
    multi_cfg: &MultiShardConfig,
) -> Result<ExitCode, String> {
    let t0 = Instant::now();
    let manifest = pack_dataset_to_dir(inputs, output_dir, filter_cfg, packer_cfg, multi_cfg)
        .map_err(|e| e.to_string())?;
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
    let raw_mb = (manifest.total_raw_bytes as f64) / (1024.0 * 1024.0);
    let mb_per_s = raw_mb / elapsed_s;

    let val_samples = manifest.val.as_ref().map_or(0, |v| v.num_samples);
    let val_shards = manifest.val.as_ref().map_or(0, |v| v.num_shards);
    println!(
        "Packed {} repos ({} files, {:.2} MiB; Rust {:.1}% / TS {:.1}%) -> {} samples across {} shards \
         (train={} samples/{} shards, val={} samples/{} shards) into {} in {:.2}s ({:.2} MiB/s) \
         [avg_patch_len={:.2}, max_patch_len={}, control_violations={}]",
        manifest.repos.len(),
        manifest.total_files,
        raw_mb,
        manifest.rust_ratio * 100.0,
        manifest.ts_ratio * 100.0,
        manifest.total_samples,
        manifest.total_shards,
        manifest.train.num_samples,
        manifest.train.num_shards,
        val_samples,
        val_shards,
        output_dir.display(),
        elapsed_s,
        mb_per_s,
        manifest.avg_patch_len,
        manifest.observed_max_patch_len,
        manifest.control_boundary_violations,
    );
    if !manifest.valid {
        return Err("one or more generated shards failed invariant inspection".to_string());
    }
    Ok(ExitCode::SUCCESS)
}

fn run_inspect(path: &Path, json: bool) -> Result<ExitCode, String> {
    if path.is_dir() {
        run_inspect_dir(path, json)
    } else {
        run_inspect_file(path, json)
    }
}

fn run_inspect_dir(path: &Path, json: bool) -> Result<ExitCode, String> {
    let report = inspect_directory(path).map_err(|e| e.to_string())?;
    if json {
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        println!("Directory: {}", report.directory);
        println!("  num_shards:                  {}", report.num_shards);
        println!("  total_samples:               {}", report.total_samples);
        println!("  l_bytes:                     {}", report.l_bytes);
        println!("  l_patches:                   {}", report.l_patches);
        println!("  max_patch_len (limit):       {}", report.max_patch_len);
        println!(
            "  total_valid_bytes:           {}",
            report.total_valid_bytes
        );
        println!(
            "  total_valid_patches:         {}",
            report.total_valid_patches
        );
        println!("  avg_patch_len:               {:.3}", report.avg_patch_len);
        println!(
            "  observed_min_patch_len:      {}",
            report.observed_min_patch_len
        );
        println!(
            "  observed_max_patch_len:      {}",
            report.observed_max_patch_len
        );
        println!(
            "  control_boundary_violations: {}",
            report.control_boundary_violations
        );
        println!(
            "  max_patch_len_violations:    {}",
            report.max_patch_len_violations
        );
        println!(
            "  mask_consistency_violations: {}",
            report.mask_consistency_violations
        );
        println!(
            "  shape_mismatch_violations:   {}",
            report.shape_mismatch_violations
        );
        println!(
            "  status:                      {}",
            if report.valid { "VALID" } else { "INVALID" }
        );
    }
    Ok(if report.valid {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn run_inspect_file(path: &Path, json: bool) -> Result<ExitCode, String> {
    let shard = BltShard::read_from_file(path).map_err(|e| e.to_string())?;
    let inspection = shard.inspect();
    if json {
        let text = serde_json::to_string_pretty(&inspection).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        println!("Shard: {}", path.display());
        println!(
            "  version:                     {}",
            inspection.header.version
        );
        println!(
            "  num_samples:                 {}",
            inspection.header.num_samples
        );
        println!(
            "  l_bytes:                     {}",
            inspection.header.l_bytes
        );
        println!(
            "  l_patches:                   {}",
            inspection.header.l_patches
        );
        println!(
            "  max_patch_len (limit):       {}",
            inspection.header.max_patch_len
        );
        println!(
            "  total_valid_bytes:           {}",
            inspection.total_valid_bytes
        );
        println!(
            "  total_valid_patches:         {}",
            inspection.total_valid_patches
        );
        println!(
            "  avg_patch_len:               {:.3}",
            inspection.avg_patch_len
        );
        println!(
            "  observed_min_patch_len:      {}",
            inspection.observed_min_patch_len
        );
        println!(
            "  observed_max_patch_len:      {}",
            inspection.observed_max_patch_len
        );
        println!(
            "  control_boundary_violations: {}",
            inspection.control_boundary_violations
        );
        println!(
            "  max_patch_len_violations:    {}",
            inspection.max_patch_len_violations
        );
        println!(
            "  mask_consistency_violations: {}",
            inspection.mask_consistency_violations
        );
        println!(
            "  status:                      {}",
            if inspection.valid { "VALID" } else { "INVALID" }
        );
    }
    if inspection.valid {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

fn run_verify(
    workspace: &Path,
    language: Language,
    timeout_secs: u64,
    warnings_before: Option<usize>,
    diff_lines: Option<usize>,
    diag_out: Option<PathBuf>,
) -> Result<ExitCode, String> {
    let cfg = VerifyConfig {
        timeout: Duration::from_secs(timeout_secs),
        warnings_before,
        diff_lines_changed: diff_lines,
        ..VerifyConfig::default()
    };
    let runner = SystemCommandRunner;
    let report = verify_workspace(workspace, language, &cfg, &runner).map_err(|e| e.to_string())?;
    let diag_bytes = report.to_diag_bytes();
    if let Some(out_path) = diag_out {
        fs::write(&out_path, &diag_bytes).map_err(|e| e.to_string())?;
    }
    let passed = report.passed;
    let payload = VerifyCliOutput {
        diag_protocol_text: decode_bytes(&diag_bytes, true, true),
        diag_byte_len: diag_bytes.len(),
        report,
    };
    let json = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
    println!("{json}");
    if passed {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_pack_inspect_verify_and_repair() {
        let pack = Cli::try_parse_from([
            "blt-cli",
            "pack",
            "--input",
            "./src",
            "--output",
            "./out.bltshard",
            "--l-bytes",
            "256",
            "--l-patches",
            "64",
        ])
        .unwrap();
        assert!(matches!(pack.command, Commands::Pack { .. }));

        let inspect = Cli::try_parse_from(["blt-cli", "inspect", "./out.bltshard"]).unwrap();
        assert!(matches!(
            inspect.command,
            Commands::Inspect { json: false, .. }
        ));

        let verify =
            Cli::try_parse_from(["blt-cli", "verify", "--workspace", "./ws", "--lang", "auto"])
                .unwrap();
        assert!(matches!(
            verify.command,
            Commands::Verify {
                lang: LangArg::Auto,
                ..
            }
        ));

        let repair = Cli::try_parse_from([
            "blt-cli",
            "repair",
            "a.rs",
            "b.ts",
            "--preset",
            "surgery",
            "--quant",
            "q8",
            "--threads",
            "8",
            "--k",
            "4",
            "--turns",
            "2",
            "--apply",
            "--backup",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            repair.command,
            Commands::Repair {
                ref files,
                preset: PresetArg::Surgery,
                quant: QuantArg::Q8,
                threads: Some(8),
                k: 4,
                turns: 2,
                apply: true,
                backup: true,
                json: true,
                ..
            } if files.len() == 2
        ));

        let repair_default = Cli::try_parse_from(["blt-cli", "repair", "a.rs"]).unwrap();
        assert!(matches!(
            repair_default.command,
            Commands::Repair {
                preset: PresetArg::Phase10,
                quant: QuantArg::Q8,
                k: 4,
                turns: 1,
                threads: None,
                ..
            }
        ));

        let repair_bf16 =
            Cli::try_parse_from(["blt-cli", "repair", "a.rs", "--quant", "bf16"]).unwrap();
        assert!(matches!(
            repair_bf16.command,
            Commands::Repair {
                quant: QuantArg::Bf16,
                ..
            }
        ));

        let repair_q4 =
            Cli::try_parse_from(["blt-cli", "repair", "a.rs", "--quant", "q4"]).unwrap();
        assert!(matches!(
            repair_q4.command,
            Commands::Repair {
                quant: QuantArg::Q4,
                ..
            }
        ));

        // Invalid --quant value rejected
        assert!(Cli::try_parse_from(["blt-cli", "repair", "a.rs", "--quant", "q2"]).is_err());

        // --dry-run and --apply are mutually exclusive
        assert!(
            Cli::try_parse_from(["blt-cli", "repair", "a.rs", "--dry-run", "--apply"]).is_err()
        );
    }

    #[test]
    fn cli_parses_phase7_preset_and_turns() {
        let parsed = Cli::try_parse_from([
            "blt-cli", "repair", "a.rs", "--preset", "phase7", "--turns", "2",
        ])
        .unwrap();
        assert!(matches!(
            parsed.command,
            Commands::Repair {
                preset: PresetArg::Phase7,
                turns: 2,
                ..
            }
        ));

        let parsed_7b = Cli::try_parse_from([
            "blt-cli", "repair", "a.rs", "--preset", "phase7b", "--turns", "2",
        ])
        .unwrap();
        assert!(matches!(
            parsed_7b.command,
            Commands::Repair {
                preset: PresetArg::Phase7b,
                turns: 2,
                ..
            }
        ));

        let parsed_9 = Cli::try_parse_from([
            "blt-cli", "repair", "a.rs", "--preset", "phase9", "--turns", "2",
        ])
        .unwrap();
        assert!(matches!(
            parsed_9.command,
            Commands::Repair {
                preset: PresetArg::Phase9,
                turns: 2,
                ..
            }
        ));
        assert_eq!(ModelPreset::Phase9.as_str(), "phase9");
        assert_eq!(
            ModelPreset::Phase9.file_stem(),
            "blt_500m_phase9_dpo_multiline_weights"
        );

        let parsed_10 = Cli::try_parse_from([
            "blt-cli", "repair", "a.rs", "--preset", "phase10", "--turns", "2",
        ])
        .unwrap();
        assert!(matches!(
            parsed_10.command,
            Commands::Repair {
                preset: PresetArg::Phase10,
                turns: 2,
                ..
            }
        ));
        assert_eq!(ModelPreset::Phase10.as_str(), "phase10");
        assert_eq!(
            ModelPreset::Phase10.file_stem(),
            "blt_500m_phase10_idiomatic_weights"
        );
    }

    #[test]
    fn cli_parses_ban_noop_and_strategy_flags() {
        let ban = Cli::try_parse_from(["blt-cli", "repair", "a.rs", "--ban-noop"]).unwrap();
        assert!(matches!(
            ban.command,
            Commands::Repair {
                ban_noop: true,
                no_ban_noop: false,
                noop_ban_strategy: None,
                ..
            }
        ));
        assert_eq!(
            resolve_noop_ban_mode(false, false, None),
            NoopBanMode::MinMarginRollback
        );
        assert_eq!(
            resolve_noop_ban_mode(true, false, None),
            DEFAULT_NOOP_BAN_STRATEGY
        );

        let no_ban = Cli::try_parse_from(["blt-cli", "repair", "a.rs", "--no-ban-noop"]).unwrap();
        assert!(matches!(
            no_ban.command,
            Commands::Repair {
                ban_noop: false,
                no_ban_noop: true,
                ..
            }
        ));
        assert_eq!(resolve_noop_ban_mode(false, true, None), NoopBanMode::Off);

        let strat = Cli::try_parse_from([
            "blt-cli",
            "repair",
            "a.rs",
            "--ban-noop",
            "--noop-ban-strategy",
            "fsm",
        ])
        .unwrap();
        assert!(matches!(
            strat.command,
            Commands::Repair {
                ban_noop: true,
                noop_ban_strategy: Some(NoopBanArg::Fsm),
                ..
            }
        ));
        assert_eq!(
            resolve_noop_ban_mode(true, false, Some(NoopBanArg::Fsm)),
            NoopBanMode::FsmTerminatorBan
        );
        assert_eq!(
            resolve_noop_ban_mode(false, false, Some(NoopBanArg::RollbackFsm)),
            NoopBanMode::RollbackWithFsm
        );

        // --ban-noop and --no-ban-noop are mutually exclusive
        assert!(
            Cli::try_parse_from(["blt-cli", "repair", "a.rs", "--ban-noop", "--no-ban-noop"])
                .is_err()
        );
    }

    #[test]
    fn cli_parses_span_snap_flags() {
        let def = Cli::try_parse_from(["blt-cli", "repair", "a.rs"]).unwrap();
        assert!(matches!(
            def.command,
            Commands::Repair {
                span_snap: None,
                no_span_snap: false,
                ..
            }
        ));
        assert_eq!(resolve_span_snap_mode(false, None), DEFAULT_SPAN_SNAP_MODE);

        let edge =
            Cli::try_parse_from(["blt-cli", "repair", "a.rs", "--span-snap", "edge"]).unwrap();
        assert!(matches!(
            edge.command,
            Commands::Repair {
                span_snap: Some(SpanSnapArg::Edge),
                no_span_snap: false,
                ..
            }
        ));
        assert_eq!(
            resolve_span_snap_mode(false, Some(SpanSnapArg::Edge)),
            SpanSnapMode::Edge
        );

        let auto =
            Cli::try_parse_from(["blt-cli", "repair", "a.rs", "--span-snap", "auto"]).unwrap();
        assert!(matches!(
            auto.command,
            Commands::Repair {
                span_snap: Some(SpanSnapArg::Auto),
                ..
            }
        ));
        assert_eq!(
            resolve_span_snap_mode(false, Some(SpanSnapArg::Auto)),
            SpanSnapMode::Auto
        );

        let off = Cli::try_parse_from(["blt-cli", "repair", "a.rs", "--no-span-snap"]).unwrap();
        assert!(matches!(
            off.command,
            Commands::Repair {
                span_snap: None,
                no_span_snap: true,
                ..
            }
        ));
        assert_eq!(resolve_span_snap_mode(true, None), SpanSnapMode::Off);
        assert_eq!(
            resolve_span_snap_mode(false, Some(SpanSnapArg::Off)),
            SpanSnapMode::Off
        );

        // --span-snap and --no-span-snap are mutually exclusive
        assert!(
            Cli::try_parse_from([
                "blt-cli",
                "repair",
                "a.rs",
                "--span-snap",
                "edge",
                "--no-span-snap"
            ])
            .is_err()
        );

        // Smoke-check run() error propagation on missing inspect target
        let bad_inspect =
            Cli::try_parse_from(["blt-cli", "inspect", "__nonexistent_blt_shard__.bltshard"])
                .unwrap();
        assert!(run(bad_inspect).is_err());
    }

    #[test]
    fn cli_parses_doctor_and_cache_dir_alias() {
        let doc = Cli::try_parse_from(["blt-cli", "doctor", "--json"]).unwrap();
        assert!(matches!(
            doc.command,
            Commands::Doctor {
                preset: PresetArg::Phase10,
                quant: QuantArg::Q8,
                json: true,
                ..
            }
        ));

        let rep_cache =
            Cli::try_parse_from(["blt-cli", "repair", "a.rs", "--cache-dir", "F:/tmp/fw"]).unwrap();
        assert!(matches!(
            rep_cache.command,
            Commands::Repair {
                fast_weights_dir: Some(ref p),
                ..
            } if p == Path::new("F:/tmp/fw")
        ));

        let rep_legacy = Cli::try_parse_from([
            "blt-cli",
            "repair",
            "a.rs",
            "--fast-weights-dir",
            "F:/tmp/fw2",
        ])
        .unwrap();
        assert!(matches!(
            rep_legacy.command,
            Commands::Repair {
                fast_weights_dir: Some(ref p),
                ..
            } if p == Path::new("F:/tmp/fw2")
        ));
    }
}
