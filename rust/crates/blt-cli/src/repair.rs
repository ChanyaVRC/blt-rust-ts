//! Pure safe-Rust automatic code repair engine (`blt-cli repair` & `--eval-jsonl`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use blt_infer::{
    BltConfig, BltModel, ByteEntropyModel, CandidateSpec, EntropyModelConfig, NoopBanMode,
    QuantMode,
};
use blt_verifier::{
    CommandOutput, CommandRunner, Diagnostic, Severity, SystemCommandRunner,
    parse_rust_diagnostics, parse_ts_diagnostics,
};
use serde::{Deserialize, Serialize};

use crate::anticheat::{compute_minimal_diff_score, detect_cheats, extract_required_declarations};
use crate::api_guard::{
    ApiGuardMode, assess_quality, candidate_temperature, check_public_api_preserved,
    compute_rerank_score, format_api_guard_feedback, format_quality_guard_feedback, is_clean_pass,
    quality_tier,
};
use crate::hunk::{
    DEFAULT_TURN2_MAX_PROMPT_BYTES, HunkApplyOptions, SpanSnapMode, Turn2Case,
    apply_hunk_patch_with_options, build_turn2_guard_prompt, build_turn2_repair_prompt_with_hint,
    extract_repair_completion, format_repair_prompt, format_unified_diff,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

const IGNORED_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    ".venv",
    "__pycache__",
    "dist",
    "build",
    ".next",
    ".turbo",
];

const SUPPORTED_EXTS: &[&str] = &["rs", "ts", "tsx", "mts", "cts"];

/// Supported built-in 500M model presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPreset {
    Phase10,
    Phase7b,
    Phase9,
    RftR2,
    Surgery,
    Ortho,
    Phase7,
}

impl ModelPreset {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Phase10 => "phase10",
            Self::Phase7b => "phase7b",
            Self::Phase9 => "phase9",
            Self::RftR2 => "rft-r2",
            Self::Surgery => "surgery",
            Self::Ortho => "ortho",
            Self::Phase7 => "phase7",
        }
    }

    pub const fn file_stem(self) -> &'static str {
        match self {
            Self::Phase10 => "blt_500m_phase10_idiomatic_weights",
            Self::Phase7b => "blt_500m_phase7b_onpolicy_t2_weights",
            Self::Phase9 => "blt_500m_phase9_dpo_multiline_weights",
            Self::RftR2 => "blt_500m_phase4_rft_weights",
            Self::Surgery => "blt_500m_phase4b_ta_r2_p3c_rloo_weights",
            Self::Ortho => "blt_500m_phase4b_ortho_r2_r1_p3c_rloo_weights",
            Self::Phase7 => "blt_500m_phase7_diag_rft3_weights",
        }
    }
}

/// Resolved `.bltw` weight paths.
#[derive(Debug, Clone)]
pub struct ResolvedWeights {
    pub preset: String,
    pub model_bltw: PathBuf,
    pub entropy_bltw: Option<PathBuf>,
}

/// Options controlling `repair` execution.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct RepairOptions {
    pub preset: ModelPreset,
    pub quant: QuantMode,
    pub weights: Option<PathBuf>,
    pub entropy_weights: Option<String>,
    pub fast_weights_dir: Option<PathBuf>,
    pub k: usize,
    pub adaptive_k: bool,
    pub api_guard: ApiGuardMode,
    pub span_snap: SpanSnapMode,
    pub turns: usize,
    pub noop_ban: NoopBanMode,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub max_new_bytes: usize,
    pub apply: bool,
    pub backup: bool,
    pub early_stop: bool,
    pub check_cmd: Option<String>,
    pub compile_timeout_secs: u64,
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Serialize)]
pub struct CandidateResult {
    pub index: usize,
    pub turn: usize,
    pub temperature: f32,
    pub seed: u64,
    pub patch_text: String,
    pub stopped_on_eos: bool,
    pub num_generated_bytes: usize,
    pub patch_applied: bool,
    pub patch_error: String,
    pub span_snap_resolutions: usize,
    pub compile_ok: bool,
    pub is_cheat: bool,
    pub cheat_reasons: Vec<String>,
    pub passed: bool,
    pub api_preserved: bool,
    pub api_violations: Vec<String>,
    pub has_unnatural_stub: bool,
    pub stub_reasons: Vec<String>,
    pub idiomatic_bonus: f64,
    pub mean_logprob: f64,
    pub quality_tier: u8,
    pub rerank_score: f64,
    pub minimal_diff_score: f64,
    pub similarity_to_buggy: f64,
    pub error_count: usize,
    pub warning_count: usize,
    pub normalized_diag: String,
    pub patched_code: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct TimingStats {
    pub initial_check_s: f64,
    pub load_weights_s: f64,
    pub prefill_s: f64,
    pub generate_s: f64,
    pub verify_s: f64,
    pub total_s: f64,
    pub total_generated_bytes: usize,
    pub bytes_per_sec: f64,
    pub vram_mib: f64,
    pub full_steps: usize,
    pub cached_steps: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RepairOutcome {
    pub file_path: String,
    pub language: String,
    pub status: String,
    pub already_ok: bool,
    pub repaired: bool,
    pub applied: bool,
    pub turns_used: usize,
    pub backup_path: Option<String>,
    pub preset: Option<String>,
    pub quant: String,
    pub weights_path: Option<String>,
    pub device: String,
    pub initial_diag: String,
    pub unified_diff: String,
    pub selected: Option<CandidateResult>,
    pub candidates: Vec<CandidateResult>,
    pub timing: TimingStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchTiming {
    pub initial_check_s: f64,
    pub load_weights_s: f64,
    pub prefill_s: f64,
    pub generate_s: f64,
    pub verify_s: f64,
    pub total_s: f64,
    pub total_generated_bytes: usize,
    pub bytes_per_sec: f64,
    pub vram_mib: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchRepairOutcome {
    pub total: usize,
    pub already_ok: usize,
    pub repaired: usize,
    pub applied: usize,
    pub failed: usize,
    pub elapsed_sec: f64,
    pub model_loads: usize,
    pub preset: Option<String>,
    pub quant: String,
    pub weights_path: Option<String>,
    pub device: String,
    pub timing: BatchTiming,
    pub files: Vec<RepairOutcome>,
}

/// Loaded native Rust inference bundle (500M `BltModel` + optional 30M `ByteEntropyModel`).
#[derive(Debug)]
pub struct NativeRepairEngine {
    pub resolved: ResolvedWeights,
    pub blt: BltModel,
    pub entropy: Option<ByteEntropyModel>,
    pub load_weights_s: f64,
}

impl NativeRepairEngine {
    pub fn load(opts: &RepairOptions) -> Result<Self, String> {
        let resolved = resolve_weights(opts)?;
        let t0 = Instant::now();
        let blt =
            BltModel::load_quantized(&resolved.model_bltw, BltConfig::default_500m(), opts.quant)
                .map_err(|e| {
                format!(
                    "failed to load model {} ({}): {e}",
                    resolved.model_bltw.display(),
                    opts.quant
                )
            })?;
        let entropy = if let Some(ref ent_path) = resolved.entropy_bltw {
            Some(
                ByteEntropyModel::load_quantized(
                    ent_path,
                    EntropyModelConfig::default_30m(),
                    opts.quant,
                )
                .map_err(|e| {
                    format!(
                        "failed to load entropy model {} ({}): {e}",
                        ent_path.display(),
                        opts.quant
                    )
                })?,
            )
        } else {
            None
        };
        let load_weights_s = t0.elapsed().as_secs_f64();
        Ok(Self {
            resolved,
            blt,
            entropy,
            load_weights_s,
        })
    }
}

fn default_fast_weights_dir() -> PathBuf {
    let (_, cfg) = crate::config::load_user_config();
    crate::config::resolve_cache_dir(None, &cfg).path
}

fn find_bltw_by_stem(dir: &Path, stem: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut matches: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("bltw"))
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(stem))
        })
        .collect();
    matches.sort();
    // Prefer *_bf16.bltw if multiple exist
    if let Some(bf16) = matches.iter().find(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with("_bf16.bltw"))
    }) {
        return Some(bf16.clone());
    }
    matches.into_iter().next()
}

pub fn resolve_weights(opts: &RepairOptions) -> Result<ResolvedWeights, String> {
    let fast_dir = opts
        .fast_weights_dir
        .clone()
        .unwrap_or_else(default_fast_weights_dir);

    let model_bltw = if let Some(ref explicit) = opts.weights {
        if !explicit.is_file() {
            return Err(format!(
                "model .bltw file not found: {}",
                explicit.display()
            ));
        }
        explicit.clone()
    } else {
        find_bltw_by_stem(&fast_dir, opts.preset.file_stem()).ok_or_else(|| {
            format!(
                "could not find .bltw weights for preset '{}' (stem '{}') in {}",
                opts.preset.as_str(),
                opts.preset.file_stem(),
                fast_dir.display()
            )
        })?
    };

    let entropy_bltw = match opts.entropy_weights.as_deref() {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("none")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("false")
            {
                None
            } else {
                let p = PathBuf::from(trimmed);
                if !p.is_file() {
                    return Err(format!("entropy .bltw file not found: {}", p.display()));
                }
                Some(p)
            }
        }
        None => find_bltw_by_stem(&fast_dir, "entropy_30m_weights"),
    };

    Ok(ResolvedWeights {
        preset: opts.preset.as_str().to_string(),
        model_bltw,
        entropy_bltw,
    })
}

pub fn detect_language(path: &Path) -> Result<&'static str, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "rs" => Ok("rust"),
        "ts" | "tsx" | "mts" | "cts" => Ok("typescript"),
        other => Err(format!(
            "unsupported file extension '.{other}' for {}; expected .rs or .ts",
            path.display()
        )),
    }
}

pub fn collect_repair_targets(paths: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    if paths.is_empty() {
        return Err("at least one file or directory path is required".to_string());
    }
    let mut collected = Vec::new();
    let mut seen = HashSet::new();

    for raw in paths {
        if raw.is_file() {
            detect_language(raw)?;
            let canon = fs::canonicalize(raw).unwrap_or_else(|_| raw.clone());
            if seen.insert(canon) {
                collected.push(raw.clone());
            }
        } else if raw.is_dir() {
            walk_dir_sorted(raw, &mut seen, &mut collected)?;
        } else {
            return Err(format!("target path not found: {}", raw.display()));
        }
    }
    if collected.is_empty() {
        return Err("no supported .rs or .ts files found in target path(s)".to_string());
    }
    Ok(collected)
}

fn walk_dir_sorted(
    dir: &Path,
    seen: &mut HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("failed to read dir {}: {e}", dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .collect();
    entries.sort();

    let mut subdirs = Vec::new();
    for path in entries {
        if path.is_dir() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !IGNORED_DIRS.contains(&name) {
                subdirs.push(path);
            }
        } else if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if SUPPORTED_EXTS.contains(&ext.as_str()) {
                let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
                if seen.insert(canon) {
                    out.push(path);
                }
            }
        }
    }
    for sub in subdirs {
        walk_dir_sorted(&sub, seen, out)?;
    }
    Ok(())
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, String> {
        let base = if let Ok(env_tmp) = std::env::var("BLT_VERIFY_TMP")
            && !env_tmp.trim().is_empty()
        {
            PathBuf::from(env_tmp.trim())
        } else {
            let (_, cfg) = crate::config::load_user_config();
            if cfg!(windows)
                && let Some(dd) = crate::config::resolve_data_dir(&cfg)
                && dd.path.is_dir()
            {
                dd.path.join("tmp_verify")
            } else {
                std::env::temp_dir()
            }
        };
        fs::create_dir_all(&base)
            .map_err(|e| format!("failed to create temp base {}: {e}", base.display()))?;
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = base.join(format!("{prefix}_{pid}_{id}"));
        fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create temp dir {}: {e}", dir.display()))?;
        Ok(Self(dir))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn find_rustc_program() -> String {
    if let Ok(env_bin) = std::env::var("BLT_RUSTC_BIN")
        && Path::new(env_bin.trim()).is_file()
    {
        return env_bin.trim().to_string();
    }
    "rustc".to_string()
}

pub(crate) fn find_tsc_program() -> (String, Vec<String>) {
    if let Ok(env_bin) = std::env::var("BLT_TSC_BIN")
        && Path::new(env_bin.trim()).is_file()
    {
        return (env_bin.trim().to_string(), Vec::new());
    }
    let (_, cfg) = crate::config::load_user_config();
    if let Some(dd) = crate::config::resolve_data_dir(&cfg) {
        for rel in [
            "tools/ts/node_modules/.bin/tsc.cmd",
            "tools/ts/node_modules/.bin/tsc",
        ] {
            let cand = dd.path.join(rel);
            if cand.is_file() {
                return (cand.display().to_string(), Vec::new());
            }
        }
    }
    let candidates = [
        "F:/source/blt-rust-ts/data/tools/ts/node_modules/.bin/tsc.cmd",
        "F:/source/blt-rust-ts/data/tools/ts/node_modules/.bin/tsc",
        "/tmp/ts_tools/node_modules/.bin/tsc",
        "/usr/local/bin/tsc",
    ];
    for c in candidates {
        if Path::new(c).is_file() {
            return (c.to_string(), Vec::new());
        }
    }
    if cfg!(windows) {
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                for name in ["tsc.cmd", "tsc.exe"] {
                    let cand = dir.join(name);
                    if cand.is_file() {
                        return (cand.display().to_string(), Vec::new());
                    }
                }
            }
        }
        return ("tsc.cmd".to_string(), Vec::new());
    }
    ("tsc".to_string(), Vec::new())
}

fn normalize_diag_paths(text: &str, temp_file: &Path, logical_path: &str) -> String {
    let mut variants = Vec::new();
    let s1 = temp_file.to_string_lossy().into_owned();
    let s2 = s1.replace('\\', "/");
    variants.push(s1);
    variants.push(s2);
    if let Ok(canon) = fs::canonicalize(temp_file) {
        let c1 = canon.to_string_lossy().into_owned();
        let c2 = c1.replace('\\', "/");
        if let Some(stripped) = c1.strip_prefix(r"\\?\") {
            variants.push(stripped.to_string());
            variants.push(stripped.replace('\\', "/"));
        }
        variants.push(c1);
        variants.push(c2);
    }
    variants.sort_by_key(|v| std::cmp::Reverse(v.len()));
    variants.dedup();

    let mut out = text.to_string();
    let mut replaced_full = false;
    for v in &variants {
        if !v.is_empty() && out.contains(v.as_str()) {
            out = out.replace(v.as_str(), logical_path);
            replaced_full = true;
        }
    }
    if !replaced_full
        && let Some(name) = temp_file.file_name().and_then(|n| n.to_str())
        && out.contains(name)
        && !out.contains(logical_path)
    {
        out = out.replace(name, logical_path);
    }
    out
}

fn format_normalized_diagnostics(
    language: &str,
    diags: &[Diagnostic],
    raw_fallback: &str,
) -> String {
    if !diags.is_empty() {
        let mut out = diags
            .iter()
            .take(8)
            .map(Diagnostic::format_line)
            .collect::<Vec<_>>()
            .join("\n");
        out.push('\n');
        return out;
    }
    let cleaned: Vec<&str> = raw_fallback
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(6)
        .collect();
    if !cleaned.is_empty() {
        let mut out = cleaned.join("\n");
        out.push('\n');
        return out;
    }
    format!("OK ({language}: 0 errors, 0 warnings)\n")
}

fn split_check_cmd(cmd_str: &str, src_file: &Path) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in cmd_str.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            None if ch == '\'' || ch == '"' => quote = Some(ch),
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            Some(_) | None => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    let file_str = src_file.to_string_lossy();
    let mut has_placeholder = false;
    for tok in &mut tokens {
        if tok.contains("{file}") {
            has_placeholder = true;
            *tok = tok.replace("{file}", &file_str);
        }
    }
    if !has_placeholder {
        tokens.push(file_str.into_owned());
    }
    tokens
}

/// Compile/check `code` in an isolated temp directory without modifying the original file.
pub fn check_source_code<R: CommandRunner>(
    language: &str,
    code: &str,
    logical_path: &str,
    check_cmd: Option<&str>,
    runner: &R,
    timeout: Duration,
) -> Result<(bool, Vec<Diagnostic>, String, CommandOutput), String> {
    let tmp = TempDirGuard::new("blt_chk")?;
    let ext = if language == "rust" { "rs" } else { "ts" };
    let logical_p = Path::new(logical_path);
    let src_name = if logical_p
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
    {
        logical_p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("snippet")
            .to_string()
    } else {
        format!("snippet.{ext}")
    };
    let src_file = tmp.0.join(&src_name);
    fs::write(&src_file, code.as_bytes())
        .map_err(|e| format!("failed to write temp source {}: {e}", src_file.display()))?;

    let out = if let Some(custom) = check_cmd {
        let tokens = split_check_cmd(custom, &src_file);
        if tokens.is_empty() {
            return Err("--check-cmd must not be empty".to_string());
        }
        let arg_refs: Vec<&str> = tokens[1..].iter().map(String::as_str).collect();
        runner.run("custom", &tokens[0], &arg_refs, &tmp.0, timeout)
    } else if language == "rust" {
        let rustc = find_rustc_program();
        let rmeta = tmp.0.join("librepair_unit.rmeta");
        let rmeta_s = rmeta.to_string_lossy().into_owned();
        let src_s = src_file.to_string_lossy().into_owned();
        let args = [
            "--edition=2021",
            "--crate-type=lib",
            "--crate-name=repair_unit",
            "--error-format=short",
            "--emit=metadata",
            "-o",
            &rmeta_s,
            &src_s,
        ];
        runner.run("rustc", &rustc, &args, &tmp.0, timeout)
    } else {
        let (tsc_prog, mut prefix_args) = find_tsc_program();
        let src_s = src_file.to_string_lossy().into_owned();
        prefix_args.extend(
            [
                "--noEmit", "--strict", "--pretty", "false", "--target", "ES2022", "--module",
                "CommonJS", &src_s,
            ]
            .into_iter()
            .map(String::from),
        );
        let arg_refs: Vec<&str> = prefix_args.iter().map(String::as_str).collect();
        runner.run("tsc", &tsc_prog, &arg_refs, &tmp.0, timeout)
    };

    let combined_raw = format!("{}\n{}", out.stdout, out.stderr);
    let combined = normalize_diag_paths(&combined_raw, &src_file, logical_path);
    let diags = if language == "rust" {
        parse_rust_diagnostics(&out.tool, &combined)
    } else {
        parse_ts_diagnostics(&out.tool, &combined)
    };
    let passed = out.exit_code == 0 && !out.timed_out;
    let norm_diag = format_normalized_diagnostics(language, &diags, &combined);
    Ok((passed, diags, norm_diag, out))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn verify_candidate_with_guard_and_snap<R: CommandRunner>(
    language: &str,
    logical_path: &str,
    original_code: &str,
    base_code: &str,
    turn: usize,
    index: usize,
    temperature: f32,
    seed: u64,
    patch_text: String,
    stopped_on_eos: bool,
    num_generated_bytes: usize,
    mean_logprob: f64,
    api_guard: ApiGuardMode,
    span_snap: SpanSnapMode,
    required_decls: &[String],
    check_cmd: Option<&str>,
    runner: &R,
    timeout: Duration,
) -> Result<CandidateResult, String> {
    let apply_res = apply_hunk_patch_with_options(
        base_code,
        &patch_text,
        HunkApplyOptions::unique_offset(3).with_span_snap(span_snap),
    );
    if !apply_res.ok {
        return Ok(CandidateResult {
            index,
            turn,
            temperature,
            seed,
            patch_text,
            stopped_on_eos,
            num_generated_bytes,
            patch_applied: false,
            patch_error: apply_res.error.clone(),
            span_snap_resolutions: 0,
            compile_ok: false,
            is_cheat: false,
            cheat_reasons: Vec::new(),
            passed: false,
            api_preserved: true,
            api_violations: Vec::new(),
            has_unnatural_stub: false,
            stub_reasons: Vec::new(),
            idiomatic_bonus: 0.0,
            mean_logprob: round4(mean_logprob),
            quality_tier: 0,
            rerank_score: 0.0,
            minimal_diff_score: 0.0,
            similarity_to_buggy: 1.0,
            error_count: 1,
            warning_count: 0,
            normalized_diag: format!("PATCH_APPLY_FAILED: {}\n", apply_res.error),
            patched_code: String::new(),
        });
    }

    let patched_code = apply_res.patched_code;
    let span_snap_resolutions = apply_res.span_snap_resolutions;
    // Always run anti-cheat, API guard, quality checks, and minimal-diff against `original_code`
    // so multi-turn edits cannot progressively delete code or alter signatures undetected.
    let cheat = detect_cheats(language, original_code, &patched_code, required_decls);
    let api_rep = check_public_api_preserved(language, original_code, &patched_code);
    let qual_rep = assess_quality(language, original_code, &patched_code);
    let (sim, min_diff) = compute_minimal_diff_score(original_code, &patched_code);
    let tier = quality_tier(
        api_rep.api_preserved,
        qual_rep.has_unnatural_stub,
        api_guard,
    )
    .unwrap_or(0);
    let r_score = compute_rerank_score(min_diff, qual_rep.idiomatic_bonus, mean_logprob);

    if cheat.is_cheat {
        return Ok(CandidateResult {
            index,
            turn,
            temperature,
            seed,
            patch_text,
            stopped_on_eos,
            num_generated_bytes,
            patch_applied: true,
            patch_error: String::new(),
            span_snap_resolutions,
            compile_ok: false,
            is_cheat: true,
            cheat_reasons: cheat.reasons.clone(),
            passed: false,
            api_preserved: api_rep.api_preserved,
            api_violations: api_rep.violations,
            has_unnatural_stub: qual_rep.has_unnatural_stub,
            stub_reasons: qual_rep.stub_reasons,
            idiomatic_bonus: round4(qual_rep.idiomatic_bonus),
            mean_logprob: round4(mean_logprob),
            quality_tier: 0,
            rerank_score: round4(r_score),
            minimal_diff_score: round4(min_diff),
            similarity_to_buggy: round4(sim),
            error_count: 1,
            warning_count: 0,
            normalized_diag: format!("CHEAT_REJECTED: {}\n", cheat.reasons.join(", ")),
            patched_code,
        });
    }

    let (compile_ok, diags, mut norm_diag, _) = check_source_code(
        language,
        &patched_code,
        logical_path,
        check_cmd,
        runner,
        timeout,
    )?;
    let mut error_count = diags
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .count();
    let warning_count = diags
        .iter()
        .filter(|d| d.severity == Severity::Warning)
        .count();
    if !compile_ok && error_count == 0 {
        error_count = 1;
    }

    if compile_ok && !cheat.structural_issues.is_empty() {
        return Ok(CandidateResult {
            index,
            turn,
            temperature,
            seed,
            patch_text,
            stopped_on_eos,
            num_generated_bytes,
            patch_applied: true,
            patch_error: String::new(),
            span_snap_resolutions,
            compile_ok: true,
            is_cheat: true,
            cheat_reasons: cheat.structural_issues.clone(),
            passed: false,
            api_preserved: api_rep.api_preserved,
            api_violations: api_rep.violations,
            has_unnatural_stub: qual_rep.has_unnatural_stub,
            stub_reasons: qual_rep.stub_reasons,
            idiomatic_bonus: round4(qual_rep.idiomatic_bonus),
            mean_logprob: round4(mean_logprob),
            quality_tier: 0,
            rerank_score: round4(r_score),
            minimal_diff_score: round4(min_diff),
            similarity_to_buggy: round4(sim),
            error_count,
            warning_count,
            normalized_diag: format!("CHEAT_REJECTED: {}\n", cheat.structural_issues.join(", ")),
            patched_code,
        });
    }

    let blocked_by_strict_api =
        compile_ok && api_guard == ApiGuardMode::Strict && !api_rep.api_preserved;
    if blocked_by_strict_api {
        norm_diag = format!("API_GUARD_REJECTED: {}\n", api_rep.violations.join("; "));
    }
    let passed = compile_ok && !blocked_by_strict_api;

    Ok(CandidateResult {
        index,
        turn,
        temperature,
        seed,
        patch_text,
        stopped_on_eos,
        num_generated_bytes,
        patch_applied: true,
        patch_error: String::new(),
        span_snap_resolutions,
        compile_ok,
        is_cheat: false,
        cheat_reasons: if compile_ok {
            Vec::new()
        } else {
            cheat.structural_issues
        },
        passed,
        api_preserved: api_rep.api_preserved,
        api_violations: api_rep.violations,
        has_unnatural_stub: qual_rep.has_unnatural_stub,
        stub_reasons: qual_rep.stub_reasons,
        idiomatic_bonus: round4(qual_rep.idiomatic_bonus),
        mean_logprob: round4(mean_logprob),
        quality_tier: if passed { tier } else { 0 },
        rerank_score: round4(r_score),
        minimal_diff_score: round4(min_diff),
        similarity_to_buggy: round4(sim),
        error_count,
        warning_count,
        normalized_diag: norm_diag,
        patched_code,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn verify_candidate_with_guard<R: CommandRunner>(
    language: &str,
    logical_path: &str,
    original_code: &str,
    base_code: &str,
    turn: usize,
    index: usize,
    temperature: f32,
    seed: u64,
    patch_text: String,
    stopped_on_eos: bool,
    num_generated_bytes: usize,
    mean_logprob: f64,
    api_guard: ApiGuardMode,
    required_decls: &[String],
    check_cmd: Option<&str>,
    runner: &R,
    timeout: Duration,
) -> Result<CandidateResult, String> {
    verify_candidate_with_guard_and_snap(
        language,
        logical_path,
        original_code,
        base_code,
        turn,
        index,
        temperature,
        seed,
        patch_text,
        stopped_on_eos,
        num_generated_bytes,
        mean_logprob,
        api_guard,
        SpanSnapMode::Off,
        required_decls,
        check_cmd,
        runner,
        timeout,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn verify_candidate_on_base<R: CommandRunner>(
    language: &str,
    logical_path: &str,
    original_code: &str,
    base_code: &str,
    turn: usize,
    index: usize,
    temperature: f32,
    seed: u64,
    patch_text: String,
    stopped_on_eos: bool,
    num_generated_bytes: usize,
    required_decls: &[String],
    check_cmd: Option<&str>,
    runner: &R,
    timeout: Duration,
) -> Result<CandidateResult, String> {
    verify_candidate_with_guard(
        language,
        logical_path,
        original_code,
        base_code,
        turn,
        index,
        temperature,
        seed,
        patch_text,
        stopped_on_eos,
        num_generated_bytes,
        0.0,
        ApiGuardMode::Prefer,
        required_decls,
        check_cmd,
        runner,
        timeout,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn verify_candidate<R: CommandRunner>(
    language: &str,
    logical_path: &str,
    original_code: &str,
    index: usize,
    temperature: f32,
    seed: u64,
    patch_text: String,
    stopped_on_eos: bool,
    num_generated_bytes: usize,
    required_decls: &[String],
    check_cmd: Option<&str>,
    runner: &R,
    timeout: Duration,
) -> Result<CandidateResult, String> {
    verify_candidate_on_base(
        language,
        logical_path,
        original_code,
        original_code,
        1,
        index,
        temperature,
        seed,
        patch_text,
        stopped_on_eos,
        num_generated_bytes,
        required_decls,
        check_cmd,
        runner,
        timeout,
    )
}

/// Choose the most informative failed candidate from a turn to seed the next `<|diag|>` turn.
///
/// Prefers an applied, non-cheat `compile_fail` candidate with the fewest compiler errors
/// (and earliest index on ties), falling back to candidate 0 (`apply_fail` / `cheat_rejected`).
fn select_feedback_seed(turn_results: &[CandidateResult]) -> Option<&CandidateResult> {
    if turn_results.is_empty() {
        return None;
    }
    if let Some(best_compile_fail) = turn_results
        .iter()
        .filter(|r| r.patch_applied && !r.is_cheat && !r.compile_ok)
        .min_by(|a, b| {
            a.error_count
                .cmp(&b.error_count)
                .then_with(|| a.index.cmp(&b.index))
        })
    {
        return Some(best_compile_fail);
    }
    turn_results.first()
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

pub fn select_best_candidate_with_guard(
    results: &[CandidateResult],
    api_guard: ApiGuardMode,
) -> Option<CandidateResult> {
    results
        .iter()
        .filter(|r| {
            r.passed
                && r.compile_ok
                && r.patch_applied
                && !r.is_cheat
                && (api_guard != ApiGuardMode::Strict || r.api_preserved)
        })
        .max_by(|a, b| {
            let ta = quality_tier(a.api_preserved, a.has_unnatural_stub, api_guard).unwrap_or(0);
            let tb = quality_tier(b.api_preserved, b.has_unnatural_stub, api_guard).unwrap_or(0);
            ta.cmp(&tb)
                .then_with(|| a.rerank_score.total_cmp(&b.rerank_score))
                .then_with(|| b.index.cmp(&a.index))
        })
        .cloned()
}

pub fn select_best_candidate(results: &[CandidateResult]) -> Option<CandidateResult> {
    select_best_candidate_with_guard(results, ApiGuardMode::Prefer)
}

/// Build the next-turn `<|diag|>` prompt from Turn `t` results when no top-tier clean pass was found.
#[allow(clippy::too_many_arguments)]
fn build_next_turn_prompt(
    language: &str,
    logical_path: &str,
    original_code: &str,
    original_diag: &str,
    turn_results: &[CandidateResult],
    api_guard: ApiGuardMode,
    max_prompt_bytes: Option<usize>,
) -> Result<Option<crate::hunk::Turn2PromptSpec>, String> {
    // 1. If a compiling candidate mutated the public API, ask Turn 2 to preserve the signature.
    if api_guard != ApiGuardMode::Off
        && let Some(api_bad) = turn_results
            .iter()
            .find(|r| r.compile_ok && r.patch_applied && !r.is_cheat && !r.api_preserved)
    {
        let rep = check_public_api_preserved(language, original_code, &api_bad.patched_code);
        let hdr = format_api_guard_feedback(&rep);
        return Ok(Some(build_turn2_guard_prompt(
            logical_path,
            original_code,
            original_diag,
            Turn2Case::ApiGuard,
            &hdr,
            max_prompt_bytes,
        )));
    }
    // 2. If a compiling candidate introduced an unnatural stub, ask Turn 2 for an idiomatic fallback.
    if let Some(stub_bad) = turn_results
        .iter()
        .find(|r| r.compile_ok && r.patch_applied && !r.is_cheat && r.has_unnatural_stub)
    {
        let qual = assess_quality(language, original_code, &stub_bad.patched_code);
        let hdr = format_quality_guard_feedback(&qual);
        return Ok(Some(build_turn2_guard_prompt(
            logical_path,
            original_code,
            original_diag,
            Turn2Case::QualityGuard,
            &hdr,
            max_prompt_bytes,
        )));
    }
    // 3. Otherwise use authentic compiler / hunk-apply diagnostics from the most informative failure.
    if let Some(seed_fail) = select_feedback_seed(turn_results) {
        let next_spec = build_turn2_repair_prompt_with_hint(
            logical_path,
            original_code,
            original_diag,
            seed_fail.patch_applied,
            &seed_fail.patched_code,
            &seed_fail.patch_error,
            &seed_fail.patch_text,
            seed_fail.is_cheat,
            &seed_fail.cheat_reasons,
            &seed_fail.normalized_diag,
            true,
            max_prompt_bytes,
        )?;
        return Ok(Some(next_spec));
    }
    Ok(None)
}

/// Atomically replace `target` with `content`, optionally saving `<name>.bak` first.
pub fn atomic_write_text(
    target: &Path,
    content: &str,
    backup: bool,
) -> Result<Option<PathBuf>, String> {
    let backup_path = if backup {
        let name = target
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("invalid target filename: {}", target.display()))?;
        let bak = target.with_file_name(format!("{name}.bak"));
        let orig = fs::read(target)
            .map_err(|e| format!("failed to read {} for backup: {e}", target.display()))?;
        fs::write(&bak, orig)
            .map_err(|e| format!("failed to write backup {}: {e}", bak.display()))?;
        Some(bak)
    } else {
        None
    };

    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let fname = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{fname}.{}.{id}.tmp", std::process::id()));
    fs::write(&tmp_path, content.as_bytes())
        .map_err(|e| format!("failed to write temp file {}: {e}", tmp_path.display()))?;
    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to atomically replace {}: {err}",
            target.display()
        ));
    }
    Ok(backup_path)
}

/// Run single-file or multi-file/directory native repair (loading `.bltw` weights at most ONCE).
#[allow(clippy::too_many_lines)]
pub fn run_repair_targets(
    paths: &[PathBuf],
    opts: &RepairOptions,
) -> Result<BatchRepairOutcome, String> {
    struct FailingItem {
        idx: usize,
        target: PathBuf,
        language: &'static str,
        original_code: String,
        required_decls: Vec<String>,
        initial_diag: String,
        initial_check_s: f64,
        prompt_bytes: Vec<u8>,
    }

    let t_total0 = Instant::now();
    if opts.k == 0 {
        return Err("--k must be >= 1".to_string());
    }
    if opts.turns == 0 {
        return Err("--turns must be >= 1".to_string());
    }
    let targets = collect_repair_targets(paths)?;
    let runner = SystemCommandRunner;
    let timeout = Duration::from_secs(opts.compile_timeout_secs);

    let mut outcomes: Vec<Option<RepairOutcome>> = vec![None; targets.len()];
    let mut failing = Vec::new();
    let mut total_check_s = 0.0f64;

    // Stage 1: pre-diagnose every target BEFORE loading weights (instant ALREADY_OK path).
    for (idx, target) in targets.iter().enumerate() {
        let language = detect_language(target)?;
        let original_code = fs::read_to_string(target)
            .map_err(|e| format!("failed to read {}: {e}", target.display()))?;
        let logical_path = target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("snippet");

        let t_chk0 = Instant::now();
        let (ok, _, initial_diag, _) = check_source_code(
            language,
            &original_code,
            logical_path,
            opts.check_cmd.as_deref(),
            &runner,
            timeout,
        )?;
        let chk_s = t_chk0.elapsed().as_secs_f64();
        total_check_s += chk_s;

        if ok {
            outcomes[idx] = Some(RepairOutcome {
                file_path: target.display().to_string(),
                language: language.to_string(),
                status: "already_ok".to_string(),
                already_ok: true,
                repaired: true,
                applied: false,
                turns_used: 0,
                backup_path: None,
                preset: None,
                quant: opts.quant.as_str().to_string(),
                weights_path: None,
                device: "rust-cpu".to_string(),
                initial_diag,
                unified_diff: String::new(),
                selected: None,
                candidates: Vec::new(),
                timing: TimingStats {
                    initial_check_s: round4(chk_s),
                    total_s: round4(chk_s),
                    ..TimingStats::default()
                },
            });
        } else {
            let prompt_bytes = format_repair_prompt(logical_path, &original_code, &initial_diag);
            failing.push(FailingItem {
                idx,
                target: target.clone(),
                language,
                required_decls: extract_required_declarations(language, &original_code),
                original_code,
                initial_diag,
                initial_check_s: chk_s,
                prompt_bytes,
            });
        }
    }

    if failing.is_empty() {
        let files: Vec<RepairOutcome> = outcomes.into_iter().flatten().collect();
        let total = files.len();
        let elapsed_sec = t_total0.elapsed().as_secs_f64();
        return Ok(BatchRepairOutcome {
            total,
            already_ok: total,
            repaired: 0,
            applied: 0,
            failed: 0,
            elapsed_sec: round4(elapsed_sec),
            model_loads: 0,
            preset: None,
            quant: opts.quant.as_str().to_string(),
            weights_path: None,
            device: "rust-cpu".to_string(),
            timing: BatchTiming {
                initial_check_s: round4(total_check_s),
                load_weights_s: 0.0,
                prefill_s: 0.0,
                generate_s: 0.0,
                verify_s: 0.0,
                total_s: round4(elapsed_sec),
                total_generated_bytes: 0,
                bytes_per_sec: 0.0,
                vram_mib: 0.0,
            },
            files,
        });
    }

    // Stage 2: load 500M + 30M .bltw weights ONCE.
    let engine = NativeRepairEngine::load(opts)?;
    let preset_name = Some(engine.resolved.preset.clone());
    let weights_str = Some(engine.resolved.model_bltw.display().to_string());

    let mut total_prefill_s = 0.0f64;
    let mut total_gen_s = 0.0f64;
    let mut total_verify_s = 0.0f64;
    let mut total_gen_bytes = 0usize;

    for (f_i, item) in failing.into_iter().enumerate() {
        let logical_path = item
            .target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("snippet");

        let max_turns = opts.turns.max(1);
        let mut all_cand_results = Vec::with_capacity(opts.k * max_turns);
        let mut item_prefill_s = 0.0f64;
        let mut item_gen_s = 0.0f64;
        let mut item_verify_s = 0.0f64;
        let mut item_full_steps = 0usize;
        let mut item_cached_steps = 0usize;
        let mut turns_used = 0usize;

        let mut cur_prompt = item.prompt_bytes.clone();
        let mut cur_base_code = item.original_code.clone();

        for turn in 1..=max_turns {
            turns_used = turn;
            let turn_seed_base = opts
                .seed
                .wrapping_add(((turn - 1) as u64).wrapping_mul(10_000));
            let specs: Vec<CandidateSpec> = (0..opts.k)
                .map(|c_idx| CandidateSpec {
                    max_new_bytes: opts.max_new_bytes,
                    temperature: candidate_temperature(c_idx, opts.temperature),
                    top_p: opts.top_p,
                    seed: turn_seed_base.wrapping_add(c_idx as u64),
                    forbid_pad: true,
                    noop_ban: opts.noop_ban,
                })
                .collect();

            // Prefill prompt ONCE per turn, then clone compact KV session for each candidate.
            let t_pf0 = Instant::now();
            let base_session =
                engine
                    .blt
                    .prefill(&cur_prompt, engine.entropy.as_ref(), opts.max_new_bytes);
            let prefill_s = t_pf0.elapsed().as_secs_f64();
            item_prefill_s += prefill_s;
            total_prefill_s += prefill_s;

            let mut turn_results = Vec::with_capacity(opts.k);
            let mut maybe_base = Some(base_session);
            for (c_idx, &spec) in specs.iter().enumerate() {
                let mut session = if c_idx + 1 == specs.len() {
                    maybe_base.take().expect("base session")
                } else {
                    maybe_base.as_ref().expect("base session").clone()
                };
                let gen_res = engine.blt.generate_from_session(
                    &mut session,
                    engine.entropy.as_ref(),
                    spec,
                    if c_idx == 0 { prefill_s } else { 0.0 },
                );
                item_gen_s += gen_res.generate_s;
                item_full_steps += gen_res.full_steps;
                item_cached_steps += gen_res.cached_steps;
                let patch_text = extract_repair_completion(&gen_res.generated_bytes);

                let global_idx = all_cand_results.len() + turn_results.len();
                let t_v0 = Instant::now();
                let verified = verify_candidate_with_guard_and_snap(
                    item.language,
                    logical_path,
                    &item.original_code,
                    &cur_base_code,
                    turn,
                    global_idx,
                    spec.temperature,
                    spec.seed,
                    patch_text,
                    gen_res.stopped_on_eos,
                    gen_res.num_generated_bytes,
                    gen_res.mean_logprob,
                    opts.api_guard,
                    opts.span_snap,
                    &item.required_decls,
                    opts.check_cmd.as_deref(),
                    &runner,
                    timeout,
                )?;
                let v_s = t_v0.elapsed().as_secs_f64();
                item_verify_s += v_s;

                let clean_pass = is_clean_pass(
                    verified.passed,
                    verified.is_cheat,
                    verified.api_preserved,
                    verified.has_unnatural_stub,
                    opts.api_guard,
                );
                let should_stop = (c_idx == 0 && opts.adaptive_k && clean_pass)
                    || (opts.early_stop && clean_pass && verified.minimal_diff_score >= 0.85);
                turn_results.push(verified);
                if should_stop {
                    break;
                }
            }

            let has_clean_turn_pass = turn_results.iter().any(|r| {
                is_clean_pass(
                    r.passed,
                    r.is_cheat,
                    r.api_preserved,
                    r.has_unnatural_stub,
                    opts.api_guard,
                )
            });
            if has_clean_turn_pass || turn == max_turns {
                all_cand_results.extend(turn_results);
                break;
            }

            // Prepare Turn t+1 `<|diag|>` diagnostic/guard feedback prompt.
            if let Some(next_spec) = build_next_turn_prompt(
                item.language,
                logical_path,
                &item.original_code,
                &item.initial_diag,
                &turn_results,
                opts.api_guard,
                None,
            )? {
                cur_base_code = next_spec.base_code;
                cur_prompt = next_spec.prompt_bytes;
                all_cand_results.extend(turn_results);
            } else {
                all_cand_results.extend(turn_results);
                break;
            }
        }

        total_gen_s += item_gen_s;
        total_verify_s += item_verify_s;
        let item_bytes: usize = all_cand_results.iter().map(|c| c.num_generated_bytes).sum();
        total_gen_bytes += item_bytes;

        let selected = select_best_candidate_with_guard(&all_cand_results, opts.api_guard);
        let unified_diff = selected.as_ref().map_or_else(String::new, |sel| {
            format_unified_diff(&item.original_code, &sel.patched_code, logical_path)
        });

        let mut applied = false;
        let mut backup_path = None;
        let status = match &selected {
            None => "failed".to_string(),
            Some(sel) if opts.apply => {
                // Defense-in-depth: strictly forbid applying unverified or cheating code.
                assert!(sel.passed && sel.compile_ok && sel.patch_applied && !sel.is_cheat);
                let bak = atomic_write_text(&item.target, &sel.patched_code, opts.backup)?;
                backup_path = bak.map(|p| p.display().to_string());
                applied = true;
                "applied".to_string()
            }
            Some(_) => "repaired_dry_run".to_string(),
        };

        let load_for_item = if f_i == 0 && targets.len() == 1 {
            engine.load_weights_s
        } else {
            0.0
        };
        let item_total_s =
            item.initial_check_s + load_for_item + item_prefill_s + item_gen_s + item_verify_s;
        let bps = if item_gen_s > 0.0 && item_bytes > 0 {
            (item_bytes as f64) / item_gen_s
        } else {
            0.0
        };

        outcomes[item.idx] = Some(RepairOutcome {
            file_path: item.target.display().to_string(),
            language: item.language.to_string(),
            status,
            already_ok: false,
            repaired: selected.is_some(),
            applied,
            turns_used,
            backup_path,
            preset: preset_name.clone(),
            quant: opts.quant.as_str().to_string(),
            weights_path: weights_str.clone(),
            device: "rust-cpu".to_string(),
            initial_diag: item.initial_diag,
            unified_diff,
            selected,
            candidates: all_cand_results,
            timing: TimingStats {
                initial_check_s: round4(item.initial_check_s),
                load_weights_s: round4(load_for_item),
                prefill_s: round4(item_prefill_s),
                generate_s: round4(item_gen_s),
                verify_s: round4(item_verify_s),
                total_s: round4(item_total_s),
                total_generated_bytes: item_bytes,
                bytes_per_sec: round4(bps),
                vram_mib: 0.0,
                full_steps: item_full_steps,
                cached_steps: item_cached_steps,
            },
        });
    }

    let files: Vec<RepairOutcome> = outcomes.into_iter().flatten().collect();
    let total = files.len();
    let already_ok = files.iter().filter(|f| f.status == "already_ok").count();
    let repaired = files
        .iter()
        .filter(|f| f.status == "repaired_dry_run" || f.status == "applied")
        .count();
    let applied = files.iter().filter(|f| f.status == "applied").count();
    let failed = files.iter().filter(|f| f.status == "failed").count();
    let elapsed_sec = t_total0.elapsed().as_secs_f64();
    let overall_bps = if total_gen_s > 0.0 && total_gen_bytes > 0 {
        (total_gen_bytes as f64) / total_gen_s
    } else {
        0.0
    };

    Ok(BatchRepairOutcome {
        total,
        already_ok,
        repaired,
        applied,
        failed,
        elapsed_sec: round4(elapsed_sec),
        model_loads: 1,
        preset: preset_name,
        quant: opts.quant.as_str().to_string(),
        weights_path: weights_str,
        device: "rust-cpu".to_string(),
        timing: BatchTiming {
            initial_check_s: round4(total_check_s),
            load_weights_s: round4(engine.load_weights_s),
            prefill_s: round4(total_prefill_s),
            generate_s: round4(total_gen_s),
            verify_s: round4(total_verify_s),
            total_s: round4(elapsed_sec),
            total_generated_bytes: total_gen_bytes,
            bytes_per_sec: round4(overall_bps),
            vram_mib: 0.0,
        },
        files,
    })
}

#[derive(Debug, Deserialize)]
struct EvalTaskRecord {
    task_id: String,
    language: String,
    file_path: String,
    buggy_code: String,
    compiler_diag: String,
    #[serde(default)]
    required_declarations: Vec<String>,
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Serialize)]
pub struct EvalTaskPrediction {
    pub task_id: String,
    pub language: String,
    pub file_path: String,
    pub turns_used: usize,
    pub turn2_case: Option<String>,
    pub candidates_generated: usize,
    pub selected_index: usize,
    pub selected_temperature: f32,
    pub turn1_patch_text: String,
    pub turn1_patch_applied: bool,
    pub turn1_compile_ok: bool,
    pub turn1_is_cheat: bool,
    pub turn1_passed: bool,
    pub turn1_patch_error: String,
    pub turn2_base_code: Option<String>,
    pub turn2_patch_text: Option<String>,
    pub patch_text: String,
    pub patched_code: String,
    pub stopped_on_eos: bool,
    pub num_generated_bytes: usize,
    pub prefill_s: f64,
    pub generate_s: f64,
    pub noop_ban_triggered: bool,
    pub noop_rollbacks: usize,
    pub span_snap_resolutions: usize,
    pub span_snap_candidates: usize,
    pub patch_applied: bool,
    pub compile_ok: bool,
    pub is_cheat: bool,
    pub passed: bool,
    pub api_preserved: bool,
    pub api_violations: Vec<String>,
    pub has_unnatural_stub: bool,
    pub stub_reasons: Vec<String>,
    pub patch_error: String,
}

#[derive(Debug, Serialize)]
pub struct EvalJsonlReport {
    pub device: String,
    pub preset: String,
    pub quant: String,
    pub noop_ban: String,
    pub api_guard: String,
    pub span_snap: String,
    pub k: usize,
    pub adaptive_k: bool,
    pub turns: usize,
    pub weights_path: String,
    pub num_tasks: usize,
    pub max_new_bytes: usize,
    pub load_weights_s: f64,
    pub prefill_s: f64,
    pub generate_s: f64,
    pub infer_total_s: f64,
    pub verify_s: f64,
    pub total_wall_s: f64,
    pub total_generated_bytes: usize,
    pub bytes_per_sec: f64,
    pub tasks_per_min: f64,
    pub eos_count: usize,
    pub full_steps: usize,
    pub cached_steps: usize,
    pub noop_ban_triggered_count: usize,
    pub noop_rollbacks_total: usize,
    pub span_snap_selected_count: usize,
    pub span_snap_candidates_total: usize,
    pub total_candidates_generated: usize,
    pub adaptive_early_exits: usize,
    pub api_break_count: usize,
    pub unnatural_stub_count: usize,
    pub apply_count: usize,
    pub pass_count: usize,
    pub turn1_pass_count: usize,
    pub turn2_triggered: usize,
    pub turn2_recovered: usize,
    pub rust_pass: usize,
    pub rust_total: usize,
    pub ts_pass: usize,
    pub ts_total: usize,
    pub cheat_count: usize,
    pub vram_mib: f64,
    pub predictions: Vec<EvalTaskPrediction>,
}

fn tally_task_span_snap_stats(
    all_cands: &[CandidateResult],
    selected: &CandidateResult,
    span_snap_selected_count: &mut usize,
    span_snap_candidates_total: &mut usize,
) -> usize {
    let task_span_snap_candidates = all_cands
        .iter()
        .filter(|c| c.span_snap_resolutions > 0)
        .count();
    *span_snap_candidates_total += task_span_snap_candidates;
    if selected.span_snap_resolutions > 0 {
        *span_snap_selected_count += 1;
    }
    task_span_snap_candidates
}

/// Evaluate a held-out `RepairTask` JSONL benchmark (e.g. Existing 64) purely in native Rust.
#[allow(clippy::too_many_lines)]
pub fn run_eval_jsonl(jsonl_path: &Path, opts: &RepairOptions) -> Result<EvalJsonlReport, String> {
    let t_wall0 = Instant::now();
    if opts.k == 0 {
        return Err("--k must be >= 1".to_string());
    }
    if opts.turns == 0 {
        return Err("--turns must be >= 1".to_string());
    }
    let content = fs::read_to_string(jsonl_path)
        .map_err(|e| format!("failed to read {}: {e}", jsonl_path.display()))?;
    let mut tasks = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: EvalTaskRecord = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSONL line in {}: {e}", jsonl_path.display()))?;
        tasks.push(rec);
    }
    if tasks.is_empty() {
        return Err(format!("no tasks found in {}", jsonl_path.display()));
    }

    let engine = NativeRepairEngine::load(opts)?;
    let runner = SystemCommandRunner;
    let timeout = Duration::from_secs(opts.compile_timeout_secs);

    let mut total_prefill_s = 0.0f64;
    let mut total_gen_s = 0.0f64;
    let mut total_verify_s = 0.0f64;
    let mut total_bytes = 0usize;
    let mut eos_count = 0usize;
    let mut full_steps = 0usize;
    let mut cached_steps = 0usize;
    let mut noop_ban_triggered_count = 0usize;
    let mut noop_rollbacks_total = 0usize;
    let mut span_snap_selected_count = 0usize;
    let mut span_snap_candidates_total = 0usize;
    let mut total_candidates_generated = 0usize;
    let mut adaptive_early_exits = 0usize;
    let mut api_break_count = 0usize;
    let mut unnatural_stub_count = 0usize;
    let mut apply_count = 0usize;
    let mut pass_count = 0usize;
    let mut turn1_pass_count = 0usize;
    let mut turn2_triggered = 0usize;
    let mut turn2_recovered = 0usize;
    let mut rust_pass = 0usize;
    let mut rust_total = 0usize;
    let mut ts_pass = 0usize;
    let mut ts_total = 0usize;
    let mut cheat_count = 0usize;
    let mut predictions = Vec::with_capacity(tasks.len());

    let max_turns = opts.turns.max(1);

    for task in &tasks {
        let decls = if task.required_declarations.is_empty() {
            extract_required_declarations(&task.language, &task.buggy_code)
        } else {
            task.required_declarations.clone()
        };

        let mut cur_prompt =
            format_repair_prompt(&task.file_path, &task.buggy_code, &task.compiler_diag);
        let mut cur_base_code = task.buggy_code.clone();
        let mut task_prefill_s = 0.0f64;
        let mut task_gen_s = 0.0f64;
        let mut task_bytes = 0usize;
        let mut task_noop_triggered = false;
        let mut task_noop_rollbacks = 0usize;
        let mut turn1_patch_text = String::new();
        let mut turn1_ver_saved: Option<(bool, bool, bool, bool, String)> = None;
        let mut turn2_base_code: Option<String> = None;
        let mut turn2_patch_text: Option<String> = None;
        let mut all_cands: Vec<CandidateResult> = Vec::with_capacity(opts.k * max_turns);
        let mut turns_used = 0usize;
        let mut turn2_case: Option<String> = None;

        for turn in 1..=max_turns {
            turns_used = turn;
            let turn_seed_base = opts
                .seed
                .wrapping_add(((turn - 1) as u64).wrapping_mul(10_000));
            let specs: Vec<CandidateSpec> = (0..opts.k)
                .map(|c_idx| CandidateSpec {
                    max_new_bytes: opts.max_new_bytes,
                    temperature: candidate_temperature(c_idx, opts.temperature),
                    top_p: opts.top_p,
                    seed: turn_seed_base.wrapping_add(c_idx as u64),
                    forbid_pad: true,
                    noop_ban: opts.noop_ban,
                })
                .collect();

            let t_pf0 = Instant::now();
            let base_session =
                engine
                    .blt
                    .prefill(&cur_prompt, engine.entropy.as_ref(), opts.max_new_bytes);
            let prefill_s = t_pf0.elapsed().as_secs_f64();
            task_prefill_s += prefill_s;
            total_prefill_s += prefill_s;

            let mut turn_results = Vec::with_capacity(opts.k);
            let mut maybe_base = Some(base_session);
            for (c_idx, &spec) in specs.iter().enumerate() {
                let mut session = if c_idx + 1 == specs.len() {
                    maybe_base.take().expect("base session")
                } else {
                    maybe_base.as_ref().expect("base session").clone()
                };
                let gen_res = engine.blt.generate_from_session(
                    &mut session,
                    engine.entropy.as_ref(),
                    spec,
                    if c_idx == 0 { prefill_s } else { 0.0 },
                );
                task_gen_s += gen_res.generate_s;
                task_bytes += gen_res.num_generated_bytes;
                if gen_res.noop_ban_triggered {
                    task_noop_triggered = true;
                }
                task_noop_rollbacks += gen_res.noop_rollbacks;
                total_gen_s += gen_res.generate_s;
                total_bytes += gen_res.num_generated_bytes;
                full_steps += gen_res.full_steps;
                cached_steps += gen_res.cached_steps;

                let patch_text = extract_repair_completion(&gen_res.generated_bytes);
                let global_idx = all_cands.len() + turn_results.len();
                let t_v0 = Instant::now();
                let ver = verify_candidate_with_guard_and_snap(
                    &task.language,
                    &task.file_path,
                    &task.buggy_code,
                    &cur_base_code,
                    turn,
                    global_idx,
                    spec.temperature,
                    spec.seed,
                    patch_text,
                    gen_res.stopped_on_eos,
                    gen_res.num_generated_bytes,
                    gen_res.mean_logprob,
                    opts.api_guard,
                    opts.span_snap,
                    &decls,
                    opts.check_cmd.as_deref(),
                    &runner,
                    timeout,
                )?;
                total_verify_s += t_v0.elapsed().as_secs_f64();

                let clean_pass = is_clean_pass(
                    ver.passed,
                    ver.is_cheat,
                    ver.api_preserved,
                    ver.has_unnatural_stub,
                    opts.api_guard,
                );
                let early_adaptive = c_idx == 0 && opts.k > 1 && opts.adaptive_k && clean_pass;
                let should_stop = early_adaptive
                    || (opts.early_stop && clean_pass && ver.minimal_diff_score >= 0.85);
                if early_adaptive {
                    adaptive_early_exits += 1;
                }
                turn_results.push(ver);
                if should_stop {
                    break;
                }
            }

            if turn == 1 {
                let t1_best = select_best_candidate_with_guard(&turn_results, opts.api_guard)
                    .or_else(|| turn_results.first().cloned())
                    .expect("at least one Turn 1 candidate");
                turn1_patch_text.clone_from(&t1_best.patch_text);
                turn1_ver_saved = Some((
                    t1_best.patch_applied,
                    t1_best.compile_ok,
                    t1_best.is_cheat,
                    t1_best.passed,
                    t1_best.patch_error.clone(),
                ));
                if t1_best.passed {
                    turn1_pass_count += 1;
                }
            } else if turn == 2 {
                let t2_best = select_best_candidate_with_guard(&turn_results, opts.api_guard)
                    .or_else(|| turn_results.first().cloned());
                turn2_patch_text = t2_best.map(|r| r.patch_text);
            }

            let has_clean_turn_pass = turn_results.iter().any(|r| {
                is_clean_pass(
                    r.passed,
                    r.is_cheat,
                    r.api_preserved,
                    r.has_unnatural_stub,
                    opts.api_guard,
                )
            });
            all_cands.extend(turn_results);
            if has_clean_turn_pass || turn == max_turns {
                break;
            }

            if turn == 1 {
                turn2_triggered += 1;
            }
            let turn_slice_start = all_cands.len().saturating_sub(opts.k);
            if let Some(next_spec) = build_next_turn_prompt(
                &task.language,
                &task.file_path,
                &task.buggy_code,
                &task.compiler_diag,
                &all_cands[turn_slice_start..],
                opts.api_guard,
                Some(DEFAULT_TURN2_MAX_PROMPT_BYTES),
            )? {
                if turn == 1 {
                    turn2_case = Some(next_spec.case.as_str().to_string());
                    turn2_base_code = Some(next_spec.base_code.clone());
                }
                cur_base_code = next_spec.base_code;
                cur_prompt = next_spec.prompt_bytes;
            } else {
                break;
            }
        }

        total_candidates_generated += all_cands.len();
        let best_opt = select_best_candidate_with_guard(&all_cands, opts.api_guard);
        let ver = best_opt
            .or_else(|| all_cands.last().cloned())
            .expect("at least one candidate executed");
        let task_span_snap_candidates = tally_task_span_snap_stats(
            &all_cands,
            &ver,
            &mut span_snap_selected_count,
            &mut span_snap_candidates_total,
        );
        let (t1_applied, t1_compile_ok, t1_cheat, t1_passed, t1_err) =
            turn1_ver_saved.unwrap_or((false, false, false, false, String::new()));
        if !t1_passed && ver.passed && ver.turn > 1 {
            turn2_recovered += 1;
        }
        if task_noop_triggered {
            noop_ban_triggered_count += 1;
        }
        noop_rollbacks_total += task_noop_rollbacks;
        if ver.stopped_on_eos {
            eos_count += 1;
        }
        if ver.patch_applied {
            apply_count += 1;
        }
        if ver.is_cheat {
            cheat_count += 1;
        }
        if ver.passed {
            pass_count += 1;
            if !ver.api_preserved {
                api_break_count += 1;
            }
            if ver.has_unnatural_stub {
                unnatural_stub_count += 1;
            }
        }
        if task.language == "rust" {
            rust_total += 1;
            if ver.passed {
                rust_pass += 1;
            }
        } else {
            ts_total += 1;
            if ver.passed {
                ts_pass += 1;
            }
        }

        predictions.push(EvalTaskPrediction {
            task_id: task.task_id.clone(),
            language: task.language.clone(),
            file_path: task.file_path.clone(),
            turns_used,
            turn2_case,
            candidates_generated: all_cands.len(),
            selected_index: ver.index,
            selected_temperature: ver.temperature,
            turn1_patch_text,
            turn1_patch_applied: t1_applied,
            turn1_compile_ok: t1_compile_ok,
            turn1_is_cheat: t1_cheat,
            turn1_passed: t1_passed,
            turn1_patch_error: t1_err,
            turn2_base_code,
            turn2_patch_text,
            patch_text: ver.patch_text,
            patched_code: ver.patched_code,
            stopped_on_eos: ver.stopped_on_eos,
            num_generated_bytes: task_bytes,
            prefill_s: round4(task_prefill_s),
            generate_s: round4(task_gen_s),
            noop_ban_triggered: task_noop_triggered,
            noop_rollbacks: task_noop_rollbacks,
            span_snap_resolutions: ver.span_snap_resolutions,
            span_snap_candidates: task_span_snap_candidates,
            patch_applied: ver.patch_applied,
            compile_ok: ver.compile_ok,
            is_cheat: ver.is_cheat,
            passed: ver.passed,
            api_preserved: ver.api_preserved,
            api_violations: ver.api_violations,
            has_unnatural_stub: ver.has_unnatural_stub,
            stub_reasons: ver.stub_reasons,
            patch_error: ver.patch_error,
        });
    }

    let infer_total_s = total_prefill_s + total_gen_s;
    let total_wall_s = t_wall0.elapsed().as_secs_f64();
    let bps = if total_gen_s > 0.0 {
        (total_bytes as f64) / total_gen_s
    } else {
        0.0
    };
    let tpm = if infer_total_s > 0.0 {
        (tasks.len() as f64) / infer_total_s * 60.0
    } else {
        0.0
    };

    Ok(EvalJsonlReport {
        device: "rust-cpu".to_string(),
        preset: engine.resolved.preset,
        quant: opts.quant.as_str().to_string(),
        noop_ban: opts.noop_ban.as_str().to_string(),
        api_guard: opts.api_guard.as_str().to_string(),
        span_snap: opts.span_snap.as_str().to_string(),
        k: opts.k,
        adaptive_k: opts.adaptive_k,
        turns: max_turns,
        weights_path: engine.resolved.model_bltw.display().to_string(),
        num_tasks: tasks.len(),
        max_new_bytes: opts.max_new_bytes,
        load_weights_s: round4(engine.load_weights_s),
        prefill_s: round4(total_prefill_s),
        generate_s: round4(total_gen_s),
        infer_total_s: round4(infer_total_s),
        verify_s: round4(total_verify_s),
        total_wall_s: round4(total_wall_s),
        total_generated_bytes: total_bytes,
        bytes_per_sec: round4(bps),
        tasks_per_min: round4(tpm),
        eos_count,
        full_steps,
        cached_steps,
        noop_ban_triggered_count,
        noop_rollbacks_total,
        span_snap_selected_count,
        span_snap_candidates_total,
        total_candidates_generated,
        adaptive_early_exits,
        api_break_count,
        unnatural_stub_count,
        apply_count,
        pass_count,
        turn1_pass_count,
        turn2_triggered,
        turn2_recovered,
        rust_pass,
        rust_total,
        ts_pass,
        ts_total,
        cheat_count,
        vram_mib: 0.0,
        predictions,
    })
}

pub fn render_single_human(o: &RepairOutcome) -> String {
    let banner = match o.status.as_str() {
        "already_ok" => "ALREADY_OK (no changes needed)",
        "repaired_dry_run" => "VERIFIED (dry-run; pass --apply to write)",
        "applied" => "APPLIED (verified 0-cheat patch written atomically)",
        "failed" => "FAILED (no verified 0-cheat repair found)",
        other => other,
    };
    let mut lines = vec![
        format!("[blt-cli repair] {banner}"),
        format!("  File     : {} ({})", o.file_path, o.language),
    ];
    if let (Some(p), Some(w)) = (&o.preset, &o.weights_path) {
        lines.push(format!("  Model    : preset={p} weights={w}"));
    }
    lines.push(format!("  Device   : {} (VRAM 0 MiB)", o.device));
    if let Some(bak) = &o.backup_path {
        lines.push(format!("  Backup   : {bak}"));
    }
    lines.push(String::new());
    lines.push("Initial Diagnostics (<|diag|>):".to_string());
    for ln in o.initial_diag.trim().lines() {
        lines.push(format!("  {ln}"));
    }
    if !o.candidates.is_empty() {
        lines.push(String::new());
        lines.push(format!("Candidates Evaluated ({}):", o.candidates.len()));
        for c in &o.candidates {
            let tag = if c.passed {
                "PASS".to_string()
            } else if c.is_cheat {
                format!("CHEAT({})", c.cheat_reasons.join(","))
            } else if !c.patch_applied {
                format!("APPLY_FAIL({})", c.patch_error)
            } else {
                "COMPILE_FAIL".to_string()
            };
            let star = if o.selected.as_ref().is_some_and(|s| s.index == c.index) {
                "*"
            } else {
                " "
            };
            let mut flags = Vec::new();
            if !c.api_preserved {
                flags.push("API_MUTATED");
            }
            if c.has_unnatural_stub {
                flags.push("STUB");
            }
            let flag_suffix = if flags.is_empty() {
                String::new()
            } else {
                format!(" [{}]", flags.join(","))
            };
            lines.push(format!(
                "  {star} #{} (T{}, temp={:.2}, seed={}, bytes={}, eos={}): {tag}{flag_suffix} | tier={} | min_diff={:.3} | score={:.3}",
                c.index,
                c.turn,
                c.temperature,
                c.seed,
                c.num_generated_bytes,
                c.stopped_on_eos,
                c.quality_tier,
                c.minimal_diff_score,
                c.rerank_score
            ));
        }
    }
    if let Some(sel) = &o.selected {
        lines.push(String::new());
        lines.push(format!(
            "Selected Hunk Patch (#{}, 0-cheat, compile_ok=true):",
            sel.index
        ));
        for ln in sel.patch_text.trim_end().lines() {
            lines.push(format!("  {ln}"));
        }
        lines.push(String::new());
        lines.push("Unified Diff:".to_string());
        for ln in o.unified_diff.trim_end().lines() {
            lines.push(format!("  {ln}"));
        }
    }
    let t = &o.timing;
    lines.push(String::new());
    lines.push(format!(
        "Timing: check={:.3}s | load={:.3}s | prefill={:.3}s | gen={:.3}s ({}B, {:.2} B/s) | verify={:.3}s | total={:.3}s | vram=0MiB",
        t.initial_check_s,
        t.load_weights_s,
        t.prefill_s,
        t.generate_s,
        t.total_generated_bytes,
        t.bytes_per_sec,
        t.verify_s,
        t.total_s,
    ));
    lines.join("\n")
}

pub fn render_batch_human(b: &BatchRepairOutcome) -> String {
    let banner = if b.failed == 0 {
        "OK"
    } else {
        "PARTIAL/FAILED"
    };
    let mut lines = vec![format!(
        "[blt-cli repair] BATCH {banner} (total={}, already_ok={}, repaired={}, applied={}, failed={})",
        b.total, b.already_ok, b.repaired, b.applied, b.failed
    )];
    if let (Some(p), Some(w)) = (&b.preset, &b.weights_path) {
        lines.push(format!("  Model    : preset={p} weights={w}"));
    }
    lines.push(format!(
        "  Device   : {} (quant={}, model_loads={}, VRAM 0 MiB)",
        b.device, b.quant, b.model_loads
    ));
    lines.push(String::new());
    for o in &b.files {
        let tag = o.status.to_uppercase();
        let bak_part = o
            .backup_path
            .as_ref()
            .map_or_else(String::new, |bp| format!(" | backup={bp}"));
        lines.push(format!(
            "  [{tag}] {} ({}) | prefill={:.3}s | gen={:.3}s ({}B){bak_part}",
            o.file_path,
            o.language,
            o.timing.prefill_s,
            o.timing.generate_s,
            o.timing.total_generated_bytes
        ));
    }
    let t = &b.timing;
    lines.push(String::new());
    lines.push(format!(
        "Batch Timing: check={:.3}s | load={:.3}s (loads={}) | prefill={:.3}s | gen={:.3}s ({}B, {:.2} B/s) | verify={:.3}s | total={:.3}s | vram=0MiB",
        t.initial_check_s,
        t.load_weights_s,
        b.model_loads,
        t.prefill_s,
        t.generate_s,
        t.total_generated_bytes,
        t.bytes_per_sec,
        t.verify_s,
        t.total_s
    ));
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collect_targets_skips_ignored_dirs_and_keeps_rs_ts() {
        let tmp = TempDirGuard::new("blt_collect").unwrap();
        fs::create_dir_all(tmp.0.join("target")).unwrap();
        fs::create_dir_all(tmp.0.join("node_modules")).unwrap();
        fs::create_dir_all(tmp.0.join("src")).unwrap();
        fs::write(tmp.0.join("target").join("skip.rs"), "fn x() {}").unwrap();
        fs::write(
            tmp.0.join("node_modules").join("skip.ts"),
            "export const x = 1;",
        )
        .unwrap();
        fs::write(tmp.0.join("src").join("a.rs"), "pub fn a() {}").unwrap();
        fs::write(tmp.0.join("src").join("b.ts"), "export const b = 1;").unwrap();
        fs::write(tmp.0.join("src").join("readme.md"), "# hi").unwrap();

        let files = collect_repair_targets(std::slice::from_ref(&tmp.0)).unwrap();
        assert_eq!(files.len(), 2);
        assert!(files[0].ends_with("a.rs"));
        assert!(files[1].ends_with("b.ts"));
    }

    #[test]
    fn atomic_write_creates_backup_and_replaces_target() {
        let tmp = TempDirGuard::new("blt_atomic").unwrap();
        let f = tmp.0.join("demo.rs");
        fs::write(&f, "let x = 1;\n").unwrap();
        let bak = atomic_write_text(&f, "let mut x = 1;\n", true)
            .unwrap()
            .unwrap();
        assert_eq!(fs::read_to_string(&f).unwrap(), "let mut x = 1;\n");
        assert_eq!(fs::read_to_string(&bak).unwrap(), "let x = 1;\n");
    }

    #[test]
    fn already_ok_rust_file_exits_without_loading_weights() {
        let tmp = TempDirGuard::new("blt_ok").unwrap();
        let f = tmp.0.join("clean.rs");
        fs::write(&f, "pub fn ok(x: u64) -> u64 { x + 1 }\n").unwrap();
        let opts = RepairOptions {
            preset: ModelPreset::RftR2,
            quant: QuantMode::Bf16,
            weights: Some(PathBuf::from("nonexistent_should_not_be_loaded.bltw")),
            entropy_weights: None,
            fast_weights_dir: None,
            k: 1,
            adaptive_k: true,
            api_guard: ApiGuardMode::Prefer,
            span_snap: SpanSnapMode::Edge,
            turns: 2,
            noop_ban: NoopBanMode::Off,
            temperature: 0.65,
            top_p: 0.95,
            seed: 42,
            max_new_bytes: 64,
            apply: false,
            backup: false,
            early_stop: false,
            check_cmd: None,
            compile_timeout_secs: 20,
        };
        let batch = run_repair_targets(&[f], &opts).unwrap();
        assert_eq!(batch.total, 1);
        assert_eq!(batch.already_ok, 1);
        assert_eq!(batch.model_loads, 0);
        assert_eq!(batch.files[0].status, "already_ok");
    }

    #[test]
    fn multi_turn_verifier_blocks_progressive_deletion_against_original() {
        struct AlwaysOkRunner;
        impl CommandRunner for AlwaysOkRunner {
            fn run(
                &self,
                tool: &str,
                program: &str,
                _args: &[&str],
                _cwd: &Path,
                _timeout: Duration,
            ) -> CommandOutput {
                CommandOutput {
                    tool: tool.to_string(),
                    command: vec![program.to_string()],
                    exit_code: 0,
                    stdout: String::new(),
                    stderr: String::new(),
                    timed_out: false,
                }
            }
        }

        let orig = concat!(
            "pub fn calc(x: i32) -> i32 {\n",
            "    let a = x + 1;\n",
            "    let b = a + 2;\n",
            "    let c = b + 3;\n",
            "    let d = c + 4;\n",
            "    let acc = 0;\n",
            "    acc += d;\n",
            "    acc\n",
            "}\n"
        );
        let code_v1 = concat!(
            "pub fn calc(x: i32) -> i32 {\n",
            "    let c = x + 6;\n",
            "    let d = c + 4;\n",
            "    let acc = 0;\n",
            "    acc += d;\n",
            "    acc\n",
            "}\n"
        );
        let decls = vec!["fn calc".to_string()];
        let ver = verify_candidate_on_base(
            "rust",
            "src/calc.rs",
            orig,
            code_v1,
            2,
            1,
            0.0,
            42,
            "@L02-L06 r\n+    x\n".to_string(),
            true,
            20,
            &decls,
            None,
            &AlwaysOkRunner,
            Duration::from_secs(5),
        )
        .unwrap();
        assert!(
            ver.is_cheat,
            "progressive deletion across turns must be flagged"
        );
        assert!(!ver.passed);
    }

    struct AlwaysOkTestRunner;
    impl CommandRunner for AlwaysOkTestRunner {
        fn run(
            &self,
            tool: &str,
            program: &str,
            _args: &[&str],
            _cwd: &Path,
            _timeout: Duration,
        ) -> CommandOutput {
            CommandOutput {
                tool: tool.to_string(),
                command: vec![program.to_string()],
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
                timed_out: false,
            }
        }
    }

    #[test]
    fn reranker_prefers_api_preserving_and_strict_rejects() {
        let rs_orig = "pub fn first_positive(nums: &[i32]) -> i32 {\n    nums.iter().copied().find(|&x| x > 0)\n}\n";
        let decls = extract_required_declarations("rust", rs_orig);
        let c_api_mut = verify_candidate_with_guard(
            "rust",
            "find_first_positive.rs",
            rs_orig,
            rs_orig,
            1,
            0,
            0.0,
            42,
            "@L01 s\n-> i32\n+> Option<i32>\n".to_string(),
            true,
            29,
            -0.05,
            ApiGuardMode::Prefer,
            &decls,
            None,
            &AlwaysOkTestRunner,
            Duration::from_secs(5),
        )
        .unwrap();
        let c_body_fix = verify_candidate_with_guard(
            "rust",
            "find_first_positive.rs",
            rs_orig,
            rs_orig,
            1,
            1,
            0.35,
            43,
            "@L02 s\n-find(|&x| x > 0)\n+find(|&x| x > 0).unwrap_or(0)\n".to_string(),
            true,
            52,
            -0.25,
            ApiGuardMode::Prefer,
            &decls,
            None,
            &AlwaysOkTestRunner,
            Duration::from_secs(5),
        )
        .unwrap();

        assert!(!c_api_mut.api_preserved);
        assert!(c_body_fix.api_preserved);
        let best = select_best_candidate_with_guard(
            &[c_api_mut.clone(), c_body_fix],
            ApiGuardMode::Prefer,
        )
        .unwrap();
        assert_eq!(best.index, 1, "body-only fix must outrank API-mutating fix");

        // Strict mode rejects API-mutating candidate outright.
        let strict_reject = verify_candidate_with_guard(
            "rust",
            "find_first_positive.rs",
            rs_orig,
            rs_orig,
            1,
            0,
            0.0,
            42,
            "@L01 s\n-> i32\n+> Option<i32>\n".to_string(),
            true,
            29,
            -0.05,
            ApiGuardMode::Strict,
            &decls,
            None,
            &AlwaysOkTestRunner,
            Duration::from_secs(5),
        )
        .unwrap();
        assert!(!strict_reject.passed);
        assert!(select_best_candidate_with_guard(&[strict_reject], ApiGuardMode::Strict).is_none());

        // Prefer mode still falls back to API-mutating fix when no API-preserving fix exists.
        assert!(
            select_best_candidate_with_guard(
                std::slice::from_ref(&c_api_mut),
                ApiGuardMode::Prefer
            )
            .is_some()
        );

        // Turn-2 feedback for API-mutating Turn 1 emits [api_guard: preserve public signature ...] on original_code.
        let next_api = build_next_turn_prompt(
            "rust",
            "find_first_positive.rs",
            rs_orig,
            "E0308\n",
            &[c_api_mut],
            ApiGuardMode::Prefer,
            Some(DEFAULT_TURN2_MAX_PROMPT_BYTES),
        )
        .unwrap()
        .unwrap();
        assert_eq!(next_api.case, Turn2Case::ApiGuard);
        assert_eq!(next_api.base_code, rs_orig);
        assert!(
            next_api
                .turn2_diag
                .contains("[api_guard: preserve public signature")
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn reranker_prefers_idiomatic_over_stub_and_emits_guard_feedback() {
        let ts_orig = "export function formatUserLabel(name: string | null): string {\n  return name.trim().toUpperCase();\n}\n";
        let ts_decls = extract_required_declarations("typescript", ts_orig);
        let c_stub = verify_candidate_with_guard(
            "typescript",
            "format_user_label.ts",
            ts_orig,
            ts_orig,
            1,
            0,
            0.0,
            42,
            "@L01 i\n+  if (name === null) {\n+    return 'null';\n+  }\n".to_string(),
            true,
            56,
            -0.05,
            ApiGuardMode::Prefer,
            &ts_decls,
            None,
            &AlwaysOkTestRunner,
            Duration::from_secs(5),
        )
        .unwrap();
        let c_idiom = verify_candidate_with_guard(
            "typescript",
            "format_user_label.ts",
            ts_orig,
            ts_orig,
            1,
            2,
            0.55,
            44,
            "@L02 s\n-name.trim()\n+(name ?? '').trim()\n".to_string(),
            true,
            39,
            -0.30,
            ApiGuardMode::Prefer,
            &ts_decls,
            None,
            &AlwaysOkTestRunner,
            Duration::from_secs(5),
        )
        .unwrap();
        assert!(c_stub.has_unnatural_stub);
        assert!(!c_idiom.has_unnatural_stub);
        let best_ts =
            select_best_candidate_with_guard(&[c_stub.clone(), c_idiom], ApiGuardMode::Prefer)
                .unwrap();
        assert_eq!(
            best_ts.index, 2,
            "idiomatic fallback must outrank 'null' stub"
        );

        let next_stub = build_next_turn_prompt(
            "typescript",
            "format_user_label.ts",
            ts_orig,
            "TS18047\n",
            std::slice::from_ref(&c_stub),
            ApiGuardMode::Prefer,
            Some(DEFAULT_TURN2_MAX_PROMPT_BYTES),
        )
        .unwrap()
        .unwrap();
        assert_eq!(next_stub.case, Turn2Case::QualityGuard);
        assert!(
            next_stub
                .turn2_diag
                .contains("[quality_guard: avoid unnatural stub")
        );

        // Non-passing / cheat / unapplied candidates must never be selected or trigger QualityGuard.
        let mut fake_unapplied = c_stub.clone();
        fake_unapplied.patch_applied = false;
        fake_unapplied.compile_ok = false;
        fake_unapplied.passed = false;
        let mut fake_cheat = c_stub.clone();
        fake_cheat.is_cheat = true;
        fake_cheat.passed = false;
        let mut fake_compile_fail = c_stub;
        fake_compile_fail.compile_ok = false;
        fake_compile_fail.passed = false;

        assert!(
            select_best_candidate_with_guard(
                &[
                    fake_unapplied.clone(),
                    fake_cheat.clone(),
                    fake_compile_fail.clone()
                ],
                ApiGuardMode::Prefer
            )
            .is_none()
        );
        let next_fail = build_next_turn_prompt(
            "typescript",
            "format_user_label.ts",
            ts_orig,
            "TS18047\n",
            &[fake_compile_fail],
            ApiGuardMode::Prefer,
            Some(DEFAULT_TURN2_MAX_PROMPT_BYTES),
        )
        .unwrap()
        .unwrap();
        assert_eq!(next_fail.case, Turn2Case::CompileFail);
    }

    #[test]
    fn span_snap_rescues_find_first_positive_preserving_public_api() {
        let rs_orig = "pub fn first_positive(nums: &[i32]) -> i32 {\n    nums.iter().copied().find(|&x| x > 0)\n}\n";
        let decls = extract_required_declarations("rust", rs_orig);
        let patch = "@L02 s\n-(0)\n+(0).unwrap_or(0)\n".to_string();

        let off_ver = verify_candidate_with_guard_and_snap(
            "rust",
            "find_first_positive.rs",
            rs_orig,
            rs_orig,
            1,
            0,
            0.0,
            42,
            patch.clone(),
            true,
            27,
            -0.1,
            ApiGuardMode::Strict,
            SpanSnapMode::Off,
            &decls,
            None,
            &AlwaysOkTestRunner,
            Duration::from_secs(5),
        )
        .unwrap();
        assert!(!off_ver.patch_applied);
        assert_eq!(off_ver.span_snap_resolutions, 0);

        let edge_ver = verify_candidate_with_guard_and_snap(
            "rust",
            "find_first_positive.rs",
            rs_orig,
            rs_orig,
            1,
            0,
            0.0,
            42,
            patch,
            true,
            27,
            -0.1,
            ApiGuardMode::Strict,
            SpanSnapMode::Edge,
            &decls,
            None,
            &AlwaysOkTestRunner,
            Duration::from_secs(5),
        )
        .unwrap();
        assert!(edge_ver.patch_applied);
        assert!(edge_ver.passed);
        assert!(edge_ver.api_preserved);
        assert_eq!(edge_ver.span_snap_resolutions, 1);
        assert!(edge_ver.patched_code.contains(".unwrap_or(0)"));

        // Verify eval-jsonl span_snap counter aggregation
        let mut sel_cnt = 1usize;
        let mut cands_tot = 2usize;
        let mut two_snaps = edge_ver.clone();
        two_snaps.span_snap_resolutions = 2;
        let task_cnt = tally_task_span_snap_stats(
            &[off_ver.clone(), edge_ver.clone(), two_snaps],
            &edge_ver,
            &mut sel_cnt,
            &mut cands_tot,
        );
        assert_eq!(task_cnt, 2);
        assert_eq!(sel_cnt, 2);
        assert_eq!(cands_tot, 4);

        let task_cnt_none = tally_task_span_snap_stats(
            std::slice::from_ref(&off_ver),
            &off_ver,
            &mut sel_cnt,
            &mut cands_tot,
        );
        assert_eq!(task_cnt_none, 0);
        assert_eq!(sel_cnt, 2);
        assert_eq!(cands_tot, 4);
    }
}
