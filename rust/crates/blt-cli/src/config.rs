//! User configuration (`%APPDATA%/blt-cli/config.toml`), multi-tier asset resolution, and `blt-cli doctor`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use blt_infer::{NoopBanMode, QuantMode, default_bltq_path};
use serde::Serialize;

use crate::hunk::SpanSnapMode;
use crate::repair::{ModelPreset, RepairOptions, find_rustc_program, find_tsc_program};

/// Parsed user configuration loaded from `%APPDATA%\blt-cli\config.toml` (or `$XDG_CONFIG_HOME/blt-cli/config.toml`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct UserConfig {
    pub home_dir: Option<PathBuf>,
    pub data_dir: Option<PathBuf>,
    pub weights_dir: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub default_preset: Option<String>,
    pub default_quant: Option<String>,
    pub default_turns: Option<usize>,
    pub default_noop_ban: Option<String>,
    pub default_span_snap: Option<String>,
}

/// Resolution result paired with human-readable origin label (`cli`, `env:...`, `config`, `cwd`, `fallback`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ResolvedDir {
    pub path: PathBuf,
    pub source: String,
}

/// Return the default user configuration file path (`%APPDATA%\blt-cli\config.toml` on Windows).
pub fn default_config_path() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("BLT_CLI_CONFIG")
        && !explicit.trim().is_empty()
    {
        return Some(PathBuf::from(explicit.trim()));
    }
    if cfg!(windows) {
        if let Ok(appdata) = env::var("APPDATA")
            && !appdata.trim().is_empty()
        {
            return Some(
                PathBuf::from(appdata.trim())
                    .join("blt-cli")
                    .join("config.toml"),
            );
        }
        if let Ok(profile) = env::var("USERPROFILE")
            && !profile.trim().is_empty()
        {
            return Some(
                PathBuf::from(profile.trim())
                    .join("AppData")
                    .join("Roaming")
                    .join("blt-cli")
                    .join("config.toml"),
            );
        }
        None
    } else if let Ok(xdg) = env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        Some(
            PathBuf::from(xdg.trim())
                .join("blt-cli")
                .join("config.toml"),
        )
    } else if let Ok(home) = env::var("HOME")
        && !home.trim().is_empty()
    {
        Some(
            PathBuf::from(home.trim())
                .join(".config")
                .join("blt-cli")
                .join("config.toml"),
        )
    } else {
        None
    }
}

fn unquote_toml_value(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('\'') && trimmed.ends_with('\'') {
        // TOML literal string: no escape processing.
        return trimmed[1..trimmed.len() - 1].to_string();
    }
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        let inner = &trimmed[1..trimmed.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('\\') | None => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => out.push('\r'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else {
                out.push(c);
            }
        }
        return out;
    }
    trimmed.to_string()
}

fn strip_toml_inline_comment(val: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in val.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return val[..idx].trim_end(),
                _ => {}
            }
        }
    }
    val.trim_end()
}

/// Parse flat TOML configuration text into [`UserConfig`].
pub fn parse_user_config_toml(text: &str) -> UserConfig {
    let mut kv: BTreeMap<String, String> = BTreeMap::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('[') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = unquote_toml_value(strip_toml_inline_comment(v));
        if !key.is_empty() && !val.is_empty() {
            kv.insert(key, val);
        }
    }

    UserConfig {
        home_dir: kv.get("home_dir").map(PathBuf::from),
        data_dir: kv.get("data_dir").map(PathBuf::from),
        weights_dir: kv.get("weights_dir").map(PathBuf::from),
        cache_dir: kv.get("cache_dir").map(PathBuf::from),
        default_preset: kv.get("default_preset").cloned(),
        default_quant: kv.get("default_quant").cloned(),
        default_turns: kv
            .get("default_turns")
            .and_then(|s| s.parse::<usize>().ok()),
        default_noop_ban: kv.get("default_noop_ban").cloned(),
        default_span_snap: kv.get("default_span_snap").cloned(),
    }
}

/// Load [`UserConfig`] from the default config path if it exists.
pub fn load_user_config() -> (Option<PathBuf>, UserConfig) {
    let Some(path) = default_config_path() else {
        return (None, UserConfig::default());
    };
    let cfg = fs::read_to_string(&path).map_or_default(|txt| parse_user_config_toml(&txt));
    (Some(path), cfg)
}

/// Resolve the fast-weights / `.bltw` + `.bltq` cache directory with strict 4-tier precedence:
/// 1. Explicit CLI argument (`--cache-dir` / `--fast-weights-dir`)
/// 2. Environment variables (`BLT_CACHE_DIR`, `BLT_WEIGHTS_DIR`, `BLT_FAST_WEIGHTS_DIR`, `BLT_RUST_TS_HOME`)
/// 3. User config file (`%APPDATA%\blt-cli\config.toml`)
/// 4. Relative CWD search (100% backward compatibility inside repository) + system fallback
pub fn resolve_cache_dir(explicit: Option<&Path>, cfg: &UserConfig) -> ResolvedDir {
    // Tier 1: Explicit CLI arg
    if let Some(p) = explicit {
        return ResolvedDir {
            path: p.to_path_buf(),
            source: "cli".to_string(),
        };
    }

    // Tier 2: Environment variables
    for key in ["BLT_CACHE_DIR", "BLT_WEIGHTS_DIR", "BLT_FAST_WEIGHTS_DIR"] {
        if let Ok(raw) = env::var(key)
            && !raw.trim().is_empty()
        {
            return ResolvedDir {
                path: PathBuf::from(raw.trim()),
                source: format!("env:{key}"),
            };
        }
    }
    if let Ok(home) = env::var("BLT_RUST_TS_HOME")
        && !home.trim().is_empty()
    {
        let base = PathBuf::from(home.trim());
        for rel in ["fast-weights", "data/fast-weights"] {
            let cand = base.join(rel);
            if cand.is_dir() {
                return ResolvedDir {
                    path: cand,
                    source: "env:BLT_RUST_TS_HOME".to_string(),
                };
            }
        }
    }

    // Tier 3: User config file (`config.toml`)
    if let Some(ref p) = cfg.cache_dir {
        return ResolvedDir {
            path: p.clone(),
            source: "config.toml:cache_dir".to_string(),
        };
    }
    if let Some(ref p) = cfg.weights_dir {
        return ResolvedDir {
            path: p.clone(),
            source: "config.toml:weights_dir".to_string(),
        };
    }

    // Tier 4: Relative CWD search (repo backward compatibility)
    if let Ok(cwd) = env::current_dir() {
        for rel in ["fast-weights", "data/fast-weights", "../fast-weights"] {
            let cand = cwd.join(rel);
            if cand.is_dir() {
                return ResolvedDir {
                    path: cand,
                    source: format!("cwd:{rel}"),
                };
            }
        }
    }

    let legacy_f = PathBuf::from("F:/cache/blt-rust-ts/fast-weights");
    if legacy_f.is_dir() {
        return ResolvedDir {
            path: legacy_f,
            source: "default_fallback".to_string(),
        };
    }

    ResolvedDir {
        path: env::temp_dir().join("blt-rust-ts").join("fast-weights"),
        source: "temp_fallback".to_string(),
    }
}

/// Resolve the BLT-RustTS `data` directory (used for local `tools/ts/tsc` and temp verification).
pub fn resolve_data_dir(cfg: &UserConfig) -> Option<ResolvedDir> {
    if let Ok(raw) = env::var("BLT_DATA_ROOT")
        && !raw.trim().is_empty()
    {
        return Some(ResolvedDir {
            path: PathBuf::from(raw.trim()),
            source: "env:BLT_DATA_ROOT".to_string(),
        });
    }
    if let Ok(home) = env::var("BLT_RUST_TS_HOME")
        && !home.trim().is_empty()
    {
        let cand = PathBuf::from(home.trim()).join("data");
        if cand.is_dir() {
            return Some(ResolvedDir {
                path: cand,
                source: "env:BLT_RUST_TS_HOME".to_string(),
            });
        }
    }
    if let Some(ref p) = cfg.data_dir {
        return Some(ResolvedDir {
            path: p.clone(),
            source: "config.toml:data_dir".to_string(),
        });
    }
    if let Some(ref p) = cfg.home_dir {
        let cand = p.join("data");
        if cand.is_dir() {
            return Some(ResolvedDir {
                path: cand,
                source: "config.toml:home_dir".to_string(),
            });
        }
    }
    if let Ok(cwd) = env::current_dir() {
        let cand = cwd.join("data");
        if cand.is_dir() {
            return Some(ResolvedDir {
                path: cand,
                source: "cwd:data".to_string(),
            });
        }
    }
    let legacy = PathBuf::from("F:/source/blt-rust-ts/data");
    if legacy.is_dir() {
        return Some(ResolvedDir {
            path: legacy,
            source: "default_fallback".to_string(),
        });
    }
    None
}

#[derive(Debug, Clone, Serialize)]
pub struct FileCheck {
    pub path: Option<String>,
    pub exists: bool,
    pub size_mib: Option<f64>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolCheck {
    pub name: String,
    pub program: String,
    pub ok: bool,
    pub version: Option<String>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub version: String,
    pub binary_path: String,
    pub config_path: Option<String>,
    pub config_exists: bool,
    pub default_preset: String,
    pub default_quant: String,
    pub default_turns: usize,
    pub default_noop_ban: String,
    pub default_span_snap: String,
    pub cache_dir: ResolvedDir,
    pub cache_dir_exists: bool,
    pub data_dir: Option<ResolvedDir>,
    pub model_weights: FileCheck,
    pub model_quant_cache: Option<FileCheck>,
    pub entropy_weights: FileCheck,
    pub entropy_quant_cache: Option<FileCheck>,
    pub rustc: ToolCheck,
    pub tsc: ToolCheck,
    pub healthy: bool,
    pub issues: Vec<String>,
}

fn inspect_file(path: Option<&Path>, label: &str) -> FileCheck {
    match path {
        Some(p) if p.is_file() => {
            let size_mib = fs::metadata(p)
                .ok()
                .map(|m| ((m.len() as f64) / (1024.0 * 1024.0) * 100.0).round() / 100.0);
            FileCheck {
                path: Some(p.display().to_string()),
                exists: true,
                size_mib,
                note: "OK".to_string(),
            }
        }
        Some(p) => FileCheck {
            path: Some(p.display().to_string()),
            exists: false,
            size_mib: None,
            note: format!("MISSING ({label})"),
        },
        None => FileCheck {
            path: None,
            exists: false,
            size_mib: None,
            note: format!("NOT_FOUND ({label})"),
        },
    }
}

fn probe_tool(name: &str, program: &str, version_arg: &str) -> ToolCheck {
    let res = Command::new(program).arg(version_arg).output();
    match res {
        Ok(out) if out.status.success() => {
            let ver = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            let ver_final = if ver.is_empty() {
                String::from_utf8_lossy(&out.stderr)
                    .lines()
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_string()
            } else {
                ver
            };
            ToolCheck {
                name: name.to_string(),
                program: program.to_string(),
                ok: true,
                version: Some(ver_final),
                note: "OK".to_string(),
            }
        }
        Ok(out) => ToolCheck {
            name: name.to_string(),
            program: program.to_string(),
            ok: false,
            version: None,
            note: format!("exited with status {}", out.status),
        },
        Err(err) => ToolCheck {
            name: name.to_string(),
            program: program.to_string(),
            ok: false,
            version: None,
            note: format!("not executable ({err})"),
        },
    }
}

/// Run comprehensive environment, weights, `.bltq` cache, and compiler health checks (`blt-cli doctor`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_doctor(
    preset: ModelPreset,
    quant: QuantMode,
    default_turns: usize,
    default_noop_ban: NoopBanMode,
    default_span_snap: SpanSnapMode,
    explicit_weights: Option<PathBuf>,
    explicit_entropy: Option<String>,
    explicit_cache_dir: Option<&Path>,
) -> DoctorReport {
    let (config_path_opt, cfg) = load_user_config();
    let config_exists = config_path_opt.as_ref().is_some_and(|p| p.is_file());
    let cache_dir = resolve_cache_dir(explicit_cache_dir, &cfg);
    let cache_dir_exists = cache_dir.path.is_dir();
    let data_dir = resolve_data_dir(&cfg);

    let probe_opts = RepairOptions {
        preset,
        quant,
        weights: explicit_weights,
        entropy_weights: explicit_entropy,
        fast_weights_dir: Some(cache_dir.path.clone()),
        k: 1,
        adaptive_k: true,
        api_guard: crate::api_guard::ApiGuardMode::Prefer,
        span_snap: default_span_snap,
        turns: default_turns,
        noop_ban: default_noop_ban,
        temperature: 0.65,
        top_p: 0.95,
        seed: 42,
        max_new_bytes: 160,
        apply: false,
        backup: false,
        early_stop: false,
        check_cmd: None,
        compile_timeout_secs: 20,
    };

    let mut issues = Vec::new();
    let (model_weights, model_quant_cache, entropy_weights, entropy_quant_cache) =
        match crate::repair::resolve_weights(&probe_opts) {
            Ok(resolved) => {
                let mw = inspect_file(Some(&resolved.model_bltw), "500M .bltw");
                let mq = match quant {
                    QuantMode::Bf16 => None,
                    QuantMode::Q8 | QuantMode::Q4 => {
                        let q_path = default_bltq_path(&resolved.model_bltw, quant);
                        let fc = inspect_file(Some(&q_path), &format!("500M {quant} .bltq cache"));
                        if !fc.exists {
                            issues.push(format!(
                                "500M {quant} cache missing at {} (will auto-build on first run, or run `blt-cli repair` once)",
                                q_path.display()
                            ));
                        }
                        Some(fc)
                    }
                };
                let ew = inspect_file(resolved.entropy_bltw.as_deref(), "30M entropy .bltw");
                let eq = match (quant, resolved.entropy_bltw.as_deref()) {
                    (QuantMode::Bf16, _) | (_, None) => None,
                    (QuantMode::Q8 | QuantMode::Q4, Some(ep)) => {
                        let q_path = default_bltq_path(ep, quant);
                        let fc = inspect_file(Some(&q_path), &format!("30M {quant} .bltq cache"));
                        if !fc.exists {
                            issues
                                .push(format!("30M {quant} cache missing at {}", q_path.display()));
                        }
                        Some(fc)
                    }
                };
                if !ew.exists {
                    issues.push(format!(
                        "30M entropy weights not found in {} (heuristic patching fallback would be used)",
                        cache_dir.path.display()
                    ));
                }
                (mw, mq, ew, eq)
            }
            Err(err) => {
                issues.push(format!(
                    "{err}. Set BLT_CACHE_DIR / BLT_WEIGHTS_DIR or run scripts/install_blt_cli.ps1 to configure config.toml."
                ));
                (
                    FileCheck {
                        path: None,
                        exists: false,
                        size_mib: None,
                        note: err,
                    },
                    None,
                    FileCheck {
                        path: None,
                        exists: false,
                        size_mib: None,
                        note: "NOT_CHECKED".to_string(),
                    },
                    None,
                )
            }
        };

    let rustc_prog = find_rustc_program();
    let rustc = probe_tool("rustc", &rustc_prog, "--version");
    if !rustc.ok {
        issues.push(format!(
            "rustc unavailable ({}): install Rust toolchain or set BLT_RUSTC_BIN",
            rustc.note
        ));
    }

    let (tsc_prog, _) = find_tsc_program();
    let tsc = probe_tool("tsc", &tsc_prog, "--version");
    if !tsc.ok {
        issues.push(format!(
            "tsc unavailable ({}): install TypeScript or set BLT_TSC_BIN / BLT_RUST_TS_HOME",
            tsc.note
        ));
    }

    let binary_path =
        env::current_exe().map_or_else(|_| "blt-cli".to_string(), |p| p.display().to_string());

    let healthy = issues.is_empty() && model_weights.exists && rustc.ok && tsc.ok;

    DoctorReport {
        version: env!("CARGO_PKG_VERSION").to_string(),
        binary_path,
        config_path: config_path_opt.map(|p| p.display().to_string()),
        config_exists,
        default_preset: preset.as_str().to_string(),
        default_quant: quant.as_str().to_string(),
        default_turns,
        default_noop_ban: default_noop_ban.as_str().to_string(),
        default_span_snap: default_span_snap.as_str().to_string(),
        cache_dir,
        cache_dir_exists,
        data_dir,
        model_weights,
        model_quant_cache,
        entropy_weights,
        entropy_quant_cache,
        rustc,
        tsc,
        healthy,
        issues,
    }
}

/// Render [`DoctorReport`] for human terminal inspection.
pub fn render_doctor_human(r: &DoctorReport) -> String {
    let status = if r.healthy { "OK" } else { "ISSUES_DETECTED" };
    let mut lines = vec![
        format!("[blt-cli doctor] {status} (v{})", r.version),
        format!("  Binary         : {}", r.binary_path),
        format!(
            "  Config         : {} ({})",
            r.config_path.as_deref().unwrap_or("<none>"),
            if r.config_exists { "found" } else { "missing" }
        ),
        format!(
            "  Defaults       : preset={} | quant={} | turns={} | noop_ban={} | span_snap={}",
            r.default_preset,
            r.default_quant,
            r.default_turns,
            r.default_noop_ban,
            r.default_span_snap
        ),
        format!(
            "  Cache Dir      : {} [source={}, {}]",
            r.cache_dir.path.display(),
            r.cache_dir.source,
            if r.cache_dir_exists { "OK" } else { "MISSING" }
        ),
    ];
    if let Some(ref dd) = r.data_dir {
        lines.push(format!(
            "  Data Dir       : {} [source={}]",
            dd.path.display(),
            dd.source
        ));
    }
    let fmt_fc = |label: &str, fc: &FileCheck| -> String {
        let sz = fc
            .size_mib
            .map_or_else(String::new, |s| format!(" ({s:.2} MiB)"));
        format!(
            "  {label:<15}: {} [{}{sz}]",
            fc.path.as_deref().unwrap_or("<not found>"),
            fc.note
        )
    };
    lines.push(fmt_fc("Model .bltw", &r.model_weights));
    if let Some(ref mq) = r.model_quant_cache {
        lines.push(fmt_fc("Model .bltq", mq));
    }
    lines.push(fmt_fc("Entropy .bltw", &r.entropy_weights));
    if let Some(ref eq) = r.entropy_quant_cache {
        lines.push(fmt_fc("Entropy .bltq", eq));
    }
    lines.push(format!(
        "  rustc          : {} [{}]{}",
        r.rustc.program,
        r.rustc.note,
        r.rustc
            .version
            .as_deref()
            .map_or_else(String::new, |v| format!(" — {v}"))
    ));
    lines.push(format!(
        "  tsc            : {} [{}]{}",
        r.tsc.program,
        r.tsc.note,
        r.tsc
            .version
            .as_deref()
            .map_or_else(String::new, |v| format!(" — {v}"))
    ));
    if !r.issues.is_empty() {
        lines.push(String::new());
        lines.push("Remediation / Issues:".to_string());
        for issue in &r.issues {
            lines.push(format!("  - {issue}"));
        }
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_flat_toml_with_comments_and_windows_paths() {
        let raw = r#"
# BLT-RustTS user config
home_dir = "F:/source/blt-rust-ts"
data_dir = 'F:\source\blt-rust-ts\data'
cache_dir = "F:\\cache\\blt-rust-ts\\fast-weights" # inline comment
default_preset = "phase7b"
default_quant = "q8"
default_turns = 2
default_noop_ban = "rollback"
"#;
        let cfg = parse_user_config_toml(raw);
        assert_eq!(cfg.home_dir, Some(PathBuf::from("F:/source/blt-rust-ts")));
        assert_eq!(
            cfg.data_dir,
            Some(PathBuf::from(r"F:\source\blt-rust-ts\data"))
        );
        assert_eq!(
            cfg.cache_dir,
            Some(PathBuf::from(r"F:\cache\blt-rust-ts\fast-weights"))
        );
        assert_eq!(cfg.default_preset.as_deref(), Some("phase7b"));
        assert_eq!(cfg.default_quant.as_deref(), Some("q8"));
        assert_eq!(cfg.default_turns, Some(2));
        assert_eq!(cfg.default_noop_ban.as_deref(), Some("rollback"));
    }

    #[test]
    fn resolve_cache_dir_prefers_cli_over_config() {
        let cfg = UserConfig {
            cache_dir: Some(PathBuf::from("F:/from-config")),
            ..UserConfig::default()
        };
        let explicit = PathBuf::from("F:/from-cli");
        let res = resolve_cache_dir(Some(&explicit), &cfg);
        assert_eq!(res.path, explicit);
        assert_eq!(res.source, "cli");
    }

    #[test]
    fn doctor_reports_unhealthy_with_actionable_issue_on_missing_cache_dir() {
        let missing =
            env::temp_dir().join(format!("blt_cli_doctor_missing_{}", std::process::id()));
        let _ = fs::remove_dir_all(&missing);
        let rep = run_doctor(
            ModelPreset::Phase7b,
            QuantMode::Q8,
            1,
            NoopBanMode::MinMarginRollback,
            SpanSnapMode::Edge,
            None,
            None,
            Some(missing.as_path()),
        );
        assert!(!rep.healthy);
        assert!(!rep.model_weights.exists);
        assert_ne!(rep.issues.len(), 0);
        let rendered = render_doctor_human(&rep);
        assert!(rendered.contains("ISSUES_DETECTED"));
        assert!(rendered.contains("Remediation / Issues:"));
    }
}
