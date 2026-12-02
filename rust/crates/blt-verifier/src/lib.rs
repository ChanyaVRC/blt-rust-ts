//! Deterministic RLVR verification harness for Rust (`cargo check` / `cargo clippy` / `cargo test`)
//! and TypeScript (`tsc --noEmit` / `oxlint` / `vitest run`).
//!
//! External process execution is abstracted via [`CommandRunner`] so every verification branch,
//! diagnostic parser, `<|diag|>` formatter, and reward formula is deterministically unit-testable.

#![forbid(unsafe_code)]

use std::fmt;
use std::fmt::Write as _;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use blt_bytes::format_diag;
use serde::{Deserialize, Serialize};

/// Target language selection for workspace verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Rust,
    TypeScript,
    Auto,
}

/// Concrete language resolved from [`Language`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResolvedLanguage {
    Rust,
    TypeScript,
}

impl ResolvedLanguage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::TypeScript => "typescript",
        }
    }
}

/// Error returned when workspace language auto-detection fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifierError(pub String);

impl fmt::Display for VerifierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "verifier error: {}", self.0)
    }
}

impl std::error::Error for VerifierError {}

/// Captured output of a single external verification command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandOutput {
    pub tool: String,
    pub command: Vec<String>,
    pub exit_code: i32,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
}

/// Abstraction over external process execution for deterministic testing.
pub trait CommandRunner {
    fn run(
        &self,
        tool: &str,
        program: &str,
        args: &[&str],
        cwd: &Path,
        timeout: Duration,
    ) -> CommandOutput;
}

/// Production [`CommandRunner`] backed by `std::process::Command` with timeout & pipe capture.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemCommandRunner;

impl SystemCommandRunner {
    fn spawn_command(
        program: &str,
        args: &[&str],
        cwd: &Path,
    ) -> std::io::Result<std::process::Child> {
        let direct = Command::new(program)
            .args(args)
            .current_dir(cwd)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn();

        #[cfg(windows)]
        if let Err(ref err) = direct
            && err.kind() == std::io::ErrorKind::NotFound
        {
            // Support Windows `.cmd` / `.bat` shims (e.g., `tsc.cmd`, `oxlint.cmd`, `vitest.cmd`).
            let mut cmd_args = Vec::with_capacity(args.len() + 2);
            cmd_args.push("/C");
            cmd_args.push(program);
            cmd_args.extend_from_slice(args);
            return Command::new("cmd")
                .args(&cmd_args)
                .current_dir(cwd)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn();
        }

        direct
    }
}

impl CommandRunner for SystemCommandRunner {
    fn run(
        &self,
        tool: &str,
        program: &str,
        args: &[&str],
        cwd: &Path,
        timeout: Duration,
    ) -> CommandOutput {
        let mut command = Vec::with_capacity(args.len() + 1);
        command.push(program.to_string());
        command.extend(args.iter().map(|s| (*s).to_string()));

        let mut child = match Self::spawn_command(program, args, cwd) {
            Ok(c) => c,
            Err(err) => {
                return CommandOutput {
                    tool: tool.to_string(),
                    command,
                    exit_code: 127,
                    timed_out: false,
                    stdout: String::new(),
                    stderr: err.to_string(),
                };
            }
        };

        let stdout_handle = child.stdout.take().map(|mut pipe| {
            thread::spawn(move || {
                let mut buf = String::new();
                let _ = pipe.read_to_string(&mut buf);
                buf
            })
        });
        let stderr_handle = child.stderr.take().map(|mut pipe| {
            thread::spawn(move || {
                let mut buf = String::new();
                let _ = pipe.read_to_string(&mut buf);
                buf
            })
        });

        let start = Instant::now();
        let mut timed_out = false;
        let exit_code = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status.code().unwrap_or(1),
                Ok(None) => {
                    if start.elapsed() >= timeout {
                        timed_out = true;
                        let _ = child.kill();
                        let _ = child.wait();
                        break 124;
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break 1,
            }
        };

        let stdout = stdout_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        let mut stderr = stderr_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if timed_out {
            if !stderr.is_empty() && !stderr.ends_with('\n') {
                stderr.push('\n');
            }
            let _ = write!(
                stderr,
                "Command timed out after {:.1}s",
                timeout.as_secs_f64()
            );
        }

        CommandOutput {
            tool: tool.to_string(),
            command,
            exit_code,
            timed_out,
            stdout,
            stderr,
        }
    }
}

/// Diagnostic severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
    Info,
}

impl Severity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
            Self::Info => "info",
        }
    }
}

/// Single normalized compiler, linter, or test diagnostic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub tool: String,
    pub severity: Severity,
    pub file: String,
    pub line: Option<u32>,
    pub column: Option<u32>,
    pub code: Option<String>,
    pub message: String,
}

impl Diagnostic {
    /// Format into compact single-line diagnostic text for `<|diag|>`.
    pub fn format_line(&self) -> String {
        let mut loc = self.file.clone();
        if let Some(line) = self.line {
            loc.push(':');
            loc.push_str(&line.to_string());
            if let Some(col) = self.column {
                loc.push(':');
                loc.push_str(&col.to_string());
            }
        }
        let code_part = self
            .code
            .as_deref()
            .map_or_else(String::new, |c| format!("[{c}] "));
        if loc.is_empty() {
            format!("{}: {code_part}{}", self.severity.as_str(), self.message)
        } else {
            format!(
                "{loc}: {}: {code_part}{}",
                self.severity.as_str(),
                self.message
            )
        }
    }
}

/// Deterministic RLVR reward breakdown (Design Doc §4 Phase 4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RewardBreakdown {
    pub build_reward: f64,
    pub test_reward: f64,
    pub lint_reward: f64,
    pub warning_delta_reward: f64,
    pub minimal_diff_reward: f64,
    pub total: f64,
}

/// Configuration for running workspace verification and computing deterministic RLVR rewards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyConfig {
    pub timeout: Duration,
    pub run_check: bool,
    pub run_lint: bool,
    pub run_tests: bool,
    pub warnings_before: Option<usize>,
    pub diff_lines_changed: Option<usize>,
    pub max_diff_budget: usize,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(120),
            run_check: true,
            run_lint: true,
            run_tests: true,
            warnings_before: None,
            diff_lines_changed: None,
            max_diff_budget: 50,
        }
    }
}

/// Aggregated verification result, diagnostics, `<|diag|>` serialization, and deterministic reward.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub language: ResolvedLanguage,
    pub passed: bool,
    pub build_passed: bool,
    pub lint_passed: bool,
    pub tests_passed: bool,
    pub error_count: usize,
    pub warning_count: usize,
    pub results: Vec<CommandOutput>,
    pub diagnostics: Vec<Diagnostic>,
    pub reward: RewardBreakdown,
}

impl VerificationReport {
    /// Render diagnostics as compact text suitable for `<|diag|>`.
    pub fn to_diag_text(&self) -> String {
        if self.diagnostics.is_empty() {
            return "OK (0 errors, 0 warnings)\n".to_string();
        }
        let mut out = self
            .diagnostics
            .iter()
            .map(Diagnostic::format_line)
            .collect::<Vec<_>>()
            .join("\n");
        out.push('\n');
        out
    }

    /// Encode diagnostics as a UTF-8 control-protocol `<|diag|>` byte sequence.
    pub fn to_diag_bytes(&self) -> Vec<u8> {
        format_diag(self.language.as_str(), &self.to_diag_text())
    }
}

/// Compute deterministic RLVR reward from verification outcomes.
///
/// Reward components (bounded in `[-1.0, 1.0]`):
/// - Build pass (`cargo check` / `tsc --noEmit`): `+0.30`
/// - Test pass (`cargo test` / `vitest run`, requires build pass): `+0.40`
/// - Clean lint (`cargo clippy -D warnings` / `oxlint`): `+0.15`
/// - Warning delta (when `warnings_before` provided): up to `+0.10` for reduction, `-0.05` penalty if increased
/// - Minimal diff bonus (when `diff_lines_changed` provided and build+tests passed): up to `+0.05`
pub fn compute_reward(
    build_passed: bool,
    lint_passed: bool,
    tests_passed: bool,
    warnings_before: Option<usize>,
    warnings_after: usize,
    diff_lines_changed: Option<usize>,
    max_diff_budget: usize,
) -> RewardBreakdown {
    let build_reward = if build_passed { 0.30 } else { 0.0 };
    let test_reward = if build_passed && tests_passed {
        0.40
    } else {
        0.0
    };
    let lint_reward = if build_passed && lint_passed && warnings_after == 0 {
        0.15
    } else {
        0.0
    };

    let warning_delta_reward = match warnings_before {
        Some(before) if before > 0 && warnings_after < before => {
            let reduced = (before - warnings_after) as f64;
            0.10 * (reduced / (before as f64)).clamp(0.0, 1.0)
        }
        Some(before) if warnings_after > before => -0.05,
        _ => 0.0,
    };

    let minimal_diff_reward = match diff_lines_changed {
        Some(changed) if build_passed && tests_passed && max_diff_budget > 0 => {
            let ratio = (changed.min(max_diff_budget) as f64) / (max_diff_budget as f64);
            0.05 * (1.0 - ratio)
        }
        _ => 0.0,
    };

    let total =
        (build_reward + test_reward + lint_reward + warning_delta_reward + minimal_diff_reward)
            .clamp(-1.0, 1.0);

    RewardBreakdown {
        build_reward,
        test_reward,
        lint_reward,
        warning_delta_reward,
        minimal_diff_reward,
        total,
    }
}

/// Detect whether `workspace` is a Rust or TypeScript project.
pub fn detect_language(workspace: &Path) -> Result<ResolvedLanguage, VerifierError> {
    if workspace.join("Cargo.toml").is_file() {
        return Ok(ResolvedLanguage::Rust);
    }
    if workspace.join("tsconfig.json").is_file() || workspace.join("package.json").is_file() {
        return Ok(ResolvedLanguage::TypeScript);
    }
    Err(VerifierError(format!(
        "could not detect Rust (Cargo.toml) or TypeScript (tsconfig.json/package.json) in {}",
        workspace.display()
    )))
}

/// Parse short-format `rustc` / `cargo check` / `cargo clippy` / `cargo test` diagnostics.
pub fn parse_rust_diagnostics(tool: &str, text: &str) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(d) = parse_colon_loc_diagnostic(tool, line) {
            diags.push(d);
            continue;
        }
        if let Some(rest) = line.strip_prefix("test ")
            && let Some(test_name) = rest.strip_suffix(" ... FAILED")
        {
            diags.push(Diagnostic {
                tool: tool.to_string(),
                severity: Severity::Error,
                file: String::new(),
                line: None,
                column: None,
                code: Some("test_failed".to_string()),
                message: format!("test {} FAILED", test_name.trim()),
            });
        }
    }
    diags
}

/// Parse `tsc --noEmit`, `oxlint --format unix`, and `vitest run` diagnostics.
pub fn parse_ts_diagnostics(tool: &str, text: &str) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(d) = parse_tsc_line(tool, line) {
            diags.push(d);
            continue;
        }
        if let Some(d) = parse_colon_loc_diagnostic(tool, line) {
            diags.push(d);
            continue;
        }
        if let Some(rest) = line.strip_prefix("FAIL")
            && (rest.starts_with(' ') || rest.starts_with('\t'))
        {
            let trimmed = rest.trim();
            let (file, msg) = if let Some((f, m)) = trimmed.split_once(" > ") {
                (f.trim().to_string(), m.trim().to_string())
            } else {
                (trimmed.to_string(), "test suite failed".to_string())
            };
            diags.push(Diagnostic {
                tool: tool.to_string(),
                severity: Severity::Error,
                file,
                line: None,
                column: None,
                code: Some("vitest_failed".to_string()),
                message: msg,
            });
        }
    }
    diags
}

/// Parse `path:line:col: error|warning[CODE]: message` (used by rustc/clippy `--message-format=short` and oxlint unix format).
fn parse_colon_loc_diagnostic(tool: &str, line: &str) -> Option<Diagnostic> {
    let (sev_idx, severity, sev_len) = find_severity_marker(line)?;
    let loc_part = line[..sev_idx].trim_end().strip_suffix(':')?;
    let (file, line_no, col_no) = split_file_line_col(loc_part)?;

    let after_sev = line[sev_idx + sev_len..].trim_start();
    let (code, msg_part) = if let Some(rest) = after_sev.strip_prefix('[') {
        if let Some(close) = rest.find(']') {
            let code_str = rest[..close].trim().to_string();
            let rem = rest[close + 1..].trim_start();
            let rem = rem.strip_prefix(':').unwrap_or(rem).trim();
            (Some(code_str), rem)
        } else {
            (
                None,
                after_sev.strip_prefix(':').unwrap_or(after_sev).trim(),
            )
        }
    } else {
        (
            None,
            after_sev.strip_prefix(':').unwrap_or(after_sev).trim(),
        )
    };

    if msg_part.is_empty() {
        return None;
    }

    Some(Diagnostic {
        tool: tool.to_string(),
        severity,
        file: file.to_string(),
        line: Some(line_no),
        column: Some(col_no),
        code,
        message: msg_part.to_string(),
    })
}

/// Parse `path(line,col): error TS2322: message`.
fn parse_tsc_line(tool: &str, line: &str) -> Option<Diagnostic> {
    let paren_open = line.find('(')?;
    let paren_close = line[paren_open..].find("):")? + paren_open;
    let file = line[..paren_open].trim();
    if file.is_empty() {
        return None;
    }
    let coords = &line[paren_open + 1..paren_close];
    let (l_str, c_str) = coords.split_once(',')?;
    let line_no: u32 = l_str.trim().parse().ok()?;
    let col_no: u32 = c_str.trim().parse().ok()?;

    let rest = line[paren_close + 2..].trim_start();
    let (severity, after_sev) = if let Some(r) = rest.strip_prefix("error") {
        (Severity::Error, r.trim_start())
    } else {
        let r = rest.strip_prefix("warning")?;
        (Severity::Warning, r.trim_start())
    };

    let (code, msg) = after_sev.split_once(':')?;
    let code = code.trim();
    if !code.starts_with("TS") {
        return None;
    }

    Some(Diagnostic {
        tool: tool.to_string(),
        severity,
        file: file.to_string(),
        line: Some(line_no),
        column: Some(col_no),
        code: Some(code.to_string()),
        message: msg.trim().to_string(),
    })
}

fn find_severity_marker(line: &str) -> Option<(usize, Severity, usize)> {
    // Search for ": error" or ": warning" after file:line:col
    if let Some(pos) = line.find(": error") {
        return Some((pos + 2, Severity::Error, "error".len()));
    }
    if let Some(pos) = line.find(": warning") {
        return Some((pos + 2, Severity::Warning, "warning".len()));
    }
    None
}

fn split_file_line_col(loc: &str) -> Option<(&str, u32, u32)> {
    let last_colon = loc.rfind(':')?;
    let col: u32 = loc[last_colon + 1..].parse().ok()?;
    let before_col = &loc[..last_colon];
    let prev_colon = before_col.rfind(':')?;
    let line: u32 = before_col[prev_colon + 1..].parse().ok()?;
    let file = &before_col[..prev_colon];
    if file.is_empty() {
        return None;
    }
    Some((file, line, col))
}

/// Run verification for a workspace using the specified language and [`CommandRunner`].
pub fn verify_workspace<R: CommandRunner>(
    workspace: &Path,
    language: Language,
    cfg: &VerifyConfig,
    runner: &R,
) -> Result<VerificationReport, VerifierError> {
    let resolved = match language {
        Language::Rust => ResolvedLanguage::Rust,
        Language::TypeScript => ResolvedLanguage::TypeScript,
        Language::Auto => detect_language(workspace)?,
    };

    match resolved {
        ResolvedLanguage::Rust => Ok(verify_rust_workspace(workspace, cfg, runner)),
        ResolvedLanguage::TypeScript => Ok(verify_ts_workspace(workspace, cfg, runner)),
    }
}

fn push_fallback_error(out: &CommandOutput, diagnostics: &mut Vec<Diagnostic>) {
    let first_line = out
        .stderr
        .lines()
        .chain(out.stdout.lines())
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("command failed")
        .to_string();
    let code = if out.timed_out {
        "timeout".to_string()
    } else {
        format!("exit_{}", out.exit_code)
    };
    diagnostics.push(Diagnostic {
        tool: out.tool.clone(),
        severity: Severity::Error,
        file: String::new(),
        line: None,
        column: None,
        code: Some(code),
        message: first_line,
    });
}

fn verify_rust_workspace<R: CommandRunner>(
    workspace: &Path,
    cfg: &VerifyConfig,
    runner: &R,
) -> VerificationReport {
    let mut results = Vec::new();
    let mut diagnostics = Vec::new();
    let mut build_passed = true;
    let mut lint_passed = true;
    let mut tests_passed = true;

    if cfg.run_check {
        let out = runner.run(
            "cargo-check",
            "cargo",
            &["check", "--all-targets", "--message-format=short"],
            workspace,
            cfg.timeout,
        );
        let combined = format!("{}\n{}", out.stdout, out.stderr);
        let parsed = parse_rust_diagnostics("cargo-check", &combined);
        let ok = out.exit_code == 0 && !out.timed_out;
        if !ok {
            build_passed = false;
            if parsed.is_empty() {
                push_fallback_error(&out, &mut diagnostics);
            }
        }
        diagnostics.extend(parsed);
        results.push(out);
    }

    if cfg.run_lint {
        let out = runner.run(
            "cargo-clippy",
            "cargo",
            &[
                "clippy",
                "--all-targets",
                "--message-format=short",
                "--",
                "-D",
                "warnings",
            ],
            workspace,
            cfg.timeout,
        );
        let combined = format!("{}\n{}", out.stdout, out.stderr);
        let parsed = parse_rust_diagnostics("cargo-clippy", &combined);
        let ok = out.exit_code == 0 && !out.timed_out;
        if !ok {
            lint_passed = false;
            if parsed.is_empty() {
                push_fallback_error(&out, &mut diagnostics);
            }
        }
        diagnostics.extend(parsed);
        results.push(out);
    }

    if cfg.run_tests {
        let out = runner.run(
            "cargo-test",
            "cargo",
            &["test", "--no-fail-fast"],
            workspace,
            cfg.timeout,
        );
        let combined = format!("{}\n{}", out.stdout, out.stderr);
        let parsed = parse_rust_diagnostics("cargo-test", &combined);
        let ok = out.exit_code == 0 && !out.timed_out;
        if !ok {
            tests_passed = false;
            if parsed.is_empty() {
                push_fallback_error(&out, &mut diagnostics);
            }
        }
        diagnostics.extend(parsed);
        results.push(out);
    }

    finalize_report(
        ResolvedLanguage::Rust,
        build_passed,
        lint_passed,
        tests_passed,
        results,
        diagnostics,
        cfg,
    )
}

fn verify_ts_workspace<R: CommandRunner>(
    workspace: &Path,
    cfg: &VerifyConfig,
    runner: &R,
) -> VerificationReport {
    let mut results = Vec::new();
    let mut diagnostics = Vec::new();
    let mut build_passed = true;
    let mut lint_passed = true;
    let mut tests_passed = true;

    if cfg.run_check {
        let out = runner.run(
            "tsc",
            "tsc",
            &["--noEmit", "--pretty", "false"],
            workspace,
            cfg.timeout,
        );
        let combined = format!("{}\n{}", out.stdout, out.stderr);
        let parsed = parse_ts_diagnostics("tsc", &combined);
        let ok = out.exit_code == 0 && !out.timed_out;
        if !ok {
            build_passed = false;
            if parsed.is_empty() {
                push_fallback_error(&out, &mut diagnostics);
            }
        }
        diagnostics.extend(parsed);
        results.push(out);
    }

    if cfg.run_lint {
        let out = runner.run(
            "oxlint",
            "oxlint",
            &["--format", "unix"],
            workspace,
            cfg.timeout,
        );
        let combined = format!("{}\n{}", out.stdout, out.stderr);
        let parsed = parse_ts_diagnostics("oxlint", &combined);
        let ok = out.exit_code == 0 && !out.timed_out;
        if !ok {
            lint_passed = false;
            if parsed.is_empty() {
                push_fallback_error(&out, &mut diagnostics);
            }
        }
        diagnostics.extend(parsed);
        results.push(out);
    }

    if cfg.run_tests {
        let out = runner.run(
            "vitest",
            "vitest",
            &["run", "--reporter=basic"],
            workspace,
            cfg.timeout,
        );
        let combined = format!("{}\n{}", out.stdout, out.stderr);
        let parsed = parse_ts_diagnostics("vitest", &combined);
        let ok = out.exit_code == 0 && !out.timed_out;
        if !ok {
            tests_passed = false;
            if parsed.is_empty() {
                push_fallback_error(&out, &mut diagnostics);
            }
        }
        diagnostics.extend(parsed);
        results.push(out);
    }

    finalize_report(
        ResolvedLanguage::TypeScript,
        build_passed,
        lint_passed,
        tests_passed,
        results,
        diagnostics,
        cfg,
    )
}

fn finalize_report(
    language: ResolvedLanguage,
    build_passed: bool,
    lint_passed: bool,
    tests_passed: bool,
    results: Vec<CommandOutput>,
    diagnostics: Vec<Diagnostic>,
    cfg: &VerifyConfig,
) -> VerificationReport {
    let error_count = diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .count();
    let warning_count = diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Warning)
        .count();
    let passed = build_passed && lint_passed && tests_passed;
    let reward = compute_reward(
        build_passed,
        lint_passed,
        tests_passed,
        cfg.warnings_before,
        warning_count,
        cfg.diff_lines_changed,
        cfg.max_diff_budget,
    );

    VerificationReport {
        language,
        passed,
        build_passed,
        lint_passed,
        tests_passed,
        error_count,
        warning_count,
        results,
        diagnostics,
        reward,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use blt_bytes::{DIAG_BYTE, decode_bytes};

    use super::*;

    struct MockRunner {
        responses: HashMap<String, (i32, bool, String, String)>,
    }

    impl MockRunner {
        fn new(entries: &[(&str, i32, bool, &str, &str)]) -> Self {
            let mut responses = HashMap::new();
            for &(tool, code, timed_out, stdout, stderr) in entries {
                responses.insert(
                    tool.to_string(),
                    (code, timed_out, stdout.to_string(), stderr.to_string()),
                );
            }
            Self { responses }
        }
    }

    impl CommandRunner for MockRunner {
        fn run(
            &self,
            tool: &str,
            program: &str,
            args: &[&str],
            _cwd: &Path,
            _timeout: Duration,
        ) -> CommandOutput {
            let mut command = vec![program.to_string()];
            command.extend(args.iter().map(|s| (*s).to_string()));
            let (exit_code, timed_out, stdout, stderr) = self
                .responses
                .get(tool)
                .cloned()
                .unwrap_or_else(|| (0, false, String::new(), String::new()));
            CommandOutput {
                tool: tool.to_string(),
                command,
                exit_code,
                timed_out,
                stdout,
                stderr,
            }
        }
    }

    #[test]
    fn rust_verification_failures_and_diag_bytes() {
        let runner = MockRunner::new(&[
            (
                "cargo-check",
                1,
                false,
                "",
                "src/lib.rs:12:5: error[E0308]: mismatched types\n",
            ),
            (
                "cargo-clippy",
                1,
                false,
                "",
                "src/lib.rs:15:9: warning[dead_code]: unused variable `x`\n",
            ),
            (
                "cargo-test",
                101,
                false,
                "test tests::adds_two ... FAILED\n",
                "",
            ),
        ]);

        let cfg = VerifyConfig {
            warnings_before: Some(0),
            diff_lines_changed: Some(4),
            ..VerifyConfig::default()
        };
        let rep = verify_workspace(Path::new("."), Language::Rust, &cfg, &runner).unwrap();
        assert!(!rep.passed);
        assert!(!rep.build_passed);
        assert!(!rep.lint_passed);
        assert!(!rep.tests_passed);
        assert_eq!(rep.error_count, 2);
        assert_eq!(rep.warning_count, 1);
        // Build failed and warnings increased 0 -> 1 -> negative warning delta penalty
        assert!((rep.reward.total - (-0.05)).abs() < 1e-9);

        let diag_bytes = rep.to_diag_bytes();
        assert_eq!(diag_bytes[0], DIAG_BYTE);
        let decoded = decode_bytes(&diag_bytes, true, true);
        assert!(decoded.starts_with("<|diag|>[rust]\n"));
        assert!(decoded.contains("E0308"));
        assert!(decoded.contains("dead_code"));
        assert!(decoded.contains("tests::adds_two FAILED"));
    }

    #[test]
    fn rust_verification_all_pass_full_reward() {
        let runner = MockRunner::new(&[
            ("cargo-check", 0, false, "", ""),
            ("cargo-clippy", 0, false, "", ""),
            (
                "cargo-test",
                0,
                false,
                "test result: ok. 12 passed; 0 failed\n",
                "",
            ),
        ]);
        let cfg = VerifyConfig {
            warnings_before: Some(4),
            diff_lines_changed: Some(5),
            max_diff_budget: 50,
            ..VerifyConfig::default()
        };
        let rep = verify_workspace(Path::new("."), Language::Rust, &cfg, &runner).unwrap();
        assert!(rep.passed);
        assert_eq!(rep.error_count, 0);
        assert_eq!(rep.warning_count, 0);
        // 0.30 + 0.40 + 0.15 + 0.10 + 0.05 * 0.9 = 0.995
        assert!((rep.reward.total - 0.995).abs() < 1e-9);
        assert_eq!(
            decode_bytes(&rep.to_diag_bytes(), true, true),
            "<|diag|>[rust]\nOK (0 errors, 0 warnings)\n"
        );
    }

    #[test]
    fn typescript_verification_parses_tsc_oxlint_vitest() {
        let runner = MockRunner::new(&[
            (
                "tsc",
                2,
                false,
                "src/router.ts(4,10): error TS2322: Type 'number' is not assignable to type 'string'.\n",
                "",
            ),
            (
                "oxlint",
                0,
                false,
                "src/router.ts:8:3: warning [no-unused-vars]: unused variable `tmp`\n",
                "",
            ),
            (
                "vitest",
                1,
                false,
                " FAIL  tests/router.test.ts > matches prefix\n",
                "",
            ),
        ]);
        let rep = verify_workspace(
            Path::new("."),
            Language::TypeScript,
            &VerifyConfig::default(),
            &runner,
        )
        .unwrap();
        assert!(!rep.passed);
        assert!(!rep.build_passed);
        assert!(rep.lint_passed);
        assert!(!rep.tests_passed);
        assert_eq!(rep.error_count, 2);
        assert_eq!(rep.warning_count, 1);
        let decoded = decode_bytes(&rep.to_diag_bytes(), true, true);
        assert!(decoded.starts_with("<|diag|>[typescript]\n"));
        assert!(decoded.contains("TS2322"));
        assert!(decoded.contains("no-unused-vars"));
        assert!(decoded.contains("matches prefix"));
    }

    #[test]
    fn timeout_generates_fallback_diagnostic() {
        let runner = MockRunner::new(&[
            ("cargo-check", 0, false, "", ""),
            ("cargo-clippy", 0, false, "", ""),
            ("cargo-test", 124, true, "", "Command timed out after 5.0s"),
        ]);
        let rep = verify_workspace(
            Path::new("."),
            Language::Rust,
            &VerifyConfig::default(),
            &runner,
        )
        .unwrap();
        assert!(!rep.passed);
        assert!(rep.build_passed);
        assert!(rep.lint_passed);
        assert!(!rep.tests_passed);
        assert_eq!(rep.error_count, 1);
        assert_eq!(rep.diagnostics[0].code.as_deref(), Some("timeout"));
    }

    #[test]
    fn auto_language_detection_works_for_rust_ts_and_unknown() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("blt_verifier_detect_{nonce}"));
        let rust_dir = base.join("rust_ws");
        let ts_dir = base.join("ts_ws");
        let empty_dir = base.join("empty_ws");
        fs::create_dir_all(&rust_dir).unwrap();
        fs::create_dir_all(&ts_dir).unwrap();
        fs::create_dir_all(&empty_dir).unwrap();
        fs::write(rust_dir.join("Cargo.toml"), "[package]\nname = \"x\"\n").unwrap();
        fs::write(
            ts_dir.join("tsconfig.json"),
            "{ \"compilerOptions\": { \"strict\": true } }\n",
        )
        .unwrap();

        assert_eq!(detect_language(&rust_dir).unwrap(), ResolvedLanguage::Rust);
        assert_eq!(
            detect_language(&ts_dir).unwrap(),
            ResolvedLanguage::TypeScript
        );
        assert!(detect_language(&empty_dir).is_err());

        let _ = fs::remove_dir_all(&base);
    }
}
