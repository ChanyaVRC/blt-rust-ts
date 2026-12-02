//! `blt-rust-ts` CLI: pack Rust/TS repositories into `.bltshard`, inspect invariants, and run RLVR verification.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use blt_bytes::decode_bytes;
use blt_packer::{
    BltShard, FilterConfig, PackerConfig, build_samples_from_files, collect_source_files,
};
use blt_verifier::{Language, SystemCommandRunner, VerifyConfig, verify_workspace};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(
    name = "blt-rust-ts",
    version,
    about = "BLT-RustTS high-speed Rust core: static-shape packing, .bltshard inspection, and RLVR verifier"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Collect Rust/TS files, format <|file|> & FIM samples, and write a static-shape .bltshard file.
    Pack {
        /// Input repository or directory containing Rust/TypeScript source files.
        #[arg(long)]
        input: PathBuf,
        /// Output path for the generated `.bltshard` file.
        #[arg(long)]
        output: PathBuf,
        /// Fixed byte sequence length per sample (`L_bytes`).
        #[arg(long)]
        l_bytes: usize,
        /// Fixed patch capacity per sample (`L_patches <= 65535`).
        #[arg(long)]
        l_patches: usize,
        /// Maximum bytes per patch (`1..=16`).
        #[arg(long, default_value_t = 16)]
        max_patch_len: usize,
        /// Fraction of files formatted as Fill-in-the-Middle (`0.0..=1.0`).
        #[arg(long, default_value_t = 0.2)]
        fim_ratio: f64,
        /// Deterministic PRNG seed for FIM sampling.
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
    /// Inspect a `.bltshard` file and verify all XLA static-shape and control-byte invariants.
    Inspect {
        /// Path to the `.bltshard` file to inspect.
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

#[derive(Debug, Serialize)]
struct VerifyCliOutput {
    report: blt_verifier::VerificationReport,
    diag_protocol_text: String,
    diag_byte_len: usize,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode, String> {
    match cli.command {
        Commands::Pack {
            input,
            output,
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
            run_pack(&input, &output, &filter_cfg, &packer_cfg, fim_ratio, seed)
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
    }
}

fn run_pack(
    input: &std::path::Path,
    output: &std::path::Path,
    filter_cfg: &FilterConfig,
    packer_cfg: &PackerConfig,
    fim_ratio: f64,
    seed: u64,
) -> Result<ExitCode, String> {
    packer_cfg.validate().map_err(|e| e.to_string())?;
    let files = collect_source_files(input, filter_cfg).map_err(|e| e.to_string())?;
    if files.is_empty() {
        return Err(format!(
            "no eligible Rust/TypeScript source files found in {}",
            input.display()
        ));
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

fn run_inspect(path: &std::path::Path, json: bool) -> Result<ExitCode, String> {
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
    workspace: &std::path::Path,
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
    fn cli_parses_pack_inspect_and_verify() {
        let pack = Cli::try_parse_from([
            "blt-rust-ts",
            "pack",
            "--input",
            "./src",
            "--output",
            "./out.bltshard",
            "--l-bytes",
            "256",
            "--l-patches",
            "64",
            "--max-patch-len",
            "16",
            "--fim-ratio",
            "0.2",
            "--seed",
            "42",
        ])
        .unwrap();
        assert!(matches!(
            pack.command,
            Commands::Pack {
                l_bytes: 256,
                l_patches: 64,
                ..
            }
        ));

        let inspect = Cli::try_parse_from(["blt-rust-ts", "inspect", "./out.bltshard"]).unwrap();
        assert!(matches!(
            inspect.command,
            Commands::Inspect { json: false, .. }
        ));

        let verify = Cli::try_parse_from([
            "blt-rust-ts",
            "verify",
            "--workspace",
            "./ws",
            "--lang",
            "auto",
        ])
        .unwrap();
        assert!(matches!(
            verify.command,
            Commands::Verify {
                lang: LangArg::Auto,
                ..
            }
        ));
    }
}
