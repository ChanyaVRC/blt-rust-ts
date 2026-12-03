//! `blt-rust-ts` CLI: pack Rust/TS repositories into `.bltshard`, inspect invariants, and run RLVR verification.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use blt_bytes::decode_bytes;
use blt_packer::{
    BltShard, FilterConfig, MultiShardConfig, PackerConfig, build_samples_from_files,
    collect_source_files, inspect_directory, pack_dataset_to_dir,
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
    }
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
                output: Some(_),
                output_dir: None,
                ..
            }
        ));

        let multi = Cli::try_parse_from([
            "blt-rust-ts",
            "pack",
            "--input",
            "./repo_a",
            "--input",
            "./repo_b",
            "--output-dir",
            "./phase0",
            "--max-samples-per-shard",
            "256",
            "--val-ratio",
            "0.05",
        ])
        .unwrap();
        assert!(matches!(
            multi.command,
            Commands::Pack {
                ref input,
                output: None,
                output_dir: Some(_),
                max_samples_per_shard: 256,
                l_bytes: 16_384,
                l_patches: 3_072,
                ..
            } if input.len() == 2
        ));

        // --output and --output-dir are mutually exclusive.
        assert!(
            Cli::try_parse_from([
                "blt-rust-ts",
                "pack",
                "--input",
                "./src",
                "--output",
                "./a.bltshard",
                "--output-dir",
                "./dir",
            ])
            .is_err()
        );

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
