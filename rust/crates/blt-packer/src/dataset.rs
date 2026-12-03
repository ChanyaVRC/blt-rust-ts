use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::PackerError;
use crate::filter::{
    FilterConfig, IGNORED_DIR_NAMES, SourceFile, SplitMix64, build_samples_from_files,
    collect_source_files, is_rust_file, is_typescript_file,
};
use crate::packer::PackerConfig;
use crate::shard::{BltShard, SHARD_VERSION};

/// Dataset split assignment for deterministic repository-level partitioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SplitKind {
    Train,
    Val,
}

/// Dominant language of a repository based on collected raw source bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DominantLanguage {
    Rust,
    TypeScript,
}

/// A discovered repository input unit for zero-leakage train/val splitting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoUnit {
    pub name: String,
    pub root: PathBuf,
}

/// Configuration for multi-shard dataset generation and train/val splitting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiShardConfig {
    /// Maximum packed sequences per `.bltshard` file (must be `>= 1`).
    pub max_samples_per_shard: usize,
    /// Fraction of files formatted as Fill-in-the-Middle (`0.0..=1.0`).
    pub fim_ratio: f64,
    /// Fraction of repositories assigned to `val/` in `[0.0, 1.0)`.
    /// When `0.0`, shards are written directly under `output_dir` without splitting.
    pub val_ratio: f64,
    /// Deterministic PRNG seed for FIM sampling, repo splitting, and sample shuffling.
    pub seed: u64,
}

impl Default for MultiShardConfig {
    fn default() -> Self {
        Self {
            max_samples_per_shard: 512,
            fim_ratio: 0.2,
            val_ratio: 0.0,
            seed: 42,
        }
    }
}

impl MultiShardConfig {
    /// Validate multi-shard configuration parameters.
    pub fn validate(&self) -> Result<(), PackerError> {
        if self.max_samples_per_shard == 0 {
            return Err(PackerError::InvalidConfig(
                "max_samples_per_shard must be positive".to_string(),
            ));
        }
        if !self.fim_ratio.is_finite() || !(0.0..=1.0).contains(&self.fim_ratio) {
            return Err(PackerError::InvalidConfig(format!(
                "fim_ratio must be in [0.0, 1.0], got {}",
                self.fim_ratio
            )));
        }
        if !self.val_ratio.is_finite() || !(0.0..1.0).contains(&self.val_ratio) {
            return Err(PackerError::InvalidConfig(format!(
                "val_ratio must be in [0.0, 1.0), got {}",
                self.val_ratio
            )));
        }
        Ok(())
    }
}

/// Per-repository summary stored in `manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoManifestEntry {
    pub name: String,
    pub split: SplitKind,
    pub dominant_language: DominantLanguage,
    pub total_files: usize,
    pub rust_files: usize,
    pub ts_files: usize,
    pub total_raw_bytes: usize,
    pub rust_raw_bytes: usize,
    pub ts_raw_bytes: usize,
    pub samples: usize,
}

/// Per-shard summary stored in `manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardSummary {
    pub filename: String,
    pub num_samples: usize,
    pub total_valid_bytes: usize,
    pub total_valid_patches: usize,
    pub avg_patch_len: f64,
    pub observed_min_patch_len: usize,
    pub observed_max_patch_len: usize,
    pub control_boundary_violations: usize,
    pub max_patch_len_violations: usize,
    pub mask_consistency_violations: usize,
    pub valid: bool,
}

/// Per-split manifest written into `train/manifest.json` and `val/manifest.json`.
///
/// The `shards` list uses relative `.bltshard` filenames compatible with Python
/// `blt_rust_ts.data_pipeline._discover_bltshard_paths`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitManifest {
    pub split: SplitKind,
    pub num_shards: usize,
    pub shards: Vec<String>,
    pub shard_details: Vec<ShardSummary>,
    pub num_repos: usize,
    pub total_files: usize,
    pub rust_files: usize,
    pub ts_files: usize,
    pub total_raw_bytes: usize,
    pub rust_raw_bytes: usize,
    pub ts_raw_bytes: usize,
    pub rust_ratio: f64,
    pub ts_ratio: f64,
    pub num_samples: usize,
    pub total_valid_bytes: usize,
    pub total_valid_patches: usize,
    pub avg_patch_len: f64,
    pub observed_min_patch_len: usize,
    pub observed_max_patch_len: usize,
    pub control_boundary_violations: usize,
    pub max_patch_len_violations: usize,
    pub mask_consistency_violations: usize,
    pub valid: bool,
}

/// Top-level dataset manifest written into `<output_dir>/manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub format_version: u32,
    pub l_bytes: usize,
    pub l_patches: usize,
    pub max_patch_len: usize,
    pub max_samples_per_shard: usize,
    pub fim_ratio: f64,
    pub val_ratio: f64,
    pub seed: u64,
    pub shards: Vec<String>,
    pub total_shards: usize,
    pub total_files: usize,
    pub rust_files: usize,
    pub ts_files: usize,
    pub total_raw_bytes: usize,
    pub rust_raw_bytes: usize,
    pub ts_raw_bytes: usize,
    pub rust_ratio: f64,
    pub ts_ratio: f64,
    pub total_samples: usize,
    pub total_valid_bytes: usize,
    pub total_valid_patches: usize,
    pub avg_patch_len: f64,
    pub observed_min_patch_len: usize,
    pub observed_max_patch_len: usize,
    pub control_boundary_violations: usize,
    pub max_patch_len_violations: usize,
    pub mask_consistency_violations: usize,
    pub valid: bool,
    pub train: SplitManifest,
    pub val: Option<SplitManifest>,
    pub repos: Vec<RepoManifestEntry>,
}

/// Compute a deterministic 64-bit hash for a repository name and seed (FNV-1a + `SplitMix64` avalanche).
pub fn deterministic_repo_hash(repo_name: &str, seed: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for &b in repo_name.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// Discover repository units from one or more `--input` directories.
///
/// - When multiple inputs are provided, each input directory is one repository unit.
/// - When a single input directory is provided and appears to be a container of multiple
///   repositories (no `.git`, manifest, `src/`, or direct Rust/TS source files at its root),
///   each immediate non-ignored subdirectory is treated as its own repository unit.
pub fn discover_repo_units(inputs: &[PathBuf]) -> Result<Vec<RepoUnit>, PackerError> {
    if inputs.is_empty() {
        return Err(PackerError::InvalidConfig(
            "at least one input directory is required".to_string(),
        ));
    }
    for path in inputs {
        if !path.is_dir() {
            return Err(PackerError::InvalidConfig(format!(
                "input path is not a directory: {}",
                path.display()
            )));
        }
    }

    let raw_units: Vec<(String, PathBuf)> = if inputs.len() > 1 {
        inputs
            .iter()
            .map(|p| (dir_display_name(p), p.clone()))
            .collect()
    } else {
        let root = &inputs[0];
        if looks_like_single_repo(root)? {
            vec![(dir_display_name(root), root.clone())]
        } else {
            let subdirs = immediate_subdirs(root)?;
            if subdirs.is_empty() {
                vec![(dir_display_name(root), root.clone())]
            } else {
                subdirs
                    .into_iter()
                    .map(|p| (dir_display_name(&p), p))
                    .collect()
            }
        }
    };

    Ok(disambiguate_repo_names(raw_units))
}

fn dir_display_name(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map_or_else(|| "repo".to_string(), ToString::to_string)
}

fn looks_like_single_repo(dir: &Path) -> Result<bool, PackerError> {
    if dir.join(".git").exists()
        || dir.join("Cargo.toml").is_file()
        || dir.join("package.json").is_file()
        || dir.join("tsconfig.json").is_file()
        || dir.join("src").is_dir()
    {
        return Ok(true);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let path = entry.path();
            if is_rust_file(&path) || is_typescript_file(&path) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn immediate_subdirs(dir: &Path) -> Result<Vec<PathBuf>, PackerError> {
    let mut subdirs = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if !file_type.is_dir() || file_type.is_symlink() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(ToString::to_string) else {
            continue;
        };
        if name.starts_with('.') || IGNORED_DIR_NAMES.contains(&name.as_str()) {
            continue;
        }
        subdirs.push(entry.path());
    }
    subdirs.sort();
    Ok(subdirs)
}

fn disambiguate_repo_names(raw: Vec<(String, PathBuf)>) -> Vec<RepoUnit> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for (name, _) in &raw {
        *counts.entry(name.clone()).or_insert(0) += 1;
    }
    let mut seen: HashMap<String, usize> = HashMap::new();
    raw.into_iter()
        .map(|(name, root)| {
            let unique_name = if counts.get(&name).copied().unwrap_or(0) > 1 {
                let idx = seen.entry(name.clone()).or_insert(0);
                *idx += 1;
                format!("{name}_{idx}")
            } else {
                name
            };
            RepoUnit {
                name: unique_name,
                root,
            }
        })
        .collect()
}

/// Deterministically assign each repository to `train` or `val` with zero file-level leakage.
///
/// When `val_ratio > 0.0` and at least two repositories are provided, guarantees at least one
/// validation and one training repository, and stratifies across Rust and TypeScript whenever
/// `target_val >= 2` and both language groups have at least two repositories.
pub fn assign_repo_splits(
    repos: &[(String, DominantLanguage)],
    val_ratio: f64,
    seed: u64,
) -> Result<Vec<SplitKind>, PackerError> {
    if !val_ratio.is_finite() || !(0.0..1.0).contains(&val_ratio) {
        return Err(PackerError::InvalidConfig(format!(
            "val_ratio must be in [0.0, 1.0), got {val_ratio}"
        )));
    }
    let n = repos.len();
    let mut splits = vec![SplitKind::Train; n];
    if val_ratio == 0.0 || n < 2 {
        return Ok(splits);
    }

    let target_val = (((n as f64) * val_ratio).round() as usize).clamp(1, n - 1);

    let mut rust_indices: Vec<usize> = Vec::new();
    let mut ts_indices: Vec<usize> = Vec::new();
    for (idx, (_, lang)) in repos.iter().enumerate() {
        match lang {
            DominantLanguage::Rust => rust_indices.push(idx),
            DominantLanguage::TypeScript => ts_indices.push(idx),
        }
    }

    let sort_by_hash = |indices: &mut Vec<usize>| {
        indices.sort_by(|&a, &b| {
            let ha = deterministic_repo_hash(&repos[a].0, seed);
            let hb = deterministic_repo_hash(&repos[b].0, seed);
            ha.cmp(&hb).then_with(|| repos[a].0.cmp(&repos[b].0))
        });
    };

    if target_val >= 2 && rust_indices.len() >= 2 && ts_indices.len() >= 2 {
        sort_by_hash(&mut rust_indices);
        sort_by_hash(&mut ts_indices);

        let max_rust_val = (target_val - 1).min(rust_indices.len() - 1);
        let val_rust =
            (((rust_indices.len() as f64) * val_ratio).round() as usize).clamp(1, max_rust_val);
        let val_ts = (target_val - val_rust).clamp(1, ts_indices.len() - 1);

        for &idx in rust_indices.iter().take(val_rust) {
            splits[idx] = SplitKind::Val;
        }
        for &idx in ts_indices.iter().take(val_ts) {
            splits[idx] = SplitKind::Val;
        }
    } else {
        let mut all_indices: Vec<usize> = (0..n).collect();
        sort_by_hash(&mut all_indices);
        for &idx in all_indices.iter().take(target_val) {
            splits[idx] = SplitKind::Val;
        }
    }

    Ok(splits)
}

struct CollectedRepo {
    name: String,
    files: Vec<SourceFile>,
    rust_files: usize,
    ts_files: usize,
    rust_raw_bytes: usize,
    ts_raw_bytes: usize,
    dominant_language: DominantLanguage,
}

fn collect_non_empty_repos(
    units: &[RepoUnit],
    filter_cfg: &FilterConfig,
) -> Result<Vec<CollectedRepo>, PackerError> {
    let mut collected = Vec::new();
    for unit in units {
        let files = collect_source_files(&unit.root, filter_cfg)?;
        if files.is_empty() {
            continue;
        }
        let mut rust_files = 0usize;
        let mut ts_files = 0usize;
        let mut rust_raw_bytes = 0usize;
        let mut ts_raw_bytes = 0usize;
        for sf in &files {
            let p = Path::new(&sf.path);
            if is_rust_file(p) {
                rust_files += 1;
                rust_raw_bytes += sf.content.len();
            } else if is_typescript_file(p) {
                ts_files += 1;
                ts_raw_bytes += sf.content.len();
            }
        }
        let dominant_language = if rust_raw_bytes >= ts_raw_bytes {
            DominantLanguage::Rust
        } else {
            DominantLanguage::TypeScript
        };
        collected.push(CollectedRepo {
            name: unit.name.clone(),
            files,
            rust_files,
            ts_files,
            rust_raw_bytes,
            ts_raw_bytes,
            dominant_language,
        });
    }
    Ok(collected)
}

#[derive(Default)]
struct SplitAccumulator {
    samples: Vec<Vec<u8>>,
    num_repos: usize,
    total_files: usize,
    rust_files: usize,
    ts_files: usize,
    rust_raw_bytes: usize,
    ts_raw_bytes: usize,
}

impl SplitAccumulator {
    fn add_repo(&mut self, repo: &CollectedRepo, repo_samples: Vec<Vec<u8>>) {
        self.num_repos += 1;
        self.total_files += repo.files.len();
        self.rust_files += repo.rust_files;
        self.ts_files += repo.ts_files;
        self.rust_raw_bytes += repo.rust_raw_bytes;
        self.ts_raw_bytes += repo.ts_raw_bytes;
        self.samples.extend(repo_samples);
    }
}

fn shuffle_deterministic<T>(items: &mut [T], seed: u64) {
    let mut rng = SplitMix64::new(seed);
    for i in (1..items.len()).rev() {
        let j = rng.gen_range(0, i + 1);
        items.swap(i, j);
    }
}

fn remove_stale_shards(dir: &Path) -> Result<(), PackerError> {
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str.starts_with("shard_") && name_str.ends_with(".bltshard") {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

fn write_split_shards(
    split: SplitKind,
    split_dir: &Path,
    mut acc: SplitAccumulator,
    packer_cfg: &PackerConfig,
    max_samples_per_shard: usize,
    shuffle_seed: u64,
    write_split_manifest: bool,
) -> Result<SplitManifest, PackerError> {
    fs::create_dir_all(split_dir)?;
    remove_stale_shards(split_dir)?;

    shuffle_deterministic(&mut acc.samples, shuffle_seed);

    let mut shard_names = Vec::new();
    let mut shard_details = Vec::new();
    let mut total_valid_bytes = 0usize;
    let mut total_valid_patches = 0usize;
    let mut observed_min_patch_len = usize::MAX;
    let mut observed_max_patch_len = 0usize;
    let mut control_boundary_violations = 0usize;
    let mut max_patch_len_violations = 0usize;
    let mut mask_consistency_violations = 0usize;
    let mut all_valid = true;

    for (idx, chunk) in acc.samples.chunks(max_samples_per_shard).enumerate() {
        let filename = format!("shard_{idx:05}.bltshard");
        let shard_path = split_dir.join(&filename);
        let shard = BltShard::pack_raw_sequences(chunk, None, packer_cfg)?;
        shard.write_to_file(&shard_path)?;

        let insp = shard.inspect();
        total_valid_bytes += insp.total_valid_bytes;
        total_valid_patches += insp.total_valid_patches;
        if insp.total_valid_patches > 0 {
            observed_min_patch_len = observed_min_patch_len.min(insp.observed_min_patch_len);
            observed_max_patch_len = observed_max_patch_len.max(insp.observed_max_patch_len);
        }
        control_boundary_violations += insp.control_boundary_violations;
        max_patch_len_violations += insp.max_patch_len_violations;
        mask_consistency_violations += insp.mask_consistency_violations;
        all_valid &= insp.valid;

        shard_names.push(filename.clone());
        shard_details.push(ShardSummary {
            filename,
            num_samples: insp.header.num_samples as usize,
            total_valid_bytes: insp.total_valid_bytes,
            total_valid_patches: insp.total_valid_patches,
            avg_patch_len: insp.avg_patch_len,
            observed_min_patch_len: insp.observed_min_patch_len,
            observed_max_patch_len: insp.observed_max_patch_len,
            control_boundary_violations: insp.control_boundary_violations,
            max_patch_len_violations: insp.max_patch_len_violations,
            mask_consistency_violations: insp.mask_consistency_violations,
            valid: insp.valid,
        });
    }

    if total_valid_patches == 0 {
        observed_min_patch_len = 0;
    }
    let avg_patch_len = if total_valid_patches > 0 {
        (total_valid_bytes as f64) / (total_valid_patches as f64)
    } else {
        0.0
    };
    let total_raw_bytes = acc.rust_raw_bytes + acc.ts_raw_bytes;
    let (rust_ratio, ts_ratio) = language_ratios(acc.rust_raw_bytes, acc.ts_raw_bytes);

    let manifest = SplitManifest {
        split,
        num_shards: shard_names.len(),
        shards: shard_names,
        shard_details,
        num_repos: acc.num_repos,
        total_files: acc.total_files,
        rust_files: acc.rust_files,
        ts_files: acc.ts_files,
        total_raw_bytes,
        rust_raw_bytes: acc.rust_raw_bytes,
        ts_raw_bytes: acc.ts_raw_bytes,
        rust_ratio,
        ts_ratio,
        num_samples: acc.samples.len(),
        total_valid_bytes,
        total_valid_patches,
        avg_patch_len,
        observed_min_patch_len,
        observed_max_patch_len,
        control_boundary_violations,
        max_patch_len_violations,
        mask_consistency_violations,
        valid: all_valid,
    };

    if write_split_manifest {
        write_json_file(&split_dir.join("manifest.json"), &manifest)?;
    }

    Ok(manifest)
}

fn language_ratios(rust_raw_bytes: usize, ts_raw_bytes: usize) -> (f64, f64) {
    let total = rust_raw_bytes + ts_raw_bytes;
    if total == 0 {
        return (0.0, 0.0);
    }
    (
        (rust_raw_bytes as f64) / (total as f64),
        (ts_raw_bytes as f64) / (total as f64),
    )
}

fn write_json_file<T: Serialize>(path: &Path, value: &T) -> Result<(), PackerError> {
    let json = serde_json::to_string_pretty(value)
        .map_err(|e| PackerError::InvalidShard(format!("failed to serialize manifest: {e}")))?;
    fs::write(path, json)?;
    Ok(())
}

/// Pack one or more Rust/TypeScript repositories into multi-shard `.bltshard` files and `manifest.json`.
///
/// - When `multi_cfg.val_ratio == 0.0`, writes `shard_00000.bltshard`, ... directly under `output_dir`.
/// - When `multi_cfg.val_ratio > 0.0`, partitions repositories deterministically with zero leakage
///   into `output_dir/train/` and `output_dir/val/` (each with its own `manifest.json`), and writes
///   the combined summary into `output_dir/manifest.json`.
pub fn pack_dataset_to_dir(
    inputs: &[PathBuf],
    output_dir: &Path,
    filter_cfg: &FilterConfig,
    packer_cfg: &PackerConfig,
    multi_cfg: &MultiShardConfig,
) -> Result<DatasetManifest, PackerError> {
    packer_cfg.validate()?;
    multi_cfg.validate()?;

    let units = discover_repo_units(inputs)?;
    let repos = collect_non_empty_repos(&units, filter_cfg)?;
    if repos.is_empty() {
        return Err(PackerError::InvalidConfig(
            "no eligible Rust/TypeScript source files found in input directories".to_string(),
        ));
    }

    let split_inputs: Vec<(String, DominantLanguage)> = repos
        .iter()
        .map(|r| (r.name.clone(), r.dominant_language))
        .collect();
    let splits = assign_repo_splits(&split_inputs, multi_cfg.val_ratio, multi_cfg.seed)?;

    let mut train_acc = SplitAccumulator::default();
    let mut val_acc = SplitAccumulator::default();
    let mut repo_entries = Vec::with_capacity(repos.len());

    for (repo, split) in repos.iter().zip(splits.iter().copied()) {
        let repo_seed = deterministic_repo_hash(&repo.name, multi_cfg.seed);
        let repo_samples = build_samples_from_files(
            &repo.files,
            multi_cfg.fim_ratio,
            repo_seed,
            packer_cfg.l_bytes,
        );
        let sample_count = repo_samples.len();

        match split {
            SplitKind::Train => train_acc.add_repo(repo, repo_samples),
            SplitKind::Val => val_acc.add_repo(repo, repo_samples),
        }

        repo_entries.push(RepoManifestEntry {
            name: repo.name.clone(),
            split,
            dominant_language: repo.dominant_language,
            total_files: repo.files.len(),
            rust_files: repo.rust_files,
            ts_files: repo.ts_files,
            total_raw_bytes: repo.rust_raw_bytes + repo.ts_raw_bytes,
            rust_raw_bytes: repo.rust_raw_bytes,
            ts_raw_bytes: repo.ts_raw_bytes,
            samples: sample_count,
        });
    }

    fs::create_dir_all(output_dir)?;

    let use_split_dirs = multi_cfg.val_ratio > 0.0;
    let train_manifest = if use_split_dirs {
        write_split_shards(
            SplitKind::Train,
            &output_dir.join("train"),
            train_acc,
            packer_cfg,
            multi_cfg.max_samples_per_shard,
            multi_cfg.seed ^ 0x5452_4149_4E5F_3031,
            true,
        )?
    } else {
        write_split_shards(
            SplitKind::Train,
            output_dir,
            train_acc,
            packer_cfg,
            multi_cfg.max_samples_per_shard,
            multi_cfg.seed ^ 0x5452_4149_4E5F_3031,
            false,
        )?
    };

    let val_manifest = if use_split_dirs {
        Some(write_split_shards(
            SplitKind::Val,
            &output_dir.join("val"),
            val_acc,
            packer_cfg,
            multi_cfg.max_samples_per_shard,
            multi_cfg.seed ^ 0x5641_4C5F_3032_5350,
            true,
        )?)
    } else {
        None
    };

    let manifest = build_dataset_manifest(
        packer_cfg,
        multi_cfg,
        use_split_dirs,
        train_manifest,
        val_manifest,
        repo_entries,
    );
    write_json_file(&output_dir.join("manifest.json"), &manifest)?;
    Ok(manifest)
}

fn build_dataset_manifest(
    packer_cfg: &PackerConfig,
    multi_cfg: &MultiShardConfig,
    use_split_dirs: bool,
    train: SplitManifest,
    val: Option<SplitManifest>,
    repos: Vec<RepoManifestEntry>,
) -> DatasetManifest {
    let mut shards = Vec::new();
    if use_split_dirs {
        for s in &train.shards {
            shards.push(format!("train/{s}"));
        }
        if let Some(ref v) = val {
            for s in &v.shards {
                shards.push(format!("val/{s}"));
            }
        }
    } else {
        shards.clone_from(&train.shards);
    }

    let val_ref = val.as_ref();
    let total_files = train.total_files + val_ref.map_or(0, |v| v.total_files);
    let rust_files = train.rust_files + val_ref.map_or(0, |v| v.rust_files);
    let ts_files = train.ts_files + val_ref.map_or(0, |v| v.ts_files);
    let rust_raw_bytes = train.rust_raw_bytes + val_ref.map_or(0, |v| v.rust_raw_bytes);
    let ts_raw_bytes = train.ts_raw_bytes + val_ref.map_or(0, |v| v.ts_raw_bytes);
    let total_raw_bytes = rust_raw_bytes + ts_raw_bytes;
    let (rust_ratio, ts_ratio) = language_ratios(rust_raw_bytes, ts_raw_bytes);

    let total_samples = train.num_samples + val_ref.map_or(0, |v| v.num_samples);
    let total_valid_bytes = train.total_valid_bytes + val_ref.map_or(0, |v| v.total_valid_bytes);
    let total_valid_patches =
        train.total_valid_patches + val_ref.map_or(0, |v| v.total_valid_patches);
    let avg_patch_len = if total_valid_patches > 0 {
        (total_valid_bytes as f64) / (total_valid_patches as f64)
    } else {
        0.0
    };

    let mut observed_min_patch_len = usize::MAX;
    if train.total_valid_patches > 0 {
        observed_min_patch_len = observed_min_patch_len.min(train.observed_min_patch_len);
    }
    if let Some(v) = val_ref
        && v.total_valid_patches > 0
    {
        observed_min_patch_len = observed_min_patch_len.min(v.observed_min_patch_len);
    }
    if observed_min_patch_len == usize::MAX {
        observed_min_patch_len = 0;
    }

    let observed_max_patch_len = train
        .observed_max_patch_len
        .max(val_ref.map_or(0, |v| v.observed_max_patch_len));
    let control_boundary_violations =
        train.control_boundary_violations + val_ref.map_or(0, |v| v.control_boundary_violations);
    let max_patch_len_violations =
        train.max_patch_len_violations + val_ref.map_or(0, |v| v.max_patch_len_violations);
    let mask_consistency_violations =
        train.mask_consistency_violations + val_ref.map_or(0, |v| v.mask_consistency_violations);
    let valid = train.valid && val_ref.is_none_or(|v| v.valid);

    DatasetManifest {
        format_version: SHARD_VERSION,
        l_bytes: packer_cfg.l_bytes,
        l_patches: packer_cfg.l_patches,
        max_patch_len: packer_cfg.max_patch_len,
        max_samples_per_shard: multi_cfg.max_samples_per_shard,
        fim_ratio: multi_cfg.fim_ratio,
        val_ratio: multi_cfg.val_ratio,
        seed: multi_cfg.seed,
        total_shards: shards.len(),
        shards,
        total_files,
        rust_files,
        ts_files,
        total_raw_bytes,
        rust_raw_bytes,
        ts_raw_bytes,
        rust_ratio,
        ts_ratio,
        total_samples,
        total_valid_bytes,
        total_valid_patches,
        avg_patch_len,
        observed_min_patch_len,
        observed_max_patch_len,
        control_boundary_violations,
        max_patch_len_violations,
        mask_consistency_violations,
        valid,
        train,
        val,
        repos,
    }
}
