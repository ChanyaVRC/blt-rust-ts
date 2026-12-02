use std::fs;
use std::path::Path;

use blt_bytes::{BOS_BYTE, EOS_BYTE, format_diff, format_file_block, format_fim_with_file};

use crate::error::PackerError;

/// Directory names always skipped during recursive repository collection.
pub const IGNORED_DIR_NAMES: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    "dist",
    "build",
    ".next",
    ".turbo",
    "coverage",
    "vendor",
    "__pycache__",
    ".venv",
];

/// A single collected repository source file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFile {
    /// Forward-slash normalized relative path (e.g. `src/lib.rs`).
    pub path: String,
    /// Valid UTF-8 file contents.
    pub content: String,
}

/// Source filtering thresholds matching BLT-RustTS quality hygiene rules.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterConfig {
    pub min_bytes: usize,
    pub max_bytes: usize,
    pub max_line_len: usize,
    pub max_avg_line_len: f64,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            min_bytes: 32,
            max_bytes: 512 * 1024,
            max_line_len: 1000,
            max_avg_line_len: 160.0,
        }
    }
}

/// Fast deterministic `SplitMix64` PRNG (zero external dependencies).
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Return a uniform float in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Return a uniform integer in `[low, high)` (returns `low` if `high <= low`).
    pub fn gen_range(&mut self, low: usize, high: usize) -> usize {
        if high <= low {
            return low;
        }
        let span = (high - low) as u64;
        low + (self.next_u64() % span) as usize
    }
}

/// Return `true` if `path` is a Rust source or manifest file (`.rs`, `Cargo.toml`).
pub fn is_rust_file(path: &Path) -> bool {
    let file_name = path.file_name().and_then(|s| s.to_str());
    if file_name == Some("Cargo.toml") {
        return true;
    }
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("rs"))
}

/// Return `true` if `path` is a TypeScript source or manifest file (`.ts`, `.tsx`, `.mts`, `.cts`, `tsconfig.json`, `package.json`).
pub fn is_typescript_file(path: &Path) -> bool {
    let file_name = path.file_name().and_then(|s| s.to_str());
    if matches!(file_name, Some("tsconfig.json" | "package.json")) {
        return true;
    }
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("ts")
                || ext.eq_ignore_ascii_case("tsx")
                || ext.eq_ignore_ascii_case("mts")
                || ext.eq_ignore_ascii_case("cts")
        })
}

/// Return `true` if any component of `path` is in [`IGNORED_DIR_NAMES`].
pub fn has_ignored_component(path: &Path) -> bool {
    path.components().any(|comp| {
        comp.as_os_str()
            .to_str()
            .is_some_and(|name| IGNORED_DIR_NAMES.contains(&name))
    })
}

/// Check whether a Rust/TypeScript source file passes quality and size filters.
pub fn should_keep_source(path: &Path, content: &str, cfg: &FilterConfig) -> bool {
    if has_ignored_component(path) {
        return false;
    }
    if !(is_rust_file(path) || is_typescript_file(path)) {
        return false;
    }
    if let Some(name) = path.file_name().and_then(|s| s.to_str())
        && name.ends_with(".d.ts")
    {
        let head: String = content.chars().take(256).collect();
        if head.to_ascii_lowercase().contains("generated") {
            return false;
        }
    }
    if content.as_bytes().contains(&0) {
        return false;
    }

    let raw_len = content.len();
    if raw_len < cfg.min_bytes || raw_len > cfg.max_bytes {
        return false;
    }

    let mut line_count = 0usize;
    let mut total_line_chars = 0usize;
    let mut max_len = 0usize;
    for line in content.lines() {
        let len = line.chars().count();
        line_count += 1;
        total_line_chars += len;
        if len > max_len {
            max_len = len;
        }
    }
    if line_count == 0 {
        return false;
    }
    let avg_len = (total_line_chars as f64) / (line_count as f64);
    max_len <= cfg.max_line_len && avg_len <= cfg.max_avg_line_len
}

/// Recursively collect and filter Rust/TypeScript source files under `root`.
pub fn collect_source_files(
    root: &Path,
    cfg: &FilterConfig,
) -> Result<Vec<SourceFile>, PackerError> {
    let mut files = Vec::new();
    walk_dir_recursive(root, root, cfg, &mut files)?;
    order_repo_files(&mut files);
    Ok(files)
}

fn walk_dir_recursive(
    root: &Path,
    dir: &Path,
    cfg: &FilterConfig,
    out: &mut Vec<SourceFile>,
) -> Result<(), PackerError> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(fs::DirEntry::file_name);

    for entry in entries {
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            if entry
                .file_name()
                .to_str()
                .is_some_and(|name| IGNORED_DIR_NAMES.contains(&name))
            {
                continue;
            }
            walk_dir_recursive(root, &path, cfg, out)?;
        } else if file_type.is_file() {
            let rel = path.strip_prefix(root).unwrap_or(&path);
            if !(is_rust_file(rel) || is_typescript_file(rel)) {
                continue;
            }
            // Skip oversized files before reading into memory.
            let meta_len = entry.metadata()?.len();
            if meta_len < cfg.min_bytes as u64 || meta_len > cfg.max_bytes as u64 {
                continue;
            }
            let raw = fs::read(&path)?;
            // Reject binary blobs (NUL bytes or invalid UTF-8).
            if raw.contains(&0) {
                continue;
            }
            let Ok(content) = String::from_utf8(raw) else {
                continue;
            };
            if should_keep_source(rel, &content, cfg) {
                let norm_path = normalize_rel_path(rel);
                out.push(SourceFile {
                    path: norm_path,
                    content,
                });
            }
        }
    }
    Ok(())
}

fn normalize_rel_path(path: &Path) -> String {
    path.components()
        .filter_map(|c| c.as_os_str().to_str())
        .collect::<Vec<_>>()
        .join("/")
}

/// Sort repository files so manifests (`Cargo.toml`, `tsconfig.json`, `package.json`) and entrypoints
/// precede implementation modules and tests.
pub fn order_repo_files(files: &mut [SourceFile]) {
    files.sort_by(|a, b| sort_key(a).cmp(&sort_key(b)));
}

fn sort_key(sf: &SourceFile) -> (u8, usize, &str) {
    let p = Path::new(&sf.path);
    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let lower_path = sf.path.to_ascii_lowercase();
    let priority = match name {
        "Cargo.toml" | "tsconfig.json" | "package.json" => 0,
        "lib.rs" | "mod.rs" | "index.ts" | "index.tsx" | "types.ts" => 1,
        "main.rs" | "main.ts" | "app.ts" | "app.tsx" => 2,
        _ if lower_path.contains("test") || lower_path.contains("spec") => 4,
        _ => 3,
    };
    let depth = sf.path.split('/').count();
    (priority, depth, sf.path.as_str())
}

/// Concatenate ordered source files using `<|file|>` boundaries.
pub fn format_repo_concatenation(files: &[SourceFile], add_bos_eos: bool) -> Vec<u8> {
    let mut ordered = files.to_vec();
    order_repo_files(&mut ordered);

    let est_size: usize = ordered
        .iter()
        .map(|f| f.path.len() + f.content.len() + 2)
        .sum::<usize>()
        + 2;
    let mut out = Vec::with_capacity(est_size);
    if add_bos_eos {
        out.push(BOS_BYTE);
    }
    for sf in &ordered {
        out.extend_from_slice(&format_file_block(&sf.path, &sf.content));
    }
    if add_bos_eos {
        out.push(EOS_BYTE);
    }
    out
}

/// Create a Fill-in-the-Middle (PSM) byte sequence from a source file using UTF-8 char-safe splits.
pub fn make_fim_sample(
    file: &SourceFile,
    rng: &mut SplitMix64,
    min_middle_chars: usize,
    max_middle_ratio: f64,
) -> Vec<u8> {
    let char_offsets: Vec<usize> = file.content.char_indices().map(|(i, _)| i).collect();
    let n_chars = char_offsets.len();
    if n_chars < min_middle_chars.saturating_mul(3) {
        let mut out = Vec::with_capacity(file.path.len() + file.content.len() + 4);
        out.push(BOS_BYTE);
        out.extend_from_slice(&format_file_block(&file.path, &file.content));
        out.push(EOS_BYTE);
        return out;
    }

    let max_mid = ((n_chars as f64) * max_middle_ratio)
        .floor()
        .max((min_middle_chars + 1) as f64) as usize;
    let max_mid = max_mid
        .min(n_chars.saturating_sub(1))
        .max(min_middle_chars + 1);
    let mid_len = rng.gen_range(min_middle_chars, max_mid);
    let max_start = n_chars.saturating_sub(mid_len).max(1);
    let start_char = rng.gen_range(0, max_start);
    let end_char = (start_char + mid_len).min(n_chars);

    let start_byte = char_offsets[start_char];
    let end_byte = if end_char < n_chars {
        char_offsets[end_char]
    } else {
        file.content.len()
    };

    let prefix = &file.content[..start_byte];
    let middle = &file.content[start_byte..end_byte];
    let suffix = &file.content[end_byte..];

    format_fim_with_file(&file.path, prefix, suffix, middle, true)
}

/// Create a code-improvement diff sequence (`<|bos|><|file|><|diag|><|diff_old|><|diff_new|><|eos|>`).
pub fn make_diff_sample(
    old_code: &str,
    new_code: &str,
    file_path: Option<&str>,
    diag: Option<&str>,
) -> Vec<u8> {
    format_diff(old_code, new_code, file_path, diag, true)
}

/// Build training byte samples (repo `<|file|>` concatenations + FIM mix) bounded cleanly to `l_bytes`.
pub fn build_samples_from_files(
    files: &[SourceFile],
    fim_ratio: f64,
    seed: u64,
    l_bytes: usize,
) -> Vec<Vec<u8>> {
    if files.is_empty() || l_bytes == 0 {
        return Vec::new();
    }

    let mut ordered = files.to_vec();
    order_repo_files(&mut ordered);
    let mut rng = SplitMix64::new(seed);
    let clamped_ratio = fim_ratio.clamp(0.0, 1.0);

    let mut concat_blocks: Vec<Vec<u8>> = Vec::new();
    let mut samples: Vec<Vec<u8>> = Vec::new();

    for sf in &ordered {
        if rng.next_f64() < clamped_ratio {
            let fim = make_fim_sample(sf, &mut rng, 8, 0.4);
            samples.push(truncate_with_eos(fim, l_bytes));
        } else {
            let block = format_file_block(&sf.path, &sf.content);
            concat_blocks.push(block);
        }
    }

    // Pack concatenated <|file|> blocks into chunks of at most `l_bytes` bytes (including BOS/EOS).
    let max_body = l_bytes.saturating_sub(2);
    if max_body > 0 && !concat_blocks.is_empty() {
        let mut current = Vec::with_capacity(l_bytes);
        current.push(BOS_BYTE);

        for block in concat_blocks {
            if block.len() > max_body {
                // Flush current chunk if it already has content.
                if current.len() > 1 {
                    current.push(EOS_BYTE);
                    samples.push(current);
                    current = Vec::with_capacity(l_bytes);
                    current.push(BOS_BYTE);
                }
                // Split large file block into chunks without slicing mid-UTF-8 where possible.
                for chunk in slice_byte_chunks(&block, max_body) {
                    let mut seq = Vec::with_capacity(chunk.len() + 2);
                    seq.push(BOS_BYTE);
                    seq.extend_from_slice(chunk);
                    seq.push(EOS_BYTE);
                    samples.push(seq);
                }
                continue;
            }

            if current.len() - 1 + block.len() > max_body && current.len() > 1 {
                current.push(EOS_BYTE);
                samples.push(current);
                current = Vec::with_capacity(l_bytes);
                current.push(BOS_BYTE);
            }
            current.extend_from_slice(&block);
        }

        if current.len() > 1 {
            current.push(EOS_BYTE);
            samples.push(current);
        }
    }

    samples
}

fn truncate_with_eos(mut seq: Vec<u8>, l_bytes: usize) -> Vec<u8> {
    if seq.len() <= l_bytes {
        return seq;
    }
    seq.truncate(l_bytes);
    if l_bytes >= 1 {
        seq[l_bytes - 1] = EOS_BYTE;
    }
    seq
}

fn slice_byte_chunks(data: &[u8], chunk_size: usize) -> Vec<&[u8]> {
    if chunk_size == 0 || data.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < data.len() {
        let mut end = (start + chunk_size).min(data.len());
        // Back off from UTF-8 continuation bytes (10xxxxxx) to avoid splitting a multi-byte char.
        if end < data.len() {
            let mut back = 0usize;
            while end > start && back < 4 && (data[end] & 0b1100_0000) == 0b1000_0000 {
                end -= 1;
                back += 1;
            }
            if end == start {
                end = (start + chunk_size).min(data.len());
            }
        }
        chunks.push(&data[start..end]);
        start = end;
    }
    chunks
}
