//! Rust/TypeScript source filtering, XLA static-shape pre-packing, and `.bltshard` binary I/O.

#![forbid(unsafe_code)]

mod dataset;
mod error;
mod filter;
mod packer;
mod shard;

pub use dataset::{
    DatasetManifest, DominantLanguage, MultiShardConfig, RepoManifestEntry, RepoUnit, ShardSummary,
    SplitKind, SplitManifest, assign_repo_splits, deterministic_repo_hash, discover_repo_units,
    pack_dataset_to_dir,
};
pub use error::PackerError;
pub use filter::{
    FilterConfig, IGNORED_DIR_NAMES, SourceFile, SplitMix64, build_samples_from_files,
    collect_source_files, format_repo_concatenation, has_ignored_component, is_rust_file,
    is_typescript_file, make_diff_sample, make_fim_sample, order_repo_files, should_keep_source,
};
pub use packer::{PackedSequence, PackerConfig, heuristic_byte_entropies, pack_sequence};
pub use shard::{
    BltShard, DirectoryInspection, SHARD_HEADER_SIZE, SHARD_MAGIC, SHARD_VERSION, ShardFileReport,
    ShardHeader, ShardInspection, discover_shard_files, inspect_directory,
};

#[cfg(test)]
mod tests {
    use std::path::Path;

    use blt_bytes::{BOS_BYTE, ControlByte, EOS_BYTE, PAD_BYTE, is_control_byte};

    use super::*;

    #[test]
    fn static_packer_enforces_max_patch_len_and_padding() {
        let raw = vec![b'a'; 64];
        let ent = vec![0.0f32; raw.len()];
        let cfg = PackerConfig {
            l_bytes: 96,
            l_patches: 16,
            max_patch_len: 16,
            entropy_threshold: 1.6,
            delta_threshold: 0.8,
        };
        let packed = pack_sequence(&raw, Some(&ent), &cfg).unwrap();
        assert_eq!(packed.byte_ids.len(), 96);
        assert_eq!(packed.patch_ids.len(), 96);
        assert_eq!(packed.patch_mask.len(), 16);
        assert_eq!(packed.num_valid_bytes, 64);
        assert_eq!(packed.num_valid_patches, 4);
        assert!(packed.byte_ids[64..].iter().all(|&b| b == PAD_BYTE));
        assert_eq!(
            packed
                .patch_mask
                .iter()
                .map(|&v| usize::from(v))
                .sum::<usize>(),
            4
        );
        for p in 0u16..4 {
            let count = packed.patch_ids[..64].iter().filter(|&&id| id == p).count();
            assert_eq!(count, 16);
        }
    }

    #[test]
    fn control_bytes_always_start_new_patch() {
        let mut raw = Vec::new();
        raw.push(ControlByte::Bos.as_u8());
        raw.extend_from_slice(b"abc");
        raw.push(ControlByte::File.as_u8());
        raw.extend_from_slice(b"a.rs");
        raw.push(ControlByte::DiffOld.as_u8());
        raw.extend_from_slice(b"x");
        raw.push(ControlByte::DiffNew.as_u8());
        raw.extend_from_slice(b"y");
        raw.push(ControlByte::ToolCall.as_u8());
        raw.extend_from_slice(b"t");
        raw.push(ControlByte::ToolRes.as_u8());
        raw.extend_from_slice(b"r");
        raw.push(ControlByte::Eos.as_u8());

        let ent = vec![0.0f32; raw.len()];
        let cfg = PackerConfig {
            l_bytes: 64,
            l_patches: 32,
            max_patch_len: 16,
            ..PackerConfig::default()
        };
        let packed = pack_sequence(&raw, Some(&ent), &cfg).unwrap();
        for idx in 1..packed.num_valid_bytes {
            let b = packed.byte_ids[idx];
            if is_control_byte(b) {
                assert_eq!(
                    packed.patch_ids[idx],
                    packed.patch_ids[idx - 1] + 1,
                    "control byte 0x{b:02X} at {idx} did not start a new patch"
                );
            }
        }
    }

    #[test]
    fn external_entropy_threshold_and_delta_splitting() {
        let raw = b"0123456789";
        let ent = [0.0f32, 0.2, 0.2, 2.0, 0.2, 0.2, 0.2, 1.2, 1.2, 1.2];
        let cfg = PackerConfig {
            l_bytes: 16,
            l_patches: 10,
            max_patch_len: 16,
            entropy_threshold: 1.5,
            delta_threshold: 0.8,
        };
        let packed = pack_sequence(raw, Some(&ent), &cfg).unwrap();
        assert_eq!(&packed.patch_ids[..10], &[0, 0, 0, 1, 1, 1, 1, 2, 2, 2]);
        assert_eq!(packed.num_valid_patches, 3);
    }

    #[test]
    fn fallback_heuristic_splits_code_boundaries() {
        let code = b"pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n";
        let cfg = PackerConfig {
            l_bytes: 64,
            l_patches: 32,
            max_patch_len: 16,
            ..PackerConfig::default()
        };
        let packed = pack_sequence(code, None, &cfg).unwrap();
        assert_eq!(packed.num_valid_bytes, code.len());
        assert!(packed.num_valid_patches >= 5);
        assert!(packed.num_valid_patches <= 32);
    }

    #[test]
    fn safe_truncation_when_l_patches_exceeded() {
        let raw = b"abcdefghij";
        let ent = vec![5.0f32; raw.len()];
        let cfg = PackerConfig {
            l_bytes: 16,
            l_patches: 5,
            max_patch_len: 16,
            ..PackerConfig::default()
        };
        let packed = pack_sequence(raw, Some(&ent), &cfg).unwrap();
        assert_eq!(packed.num_valid_bytes, 5);
        assert_eq!(packed.num_valid_patches, 5);
        assert!(packed.byte_ids[5..].iter().all(|&b| b == PAD_BYTE));
        assert_eq!(&packed.patch_ids[..5], &[0, 1, 2, 3, 4]);
        assert_eq!(&packed.patch_mask, &[1, 1, 1, 1, 1]);
    }

    #[test]
    fn shard_binary_roundtrip_and_inspection() {
        let files = vec![
            SourceFile {
                path: "Cargo.toml".to_string(),
                content: "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"
                    .to_string(),
            },
            SourceFile {
                path: "src/lib.rs".to_string(),
                content: "// 日本語コメント\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"
                    .to_string(),
            },
            SourceFile {
                path: "src/router.ts".to_string(),
                content: "export function greet(name: string): string {\n  return `こんにちは ${name}`;\n}\n"
                    .to_string(),
            },
        ];

        let cfg = PackerConfig {
            l_bytes: 128,
            l_patches: 64,
            max_patch_len: 16,
            ..PackerConfig::default()
        };
        let samples = build_samples_from_files(&files, 0.35, 42, cfg.l_bytes);
        assert_ne!(samples.len(), 0);

        let shard = BltShard::pack_raw_sequences(&samples, None, &cfg).unwrap();
        let bytes = shard.to_bytes().unwrap();
        assert_eq!(&bytes[0..8], &SHARD_MAGIC);
        assert_eq!(bytes.len(), shard.header.expected_total_bytes().unwrap());

        let loaded = BltShard::from_bytes(&bytes).unwrap();
        assert_eq!(shard, loaded);

        let report = loaded.inspect();
        assert!(report.valid);
        assert_eq!(report.control_boundary_violations, 0);
        assert_eq!(report.max_patch_len_violations, 0);
        assert_eq!(report.mask_consistency_violations, 0);
        assert!(report.observed_max_patch_len <= 16);
        assert!(report.avg_patch_len > 1.0);
    }

    #[test]
    fn source_filter_and_fim_multibyte_safety() {
        let cfg = FilterConfig::default();
        assert!(should_keep_source(
            Path::new("src/lib.rs"),
            "pub fn ok() -> i32 {\n    42\n}\npub fn ok2() -> i32 { 7 }\n",
            &cfg
        ));
        assert!(should_keep_source(
            Path::new("src/app.tsx"),
            "export const App = () => <div>Hello TypeScript</div>;\n",
            &cfg
        ));
        assert!(!should_keep_source(
            Path::new("target/debug/out.rs"),
            "pub fn ignored() -> i32 { 1 }\npub fn ignored2() -> i32 { 2 }\n",
            &cfg
        ));
        assert!(!should_keep_source(
            Path::new("node_modules/pkg/index.ts"),
            "export const x = 1;\nexport const y = 2;\n",
            &cfg
        ));

        // Multibyte Japanese + emoji FIM splitting must never panic on char boundaries.
        let jp = SourceFile {
            path: "src/jp.rs".to_string(),
            content: "// 🦀日本語コメントテスト関数\npub fn 挨拶() -> &'static str { \"こんにちは世界🚀\" }\n"
                .to_string(),
        };
        let mut rng = SplitMix64::new(7);
        for _ in 0..20 {
            let fim = make_fim_sample(&jp, &mut rng, 4, 0.4);
            assert_eq!(fim.first().copied(), Some(BOS_BYTE));
            assert_eq!(fim.last().copied(), Some(EOS_BYTE));
        }
    }

    fn make_temp_test_dir(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("blt_packer_test_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_fixture_repo(root: &Path, name: &str, is_rust: bool, file_count: usize) {
        let src = root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        if is_rust {
            std::fs::write(
                root.join("Cargo.toml"),
                format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
            )
            .unwrap();
            for i in 0..file_count {
                std::fs::write(
                    src.join(format!("mod_{i}.rs")),
                    format!(
                        "// unique_marker_{name}_{i}\npub fn fn_{name}_{i}(x: u64) -> u64 {{\n    x.wrapping_add({i}) + 1\n}}\n"
                    ),
                )
                .unwrap();
            }
        } else {
            std::fs::write(
                root.join("tsconfig.json"),
                "{\n  \"compilerOptions\": { \"strict\": true, \"target\": \"ES2022\" }\n}\n",
            )
            .unwrap();
            for i in 0..file_count {
                std::fs::write(
                    src.join(format!("mod_{i}.ts")),
                    format!(
                        "// unique_marker_{name}_{i}\nexport function fn_{name}_{i}(x: number): number {{\n  return x + {i} + 1;\n}}\n"
                    ),
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn assign_repo_splits_is_deterministic_and_stratified() {
        let repos = vec![
            ("serde".to_string(), DominantLanguage::Rust),
            ("tokio".to_string(), DominantLanguage::Rust),
            ("ripgrep".to_string(), DominantLanguage::Rust),
            ("clap".to_string(), DominantLanguage::Rust),
            ("axum".to_string(), DominantLanguage::Rust),
            ("hono".to_string(), DominantLanguage::TypeScript),
            ("zod".to_string(), DominantLanguage::TypeScript),
            ("vitest".to_string(), DominantLanguage::TypeScript),
            ("vite".to_string(), DominantLanguage::TypeScript),
            ("trpc".to_string(), DominantLanguage::TypeScript),
        ];

        let s1 = assign_repo_splits(&repos, 0.2, 42).unwrap();
        let s2 = assign_repo_splits(&repos, 0.2, 42).unwrap();
        assert_eq!(s1, s2);

        let val_rust = repos
            .iter()
            .zip(&s1)
            .filter(|((_, lang), split)| {
                *lang == DominantLanguage::Rust && **split == SplitKind::Val
            })
            .count();
        let val_ts = repos
            .iter()
            .zip(&s1)
            .filter(|((_, lang), split)| {
                *lang == DominantLanguage::TypeScript && **split == SplitKind::Val
            })
            .count();
        assert_eq!(val_rust, 1);
        assert_eq!(val_ts, 1);

        let all_train = assign_repo_splits(&repos, 0.0, 42).unwrap();
        assert!(all_train.iter().all(|&s| s == SplitKind::Train));
        assert!(assign_repo_splits(&repos, 1.0, 42).is_err());
        assert!(assign_repo_splits(&repos, -0.1, 42).is_err());
    }

    fn assert_no_repo_leakage(shard_dir: &Path, forbidden_repo_names: &[&str]) {
        for shard_path in discover_shard_files(shard_dir).unwrap() {
            let shard = BltShard::read_from_file(&shard_path).unwrap();
            let text = blt_bytes::decode_bytes(&shard.byte_ids, false, false);
            for forbidden in forbidden_repo_names {
                assert!(
                    !text.contains(&format!("unique_marker_{forbidden}_")),
                    "repo {forbidden} leaked into shard {}",
                    shard_path.display()
                );
            }
        }
    }

    #[test]
    fn multi_shard_pack_with_train_val_split_and_zero_leakage() {
        let tmp = make_temp_test_dir("multi_split");
        let repos_root = tmp.join("raw_repos");
        for i in 0..5 {
            write_fixture_repo(
                &repos_root.join(format!("rust_repo_{i}")),
                &format!("rust_repo_{i}"),
                true,
                6,
            );
            write_fixture_repo(
                &repos_root.join(format!("ts_repo_{i}")),
                &format!("ts_repo_{i}"),
                false,
                6,
            );
        }

        let out_dir = tmp.join("phase0_out");
        let packer_cfg = PackerConfig {
            l_bytes: 256,
            l_patches: 128,
            max_patch_len: 16,
            ..PackerConfig::default()
        };
        let multi_cfg = MultiShardConfig {
            max_samples_per_shard: 4,
            fim_ratio: 0.2,
            val_ratio: 0.2,
            seed: 42,
        };

        let manifest = pack_dataset_to_dir(
            &[repos_root],
            &out_dir,
            &FilterConfig::default(),
            &packer_cfg,
            &multi_cfg,
        )
        .unwrap();

        assert!(manifest.valid);
        assert_eq!(manifest.control_boundary_violations, 0);
        assert_eq!(manifest.max_patch_len_violations, 0);
        assert!(manifest.observed_max_patch_len <= 16);
        assert_eq!(manifest.repos.len(), 10);
        assert!(manifest.rust_ratio > 0.2 && manifest.ts_ratio > 0.2);

        let val_manifest = manifest.val.as_ref().expect("val split should exist");
        assert!(manifest.train.num_shards >= 2);
        assert!(val_manifest.num_shards >= 1);
        assert_eq!(
            manifest.total_samples,
            manifest.train.num_samples + val_manifest.num_samples
        );
        assert!(out_dir.join("manifest.json").is_file());
        assert!(out_dir.join("train").join("manifest.json").is_file());
        assert!(out_dir.join("val").join("manifest.json").is_file());
        assert!(out_dir.join("train").join("shard_00000.bltshard").is_file());
        assert!(out_dir.join("val").join("shard_00000.bltshard").is_file());

        let val_repo_names: Vec<&str> = manifest
            .repos
            .iter()
            .filter(|r| r.split == SplitKind::Val)
            .map(|r| r.name.as_str())
            .collect();
        let train_repo_names: Vec<&str> = manifest
            .repos
            .iter()
            .filter(|r| r.split == SplitKind::Train)
            .map(|r| r.name.as_str())
            .collect();
        assert_eq!(val_repo_names.len(), 2);
        assert_eq!(train_repo_names.len(), 8);

        assert_no_repo_leakage(&out_dir.join("train"), &val_repo_names);
        assert_no_repo_leakage(&out_dir.join("val"), &train_repo_names);

        let root_insp = inspect_directory(&out_dir).unwrap();
        assert!(root_insp.valid);
        assert_eq!(root_insp.num_shards, manifest.total_shards);
        assert_eq!(root_insp.total_samples, manifest.total_samples);
        assert_eq!(root_insp.control_boundary_violations, 0);
        assert!(root_insp.observed_max_patch_len <= 16);

        let train_insp = inspect_directory(&out_dir.join("train")).unwrap();
        assert!(train_insp.valid);
        assert_eq!(train_insp.total_samples, manifest.train.num_samples);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn multi_shard_flat_mode_multiple_inputs_and_shape_mismatch_detection() {
        let tmp = make_temp_test_dir("multi_flat");
        let r1 = tmp.join("alpha");
        let r2 = tmp.join("beta");
        write_fixture_repo(&r1, "alpha", true, 5);
        write_fixture_repo(&r2, "beta", false, 5);

        let out_dir = tmp.join("flat_shards");
        let packer_cfg = PackerConfig {
            l_bytes: 192,
            l_patches: 96,
            max_patch_len: 16,
            ..PackerConfig::default()
        };
        let multi_cfg = MultiShardConfig {
            max_samples_per_shard: 3,
            fim_ratio: 0.2,
            val_ratio: 0.0,
            seed: 99,
        };
        let manifest = pack_dataset_to_dir(
            &[r1, r2],
            &out_dir,
            &FilterConfig::default(),
            &packer_cfg,
            &multi_cfg,
        )
        .unwrap();
        assert!(manifest.val.is_none());
        assert!(manifest.valid);
        assert!(out_dir.join("shard_00000.bltshard").is_file());
        assert!(out_dir.join("manifest.json").is_file());

        // Inject a shard with different l_bytes and verify inspect_directory flags it.
        let other_cfg = PackerConfig {
            l_bytes: 64,
            l_patches: 32,
            max_patch_len: 16,
            ..PackerConfig::default()
        };
        let bad_shard =
            BltShard::pack_raw_sequences(&[b"pub fn x() {}".to_vec()], None, &other_cfg).unwrap();
        bad_shard
            .write_to_file(&out_dir.join("shard_99999.bltshard"))
            .unwrap();

        let insp = inspect_directory(&out_dir).unwrap();
        assert!(!insp.valid);
        assert_eq!(insp.shape_mismatch_violations, 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
