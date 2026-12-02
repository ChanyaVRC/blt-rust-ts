//! Rust/TypeScript source filtering, XLA static-shape pre-packing, and `.bltshard` binary I/O.

#![forbid(unsafe_code)]

mod error;
mod filter;
mod packer;
mod shard;

pub use error::PackerError;
pub use filter::{
    FilterConfig, IGNORED_DIR_NAMES, SourceFile, SplitMix64, build_samples_from_files,
    collect_source_files, format_repo_concatenation, has_ignored_component, is_rust_file,
    is_typescript_file, make_diff_sample, make_fim_sample, order_repo_files, should_keep_source,
};
pub use packer::{PackedSequence, PackerConfig, heuristic_byte_entropies, pack_sequence};
pub use shard::{
    BltShard, SHARD_HEADER_SIZE, SHARD_MAGIC, SHARD_VERSION, ShardHeader, ShardInspection,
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
}
