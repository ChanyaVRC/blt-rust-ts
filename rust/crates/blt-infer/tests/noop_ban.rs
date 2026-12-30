//! Integration tests for decoder-side `noop_span` ban strategies (Strategy A FSM & Strategy B Min-Margin Rollback).

use blt_bytes::{DIFF_OLD_BYTE, EOS_BYTE, PAD_BYTE, VOCAB_SIZE};
use blt_infer::noop_ban::{
    NoopBanFsm, NoopBanMode, StepChoice, find_noop_span_range, pick_min_margin_rollbacks,
    record_step_choice, sample_next_byte_masked,
};
use blt_infer::{CandidateSpec, SimpleRng};

fn make_logits(pairs: &[(u8, f32)]) -> [f32; VOCAB_SIZE] {
    let mut logits = [-10.0f32; VOCAB_SIZE];
    for &(b, v) in pairs {
        logits[usize::from(b)] = v;
    }
    logits
}

#[test]
fn strategy_a_fsm_escapes_single_line_noop_span() {
    let prefix = b"@L05 s\n-return 0\n+return 0";
    let mut fsm = NoopBanFsm::new();
    for &b in prefix {
        let mask = fsm.forbidden_mask();
        assert!(
            !mask[usize::from(b)],
            "valid prefix byte {b} must not be banned"
        );
        fsm.advance(b);
    }

    // Right after `+return 0` (matching `-return 0`), `\n`, `\r`, and `<|eos|>` must be banned.
    let mask = fsm.forbidden_mask();
    assert!(mask[usize::from(b'\n')]);
    assert!(mask[usize::from(b'\r')]);
    assert!(mask[usize::from(EOS_BYTE)]);
    assert!(!mask[usize::from(b';')]);
    assert!(!mask[usize::from(b'.')]);

    // Model prefers `\n` (10.0), with `;` as 2nd choice (7.0).
    let logits = make_logits(&[(b'\n', 10.0), (EOS_BYTE, 9.0), (b';', 7.0)]);
    let mut rng = SimpleRng::new(42);
    let chosen = sample_next_byte_masked(&logits, 0.0, 0.95, true, &mask, &mut rng);
    assert_eq!(chosen, b';');

    // After emitting `;`, span is no longer noop, so `\n` and `<|eos|>` are allowed again.
    fsm.advance(b';');
    let mask_after = fsm.forbidden_mask();
    assert!(!mask_after[usize::from(b'\n')]);
    assert!(!mask_after[usize::from(EOS_BYTE)]);
}

#[test]
fn strategy_a_fsm_preserves_multiline_additions_and_span_extensions() {
    // 1. Valid `@L02 s` prefix extension: `-let x\n+let x: usize\n` -> zero interference.
    let span_ext = b"@L02 s\n-let x\n+let x: usize\n";
    let mut fsm = NoopBanFsm::new();
    for &b in span_ext {
        assert!(!fsm.forbidden_mask()[usize::from(b)]);
        fsm.advance(b);
    }
    assert!(!fsm.forbidden_mask()[usize::from(EOS_BYTE)]);

    // 2. Valid `@L02 r` multi-line replace: `+old\n+added\n` -> zero bans ever.
    let replace_multi = b"@L02 r\n+old\n+added\n";
    let mut fsm = NoopBanFsm::new();
    for &b in replace_multi {
        let mask = fsm.forbidden_mask();
        assert!(
            !mask.iter().any(|&v| v),
            "replace hunk must never ban bytes"
        );
        fsm.advance(b);
    }
    assert!(!fsm.forbidden_mask()[usize::from(EOS_BYTE)]);

    // 3. Valid `@L02 i` multi-line insert -> zero bans ever.
    let insert_multi = b"@L02 i\n+old\n+added\n";
    let mut fsm = NoopBanFsm::new();
    for &b in insert_multi {
        let mask = fsm.forbidden_mask();
        assert!(!mask.iter().any(|&v| v), "insert hunk must never ban bytes");
        fsm.advance(b);
    }

    // 4. Generic multi-line `-old\n+old\n+added\n`: at line start after `+old\n`,
    //    only `<|eos|>` and `@` are banned; `+` is allowed so `+added\n` works cleanly!
    let generic_prefix = b"-old\n+old\n";
    let mut fsm = NoopBanFsm::new();
    for &b in generic_prefix {
        assert!(!fsm.forbidden_mask()[usize::from(b)]);
        fsm.advance(b);
    }
    let mask = fsm.forbidden_mask();
    assert!(mask[usize::from(EOS_BYTE)]);
    assert!(mask[usize::from(b'@')]);
    assert!(!mask[usize::from(b'+')], "must allow +added line");
    for &b in b"+added\n" {
        assert!(!fsm.forbidden_mask()[usize::from(b)]);
        fsm.advance(b);
    }
    assert!(!fsm.forbidden_mask()[usize::from(EOS_BYTE)]);
}

#[test]
fn find_noop_span_detects_only_true_noop_spans() {
    // True noop with trailing newline
    let m = find_noop_span_range(b"@L05 s\n-return 0\n+return 0\n", true)
        .expect("should detect noop_span");
    assert_eq!(
        &b"@L05 s\n-return 0\n+return 0\n"[m.plus_payload_start..m.plus_payload_end],
        b"return 0"
    );
    assert_eq!(m.terminator_pos, Some(26));

    // True noop terminated directly by EOS without newline
    let m_eos = find_noop_span_range(b"@L05 s\n-return 0\n+return 0", true)
        .expect("should detect EOS-terminated noop_span");
    assert_eq!(m_eos.plus_payload_end, 26);
    assert_eq!(m_eos.terminator_pos, Some(26));

    // Multi-hunk where first hunk is non-noop and second hunk is noop
    let multi = b"@L01 s\n-a\n+b\n@L02 s\n-foo\n+foo\n";
    let m2 = find_noop_span_range(multi, true).expect("should detect second-hunk noop_span");
    assert_eq!(&multi[m2.plus_payload_start..m2.plus_payload_end], b"foo");

    // Non-noop spans & multi-line replace/insert must return None
    assert!(find_noop_span_range(b"@L01 s\n-let x\n+let mut x\n", true).is_none());
    assert!(find_noop_span_range(b"@L01 s\n-let x\n+let x: usize\n", true).is_none());
    assert!(find_noop_span_range(b"@L02 r\n+old\n+added\n", true).is_none());
    assert!(find_noop_span_range(b"@L02 i\n+old\n+added\n", true).is_none());
    assert!(find_noop_span_range(b"-old\n+old\n+added\n", true).is_none());
}

#[test]
fn strategy_b_picks_minimum_margin_position_and_excludes_invalid_terminator_alts() {
    let generated = b"@L01 s\n-let x\n+let x\n";
    let noop = find_noop_span_range(generated, true).expect("noop detected");

    // Build synthetic per-step logits where the model was most uncertain at `'x'`
    // (top1='x' 5.0 vs top2='m' 4.9 -> margin=0.1), and second-most uncertain at '\n'
    // (top1='\n' 6.0, EOS=5.95 [must skip], DIFF_OLD=5.9 [must skip], ':'=5.5 -> margin=0.5).
    let mut choices: Vec<StepChoice> = Vec::with_capacity(generated.len());
    for (idx, &b) in generated.iter().enumerate() {
        let logits = if idx == noop.plus_payload_start + 4 {
            // `'x'` position inside `+let x`
            make_logits(&[(b'x', 5.0), (b'm', 4.9), (b'y', 2.0)])
        } else if Some(idx) == noop.terminator_pos {
            // `\n` terminator position: EOS, `\r`, PAD, DIFF_OLD must be skipped for alt!
            make_logits(&[
                (b'\n', 6.0),
                (EOS_BYTE, 5.95),
                (b'\r', 5.92),
                (DIFF_OLD_BYTE, 5.90),
                (PAD_BYTE, 5.88),
                (b':', 5.5),
            ])
        } else {
            make_logits(&[(b, 10.0), (b'z', 1.0)])
        };
        choices.push(record_step_choice(&logits, b, true));
    }

    let cands = pick_min_margin_rollbacks(&noop, &choices, 2);
    assert_eq!(cands.len(), 2);
    // Candidate 0: minimum margin at `'x'` -> swap to `'m'` (for `let mut x`)
    assert_eq!(cands[0].pos, noop.plus_payload_start + 4);
    assert_eq!(cands[0].alt_byte, b'm');
    assert!((cands[0].margin - 0.1).abs() < 1e-4);

    // Candidate 1: terminator `\n` -> skips EOS/`\r`/control and swaps to `:`
    assert_eq!(cands[1].pos, noop.terminator_pos.unwrap());
    assert_eq!(cands[1].alt_byte, b':');
    assert!((cands[1].margin - 0.5).abs() < 1e-4);
}

#[test]
fn candidate_spec_defaults_preserve_backward_compatibility() {
    let spec = CandidateSpec::default();
    assert_eq!(spec.noop_ban, NoopBanMode::Off);
}

#[test]
#[allow(clippy::too_many_lines)]
fn non_noop_real_blt_model_generation_is_bit_exact_across_all_modes() {
    use blt_infer::{
        BltConfig, BltModel, ByteEntropyModel, EntropyModelConfig, GlobalTrunkConfig,
        HashEmbedConfig, LocalCodecConfig, LoomHyperParams, PatcherConfig,
    };
    use std::path::PathBuf;

    let dir = std::env::var("BLT_GOLDEN_DIR").map_or_else(
        |_| PathBuf::from("F:/source/blt-rust-ts/data/phase6_rust_native_infer/fixtures"),
        PathBuf::from,
    );
    let ent_path = dir.join("tiny_entropy_bf16.bltw");
    let blt_path = dir.join("tiny_blt_loom_bf16.bltw");
    if !ent_path.is_file() || !blt_path.is_file() {
        return;
    }

    let ent_cfg = EntropyModelConfig {
        vocab_size: 256,
        d_model: 32,
        num_layers: 2,
        num_heads: 4,
        mlp_dim: 48,
        window_size: 12,
        rope_base: 10_000.0,
        norm_eps: 1e-6,
    };
    let blt_cfg = BltConfig {
        hash_embed: HashEmbedConfig {
            vocab_size: 256,
            d_local: 32,
            ngram_sizes: vec![3, 4, 5],
            num_buckets: 128,
            hash_dim: 8,
        },
        local_codec: LocalCodecConfig {
            d_local: 32,
            d_global: 48,
            encoder_layers: 2,
            decoder_layers: 2,
            num_heads: 4,
            mlp_dim: 64,
            window_size: 16,
            max_patch_len: 6,
            rope_base: 10_000.0,
            is_rirope: false,
            rope_scale: 1.0,
            norm_eps: 1e-6,
        },
        global_trunk: GlobalTrunkConfig {
            d_model: 48,
            num_layers: 3,
            num_heads: 4,
            mlp_dim: 64,
            rope_base: 10_000.0,
            is_rirope: true,
            rope_scale: 1.0,
            norm_eps: 1e-6,
            loom: LoomHyperParams {
                d_k: 8,
                d_r: 16,
                rope_dim: 4,
                ffn_m_dim: 32,
                last_ffn_x_dim: 80,
                static_read_gate_init: 0.99,
                read_key_scale: 0.1,
                read_key_eps: 1e-4,
                write_eps: None,
                embed_write_divisor: None,
                qk_scale_uses_head_dim: true,
                situ_beta1: 0.0,
                situ_beta2: 0.0,
            },
        },
        patcher: PatcherConfig {
            entropy_threshold: 2.6,
            delta_threshold: 1.5,
            max_patch_len: 6,
        },
    };

    let ent = ByteEntropyModel::load_bltw(&ent_path, ent_cfg).unwrap();
    let blt = BltModel::load_bltw(&blt_path, blt_cfg).unwrap();
    let prompt = b"pub fn add(a: i32) -> i32 { a + 1 }\n";

    let base = blt.generate(
        prompt,
        Some(&ent),
        CandidateSpec {
            max_new_bytes: 16,
            noop_ban: NoopBanMode::Off,
            ..CandidateSpec::default()
        },
    );
    for mode in [
        NoopBanMode::FsmTerminatorBan,
        NoopBanMode::MinMarginRollback,
        NoopBanMode::RollbackWithFsm,
    ] {
        let res = blt.generate(
            prompt,
            Some(&ent),
            CandidateSpec {
                max_new_bytes: 16,
                noop_ban: mode,
                ..CandidateSpec::default()
            },
        );
        assert_eq!(
            res.generated_bytes, base.generated_bytes,
            "non-noop generation diverged under {mode}"
        );
        assert_eq!(res.noop_rollbacks, 0);
        assert!(!res.noop_ban_triggered);
    }
}
