"""Tests for the UTF-8 13-byte control protocol (`blt_rust_ts.bytes`)."""

from __future__ import annotations

import numpy as np

from blt_rust_ts.bytes import (
    BYTE_TO_TOKEN,
    CONTROL_BYTES,
    PAD_BYTE,
    TOKEN_TO_BYTE,
    VOCAB_SIZE,
    ControlByte,
    decode_bytes,
    encode_segments,
    encode_text,
    encode_with_tokens,
    format_diag,
    format_diff,
    format_file,
    format_fim,
    format_tool_interaction,
    is_control_array,
    is_control_byte,
)


def test_control_table_exact_13_bytes() -> None:
    expected = {
        0xF5: "<|bos|>",
        0xF6: "<|eos|>",
        0xF7: "<|pad|>",
        0xF8: "<|file|>",
        0xF9: "<|fim_pre|>",
        0xFA: "<|fim_mid|>",
        0xFB: "<|fim_suf|>",
        0xFC: "<|diff_old|>",
        0xFD: "<|diff_new|>",
        0xFE: "<|diag|>",
        0xFF: "<|think|>",
        0xC0: "<|tool_call|>",
        0xC1: "<|tool_res|>",
    }
    assert VOCAB_SIZE == 256
    assert len(CONTROL_BYTES) == 13
    assert BYTE_TO_TOKEN == expected
    assert TOKEN_TO_BYTE == {v: k for k, v in expected.items()}
    for b in range(256):
        assert is_control_byte(b) == (b in expected)


def test_valid_utf8_never_collides_with_control_bytes() -> None:
    samples = [
        "fn main() -> Result<(), Box<dyn std::error::Error>> { println!(\"こんにちは世界🦀\"); Ok(()) }",
        "export type DeepReadonly<T> = { readonly [K in keyof T]: DeepReadonly<T[K]> }; // 型安全チェック",
        "日本語・漢字・カタカナ・ひらがな・全角記号！？〜・絵文字🚀🔥🧪",
        "".join(chr(cp) for cp in range(0x0020, 0x0500)),
        "".join(chr(cp) for cp in range(0x3040, 0x30FF)),
    ]
    for text in samples:
        encoded = encode_text(text)
        arr = np.frombuffer(encoded, dtype=np.uint8)
        assert not np.any(is_control_array(arr)), f"Collision found in UTF-8 bytes for {text[:30]!r}"
        assert decode_bytes(encoded, keep_control_tokens=True) == text


def test_encode_decode_roundtrip_with_control_tokens() -> None:
    tagged = (
        "<|bos|><|file|>src/lib.rs\n"
        "// テスト\npub fn add(a: i32, b: i32) -> i32 { a + b }\n"
        "<|think|>Need overflow check<|tool_call|>cargo test<|tool_res|>ok<|eos|>"
    )
    raw = encode_with_tokens(tagged)
    assert raw[0] == ControlByte.BOS
    assert raw[-1] == ControlByte.EOS
    assert decode_bytes(raw, keep_control_tokens=True) == tagged
    stripped = decode_bytes(raw, keep_control_tokens=False)
    assert "<|bos|>" not in stripped
    assert "pub fn add" in stripped
    assert "テスト" in stripped

    # Pad stripping behavior
    padded = encode_segments([raw, PAD_BYTE, PAD_BYTE])
    assert decode_bytes(padded, keep_control_tokens=True, strip_pad=True) == tagged
    assert decode_bytes(padded, keep_control_tokens=True, strip_pad=False).endswith("<|pad|><|pad|>")


def test_fim_diff_diag_tool_helpers() -> None:
    fim = format_fim("fn a() {\n", "\n}\n", "    42")
    assert fim[0] == ControlByte.BOS
    assert ControlByte.FIM_PRE in fim
    assert ControlByte.FIM_SUF in fim
    assert ControlByte.FIM_MID in fim
    assert fim[-1] == ControlByte.EOS

    diff = format_diff(
        "let x = a + b;",
        "let x = a.checked_add(b)?;",
        file_path="src/math.rs",
        diag="warning: arithmetic overflow possible\n",
    )
    decoded = decode_bytes(diff, keep_control_tokens=True)
    assert "<|file|>src/math.rs\n" in decoded
    assert "<|diag|>warning: arithmetic overflow possible\n" in decoded
    assert "<|diff_old|>let x = a + b;" in decoded
    assert "<|diff_new|>let x = a.checked_add(b)?;" in decoded

    diag_bytes = format_diag("clippy", "src/lib.rs:1:1: warning: unused variable")
    assert diag_bytes[0] == ControlByte.DIAG

    file_bytes = format_file("src/index.ts", "export const x = 1;\n")
    assert file_bytes[0] == ControlByte.FILE

    tool_bytes = format_tool_interaction("rg foo", "src/lib.rs:10", think="Locate foo")
    assert tool_bytes[0] == ControlByte.THINK
    assert ControlByte.TOOL_CALL in tool_bytes
    assert ControlByte.TOOL_RES in tool_bytes
