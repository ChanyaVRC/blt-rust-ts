//! UTF-8 unused 13-byte control protocol (fixed vocabulary size = 256).
//!
//! Per RFC 3629, valid UTF-8 byte sequences can never contain the 13 bytes
//! `0xC0, 0xC1, 0xF5..=0xFF`. BLT-RustTS assigns these 13 bytes to structural
//! control tokens, every one of which forces a new patch boundary.

#![forbid(unsafe_code)]

/// Fixed byte-level vocabulary size (0..=255).
pub const VOCAB_SIZE: usize = 256;

/// `<|bos|>` — sequence start.
pub const BOS_BYTE: u8 = 0xF5;
/// `<|eos|>` — sequence end.
pub const EOS_BYTE: u8 = 0xF6;
/// `<|pad|>` — padding (masked out of loss).
pub const PAD_BYTE: u8 = 0xF7;
/// `<|file|>` — file path declaration (`<|file|>src/lib.rs\n`).
pub const FILE_BYTE: u8 = 0xF8;
/// `<|fim_pre|>` — Fill-in-the-Middle prefix.
pub const FIM_PRE_BYTE: u8 = 0xF9;
/// `<|fim_mid|>` — Fill-in-the-Middle middle.
pub const FIM_MID_BYTE: u8 = 0xFA;
/// `<|fim_suf|>` — Fill-in-the-Middle suffix.
pub const FIM_SUF_BYTE: u8 = 0xFB;
/// `<|diff_old|>` — code block before edit.
pub const DIFF_OLD_BYTE: u8 = 0xFC;
/// `<|diff_new|>` — code block after edit.
pub const DIFF_NEW_BYTE: u8 = 0xFD;
/// `<|diag|>` — compiler / linter / test diagnostic block.
pub const DIAG_BYTE: u8 = 0xFE;
/// `<|think|>` — internal reasoning / planning block.
pub const THINK_BYTE: u8 = 0xFF;
/// `<|tool_call|>` — agent tool invocation.
pub const TOOL_CALL_BYTE: u8 = 0xC0;
/// `<|tool_res|>` — agent tool execution result.
pub const TOOL_RES_BYTE: u8 = 0xC1;

/// The 13 RFC 3629 invalid UTF-8 bytes reserved as BLT-RustTS control tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum ControlByte {
    Bos = BOS_BYTE,
    Eos = EOS_BYTE,
    Pad = PAD_BYTE,
    File = FILE_BYTE,
    FimPre = FIM_PRE_BYTE,
    FimMid = FIM_MID_BYTE,
    FimSuf = FIM_SUF_BYTE,
    DiffOld = DIFF_OLD_BYTE,
    DiffNew = DIFF_NEW_BYTE,
    Diag = DIAG_BYTE,
    Think = THINK_BYTE,
    ToolCall = TOOL_CALL_BYTE,
    ToolRes = TOOL_RES_BYTE,
}

/// All 13 control tokens in canonical specification order.
pub const ALL_CONTROL_BYTES: [ControlByte; 13] = [
    ControlByte::Bos,
    ControlByte::Eos,
    ControlByte::Pad,
    ControlByte::File,
    ControlByte::FimPre,
    ControlByte::FimMid,
    ControlByte::FimSuf,
    ControlByte::DiffOld,
    ControlByte::DiffNew,
    ControlByte::Diag,
    ControlByte::Think,
    ControlByte::ToolCall,
    ControlByte::ToolRes,
];

impl ControlByte {
    /// Return the underlying byte value.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Convert a byte value into a [`ControlByte`] if it is one of the 13 reserved bytes.
    #[inline]
    pub const fn from_u8(byte: u8) -> Option<Self> {
        match byte {
            BOS_BYTE => Some(Self::Bos),
            EOS_BYTE => Some(Self::Eos),
            PAD_BYTE => Some(Self::Pad),
            FILE_BYTE => Some(Self::File),
            FIM_PRE_BYTE => Some(Self::FimPre),
            FIM_MID_BYTE => Some(Self::FimMid),
            FIM_SUF_BYTE => Some(Self::FimSuf),
            DIFF_OLD_BYTE => Some(Self::DiffOld),
            DIFF_NEW_BYTE => Some(Self::DiffNew),
            DIAG_BYTE => Some(Self::Diag),
            THINK_BYTE => Some(Self::Think),
            TOOL_CALL_BYTE => Some(Self::ToolCall),
            TOOL_RES_BYTE => Some(Self::ToolRes),
            _ => None,
        }
    }

    /// Canonical textual representation of the control token (e.g. `"<|bos|>"`).
    #[inline]
    pub const fn token_str(self) -> &'static str {
        match self {
            Self::Bos => "<|bos|>",
            Self::Eos => "<|eos|>",
            Self::Pad => "<|pad|>",
            Self::File => "<|file|>",
            Self::FimPre => "<|fim_pre|>",
            Self::FimMid => "<|fim_mid|>",
            Self::FimSuf => "<|fim_suf|>",
            Self::DiffOld => "<|diff_old|>",
            Self::DiffNew => "<|diff_new|>",
            Self::Diag => "<|diag|>",
            Self::Think => "<|think|>",
            Self::ToolCall => "<|tool_call|>",
            Self::ToolRes => "<|tool_res|>",
        }
    }

    /// Parse a canonical textual token tag (e.g. `"<|file|>"`) into a [`ControlByte`].
    pub fn from_token_str(token: &str) -> Option<Self> {
        match token {
            "<|bos|>" => Some(Self::Bos),
            "<|eos|>" => Some(Self::Eos),
            "<|pad|>" => Some(Self::Pad),
            "<|file|>" => Some(Self::File),
            "<|fim_pre|>" => Some(Self::FimPre),
            "<|fim_mid|>" => Some(Self::FimMid),
            "<|fim_suf|>" => Some(Self::FimSuf),
            "<|diff_old|>" => Some(Self::DiffOld),
            "<|diff_new|>" => Some(Self::DiffNew),
            "<|diag|>" => Some(Self::Diag),
            "<|think|>" => Some(Self::Think),
            "<|tool_call|>" => Some(Self::ToolCall),
            "<|tool_res|>" => Some(Self::ToolRes),
            _ => None,
        }
    }
}

/// Return `true` iff `byte` is one of the 13 reserved UTF-8 invalid control bytes.
#[inline]
pub const fn is_control_byte(byte: u8) -> bool {
    matches!(byte, 0xC0 | 0xC1 | 0xF5..=0xFF)
}

/// Encode a valid Rust UTF-8 string into raw protocol bytes.
///
/// Because Rust `&str` is guaranteed to be valid UTF-8, the returned bytes are
/// mathematically guaranteed to contain zero control bytes (`0xC0, 0xC1, 0xF5..=0xFF`).
#[inline]
pub fn encode_text(text: &str) -> Vec<u8> {
    text.as_bytes().to_vec()
}

/// Encode text containing literal `<|...|>` control tags into protocol bytes.
pub fn encode_with_tokens(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<|") {
        out.extend_from_slice(&rest.as_bytes()[..start]);
        let after_open = &rest[start..];
        let mut matched = false;
        for ctrl in ALL_CONTROL_BYTES {
            let tag = ctrl.token_str();
            if let Some(remaining) = after_open.strip_prefix(tag) {
                out.push(ctrl.as_u8());
                rest = remaining;
                matched = true;
                break;
            }
        }
        if !matched {
            // Not a known control tag: emit `"<|"` literally and continue scanning.
            out.extend_from_slice(b"<|");
            rest = &after_open[2..];
        }
    }
    out.extend_from_slice(rest.as_bytes());
    out
}

/// Decode protocol bytes back into a UTF-8 string.
///
/// - When `keep_control_tokens` is `true`, control bytes are rendered as `<|...|>`.
///   When `false`, control bytes are omitted.
/// - When `strip_pad` is `true`, `<|pad|>` (`0xF7`) bytes are omitted even if
///   `keep_control_tokens` is `true`.
/// - Non-control byte spans are decoded with lossy UTF-8 replacement (`U+FFFD`).
pub fn decode_bytes(bytes: &[u8], keep_control_tokens: bool, strip_pad: bool) -> String {
    let mut out = String::with_capacity(bytes.len());
    let mut span_start = 0usize;

    for (idx, &b) in bytes.iter().enumerate() {
        if let Some(ctrl) = ControlByte::from_u8(b) {
            if span_start < idx {
                out.push_str(&String::from_utf8_lossy(&bytes[span_start..idx]));
            }
            span_start = idx + 1;
            if ctrl == ControlByte::Pad && strip_pad {
                continue;
            }
            if keep_control_tokens {
                out.push_str(ctrl.token_str());
            }
        }
    }

    if span_start < bytes.len() {
        out.push_str(&String::from_utf8_lossy(&bytes[span_start..]));
    }
    out
}

/// Format a file declaration block: `<|file|>{path}\n{content}`.
pub fn format_file_block(path: &str, content: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + path.len() + 1 + content.len());
    out.push(FILE_BYTE);
    out.extend_from_slice(path.as_bytes());
    out.push(b'\n');
    out.extend_from_slice(content.as_bytes());
    out
}

/// Format a Fill-in-the-Middle (PSM) sample:
/// `[<|bos|>]<|fim_pre|>{prefix}<|fim_suf|>{suffix}<|fim_mid|>{middle}[<|eos|>]`.
pub fn format_fim(prefix: &str, suffix: &str, middle: &str, add_bos_eos: bool) -> Vec<u8> {
    let extra = if add_bos_eos { 5 } else { 3 };
    let mut out = Vec::with_capacity(extra + prefix.len() + suffix.len() + middle.len());
    if add_bos_eos {
        out.push(BOS_BYTE);
    }
    out.push(FIM_PRE_BYTE);
    out.extend_from_slice(prefix.as_bytes());
    out.push(FIM_SUF_BYTE);
    out.extend_from_slice(suffix.as_bytes());
    out.push(FIM_MID_BYTE);
    out.extend_from_slice(middle.as_bytes());
    if add_bos_eos {
        out.push(EOS_BYTE);
    }
    out
}

/// Format a Fill-in-the-Middle sample prefixed with a `<|file|>` path header:
/// `[<|bos|>]<|file|>{path}\n<|fim_pre|>{prefix}<|fim_suf|>{suffix}<|fim_mid|>{middle}[<|eos|>]`.
pub fn format_fim_with_file(
    file_path: &str,
    prefix: &str,
    suffix: &str,
    middle: &str,
    add_bos_eos: bool,
) -> Vec<u8> {
    let extra = if add_bos_eos { 7 } else { 5 };
    let mut out =
        Vec::with_capacity(extra + file_path.len() + prefix.len() + suffix.len() + middle.len());
    if add_bos_eos {
        out.push(BOS_BYTE);
    }
    out.push(FILE_BYTE);
    out.extend_from_slice(file_path.as_bytes());
    out.push(b'\n');
    out.push(FIM_PRE_BYTE);
    out.extend_from_slice(prefix.as_bytes());
    out.push(FIM_SUF_BYTE);
    out.extend_from_slice(suffix.as_bytes());
    out.push(FIM_MID_BYTE);
    out.extend_from_slice(middle.as_bytes());
    if add_bos_eos {
        out.push(EOS_BYTE);
    }
    out
}

/// Format a code-improvement diff block with optional file path and diagnostic text.
pub fn format_diff(
    old_code: &str,
    new_code: &str,
    file_path: Option<&str>,
    diag: Option<&str>,
    add_bos_eos: bool,
) -> Vec<u8> {
    let mut cap = old_code.len() + new_code.len() + 4;
    if let Some(p) = file_path {
        cap += p.len() + 2;
    }
    if let Some(d) = diag {
        cap += d.len() + 1;
    }
    let mut out = Vec::with_capacity(cap);
    if add_bos_eos {
        out.push(BOS_BYTE);
    }
    if let Some(p) = file_path {
        out.push(FILE_BYTE);
        out.extend_from_slice(p.as_bytes());
        out.push(b'\n');
    }
    if let Some(d) = diag {
        out.push(DIAG_BYTE);
        out.extend_from_slice(d.as_bytes());
    }
    out.push(DIFF_OLD_BYTE);
    out.extend_from_slice(old_code.as_bytes());
    out.push(DIFF_NEW_BYTE);
    out.extend_from_slice(new_code.as_bytes());
    if add_bos_eos {
        out.push(EOS_BYTE);
    }
    out
}

/// Format a compiler/linter/test diagnostic block: `<|diag|>[{tool_name}]\n{message}`.
/// If `tool_name` is empty, omits the `[tool_name]\n` header.
pub fn format_diag(tool_name: &str, message: &str) -> Vec<u8> {
    let header_len = if tool_name.is_empty() {
        0
    } else {
        tool_name.len() + 3
    };
    let mut out = Vec::with_capacity(1 + header_len + message.len());
    out.push(DIAG_BYTE);
    if !tool_name.is_empty() {
        out.push(b'[');
        out.extend_from_slice(tool_name.as_bytes());
        out.extend_from_slice(b"]\n");
    }
    out.extend_from_slice(message.as_bytes());
    out
}

/// Format a tool invocation block: `<|tool_call|>{call}`.
pub fn format_tool_call(call: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + call.len());
    out.push(TOOL_CALL_BYTE);
    out.extend_from_slice(call.as_bytes());
    out
}

/// Format a tool execution result block: `<|tool_res|>{result}`.
pub fn format_tool_res(result: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + result.len());
    out.push(TOOL_RES_BYTE);
    out.extend_from_slice(result.as_bytes());
    out
}

/// Format an agentic tool interaction (`[<|bos|>][<|think|>...]<|tool_call|>...<|tool_res|>...[<|eos|>]`).
pub fn format_tool_interaction(
    tool_call: &str,
    tool_result: &str,
    think: Option<&str>,
    add_bos_eos: bool,
) -> Vec<u8> {
    let mut cap = tool_call.len() + tool_result.len() + 4;
    if let Some(t) = think {
        cap += t.len() + 1;
    }
    let mut out = Vec::with_capacity(cap);
    if add_bos_eos {
        out.push(BOS_BYTE);
    }
    if let Some(t) = think {
        out.push(THINK_BYTE);
        out.extend_from_slice(t.as_bytes());
    }
    out.push(TOOL_CALL_BYTE);
    out.extend_from_slice(tool_call.as_bytes());
    out.push(TOOL_RES_BYTE);
    out.extend_from_slice(tool_result.as_bytes());
    if add_bos_eos {
        out.push(EOS_BYTE);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_table_matches_design_spec_exactly() {
        let expected: [(u8, &str, ControlByte); 13] = [
            (0xF5, "<|bos|>", ControlByte::Bos),
            (0xF6, "<|eos|>", ControlByte::Eos),
            (0xF7, "<|pad|>", ControlByte::Pad),
            (0xF8, "<|file|>", ControlByte::File),
            (0xF9, "<|fim_pre|>", ControlByte::FimPre),
            (0xFA, "<|fim_mid|>", ControlByte::FimMid),
            (0xFB, "<|fim_suf|>", ControlByte::FimSuf),
            (0xFC, "<|diff_old|>", ControlByte::DiffOld),
            (0xFD, "<|diff_new|>", ControlByte::DiffNew),
            (0xFE, "<|diag|>", ControlByte::Diag),
            (0xFF, "<|think|>", ControlByte::Think),
            (0xC0, "<|tool_call|>", ControlByte::ToolCall),
            (0xC1, "<|tool_res|>", ControlByte::ToolRes),
        ];

        assert_eq!(VOCAB_SIZE, 256);
        assert_eq!(ALL_CONTROL_BYTES.len(), 13);

        for (byte, tag, variant) in expected {
            assert_eq!(variant.as_u8(), byte);
            assert_eq!(ControlByte::from_u8(byte), Some(variant));
            assert_eq!(variant.token_str(), tag);
            assert_eq!(ControlByte::from_token_str(tag), Some(variant));
            assert!(is_control_byte(byte));
        }

        let control_count = (0u8..=255).filter(|&b| is_control_byte(b)).count();
        assert_eq!(control_count, 13);
        for b in 0u8..=255 {
            assert_eq!(is_control_byte(b), ControlByte::from_u8(b).is_some());
        }
    }

    #[test]
    fn valid_utf8_never_collides_with_control_bytes() {
        let samples = [
            r#"fn main() -> Result<(), Box<dyn std::error::Error>> { println!("こんにちは世界🦀"); Ok(()) }"#,
            "export type DeepReadonly<T> = { readonly [K in keyof T]: DeepReadonly<T[K]> }; // 型安全チェック",
            "日本語・漢字・カタカナ・ひらがな・全角記号！？〜・絵文字🚀🔥🧪",
        ];

        for text in samples {
            let encoded = encode_text(text);
            assert!(
                !encoded.iter().any(|&b| is_control_byte(b)),
                "collision found in sample: {text}"
            );
            assert_eq!(decode_bytes(&encoded, true, true), text);
        }

        // Exhaustively verify EVERY Unicode scalar value (U+0000..=U+10FFFF) never emits a control byte.
        let mut buf = [0u8; 4];
        for cp in 0u32..=0x10_FFFF {
            if let Some(ch) = char::from_u32(cp) {
                let bytes = ch.encode_utf8(&mut buf).as_bytes();
                for &b in bytes {
                    assert!(
                        !is_control_byte(b),
                        "UTF-8 encoding of U+{cp:04X} produced control byte 0x{b:02X}"
                    );
                }
            }
        }
    }

    #[test]
    fn encode_decode_roundtrip_and_pad_stripping() {
        let tagged = "<|bos|><|file|>src/lib.rs\n// テスト\npub fn add(a: i32, b: i32) -> i32 { a + b }\n<|think|>check overflow<|tool_call|>cargo test<|tool_res|>ok<|eos|>";
        let raw = encode_with_tokens(tagged);
        assert_eq!(raw.first().copied(), Some(BOS_BYTE));
        assert_eq!(raw.last().copied(), Some(EOS_BYTE));
        assert_eq!(decode_bytes(&raw, true, true), tagged);

        let stripped = decode_bytes(&raw, false, true);
        assert!(!stripped.contains("<|bos|>"));
        assert!(stripped.contains("pub fn add"));
        assert!(stripped.contains("テスト"));

        let mut padded = raw.clone();
        padded.push(PAD_BYTE);
        padded.push(PAD_BYTE);
        assert_eq!(decode_bytes(&padded, true, true), tagged);
        assert!(decode_bytes(&padded, true, false).ends_with("<|pad|><|pad|>"));

        // Unknown <|unknown|> tag is preserved literally.
        let literal = "x <|not_a_token|> y";
        assert_eq!(
            decode_bytes(&encode_with_tokens(literal), true, true),
            literal
        );
    }

    #[test]
    fn formatters_produce_expected_protocol_bytes() {
        let file_b = format_file_block("src/lib.rs", "pub fn hi() {}\n");
        assert_eq!(file_b[0], FILE_BYTE);
        assert_eq!(
            decode_bytes(&file_b, true, true),
            "<|file|>src/lib.rs\npub fn hi() {}\n"
        );

        let fim_b = format_fim("fn a() {\n", "\n}\n", "    42", true);
        assert_eq!(fim_b[0], BOS_BYTE);
        assert_eq!(*fim_b.last().unwrap(), EOS_BYTE);
        assert_eq!(
            decode_bytes(&fim_b, true, true),
            "<|bos|><|fim_pre|>fn a() {\n<|fim_suf|>\n}\n<|fim_mid|>    42<|eos|>"
        );

        let diff_b = format_diff(
            "let x = a + b;",
            "let x = a.checked_add(b)?;",
            Some("src/math.rs"),
            Some("warning: overflow\n"),
            true,
        );
        assert_eq!(
            decode_bytes(&diff_b, true, true),
            "<|bos|><|file|>src/math.rs\n<|diag|>warning: overflow\n<|diff_old|>let x = a + b;<|diff_new|>let x = a.checked_add(b)?;<|eos|>"
        );

        let diag_b = format_diag("clippy", "src/lib.rs:1:1: warning: unused");
        assert_eq!(
            decode_bytes(&diag_b, true, true),
            "<|diag|>[clippy]\nsrc/lib.rs:1:1: warning: unused"
        );
        let diag_no_tool = format_diag("", "plain diag");
        assert_eq!(
            decode_bytes(&diag_no_tool, true, true),
            "<|diag|>plain diag"
        );

        let tc = format_tool_call("cargo check");
        assert_eq!(tc[0], TOOL_CALL_BYTE);
        assert_eq!(decode_bytes(&tc, true, true), "<|tool_call|>cargo check");

        let tr = format_tool_res("Finished dev");
        assert_eq!(tr[0], TOOL_RES_BYTE);
        assert_eq!(decode_bytes(&tr, true, true), "<|tool_res|>Finished dev");

        let inter = format_tool_interaction("rg foo", "src/lib.rs:10", Some("Locate foo"), false);
        assert_eq!(
            decode_bytes(&inter, true, true),
            "<|think|>Locate foo<|tool_call|>rg foo<|tool_res|>src/lib.rs:10"
        );
    }
}
