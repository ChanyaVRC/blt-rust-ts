"""UTF-8 unused 13-byte control protocol (fixed vocabulary size = 256).

Per RFC 3629, valid UTF-8 byte sequences never contain the 13 bytes
`0xC0, 0xC1, 0xF5..0xFF`. We assign these 13 bytes to structural control tokens
that always force a new patch boundary in BLT-RustTS.

Byte-for-byte identical protocol constants and formatters with the Rust core
(`rust/crates/blt-bytes`), retained on the Python/JAX side for TPU model constants,
evaluation, and cross-language verification.
"""

from __future__ import annotations

import re
from enum import IntEnum
from typing import Iterable, Sequence

import numpy as np

VOCAB_SIZE: int = 256


class ControlByte(IntEnum):
    """The 13 RFC 3629 invalid UTF-8 bytes reserved for BLT-RustTS control tokens."""

    BOS = 0xF5
    EOS = 0xF6
    PAD = 0xF7
    FILE = 0xF8
    FIM_PRE = 0xF9
    FIM_MID = 0xFA
    FIM_SUF = 0xFB
    DIFF_OLD = 0xFC
    DIFF_NEW = 0xFD
    DIAG = 0xFE
    THINK = 0xFF
    TOOL_CALL = 0xC0
    TOOL_RES = 0xC1


BOS_BYTE: int = int(ControlByte.BOS)
EOS_BYTE: int = int(ControlByte.EOS)
PAD_BYTE: int = int(ControlByte.PAD)
FILE_BYTE: int = int(ControlByte.FILE)
FIM_PRE_BYTE: int = int(ControlByte.FIM_PRE)
FIM_MID_BYTE: int = int(ControlByte.FIM_MID)
FIM_SUF_BYTE: int = int(ControlByte.FIM_SUF)
DIFF_OLD_BYTE: int = int(ControlByte.DIFF_OLD)
DIFF_NEW_BYTE: int = int(ControlByte.DIFF_NEW)
DIAG_BYTE: int = int(ControlByte.DIAG)
THINK_BYTE: int = int(ControlByte.THINK)
TOOL_CALL_BYTE: int = int(ControlByte.TOOL_CALL)
TOOL_RES_BYTE: int = int(ControlByte.TOOL_RES)

TOKEN_TO_BYTE: dict[str, int] = {
    "<|bos|>": BOS_BYTE,
    "<|eos|>": EOS_BYTE,
    "<|pad|>": PAD_BYTE,
    "<|file|>": FILE_BYTE,
    "<|fim_pre|>": FIM_PRE_BYTE,
    "<|fim_mid|>": FIM_MID_BYTE,
    "<|fim_suf|>": FIM_SUF_BYTE,
    "<|diff_old|>": DIFF_OLD_BYTE,
    "<|diff_new|>": DIFF_NEW_BYTE,
    "<|diag|>": DIAG_BYTE,
    "<|think|>": THINK_BYTE,
    "<|tool_call|>": TOOL_CALL_BYTE,
    "<|tool_res|>": TOOL_RES_BYTE,
}

BYTE_TO_TOKEN: dict[int, str] = {v: k for k, v in TOKEN_TO_BYTE.items()}
CONTROL_BYTES: frozenset[int] = frozenset(BYTE_TO_TOKEN.keys())

# Fast lookup table (length 256) for vectorized control-byte checks.
_CONTROL_LUT: np.ndarray = np.zeros(VOCAB_SIZE, dtype=np.bool_)
for _b in CONTROL_BYTES:
    _CONTROL_LUT[_b] = True

_CONTROL_TOKEN_PATTERN = re.compile(
    "(" + "|".join(re.escape(tok) for tok in TOKEN_TO_BYTE.keys()) + ")"
)


def is_control_byte(byte_val: int) -> bool:
    """Return True iff `byte_val` is one of the 13 reserved control bytes."""
    return 0 <= byte_val < VOCAB_SIZE and bool(_CONTROL_LUT[byte_val])


def is_control_array(byte_ids: np.ndarray) -> np.ndarray:
    """Vectorized boolean mask for control bytes over a NumPy integer array."""
    arr = np.asarray(byte_ids, dtype=np.int32)
    in_range = (arr >= 0) & (arr < VOCAB_SIZE)
    safe = np.where(in_range, arr, 0)
    return in_range & _CONTROL_LUT[safe]


def encode_text(text: str) -> bytes:
    """Encode a Unicode string as strict UTF-8 bytes.

    Valid UTF-8 bytes are mathematically guaranteed never to collide with
    `CONTROL_BYTES` (`0xC0, 0xC1, 0xF5..0xFF`).
    """
    return text.encode("utf-8", errors="strict")


def encode_segments(parts: Iterable[str | int | ControlByte | bytes]) -> bytes:
    """Encode a sequence of UTF-8 text chunks, raw bytes, and control bytes."""
    out = bytearray()
    for part in parts:
        if isinstance(part, ControlByte):
            out.append(int(part))
        elif isinstance(part, int):
            if not 0 <= part < VOCAB_SIZE:
                raise ValueError(f"Byte value out of range [0, 255]: {part}")
            out.append(part)
        elif isinstance(part, str):
            out.extend(encode_text(part))
        elif isinstance(part, (bytes, bytearray)):
            out.extend(part)
        else:
            raise TypeError(f"Unsupported segment type: {type(part)!r}")
    return bytes(out)


def encode_with_tokens(text: str) -> bytes:
    """Encode text containing literal `<|...|>` control tags into protocol bytes."""
    out = bytearray()
    for chunk in _CONTROL_TOKEN_PATTERN.split(text):
        if not chunk:
            continue
        if chunk in TOKEN_TO_BYTE:
            out.append(TOKEN_TO_BYTE[chunk])
        else:
            out.extend(encode_text(chunk))
    return bytes(out)


def to_byte_array(data: bytes | bytearray | Sequence[int] | np.ndarray) -> np.ndarray:
    """Convert raw bytes or integer sequence to a 1D `uint8` NumPy array."""
    if isinstance(data, (bytes, bytearray)):
        return np.frombuffer(data, dtype=np.uint8).copy()
    arr = np.asarray(data)
    if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= VOCAB_SIZE):
        raise ValueError("Byte values must be in [0, 255]")
    return arr.astype(np.uint8, copy=False)


def decode_bytes(
    data: bytes | bytearray | Sequence[int] | np.ndarray,
    *,
    keep_control_tokens: bool = True,
    strip_pad: bool = True,
    errors: str = "replace",
) -> str:
    """Decode protocol bytes back to a string.

    Args:
        data: Byte sequence or integer array of values in `[0, 255]`.
        keep_control_tokens: If True, render control bytes as `<|...|>` tags.
            If False, omit control bytes from the returned string.
        strip_pad: If True, omit `<|pad|>` (`0xF7`) bytes even when
            `keep_control_tokens=True`.
        errors: UTF-8 error handling mode for non-control spans.
    """
    raw = bytes(to_byte_array(data).tolist()) if not isinstance(data, (bytes, bytearray)) else bytes(data)
    pieces: list[str] = []
    buf = bytearray()

    for b in raw:
        if b in CONTROL_BYTES:
            if buf:
                pieces.append(buf.decode("utf-8", errors=errors))
                buf.clear()
            if b == PAD_BYTE and strip_pad:
                continue
            if keep_control_tokens:
                pieces.append(BYTE_TO_TOKEN[b])
        else:
            buf.append(b)

    if buf:
        pieces.append(buf.decode("utf-8", errors=errors))
    return "".join(pieces)


def format_file(path: str, content: str) -> bytes:
    """Format a file declaration block: `<|file|>{path}\\n{content}`."""
    return encode_segments([ControlByte.FILE, f"{path}\n", content])


def format_fim(
    prefix: str,
    suffix: str,
    middle: str,
    *,
    add_bos_eos: bool = True,
) -> bytes:
    """Format a Fill-in-the-Middle (PSM) sample using control bytes."""
    parts: list[str | ControlByte] = []
    if add_bos_eos:
        parts.append(ControlByte.BOS)
    parts.extend(
        [
            ControlByte.FIM_PRE,
            prefix,
            ControlByte.FIM_SUF,
            suffix,
            ControlByte.FIM_MID,
            middle,
        ]
    )
    if add_bos_eos:
        parts.append(ControlByte.EOS)
    return encode_segments(parts)


def format_diag(tool_name: str, message: str) -> bytes:
    """Format a compiler/linter/test diagnostic block: `<|diag|>[tool]\\n{message}`."""
    header = f"[{tool_name}]\n" if tool_name else ""
    return encode_segments([ControlByte.DIAG, header, message])


def format_diff(
    old_code: str,
    new_code: str,
    *,
    file_path: str | None = None,
    diag: str | None = None,
    add_bos_eos: bool = True,
) -> bytes:
    """Format a code-improvement diff block with optional file path and diagnostics."""
    parts: list[str | ControlByte] = []
    if add_bos_eos:
        parts.append(ControlByte.BOS)
    if file_path is not None:
        parts.extend([ControlByte.FILE, f"{file_path}\n"])
    if diag is not None:
        parts.extend([ControlByte.DIAG, diag])
    parts.extend([ControlByte.DIFF_OLD, old_code, ControlByte.DIFF_NEW, new_code])
    if add_bos_eos:
        parts.append(ControlByte.EOS)
    return encode_segments(parts)


def format_tool_interaction(
    tool_call: str,
    tool_result: str,
    *,
    think: str | None = None,
    add_bos_eos: bool = False,
) -> bytes:
    """Format an agentic tool-use step (`<|think|>`, `<|tool_call|>`, `<|tool_res|>`)."""
    parts: list[str | ControlByte] = []
    if add_bos_eos:
        parts.append(ControlByte.BOS)
    if think is not None:
        parts.extend([ControlByte.THINK, think])
    parts.extend([ControlByte.TOOL_CALL, tool_call, ControlByte.TOOL_RES, tool_result])
    if add_bos_eos:
        parts.append(ControlByte.EOS)
    return encode_segments(parts)
