"""UTF-8 control-byte protocol and schema for Phase 2 code-repair tasks.

Canonical sequence format:
    <|bos|><|file|><path>\n<|diff_old|><buggy_code><|diag|><compiler_diag><|diff_new|><fixed_code><|eos|>
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Literal, Sequence

from blt_rust_ts.bytes import (
    DIFF_NEW_BYTE,
    EOS_BYTE,
    ControlByte,
    decode_bytes,
    encode_segments,
)
from blt_rust_ts.repair.hunk import (
    extract_minimal_hunk_patch,
    format_numbered_source,
)

RepairFormat = Literal["full", "hunk"]
Turn2Case = Literal["compile_fail", "apply_fail", "cheat_rejected"]
DEFAULT_TURN2_MAX_PROMPT_BYTES: int = 880
_MIN_TURN2_DIAG_BUDGET: int = 64


@dataclasses.dataclass(frozen=True)
class Turn2PromptSpec:
    """Structured Turn-2 `<|diag|>` diagnostic feedback prompt specification."""

    case: Turn2Case
    file_path: str
    base_code: str
    turn2_diag: str
    prompt_bytes: bytes
    fell_back_to_original: bool = False


@dataclasses.dataclass(frozen=True)
class RepairTask:
    """Single deterministic Rust or TypeScript code-repair example."""

    task_id: str
    split: str  # "train" | "eval"
    language: str  # "rust" | "typescript"
    cluster_id: str
    file_path: str
    bug_category: str
    buggy_code: str
    fixed_code: str
    compiler_diag: str
    required_declarations: tuple[str, ...] = ()
    test_snippet: str = ""
    require_zero_warnings: bool = False
    buggy_error_count: int = 1
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def prompt_bytes(self, *, repair_format: RepairFormat = "full") -> bytes:
        return format_repair_prompt(
            self.file_path,
            self.buggy_code,
            self.compiler_diag,
            repair_format=repair_format,
        )

    def sample_bytes(
        self,
        *,
        add_bos_eos: bool = True,
        repair_format: RepairFormat = "full",
    ) -> bytes:
        return format_repair_sample(
            self.file_path,
            self.buggy_code,
            self.compiler_diag,
            self.fixed_code,
            add_bos_eos=add_bos_eos,
            repair_format=repair_format,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "split": self.split,
            "language": self.language,
            "cluster_id": self.cluster_id,
            "file_path": self.file_path,
            "bug_category": self.bug_category,
            "buggy_code": self.buggy_code,
            "fixed_code": self.fixed_code,
            "compiler_diag": self.compiler_diag,
            "required_declarations": list(self.required_declarations),
            "test_snippet": self.test_snippet,
            "require_zero_warnings": bool(self.require_zero_warnings),
            "buggy_error_count": int(self.buggy_error_count),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RepairTask:
        return cls(
            task_id=str(data["task_id"]),
            split=str(data["split"]),
            language=str(data["language"]),
            cluster_id=str(data["cluster_id"]),
            file_path=str(data["file_path"]),
            bug_category=str(data["bug_category"]),
            buggy_code=str(data["buggy_code"]),
            fixed_code=str(data["fixed_code"]),
            compiler_diag=str(data["compiler_diag"]),
            required_declarations=tuple(str(x) for x in data.get("required_declarations", ())),
            test_snippet=str(data.get("test_snippet", "")),
            require_zero_warnings=bool(data.get("require_zero_warnings", False)),
            buggy_error_count=int(data.get("buggy_error_count", 1)),
            metadata=dict(data.get("metadata", {})),
        )


def format_repair_prompt(
    file_path: str,
    buggy_code: str,
    compiler_diag: str,
    *,
    add_bos: bool = True,
    repair_format: RepairFormat = "full",
) -> bytes:
    """Format the repair prompt ending right after `<|diff_new|>`.

    - `repair_format="full"`: raw `buggy_code` inside `<|diff_old|>`.
    - `repair_format="hunk"`: 1-based line-numbered source (`01| ...`) inside `<|diff_old|>`.
    """
    if repair_format == "hunk":
        old_payload = format_numbered_source(buggy_code)
    elif repair_format == "full":
        old_payload = buggy_code
    else:
        raise ValueError(f"Unsupported repair_format: {repair_format!r}")

    parts: list[str | ControlByte] = []
    if add_bos:
        parts.append(ControlByte.BOS)
    parts.extend(
        [
            ControlByte.FILE,
            f"{file_path}\n",
            ControlByte.DIFF_OLD,
            old_payload,
            ControlByte.DIAG,
            compiler_diag,
            ControlByte.DIFF_NEW,
        ]
    )
    return encode_segments(parts)


def format_repair_sample(
    file_path: str,
    buggy_code: str,
    compiler_diag: str,
    fixed_code: str,
    *,
    add_bos_eos: bool = True,
    repair_format: RepairFormat = "full",
) -> bytes:
    """Format a complete code-repair training sequence in UTF-8 control protocol."""
    if repair_format == "hunk":
        completion_payload = extract_minimal_hunk_patch(buggy_code, fixed_code)
    elif repair_format == "full":
        completion_payload = fixed_code
    else:
        raise ValueError(f"Unsupported repair_format: {repair_format!r}")

    parts: list[str | ControlByte | bytes] = [
        format_repair_prompt(
            file_path,
            buggy_code,
            compiler_diag,
            add_bos=add_bos_eos,
            repair_format=repair_format,
        ),
        completion_payload,
    ]
    if add_bos_eos:
        parts.append(ControlByte.EOS)
    return encode_segments(parts)


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    """Truncate `text` cleanly on a UTF-8 codepoint boundary so encoded length <= `max_bytes`."""
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def _ensure_trailing_newline(text: str) -> str:
    if not text:
        return ""
    return text if text.endswith("\n") else (text + "\n")


def fit_diag_to_budget(header: str, diag_body: str, max_diag_bytes: int | None) -> str:
    """Fit `header + diag_body` inside `max_diag_bytes` without ever dropping `header` or breaking UTF-8."""
    hdr = _ensure_trailing_newline(header.strip("\r\n")) if header.strip() else ""
    body = _ensure_trailing_newline(diag_body.strip("\r\n")) if diag_body.strip() else ""
    full = hdr + body
    if max_diag_bytes is None:
        return full
    budget = max(0, int(max_diag_bytes))
    if len(full.encode("utf-8")) <= budget:
        return full

    hdr_bytes = hdr.encode("utf-8")
    if len(hdr_bytes) > budget:
        if budget >= 2:
            return _truncate_utf8_bytes(hdr.rstrip("\n"), budget - 1) + "\n"
        return _truncate_utf8_bytes(hdr, budget)

    rem = budget - len(hdr_bytes)
    if rem <= 0 or not body:
        return hdr

    kept_lines: list[str] = []
    used = 0
    lines = body.splitlines()
    for ln in lines:
        ln_bytes = len(ln.encode("utf-8")) + 1  # +1 for '\n'
        if used + ln_bytes <= rem:
            kept_lines.append(ln)
            used += ln_bytes
        else:
            break

    if kept_lines:
        return hdr + "\n".join(kept_lines) + "\n"

    # Even the first line exceeded remaining budget: cleanly truncate with ellipsis.
    first = lines[0]
    if rem >= 5:
        clipped = _truncate_utf8_bytes(first, rem - 4) + "...\n"
    elif rem >= 2:
        clipped = _truncate_utf8_bytes(first, rem - 1) + "\n"
    else:
        clipped = _truncate_utf8_bytes(first, rem)
    return hdr + clipped


def build_turn2_repair_prompt(
    file_path: str,
    original_code: str,
    original_diag: str,
    *,
    turn1_patch_applied: bool,
    turn1_patched_code: str = "",
    turn1_patch_error: str = "",
    turn1_is_cheat: bool = False,
    turn1_cheat_reasons: Sequence[str] = (),
    turn1_compile_diag: str = "",
    max_prompt_bytes: int | None = DEFAULT_TURN2_MAX_PROMPT_BYTES,
    add_bos: bool = True,
) -> Turn2PromptSpec:
    """Build a backward-compatible, zero-truncation Turn-2 `<|diag|>` feedback Hunk prompt.

    Case A (`compile_fail`): Turn 1 patch applied cleanly (non-cheat) to produce `code_v1`
        which still failed real compilation (`rustc` / `tsc --strict`). Presents numbered
        `code_v1` with `[turn2: compile_fail]` + the fresh compiler diagnostic for `code_v1`.
        If `code_v1` alone overflows the bounded window (`max_prompt_bytes`), falls back cleanly
        to Case B on `original_code` with `[apply_error: code_v1_too_long]` so control framing
        (`<|file|>`, `<|diff_old|>`, `<|diag|>`, `<|diff_new|>`) is never truncated.
    Case B (`apply_fail` / `cheat_rejected`): Turn 1 failed patch application or was rejected
        by anti-cheat. Presents numbered `original_code` with concise `[apply_error: ...]` or
        `[cheat_rejected: ...]` + the original compiler diagnostic.
    """
    fell_back = False

    if turn1_is_cheat:
        case: Turn2Case = "cheat_rejected"
        reasons_txt = ", ".join(r for r in turn1_cheat_reasons[:3] if r) or "policy_violation"
        header = f"[cheat_rejected: {reasons_txt}]"
        base_code = original_code
        raw_diag = original_diag
    elif not turn1_patch_applied:
        case = "apply_fail"
        err_txt = turn1_patch_error.strip() or "patch_apply_failed"
        header = f"[apply_error: {err_txt}]"
        base_code = original_code
        raw_diag = original_diag
    else:
        if not turn1_patched_code.strip():
            raise ValueError("turn1_patched_code must be non-empty when turn1_patch_applied=True")
        case = "compile_fail"
        header = "[turn2: compile_fail]"
        base_code = turn1_patched_code
        raw_diag = turn1_compile_diag if turn1_compile_diag.strip() else original_diag

    def _fixed_overhead(code: str) -> int:
        # <bos>? + <file> + path + \n + <diff_old> + numbered(code) + <diag> + <diff_new>
        base_ctrl = (1 if add_bos else 0) + 5
        numbered = format_numbered_source(code)
        return base_ctrl + len(file_path.encode("utf-8")) + len(numbered.encode("utf-8"))

    if max_prompt_bytes is not None:
        overhead = _fixed_overhead(base_code)
        diag_budget = int(max_prompt_bytes) - overhead
        if case == "compile_fail" and diag_budget < _MIN_TURN2_DIAG_BUDGET:
            # Oversized code_v1 would squeeze out <|diag|>; safely fall back to original code.
            fell_back = True
            case = "apply_fail"
            header = "[apply_error: code_v1_too_long]"
            base_code = original_code
            raw_diag = original_diag
            overhead = _fixed_overhead(base_code)
            diag_budget = max(0, int(max_prompt_bytes) - overhead)
        turn2_diag = fit_diag_to_budget(header, raw_diag, max(0, diag_budget))
    else:
        turn2_diag = fit_diag_to_budget(header, raw_diag, None)

    prompt_bytes = format_repair_prompt(
        file_path,
        base_code,
        turn2_diag,
        add_bos=add_bos,
        repair_format="hunk",
    )
    return Turn2PromptSpec(
        case=case,
        file_path=file_path,
        base_code=base_code,
        turn2_diag=turn2_diag,
        prompt_bytes=prompt_bytes,
        fell_back_to_original=fell_back,
    )


def format_turn2_repair_sample(
    spec: Turn2PromptSpec,
    target_code: str,
    *,
    add_bos_eos: bool = True,
) -> bytes:
    """Format a complete Turn-2 `<|diag|>` Hunk training sequence (`spec.base_code -> target_code`)."""
    completion_payload = extract_minimal_hunk_patch(spec.base_code, target_code)
    prompt = (
        spec.prompt_bytes
        if add_bos_eos
        else format_repair_prompt(
            spec.file_path,
            spec.base_code,
            spec.turn2_diag,
            add_bos=False,
            repair_format="hunk",
        )
    )
    parts: list[str | ControlByte | bytes] = [prompt, completion_payload]
    if add_bos_eos:
        parts.append(ControlByte.EOS)
    return encode_segments(parts)


def extract_repair_completion(raw_bytes: bytes) -> str:
    """Extract candidate repaired source text from generated bytes.

    If `<|diff_new|>` appears inside `raw_bytes`, takes the span after the last
    `<|diff_new|>`. Stops at the first `<|eos|>` if present, and strips control
    bytes.
    """
    data = bytes(raw_bytes)
    diff_pos = data.rfind(bytes([DIFF_NEW_BYTE]))
    if diff_pos >= 0:
        data = data[diff_pos + 1 :]
    eos_pos = data.find(bytes([EOS_BYTE]))
    if eos_pos >= 0:
        data = data[:eos_pos]
    return decode_bytes(data, keep_control_tokens=False, strip_pad=True)


def save_repair_tasks(tasks: Sequence[RepairTask], path: str | Path) -> Path:
    """Write `RepairTask` records to a UTF-8 JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for task in tasks:
            f.write(json.dumps(task.to_dict(), ensure_ascii=False) + "\n")
    return out_path


def load_repair_tasks(path: str | Path) -> list[RepairTask]:
    """Load `RepairTask` records from a UTF-8 JSONL file."""
    in_path = Path(path)
    tasks: list[RepairTask] = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(RepairTask.from_dict(json.loads(line)))
    return tasks
