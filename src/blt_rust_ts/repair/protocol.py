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
