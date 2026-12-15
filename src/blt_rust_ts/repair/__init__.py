"""Phase 2 code-repair synthesis, anti-cheat verification, and RLVR reward utilities."""

from blt_rust_ts.repair.hunk import (
    HunkApplyResult,
    HunkEdit,
    apply_hunk_patch,
    extract_minimal_hunk_patch,
    format_numbered_source,
    parse_hunk_patch,
)
from blt_rust_ts.repair.protocol import (
    RepairFormat,
    RepairTask,
    extract_repair_completion,
    format_repair_prompt,
    format_repair_sample,
    load_repair_tasks,
    save_repair_tasks,
)
from blt_rust_ts.repair.verifier import (
    CheatReport,
    RepairVerification,
    compute_minimal_diff_score,
    detect_cheats,
    find_tsc_command,
    verify_hunk_repair_candidate,
    verify_repair_batch,
    verify_repair_candidate,
)

__all__ = [
    "CheatReport",
    "HunkApplyResult",
    "HunkEdit",
    "RepairFormat",
    "RepairTask",
    "RepairVerification",
    "apply_hunk_patch",
    "compute_minimal_diff_score",
    "detect_cheats",
    "extract_minimal_hunk_patch",
    "extract_repair_completion",
    "find_tsc_command",
    "format_numbered_source",
    "format_repair_prompt",
    "format_repair_sample",
    "load_repair_tasks",
    "parse_hunk_patch",
    "save_repair_tasks",
    "verify_hunk_repair_candidate",
    "verify_repair_batch",
    "verify_repair_candidate",
]
