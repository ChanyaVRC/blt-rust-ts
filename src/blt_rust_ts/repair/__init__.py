"""Phase 2 code-repair synthesis, anti-cheat verification, and RLVR reward utilities."""

from blt_rust_ts.repair.protocol import (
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
    verify_repair_batch,
    verify_repair_candidate,
)

__all__ = [
    "CheatReport",
    "RepairTask",
    "RepairVerification",
    "compute_minimal_diff_score",
    "detect_cheats",
    "extract_repair_completion",
    "find_tsc_command",
    "format_repair_prompt",
    "format_repair_sample",
    "load_repair_tasks",
    "save_repair_tasks",
    "verify_repair_batch",
    "verify_repair_candidate",
]
