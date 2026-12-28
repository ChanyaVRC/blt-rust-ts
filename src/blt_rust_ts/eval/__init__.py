"""Evaluation harnesses for BLT-RustTS (BPB and Rust/TS compiler/test verifier)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from blt_rust_ts.eval.verifier import (
    CommandResult,
    Diagnostic,
    VerificationReport,
    parse_rust_diagnostics,
    parse_ts_diagnostics,
    verify_rust_project,
    verify_ts_project,
)

if TYPE_CHECKING:
    from blt_rust_ts.eval.bpb import BPBReport, evaluate_bpb

__all__ = [
    "BPBReport",
    "CommandResult",
    "Diagnostic",
    "VerificationReport",
    "evaluate_bpb",
    "parse_rust_diagnostics",
    "parse_ts_diagnostics",
    "verify_rust_project",
    "verify_ts_project",
]


def __getattr__(name: str) -> Any:
    if name in ("BPBReport", "evaluate_bpb"):
        from blt_rust_ts.eval import bpb

        return getattr(bpb, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
