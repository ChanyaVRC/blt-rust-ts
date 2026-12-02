"""Rust (`rustc`/`cargo clippy`/`cargo test`) & TypeScript (`tsc`/`oxlint`/`vitest`) verifier.

Python compatibility wrapper mirroring the Rust RLVR verification harness
(`rust/crates/blt-verifier` / `blt-rust-ts verify`). Extracts structured diagnostics
and formats them into `<|diag|>` UTF-8 control-protocol blocks for Phase 2
compiler-repair synthesis and Phase 4 deterministic RLVR rewards.
External command execution is injectable via `runner` for deterministic unit testing.
"""

from __future__ import annotations

import dataclasses
import re
import subprocess
from pathlib import Path
from typing import Callable, Sequence

from blt_rust_ts.bytes import format_diag


@dataclasses.dataclass(frozen=True)
class CommandResult:
    """Result of executing a single verification command."""

    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


CommandRunner = Callable[[Sequence[str], Path | None, float], CommandResult]


def default_command_runner(
    cmd: Sequence[str],
    cwd: Path | None = None,
    timeout: float = 120.0,
) -> CommandResult:
    """Execute a subprocess command and capture stdout/stderr without raising on failure."""
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return CommandResult(
            command=tuple(cmd),
            returncode=int(proc.returncode),
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    except FileNotFoundError as exc:
        return CommandResult(
            command=tuple(cmd),
            returncode=127,
            stdout="",
            stderr=str(exc),
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(
            command=tuple(cmd),
            returncode=124,
            stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
            stderr=f"Command timed out after {timeout}s",
        )


@dataclasses.dataclass(frozen=True)
class Diagnostic:
    """Single normalized compiler, linter, or test diagnostic."""

    tool: str
    severity: str  # "error" | "warning" | "info"
    file: str
    line: int | None
    column: int | None
    code: str | None
    message: str

    def format_line(self) -> str:
        loc = self.file
        if self.line is not None:
            loc += f":{self.line}"
            if self.column is not None:
                loc += f":{self.column}"
        code_part = f"[{self.code}] " if self.code else ""
        prefix = f"{loc}: " if loc else ""
        return f"{prefix}{self.severity}: {code_part}{self.message}"


@dataclasses.dataclass
class VerificationReport:
    """Aggregated outcome from one or more language verification tools."""

    language: str
    passed: bool
    results: list[CommandResult]
    diagnostics: list[Diagnostic]

    @property
    def error_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == "warning")

    def to_diag_text(self) -> str:
        if not self.diagnostics:
            return "OK (0 errors, 0 warnings)\n"
        return "\n".join(d.format_line() for d in self.diagnostics) + "\n"

    def to_diag_bytes(self) -> bytes:
        """Encode diagnostics as a `<|diag|>` control-protocol byte block."""
        return format_diag(self.language, self.to_diag_text())


# Regexes for compact/short tool outputs
_RUST_SHORT_RE = re.compile(
    r"^(?P<file>[^:\s][^:]*):(?P<line>\d+):(?P<col>\d+):\s*"
    r"(?P<sev>error|warning)(?:\[(?P<code>[^\]]+)\])?:\s*(?P<msg>.+)$"
)
_RUST_TEST_FAIL_RE = re.compile(r"^test\s+(?P<name>\S+)\s+\.\.\.\s+FAILED$")
_TSC_RE = re.compile(
    r"^(?P<file>[^(]+)\((?P<line>\d+),(?P<col>\d+)\):\s*"
    r"(?P<sev>error|warning)\s+(?P<code>TS\d+):\s*(?P<msg>.+)$"
)
_OXLINT_RE = re.compile(
    r"^(?P<file>[^:\s][^:]*):(?P<line>\d+):(?P<col>\d+):\s*"
    r"(?P<sev>error|warning)\s*(?:\[(?P<code>[^\]]+)\])?:?\s*(?P<msg>.+)$"
)
_VITEST_FAIL_RE = re.compile(r"^\s*FAIL\s+(?P<file>\S+)(?:\s+>\s+(?P<msg>.+))?$")


def parse_rust_diagnostics(tool: str, text: str) -> list[Diagnostic]:
    """Parse `rustc`, `cargo clippy --message-format=short`, or `cargo test` output."""
    diags: list[Diagnostic] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _RUST_SHORT_RE.match(line)
        if m:
            diags.append(
                Diagnostic(
                    tool=tool,
                    severity=m.group("sev"),
                    file=m.group("file"),
                    line=int(m.group("line")),
                    column=int(m.group("col")),
                    code=m.group("code"),
                    message=m.group("msg").strip(),
                )
            )
            continue
        m_test = _RUST_TEST_FAIL_RE.match(line)
        if m_test:
            diags.append(
                Diagnostic(
                    tool=tool,
                    severity="error",
                    file="",
                    line=None,
                    column=None,
                    code="test_failed",
                    message=f"test {m_test.group('name')} FAILED",
                )
            )
    return diags


def parse_ts_diagnostics(tool: str, text: str) -> list[Diagnostic]:
    """Parse `tsc --noEmit`, `oxlint`, or `vitest` output."""
    diags: list[Diagnostic] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_tsc = _TSC_RE.match(line)
        if m_tsc:
            diags.append(
                Diagnostic(
                    tool=tool,
                    severity=m_tsc.group("sev"),
                    file=m_tsc.group("file").strip(),
                    line=int(m_tsc.group("line")),
                    column=int(m_tsc.group("col")),
                    code=m_tsc.group("code"),
                    message=m_tsc.group("msg").strip(),
                )
            )
            continue
        m_ox = _OXLINT_RE.match(line)
        if m_ox:
            diags.append(
                Diagnostic(
                    tool=tool,
                    severity=m_ox.group("sev"),
                    file=m_ox.group("file"),
                    line=int(m_ox.group("line")),
                    column=int(m_ox.group("col")),
                    code=m_ox.group("code"),
                    message=m_ox.group("msg").strip(),
                )
            )
            continue
        m_vitest = _VITEST_FAIL_RE.match(line)
        if m_vitest:
            diags.append(
                Diagnostic(
                    tool=tool,
                    severity="error",
                    file=m_vitest.group("file"),
                    line=None,
                    column=None,
                    code="vitest_failed",
                    message=(m_vitest.group("msg") or "test suite failed").strip(),
                )
            )
    return diags


def verify_rust_project(
    project_dir: str | Path,
    *,
    run_clippy: bool = True,
    run_tests: bool = True,
    single_file: str | None = None,
    runner: CommandRunner = default_command_runner,
    timeout: float = 120.0,
) -> VerificationReport:
    """Run Rust verification (`rustc` or `cargo clippy` + `cargo test`) and parse `<|diag|>`."""
    cwd = Path(project_dir)
    commands: list[tuple[str, list[str]]] = []
    if single_file is not None:
        commands.append(
            ("rustc", ["rustc", "--error-format=short", "--crate-type=lib", single_file])
        )
    else:
        if run_clippy:
            commands.append(
                (
                    "cargo-clippy",
                    [
                        "cargo",
                        "clippy",
                        "--all-targets",
                        "--message-format=short",
                        "--",
                        "-D",
                        "warnings",
                    ],
                )
            )
        if run_tests:
            commands.append(("cargo-test", ["cargo", "test", "--no-fail-fast"]))

    results: list[CommandResult] = []
    diagnostics: list[Diagnostic] = []
    all_passed = True

    for tool, cmd in commands:
        res = runner(cmd, cwd, timeout)
        results.append(res)
        combined = f"{res.stdout}\n{res.stderr}"
        parsed = parse_rust_diagnostics(tool, combined)
        if res.returncode != 0 and not parsed:
            parsed.append(
                Diagnostic(
                    tool=tool,
                    severity="error",
                    file="",
                    line=None,
                    column=None,
                    code=f"exit_{res.returncode}",
                    message=(res.stderr or res.stdout or "command failed").strip().splitlines()[0],
                )
            )
        diagnostics.extend(parsed)
        if res.returncode != 0:
            all_passed = False

    return VerificationReport(
        language="rust",
        passed=all_passed,
        results=results,
        diagnostics=diagnostics,
    )


def verify_ts_project(
    project_dir: str | Path,
    *,
    run_tsc: bool = True,
    run_oxlint: bool = True,
    run_vitest: bool = True,
    runner: CommandRunner = default_command_runner,
    timeout: float = 120.0,
) -> VerificationReport:
    """Run TypeScript verification (`tsc`, `oxlint`, `vitest`) and parse `<|diag|>`."""
    cwd = Path(project_dir)
    commands: list[tuple[str, list[str]]] = []
    if run_tsc:
        commands.append(("tsc", ["npx", "tsc", "--noEmit", "--pretty", "false"]))
    if run_oxlint:
        commands.append(("oxlint", ["npx", "oxlint", "--format", "unix"]))
    if run_vitest:
        commands.append(("vitest", ["npx", "vitest", "run", "--reporter=basic"]))

    results: list[CommandResult] = []
    diagnostics: list[Diagnostic] = []
    all_passed = True

    for tool, cmd in commands:
        res = runner(cmd, cwd, timeout)
        results.append(res)
        combined = f"{res.stdout}\n{res.stderr}"
        parsed = parse_ts_diagnostics(tool, combined)
        if res.returncode != 0 and not parsed:
            parsed.append(
                Diagnostic(
                    tool=tool,
                    severity="error",
                    file="",
                    line=None,
                    column=None,
                    code=f"exit_{res.returncode}",
                    message=(res.stderr or res.stdout or "command failed").strip().splitlines()[0],
                )
            )
        diagnostics.extend(parsed)
        if res.returncode != 0:
            all_passed = False

    return VerificationReport(
        language="typescript",
        passed=all_passed,
        results=results,
        diagnostics=diagnostics,
    )
