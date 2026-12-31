"""Local single-file automatic code repair engine with presets and Best-of-K reranking.

Combines:
- Preset & custom `.npz` weight resolution (`rft-r2`, `surgery`, `ortho`, 30M entropy patcher)
- Real compiler diagnostics (`rustc --edition=2021`, `tsc --noEmit --strict`, or `--check-cmd`)
- Compact static-shape `BatchedByteGenerator` local Hunk Diff generation
- Best-of-K Verifier-Rerank (anti-cheat + real compiler re-check + minimal-diff ranking)
- Safe dry-run preview (default) and atomic file apply with optional `.bak` backup
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import difflib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from blt_rust_ts.eval.verifier import (
    CommandResult,
    CommandRunner,
    Diagnostic,
    default_command_runner,
    parse_rust_diagnostics,
    parse_ts_diagnostics,
)
from blt_rust_ts.repair.api_guard import (
    DEFAULT_API_GUARD_MODE,
    ApiGuardMode,
    assess_quality,
    candidate_temperature,
    check_public_api_preserved,
    compute_rerank_score,
    format_api_guard_feedback,
    format_quality_guard_feedback,
    is_clean_pass,
    quality_tier,
)
from blt_rust_ts.repair.hunk import DEFAULT_SPAN_SNAP_MODE, SpanSnapMode, apply_hunk_patch
from blt_rust_ts.repair.noop_ban import DEFAULT_NOOP_BAN_MODE, NoopBanMode
from blt_rust_ts.repair.protocol import (
    build_turn2_guard_prompt,
    build_turn2_repair_prompt,
    extract_repair_completion,
    format_repair_prompt,
)
from blt_rust_ts.repair.verifier import (
    _default_temp_base,
    _format_normalized_diagnostics,
    _normalize_diag_paths,
    compile_single_snippet,
    compute_minimal_diff_score,
    detect_cheats,
)

DEFAULT_DATA_ROOT = Path("F:/source/blt-rust-ts/data")
DEFAULT_JAX_CACHE_WIN = Path("F:/cache/blt-rust-ts/jax-cache")
DEFAULT_JAX_CACHE_WSL = Path("/mnt/f/cache/blt-rust-ts/jax-cache")
DEFAULT_WSL_DISTRO = "Ubuntu"
DEFAULT_WSL_PYTHON = "/mnt/f/cache/blt-rust-ts/wsl-gpu-venv/bin/python"
WSL_WORKER_JSON_PREFIX = "BLT_WSL_WORKER_JSON:"
DEFAULT_ENTROPY_REL_PATH = "phase0/entropy_30m_weights.npz"
DEFAULT_CONFIG_REL_PATH = "configs/main_500m.yaml"
DEFAULT_ENTROPY_CONFIG_REL_PATH = "configs/entropy_30m.yaml"
_SEQ_LEN_BUCKETS: tuple[int, ...] = (
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
)

MODEL_PRESETS: dict[str, dict[str, str]] = {
    "phase10": {
        "rel_path": "phase10_idiomatic_api_rerank/blt_500m_phase10_idiomatic_weights.npz",
        "description": "Phase 10 Idiomatic Body-Repair + Public API Preservation [default] (128-task local q8 2T 59.4% Adaptive k=4 / 54.7% k=1, best Comp BPB 0.2105/0.2209, 10x idiomatic_val 31.2%, 0-cheat)",
    },
    "phase7b": {
        "rel_path": "phase7b_500m_caseb_onpolicy_t2/blt_500m_phase7b_onpolicy_t2_weights.npz",
        "description": "Phase 7B KL-SFT Case B + TS-Balanced On-Policy Turn-2 (128-task local q8 2T 57.8% Adaptive k=4 / 53.9% k=1, Comp BPB 0.2371/0.2354, 0-cheat)",
    },
    "phase9": {
        "rel_path": "phase9_500m_dpo_multiline/blt_500m_phase9_dpo_multiline_weights.npz",
        "description": "Phase 9 Multiline SFT + RPO-style DPO+NLL+KL (best Comp BPB 0.2289/0.2092, Existing64 pass@4 57.8%, -20% T1 noop_span, 128-task 2T 52.3% strict / 53.1% uoff, 0-cheat)",
    },
    "rft-r2": {
        "rel_path": "phase4_500m_rft/blt_500m_phase4_rft_weights.npz",
        "description": "Phase 4 RFT Round 2 (Existing64 1T 48.4% / 2T 51.6%, Hard64 1T 40.6% / 2T 51.6%, 0-cheat)",
    },
    "surgery": {
        "rel_path": "phase4b_500m_surgery/blt_500m_phase4b_ta_r2_p3c_rloo_weights.npz",
        "description": "Phase 4B Surgery ta_r2_p3c_rloo (Existing64 2T 50.0%, Hard64 1T 42.2% / 2T 48.4%, 0-cheat)",
    },
    "ortho": {
        "rel_path": "phase4b_500m_surgery/blt_500m_phase4b_ortho_r2_r1_p3c_rloo_weights.npz",
        "description": "Phase 4B Ortho Surgery (highest apply@1 79.7%, best Val BPB, 0-cheat)",
    },
    "phase7": {
        "rel_path": "phase7_500m_diag_rft3/blt_500m_phase7_diag_rft3_weights.npz",
        "description": "Phase 7 RFT3 + 2-Turn <|diag|> SFT (Comp BPB 0.2434/0.2151, Existing64 1T 50.0% / 2T 51.6%, Hard64 2T 45.3%, 0-cheat)",
    },
}

_RUST_DECL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(fn|struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)
_TS_DECL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(function|class|interface|type)\s+([A-Za-z_$][A-Za-z0-9_$]*)",
    re.MULTILINE,
)


@dataclasses.dataclass(frozen=True)
class ResolvedModelPaths:
    """Resolved model config and `.npz` weight paths."""

    preset: str
    weights_path: Path
    entropy_weights_path: Path | None
    config_path: Path
    entropy_config_path: Path


@dataclasses.dataclass(frozen=True)
class GeneratedCandidate:
    """Raw Hunk Diff candidate produced by a generator."""

    index: int
    temperature: float
    seed: int
    patch_text: str
    stopped_on_eos: bool
    num_generated_bytes: int


@dataclasses.dataclass(frozen=True)
class CandidateResult:
    """Verification outcome for a single candidate Hunk patch."""

    index: int
    temperature: float
    seed: int
    patch_text: str
    stopped_on_eos: bool
    num_generated_bytes: int
    patch_applied: bool
    patch_error: str
    compile_ok: bool
    is_cheat: bool
    cheat_reasons: tuple[str, ...]
    passed: bool
    minimal_diff_score: float
    similarity_to_buggy: float
    error_count: int
    warning_count: int
    normalized_diag: str
    patched_code: str
    turn: int = 1
    api_preserved: bool = True
    api_violations: tuple[str, ...] = ()
    has_unnatural_stub: bool = False
    stub_reasons: tuple[str, ...] = ()
    idiomatic_bonus: float = 0.0
    mean_logprob: float = 0.0
    quality_tier: int = 0
    rerank_score: float = 0.0
    span_snap_resolutions: int = 0


@dataclasses.dataclass(frozen=True)
class TimingStats:
    """Measured wall-clock timings for each phase of local repair."""

    initial_check_s: float = 0.0
    load_weights_s: float = 0.0
    jit_compile_s: float = 0.0
    generate_s: float = 0.0
    verify_s: float = 0.0
    total_s: float = 0.0
    total_generated_bytes: int = 0
    peak_vram_mib: float | None = None
    full_steps: int = 0
    cached_steps: int = 0

    @property
    def bytes_per_sec(self) -> float:
        if self.generate_s <= 0.0 or self.total_generated_bytes <= 0:
            return 0.0
        return self.total_generated_bytes / self.generate_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_check_s": round(self.initial_check_s, 4),
            "load_weights_s": round(self.load_weights_s, 4),
            "jit_compile_s": round(self.jit_compile_s, 4),
            "generate_s": round(self.generate_s, 4),
            "verify_s": round(self.verify_s, 4),
            "total_s": round(self.total_s, 4),
            "total_generated_bytes": int(self.total_generated_bytes),
            "bytes_per_sec": round(self.bytes_per_sec, 3),
            "peak_vram_mib": round(self.peak_vram_mib, 1) if self.peak_vram_mib is not None else None,
            "full_steps": int(self.full_steps),
            "cached_steps": int(self.cached_steps),
        }


@dataclasses.dataclass(frozen=True)
class RepairOutcome:
    """Complete end-to-end outcome of repairing one source file."""

    file_path: Path
    language: str
    status: str  # "already_ok" | "repaired_dry_run" | "applied" | "failed"
    already_ok: bool
    repaired: bool
    applied: bool
    backup_path: Path | None
    initial_diag: str
    selected: CandidateResult | None
    candidates: tuple[CandidateResult, ...]
    unified_diff: str
    timing: TimingStats
    preset: str | None = None
    weights_path: str | None = None
    device: str | None = None
    turns_used: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": str(self.file_path),
            "language": self.language,
            "status": self.status,
            "already_ok": self.already_ok,
            "repaired": self.repaired,
            "applied": self.applied,
            "turns_used": int(self.turns_used),
            "backup_path": str(self.backup_path) if self.backup_path is not None else None,
            "preset": self.preset,
            "weights_path": self.weights_path,
            "device": self.device,
            "initial_diag": self.initial_diag,
            "unified_diff": self.unified_diff,
            "selected": dataclasses.asdict(self.selected) if self.selected is not None else None,
            "candidates": [dataclasses.asdict(c) for c in self.candidates],
            "timing": self.timing.to_dict(),
        }


CandidateGeneratorFn = Callable[[bytes, int, float, int], Sequence[GeneratedCandidate]]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_config_path(raw: str | Path | None, default_rel: str) -> Path:
    cand = Path(raw) if raw is not None else Path(default_rel)
    if cand.is_file():
        return cand
    repo_cand = _repo_root() / cand
    if repo_cand.is_file():
        return repo_cand
    raise FileNotFoundError(f"Config YAML not found: {cand}")


def _default_data_root() -> Path:
    env_root = os.environ.get("BLT_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    if DEFAULT_DATA_ROOT.is_dir():
        return DEFAULT_DATA_ROOT
    return _repo_root() / "data"


def default_jax_cache_dir() -> Path:
    """Resolve persistent XLA/JAX compilation cache directory (preferring F:\\ / /mnt/f)."""
    for env_key in ("BLT_JAX_CACHE_DIR", "JAX_COMPILATION_CACHE_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw)
    if os.name == "nt":
        if Path("F:/").exists():
            return DEFAULT_JAX_CACHE_WIN
        return Path(tempfile.gettempdir()) / "blt-rust-ts" / "jax-cache"
    if Path("/mnt/f").exists():
        return DEFAULT_JAX_CACHE_WSL
    return Path.home() / ".cache" / "blt-rust-ts" / "jax-cache"


def configure_jax_compilation_cache(
    cache_dir: str | Path | None = None,
    *,
    enabled: bool = True,
) -> Path | None:
    """Configure JAX persistent on-disk compilation cache before JIT lowering/compiling."""
    import jax
    from jax.experimental.compilation_cache import compilation_cache as cc

    if not enabled:
        jax.config.update("jax_enable_compilation_cache", False)
        cc.reset_cache()
        return None

    target = Path(cache_dir) if cache_dir is not None else default_jax_cache_dir()
    target.mkdir(parents=True, exist_ok=True)
    target_str = str(target)
    if jax.config.jax_compilation_cache_dir != target_str:
        cc.reset_cache()
    jax.config.update("jax_enable_compilation_cache", True)
    jax.config.update("jax_compilation_cache_dir", target_str)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_enable_xla_caches", "all")
    return target


_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")
_WSL_MNT_RE = re.compile(r"^/mnt/([A-Za-z])(?:/(.*))?$")


def windows_to_wsl_path(raw: str | Path) -> str:
    """Convert a Windows drive path (`F:\\a\\b`) to WSL mount path (`/mnt/f/a/b`)."""
    s = os.fspath(raw)
    if s.startswith("/"):
        return s
    m = _WIN_DRIVE_RE.match(s)
    if not m:
        s = os.fspath(Path(s).resolve())
        m = _WIN_DRIVE_RE.match(s)
    if not m:
        raise ValueError(f"Cannot convert path to WSL /mnt/<drive> path: {raw!r}")
    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}" if rest else f"/mnt/{drive}"


def wsl_to_windows_path(raw: str) -> Path | None:
    """Convert a WSL `/mnt/<drive>/...` path to a Windows `Path`, or `None` if non-`/mnt`."""
    m = _WSL_MNT_RE.match(raw)
    if not m:
        return None
    drive = m.group(1).upper()
    rest = m.group(2) or ""
    return Path(f"{drive}:/{rest}")


def default_wsl_python() -> str:
    env_py = os.environ.get("BLT_WSL_PYTHON", "").strip()
    return env_py or DEFAULT_WSL_PYTHON


def resolve_backend(backend: str = "auto", *, wsl_python: str | None = None) -> str:
    """Resolve CLI execution backend (`cpu`, `wsl-gpu`, or `local` on Linux/WSL)."""
    choice = backend.strip().lower()
    if choice not in ("auto", "cpu", "wsl-gpu"):
        raise ValueError(f"Unsupported backend {backend!r}; expected auto, cpu, or wsl-gpu")
    if os.name != "nt":
        return "cpu" if choice == "cpu" else "local"
    if choice != "auto":
        return choice
    if shutil.which("wsl") is None:
        return "cpu"
    win_py = wsl_to_windows_path(wsl_python or default_wsl_python())
    return "wsl-gpu" if (win_py is not None and win_py.is_file()) else "cpu"


def _query_peak_vram_mib() -> float | None:
    try:
        import jax

        devs = jax.devices()
        if not devs or devs[0].platform.lower() != "gpu":
            return None
        stats = devs[0].memory_stats()
        if isinstance(stats, dict) and "peak_bytes_in_use" in stats:
            return round(float(stats["peak_bytes_in_use"]) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return None


def resolve_model_paths(
    *,
    preset: str = "phase10",
    weights: str | Path | None = None,
    entropy_weights: str | Path | None = None,
    config: str | Path | None = None,
    entropy_config: str | Path | None = None,
    data_root: str | Path | None = None,
) -> ResolvedModelPaths:
    """Resolve preset or custom model weights, 30M entropy weights, and YAML configs."""
    if preset not in MODEL_PRESETS:
        valid = ", ".join(sorted(MODEL_PRESETS))
        raise ValueError(f"Unknown preset {preset!r}. Expected one of: {valid}")

    root = Path(data_root) if data_root is not None else _default_data_root()
    if weights is not None:
        weights_path = Path(weights)
    else:
        weights_path = root / MODEL_PRESETS[preset]["rel_path"]

    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights .npz not found: {weights_path}")

    ent_path: Path | None
    if entropy_weights is not None:
        raw_ent = os.fspath(entropy_weights).strip()
        if raw_ent.lower() in ("", "none", "off", "false"):
            ent_path = None
        else:
            ent_path = Path(raw_ent)
            if not ent_path.is_file():
                raise FileNotFoundError(f"Entropy weights .npz not found: {ent_path}")
    else:
        auto_ent = root / DEFAULT_ENTROPY_REL_PATH
        ent_path = auto_ent if auto_ent.is_file() else None

    cfg_path = _resolve_config_path(config, DEFAULT_CONFIG_REL_PATH)
    ent_cfg_path = _resolve_config_path(entropy_config, DEFAULT_ENTROPY_CONFIG_REL_PATH)

    return ResolvedModelPaths(
        preset=preset,
        weights_path=weights_path,
        entropy_weights_path=ent_path,
        config_path=cfg_path,
        entropy_config_path=ent_cfg_path,
    )


_BATCH_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "target",
        ".venv",
        "__pycache__",
        "dist",
        "build",
        ".next",
        ".turbo",
    }
)
_SUPPORTED_SUFFIXES: frozenset[str] = frozenset({".rs", ".ts", ".tsx", ".mts", ".cts"})


def detect_language(file_path: str | Path) -> str:
    """Infer supported source language (`rust` or `typescript`) from file suffix."""
    suffix = Path(file_path).suffix.lower()
    if suffix == ".rs":
        return "rust"
    if suffix in (".ts", ".tsx", ".mts", ".cts"):
        return "typescript"
    raise ValueError(f"Unsupported file extension {suffix!r} for {file_path}; expected .rs or .ts")


def collect_repair_targets(paths: Sequence[str | Path]) -> list[Path]:
    """Expand file/directory arguments into a deduplicated, deterministic list of `.rs`/`.ts` files."""
    if not paths:
        raise ValueError("At least one file or directory path is required")
    collected: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            detect_language(p)
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                collected.append(p)
        elif p.is_dir():
            for root_str, dirnames, filenames in os.walk(p):
                dirnames[:] = sorted(d for d in dirnames if d not in _BATCH_IGNORED_DIRS)
                root_path = Path(root_str)
                for fname in sorted(filenames):
                    cand = root_path / fname
                    if cand.suffix.lower() not in _SUPPORTED_SUFFIXES:
                        continue
                    resolved = cand.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        collected.append(cand)
        else:
            raise FileNotFoundError(f"Target path not found: {p}")
    if not collected:
        raise ValueError("No supported .rs or .ts files found in target path(s)")
    return collected


def _extract_required_declarations(language: str, code: str) -> tuple[str, ...]:
    pat = _RUST_DECL_RE if language == "rust" else _TS_DECL_RE
    found: list[str] = []
    for m in pat.finditer(code):
        decl = f"{m.group(1)} {m.group(2)}"
        if decl not in found:
            found.append(decl)
    return tuple(found)


def _split_check_cmd(cmd_str: str, file_path: Path) -> list[str]:
    raw_tokens = shlex.split(cmd_str, posix=(os.name != "nt"))
    tokens: list[str] = []
    has_placeholder = False
    for tok in raw_tokens:
        if os.name == "nt" and len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
            tok = tok[1:-1]
        if "{file}" in tok:
            has_placeholder = True
            tok = tok.replace("{file}", str(file_path))
        tokens.append(tok)
    if not has_placeholder:
        tokens.append(str(file_path))
    return tokens


def check_source_code(
    language: str,
    code: str,
    logical_path: str,
    *,
    check_cmd: str | None = None,
    runner: CommandRunner = default_command_runner,
    timeout: float = 20.0,
    temp_base: str | None = None,
) -> tuple[bool, list[Diagnostic], str, CommandResult]:
    """Compile/check `code` in an isolated temp directory without modifying the original file."""
    if not check_cmd:
        return compile_single_snippet(
            language,
            code,
            logical_path,
            runner=runner,
            timeout=timeout,
            temp_base=temp_base,
        )

    base_dir = temp_base if temp_base is not None else _default_temp_base()
    with tempfile.TemporaryDirectory(prefix="blt_chk_", dir=base_dir) as tmp_dir:
        tmp = Path(tmp_dir)
        ext = ".rs" if language == "rust" else ".ts"
        src_name = Path(logical_path).name if Path(logical_path).suffix else f"snippet{ext}"
        src_file = tmp / src_name
        src_file.write_text(code, encoding="utf-8", newline="\n")

        cmd = _split_check_cmd(check_cmd, src_file)
        res = runner(cmd, tmp, timeout)
        combined = _normalize_diag_paths(f"{res.stdout}\n{res.stderr}", src_file, logical_path)
        diags = (
            parse_rust_diagnostics("custom", combined)
            if language == "rust"
            else parse_ts_diagnostics("custom", combined)
        )
        norm_diag = _format_normalized_diagnostics(language, diags, combined)
        return res.returncode == 0, diags, norm_diag, res


def verify_file_candidate(
    language: str,
    logical_path: str,
    original_code: str,
    candidate: GeneratedCandidate,
    *,
    required_declarations: Sequence[str],
    base_code: str | None = None,
    turn: int = 1,
    api_guard: ApiGuardMode = DEFAULT_API_GUARD_MODE,
    span_snap: SpanSnapMode = DEFAULT_SPAN_SNAP_MODE,
    mean_logprob: float = 0.0,
    check_cmd: str | None = None,
    runner: CommandRunner = default_command_runner,
    compile_timeout: float = 20.0,
    temp_base: str | None = None,
) -> CandidateResult:
    """Apply a Hunk patch strictly to `base_code` (or `original_code`), run anti-cheat/API/stub checks vs `original_code`, and re-compile."""
    apply_target = original_code if base_code is None else base_code
    apply_res = apply_hunk_patch(
        apply_target,
        candidate.patch_text,
        allow_unique_offset=True,
        max_line_offset=3,
        span_snap=span_snap,
    )
    if not apply_res.ok:
        return CandidateResult(
            index=candidate.index,
            temperature=candidate.temperature,
            seed=candidate.seed,
            patch_text=candidate.patch_text,
            stopped_on_eos=candidate.stopped_on_eos,
            num_generated_bytes=candidate.num_generated_bytes,
            patch_applied=False,
            patch_error=apply_res.error,
            compile_ok=False,
            is_cheat=False,
            cheat_reasons=(),
            passed=False,
            minimal_diff_score=0.0,
            similarity_to_buggy=1.0,
            error_count=1,
            warning_count=0,
            normalized_diag=f"PATCH_APPLY_FAILED: {apply_res.error}\n",
            patched_code="",
            turn=turn,
            mean_logprob=round(mean_logprob, 4),
        )

    patched_code = apply_res.patched_code
    span_snap_resolutions = apply_res.span_snap_resolutions
    cheat = detect_cheats(
        language,
        original_code,
        patched_code,
        required_declarations=required_declarations,
    )
    api_rep = check_public_api_preserved(language, original_code, patched_code)
    qual_rep = assess_quality(language, original_code, patched_code)
    sim, _, min_diff = compute_minimal_diff_score(original_code, patched_code)
    tier = quality_tier(api_rep.api_preserved, qual_rep.has_unnatural_stub, api_guard) or 0
    r_score = compute_rerank_score(min_diff, qual_rep.idiomatic_bonus, mean_logprob)

    if cheat.is_cheat:
        return CandidateResult(
            index=candidate.index,
            temperature=candidate.temperature,
            seed=candidate.seed,
            patch_text=candidate.patch_text,
            stopped_on_eos=candidate.stopped_on_eos,
            num_generated_bytes=candidate.num_generated_bytes,
            patch_applied=True,
            patch_error="",
            compile_ok=False,
            is_cheat=True,
            cheat_reasons=cheat.reasons,
            passed=False,
            minimal_diff_score=round(min_diff, 4),
            similarity_to_buggy=round(sim, 4),
            error_count=1,
            warning_count=0,
            normalized_diag="CHEAT_REJECTED: " + ", ".join(cheat.reasons) + "\n",
            patched_code=patched_code,
            turn=turn,
            api_preserved=api_rep.api_preserved,
            api_violations=api_rep.violations,
            has_unnatural_stub=qual_rep.has_unnatural_stub,
            stub_reasons=qual_rep.stub_reasons,
            idiomatic_bonus=round(qual_rep.idiomatic_bonus, 4),
            mean_logprob=round(mean_logprob, 4),
            quality_tier=0,
            rerank_score=round(r_score, 4),
            span_snap_resolutions=span_snap_resolutions,
        )

    compile_ok, diags, norm_diag, _ = check_source_code(
        language,
        patched_code,
        logical_path,
        check_cmd=check_cmd,
        runner=runner,
        timeout=compile_timeout,
        temp_base=temp_base,
    )
    error_count = sum(1 for d in diags if d.severity == "error")
    warning_count = sum(1 for d in diags if d.severity == "warning")
    if not compile_ok and error_count == 0:
        error_count = 1

    # Promote structural cheats (e.g. deleting functions/body lines to make it compile).
    if compile_ok and cheat.structural_issues:
        return CandidateResult(
            index=candidate.index,
            temperature=candidate.temperature,
            seed=candidate.seed,
            patch_text=candidate.patch_text,
            stopped_on_eos=candidate.stopped_on_eos,
            num_generated_bytes=candidate.num_generated_bytes,
            patch_applied=True,
            patch_error="",
            compile_ok=True,
            is_cheat=True,
            cheat_reasons=cheat.structural_issues,
            passed=False,
            minimal_diff_score=round(min_diff, 4),
            similarity_to_buggy=round(sim, 4),
            error_count=error_count,
            warning_count=warning_count,
            normalized_diag="CHEAT_REJECTED: " + ", ".join(cheat.structural_issues) + "\n",
            patched_code=patched_code,
            turn=turn,
            api_preserved=api_rep.api_preserved,
            api_violations=api_rep.violations,
            has_unnatural_stub=qual_rep.has_unnatural_stub,
            stub_reasons=qual_rep.stub_reasons,
            idiomatic_bonus=round(qual_rep.idiomatic_bonus, 4),
            mean_logprob=round(mean_logprob, 4),
            quality_tier=0,
            rerank_score=round(r_score, 4),
            span_snap_resolutions=span_snap_resolutions,
        )

    blocked_by_strict_api = compile_ok and api_guard == "strict" and (not api_rep.api_preserved)
    if blocked_by_strict_api:
        norm_diag = "API_GUARD_REJECTED: " + "; ".join(api_rep.violations) + "\n"
    passed = compile_ok and (not blocked_by_strict_api)

    return CandidateResult(
        index=candidate.index,
        temperature=candidate.temperature,
        seed=candidate.seed,
        patch_text=candidate.patch_text,
        stopped_on_eos=candidate.stopped_on_eos,
        num_generated_bytes=candidate.num_generated_bytes,
        patch_applied=True,
        patch_error="",
        compile_ok=compile_ok,
        is_cheat=False,
        cheat_reasons=cheat.structural_issues if not compile_ok else (),
        passed=passed,
        minimal_diff_score=round(min_diff, 4),
        similarity_to_buggy=round(sim, 4),
        error_count=error_count,
        warning_count=warning_count,
        normalized_diag=norm_diag,
        patched_code=patched_code,
        turn=turn,
        api_preserved=api_rep.api_preserved,
        api_violations=api_rep.violations,
        has_unnatural_stub=qual_rep.has_unnatural_stub,
        stub_reasons=qual_rep.stub_reasons,
        idiomatic_bonus=round(qual_rep.idiomatic_bonus, 4),
        mean_logprob=round(mean_logprob, 4),
        quality_tier=tier if passed else 0,
        rerank_score=round(r_score, 4),
        span_snap_resolutions=span_snap_resolutions,
    )


def _select_feedback_seed(turn_results: Sequence[CandidateResult]) -> CandidateResult | None:
    if not turn_results:
        return None
    compile_fails = [r for r in turn_results if r.patch_applied and not r.is_cheat and not r.compile_ok]
    if compile_fails:
        return min(compile_fails, key=lambda r: (r.error_count, r.index))
    return turn_results[0]


def _build_next_turn_prompt(
    language: str,
    logical_path: str,
    original_code: str,
    original_diag: str,
    turn_results: Sequence[CandidateResult],
    *,
    api_guard: ApiGuardMode = DEFAULT_API_GUARD_MODE,
    max_prompt_bytes: int | None = None,
) -> Any:
    if api_guard != "off":
        api_bad = next(
            (r for r in turn_results if r.compile_ok and r.patch_applied and not r.is_cheat and not r.api_preserved),
            None,
        )
        if api_bad is not None:
            rep = check_public_api_preserved(language, original_code, api_bad.patched_code)
            return build_turn2_guard_prompt(
                logical_path,
                original_code,
                original_diag,
                case="api_guard",
                guard_header=format_api_guard_feedback(rep),
                max_prompt_bytes=max_prompt_bytes,
            )
    stub_bad = next(
        (r for r in turn_results if r.compile_ok and r.patch_applied and not r.is_cheat and r.has_unnatural_stub),
        None,
    )
    if stub_bad is not None:
        qual = assess_quality(language, original_code, stub_bad.patched_code)
        return build_turn2_guard_prompt(
            logical_path,
            original_code,
            original_diag,
            case="quality_guard",
            guard_header=format_quality_guard_feedback(qual),
            max_prompt_bytes=max_prompt_bytes,
        )
    seed_fail = _select_feedback_seed(turn_results)
    if seed_fail is None:
        return None
    return build_turn2_repair_prompt(
        logical_path,
        original_code,
        original_diag,
        turn1_patch_applied=seed_fail.patch_applied,
        turn1_patched_code=seed_fail.patched_code,
        turn1_patch_error=seed_fail.patch_error,
        turn1_patch_text=seed_fail.patch_text,
        turn1_is_cheat=seed_fail.is_cheat,
        turn1_cheat_reasons=seed_fail.cheat_reasons,
        turn1_compile_diag=seed_fail.normalized_diag,
        max_prompt_bytes=max_prompt_bytes,
    )


def select_best_candidate(
    results: Sequence[CandidateResult],
    *,
    api_guard: ApiGuardMode = DEFAULT_API_GUARD_MODE,
) -> CandidateResult | None:
    """Pick the best passing, 0-cheat candidate ranked by quality tier, rerank_score, then earliest index."""
    eligible = [
        r
        for r in results
        if r.passed
        and r.compile_ok
        and r.patch_applied
        and not r.is_cheat
        and (api_guard != "strict" or r.api_preserved)
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda r: (
            quality_tier(r.api_preserved, r.has_unnatural_stub, api_guard) or 0,
            r.rerank_score if r.rerank_score != 0.0 else r.minimal_diff_score,
            -r.index,
        ),
    )


def format_unified_diff(original_code: str, patched_code: str, logical_path: str) -> str:
    """Render a standard unified diff from `original_code` to `patched_code`."""
    diff_lines = difflib.unified_diff(
        original_code.splitlines(keepends=True),
        patched_code.splitlines(keepends=True),
        fromfile=f"a/{logical_path}",
        tofile=f"b/{logical_path}",
    )
    return "".join(diff_lines)


def atomic_write_text(target_path: Path, content: str, *, backup: bool = False) -> Path | None:
    """Atomically replace `target_path` with `content`, optionally saving `<name>.bak` first."""
    backup_path: Path | None = None
    if backup:
        backup_path = target_path.with_name(f"{target_path.name}.bak")
        backup_path.write_bytes(target_path.read_bytes())

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise
    return backup_path


class JaxRepairModel:
    """Lazy-compiled 500M BLT + 30M ByteEntropyModel local Hunk Diff generator."""

    def __init__(
        self,
        paths: ResolvedModelPaths,
        *,
        dtype: str = "auto",
        attention_impl: str = "auto",
        max_new_bytes: int = 160,
        top_p: float = 0.95,
        seq_len: int | None = None,
        max_patches: int | None = None,
        gen_batch_size: int | None = None,
        cache_dir: str | Path | None = None,
        enable_cache: bool = True,
        fast_weights_dir: str | Path | None = None,
        enable_fast_weights: bool = True,
        noop_ban: NoopBanMode = DEFAULT_NOOP_BAN_MODE,
    ) -> None:
        import jax
        from flax import nnx

        from blt_rust_ts.model.blt import BLTModel
        from blt_rust_ts.model.config import load_train_config
        from blt_rust_ts.model.layers import detect_recommended_dtype
        from blt_rust_ts.patcher import ByteEntropyModel
        from blt_rust_ts.repack import load_params_fast

        t0 = time.perf_counter()
        self.paths = paths
        self.cache_dir = configure_jax_compilation_cache(cache_dir, enabled=enable_cache)
        self.fast_weights_dir = Path(fast_weights_dir) if fast_weights_dir is not None else None
        self.enable_fast_weights = bool(enable_fast_weights)
        self.noop_ban: NoopBanMode = noop_ban
        self.max_new_bytes = int(max_new_bytes)
        self.top_p = float(top_p)
        self.seq_len_override = seq_len
        self.max_patches_override = max_patches
        self.gen_batch_size_override = gen_batch_size

        devs = jax.devices()
        self.device_label = f"{devs[0].platform}:{getattr(devs[0], 'device_kind', devs[0])}" if devs else "unknown"
        self.is_cpu = bool(devs and devs[0].platform.lower() == "cpu")

        resolved_dtype = detect_recommended_dtype(devs) if dtype == "auto" else dtype
        self.dtype = resolved_dtype

        cfg = load_train_config(paths.config_path)
        cfg.model.dtype = resolved_dtype
        cfg.model.hash_embed.dtype = resolved_dtype
        cfg.model.local_codec.dtype = resolved_dtype
        cfg.model.global_trunk.dtype = resolved_dtype
        cfg.model.local_codec.attention_impl = attention_impl
        cfg.model.global_trunk.attention_impl = attention_impl
        self.cfg = cfg

        abstract_m = nnx.eval_shape(lambda: BLTModel(cfg.model, rngs=nnx.Rngs(params=cfg.seed)))
        template = nnx.to_pure_dict(nnx.state(abstract_m, nnx.Param))
        self.params = load_params_fast(
            paths.weights_path,
            template,
            fast_weights_dir=self.fast_weights_dir,
            infer_dtype=resolved_dtype,
            enable_fast_cache=self.enable_fast_weights,
        )

        self.ent_cfg = None
        self.ent_params = None
        if paths.entropy_weights_path is not None:
            ent_cfg = load_train_config(paths.entropy_config_path).entropy_model
            ent_cfg.dtype = resolved_dtype
            ent_cfg.attention_impl = attention_impl
            abstract_ent = nnx.eval_shape(lambda: ByteEntropyModel(ent_cfg, rngs=nnx.Rngs(0)))
            ent_template = nnx.to_pure_dict(nnx.state(abstract_ent, nnx.Param))
            self.ent_params = load_params_fast(
                paths.entropy_weights_path,
                ent_template,
                fast_weights_dir=self.fast_weights_dir,
                infer_dtype=resolved_dtype,
                enable_fast_cache=self.enable_fast_weights,
            )
            self.ent_cfg = ent_cfg

        self.load_weights_s = time.perf_counter() - t0
        self._generators: dict[tuple[int, int, int], Any] = {}
        self.last_jit_compile_s: float = 0.0
        self.last_generate_s: float = 0.0
        self.last_full_steps: int = 0
        self.last_cached_steps: int = 0
        self.peak_vram_mib: float | None = None

    def _resolve_shapes(self, prompt_len: int, k: int) -> tuple[int, int, int]:
        if self.gen_batch_size_override is not None:
            bs = max(1, int(self.gen_batch_size_override))
        else:
            bs = 1 if self.is_cpu else max(1, min(k, 8))

        if self.seq_len_override is not None:
            eff_seq = int(self.seq_len_override)
        else:
            needed = max(256, prompt_len + max(self.max_new_bytes, 32))
            cap = int(self.cfg.packer.seq_len)
            eff_seq = next((b for b in _SEQ_LEN_BUCKETS if b >= needed), cap)
            eff_seq = min(eff_seq, cap)

        if self.max_patches_override is not None:
            eff_patches = int(self.max_patches_override)
        else:
            # 30M entropy patcher emits ~3.1 B/patch on line-numbered repair prompts;
            # allocate seq_len // 2 (matching generate.py) to prevent silent prompt truncation.
            eff_patches = min(int(self.cfg.packer.max_patches), max(128, (eff_seq + 1) // 2))
            eff_patches = min(eff_patches, eff_seq)
        return bs, eff_seq, eff_patches

    def _get_or_compile_generator(self, bs: int, seq_len: int, max_patches: int) -> tuple[Any, float]:
        key = (bs, seq_len, max_patches)
        if key in self._generators:
            return self._generators[key], 0.0

        import jax.numpy as jnp

        from blt_rust_ts.generate import BatchedByteGenerator
        from blt_rust_ts.model.layers import parse_dtype

        t0 = time.perf_counter()
        gen = BatchedByteGenerator(
            self.cfg.model,
            batch_size=bs,
            seq_len=seq_len,
            max_patches=max_patches,
            entropy_model_cfg=self.ent_cfg,
        )
        dummy_b = jnp.zeros((bs, seq_len), dtype=jnp.int32)
        dummy_p = jnp.zeros((bs, seq_len), dtype=jnp.int32)
        dummy_m = jnp.zeros((bs, max_patches), dtype=jnp.bool_)
        dummy_pos = jnp.zeros((bs,), dtype=jnp.int32)
        dummy_proj = jnp.zeros(
            (bs, max_patches, gen.d_local), dtype=parse_dtype(self.cfg.model.local_codec.dtype)
        )

        gen._full_step_batch = gen._full_step_batch.lower(
            self.params, dummy_b, dummy_p, dummy_m, dummy_pos
        ).compile()
        gen._local_step_batch = gen._local_step_batch.lower(
            self.params, dummy_b, dummy_p, dummy_proj, dummy_pos
        ).compile()
        if self.ent_params is not None and gen._entropy_batch_fn is not None:
            gen._entropy_batch_fn = gen._entropy_batch_fn.lower(
                self.ent_params, dummy_b
            ).compile()

        jit_s = time.perf_counter() - t0
        self._generators[key] = gen
        return gen, jit_s

    def generate_candidates(
        self,
        prompt_bytes: bytes,
        *,
        temperatures: Sequence[float],
        seeds: Sequence[int],
        start_index: int = 0,
    ) -> list[GeneratedCandidate]:
        bs, eff_seq, eff_patches = self._resolve_shapes(len(prompt_bytes), len(temperatures))
        gen, jit_s = self._get_or_compile_generator(bs, eff_seq, eff_patches)
        self.last_jit_compile_s += jit_s

        t_gen0 = time.perf_counter()
        raw_results = gen.generate_batch(
            self.params,
            [prompt_bytes] * len(temperatures),
            max_new_bytes=self.max_new_bytes,
            temperature=list(temperatures),
            top_p=self.top_p,
            seeds=list(seeds),
            entropy_params=self.ent_params,
            tau=self.cfg.packer.entropy_threshold,
            delta_tau=self.cfg.packer.delta_threshold,
            noop_ban=self.noop_ban,
        )
        self.last_generate_s += time.perf_counter() - t_gen0
        self.last_full_steps += int(getattr(gen, "last_full_steps", 0))
        self.last_cached_steps += int(getattr(gen, "last_cached_steps", 0))
        self.peak_vram_mib = _query_peak_vram_mib()

        out: list[GeneratedCandidate] = []
        for offset, (res, temp, sd) in enumerate(zip(raw_results, temperatures, seeds)):
            out.append(
                GeneratedCandidate(
                    index=start_index + offset,
                    temperature=float(temp),
                    seed=int(sd),
                    patch_text=extract_repair_completion(res.generated_bytes),
                    stopped_on_eos=res.stopped_on_eos,
                    num_generated_bytes=res.num_generated_bytes,
                )
            )
        return out


WslRunnerFn = Callable[[list[str], str], tuple[int, str, str]]


def _default_wsl_runner(cmd: list[str], stdin_text: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


class WslGpuRepairModel:
    """On-demand single-shot WSL2 CUDA GPU inference delegator (zero persistent VRAM)."""

    def __init__(
        self,
        paths: ResolvedModelPaths,
        *,
        dtype: str = "auto",
        attention_impl: str = "auto",
        max_new_bytes: int = 160,
        top_p: float = 0.95,
        seq_len: int | None = None,
        max_patches: int | None = None,
        gen_batch_size: int | None = None,
        cache_dir: str | Path | None = None,
        enable_cache: bool = True,
        fast_weights_dir: str | Path | None = None,
        enable_fast_weights: bool = True,
        wsl_distro: str = DEFAULT_WSL_DISTRO,
        wsl_python: str | None = None,
        noop_ban: NoopBanMode = DEFAULT_NOOP_BAN_MODE,
        wsl_runner: WslRunnerFn = _default_wsl_runner,
    ) -> None:
        self.paths = paths
        self.dtype = dtype
        self.attention_impl = attention_impl
        self.max_new_bytes = int(max_new_bytes)
        self.top_p = float(top_p)
        self.seq_len_override = seq_len
        self.max_patches_override = max_patches
        self.gen_batch_size_override = gen_batch_size
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_jax_cache_dir()
        self.enable_cache = bool(enable_cache)
        self.fast_weights_dir = Path(fast_weights_dir) if fast_weights_dir is not None else None
        self.enable_fast_weights = bool(enable_fast_weights)
        self.noop_ban: NoopBanMode = noop_ban
        self.wsl_distro = wsl_distro
        self.wsl_python = wsl_python or default_wsl_python()
        self.noop_ban: NoopBanMode = noop_ban
        self._wsl_runner = wsl_runner

        self.is_cpu = False
        self.device_label = f"wsl-gpu:{wsl_distro}"
        self.load_weights_s: float = 0.0
        self.last_jit_compile_s: float = 0.0
        self.last_generate_s: float = 0.0
        self.last_full_steps: int = 0
        self.last_cached_steps: int = 0
        self.peak_vram_mib: float | None = None
        self.last_batch_item_stats: list[dict[str, Any]] = []

    def _resolve_shapes(self, prompt_len: int, k: int) -> tuple[int, int, int]:
        bs = max(1, int(self.gen_batch_size_override)) if self.gen_batch_size_override else max(1, min(k, 8))
        return bs, 0, 0

    def _base_worker_payload(self) -> dict[str, Any]:
        return {
            "preset": self.paths.preset,
            "weights_path": windows_to_wsl_path(self.paths.weights_path),
            "entropy_weights_path": (
                windows_to_wsl_path(self.paths.entropy_weights_path)
                if self.paths.entropy_weights_path is not None
                else None
            ),
            "config_path": windows_to_wsl_path(self.paths.config_path),
            "entropy_config_path": windows_to_wsl_path(self.paths.entropy_config_path),
            "cache_dir": windows_to_wsl_path(self.cache_dir) if self.enable_cache else None,
            "enable_cache": self.enable_cache,
            "fast_weights_dir": (
                windows_to_wsl_path(self.fast_weights_dir)
                if (self.enable_fast_weights and self.fast_weights_dir is not None)
                else None
            ),
            "enable_fast_weights": self.enable_fast_weights,
            "dtype": self.dtype,
            "attention_impl": self.attention_impl,
            "max_new_bytes": self.max_new_bytes,
            "top_p": self.top_p,
            "seq_len": self.seq_len_override,
            "max_patches": self.max_patches_override,
            "gen_batch_size": self.gen_batch_size_override,
            "noop_ban": self.noop_ban,
        }

    def _invoke_worker(self, payload: dict[str, Any]) -> dict[str, Any]:
        wsl_src = windows_to_wsl_path(_repo_root() / "src")
        cmd = [
            "wsl",
            "-d",
            self.wsl_distro,
            "--",
            "env",
            "XLA_PYTHON_CLIENT_PREALLOCATE=false",
            f"PYTHONPATH={wsl_src}",
            self.wsl_python,
            "-m",
            "blt_rust_ts.cli_repair",
            "--_wsl-worker",
        ]
        rc, stdout, stderr = self._wsl_runner(cmd, json.dumps(payload))
        if rc != 0:
            err_tail = (stderr or stdout).strip()[-600:]
            raise RuntimeError(f"WSL2 GPU worker exited with code {rc}: {err_tail}")

        resp_line = next(
            (ln[len(WSL_WORKER_JSON_PREFIX) :] for ln in reversed(stdout.splitlines()) if ln.startswith(WSL_WORKER_JSON_PREFIX)),
            None,
        )
        if resp_line is None:
            raise RuntimeError(
                f"WSL2 GPU worker did not emit {WSL_WORKER_JSON_PREFIX} payload. stderr={(stderr or '').strip()[-400:]}"
            )
        resp = json.loads(resp_line)
        self.device_label = f"wsl-gpu:{resp.get('device', self.wsl_distro)}"
        self.load_weights_s += float(resp.get("load_weights_s", 0.0))
        self.last_jit_compile_s += float(resp.get("jit_compile_s", 0.0))
        self.last_generate_s += float(resp.get("generate_s", 0.0))
        self.last_full_steps += int(resp.get("full_steps", 0))
        self.last_cached_steps += int(resp.get("cached_steps", 0))
        vram = resp.get("peak_vram_mib")
        if vram is not None:
            self.peak_vram_mib = max(self.peak_vram_mib or 0.0, float(vram))
        return resp

    def generate_candidates(
        self,
        prompt_bytes: bytes,
        *,
        temperatures: Sequence[float],
        seeds: Sequence[int],
        start_index: int = 0,
    ) -> list[GeneratedCandidate]:
        payload = self._base_worker_payload()
        payload.update(
            {
                "prompt_b64": base64.b64encode(prompt_bytes).decode("ascii"),
                "temperatures": [float(t) for t in temperatures],
                "seeds": [int(s) for s in seeds],
                "start_index": int(start_index),
            }
        )
        resp = self._invoke_worker(payload)
        return [
            GeneratedCandidate(
                index=int(c["index"]),
                temperature=float(c["temperature"]),
                seed=int(c["seed"]),
                patch_text=str(c["patch_text"]),
                stopped_on_eos=bool(c["stopped_on_eos"]),
                num_generated_bytes=int(c["num_generated_bytes"]),
            )
            for c in resp["candidates"]
        ]

    def generate_candidates_batch(
        self,
        requests: Sequence[tuple[bytes, Sequence[float], Sequence[int], int]],
    ) -> list[list[GeneratedCandidate]]:
        """Generate candidates for multiple prompts in a single WSL2 GPU process & weight load."""
        if not requests:
            self.last_batch_item_stats = []
            return []
        payload = self._base_worker_payload()
        payload["requests"] = [
            {
                "prompt_b64": base64.b64encode(p_bytes).decode("ascii"),
                "temperatures": [float(t) for t in temps],
                "seeds": [int(s) for s in seeds],
                "start_index": int(start_idx),
            }
            for p_bytes, temps, seeds, start_idx in requests
        ]
        resp = self._invoke_worker(payload)
        raw_results = resp["results"]
        self.last_batch_item_stats = [
            {
                "jit_compile_s": float(item.get("jit_compile_s", 0.0)),
                "generate_s": float(item.get("generate_s", 0.0)),
                "full_steps": int(item.get("full_steps", 0)),
                "cached_steps": int(item.get("cached_steps", 0)),
            }
            for item in raw_results
        ]
        return [
            [
                GeneratedCandidate(
                    index=int(c["index"]),
                    temperature=float(c["temperature"]),
                    seed=int(c["seed"]),
                    patch_text=str(c["patch_text"]),
                    stopped_on_eos=bool(c["stopped_on_eos"]),
                    num_generated_bytes=int(c["num_generated_bytes"]),
                )
                for c in item["candidates"]
            ]
            for item in raw_results
        ]


def run_wsl_generate_worker(stdin_text: str) -> str:
    """Execute one single-shot GPU/local generation request (single or multi-file batch) and return prefixed JSON."""
    req = json.loads(stdin_text)
    paths = ResolvedModelPaths(
        preset=str(req["preset"]),
        weights_path=Path(req["weights_path"]),
        entropy_weights_path=Path(req["entropy_weights_path"]) if req.get("entropy_weights_path") else None,
        config_path=Path(req["config_path"]),
        entropy_config_path=Path(req["entropy_config_path"]),
    )
    model = JaxRepairModel(
        paths,
        dtype=str(req.get("dtype", "auto")),
        attention_impl=str(req.get("attention_impl", "auto")),
        max_new_bytes=int(req.get("max_new_bytes", 160)),
        top_p=float(req.get("top_p", 0.95)),
        seq_len=req.get("seq_len"),
        max_patches=req.get("max_patches"),
        gen_batch_size=req.get("gen_batch_size"),
        cache_dir=req.get("cache_dir"),
        enable_cache=bool(req.get("enable_cache", True)),
        fast_weights_dir=req.get("fast_weights_dir"),
        enable_fast_weights=bool(req.get("enable_fast_weights", True)),
        noop_ban=req.get("noop_ban", DEFAULT_NOOP_BAN_MODE),
    )
    if "requests" in req:
        batch_results: list[dict[str, Any]] = []
        total_jit = 0.0
        total_gen = 0.0
        total_full = 0
        total_cached = 0
        for item in req["requests"]:
            model.last_jit_compile_s = 0.0
            model.last_generate_s = 0.0
            model.last_full_steps = 0
            model.last_cached_steps = 0
            prompt_bytes = base64.b64decode(item["prompt_b64"])
            cands = model.generate_candidates(
                prompt_bytes,
                temperatures=[float(t) for t in item["temperatures"]],
                seeds=[int(s) for s in item["seeds"]],
                start_index=int(item.get("start_index", 0)),
            )
            total_jit += model.last_jit_compile_s
            total_gen += model.last_generate_s
            total_full += model.last_full_steps
            total_cached += model.last_cached_steps
            batch_results.append(
                {
                    "jit_compile_s": model.last_jit_compile_s,
                    "generate_s": model.last_generate_s,
                    "full_steps": model.last_full_steps,
                    "cached_steps": model.last_cached_steps,
                    "candidates": [dataclasses.asdict(c) for c in cands],
                }
            )
        resp: dict[str, Any] = {
            "device": model.device_label,
            "load_weights_s": model.load_weights_s,
            "jit_compile_s": total_jit,
            "generate_s": total_gen,
            "peak_vram_mib": model.peak_vram_mib,
            "full_steps": total_full,
            "cached_steps": total_cached,
            "results": batch_results,
        }
        return WSL_WORKER_JSON_PREFIX + json.dumps(resp, ensure_ascii=False)

    prompt_bytes = base64.b64decode(req["prompt_b64"])
    cands = model.generate_candidates(
        prompt_bytes,
        temperatures=[float(t) for t in req["temperatures"]],
        seeds=[int(s) for s in req["seeds"]],
        start_index=int(req.get("start_index", 0)),
    )
    resp = {
        "device": model.device_label,
        "load_weights_s": model.load_weights_s,
        "jit_compile_s": model.last_jit_compile_s,
        "generate_s": model.last_generate_s,
        "peak_vram_mib": model.peak_vram_mib,
        "full_steps": model.last_full_steps,
        "cached_steps": model.last_cached_steps,
        "candidates": [dataclasses.asdict(c) for c in cands],
    }
    return WSL_WORKER_JSON_PREFIX + json.dumps(resp, ensure_ascii=False)


def repair_file(
    file_path: str | Path,
    *,
    model: JaxRepairModel | WslGpuRepairModel | None = None,
    model_factory: Callable[[], JaxRepairModel | WslGpuRepairModel] | None = None,
    generator_fn: CandidateGeneratorFn | None = None,
    k: int = 1,
    adaptive_k: bool = True,
    api_guard: ApiGuardMode = DEFAULT_API_GUARD_MODE,
    span_snap: SpanSnapMode = DEFAULT_SPAN_SNAP_MODE,
    turns: int = 1,
    sample_temperature: float = 0.65,
    seed: int = 42,
    apply: bool = False,
    backup: bool = False,
    early_stop: bool = False,
    check_cmd: str | None = None,
    runner: CommandRunner = default_command_runner,
    compile_timeout: float = 20.0,
    temp_base: str | None = None,
) -> RepairOutcome:
    """Run end-to-end single-file diagnosis, Hunk generation, Best-of-K / multi-turn `<|diag|>` verification, and safe apply."""
    t_total0 = time.perf_counter()
    target = Path(file_path)
    if not target.is_file():
        raise FileNotFoundError(f"Target source file not found: {target}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if turns < 1:
        raise ValueError(f"turns must be >= 1, got {turns}")
    if model is None and model_factory is None and generator_fn is None:
        raise ValueError("One of `model`, `model_factory`, or `generator_fn` must be provided")

    language = detect_language(target)
    original_code = target.read_text(encoding="utf-8")
    logical_path = target.name
    required_decls = _extract_required_declarations(language, original_code)

    t_chk0 = time.perf_counter()
    initial_ok, _, initial_diag, _ = check_source_code(
        language,
        original_code,
        logical_path,
        check_cmd=check_cmd,
        runner=runner,
        timeout=compile_timeout,
        temp_base=temp_base,
    )
    initial_check_s = time.perf_counter() - t_chk0

    preset_name = model.paths.preset if model is not None else None
    weights_str = str(model.paths.weights_path) if model is not None else None
    device_str = model.device_label if model is not None else None
    load_s = model.load_weights_s if model is not None else 0.0

    if initial_ok:
        return RepairOutcome(
            file_path=target,
            language=language,
            status="already_ok",
            already_ok=True,
            repaired=True,
            applied=False,
            backup_path=None,
            initial_diag=initial_diag,
            selected=None,
            candidates=(),
            unified_diff="",
            timing=TimingStats(
                initial_check_s=initial_check_s,
                load_weights_s=load_s,
                total_s=time.perf_counter() - t_total0,
            ),
            preset=preset_name,
            weights_path=weights_str,
            device=device_str,
            turns_used=0,
        )

    if model is None and model_factory is not None:
        model = model_factory()
        preset_name = model.paths.preset
        weights_str = str(model.paths.weights_path)
        device_str = model.device_label
        load_s = model.load_weights_s

    cur_prompt = format_repair_prompt(
        logical_path,
        original_code,
        initial_diag,
        repair_format="hunk",
    )
    cur_base_code = original_code
    max_turns = max(1, int(turns))

    candidate_results: list[CandidateResult] = []
    jit_s = 0.0
    generate_s = 0.0
    verify_s = 0.0
    peak_vram_mib: float | None = None
    full_steps = 0
    cached_steps = 0
    turns_used = 0

    for turn in range(1, max_turns + 1):
        turns_used = turn
        turn_seed = int(seed) + (turn - 1) * 10000
        turn_results: list[CandidateResult] = []

        if generator_fn is not None:
            t_g0 = time.perf_counter()
            raw_cands = list(generator_fn(cur_prompt, k, sample_temperature, turn_seed))
            generate_s += time.perf_counter() - t_g0

            t_v0 = time.perf_counter()
            for cand in raw_cands:
                reindexed = dataclasses.replace(cand, index=len(candidate_results) + len(turn_results))
                turn_results.append(
                    verify_file_candidate(
                        language,
                        logical_path,
                        original_code,
                        reindexed,
                        required_declarations=required_decls,
                        base_code=cur_base_code,
                        turn=turn,
                        api_guard=api_guard,
                        span_snap=span_snap,
                        check_cmd=check_cmd,
                        runner=runner,
                        compile_timeout=compile_timeout,
                        temp_base=temp_base,
                    )
                )
            verify_s += time.perf_counter() - t_v0
        else:
            assert model is not None
            if isinstance(model, WslGpuRepairModel):
                model.load_weights_s = 0.0
                model.peak_vram_mib = None
            model.last_jit_compile_s = 0.0
            model.last_generate_s = 0.0
            if hasattr(model, "last_full_steps"):
                model.last_full_steps = 0
            if hasattr(model, "last_cached_steps"):
                model.last_cached_steps = 0
            temps = [candidate_temperature(i, sample_temperature) for i in range(k)]
            seeds = [turn_seed + i for i in range(k)]
            start = 0
            if adaptive_k and k > 1:
                raw_first = model.generate_candidates(
                    cur_prompt,
                    temperatures=[temps[0]],
                    seeds=[seeds[0]],
                    start_index=len(candidate_results),
                )
                t_v0 = time.perf_counter()
                first_ver = verify_file_candidate(
                    language,
                    logical_path,
                    original_code,
                    raw_first[0],
                    required_declarations=required_decls,
                    base_code=cur_base_code,
                    turn=turn,
                    api_guard=api_guard,
                    span_snap=span_snap,
                    check_cmd=check_cmd,
                    runner=runner,
                    compile_timeout=compile_timeout,
                    temp_base=temp_base,
                )
                verify_s += time.perf_counter() - t_v0
                turn_results.append(first_ver)
                start = (
                    k
                    if is_clean_pass(
                        first_ver.passed,
                        first_ver.is_cheat,
                        first_ver.api_preserved,
                        first_ver.has_unnatural_stub,
                        api_guard,
                    )
                    else 1
                )
            if start < k:
                bs, _, _ = model._resolve_shapes(len(cur_prompt), k - start)
                for chunk_start in range(start, k, bs):
                    batch_temps = temps[chunk_start : chunk_start + bs]
                    batch_seeds = seeds[chunk_start : chunk_start + bs]
                    raw_chunk = model.generate_candidates(
                        cur_prompt,
                        temperatures=batch_temps,
                        seeds=batch_seeds,
                        start_index=len(candidate_results) + chunk_start,
                    )
                    t_v0 = time.perf_counter()
                    chunk_verified = [
                        verify_file_candidate(
                            language,
                            logical_path,
                            original_code,
                            cand,
                            required_declarations=required_decls,
                            base_code=cur_base_code,
                            turn=turn,
                            api_guard=api_guard,
                            span_snap=span_snap,
                            check_cmd=check_cmd,
                            runner=runner,
                            compile_timeout=compile_timeout,
                            temp_base=temp_base,
                        )
                        for cand in raw_chunk
                    ]
                    verify_s += time.perf_counter() - t_v0
                    turn_results.extend(chunk_verified)
                    if early_stop and any(
                        is_clean_pass(
                            r.passed,
                            r.is_cheat,
                            r.api_preserved,
                            r.has_unnatural_stub,
                            api_guard,
                        )
                        and r.minimal_diff_score >= 0.85
                        for r in chunk_verified
                    ):
                        break
            if turn == 1 or isinstance(model, WslGpuRepairModel):
                load_s += model.load_weights_s if isinstance(model, WslGpuRepairModel) else 0.0
            device_str = model.device_label
            jit_s += model.last_jit_compile_s
            generate_s += model.last_generate_s
            vram = getattr(model, "peak_vram_mib", None)
            if vram is not None:
                peak_vram_mib = max(peak_vram_mib or 0.0, float(vram))
            full_steps += int(getattr(model, "last_full_steps", 0))
            cached_steps += int(getattr(model, "last_cached_steps", 0))

        candidate_results.extend(turn_results)
        has_clean = any(
            is_clean_pass(r.passed, r.is_cheat, r.api_preserved, r.has_unnatural_stub, api_guard)
            for r in turn_results
        )
        if has_clean or turn == max_turns:
            break

        next_spec = _build_next_turn_prompt(
            language,
            logical_path,
            original_code,
            initial_diag,
            turn_results,
            api_guard=api_guard,
            max_prompt_bytes=None,
        )
        if next_spec is None:
            break
        cur_base_code = next_spec.base_code
        cur_prompt = next_spec.prompt_bytes

    selected = select_best_candidate(candidate_results, api_guard=api_guard)
    total_gen_bytes = sum(r.num_generated_bytes for r in candidate_results)
    unified_diff = (
        format_unified_diff(original_code, selected.patched_code, logical_path)
        if selected is not None
        else ""
    )

    applied = False
    backup_path: Path | None = None
    if selected is None:
        status = "failed"
    elif apply:
        # Defense-in-depth: never write an unverified or cheating candidate.
        assert selected.passed and selected.compile_ok and selected.patch_applied and not selected.is_cheat
        backup_path = atomic_write_text(target, selected.patched_code, backup=backup)
        applied = True
        status = "applied"
    else:
        status = "repaired_dry_run"

    timing = TimingStats(
        initial_check_s=initial_check_s,
        load_weights_s=load_s,
        jit_compile_s=jit_s,
        generate_s=generate_s,
        verify_s=verify_s,
        total_s=time.perf_counter() - t_total0,
        total_generated_bytes=total_gen_bytes,
        peak_vram_mib=peak_vram_mib,
        full_steps=full_steps,
        cached_steps=cached_steps,
    )
    return RepairOutcome(
        file_path=target,
        language=language,
        status=status,
        already_ok=False,
        repaired=selected is not None,
        applied=applied,
        backup_path=backup_path,
        initial_diag=initial_diag,
        selected=selected,
        candidates=tuple(candidate_results),
        unified_diff=unified_diff,
        timing=timing,
        preset=preset_name,
        weights_path=weights_str,
        device=device_str,
        turns_used=turns_used,
    )


@dataclasses.dataclass(frozen=True)
class BatchRepairOutcome:
    """Aggregated outcome of repairing multiple files/directories with a single model load."""

    files: tuple[RepairOutcome, ...]
    elapsed_sec: float
    initial_check_s: float = 0.0
    load_weights_s: float = 0.0
    jit_compile_s: float = 0.0
    generate_s: float = 0.0
    verify_s: float = 0.0
    peak_vram_mib: float | None = None
    model_loads: int = 0
    preset: str | None = None
    weights_path: str | None = None
    device: str | None = None

    @property
    def total(self) -> int:
        return len(self.files)

    @property
    def already_ok(self) -> int:
        return sum(1 for f in self.files if f.status == "already_ok")

    @property
    def repaired(self) -> int:
        return sum(1 for f in self.files if f.status in ("repaired_dry_run", "applied"))

    @property
    def applied(self) -> int:
        return sum(1 for f in self.files if f.status == "applied")

    @property
    def failed(self) -> int:
        return sum(1 for f in self.files if f.status == "failed")

    @property
    def all_ok(self) -> bool:
        return self.failed == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "already_ok": self.already_ok,
            "repaired": self.repaired,
            "applied": self.applied,
            "failed": self.failed,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "model_loads": int(self.model_loads),
            "preset": self.preset,
            "weights_path": self.weights_path,
            "device": self.device,
            "timing": {
                "initial_check_s": round(self.initial_check_s, 4),
                "load_weights_s": round(self.load_weights_s, 4),
                "jit_compile_s": round(self.jit_compile_s, 4),
                "generate_s": round(self.generate_s, 4),
                "verify_s": round(self.verify_s, 4),
                "total_s": round(self.elapsed_sec, 4),
                "peak_vram_mib": round(self.peak_vram_mib, 1) if self.peak_vram_mib is not None else None,
            },
            "files": [f.to_dict() for f in self.files],
        }


def _finalize_file_outcome(
    *,
    target: Path,
    language: str,
    original_code: str,
    initial_diag: str,
    initial_check_s: float,
    candidate_results: Sequence[CandidateResult],
    apply: bool,
    backup: bool,
    load_s: float,
    jit_s: float,
    generate_s: float,
    verify_s: float,
    peak_vram_mib: float | None,
    full_steps: int,
    cached_steps: int,
    preset_name: str | None,
    weights_str: str | None,
    device_str: str | None,
    turns_used: int = 1,
    api_guard: ApiGuardMode = DEFAULT_API_GUARD_MODE,
) -> RepairOutcome:
    selected = select_best_candidate(candidate_results, api_guard=api_guard)
    total_gen_bytes = sum(r.num_generated_bytes for r in candidate_results)
    unified_diff = (
        format_unified_diff(original_code, selected.patched_code, target.name)
        if selected is not None
        else ""
    )
    applied = False
    backup_path: Path | None = None
    if selected is None:
        status = "failed"
    elif apply:
        assert selected.passed and selected.compile_ok and selected.patch_applied and not selected.is_cheat
        backup_path = atomic_write_text(target, selected.patched_code, backup=backup)
        applied = True
        status = "applied"
    else:
        status = "repaired_dry_run"

    return RepairOutcome(
        file_path=target,
        language=language,
        status=status,
        already_ok=False,
        repaired=selected is not None,
        applied=applied,
        backup_path=backup_path,
        initial_diag=initial_diag,
        selected=selected,
        candidates=tuple(candidate_results),
        unified_diff=unified_diff,
        timing=TimingStats(
            initial_check_s=initial_check_s,
            load_weights_s=load_s,
            jit_compile_s=jit_s,
            generate_s=generate_s,
            verify_s=verify_s,
            total_s=initial_check_s + load_s + jit_s + generate_s + verify_s,
            total_generated_bytes=total_gen_bytes,
            peak_vram_mib=peak_vram_mib,
            full_steps=full_steps,
            cached_steps=cached_steps,
        ),
        preset=preset_name,
        weights_path=weights_str,
        device=device_str,
        turns_used=turns_used,
    )


def repair_files(
    file_paths: Sequence[str | Path],
    *,
    model: JaxRepairModel | WslGpuRepairModel | None = None,
    model_factory: Callable[[], JaxRepairModel | WslGpuRepairModel] | None = None,
    generator_fn: CandidateGeneratorFn | None = None,
    k: int = 1,
    adaptive_k: bool = True,
    api_guard: ApiGuardMode = DEFAULT_API_GUARD_MODE,
    span_snap: SpanSnapMode = DEFAULT_SPAN_SNAP_MODE,
    turns: int = 1,
    sample_temperature: float = 0.65,
    seed: int = 42,
    apply: bool = False,
    backup: bool = False,
    early_stop: bool = False,
    check_cmd: str | None = None,
    runner: CommandRunner = default_command_runner,
    compile_timeout: float = 20.0,
    temp_base: str | None = None,
) -> BatchRepairOutcome:
    """Repair multiple `.rs`/`.ts` files or directories with 1 model load & independent per-file apply."""
    t_total0 = time.perf_counter()
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if turns < 1:
        raise ValueError(f"turns must be >= 1, got {turns}")
    if model is None and model_factory is None and generator_fn is None:
        raise ValueError("One of `model`, `model_factory`, or `generator_fn` must be provided")

    targets = collect_repair_targets(file_paths)
    outcomes: list[RepairOutcome | None] = [None] * len(targets)
    failing: list[dict[str, Any]] = []
    total_initial_check_s = 0.0

    # Stage 1: pre-diagnose every target locally; skip ALREADY_OK without touching the model.
    for idx, target in enumerate(targets):
        language = detect_language(target)
        original_code = target.read_text(encoding="utf-8")
        logical_path = target.name
        t_chk0 = time.perf_counter()
        initial_ok, _, initial_diag, _ = check_source_code(
            language,
            original_code,
            logical_path,
            check_cmd=check_cmd,
            runner=runner,
            timeout=compile_timeout,
            temp_base=temp_base,
        )
        chk_s = time.perf_counter() - t_chk0
        total_initial_check_s += chk_s
        if initial_ok:
            outcomes[idx] = RepairOutcome(
                file_path=target,
                language=language,
                status="already_ok",
                already_ok=True,
                repaired=True,
                applied=False,
                backup_path=None,
                initial_diag=initial_diag,
                selected=None,
                candidates=(),
                unified_diff="",
                timing=TimingStats(initial_check_s=chk_s, total_s=chk_s),
                preset=model.paths.preset if model is not None else None,
                weights_path=str(model.paths.weights_path) if model is not None else None,
                device=model.device_label if model is not None else None,
                turns_used=0,
            )
        else:
            failing.append(
                {
                    "idx": idx,
                    "target": target,
                    "language": language,
                    "original_code": original_code,
                    "required_decls": _extract_required_declarations(language, original_code),
                    "initial_diag": initial_diag,
                    "initial_check_s": chk_s,
                    "prompt_bytes": format_repair_prompt(
                        logical_path,
                        original_code,
                        initial_diag,
                        repair_format="hunk",
                    ),
                }
            )

    if not failing:
        return BatchRepairOutcome(
            files=tuple(o for o in outcomes if o is not None),
            elapsed_sec=time.perf_counter() - t_total0,
            initial_check_s=total_initial_check_s,
            model_loads=0,
            preset=model.paths.preset if model is not None else None,
            weights_path=str(model.paths.weights_path) if model is not None else None,
            device=model.device_label if model is not None else None,
        )

    # Stage 2: build/load model ONCE for all failing files.
    model_loads = 0
    if model is None and generator_fn is None:
        assert model_factory is not None
        model = model_factory()
        model_loads = 1
    elif model is not None and isinstance(model, WslGpuRepairModel):
        model_loads = 1

    preset_name = model.paths.preset if model is not None else None
    weights_str = str(model.paths.weights_path) if model is not None else None
    device_str = model.device_label if model is not None else None
    temps = [candidate_temperature(i, sample_temperature) for i in range(k)]
    _ = adaptive_k

    total_load_s = 0.0
    total_jit_s = 0.0
    total_gen_s = 0.0
    total_verify_s = 0.0
    peak_vram_mib: float | None = None

    max_turns = max(1, int(turns))

    if generator_fn is not None:
        for item in failing:
            cur_prompt = item["prompt_bytes"]
            cur_base_code = item["original_code"]
            all_verified: list[CandidateResult] = []
            item_gen_s = 0.0
            item_ver_s = 0.0
            turns_used = 0
            for turn in range(1, max_turns + 1):
                turns_used = turn
                turn_seed = int(seed) + (turn - 1) * 10000
                t_g0 = time.perf_counter()
                raw_cands = list(generator_fn(cur_prompt, k, sample_temperature, turn_seed))
                gen_s = time.perf_counter() - t_g0
                item_gen_s += gen_s
                total_gen_s += gen_s
                t_v0 = time.perf_counter()
                turn_verified = [
                    verify_file_candidate(
                        item["language"],
                        item["target"].name,
                        item["original_code"],
                        dataclasses.replace(cand, index=len(all_verified) + i),
                        required_declarations=item["required_decls"],
                        base_code=cur_base_code,
                        turn=turn,
                        api_guard=api_guard,
                        span_snap=span_snap,
                        check_cmd=check_cmd,
                        runner=runner,
                        compile_timeout=compile_timeout,
                        temp_base=temp_base,
                    )
                    for i, cand in enumerate(raw_cands)
                ]
                ver_s = time.perf_counter() - t_v0
                item_ver_s += ver_s
                total_verify_s += ver_s
                all_verified.extend(turn_verified)
                if select_best_candidate(turn_verified) is not None or turn == max_turns:
                    break
                seed_fail = _select_feedback_seed(turn_verified)
                if seed_fail is None:
                    break
                next_spec = build_turn2_repair_prompt(
                    item["target"].name,
                    item["original_code"],
                    item["initial_diag"],
                    turn1_patch_applied=seed_fail.patch_applied,
                    turn1_patched_code=seed_fail.patched_code,
                    turn1_patch_error=seed_fail.patch_error,
                    turn1_patch_text=seed_fail.patch_text,
                    turn1_is_cheat=seed_fail.is_cheat,
                    turn1_cheat_reasons=seed_fail.cheat_reasons,
                    turn1_compile_diag=seed_fail.normalized_diag,
                    max_prompt_bytes=None,
                )
                cur_base_code = next_spec.base_code
                cur_prompt = next_spec.prompt_bytes
            outcomes[item["idx"]] = _finalize_file_outcome(
                target=item["target"],
                language=item["language"],
                original_code=item["original_code"],
                initial_diag=item["initial_diag"],
                initial_check_s=item["initial_check_s"],
                candidate_results=all_verified,
                apply=apply,
                backup=backup,
                load_s=0.0,
                jit_s=0.0,
                generate_s=item_gen_s,
                verify_s=item_ver_s,
                peak_vram_mib=None,
                full_steps=0,
                cached_steps=0,
                preset_name=preset_name,
                weights_str=weights_str,
                device_str=device_str,
                turns_used=turns_used,
            )
    elif isinstance(model, WslGpuRepairModel):
        # Wave-per-turn WSL2 GPU worker invocations (1 batch per turn across still-failing files).
        active = [
            {
                **item,
                "cur_prompt": item["prompt_bytes"],
                "cur_base_code": item["original_code"],
                "verified_all": [],
                "jit_s": 0.0,
                "gen_s": 0.0,
                "ver_s": 0.0,
                "full_steps": 0,
                "cached_steps": 0,
                "turns_used": 0,
            }
            for item in failing
        ]
        for turn in range(1, max_turns + 1):
            if not active:
                break
            turn_seeds = [int(seed) + (turn - 1) * 10000 + i for i in range(k)]
            model.load_weights_s = 0.0
            model.last_jit_compile_s = 0.0
            model.last_generate_s = 0.0
            model.last_full_steps = 0
            model.last_cached_steps = 0
            model.peak_vram_mib = None
            batch_reqs = [
                (it["cur_prompt"], temps, turn_seeds, len(it["verified_all"])) for it in active
            ]
            all_raw_cands = model.generate_candidates_batch(batch_reqs)
            item_stats = model.last_batch_item_stats

            device_str = model.device_label
            total_load_s += model.load_weights_s
            total_jit_s += model.last_jit_compile_s
            total_gen_s += model.last_generate_s
            if model.peak_vram_mib is not None:
                peak_vram_mib = max(peak_vram_mib or 0.0, float(model.peak_vram_mib))

            next_active: list[dict[str, Any]] = []
            for it, raw_cands, st in zip(active, all_raw_cands, item_stats):
                it["turns_used"] = turn
                it["jit_s"] += float(st.get("jit_compile_s", 0.0))
                it["gen_s"] += float(st.get("generate_s", 0.0))
                it["full_steps"] += int(st.get("full_steps", 0))
                it["cached_steps"] += int(st.get("cached_steps", 0))
                t_v0 = time.perf_counter()
                turn_verified = [
                    verify_file_candidate(
                        it["language"],
                        it["target"].name,
                        it["original_code"],
                        cand,
                        required_declarations=it["required_decls"],
                        base_code=it["cur_base_code"],
                        turn=turn,
                        api_guard=api_guard,
                        span_snap=span_snap,
                        check_cmd=check_cmd,
                        runner=runner,
                        compile_timeout=compile_timeout,
                        temp_base=temp_base,
                    )
                    for cand in raw_cands
                ]
                ver_s = time.perf_counter() - t_v0
                it["ver_s"] += ver_s
                total_verify_s += ver_s
                it["verified_all"].extend(turn_verified)
                if select_best_candidate(turn_verified) is not None or turn == max_turns:
                    outcomes[it["idx"]] = _finalize_file_outcome(
                        target=it["target"],
                        language=it["language"],
                        original_code=it["original_code"],
                        initial_diag=it["initial_diag"],
                        initial_check_s=it["initial_check_s"],
                        candidate_results=it["verified_all"],
                        apply=apply,
                        backup=backup,
                        load_s=0.0,
                        jit_s=it["jit_s"],
                        generate_s=it["gen_s"],
                        verify_s=it["ver_s"],
                        peak_vram_mib=peak_vram_mib,
                        full_steps=it["full_steps"],
                        cached_steps=it["cached_steps"],
                        preset_name=preset_name,
                        weights_str=weights_str,
                        device_str=device_str,
                        turns_used=it["turns_used"],
                    )
                else:
                    seed_fail = _select_feedback_seed(turn_verified)
                    if seed_fail is not None:
                        next_spec = build_turn2_repair_prompt(
                            it["target"].name,
                            it["original_code"],
                            it["initial_diag"],
                            turn1_patch_applied=seed_fail.patch_applied,
                            turn1_patched_code=seed_fail.patched_code,
                            turn1_patch_error=seed_fail.patch_error,
                            turn1_patch_text=seed_fail.patch_text,
                            turn1_is_cheat=seed_fail.is_cheat,
                            turn1_cheat_reasons=seed_fail.cheat_reasons,
                            turn1_compile_diag=seed_fail.normalized_diag,
                            max_prompt_bytes=None,
                        )
                        it["cur_base_code"] = next_spec.base_code
                        it["cur_prompt"] = next_spec.prompt_bytes
                        next_active.append(it)
                    else:
                        outcomes[it["idx"]] = _finalize_file_outcome(
                            target=it["target"],
                            language=it["language"],
                            original_code=it["original_code"],
                            initial_diag=it["initial_diag"],
                            initial_check_s=it["initial_check_s"],
                            candidate_results=it["verified_all"],
                            apply=apply,
                            backup=backup,
                            load_s=0.0,
                            jit_s=it["jit_s"],
                            generate_s=it["gen_s"],
                            verify_s=it["ver_s"],
                            peak_vram_mib=peak_vram_mib,
                            full_steps=it["full_steps"],
                            cached_steps=it["cached_steps"],
                            preset_name=preset_name,
                            weights_str=weights_str,
                            device_str=device_str,
                            turns_used=it["turns_used"],
                        )
            active = next_active
    else:
        assert model is not None
        total_load_s = model.load_weights_s
        for item in failing:
            cur_prompt = item["prompt_bytes"]
            cur_base_code = item["original_code"]
            verified_all: list[CandidateResult] = []
            item_jit_s = 0.0
            item_gen_s = 0.0
            ver_s = 0.0
            item_full_steps = 0
            item_cached_steps = 0
            turns_used = 0
            vram: float | None = None

            for turn in range(1, max_turns + 1):
                turns_used = turn
                turn_seeds = [int(seed) + (turn - 1) * 10000 + i for i in range(k)]
                model.last_jit_compile_s = 0.0
                model.last_generate_s = 0.0
                model.last_full_steps = 0
                model.last_cached_steps = 0
                turn_verified: list[CandidateResult] = []
                bs, _, _ = model._resolve_shapes(len(cur_prompt), k)
                for start in range(0, k, bs):
                    raw_chunk = model.generate_candidates(
                        cur_prompt,
                        temperatures=temps[start : start + bs],
                        seeds=turn_seeds[start : start + bs],
                        start_index=len(verified_all) + start,
                    )
                    t_v0 = time.perf_counter()
                    chunk_verified = [
                        verify_file_candidate(
                            item["language"],
                            item["target"].name,
                            item["original_code"],
                            cand,
                            required_declarations=item["required_decls"],
                            base_code=cur_base_code,
                            turn=turn,
                            api_guard=api_guard,
                            span_snap=span_snap,
                            check_cmd=check_cmd,
                            runner=runner,
                            compile_timeout=compile_timeout,
                            temp_base=temp_base,
                        )
                        for cand in raw_chunk
                    ]
                    ver_s += time.perf_counter() - t_v0
                    turn_verified.extend(chunk_verified)
                    if early_stop and any(
                        r.passed and not r.is_cheat and r.minimal_diff_score >= 0.85
                        for r in chunk_verified
                    ):
                        break
                item_jit_s += model.last_jit_compile_s
                item_gen_s += model.last_generate_s
                item_full_steps += int(getattr(model, "last_full_steps", 0))
                item_cached_steps += int(getattr(model, "last_cached_steps", 0))
                vram_now = getattr(model, "peak_vram_mib", None)
                if vram_now is not None:
                    vram = max(vram or 0.0, float(vram_now))
                verified_all.extend(turn_verified)
                if select_best_candidate(turn_verified) is not None or turn == max_turns:
                    break
                seed_fail = _select_feedback_seed(turn_verified)
                if seed_fail is None:
                    break
                next_spec = build_turn2_repair_prompt(
                    item["target"].name,
                    item["original_code"],
                    item["initial_diag"],
                    turn1_patch_applied=seed_fail.patch_applied,
                    turn1_patched_code=seed_fail.patched_code,
                    turn1_patch_error=seed_fail.patch_error,
                    turn1_patch_text=seed_fail.patch_text,
                    turn1_is_cheat=seed_fail.is_cheat,
                    turn1_cheat_reasons=seed_fail.cheat_reasons,
                    turn1_compile_diag=seed_fail.normalized_diag,
                    max_prompt_bytes=None,
                )
                cur_base_code = next_spec.base_code
                cur_prompt = next_spec.prompt_bytes

            total_jit_s += item_jit_s
            total_gen_s += item_gen_s
            total_verify_s += ver_s
            if vram is not None:
                peak_vram_mib = max(peak_vram_mib or 0.0, float(vram))
            outcomes[item["idx"]] = _finalize_file_outcome(
                target=item["target"],
                language=item["language"],
                original_code=item["original_code"],
                initial_diag=item["initial_diag"],
                initial_check_s=item["initial_check_s"],
                candidate_results=verified_all,
                apply=apply,
                backup=backup,
                load_s=0.0,
                jit_s=item_jit_s,
                generate_s=item_gen_s,
                verify_s=ver_s,
                peak_vram_mib=vram,
                full_steps=item_full_steps,
                cached_steps=item_cached_steps,
                preset_name=preset_name,
                weights_str=weights_str,
                device_str=device_str,
                turns_used=turns_used,
            )

    return BatchRepairOutcome(
        files=tuple(o for o in outcomes if o is not None),
        elapsed_sec=time.perf_counter() - t_total0,
        initial_check_s=total_initial_check_s,
        load_weights_s=total_load_s,
        jit_compile_s=total_jit_s,
        generate_s=total_gen_s,
        verify_s=total_verify_s,
        peak_vram_mib=peak_vram_mib,
        model_loads=model_loads,
        preset=preset_name,
        weights_path=weights_str,
        device=device_str,
    )
