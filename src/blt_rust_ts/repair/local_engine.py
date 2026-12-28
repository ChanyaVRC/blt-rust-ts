"""Local single-file automatic code repair engine with presets and Best-of-K reranking.

Combines:
- Preset & custom `.npz` weight resolution (`rft-r2`, `surgery`, `ortho`, 30M entropy patcher)
- Real compiler diagnostics (`rustc --edition=2021`, `tsc --noEmit --strict`, or `--check-cmd`)
- Compact static-shape `BatchedByteGenerator` local Hunk Diff generation
- Best-of-K Verifier-Rerank (anti-cheat + real compiler re-check + minimal-diff ranking)
- Safe dry-run preview (default) and atomic file apply with optional `.bak` backup
"""

from __future__ import annotations

import contextlib
import dataclasses
import difflib
import os
import re
import shlex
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
from blt_rust_ts.repair.hunk import apply_hunk_patch
from blt_rust_ts.repair.protocol import extract_repair_completion, format_repair_prompt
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
    "rft-r2": {
        "rel_path": "phase4_500m_rft/blt_500m_phase4_rft_weights.npz",
        "description": "Phase 4 RFT Round 2 (Existing64 pass@1 48.4%, pass@4 54.7%, Rust 53.1%, 0-cheat)",
    },
    "surgery": {
        "rel_path": "phase4b_500m_surgery/blt_500m_phase4b_ta_r2_p3c_rloo_weights.npz",
        "description": "Phase 4B Surgery ta_r2_p3c_rloo (Hard64 pass@1 42.2%, highest reward on both benches, 0-cheat)",
    },
    "ortho": {
        "rel_path": "phase4b_500m_surgery/blt_500m_phase4b_ortho_r2_r1_p3c_rloo_weights.npz",
        "description": "Phase 4B Ortho Surgery (highest apply@1 79.7%, best Val BPB, 0-cheat)",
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": str(self.file_path),
            "language": self.language,
            "status": self.status,
            "already_ok": self.already_ok,
            "repaired": self.repaired,
            "applied": self.applied,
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


def resolve_model_paths(
    *,
    preset: str = "rft-r2",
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


def detect_language(file_path: str | Path) -> str:
    """Infer supported source language (`rust` or `typescript`) from file suffix."""
    suffix = Path(file_path).suffix.lower()
    if suffix == ".rs":
        return "rust"
    if suffix in (".ts", ".tsx", ".mts", ".cts"):
        return "typescript"
    raise ValueError(f"Unsupported file extension {suffix!r} for {file_path}; expected .rs or .ts")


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
    check_cmd: str | None = None,
    runner: CommandRunner = default_command_runner,
    compile_timeout: float = 20.0,
    temp_base: str | None = None,
) -> CandidateResult:
    """Apply a Hunk patch strictly, run anti-cheat analysis, and re-compile."""
    apply_res = apply_hunk_patch(original_code, candidate.patch_text)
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
        )

    patched_code = apply_res.patched_code
    cheat = detect_cheats(
        language,
        original_code,
        patched_code,
        required_declarations=required_declarations,
    )
    sim, _, min_diff = compute_minimal_diff_score(original_code, patched_code)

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
        )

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
        passed=compile_ok,
        minimal_diff_score=round(min_diff, 4),
        similarity_to_buggy=round(sim, 4),
        error_count=error_count,
        warning_count=warning_count,
        normalized_diag=norm_diag,
        patched_code=patched_code,
    )


def select_best_candidate(results: Sequence[CandidateResult]) -> CandidateResult | None:
    """Pick the best passing, 0-cheat candidate ranked by highest `minimal_diff_score` then earliest index."""
    eligible = [
        r for r in results if r.passed and r.compile_ok and r.patch_applied and not r.is_cheat
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (r.minimal_diff_score, -r.index))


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
    ) -> None:
        import jax
        from flax import nnx

        from blt_rust_ts.model.config import load_train_config
        from blt_rust_ts.patcher import ByteEntropyModel
        from blt_rust_ts.repack import load_params_npz
        from blt_rust_ts.train import build_model, detect_recommended_dtype

        t0 = time.perf_counter()
        self.paths = paths
        self.cache_dir = configure_jax_compilation_cache(cache_dir, enabled=enable_cache)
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

        abstract_m = nnx.eval_shape(lambda: build_model(cfg))
        template = nnx.to_pure_dict(nnx.state(abstract_m, nnx.Param))
        self.params = load_params_npz(paths.weights_path, template)

        self.ent_cfg = None
        self.ent_params = None
        if paths.entropy_weights_path is not None:
            ent_cfg = load_train_config(paths.entropy_config_path).entropy_model
            ent_cfg.dtype = resolved_dtype
            ent_cfg.attention_impl = attention_impl
            abstract_ent = nnx.eval_shape(lambda: ByteEntropyModel(ent_cfg, rngs=nnx.Rngs(0)))
            ent_template = nnx.to_pure_dict(nnx.state(abstract_ent, nnx.Param))
            self.ent_params = load_params_npz(paths.entropy_weights_path, ent_template)
            self.ent_cfg = ent_cfg

        self.load_weights_s = time.perf_counter() - t0
        self._generators: dict[tuple[int, int, int], Any] = {}
        self.last_jit_compile_s: float = 0.0
        self.last_generate_s: float = 0.0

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
        )
        self.last_generate_s += time.perf_counter() - t_gen0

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


def repair_file(
    file_path: str | Path,
    *,
    model: JaxRepairModel | None = None,
    model_factory: Callable[[], JaxRepairModel] | None = None,
    generator_fn: CandidateGeneratorFn | None = None,
    k: int = 1,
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
    """Run end-to-end single-file diagnosis, Hunk generation, Best-of-K verification, and safe apply."""
    t_total0 = time.perf_counter()
    target = Path(file_path)
    if not target.is_file():
        raise FileNotFoundError(f"Target source file not found: {target}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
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
        )

    if model is None and model_factory is not None:
        model = model_factory()
        preset_name = model.paths.preset
        weights_str = str(model.paths.weights_path)
        device_str = model.device_label
        load_s = model.load_weights_s

    prompt_bytes = format_repair_prompt(
        logical_path,
        original_code,
        initial_diag,
        repair_format="hunk",
    )

    candidate_results: list[CandidateResult] = []
    jit_s = 0.0
    generate_s = 0.0
    verify_s = 0.0

    if generator_fn is not None:
        t_g0 = time.perf_counter()
        raw_cands = list(generator_fn(prompt_bytes, k, sample_temperature, seed))
        generate_s = time.perf_counter() - t_g0

        t_v0 = time.perf_counter()
        for cand in raw_cands:
            candidate_results.append(
                verify_file_candidate(
                    language,
                    logical_path,
                    original_code,
                    cand,
                    required_declarations=required_decls,
                    check_cmd=check_cmd,
                    runner=runner,
                    compile_timeout=compile_timeout,
                    temp_base=temp_base,
                )
            )
        verify_s = time.perf_counter() - t_v0
    else:
        assert model is not None
        model.last_jit_compile_s = 0.0
        model.last_generate_s = 0.0
        temps = [0.0] + [float(sample_temperature)] * (k - 1)
        seeds = [int(seed) + i for i in range(k)]
        bs, _, _ = model._resolve_shapes(len(prompt_bytes), k)
        for start in range(0, k, bs):
            batch_temps = temps[start : start + bs]
            batch_seeds = seeds[start : start + bs]
            raw_chunk = model.generate_candidates(
                prompt_bytes,
                temperatures=batch_temps,
                seeds=batch_seeds,
                start_index=start,
            )
            t_v0 = time.perf_counter()
            chunk_verified = [
                verify_file_candidate(
                    language,
                    logical_path,
                    original_code,
                    cand,
                    required_declarations=required_decls,
                    check_cmd=check_cmd,
                    runner=runner,
                    compile_timeout=compile_timeout,
                    temp_base=temp_base,
                )
                for cand in raw_chunk
            ]
            verify_s += time.perf_counter() - t_v0
            candidate_results.extend(chunk_verified)
            if early_stop and any(
                r.passed and not r.is_cheat and r.minimal_diff_score >= 0.85 for r in chunk_verified
            ):
                break
        jit_s = model.last_jit_compile_s
        generate_s = model.last_generate_s

    selected = select_best_candidate(candidate_results)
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
    )
