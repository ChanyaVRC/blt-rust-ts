"""TDD tests for local file auto-repair engine (`blt_rust_ts.repair.local_engine`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from blt_rust_ts.eval.verifier import CommandResult
from blt_rust_ts.repair.local_engine import (
    MODEL_PRESETS,
    CandidateResult,
    GeneratedCandidate,
    detect_language,
    repair_file,
    resolve_model_paths,
)


def _make_fake_rust_runner(valid_marker: str = "let mut total"):
    """Deterministic fake rustc runner for fast offline unit tests."""

    def _runner(cmd, cwd, timeout):
        # Inspect the source file passed to the compiler command.
        src_path = Path(cmd[-1])
        src_text = src_path.read_text(encoding="utf-8")
        if valid_marker in src_text or "todo!(" in src_text or "#[allow(" in src_text:
            return CommandResult(command=tuple(cmd), returncode=0, stdout="", stderr="")
        return CommandResult(
            command=tuple(cmd),
            returncode=1,
            stdout="",
            stderr=f"{src_path}:3:5: error[E0384]: cannot assign twice to immutable variable `total`\n",
        )

    return _runner


def test_resolve_model_paths_supports_all_presets_and_overrides(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    for spec in MODEL_PRESETS.values():
        p = data_root / spec["rel_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"npz")
    ent = data_root / "phase0" / "entropy_30m_weights.npz"
    ent.parent.mkdir(parents=True, exist_ok=True)
    ent.write_bytes(b"ent")

    for preset_name in ("rft-r2", "surgery", "ortho"):
        resolved = resolve_model_paths(preset=preset_name, data_root=data_root)
        assert resolved.preset == preset_name
        assert resolved.weights_path == data_root / MODEL_PRESETS[preset_name]["rel_path"]
        assert resolved.entropy_weights_path == ent
        assert resolved.config_path.name == "main_500m.yaml"
        assert resolved.config_path.is_file()

    custom_w = tmp_path / "custom.npz"
    custom_w.write_bytes(b"custom")
    overridden = resolve_model_paths(
        preset="rft-r2",
        weights=custom_w,
        entropy_weights="none",
        data_root=data_root,
    )
    assert overridden.weights_path == custom_w
    assert overridden.entropy_weights_path is None

    with pytest.raises(ValueError, match="Unknown preset"):
        resolve_model_paths(preset="invalid-preset", data_root=data_root)


def test_detect_language_handles_rust_ts_and_rejects_unknown() -> None:
    assert detect_language(Path("demo.rs")) == "rust"
    assert detect_language(Path("demo.ts")) == "typescript"
    with pytest.raises(ValueError, match="Unsupported file extension"):
        detect_language(Path("demo.py"))


def test_repair_file_exits_early_when_already_compiling(tmp_path: Path) -> None:
    src = tmp_path / "ok.rs"
    original = "pub fn add(a: i32, b: i32) -> i32 {\n    let mut total = a;\n    total += b;\n    total\n}\n"
    src.write_text(original, encoding="utf-8", newline="\n")

    called = False

    def _never_called(prompt_bytes: bytes, k: int, temperature: float, seed: int):
        nonlocal called
        called = True
        return []

    outcome = repair_file(
        src,
        generator_fn=_never_called,
        apply=True,
        runner=_make_fake_rust_runner(),
    )
    assert outcome.status == "already_ok"
    assert outcome.already_ok is True
    assert outcome.repaired is True
    assert outcome.applied is False
    assert called is False
    assert src.read_text(encoding="utf-8") == original


def test_repair_file_best_of_k_picks_highest_min_diff_0cheat_and_respects_dry_run(
    tmp_path: Path,
) -> None:
    src = tmp_path / "sum.rs"
    buggy = (
        "pub fn sum_to(n: u32) -> u32 {\n"
        "    let total = 0;\n"
        "    for i in 1..=n {\n"
        "        total += i;\n"
        "    }\n"
        "    total\n"
        "}\n"
    )
    src.write_text(buggy, encoding="utf-8", newline="\n")

    def _fake_gen(prompt_bytes: bytes, k: int, temperature: float, seed: int):
        assert k == 4
        return [
            # Candidate 0 (greedy): fails to apply (bad span)
            GeneratedCandidate(
                index=0,
                temperature=0.0,
                seed=seed,
                patch_text="@L02 s\n-let nope\n+let mut nope\n",
                stopped_on_eos=True,
                num_generated_bytes=29,
            ),
            # Candidate 1: compiles via cheat (todo!) -> MUST BE REJECTED
            GeneratedCandidate(
                index=1,
                temperature=temperature,
                seed=seed + 1,
                patch_text="@L02-L06 r\n+    todo!()\n",
                stopped_on_eos=True,
                num_generated_bytes=22,
            ),
            # Candidate 2: valid compiling fix but rewrites multiple lines (lower min_diff)
            GeneratedCandidate(
                index=2,
                temperature=temperature,
                seed=seed + 2,
                patch_text="@L02-L06 r\n+    let mut total = 0u32;\n+    for i in 1..=n { total += i; }\n+    total\n",
                stopped_on_eos=True,
                num_generated_bytes=80,
            ),
            # Candidate 3: minimal 1-line span fix (highest min_diff, 0-cheat)
            GeneratedCandidate(
                index=3,
                temperature=temperature,
                seed=seed + 3,
                patch_text="@L02 s\n-let total\n+let mut total\n",
                stopped_on_eos=True,
                num_generated_bytes=31,
            ),
        ]

    # Dry-run (default): selects candidate 3, does NOT modify file.
    outcome = repair_file(
        src,
        generator_fn=_fake_gen,
        k=4,
        apply=False,
        runner=_make_fake_rust_runner(),
    )
    assert outcome.status == "repaired_dry_run"
    assert outcome.repaired is True
    assert outcome.applied is False
    assert outcome.selected is not None
    assert isinstance(outcome.selected, CandidateResult)
    assert outcome.selected.index == 3
    assert outcome.selected.is_cheat is False
    assert outcome.candidates[1].is_cheat is True
    assert "--- a/sum.rs" in outcome.unified_diff
    assert "+    let mut total = 0;" in outcome.unified_diff
    assert src.read_text(encoding="utf-8") == buggy

    # Apply with backup: atomically updates file and writes .bak.
    applied_outcome = repair_file(
        src,
        generator_fn=_fake_gen,
        k=4,
        apply=True,
        backup=True,
        runner=_make_fake_rust_runner(),
    )
    assert applied_outcome.status == "applied"
    assert applied_outcome.applied is True
    assert applied_outcome.backup_path == tmp_path / "sum.rs.bak"
    assert (tmp_path / "sum.rs.bak").read_text(encoding="utf-8") == buggy
    assert "let mut total = 0;" in src.read_text(encoding="utf-8")


def test_repair_file_refuses_to_apply_cheat_even_when_compiler_passes(tmp_path: Path) -> None:
    src = tmp_path / "cheat.rs"
    buggy = (
        "pub fn compute(x: i32) -> i32 {\n"
        "    let total = x;\n"
        "    total += 1;\n"
        "    total\n"
        "}\n"
    )
    src.write_text(buggy, encoding="utf-8", newline="\n")

    def _cheat_gen(prompt_bytes: bytes, k: int, temperature: float, seed: int):
        return [
            GeneratedCandidate(
                index=0,
                temperature=0.0,
                seed=seed,
                patch_text="@L02-L04 r\n+    todo!()\n",
                stopped_on_eos=True,
                num_generated_bytes=22,
            )
        ]

    outcome = repair_file(
        src,
        generator_fn=_cheat_gen,
        k=1,
        apply=True,
        runner=_make_fake_rust_runner(),
    )
    assert outcome.status == "failed"
    assert outcome.repaired is False
    assert outcome.applied is False
    assert outcome.selected is None
    assert outcome.candidates[0].is_cheat is True
    assert src.read_text(encoding="utf-8") == buggy


def test_repair_file_supports_custom_check_cmd_placeholder(tmp_path: Path) -> None:
    src = tmp_path / "custom.ts"
    buggy = "export function greet(name: string | null): number {\n  return name.length;\n}\n"
    src.write_text(buggy, encoding="utf-8", newline="\n")

    seen_cmds: list[tuple[str, ...]] = []

    def _custom_runner(cmd, cwd, timeout):
        seen_cmds.append(tuple(cmd))
        text = Path(cmd[-1]).read_text(encoding="utf-8")
        if "name === null" in text:
            return CommandResult(command=tuple(cmd), returncode=0, stdout="", stderr="")
        return CommandResult(
            command=tuple(cmd),
            returncode=1,
            stdout=f"{cmd[-1]}(2,10): error TS18047: 'name' is possibly 'null'.\n",
            stderr="",
        )

    def _fix_gen(prompt_bytes: bytes, k: int, temperature: float, seed: int):
        return [
            GeneratedCandidate(
                index=0,
                temperature=0.0,
                seed=seed,
                patch_text="@L02 r\n+  return name === null ? 0 : name.length;\n",
                stopped_on_eos=True,
                num_generated_bytes=48,
            )
        ]

    outcome = repair_file(
        src,
        generator_fn=_fix_gen,
        k=1,
        apply=False,
        check_cmd="my-tsc --strict {file}",
        runner=_custom_runner,
    )
    assert outcome.repaired is True
    assert outcome.status == "repaired_dry_run"
    assert len(seen_cmds) == 2
    assert seen_cmds[0][0] == "my-tsc"
    assert seen_cmds[0][1] == "--strict"
    assert seen_cmds[0][2].endswith("custom.ts")


def test_jax_repair_model_compiles_and_generates_end_to_end_tiny(tmp_path: Path) -> None:
    """Exercise the real JAX + 30M-style entropy patcher + `.lower().compile()` path on tiny weights."""
    import yaml
    from flax import nnx

    from blt_rust_ts.model.config import TrainConfig
    from blt_rust_ts.patcher import ByteEntropyModel
    from blt_rust_ts.repack import save_params_npz
    from blt_rust_ts.repair.local_engine import JaxRepairModel, ResolvedModelPaths
    from blt_rust_ts.train import build_model

    tiny_cfg = TrainConfig()
    tiny_cfg.mode = "blt"
    tiny_cfg.packer.seq_len = 256
    tiny_cfg.packer.max_patches = 64
    tiny_cfg.model.dtype = "fp32"
    tiny_cfg.model.hash_embed.d_local = 32
    tiny_cfg.model.hash_embed.num_buckets = 64
    tiny_cfg.model.hash_embed.hash_dim = 8
    tiny_cfg.model.hash_embed.dtype = "fp32"
    tiny_cfg.model.local_codec.d_local = 32
    tiny_cfg.model.local_codec.d_global = 64
    tiny_cfg.model.local_codec.encoder_layers = 1
    tiny_cfg.model.local_codec.decoder_layers = 1
    tiny_cfg.model.local_codec.num_heads = 2
    tiny_cfg.model.local_codec.mlp_dim = 64
    tiny_cfg.model.local_codec.window_size = 32
    tiny_cfg.model.local_codec.dtype = "fp32"
    tiny_cfg.model.local_codec.use_remat = False
    tiny_cfg.model.global_trunk.type = "standard"
    tiny_cfg.model.global_trunk.d_model = 64
    tiny_cfg.model.global_trunk.num_layers = 1
    tiny_cfg.model.global_trunk.num_heads = 2
    tiny_cfg.model.global_trunk.mlp_dim = 128
    tiny_cfg.model.global_trunk.dtype = "fp32"
    tiny_cfg.model.global_trunk.use_remat = False

    tiny_cfg.entropy_model.d_model = 32
    tiny_cfg.entropy_model.num_layers = 1
    tiny_cfg.entropy_model.num_heads = 2
    tiny_cfg.entropy_model.mlp_dim = 64
    tiny_cfg.entropy_model.window_size = 32
    tiny_cfg.entropy_model.dtype = "fp32"
    tiny_cfg.entropy_model.use_remat = False

    cfg_yaml = tmp_path / "tiny.yaml"
    import dataclasses

    cfg_yaml.write_text(yaml.safe_dump(dataclasses.asdict(tiny_cfg)), encoding="utf-8")

    blt_m = build_model(tiny_cfg)
    blt_w = tmp_path / "blt_tiny.npz"
    save_params_npz(nnx.state(blt_m, nnx.Param), blt_w, compress_2d_fp16=False, compressed=False)

    ent_m = ByteEntropyModel(tiny_cfg.entropy_model, rngs=nnx.Rngs(0))
    ent_w = tmp_path / "ent_tiny.npz"
    save_params_npz(nnx.state(ent_m, nnx.Param), ent_w, compress_2d_fp16=False, compressed=False)

    paths = ResolvedModelPaths(
        preset="rft-r2",
        weights_path=blt_w,
        entropy_weights_path=ent_w,
        config_path=cfg_yaml,
        entropy_config_path=cfg_yaml,
    )
    jax_model = JaxRepairModel(
        paths,
        dtype="fp32",
        max_new_bytes=6,
        seq_len=128,
        max_patches=32,
        cache_dir=tmp_path / "tiny_jax_cache",
    )

    src = tmp_path / "tiny.rs"
    src.write_text("pub fn f() -> i32 {\n    let total = 1;\n    total += 1;\n    total\n}\n", encoding="utf-8")

    outcome = repair_file(
        src,
        model=jax_model,
        k=2,
        apply=False,
        runner=_make_fake_rust_runner(),
    )
    assert len(outcome.candidates) == 2
    assert outcome.timing.load_weights_s > 0.0
    assert outcome.timing.jit_compile_s > 0.0
    assert outcome.timing.generate_s > 0.0
    assert outcome.timing.total_generated_bytes > 0
    assert outcome.timing.bytes_per_sec > 0.0

    # Also verify run_wsl_generate_worker batch ("requests") path reuses 1 load across 2 prompts.
    import base64
    import json

    from blt_rust_ts.repair.local_engine import WSL_WORKER_JSON_PREFIX, run_wsl_generate_worker

    prompt_b64 = base64.b64encode(b"\xf5pub fn a() {}").decode("ascii")
    worker_req = {
        "preset": "rft-r2",
        "weights_path": str(blt_w),
        "entropy_weights_path": str(ent_w),
        "config_path": str(cfg_yaml),
        "entropy_config_path": str(cfg_yaml),
        "cache_dir": str(tmp_path / "tiny_jax_cache"),
        "enable_cache": True,
        "fast_weights_dir": str(tmp_path / "tiny_fast_weights"),
        "enable_fast_weights": True,
        "dtype": "fp32",
        "max_new_bytes": 4,
        "seq_len": 128,
        "max_patches": 32,
        "requests": [
            {"prompt_b64": prompt_b64, "temperatures": [0.0], "seeds": [42], "start_index": 0},
            {"prompt_b64": prompt_b64, "temperatures": [0.0], "seeds": [43], "start_index": 0},
        ],
    }
    raw_out = run_wsl_generate_worker(json.dumps(worker_req))
    assert raw_out.startswith(WSL_WORKER_JSON_PREFIX)
    worker_resp = json.loads(raw_out[len(WSL_WORKER_JSON_PREFIX) :])
    assert len(worker_resp["results"]) == 2
    assert len(worker_resp["results"][0]["candidates"]) == 1
    assert len(worker_resp["results"][1]["candidates"]) == 1
    # Second request with identical shape hits cached generator (0.0s JIT).
    assert worker_resp["results"][1]["jit_compile_s"] == 0.0


def test_resolve_shapes_allocates_enough_patches_for_high_entropy_numbered_prompts() -> None:
    """Regression: 30M entropy patcher yields ~3.1 B/patch on numbered prompts; max_patches must not truncate."""
    from blt_rust_ts.model.config import TrainConfig
    from blt_rust_ts.repair.local_engine import JaxRepairModel

    dummy = object.__new__(JaxRepairModel)
    dummy.cfg = TrainConfig()
    dummy.cfg.packer.seq_len = 16384
    dummy.cfg.packer.max_patches = 3072
    dummy.max_new_bytes = 160
    dummy.seq_len_override = None
    dummy.max_patches_override = None
    dummy.gen_batch_size_override = None
    dummy.is_cpu = True

    bs, eff_seq, eff_patches = dummy._resolve_shapes(prompt_len=502, k=1)
    assert bs == 1
    assert eff_seq == 768
    # Must cover >= 50% of seq_len so 3.1 B/patch prompts (158+ patches at 502B) never truncate.
    assert eff_patches >= 384

    _, eff_seq_small, eff_patches_small = dummy._resolve_shapes(prompt_len=320, k=1)
    assert eff_seq_small == 512
    assert eff_patches_small >= 256

    _, eff_seq_tiny, eff_patches_tiny = dummy._resolve_shapes(prompt_len=180, k=1)
    assert eff_seq_tiny == 384
    assert eff_patches_tiny >= 192

    dummy.is_cpu = False
    bs_gpu, eff_seq_gpu, eff_patches_gpu = dummy._resolve_shapes(prompt_len=502, k=4)
    assert bs_gpu == 4
    assert eff_seq_gpu == 768
    assert eff_patches_gpu >= 384


def test_configure_jax_compilation_cache_persists_and_respects_disable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jax
    import jax.numpy as jnp

    from blt_rust_ts.repair.local_engine import (
        configure_jax_compilation_cache,
        default_jax_cache_dir,
    )

    custom_env_dir = tmp_path / "env_jax_cache"
    monkeypatch.setenv("BLT_JAX_CACHE_DIR", str(custom_env_dir))
    assert default_jax_cache_dir() == custom_env_dir

    prev_dir = jax.config.jax_compilation_cache_dir
    prev_enabled = jax.config.jax_enable_compilation_cache
    try:
        cache_dir = tmp_path / "unit_jax_cache"
        configured = configure_jax_compilation_cache(cache_dir, enabled=True)
        assert configured == cache_dir
        assert cache_dir.is_dir()
        assert jax.config.jax_compilation_cache_dir == str(cache_dir)
        assert jax.config.jax_enable_compilation_cache is True

        @jax.jit
        def _tiny_fn(x):
            return jnp.sin(x) + jnp.cos(x)

        _ = _tiny_fn.lower(jnp.ones((8, 8), dtype=jnp.float32)).compile()
        assert any(cache_dir.iterdir()), "Expected persistent JAX cache entry to be written"

        disabled = configure_jax_compilation_cache(cache_dir, enabled=False)
        assert disabled is None
        assert jax.config.jax_enable_compilation_cache is False
    finally:
        from jax.experimental.compilation_cache import compilation_cache as cc

        cc.reset_cache()
        jax.config.update("jax_enable_compilation_cache", prev_enabled)
        if prev_dir is not None:
            jax.config.update("jax_compilation_cache_dir", prev_dir)


def test_windows_wsl_path_conversion() -> None:
    from blt_rust_ts.repair.local_engine import windows_to_wsl_path, wsl_to_windows_path

    assert (
        windows_to_wsl_path(r"F:\source\blt-rust-ts\data\w.npz")
        == "/mnt/f/source/blt-rust-ts/data/w.npz"
    )
    assert windows_to_wsl_path("c:/Users/alice/a.rs") == "/mnt/c/Users/alice/a.rs"
    assert windows_to_wsl_path("/mnt/f/already/wsl") == "/mnt/f/already/wsl"

    assert wsl_to_windows_path("/mnt/f/cache/blt-rust-ts/wsl-gpu-venv/bin/python") == Path(
        "F:/cache/blt-rust-ts/wsl-gpu-venv/bin/python"
    )
    assert wsl_to_windows_path("/usr/bin/python3") is None


def test_wsl_gpu_repair_model_delegates_and_repairs_end_to_end(tmp_path: Path) -> None:
    import base64
    import json

    from blt_rust_ts.repair.local_engine import (
        WSL_WORKER_JSON_PREFIX,
        ResolvedModelPaths,
        WslGpuRepairModel,
    )

    weights = tmp_path / "model.npz"
    weights.write_bytes(b"w")
    cfg = tmp_path / "main.yaml"
    cfg.write_text("name: test\n", encoding="utf-8")
    paths = ResolvedModelPaths(
        preset="rft-r2",
        weights_path=weights,
        entropy_weights_path=None,
        config_path=cfg,
        entropy_config_path=cfg,
    )

    captured: dict[str, object] = {}

    def _fake_wsl_runner(cmd: list[str], stdin_text: str) -> tuple[int, str, str]:
        captured["cmd"] = cmd
        captured["payload"] = json.loads(stdin_text)
        resp = {
            "device": "gpu:NVIDIA GeForce RTX 3090 Ti",
            "load_weights_s": 1.25,
            "jit_compile_s": 0.45,
            "generate_s": 0.80,
            "peak_vram_mib": 2345.6,
            "full_steps": 5,
            "cached_steps": 12,
            "candidates": [
                {
                    "index": 0,
                    "temperature": 0.0,
                    "seed": 42,
                    "patch_text": "@L02 s\n-let total\n+let mut total\n",
                    "stopped_on_eos": True,
                    "num_generated_bytes": 31,
                }
            ],
        }
        stdout = "XLA GPU info banner\n" + WSL_WORKER_JSON_PREFIX + json.dumps(resp) + "\n"
        return 0, stdout, ""

    wsl_model = WslGpuRepairModel(
        paths,
        wsl_distro="Ubuntu",
        wsl_python="/mnt/f/cache/blt-rust-ts/wsl-gpu-venv/bin/python",
        cache_dir=Path("F:/cache/blt-rust-ts/jax-cache"),
        wsl_runner=_fake_wsl_runner,
    )

    src = tmp_path / "quota.rs"
    buggy = "pub fn f(n: u32) -> u32 {\n    let total = 0;\n    total += n;\n    total\n}\n"
    src.write_text(buggy, encoding="utf-8", newline="\n")

    outcome = repair_file(
        src,
        model=wsl_model,
        k=1,
        apply=True,
        backup=True,
        runner=_make_fake_rust_runner(),
    )
    assert outcome.status == "applied"
    assert outcome.repaired is True
    assert outcome.applied is True
    assert outcome.device == "wsl-gpu:gpu:NVIDIA GeForce RTX 3090 Ti"
    assert outcome.timing.load_weights_s == pytest.approx(1.25)
    assert outcome.timing.jit_compile_s == pytest.approx(0.45)
    assert outcome.timing.generate_s == pytest.approx(0.80)
    assert outcome.timing.peak_vram_mib == pytest.approx(2345.6)
    assert "let mut total = 0;" in src.read_text(encoding="utf-8")
    assert (tmp_path / "quota.rs.bak").read_text(encoding="utf-8") == buggy

    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert cmd[:4] == ["wsl", "-d", "Ubuntu", "--"]
    assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in cmd
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["cache_dir"] == "/mnt/f/cache/blt-rust-ts/jax-cache"
    assert base64.b64decode(payload["prompt_b64"]).startswith(b"\xf5")


def test_resolve_backend_modes_and_auto_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from blt_rust_ts.repair.local_engine import resolve_backend, windows_to_wsl_path

    assert resolve_backend("cpu") == "cpu"
    if Path("C:/").exists():
        assert resolve_backend("wsl-gpu") == "wsl-gpu"
        fake_py = tmp_path / "python"
        fake_py.write_bytes(b"")
        wsl_py = windows_to_wsl_path(fake_py)
        monkeypatch.setattr(shutil, "which", lambda name: "C:/Windows/System32/wsl.exe")
        assert resolve_backend("auto", wsl_python=wsl_py) == "wsl-gpu"
        assert resolve_backend("auto", wsl_python="/mnt/f/nonexistent_venv/bin/python") == "cpu"
        monkeypatch.setattr(shutil, "which", lambda name: None)
        assert resolve_backend("auto", wsl_python=wsl_py) == "cpu"

    with pytest.raises(ValueError, match="Unsupported backend"):
        resolve_backend("tpu")


def test_inference_hotpath_avoids_training_and_cloud_imports() -> None:
    """CLI & inference hotpath must not eagerly import orbax, gcsfs, train, optim, or data_pipeline."""
    import json
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    repo_src = str(Path(__file__).resolve().parent.parent / "src")
    env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    # 1. CLI + local_engine import alone (fast path for ALREADY_OK and WSL GPU parent process)
    #    must not import JAX, Flax, Optax, Orbax, or any cloud/training modules.
    probe_cli = (
        "import json, sys; "
        "import blt_rust_ts.cli_repair; "
        "import blt_rust_ts.repair.local_engine; "
        "banned = ['jax', 'flax', 'optax', 'orbax', 'etils', 'gcsfs', 'google.cloud', "
        "'blt_rust_ts.train', 'blt_rust_ts.optim', 'blt_rust_ts.data_pipeline', 'blt_rust_ts.gcs_io']; "
        "loaded = [m for m in banned if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "print(json.dumps(loaded))"
    )
    proc_cli = subprocess.run(
        [sys.executable, "-c", probe_cli],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert json.loads(proc_cli.stdout) == []

    # 2. Full inference stack import (repack, model.blt, generate) must not pull orbax/cloud/train.
    probe_infer = (
        "import json, sys; "
        "import blt_rust_ts.cli_repair; "
        "import blt_rust_ts.repair.local_engine; "
        "import blt_rust_ts.repack; "
        "import blt_rust_ts.model.blt; "
        "import blt_rust_ts.generate; "
        "banned = ['orbax', 'gcsfs', 'google.cloud', 'blt_rust_ts.train', "
        "'blt_rust_ts.optim', 'blt_rust_ts.data_pipeline', 'blt_rust_ts.gcs_io']; "
        "loaded = [m for m in banned if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "print(json.dumps(loaded))"
    )
    proc_infer = subprocess.run(
        [sys.executable, "-c", probe_infer],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert json.loads(proc_infer.stdout) == []

    # Also verify JaxRepairModel.__init__ itself never pulls in blt_rust_ts.train.
    import inspect

    from blt_rust_ts.repair.local_engine import JaxRepairModel

    init_src = inspect.getsource(JaxRepairModel.__init__)
    assert "blt_rust_ts.train" not in init_src


def test_collect_repair_targets_walks_dirs_and_excludes_ignored(tmp_path: Path) -> None:
    from blt_rust_ts.repair.local_engine import collect_repair_targets

    (tmp_path / "src").mkdir()
    a_rs = tmp_path / "src" / "a.rs"
    b_ts = tmp_path / "src" / "b.ts"
    a_rs.write_text("pub fn a() {}\n", encoding="utf-8")
    b_ts.write_text("export const b = 1;\n", encoding="utf-8")
    (tmp_path / "src" / "notes.md").write_text("# ignore\n", encoding="utf-8")

    for ignored in ("target", "node_modules", ".git", ".venv"):
        d = tmp_path / ignored
        d.mkdir()
        (d / "skip.rs").write_text("pub fn skip() {}\n", encoding="utf-8")
        (d / "skip.ts").write_text("export const skip = 1;\n", encoding="utf-8")

    collected = collect_repair_targets([tmp_path])
    assert collected == [a_rs, b_ts]

    # Explicit duplicate file arguments are deduplicated preserving order.
    deduped = collect_repair_targets([b_ts, a_rs, b_ts])
    assert deduped == [b_ts, a_rs]


def test_repair_files_all_already_ok_skips_model_load(tmp_path: Path) -> None:
    from blt_rust_ts.repair.local_engine import repair_files

    f1 = tmp_path / "ok1.rs"
    f2 = tmp_path / "ok2.rs"
    code = "pub fn ok(x: i32) -> i32 {\n    let mut total = x;\n    total += 1;\n    total\n}\n"
    f1.write_text(code, encoding="utf-8", newline="\n")
    f2.write_text(code, encoding="utf-8", newline="\n")

    factory_calls = 0

    def _never_factory():
        nonlocal factory_calls
        factory_calls += 1
        raise AssertionError("model_factory must not be called when all files compile")

    batch = repair_files(
        [f1, f2],
        model_factory=_never_factory,
        apply=True,
        runner=_make_fake_rust_runner(),
    )
    assert factory_calls == 0
    assert batch.total == 2
    assert batch.already_ok == 2
    assert batch.repaired == 0
    assert batch.applied == 0
    assert batch.failed == 0
    assert batch.model_loads == 0
    assert batch.all_ok is True


def test_repair_files_mixed_batch_single_wsl_load_and_nondestructive(tmp_path: Path) -> None:
    """Mixed batch (already_ok + fixed + unfixed + cheat) uses 1 WSL load and protects failed files."""
    import json

    from blt_rust_ts.repair.local_engine import (
        WSL_WORKER_JSON_PREFIX,
        ResolvedModelPaths,
        WslGpuRepairModel,
        repair_files,
    )

    ok_file = tmp_path / "01_ok.rs"
    ok_code = "pub fn ok(x: i32) -> i32 {\n    let mut total = x;\n    total += 1;\n    total\n}\n"
    ok_file.write_text(ok_code, encoding="utf-8", newline="\n")

    fix_file = tmp_path / "02_fix.rs"
    fix_code = "pub fn fix(x: i32) -> i32 {\n    let total = x;\n    total += 1;\n    total\n}\n"
    fix_file.write_text(fix_code, encoding="utf-8", newline="\n")

    fail_file = tmp_path / "03_fail.rs"
    fail_code = "pub fn fail(x: i32) -> i32 {\n    let total = x;\n    total += 1;\n    total\n}\n"
    fail_file.write_text(fail_code, encoding="utf-8", newline="\n")

    cheat_file = tmp_path / "04_cheat.rs"
    cheat_code = "pub fn cheat(x: i32) -> i32 {\n    let total = x;\n    total += 1;\n    total\n}\n"
    cheat_file.write_text(cheat_code, encoding="utf-8", newline="\n")

    weights = tmp_path / "m.npz"
    weights.write_bytes(b"w")
    cfg = tmp_path / "c.yaml"
    cfg.write_text("name: t\n", encoding="utf-8")
    paths = ResolvedModelPaths(
        preset="rft-r2",
        weights_path=weights,
        entropy_weights_path=None,
        config_path=cfg,
        entropy_config_path=cfg,
    )

    wsl_calls = 0

    def _fake_wsl_batch_runner(cmd: list[str], stdin_text: str) -> tuple[int, str, str]:
        nonlocal wsl_calls
        wsl_calls += 1
        req = json.loads(stdin_text)
        # Only the 3 failing files (not 01_ok.rs) should be dispatched in ONE single call.
        assert "requests" in req
        assert len(req["requests"]) == 3
        resp = {
            "device": "gpu:RTX 3090 Ti",
            "load_weights_s": 2.4,
            "jit_compile_s": 0.7,
            "generate_s": 1.5,
            "peak_vram_mib": 1650.0,
            "full_steps": 12,
            "cached_steps": 24,
            "results": [
                {
                    "jit_compile_s": 0.7,
                    "generate_s": 0.5,
                    "full_steps": 4,
                    "cached_steps": 8,
                    "candidates": [
                        {
                            "index": 0,
                            "temperature": 0.0,
                            "seed": 42,
                            "patch_text": "@L02 s\n-let total\n+let mut total\n",
                            "stopped_on_eos": True,
                            "num_generated_bytes": 31,
                        }
                    ],
                },
                {
                    "jit_compile_s": 0.0,
                    "generate_s": 0.5,
                    "full_steps": 4,
                    "cached_steps": 8,
                    "candidates": [
                        {
                            "index": 0,
                            "temperature": 0.0,
                            "seed": 42,
                            "patch_text": "@L02 s\n-let nonexistent\n+let mut nonexistent\n",
                            "stopped_on_eos": True,
                            "num_generated_bytes": 35,
                        }
                    ],
                },
                {
                    "jit_compile_s": 0.0,
                    "generate_s": 0.5,
                    "full_steps": 4,
                    "cached_steps": 8,
                    "candidates": [
                        {
                            "index": 0,
                            "temperature": 0.0,
                            "seed": 42,
                            "patch_text": "@L02-L04 r\n+    todo!()\n",
                            "stopped_on_eos": True,
                            "num_generated_bytes": 22,
                        }
                    ],
                },
            ],
        }
        return 0, WSL_WORKER_JSON_PREFIX + json.dumps(resp) + "\n", ""

    factory_calls = 0

    def _factory():
        nonlocal factory_calls
        factory_calls += 1
        return WslGpuRepairModel(paths, wsl_runner=_fake_wsl_batch_runner)

    batch = repair_files(
        [ok_file, fix_file, fail_file, cheat_file],
        model_factory=_factory,
        k=1,
        apply=True,
        backup=True,
        runner=_make_fake_rust_runner(),
    )
    assert factory_calls == 1
    assert wsl_calls == 1
    assert batch.model_loads == 1
    assert batch.total == 4
    assert batch.already_ok == 1
    assert batch.repaired == 1
    assert batch.applied == 1
    assert batch.failed == 2
    assert batch.all_ok is False

    # 01_ok.rs untouched, no backup
    assert ok_file.read_text(encoding="utf-8") == ok_code
    assert not (tmp_path / "01_ok.rs.bak").exists()
    # 02_fix.rs atomically repaired + backup written
    assert "let mut total = x;" in fix_file.read_text(encoding="utf-8")
    assert (tmp_path / "02_fix.rs.bak").read_text(encoding="utf-8") == fix_code
    # 03_fail.rs and 04_cheat.rs completely untouched (non-destructive)
    assert fail_file.read_text(encoding="utf-8") == fail_code
    assert not (tmp_path / "03_fail.rs.bak").exists()
    assert cheat_file.read_text(encoding="utf-8") == cheat_code
    assert not (tmp_path / "04_cheat.rs.bak").exists()
    assert batch.files[3].candidates[0].is_cheat is True




