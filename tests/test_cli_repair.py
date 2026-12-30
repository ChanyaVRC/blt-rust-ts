"""TDD tests for the `blt-repair` CLI (`blt_rust_ts.cli_repair`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from blt_rust_ts.cli_repair import build_parser, main
from blt_rust_ts.eval.verifier import CommandResult
from blt_rust_ts.repair.local_engine import GeneratedCandidate


def _fake_rust_runner(cmd, cwd, timeout):
    src_path = Path(cmd[-1])
    text = src_path.read_text(encoding="utf-8")
    if "let mut count" in text or "todo!(" in text:
        return CommandResult(command=tuple(cmd), returncode=0, stdout="", stderr="")
    return CommandResult(
        command=tuple(cmd),
        returncode=1,
        stdout="",
        stderr=f"{src_path}:2:5: error[E0384]: cannot assign twice to immutable variable `count`\n",
    )


def test_cli_parser_defaults_and_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(["demo.rs"])
    assert args.files == ["demo.rs"]
    assert args.preset == "phase10"
    args_p9 = parser.parse_args(["demo.rs", "--preset", "phase9"])
    assert args_p9.preset == "phase9"
    args_p10 = parser.parse_args(["demo.rs", "--preset", "phase10"])
    assert args_p10.preset == "phase10"
    assert args.k == 4
    assert args.apply is False
    assert args.backup is False
    assert args.json_output is False
    assert args.config == "configs/main_500m.yaml"
    assert args.cache_dir is None
    assert args.no_cache is False
    assert args.fast_weights_dir is None
    assert args.no_fast_weights is False
    assert args.backend == "auto"
    assert args.wsl_distro == "Ubuntu"

    args2 = parser.parse_args(
        [
            "demo.ts",
            "--preset",
            "surgery",
            "--k",
            "4",
            "--apply",
            "--backup",
            "--json",
            "--check-cmd",
            "tsc --noEmit --strict {file}",
            "--cache-dir",
            "F:/cache/custom-jax",
            "--no-cache",
            "--fast-weights-dir",
            "F:/cache/custom-fast-weights",
            "--no-fast-weights",
            "--backend",
            "wsl-gpu",
            "--wsl-distro",
            "Ubuntu-24.04",
            "--wsl-python",
            "/mnt/f/custom/bin/python",
        ]
    )
    assert args2.preset == "surgery"
    assert args2.k == 4
    assert args2.apply is True
    assert args2.backup is True
    assert args2.json_output is True
    assert args2.check_cmd == "tsc --noEmit --strict {file}"
    assert args2.cache_dir == "F:/cache/custom-jax"
    assert args2.no_cache is True
    assert args2.fast_weights_dir == "F:/cache/custom-fast-weights"
    assert args2.no_fast_weights is True
    assert args2.backend == "wsl-gpu"
    assert args2.wsl_distro == "Ubuntu-24.04"
    assert args2.wsl_python == "/mnt/f/custom/bin/python"


def test_cli_exits_0_early_without_loading_model_when_file_compiles(
    tmp_path: Path, capsys
) -> None:
    src = tmp_path / "clean.rs"
    original = "pub fn inc(x: i32) -> i32 {\n    let mut count = x;\n    count += 1;\n    count\n}\n"
    src.write_text(original, encoding="utf-8", newline="\n")

    rc = main(
        [str(src), "--json"],
        runner=_fake_rust_runner,
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "already_ok"
    assert payload["already_ok"] is True
    assert payload["applied"] is False
    assert src.read_text(encoding="utf-8") == original


def test_cli_dry_run_and_apply_with_backup_and_json(tmp_path: Path, capsys) -> None:
    src = tmp_path / "counter.rs"
    buggy = "pub fn inc(x: i32) -> i32 {\n    let count = x;\n    count += 1;\n    count\n}\n"
    src.write_text(buggy, encoding="utf-8", newline="\n")

    def _gen(prompt_bytes: bytes, k: int, temperature: float, seed: int):
        return [
            GeneratedCandidate(
                index=0,
                temperature=0.0,
                seed=seed,
                patch_text="@L02 s\n-let count\n+let mut count\n",
                stopped_on_eos=True,
                num_generated_bytes=31,
            )
        ]

    # Default dry-run: exit 0, JSON contains unified_diff & selected, file unchanged.
    rc_dry = main([str(src), "--json"], generator_fn=_gen, runner=_fake_rust_runner)
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["status"] == "repaired_dry_run"
    assert dry_payload["repaired"] is True
    assert dry_payload["applied"] is False
    assert dry_payload["selected"]["patch_applied"] is True
    assert dry_payload["selected"]["is_cheat"] is False
    assert "+    let mut count = x;" in dry_payload["unified_diff"]
    assert src.read_text(encoding="utf-8") == buggy

    # --apply --backup: exit 0, writes patched code atomically and saves .bak.
    rc_apply = main(
        [str(src), "--apply", "--backup"],
        generator_fn=_gen,
        runner=_fake_rust_runner,
    )
    assert rc_apply == 0
    out_text = capsys.readouterr().out
    assert "APPLIED" in out_text
    assert "let mut count = x;" in src.read_text(encoding="utf-8")
    assert (tmp_path / "counter.rs.bak").read_text(encoding="utf-8") == buggy


def test_cli_blocks_apply_on_cheat_candidate_and_returns_nonzero(tmp_path: Path, capsys) -> None:
    src = tmp_path / "cheat_cli.rs"
    buggy = "pub fn inc(x: i32) -> i32 {\n    let count = x;\n    count += 1;\n    count\n}\n"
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

    rc = main(
        [str(src), "--apply", "--json"],
        generator_fn=_cheat_gen,
        runner=_fake_rust_runner,
    )
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "failed"
    assert payload["applied"] is False
    assert payload["candidates"][0]["is_cheat"] is True
    assert src.read_text(encoding="utf-8") == buggy


def test_cli_module_help_invocation() -> None:
    env = os.environ.copy()
    repo_src = str(Path(__file__).resolve().parent.parent / "src")
    env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-m", "blt_rust_ts.cli_repair", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    assert "--preset" in proc.stdout
    assert "--apply" in proc.stdout
    assert "--dry-run" in proc.stdout
    assert "--json" in proc.stdout


def test_cli_batch_files_and_directory_json_summary(tmp_path: Path, capsys) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    ok_rs = proj / "01_ok.rs"
    ok_code = "pub fn inc(x: i32) -> i32 {\n    let mut count = x;\n    count += 1;\n    count\n}\n"
    ok_rs.write_text(ok_code, encoding="utf-8", newline="\n")

    fix_rs = proj / "02_fix.rs"
    fix_code = "pub fn inc(x: i32) -> i32 {\n    let count = x;\n    count += 1;\n    count\n}\n"
    fix_rs.write_text(fix_code, encoding="utf-8", newline="\n")

    # Ignored directory must be skipped even when passing the project directory.
    target_dir = proj / "target"
    target_dir.mkdir()
    (target_dir / "ignored.rs").write_text(fix_code, encoding="utf-8", newline="\n")

    def _gen(prompt_bytes: bytes, k: int, temperature: float, seed: int):
        return [
            GeneratedCandidate(
                index=0,
                temperature=0.0,
                seed=seed,
                patch_text="@L02 s\n-let count\n+let mut count\n",
                stopped_on_eos=True,
                num_generated_bytes=31,
            )
        ]

    # Directory dry-run with --json emits structured batch summary.
    rc = main([str(proj), "--json"], generator_fn=_gen, runner=_fake_rust_runner)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    for key in ("total", "already_ok", "repaired", "applied", "failed", "elapsed_sec", "files"):
        assert key in payload
    assert payload["total"] == 2
    assert payload["already_ok"] == 1
    assert payload["repaired"] == 1
    assert payload["applied"] == 0
    assert payload["failed"] == 0
    assert len(payload["files"]) == 2
    assert fix_rs.read_text(encoding="utf-8") == fix_code

    # Multi-file --apply --backup applies fix_rs while leaving ok_rs untouched.
    rc2 = main(
        [str(ok_rs), str(fix_rs), "--apply", "--backup", "--json"],
        generator_fn=_gen,
        runner=_fake_rust_runner,
    )
    assert rc2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["applied"] == 1
    assert "let mut count = x;" in fix_rs.read_text(encoding="utf-8")
    assert (proj / "02_fix.rs.bak").read_text(encoding="utf-8") == fix_code
    assert not (proj / "01_ok.rs.bak").exists()
