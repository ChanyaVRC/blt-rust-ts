"""Tests for Phase 4 RFT rollout filtering, 0-cheat dataset mixing, and SFT val selection."""

from __future__ import annotations

from blt_rust_ts.generate import BatchedByteGenerator, GenerationResult
from blt_rust_ts.model.config import TrainConfig
from blt_rust_ts.repair.protocol import RepairTask
from blt_rust_ts.repair.verifier import RepairVerification
from blt_rust_ts.rft import (
    RFTCollectConfig,
    build_rft_mixed_tasks,
    collect_rft_rollouts,
    filter_rft_rollouts,
    should_accept_rft_checkpoint,
)


def _sample_task(task_id: str, lang: str = "rust") -> RepairTask:
    if lang == "rust":
        buggy = "pub fn bump(x: i32) -> i32 {\n    let v = x + 1;\n    v;\n}\n"
        fixed = "pub fn bump(x: i32) -> i32 {\n    let v = x + 1;\n    v\n}\n"
        fp = f"src/rft_rs/{task_id}.rs"
    else:
        buggy = "export function bump(x: number): string {\n  return x + 1;\n}\n"
        fixed = "export function bump(x: number): number {\n  return x + 1;\n}\n"
        fp = f"src/rft_ts/{task_id}.ts"
    return RepairTask(
        task_id=task_id,
        split="train",
        language=lang,
        cluster_id=f"cl_{task_id}",
        file_path=fp,
        bug_category="return_semicolon" if lang == "rust" else "ts_return_type",
        buggy_code=buggy,
        fixed_code=fixed,
        compiler_diag="error: mismatched types\n",
    )


def _ver(
    task_id: str,
    *,
    passed: bool,
    is_cheat: bool = False,
    patch_applied: bool = True,
    patch_error: str = "",
    reward: float = 0.92,
    min_diff: float = 0.94,
    patched_code: str = "",
) -> RepairVerification:
    return RepairVerification(
        task_id=task_id,
        language="rust",
        passed=passed,
        compile_ok=passed,
        tests_ok=passed,
        warnings_clean=passed,
        is_cheat=is_cheat,
        cheat_reasons=("added_ts_any_annotation",) if is_cheat else (),
        reward=reward,
        error_count=0 if passed else 1,
        warning_count=0,
        similarity_to_buggy=min_diff,
        minimal_diff_score=min_diff,
        edit_distance_ratio=1.0 - min_diff,
        exact_match_reference=False,
        normalized_diag="",
        patch_applied=patch_applied,
        patch_error=patch_error,
        patched_code=patched_code,
    )


def test_filter_rft_rollouts_strict_zero_cheat_and_best_selection() -> None:
    t_ok = _sample_task("t_ok", "rust")
    t_cheat = _sample_task("t_cheat", "typescript")
    t_lowdiff = _sample_task("t_lowdiff", "rust")
    t_noop = _sample_task("t_noop", "rust")

    alt_fixed = "pub fn bump(x: i32) -> i32 {\n    let v = x + 1;\n    return v;\n}\n"
    candidates = [
        # t_ok has 2 valid passes: one lower reward, one higher reward -> picks highest reward.
        ["@@ -3,S\n-v;\n+return v;\n", "@@ -3,S\n-v;\n+v\n"],
        # t_cheat has a cheat rollout even if marked passed -> MUST reject into unsolved!
        ["@@ -1,S\n-string\n+any\n", "@@ -1,S\n-string\n+string\n"],
        # t_lowdiff passes but min_diff=0.72 < 0.85 -> MUST reject into unsolved!
        ["@@ -1,4,R\n+pub fn bump(x: i32) -> i32 { x + 1 }\n"],
        # t_noop fails with noop_span -> MUST reject into unsolved!
        ["@@ -3,S\n-v;\n+v;\n"],
    ]
    verifications = [
        [
            _ver("t_ok", passed=True, reward=0.88, min_diff=0.90, patched_code=alt_fixed),
            _ver("t_ok", passed=True, reward=0.97, min_diff=0.96, patched_code=t_ok.fixed_code),
        ],
        [
            _ver("t_cheat", passed=True, is_cheat=True, reward=-1.25, min_diff=0.95, patched_code=t_cheat.fixed_code),
            _ver("t_cheat", passed=False, is_cheat=False, reward=-0.75, min_diff=0.0, patch_applied=False, patch_error="noop_span"),
        ],
        [
            _ver("t_lowdiff", passed=True, reward=0.85, min_diff=0.72, patched_code=t_lowdiff.fixed_code),
        ],
        [
            _ver("t_noop", passed=False, patch_applied=False, patch_error="noop_span", reward=-0.75, min_diff=0.0),
        ],
    ]

    res = filter_rft_rollouts(
        [t_ok, t_cheat, t_lowdiff, t_noop],
        candidates,
        verifications,
        min_diff_threshold=0.85,
        max_sample_bytes=820,
    )
    assert len(res["accepted_tasks"]) == 1
    acc = res["accepted_tasks"][0]
    assert acc.task_id == "t_ok"
    assert acc.fixed_code == t_ok.fixed_code
    assert acc.metadata["rft_source"] == "self_rollout"
    assert acc.metadata["rft_reward"] == 0.97
    assert [t.task_id for t in res["unsolved_tasks"]] == ["t_cheat", "t_lowdiff", "t_noop"]
    assert res["stats"]["total_cheat_rollouts"] == 1
    assert res["stats"]["filtered_low_mindiff"] == 1


def test_build_rft_mixed_tasks_weights_and_retention_cap() -> None:
    self_tasks = [_sample_task(f"s{i}", "rust") for i in range(4)]
    unsolved = [_sample_task(f"u{i}", "typescript") for i in range(4)]
    retention = [_sample_task(f"r_rs_{i}", "rust") for i in range(10)] + [
        _sample_task(f"r_ts_{i}", "typescript") for i in range(10)
    ]

    mixed, stats = build_rft_mixed_tasks(
        self_tasks,
        unsolved,
        retention_tasks=retention,
        self_weight=2,
        unsolved_gold_weight=1,
        max_retention_ratio=0.20,
        seed=42,
    )
    # 4*2 self + 4*1 unsolved = 12 core; 20% cap -> at most 3 retention tasks (balanced -> 2).
    assert stats["self_copies"] == 8
    assert stats["unsolved_gold_copies"] == 4
    assert stats["retention_copies"] <= 3
    assert len(mixed) == 8 + 4 + stats["retention_copies"]


def test_should_accept_rft_checkpoint_enforces_zero_cheat_and_bpb_guard() -> None:
    # Rejects any checkpoint with cheat_count > 0 even if pass@1 is 100%.
    assert (
        should_accept_rft_checkpoint(
            pass_at_1=1.0,
            comp_bpb=0.20,
            mean_reward=0.95,
            cheat_count=1,
            best_pass_at_1=0.25,
            best_comp_bpb=0.30,
            best_mean_reward=0.10,
            init_comp_bpb=0.30,
            max_bpb_degradation=0.015,
        )
        is False
    )
    # Rejects checkpoint whose Comp BPB degraded beyond allowed margin.
    assert (
        should_accept_rft_checkpoint(
            pass_at_1=0.50,
            comp_bpb=0.325,
            mean_reward=0.40,
            cheat_count=0,
            best_pass_at_1=0.25,
            best_comp_bpb=0.30,
            best_mean_reward=0.10,
            init_comp_bpb=0.30,
            max_bpb_degradation=0.015,
        )
        is False
    )
    # Accepts 0-cheat checkpoint with higher pass@1 and improved/preserved Comp BPB.
    assert (
        should_accept_rft_checkpoint(
            pass_at_1=0.50,
            comp_bpb=0.27,
            mean_reward=0.40,
            cheat_count=0,
            best_pass_at_1=0.40,
            best_comp_bpb=0.28,
            best_mean_reward=0.30,
            init_comp_bpb=0.30,
            max_bpb_degradation=0.015,
        )
        is True
    )
    # Tie on pass@1 breaks in favor of lower Comp BPB.
    assert (
        should_accept_rft_checkpoint(
            pass_at_1=0.50,
            comp_bpb=0.25,
            mean_reward=0.39,
            cheat_count=0,
            best_pass_at_1=0.50,
            best_comp_bpb=0.27,
            best_mean_reward=0.40,
            init_comp_bpb=0.30,
            max_bpb_degradation=0.015,
        )
        is True
    )


def test_collect_rft_rollouts_matches_batched_generator_signature(monkeypatch) -> None:
    import inspect

    real_sig = inspect.signature(BatchedByteGenerator.generate_batch)
    task = _sample_task("t_sig", "rust")
    seen_calls: list[dict[str, object]] = []

    class _StubGen:
        batch_size = 4

        def generate_batch(self, *args, **kwargs):
            # Enforce exact parameter compatibility with BatchedByteGenerator.generate_batch!
            bound = real_sig.bind(self, *args, **kwargs)
            seen_calls.append(dict(bound.arguments))
            prompts = bound.arguments["prompts"]
            patch = b"@@ -3,S\n-v;\n+v\n"
            return [
                GenerationResult(
                    prompt_bytes=bytes(p),
                    generated_bytes=patch,
                    text=patch.decode("utf-8"),
                    full_bytes=bytes(p) + patch,
                    full_text=(bytes(p) + patch).decode("utf-8", errors="replace"),
                    stopped_on_eos=True,
                    num_generated_bytes=len(patch),
                )
                for p in prompts
            ]

    monkeypatch.setattr(
        "blt_rust_ts.rft.verify_repair_batch",
        lambda tasks, cands, **kw: [
            _ver(t.task_id, passed=True, reward=0.96, min_diff=0.95, patched_code=t.fixed_code)
            for t in tasks
        ],
    )
    res = collect_rft_rollouts(
        TrainConfig(),
        {},
        [task],
        RFTCollectConfig(k=2, temperature=0.72, seed=123),
        generator=_StubGen(),
    )
    assert len(seen_calls) == 1
    assert seen_calls[0]["base_seed"] == 123
    assert len(res["accepted_tasks"]) == 1
    assert res["accepted_tasks"][0].task_id == "t_sig"

