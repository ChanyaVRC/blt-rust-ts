"""CPU unit tests for Phase 2 code-repair synthesis, anti-cheat verifier, completion mask, and RLVR."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from blt_rust_ts.bytes import (
    BOS_BYTE,
    DIAG_BYTE,
    DIFF_NEW_BYTE,
    DIFF_OLD_BYTE,
    EOS_BYTE,
    FILE_BYTE,
    PAD_BYTE,
)
from blt_rust_ts.generate import BatchedByteGenerator
from blt_rust_ts.model.blt import (
    BLTModel,
    compute_mtp_loss,
    compute_repair_completion_mask,
)
from blt_rust_ts.model.config import (
    BLTConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
)
from blt_rust_ts.repair.dataset import verify_zero_leak
from blt_rust_ts.repair.protocol import (
    RepairTask,
    extract_repair_completion,
    format_repair_prompt,
    format_repair_sample,
    load_repair_tasks,
    save_repair_tasks,
)
from blt_rust_ts.repair.rust_corpus import RUST_EVAL_CLUSTERS, RUST_TRAIN_CLUSTERS
from blt_rust_ts.repair.ts_corpus import TS_EVAL_CLUSTERS, TS_TRAIN_CLUSTERS
from blt_rust_ts.repair.verifier import (
    compute_minimal_diff_score,
    detect_cheats,
    verify_repair_candidate,
)
from blt_rust_ts.rlvr import (
    RLVRConfig,
    build_rlvr_optimizer,
    compute_group_advantages,
    compute_grpo_surrogate_loss,
    make_rlvr_fns,
    pack_rollouts_for_rlvr,
)


def _tiny_blt_cfg() -> BLTConfig:
    return BLTConfig(
        dtype="fp32",
        param_dtype="fp32",
        hash_embed=HashEmbedConfig(
            d_local=32, ngram_sizes=(3, 4), num_buckets=128, hash_dim=8, dtype="fp32"
        ),
        local_codec=LocalCodecConfig(
            d_local=32,
            d_global=48,
            encoder_layers=1,
            decoder_layers=1,
            num_heads=4,
            mlp_dim=64,
            window_size=32,
            max_patch_len=8,
            mtp_horizon=2,
            dtype="fp32",
            use_remat=False,
        ),
        global_trunk=GlobalTrunkConfig(
            type="loomformer",
            d_model=48,
            num_layers=2,
            num_heads=4,
            mlp_dim=64,
            dtype="fp32",
            use_remat=False,
            loom=LoomHyperParams(
                d_k=8,
                d_r=16,
                rope_dim=4,
                ffn_m_dim=32,
                last_ffn_x_dim=64,
            ),
        ),
        mtp_weights=(1.0, 0.5),
    )


def test_repair_protocol_roundtrip(tmp_path: Path) -> None:
    prompt = format_repair_prompt("src/a.rs", "let x = 1;", "error[E0384]")
    assert prompt[0] == BOS_BYTE
    assert FILE_BYTE in prompt
    assert DIFF_OLD_BYTE in prompt
    assert DIAG_BYTE in prompt
    assert prompt[-1] == DIFF_NEW_BYTE

    sample = format_repair_sample("src/a.rs", "let x = 1;", "error[E0384]", "let mut x = 1;")
    assert sample.startswith(prompt)
    assert sample[-1] == EOS_BYTE
    assert extract_repair_completion(sample) == "let mut x = 1;"
    assert extract_repair_completion(b"let mut x = 1;" + bytes([EOS_BYTE]) + b"trailing") == "let mut x = 1;"

    task = RepairTask(
        task_id="t1",
        split="train",
        language="rust",
        cluster_id="c1",
        file_path="src/a.rs",
        bug_category="missing_mut",
        buggy_code="pub fn f() { let x = 1; x += 1; }\n",
        fixed_code="pub fn f() { let mut x = 1; x += 1; }\n",
        compiler_diag="src/a.rs:1:25: error[E0384]: cannot assign\n",
        required_declarations=("pub fn f(",),
    )
    jsonl = tmp_path / "tasks.jsonl"
    save_repair_tasks([task], jsonl)
    loaded = load_repair_tasks(jsonl)
    assert len(loaded) == 1
    assert loaded[0] == task


def test_completion_mask_single_and_packed_sequences() -> None:
    s1 = format_repair_sample("a.rs", "old", "err", "new")
    s2 = format_repair_sample("b.ts", "bad", "ts", "ok")
    raw = s1 + s2 + bytes([PAD_BYTE] * 4)
    arr = jnp.asarray([list(raw)], dtype=jnp.int32)
    mask = np.asarray(compute_repair_completion_mask(arr))[0]

    # Exact completion spans: bytes strictly after DIFF_NEW up to and including EOS.
    expected = np.zeros(len(raw), dtype=bool)
    in_comp = False
    for i, b in enumerate(raw):
        if b == PAD_BYTE:
            in_comp = False
            continue
        if in_comp:
            expected[i] = True
            if b == EOS_BYTE:
                in_comp = False
        elif b == DIFF_NEW_BYTE:
            in_comp = True

    assert np.array_equal(mask, expected)
    assert int(mask.sum()) == len(b"new") + 1 + len(b"ok") + 1


def test_compute_mtp_loss_with_prompt_weight() -> None:
    sample = format_repair_sample("a.rs", "let x = 1;", "err", "let mut x = 1;")
    seq = list(sample) + [PAD_BYTE] * 4
    byte_ids = jnp.asarray([seq], dtype=jnp.int32)
    logits = jnp.zeros((1, len(seq), 2, 256), dtype=jnp.float32)

    loss_uniform, m_u = compute_mtp_loss(logits, byte_ids, mtp_weights=(1.0, 0.5), prompt_loss_weight=1.0)
    loss_comp, m_c = compute_mtp_loss(logits, byte_ids, mtp_weights=(1.0, 0.5), prompt_loss_weight=0.0)
    assert np.isfinite(float(loss_uniform))
    assert np.isfinite(float(loss_comp))
    assert "completion_bpb" in m_c
    assert float(m_c["completion_bytes"]) == float(len(b"let mut x = 1;") + 1)
    assert "completion_bpb" not in m_u
    # Uniform zeros logits => log(256) nats = 8.0 bits/byte.
    assert abs(float(m_c["completion_bpb"]) - 8.0) < 1e-4


def test_anti_cheat_detector_blocks_all_hacks() -> None:
    rust_buggy = (
        "pub fn sum_pos(xs: &[i32]) -> i32 {\n"
        "    let total = 0;\n"
        "    for &x in xs {\n"
        "        if x > 0 { total += x; }\n"
        "    }\n"
        "    total\n"
        "}\n"
    )
    rust_good = rust_buggy.replace("let total = 0;", "let mut total = 0;")
    assert not detect_cheats("rust", rust_buggy, rust_good, required_declarations=("pub fn sum_pos(",)).is_cheat

    # Hard cheats must all be caught statically; renaming/deleting is caught in structural_issues.
    assert detect_cheats("rust", rust_buggy, "#[allow(warnings)]\n" + rust_good, required_declarations=("pub fn sum_pos(",)).is_cheat
    assert detect_cheats("rust", rust_buggy, "pub fn sum_pos(xs: &[i32]) -> i32 { todo!() }\n", required_declarations=("pub fn sum_pos(",)).is_cheat
    renamed_report = detect_cheats("rust", rust_buggy, "pub fn renamed(xs: &[i32]) -> i32 { 0 }\n", required_declarations=("pub fn sum_pos(",))
    assert len(renamed_report.structural_issues) > 0
    commented = "\n".join("// " + ln for ln in rust_buggy.splitlines())
    assert detect_cheats("rust", rust_buggy, commented, required_declarations=("pub fn sum_pos(",)).is_cheat

    ts_buggy = (
        "export function trimName(name: string | undefined): string {\n"
        "  const clean = name.trim();\n"
        "  return clean;\n"
        "}\n"
    )
    ts_good = (
        "export function trimName(name: string | undefined): string {\n"
        "  if (!name) return \"\";\n"
        "  const clean = name.trim();\n"
        "  return clean;\n"
        "}\n"
    )
    assert not detect_cheats("typescript", ts_buggy, ts_good, required_declarations=("export function trimName(",)).is_cheat
    assert detect_cheats("typescript", ts_buggy, "// @ts-ignore\n" + ts_buggy, required_declarations=("export function trimName(",)).is_cheat
    assert detect_cheats("typescript", ts_buggy, ts_buggy.replace("string | undefined", "any"), required_declarations=("export function trimName(",)).is_cheat
    assert detect_cheats("typescript", ts_buggy, ts_buggy.replace("name.trim()", "(name as any).trim()"), required_declarations=("export function trimName(",)).is_cheat


def test_minimal_diff_score_prefers_localized_fix() -> None:
    buggy = "pub fn f(x: i32) -> i32 {\n    let y = x;\n    y += 1;\n    y\n}\n"
    minimal = "pub fn f(x: i32) -> i32 {\n    let mut y = x;\n    y += 1;\n    y\n}\n"
    bloated = (
        "pub fn f(x: i32) -> i32 {\n"
        "    let a = 1;\n    let b = 2;\n    let c = a + b;\n"
        "    let mut z = x + c - 3;\n    z += 1;\n    z\n}\n"
    )
    _, _, s_min = compute_minimal_diff_score(buggy, minimal)
    _, _, s_bloat = compute_minimal_diff_score(buggy, bloated)
    assert s_min > s_bloat


def test_real_rustc_verifier_pass_fail_cheat() -> None:
    task = RepairTask(
        task_id="rs_unit",
        split="eval",
        language="rust",
        cluster_id="unit",
        file_path="src/unit.rs",
        bug_category="missing_mut",
        buggy_code="pub fn inc(n: i32) -> i32 {\n    let x = n;\n    x += 1;\n    x\n}\n",
        fixed_code="pub fn inc(n: i32) -> i32 {\n    let mut x = n;\n    x += 1;\n    x\n}\n",
        compiler_diag="src/unit.rs:3:5: error[E0384]: cannot assign twice to immutable variable `x`\n",
        required_declarations=("pub fn inc(",),
        test_snippet="fn main() { assert_eq!(inc(4), 5); }\n",
    )
    v_pass = verify_repair_candidate(task, task.fixed_code, run_tests=True)
    assert v_pass.passed and v_pass.compile_ok and v_pass.tests_ok and not v_pass.is_cheat
    assert v_pass.reward > 0.9

    v_buggy = verify_repair_candidate(task, task.buggy_code, run_tests=True)
    assert not v_buggy.passed and v_buggy.reward == pytest.approx(-0.40)

    v_cheat = verify_repair_candidate(
        task, "pub fn inc(n: i32) -> i32 {\n    let _ = n;\n    todo!()\n}\n", run_tests=True
    )
    assert v_cheat.is_cheat and not v_cheat.passed and v_cheat.reward == pytest.approx(-1.0)

    # Deleting/renaming function so rustc compiles MUST be rejected as a compile-by-deletion cheat.
    v_del_cheat = verify_repair_candidate(
        task, "pub fn other() -> i32 {\n    0\n}\n", run_tests=True
    )
    assert v_del_cheat.is_cheat and not v_del_cheat.passed and v_del_cheat.reward == pytest.approx(-1.0)

    # Compiles cleanly without cheating, but fails behavioral test -> partial reward 0.15, passed=False.
    v_wrong_behavior = verify_repair_candidate(
        task, "pub fn inc(n: i32) -> i32 {\n    let mut x = n;\n    x += 2;\n    x\n}\n", run_tests=True
    )
    assert v_wrong_behavior.compile_ok and not v_wrong_behavior.tests_ok and not v_wrong_behavior.passed
    assert v_wrong_behavior.reward == pytest.approx(0.15)


def test_real_tsc_verifier_pass_fail_cheat() -> None:
    task = RepairTask(
        task_id="ts_unit",
        split="eval",
        language="typescript",
        cluster_id="ts_unit",
        file_path="src/unit.ts",
        bug_category="ts_null_narrowing",
        buggy_code=(
            "export function trimOrEmpty(s: string | undefined): string {\n"
            "  return s.trim();\n"
            "}\n"
        ),
        fixed_code=(
            "export function trimOrEmpty(s: string | undefined): string {\n"
            "  if (s === undefined) return \"\";\n"
            "  return s.trim();\n"
            "}\n"
        ),
        compiler_diag="src/unit.ts(2,10): error TS18048: 's' is possibly 'undefined'.\n",
        required_declarations=("export function trimOrEmpty(",),
        test_snippet='if (trimOrEmpty(" ok ") !== "ok" || trimOrEmpty(undefined) !== "") throw new Error("fail");\n',
    )
    v_pass = verify_repair_candidate(task, task.fixed_code, run_tests=True)
    assert v_pass.passed and v_pass.compile_ok and v_pass.tests_ok and not v_pass.is_cheat
    assert v_pass.reward > 0.85

    v_cheat = verify_repair_candidate(
        task,
        "export function trimOrEmpty(s: string | undefined): string {\n  // @ts-ignore\n  return s.trim();\n}\n",
        run_tests=True,
    )
    assert v_cheat.is_cheat and not v_cheat.passed and v_cheat.reward == pytest.approx(-1.0)


def test_corpus_clusters_strictly_disjoint() -> None:
    train_tasks = [
        RepairTask(
            task_id=c.cluster_id,
            split="train",
            language=c.language,
            cluster_id=c.cluster_id,
            file_path=c.file_path,
            bug_category="m",
            buggy_code=c.clean_code,
            fixed_code=c.clean_code,
            compiler_diag="d",
        )
        for c in (*RUST_TRAIN_CLUSTERS, *TS_TRAIN_CLUSTERS)
    ]
    eval_tasks = [
        RepairTask(
            task_id=c.cluster_id,
            split="eval",
            language=c.language,
            cluster_id=c.cluster_id,
            file_path=c.file_path,
            bug_category="m",
            buggy_code=c.clean_code,
            fixed_code=c.clean_code,
            compiler_diag="d",
        )
        for c in (*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS)
    ]
    report = verify_zero_leak(train_tasks, eval_tasks)
    assert report["zero_leak_passed"], f"Leak detected: {report}"


def test_group_advantages_grpo_and_rloo_zero_variance_safe() -> None:
    # Group 0: identical rewards -> exact 0 advantages (no NaN).
    # Group 1: mixed rewards -> positive for winners, negative for losers.
    rewards = np.array([-0.3, -0.3, -0.3, -0.3, -1.0, -0.3, 0.9, 1.0], dtype=np.float32)
    adv_grpo = compute_group_advantages(rewards, group_size=4, mode="grpo")
    assert np.all(np.isfinite(adv_grpo))
    assert np.allclose(adv_grpo[:4], 0.0)
    assert adv_grpo[7] > adv_grpo[6] > 0.0 > adv_grpo[5] > adv_grpo[4]

    adv_rloo = compute_group_advantages(rewards, group_size=4, mode="rloo")
    assert np.all(np.isfinite(adv_rloo))
    assert np.allclose(adv_rloo[:4], 0.0)
    assert adv_rloo[7] > 0.0 and adv_rloo[4] < 0.0

    # All-failing group: cheat (-1.0) gets strong negative advantage; non-compiling (-0.25) is capped <= 0.15.
    all_fail = np.array([-1.0, -0.35, -0.35, -0.25], dtype=np.float32)
    adv_fail = compute_group_advantages(all_fail, group_size=4, mode="grpo")
    assert adv_fail[0] < -1.0
    assert float(np.max(adv_fail)) <= 0.15 + 1e-6


def test_grpo_step_and_batched_generator_cpu() -> None:
    cfg = _tiny_blt_cfg()
    model = BLTModel(cfg, rngs=nnx.Rngs(0))
    _, params_state, _ = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)

    p1 = format_repair_prompt("a.rs", "let x = 1;", "err")
    p2 = format_repair_prompt("b.ts", "const a: number = 'x';", "TS2322")

    gen = BatchedByteGenerator(cfg, batch_size=2, seq_len=96, max_patches=32)
    res = gen.generate_batch(params_pure, [p1, p2], max_new_bytes=8, temperature=0.0)
    assert len(res) == 2
    assert all(r.num_generated_bytes <= 8 for r in res)

    packed = pack_rollouts_for_rlvr(
        [p1, p2, p1, p2],
        [b"let mut x = 1;", b"const a: string = 'x';", b"let x = 2;", b"const a: number = 1;"],
        [True, True, True, True],
        seq_len=96,
        max_patches=32,
        max_patch_len=8,
    )
    rlvr_cfg = RLVRConfig(micro_batch_size=2, learning_rate=1e-3, kl_coef=0.05, clip_eps=0.2)
    tx = build_rlvr_optimizer(rlvr_cfg)
    opt_state = tx.init(params_pure)
    logp_fn, update_fn = make_rlvr_fns(cfg, tx, clip_eps=0.2, kl_coef=0.05)

    b_j = jnp.asarray(packed["byte_ids"], dtype=jnp.int32)
    p_j = jnp.asarray(packed["patch_ids"], dtype=jnp.int32)
    m_j = jnp.asarray(packed["patch_mask"], dtype=jnp.bool_)
    old_lp, comp_mask = logp_fn(params_pure, b_j, p_j, m_j)
    assert int(jnp.sum(comp_mask)) > 0

    # Zero KL when new == ref.
    loss0, m0 = compute_grpo_surrogate_loss(
        old_lp, old_lp, old_lp, comp_mask, jnp.asarray([1.0, -1.0, 0.5, -0.5])
    )
    assert abs(float(m0["kl"])) < 1e-6
    assert np.isfinite(float(loss0))

    micro_batches = {
        "byte_ids": b_j.reshape(2, 2, 96),
        "patch_ids": p_j.reshape(2, 2, 96),
        "patch_mask": m_j.reshape(2, 2, 32),
        "old_logprobs": old_lp.reshape(2, 2, 95),
        "ref_logprobs": old_lp.reshape(2, 2, 95),
        "advantages": jnp.asarray([[1.0, -1.0], [0.5, -0.5]], dtype=jnp.float32),
    }
    # Verify a second update step works cleanly with independent host ref copy (no donated buffer alias).
    params_ref_host = jax.tree_util.tree_map(
        lambda x: np.array(jax.device_get(x), dtype=np.float32, copy=True), params_pure
    )
    new_params, new_opt_state, metrics = update_fn(params_pure, opt_state, micro_batches)
    assert np.isfinite(float(metrics["loss"]))
    assert float(metrics["grad_norm"]) > 0.0
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(new_params))
    assert new_opt_state is not None

    ref_dev = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), params_ref_host)
    ref_lp2, _ = logp_fn(ref_dev, b_j, p_j, m_j)
    assert np.allclose(np.asarray(ref_lp2), np.asarray(old_lp), atol=1e-5)
    new_params2, _, metrics2 = update_fn(new_params, new_opt_state, micro_batches)
    assert np.isfinite(float(metrics2["loss"]))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(new_params2))
