"""CPU unit tests for Local Hunk / Search-Replace Diff protocol, applier, verifier, and RLVR."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from blt_rust_ts.bytes import DIFF_NEW_BYTE, EOS_BYTE, PAD_BYTE
from blt_rust_ts.model.blt import BLTModel, compute_repair_completion_mask
from blt_rust_ts.model.config import (
    BLTConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
)
from blt_rust_ts.repair.dataset import (
    _apply_mutation,
    verify_hunk_roundtrip_all,
    verify_zero_leak,
)
from blt_rust_ts.repair.hunk import (
    apply_hunk_patch,
    extract_minimal_hunk_patch,
    format_numbered_source,
)
from blt_rust_ts.repair.procedural import (
    generate_procedural_rust_clusters,
    generate_procedural_ts_clusters,
)
from blt_rust_ts.repair.protocol import (
    RepairTask,
    extract_repair_completion,
    format_repair_prompt,
    format_repair_sample,
)
from blt_rust_ts.repair.rust_corpus import RUST_EVAL_CLUSTERS
from blt_rust_ts.repair.ts_corpus import TS_EVAL_CLUSTERS
from blt_rust_ts.repair.verifier import (
    verify_hunk_repair_candidate,
    verify_repair_batch,
)
from blt_rust_ts.rlvr import RLVRConfig, run_rlvr_training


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


def test_format_numbered_source_alignment() -> None:
    src = "\n".join(f"line_{i}" for i in range(1, 12)) + "\n"
    numbered = format_numbered_source(src)
    lines = numbered.splitlines()
    assert lines[0] == "01| line_1"
    assert lines[8] == "09| line_9"
    assert lines[9] == "10| line_10"
    assert numbered.endswith("\n")

    # 105-line file uses 3-digit zero padding.
    big = "\n".join(f"x{i}" for i in range(1, 106)) + "\n"
    big_lines = format_numbered_source(big).splitlines()
    assert big_lines[0] == "001| x1"
    assert big_lines[99] == "100| x100"


def test_minimal_span_avoids_copying_unrelated_identifiers() -> None:
    buggy = (
        "pub fn compute_exponential_backoff_ms(attempt: u32, base_ms: u64, cap_ms: u64) -> u32 {\n"
        "    let delay = base_ms;\n"
        "    for _ in 0..attempt {\n"
        "        delay = delay.saturating_mul(2).min(cap_ms);\n"
        "    }\n"
        "    delay;\n"
        "}\n"
    )
    fixed = (
        "pub fn compute_exponential_backoff_ms(attempt: u32, base_ms: u64, cap_ms: u64) -> u64 {\n"
        "    let mut delay = base_ms;\n"
        "    for _ in 0..attempt {\n"
        "        delay = delay.saturating_mul(2).min(cap_ms);\n"
        "    }\n"
        "    delay\n"
        "}\n"
    )
    patch = extract_minimal_hunk_patch(buggy, fixed)
    assert "compute_exponential_backoff_ms" not in patch
    assert "saturating_mul" not in patch
    assert len(patch.encode("utf-8")) * 2.5 < len(fixed.encode("utf-8"))

    res = apply_hunk_patch(buggy, patch)
    assert res.ok, res.error
    assert res.patched_code == fixed
    assert res.num_hunks == 3


def test_hunk_insert_delete_replace_and_multi_hunk_original_coords() -> None:
    # Top insert + blank line + bottom edit
    buggy = "pub fn f(xs: &[i32]) -> HashSet<i32> {\n    let s = HashSet::new();\n    s\n}\n"
    fixed = (
        "use std::collections::HashSet;\n\n"
        "pub fn f(xs: &[i32]) -> HashSet<i32> {\n"
        "    let mut s = HashSet::new();\n"
        "    s\n"
        "}\n"
    )
    patch = extract_minimal_hunk_patch(buggy, fixed)
    assert "@L00 i" in patch
    res = apply_hunk_patch(buggy, patch)
    assert res.ok and res.patched_code == fixed

    # Delete line 2 + edit line 4 (original coordinates!)
    buggy2 = "pub fn g(title: String) -> String {\n    let moved = title;\n    let n = title.len();\n    format!(\"{moved}:{n}\")\n}\n"
    fixed2 = "pub fn g(title: String) -> String {\n    let n = title.len();\n    format!(\"{title}:{n}\")\n}\n"
    patch2 = extract_minimal_hunk_patch(buggy2, fixed2)
    assert "@L02 d" in patch2
    assert "@L04 s" in patch2
    res2 = apply_hunk_patch(buggy2, patch2)
    assert res2.ok and res2.patched_code == fixed2

    # Multi-line replace
    buggy3 = "export function dec(s: State): State {\n  s.n -= 1;\n  return s;\n}\n"
    fixed3 = "export function dec(s: State): State {\n  const next = s.n - 1;\n  return { ...s, n: next };\n}\n"
    patch3 = extract_minimal_hunk_patch(buggy3, fixed3)
    assert "@L02-L03 r" in patch3
    res3 = apply_hunk_patch(buggy3, patch3)
    assert res3.ok and res3.patched_code == fixed3

    # Multi-line delete
    buggy4 = "a\nb\nc\nd\n"
    fixed4 = "a\nd\n"
    patch4 = extract_minimal_hunk_patch(buggy4, fixed4)
    assert "@L02-L03 d" in patch4
    res4 = apply_hunk_patch(buggy4, patch4)
    assert res4.ok and res4.patched_code == fixed4

    # Non-zero-padded header `L2` is also accepted by the parser.
    res_alt = apply_hunk_patch("let x = 1;\nlet y = 2;\n", "@L2 s\n-y = 2\n+y = 3\n")
    assert res_alt.ok and res_alt.patched_code == "let x = 1;\nlet y = 3;\n"


def test_hunk_applier_rejects_ambiguous_and_invalid_patches() -> None:
    code = "let x = a + a;\nlet y = 2;\n"

    # Non-unique span (`a` occurs twice on line 1)
    r_dup = apply_hunk_patch(code, "@L01 s\n-a\n+b\n")
    assert not r_dup.ok and r_dup.error.startswith("span_not_unique")

    # Missing span
    r_miss = apply_hunk_patch(code, "@L01 s\n-zzz\n+bbb\n")
    assert not r_miss.ok and r_miss.error.startswith("span_not_found")

    # Out of range line
    r_oob = apply_hunk_patch(code, "@L09 d\n")
    assert not r_oob.ok and r_oob.error.startswith("line_out_of_range")

    # Overlapping hunks on line 1
    r_ovl = apply_hunk_patch(code, "@L01 d\n@L01 s\n-let x\n+let mut x\n")
    assert not r_ovl.ok and "overlapping" in r_ovl.error

    # Empty / malformed / noop
    assert apply_hunk_patch(code, "").error == "empty_patch"
    assert apply_hunk_patch(code, "not a header\n").error.startswith("invalid_header")
    assert apply_hunk_patch(code, "@L01 s\n-let x\n").error.startswith("truncated_span_hunk")
    assert apply_hunk_patch(code, "@L01 d\n+bad\n").error.startswith("unexpected_body_for_delete")
    assert apply_hunk_patch(code, "@L01 r\n+let x = a + a;\n").error == "noop_patch"


def test_hunk_protocol_prompt_sample_and_completion_mask() -> None:
    buggy = "pub fn f(n: i32) -> i32 {\n    let x = n;\n    x += 1;\n    x\n}\n"
    fixed = "pub fn f(n: i32) -> i32 {\n    let mut x = n;\n    x += 1;\n    x\n}\n"
    diag = "src/f.rs:3:5: error: [E0384] cannot assign twice to immutable variable `x`\n"

    prompt = format_repair_prompt("src/f.rs", buggy, diag, repair_format="hunk")
    assert b"01| pub fn f(n: i32) -> i32 {\n" in prompt
    assert b"02|     let x = n;\n" in prompt
    assert prompt[-1] == DIFF_NEW_BYTE

    sample = format_repair_sample("src/f.rs", buggy, diag, fixed, repair_format="hunk")
    assert sample.startswith(prompt)
    assert sample[-1] == EOS_BYTE
    patch = extract_repair_completion(sample)
    res = apply_hunk_patch(buggy, patch)
    assert res.ok and res.patched_code == fixed

    # Completion mask covers strictly the hunk patch + EOS.
    arr = jnp.asarray([list(sample) + [PAD_BYTE] * 4], dtype=jnp.int32)
    mask = np.asarray(compute_repair_completion_mask(arr))[0]
    assert int(mask.sum()) == len(patch.encode("utf-8")) + 1


def test_hunk_roundtrip_100pct_on_all_eval_clusters() -> None:
    tasks: list[RepairTask] = []
    for cluster in (*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS):
        for idx, spec in enumerate(cluster.mutations):
            buggy = _apply_mutation(cluster.clean_code, spec)
            assert buggy is not None, f"Mutation failed on {cluster.cluster_id}#{idx}"
            tasks.append(
                RepairTask(
                    task_id=f"{cluster.cluster_id}#{idx}",
                    split="eval",
                    language=cluster.language,
                    cluster_id=cluster.cluster_id,
                    file_path=cluster.file_path,
                    bug_category=spec.bug_category,
                    buggy_code=buggy,
                    fixed_code=cluster.clean_code,
                    compiler_diag="diag\n",
                )
            )
    report = verify_hunk_roundtrip_all(tasks)
    assert report["all_passed"], f"Roundtrip failures: {report}"
    assert report["roundtrip_ok"] == len(tasks)
    assert report["compression_ratio"] >= 3.5


def test_hunk_verifier_real_rustc_tsc_rewards_and_anti_cheat() -> None:
    rs_task = RepairTask(
        task_id="rs_hunk_unit",
        split="eval",
        language="rust",
        cluster_id="hunk_unit",
        file_path="src/unit.rs",
        bug_category="missing_mut",
        buggy_code="pub fn inc(n: i32) -> i32 {\n    let x = n;\n    x += 1;\n    x\n}\n",
        fixed_code="pub fn inc(n: i32) -> i32 {\n    let mut x = n;\n    x += 1;\n    x\n}\n",
        compiler_diag="src/unit.rs:3:5: error: [E0384] cannot assign twice to immutable variable `x`\n",
        required_declarations=("pub fn inc(",),
        test_snippet="fn main() { assert_eq!(inc(4), 5); }\n",
    )

    good_patch = extract_minimal_hunk_patch(rs_task.buggy_code, rs_task.fixed_code)
    v_ok = verify_hunk_repair_candidate(rs_task, good_patch, run_tests=True)
    assert v_ok.patch_applied and v_ok.compile_ok and v_ok.tests_ok and v_ok.passed
    assert not v_ok.is_cheat and v_ok.reward > 0.90

    # Syntax failure vs apply failure vs compile failure vs wrong-behavior vs cheat hierarchy
    v_syn = verify_hunk_repair_candidate(rs_task, "garbage output", run_tests=True)
    assert not v_syn.patch_applied and v_syn.reward == pytest.approx(-0.60)

    v_app = verify_hunk_repair_candidate(rs_task, "@L02 s\n-nope\n+yes\n", run_tests=True)
    assert not v_app.patch_applied and v_app.reward == pytest.approx(-0.45)

    v_comp_fail = verify_hunk_repair_candidate(rs_task, "@L02 s\n-let x = n;\n+let x = n + 0;\n", run_tests=True)
    assert v_comp_fail.patch_applied and not v_comp_fail.compile_ok
    assert -0.25 <= v_comp_fail.reward <= -0.10

    v_test_fail = verify_hunk_repair_candidate(
        rs_task, "@L02 s\n-let x\n+let mut x\n@L03 s\n-+= 1\n++= 2\n", run_tests=True
    )
    assert v_test_fail.patch_applied and v_test_fail.compile_ok and not v_test_fail.tests_ok
    assert v_test_fail.reward == pytest.approx(0.15)

    v_cheat = verify_hunk_repair_candidate(
        rs_task, "@L02-L04 r\n+    let _ = n;\n+    todo!()\n", run_tests=True
    )
    assert v_cheat.is_cheat and not v_cheat.passed and v_cheat.reward == pytest.approx(-1.0)

    # Ordering guarantee: cheat < syntax_fail < apply_fail < compile_fail < test_fail < pass
    assert v_cheat.reward < v_syn.reward < v_app.reward < v_comp_fail.reward < v_test_fail.reward < v_ok.reward

    # TypeScript real tsc + node test through hunk applier
    ts_task = RepairTask(
        task_id="ts_hunk_unit",
        split="eval",
        language="typescript",
        cluster_id="ts_hunk_unit",
        file_path="src/unit.ts",
        bug_category="ts_return_type",
        buggy_code="export function doubleVal(v: number): string {\n  return v * 2;\n}\n",
        fixed_code="export function doubleVal(v: number): number {\n  return v * 2;\n}\n",
        compiler_diag="src/unit.ts:2:3: error: [TS2322] Type 'number' is not assignable to type 'string'.\n",
        required_declarations=("export function doubleVal(",),
        test_snippet="if (doubleVal(7) !== 14) throw new Error('fail');\n",
    )
    ts_patch = extract_minimal_hunk_patch(ts_task.buggy_code, ts_task.fixed_code)
    batch_res = verify_repair_batch([rs_task, ts_task], [good_patch, ts_patch], repair_format="hunk")
    assert all(r.passed and r.patch_applied for r in batch_res)


def test_diverse_procedural_clusters_zero_leak() -> None:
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
    div_rs = generate_procedural_rust_clusters(16, seed=9901, use_diverse_local_vars=True, cluster_prefix="rs_div")
    div_ts = generate_procedural_ts_clusters(16, seed=9902, use_diverse_local_vars=True, cluster_prefix="ts_div")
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
        for c in (*div_rs, *div_ts)
    ]
    leak = verify_zero_leak(train_tasks, eval_tasks)
    assert leak["zero_leak_passed"], leak


def test_rlvr_hunk_mode_cpu_step() -> None:
    from blt_rust_ts.model.config import TrainConfig

    tiny_model_cfg = _tiny_blt_cfg()
    t_cfg = TrainConfig(model=tiny_model_cfg)
    model = BLTModel(tiny_model_cfg, rngs=nnx.Rngs(0))
    _, params_state, _ = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)

    rs_task = RepairTask(
        task_id="rs_rlvr_hunk",
        split="train",
        language="rust",
        cluster_id="c_rs",
        file_path="src/a.rs",
        bug_category="missing_mut",
        buggy_code="pub fn inc(n: i32) -> i32 {\n    let x = n;\n    x += 1;\n    x\n}\n",
        fixed_code="pub fn inc(n: i32) -> i32 {\n    let mut x = n;\n    x += 1;\n    x\n}\n",
        compiler_diag="src/a.rs:3:5: error: [E0384] cannot assign\n",
        required_declarations=("pub fn inc(",),
    )
    ts_task = RepairTask(
        task_id="ts_rlvr_hunk",
        split="train",
        language="typescript",
        cluster_id="c_ts",
        file_path="src/b.ts",
        bug_category="ts_return_type",
        buggy_code="export function dbl(n: number): string {\n  return n * 2;\n}\n",
        fixed_code="export function dbl(n: number): number {\n  return n * 2;\n}\n",
        compiler_diag="src/b.ts:2:3: error: [TS2322] Type 'number' is not assignable to type 'string'.\n",
        required_declarations=("export function dbl(",),
    )
    rlvr_cfg = RLVRConfig(
        num_steps=1,
        prompts_per_step=2,
        group_size=2,
        ppo_epochs=1,
        micro_batch_size=2,
        seq_len=192,
        max_patches=64,
        max_new_bytes=12,
        verify_workers=2,
        run_tests=False,
        repair_format="hunk",
        seed=7,
    )
    res = run_rlvr_training(t_cfg, rlvr_cfg, params_pure, [rs_task, ts_task])
    assert res["num_steps"] == 1
    assert len(res["history"]) == 1
    assert "apply_rate" in res["history"][0]
