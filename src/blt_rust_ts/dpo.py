"""Phase 9 On-Policy Preference Pair Builder and Stabilized RPO-Style DPO + NLL + Strong Forward KL Trainer.

Objective:
    L_total = w_dpo * L_DPO(y_chosen, y_rejected | x; beta, ref)
            + w_sft * L_MTP_NLL(y_chosen | x)
            + w_kl  * KL(p_ref(. | x, y_chosen_<t) || p_theta(. | x, y_chosen_<t))

Key stability properties:
- Length-normalized (`"mean"`, default) or summed (`"sum"`) DPO margin prevents length bias
  when pairing multi-line structural repairs (`y_chosen`, 60-150 B) against short `noop_span`
  copy-back failures (`y_rejected`, 20-40 B).
- Full MTP NLL anchor (`w_sft`) keeps horizon-0 and horizon-1 heads calibrated and prevents BPB collapse.
- Exact 256-byte categorical forward KL (`w_kl`, proven zero-overfit in Phase 7B) anchors the
  chosen-completion distribution to the frozen reference (`phase7b`) while allowing DPO to
  directly suppress `noop_span`, `span_not_found`, `compile_fail`, and `cheat_rejected` negatives.
- Strict unseen `hard_val_select` (32 tasks) checkpoint guard enforces `Cheat == 0`,
  `Comp BPB` non-degradation, TS non-regression, and tracks `noop_span` reduction.
"""

from __future__ import annotations

import base64
import dataclasses
import functools
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from blt_rust_ts.bytes import EOS_BYTE, PAD_BYTE
from blt_rust_ts.generate import BatchedByteGenerator
from blt_rust_ts.model.blt import compute_mtp_loss
from blt_rust_ts.model.config import EntropyModelConfig, TrainConfig
from blt_rust_ts.optim import build_optimizer
from blt_rust_ts.patcher import heuristic_byte_entropies
from blt_rust_ts.repack import _as_pure_dict, repack_sequence_from_entropies
from blt_rust_ts.repair.eval_harness import evaluate_repair_bpb, evaluate_repair_tasks_two_turn
from blt_rust_ts.repair.hunk import apply_hunk_patch, extract_minimal_hunk_patch
from blt_rust_ts.repair.protocol import (
    DEFAULT_TURN2_MAX_PROMPT_BYTES,
    RepairTask,
)
from blt_rust_ts.repair.verifier import (
    DEFAULT_EXEC_TIMEOUT,
    RepairVerification,
    is_noop_patch_error,
)
from blt_rust_ts.rft import compute_exact_categorical_kl
from blt_rust_ts.rlvr import compute_next_byte_logprobs_from_logits

Array = jax.Array

FailureType = Literal[
    "api_mutated",
    "unnatural_stub",
    "noop_span",
    "cheat_rejected",
    "span_not_found",
    "compile_fail",
    "test_fail",
    "apply_other",
]

_FAILURE_PRIORITY: dict[str, int] = {
    "api_mutated": 0,
    "unnatural_stub": 0,
    "noop_span": 1,
    "cheat_rejected": 2,
    "span_not_found": 3,
    "compile_fail": 4,
    "test_fail": 5,
    "apply_other": 6,
}


@dataclasses.dataclass(frozen=True)
class PreferencePair:
    """Single `(x, y_chosen, y_rejected)` on-policy preference pair for DPO+NLL+KL training."""

    pair_id: str
    task_id: str
    cluster_id: str
    language: str
    turn: int
    failure_type: str
    chosen_source: str
    prompt_bytes_b64: str
    chosen_bytes_b64: str
    rejected_bytes_b64: str
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_bytes(
        cls,
        *,
        pair_id: str,
        task_id: str,
        cluster_id: str,
        language: str,
        turn: int,
        failure_type: str,
        chosen_source: str,
        prompt_bytes: bytes,
        chosen_bytes: bytes,
        rejected_bytes: bytes,
        metadata: dict[str, Any] | None = None,
    ) -> PreferencePair:
        return cls(
            pair_id=pair_id,
            task_id=task_id,
            cluster_id=cluster_id,
            language=language,
            turn=int(turn),
            failure_type=failure_type,
            chosen_source=chosen_source,
            prompt_bytes_b64=base64.b64encode(bytes(prompt_bytes)).decode("ascii"),
            chosen_bytes_b64=base64.b64encode(bytes(chosen_bytes)).decode("ascii"),
            rejected_bytes_b64=base64.b64encode(bytes(rejected_bytes)).decode("ascii"),
            metadata=dict(metadata or {}),
        )

    def prompt_bytes(self) -> bytes:
        return base64.b64decode(self.prompt_bytes_b64.encode("ascii"))

    def chosen_bytes(self) -> bytes:
        return base64.b64decode(self.chosen_bytes_b64.encode("ascii"))

    def rejected_bytes(self) -> bytes:
        return base64.b64decode(self.rejected_bytes_b64.encode("ascii"))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> PreferencePair:
        return cls(
            pair_id=str(row["pair_id"]),
            task_id=str(row["task_id"]),
            cluster_id=str(row["cluster_id"]),
            language=str(row["language"]),
            turn=int(row["turn"]),
            failure_type=str(row["failure_type"]),
            chosen_source=str(row["chosen_source"]),
            prompt_bytes_b64=str(row["prompt_bytes_b64"]),
            chosen_bytes_b64=str(row["chosen_bytes_b64"]),
            rejected_bytes_b64=str(row["rejected_bytes_b64"]),
            metadata=dict(row.get("metadata") or {}),
        )


def save_preference_pairs(pairs: Sequence[PreferencePair], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for p in pairs:
            fh.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
    return out


def load_preference_pairs(path: str | Path) -> list[PreferencePair]:
    p = Path(path)
    pairs: list[PreferencePair] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                pairs.append(PreferencePair.from_dict(json.loads(s)))
    return pairs


def classify_failure_type(
    ver: RepairVerification,
    *,
    reject_api_mutated: bool = False,
    reject_unnatural_stub: bool = False,
) -> FailureType:
    """Categorize a failing/undesirable rollout into a canonical negative class for DPO weighting."""
    if ver.is_cheat:
        return "cheat_rejected"
    if not ver.patch_applied:
        if is_noop_patch_error(ver.patch_error):
            return "noop_span"
        if "span_not_found" in ver.patch_error:
            return "span_not_found"
        return "apply_other"
    if reject_unnatural_stub and ver.has_unnatural_stub:
        return "unnatural_stub"
    if reject_api_mutated and not ver.api_preserved:
        return "api_mutated"
    if not ver.compile_ok:
        return "compile_fail"
    return "test_fail"


def build_preference_pairs_from_rollouts(
    *,
    tasks: Sequence[RepairTask],
    prompt_bytes_list: Sequence[bytes],
    candidates_per_task: Sequence[Sequence[str]],
    verifications_per_task: Sequence[Sequence[RepairVerification]],
    turn: int = 1,
    base_codes: Sequence[str] | None = None,
    min_diff_threshold: float = 0.80,
    max_sample_bytes: int = 1020,
    max_pairs_per_task: int = 2,
    reject_api_mutated: bool = False,
    reject_unnatural_stub: bool = False,
) -> dict[str, Any]:
    """Construct verified `(x, y_chosen, y_rejected)` pairs from on-policy rollouts.

    Prioritizes `api_mutated` / `unnatural_stub` > `noop_span` > `cheat_rejected` >
    `span_not_found` > `compile_fail` > `test_fail`.
    Uses 0-cheat verified passing self-rollouts as `y_chosen` when available, falling back to
    lossless-verified Gold Hunk patches relative to `base_code` (`task.buggy_code` for Turn 1).
    """
    n = len(tasks)
    if not (n == len(prompt_bytes_list) == len(candidates_per_task) == len(verifications_per_task)):
        raise ValueError("Mismatched tasks / prompts / candidates / verifications lengths")
    if base_codes is not None and len(base_codes) != n:
        raise ValueError("base_codes length must match tasks length")

    pairs: list[PreferencePair] = []
    skipped_no_chosen = 0
    skipped_too_long = 0
    skipped_no_failure = 0
    by_lang: Counter[str] = Counter()
    by_failure: Counter[str] = Counter()
    by_source: Counter[str] = Counter()

    for i, (task, prompt_b, cands, vers) in enumerate(
        zip(tasks, prompt_bytes_list, candidates_per_task, verifications_per_task)
    ):
        base_code = base_codes[i] if base_codes is not None else task.buggy_code

        # 1. Pick best 0-cheat passing self-rollout if available.
        chosen_text: str | None = None
        chosen_source = "gold_hunk"
        best_self_score: tuple[float, float, int] | None = None

        for cand_text, ver in zip(cands, vers):
            if ver.is_cheat or not ver.patch_applied or not ver.passed:
                continue
            if reject_unnatural_stub and ver.has_unnatural_stub:
                continue
            if reject_api_mutated and not ver.api_preserved:
                continue
            if ver.minimal_diff_score < float(min_diff_threshold):
                continue
            patched = ver.patched_code
            if not patched.strip() or patched.strip() == base_code.strip():
                continue
            cand_norm = extract_minimal_hunk_patch(base_code, patched)
            rt = apply_hunk_patch(base_code, cand_norm)
            if not rt.ok or rt.patched_code != patched:
                continue
            if len(prompt_b) + len(cand_norm.encode("utf-8")) + 1 > max_sample_bytes:
                continue
            sc = (float(ver.reward), float(ver.minimal_diff_score), -len(cand_norm))
            if best_self_score is None or sc > best_self_score:
                best_self_score = sc
                chosen_text = cand_norm
                chosen_source = "self_rollout"

        # 2. Fallback to lossless verified Gold Hunk relative to base_code.
        if chosen_text is None:
            if base_code != task.fixed_code:
                gold_patch = extract_minimal_hunk_patch(base_code, task.fixed_code)
                rt_g = apply_hunk_patch(base_code, gold_patch)
                if rt_g.ok and rt_g.patched_code == task.fixed_code:
                    if len(prompt_b) + len(gold_patch.encode("utf-8")) + 1 <= max_sample_bytes:
                        chosen_text = gold_patch
                        chosen_source = "gold_hunk"

        if chosen_text is None:
            skipped_no_chosen += 1
            continue

        chosen_b = chosen_text.encode("utf-8")

        # 3. Collect authentic failing / API-mutating / stub rollouts distinct from chosen.
        neg_candidates: list[tuple[int, str, str, str]] = []
        seen_rej: set[str] = {chosen_text.strip()}
        for cand_text, ver in zip(cands, vers):
            is_quality_neg = (reject_unnatural_stub and ver.has_unnatural_stub) or (
                reject_api_mutated and not ver.api_preserved
            )
            if ver.passed and not ver.is_cheat and not is_quality_neg:
                continue
            rej_clean = cand_text.strip()
            if not rej_clean or rej_clean in seen_rej:
                continue
            rej_b = cand_text.encode("utf-8")
            if len(prompt_b) + len(rej_b) + 1 > max_sample_bytes:
                skipped_too_long += 1
                continue
            seen_rej.add(rej_clean)
            ftype = classify_failure_type(
                ver,
                reject_api_mutated=reject_api_mutated,
                reject_unnatural_stub=reject_unnatural_stub,
            )
            prio = _FAILURE_PRIORITY.get(ftype, 9)
            neg_candidates.append((prio, ftype, cand_text, ver.patch_error))

        if not neg_candidates:
            skipped_no_failure += 1
            continue

        neg_candidates.sort(key=lambda item: (item[0], len(item[2])))

        # Prefer distinct failure types first (e.g., 1 noop_span + 1 compile_fail) up to max_pairs_per_task.
        selected: list[tuple[int, str, str, str]] = []
        used_types: set[str] = set()
        for item in neg_candidates:
            if len(selected) >= max_pairs_per_task:
                break
            if item[1] not in used_types:
                selected.append(item)
                used_types.add(item[1])
        for item in neg_candidates:
            if len(selected) >= max_pairs_per_task:
                break
            if item not in selected:
                selected.append(item)

        for p_idx, (_, ftype, rej_text, patch_err) in enumerate(selected):
            pair = PreferencePair.from_bytes(
                pair_id=f"{task.task_id}__t{turn}__p{p_idx}_{ftype}",
                task_id=task.task_id,
                cluster_id=task.cluster_id,
                language=task.language,
                turn=turn,
                failure_type=ftype,
                chosen_source=chosen_source,
                prompt_bytes=prompt_b,
                chosen_bytes=chosen_b,
                rejected_bytes=rej_text.encode("utf-8"),
                metadata={
                    "bug_category": task.bug_category,
                    "patch_error": patch_err,
                    "chosen_len_bytes": len(chosen_b),
                    "rejected_len_bytes": len(rej_text.encode("utf-8")),
                },
            )
            pairs.append(pair)
            by_lang[task.language] += 1
            by_failure[ftype] += 1
            by_source[chosen_source] += 1

    stats = {
        "turn": int(turn),
        "input_tasks": n,
        "pairs_built": len(pairs),
        "unique_tasks_with_pairs": len({p.task_id for p in pairs}),
        "skipped_no_chosen": skipped_no_chosen,
        "skipped_too_long": skipped_too_long,
        "skipped_no_failure": skipped_no_failure,
        "by_language": dict(sorted(by_lang.items())),
        "by_failure_type": dict(sorted(by_failure.items())),
        "by_chosen_source": dict(sorted(by_source.items())),
    }
    return {"pairs": pairs, "stats": stats}


def balance_preference_pairs(
    pairs: Sequence[PreferencePair],
    *,
    noop_weight: int = 2,
    cheat_weight: int = 3,
    span_not_found_weight: int = 1,
    api_mutated_weight: int = 3,
    stub_weight: int = 3,
    seed: int = 942,
) -> tuple[list[PreferencePair], dict[str, Any]]:
    """Upweight `api_mutated`/`unnatural_stub`/`noop_span`/`cheat_rejected` negatives and balance Rust/TS 50:50."""
    if not pairs:
        return [], {"total": 0, "by_language": {}, "by_failure_type": {}, "by_turn": {}}

    rng = np.random.default_rng(seed)

    def _expand(items: Sequence[PreferencePair]) -> list[PreferencePair]:
        out: list[PreferencePair] = []
        for p in items:
            if p.failure_type == "api_mutated":
                mult = max(1, int(api_mutated_weight))
            elif p.failure_type == "unnatural_stub":
                mult = max(1, int(stub_weight))
            elif p.failure_type == "noop_span":
                mult = max(1, int(noop_weight))
            elif p.failure_type == "cheat_rejected":
                mult = max(1, int(cheat_weight))
            elif p.failure_type == "span_not_found":
                mult = max(1, int(span_not_found_weight))
            else:
                mult = 1
            out.extend([p] * mult)
        return out

    rs_exp = _expand([p for p in pairs if p.language == "rust"])
    ts_exp = _expand([p for p in pairs if p.language == "typescript"])

    if rs_exp and ts_exp:
        target = max(len(rs_exp), len(ts_exp))

        def _match_len(pool: list[PreferencePair], n_target: int) -> list[PreferencePair]:
            if len(pool) >= n_target:
                return list(pool[:n_target])
            extra = n_target - len(pool)
            idx = rng.choice(len(pool), size=extra, replace=True)
            return list(pool) + [pool[int(j)] for j in idx]

        combined = _match_len(rs_exp, target) + _match_len(ts_exp, target)
    else:
        combined = rs_exp + ts_exp

    order = rng.permutation(len(combined))
    shuffled = [combined[int(i)] for i in order]
    stats = {
        "total": len(shuffled),
        "unique_pairs": len({p.pair_id for p in shuffled}),
        "by_language": dict(sorted(Counter(p.language for p in shuffled).items())),
        "by_failure_type": dict(sorted(Counter(p.failure_type for p in shuffled).items())),
        "by_turn": {str(k): int(v) for k, v in sorted(Counter(p.turn for p in shuffled).items())},
        "by_chosen_source": dict(sorted(Counter(p.chosen_source for p in shuffled).items())),
    }
    return shuffled, stats


def _pack_byte_sequences(
    prompts: Sequence[bytes],
    completions: Sequence[bytes],
    *,
    seq_len: int,
    max_patches: int,
    max_patch_len: int,
    tau: float,
    delta_tau: float,
    entropy_batch_fn: Any | None,
    entropy_params: dict[str, Any] | None,
    entropy_batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n = len(prompts)
    padded_u8 = np.full((n, seq_len), PAD_BYTE, dtype=np.uint8)
    valid_lens = np.zeros((n,), dtype=np.int32)
    for i in range(n):
        seq = bytes(prompts[i]) + bytes(completions[i]) + bytes([EOS_BYTE])
        copy_n = min(len(seq), seq_len)
        padded_u8[i, :copy_n] = np.frombuffer(seq[:copy_n], dtype=np.uint8)
        valid_lens[i] = copy_n

    if entropy_batch_fn is not None and entropy_params is not None:
        ent_chunks: list[np.ndarray] = []
        bs = max(1, int(entropy_batch_size))
        for start in range(0, n, bs):
            chunk = padded_u8[start : start + bs]
            real_b = chunk.shape[0]
            if real_b < bs:
                pad_rows = np.full((bs - real_b, seq_len), PAD_BYTE, dtype=np.uint8)
                chunk_pad = np.concatenate([chunk, pad_rows], axis=0)
            else:
                chunk_pad = chunk
            ent_c = np.asarray(
                entropy_batch_fn(entropy_params, jnp.asarray(chunk_pad, dtype=jnp.int32)),
                dtype=np.float32,
            )[:real_b]
            ent_chunks.append(ent_c)
        ent_batch = np.concatenate(ent_chunks, axis=0)
    else:
        ent_batch = np.zeros((n, seq_len), dtype=np.float32)
        for i in range(n):
            vn = int(valid_lens[i])
            if vn > 0:
                ent_batch[i, :vn] = heuristic_byte_entropies(padded_u8[i, :vn])

    b_arr = np.full((n, seq_len), PAD_BYTE, dtype=np.int32)
    p_arr = np.zeros((n, seq_len), dtype=np.int32)
    m_arr = np.zeros((n, max_patches), dtype=np.bool_)
    trunc_cnt = 0

    for i in range(n):
        b_out, p_out, m_out, _, _, _, truncated = repack_sequence_from_entropies(
            padded_u8[i],
            ent_batch[i],
            max_patches=max_patches,
            max_patch_len=max_patch_len,
            tau=tau,
            delta_tau=delta_tau,
        )
        b_arr[i] = b_out.astype(np.int32)
        p_arr[i] = p_out.astype(np.int32)
        m_arr[i] = m_out.astype(np.bool_)
        if truncated:
            trunc_cnt += 1

    return b_arr, p_arr, m_arr, float(trunc_cnt) / float(max(n, 1))


def pack_preference_pairs(
    pairs: Sequence[PreferencePair],
    *,
    seq_len: int = 1024,
    max_patches: int = 384,
    max_patch_len: int = 16,
    tau: float = 2.6,
    delta_tau: float = 1.5,
    entropy_batch_fn: Any | None = None,
    entropy_params: dict[str, Any] | None = None,
    entropy_batch_size: int = 32,
) -> dict[str, Any]:
    """Pack `(x, y_chosen, y_rejected)` preference pairs into static BLT tensors."""
    if not pairs:
        raise ValueError("pairs must be non-empty")
    prompts = [p.prompt_bytes() for p in pairs]
    chosens = [p.chosen_bytes() for p in pairs]
    rejecteds = [p.rejected_bytes() for p in pairs]

    cb, cp, cm, trunc_c = _pack_byte_sequences(
        prompts,
        chosens,
        seq_len=seq_len,
        max_patches=max_patches,
        max_patch_len=max_patch_len,
        tau=tau,
        delta_tau=delta_tau,
        entropy_batch_fn=entropy_batch_fn,
        entropy_params=entropy_params,
        entropy_batch_size=entropy_batch_size,
    )
    rb, rp, rm, trunc_r = _pack_byte_sequences(
        prompts,
        rejecteds,
        seq_len=seq_len,
        max_patches=max_patches,
        max_patch_len=max_patch_len,
        tau=tau,
        delta_tau=delta_tau,
        entropy_batch_fn=entropy_batch_fn,
        entropy_params=entropy_params,
        entropy_batch_size=entropy_batch_size,
    )
    return {
        "num_pairs": len(pairs),
        "chosen_byte_ids": cb,
        "chosen_patch_ids": cp,
        "chosen_patch_mask": cm,
        "rejected_byte_ids": rb,
        "rejected_patch_ids": rp,
        "rejected_patch_mask": rm,
        "truncated_chosen_ratio": round(trunc_c, 6),
        "truncated_rejected_ratio": round(trunc_r, 6),
    }


def compute_dpo_nll_kl_loss(
    chosen_mtp_logits: Array,
    rejected_mtp_logits: Array,
    ref_chosen_mtp_logits: Array,
    ref_rejected_mtp_logits: Array,
    chosen_byte_ids: Array,
    rejected_byte_ids: Array,
    *,
    beta: float = 2.0,
    w_dpo: float = 0.5,
    w_sft: float = 1.0,
    w_kl: float = 0.8,
    length_norm: Literal["mean", "sum"] = "mean",
    mtp_weights: tuple[float, ...] = (1.0, 0.5),
    prompt_loss_weight: float = 0.05,
) -> tuple[Array, dict[str, Array]]:
    """Compute stabilized RPO-style `w_dpo * L_DPO + w_sft * L_MTP_NLL + w_kl * KL(p_ref || p_theta)`."""
    lp_c, mask_c = compute_next_byte_logprobs_from_logits(chosen_mtp_logits, chosen_byte_ids)
    lp_r, mask_r = compute_next_byte_logprobs_from_logits(rejected_mtp_logits, rejected_byte_ids)
    ref_lp_c, _ = compute_next_byte_logprobs_from_logits(ref_chosen_mtp_logits, chosen_byte_ids)
    ref_lp_r, _ = compute_next_byte_logprobs_from_logits(ref_rejected_mtp_logits, rejected_byte_ids)

    mask_c_f = mask_c.astype(jnp.float32)
    mask_r_f = mask_r.astype(jnp.float32)
    len_c = jnp.maximum(jnp.sum(mask_c_f, axis=-1), 1.0)
    len_r = jnp.maximum(jnp.sum(mask_r_f, axis=-1), 1.0)

    diff_c = (lp_c - ref_lp_c) * mask_c_f
    diff_r = (lp_r - ref_lp_r) * mask_r_f
    if length_norm == "mean":
        delta_c = jnp.sum(diff_c, axis=-1) / len_c
        delta_r = jnp.sum(diff_r, axis=-1) / len_r
    elif length_norm == "sum":
        delta_c = jnp.sum(diff_c, axis=-1)
        delta_r = jnp.sum(diff_r, axis=-1)
    else:
        raise ValueError(f"Unsupported length_norm: {length_norm!r}")

    margin = delta_c - delta_r
    dpo_loss = jnp.mean(jax.nn.softplus(-jnp.asarray(float(beta), dtype=jnp.float32) * margin))

    nll_loss, nll_metrics = compute_mtp_loss(
        chosen_mtp_logits,
        chosen_byte_ids,
        mtp_weights=mtp_weights,
        prompt_loss_weight=prompt_loss_weight,
    )
    kl_loss = compute_exact_categorical_kl(
        chosen_mtp_logits[:, :-1, 0, :],
        ref_chosen_mtp_logits[:, :-1, 0, :],
        mask_c,
    )

    total_loss = (
        jnp.asarray(float(w_dpo), dtype=jnp.float32) * dpo_loss
        + jnp.asarray(float(w_sft), dtype=jnp.float32) * nll_loss
        + jnp.asarray(float(w_kl), dtype=jnp.float32) * kl_loss
    )
    metrics = {
        "loss": total_loss,
        "dpo_loss": dpo_loss,
        "nll_loss": nll_loss,
        "kl_loss": kl_loss,
        "margin": jnp.mean(margin),
        "chosen_delta": jnp.mean(delta_c),
        "rejected_delta": jnp.mean(delta_r),
        "pref_acc": jnp.mean((margin > 0.0).astype(jnp.float32)),
        "chosen_logp_mean": jnp.mean(jnp.sum(lp_c * mask_c_f, axis=-1) / len_c),
        "rejected_logp_mean": jnp.mean(jnp.sum(lp_r * mask_r_f, axis=-1) / len_r),
        "completion_bpb": nll_metrics.get("completion_bpb", nll_metrics["bpb"]),
    }
    return total_loss, metrics


def make_dpo_nll_kl_train_step(
    graphdef: nnx.GraphDef,
    rest_state: nnx.State,
    tx: optax.GradientTransformation,
    *,
    beta: float = 2.0,
    w_dpo: float = 0.5,
    w_sft: float = 1.0,
    w_kl: float = 0.8,
    length_norm: Literal["mean", "sum"] = "mean",
    mtp_weights: tuple[float, ...] = (1.0, 0.5),
    prompt_loss_weight: float = 0.05,
    grad_accum_steps: int = 1,
    donate: bool = True,
):
    """Compile a pure-JAX RPO-style DPO + NLL Anchor + Strong Forward KL training step."""
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

    def _micro_loss_fn(
        p_pure: dict[str, Any],
        ref_pure: dict[str, Any],
        micro_batch: dict[str, Array],
    ) -> tuple[Array, dict[str, Array]]:
        cb = micro_batch["chosen_byte_ids"]
        cp = micro_batch["chosen_patch_ids"]
        cm = micro_batch["chosen_patch_mask"]
        rb = micro_batch["rejected_byte_ids"]
        rp = micro_batch["rejected_patch_ids"]
        rm = micro_batch["rejected_patch_mask"]

        model = nnx.merge(graphdef, nnx.State(p_pure), rest_state)
        chosen_logits = model(cb, cp, cm)
        rejected_logits = model(rb, rp, rm)

        ref_model = nnx.merge(graphdef, nnx.State(ref_pure), rest_state)
        ref_chosen_logits = jax.lax.stop_gradient(ref_model(cb, cp, cm))
        ref_rejected_logits = jax.lax.stop_gradient(ref_model(rb, rp, rm))

        return compute_dpo_nll_kl_loss(
            chosen_logits,
            rejected_logits,
            ref_chosen_logits,
            ref_rejected_logits,
            cb,
            rb,
            beta=beta,
            w_dpo=w_dpo,
            w_sft=w_sft,
            w_kl=w_kl,
            length_norm=length_norm,
            mtp_weights=mtp_weights,
            prompt_loss_weight=prompt_loss_weight,
        )

    donate_argnums = (0, 1) if donate else ()

    @functools.partial(jax.jit, donate_argnums=donate_argnums)
    def train_step(
        params_pure: dict[str, Any],
        opt_state: Any,
        ref_pure: dict[str, Any],
        batch: dict[str, Array],
    ) -> tuple[dict[str, Any], Any, dict[str, Array]]:
        if grad_accum_steps == 1:
            (_, metrics), grads = jax.value_and_grad(_micro_loss_fn, has_aux=True)(
                params_pure, ref_pure, batch
            )
            grads_fp32 = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32), grads)
        else:
            zero_grads = jax.tree_util.tree_map(
                lambda p: jnp.zeros_like(p, dtype=jnp.float32), params_pure
            )

            def _accum_body(
                acc_grads: dict[str, Any], micro_batch: dict[str, Array]
            ) -> tuple[dict[str, Any], dict[str, Array]]:
                (_, micro_metrics), micro_grads = jax.value_and_grad(_micro_loss_fn, has_aux=True)(
                    params_pure, ref_pure, micro_batch
                )
                next_grads = jax.tree_util.tree_map(
                    lambda a, g: a + g.astype(jnp.float32), acc_grads, micro_grads
                )
                return next_grads, micro_metrics

            summed_grads, stacked_metrics = jax.lax.scan(_accum_body, zero_grads, batch)
            inv_g = jnp.asarray(1.0 / float(grad_accum_steps), dtype=jnp.float32)
            grads_fp32 = jax.tree_util.tree_map(lambda g: g * inv_g, summed_grads)
            metrics = {k: jnp.mean(v) for k, v in stacked_metrics.items()}

        updates, new_opt_state = tx.update(grads_fp32, opt_state, params_pure)
        new_params = optax.apply_updates(params_pure, updates)
        metrics = dict(metrics)
        metrics["grad_norm"] = optax.tree.norm(grads_fp32)
        return new_params, new_opt_state, metrics

    return train_step


def should_accept_phase9_checkpoint(
    *,
    turn2_pass_at_1: float,
    turn1_pass_at_1: float,
    ts_turn2_pass_at_1: float,
    total_noop_span: int,
    comp_bpb: float,
    mean_reward: float,
    turn1_cheat_count: int,
    turn2_cheat_count: int,
    best_turn2_pass_at_1: float,
    best_turn1_pass_at_1: float,
    best_total_noop_span: int,
    best_comp_bpb: float,
    best_mean_reward: float,
    init_comp_bpb: float,
    max_bpb_degradation: float = 0.015,
    min_ts_turn2_pass_at_1: float = 0.0,
) -> bool:
    """Strict Phase 9 Val guard: 0-cheat, BPB non-degradation, TS non-regression, pass@1 & noop reduction."""
    if int(turn1_cheat_count) != 0 or int(turn2_cheat_count) != 0:
        return False
    if not (
        math.isfinite(turn2_pass_at_1)
        and math.isfinite(turn1_pass_at_1)
        and math.isfinite(ts_turn2_pass_at_1)
        and math.isfinite(comp_bpb)
    ):
        return False
    if math.isfinite(init_comp_bpb) and comp_bpb > init_comp_bpb + float(max_bpb_degradation):
        return False
    if ts_turn2_pass_at_1 + 1e-6 < float(min_ts_turn2_pass_at_1):
        return False

    eps = 1e-6
    if turn2_pass_at_1 > best_turn2_pass_at_1 + eps:
        return True
    if abs(turn2_pass_at_1 - best_turn2_pass_at_1) <= eps:
        if turn1_pass_at_1 > best_turn1_pass_at_1 + eps:
            return True
        if abs(turn1_pass_at_1 - best_turn1_pass_at_1) <= eps:
            if int(total_noop_span) < int(best_total_noop_span):
                return True
            if int(total_noop_span) == int(best_total_noop_span):
                if comp_bpb < best_comp_bpb - 1e-4:
                    return True
                if abs(comp_bpb - best_comp_bpb) <= 1e-4 and mean_reward > best_mean_reward + eps:
                    return True
    return False


def eval_phase9_val_point(
    cfg: TrainConfig,
    params_pure: dict[str, Any],
    val_shards: str | Path,
    val_select_tasks: Sequence[RepairTask],
    *,
    entropy_model_cfg: EntropyModelConfig | None,
    entropy_params: dict[str, Any] | None,
    generator: BatchedByteGenerator,
    max_new_bytes: int = 160,
    max_prompt_bytes: int = DEFAULT_TURN2_MAX_PROMPT_BYTES,
    verify_workers: int = 12,
    include_case_b_anchor_hint: bool = True,
    allow_unique_offset: bool = False,
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate unseen `hard_val_select` (32 tasks) with Comp BPB, 1T/2T pass@1, Rust/TS, and `noop_span` counts."""
    bpb_res = evaluate_repair_bpb(
        cfg, params_pure, val_shards, batch_size=cfg.batch_size, cache_dir=cache_dir
    )
    ev = evaluate_repair_tasks_two_turn(
        cfg,
        params_pure,
        val_select_tasks,
        stage_name="Phase9-Val-Select",
        val_shards=None,
        entropy_model_cfg=entropy_model_cfg,
        entropy_params=entropy_params,
        k=1,
        gen_batch_size=generator.batch_size,
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        max_new_bytes=max_new_bytes,
        max_prompt_bytes=max_prompt_bytes,
        sample_temperature=0.0,
        seed=cfg.seed,
        verify_workers=verify_workers,
        exec_timeout=exec_timeout,
        include_case_b_anchor_hint=include_case_b_anchor_hint,
        allow_unique_offset=allow_unique_offset,
        generator=generator,
        cache_dir=cache_dir,
    )
    ov1 = ev["turn1_overall"]
    ov2 = ev["overall"]
    bl1 = ev["turn1_by_language"]
    bl2 = ev["by_language"]
    t2s = ev["turn2_stats"]
    t1_fb = ev.get("turn1_failure_breakdown") or {}
    t2_fb = ev.get("failure_breakdown") or {}
    t1_noop = int(t1_fb.get("apply_fail:noop_span", 0))
    t2_noop = int(t2_fb.get("apply_fail:noop_span", 0))
    return {
        "comp_bpb": float(bpb_res["completion_bpb"]),
        "overall_bpb": float(bpb_res["overall_bpb"]),
        "turn1_pass_at_1": float(ov1["pass_at_1"]),
        "turn1_passed_count": int(ov1["pass_at_1_count"]),
        "turn2_pass_at_1": float(ov2["pass_at_1"]),
        "turn2_passed_count": int(ov2["pass_at_1_count"]),
        "total_val": len(val_select_tasks),
        "rust_1t_pass_at_1": float(bl1.get("rust", {}).get("pass_at_1", 0.0)),
        "ts_1t_pass_at_1": float(bl1.get("typescript", {}).get("pass_at_1", 0.0)),
        "rust_2t_pass_at_1": float(bl2.get("rust", {}).get("pass_at_1", 0.0)),
        "ts_2t_pass_at_1": float(bl2.get("typescript", {}).get("pass_at_1", 0.0)),
        "turn2_recovered": int(t2s["total_recovered"]),
        "case_a_recovered": int(t2s["case_a_recovered"]),
        "case_b_recovered": int(t2s["case_b_recovered"]),
        "turn1_noop_span": t1_noop,
        "turn2_noop_span": t2_noop,
        "total_noop_span": t1_noop + t2_noop,
        "mean_reward": float(ov2["mean_reward_at_1"]),
        "turn1_cheat_count": int(t2s["turn1_cheat_count"]),
        "turn2_cheat_count": int(t2s["turn2_cheat_count"]),
        "cheat_count": int(t2s["turn1_cheat_count"]) + int(t2s["turn2_cheat_count"]),
    }


@dataclasses.dataclass
class DPOTrainConfig:
    """Hyperparameters for Phase 9 RPO-style DPO + NLL Anchor + Strong Forward KL training."""

    max_steps: int = 48
    micro_batch_size: int = 2
    grad_accum_steps: int = 8
    beta: float = 2.0
    w_dpo: float = 0.50
    w_sft: float = 1.00
    w_kl: float = 0.80
    length_norm: Literal["mean", "sum"] = "mean"
    prompt_loss_weight: float = 0.05
    muon_lr: float = 1.5e-5
    adamw_lr: float = 3.5e-6
    warmup_steps: int = 5
    eval_every: int = 12
    log_every: int = 4
    max_new_bytes: int = 160
    max_prompt_bytes: int = DEFAULT_TURN2_MAX_PROMPT_BYTES
    verify_workers: int = 12
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT
    include_case_b_anchor_hint: bool = True
    allow_unique_offset: bool = False
    max_bpb_degradation: float = 0.015
    max_ts_drop: float = 0.0625
    seed: int = 942


def run_phase9_dpo_training(
    cfg: TrainConfig,
    dpo_cfg: DPOTrainConfig,
    params_init: dict[str, Any],
    packed_pairs: dict[str, Any],
    val_shards: str | Path,
    val_select_tasks: Sequence[RepairTask],
    *,
    params_ref: dict[str, Any] | None = None,
    entropy_model_cfg: EntropyModelConfig | None = None,
    entropy_params: dict[str, Any] | None = None,
    generator: BatchedByteGenerator | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Phase 9 RPO-style DPO+NLL+KL training with strict unseen `hard_val_select` guarding."""
    from blt_rust_ts.train import build_model

    t0 = time.perf_counter()
    num_pairs = int(packed_pairs["num_pairs"])
    step_pairs = dpo_cfg.micro_batch_size * dpo_cfg.grad_accum_steps
    if num_pairs < step_pairs:
        raise ValueError(f"Need at least {step_pairs} packed pairs, got {num_pairs}")

    import copy

    rcfg = copy.deepcopy(cfg)
    rcfg.seed = dpo_cfg.seed
    rcfg.max_steps = dpo_cfg.max_steps
    rcfg.optim.muon_lr = dpo_cfg.muon_lr
    rcfg.optim.adamw_lr = dpo_cfg.adamw_lr
    rcfg.optim.warmup_steps = dpo_cfg.warmup_steps
    rcfg.optim.stable_steps = max(1, dpo_cfg.max_steps // 4)
    rcfg.optim.decay_steps = max(1, dpo_cfg.max_steps - rcfg.optim.warmup_steps - rcfg.optim.stable_steps)
    rcfg.optim.decay_type = "cosine"
    rcfg.optim.min_lr_ratio = 0.05

    model = build_model(rcfg)
    graphdef, _, rest_state = nnx.split(model, nnx.Param, ...)
    params_pure = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), _as_pure_dict(params_init))
    ref_src = _as_pure_dict(params_ref) if params_ref is not None else _as_pure_dict(params_init)
    ref_pure_bf16 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.bfloat16), ref_src)

    tx, schedules = build_optimizer(params_pure, rcfg.optim)
    opt_state = tx.init(params_pure)
    train_step = make_dpo_nll_kl_train_step(
        graphdef,
        rest_state,
        tx,
        beta=dpo_cfg.beta,
        w_dpo=dpo_cfg.w_dpo,
        w_sft=dpo_cfg.w_sft,
        w_kl=dpo_cfg.w_kl,
        length_norm=dpo_cfg.length_norm,
        mtp_weights=rcfg.model.mtp_weights,
        prompt_loss_weight=dpo_cfg.prompt_loss_weight,
        grad_accum_steps=dpo_cfg.grad_accum_steps,
        donate=True,
    )
    gen = generator or BatchedByteGenerator(
        rcfg.model,
        batch_size=32,
        seq_len=rcfg.packer.seq_len,
        max_patches=rcfg.packer.max_patches,
        entropy_model_cfg=entropy_model_cfg,
    )

    v0 = eval_phase9_val_point(
        rcfg,
        params_pure,
        val_shards,
        val_select_tasks,
        entropy_model_cfg=entropy_model_cfg,
        entropy_params=entropy_params,
        generator=gen,
        max_new_bytes=dpo_cfg.max_new_bytes,
        max_prompt_bytes=dpo_cfg.max_prompt_bytes,
        verify_workers=dpo_cfg.verify_workers,
        include_case_b_anchor_hint=dpo_cfg.include_case_b_anchor_hint,
        allow_unique_offset=dpo_cfg.allow_unique_offset,
        exec_timeout=dpo_cfg.exec_timeout,
        cache_dir=cache_dir,
    )
    val_curve: list[dict[str, Any]] = [{"step": 0, **v0}]
    history: list[dict[str, Any]] = []
    non_finite_steps = 0

    init_comp_bpb = float(v0["comp_bpb"])
    min_ts_guard = max(0.0, float(v0["ts_2t_pass_at_1"]) - float(dpo_cfg.max_ts_drop))
    clean_init = v0["turn1_cheat_count"] == 0 and v0["turn2_cheat_count"] == 0
    best_t2 = float(v0["turn2_pass_at_1"]) if clean_init else -1.0
    best_t1 = float(v0["turn1_pass_at_1"]) if clean_init else -1.0
    best_noop = int(v0["total_noop_span"]) if clean_init else 10**9
    best_bpb = float(v0["comp_bpb"]) if clean_init else math.inf
    best_reward = float(v0["mean_reward"]) if clean_init else -math.inf
    best_step = 0
    best_params_host: dict[str, Any] = jax.tree_util.tree_map(lambda x: jax.device_get(x), params_pure)

    print(
        f"[p9-dpo-val] step=  0/{dpo_cfg.max_steps} | 1T={v0['turn1_pass_at_1']*100:5.1f}% "
        f"(RS={v0['rust_1t_pass_at_1']*100:4.1f}% TS={v0['ts_1t_pass_at_1']*100:4.1f}%) | "
        f"2T={v0['turn2_pass_at_1']*100:5.1f}% ({v0['turn2_passed_count']}/{v0['total_val']}: "
        f"RS={v0['rust_2t_pass_at_1']*100:4.1f}% TS={v0['ts_2t_pass_at_1']*100:4.1f}%, "
        f"+{v0['turn2_recovered']} A={v0['case_a_recovered']} B={v0['case_b_recovered']}) | "
        f"noop={v0['turn1_noop_span']}/{v0['turn2_noop_span']} | "
        f"comp_bpb={v0['comp_bpb']:.4f} | cheat={v0['turn1_cheat_count']}/{v0['turn2_cheat_count']}",
        flush=True,
    )

    rng = np.random.default_rng(dpo_cfg.seed)
    perm = rng.permutation(num_pairs)
    cursor = 0
    keys = (
        "chosen_byte_ids",
        "chosen_patch_ids",
        "chosen_patch_mask",
        "rejected_byte_ids",
        "rejected_patch_ids",
        "rejected_patch_mask",
    )

    def _next_dpo_batch() -> dict[str, Array]:
        nonlocal perm, cursor
        if cursor + step_pairs > num_pairs:
            perm = rng.permutation(num_pairs)
            cursor = 0
        idxs = perm[cursor : cursor + step_pairs]
        cursor += step_pairs
        out: dict[str, Array] = {}
        for k in keys:
            arr = packed_pairs[k][idxs]
            if dpo_cfg.grad_accum_steps > 1:
                arr = arr.reshape(dpo_cfg.grad_accum_steps, dpo_cfg.micro_batch_size, *arr.shape[1:])
            out[k] = jnp.asarray(arr)
        return out

    for step in range(1, dpo_cfg.max_steps + 1):
        ts0 = time.perf_counter()
        batch = _next_dpo_batch()
        params_pure, opt_state, metrics = train_step(params_pure, opt_state, ref_pure_bf16, batch)

        loss_v = float(metrics["loss"])
        dpo_v = float(metrics["dpo_loss"])
        nll_v = float(metrics["nll_loss"])
        kl_v = float(metrics["kl_loss"])
        margin_v = float(metrics["margin"])
        acc_v = float(metrics["pref_acc"])
        gnorm = float(metrics["grad_norm"])
        if not (math.isfinite(loss_v) and math.isfinite(kl_v) and math.isfinite(gnorm)):
            non_finite_steps += 1
        step_s = max(time.perf_counter() - ts0, 1e-6)
        lr_m = float(schedules["muon"](step - 1))
        lr_a = float(schedules["adamw"](step - 1))
        history.append(
            {
                "step": step,
                "loss": round(loss_v, 5),
                "dpo_loss": round(dpo_v, 5),
                "nll_loss": round(nll_v, 5),
                "kl_loss": round(kl_v, 5),
                "margin": round(margin_v, 5),
                "pref_acc": round(acc_v, 4),
                "chosen_delta": round(float(metrics["chosen_delta"]), 5),
                "rejected_delta": round(float(metrics["rejected_delta"]), 5),
                "grad_norm": round(gnorm, 4),
                "lr_muon": lr_m,
                "lr_adamw": lr_a,
                "step_s": round(step_s, 3),
            }
        )
        if step == 1 or step % max(dpo_cfg.log_every, 1) == 0 or step == dpo_cfg.max_steps:
            print(
                f"[p9-dpo] step={step:3d}/{dpo_cfg.max_steps} | loss={loss_v:.4f} "
                f"(dpo={dpo_v:.4f}, nll={nll_v:.4f}, kl={kl_v:.4f}) | "
                f"margin={margin_v:+.4f} acc={acc_v*100:5.1f}% | gnorm={gnorm:.3f} | {step_s:.2f}s",
                flush=True,
            )

        if step % max(dpo_cfg.eval_every, 1) == 0 or step == dpo_cfg.max_steps:
            vr = eval_phase9_val_point(
                rcfg,
                params_pure,
                val_shards,
                val_select_tasks,
                entropy_model_cfg=entropy_model_cfg,
                entropy_params=entropy_params,
                generator=gen,
                max_new_bytes=dpo_cfg.max_new_bytes,
                max_prompt_bytes=dpo_cfg.max_prompt_bytes,
                verify_workers=dpo_cfg.verify_workers,
                include_case_b_anchor_hint=dpo_cfg.include_case_b_anchor_hint,
                allow_unique_offset=dpo_cfg.allow_unique_offset,
                exec_timeout=dpo_cfg.exec_timeout,
                cache_dir=cache_dir,
            )
            val_curve.append({"step": step, **vr})
            accepted = should_accept_phase9_checkpoint(
                turn2_pass_at_1=vr["turn2_pass_at_1"],
                turn1_pass_at_1=vr["turn1_pass_at_1"],
                ts_turn2_pass_at_1=vr["ts_2t_pass_at_1"],
                total_noop_span=vr["total_noop_span"],
                comp_bpb=vr["comp_bpb"],
                mean_reward=vr["mean_reward"],
                turn1_cheat_count=vr["turn1_cheat_count"],
                turn2_cheat_count=vr["turn2_cheat_count"],
                best_turn2_pass_at_1=best_t2,
                best_turn1_pass_at_1=best_t1,
                best_total_noop_span=best_noop,
                best_comp_bpb=best_bpb,
                best_mean_reward=best_reward,
                init_comp_bpb=init_comp_bpb,
                max_bpb_degradation=dpo_cfg.max_bpb_degradation,
                min_ts_turn2_pass_at_1=min_ts_guard,
            )
            tag = ""
            if accepted:
                best_t2 = float(vr["turn2_pass_at_1"])
                best_t1 = float(vr["turn1_pass_at_1"])
                best_noop = int(vr["total_noop_span"])
                best_bpb = float(vr["comp_bpb"])
                best_reward = float(vr["mean_reward"])
                best_step = step
                best_params_host = jax.tree_util.tree_map(lambda x: jax.device_get(x), params_pure)
                tag = " *BEST*"
            elif vr["cheat_count"] > 0:
                tag = " [REJECTED:CHEAT]"
            elif vr["ts_2t_pass_at_1"] + 1e-6 < min_ts_guard:
                tag = " [REJECTED:TS_DROP]"
            elif vr["comp_bpb"] > init_comp_bpb + dpo_cfg.max_bpb_degradation:
                tag = " [REJECTED:BPB_DRIFT]"
            print(
                f"[p9-dpo-val] step={step:3d}/{dpo_cfg.max_steps} | 1T={vr['turn1_pass_at_1']*100:5.1f}% "
                f"(RS={vr['rust_1t_pass_at_1']*100:4.1f}% TS={vr['ts_1t_pass_at_1']*100:4.1f}%) | "
                f"2T={vr['turn2_pass_at_1']*100:5.1f}% ({vr['turn2_passed_count']}/{vr['total_val']}: "
                f"RS={vr['rust_2t_pass_at_1']*100:4.1f}% TS={vr['ts_2t_pass_at_1']*100:4.1f}%, "
                f"+{vr['turn2_recovered']} A={vr['case_a_recovered']} B={vr['case_b_recovered']}) | "
                f"noop={vr['turn1_noop_span']}/{vr['turn2_noop_span']} | "
                f"comp_bpb={vr['comp_bpb']:.4f} | cheat={vr['turn1_cheat_count']}/{vr['turn2_cheat_count']}{tag}",
                flush=True,
            )

    final_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x), best_params_host)
    return {
        "params": final_params,
        "best_step": best_step,
        "best_val_turn1_pass_at_1": round(best_t1, 5),
        "best_val_turn2_pass_at_1": round(best_t2, 5),
        "best_val_total_noop_span": int(best_noop),
        "best_val_comp_bpb": round(best_bpb, 5),
        "init_val_comp_bpb": round(init_comp_bpb, 5),
        "beta": float(dpo_cfg.beta),
        "w_dpo": float(dpo_cfg.w_dpo),
        "w_sft": float(dpo_cfg.w_sft),
        "w_kl": float(dpo_cfg.w_kl),
        "non_finite_steps": non_finite_steps,
        "val_curve": val_curve,
        "history": history,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
