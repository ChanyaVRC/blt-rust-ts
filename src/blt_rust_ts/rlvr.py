"""Deterministic RLVR (GRPO / RLOO) trainer for BLT + LoomFormer in JAX / Flax NNX.

Key properties:
- Group Relative Policy Optimization (GRPO) or Leave-One-Out (RLOO) advantages over
  deterministic real-compiler (`rustc` / `tsc --noEmit --strict`) + unit-test +
  anti-cheat rewards.
- Clipped policy-ratio objective (`clip_eps`) + non-negative Schulman KL penalty
  against the frozen Repair Mid-trained reference policy (`kl_coef`).
- Memory-efficient microbatched `jax.lax.scan` gradient accumulation so 150M BLT +
  LoomFormer RLVR runs comfortably on Colab L4 (bf16) and T4 (fp16 + dynamic loss scale).
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import json
import math
import time
from pathlib import Path
from typing import Any, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from blt_rust_ts.bytes import EOS_BYTE, PAD_BYTE
from blt_rust_ts.generate import BatchedByteGenerator
from blt_rust_ts.model.blt import BLTModel, compute_repair_completion_mask
from blt_rust_ts.model.config import BLTConfig, EntropyModelConfig, TrainConfig
from blt_rust_ts.patcher import heuristic_byte_entropies
from blt_rust_ts.repack import _as_pure_dict, repack_sequence_from_entropies, save_params_npz
from blt_rust_ts.repair.protocol import RepairFormat, RepairTask, extract_repair_completion
from blt_rust_ts.repair.verifier import verify_repair_batch
from blt_rust_ts.train import apply_dynamic_loss_scale_update, init_loss_scale_state

Array = jax.Array


@dataclasses.dataclass
class RLVRConfig:
    """Hyperparameters for deterministic GRPO / RLOO RLVR training."""

    num_steps: int = 40
    prompts_per_step: int = 4
    group_size: int = 4
    ppo_epochs: int = 2
    micro_batch_size: int = 4
    advantage_mode: Literal["grpo", "rloo"] = "grpo"
    advantage_clip: float = 3.0
    clip_eps: float = 0.2
    kl_coef: float = 0.04
    learning_rate: float = 1.5e-5
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    temperature: float = 0.7
    top_p: float = 0.95
    seq_len: int = 1024
    max_patches: int = 256
    max_new_bytes: int = 448
    verify_workers: int = 8
    run_tests: bool = True
    repair_format: RepairFormat = "full"
    seed: int = 42
    log_every: int = 1


def compute_group_advantages(
    rewards: Sequence[float] | np.ndarray,
    group_size: int,
    *,
    mode: Literal["grpo", "rloo"] = "grpo",
    adv_clip: float = 3.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute group-normalized advantages for `P * G` rollout rewards.

    Zero-variance groups (all rollouts in a group received identical reward) are
    explicitly assigned `0.0` advantage to prevent division noise or NaN updates.
    """
    r = np.asarray(rewards, dtype=np.float32)
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if r.ndim != 1 or r.size % group_size != 0:
        raise ValueError(f"rewards length {r.size} is not divisible by group_size={group_size}")

    num_groups = r.size // group_size
    grouped = r.reshape(num_groups, group_size)
    adv = np.zeros_like(grouped, dtype=np.float32)

    for g_idx in range(num_groups):
        row = grouped[g_idx]
        std = float(np.std(row))
        if std < eps or group_size == 1:
            adv[g_idx] = 0.0
            continue
        if mode == "rloo":
            row_sum = float(np.sum(row))
            baseline = (row_sum - row) / float(group_size - 1)
            raw_adv = row - baseline
        elif mode == "grpo":
            raw_adv = (row - float(np.mean(row))) / (std + eps)
        else:
            raise ValueError(f"Unsupported advantage mode: {mode!r}")
        clipped = np.clip(raw_adv, -abs(adv_clip), abs(adv_clip))
        # Guard against reinforcing non-compiling rollouts when a group has no passing sample:
        # keep negative pressure on cheats/worse failures, but cap positive advantage when r <= 0.
        clipped = np.where((row <= 0.0) & (clipped > 0.0), np.minimum(clipped, 0.15), clipped)
        adv[g_idx] = clipped

    return adv.reshape(-1)


def pack_rollouts_for_rlvr(
    prompt_bytes_list: Sequence[bytes],
    generated_bytes_list: Sequence[bytes],
    stopped_on_eos_list: Sequence[bool],
    *,
    seq_len: int,
    max_patches: int,
    max_patch_len: int = 16,
    tau: float = 2.6,
    delta_tau: float = 1.5,
    entropy_batch_fn: Any | None = None,
    entropy_params: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Pack `(prompt + generated + optional EOS)` rollouts into static BLT tensors."""
    n = len(prompt_bytes_list)
    if not (n == len(generated_bytes_list) == len(stopped_on_eos_list)):
        raise ValueError("Mismatched rollout list lengths")

    padded_u8 = np.full((n, seq_len), PAD_BYTE, dtype=np.uint8)
    valid_lens = np.zeros((n,), dtype=np.int32)
    for i in range(n):
        seq = bytes(prompt_bytes_list[i]) + bytes(generated_bytes_list[i])
        if stopped_on_eos_list[i]:
            seq = seq + bytes([EOS_BYTE])
        copy_n = min(len(seq), seq_len)
        padded_u8[i, :copy_n] = np.frombuffer(seq[:copy_n], dtype=np.uint8)
        valid_lens[i] = copy_n

    if entropy_batch_fn is not None and entropy_params is not None:
        ent_batch = np.asarray(
            entropy_batch_fn(entropy_params, jnp.asarray(padded_u8, dtype=jnp.int32)),
            dtype=np.float32,
        )
    else:
        ent_batch = np.zeros((n, seq_len), dtype=np.float32)
        for i in range(n):
            vn = int(valid_lens[i])
            if vn > 0:
                ent_batch[i, :vn] = heuristic_byte_entropies(padded_u8[i, :vn])

    b_arr = np.full((n, seq_len), PAD_BYTE, dtype=np.int32)
    p_arr = np.zeros((n, seq_len), dtype=np.int32)
    m_arr = np.zeros((n, max_patches), dtype=np.bool_)

    for i in range(n):
        b_out, p_out, m_out, _, _, _, _ = repack_sequence_from_entropies(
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

    return {
        "byte_ids": b_arr,
        "patch_ids": p_arr,
        "patch_mask": m_arr,
    }


def compute_next_byte_logprobs_from_logits(
    mtp_logits: Array,
    byte_ids: Array,
    *,
    pad_byte: int = PAD_BYTE,
) -> tuple[Array, Array]:
    """Extract per-position horizon-0 log-probs `[B, L-1]` and completion mask `[B, L-1]`."""
    logits_h0 = mtp_logits[:, :-1, 0, :].astype(jnp.float32)
    targets = byte_ids[:, 1:].astype(jnp.int32)
    valid = (targets != pad_byte) & (byte_ids[:, :-1] != pad_byte)
    comp_mask = compute_repair_completion_mask(byte_ids, pad_byte=pad_byte)[:, 1:] & valid

    log_probs_vocab = jax.nn.log_softmax(logits_h0, axis=-1)
    safe_targets = jnp.clip(targets, 0, log_probs_vocab.shape[-1] - 1)
    token_lp = jnp.take_along_axis(log_probs_vocab, safe_targets[..., None], axis=-1)[..., 0]
    token_lp = jnp.where(comp_mask, token_lp, jnp.asarray(0.0, dtype=jnp.float32))
    return token_lp, comp_mask


def compute_grpo_surrogate_loss(
    new_logprobs: Array,
    old_logprobs: Array,
    ref_logprobs: Array,
    comp_mask: Array,
    advantages: Array,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> tuple[Array, dict[str, Array]]:
    """Compute clipped GRPO surrogate + Schulman non-negative KL over completion bytes."""
    mask_f = comp_mask.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(mask_f), 1.0)

    log_ratio = jnp.clip(new_logprobs - old_logprobs, -10.0, 10.0)
    ratio = jnp.exp(log_ratio)
    adv = advantages[:, None].astype(jnp.float32)

    surr1 = ratio * adv
    surr2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_per_byte = -jnp.minimum(surr1, surr2)

    # Schulman unbiased non-negative KL estimator: exp(ref - new) - (ref - new) - 1 >= 0.
    ref_diff = jnp.clip(ref_logprobs - new_logprobs, -10.0, 10.0)
    kl_per_byte = jnp.exp(ref_diff) - ref_diff - 1.0

    pg_loss = jnp.sum(pg_per_byte * mask_f) / denom
    kl_loss = jnp.sum(kl_per_byte * mask_f) / denom
    total_loss = pg_loss + float(kl_coef) * kl_loss

    clipped = (jnp.abs(ratio - 1.0) > clip_eps).astype(jnp.float32)
    clip_frac = jnp.sum(clipped * mask_f) / denom

    return total_loss, {
        "loss": total_loss,
        "pg_loss": pg_loss,
        "kl": kl_loss,
        "clip_frac": clip_frac,
        "comp_bytes": jnp.sum(mask_f),
    }


def build_rlvr_optimizer(rlvr_cfg: RLVRConfig) -> optax.GradientTransformation:
    """Build low-LR warmed-up clipped AdamW optimizer for stable RLVR policy updates."""
    warmup_updates = max(1, min(3, rlvr_cfg.num_steps // 5)) * max(1, rlvr_cfg.ppo_epochs)
    sched = optax.linear_schedule(
        init_value=rlvr_cfg.learning_rate * 0.1,
        end_value=rlvr_cfg.learning_rate,
        transition_steps=warmup_updates,
    )
    return optax.chain(
        optax.clip_by_global_norm(rlvr_cfg.grad_clip_norm),
        optax.adamw(
            learning_rate=sched,
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=rlvr_cfg.weight_decay,
        ),
    )


def make_rlvr_fns(
    model_cfg: BLTConfig,
    tx: optax.GradientTransformation,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
    use_dynamic_loss_scale: bool = False,
) -> tuple[Any, Any]:
    """Compile `(compute_logprobs_fn, grpo_update_step_fn)` for `BLTModel`."""
    train_model = BLTModel(model_cfg, rngs=nnx.Rngs(0))
    graphdef, _, rest_state = nnx.split(train_model, nnx.Param, ...)

    infer_cfg = copy.deepcopy(model_cfg)
    infer_cfg.remat_global = False
    infer_cfg.local_codec.use_remat = False
    infer_cfg.global_trunk.use_remat = False
    infer_cfg.global_trunk.remat_global = False
    infer_model = BLTModel(infer_cfg, rngs=nnx.Rngs(0))
    infer_graphdef, _, infer_rest = nnx.split(infer_model, nnx.Param, ...)

    @jax.jit
    def compute_logprobs_fn(
        p_pure: dict[str, Any],
        byte_ids: Array,
        patch_ids: Array,
        patch_mask: Array,
    ) -> tuple[Array, Array]:
        m = nnx.merge(infer_graphdef, nnx.State(p_pure), infer_rest)
        mtp_logits = m(byte_ids, patch_ids, patch_mask)
        return compute_next_byte_logprobs_from_logits(mtp_logits, byte_ids)

    def _micro_grpo_loss(
        p_pure: dict[str, Any],
        micro_batch: dict[str, Array],
    ) -> tuple[Array, dict[str, Array]]:
        m = nnx.merge(graphdef, nnx.State(p_pure), rest_state)
        mtp_logits = m(
            micro_batch["byte_ids"],
            micro_batch["patch_ids"],
            micro_batch["patch_mask"],
        )
        new_lp, comp_mask = compute_next_byte_logprobs_from_logits(
            mtp_logits, micro_batch["byte_ids"]
        )
        return compute_grpo_surrogate_loss(
            new_lp,
            micro_batch["old_logprobs"],
            micro_batch["ref_logprobs"],
            comp_mask,
            micro_batch["advantages"],
            clip_eps=clip_eps,
            kl_coef=kl_coef,
        )

    if not use_dynamic_loss_scale:

        @functools.partial(jax.jit, donate_argnums=(0, 1))
        def grpo_update_step(
            params_pure: dict[str, Any],
            opt_state: Any,
            micro_batches: dict[str, Array],
        ) -> tuple[dict[str, Any], Any, dict[str, Array]]:
            zero_grads = jax.tree_util.tree_map(
                lambda p: jnp.zeros_like(p, dtype=jnp.float32), params_pure
            )

            def _accum_body(
                acc_grads: dict[str, Any], mb: dict[str, Array]
            ) -> tuple[dict[str, Any], dict[str, Array]]:
                (_, m_metrics), m_grads = jax.value_and_grad(_micro_grpo_loss, has_aux=True)(
                    params_pure, mb
                )
                next_grads = jax.tree_util.tree_map(
                    lambda a, g: a + g.astype(jnp.float32), acc_grads, m_grads
                )
                return next_grads, m_metrics

            summed_grads, stacked_metrics = jax.lax.scan(_accum_body, zero_grads, micro_batches)
            num_mb = jnp.asarray(float(micro_batches["byte_ids"].shape[0]), dtype=jnp.float32)
            grads_fp32 = jax.tree_util.tree_map(lambda g: g / num_mb, summed_grads)
            updates, new_opt_state = tx.update(grads_fp32, opt_state, params_pure)
            new_params = optax.apply_updates(params_pure, updates)

            metrics = {
                k: (jnp.sum(v) if k == "comp_bytes" else jnp.mean(v))
                for k, v in stacked_metrics.items()
            }
            metrics["grad_norm"] = optax.tree.norm(grads_fp32)
            return new_params, new_opt_state, metrics

        return compute_logprobs_fn, grpo_update_step

    @functools.partial(jax.jit, donate_argnums=(0, 1))
    def grpo_update_step_scaled(
        params_pure: dict[str, Any],
        opt_state: Any,
        micro_batches: dict[str, Array],
        loss_scale_state: dict[str, Array],
    ) -> tuple[dict[str, Any], Any, dict[str, Array], dict[str, Array]]:
        scale = loss_scale_state["scale"].astype(jnp.float32)
        inv_scale = jnp.asarray(1.0, dtype=jnp.float32) / scale

        def _scaled_loss(p_pure: dict[str, Any], mb: dict[str, Array]) -> tuple[Array, dict[str, Array]]:
            loss, m_metrics = _micro_grpo_loss(p_pure, mb)
            return loss * scale, m_metrics

        zero_grads = jax.tree_util.tree_map(
            lambda p: jnp.zeros_like(p, dtype=jnp.float32), params_pure
        )

        def _accum_body(
            acc_grads: dict[str, Any], mb: dict[str, Array]
        ) -> tuple[dict[str, Any], dict[str, Array]]:
            (_, m_metrics), m_grads = jax.value_and_grad(_scaled_loss, has_aux=True)(
                params_pure, mb
            )
            next_grads = jax.tree_util.tree_map(
                lambda a, g: a + g.astype(jnp.float32), acc_grads, m_grads
            )
            return next_grads, m_metrics

        summed_grads, stacked_metrics = jax.lax.scan(_accum_body, zero_grads, micro_batches)
        num_mb = jnp.asarray(float(micro_batches["byte_ids"].shape[0]), dtype=jnp.float32)
        grads_fp32 = jax.tree_util.tree_map(lambda g: (g / num_mb) * inv_scale, summed_grads)

        (
            new_params,
            new_opt_state,
            new_ls,
            grad_norm,
            new_scale,
            overflow,
        ) = apply_dynamic_loss_scale_update(
            params_pure,
            opt_state,
            grads_fp32,
            loss_scale_state,
            tx,
        )
        metrics = {
            k: (jnp.sum(v) if k == "comp_bytes" else jnp.mean(v))
            for k, v in stacked_metrics.items()
        }
        metrics["grad_norm"] = grad_norm
        metrics["loss_scale"] = new_scale
        metrics["overflow"] = overflow
        return new_params, new_opt_state, metrics, new_ls

    return compute_logprobs_fn, grpo_update_step_scaled


def _sample_balanced_prompts(
    rust_tasks: Sequence[RepairTask],
    ts_tasks: Sequence[RepairTask],
    count: int,
    rng: np.random.Generator,
) -> list[RepairTask]:
    """Sample a language-balanced mini-batch of RLVR prompts."""
    out: list[RepairTask] = []
    if rust_tasks and ts_tasks:
        n_rust = count // 2
        n_ts = count - n_rust
        r_idx = rng.choice(len(rust_tasks), size=n_rust, replace=len(rust_tasks) < n_rust)
        t_idx = rng.choice(len(ts_tasks), size=n_ts, replace=len(ts_tasks) < n_ts)
        for i in r_idx:
            out.append(rust_tasks[int(i)])
        for i in t_idx:
            out.append(ts_tasks[int(i)])
        rng.shuffle(out)
        return out
    pool = list(rust_tasks) if rust_tasks else list(ts_tasks)
    idx = rng.choice(len(pool), size=count, replace=len(pool) < count)
    return [pool[int(i)] for i in idx]


def run_rlvr_training(
    train_cfg: TrainConfig,
    rlvr_cfg: RLVRConfig,
    params_init: dict[str, Any],
    train_tasks: Sequence[RepairTask],
    *,
    entropy_model_cfg: EntropyModelConfig | None = None,
    entropy_params: dict[str, Any] | None = None,
    export_npz: str | Path | None = None,
    log_jsonl_path: str | Path | None = None,
    generator: BatchedByteGenerator | None = None,
) -> dict[str, Any]:
    """Run deterministic on-policy GRPO / RLOO RLVR from Mid-trained weights."""
    total_rollouts = rlvr_cfg.prompts_per_step * rlvr_cfg.group_size
    if total_rollouts % rlvr_cfg.micro_batch_size != 0:
        raise ValueError(
            f"prompts_per_step * group_size ({total_rollouts}) must be divisible by "
            f"micro_batch_size ({rlvr_cfg.micro_batch_size})"
        )

    use_dyn_scale = bool(train_cfg.optim.use_dynamic_loss_scale)
    params_pure = jax.tree_util.tree_map(
        lambda x: jnp.array(x, copy=True), _as_pure_dict(params_init)
    )
    # Frozen reference weights kept in independent host fp32 NumPy RAM (0 GPU VRAM,
    # exact KL=0.0 at step 1, and zero buffer aliasing with donated policy params).
    params_ref_host = jax.tree_util.tree_map(
        lambda x: np.array(jax.device_get(x), dtype=np.float32, copy=True),
        params_pure,
    )

    tx = build_rlvr_optimizer(rlvr_cfg)
    opt_state = tx.init(params_pure)
    loss_scale_state = (
        init_loss_scale_state(train_cfg.optim.loss_scale_init) if use_dyn_scale else None
    )

    compute_logprobs_fn, grpo_update_step = make_rlvr_fns(
        train_cfg.model,
        tx,
        clip_eps=rlvr_cfg.clip_eps,
        kl_coef=rlvr_cfg.kl_coef,
        use_dynamic_loss_scale=use_dyn_scale,
    )

    gen = generator or BatchedByteGenerator(
        train_cfg.model,
        batch_size=total_rollouts,
        seq_len=rlvr_cfg.seq_len,
        max_patches=rlvr_cfg.max_patches,
        entropy_model_cfg=entropy_model_cfg if entropy_params is not None else None,
    )

    ent_batch_fn = gen._entropy_batch_fn if entropy_params is not None else None
    pure_ent = _as_pure_dict(entropy_params) if entropy_params is not None else None

    rust_tasks = [t for t in train_tasks if t.language == "rust"]
    ts_tasks = [t for t in train_tasks if t.language == "typescript"]
    rng = np.random.default_rng(rlvr_cfg.seed)

    history: list[dict[str, Any]] = []
    skipped_zero_var_steps = 0
    non_finite_steps = 0
    num_mb = total_rollouts // rlvr_cfg.micro_batch_size

    log_file = None
    if log_jsonl_path is not None:
        lp = Path(log_jsonl_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(lp, "w", encoding="utf-8", newline="\n")

    try:
        for step in range(1, rlvr_cfg.num_steps + 1):
            t0 = time.perf_counter()
            step_tasks = _sample_balanced_prompts(
                rust_tasks, ts_tasks, rlvr_cfg.prompts_per_step, rng
            )

            expanded_tasks: list[RepairTask] = []
            expanded_prompts: list[bytes] = []
            expanded_seeds: list[int] = []
            for p_i, task in enumerate(step_tasks):
                p_bytes = task.prompt_bytes(repair_format=rlvr_cfg.repair_format)
                for g_i in range(rlvr_cfg.group_size):
                    expanded_tasks.append(task)
                    expanded_prompts.append(p_bytes)
                    expanded_seeds.append(rlvr_cfg.seed * 1000 + step * 100 + p_i * 17 + g_i)

            t_gen0 = time.perf_counter()
            gen_results = gen.generate_batch(
                params_pure,
                expanded_prompts,
                max_new_bytes=rlvr_cfg.max_new_bytes,
                temperature=rlvr_cfg.temperature,
                top_p=rlvr_cfg.top_p,
                seeds=expanded_seeds,
                entropy_params=pure_ent,
                tau=train_cfg.packer.entropy_threshold,
                delta_tau=train_cfg.packer.delta_threshold,
            )
            gen_s = time.perf_counter() - t_gen0

            candidates = [extract_repair_completion(r.generated_bytes) for r in gen_results]
            t_ver0 = time.perf_counter()
            verifications = verify_repair_batch(
                expanded_tasks,
                candidates,
                repair_format=rlvr_cfg.repair_format,
                run_tests=rlvr_cfg.run_tests,
                max_workers=rlvr_cfg.verify_workers,
            )
            ver_s = time.perf_counter() - t_ver0

            rewards = np.asarray([v.reward for v in verifications], dtype=np.float32)
            advantages = compute_group_advantages(
                rewards,
                rlvr_cfg.group_size,
                mode=rlvr_cfg.advantage_mode,
                adv_clip=rlvr_cfg.advantage_clip,
            )

            apply_rate = float(np.mean([1.0 if v.patch_applied else 0.0 for v in verifications]))
            pass_rate = float(np.mean([1.0 if v.passed else 0.0 for v in verifications]))
            compile_rate = float(np.mean([1.0 if v.compile_ok else 0.0 for v in verifications]))
            cheat_rate = float(np.mean([1.0 if v.is_cheat else 0.0 for v in verifications]))
            mean_reward = float(np.mean(rewards))
            mean_min_diff = float(np.mean([v.minimal_diff_score for v in verifications]))

            t_upd0 = time.perf_counter()
            loss_val = 0.0
            pg_loss_val = 0.0
            kl_val = 0.0
            clip_frac_val = 0.0
            grad_norm_val = 0.0
            updated = False

            if float(np.max(np.abs(advantages))) > 1e-6:
                packed = pack_rollouts_for_rlvr(
                    expanded_prompts,
                    [r.generated_bytes for r in gen_results],
                    [r.stopped_on_eos for r in gen_results],
                    seq_len=rlvr_cfg.seq_len,
                    max_patches=rlvr_cfg.max_patches,
                    max_patch_len=train_cfg.packer.max_patch_len,
                    tau=train_cfg.packer.entropy_threshold,
                    delta_tau=train_cfg.packer.delta_threshold,
                    entropy_batch_fn=ent_batch_fn,
                    entropy_params=pure_ent,
                )

                # Compute reference and old policy log-probs in microbatches to keep VRAM low.
                mb_b = packed["byte_ids"].reshape(num_mb, rlvr_cfg.micro_batch_size, rlvr_cfg.seq_len)
                mb_p = packed["patch_ids"].reshape(num_mb, rlvr_cfg.micro_batch_size, rlvr_cfg.seq_len)
                mb_m = packed["patch_mask"].reshape(num_mb, rlvr_cfg.micro_batch_size, rlvr_cfg.max_patches)
                mb_adv = advantages.reshape(num_mb, rlvr_cfg.micro_batch_size)

                old_lps = []
                ref_lps = []
                params_ref_dev = jax.tree_util.tree_map(
                    lambda x: jnp.asarray(x, dtype=jnp.float32), params_ref_host
                )
                for m_i in range(num_mb):
                    b_j = jnp.asarray(mb_b[m_i], dtype=jnp.int32)
                    p_j = jnp.asarray(mb_p[m_i], dtype=jnp.int32)
                    m_j = jnp.asarray(mb_m[m_i], dtype=jnp.bool_)
                    olp, _ = compute_logprobs_fn(params_pure, b_j, p_j, m_j)
                    rlp, _ = compute_logprobs_fn(params_ref_dev, b_j, p_j, m_j)
                    old_lps.append(jax.lax.stop_gradient(olp))
                    ref_lps.append(jax.lax.stop_gradient(rlp))
                del params_ref_dev

                micro_batches = {
                    "byte_ids": jnp.asarray(mb_b, dtype=jnp.int32),
                    "patch_ids": jnp.asarray(mb_p, dtype=jnp.int32),
                    "patch_mask": jnp.asarray(mb_m, dtype=jnp.bool_),
                    "old_logprobs": jnp.stack(old_lps, axis=0),
                    "ref_logprobs": jnp.stack(ref_lps, axis=0),
                    "advantages": jnp.asarray(mb_adv, dtype=jnp.float32),
                }

                epoch_metrics: list[dict[str, float]] = []
                for _ in range(rlvr_cfg.ppo_epochs):
                    if use_dyn_scale:
                        assert loss_scale_state is not None
                        params_pure, opt_state, metrics, loss_scale_state = grpo_update_step(
                            params_pure, opt_state, micro_batches, loss_scale_state
                        )
                    else:
                        params_pure, opt_state, metrics = grpo_update_step(
                            params_pure, opt_state, micro_batches
                        )
                    epoch_metrics.append({k: float(v) for k, v in metrics.items()})

                loss_val = float(np.mean([m["loss"] for m in epoch_metrics]))
                pg_loss_val = float(np.mean([m["pg_loss"] for m in epoch_metrics]))
                kl_val = float(np.mean([m["kl"] for m in epoch_metrics]))
                clip_frac_val = float(np.mean([m["clip_frac"] for m in epoch_metrics]))
                grad_norm_val = float(np.mean([m["grad_norm"] for m in epoch_metrics]))
                if not (
                    math.isfinite(loss_val)
                    and math.isfinite(kl_val)
                    and math.isfinite(grad_norm_val)
                ):
                    non_finite_steps += 1
                updated = True
            else:
                skipped_zero_var_steps += 1

            upd_s = time.perf_counter() - t_upd0
            step_s = time.perf_counter() - t0

            record = {
                "step": step,
                "mean_reward": round(mean_reward, 4),
                "apply_rate": round(apply_rate, 4),
                "pass_rate": round(pass_rate, 4),
                "compile_rate": round(compile_rate, 4),
                "cheat_rate": round(cheat_rate, 4),
                "mean_min_diff": round(mean_min_diff, 4),
                "loss": round(loss_val, 5),
                "pg_loss": round(pg_loss_val, 5),
                "kl": round(kl_val, 5),
                "clip_frac": round(clip_frac_val, 4),
                "grad_norm": round(grad_norm_val, 4),
                "updated": updated,
                "step_s": round(step_s, 2),
                "gen_s": round(gen_s, 2),
                "ver_s": round(ver_s, 2),
                "upd_s": round(upd_s, 2),
            }
            history.append(record)
            if log_file is not None:
                log_file.write(json.dumps(record) + "\n")
                log_file.flush()

            if step == 1 or step % max(rlvr_cfg.log_every, 1) == 0 or step == rlvr_cfg.num_steps:
                print(
                    f"[rlvr] step={step:3d}/{rlvr_cfg.num_steps} | reward={mean_reward:+.3f} "
                    f"| apply={apply_rate*100:5.1f}% | pass={pass_rate*100:5.1f}% | comp={compile_rate*100:5.1f}% "
                    f"| cheat={cheat_rate*100:4.1f}% | kl={kl_val:.4f} | loss={loss_val:+.4f} "
                    f"| gnorm={grad_norm_val:.3f} | t={step_s:.1f}s (g={gen_s:.1f} v={ver_s:.1f} u={upd_s:.1f})",
                    flush=True,
                )
    finally:
        if log_file is not None:
            log_file.close()

    exported_path: str | None = None
    if export_npz is not None:
        saved = save_params_npz(params_pure, export_npz, compress_2d_fp16=True)
        exported_path = str(saved)
        print(f"[rlvr] Exported RLVR weights to {exported_path}", flush=True)

    return {
        "params": params_pure,
        "history": history,
        "num_steps": rlvr_cfg.num_steps,
        "updated_steps": rlvr_cfg.num_steps - skipped_zero_var_steps,
        "skipped_zero_var_steps": skipped_zero_var_steps,
        "non_finite_steps": non_finite_steps,
        "mean_reward_first5": round(
            float(np.mean([h["mean_reward"] for h in history[:5]])), 4
        )
        if history
        else 0.0,
        "mean_reward_last5": round(
            float(np.mean([h["mean_reward"] for h in history[-5:]])), 4
        )
        if history
        else 0.0,
        "mean_pass_first5": round(
            float(np.mean([h["pass_rate"] for h in history[:5]])), 4
        )
        if history
        else 0.0,
        "mean_pass_last5": round(
            float(np.mean([h["pass_rate"] for h in history[-5:]])), 4
        )
        if history
        else 0.0,
        "mean_kl": round(float(np.mean([h["kl"] for h in history if h["updated"]])), 5)
        if any(h["updated"] for h in history)
        else 0.0,
        "exported_npz": exported_path,
    }
