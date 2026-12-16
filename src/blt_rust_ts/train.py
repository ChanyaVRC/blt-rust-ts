"""JIT training loop, Orbax local/GCS async checkpointing, and `--resume latest` CLI.

Usage:
    python -m blt_rust_ts.train --config configs/smoke_150m.yaml --resume latest
    python -m blt_rust_ts.train --config configs/smoke_150m.yaml --synthetic-data --max-steps 5
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from etils import epath
from flax import nnx

from blt_rust_ts.data_pipeline import SyntheticPackedLoader, create_shard_loader
from blt_rust_ts.gcs_io import ensure_local_file, is_gcs_uri
from blt_rust_ts.model.blt import (
    BLTModel,
    compute_entropy_lm_loss,
    compute_mtp_loss,
)
from blt_rust_ts.model.config import TrainConfig, load_train_config
from blt_rust_ts.model.layers import detect_attention_impl
from blt_rust_ts.optim import build_optimizer
from blt_rust_ts.patcher import ByteEntropyModel
from blt_rust_ts.repack import load_params_npz, save_params_npz

Array = jax.Array
_T4_DEVICE_RE = re.compile(r"\bt4\b|tesla\s+t4", re.IGNORECASE)


def detect_recommended_dtype(devices: Sequence[Any] | None = None) -> str:
    """Recommend compute dtype for the active accelerator.

    Tesla T4 (Turing / SM75) lacks bf16 Tensor Cores and falls back to FP32 CUDA
    cores for bf16; returning `"fp16"` unlocks 65 TFLOPS FP16 Tensor Cores.
    All other accelerators (TPU v6e, L4, A100, H100, CPU) default to `"bf16"`.
    """
    dev_list = list(jax.devices()) if devices is None else list(devices)
    for dev in dev_list:
        kind = dev if isinstance(dev, str) else str(getattr(dev, "device_kind", dev))
        if _T4_DEVICE_RE.search(kind):
            return "fp16"
    return "bf16"


def get_device_memory_stats(devices: Sequence[Any] | None = None) -> dict[str, int]:
    """Return peak/live accelerator HBM/VRAM statistics in bytes (empty dict on CPU)."""
    dev_list = list(jax.devices()) if devices is None else list(devices)
    if not dev_list:
        return {}
    try:
        stats = dev_list[0].memory_stats()
    except Exception:
        return {}
    if not isinstance(stats, dict):
        return {}
    out: dict[str, int] = {}
    for key in (
        "bytes_in_use",
        "peak_bytes_in_use",
        "bytes_limit",
        "largest_alloc_size",
        "num_allocs",
    ):
        val = stats.get(key)
        if isinstance(val, (int, float)):
            out[key] = int(val)
    return out


def init_loss_scale_state(
    init_scale: float = 32768.0,
    good_steps: int = 0,
) -> dict[str, Array]:
    """Initialize JIT-resident dynamic loss scaling state."""
    return {
        "scale": jnp.asarray(float(init_scale), dtype=jnp.float32),
        "good_steps": jnp.asarray(int(good_steps), dtype=jnp.int32),
    }


def _resolve_checkpoint_dir(path: str | os.PathLike[str]) -> epath.Path | Path:
    """Resolve local checkpoint dirs via `Path.resolve()` while keeping `gs://` URIs intact."""
    s = os.fspath(path)
    if is_gcs_uri(s):
        return epath.Path(s.rstrip("/"))
    p = Path(s).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


class OrbaxCheckpointer:
    """Thin wrapper around `orbax.checkpoint.CheckpointManager` for local & GCS auto-resume."""

    def __init__(
        self,
        checkpoint_dir: str | os.PathLike[str],
        *,
        max_to_keep: int = 3,
        enable_async: bool = True,
    ):
        self.directory = _resolve_checkpoint_dir(checkpoint_dir)
        options = ocp.CheckpointManagerOptions(
            max_to_keep=max_to_keep,
            create=True,
            enable_async_checkpointing=enable_async,
        )
        self.manager = ocp.CheckpointManager(self.directory, options=options)

    def latest_step(self) -> int | None:
        return self.manager.latest_step()

    def save(
        self,
        step: int,
        *,
        params_pure: dict[str, Any],
        opt_state: Any,
        data_state: dict[str, Any],
        loss_scale_state: dict[str, Any] | None = None,
        wait: bool = False,
    ) -> bool:
        meta_payload: dict[str, Any] = {"step": int(step), "data_state": data_state}
        if loss_scale_state is not None:
            meta_payload["loss_scale_state"] = {
                "scale": float(loss_scale_state["scale"]),
                "good_steps": int(loss_scale_state["good_steps"]),
            }
        saved = self.manager.save(
            step,
            args=ocp.args.Composite(
                params=ocp.args.StandardSave(params_pure),
                opt_state=ocp.args.StandardSave(opt_state),
                metadata=ocp.args.JsonSave(meta_payload),
            ),
        )
        if wait:
            self.manager.wait_until_finished()
        return bool(saved)

    def restore(
        self,
        *,
        step: int | None,
        params_template: dict[str, Any],
        opt_state_template: Any,
        return_loss_scale: bool = False,
    ) -> tuple[Any, ...] | None:
        target_step = self.manager.latest_step() if step is None else int(step)
        if target_step is None:
            return None
        restored = self.manager.restore(
            target_step,
            args=ocp.args.Composite(
                params=ocp.args.StandardRestore(params_template),
                opt_state=ocp.args.StandardRestore(opt_state_template),
                metadata=ocp.args.JsonRestore(),
            ),
        )
        meta = dict(restored["metadata"])
        base = (
            int(meta["step"]),
            restored["params"],
            restored["opt_state"],
            dict(meta.get("data_state", {})),
        )
        if return_loss_scale:
            raw_ls = meta.get("loss_scale_state")
            ls_meta = dict(raw_ls) if isinstance(raw_ls, dict) else None
            return (*base, ls_meta)
        return base

    def wait_until_finished(self) -> None:
        self.manager.wait_until_finished()

    def close(self) -> None:
        self.manager.wait_until_finished()
        self.manager.close()


def build_model(cfg: TrainConfig) -> nnx.Module:
    """Instantiate either `BLTModel` or `ByteEntropyModel` based on `cfg.mode`."""
    rngs = nnx.Rngs(params=cfg.seed)
    if cfg.mode == "entropy":
        return ByteEntropyModel(cfg.entropy_model, rngs=rngs)
    return BLTModel(cfg.model, rngs=rngs)


def apply_dynamic_loss_scale_update(
    params_pure: dict[str, Any],
    opt_state: Any,
    grads_fp32: dict[str, Any],
    loss_scale_state: dict[str, Array],
    tx: optax.GradientTransformation,
    *,
    loss_scale_factor: float = 2.0,
    loss_scale_period: int = 200,
    loss_scale_min: float = 1.0,
    loss_scale_max: float = 16777216.0,
) -> tuple[dict[str, Any], Any, dict[str, Array], Array, Array, Array]:
    """Pure-JAX conditional optimizer update and dynamic loss scale adjustment (zero host sync).

    Returns:
        `(new_params, new_opt_state, new_loss_scale_state, grad_norm, new_scale, overflow)`
    """
    scale = loss_scale_state["scale"].astype(jnp.float32)
    good_steps = loss_scale_state["good_steps"].astype(jnp.int32)

    leaf_finite = [jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads_fp32)]
    grads_finite = functools.reduce(jnp.logical_and, leaf_finite, jnp.asarray(True))
    grad_norm = optax.tree.norm(grads_fp32)
    is_finite = grads_finite & jnp.isfinite(grad_norm)

    # Zero non-finite gradients before `tx.update` so optimizer internals never see NaN/Inf.
    safe_grads = jax.tree_util.tree_map(
        lambda g: jnp.where(is_finite, g, jnp.zeros_like(g)), grads_fp32
    )
    updates, cand_opt_state = tx.update(safe_grads, opt_state, params_pure)
    cand_params = optax.apply_updates(params_pure, updates)

    new_params = jax.tree_util.tree_map(
        lambda new, old: jnp.where(is_finite, new, old), cand_params, params_pure
    )
    new_opt_state = jax.tree_util.tree_map(
        lambda new, old: jnp.where(is_finite, new, old), cand_opt_state, opt_state
    )

    scale_f = jnp.asarray(float(loss_scale_factor), dtype=jnp.float32)
    min_s = jnp.asarray(float(loss_scale_min), dtype=jnp.float32)
    max_s = jnp.asarray(float(loss_scale_max), dtype=jnp.float32)
    period_i = jnp.asarray(int(loss_scale_period), dtype=jnp.int32)

    next_good = good_steps + jnp.int32(1)
    should_grow = next_good >= period_i
    finite_scale = jnp.where(should_grow, jnp.minimum(scale * scale_f, max_s), scale)
    finite_good = jnp.where(should_grow, jnp.int32(0), next_good)

    shrunk_scale = jnp.maximum(scale / scale_f, min_s)
    new_scale = jnp.where(is_finite, finite_scale, shrunk_scale)
    new_good_steps = jnp.where(is_finite, finite_good, jnp.int32(0))
    new_loss_scale_state = {"scale": new_scale, "good_steps": new_good_steps}
    overflow = jnp.where(is_finite, jnp.asarray(0.0, jnp.float32), jnp.asarray(1.0, jnp.float32))
    return new_params, new_opt_state, new_loss_scale_state, grad_norm, new_scale, overflow


def make_train_step(
    graphdef: nnx.GraphDef,
    rest_state: nnx.State,
    params_state_template: nnx.State,
    tx: optax.GradientTransformation,
    *,
    mode: str,
    mtp_weights: tuple[float, ...],
    prompt_loss_weight: float = 1.0,
    grad_accum_steps: int = 1,
    donate: bool = True,
    use_dynamic_loss_scale: bool = False,
    loss_scale_factor: float = 2.0,
    loss_scale_period: int = 200,
    loss_scale_min: float = 1.0,
    loss_scale_max: float = 16777216.0,
):
    """Compile a pure `jax.jit` training step (bf16/fp16 compute + fp32 master weights).

    When `grad_accum_steps > 1`, `batch` leaves have leading microbatch axis `[G, B, ...]`
    and gradients are accumulated via `jax.lax.scan` in fp32 before one optimizer update.
    When `donate=True`, `params_pure` and `opt_state` (`donate_argnums=(0, 1)`) are donated
    in-place to avoid doubling parameter + optimizer memory across step boundaries.
    When `use_dynamic_loss_scale=True`, the returned function expects an additional
    `loss_scale_state` argument and returns `(new_params, new_opt_state, metrics, new_loss_scale_state)`
    with zero host synchronization.
    """
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
    if use_dynamic_loss_scale:
        if loss_scale_period < 1:
            raise ValueError(f"loss_scale_period must be >= 1, got {loss_scale_period}")
        if loss_scale_factor <= 1.0:
            raise ValueError(f"loss_scale_factor must be > 1.0, got {loss_scale_factor}")

    def _micro_loss_fn(
        p_pure: dict[str, Any],
        micro_batch: dict[str, Array],
    ) -> tuple[Array, dict[str, Array]]:
        p_state = nnx.State(p_pure)
        model = nnx.merge(graphdef, p_state, rest_state)
        if mode == "entropy":
            logits = model(micro_batch["byte_ids"])
            return compute_entropy_lm_loss(logits, micro_batch["byte_ids"])
        mtp_logits = model(
            micro_batch["byte_ids"],
            micro_batch["patch_ids"],
            micro_batch["patch_mask"],
            patch_byte_indices=micro_batch.get("patch_byte_indices"),
            patch_byte_mask=micro_batch.get("patch_byte_mask"),
        )
        return compute_mtp_loss(
            mtp_logits,
            micro_batch["byte_ids"],
            mtp_weights=mtp_weights,
            prompt_loss_weight=prompt_loss_weight,
        )

    donate_argnums = (0, 1) if donate else ()

    if not use_dynamic_loss_scale:

        @functools.partial(jax.jit, donate_argnums=donate_argnums)
        def train_step(
            params_pure: dict[str, Any],
            opt_state: Any,
            batch: dict[str, Array],
        ) -> tuple[dict[str, Any], Any, dict[str, Array]]:
            if grad_accum_steps == 1:
                (_, metrics), grads = jax.value_and_grad(_micro_loss_fn, has_aux=True)(
                    params_pure, batch
                )
                grads_fp32 = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32), grads)
            else:
                zero_grads = jax.tree_util.tree_map(
                    lambda p: jnp.zeros_like(p, dtype=jnp.float32), params_pure
                )

                def _accum_body(
                    acc_grads: dict[str, Any], micro_batch: dict[str, Array]
                ) -> tuple[dict[str, Any], dict[str, Array]]:
                    (_, micro_metrics), micro_grads = jax.value_and_grad(
                        _micro_loss_fn, has_aux=True
                    )(params_pure, micro_batch)
                    next_grads = jax.tree_util.tree_map(
                        lambda a, g: a + g.astype(jnp.float32), acc_grads, micro_grads
                    )
                    return next_grads, micro_metrics

                summed_grads, stacked_metrics = jax.lax.scan(_accum_body, zero_grads, batch)
                inv_g = jnp.asarray(1.0 / float(grad_accum_steps), dtype=jnp.float32)
                grads_fp32 = jax.tree_util.tree_map(lambda g: g * inv_g, summed_grads)
                metrics = {
                    k: (jnp.sum(v) if k == "valid_bytes" else jnp.mean(v))
                    for k, v in stacked_metrics.items()
                }

            updates, new_opt_state = tx.update(grads_fp32, opt_state, params_pure)
            new_params = optax.apply_updates(params_pure, updates)
            grad_norm = optax.tree.norm(grads_fp32)
            metrics = dict(metrics)
            metrics["grad_norm"] = grad_norm
            return new_params, new_opt_state, metrics

        return train_step

    @functools.partial(jax.jit, donate_argnums=donate_argnums)
    def train_step_scaled(
        params_pure: dict[str, Any],
        opt_state: Any,
        batch: dict[str, Array],
        loss_scale_state: dict[str, Array],
    ) -> tuple[dict[str, Any], Any, dict[str, Array], dict[str, Array]]:
        scale = loss_scale_state["scale"].astype(jnp.float32)

        def _scaled_micro_loss_fn(
            p_pure: dict[str, Any],
            micro_batch: dict[str, Array],
        ) -> tuple[Array, dict[str, Array]]:
            loss, micro_metrics = _micro_loss_fn(p_pure, micro_batch)
            return loss * scale, micro_metrics

        inv_scale = jnp.asarray(1.0, dtype=jnp.float32) / scale

        if grad_accum_steps == 1:
            (_, metrics), grads = jax.value_and_grad(_scaled_micro_loss_fn, has_aux=True)(
                params_pure, batch
            )
            grads_fp32 = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32) * inv_scale, grads)
        else:
            zero_grads = jax.tree_util.tree_map(
                lambda p: jnp.zeros_like(p, dtype=jnp.float32), params_pure
            )

            def _accum_body(
                acc_grads: dict[str, Any], micro_batch: dict[str, Array]
            ) -> tuple[dict[str, Any], dict[str, Array]]:
                (_, micro_metrics), micro_grads = jax.value_and_grad(
                    _scaled_micro_loss_fn, has_aux=True
                )(params_pure, micro_batch)
                next_grads = jax.tree_util.tree_map(
                    lambda a, g: a + g.astype(jnp.float32), acc_grads, micro_grads
                )
                return next_grads, micro_metrics

            summed_grads, stacked_metrics = jax.lax.scan(_accum_body, zero_grads, batch)
            inv_g = jnp.asarray(1.0 / float(grad_accum_steps), dtype=jnp.float32)
            grads_fp32 = jax.tree_util.tree_map(lambda g: (g * inv_g) * inv_scale, summed_grads)
            metrics = {
                k: (jnp.sum(v) if k == "valid_bytes" else jnp.mean(v))
                for k, v in stacked_metrics.items()
            }

        (
            new_params,
            new_opt_state,
            new_loss_scale_state,
            grad_norm,
            new_scale,
            overflow,
        ) = apply_dynamic_loss_scale_update(
            params_pure,
            opt_state,
            grads_fp32,
            loss_scale_state,
            tx,
            loss_scale_factor=loss_scale_factor,
            loss_scale_period=loss_scale_period,
            loss_scale_min=loss_scale_min,
            loss_scale_max=loss_scale_max,
        )
        metrics = dict(metrics)
        metrics["grad_norm"] = grad_norm
        metrics["loss_scale"] = new_scale
        metrics["overflow"] = overflow
        return new_params, new_opt_state, metrics, new_loss_scale_state

    return train_step_scaled


def _next_step_batch(loader: Any, grad_accum_steps: int) -> dict[str, Array]:
    if grad_accum_steps == 1:
        return loader.next_batch().as_jax()
    micro_batches = [loader.next_batch().as_jax() for _ in range(grad_accum_steps)]
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *micro_batches)


def run_training(
    cfg: TrainConfig,
    *,
    resume: str = "latest",
    synthetic_data: bool = False,
    enable_async_checkpointing: bool = True,
    init_weights: str | Path | None = None,
    session_steps: int | None = None,
    export_npz: str | Path | None = None,
    shard_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the training loop and return final state & metric history."""
    if cfg.grad_accum_steps < 1:
        raise ValueError(f"cfg.grad_accum_steps must be >= 1, got {cfg.grad_accum_steps}")
    if session_steps is not None and session_steps < 0:
        raise ValueError(f"session_steps must be >= 0, got {session_steps}")

    model = build_model(cfg)
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)

    total_params = sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(params_pure))
    devices = jax.devices()
    eff_batch = cfg.batch_size * cfg.grad_accum_steps
    use_remat_desc = (
        f"entropy={cfg.entropy_model.use_remat}"
        if cfg.mode == "entropy"
        else f"local={cfg.model.local_codec.use_remat},global={cfg.model.global_trunk.effective_use_remat}"
    )
    active_dtype = cfg.entropy_model.dtype if cfg.mode == "entropy" else cfg.model.local_codec.dtype
    active_attn = (
        cfg.entropy_model.attention_impl
        if cfg.mode == "entropy"
        else cfg.model.local_codec.attention_impl
    )
    resolved_attn = detect_attention_impl(devices) if active_attn == "auto" else active_attn
    print(
        f"[init] name={cfg.name} mode={cfg.mode} params={total_params:,} ({total_params / 1e6:.2f}M) "
        f"backend={jax.default_backend()} devices={devices} "
        f"dtype={active_dtype} dyn_loss_scale={cfg.optim.use_dynamic_loss_scale} "
        f"attn={active_attn}({resolved_attn}) "
        f"batch={cfg.batch_size}x{cfg.grad_accum_steps} (eff={eff_batch}) "
        f"remat=({use_remat_desc}) ckpt={cfg.checkpoint_dir}",
        flush=True,
    )

    tx, schedules = build_optimizer(params_pure, cfg.optim)
    opt_state = tx.init(params_pure)
    loss_scale_state: dict[str, Array] | None = (
        init_loss_scale_state(cfg.optim.loss_scale_init)
        if cfg.optim.use_dynamic_loss_scale
        else None
    )

    if synthetic_data or not cfg.shard_dir:
        loader: Any = SyntheticPackedLoader(cfg.batch_size, cfg.packer, seed=cfg.seed)
    else:
        loader = create_shard_loader(
            cfg.shard_dir,
            cfg.batch_size,
            shuffle=True,
            seed=cfg.seed,
            cache_dir=shard_cache_dir,
        )

    checkpointer = OrbaxCheckpointer(
        cfg.checkpoint_dir,
        max_to_keep=cfg.max_checkpoints_to_keep,
        enable_async=enable_async_checkpointing,
    )

    start_step = 0
    restored_from_ckpt = False
    if resume and resume.lower() != "none":
        target_step = None if resume.lower() == "latest" else int(resume)
        restored = checkpointer.restore(
            step=target_step,
            params_template=params_pure,
            opt_state_template=opt_state,
            return_loss_scale=True,
        )
        if restored is not None:
            restored_from_ckpt = True
            start_step, params_pure, opt_state, data_state, restored_ls = restored
            if data_state:
                loader.set_state(data_state)
            if cfg.optim.use_dynamic_loss_scale and restored_ls is not None:
                loss_scale_state = init_loss_scale_state(
                    init_scale=float(restored_ls["scale"]),
                    good_steps=int(restored_ls["good_steps"]),
                )
            ls_msg = f" loss_scale={restored_ls}" if restored_ls is not None else ""
            print(
                f"[resume] Restored checkpoint at step={start_step} (data={data_state}{ls_msg})",
                flush=True,
            )

    if init_weights is not None:
        if restored_from_ckpt:
            print(
                f"[resume] Skipping --init-weights ({init_weights}) because Orbax checkpoint "
                f"at step={start_step} was restored.",
                flush=True,
            )
        else:
            local_weights = ensure_local_file(init_weights, cache_dir=shard_cache_dir)
            params_pure = load_params_npz(local_weights, params_pure)
            opt_state = tx.init(params_pure)
            print(f"[init-weights] Loaded initial weights from {init_weights}", flush=True)

    train_step = make_train_step(
        graphdef,
        rest_state,
        params_state,
        tx,
        mode=cfg.mode,
        mtp_weights=cfg.model.mtp_weights,
        prompt_loss_weight=cfg.prompt_loss_weight,
        grad_accum_steps=cfg.grad_accum_steps,
        donate=True,
        use_dynamic_loss_scale=cfg.optim.use_dynamic_loss_scale,
        loss_scale_factor=cfg.optim.loss_scale_factor,
        loss_scale_period=cfg.optim.loss_scale_period,
        loss_scale_min=cfg.optim.loss_scale_min,
        loss_scale_max=cfg.optim.loss_scale_max,
    )

    history: list[dict[str, float]] = []
    step = start_step
    non_finite_steps = 0
    session_end_step = (
        cfg.max_steps
        if session_steps is None
        else min(cfg.max_steps, start_step + int(session_steps))
    )
    last_saved_step: int | None = None

    if start_step >= cfg.max_steps:
        print(
            f"[resume] Checkpoint step={start_step} already >= max_steps={cfg.max_steps}; nothing to run.",
            flush=True,
        )
    elif session_end_step <= start_step:
        print(
            f"[session] session_steps={session_steps} at step={start_step}; nothing to run.",
            flush=True,
        )

    try:
        while step < session_end_step:
            step_t0 = time.perf_counter()
            batch = _next_step_batch(loader, cfg.grad_accum_steps)
            actual_seq_len = int(batch["byte_ids"].shape[-1])
            seq_bytes_per_step = float(eff_batch * actual_seq_len)
            if cfg.optim.use_dynamic_loss_scale:
                assert loss_scale_state is not None
                params_pure, opt_state, metrics, loss_scale_state = train_step(
                    params_pure, opt_state, batch, loss_scale_state
                )
            else:
                params_pure, opt_state, metrics = train_step(params_pure, opt_state, batch)
            loss_val = float(metrics["loss"])
            step_s = max(time.perf_counter() - step_t0, 1e-6)
            step += 1

            bpb_val = float(metrics["bpb"])
            grad_norm_val = float(metrics["grad_norm"])
            if not (
                math.isfinite(loss_val)
                and math.isfinite(bpb_val)
                and math.isfinite(grad_norm_val)
            ):
                non_finite_steps += 1
            lr_muon = float(schedules["muon"](step - 1))
            lr_adamw = float(schedules["adamw"](step - 1))
            bytes_per_s = seq_bytes_per_step / step_s

            record = {
                "step": float(step),
                "loss": loss_val,
                "bpb": bpb_val,
                "grad_norm": grad_norm_val,
                "lr_muon": lr_muon,
                "lr_adamw": lr_adamw,
                "step_s": step_s,
                "bytes_per_s": bytes_per_s,
            }
            scale_suffix = ""
            if cfg.optim.use_dynamic_loss_scale:
                scale_val = float(metrics["loss_scale"])
                overflow_val = float(metrics["overflow"])
                record["loss_scale"] = scale_val
                record["overflow"] = overflow_val
                scale_suffix = f" | scale={scale_val:.1f}" + (
                    " OVERFLOW" if overflow_val > 0.5 else ""
                )
            history.append(record)

            if (
                step == start_step + 1
                or step % max(cfg.log_every, 1) == 0
                or step == session_end_step
            ):
                print(
                    f"step={step:6d}/{cfg.max_steps} | loss={loss_val:.4f} | bpb={bpb_val:.4f} "
                    f"| lr={lr_muon:.2e}/{lr_adamw:.2e} | grad_norm={grad_norm_val:.3f} "
                    f"| step_s={step_s:.3f} | bytes_per_s={bytes_per_s:,.0f}{scale_suffix}",
                    flush=True,
                )

            if cfg.checkpoint_every > 0 and (
                step % cfg.checkpoint_every == 0 or step == session_end_step
            ):
                checkpointer.save(
                    step,
                    params_pure=params_pure,
                    opt_state=opt_state,
                    data_state=loader.get_state(),
                    loss_scale_state=loss_scale_state,
                    wait=(step == session_end_step),
                )
                last_saved_step = step

        # Guarantee a final checkpoint whenever at least 1 step executed in this session.
        if step > start_step and last_saved_step != step:
            checkpointer.save(
                step,
                params_pure=params_pure,
                opt_state=opt_state,
                data_state=loader.get_state(),
                loss_scale_state=loss_scale_state,
                wait=True,
            )
            last_saved_step = step
    finally:
        checkpointer.close()
        if hasattr(loader, "close"):
            loader.close()

    exported_path: str | None = None
    if export_npz is not None:
        saved_npz = save_params_npz(params_pure, export_npz, compress_2d_fp16=True)
        exported_path = os.fspath(saved_npz)
        print(
            f"[export] Exported fp16 .npz weights at step={step} to {exported_path}",
            flush=True,
        )

    mem_stats = get_device_memory_stats(devices)
    dev_kind = str(getattr(devices[0], "device_kind", devices[0])) if devices else "unknown"
    return {
        "start_step": start_step,
        "step": step,
        "steps_executed": step - start_step,
        "non_finite_steps": non_finite_steps,
        "params": params_pure,
        "opt_state": opt_state,
        "data_state": loader.get_state(),
        "loss_scale_state": loss_scale_state,
        "history": history,
        "exported_npz": exported_path,
        "peak_memory_bytes": mem_stats.get("peak_bytes_in_use", 0),
        "memory_stats": mem_stats,
        "device_info": {
            "backend": jax.default_backend(),
            "device_kind": dev_kind,
            "num_devices": len(devices),
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BLT-RustTS (JAX / Flax NNX + Orbax)")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--resume",
        type=str,
        default="latest",
        help="Checkpoint resume mode: 'latest', 'none', or integer step.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        "--ckpt-dir",
        dest="checkpoint_dir",
        type=str,
        default=None,
        help="Override checkpoint directory (local path or gs:// bucket path).",
    )
    parser.add_argument(
        "--shard-dir",
        "--train-shards",
        dest="shard_dir",
        type=str,
        default=None,
        help="Override packed shard directory (local path or gs:// bucket path).",
    )
    parser.add_argument(
        "--shard-cache-dir",
        type=str,
        default=None,
        help="Local SSD cache directory for downloaded gs:// shards and weights.",
    )
    parser.add_argument(
        "--init-weights",
        type=str,
        default=None,
        help=(
            "Optional .npz weights (local path or gs:// URI) used to initialize model "
            "parameters when no Orbax checkpoint is restored."
        ),
    )
    parser.add_argument(
        "--session-steps",
        type=int,
        default=None,
        help="Maximum optimizer steps to run in this session before checkpointing and exiting.",
    )
    parser.add_argument(
        "--export-npz",
        type=str,
        default=None,
        help="Optional local path or gs:// URI to export fp16 .npz weights after the session.",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Override max training steps.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro-batch size.")
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
        help="Override gradient accumulation microbatch count.",
    )
    parser.add_argument(
        "--log-every", type=int, default=None, help="Override logging step interval."
    )
    parser.add_argument(
        "--checkpoint-every", type=int, default=None, help="Override checkpoint save interval."
    )
    parser.add_argument("--seed", type=int, default=None, help="Override RNG seed.")
    parser.add_argument(
        "--prompt-loss-weight",
        type=float,
        default=None,
        help="Optional weight on non-completion prompt bytes (0.0 for completion-only SFT, 1.0 uniform).",
    )
    parser.add_argument(
        "--synthetic-data",
        action="store_true",
        help="Use deterministic synthetic Rust/TS packed stream (smoke testing).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=("auto", "bf16", "fp16", "fp32"),
        default=None,
        help=(
            "Override compute dtype across all model modules. 'auto' picks 'fp16' on Tesla T4 "
            "(SM75) and 'bf16' elsewhere. Automatically enables dynamic loss scaling for 'fp16'."
        ),
    )
    parser.add_argument(
        "--no-remat",
        action="store_true",
        help="Disable activation rematerialization (use_remat=False) across all blocks.",
    )
    remat_global_group = parser.add_mutually_exclusive_group()
    remat_global_group.add_argument(
        "--remat-global",
        dest="remat_global",
        action="store_true",
        default=None,
        help="Explicitly enable activation checkpointing on the Global LoomFormer trunk.",
    )
    remat_global_group.add_argument(
        "--no-remat-global",
        dest="remat_global",
        action="store_false",
        default=None,
        help="Disable activation checkpointing on the Global LoomFormer trunk only.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Override packer.seq_len (useful for synthetic benchmarks).",
    )
    parser.add_argument(
        "--max-patches",
        type=int,
        default=None,
        help="Override packer.max_patches (useful for synthetic benchmarks).",
    )
    parser.add_argument(
        "--attention-impl",
        type=str,
        choices=("auto", "scan", "cudnn", "xla"),
        default="auto",
        help="Attention backend override ('auto' picks cuDNN on SM80+ GPU, 'scan' on T4/TPU/CPU).",
    )
    return parser.parse_args(argv)


def apply_cli_overrides(cfg: TrainConfig, args: argparse.Namespace) -> TrainConfig:
    """Apply parsed CLI overrides onto a loaded `TrainConfig`."""
    if args.checkpoint_dir is not None:
        cfg.checkpoint_dir = args.checkpoint_dir
    if args.shard_dir is not None:
        cfg.shard_dir = args.shard_dir
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        cfg.grad_accum_steps = args.grad_accum_steps
    if args.log_every is not None:
        cfg.log_every = args.log_every
    if args.checkpoint_every is not None:
        cfg.checkpoint_every = args.checkpoint_every
    if args.seed is not None:
        cfg.seed = args.seed
    if getattr(args, "prompt_loss_weight", None) is not None:
        cfg.prompt_loss_weight = float(args.prompt_loss_weight)

    if args.dtype is not None:
        resolved_dtype = detect_recommended_dtype() if args.dtype == "auto" else args.dtype
        cfg.entropy_model.dtype = resolved_dtype
        cfg.model.dtype = resolved_dtype
        cfg.model.hash_embed.dtype = resolved_dtype
        cfg.model.local_codec.dtype = resolved_dtype
        cfg.model.global_trunk.dtype = resolved_dtype
        if resolved_dtype == "fp16":
            cfg.optim.use_dynamic_loss_scale = True

    if args.no_remat:
        cfg.entropy_model.use_remat = False
        cfg.model.local_codec.use_remat = False
        cfg.model.global_trunk.use_remat = False
        cfg.model.global_trunk.remat_global = False
        cfg.model.remat_global = False

    if getattr(args, "remat_global", None) is not None:
        rg_val = bool(args.remat_global)
        cfg.model.remat_global = rg_val
        cfg.model.global_trunk.remat_global = rg_val
        cfg.model.global_trunk.use_remat = rg_val

    if getattr(args, "seq_len", None) is not None:
        cfg.packer.seq_len = int(args.seq_len)
    if getattr(args, "max_patches", None) is not None:
        cfg.packer.max_patches = int(args.max_patches)

    if args.attention_impl is not None:
        cfg.entropy_model.attention_impl = args.attention_impl
        cfg.model.local_codec.attention_impl = args.attention_impl
        cfg.model.global_trunk.attention_impl = args.attention_impl

    return cfg


def run_from_args(argv: list[str] | None = None) -> dict[str, Any]:
    """Parse CLI arguments, apply overrides, and execute `run_training`."""
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    apply_cli_overrides(cfg, args)

    os.environ.setdefault("JAX_PLATFORMS", "")
    return run_training(
        cfg,
        resume=args.resume,
        synthetic_data=args.synthetic_data,
        init_weights=args.init_weights,
        session_steps=args.session_steps,
        export_npz=args.export_npz,
        shard_cache_dir=args.shard_cache_dir,
    )


def main(argv: list[str] | None = None) -> None:
    run_from_args(argv)


if __name__ == "__main__":
    main()
