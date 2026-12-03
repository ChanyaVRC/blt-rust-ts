"""JIT training loop, Orbax local/GCS async checkpointing, and `--resume latest` CLI.

Usage:
    python -m blt_rust_ts.train --config configs/smoke_150m.yaml --resume latest
    python -m blt_rust_ts.train --config configs/smoke_150m.yaml --synthetic-data --max-steps 5
"""

from __future__ import annotations

import argparse
import functools
import os
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from flax import nnx

from blt_rust_ts.data_pipeline import SyntheticPackedLoader, create_shard_loader
from blt_rust_ts.model.blt import (
    BLTModel,
    compute_entropy_lm_loss,
    compute_mtp_loss,
)
from blt_rust_ts.model.config import TrainConfig, load_train_config
from blt_rust_ts.optim import build_optimizer
from blt_rust_ts.patcher import ByteEntropyModel

Array = jax.Array


def _resolve_checkpoint_dir(path: str | Path) -> str | Path:
    s = str(path)
    if s.startswith("gs://"):
        return s.rstrip("/")
    p = Path(s).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


class OrbaxCheckpointer:
    """Thin wrapper around `orbax.checkpoint.CheckpointManager` for local & GCS auto-resume."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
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
        wait: bool = False,
    ) -> bool:
        saved = self.manager.save(
            step,
            args=ocp.args.Composite(
                params=ocp.args.StandardSave(params_pure),
                opt_state=ocp.args.StandardSave(opt_state),
                metadata=ocp.args.JsonSave({"step": int(step), "data_state": data_state}),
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
    ) -> tuple[int, dict[str, Any], Any, dict[str, Any]] | None:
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
        return (
            int(meta["step"]),
            restored["params"],
            restored["opt_state"],
            dict(meta.get("data_state", {})),
        )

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


def make_train_step(
    graphdef: nnx.GraphDef,
    rest_state: nnx.State,
    params_state_template: nnx.State,
    tx: optax.GradientTransformation,
    *,
    mode: str,
    mtp_weights: tuple[float, ...],
    grad_accum_steps: int = 1,
    donate: bool = True,
):
    """Compile a pure `jax.jit` training step (bf16 compute + fp32 master weights).

    When `grad_accum_steps > 1`, `batch` leaves have leading microbatch axis `[G, B, ...]`
    and gradients are accumulated via `jax.lax.scan` in fp32 before one optimizer update.
    When `donate=True`, `params_pure` and `opt_state` (`donate_argnums=(0, 1)`) are donated
    in-place to avoid doubling parameter + optimizer memory across step boundaries.
    """
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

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
        )

    donate_argnums = (0, 1) if donate else ()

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
                (_, micro_metrics), micro_grads = jax.value_and_grad(_micro_loss_fn, has_aux=True)(
                    params_pure, micro_batch
                )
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
) -> dict[str, Any]:
    """Execute the training loop and return final state & metric history."""
    if cfg.grad_accum_steps < 1:
        raise ValueError(f"cfg.grad_accum_steps must be >= 1, got {cfg.grad_accum_steps}")

    model = build_model(cfg)
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)

    total_params = sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(params_pure))
    devices = jax.devices()
    eff_batch = cfg.batch_size * cfg.grad_accum_steps
    use_remat_desc = (
        f"entropy={cfg.entropy_model.use_remat}"
        if cfg.mode == "entropy"
        else f"local={cfg.model.local_codec.use_remat},global={cfg.model.global_trunk.use_remat}"
    )
    print(
        f"[init] name={cfg.name} mode={cfg.mode} params={total_params:,} ({total_params / 1e6:.2f}M) "
        f"backend={jax.default_backend()} devices={devices} "
        f"batch={cfg.batch_size}x{cfg.grad_accum_steps} (eff={eff_batch}) "
        f"remat=({use_remat_desc}) ckpt={cfg.checkpoint_dir}",
        flush=True,
    )

    tx, schedules = build_optimizer(params_pure, cfg.optim)
    opt_state = tx.init(params_pure)

    if synthetic_data or not cfg.shard_dir:
        loader: Any = SyntheticPackedLoader(cfg.batch_size, cfg.packer, seed=cfg.seed)
    else:
        loader = create_shard_loader(cfg.shard_dir, cfg.batch_size, shuffle=True, seed=cfg.seed)

    checkpointer = OrbaxCheckpointer(
        cfg.checkpoint_dir,
        max_to_keep=cfg.max_checkpoints_to_keep,
        enable_async=enable_async_checkpointing,
    )

    start_step = 0
    if resume and resume.lower() != "none":
        target_step = None if resume.lower() == "latest" else int(resume)
        restored = checkpointer.restore(
            step=target_step,
            params_template=params_pure,
            opt_state_template=opt_state,
        )
        if restored is not None:
            start_step, params_pure, opt_state, data_state = restored
            if data_state:
                loader.set_state(data_state)
            print(
                f"[resume] Restored checkpoint at step={start_step} (data={data_state})",
                flush=True,
            )

    train_step = make_train_step(
        graphdef,
        rest_state,
        params_state,
        tx,
        mode=cfg.mode,
        mtp_weights=cfg.model.mtp_weights,
        grad_accum_steps=cfg.grad_accum_steps,
        donate=True,
    )

    history: list[dict[str, float]] = []
    step = start_step
    seq_bytes_per_step = float(eff_batch * cfg.packer.seq_len)

    if start_step >= cfg.max_steps:
        print(
            f"[resume] Checkpoint step={start_step} already >= max_steps={cfg.max_steps}; nothing to run.",
            flush=True,
        )

    try:
        while step < cfg.max_steps:
            step_t0 = time.perf_counter()
            batch = _next_step_batch(loader, cfg.grad_accum_steps)
            params_pure, opt_state, metrics = train_step(params_pure, opt_state, batch)
            loss_val = float(metrics["loss"])
            step_s = max(time.perf_counter() - step_t0, 1e-6)
            step += 1

            bpb_val = float(metrics["bpb"])
            grad_norm_val = float(metrics["grad_norm"])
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
            history.append(record)

            if (
                step == start_step + 1
                or step % max(cfg.log_every, 1) == 0
                or step == cfg.max_steps
            ):
                print(
                    f"step={step:6d}/{cfg.max_steps} | loss={loss_val:.4f} | bpb={bpb_val:.4f} "
                    f"| lr={lr_muon:.2e}/{lr_adamw:.2e} | grad_norm={grad_norm_val:.3f} "
                    f"| step_s={step_s:.3f} | bytes_per_s={bytes_per_s:,.0f}",
                    flush=True,
                )

            if cfg.checkpoint_every > 0 and (
                step % cfg.checkpoint_every == 0 or step == cfg.max_steps
            ):
                checkpointer.save(
                    step,
                    params_pure=params_pure,
                    opt_state=opt_state,
                    data_state=loader.get_state(),
                    wait=(step == cfg.max_steps),
                )
    finally:
        checkpointer.close()
        if hasattr(loader, "close"):
            loader.close()

    return {
        "step": step,
        "params": params_pure,
        "opt_state": opt_state,
        "data_state": loader.get_state(),
        "history": history,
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
        type=str,
        default=None,
        help="Override checkpoint directory (local path or gs:// bucket path).",
    )
    parser.add_argument(
        "--shard-dir",
        type=str,
        default=None,
        help="Override packed shard directory (local path or gs:// bucket path).",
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
        "--synthetic-data",
        action="store_true",
        help="Use deterministic synthetic Rust/TS packed stream (smoke testing).",
    )
    return parser.parse_args(argv)


def run_from_args(argv: list[str] | None = None) -> dict[str, Any]:
    """Parse CLI arguments, apply overrides, and execute `run_training`."""
    args = parse_args(argv)
    cfg = load_train_config(args.config)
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

    os.environ.setdefault("JAX_PLATFORMS", "")
    return run_training(cfg, resume=args.resume, synthetic_data=args.synthetic_data)


def main(argv: list[str] | None = None) -> None:
    run_from_args(argv)


if __name__ == "__main__":
    main()
