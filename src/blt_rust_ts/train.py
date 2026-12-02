"""JIT training loop, Orbax local/GCS async checkpointing, and `--resume latest` CLI.

Usage:
    python -m blt_rust_ts.train --config configs/smoke_150m.yaml --resume latest
    python -m blt_rust_ts.train --config configs/smoke_150m.yaml --synthetic-data --max-steps 5
"""

from __future__ import annotations

import argparse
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
):
    """Compile a pure `jax.jit` training step (bf16 compute + fp32 master weights)."""

    @jax.jit
    def train_step(
        params_pure: dict[str, Any],
        opt_state: Any,
        batch: dict[str, Array],
    ) -> tuple[dict[str, Any], Any, dict[str, Array]]:
        def loss_fn(p_pure: dict[str, Any]) -> tuple[Array, dict[str, Array]]:
            p_state = nnx.State(p_pure)
            model = nnx.merge(graphdef, p_state, rest_state)
            if mode == "entropy":
                logits = model(batch["byte_ids"])
                return compute_entropy_lm_loss(logits, batch["byte_ids"])
            mtp_logits = model(
                batch["byte_ids"],
                batch["patch_ids"],
                batch["patch_mask"],
                patch_byte_indices=batch.get("patch_byte_indices"),
                patch_byte_mask=batch.get("patch_byte_mask"),
            )
            return compute_mtp_loss(
                mtp_logits,
                batch["byte_ids"],
                mtp_weights=mtp_weights,
            )

        (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params_pure)
        grads_fp32 = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32), grads)
        updates, new_opt_state = tx.update(grads_fp32, opt_state, params_pure)
        new_params = optax.apply_updates(params_pure, updates)
        grad_norm = optax.tree.norm(grads_fp32)
        metrics = dict(metrics)
        metrics["grad_norm"] = grad_norm
        return new_params, new_opt_state, metrics

    return train_step


def run_training(
    cfg: TrainConfig,
    *,
    resume: str = "latest",
    synthetic_data: bool = False,
    enable_async_checkpointing: bool = True,
) -> dict[str, Any]:
    """Execute the training loop and return final state & metric history."""
    model = build_model(cfg)
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)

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
            print(f"[resume] Restored checkpoint at step={start_step} (data={data_state})")

    train_step = make_train_step(
        graphdef,
        rest_state,
        params_state,
        tx,
        mode=cfg.mode,
        mtp_weights=cfg.model.mtp_weights,
    )

    history: list[dict[str, float]] = []
    step = start_step
    t0 = time.perf_counter()

    try:
        while step < cfg.max_steps:
            batch = loader.next_batch().as_jax()
            params_pure, opt_state, metrics = train_step(params_pure, opt_state, batch)
            step += 1

            loss_val = float(metrics["loss"])
            bpb_val = float(metrics["bpb"])
            grad_norm_val = float(metrics["grad_norm"])
            lr_muon = float(schedules["muon"](step - 1))
            lr_adamw = float(schedules["adamw"](step - 1))

            record = {
                "step": float(step),
                "loss": loss_val,
                "bpb": bpb_val,
                "grad_norm": grad_norm_val,
                "lr_muon": lr_muon,
                "lr_adamw": lr_adamw,
            }
            history.append(record)

            if step % max(cfg.log_every, 1) == 0 or step == cfg.max_steps:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"step={step:6d}/{cfg.max_steps} | loss={loss_val:.4f} | bpb={bpb_val:.4f} "
                    f"| gnorm={grad_norm_val:.3f} | lr_muon={lr_muon:.2e} | lr_adamw={lr_adamw:.2e} "
                    f"| {elapsed:.1f}s"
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
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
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


def main(argv: list[str] | None = None) -> None:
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
    if args.checkpoint_every is not None:
        cfg.checkpoint_every = args.checkpoint_every
    if args.seed is not None:
        cfg.seed = args.seed

    print(
        f"[init] name={cfg.name} mode={cfg.mode} backend={jax.default_backend()} "
        f"devices={len(jax.devices())} ckpt={cfg.checkpoint_dir}"
    )
    os.environ.setdefault("JAX_PLATFORMS", "")
    run_training(cfg, resume=args.resume, synthetic_data=args.synthetic_data)


if __name__ == "__main__":
    main()
