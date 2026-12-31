"""Muon (Newton-Schulz orthogonalization) + AdamW + WSD schedule via Optax."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from blt_rust_ts.model.config import OptimConfig

Array = jax.Array

NO_DECAY_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "scale",
        "bias",
        "b_rg",
        "b_rg_bar",
        "b_wg",
        "b_sg",
        "c_qk",
        "c_vo",
        "resink_logits",
    }
)


def create_wsd_schedule(
    peak_lr: float,
    *,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.1,
    decay_type: str = "cosine",
) -> optax.Schedule:
    """Warmup–Stable–Decay (WSD) learning-rate schedule.

    Colab/TPU-friendly: the constant Stable plateau can be extended arbitrarily
    across restarts, and Decay (cosine or 1-sqrt) runs only during final cooldown.
    """
    min_lr = peak_lr * min_lr_ratio
    w = max(int(warmup_steps), 0)
    s = max(int(stable_steps), 0)
    d = max(int(decay_steps), 1)

    def schedule(step: Array) -> Array:
        step_f = jnp.asarray(step, dtype=jnp.float32)
        if w > 0:
            warmup_lr = peak_lr * (step_f + 1.0) / float(w)
        else:
            warmup_lr = jnp.asarray(peak_lr, dtype=jnp.float32)

        decay_start = float(w + s)
        progress = jnp.clip((step_f - decay_start) / float(d), 0.0, 1.0)
        if decay_type == "sqrt":
            decay_factor = 1.0 - jnp.sqrt(progress)
        elif decay_type == "cosine":
            decay_factor = 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
        else:
            raise ValueError(f"Unsupported decay_type: {decay_type!r}")
        decay_lr = min_lr + (peak_lr - min_lr) * decay_factor

        lr = jnp.where(step_f < float(w), warmup_lr, jnp.asarray(peak_lr, dtype=jnp.float32))
        lr = jnp.where(step_f >= decay_start, decay_lr, lr)
        return lr

    return schedule


def _newton_schulz_2d(
    grad: Array,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    ns_dtype: jnp.dtype = jnp.bfloat16,
) -> Array:
    """Quintic Newton-Schulz orthogonalization for a single 2D matrix `[M, N]`."""
    a, b, c = 3.4445, -4.7750, 2.0315
    rows, cols = grad.shape
    transposed = rows > cols
    x = grad.T if transposed else grad

    norm = jnp.linalg.norm(x.astype(jnp.float32))
    x = (x.astype(jnp.float32) / (norm + eps)).astype(ns_dtype)

    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.T

    aspect_scale = math.sqrt(max(1.0, float(rows) / float(cols)))
    return (x.astype(jnp.float32) * aspect_scale).astype(grad.dtype)


def newton_schulz_orthogonalize(
    grad: Array,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    ns_dtype: jnp.dtype = jnp.bfloat16,
) -> Array:
    """Quintic Newton-Schulz matrix orthogonalization used by Muon.

    Accepts either a 2D matrix `[M, N]` or a layer-stacked 3D tensor `[L, M, N]`
    from scanned blocks (orthogonalizing each layer slice independently via `jax.vmap`).
    """
    if grad.ndim == 2:
        return _newton_schulz_2d(grad, steps=steps, eps=eps, ns_dtype=ns_dtype)
    if grad.ndim == 3:
        return jax.vmap(
            lambda g2d: _newton_schulz_2d(g2d, steps=steps, eps=eps, ns_dtype=ns_dtype),
            in_axes=0,
        )(grad)
    raise ValueError(
        f"Newton-Schulz expects a 2D matrix or 3D layer-stacked tensor, got shape {grad.shape}"
    )


class MuonState(NamedTuple):
    """Optimizer state for Muon."""

    count: Array
    momentum_buffer: optax.Updates


def muon(
    learning_rate: float | optax.Schedule,
    *,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    weight_decay: float = 0.01,
    ns_dtype: jnp.dtype = jnp.bfloat16,
) -> optax.GradientTransformation:
    """Muon optimizer: Nesterov momentum + Newton-Schulz orthogonalization + decoupled WD."""
    lr_fn = learning_rate if callable(learning_rate) else (lambda _: jnp.asarray(learning_rate, jnp.float32))

    def init_fn(params: optax.Params) -> MuonState:
        buf = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params)
        return MuonState(count=jnp.zeros((), dtype=jnp.int32), momentum_buffer=buf)

    def update_fn(
        updates: optax.Updates,
        state: MuonState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, MuonState]:
        if params is None:
            raise ValueError("Muon requires `params` for decoupled weight decay")
        lr = jnp.asarray(lr_fn(state.count), dtype=jnp.float32)

        def _update_leaf(g: Array, buf: Array, p: Array) -> tuple[Array, Array]:
            gf = g.astype(jnp.float32)
            new_buf = momentum * buf + gf
            orth_in = (gf + momentum * new_buf) if nesterov else new_buf
            if orth_in.ndim in (2, 3):
                orth = newton_schulz_orthogonalize(orth_in, steps=ns_steps, ns_dtype=ns_dtype)
            else:
                orth = orth_in
            step_update = -lr * (orth + weight_decay * p.astype(jnp.float32))
            return step_update.astype(p.dtype), new_buf

        leaves_u, treedef = jax.tree_util.tree_flatten(updates)
        leaves_b = jax.tree_util.tree_leaves(state.momentum_buffer)
        leaves_p = jax.tree_util.tree_leaves(params)

        new_updates_list: list[Array] = []
        new_buf_list: list[Array] = []
        for g, buf, p in zip(leaves_u, leaves_b, leaves_p):
            u, nb = _update_leaf(g, buf, p)
            new_updates_list.append(u)
            new_buf_list.append(nb)

        new_updates = jax.tree_util.tree_unflatten(treedef, new_updates_list)
        new_buf = jax.tree_util.tree_unflatten(treedef, new_buf_list)
        return new_updates, MuonState(count=state.count + jnp.int32(1), momentum_buffer=new_buf)

    return optax.GradientTransformation(init_fn, update_fn)


def _path_key_str(key: Any) -> str:
    if hasattr(key, "key"):
        return str(key.key)
    if hasattr(key, "name"):
        return str(key.name)
    if hasattr(key, "idx"):
        return str(key.idx)
    return str(key)


def label_params_for_optimizer(params: Any) -> Any:
    """Assign each parameter leaf to `'muon'`, `'adamw_decay'`, or `'adamw_no_decay'`.

    Routing policy (Design Doc §3):
      - `'muon'`: 2D Attention/MLP projection kernels (`[M, N]`) and scanned 3D
        layer-stacked kernels (`[L, M, N]`) inside `global_trunk`.
      - `'adamw_no_decay'`: 1D/scalar scales, biases, Loom gates (`b_rg*`, `b_wg`, `b_sg`,
        `c_qk`, `c_vo`), including their stacked `[L, ...]` forms inside `scan_layers`.
      - `'adamw_decay'`: Byte/Hash embeddings, Local Encoder/Decoder, LM head, `q_bar`,
        `bos_patches`.
    """

    def _classify(path: tuple[Any, ...], leaf: Any) -> str:
        names = [_path_key_str(k) for k in path]
        leaf_name = names[-1] if names else ""
        ndim = getattr(leaf, "ndim", 0)
        is_scanned = "scan_layers" in names
        eff_ndim = ndim - 1 if is_scanned else ndim

        if eff_ndim < 2 or leaf_name in NO_DECAY_LEAF_NAMES:
            return "adamw_no_decay"

        in_global_trunk = "global_trunk" in names
        if in_global_trunk and leaf_name == "kernel" and ndim in (2, 3):
            return "muon"

        return "adamw_decay"

    return jax.tree_util.tree_map_with_path(_classify, params)


def build_optimizer(
    params: Any,
    cfg: OptimConfig,
) -> tuple[optax.GradientTransformation, dict[str, optax.Schedule]]:
    """Build the chained `clip_by_global_norm` + `multi_transform(Muon, AdamW)` optimizer."""
    muon_sched = create_wsd_schedule(
        cfg.muon_lr,
        warmup_steps=cfg.warmup_steps,
        stable_steps=cfg.stable_steps,
        decay_steps=cfg.decay_steps,
        min_lr_ratio=cfg.min_lr_ratio,
        decay_type=cfg.decay_type,
    )
    adamw_sched = create_wsd_schedule(
        cfg.adamw_lr,
        warmup_steps=cfg.warmup_steps,
        stable_steps=cfg.stable_steps,
        decay_steps=cfg.decay_steps,
        min_lr_ratio=cfg.min_lr_ratio,
        decay_type=cfg.decay_type,
    )

    labels = label_params_for_optimizer(params)

    transforms = {
        "muon": muon(
            learning_rate=muon_sched,
            momentum=cfg.muon_momentum,
            nesterov=True,
            ns_steps=cfg.muon_ns_steps,
            weight_decay=cfg.muon_weight_decay,
        ),
        "adamw_decay": optax.adamw(
            learning_rate=adamw_sched,
            b1=cfg.adamw_b1,
            b2=cfg.adamw_b2,
            eps=cfg.adamw_eps,
            weight_decay=cfg.adamw_weight_decay,
        ),
        "adamw_no_decay": optax.adamw(
            learning_rate=adamw_sched,
            b1=cfg.adamw_b1,
            b2=cfg.adamw_b2,
            eps=cfg.adamw_eps,
            weight_decay=0.0,
        ),
    }

    tx = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.multi_transform(transforms, labels),
    )
    return tx, {"muon": muon_sched, "adamw": adamw_sched}
