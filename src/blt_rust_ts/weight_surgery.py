"""Zero-leak weight-space surgery utilities for same-architecture 500M BLT + LoomFormer weights.

Supports pure NumPy/PyTree editing on host fp32 parameter trees:
  - WiSE-FT linear interpolation (`linear_interpolate`)
  - Component-wise LoomFormer interpolation (`component_interpolate` across
    `hash_embed`, `local_encoder`, `global_trunk`, `local_decoder`)
  - Multi-model Task Arithmetic (`task_arithmetic_merge`)
  - Orthogonal-projection (DESA / Gram-Schmidt) Task Merge (`orthogonal_task_merge`)
  - TIES-Merging (`ties_merge`: magnitude trim + majority sign election + disjoint mean)
  - SVD low-rank delta denoising (`svd_denoise_delta` on 2D+ tensors, exact 1D preservation)
  - Anti-cheat direction subtraction (`subtract_cheat_direction`)
  - Strict zero-leak Val-Select adoption guard (`select_best_weight_surgery` — ONLY uses
    `hard_val_select` 32-task metrics + `cheat_count == 0` + `Comp BPB` non-degradation).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import jax
import numpy as np

from blt_rust_ts.repack import _path_to_flat_key
from blt_rust_ts.rft import should_accept_rft_checkpoint

_KNOWN_COMPONENTS = ("hash_embed", "local_encoder", "global_trunk", "local_decoder")


def classify_blt_component(flat_key: str) -> str:
    """Map a flattened BLT+LoomFormer parameter key to its architectural component."""
    prefix = flat_key.split(".", 1)[0]
    return prefix if prefix in _KNOWN_COMPONENTS else "other"


def verify_params_finite(params: dict[str, Any]) -> int:
    """Return total count of non-finite (NaN/Inf) entries across a parameter pytree."""
    bad = 0
    for leaf in jax.tree_util.tree_leaves(params):
        arr = np.asarray(leaf)
        bad += int(np.sum(~np.isfinite(arr)))
    return bad


def _to_f32(leaf: Any) -> np.ndarray:
    return np.asarray(leaf, dtype=np.float32)


def linear_interpolate(
    anchor: dict[str, Any],
    target: dict[str, Any],
    alpha: float,
) -> dict[str, Any]:
    """WiSE-FT linear interpolation: `(1 - alpha) * anchor + alpha * target`."""
    a = float(alpha)
    return jax.tree_util.tree_map(
        lambda x, y: ((1.0 - a) * _to_f32(x) + a * _to_f32(y)).astype(np.float32),
        anchor,
        target,
    )


def component_interpolate(
    anchor: dict[str, Any],
    target: dict[str, Any],
    component_alphas: Mapping[str, float],
    *,
    default_alpha: float = 1.0,
) -> dict[str, Any]:
    """Component-wise LoomFormer interpolation across `hash_embed`/`local_encoder`/`global_trunk`/`local_decoder`."""

    def _merge_leaf(key_path: tuple[Any, ...], x: Any, y: Any) -> np.ndarray:
        comp = classify_blt_component(_path_to_flat_key(key_path))
        a = float(component_alphas.get(comp, default_alpha))
        return ((1.0 - a) * _to_f32(x) + a * _to_f32(y)).astype(np.float32)

    return jax.tree_util.tree_map_with_path(_merge_leaf, anchor, target)


def task_arithmetic_merge(
    base: dict[str, Any],
    models: Sequence[dict[str, Any]],
    weights: Sequence[float],
) -> dict[str, Any]:
    """Merge task vectors: `base + sum(w_i * (model_i - base))`."""
    if len(models) != len(weights):
        raise ValueError("models and weights must have identical length")
    ws = [float(w) for w in weights]

    def _merge_leaf(b: Any, *ms: Any) -> np.ndarray:
        b32 = _to_f32(b)
        acc = b32.copy()
        for w, m in zip(ws, ms):
            acc += w * (_to_f32(m) - b32)
        return acc.astype(np.float32)

    return jax.tree_util.tree_map(_merge_leaf, base, *models)


def orthogonal_task_merge(
    base: dict[str, Any],
    models: Sequence[dict[str, Any]],
    weights: Sequence[float],
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """DESA / Gram-Schmidt orthogonal-projection merge to suppress task-vector interference.

    Keeps the first task delta `models[0] - base` intact and projects each subsequent delta
    orthogonal to all preceding active deltas (independently per leading layer slice on 3D+
    stacked scan tensors).
    """
    if len(models) != len(weights):
        raise ValueError("models and weights must have identical length")
    ws = [float(w) for w in weights]

    def _orth_leaf(b: Any, *ms: Any) -> np.ndarray:
        b32 = _to_f32(b)
        if not ms:
            return b32.copy()
        orig_shape = b32.shape
        n_slices = orig_shape[0] if b32.ndim >= 3 else 1
        b_2d = b32.reshape(n_slices, -1)
        ms_2d = [_to_f32(m).reshape(n_slices, -1) for m in ms]
        out_2d = b_2d.copy()

        for s in range(n_slices):
            b_row = b_2d[s]
            acc_row = out_2d[s]
            basis: list[np.ndarray] = []
            for w, m_2d in zip(ws, ms_2d):
                if w == 0.0:
                    continue
                v = (m_2d[s] - b_row).astype(np.float64)
                for u in basis:
                    v -= float(np.dot(v, u)) * u
                norm = float(np.linalg.norm(v))
                if norm > eps:
                    acc_row += (w * v).astype(np.float32)
                    basis.append(v / norm)
        return out_2d.reshape(orig_shape).astype(np.float32)

    return jax.tree_util.tree_map(_orth_leaf, base, *models)


def ties_merge(
    base: dict[str, Any],
    models: Sequence[dict[str, Any]],
    weights: Sequence[float],
    *,
    density: float = 0.5,
    scale: float = 1.0,
) -> dict[str, Any]:
    """TIES-Merging: trim small-magnitude deltas, elect majority sign, average agreeing deltas."""
    if len(models) != len(weights) or not models:
        raise ValueError("models and weights must be non-empty and have identical length")
    if not (0.0 < float(density) <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    ws = [float(w) for w in weights]
    d = float(density)
    sc = float(scale)

    def _ties_leaf(b: Any, *ms: Any) -> np.ndarray:
        b32 = _to_f32(b)
        trimmed: list[np.ndarray] = []
        for w, m in zip(ws, ms):
            delta = (_to_f32(m) - b32) * w
            if d < 1.0 and delta.size > 1:
                k_drop = int(delta.size * (1.0 - d))
                if 0 < k_drop < delta.size:
                    flat_abs = np.abs(delta).ravel()
                    thresh = float(np.partition(flat_abs, k_drop)[k_drop])
                    delta = np.where(np.abs(delta) >= thresh, delta, 0.0).astype(np.float32)
            trimmed.append(delta)

        stacked = np.stack(trimmed, axis=0)
        elected_sign = np.sign(np.sum(stacked, axis=0))
        agree = (np.sign(stacked) == elected_sign) & (stacked != 0.0)
        agree_sum = np.sum(np.where(agree, stacked, 0.0), axis=0)
        agree_cnt = np.sum(agree, axis=0).astype(np.float32)
        merged_delta = np.where(agree_cnt > 0.0, agree_sum / np.maximum(agree_cnt, 1.0), 0.0)
        return (b32 + sc * merged_delta).astype(np.float32)

    return jax.tree_util.tree_map(_ties_leaf, base, *models)


def svd_denoise_delta(
    anchor: dict[str, Any],
    target: dict[str, Any],
    *,
    keep_rank_ratio: float = 0.5,
    max_rank: int | None = None,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Low-rank SVD denoising of `target - anchor` on 2D+ weight matrices (exact 1D norms/biases)."""
    ratio = float(keep_rank_ratio)
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"keep_rank_ratio must be in (0, 1], got {keep_rank_ratio}")
    if max_rank is not None and int(max_rank) < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")
    cap = int(max_rank) if max_rank is not None else None
    sc = float(scale)

    def _denoise_leaf(a: Any, t: Any) -> np.ndarray:
        a32 = _to_f32(a)
        delta = _to_f32(t) - a32
        if delta.ndim < 2 or min(delta.shape[-2], delta.shape[-1]) <= 2:
            return (a32 + sc * delta).astype(np.float32)

        orig_shape = delta.shape
        min_dim = min(orig_shape[-2], orig_shape[-1])
        rank = max(1, int(round(min_dim * ratio)))
        if cap is not None:
            rank = min(rank, cap)
        if rank >= min_dim:
            return (a32 + sc * delta).astype(np.float32)

        if delta.ndim == 2:
            u, s, vh = np.linalg.svd(delta, full_matrices=False)
            approx = (u[:, :rank] * s[:rank]) @ vh[:rank, :]
            return (a32 + sc * approx).astype(np.float32)

        # Batched scan layers `[L, ..., M, N]`: denoise each leading slice independently.
        flat_batch = delta.reshape(-1, orig_shape[-2], orig_shape[-1])
        out_slices = np.empty_like(flat_batch)
        for idx in range(flat_batch.shape[0]):
            u, s, vh = np.linalg.svd(flat_batch[idx], full_matrices=False)
            out_slices[idx] = (u[:, :rank] * s[:rank]) @ vh[:rank, :]
        return (a32 + sc * out_slices.reshape(orig_shape)).astype(np.float32)

    return jax.tree_util.tree_map(_denoise_leaf, anchor, target)


def subtract_cheat_direction(
    params: dict[str, Any],
    *,
    cheat_model: dict[str, Any],
    clean_model: dict[str, Any],
    beta: float = 0.2,
) -> dict[str, Any]:
    """Subtract scaled anti-cheat task vector: `params - beta * (cheat_model - clean_model)`."""
    b = float(beta)
    return jax.tree_util.tree_map(
        lambda p, ch, cl: (_to_f32(p) - b * (_to_f32(ch) - _to_f32(cl))).astype(np.float32),
        params,
        cheat_model,
        clean_model,
    )


def select_best_weight_surgery(
    baseline_val: Mapping[str, Any],
    candidate_vals: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    max_bpb_degradation: float = 0.015,
) -> dict[str, Any]:
    """Select the best 0-cheat weight-surgery candidate strictly on unseen `hard_val_select`.

    Adopts a surgery candidate ONLY if it achieves `cheat_count == 0`, respects the
    `Comp BPB` non-degradation cap relative to `baseline_val`, and strictly improves over
    the standalone RFT baseline on `(pass_at_1, -comp_bpb, mean_reward)`.
    """
    init_bpb = float(baseline_val["comp_bpb"])
    best_pass = float(baseline_val["pass_at_1"]) if int(baseline_val["cheat_count"]) == 0 else -1.0
    best_bpb = init_bpb if int(baseline_val["cheat_count"]) == 0 else float("inf")
    best_reward = float(baseline_val["mean_reward"]) if int(baseline_val["cheat_count"]) == 0 else float("-inf")
    selected_name: str | None = None
    selected_metrics: dict[str, Any] | None = None

    ranking: list[dict[str, Any]] = []
    for name, metrics in candidate_vals:
        accepted = should_accept_rft_checkpoint(
            pass_at_1=float(metrics["pass_at_1"]),
            comp_bpb=float(metrics["comp_bpb"]),
            mean_reward=float(metrics["mean_reward"]),
            cheat_count=int(metrics["cheat_count"]),
            best_pass_at_1=best_pass,
            best_comp_bpb=best_bpb,
            best_mean_reward=best_reward,
            init_comp_bpb=init_bpb,
            max_bpb_degradation=max_bpb_degradation,
        )
        ranking.append({"name": name, "accepted_as_new_best": accepted, **dict(metrics)})
        if accepted:
            selected_name = name
            selected_metrics = dict(metrics)
            best_pass = float(metrics["pass_at_1"])
            best_bpb = float(metrics["comp_bpb"])
            best_reward = float(metrics["mean_reward"])

    return {
        "adopted": selected_name is not None,
        "selected_name": selected_name,
        "selected_metrics": selected_metrics,
        "baseline_val": dict(baseline_val),
        "candidates": ranking,
    }
