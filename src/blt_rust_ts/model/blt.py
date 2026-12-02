"""Integrated Byte-Latent Transformer (BLT) + LoomFormer model in Flax NNX."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from blt_rust_ts.bytes import PAD_BYTE
from blt_rust_ts.model.config import BLTConfig, EntropyModelConfig, TrainConfig
from blt_rust_ts.model.global_trunk import build_global_trunk
from blt_rust_ts.model.hash_embed import ByteHashEmbedding
from blt_rust_ts.model.local_codec import LocalDecoder, LocalEncoder

Array = jax.Array
LN2: float = math.log(2.0)


class BLTModel(nnx.Module):
    """Full Byte-Latent Transformer with LoomFormer (or Standard) Global Latent Trunk."""

    def __init__(self, cfg: BLTConfig, *, rngs: nnx.Rngs):
        self.cfg = cfg
        if cfg.hash_embed.d_local != cfg.local_codec.d_local:
            raise ValueError(
                f"hash_embed.d_local ({cfg.hash_embed.d_local}) != "
                f"local_codec.d_local ({cfg.local_codec.d_local})"
            )
        if cfg.local_codec.d_global != cfg.global_trunk.d_model:
            raise ValueError(
                f"local_codec.d_global ({cfg.local_codec.d_global}) != "
                f"global_trunk.d_model ({cfg.global_trunk.d_model})"
            )

        self.hash_embed = ByteHashEmbedding(cfg.hash_embed, rngs=rngs)
        self.local_encoder = LocalEncoder(cfg.local_codec, rngs=rngs)
        self.global_trunk = build_global_trunk(cfg.global_trunk, rngs=rngs)
        self.local_decoder = LocalDecoder(cfg.local_codec, rngs=rngs)

    def __call__(
        self,
        byte_ids: Array,
        patch_ids: Array,
        patch_mask: Array,
        *,
        patch_byte_indices: Array | None = None,
        patch_byte_mask: Array | None = None,
        segment_ids: Array | None = None,
    ) -> Array:
        """Forward pass returning 4-byte MTP logits `[B, L_bytes, mtp_horizon, 256]` (float32)."""
        if patch_byte_indices is None or patch_byte_mask is None:
            from blt_rust_ts.patcher import derive_patch_gather_indices_jax

            patch_byte_indices, patch_byte_mask = derive_patch_gather_indices_jax(
                byte_ids,
                patch_ids,
                patch_mask,
                max_patch_len=self.cfg.local_codec.max_patch_len,
            )

        byte_embeds = self.hash_embed(byte_ids)
        byte_hidden, patch_latents = self.local_encoder(
            byte_embeds,
            byte_ids,
            patch_byte_indices,
            patch_byte_mask,
            patch_mask,
        )
        global_latents = self.global_trunk(
            patch_latents,
            patch_mask=patch_mask,
            segment_ids=segment_ids,
        )
        return self.local_decoder(byte_hidden, global_latents, byte_ids, patch_ids)


def compute_mtp_loss(
    mtp_logits: Array,
    byte_ids: Array,
    *,
    pad_byte: int = PAD_BYTE,
    mtp_weights: tuple[float, ...] | None = None,
) -> tuple[Array, dict[str, Array]]:
    """Compute `<|pad|>`-masked Multi-Token Prediction cross-entropy loss and next-byte BPB.

    Args:
        mtp_logits: `[B, L_bytes, H, 256]` float32 logits.
        byte_ids: `[B, L_bytes]` int32 byte IDs.
        pad_byte: Padding byte ID masked out of the loss (`0xF7`).
        mtp_weights: Optional per-horizon weights (defaults to `[1.0, 0.5, 0.25, 0.125]`
            truncated/extended to `H`).

    Returns:
        `(total_loss, metrics)` where `metrics` includes `loss_h1`, `bpb`, and `valid_bytes`.
    """
    horizon = mtp_logits.shape[2]
    seq_len = byte_ids.shape[1]
    if mtp_weights is None:
        weights = tuple(0.5**k for k in range(horizon))
    else:
        if len(mtp_weights) != horizon:
            raise ValueError(f"Expected {horizon} mtp_weights, got {len(mtp_weights)}")
        weights = tuple(float(w) for w in mtp_weights)

    total_weighted = jnp.asarray(0.0, dtype=jnp.float32)
    weight_sum = jnp.asarray(0.0, dtype=jnp.float32)
    metrics: dict[str, Array] = {}

    for h in range(1, horizon + 1):
        if seq_len <= h:
            loss_h = jnp.asarray(0.0, dtype=jnp.float32)
            valid_count = jnp.asarray(0.0, dtype=jnp.float32)
        else:
            logits_h = mtp_logits[:, :-h, h - 1, :].astype(jnp.float32)
            targets_h = byte_ids[:, h:].astype(jnp.int32)
            valid_h = (targets_h != pad_byte) & (byte_ids[:, :-h] != pad_byte)
            ce_h = optax.softmax_cross_entropy_with_integer_labels(logits_h, targets_h)
            valid_f = valid_h.astype(jnp.float32)
            valid_count = jnp.sum(valid_f)
            loss_h = jnp.sum(ce_h * valid_f) / jnp.maximum(valid_count, 1.0)

        w = weights[h - 1]
        total_weighted = total_weighted + w * loss_h
        weight_sum = weight_sum + w
        metrics[f"loss_h{h}"] = loss_h
        if h == 1:
            metrics["bpb"] = loss_h / LN2
            metrics["valid_bytes"] = valid_count

    total_loss = total_weighted / jnp.maximum(weight_sum, 1e-8)
    metrics["loss"] = total_loss
    return total_loss, metrics


def compute_entropy_lm_loss(
    logits: Array,
    byte_ids: Array,
    *,
    pad_byte: int = PAD_BYTE,
) -> tuple[Array, dict[str, Array]]:
    """Compute `<|pad|>`-masked next-byte cross-entropy loss and BPB for `ByteEntropyModel`."""
    logits_shift = logits[:, :-1, :].astype(jnp.float32)
    targets = byte_ids[:, 1:].astype(jnp.int32)
    valid = (targets != pad_byte) & (byte_ids[:, :-1] != pad_byte)
    ce = optax.softmax_cross_entropy_with_integer_labels(logits_shift, targets)
    valid_f = valid.astype(jnp.float32)
    valid_count = jnp.sum(valid_f)
    loss = jnp.sum(ce * valid_f) / jnp.maximum(valid_count, 1.0)
    return loss, {
        "loss": loss,
        "loss_h1": loss,
        "bpb": loss / LN2,
        "valid_bytes": valid_count,
    }


def _count_state_params(state: nnx.State) -> int:
    return int(sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(state)))


def count_parameters_eval_shape(
    cfg: TrainConfig | BLTConfig | EntropyModelConfig,
) -> dict[str, int]:
    """Compute exact parameter counts with ZERO tensor allocation using `nnx.eval_shape`."""
    if isinstance(cfg, TrainConfig):
        if cfg.mode == "entropy":
            return count_parameters_eval_shape(cfg.entropy_model)
        return count_parameters_eval_shape(cfg.model)

    if isinstance(cfg, EntropyModelConfig):
        from blt_rust_ts.patcher import ByteEntropyModel

        abstract_model = nnx.eval_shape(lambda: ByteEntropyModel(cfg, rngs=nnx.Rngs(0)))
        params = nnx.state(abstract_model, nnx.Param)
        return {"total": _count_state_params(params)}

    if isinstance(cfg, BLTConfig):
        abstract_model = nnx.eval_shape(lambda: BLTModel(cfg, rngs=nnx.Rngs(0)))
        counts = {
            "hash_embed": _count_state_params(nnx.state(abstract_model.hash_embed, nnx.Param)),
            "local_encoder": _count_state_params(
                nnx.state(abstract_model.local_encoder, nnx.Param)
            ),
            "global_trunk": _count_state_params(nnx.state(abstract_model.global_trunk, nnx.Param)),
            "local_decoder": _count_state_params(
                nnx.state(abstract_model.local_decoder, nnx.Param)
            ),
        }
        counts["total"] = sum(counts.values())
        return counts

    raise TypeError(f"Unsupported config type: {type(cfg)!r}")
