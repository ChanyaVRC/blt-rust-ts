"""Integrated Byte-Latent Transformer (BLT) + LoomFormer model in Flax NNX."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from flax import nnx

from blt_rust_ts.bytes import BOS_BYTE, DIFF_NEW_BYTE, EOS_BYTE, PAD_BYTE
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


def compute_repair_completion_mask(
    byte_ids: Array,
    *,
    diff_new_byte: int = DIFF_NEW_BYTE,
    eos_byte: int = EOS_BYTE,
    bos_byte: int = BOS_BYTE,
    pad_byte: int = PAD_BYTE,
) -> Array:
    """Return boolean mask `[B, L]` that is True on repair completion target bytes.

    Marks every non-`<|pad|>` byte strictly after `<|diff_new|>` up to and including
    the closing `<|eos|>` marker. Works for both single-sample and multi-sample packed
    sequences using pure vectorized `jax.lax.associative_scan` (no Python loops).
    """
    seq_len = byte_ids.shape[1]
    if seq_len == 0:
        return jnp.zeros_like(byte_ids, dtype=jnp.bool_)

    positions = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    neg_one = jnp.asarray(-1, dtype=jnp.int32)

    is_start = byte_ids == diff_new_byte
    is_end = (byte_ids == eos_byte) | (byte_ids == bos_byte) | (byte_ids == pad_byte)

    start_pos = jnp.where(is_start, positions, neg_one)
    end_pos = jnp.where(is_end, positions, neg_one)

    cum_start = jax.lax.associative_scan(jnp.maximum, start_pos, axis=1)
    cum_end = jax.lax.associative_scan(jnp.maximum, end_pos, axis=1)

    pad_col = jnp.full((byte_ids.shape[0], 1), -1, dtype=jnp.int32)
    prev_start = jnp.concatenate([pad_col, cum_start[:, :-1]], axis=1)
    prev_end = jnp.concatenate([pad_col, cum_end[:, :-1]], axis=1)

    return (prev_start > prev_end) & (byte_ids != pad_byte)


def compute_mtp_loss(
    mtp_logits: Array,
    byte_ids: Array,
    *,
    pad_byte: int = PAD_BYTE,
    mtp_weights: tuple[float, ...] | None = None,
    prompt_loss_weight: float = 1.0,
) -> tuple[Array, dict[str, Array]]:
    """Compute `<|pad|>`-masked Multi-Token Prediction cross-entropy loss and next-byte BPB.

    Args:
        mtp_logits: `[B, L_bytes, H, 256]` float32 logits.
        byte_ids: `[B, L_bytes]` int32 byte IDs.
        pad_byte: Padding byte ID masked out of the loss (`0xF7`).
        mtp_weights: Optional per-horizon weights (defaults to `[1.0, 0.5, 0.25, 0.125]`
            truncated/extended to `H`).
        prompt_loss_weight: Weight applied to non-completion (prompt) bytes relative to
            `1.0` on repair completion bytes (`<|diff_new|>..<|eos|>`). Defaults to `1.0`
            (standard uniform pretraining CE loss). Set to `0.0` for completion-only SFT
            or e.g. `0.05` for response-weighted repair mid-training.

    Returns:
        `(total_loss, metrics)` where `metrics` includes `loss_h1`, `bpb`, `valid_bytes`,
        and (when `prompt_loss_weight < 1.0`) `completion_bpb` and `completion_bytes`.
    """
    import optax

    horizon = mtp_logits.shape[2]
    seq_len = byte_ids.shape[1]
    if mtp_weights is None:
        weights = tuple(0.5**k for k in range(horizon))
    else:
        if len(mtp_weights) != horizon:
            raise ValueError(f"Expected {horizon} mtp_weights, got {len(mtp_weights)}")
        weights = tuple(float(w) for w in mtp_weights)

    use_response_mask = float(prompt_loss_weight) < 1.0
    comp_mask_full = (
        compute_repair_completion_mask(byte_ids, pad_byte=pad_byte) if use_response_mask else None
    )
    prompt_w = jnp.asarray(float(prompt_loss_weight), dtype=jnp.float32)

    total_weighted = jnp.asarray(0.0, dtype=jnp.float32)
    weight_sum = jnp.asarray(0.0, dtype=jnp.float32)
    metrics: dict[str, Array] = {}

    for h in range(1, horizon + 1):
        if seq_len <= h:
            loss_h = jnp.asarray(0.0, dtype=jnp.float32)
            valid_count = jnp.asarray(0.0, dtype=jnp.float32)
            comp_bpb = jnp.asarray(0.0, dtype=jnp.float32)
            comp_count = jnp.asarray(0.0, dtype=jnp.float32)
        else:
            logits_h = mtp_logits[:, :-h, h - 1, :].astype(jnp.float32)
            targets_h = byte_ids[:, h:].astype(jnp.int32)
            valid_h = (targets_h != pad_byte) & (byte_ids[:, :-h] != pad_byte)
            ce_h = optax.softmax_cross_entropy_with_integer_labels(logits_h, targets_h)
            valid_f = valid_h.astype(jnp.float32)
            valid_count = jnp.sum(valid_f)
            if use_response_mask:
                assert comp_mask_full is not None
                comp_h = comp_mask_full[:, h:] & valid_h
                comp_f = comp_h.astype(jnp.float32)
                token_w = jnp.where(comp_h, 1.0, prompt_w) * valid_f
                w_denom = jnp.sum(token_w)
                # Graceful fallback to uniform valid mask if a batch happens to contain 0 completion bytes.
                loss_weighted = jnp.sum(ce_h * token_w) / jnp.maximum(w_denom, 1.0)
                loss_uniform = jnp.sum(ce_h * valid_f) / jnp.maximum(valid_count, 1.0)
                loss_h = jnp.where(w_denom > 0.0, loss_weighted, loss_uniform)
                comp_count = jnp.sum(comp_f)
                comp_nll = jnp.sum(ce_h * comp_f) / jnp.maximum(comp_count, 1.0)
                comp_bpb = comp_nll / LN2
            else:
                loss_h = jnp.sum(ce_h * valid_f) / jnp.maximum(valid_count, 1.0)
                comp_count = valid_count
                comp_bpb = loss_h / LN2

        w = weights[h - 1]
        total_weighted = total_weighted + w * loss_h
        weight_sum = weight_sum + w
        metrics[f"loss_h{h}"] = loss_h
        if h == 1:
            metrics["bpb"] = loss_h / LN2
            metrics["valid_bytes"] = valid_count
            if use_response_mask:
                metrics["completion_bpb"] = comp_bpb
                metrics["completion_bytes"] = comp_count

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
    import optax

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
