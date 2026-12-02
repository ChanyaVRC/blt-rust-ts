"""Bits-Per-Byte (BPB) evaluation harness for BLT-RustTS."""

from __future__ import annotations

import dataclasses
import math
from typing import Iterable

import jax
import jax.numpy as jnp
import optax

from blt_rust_ts.bytes import PAD_BYTE
from blt_rust_ts.model.blt import BLTModel
from blt_rust_ts.patcher import ByteEntropyModel, PackedBatch

LN2: float = math.log(2.0)


@dataclasses.dataclass
class BPBReport:
    """Aggregate Bits-Per-Byte evaluation report."""

    total_nats: float
    total_bytes: int
    mean_nll: float
    bpb: float
    num_batches: int


def evaluate_bpb(
    model: BLTModel | ByteEntropyModel,
    batches: Iterable[PackedBatch | dict[str, jax.Array]],
    *,
    pad_byte: int = PAD_BYTE,
) -> BPBReport:
    """Evaluate exact next-byte Bits-Per-Byte (`NLL_nats / ln(2)`) ignoring `<|pad|>`."""
    total_nats = 0.0
    total_bytes = 0
    num_batches = 0

    for item in batches:
        batch = item.as_jax() if isinstance(item, PackedBatch) else item
        byte_ids = batch["byte_ids"]
        if isinstance(model, ByteEntropyModel):
            logits_next = model(byte_ids)[:, :-1, :].astype(jnp.float32)
        else:
            mtp_logits = model(
                byte_ids,
                batch["patch_ids"],
                batch["patch_mask"],
                patch_byte_indices=batch.get("patch_byte_indices"),
                patch_byte_mask=batch.get("patch_byte_mask"),
            )
            # Horizon 0 is exact next-byte prediction (t -> t+1).
            logits_next = mtp_logits[:, :-1, 0, :].astype(jnp.float32)

        targets = byte_ids[:, 1:].astype(jnp.int32)
        valid = (targets != pad_byte) & (byte_ids[:, :-1] != pad_byte)
        ce = optax.softmax_cross_entropy_with_integer_labels(logits_next, targets)
        valid_f = valid.astype(jnp.float32)

        total_nats += float(jnp.sum(ce * valid_f))
        total_bytes += int(jnp.sum(valid))
        num_batches += 1

    mean_nll = total_nats / max(total_bytes, 1)
    return BPBReport(
        total_nats=total_nats,
        total_bytes=total_bytes,
        mean_nll=mean_nll,
        bpb=mean_nll / LN2,
        num_batches=num_batches,
    )
