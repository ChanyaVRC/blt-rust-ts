"""Configuration dataclasses and YAML loader for BLT-RustTS."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

import yaml

from blt_rust_ts.bytes import VOCAB_SIZE


@dataclasses.dataclass
class EntropyModelConfig:
    """Configuration for the causal byte-level entropy model (~30M default)."""

    vocab_size: int = VOCAB_SIZE
    d_model: int = 512
    num_layers: int = 9
    num_heads: int = 8
    mlp_dim: int = 1472
    window_size: int = 512
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    dtype: str = "bf16"
    param_dtype: str = "fp32"
    use_remat: bool = True
    attention_impl: str = "auto"

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )


@dataclasses.dataclass
class StaticPackerConfig:
    """Configuration for static-shape XLA pre-packing."""

    seq_len: int = 16384
    max_patches: int = 3072
    max_patch_len: int = 16
    # Phase 0 calibrated (30M ByteEntropyModel, val_bpb=1.2122, mean_patch_len=5.60B, trunc=0%)
    entropy_threshold: float = 2.6
    delta_threshold: float = 1.5


@dataclasses.dataclass
class HashEmbedConfig:
    """Byte + 3..8-gram rolling hash embedding configuration."""

    vocab_size: int = VOCAB_SIZE
    d_local: int = 512
    ngram_sizes: tuple[int, ...] = (3, 4, 5, 6, 7, 8)
    num_buckets: int = 65536
    hash_dim: int = 20
    dtype: str = "bf16"
    param_dtype: str = "fp32"


@dataclasses.dataclass
class LocalCodecConfig:
    """Local byte-level Encoder & Decoder configuration."""

    d_local: int = 512
    d_global: int = 768
    encoder_layers: int = 2
    decoder_layers: int = 4
    num_heads: int = 8
    mlp_dim: int = 1344
    window_size: int = 512
    max_patch_len: int = 16
    mtp_horizon: int = 4
    rope_base: float = 10000.0
    rope_mode: Literal["rope", "rirope"] = "rope"
    rope_scale: float = 1.0
    norm_eps: float = 1e-6
    dtype: str = "bf16"
    param_dtype: str = "fp32"
    use_remat: bool = True
    attention_impl: str = "auto"


@dataclasses.dataclass
class LoomHyperParams:
    """LoomFormer-specific dual-stream matrix-memory hyperparameters (arXiv:2611.30634)."""

    d_k: int = 32
    d_r: int = 192
    rope_dim: int = 16
    ffn_m_dim: int = 768
    last_ffn_x_dim: int = 2560
    read_gate_init: float = 0.05
    static_read_gate_init: float = 0.99
    write_gate_init: float = 0.1
    m_shift_init: float = 0.5
    read_key_scale: float = 0.1
    read_key_eps: float = 1e-4
    write_eps: float | None = None
    embed_write_divisor: float | None = None
    qk_scale_dim: Literal["head_dim", "qk_dim"] = "head_dim"
    clone_vo_init: bool = True
    init_std: float = 0.006
    situ_beta1: float = 0.0
    situ_beta2: float = 0.0


@dataclasses.dataclass
class GlobalTrunkConfig:
    """Global Latent patch trunk (`"loomformer"` default or `"standard"` baseline)."""

    type: Literal["loomformer", "standard"] = "loomformer"
    d_model: int = 768
    num_layers: int = 16
    num_heads: int = 12
    n_kv_heads: int | None = None
    use_resink: bool = False
    mlp_dim: int = 1664
    rope_base: float = 10000.0
    rope_mode: Literal["rope", "rirope"] = "rope"
    rope_scale: float = 1.0
    norm_eps: float = 1e-6
    dtype: str = "bf16"
    param_dtype: str = "fp32"
    use_remat: bool = True
    remat_global: bool | None = None
    attention_impl: str = "auto"
    loom: LoomHyperParams = dataclasses.field(default_factory=LoomHyperParams)

    def __post_init__(self) -> None:
        if self.remat_global is not None:
            self.use_remat = bool(self.remat_global)
        if self.n_kv_heads is not None:
            kv = int(self.n_kv_heads)
            if kv < 1 or kv > self.num_heads:
                raise ValueError(
                    f"n_kv_heads ({kv}) must be in [1, num_heads={self.num_heads}]"
                )
            if self.num_heads % kv != 0:
                raise ValueError(
                    f"num_heads ({self.num_heads}) must be divisible by n_kv_heads ({kv})"
                )
            self.n_kv_heads = kv

    @property
    def effective_n_kv_heads(self) -> int:
        """Resolved KV head count (defaults to `num_heads` for standard MHA)."""
        return self.num_heads if self.n_kv_heads is None else int(self.n_kv_heads)

    @property
    def effective_use_remat(self) -> bool:
        """Resolved activation checkpointing flag (`remat_global` overrides `use_remat` if set)."""
        if self.remat_global is not None:
            return bool(self.remat_global)
        return bool(self.use_remat)

    @property
    def head_dim(self) -> int:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        return self.d_model // self.num_heads


@dataclasses.dataclass
class BLTConfig:
    """Full Byte-Latent Transformer + LoomFormer configuration."""

    hash_embed: HashEmbedConfig = dataclasses.field(default_factory=HashEmbedConfig)
    local_codec: LocalCodecConfig = dataclasses.field(default_factory=LocalCodecConfig)
    global_trunk: GlobalTrunkConfig = dataclasses.field(default_factory=GlobalTrunkConfig)
    mtp_weights: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)
    dtype: str = "bf16"
    param_dtype: str = "fp32"
    remat_global: bool | None = None

    def __post_init__(self) -> None:
        if self.remat_global is not None:
            self.global_trunk.use_remat = bool(self.remat_global)
            self.global_trunk.remat_global = bool(self.remat_global)


@dataclasses.dataclass
class OptimConfig:
    """Muon + AdamW + WSD optimizer & schedule configuration."""

    muon_lr: float = 2.0e-3
    adamw_lr: float = 3.0e-4
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_weight_decay: float = 0.01
    adamw_b1: float = 0.9
    adamw_b2: float = 0.95
    adamw_eps: float = 1.0e-8
    adamw_weight_decay: float = 0.1
    grad_clip_norm: float = 1.0
    warmup_steps: int = 500
    stable_steps: int = 20000
    decay_steps: int = 4500
    min_lr_ratio: float = 0.1
    decay_type: Literal["cosine", "sqrt"] = "cosine"
    use_dynamic_loss_scale: bool = False
    loss_scale_init: float = 32768.0
    loss_scale_factor: float = 2.0
    loss_scale_period: int = 200
    loss_scale_min: float = 1.0
    loss_scale_max: float = 16777216.0


@dataclasses.dataclass
class TrainConfig:
    """Top-level experiment configuration loaded from `configs/*.yaml`."""

    name: str = "smoke_150m"
    mode: Literal["blt", "entropy"] = "blt"
    batch_size: int = 4
    grad_accum_steps: int = 1
    max_steps: int = 25000
    log_every: int = 10
    checkpoint_every: int = 500
    max_checkpoints_to_keep: int = 3
    checkpoint_dir: str = "checkpoints/smoke_150m"
    shard_dir: str | None = None
    seed: int = 42
    prompt_loss_weight: float = 1.0
    packer: StaticPackerConfig = dataclasses.field(default_factory=StaticPackerConfig)
    optim: OptimConfig = dataclasses.field(default_factory=OptimConfig)
    model: BLTConfig = dataclasses.field(default_factory=BLTConfig)
    entropy_model: EntropyModelConfig = dataclasses.field(default_factory=EntropyModelConfig)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if data is None:
        return cls()
    kwargs: dict[str, Any] = {}
    field_map = {f.name: f for f in dataclasses.fields(cls)}
    for key, val in data.items():
        if key not in field_map:
            raise ValueError(f"Unknown config field {key!r} for {cls.__name__}")
        field_obj = field_map[key]
        if key == "loom" and isinstance(val, dict):
            kwargs[key] = _merge_dataclass(LoomHyperParams, val)
        elif key == "hash_embed" and isinstance(val, dict):
            kwargs[key] = _merge_dataclass(HashEmbedConfig, val)
        elif key == "local_codec" and isinstance(val, dict):
            kwargs[key] = _merge_dataclass(LocalCodecConfig, val)
        elif key == "global_trunk" and isinstance(val, dict):
            kwargs[key] = _merge_dataclass(GlobalTrunkConfig, val)
        elif key == "packer" and isinstance(val, dict):
            kwargs[key] = _merge_dataclass(StaticPackerConfig, val)
        elif key == "optim" and isinstance(val, dict):
            kwargs[key] = _merge_dataclass(OptimConfig, val)
        elif key == "model" and isinstance(val, dict):
            kwargs[key] = _merge_dataclass(BLTConfig, val)
        elif key == "entropy_model" and isinstance(val, dict):
            kwargs[key] = _merge_dataclass(EntropyModelConfig, val)
        elif isinstance(val, list) and "tuple" in str(field_obj.type):
            kwargs[key] = tuple(val)
        else:
            kwargs[key] = val
    return cls(**kwargs)


def load_train_config(path: str | Path) -> TrainConfig:
    """Load a `TrainConfig` from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _merge_dataclass(TrainConfig, raw)
