"""CPU unit tests for Phase 3 500M WSD Decay, Hunk Mid-training config, and RLVR remat/non-finite checks."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from blt_rust_ts.generate import BatchedByteGenerator
from blt_rust_ts.model.blt import BLTModel, count_parameters_eval_shape
from blt_rust_ts.model.config import (
    BLTConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
    OptimConfig,
    StaticPackerConfig,
    TrainConfig,
    load_train_config,
)
from blt_rust_ts.optim import build_optimizer, create_wsd_schedule
from blt_rust_ts.repair.protocol import RepairTask
from blt_rust_ts.rlvr import RLVRConfig, run_rlvr_training
from blt_rust_ts.train import run_training

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_phase3_500m_configs_match_exact_param_budget_and_schedules() -> None:
    """Both `decay_500m.yaml` and `hunk_mid_500m.yaml` must match 505,435,936 params and remat_global=True."""
    decay_cfg = load_train_config(REPO_ROOT / "configs" / "decay_500m.yaml")
    assert decay_cfg.model.remat_global is True
    assert decay_cfg.model.global_trunk.effective_use_remat is True
    assert decay_cfg.packer.seq_len == 4096
    assert decay_cfg.packer.max_patches == 1024
    assert decay_cfg.max_steps == 48_000
    assert decay_cfg.optim.warmup_steps + decay_cfg.optim.stable_steps == 45_110
    assert decay_cfg.optim.decay_steps == 2_890
    assert count_parameters_eval_shape(decay_cfg)["total"] == 505_435_936

    # Smooth LR continuity at step 45,110 and cooldown to min_lr_ratio at 48,000.
    muon_sched = create_wsd_schedule(
        decay_cfg.optim.muon_lr,
        warmup_steps=decay_cfg.optim.warmup_steps,
        stable_steps=decay_cfg.optim.stable_steps,
        decay_steps=decay_cfg.optim.decay_steps,
        min_lr_ratio=decay_cfg.optim.min_lr_ratio,
        decay_type=decay_cfg.optim.decay_type,
    )
    np.testing.assert_allclose(float(muon_sched(45_109)), decay_cfg.optim.muon_lr, rtol=1e-6)
    np.testing.assert_allclose(float(muon_sched(45_110)), decay_cfg.optim.muon_lr, rtol=1e-6)
    assert float(muon_sched(46_555)) < decay_cfg.optim.muon_lr
    np.testing.assert_allclose(
        float(muon_sched(48_000)),
        decay_cfg.optim.muon_lr * decay_cfg.optim.min_lr_ratio,
        rtol=1e-6,
    )

    hunk_cfg = load_train_config(REPO_ROOT / "configs" / "hunk_mid_500m.yaml")
    assert hunk_cfg.model.remat_global is True
    assert hunk_cfg.model.global_trunk.effective_use_remat is True
    assert hunk_cfg.packer.seq_len == 1024
    assert hunk_cfg.packer.max_patches == 256
    assert hunk_cfg.prompt_loss_weight == 0.05
    assert count_parameters_eval_shape(hunk_cfg)["total"] == 505_435_936


def test_orbax_stable_to_wsd_decay_resume_preserves_opt_state_and_decays_lr(tmp_path: Path) -> None:
    """Resuming an Orbax Stable checkpoint with a Decay WSD config smoothly decays LR with non_finite=0."""
    ckpt_dir = str(tmp_path / "ckpt_decay")

    def _cfg(max_steps: int, stable_steps: int, decay_steps: int) -> TrainConfig:
        return TrainConfig(
            name="mini_wsd_decay",
            mode="blt",
            batch_size=2,
            grad_accum_steps=1,
            max_steps=max_steps,
            log_every=1,
            checkpoint_every=2,
            max_checkpoints_to_keep=2,
            checkpoint_dir=ckpt_dir,
            seed=11,
            packer=StaticPackerConfig(seq_len=64, max_patches=24, max_patch_len=16),
            optim=OptimConfig(
                muon_lr=1.5e-3,
                adamw_lr=3.0e-4,
                warmup_steps=1,
                stable_steps=stable_steps,
                decay_steps=decay_steps,
                min_lr_ratio=0.05,
                decay_type="sqrt",
            ),
            model=BLTConfig(
                dtype="fp32",
                param_dtype="fp32",
                remat_global=True,
                hash_embed=HashEmbedConfig(d_local=32, num_buckets=128, hash_dim=4, dtype="fp32"),
                local_codec=LocalCodecConfig(
                    d_local=32,
                    d_global=48,
                    encoder_layers=1,
                    decoder_layers=1,
                    num_heads=4,
                    mlp_dim=64,
                    window_size=32,
                    max_patch_len=16,
                    mtp_horizon=2,
                    dtype="fp32",
                    use_remat=True,
                ),
                global_trunk=GlobalTrunkConfig(
                    type="loomformer",
                    d_model=48,
                    num_layers=2,
                    num_heads=4,
                    mlp_dim=64,
                    dtype="fp32",
                    use_remat=True,
                    remat_global=True,
                    loom=LoomHyperParams(d_k=8, d_r=16, rope_dim=4, ffn_m_dim=32, last_ffn_x_dim=64),
                ),
                mtp_weights=(1.0, 0.5),
            ),
        )

    # Leg 1: Stable plateau up to step 3 (warmup=1, stable=100)
    res_stable = run_training(
        _cfg(max_steps=100, stable_steps=90, decay_steps=10),
        resume="none",
        synthetic_data=True,
        session_steps=3,
        enable_async_checkpointing=False,
    )
    assert res_stable["step"] == 3
    assert res_stable["non_finite_steps"] == 0
    np.testing.assert_allclose(res_stable["history"][-1]["lr_muon"], 1.5e-3, rtol=1e-6)

    # Leg 2: WSD Decay config (warmup=1 + stable=2 == 3, decay_steps=3 -> max_steps=6)
    res_decay = run_training(
        _cfg(max_steps=6, stable_steps=2, decay_steps=3),
        resume="latest",
        synthetic_data=True,
        enable_async_checkpointing=False,
    )
    assert res_decay["start_step"] == 3
    assert res_decay["step"] == 6
    assert res_decay["non_finite_steps"] == 0
    lrs = [h["lr_muon"] for h in res_decay["history"]]
    np.testing.assert_allclose(lrs[0], 1.5e-3, rtol=1e-6)
    assert lrs[1] < lrs[0]
    assert lrs[2] < lrs[1]


def test_500m_remat_global_inference_clear_and_rlvr_non_finite_tracking() -> None:
    """`BatchedByteGenerator` disables `remat_global` on `infer_cfg`, and RLVR tracks `non_finite_steps`."""
    tiny_model_cfg = BLTConfig(
        dtype="fp32",
        param_dtype="fp32",
        remat_global=True,
        hash_embed=HashEmbedConfig(d_local=32, ngram_sizes=(3, 4), num_buckets=128, hash_dim=8, dtype="fp32"),
        local_codec=LocalCodecConfig(
            d_local=32,
            d_global=48,
            encoder_layers=1,
            decoder_layers=1,
            num_heads=4,
            mlp_dim=64,
            window_size=32,
            max_patch_len=8,
            mtp_horizon=2,
            dtype="fp32",
            use_remat=True,
        ),
        global_trunk=GlobalTrunkConfig(
            type="loomformer",
            d_model=48,
            num_layers=2,
            num_heads=4,
            mlp_dim=64,
            dtype="fp32",
            use_remat=True,
            remat_global=True,
            loom=LoomHyperParams(d_k=8, d_r=16, rope_dim=4, ffn_m_dim=32, last_ffn_x_dim=64),
        ),
        mtp_weights=(1.0, 0.5),
    )
    gen = BatchedByteGenerator(tiny_model_cfg, batch_size=2, seq_len=128, max_patches=32)
    assert gen.model_cfg.remat_global is False
    assert gen.model_cfg.global_trunk.effective_use_remat is False
    # Original config stays untouched (remat_global=True for training).
    assert tiny_model_cfg.global_trunk.effective_use_remat is True

    # Optimizer builds cleanly on remat_global=True model
    model = BLTModel(tiny_model_cfg, rngs=nnx.Rngs(0))
    _, params_state, _ = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)
    tx, _ = build_optimizer(params_pure, OptimConfig())
    assert tx is not None

    task = RepairTask(
        task_id="rs_phase3_unit",
        split="train",
        language="rust",
        cluster_id="c_rs",
        file_path="src/a.rs",
        bug_category="missing_mut",
        buggy_code="pub fn inc(n: i32) -> i32 {\n    let x = n;\n    x += 1;\n    x\n}\n",
        fixed_code="pub fn inc(n: i32) -> i32 {\n    let mut x = n;\n    x += 1;\n    x\n}\n",
        compiler_diag="src/a.rs:3:5: error: [E0384] cannot assign\n",
        required_declarations=("pub fn inc(",),
    )
    rlvr_cfg = RLVRConfig(
        num_steps=1,
        prompts_per_step=1,
        group_size=2,
        ppo_epochs=1,
        micro_batch_size=2,
        seq_len=128,
        max_patches=32,
        max_new_bytes=8,
        verify_workers=1,
        run_tests=False,
        repair_format="hunk",
        seed=5,
    )
    res = run_rlvr_training(TrainConfig(model=tiny_model_cfg), rlvr_cfg, params_pure, [task])
    assert res["non_finite_steps"] == 0
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(res["params"]))


def test_phase2_runner_parser_accepts_model_label_500m() -> None:
    import phase2_repair_rlvr_runner as runner

    parser = runner.build_parser()
    args = parser.parse_args(
        [
            "mid-stage",
            "--config",
            "configs/hunk_mid_500m.yaml",
            "--model-label",
            "500M",
            "--repair-format",
            "hunk",
            "--entropy-weights",
            "gs://b/e.npz",
            "--raw-shards-dir",
            "gs://b/raw",
            "--ent-shards-dir",
            "gs://b/ent",
            "--eval-jsonl",
            "gs://b/eval.jsonl",
            "--base-weights",
            "gs://b/base.npz",
            "--export-mid-npz",
            "gs://b/mid.npz",
        ]
    )
    assert args.model_label == "500M"
    assert args.repair_format == "hunk"
