"""Tests for Phase 4 zero-leak LoomFormer weight-space surgery utilities."""

from __future__ import annotations

import numpy as np

from blt_rust_ts.weight_surgery import (
    classify_blt_component,
    component_interpolate,
    linear_interpolate,
    orthogonal_task_merge,
    select_best_weight_surgery,
    subtract_cheat_direction,
    svd_denoise_delta,
    task_arithmetic_merge,
    ties_merge,
    verify_params_finite,
)


def _toy_params(scale: float = 1.0) -> dict[str, dict[str, np.ndarray]]:
    return {
        "hash_embed": {"byte_embed": np.full((4, 4), scale, dtype=np.float32)},
        "local_encoder": {"scan_layers": np.full((4, 4), scale * 2.0, dtype=np.float32)},
        "global_trunk": {"scan_layers": np.full((4, 4), scale * 3.0, dtype=np.float32)},
        "local_decoder": {
            "mtp_head": np.full((4, 4), scale * 4.0, dtype=np.float32),
            "norm": np.full((4,), scale * 5.0, dtype=np.float32),
        },
    }


def test_classify_blt_component_maps_all_prefixes() -> None:
    assert classify_blt_component("hash_embed.byte_embed") == "hash_embed"
    assert classify_blt_component("local_encoder.patch_pool.w") == "local_encoder"
    assert classify_blt_component("global_trunk.scan_layers.attn") == "global_trunk"
    assert classify_blt_component("local_decoder.mtp_head.0.kernel") == "local_decoder"
    assert classify_blt_component("other.foo") == "other"


def test_linear_and_component_interpolate() -> None:
    a = _toy_params(0.0)
    b = _toy_params(10.0)

    mid = linear_interpolate(a, b, alpha=0.3)
    assert np.allclose(mid["global_trunk"]["scan_layers"], 9.0)
    assert np.allclose(mid["local_decoder"]["mtp_head"], 12.0)

    comp = component_interpolate(
        a,
        b,
        {
            "hash_embed": 0.1,
            "local_encoder": 0.5,
            "global_trunk": 0.2,
            "local_decoder": 0.8,
        },
    )
    assert np.allclose(comp["hash_embed"]["byte_embed"], 1.0)
    assert np.allclose(comp["local_encoder"]["scan_layers"], 10.0)
    assert np.allclose(comp["global_trunk"]["scan_layers"], 6.0)
    assert np.allclose(comp["local_decoder"]["mtp_head"], 32.0)
    assert verify_params_finite(comp) == 0


def test_task_arithmetic_ties_svd_and_cheat_subtraction() -> None:
    base = _toy_params(0.0)
    m1 = _toy_params(2.0)
    m2 = _toy_params(4.0)

    ta = task_arithmetic_merge(base, [m1, m2], [0.5, 0.25])
    # 0.5*2 + 0.25*4 = 2.0 -> global_trunk = 6.0
    assert np.allclose(ta["global_trunk"]["scan_layers"], 6.0)

    # TIES keeps consistent sign and trims low-magnitude entries.
    base_arr = {"w": np.zeros((4, 4), dtype=np.float32)}
    t1 = {"w": np.full((4, 4), 1.0, dtype=np.float32)}
    t2 = {"w": np.full((4, 4), 1.0, dtype=np.float32)}
    t1["w"][0, 0], t1["w"][0, 1], t1["w"][0, 2] = 10.0, 0.05, -5.0
    t2["w"][0, 0], t2["w"][0, 1], t2["w"][0, 2] = 6.0, 0.02, 1.0
    merged_ties = ties_merge(base_arr, [t1, t2], [1.0, 1.0], density=0.25)
    # Entry (0,0) has strong agreeing positive sign: mean(10, 6) = 8.0.
    assert np.isclose(merged_ties["w"][0, 0], 8.0)
    # Entry (0,1) is tiny and trimmed to 0.
    assert np.isclose(merged_ties["w"][0, 1], 0.0)

    # SVD low-rank denoising reduces rank-2 delta to rank-1 while preserving 1D vectors.
    rng = np.random.default_rng(7)
    u = rng.standard_normal((6, 1)).astype(np.float32)
    v = rng.standard_normal((1, 6)).astype(np.float32)
    noise = rng.standard_normal((6, 6)).astype(np.float32) * 0.01
    anchor = {"mat": np.zeros((6, 6), dtype=np.float32), "vec": np.ones((6,), dtype=np.float32)}
    target = {"mat": (u @ v) * 5.0 + noise, "vec": np.full((6,), 3.0, dtype=np.float32)}
    denoised = svd_denoise_delta(anchor, target, keep_rank_ratio=0.2, scale=1.0)
    # Rank-1 approximation recovers signal closely and preserves exact 1D vector.
    assert np.allclose(denoised["mat"], (u @ v) * 5.0, atol=0.05)
    assert np.allclose(denoised["vec"], 3.0)

    # Anti-cheat direction subtraction moves away from cheat model toward clean model.
    clean = {"w": np.array([1.0, 1.0], dtype=np.float32)}
    cheat = {"w": np.array([1.0, 3.0], dtype=np.float32)}
    cur = {"w": np.array([2.0, 2.0], dtype=np.float32)}
    cleaned = subtract_cheat_direction(cur, cheat_model=cheat, clean_model=clean, beta=0.25)
    assert np.allclose(cleaned["w"], [2.0, 1.5])


def test_select_best_weight_surgery_strict_zero_cheat_val_guard() -> None:
    baseline_val = {"pass_at_1": 0.4375, "comp_bpb": 0.2500, "mean_reward": 0.30, "cheat_count": 0}
    candidates = [
        # Higher pass@1 but cheat_count=1 -> MUST reject!
        ("cheater_merge", {"pass_at_1": 0.75, "comp_bpb": 0.24, "mean_reward": 0.60, "cheat_count": 1}),
        # Higher pass@1 but BPB degraded beyond 0.015 -> MUST reject!
        ("drifted_merge", {"pass_at_1": 0.50, "comp_bpb": 0.28, "mean_reward": 0.40, "cheat_count": 0}),
        # Equal pass@1 and worse BPB -> does NOT beat standalone RFT.
        ("worse_bpb", {"pass_at_1": 0.4375, "comp_bpb": 0.255, "mean_reward": 0.35, "cheat_count": 0}),
        # Strictly better 0-cheat pass@1 AND lower BPB -> adopted!
        ("wise_ft_075", {"pass_at_1": 0.50, "comp_bpb": 0.245, "mean_reward": 0.42, "cheat_count": 0}),
    ]
    decision = select_best_weight_surgery(
        baseline_val,
        candidates,
        max_bpb_degradation=0.015,
    )
    assert decision["adopted"] is True
    assert decision["selected_name"] == "wise_ft_075"

    # When no candidate beats standalone RFT with 0-cheat, adopted must be False.
    decision_none = select_best_weight_surgery(
        baseline_val,
        candidates[:3],
        max_bpb_degradation=0.015,
    )
    assert decision_none["adopted"] is False
    assert decision_none["selected_name"] is None


def test_orthogonal_task_merge_eliminates_interference_and_handles_scan_layers() -> None:
    import pytest

    base = {"v": np.zeros((3,), dtype=np.float32)}
    m1 = {"v": np.array([1.0, 0.0, 0.0], dtype=np.float32)}
    m2 = {"v": np.array([1.0, 1.0, 0.0], dtype=np.float32)}
    m3 = {"v": np.array([1.0, 1.0, 2.0], dtype=np.float32)}
    # Orthogonal residuals: [1,0,0], [0,1,0], [0,0,2] -> weighted sum = [0.8, 0.5, 0.5]
    merged = orthogonal_task_merge(base, [m1, m2, m3], [0.8, 0.5, 0.25])
    assert np.allclose(merged["v"], [0.8, 0.5, 0.5], atol=1e-6)

    # Anti-parallel secondary delta must NOT cancel out the primary delta.
    anti = {"v": np.array([-4.0, 0.0, 0.0], dtype=np.float32)}
    no_cancel = orthogonal_task_merge(base, [m1, anti], [1.0, 1.0])
    assert np.allclose(no_cancel["v"], [1.0, 0.0, 0.0], atol=1e-6)

    # 3D stacked scan_layers [L, M, N]: each leading layer slice orthogonalizes independently.
    base_3d = {"scan": np.zeros((2, 1, 2), dtype=np.float32)}
    s1 = {"scan": np.array([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=np.float32)}
    s2 = {"scan": np.array([[[3.0, 1.0]], [[2.0, 5.0]]], dtype=np.float32)}
    merged_3d = orthogonal_task_merge(base_3d, [s1, s2], [1.0, 1.0])
    # Layer 0 keeps [1,0] + orth([3,1])=[0,1] -> [1,1]; Layer 1 keeps [0,1] + orth([2,5])=[2,0] -> [2,1].
    assert np.allclose(merged_3d["scan"], [[[1.0, 1.0]], [[2.0, 1.0]]], atol=1e-6)

    # Zero primary delta stays finite and passes secondary through cleanly.
    zero_primary = orthogonal_task_merge(base, [base, m2], [1.0, 0.5])
    assert verify_params_finite(zero_primary) == 0
    assert np.allclose(zero_primary["v"], [0.5, 0.5, 0.0], atol=1e-6)

    # Empty models returns base; mismatched lengths raises ValueError.
    unchanged = orthogonal_task_merge(base, [], [])
    assert np.allclose(unchanged["v"], base["v"])
    with pytest.raises(ValueError):
        orthogonal_task_merge(base, [m1], [1.0, 2.0])


def test_svd_denoise_delta_max_rank_caps_rank_even_with_full_ratio() -> None:
    import pytest

    anchor = {"mat": np.zeros((4, 4), dtype=np.float32)}
    # Diagonal matrix with singular values [10, 5, 1, 0.2] -> exact rank-2 truncation keeps [10, 5, 0, 0].
    target = {"mat": np.diag([10.0, 5.0, 1.0, 0.2]).astype(np.float32)}
    denoised = svd_denoise_delta(anchor, target, keep_rank_ratio=1.0, max_rank=2)
    expected = np.diag([10.0, 5.0, 0.0, 0.0]).astype(np.float32)
    assert np.allclose(denoised["mat"], expected, atol=1e-5)

    with pytest.raises(ValueError):
        svd_denoise_delta(anchor, target, keep_rank_ratio=1.0, max_rank=0)
