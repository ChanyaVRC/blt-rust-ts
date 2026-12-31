"""Unit tests for BLT-RustTS v2 1.0B corpus catalog and six-way zero-leak guards."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_v2_1b_corpus import (  # noqa: E402
    FORBIDDEN_TRAIN_REPOS,
    V2_CORPUS_CATALOG,
    build_sextuple_eval_leak_guards,
)


def test_v2_corpus_catalog_size_licenses_and_val_isolation() -> None:
    assert len(V2_CORPUS_CATALOG) >= 250, f"Expected >=250 repos, got {len(V2_CORPUS_CATALOG)}"
    names = [r.name for r in V2_CORPUS_CATALOG]
    assert len(names) == len(set(names)), "Duplicate repo names in V2_CORPUS_CATALOG"

    train_names = {r.name for r in V2_CORPUS_CATALOG if r.role.startswith("train")}
    val_names = {r.name for r in V2_CORPUS_CATALOG if r.role.startswith("val")}
    assert val_names == FORBIDDEN_TRAIN_REPOS
    assert not (train_names & val_names)
    assert {"serde", "tanstack-query"}.issubset(val_names)

    # Strictly permissive licenses only (no GPL/AGPL/BSL/SSPL/MPL)
    forbidden_lic = ("GPL", "AGPL", "LGPL", "BSL", "SSPL", "MPL")
    for r in V2_CORPUS_CATALOG:
        lic_u = r.license.upper()
        for bad in forbidden_lic:
            assert bad not in lic_u, f"Non-permissive license {r.license!r} on {r.name}"


def test_sextuple_eval_leak_guards_cover_all_six_sets() -> None:
    guards = build_sextuple_eval_leak_guards()
    expected_sets = {
        "existing_64",
        "hard_64",
        "hard_val_select_32",
        "idiomatic_val_32",
        "holdout_9",
        "longfile_64",
    }
    assert set(guards["sets_summary"].keys()) == expected_sets
    assert guards["sets_summary"]["longfile_64"] >= 64
    assert guards["sets_summary"]["existing_64"] >= 16
    assert guards["sets_summary"]["hard_64"] >= 16
    assert len(guards["symbols"]) >= 150
    assert len(guards["hashes"]) >= 100
