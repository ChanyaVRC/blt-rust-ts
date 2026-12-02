"""Validation tests for `colab/launcher.ipynb` and README Colab Quickstart."""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "colab" / "launcher.ipynb"
README_PATH = REPO_ROOT / "README.md"


def _strip_ipython_magics(src: str) -> str:
    """Replace IPython line magics / shell escapes with `pass` for AST checking."""
    cleaned_lines: list[str] = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            indent = line[: len(line) - len(stripped)]
            cleaned_lines.append(f"{indent}pass")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def test_colab_launcher_valid_nbformat_and_python_syntax() -> None:
    data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert data["nbformat_minor"] >= 0
    assert data["metadata"].get("accelerator") == "TPU"

    code_cells = [c for c in data["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 6

    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        assert src.strip(), f"Code cell {idx} is empty"
        parsed = ast.parse(_strip_ipython_magics(src), filename=f"launcher.ipynb#cell-{idx}")
        assert parsed is not None


def test_colab_launcher_modes_libtpu_safety_and_resume_verify() -> None:
    data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    joined = "\n".join("".join(c.get("source", [])) for c in data["cells"])

    # Repo URL & branch
    assert 'REPO_URL = "https://github.com/ChanyaVRC/blt-rust-ts.git"' in joined
    assert 'BRANCH = "main"' in joined

    # Colab Form (@param) defaults for Mode A (Zero-Setup Smoke)
    assert "#@param" in joined
    assert "USE_GCS = False" in joined
    assert "SYNTHETIC_DATA = True" in joined
    assert 'CONFIG = "configs/smoke_150m.yaml"' in joined
    assert "MAX_STEPS = 20" in joined
    assert 'CKPT_DIR = "/content/blt-ckpt"' in joined

    # Mode B (GCS auth & bucket)
    assert 'GCS_BUCKET = "gs://<your-bucket>"' in joined
    assert "authenticate_user()" in joined

    # libtpu protection: inspect jax.devices() first and install --no-deps -e .
    assert "jax.devices()" in joined
    assert "--no-deps" in joined
    assert "libtpu" in joined
    assert "memory_stats" in joined

    # Training + `--resume latest` continuity verification (+5 steps)
    assert "blt_rust_ts.train" in joined
    assert "--resume" in joined
    assert '"latest"' in joined
    assert "RESUME_EXTRA_STEPS = 5" in joined


def test_readme_contains_open_in_colab_link() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    assert (
        "https://colab.research.google.com/github/ChanyaVRC/blt-rust-ts/blob/main/colab/launcher.ipynb"
        in readme
    )
