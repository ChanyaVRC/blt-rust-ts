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

    # Colab jax 0.11.x x flax auto-repair: verify `from flax import nnx`, upgrade flax/treescope
    # with `--no-deps --upgrade`, and purge stale `flax.*` entries from `sys.modules`.
    assert "from flax import nnx" in joined
    assert "except ImportError" in joined
    assert '"--upgrade"' in joined
    assert '"flax"' in joined
    assert '"treescope"' in joined
    assert "sys.modules" in joined
    assert 'startswith("flax.")' in joined
    assert "importlib.invalidate_caches()" in joined

    # Training + `--resume latest` continuity verification (+5 steps)
    assert "blt_rust_ts.train" in joined
    assert "--resume" in joined
    assert '"latest"' in joined
    assert "RESUME_EXTRA_STEPS = 5" in joined


def test_colab_launcher_flax_compat_repair_cell_never_touches_jax() -> None:
    """Verify the `except ImportError` flax repair block upgrades only flax & treescope."""
    data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    setup_cells = [
        "".join(c.get("source", []))
        for c in data["cells"]
        if c.get("cell_type") == "code" and "from flax import nnx" in "".join(c.get("source", []))
    ]
    assert len(setup_cells) == 1
    setup_src = setup_cells[0]
    tree = ast.parse(_strip_ipython_magics(setup_src))

    repair_handlers = [
        handler
        for node in ast.walk(tree)
        if isinstance(node, ast.Try)
        for handler in node.handlers
        if isinstance(handler.type, ast.Name) and handler.type.id == "ImportError"
    ]
    assert len(repair_handlers) == 1
    handler_src = ast.get_source_segment(setup_src, repair_handlers[0]) or ""
    assert "--no-deps" in handler_src
    assert "--upgrade" in handler_src
    assert "flax" in handler_src
    assert "treescope" in handler_src
    assert "sys.modules" in handler_src
    # Ensure the pip command inside the handler does not pass jax/jaxlib/libtpu as package args.
    pip_calls = [
        n
        for n in ast.walk(repair_handlers[0])
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "run"
    ]
    assert len(pip_calls) == 1
    pip_args = [
        elt.value
        for elt in ast.walk(pip_calls[0].args[0])
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
    ]
    assert "--no-deps" in pip_args
    assert "--upgrade" in pip_args
    assert "flax" in pip_args
    assert "treescope" in pip_args
    for forbidden in ("jax", "jaxlib", "libtpu", "libtpu-nightly"):
        assert forbidden not in pip_args


def test_readme_contains_open_in_colab_link() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    assert (
        "https://colab.research.google.com/github/ChanyaVRC/blt-rust-ts/blob/main/colab/launcher.ipynb"
        in readme
    )
