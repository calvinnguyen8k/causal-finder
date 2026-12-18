"""Every Python example in README.md, docs/*.md and the package's folder READMEs runs (marked "docs"; the CI
extras job runs them).

The blocks of one file run in order in one namespace, as a reader would run them. A block whose first
line starts with "# template" needs the reader's own data and is skipped. docs/design.md is the design
proposal, not user documentation, and is not run.
"""

import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    ROOT / "README.md",
    *sorted(p for p in (ROOT / "docs").glob("*.md") if p.name != "design.md"),
    *sorted((ROOT / "causal_finder").rglob("README.md")),
]
NEEDS_MLFLOW = {"scale.md", "causal_finder/tracking/README.md"}
BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)


def name(path: Path) -> str:
    """docs by file name (estimation.md); package READMEs by path (causal_finder/estimation/README.md)."""
    rel = path.relative_to(ROOT)
    return rel.as_posix() if rel.parts[0] == "causal_finder" else path.name


def blocks(path: Path) -> list[str]:
    return [b for b in BLOCK.findall(path.read_text(encoding="utf-8")) if not b.startswith("# template")]


def test_every_user_doc_has_a_runnable_example():
    assert [name(p) for p in FILES if not blocks(p)] == []


def test_every_subpackage_has_a_readme():
    packages = [p.parent for p in (ROOT / "causal_finder").glob("*/__init__.py")]
    assert [p.name for p in packages if not (p / "README.md").exists()] == []


@pytest.mark.docs
@pytest.mark.parametrize("path", FILES, ids=[name(p) for p in FILES])
def test_examples_run(path, tmp_path, monkeypatch):
    if name(path) in NEEDS_MLFLOW:
        pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)  # files an example writes (an MLflow store) stay out of the repository
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    namespace = {"__name__": f"docs_{name(path).replace('/', '_').removesuffix('.md')}"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, code in enumerate(blocks(path)):
            exec(compile(code, f"{name(path)} example {i + 1}", "exec"), namespace)
