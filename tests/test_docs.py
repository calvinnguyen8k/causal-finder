"""Every Python example in README.md and docs/*.md runs (marked "docs"; the CI extras job runs them).

The blocks of one file run in order in one namespace, as a reader would run them. A block whose first
line starts with "# template" needs the reader's own data and is skipped. docs/design.md is the design
proposal, not user documentation, and is not run.
"""

import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "README.md", *sorted(p for p in (ROOT / "docs").glob("*.md") if p.name != "design.md")]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)


def blocks(path: Path) -> list[str]:
    return [b for b in BLOCK.findall(path.read_text(encoding="utf-8")) if not b.startswith("# template")]


def test_every_user_doc_has_a_runnable_example():
    assert [p.name for p in FILES if not blocks(p)] == []


@pytest.mark.docs
@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_examples_run(path, tmp_path, monkeypatch):
    if path.name == "scale.md":
        pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)  # files an example writes (an MLflow store) stay out of the repository
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    namespace = {"__name__": f"docs_{path.stem}"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, code in enumerate(blocks(path)):
            exec(compile(code, f"{path.name} example {i + 1}", "exec"), namespace)
