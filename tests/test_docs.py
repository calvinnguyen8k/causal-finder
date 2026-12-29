"""Every Python example in README.md, docs/ and the package's folder READMEs runs (marked "docs"; the CI
extras job runs them).

The blocks of one file run in order in one namespace, as a reader would run them. Each block also has
its own imports, so it can be copied on its own (a fast test checks this); a block may reuse data, such
as `ds`, made by an earlier block of the same file. Results are printed, so a block shows them when run
as a script and not only in a notebook. A block whose first
line starts with "# template" needs the reader's own data and is skipped. docs/design.md is the design
proposal, not user documentation, and is not run.
"""

import ast
import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    ROOT / "README.md",
    *sorted(p for p in (ROOT / "docs").glob("*.md") if p.name != "design.md"),
    *sorted(p for p in (ROOT / "docs").glob("*/*.md") if "```python\n" in p.read_text(encoding="utf-8")),
    *sorted((ROOT / "causal_finder").rglob("README.md")),
]
NEEDS_MLFLOW = {"scale.md", "causal_finder/tracking/README.md"}
BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)


def name(path: Path) -> str:
    """docs by path below docs/ (tutorials/futures.md); package READMEs by path (causal_finder/estimation/README.md)."""
    rel = path.relative_to(ROOT)
    return rel.relative_to("docs").as_posix() if rel.parts[0] == "docs" else rel.as_posix()


def blocks(path: Path) -> list[str]:
    return [b for b in BLOCK.findall(path.read_text(encoding="utf-8")) if not b.startswith("# template")]


def test_every_user_doc_has_a_runnable_example():
    assert [name(p) for p in FILES if not blocks(p)] == []


def test_every_subpackage_has_a_readme():
    packages = [p.parent for p in (ROOT / "causal_finder").glob("*/__init__.py")]
    assert [p.name for p in packages if not (p / "README.md").exists()] == []


def _imported(tree: ast.AST) -> set[str]:
    return {
        (a.asname or a.name).split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in n.names
    }


def _assigned(tree: ast.AST) -> set[str]:
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
    return out


@pytest.mark.parametrize("path", FILES, ids=[name(p) for p in FILES])
def test_every_example_imports_what_it_uses(path):
    """A name that some block of the file imports must be imported by every block that uses it, so a
    reader can copy any one example without hunting for the imports in earlier ones."""
    trees = [ast.parse(code) for code in blocks(path)]
    imported_anywhere = set().union(*map(_imported, trees))
    missing = {}
    for i, tree in enumerate(trees):
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        names = sorted((used & imported_anywhere) - _imported(tree) - _assigned(tree))
        if names:
            missing[f"example {i + 1}"] = names
    assert missing == {}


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
