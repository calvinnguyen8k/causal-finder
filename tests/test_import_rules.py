"""Module dependency rules from docs/design.md Section 5."""

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "causal_finder"

ALLOWED = {
    "core": {"core"},
    "simulate": {"core", "simulate"},
    "evaluate": {"core", "evaluate"},
    "discovery": {"core", "discovery"},
    "estimation": {"core", "estimation", "validate"},
    "validate": {"core", "validate"},
    "experiments": {"core", "estimation", "validate", "experiments"},
    "counterfactual": {"core", "simulate", "estimation", "validate", "counterfactual"},
    "futures": {"core", "simulate", "estimation", "validate", "futures"},
    "agents": {"core", "simulate", "estimation", "validate", "agents"},
    "tracking": {"core", "tracking"},
}
CORE_DEPS = {"numpy", "scipy", "pandas", "sklearn"}


def _internal_imports(path: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.relative_to(PKG).parts
    internal, external = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = list(rel[:-1])[: len(rel) - node.level] if node.level > 1 else list(rel[:-1])
                parts = base + (node.module.split(".") if node.module else [])
                if parts:
                    internal.add(parts[0])
            elif node.module:
                top = node.module.split(".")[0]
                (internal if top == "causal_finder" else external).add(
                    node.module.split(".")[1] if top == "causal_finder" else top
                )
        elif isinstance(node, ast.Import):
            for a in node.names:
                external.add(a.name.split(".")[0])
    return internal, external


def test_subpackages_only_import_what_they_may():
    bad = []
    for path in PKG.rglob("*.py"):
        rel = path.relative_to(PKG).parts
        if len(rel) < 2:
            continue
        sub = rel[0]
        internal, _ = _internal_imports(path)
        allowed = ALLOWED.get(sub)
        if allowed is not None:
            extra = internal - allowed - {"_version"}
            if extra:
                bad.append(f"{'/'.join(rel)} imports {sorted(extra)}")
    assert not bad, "\n".join(bad)


def test_no_optional_dependency_imported_at_module_level():
    stdlib_ok = {
        "__future__",
        "abc",
        "ast",
        "collections",
        "dataclasses",
        "enum",
        "itertools",
        "json",
        "math",
        "platform",
        "re",
        "time",
        "typing",
        "warnings",
        "functools",
        "contextlib",
        "contextvars",
        "copy",
        "uuid",
        "pathlib",
        "inspect",
        "html",
    }
    bad = []
    for path in PKG.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:  # top level only; lazy imports inside functions are fine
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                names = [node.module.split(".")[0]]
            for n in names:
                if n not in CORE_DEPS | stdlib_ok | {"causal_finder"}:
                    bad.append(f"{path.relative_to(PKG)}: {n}")
    assert not bad, f"optional or unexpected top-level imports: {bad}"
