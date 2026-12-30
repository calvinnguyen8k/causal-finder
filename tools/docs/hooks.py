"""MkDocs hooks: run the examples and show their output, and publish files that live outside docs/.

- Every ``python`` example of a page runs when the site is built, and what it prints is shown below it, so
  the output on the site is always that of the current code. An example that fails, fails the build.
  Tutorials and getting-started pages show output openly; elsewhere it is folded.
  ``DOCS_OUTPUT=off mkdocs serve`` skips this while writing.
- The README of each package folder becomes a page under Components, and CHANGELOG.md a page under
  Resources, with their links pointing to the site.
- Every public name of the package has to be on its Components page and in the API reference, or the build
  fails.
"""

import importlib
import inspect
import json
import os
import posixpath
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mkdocs.exceptions import PluginError
from mkdocs.structure.files import File

sys.path.insert(0, str(Path(__file__).parent))
from run_page import PART  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BLOB = "https://github.com/calvinnguyen8k/causal-finder/blob/main/"
LINK = re.compile(r"(?<=\]\()(?!https?://|#)([^)#\s]+)")
FILE_NAME = re.compile(r"\[(?:docs/)?(\w+)(?:/README)?\.md\](?=\()")  # a file name as link text: name the page
MARKER = re.compile(r"<!-- *(=|check:|figure:).*")
OPEN = ("getting-started/", "tutorials/", "index.md")
NOT_RUN = {"design.md", "resources/changelog.md"}  # a proposal and a history, not user documentation
MAX_LINES = 60

_results: dict[tuple[str, str], list] = {}  # kept between rebuilds of `mkdocs serve`


def _site_path(source: str) -> str | None:
    """Where a file of the repository is on the site, or None if it is only on GitHub."""
    parts = source.split("/")
    if parts[0] == "docs":
        return "/".join(parts[1:])
    if parts[0] == "causal_finder" and parts[-1] == "README.md":
        return f"components/{parts[1] if len(parts) == 3 else 'index'}.md"
    return "resources/changelog.md" if source == "CHANGELOG.md" else None


def _relink(text: str, source: str) -> str:
    here = posixpath.dirname(_site_path(source))

    def new(match: re.Match) -> str:
        target = posixpath.normpath(posixpath.join(posixpath.dirname(source), match[1]))
        page = _site_path(target)
        return posixpath.relpath(page, here) if page else BLOB + target

    return LINK.sub(new, text)


def on_files(files, config):
    for path in [*sorted((ROOT / "causal_finder").rglob("README.md")), ROOT / "CHANGELOG.md"]:
        source = path.relative_to(ROOT).as_posix()
        file = File.generated(config, _site_path(source), content=_relink(path.read_text(encoding="utf-8"), source))
        file.edit_uri = f"../{source}"
        files.append(file)

    if os.environ.get("DOCS_OUTPUT") != "off":
        pages = {}
        for file in files.documentation_pages():
            text = file.content_string
            if PART.search(text) and file.src_uri not in NOT_RUN and (file.src_uri, text) not in _results:
                pages[file.src_uri, text] = ROOT / "docs" / (file.edit_uri or file.src_uri)
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            _results.update(zip(pages, pool.map(_run, pages.values()), strict=True))
    return files


def _run(path: Path) -> list:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MLFLOW_DISABLE_TELEMETRY": "true"}
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools/docs/run_page.py"), str(path.resolve())],
        capture_output=True, text=True, encoding="utf-8", env=env,
    )
    if done.returncode:
        raise PluginError(f"an example in {path} failed:\n{done.stderr}")
    return json.loads(done.stdout)


def on_page_markdown(markdown, page, config, files):
    uri = page.file.src_uri
    results = iter(_results.get((uri, page.file.content_string), []))

    def show(match: re.Match) -> str:
        shown = next(results, None)
        if match["number"]:
            return match["number"]
        if match[0].startswith("<!--"):
            return shown or ""
        if not shown:
            return match[0]
        lines = shown.split("\n")
        if len(lines) > MAX_LINES:
            lines = [*lines[:MAX_LINES], f"... {len(lines) - MAX_LINES} more lines"]
        marker = "???+" if uri.startswith(OPEN) else "???"
        block = "\n".join(f"    {line}".rstrip() for line in ["``` {.text .no-copy}", *lines, "```"])
        return f'{match[0]}\n\n{marker} output "Output"\n\n{block}\n'

    left = MARKER.search(PART.sub("", markdown))
    if left:
        raise PluginError(f"{uri}: '{left[0]}' is not read. See tools/docs/run_page.py for where it has to stand.")
    return FILE_NAME.sub(r"[\1]", PART.sub(show, markdown))


def on_post_build(config):
    """Fail if a public name is missing from its Components page or from the API reference."""
    missing = []
    for init in sorted((ROOT / "causal_finder").glob("*/__init__.py")):
        name = init.parent.name
        readme = init.with_name("README.md").read_text(encoding="utf-8")
        page = Path(config.site_dir, "api", name, "index.html")
        api = page.read_text(encoding="utf-8") if page.exists() else ""
        for path in _public(importlib.import_module(f"causal_finder.{name}")):
            public = path.rpartition(".")[2]
            if not re.search(rf"\b{public}\b", readme):
                missing.append(f"{path}: say what it does in causal_finder/{name}/README.md")
            # a function in a module of the same name, such as experiments.power, has its own ":::" block
            if not re.search(rf'<h\d id="{path}(\.{public})?"', api):
                missing.append(f"{path}: not in docs/api/{name}.md (does it have a docstring?)")
    if missing:
        raise PluginError("\n".join(["public names that are not on the site:", *missing]))


def _public(module) -> list[str]:
    """The names in ``__all__``, and those of the public modules among them, such as ``simulate.worlds``."""
    out = []
    for name in getattr(module, "__all__", []):
        value = getattr(module, name)
        out += _public(value) if inspect.ismodule(value) else [f"{module.__name__}.{name}"]
    return out
