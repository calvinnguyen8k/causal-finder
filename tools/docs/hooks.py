"""MkDocs hooks: run the examples and show their output, and publish files that live outside docs/.

- Every ``python`` example of a page runs when the site is built, and what it prints is shown below it, so
  the output on the site is always that of the current code. An example that fails, fails the build.
  Tutorials and getting-started pages show output openly; elsewhere it is folded.
  ``DOCS_OUTPUT=off mkdocs serve`` skips this while writing.
- The README of each package folder becomes a page under Components, and CHANGELOG.md a page under
  Resources, with their links pointing to the site.
"""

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

    return FILE_NAME.sub(r"[\1]", PART.sub(show, markdown))
