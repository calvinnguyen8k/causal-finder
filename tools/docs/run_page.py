"""Run every example of one documentation page and print what each one printed, as a JSON list.

    python tools/docs/run_page.py docs/tutorials/first-tutorial.md

The blocks run in order in one namespace, as tests/test_docs.py runs them. A figure comment, such as
``<!-- figure: dag(ds.graph) -->``, is evaluated in the same namespace with the functions of figures.py,
and its result (HTML or Markdown) takes the comment's place on the page.
"""

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

import figures
import pandas as pd

PART = re.compile(r"^```python\n(?P<code>.*?)^```$|^<!-- figure: (?P<figure>.*?) -->$", re.S | re.M)


def run(path: Path) -> list[str | None]:
    """One entry per match of PART: printed text, a figure, or None for a template that is not run."""
    namespace = {"__name__": f"docs_{path.stem}"}
    out: list[str | None] = []
    for i, part in enumerate(PART.finditer(path.read_text(encoding="utf-8"))):
        if part["figure"]:
            out.append(eval(part["figure"], {**vars(figures), **namespace}))
        elif part["code"].startswith("# template"):
            out.append(None)
        else:
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(compile(part["code"], f"{path.name}, example {i + 1}", "exec"), namespace)
            out.append(printed.getvalue().rstrip())
    return out


if __name__ == "__main__":
    page = Path(sys.argv[1]).resolve()
    pd.set_option("display.width", 100, "display.max_columns", 20)
    warnings.simplefilter("ignore")
    os.chdir(tempfile.mkdtemp())  # files an example writes stay out of the repository
    results = run(page)
    json.dump(results, sys.stdout)
