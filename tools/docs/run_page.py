"""Run every example of one documentation page and print what each one printed, as a JSON list.

    python tools/docs/run_page.py docs/tutorials/first-tutorial.md

The blocks run in order in one namespace, as tests/test_docs.py runs them. A figure comment, such as
``<!-- figure: dag(ds.graph) -->``, is evaluated in the same namespace with the functions of figures.py,
and its result (HTML or Markdown) takes the comment's place on the page.

Text that repeats a result is checked against it, so that it cannot go out of date unnoticed. After a number,
``3.6<!-- = -100 * res.estimate -->`` fails the page if the value no longer rounds to 3.6. On a line of its
own, ``<!-- check: res.ci()[0] < truth -->`` fails it if that is no longer true. Both can use ``cf``.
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

import causal_finder as cf

PART = re.compile(
    r"^```python\n(?P<code>.*?)^```$"
    r"|^<!-- figure: (?P<figure>.*?) -->$"
    r"|(?P<number>-?\d[\d,]*(?:\.\d+)?)<!-- = (?P<value>.*?) -->"
    r"|^<!-- check: (?P<check>.*?) -->$",
    re.S | re.M,
)


def _rounded(value: float, like: str) -> str:
    """``value`` written with as many decimals as ``like``."""
    return f"{value:{',' if ',' in like else ''}.{len(like.partition('.')[2])}f}"


def run(path: Path) -> list[str | None]:
    """One entry per match of PART: printed text, a figure, or None if there is nothing to show."""
    namespace = {"__name__": f"docs_{path.stem}"}
    out: list[str | None] = []
    outdated = []
    text = path.read_text(encoding="utf-8")
    for i, part in enumerate(PART.finditer(text)):
        expression = part["figure"] or part["value"] or part["check"]
        if expression:
            line = text.count("\n", 0, part.start()) + 1
            code = compile(expression, f"{path.name}, line {line}", "eval")
            result = eval(code, {**vars(figures), "cf": cf, **namespace})
            if part["value"] and _rounded(result, part["number"]) != part["number"]:
                now = _rounded(result, part["number"])
                outdated.append(f"line {line}: the text says {part['number']}, the result is {now}")
            elif part["check"] and not result:
                outdated.append(f"line {line}: no longer true: {expression}")
            out.append(result if part["figure"] else None)
        elif part["code"].startswith("# template"):
            out.append(None)
        else:
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(compile(part["code"], f"{path.name}, example {i + 1}", "exec"), namespace)
            out.append(printed.getvalue().rstrip())
    if outdated:
        sys.exit("\n".join(["the text no longer matches the results; correct it around:", *outdated]))
    return out


if __name__ == "__main__":
    page = Path(sys.argv[1]).resolve()
    pd.set_option("display.width", 100, "display.max_columns", 20)
    warnings.simplefilter("ignore")
    os.chdir(tempfile.mkdtemp())  # files an example writes stay out of the repository
    results = run(page)
    json.dump(results, sys.stdout)
