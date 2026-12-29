"""Figures for the documentation pages: a causal graph, estimates with intervals, and lines over time.

They are HTML, inline SVG or Mermaid rather than images, so they follow the site's light or dark theme.
"""

from html import escape


def dag(graph, highlight=()) -> str:
    """A graph as a Mermaid diagram; the nodes in ``highlight`` stand out."""
    ids = {name: f"n{i}" for i, name in enumerate(graph.nodes)}
    lines = ["```mermaid", "graph LR"]
    lines += [f'  {ids[name]}(["{name}"])' for name in graph.nodes]
    for e in graph.edges:
        u, v = (e.v, e.u) if (e.mark_u, e.mark_v) == (">", "-") else (e.u, e.v)
        lines.append(f"  {ids[u]} {'---' if (e.mark_u, e.mark_v) == ('-', '-') else '-->'} {ids[v]}")
    if highlight:
        lines.append("  classDef focus stroke:#f47230,stroke-width:3px")
        lines.append(f"  class {','.join(ids[name] for name in highlight)} focus")
    return "\n".join([*lines, "```"])


def _ticks(low: float, high: float) -> list[float]:
    span = high - low
    step = next(s * 10.0**e for e in range(-6, 9) for s in (1, 2, 5) if span / (s * 10.0**e) <= 6)
    first = int(low // step) + (low % step > 1e-9 * step)
    return [k * step for k in range(first, int((high + 1e-9 * step) // step) + 1)]


def intervals(rows, title: str, scale: float = 100, unit: str = "points") -> str:
    """Estimates with their intervals, one per row, and the truth where it is known.

    ``rows`` holds (label, estimate, low, high, truth or None); low and high may be None (no interval).
    """
    rows = [(label, *(None if v is None else float(v) * scale for v in values)) for label, *values in rows]
    seen = [v for _, *values in rows for v in values if v is not None] + [0.0]
    pad = 0.06 * (max(seen) - min(seen))
    low, high = min(seen) - pad, max(seen) + pad

    def at(v: float) -> str:
        return f"{100 * (v - low) / (high - low):.2f}%"

    body = []
    for label, est, lo, hi, truth in rows:
        text = f"{est:+.1f}" + ("" if lo is None else f" ({lo:+.1f} to {hi:+.1f})")
        known = "" if truth is None else f", truth {truth:+.1f}"
        marks = f'<i class="cf-zero" style="left:{at(0)}"></i>'
        if lo is not None:
            marks += f'<i class="cf-bar" style="left:{at(lo)};width:{100 * (hi - lo) / (high - low):.2f}%"></i>'
        marks += f'<i class="cf-dot" style="left:{at(est)}"></i>'
        if truth is not None:
            marks += f'<i class="cf-truth" style="left:{at(truth)}"></i>'
        body.append(
            f'<div class="cf-row" title="{escape(label)}: {text}{known}"><span>{escape(label)}</span>'
            f'<div class="cf-track">{marks}</div><span class="cf-num">{text}</span></div>'
        )
    ticks = "".join(f'<span style="left:{at(t)}">{t:g}</span>' for t in _ticks(low, high))
    key = '<i class="cf-dot"></i> estimate, with its 95% interval'
    if any(r[4] is not None for r in rows):
        key += ' &nbsp; <i class="cf-truth"></i> the truth in this simulated world'
    return (
        f'<figure class="cf-fig"><figcaption>{escape(title)}</figcaption>{"".join(body)}'
        f'<div class="cf-row cf-axis"><span></span><div class="cf-track">{ticks}</div><span>{escape(unit)}</span></div>'
        f'<p class="cf-key">{key}</p></figure>'
    )


def lines(x, series: dict, title: str, unit: str, band=None) -> str:
    """An estimate over time, named at its end; ``band`` is (low, high) for its interval, and a series named
    "truth" is drawn dashed in the colour of the truth."""
    x = [float(v) for v in x]
    series = {name: [float(v) for v in ys] for name, ys in series.items()}
    seen = [v for ys in (*series.values(), *(band or ())) for v in map(float, ys)]
    pad = 0.05 * (max(seen) - min(seen))
    low, high = min(seen) - pad, max(seen) + pad
    left, right, top, bottom = 44, 470, 12, 240

    def px(v: float) -> float:
        return left + (right - left) * (v - x[0]) / (x[-1] - x[0])

    def py(v: float) -> float:
        return bottom - (bottom - top) * (v - low) / (high - low)

    svg = []
    for t in _ticks(low, high):
        svg.append(f'<line class="cf-grid" x1="{left}" x2="{right}" y1="{py(t):.1f}" y2="{py(t):.1f}"/>')
        svg.append(f'<text x="{left - 8}" y="{py(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    for t in _ticks(x[0], x[-1]):
        svg.append(f'<text x="{px(t):.1f}" y="{bottom + 20}" text-anchor="middle">{t:g}</text>')
    if band:
        lower, upper = ([(px(a), py(float(b))) for a, b in zip(x, side, strict=True)] for side in band)
        svg.append('<polygon class="cf-band" points="{}"/>'.format(" ".join(
            f"{a:.1f},{b:.1f}" for a, b in [*upper, *reversed(lower)])))
    above = float("inf")
    for i, (name, ys) in enumerate(sorted(series.items(), key=lambda s: -s[1][-1])):  # top name first
        above = label = max(py(ys[-1]) + 4, above + 16 if i else 0)  # names never overlap
        points = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x, ys, strict=True))
        style = "cf-line cf-truth-line" if name == "truth" else "cf-line"
        svg.append(f'<polyline class="{style}" points="{points}"><title>{escape(name)}</title></polyline>')
        svg.append(f'<text class="cf-name" x="{right + 8}" y="{label:.1f}">{escape(name)}</text>')
    return (
        f'<figure class="cf-fig"><figcaption>{escape(title)}</figcaption>'
        f'<svg viewBox="0 0 600 268" role="img" aria-label="{escape(title)}">{"".join(svg)}</svg>'
        f'<p class="cf-key">{escape(unit)}</p></figure>'
    )
