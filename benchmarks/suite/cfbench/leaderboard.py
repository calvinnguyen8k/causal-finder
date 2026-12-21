# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Summaries and the generated LEADERBOARD.md from a results document.

Each task gets a table of every method (mean scores over seeds, failures
counted) and paired comparisons with causal-finder's baseline method for the
task: the mean difference in the task's primary score over the seeds where
both ran, with a 95% t-interval. A difference is called only when its interval
excludes zero; otherwise the verdict is "no detectable difference".
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

BASELINES = {
    "ate-churn-confounded": "causal-finder/AIPW/default",
    "ate-weak-overlap": "causal-finder/AIPW/default",
    "ato-weak-overlap": "causal-finder/AIPW/default",
    "ate-hidden-confounder": "causal-finder/AIPW/default",
    "cate-nbo-multiarm": "causal-finder/DRLearner/default",
    "uplift-random-campaign": "causal-finder/DRLearner/default",
    "campaign-2x2-contaminated": "causal-finder/CampaignEstimator/default",
    "discovery-linear-gaussian": "causal-finder/PC/default",
    "discovery-linear-nongaussian": "causal-finder/DirectLiNGAM/default",
}

# (column title, score, aggregate) per family; aggregate is "mean", "rmse" (of an error) or "rate"
COLUMNS = {
    "ate": [
        ("bias", "error", "mean"),
        ("RMSE", "error", "rmse"),
        ("mean abs error", "abs_error", "mean"),
        ("95% coverage", "covered", "rate"),
        ("mean width", "width", "mean"),
    ],
    "ato": [
        ("bias", "error", "mean"),
        ("RMSE", "error", "rmse"),
        ("mean abs error", "abs_error", "mean"),
        ("95% coverage", "covered", "rate"),
        ("mean width", "width", "mean"),
    ],
    "cate": [("PEHE", "pehe", "mean"), ("Spearman", "spearman", "mean"), ("policy regret", "regret", "mean")],
    "uplift": [
        ("Qini vs truth", "qini_true", "mean"),
        ("true uplift, top 10%", "uplift_top10", "mean"),
        ("true uplift, top 30%", "uplift_top30", "mean"),
        ("Spearman", "spearman", "mean"),
        ("Qini (observed)", "qini_observed", "mean"),
    ],
    "campaign": [
        ("model effect: abs error", "abs_error_model_effect", "mean"),
        ("bias", "error_model_effect", "mean"),
        ("RMSE", "error_model_effect", "rmse"),
        ("coverage", "covered_model_effect", "rate"),
        ("CACE coverage (rule, model)", ("covered_cace_rule", "covered_cace_model"), "rate"),
        ("ITT coverage (rule, model)", ("covered_itt_rule", "covered_itt_model"), "rate"),
    ],
    "discovery": [
        ("SHD", "shd", "mean"),
        ("adjacency F1", "adjacency_f1", "mean"),
        ("arrowhead F1", "arrowhead_f1", "mean"),
        ("edges found", "n_edges_estimated", "mean"),
    ],
}


def _fmt(x, digits=3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    if x == 0:
        return "0"
    mag = math.floor(math.log10(abs(x)))
    decimals = max(0, digits - 1 - mag)
    return f"{x:.{decimals}f}"


def _agg(s: pd.Series, how: str) -> str:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return "–"
    if how == "rmse":
        return _fmt(float(np.sqrt(np.mean(s**2))))
    if how == "rate":
        return f"{100 * s.mean():.0f}%"
    return _fmt(float(s.mean()))


def frame(doc: dict) -> pd.DataFrame:
    return pd.DataFrame(doc["results"])


def paired(df: pd.DataFrame, task: str, a: str, b: str, metric: str) -> dict:
    """Mean of (b - a) over seeds where both succeeded, with a 95% t-interval."""
    d = df[(df["task"] == task) & (df["status"] == "ok")]
    pa = d[d["method"] == a].set_index("seed")[metric]
    pb = d[d["method"] == b].set_index("seed")[metric]
    diff = (pd.to_numeric(pb, errors="coerce") - pd.to_numeric(pa, errors="coerce")).dropna()
    n = len(diff)
    if n < 2:
        return {"n": n, "mean": math.nan, "low": math.nan, "high": math.nan}
    m, se = float(diff.mean()), float(diff.std(ddof=1) / math.sqrt(n))
    q = float(stats.t.ppf(0.975, n - 1))
    return {"n": n, "mean": m, "low": m - q * se, "high": m + q * se}


def verdict(cmp: dict, lower_is_better: bool, base: str, other: str) -> str:
    lo, hi = cmp["low"], cmp["high"]
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "not enough paired runs"
    if lo <= 0 <= hi:
        return "no detectable difference"
    other_better = (hi < 0) if lower_is_better else (lo > 0)
    return f"{other} better" if other_better else f"{base} better"


def _short(key: str) -> str:
    lib, name, config = key.split("/")
    return f"{lib} {name}" + ("" if config == "default" else f" ({config})")


def _notes(doc: dict, task: str) -> list[str]:
    """The distinct notes of the task's methods, in order."""
    out = []
    for m in doc["methods"].values():
        n = m["notes"].get(task)
        if n and n not in out:
            out.append(n)
    return out


def _marker(doc: dict, task: str, key: str) -> str:
    n = doc["methods"][key]["notes"].get(task)
    return f" [{_notes(doc, task).index(n) + 1}]" if n else ""


def task_table(doc: dict, df: pd.DataFrame, task: str) -> str:
    info = doc["tasks"][task]
    cols = COLUMNS[info["family"]]
    d = df[df["task"] == task]
    extra = (
        [("sensitivity bounds contain truth", "sens_covers_truth", "rate")] if task == "ate-hidden-confounder" else []
    )
    head = ["method", "runs ok", "failed", *[c[0] for c in cols + extra], "median seconds"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key in [k for k in doc["methods"] if task in doc["methods"][k]["tasks"]]:
        r = d[d["method"] == key]
        ok = r[r["status"] == "ok"]
        cells = [_short(key) + _marker(doc, task, key), str(len(ok)), str(len(r) - len(ok))]
        for _, score, how in cols + extra:
            if isinstance(score, tuple):
                cells.append(", ".join(_agg(ok[s], how) if s in ok else "–" for s in score))
            else:
                cells.append(_agg(ok[score], how) if score in ok else "–")
        cells.append(_fmt(float(r["runtime"].median())) if len(r) else "–")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def comparisons(doc: dict, df: pd.DataFrame, task: str) -> str:
    info = doc["tasks"][task]
    base = BASELINES[task]
    if base not in doc["methods"]:
        return ""
    metric, lib = info["primary"], info["lower_is_better"]
    lines = [
        f"Paired by seed against **{_short(base)}**, on `{metric}` "
        f"({'lower' if lib else 'higher'} is better): mean difference (other minus baseline) and 95% interval.",
        "",
        "| method | pairs | difference | 95% interval | verdict |",
        "|---|---|---|---|---|",
    ]
    for key in doc["methods"]:
        if key == base or task not in doc["methods"][key]["tasks"]:
            continue
        c = paired(df, task, base, key, metric)
        v = verdict(c, lib, _short(base), _short(key))
        lines.append(f"| {_short(key)} | {c['n']} | {_fmt(c['mean'])} | [{_fmt(c['low'])}, {_fmt(c['high'])}] | {v} |")
    return "\n".join(lines)


def to_markdown(doc: dict) -> str:
    df = frame(doc)
    v, hw = doc["versions"], doc["hardware"]
    out = [
        f"# Leaderboard, suite {doc['suite_version']}, causal-finder {v.get('causal-finder', '?')}"
        + (f" (commit {doc['commit']})" if doc.get("commit") else ""),
        "",
        "Generated by `benchmarks/suite/run.py`; do not edit by hand. "
        f"{len(doc['seeds'])} seeds ({doc['seeds'][0]} to {doc['seeds'][-1]}) per task; every method sees the "
        "same data for a seed. CATE and uplift are fitted on 70% of the rows and scored on the other 30%.",
        "",
        "Versions: " + ", ".join(f"{k} {val}" for k, val in v.items()) + ".",
        f"Hardware: {hw['cpu']}, {hw['cpus']} CPUs, {hw['os']}, Python {hw['python']}; "
        f"one thread per method (OMP_NUM_THREADS={hw['threads_per_method']}). Run on {doc['created']}.",
        "",
        'Read the paired comparisons, not the ranks: a verdict other than "no detectable difference" '
        "needs a 95% interval that excludes zero. The tasks are causal-finder's own simulators (see "
        "*Home advantage* in `benchmarks/suite/README.md`).",
    ]
    for task, info in doc["tasks"].items():
        out += ["", f"## `{task}`", "", info["description"] + ".", "", task_table(doc, df, task), ""]
        out += [f"[{i}] {n}." for i, n in enumerate(_notes(doc, task), 1)]
        if _notes(doc, task):
            out += [""]
        cmp = comparisons(doc, df, task)
        if cmp:
            out += [cmp]
        fails = df[(df["task"] == task) & (df["status"] == "failed")]
        if len(fails):
            out += ["", "Failures (first error per method):", ""]
            for key, g in fails.groupby("method", sort=False):
                out.append(f"- {_short(key)}: {len(g)} seeds; `{g['error'].iloc[0]}`")
    return "\n".join(out) + "\n"
