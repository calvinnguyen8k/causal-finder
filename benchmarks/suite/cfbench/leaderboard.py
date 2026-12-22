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
    # real-data track (r1)
    "lalonde-att-cps": "causal-finder/AIPW/default",
    "lalonde-att-psid": "causal-finder/AIPW/default",
    "lalonde-zero-cps": "causal-finder/AIPW/default",
    "lalonde-zero-psid": "causal-finder/AIPW/default",
    "ihdp-cate": "causal-finder/DRLearner/default",
    "ihdp-ate": "causal-finder/AIPW/default",
    "hillstrom-uplift": "causal-finder/DRLearner/default",
    "hillstrom-nbo": "causal-finder/DRLearner/default",
    "hillstrom-confounded": "causal-finder/AIPW/default",
    "hillstrom-hidden": "causal-finder/AIPW/default",
    "sachs-graph": "causal-finder/PC/default",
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
    "att": [
        ("bias", "error", "mean"),
        ("RMSE", "error", "rmse"),
        ("mean abs error", "abs_error", "mean"),
        ("bias in benchmark SEs", "error_in_se", "mean"),
        ("95% coverage", "covered", "rate"),
        ("mean width", "width", "mean"),
    ],
    "uplift_obs": [
        ("Qini (observed)", "qini_observed", "mean"),
        ("AUUC (observed)", "auuc_observed", "mean"),
        ("observed uplift, top 10%", "uplift_top10", "mean"),
        ("observed uplift, top 30%", "uplift_top30", "mean"),
    ],
    "nbo": [
        ("policy value", "policy_value", "mean"),
        ("gain over best single arm", "gain", "mean"),
        ("share given nothing", "share_none", "rate"),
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


def paired(df: pd.DataFrame, task: str, a: str, b: str, metric: str, rho: float = 0.0, full_data: bool = False) -> dict:
    """Mean of (b - a) over seeds where both succeeded, with a 95% t-interval.

    ``rho`` is the correlation between seeds that share data (the real-data track's subsamples and splits
    of one dataset). The interval then uses the corrected resampled t-test of Nadeau and Bengio (2003):
    the variance of the mean is ``s^2 (1/n + rho / (1 - rho))`` instead of ``s^2 / n``. With ``full_data``,
    seed 0 is the full dataset, not a draw, and is left out."""
    d = df[(df["task"] == task) & (df["status"] == "ok")]
    if full_data:
        d = d[d["seed"] != 0]
    pa = d[d["method"] == a].set_index("seed")[metric]
    pb = d[d["method"] == b].set_index("seed")[metric]
    diff = (pd.to_numeric(pb, errors="coerce") - pd.to_numeric(pa, errors="coerce")).dropna()
    n = len(diff)
    if n < 2:
        return {"n": n, "mean": math.nan, "low": math.nan, "high": math.nan}
    m, se = float(diff.mean()), float(diff.std(ddof=1) * math.sqrt(1 / n + rho / (1 - rho)))
    q = float(stats.t.ppf(0.975, n - 1))
    return {
        "n": n,
        "mean": m,
        "low": m - q * se,
        "high": m + q * se,
        "median": float(diff.median()),
        "share_negative": float((diff < 0).mean()),
        "share_positive": float((diff > 0).mean()),
    }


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
    every = df[df["task"] == task]
    full = info.get("full_data", False)
    d = every[every["seed"] != 0] if full else every  # seed 0 is the full dataset: shown on its own
    extra = []
    if "sens_covers_truth" in d:
        if d["sens_covers_truth"].notna().any():
            extra.append(("sensitivity bounds contain truth", "sens_covers_truth", "rate"))
    if "adjacency_f1_alt" in d and d["adjacency_f1_alt"].notna().any():
        extra += [
            ("adjacency F1 (2nd reference)", "adjacency_f1_alt", "mean"),
            ("SHD (2nd reference)", "shd_alt", "mean"),
        ]
    full_cols = []
    if full:
        has_error = "error" in d and d["error"].notna().any()
        full_cols = [f"full data: {info['primary']}"] + (["full data: error"] if has_error else [])
    head = ["method", "runs ok", "failed", *full_cols, *[c[0] for c in cols + extra], "median seconds"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key in [k for k in doc["methods"] if task in doc["methods"][k]["tasks"]]:
        r = d[d["method"] == key]
        ok = r[r["status"] == "ok"]
        cells = [_short(key) + _marker(doc, task, key), str(len(ok)), str(len(r) - len(ok))]
        if full:
            f0 = every[(every["method"] == key) & (every["seed"] == 0) & (every["status"] == "ok")]
            cells.append(_fmt(float(f0[info["primary"]].iloc[0])) if len(f0) else "failed")
            if has_error:
                cells.append(_fmt(float(f0["error"].iloc[0])) if len(f0) else "–")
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
    rho = info.get("seed_correlation", 0.0)
    # Real-data errors can be heavy-tailed (IHDP, Curth et al. 2021; a few exploding seeds on LaLonde), so the
    # real-data track also shows the median difference and how often the baseline wins.
    robust = str(doc["suite_version"]).startswith("r")
    lines = [
        f"Paired by seed against **{_short(base)}**, on `{metric}` "
        f"({'lower' if lib else 'higher'} is better): mean difference (other minus baseline) and 95% interval"
        + (f", corrected for seeds that share data (Nadeau and Bengio 2003, correlation {rho:.2g})." if rho else ".")
        + (
            " The verdict uses the mean; the median difference and the share of seeds where the baseline is "
            "strictly better show whether a few seeds drive it."
            if robust
            else ""
        ),
        "",
        "| method | pairs | difference | 95% interval |"
        + (" median difference | baseline better in |" if robust else "")
        + " verdict |",
        "|---|---|---|---|" + ("---|---|" if robust else "") + "---|",
    ]
    for key in doc["methods"]:
        if key == base or task not in doc["methods"][key]["tasks"]:
            continue
        c = paired(df, task, base, key, metric, info.get("seed_correlation", 0.0), info.get("full_data", False))
        v = verdict(c, lib, _short(base), _short(key))
        cells = [_short(key), str(c["n"]), _fmt(c["mean"]), f"[{_fmt(c['low'])}, {_fmt(c['high'])}]"]
        if robust:
            wins = c.get("share_positive" if lib else "share_negative", math.nan)
            cells += [_fmt(c.get("median", math.nan)), f"{wins:.0%}" if math.isfinite(wins) else "–"]
        lines.append("| " + " | ".join(cells + [v]) + " |")
    return "\n".join(lines)


REAL_INTRO = (
    "This is the real-data track. Its truths are not exact: the LaLonde benchmark is an experiment's estimate "
    "with its own standard error (except the zero tasks, where the truth is exactly 0); IHDP's outcomes are "
    "simulated on real covariates; Hillstrom's scores are estimated from a randomised experiment's observed "
    "outcomes; Sachs is scored against literature reference graphs that disagree with each other. Where a task "
    "has a full-data column, that is the headline number; the other seeds are 80% subsamples that show its "
    "stability. One dataset cannot show that a method is better in general (see `benchmarks/suite/README.md`, "
    "*Real-data track*)."
)


def _carried_over_line(carried: dict) -> str:
    """Says which tasks were not rerun: ``{"results": file, "causal-finder": version, "tasks": [...]}``."""
    tasks = ", ".join(f"`{t}`" for t in carried["tasks"])
    return (
        f"Not rerun: the results of {tasks} are carried over from the run on causal-finder "
        f"{carried['causal-finder']} (`{carried['results']}`)."
    )


def to_markdown(doc: dict) -> str:
    df = frame(doc)
    v, hw = doc["versions"], doc["hardware"]
    real = str(doc["suite_version"]).startswith("r")
    out = [
        f"# Leaderboard, {'real-data track' if real else 'suite'} {doc['suite_version']}, "
        f"causal-finder {v.get('causal-finder', '?')}"
        + (f" (commit {doc['commit']})" if doc.get("commit") else "")
        + (", held-back IHDP realisations" if doc.get("held_back") else ""),
        "",
        "Generated by `benchmarks/suite/run.py`; do not edit by hand. "
        f"{len(doc['seeds'])} seeds ({doc['seeds'][0]} to {doc['seeds'][-1]}) per task; every method sees the "
        "same data for a seed. "
        + (
            "These are IHDP realisations 51 to 100, kept back while the main leaderboard was built, to check "
            "that its conclusions hold on outcomes no one looked at. "
            if doc.get("held_back")
            else ""
        )
        + (
            "CATE, uplift and policy methods are fitted on training rows and scored on held-out rows (IHDP: the "
            "files' own split, about 90/10; Hillstrom: 70/30)."
            if real
            else "CATE and uplift are fitted on 70% of the rows and scored on the other 30%."
        ),
        "",
        "Versions: " + ", ".join(f"{k} {val}" for k, val in v.items()) + ".",
        f"Hardware: {hw['cpu']}, {hw['cpus']} CPUs, {hw['os']}, Python {hw['python']}; "
        f"one thread per method (OMP_NUM_THREADS={hw['threads_per_method']}). Run on {doc['created']}.",
        *([_carried_over_line(doc["carried_over"])] if doc.get("carried_over") else []),
        "",
        'Read the paired comparisons, not the ranks: a verdict other than "no detectable difference" '
        "needs a 95% interval that excludes zero. "
        + (
            REAL_INTRO
            if real
            else "The tasks are causal-finder's own simulators (see *Home advantage* in `benchmarks/suite/README.md`)."
        ),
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
