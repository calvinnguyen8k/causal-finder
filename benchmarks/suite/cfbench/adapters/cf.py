# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""causal-finder's methods on the suite's tasks."""

from __future__ import annotations

import numpy as np

import causal_finder as cf
from causal_finder.discovery import GES, NOTEARS, PC, DirectLiNGAM
from causal_finder.estimation import AIPW, DML, IPW, DRLearner, TLearner, XLearner
from causal_finder.experiments import CampaignEstimator, FactorialCampaign

from . import Method
from .common import (
    ATE_TASKS,
    ATO_TASKS,
    ATT_TASKS,
    CAMPAIGN_TASKS,
    CATE_TASKS,
    DISCOVERY_GAUSSIAN,
    DISCOVERY_NONGAUSSIAN,
    SENSITIVITY_BENCHMARK,
    UPLIFT_TASKS,
    ate_record,
    shared_classifier,
    shared_regressor,
)

LIB = "causal-finder"
PLR_NOTE = "partially linear model: a variance-weighted average effect, the ATE only if the effect is constant"
# For a binary treatment Var(T | X) = e (1 - e), so the partially linear model's estimand is the ATO.
PLR_ATO_NOTE = "partially linear model: for a binary treatment its estimand E[e(1-e) tau] / E[e(1-e)] is the ATO"


def _data(td, rows=None):
    f = td.frame if rows is None else td.frame.iloc[rows]
    types = {"t": "categorical"} if len(td.arms) > 2 else None
    return cf.CausalData(
        f[[*td.covariates, "t", "y"]], treatment="t", outcome="y", covariates=td.covariates, types=types
    )


def _models(config, seed):
    if config == "shared":
        return {"outcome_model": shared_regressor(seed), "propensity_model": shared_classifier(seed)}
    return {}


def _ate(cls, config, sensitivity=False, population="all", **fixed):
    def run(td, seed):
        kw = _models(config, seed)
        if cls is DML and "propensity_model" in kw:
            kw["treatment_model"] = kw.pop("propensity_model")
        if cls is IPW:
            kw.pop("outcome_model", None)
        data = _data(td)
        est = cls(random_state=seed, **fixed, **kw).fit(data)
        q = cf.ATE("t", "y", population=population)
        res = est.estimate(q)
        lo, hi = res.ci()
        rec = ate_record(res.estimate, lo, hi)
        if sensitivity and td.task in SENSITIVITY_BENCHMARK:
            # bounds for a hidden confounder as strong as a strong observed covariate
            s = est.sensitivity(q, benchmarks=[SENSITIVITY_BENCHMARK[td.task]], data=data)
            row = s.scenarios.iloc[-1]
            rec.update(sens_low=float(row["ci_lower"]), sens_high=float(row["ci_upper"]))
        return rec

    return run


def _cate(cls, config):
    def run(td, seed):
        kw = _models(config, seed)
        if cls is TLearner:
            kw.pop("propensity_model", None)
        est = cls(control=0, random_state=seed, **kw).fit(_data(td, td.train))
        pred = est.predict(_data(td, td.test))
        return {"cate": pred[list(range(1, len(td.arms)))].to_numpy(float)}

    return run


def _uplift(cls, config):
    inner = _cate(cls, config)

    def run(td, seed):
        return {"uplift": inner(td, seed)["cate"][:, 0]}

    return run


def _campaign(adjust):
    def run(td, seed):
        design = FactorialCampaign(
            selection="arm", assigned="z", contacted="t", holdout=0, campaign=1, reference_arm="rule"
        )
        f = td.frame
        data = cf.CausalData(f, treatment="t", outcome="y", covariates=td.covariates)
        tab = CampaignEstimator(design, adjust=adjust).fit(data).estimate().table()
        names = {
            "itt_rule": "campaign effect (rule), ITT",
            "itt_model": "campaign effect (model), ITT",
            "cace_rule": "campaign effect (rule), CACE",
            "cace_model": "campaign effect (model), CACE",
            "model_effect": "model effect (model - rule), ITT",
        }
        rec = {}
        for q, row in names.items():
            r = tab.loc[row]
            rec.update(
                {f"est_{q}": float(r["estimate"]), f"lo_{q}": float(r["ci_low"]), f"hi_{q}": float(r["ci_high"])}
            )
        return rec

    return run


def _graph(cls, **kw):
    def run(td, seed):
        g = cls(**kw).fit(cf.CausalData(td.frame)).estimate().estimate
        return {"graph": g}

    return run


def _seeded_graph(cls):
    def run(td, seed):
        np.random.seed(seed)  # noqa: NPY002 - NOTEARS has no random_state; this pins any global-RNG use
        return _graph(cls)(td, seed)

    return run


METHODS = [
    *[Method(LIB, "AIPW", c, ATE_TASKS, _ate(AIPW, c, sensitivity=True)) for c in ("default", "shared")],
    # DML's default (the interactive model) is AIPW; the partially linear model is the distinct one
    *[Method(LIB, "DML-PLR", c, ATE_TASKS, _ate(DML, c, model="plr"), note=PLR_NOTE) for c in ("default", "shared")],
    # the effect on the treated (real-data track, LaLonde)
    *[Method(LIB, "AIPW", c, ATT_TASKS, _ate(AIPW, c, population="treated")) for c in ("default", "shared")],
    Method(LIB, "IPW", "default", ATT_TASKS, _ate(IPW, "default", population="treated")),
    # the overlap-weighted effect (suite v2)
    *[Method(LIB, "AIPW", c, ATO_TASKS, _ate(AIPW, c, population="overlap")) for c in ("default", "shared")],
    Method(LIB, "IPW", "default", ATO_TASKS, _ate(IPW, "default", population="overlap")),
    *[
        Method(LIB, "DML-PLR", c, ATO_TASKS, _ate(DML, c, model="plr"), note=PLR_ATO_NOTE)
        for c in ("default", "shared")
    ],
    *[Method(LIB, "DRLearner", c, CATE_TASKS, _cate(DRLearner, c)) for c in ("default", "shared")],
    *[Method(LIB, "XLearner", c, CATE_TASKS, _cate(XLearner, c)) for c in ("default", "shared")],
    *[
        Method(LIB, n, "default", UPLIFT_TASKS, _uplift(c, "default"))
        for n, c in (("TLearner", TLearner), ("XLearner", XLearner), ("DRLearner", DRLearner))
    ],
    Method(LIB, "CampaignEstimator", "default", CAMPAIGN_TASKS, _campaign(None)),
    Method(LIB, "CampaignEstimator", "lin", CAMPAIGN_TASKS, _campaign("lin")),
    Method(LIB, "PC", "default", DISCOVERY_GAUSSIAN, _graph(PC)),
    Method(LIB, "GES", "default", DISCOVERY_GAUSSIAN, _graph(GES)),
    Method(LIB, "DirectLiNGAM", "default", DISCOVERY_NONGAUSSIAN, _graph(DirectLiNGAM)),
    Method(LIB, "NOTEARS", "default", DISCOVERY_NONGAUSSIAN, _seeded_graph(NOTEARS)),
]
