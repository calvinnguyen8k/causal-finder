# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Description of a factorial campaign test: how customers were selected, assigned and contacted.

See docs/design.md, Section 10. The design only names columns and states
what was planned; :class:`~causal_finder.experiments.CampaignEstimator` uses
it to estimate and check.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorialCampaign:
    """Selection method (S) by assignment (Z), with actual contact (D).

    Parameters
    ----------
    selection : column
        How each customer was selected, for example ``"rule"`` or ``"model"``.
    assigned : column
        Planned group: holdout or campaign (Z).
    contacted : column, optional
        Whether the customer was actually contacted (D, 0/1). Without it only
        intention-to-treat effects are estimated.
    holdout, campaign : values of ``assigned``
        Which values mean holdout and campaign (default ``"holdout"`` and
        ``"campaign"``; 0 and 1 also work).
    reference_arm : value of ``selection``
        The arm the others are compared with for the model effect. Default:
        the first value in sorted order. Set it (for example to ``"rule"``) so
        that the model effect is "model minus rule" rather than the reverse.
    planned_holdout_share : float or mapping, optional
        The planned share of holdouts, overall or per arm; used by the sample
        ratio check.
    score : column, optional
        The selection model's score, used by the "who was contaminated" check.
    selected_by_both : column, optional
        Flags customers that more than one selection method picked (arms
        formed by overlapping picks rather than a random split).
    assigned_at, contacted_at, window_end : columns, optional
        Timestamps for the timing check: contacts before assignment or after
        the outcome window cannot be part of the campaign.
    """

    selection: Hashable
    assigned: Hashable
    contacted: Hashable | None = None
    holdout: Any = "holdout"
    campaign: Any = "campaign"
    reference_arm: Any = None
    planned_holdout_share: float | dict | None = None
    score: Hashable | None = None
    selected_by_both: Hashable | None = None
    assigned_at: Hashable | None = None
    contacted_at: Hashable | None = None
    window_end: Hashable | None = None

    def columns(self) -> list[Hashable]:
        cols = [self.selection, self.assigned, self.contacted, self.score, self.selected_by_both]
        cols += [self.assigned_at, self.contacted_at, self.window_end]
        return [c for c in cols if c is not None]

    def arms(self, frame: pd.DataFrame) -> list[Any]:
        """Selection arms, reference first."""
        levels = sorted(pd.unique(frame[self.selection]), key=str)
        if self.reference_arm is not None:
            if self.reference_arm not in levels:
                raise ValueError(f"reference arm {self.reference_arm!r} is not a value of {self.selection!r}")
            levels = [self.reference_arm] + [a for a in levels if a != self.reference_arm]
        return levels

    def z(self, frame: pd.DataFrame) -> np.ndarray:
        """1 for campaign, 0 for holdout; raises on other values."""
        v = frame[self.assigned].to_numpy()
        z = np.full(len(v), -1)
        z[v == self.campaign] = 1
        z[v == self.holdout] = 0
        if (z < 0).any():
            bad = sorted(map(str, pd.unique(v[z < 0])))[:5]
            raise ValueError(f"{self.assigned!r} holds {bad}, not {self.holdout!r} or {self.campaign!r}")
        return z

    def planned_share(self, arm: Any) -> float | None:
        s = self.planned_holdout_share
        if isinstance(s, dict):
            return s.get(arm)
        return s

    def validate(self, frame: pd.DataFrame, required: Sequence[Hashable] = ()) -> None:
        missing = [c for c in [*self.columns(), *required] if c not in frame.columns]
        if missing:
            raise KeyError(f"the data lacks the design's columns {missing}")
