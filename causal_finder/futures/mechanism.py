#   Copyright 2025 - 2026 Brian Curry / Vector1 Research
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# Derived from PyCausalSim (causalsim/futures/mechanism.py). Modified for causal-finder:
# steps instead of years, results reported as Diagnostics checks, ruff style.
"""
Mechanism priors.

Forecasting pushes edges far outside the range anything was observed in. A
fitted response surface has nothing to say there, and it says it silently. A
MechanismPrior makes the extrapolation explicit: a declared functional form, a
validity range, and stated behaviour at the boundary.

The engine records every step where a parent leaves its declared range, so any
result can report which conclusions rest on observed data and which rest on
assumed mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FORMS = {"logistic", "linear", "log_linear", "power", "saturating", "declared", "identity"}


class OutOfSupport(RuntimeError):
    """A parent left the range declared in a :class:`MechanismPrior` with ``outside="error"``."""


@dataclass
class MechanismPrior:
    """Where the mechanism ``child ~ parent`` is trusted, and what happens outside that range.

    ``outside`` is ``"flag"`` (note it in the :class:`SupportReport`), ``"clip"`` (use the nearest
    value in ``valid_range``) or ``"error"`` (raise :class:`OutOfSupport`). Values above
    ``saturates_at`` count as ``saturates_at``.
    """

    parent: str
    child: str
    form: str = "declared"
    valid_range: tuple | None = None
    saturates_at: float | None = None
    outside: str = "flag"  # flag | clip | error
    note: str = ""

    def __post_init__(self):
        if self.form not in FORMS:
            raise ValueError(f"unknown form {self.form!r}; one of {sorted(FORMS)}")
        if self.outside not in {"flag", "clip", "error"}:
            raise ValueError("outside must be flag, clip or error")

    @property
    def edge(self):
        return f"{self.child} ~ {self.parent}"

    def enforce(self, value, step, report):
        if self.valid_range is None:
            # no declared range, but a declared saturation still applies
            return value if self.saturates_at is None else np.minimum(value, self.saturates_at)
        lo, hi = self.valid_range
        below = value < lo
        above = value > hi
        frac = float(np.mean(below | above))
        if frac > 0:
            report.record(self.edge, step, frac, self.outside)
            if self.outside == "error":
                raise OutOfSupport(
                    f"{self.edge} left its declared range [{lo}, {hi}] at step {step} in {frac:.1%} of draws"
                )
            if self.outside == "clip":
                value = np.clip(value, lo, hi)
        if self.saturates_at is not None:
            value = np.minimum(value, self.saturates_at)
        return value


@dataclass
class SupportReport:
    """Where the model extrapolated, and how far."""

    entries: list = field(default_factory=list)

    def record(self, edge, step, frac, mode):
        self.entries.append(dict(edge=edge, step=step, fraction=float(frac), mode=mode))

    @property
    def clean(self):
        return not self.entries

    def by_edge(self):
        out = {}
        for e in self.entries:
            d = out.setdefault(
                e["edge"], dict(first_step=e["step"], last_step=e["step"], max_fraction=0.0, mode=e["mode"], steps=0)
            )
            d["first_step"] = min(d["first_step"], e["step"])
            d["last_step"] = max(d["last_step"], e["step"])
            d["max_fraction"] = max(d["max_fraction"], e["fraction"])
            d["steps"] += 1
        return out

    def summary(self):
        if self.clean:
            return "Support: every declared edge stayed inside its valid range."
        lines = ["Support: edges extrapolated outside their declared range"]
        for edge, d in sorted(self.by_edge().items()):
            lines.append(
                f"  {edge:34s} {d['first_step']}-{d['last_step']}  "
                f"up to {d['max_fraction']:.0%} of draws  ({d['mode']})"
            )
        lines.append("  Conclusions downstream of these edges rest on declared mechanism, not on observed data.")
        return "\n".join(lines)

    def to_dict(self):
        return self.by_edge()

    def check(self):
        """The report as a diagnostic: ``warn`` when any declared edge left its range."""
        from ..core.result import Check

        return Check(
            "support",
            "pass" if self.clean else "warn",
            self.by_edge(),
            message=self.summary().replace("\n", " "),
        )
