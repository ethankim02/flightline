"""Baseline 0: fixed limits, the way an autopilot's own checks work.

Each rule has a limit in physical units. Only some come from autopilot
parameters; the rest are the kind of number a field team writes down (the
source of each is next to it below), so the rows are called "fixed limits"
rather than "autopilot defaults". The score is the worst ratio of value to
limit across rules, so score >= 1 means at least one limit is broken.

Three variants:
  * "Fixed limits, as set": alarm when any ratio passes 1. No calibration at
    all, so it is the only row whose alarm rate is not set by the 2 % budget.
  * "Fixed limits, rescaled": the same ratios, but with one shared alarm level
    chosen on the calibration airframes like every other detector.
  * "Tuned limits": each rule is first divided by its own reference, the
    median over normal calibration sorties of that rule's per-flight peak, so
    every rule sits on the same footing; then the shared level is chosen as
    above. This is what a careful ops team would do with a spreadsheet and a
    month of logs, and it is the fair rule-based baseline. A tuned level is
    never allowed past a hard gate: the GPS rule always fires once the EKF's
    test ratio reaches 1.0, because past that point the EKF is already
    rejecting GPS and a warning is too late to be useful.

The reference quantile was picked on the development seeds only. 0.5 and 0.9
gave the same recall there; 0.99 was clearly worse, and so was splitting the
budget evenly across rules (1 - budget / n_rules), which puts the same alarm
share on a rule that never fires as on one that fires every sortie.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..sim.vehicle import DT
from .base import Detector

# (column, limit, direction); direction +1 means "too high is bad"
DEFAULT_LIMITS = [
    # ArduPilot's vibration guidance: below 30 m/s^2 is "normally acceptable".
    ("vibe_x", 30.0, +1),
    ("vibe_y", 30.0, +1),
    ("vibe_z", 30.0, +1),
    # PX4 EKF2_REQ_HDOP: a pre-arm requirement, used here as an in-flight limit.
    ("gps_hdop", 2.5, +1),
    # EKF2 rejects GPS at a test ratio of 1.0; 0.8 is my margin.
    ("gps_innov_ratio", 0.8, +1),
    # Field-practice numbers, not autopilot parameters:
    ("att_err_deg", 8.0, +1),  # about twice the tracking error on a gusty day
    ("cmd_max", 0.95, +1),  # a motor near full output has no control margin left
    ("esc_max_c", 85.0, +1),  # below the usual 100-110 C ESC thermal cut-back
    ("cell_v", 3.40, -1),  # V per cell under load, a common low-voltage warning
]

# Raw values at which a rule must fire whatever the tuning says.
HARD_GATES = {"gps_innov_ratio": 1.0}


class ThresholdDetector(Detector):
    def __init__(
        self,
        limits=None,
        tuned: bool = False,
        as_shipped: bool = False,
        persist_s: float = 2.0,
        ref_quantile: float | None = 0.5,
    ):
        if tuned and as_shipped:
            raise ValueError("a tuned detector is not as shipped")
        self.limits = limits or DEFAULT_LIMITS
        self.tuned = tuned
        self.as_shipped = as_shipped
        self.ref_quantile = ref_quantile
        self.persist_s = persist_s
        self.scale_ = pd.Series(1.0, index=[c for c, _, _ in self.limits])
        self.level_ = None  # the shared alarm level, once chosen (tuned variant)

    @property
    def name(self) -> str:
        if self.tuned:
            return "Tuned limits"
        return "Fixed limits, as set" if self.as_shipped else "Fixed limits, rescaled"

    def fit(self, df: pd.DataFrame) -> ThresholdDetector:
        return self

    def calibrate(self, df: pd.DataFrame, normal_flights, budget: float) -> ThresholdDetector:
        """Per-rule limits from normal calibration sorties (tuned variant only)."""
        if not self.tuned:
            return self
        keep = df.flight_id.isin(set(normal_flights)).to_numpy()
        d = df[keep]
        r = self.ratios(d, scaled=False)
        k = max(round(self.persist_s / DT), 1)
        fid = d.flight_id.to_numpy()
        persistent = r.groupby(fid, sort=False).transform(lambda x: x.rolling(k, min_periods=k).min())
        per_flight = persistent.groupby(fid).max()
        q = self.ref_quantile if self.ref_quantile is not None else 1 - budget / len(self.limits)
        self.scale_ = per_flight.quantile(q).clip(lower=1e-6)
        return self

    def _channels(self, df: pd.DataFrame) -> pd.DataFrame:
        x = pd.DataFrame(index=df.index)
        for col, _, _ in self.limits:
            if col == "cmd_max":
                x[col] = df[[c for c in df.columns if c.endswith("_cmd") and c.startswith("motor")]].max(
                    axis=1
                )
            elif col == "esc_max_c":
                x[col] = df[[c for c in df.columns if c.startswith("esc") and c.endswith("_temp_c")]].max(
                    axis=1
                )
            elif col == "cell_v":
                x[col] = df["battery_v"] / 6
            else:
                x[col] = df[col]
        return x

    def ratios(self, df: pd.DataFrame, scaled: bool = True) -> pd.DataFrame:
        x = self._channels(df)
        r = pd.DataFrame(index=df.index)
        for col, lim, sign in self.limits:
            r[col] = x[col] / lim if sign > 0 else lim / x[col].clip(lower=1e-3)
        return r / self.scale_ if scaled else r

    def set_level(self, level: float) -> ThresholdDetector:
        """Tell a tuned detector its alarm level, so the hard gates can be enforced."""
        self.level_ = level
        return self

    def _gated(self, df: pd.DataFrame) -> pd.DataFrame:
        r = self.ratios(df)
        if self.tuned and self.level_ is not None:
            x = self._channels(df)
            for col, gate in HARD_GATES.items():
                if col in r:
                    r[col] = np.maximum(r[col], x[col] / gate * self.level_)
        return r

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self._gated(df).max(axis=1).to_numpy()

    def explain(self, df: pd.DataFrame) -> pd.Series:
        return self._gated(df).idxmax(axis=1).map(_rule_component)


def _rule_component(rule: str) -> str:
    if rule.startswith("vibe") or rule in ("cmd_max", "esc_max_c", "att_err_deg"):
        return "propulsion"
    if rule.startswith("gps"):
        return "gps"
    return "battery"
