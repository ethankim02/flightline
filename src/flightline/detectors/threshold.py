"""Baseline 0: fixed limits, the way an autopilot's own failsafes work.

Each rule has a limit in physical units, taken from PX4 / ArduPilot defaults
or common practice. The score is the worst ratio of value to limit across
rules, so score >= 1 means at least one limit is broken.

Two variants:
  * "Autopilot limits": the defaults, with one shared alarm level chosen on
    the calibration airframes like every other detector.
  * "Tuned limits": each rule's limit is first moved to the level where that
    rule alone would alarm on budget / n_rules of normal calibration sorties.
    This is what a careful ops team would do with a spreadsheet and a month of
    logs, and it is the fair rule-based baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..sim.vehicle import DT
from .base import Detector

# (column, limit, direction) ; direction +1 means "too high is bad"
DEFAULT_LIMITS = [
    ("vibe_x", 30.0, +1),  # m/s^2, ArduPilot VIBE "bad" level
    ("vibe_y", 30.0, +1),
    ("vibe_z", 30.0, +1),
    ("gps_hdop", 2.5, +1),
    ("gps_innov_ratio", 0.8, +1),  # EKF test ratio warning level (reject at 1.0)
    ("att_err_deg", 8.0, +1),
    ("cmd_max", 0.95, +1),  # motor saturation
    ("esc_max_c", 85.0, +1),
    ("cell_v", 3.40, -1),  # V per cell under load
]


class ThresholdDetector(Detector):
    def __init__(self, limits=None, tuned: bool = False, persist_s: float = 2.0):
        self.limits = limits or DEFAULT_LIMITS
        self.tuned = tuned
        self.persist_s = persist_s
        self.scale_ = pd.Series(1.0, index=[c for c, _, _ in self.limits])

    @property
    def name(self) -> str:
        return "Tuned limits" if self.tuned else "Autopilot limits"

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
        self.scale_ = per_flight.quantile(1 - budget / len(self.limits)).clip(lower=1e-6)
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

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.ratios(df).max(axis=1).to_numpy()

    def explain(self, df: pd.DataFrame) -> pd.Series:
        return self.ratios(df).idxmax(axis=1).map(_rule_component)


def _rule_component(rule: str) -> str:
    if rule.startswith("vibe") or rule in ("cmd_max", "esc_max_c", "att_err_deg"):
        return "propulsion"
    if rule.startswith("gps"):
        return "gps"
    return "battery"
