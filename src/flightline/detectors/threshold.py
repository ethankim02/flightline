"""Baseline 0: fixed limits, the way an autopilot's own failsafes work.

Each rule has a limit in physical units, taken from PX4 / ArduPilot defaults
or common practice. The score is the worst ratio of value to limit across
rules, so score >= 1 means at least one limit is broken. Calibration may move
the alarm level away from 1.0; that is the "tuned thresholds" variant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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
    name = "Fixed limits"

    def __init__(self, limits=None):
        self.limits = limits or DEFAULT_LIMITS

    def fit(self, df: pd.DataFrame) -> ThresholdDetector:
        return self  # nothing to learn: that is the point of this baseline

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

    def ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        x = self._channels(df)
        r = pd.DataFrame(index=df.index)
        for col, lim, sign in self.limits:
            r[col] = x[col] / lim if sign > 0 else lim / x[col].clip(lower=1e-3)
        return r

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
