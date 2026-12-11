"""Tuned rules and the normal-behaviour model, run side by side.

The rules are fast and hard to beat on faults that push one signal past a
level (a GPS test ratio, a vibration spike). The model sees drifts the rules
can't, and its residuals say which of the four motors is the odd one out.
Each score is divided by its own reference on normal calibration sorties,
so the alarm budget is shared between them, and the larger one wins.

It is an ablation, not a row in the main table. On the development seeds it
caught 90 % of in-flight faults at a 2 % alarm rate, against 94 % for the
tuned rules alone: the faults the model catches the rules mostly catch too,
so sharing the budget costs the rules more than the model adds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..sim.vehicle import DT
from .base import Detector
from .nbm import NBMCusumDetector
from .threshold import ThresholdDetector


def _per_flight_max(score: np.ndarray, flight_ids: pd.Series, persist_s: float) -> pd.Series:
    k = max(round(persist_s / DT), 1)
    s = pd.Series(score, index=flight_ids.index)
    held = s.groupby(flight_ids.to_numpy(), sort=False).transform(lambda x: x.rolling(k, min_periods=k).min())
    return held.groupby(flight_ids.to_numpy()).max()


class HybridDetector(Detector):
    name = "Rules + NBM"

    def __init__(self, ref_quantile: float = 0.99, persist_s: float = 2.0, seed: int = 0):
        self.rules = ThresholdDetector(tuned=True)
        self.nbm = NBMCusumDetector(seed=seed)
        self.ref_quantile = ref_quantile
        self.persist_s = persist_s

    def fit(self, df: pd.DataFrame) -> HybridDetector:
        self.rules.fit(df)
        self.nbm.fit(df)
        return self

    def calibrate(self, df: pd.DataFrame, normal_flights, budget: float) -> HybridDetector:
        self.rules.calibrate(df, normal_flights, budget)
        self.nbm.calibrate(df, normal_flights)
        keep = df.flight_id.isin(set(normal_flights)).to_numpy()
        d = df[keep]
        self.ref_ = {
            name: float(_per_flight_max(s, d.flight_id, self.persist_s).quantile(self.ref_quantile))
            for name, s in (("rules", self.rules.score(d)), ("nbm", self.nbm.score(d)))
        }
        return self

    def _parts(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.rules.score(df) / self.ref_["rules"], self.nbm.score(df) / self.ref_["nbm"]

    def score(self, df: pd.DataFrame) -> np.ndarray:
        r, n = self._parts(df)
        return np.maximum(r, n)

    def explain(self, df: pd.DataFrame) -> pd.Series:
        """Whichever part scores higher names the subsystem; a propulsion call
        from the rules is narrowed to the motor the model points at."""
        r, n = self._parts(df)
        er, en = self.rules.explain(df), self.nbm.explain(df)
        out = er.where(r > n, en)
        motor = en.fillna("").str.startswith("motor")
        return out.where(~((out == "propulsion") & motor), en)
