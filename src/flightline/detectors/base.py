"""Shared detector interface and alarm logic.

Every detector turns a telemetry frame into one anomaly score per row (higher
means more abnormal). Turning scores into alarms is identical for all of them,
so model comparisons differ only in the score, never in the alarm plumbing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ..sim.vehicle import DT


class Detector(ABC):
    name: str = "detector"

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> Detector:
        """Fit on healthy telemetry only."""

    @abstractmethod
    def score(self, df: pd.DataFrame) -> np.ndarray:
        """One score per row, computed causally within each flight."""

    def explain(self, df: pd.DataFrame) -> pd.Series | None:
        """Optional: the component most responsible for the score at each row."""
        return None


def ewma_by_flight(values: np.ndarray, flight_ids: pd.Series, halflife_s: float) -> np.ndarray:
    """Causal exponential smoothing that restarts at every flight."""
    s = pd.Series(values, index=flight_ids.index)
    return (
        s.groupby(flight_ids.to_numpy(), sort=False)
        .transform(lambda x: x.ewm(halflife=halflife_s / DT, adjust=False).mean())
        .to_numpy()
    )


def alarm_mask(
    score: np.ndarray, flight_ids: pd.Series, threshold: float, persist_s: float = 2.0
) -> np.ndarray:
    """True where the score has been above threshold for `persist_s` seconds.

    The persistence requirement is the usual debounce used on aircraft: one
    noisy sample should not page a pilot or ground a vehicle.
    """
    k = max(round(persist_s / DT), 1)
    above = pd.Series(score > threshold, index=flight_ids.index).astype(np.int8)
    run = above.groupby(flight_ids.to_numpy(), sort=False).transform(
        lambda x: x.rolling(k, min_periods=k).sum()
    )
    return run.to_numpy() >= k


def first_alarm_times(
    mask: np.ndarray, flight_ids: pd.Series, t_s: pd.Series, after: pd.Series | None = None
) -> pd.Series:
    """Time of the first alarm in each flight (NaN if none).

    If `after` (flight_id -> time) is given, only alarms at or after that time count.
    """
    d = pd.DataFrame({"flight_id": flight_ids.to_numpy(), "t": t_s.to_numpy(), "a": mask})
    if after is not None:
        d = d[d.t >= d.flight_id.map(after).fillna(-np.inf)]
    hit = d[d.a]
    return hit.groupby("flight_id").t.min()


def alarm_episodes(
    mask: np.ndarray, flight_ids: pd.Series, t_s: pd.Series, merge_s: float = 30.0
) -> pd.DataFrame:
    """Collapse alarm rows into episodes (start, end) per flight."""
    d = pd.DataFrame({"flight_id": flight_ids.to_numpy(), "t": t_s.to_numpy(), "a": mask})
    d = d[d.a]
    rows = []
    for fid, grp in d.groupby("flight_id", sort=False):
        ts = grp.t.to_numpy()
        start = prev = ts[0]
        for x in ts[1:]:
            if x - prev > merge_s:
                rows.append((fid, start, prev))
                start = x
            prev = x
        rows.append((fid, start, prev))
    return pd.DataFrame(rows, columns=["flight_id", "start_s", "end_s"])
