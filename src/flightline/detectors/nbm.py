"""Normal-behaviour model + CUSUM: the main detector.

Idea (analytical redundancy, as in aircraft FDIR and wind-turbine SCADA
monitoring): for each monitored channel, learn what it *should* read given the
operating context (payload, airspeed, climb rate, load, state of charge...).
The residual, measured minus expected, is close to zero-mean noise when the
part is healthy no matter how hard the vehicle is working. A fault shows up as
a persistent shift in one residual, and *which* residual shifts tells you
which component to inspect (isolation, the "I" in FDIR).

Residuals are turned into alarms with a one-sided CUSUM per channel, which is
the optimal sequential test for a mean shift and accumulates small persistent
evidence that a fixed threshold never sees. CUSUM is slow on a large sudden
jump (it has to climb from zero), so each channel also gets a Shewhart-style
check on a short EWMA of the residual. That is the classic combined
CUSUM-Shewhart scheme: CUSUM for small drifts, Shewhart for big steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..features import MOTORS, PHASES, recent_baseline
from .base import Detector

PHASE_COLS = [f"phase_{p}" for p in PHASES]
FLIGHT_CTX = ["airspeed_mean_10s", "climb_mps", "payload_kg", "ambient_c", "t_in_flight_s"]


@dataclass(frozen=True)
class Channel:
    target: str
    context: tuple[str, ...]
    sign: int  # +1: alarm on upward shift, -1: downward, 0: both
    component: str


def default_channels() -> list[Channel]:
    ch: list[Channel] = []
    motor_ctx = ("cmd_mean", "battery_v", *FLIGHT_CTX, *PHASE_COLS)
    for j in MOTORS:
        ch.append(Channel(f"cmd_diff{j}", motor_ctx, 0, f"motor {j}"))
        ch.append(Channel(f"esc_diff{j}", ("current_mean_60s", *motor_ctx), +1, f"motor {j}"))
    vibe_ctx = ("cmd_mean", "airspeed_mean_10s", "payload_kg", "climb_mps", *PHASE_COLS)
    for axis in "xyz":
        ch.append(Channel(f"vibe_{axis}", vibe_ctx, +1, "propulsion"))
    ch.append(Channel("att_err_deg", vibe_ctx, +1, "propulsion"))
    ch.append(
        Channel(
            "r_apparent_mohm",
            ("battery_a", "current_mean_60s", "soc_fc", "ambient_c", "t_in_flight_s"),
            +1,
            "battery",
        )
    )
    gps_ctx = ("gps_hdop", "gps_sats", "groundspeed_mps", "climb_mps")
    ch.append(Channel("gps_innov_ratio", gps_ctx, +1, "gps"))
    ch.append(Channel("gps_hdop", ("gps_sats", "t_in_flight_s"), +1, "gps"))
    ch.append(Channel("gps_sats", ("t_in_flight_s",), -1, "gps"))
    return ch


try:  # numba makes the CUSUM recursion ~100x faster; plain Python still works
    from numba import njit
except ImportError:  # pragma: no cover

    def njit(f):
        return f


@njit
def _cusum(z, starts, k):
    out = np.empty_like(z)
    s = 0.0
    for i in range(z.shape[0]):
        if starts[i]:
            s = 0.0
        s = max(0.0, s + z[i] - k)
        out[i] = s
    return out


@njit
def _ewma(z, starts, alpha):
    out = np.empty_like(z)
    s = 0.0
    for i in range(z.shape[0]):
        if starts[i]:
            s = z[i]
        else:
            s = alpha * z[i] + (1.0 - alpha) * s
        out[i] = s
    return out


def _flight_starts(flight_ids) -> np.ndarray:
    fid = np.asarray(flight_ids)
    starts = np.ones(len(fid), dtype=np.bool_)
    starts[1:] = fid[1:] != fid[:-1]
    return starts


def ewma_z_by_flight(z: np.ndarray, flight_ids: np.ndarray, alpha: float) -> np.ndarray:
    return _ewma(np.asarray(z, dtype=np.float64), _flight_starts(flight_ids), float(alpha))


def cusum_by_flight(z: np.ndarray, flight_ids: np.ndarray, k: float) -> np.ndarray:
    """One-sided upper CUSUM S_t = max(0, S_{t-1} + z_t - k), reset at every flight."""
    return _cusum(np.asarray(z, dtype=np.float64), _flight_starts(flight_ids), float(k))


class NBMCusumDetector(Detector):
    name = "NBM + CUSUM"

    def __init__(
        self,
        channels=None,
        k: float = 0.5,
        shewhart_alpha: float | None = 0.3,
        baseline_flights: int = 5,
        baseline: str = "phase",
        baseline_method: str = "trend",
        ref_quantile: float = 0.99,
        use_model: bool = True,
        seed: int = 0,
    ):
        """`baseline`: "phase" (default), "flight" or "none". `baseline_method`:
        "trend" (default) projects the airframe's last few flights one step ahead
        with a Theil-Sen line, so slow wear is absorbed into the expected value
        instead of piling up in the CUSUM; "median" holds it flat. `shewhart_alpha=None`
        turns the Shewhart path off and `use_model=False` replaces the LightGBM
        models with a constant (the training median); both exist for ablations."""
        self.channels = channels or default_channels()
        self.k = k
        self.shewhart_alpha = shewhart_alpha
        self.baseline_flights = baseline_flights
        self.baseline = baseline
        self.baseline_method = baseline_method
        self.ref_quantile = ref_quantile
        self.use_model = use_model
        self.seed = seed

    # -- fitting -----------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> NBMCusumDetector:
        self.models_: dict[str, lgb.LGBMRegressor] = {}
        self.medians_ = df[[c.target for c in self.channels]].median()
        if not self.use_model:
            self.calibrate(df)
            return self
        for ch in self.channels:
            m = lgb.LGBMRegressor(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.9,
                random_state=self.seed,
                verbose=-1,
            )
            m.fit(df[list(ch.context)], df[ch.target])
            self.models_[ch.target] = m
        self.calibrate(df)  # provisional; call again on held-out healthy flights
        return self

    def calibrate(self, df: pd.DataFrame, healthy_flights=None) -> NBMCusumDetector:
        """Set residual scales and per-channel CUSUM references from healthy flights.

        Must be called on airframes the models were *not* trained on: in-sample
        residuals of a boosted model are optimistically small, and scales taken
        from them make every new airframe look anomalous.
        """
        # Baselines need each airframe's full history, so compute residuals on
        # every flight first and only then keep the healthy ones.
        res = self._centred_residuals(df)
        if healthy_flights is not None:
            keep = df.flight_id.isin(set(healthy_flights)).to_numpy()
            df, res = df[keep], res[keep]
        med = res.median()
        self.scale_ = ((res - med).abs().median() * 1.4826).clip(lower=1e-6)
        # Per-channel CUSUM reference: the 99th percentile of the per-flight
        # maximum on healthy flights. Dividing by it gives every channel the
        # same chance of a false alarm, so an autocorrelated channel (GPS HDOP
        # wanders slowly with satellite geometry) cannot dominate the max.
        fid = df.flight_id.to_numpy()
        cus = self._cusums(df, res)
        self.cusum_ref_ = cus.groupby(fid).max().quantile(self.ref_quantile).clip(lower=1.0)
        if self.shewhart_alpha is not None:
            shw = self._shewhart(df, res)
            self.shewhart_ref_ = shw.groupby(fid).max().quantile(self.ref_quantile).clip(lower=1.0)
        return self

    def _raw_residuals(self, df: pd.DataFrame) -> pd.DataFrame:
        r = {}
        for ch in self.channels:
            if self.use_model:
                pred = self.models_[ch.target].predict(df[list(ch.context)])
            else:
                pred = self.medians_[ch.target]
            r[ch.target] = df[ch.target].to_numpy() - pred
        return pd.DataFrame(r, index=df.index)

    def flight_baselines(self, df: pd.DataFrame, raw: pd.DataFrame | None = None) -> pd.DataFrame:
        """Each airframe's recent normal residual, row-aligned with `df`.

        Airframes differ (CG, motor batch) and parts age slowly. Judging a flight
        against the same vehicle's last few sorties removes both, so the
        in-flight detector reacts to *changes*, while the slow drift itself is
        tracked separately by the prognostics module. Only earlier flights are
        used, and a logged repair starts the baseline over.

        The baseline is kept per flight phase: an off-centre CG loads one motor
        harder in the climb than in the hover, and the ESCs are still warming up
        during the climb, so one number per flight leaves a phase-shaped
        residual that the CUSUM would slowly add up.
        """
        raw = self._raw_residuals(df) if raw is None else raw
        if self.baseline == "none":
            return pd.DataFrame(0.0, index=df.index, columns=raw.columns)
        base = recent_baseline(
            raw, df, self.baseline_flights, by_phase=self.baseline == "phase", method=self.baseline_method
        )
        return base.fillna(0.0)

    def _centred_residuals(self, df: pd.DataFrame) -> pd.DataFrame:
        raw = self._raw_residuals(df)
        return raw - self.flight_baselines(df, raw)

    # -- scoring -----------------------------------------------------------------
    def residuals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardised residuals, sign-adjusted so that positive = worse."""
        res = self._centred_residuals(df) / self.scale_
        for ch in self.channels:
            if ch.sign < 0:
                res[ch.target] = -res[ch.target]
        return res

    def _cusums(self, df: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
        fid = df.flight_id.to_numpy()
        out = {}
        z = res / self.scale_
        for ch in self.channels:
            zc = z[ch.target].to_numpy()
            if ch.sign < 0:
                zc = -zc
            up = cusum_by_flight(zc, fid, self.k)
            if ch.sign == 0:
                up = np.maximum(up, cusum_by_flight(-zc, fid, self.k))
            out[ch.target] = up
        return pd.DataFrame(out, index=df.index)

    def _shewhart(self, df: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
        """Short EWMA of the standardised residual, sign-adjusted (|.| if two-sided)."""
        fid = df.flight_id.to_numpy()
        out = {}
        z = res / self.scale_
        for ch in self.channels:
            e = ewma_z_by_flight(z[ch.target].to_numpy(), fid, self.shewhart_alpha)
            out[ch.target] = np.abs(e) if ch.sign == 0 else ch.sign * e
        return pd.DataFrame(out, index=df.index)

    def channel_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-channel score; 1.0 = the 99th-percentile healthy flight on that channel."""
        res = self._centred_residuals(df)
        cus = self._cusums(df, res) / self.cusum_ref_
        if self.shewhart_alpha is None:
            return cus
        shw = self._shewhart(df, res) / self.shewhart_ref_
        return np.maximum(cus, shw)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.channel_scores(df).max(axis=1).to_numpy()

    def explain(self, df: pd.DataFrame) -> pd.Series:
        comp = {c.target: c.component for c in self.channels}
        return self.channel_scores(df).idxmax(axis=1).map(comp)
