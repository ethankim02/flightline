"""Baselines 1 and 2: generic unsupervised models on trailing-window features.

Both see the same 10-second window statistics. They know nothing about the
physics, which is the comparison we want: how far does a generic anomaly
detector get, and what does domain structure add on top?

Either model can first centre each channel on the same per-airframe,
per-phase recent baseline the main detector uses (`centre=True`), so that
airframe-to-airframe spread doesn't set the false-alarm level on its own.
That helps the Isolation Forest and hurts the autoencoder, which learns the
spread from raw windows and loses some of the fault signal when the baseline
is subtracted (see results/ablations.md). Each one defaults to the input it
does better with, so neither baseline is handicapped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..features import WINDOW_CHANNELS, WINDOW_CONTEXT, recent_baseline, window_features
from .base import Detector, ewma_by_flight


class _CentredWindows:
    centre: bool = True

    def _windows(self, df: pd.DataFrame, fitting: bool = False) -> pd.DataFrame:
        if not self.centre:
            return window_features(df)
        vals = df[WINDOW_CHANNELS]
        if fitting:
            self.fill_ = vals.median()
        # first flight after a repair has no history: fall back to the fleet median
        base = recent_baseline(vals, df, method="trend").fillna(self.fill_)
        light = df[["flight_id", *WINDOW_CONTEXT]].copy()
        light[WINDOW_CHANNELS] = vals - base
        return window_features(light)


class IsolationForestDetector(_CentredWindows, Detector):
    name = "Isolation Forest"

    def __init__(
        self,
        n_estimators: int = 200,
        max_samples: int = 4096,
        smooth_s: float = 5.0,
        centre: bool = True,
        seed: int = 0,
    ):
        self.centre = centre
        self.model = IsolationForest(
            n_estimators=n_estimators, max_samples=max_samples, random_state=seed, n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.smooth_s = smooth_s

    def fit(self, df: pd.DataFrame) -> IsolationForestDetector:
        x = self._windows(df, fitting=True)
        self.columns_ = list(x.columns)
        self.model.fit(self.scaler.fit_transform(x))
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        x = self.scaler.transform(self._windows(df)[self.columns_])
        raw = -self.model.score_samples(x)
        return ewma_by_flight(raw, df.flight_id, self.smooth_s)


class AutoencoderDetector(_CentredWindows, Detector):
    """Dense autoencoder on window features; score = reconstruction error.

    Learn to reconstruct normal operation through a narrow middle layer, flag
    what it cannot reconstruct. Trained until the held-out loss stops
    improving. scikit-learn keeps the dependency footprint small.
    """

    name = "Autoencoder"

    def __init__(
        self,
        hidden=(48, 12, 48),
        max_rows: int = 120_000,
        smooth_s: float = 5.0,
        centre: bool = False,
        seed: int = 0,
    ):
        self.centre = centre
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="relu",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=400,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=seed,
        )
        self.scaler = StandardScaler()
        self.max_rows = max_rows
        self.smooth_s = smooth_s
        self.seed = seed

    def fit(self, df: pd.DataFrame) -> AutoencoderDetector:
        x = self._windows(df, fitting=True)
        self.columns_ = list(x.columns)
        z = self.scaler.fit_transform(x)
        if len(z) > self.max_rows:
            idx = np.random.default_rng(self.seed).choice(len(z), self.max_rows, replace=False)
            z = z[idx]
        self.model.fit(z, z)
        return self

    def _errors(self, df: pd.DataFrame) -> np.ndarray:
        z = self.scaler.transform(self._windows(df)[self.columns_])
        return (self.model.predict(z) - z) ** 2

    def score(self, df: pd.DataFrame) -> np.ndarray:
        raw = self._errors(df).mean(axis=1)
        return ewma_by_flight(raw, df.flight_id, self.smooth_s)
