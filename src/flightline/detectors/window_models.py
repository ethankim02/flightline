"""Baselines 1 and 2: generic unsupervised models on trailing-window features.

Both see the same 10-second window statistics. They know nothing about the
physics, which is the comparison we want: how far does a generic anomaly
detector get, and what does domain structure add on top?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..features import window_features
from .base import Detector, ewma_by_flight


class IsolationForestDetector(Detector):
    name = "Isolation Forest"

    def __init__(
        self, n_estimators: int = 200, max_samples: int = 4096, smooth_s: float = 5.0, seed: int = 0
    ):
        self.model = IsolationForest(
            n_estimators=n_estimators, max_samples=max_samples, random_state=seed, n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.smooth_s = smooth_s

    def fit(self, df: pd.DataFrame) -> IsolationForestDetector:
        x = window_features(df)
        self.columns_ = list(x.columns)
        self.model.fit(self.scaler.fit_transform(x))
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        x = self.scaler.transform(window_features(df)[self.columns_])
        raw = -self.model.score_samples(x)
        return ewma_by_flight(raw, df.flight_id, self.smooth_s)


class AutoencoderDetector(Detector):
    """Dense autoencoder on window features; score = reconstruction error.

    Same idea as the convolutional autoencoder used for machine-sound anomaly
    detection (MIMII): learn to reconstruct normal operation, flag what it
    cannot reconstruct. scikit-learn keeps the dependency footprint small.
    """

    name = "Autoencoder"

    def __init__(self, hidden=(48, 12, 48), max_rows: int = 120_000, smooth_s: float = 5.0, seed: int = 0):
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="relu",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=60,
            early_stopping=True,
            random_state=seed,
        )
        self.scaler = StandardScaler()
        self.max_rows = max_rows
        self.smooth_s = smooth_s
        self.seed = seed

    def fit(self, df: pd.DataFrame) -> AutoencoderDetector:
        x = window_features(df)
        self.columns_ = list(x.columns)
        z = self.scaler.fit_transform(x)
        if len(z) > self.max_rows:
            idx = np.random.default_rng(self.seed).choice(len(z), self.max_rows, replace=False)
            z = z[idx]
        self.model.fit(z, z)
        return self

    def _errors(self, df: pd.DataFrame) -> np.ndarray:
        z = self.scaler.transform(window_features(df)[self.columns_])
        return (self.model.predict(z) - z) ** 2

    def score(self, df: pd.DataFrame) -> np.ndarray:
        raw = self._errors(df).mean(axis=1)
        return ewma_by_flight(raw, df.flight_id, self.smooth_s)
