"""Guards against the ways a time-series evaluation quietly cheats."""

import numpy as np
import pandas as pd

from flightline.detectors import NBMCusumDetector
from flightline.evaluate import split_airframes, training_rows
from flightline.features import build_features, window_features


def test_features_are_causal(small_fleet):
    """Corrupt everything after t=300 s in one flight: features before it must not move."""
    tel, flights = small_fleet
    fid = flights.flight_id.iloc[3]
    base = build_features(tel, flights)
    tel2 = tel.copy()
    future = (tel2.flight_id == fid) & (tel2.t_s > 300)
    num = tel2.select_dtypes("number").columns.drop("t_s")
    tel2.loc[future, num] = tel2.loc[future, num] * 3 + 7
    corrupted = build_features(tel2, flights)
    past = (base.flight_id == fid) & (base.t_s <= 300)
    cols = base.select_dtypes("number").columns
    pd.testing.assert_frame_equal(base.loc[past, cols], corrupted.loc[past, cols])
    w1, w2 = window_features(base), window_features(corrupted)
    pd.testing.assert_frame_equal(w1[past.to_numpy()], w2[past.to_numpy()])


def test_flights_do_not_leak_into_each_other(small_features):
    """Rolling windows restart at every flight."""
    feat, _ = small_features
    w = window_features(feat)
    first_rows = feat.groupby("flight_id").head(1).index
    assert (w.loc[first_rows, "battery_v__std"] == 0).all()


def test_airframe_split_is_disjoint_and_complete():
    ids = [f"FL-{i:02d}" for i in range(30)]
    sp = split_airframes(ids, seed=4)
    a, b, c = set(sp.train), set(sp.calib), set(sp.test)
    assert not (a & b or a & c or b & c)
    assert a | b | c == set(ids)


def test_training_rows_exclude_incidents_and_other_airframes(small_features):
    feat, flights = small_features
    rows = training_rows(feat, flights, ["FL-01", "FL-02"], max_flight_idx=6)
    used = flights[flights.flight_id.isin(rows.flight_id.unique())]
    assert set(used.airframe_id) <= {"FL-01", "FL-02"}
    assert (used.event == "none").all()
    assert (used.flight_idx < 6).all()


def test_baseline_uses_only_earlier_flights(small_features):
    """A flight's baseline must not change if that flight (or later ones) change."""
    feat, _flights = small_features
    det = NBMCusumDetector().fit(feat[feat.flight_idx < 4])
    b1 = det.flight_baselines(feat)
    feat2 = feat.copy()
    late = feat2.flight_idx >= 5
    feat2.loc[late, "vibe_x"] += 50
    b2 = det.flight_baselines(feat2)
    meta = feat.groupby("flight_id").flight_idx.first()
    early = meta[meta <= 5].index  # flight 5's baseline uses flights 0-4 only
    pd.testing.assert_frame_equal(b1.loc[early], b2.loc[early])
    assert not np.allclose(b1.loc[meta[meta == 6].index, "vibe_x"], b2.loc[meta[meta == 6].index, "vibe_x"])
