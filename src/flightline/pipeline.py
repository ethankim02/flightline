"""End-to-end experiment: simulate -> features -> detectors -> evaluation -> prognostics.

    python -m flightline.pipeline --seeds 7 11 23 --out artifacts

Writes per-seed outputs under artifacts/seed_<n>/ and a combined
results/metrics.json. The first seed's outputs also feed the dashboard.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .detectors import AutoencoderDetector, IsolationForestDetector, NBMCusumDetector, ThresholdDetector
from .evaluate import (
    calibrate_threshold,
    evaluate_detections,
    operating_curve,
    persistent_score,
    split_airframes,
    summarise,
    training_rows,
)
from .features import build_features, maintenance_epochs
from .prognostics import (
    CostModel,
    PrognosticsPolicy,
    flight_residual_medians,
    health_indicators,
    score_fixed_interval,
    score_policy,
    score_run_to_failure,
)
from .sim import FleetConfig, simulate_fleet

TARGET_FALSE_ALARM = 0.02  # share of healthy sorties allowed to raise any alarm
DASHBOARD_COLS = [
    "airframe_id",
    "flight_id",
    "t_s",
    "phase",
    "battery_v",
    "battery_a",
    "r_apparent_mohm",
    "vibe_x",
    "vibe_y",
    "vibe_z",
    "gps_innov_ratio",
    "gps_hdop",
    "gps_sats",
    "att_err_deg",
    "motor1_cmd",
    "motor2_cmd",
    "motor3_cmd",
    "motor4_cmd",
    "esc1_temp_c",
    "esc2_temp_c",
    "esc3_temp_c",
    "esc4_temp_c",
]


def make_detectors(seed: int):
    return [
        ThresholdDetector(),
        IsolationForestDetector(seed=seed),
        AutoencoderDetector(seed=seed),
        NBMCusumDetector(seed=seed),
    ]


def run_seed(seed: int, out_dir: Path, split_seed: int = 0, keep_dashboard: bool = False, log=print) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    tel, flights = simulate_fleet(FleetConfig(seed=seed))
    feat = build_features(tel, flights)
    del tel
    flights["maint_epoch"] = maintenance_epochs(flights)
    sp = split_airframes(flights.airframe_id.unique(), seed=split_seed)
    log(f"[seed {seed}] simulated {len(flights)} flights, {len(feat):,} rows ({time.time() - t0:.0f}s)")

    train = training_rows(feat, flights, sp.train)
    calib = feat[feat.airframe_id.isin(sp.calib)]
    test = feat[feat.airframe_id.isin(sp.test)]
    calib_healthy = flights[flights.airframe_id.isin(sp.calib) & (flights.condition == "healthy")].flight_id
    test_flights = flights[flights.airframe_id.isin(sp.test)]

    detection, curves, per_flight, scores = {}, [], [], {}
    for det in make_detectors(seed):
        t1 = time.time()
        det.fit(train)
        if isinstance(det, NBMCusumDetector):
            det.calibrate(calib, calib_healthy)
        pc = persistent_score(det.score(calib), calib.flight_id)
        thr = calibrate_threshold(pc, calib.flight_id, calib_healthy, TARGET_FALSE_ALARM)
        raw = det.score(test)
        pt = persistent_score(raw, test.flight_id)
        out = evaluate_detections(pt, test, flights, thr, det.explain(test))
        summ = summarise(out, seed=seed)
        summ["threshold"] = thr
        detection[det.name] = summ
        curves.append(operating_curve(pt, test, flights).assign(detector=det.name))
        per_flight.append(out.assign(detector=det.name))
        scores[det.name] = (pt, thr)
        log(
            f"  {det.name:<17} recall {summ['event_recall']:.2f}  FA {summ['healthy_false_alarm_rate']:.3f}"
            f"  delay {summ['median_delay_s']:.0f}s  ({time.time() - t1:.0f}s)"
        )
        if isinstance(det, NBMCusumDetector):
            nbm = det

    # --- prognostics ----------------------------------------------------------
    pf = flight_residual_medians(nbm, feat)
    hi = health_indicators(pf)
    cost = CostModel()
    policy = PrognosticsPolicy().calibrate(hi[hi.index.isin(calib_healthy)])
    policy.tune(hi[hi.airframe_id.isin(sp.calib)], flights[flights.airframe_id.isin(sp.calib)], cost)
    status = policy.run(hi[hi.airframe_id.isin(sp.test)])
    cbm = score_policy(status, test_flights, cost)
    # Fixed interval: choose the best interval on the *training* airframes.
    train_flights = flights[flights.airframe_id.isin(sp.train)]
    grid = [5, 8, 10, 12, 15, 20, 25, 30]
    best_n = min(grid, key=lambda n: score_fixed_interval(train_flights, cost, n)["cost_per_100_flights"])
    prognostics = {
        "condition_based": {k: v for k, v in cbm.items() if k != "outcomes"},
        "fixed_interval": score_fixed_interval(test_flights, cost, best_n),
        "run_to_failure": score_run_to_failure(test_flights, cost),
        "alert_level": policy.alert_level,
        "alert_multiplier": policy.multiplier_,
    }
    log(
        f"  prognostics: prevented {cbm['prevented']}/{cbm['failures_total']}, "
        f"lead {cbm['median_lead_flights']} flights, false removals {cbm['false_removals']}"
    )

    # --- save -----------------------------------------------------------------
    pd.concat(curves).to_csv(out_dir / "operating_curves.csv", index=False)
    pd.concat(per_flight).to_csv(out_dir / "detections.csv", index=False)
    status.to_csv(out_dir / "maintenance_status.csv", index=False)
    cbm["outcomes"].to_csv(out_dir / "prognostics_outcomes.csv", index=False)
    flights.to_parquet(out_dir / "flights.parquet", index=False)
    hi.reset_index(names="flight_id").to_parquet(out_dir / "health_indicators.parquet", index=False)
    if keep_dashboard:
        dash = test[DASHBOARD_COLS].copy()
        nb_scores = nbm.channel_scores(test)
        dash["nbm_score"] = scores["NBM + CUSUM"][0]
        dash["nbm_channel"] = nb_scores.idxmax(axis=1).to_numpy()
        dash["limits_score"] = scores["Fixed limits"][0]
        for c in dash.select_dtypes("float64").columns:
            dash[c] = dash[c].astype("float32")
        dash.to_parquet(out_dir / "dashboard_telemetry.parquet", index=False, compression="zstd")
        thresholds = {
            "nbm_threshold": scores["NBM + CUSUM"][1],
            "limits_threshold": scores["Fixed limits"][1],
        }
        (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    result = {
        "seed": seed,
        "split": {"train": sp.train, "calib": sp.calib, "test": sp.test},
        "detection": detection,
        "prognostics": prognostics,
        "runtime_s": time.time() - t0,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=_json))
    return result


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def aggregate(results: list[dict]) -> dict:
    """Mean and range across seeds for the headline numbers."""
    agg: dict = {"seeds": [r["seed"] for r in results], "detection": {}, "prognostics": {}}
    keys = [
        "event_recall",
        "healthy_false_alarm_rate",
        "median_delay_s",
        "caught_before_failure",
        "median_lead_s",
        "isolation_accuracy",
        "false_alarms_per_100h",
    ]
    for name in results[0]["detection"]:
        agg["detection"][name] = {}
        for k in keys:
            vals = np.array([r["detection"][name][k] for r in results], dtype=float)
            agg["detection"][name][k] = {
                "mean": float(np.nanmean(vals)),
                "min": float(np.nanmin(vals)),
                "max": float(np.nanmax(vals)),
            }
        events = {}
        for r in results:
            for ev, d in r["detection"][name]["by_event"].items():
                e = events.setdefault(ev, {"n": 0, "detected": 0.0, "delays": []})
                e["n"] += d["n"]
                e["detected"] += d["recall"] * d["n"]
                e["delays"].append(d["median_delay_s"])
        agg["detection"][name]["by_event"] = {
            ev: {
                "n": e["n"],
                "recall": e["detected"] / e["n"],
                "median_delay_s": float(np.nanmedian(e["delays"])),
            }
            for ev, e in events.items()
        }
    for pol in ["condition_based", "fixed_interval", "run_to_failure"]:
        rows = [r["prognostics"][pol] for r in results]
        agg["prognostics"][pol] = {
            "failures_total": int(sum(x["failures_total"] for x in rows)),
            "prevented": int(sum(x["prevented"] for x in rows)),
            "cost_per_100_flights": float(np.mean([x["cost_per_100_flights"] for x in rows])),
        }
        if pol == "condition_based":
            agg["prognostics"][pol]["false_removals"] = int(sum(x["false_removals"] for x in rows))
            agg["prognostics"][pol]["median_lead_flights"] = float(
                np.nanmedian([x["median_lead_flights"] for x in rows])
            )
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 23])
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--results", default="results/metrics.json")
    args = ap.parse_args(argv)
    out = Path(args.out)
    results = [run_seed(s, out / f"seed_{s}", keep_dashboard=(i == 0)) for i, s in enumerate(args.seeds)]
    summary = {"aggregate": aggregate(results), "per_seed": results}
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(summary, indent=2, default=_json))
    print(f"wrote {args.results}")


if __name__ == "__main__":
    main()
