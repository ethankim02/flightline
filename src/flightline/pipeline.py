"""End-to-end experiment: simulate -> features -> detectors -> evaluation -> prognostics.

    python -m flightline.pipeline          # holdout fleets -> artifacts/, results/metrics.json
    python -m flightline.pipeline --dev    # development fleets -> artifacts/dev/, results/dev/

Every design choice (detector settings, alarm levels, which variants to keep)
was made on the development fleets. The holdout fleets use seeds that were
not simulated until the configuration was frozen, and are the numbers quoted
in the README. Pooled numbers carry 95 % intervals from resampling airframes.
The first seed's outputs also feed the dashboard and the figures.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .detectors import (
    AutoencoderDetector,
    HybridDetector,
    IsolationForestDetector,
    NBMCusumDetector,
    ThresholdDetector,
)
from .detectors.threshold import HARD_GATES
from .evaluate import (
    DETECTION_STATS,
    END_OF_LIFE,
    MIN_WARNING_S,
    calibrate_threshold,
    cluster_bootstrap,
    evaluate_detections,
    normal_flights,
    normal_sorties,
    operating_curve,
    persistent_score,
    recall_at_alarm_rate,
    review_top_sorties,
    split_airframes,
    summarise,
    training_rows,
)
from .features import build_features, maintenance_epochs
from .prognostics import (
    CostModel,
    PrognosticsPolicy,
    best_fixed_interval,
    best_ir_level,
    flight_residual_medians,
    flown_on_removed_part,
    health_indicators,
    score_fixed_interval,
    score_fixed_motors_ir_packs,
    score_model_motors_ir_packs,
    score_policy,
    score_run_to_failure,
)
from .sim import FleetConfig, simulate_fleet

TARGET_FALSE_ALARM = 0.02  # share of normal sorties allowed to raise any alarm
STRICT_FALSE_ALARM = 0.005  # a stricter budget, e.g. for an alarm that aborts the mission
REVIEW_TOP_K = 10  # calibration sorties an analyst replays before an alarm level is signed off
POLICIES = [
    "condition_based",  # health indicators for motors and packs
    "model_motors_ir_packs",  # health indicators for motors, charger resistance for packs
    "fixed_motors_ir_packs",  # motors swapped by age, packs retired by charger resistance
    "fixed_interval",  # motors by age, packs by cycle count
    "run_to_failure",
]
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


DEV_SEEDS = [7, 11, 23, 42, 101, 2024]
# Fleets 1001-1006 were the holdout for the first version of the simulator.
# The simulator changed after they had been seen, so they count as development
# data now and a fresh set is held out.
HOLDOUT_SEEDS = [2001, 2002, 2003, 2004, 2005, 2006]


def make_detectors(seed: int):
    return [
        ThresholdDetector(as_shipped=True),
        ThresholdDetector(),
        ThresholdDetector(tuned=True),
        IsolationForestDetector(seed=seed),
        AutoencoderDetector(seed=seed),
        NBMCusumDetector(seed=seed),
    ]


def prepare(seed: int, split_seed: int = 0):
    """Simulate one fleet and build features. Shared with scripts/ablations.py."""
    tel, flights = simulate_fleet(FleetConfig(seed=seed))
    feat = build_features(tel, flights)
    del tel
    flights["maint_epoch"] = maintenance_epochs(flights)
    sp = split_airframes(flights.airframe_id.unique(), seed=split_seed)
    return feat, flights, sp


def run_detector(det, feat, flights, sp, seed: int, review_k: int | None = None):
    """Fit, calibrate on calib airframes, score test airframes. Returns (per-flight table, extras)."""
    review_k = REVIEW_TOP_K if review_k is None else review_k
    train = training_rows(feat, flights, sp.train)
    calib = feat[feat.airframe_id.isin(sp.calib)]
    test = feat[feat.airframe_id.isin(sp.test)]
    calib_normal = normal_flights(flights, sp.calib)
    det.fit(train)

    def calibrate(normal):
        if isinstance(det, NBMCusumDetector):
            det.calibrate(calib, normal)
        if isinstance(det, (ThresholdDetector, HybridDetector)):
            det.calibrate(calib, normal, TARGET_FALSE_ALARM)
        return persistent_score(det.score(calib), calib.flight_id)

    reviewed = calib_normal
    if getattr(det, "as_shipped", False):
        thr = thr_strict = 1.0
    else:
        pc = calibrate(calib_normal)
        reviewed = review_top_sorties(pc, calib.flight_id, calib_normal, flights, review_k)
        if len(reviewed) < len(calib_normal):
            pc = calibrate(reviewed)
        thr = calibrate_threshold(pc, calib.flight_id, reviewed, TARGET_FALSE_ALARM)
        thr_strict = calibrate_threshold(pc, calib.flight_id, reviewed, STRICT_FALSE_ALARM)
    if isinstance(det, ThresholdDetector) and det.tuned:
        det.set_level(thr)  # enforces the hard gates from here on
    pt = persistent_score(det.score(test), test.flight_id)
    explain = det.explain(test)
    test_normal = normal_flights(flights, sp.test)
    out = evaluate_detections(pt, test, flights, thr, explain, normal_ids=test_normal)
    strict = evaluate_detections(pt, test, flights, thr_strict, normal_ids=test_normal)
    out["detected_strict"] = strict.detected.to_numpy()
    out["any_alarm_strict"] = strict.any_alarm.to_numpy()
    out["seed"] = seed
    if isinstance(det, ThresholdDetector) and det.tuned:
        det.set_level(thr_strict)
        strict = evaluate_detections(
            persistent_score(det.score(test), test.flight_id),
            test,
            flights,
            thr_strict,
            normal_ids=test_normal,
        )
        out["detected_strict"] = strict.detected.to_numpy()
        out["any_alarm_strict"] = strict.any_alarm.to_numpy()
        det.set_level(thr)
    extra = {
        "threshold": thr,
        "threshold_strict": thr_strict,
        "pscore": pt,
        "test": test,
        "calib_reviewed_out": len(calib_normal) - len(reviewed),
    }
    return out, extra


def run_seed(seed: int, out_dir: Path, split_seed: int = 0, keep_dashboard: bool = False, log=print) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    feat, flights, sp = prepare(seed, split_seed)
    log(f"[seed {seed}] simulated {len(flights)} flights, {len(feat):,} rows ({time.time() - t0:.0f}s)")
    test_flights = flights[flights.airframe_id.isin(sp.test)]

    detection, curves, per_flight, scores = {}, [], [], {}
    for det in make_detectors(seed):
        t1 = time.time()
        out, extra = run_detector(det, feat, flights, sp, seed)
        summ = summarise(out)
        summ["threshold"] = extra["threshold"]
        detection[det.name] = summ
        curves.append(operating_curve(out).assign(detector=det.name))
        per_flight.append(out.assign(detector=det.name))
        scores[det.name] = (extra["pscore"], extra["threshold"])
        log(
            f"  {det.name:<17} recall {summ['recall']:.2f}  alarms on normal sorties "
            f"{summ['normal_alarm_rate']:.3f}  delay {summ['median_delay_s']:.0f}s  ({time.time() - t1:.0f}s)"
        )
        if isinstance(det, NBMCusumDetector):
            nbm = det
        if det.name == "Tuned limits":
            tuned = det
    test = extra["test"]

    # --- prognostics ----------------------------------------------------------
    pf = flight_residual_medians(nbm, feat)
    hi = health_indicators(pf)
    cost = CostModel()
    calib_normal = normal_flights(flights, sp.calib)
    policy = PrognosticsPolicy().calibrate(hi[hi.index.isin(set(calib_normal))])
    policy.tune(hi[hi.airframe_id.isin(sp.calib)], flights[flights.airframe_id.isin(sp.calib)], cost)
    status = policy.run(hi[hi.airframe_id.isin(sp.test)])
    cbm = score_policy(status, test_flights, cost)
    # Schedules and the charger level are chosen on the *training* airframes.
    train_flights = flights[flights.airframe_id.isin(sp.train)]
    intervals = best_fixed_interval(train_flights, cost)
    ir_level = best_ir_level(train_flights, cost)
    scored = [
        cbm,
        score_model_motors_ir_packs(status, test_flights, cost, ir_level),
        score_fixed_motors_ir_packs(test_flights, cost, intervals[0], ir_level),
        score_fixed_interval(test_flights, cost, *intervals),
        score_run_to_failure(test_flights, cost),
    ]
    per_af = pd.concat(
        [x["per_airframe"].assign(policy=name, seed=seed) for name, x in zip(POLICIES, scored)]
    )
    prognostics = {name: _strip(x) for name, x in zip(POLICIES, scored)}
    prognostics["alert_level"] = policy.alert_level
    prognostics["alert_multiplier"] = policy.multiplier_
    log(
        f"  prognostics: prevented {cbm['prevented']}/{cbm['failures_total']}, "
        f"lead {cbm['median_lead_flights']} flights, removals {cbm['removals_total']} "
        f"({cbm['useless_removals']} useless), fixed intervals {intervals}, charger level {ir_level:.1f} mOhm"
    )
    outcomes = pd.concat([x["outcomes"].assign(policy=name) for name, x in zip(POLICIES, scored)])

    # Sorties that the maintenance policy would have flown on a new part.
    replaced = set(flown_on_removed_part(cbm["removals"], test_flights))
    per_flight = [t.assign(flown_on_removed_part=t.flight_id.isin(replaced)) for t in per_flight]

    # --- save -----------------------------------------------------------------
    pd.concat(curves).to_csv(out_dir / "operating_curves.csv", index=False)
    pd.concat(per_flight).to_csv(out_dir / "detections.csv", index=False)
    status.to_csv(out_dir / "maintenance_status.csv", index=False)
    outcomes.to_csv(out_dir / "prognostics_outcomes.csv", index=False)
    per_af.to_csv(out_dir / "maintenance_cost_by_airframe.csv", index=False)
    flights.to_parquet(out_dir / "flights.parquet", index=False)
    hi.reset_index(names="flight_id").to_parquet(out_dir / "health_indicators.parquet", index=False)
    if keep_dashboard:
        dash = test[DASHBOARD_COLS].copy()
        nb_scores = nbm.channel_scores(test)
        dash["nbm_score"] = scores["NBM + CUSUM"][0]
        dash["nbm_channel"] = nb_scores.idxmax(axis=1).to_numpy()
        dash["limits_score"] = scores["Tuned limits"][0]
        for c in dash.select_dtypes("float64").columns:
            dash[c] = dash[c].astype("float32")
        dash.to_parquet(out_dir / "dashboard_telemetry.parquet", index=False, compression="zstd")
        thresholds = {
            "nbm_threshold": scores["NBM + CUSUM"][1],
            "limits_threshold": scores["Tuned limits"][1],
            # GPS test ratio at which the tuned GPS rule alone reaches the alarm level
            "limits_gps_level": float(
                min(
                    0.8 * tuned.scale_["gps_innov_ratio"] * scores["Tuned limits"][1],
                    HARD_GATES["gps_innov_ratio"],
                )
            ),
        }
        (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    result = {
        "seed": seed,
        "split": {"train": sp.train, "calib": sp.calib, "test": sp.test},
        "detection": detection,
        "prognostics": prognostics,
        "fixed_intervals": {"motor": intervals[0], "battery": intervals[1]},
        "charger_ir_level_mohm": ir_level,
        "runtime_s": time.time() - t0,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=_json))
    result["_per_flight"] = pd.concat(per_flight)
    result["_per_airframe_cost"] = per_af
    result["_outcomes"] = outcomes.assign(seed=seed)
    return result


def load_seed(seed_dir: Path) -> dict:
    """A run_seed() result rebuilt from the files it wrote."""
    r = json.loads((seed_dir / "metrics.json").read_text())
    r["_per_flight"] = pd.read_csv(seed_dir / "detections.csv")
    r["_per_airframe_cost"] = pd.read_csv(seed_dir / "maintenance_cost_by_airframe.csv")
    r["_outcomes"] = pd.read_csv(seed_dir / "prognostics_outcomes.csv").assign(seed=r["seed"])
    return r


def _strip(x: dict) -> dict:
    return {k: v for k, v in x.items() if k not in ("per_airframe", "outcomes", "removals")}


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def strict_json(obj) -> str:
    """JSON that other parsers accept: NaN and infinities become null.

    Python's json writes NaN as a bare token, which is not valid JSON. A
    missing value here means "undefined" (e.g. no detection, so no delay).
    """

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        return o

    return json.dumps(clean(obj), indent=2, default=_json, allow_nan=False)


PAIRED_DETECTORS = [("NBM + CUSUM", "Tuned limits"), ("NBM + CUSUM", "Autoencoder")]
PAIRED_POLICIES = [
    ("model_motors_ir_packs", "fixed_motors_ir_packs"),
    ("model_motors_ir_packs", "fixed_interval"),
    ("model_motors_ir_packs", "run_to_failure"),
]


def aggregate(results: list[dict], n_boot: int = 2000) -> dict:
    """Pool every seed's test airframes and report 95 % intervals from resampling airframes."""
    det = pd.concat([r["_per_flight"] for r in results], ignore_index=True)
    agg: dict = {"seeds": [r["seed"] for r in results], "detection": {}, "prognostics": {}}
    for name, t in det.groupby("detector", sort=False):
        s = summarise(t)
        for k, fn in DETECTION_STATS.items():
            s[f"{k}_ci"] = cluster_bootstrap(t, fn, n_boot=n_boot)
        # Every sortie without an in-flight fault, once the maintenance policy
        # has pulled the parts it flagged (flights on a removed part are dropped).
        kept = t[(t.event == "none") & ~t.flown_on_removed_part]
        s["no_fault_alarm_rate_with_maintenance"] = float(kept.any_alarm.mean())
        s["no_fault_alarm_rate_with_maintenance_ci"] = cluster_bootstrap(
            kept, lambda x: x.any_alarm.mean(), n_boot=n_boot
        )
        s["degraded_alarm_rate_with_maintenance"] = float(kept[kept.condition == "degraded"].any_alarm.mean())
        s["healthy_alarm_rate_ci"] = cluster_bootstrap(
            t[(t.event == "none") & (t.condition == "healthy")], lambda x: x.any_alarm.mean(), n_boot=n_boot
        )
        s["recall_strict"] = float(t[t.inflight_event].detected_strict.mean())
        s["normal_alarm_rate_strict"] = float(normal_sorties(t).any_alarm_strict.mean())
        s["per_seed_normal_alarm_rate"] = [
            float(normal_sorties(g).any_alarm.mean()) for _, g in t.groupby("seed")
        ]
        s["recall_at_alarm_rate"] = {}
        for rate in (0.005, 0.02, 0.05, 0.10):
            s["recall_at_alarm_rate"][str(rate)] = {
                "recall": recall_at_alarm_rate(t, rate),
                "ci": cluster_bootstrap(t, lambda x, r=rate: recall_at_alarm_rate(x, r), n_boot=n_boot // 4),
                "per_seed": [recall_at_alarm_rate(g, rate) for _, g in t.groupby("seed")],
            }
        agg["detection"][name] = s

    # Paired comparison: the same resampled airframes score both detectors, so
    # the shared fleet-to-fleet variation cancels out of the difference.
    agg["detection_paired"] = {}
    for a, b in PAIRED_DETECTORS:
        pair = det[det.detector.isin([a, b])]
        if pair.detector.nunique() < 2:
            continue
        out = {}
        for rate in (0.005, 0.02, 0.05):

            def diff(x, r=rate, a=a, b=b):
                return recall_at_alarm_rate(x[x.detector == a], r) - recall_at_alarm_rate(
                    x[x.detector == b], r
                )

            out[str(rate)] = {
                "difference": diff(pair),
                "ci": cluster_bootstrap(pair, diff, n_boot=n_boot // 4),
            }
        agg["detection_paired"][f"{a} - {b}"] = out

    cost = pd.concat([r["_per_airframe_cost"] for r in results], ignore_index=True)
    wide = cost.pivot_table(index=["seed", "airframe_id"], columns="policy", values="cost").reset_index()
    n = cost[cost.policy == "run_to_failure"].set_index(["seed", "airframe_id"]).n_flights
    wide["n_flights"] = wide.set_index(["seed", "airframe_id"]).index.map(n)

    def per100(pol):
        return lambda t: 100 * t[pol].sum() / t.n_flights.sum()

    leads = pd.concat([r["_outcomes"] for r in results], ignore_index=True)
    for pol in POLICIES:
        c = cost[cost.policy == pol]
        out = leads[(leads.policy == pol) & leads.prevented.astype(bool)]
        agg["prognostics"][pol] = {
            "failures_total": int(c.failures.sum()),
            "prevented": int(c.prevented.sum()),
            "removals": int(c.removals.sum()),
            "defective_removals": int(c.defective_removals.sum()),
            "useless_removals": int(c.useless_removals.sum()),
            "cost_per_100_flights": float(100 * c.cost.sum() / c.n_flights.sum()),
            "cost_per_100_flights_ci": cluster_bootstrap(wide, per100(pol), n_boot=n_boot),
            "median_lead_flights_motor": float(
                out[out.component.str.startswith("motor")].lead_flights.astype(float).median()
            ),
            "median_lead_flights_battery": float(
                out[out.component == "battery"].lead_flights.astype(float).median()
            ),
        }
        for comp in ("motor", "battery"):
            o = leads[(leads.policy == pol) & leads.component.str.startswith(comp)]
            agg["prognostics"][pol][f"prevented_{comp}"] = f"{int(o.prevented.astype(bool).sum())}/{len(o)}"
        if pol not in ("condition_based", "run_to_failure"):
            agg["prognostics"][pol]["saving_of_condition_based_per_100_ci"] = cluster_bootstrap(
                wide,
                lambda t, p=pol: 100 * (t[p].sum() - t.condition_based.sum()) / t.n_flights.sum(),
                n_boot=n_boot,
            )
    agg["prognostics_paired"] = {}
    for a, b in PAIRED_POLICIES:
        if a in wide and b in wide:
            agg["prognostics_paired"][f"{a} - {b}"] = {
                "difference_per_100": float(100 * (wide[a].sum() - wide[b].sum()) / wide.n_flights.sum()),
                "ci": cluster_bootstrap(
                    wide,
                    lambda t, a=a, b=b: 100 * (t[a].sum() - t[b].sum()) / t.n_flights.sum(),
                    n_boot=n_boot,
                ),
            }
    leads = leads[leads.policy == "condition_based"]

    # Do the two layers miss the same end-of-life failures?
    caught_on_ground = set(zip(leads.seed, leads.flight_id.where(leads.prevented.astype(bool))))
    for name, t in det.groupby("detector", sort=False):
        eol = t[t.event.isin(END_OF_LIFE)]
        ground = [(sd, f) in caught_on_ground for sd, f in zip(eol.seed, eol.flight_id)]
        warned = (eol.detected & (eol.lead_s >= MIN_WARNING_S)).to_numpy()
        agg["detection"][name]["end_of_life_missed_by_both"] = int((~warned & ~np.array(ground)).sum())
    agg["fixed_intervals"] = [r["fixed_intervals"] for r in results]
    agg["charger_ir_level_mohm"] = [r.get("charger_ir_level_mohm") for r in results]
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev", action="store_true", help="development fleets instead of the holdout")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--results", default=None)
    ap.add_argument(
        "--aggregate-only", action="store_true", help="re-pool saved per-seed outputs without rerunning"
    )
    args = ap.parse_args(argv)
    args.seeds = args.seeds or (DEV_SEEDS if args.dev else HOLDOUT_SEEDS)
    out = Path(args.out or ("artifacts/dev" if args.dev else "artifacts"))
    args.results = args.results or ("results/dev/metrics.json" if args.dev else "results/metrics.json")
    if args.aggregate_only:
        results = [load_seed(out / f"seed_{s}") for s in args.seeds]
    else:
        results = [run_seed(s, out / f"seed_{s}", keep_dashboard=(i == 0)) for i, s in enumerate(args.seeds)]
    per_seed = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    summary = {"aggregate": aggregate(results), "per_seed": per_seed}
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(strict_json(summary))
    print(f"wrote {args.results}")


if __name__ == "__main__":
    main()
