"""Which parts of the main detector and the maintenance policy actually matter?

    python scripts/ablations.py --seeds 7 11 23

Each row removes one piece and reruns the same split, thresholds and scoring
as the main pipeline. Writes results/ablations.json and results/ablations.md
(the README table is copied from the .md file).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from flightline.detectors import (
    AutoencoderDetector,
    HybridDetector,
    IsolationForestDetector,
    NBMCusumDetector,
    ThresholdDetector,
)
from flightline.evaluate import (
    DETECTION_STATS,
    cluster_bootstrap,
    normal_flights,
    recall_at_alarm_rate,
    summarise,
)
from flightline.pipeline import prepare, run_detector
from flightline.prognostics import (
    CostModel,
    PrognosticsPolicy,
    flight_residual_medians,
    health_indicators,
    score_policy,
)

ROOT = Path(__file__).resolve().parents[1]

DETECTOR_VARIANTS = {
    "NBM + CUSUM (full)": lambda s: NBMCusumDetector(seed=s),
    "no LightGBM (constant expected value)": lambda s: NBMCusumDetector(use_model=False, seed=s),
    "no airframe baseline": lambda s: NBMCusumDetector(baseline="none", seed=s),
    "one baseline per flight phase": lambda s: NBMCusumDetector(baseline="phase", seed=s),
    "flat baseline (median, no trend)": lambda s: NBMCusumDetector(baseline_method="median", seed=s),
    "no Shewhart (CUSUM only)": lambda s: NBMCusumDetector(shewhart_alpha=None, seed=s),
    "Isolation Forest, no centring": lambda s: IsolationForestDetector(centre=False, seed=s),
    "Autoencoder, centred": lambda s: AutoencoderDetector(centre=True, seed=s),
    "tuned limits (as in the main table)": lambda s: ThresholdDetector(tuned=True),
    "tuned limits, budget split evenly across rules": lambda s: ThresholdDetector(
        tuned=True, ref_quantile=None
    ),
    "tuned limits + NBM, max of the two": lambda s: HybridDetector(seed=s),
    "NBM + CUSUM, no replay review before calibration": lambda s: NBMCusumDetector(seed=s),
    "tuned limits, no replay review before calibration": lambda s: ThresholdDetector(tuned=True),
}
NO_REVIEW = {name for name in DETECTOR_VARIANTS if "no replay review" in name}

POLICY_VARIANTS = {
    "full policy": {},
    "one level per motor position": {"pool_motors": False},
    "no trend (level crossing only)": {"horizon": 0},
    "no cost tuning (99.5th pct level)": {"tune": False},
}


def run(seeds: list[int], log=print) -> dict:
    det_rows, prog_rows = [], []
    for seed in seeds:
        t0 = time.time()
        feat, flights, sp = prepare(seed)
        log(f"[seed {seed}] ready ({time.time() - t0:.0f}s)")
        full = None
        for name, make in DETECTOR_VARIANTS.items():
            t1 = time.time()
            det = make(seed)
            out, _ = run_detector(det, feat, flights, sp, seed, review_k=0 if name in NO_REVIEW else None)
            det_rows.append(out.assign(variant=name))
            log(
                f"  {name:<40} recall {out[out.inflight_event].detected.mean():.2f} ({time.time() - t1:.0f}s)"
            )
            if full is None:
                full = det

        hi = health_indicators(flight_residual_medians(full, feat))
        cost = CostModel()
        calib_normal = set(normal_flights(flights, sp.calib))
        calib_flights = flights[flights.airframe_id.isin(sp.calib)]
        test_flights = flights[flights.airframe_id.isin(sp.test)]
        for name, opt in POLICY_VARIANTS.items():
            pol = PrognosticsPolicy(horizon=opt.get("horizon", 3))
            pol.calibrate(hi[hi.index.isin(calib_normal)], pool_motors=opt.get("pool_motors", True))
            if opt.get("tune", True):
                pol.tune(hi[hi.airframe_id.isin(sp.calib)], calib_flights, cost)
            r = score_policy(pol.run(hi[hi.airframe_id.isin(sp.test)]), test_flights, cost)
            prog_rows.append(r["per_airframe"].assign(variant=name, seed=seed))
        del feat

    det = pd.concat(det_rows, ignore_index=True)
    prog = pd.concat(prog_rows, ignore_index=True)
    res: dict = {"seeds": seeds, "detection": {}, "prognostics": {}}
    for name, t in det.groupby("variant", sort=False):
        s = summarise(t)
        res["detection"][name] = {
            "recall": s["recall"],
            "recall_ci": cluster_bootstrap(t, DETECTION_STATS["recall"], n_boot=1000),
            "normal_alarm_rate": s["normal_alarm_rate"],
            "normal_alarm_rate_ci": cluster_bootstrap(t, DETECTION_STATS["normal_alarm_rate"], n_boot=1000),
            "recall_at_2pct": recall_at_alarm_rate(t, 0.02),
            "degraded_alarm_rate": s["degraded_alarm_rate"],
            "median_delay_s": s["median_delay_s"],
            "by_event": s["by_event"],
        }
    for name, t in prog.groupby("variant", sort=False):
        res["prognostics"][name] = {
            "prevented": int(t.prevented.sum()),
            "failures": int(t.failures.sum()),
            "removals": int(t.removals.sum()),
            "useless_removals": int(t.useless_removals.sum()),
            "cost_per_100_flights": float(100 * t.cost.sum() / t.n_flights.sum()),
            "cost_per_100_flights_ci": cluster_bootstrap(
                t, lambda x: 100 * x.cost.sum() / x.n_flights.sum(), n_boot=1000
            ),
        }
    return res


def to_markdown(res: dict) -> str:
    def pct(x):
        return f"{100 * x:.1f}%"

    lines = [
        f"Seeds {', '.join(map(str, res['seeds']))}, test airframes pooled, 95 % intervals from "
        "resampling airframes.",
        "",
        "Recall and alarm rate are at the alarm level calibrated on the calibration airframes. "
        "The column after them sets the level on the test airframes' own normal sorties instead, "
        "so every row alarms on exactly 2 % of them; it compares how well each variant ranks "
        "sorties, not how well its calibration carries over.",
        "",
        "| Detector variant | Recall | Alarms on normal sorties | Recall at 2 % alarms | Alarms on worn-part sorties | Median delay | Prop damage recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, d in res["detection"].items():
        lo, hi = d["recall_ci"]
        flo, fhi = d["normal_alarm_rate_ci"]
        prop = d["by_event"].get("prop_damage", {}).get("recall", np.nan)
        lines.append(
            f"| {name} | {pct(d['recall'])} ({pct(lo)}–{pct(hi)}) | "
            f"{pct(d['normal_alarm_rate'])} ({pct(flo)}–{pct(fhi)}) | {pct(d['recall_at_2pct'])} | "
            f"{pct(d['degraded_alarm_rate'])} | "
            f"{d['median_delay_s']:.0f} s | {pct(prop)} |"
        )
    lines += [
        "",
        "| Maintenance policy variant | Failures prevented | Part removals (no use) | Cost per 100 flights |",
        "|---|---|---|---|",
    ]
    for name, p in res["prognostics"].items():
        lo, hi = p["cost_per_100_flights_ci"]
        lines.append(
            f"| {name} | {p['prevented']}/{p['failures']} | {p['removals']} ({p['useless_removals']}) | "
            f"${p['cost_per_100_flights'] / 1000:.1f}k (${lo / 1000:.1f}k–${hi / 1000:.1f}k) |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 23])
    args = ap.parse_args(argv)
    res = run(args.seeds)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "ablations.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "ablations.md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
