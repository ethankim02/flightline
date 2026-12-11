"""Across-flight health tracking and maintenance decisions.

In-flight detection answers "is something wrong right now?". This module
answers the question maintenance planners ask: "which airframe needs which
part replaced before its next N sorties?".

1. Health indicators (HI). For every flight, take the median normal-behaviour
   residual per channel (how far the part ran from its expected behaviour,
   after correcting for payload, wind and load), measured against the same
   airframe's first sorties after its last repair. Standardise by how much
   that drift varies across healthy flights.
2. Trend. Smooth each HI across flights and fit a robust (Theil-Sen) slope
   over the recent window.
3. Decision. Flag a part when its smoothed HI crosses the alert level, or when
   the trend says it will cross within `horizon` flights. The alert level is
   chosen by cost on held-out calibration airframes. Every step only uses
   flights that have already landed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from .detectors.nbm import NBMCusumDetector
from .features import MOTORS

ANALYSIS_PHASES = ("cruise_out", "cruise_back", "hover")


def flight_residual_medians(det: NBMCusumDetector, feat: pd.DataFrame) -> pd.DataFrame:
    """Median raw residual per flight and channel, over steady flight phases."""
    steady = feat.phase.isin(ANALYSIS_PHASES).to_numpy()
    f = feat[steady]
    raw = det._raw_residuals(f)
    med = raw.groupby(f.flight_id.to_numpy(), sort=False).median()
    meta = f.groupby("flight_id", sort=False)[["airframe_id", "flight_idx", "maint_epoch"]].first()
    return med.join(meta).sort_values(["airframe_id", "flight_idx"])


def health_indicators(per_flight: pd.DataFrame, ref_flights: int = 6) -> pd.DataFrame:
    """Drift of each channel vs. the first `ref_flights` of the current repair epoch."""
    chans = [c for c in per_flight.columns if c not in ("airframe_id", "flight_idx", "maint_epoch")]
    g = per_flight.groupby(["airframe_id", "maint_epoch"])[chans]
    ref = g.transform(lambda x: x.iloc[:ref_flights].median() if len(x) else np.nan)
    # Flights inside the reference window cannot be judged against it yet.
    pos = per_flight.groupby(["airframe_id", "maint_epoch"]).cumcount()
    drift = per_flight[chans] - ref
    drift[pos < ref_flights] = np.nan
    hi = pd.DataFrame(index=per_flight.index)
    for j in MOTORS:
        # a tired motor needs more command than its neighbours and runs hotter
        hi[f"motor{j}"] = drift[f"cmd_diff{j}"].clip(lower=0) + drift[f"esc_diff{j}"].clip(lower=0)
    hi["battery"] = drift["r_apparent_mohm"]
    return hi.join(per_flight[["airframe_id", "flight_idx", "maint_epoch"]])


MOTOR_COMPONENTS = [f"motor{j}" for j in MOTORS]
COMPONENTS = [*MOTOR_COMPONENTS, "battery"]


@dataclass
class PrognosticsPolicy:
    smooth_alpha: float = 0.5  # EWMA across flights
    window: int = 6  # flights used for the trend
    horizon: int = 3  # act if the alert level will be crossed within this many flights
    watch_frac: float = 0.5  # projections only count above this fraction of the alert level
    alert_level: dict | None = None  # per-component, set by calibrate()

    def calibrate(self, hi_healthy: pd.DataFrame, quantile: float = 0.995) -> PrognosticsPolicy:
        """Base alert level = high quantile of the smoothed HI on healthy flights.

        The four motors are interchangeable parts, so they share one level
        pooled over all of them; a separate level per motor position would be
        estimated from a quarter of the data and mostly fit noise.
        """
        sm = self._smooth(hi_healthy)
        motor = float(np.nanquantile(sm[MOTOR_COMPONENTS].to_numpy().ravel(), quantile))
        battery = float(np.nanquantile(sm["battery"], quantile))
        self.base_level_ = {**{c: motor for c in MOTOR_COMPONENTS}, "battery": battery}
        self.alert_level = dict(self.base_level_)
        return self

    def tune(
        self,
        hi: pd.DataFrame,
        flights: pd.DataFrame,
        cost: CostModel,
        motor_mult=(1.0, 1.5, 2.0, 2.5, 3.0, 4.0),
        battery_mult=(1.0, 1.5, 2.0, 3.0),
    ) -> PrognosticsPolicy:
        """Pick the alert level that minimises maintenance cost on tuning airframes.

        "99.5th percentile of healthy" says how rare a false flag is, but not
        whether that rate is worth it: the right level depends on what a
        missed failure costs compared with an unneeded part swap. So the level
        is scaled by the multiplier that gives the lowest total cost on the
        calibration airframes (labelled, never used for training or testing).
        """
        best = None
        for mm in motor_mult:
            for mb in battery_mult:
                self.alert_level = {
                    **{c: self.base_level_[c] * mm for c in MOTOR_COMPONENTS},
                    "battery": self.base_level_["battery"] * mb,
                }
                c = score_policy(self.run(hi), flights, cost)["cost_per_100_flights"]
                if best is None or c < best[0]:
                    best = (c, mm, mb)
        _, mm, mb = best
        self.multiplier_ = {"motor": mm, "battery": mb}
        self.alert_level = {
            **{c: self.base_level_[c] * mm for c in MOTOR_COMPONENTS},
            "battery": self.base_level_["battery"] * mb,
        }
        return self

    def _smooth(self, hi: pd.DataFrame) -> pd.DataFrame:
        return hi.groupby(["airframe_id", "maint_epoch"])[COMPONENTS].transform(
            lambda x: x.ewm(alpha=self.smooth_alpha, ignore_na=True).mean()
        )

    def run(self, hi: pd.DataFrame) -> pd.DataFrame:
        """Status per flight and component, using only flights flown so far."""
        sm = self._smooth(hi)
        rows = []
        for (af, _epoch), grp in hi.groupby(["airframe_id", "maint_epoch"], sort=False):
            s = sm.loc[grp.index]
            for c in COMPONENTS:
                vals = s[c].to_numpy()
                lvl = self.alert_level[c]
                for i, idx in enumerate(grp.index):
                    v = vals[i]
                    if np.isnan(v):
                        continue
                    lo = max(0, i - self.window + 1)
                    y = vals[lo : i + 1]
                    x = np.arange(len(y))
                    ok = ~np.isnan(y)
                    if ok.sum() >= 3:
                        slope, _, lo_slope, _ = theilslopes(y[ok], x[ok], alpha=0.90)
                    else:
                        slope, lo_slope = 0.0, 0.0
                    eta = (lvl - v) / slope if slope > 1e-9 and v < lvl else (0.0 if v >= lvl else np.inf)
                    # Only trust a projection when the part is already well off
                    # its baseline and the upward trend is statistically clear
                    # (lower edge of the 90 % slope interval above zero).
                    trending = v >= self.watch_frac * lvl and lo_slope > 0 and eta <= self.horizon
                    status = "ground" if v >= lvl else ("schedule" if trending else "ok")
                    rows.append(
                        {
                            "flight_id": idx,
                            "airframe_id": af,
                            "flight_idx": int(grp.loc[idx, "flight_idx"]),
                            "component": c,
                            "hi": float(hi.loc[idx, c]),
                            "hi_smooth": float(v),
                            "alert_level": lvl,
                            "slope": float(slope),
                            "flights_to_alert": float(eta),
                            "status": status,
                        }
                    )
        return pd.DataFrame(rows)


def defect_truth(flights: pd.DataFrame) -> pd.DataFrame:
    """Which part on which flight carried a developing defect (ground truth)."""
    rows = []
    for _, r in flights.iterrows():
        if r.motor_wear > 0 and pd.notna(r.worn_motor):
            rows.append((r.flight_id, f"motor{int(r.worn_motor) + 1}", r.motor_wear))
        if r.battery_severity > 0:
            rows.append((r.flight_id, "battery", r.battery_severity))
    return pd.DataFrame(rows, columns=["flight_id", "component", "severity"])


@dataclass
class CostModel:
    """Illustrative costs in USD. The ranking of policies is what matters, and
    the README shows it is stable across a wide range of these numbers."""

    unplanned_failure: float = 15_000  # airframe damage, lost payload, incident review, missed SLA
    planned_motor: float = 450  # motor + labour + half-day downtime
    planned_battery: float = 700  # pack + disposal
    fixed_interval_motor_set: float = 1_200  # swap all four motors on schedule


def score_policy(status: pd.DataFrame, flights: pd.DataFrame, cost: CostModel, cooldown: int = 5) -> dict:
    """Replay maintenance decisions against what actually happened.

    A defect is *prevented* if the right part is flagged (schedule or ground)
    after the defect started and before the failure flight. A flag on a part
    with no defect at that time is a false removal. After any flag, that part
    is assumed replaced, so further flags on it within `cooldown` flights are
    ignored.
    """
    truth = defect_truth(flights)
    flights.set_index("flight_id")
    flagged = status[status.status != "ok"].sort_values(["airframe_id", "flight_idx"])
    truth_key = set(zip(truth.flight_id, truth.component))

    # Failures caused by progressive defects (the ones prognostics can prevent)
    fail = flights[flights.event.isin(["motor_failure", "battery_brownout"])]
    outcomes = []
    for _, f in fail.iterrows():
        comp = "battery" if f.event == "battery_brownout" else f"motor{int(f.event_motor) + 1}"
        before = flights[(flights.airframe_id == f.airframe_id) & (flights.flight_idx < f.flight_idx)]
        defect_flights = truth[(truth.component == comp) & truth.flight_id.isin(before.flight_id)]
        hits = flagged[(flagged.component == comp) & flagged.flight_id.isin(defect_flights.flight_id)]
        first = hits.flight_idx.min() if len(hits) else np.nan
        outcomes.append(
            {
                "flight_id": f.flight_id,
                "component": comp,
                "failure_flight": int(f.flight_idx),
                "first_flag_flight": first,
                "prevented": bool(len(hits)),
                "lead_flights": (f.flight_idx - first) if len(hits) else np.nan,
            }
        )
    outcomes = pd.DataFrame(outcomes)

    false_flags = 0
    last_flag: dict[tuple, int] = {}
    for _, r in flagged.iterrows():
        key = (r.airframe_id, r.component)
        if key in last_flag and r.flight_idx - last_flag[key] < cooldown:
            continue
        last_flag[key] = r.flight_idx
        if (r.flight_id, r.component) not in truth_key:
            false_flags += 1

    n_flights = len(flights)
    n_prev = int(outcomes.prevented.sum()) if len(outcomes) else 0
    n_fail = len(outcomes) - n_prev
    planned = sum(
        cost.planned_battery if c == "battery" else cost.planned_motor
        for c in (outcomes[outcomes.prevented].component if len(outcomes) else [])
    )
    false_cost = false_flags * cost.planned_motor
    total = n_fail * cost.unplanned_failure + planned + false_cost
    return {
        "failures_total": len(outcomes),
        "prevented": n_prev,
        "median_lead_flights": float(outcomes.lead_flights.median()) if n_prev else np.nan,
        "false_removals": int(false_flags),
        "cost_per_100_flights": 100 * total / n_flights,
        "outcomes": outcomes,
    }


def score_run_to_failure(flights: pd.DataFrame, cost: CostModel) -> dict:
    n_fail = int(flights.event.isin(["motor_failure", "battery_brownout"]).sum())
    return {
        "failures_total": n_fail,
        "prevented": 0,
        "false_removals": 0,
        "cost_per_100_flights": 100 * n_fail * cost.unplanned_failure / len(flights),
    }


def score_fixed_interval(flights: pd.DataFrame, cost: CostModel, interval: int) -> dict:
    """Replace motors and pack every `interval` flights since the last swap.

    With part-intrinsic defects, a scheduled swap before the failure flight
    prevents it. Failures that happen first still cost a full failure.
    """
    fails = flights[flights.event.isin(["motor_failure", "battery_brownout"])]
    total, prevented = 0.0, 0
    for af, grp in flights.groupby("airframe_id"):
        n = len(grp)
        swaps = n // interval
        total += swaps * (cost.fixed_interval_motor_set + cost.planned_battery)
        for _, f in fails[fails.airframe_id == af].iterrows():
            # defect began at the first flight with severity > 0 for that part
            col = "battery_severity" if f.event == "battery_brownout" else "motor_wear"
            del col
            # Generous to this baseline: any scheduled swap before the failure
            # flight counts as preventing it.
            if any(k * interval < f.flight_idx for k in range(1, swaps + 1)):
                prevented += 1
            else:
                total += cost.unplanned_failure
    return {
        "failures_total": len(fails),
        "prevented": prevented,
        "false_removals": None,
        "interval": interval,
        "cost_per_100_flights": 100 * total / len(flights),
    }
