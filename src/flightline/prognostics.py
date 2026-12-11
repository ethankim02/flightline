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

    def calibrate(
        self, hi_normal: pd.DataFrame, quantile: float = 0.995, pool_motors: bool = True
    ) -> PrognosticsPolicy:
        """Base alert level = high quantile of the smoothed HI on normal flights.

        The four motors are interchangeable parts, so by default they share one
        level pooled over all of them; a separate level per motor position is
        estimated from a quarter of the data (`pool_motors=False`, kept for the
        ablation).
        """
        sm = self._smooth(hi_normal)
        if pool_motors:
            motor = float(np.nanquantile(sm[MOTOR_COMPONENTS].to_numpy().ravel(), quantile))
            levels = {c: motor for c in MOTOR_COMPONENTS}
        else:
            levels = {c: float(np.nanquantile(sm[c], quantile)) for c in MOTOR_COMPONENTS}
        battery = float(np.nanquantile(sm["battery"], quantile))
        self.base_level_ = {**levels, "battery": battery}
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
        calibration airframes (never used for training or testing).

        Scoring a removal as true or false needs to know whether the part was
        actually bad. Here that comes from the simulator's defect record; in
        service it would come from teardown inspection of the parts that were
        pulled, which a maintenance shop logs anyway.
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
    for r in flights.itertuples(index=False):
        if r.motor_wear > 0 and pd.notna(r.worn_motor):
            rows.append((r.flight_id, r.airframe_id, r.flight_idx, f"motor{int(r.worn_motor) + 1}"))
        if r.battery_severity > 0:
            rows.append((r.flight_id, r.airframe_id, r.flight_idx, "battery"))
    return pd.DataFrame(rows, columns=["flight_id", "airframe_id", "flight_idx", "component"])


def end_of_life_failures(flights: pd.DataFrame) -> pd.DataFrame:
    """Failures caused by wear, with the flight their defect started (NaN if none was planted)."""
    truth = defect_truth(flights)
    fails = flights[flights.event.isin(["motor_failure", "battery_brownout"])]
    rows = []
    for f in fails.itertuples(index=False):
        comp = "battery" if f.event == "battery_brownout" else f"motor{int(f.event_motor) + 1}"
        d = truth[(truth.airframe_id == f.airframe_id) & (truth.component == comp)]
        d = d[d.flight_idx <= f.flight_idx]
        rows.append(
            {
                "airframe_id": f.airframe_id,
                "flight_id": f.flight_id,
                "component": comp,
                "failure_flight": int(f.flight_idx),
                "defect_start": float(d.flight_idx.min()) if len(d) else np.nan,
            }
        )
    cols = ["airframe_id", "flight_id", "component", "failure_flight", "defect_start"]
    return pd.DataFrame(rows, columns=cols)


@dataclass
class CostModel:
    """Illustrative costs in USD. The README shows how the ranking of policies
    moves as the cost of a failure changes."""

    unplanned_failure: float = 15_000  # airframe damage, lost payload, incident review, missed SLA
    planned_motor: float = 450  # motor + labour + half-day downtime
    planned_battery: float = 700  # pack + disposal
    fixed_interval_motor_set: float = 1_200  # swap all four motors on schedule

    def part(self, component: str) -> float:
        return self.planned_battery if component == "battery" else self.planned_motor


def _totals(per_af: pd.DataFrame, **extra) -> dict:
    n = int(per_af.n_flights.sum())
    return {
        "failures_total": int(per_af.failures.sum()),
        "prevented": int(per_af.prevented.sum()),
        "cost_per_100_flights": float(100 * per_af.cost.sum() / n) if n else np.nan,
        **extra,
        "per_airframe": per_af,
    }


def score_policy(status: pd.DataFrame, flights: pd.DataFrame, cost: CostModel, cooldown: int = 6) -> dict:
    """Replay maintenance decisions against what actually happened.

    Every flag is a part removal and is charged at that part's price.
      * A flag on a part that is carrying a defect is a true removal. The part
        is gone, so later flags on the same defect are not new removals. If the
        defect would have ended in a failure on a later flight, that failure is
        prevented and not charged.
      * A flag on a healthy part is a false removal. The new part needs
        `cooldown` flights before its health indicator exists again (the HI
        reference window), so flags inside that window are not new removals.
    Failures that were not prevented cost a full unplanned failure.

    The replay is open loop: the simulator does not know a part was swapped,
    so its telemetry after a true removal still shows the old part. That is
    why later flags on the same defect are ignored rather than charged.
    """
    truth = defect_truth(flights)
    truth_key = set(zip(truth.flight_id, truth.component))
    eol = end_of_life_failures(flights)
    flagged = status[status.status != "ok"].sort_values(["airframe_id", "component", "flight_idx"])

    caught: dict[tuple, int] = {}  # (airframe, component) -> flight of the first true removal
    removals = []
    for (af, comp), grp in flagged.groupby(["airframe_id", "component"], sort=False):
        blocked_until = -1
        fails = eol[(eol.airframe_id == af) & (eol.component == comp)].sort_values("failure_flight")
        for r in grp.itertuples(index=False):
            if r.flight_idx <= blocked_until:
                continue
            true = (r.flight_id, comp) in truth_key
            if true:
                later = fails[fails.failure_flight > r.flight_idx]
                if len(later):
                    f = later.iloc[0]
                    caught.setdefault((af, comp, f.failure_flight), r.flight_idx)
                    blocked_until = f.failure_flight
                else:  # defect that has not failed yet: the part is out, ignore the rest
                    d = truth[(truth.airframe_id == af) & (truth.component == comp)]
                    blocked_until = int(d.flight_idx.max())
            else:
                blocked_until = r.flight_idx + cooldown - 1
            removals.append((af, comp, r.flight_idx, true, blocked_until))
    removals = pd.DataFrame(
        removals, columns=["airframe_id", "component", "flight_idx", "true", "replaced_until"]
    )

    outcomes = eol.copy()
    first = [caught.get((r.airframe_id, r.component, r.failure_flight)) for r in eol.itertuples()]
    outcomes["first_flag_flight"] = pd.array(first, dtype="Float64")
    outcomes["prevented"] = outcomes.first_flag_flight.notna().astype(bool)
    outcomes["lead_flights"] = outcomes.failure_flight - outcomes.first_flag_flight

    rows = []
    for af, grp in flights.groupby("airframe_id"):
        rem = removals[removals.airframe_id == af]
        out = outcomes[outcomes.airframe_id == af]
        c = sum(cost.part(x) for x in rem.component) + (~out.prevented).sum() * cost.unplanned_failure
        rows.append(
            {
                "airframe_id": af,
                "n_flights": len(grp),
                "failures": len(out),
                "prevented": int(out.prevented.sum()),
                "true_removals": int(rem["true"].sum()),
                "false_removals": int((~rem["true"]).sum()),
                "cost": float(c),
            }
        )
    per_af = pd.DataFrame(rows)
    lead = outcomes.loc[outcomes.prevented, "lead_flights"].astype(float)
    return _totals(
        per_af,
        false_removals=int(per_af.false_removals.sum()),
        true_removals=int(per_af.true_removals.sum()),
        median_lead_flights=float(lead.median()) if len(lead) else np.nan,
        outcomes=outcomes,
        removals=removals,
    )


def flown_on_removed_part(removals: pd.DataFrame, flights: pd.DataFrame) -> pd.Series:
    """Flight ids that, under the policy, would have flown with a new part instead.

    The replay is open loop, so these sorties still carry the old defect in the
    telemetry. Under the policy the defective part was already out.
    """
    out = set()
    for r in removals[removals["true"]].itertuples(index=False):
        m = (flights.airframe_id == r.airframe_id) & flights.flight_idx.between(
            r.flight_idx + 1, r.replaced_until
        )
        out |= set(flights.loc[m, "flight_id"])
    return pd.Series(sorted(out), dtype=object)


def score_run_to_failure(flights: pd.DataFrame, cost: CostModel) -> dict:
    eol = end_of_life_failures(flights)
    per_af = (
        flights.groupby("airframe_id")
        .size()
        .rename("n_flights")
        .to_frame()
        .join(eol.groupby("airframe_id").size().rename("failures"))
        .fillna({"failures": 0})
        .reset_index()
    )
    per_af["failures"] = per_af.failures.astype(int)
    per_af["prevented"] = 0
    per_af["cost"] = per_af.failures * cost.unplanned_failure
    return _totals(per_af, false_removals=0)


NEVER = 10**6


def score_fixed_interval(
    flights: pd.DataFrame, cost: CostModel, motor_interval: int, battery_interval: int
) -> dict:
    """Swap the motor set every `motor_interval` flights and the pack every
    `battery_interval` flights since it was installed (a repair also counts as
    an install).

    A failure is prevented only if a scheduled swap lands after the defect
    started and no later than the failure flight; a part swapped before its
    defect began is replaced by one that will wear out the same way.
    """
    eol = end_of_life_failures(flights)
    rows = []
    for af, grp in flights.sort_values("flight_idx").groupby("airframe_id"):
        swaps: dict[str, list[int]] = {"motor": [], "battery": []}
        useful = 0
        age = {"motor": 0, "battery": 0}
        interval = {"motor": motor_interval, "battery": battery_interval}
        fails = eol[eol.airframe_id == af]
        prevented = 0
        c = 0.0
        for f in grp.itertuples(index=False):
            for part in ("motor", "battery"):
                if age[part] >= interval[part]:
                    swaps[part].append(f.flight_idx)
                    c += cost.fixed_interval_motor_set if part == "motor" else cost.planned_battery
                    age[part] = 0
            here = fails[fails.failure_flight == f.flight_idx]
            for x in here.itertuples(index=False):
                part = "battery" if x.component == "battery" else "motor"
                start = x.defect_start if not np.isnan(x.defect_start) else x.failure_flight
                if any(start < w <= x.failure_flight for w in swaps[part]):
                    prevented += 1
                    useful += 1
                else:
                    c += cost.unplanned_failure
                    age[part] = -1  # replaced after the failure; becomes 0 below
            age["motor"] += 1
            age["battery"] += 1
        rows.append(
            {
                "airframe_id": af,
                "n_flights": len(grp),
                "failures": len(fails),
                "prevented": prevented,
                "cost": c,
                "swaps": len(swaps["motor"]) + len(swaps["battery"]),
                "healthy_swaps": len(swaps["motor"]) + len(swaps["battery"]) - useful,
            }
        )
    per_af = pd.DataFrame(rows)
    return _totals(
        per_af,
        motor_interval=motor_interval,
        battery_interval=battery_interval,
        swaps=int(per_af.swaps.sum()),
        healthy_swaps=int(per_af.healthy_swaps.sum()),
    )


def best_fixed_interval(flights: pd.DataFrame, cost: CostModel, grid=(10, 15, 20, 25, 30, NEVER)):
    """Intervals with the lowest cost on `flights` (use the training airframes)."""
    best = min(
        ((m, b) for m in grid for b in grid),
        key=lambda mb: score_fixed_interval(flights, cost, *mb)["cost_per_100_flights"],
    )
    return best
