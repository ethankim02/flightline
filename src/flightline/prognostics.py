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
    raw = det.raw_residuals(f)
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
    parts = {f"motor{j}": f"motor{j}_wear" for j in MOTORS}
    parts["battery"] = "battery_severity"
    rows = []
    for comp, col in parts.items():
        m = flights[col] > 0
        rows.append(flights.loc[m, ["flight_id", "airframe_id", "flight_idx"]].assign(component=comp))
    return pd.concat(rows, ignore_index=True)


def _age_col(component: str) -> str:
    return "pack_age" if component == "battery" else f"{component}_age"


def end_of_life_failures(flights: pd.DataFrame) -> pd.DataFrame:
    """Failures caused by wear: the failed part, the flight its defect started,
    and `installed`, the first flight flown on that part (negative when it was
    already in service before the record starts)."""
    truth = defect_truth(flights)
    fails = flights[flights.event.isin(["motor_failure", "battery_brownout"])]
    rows = []
    for f in fails.itertuples(index=False):
        comp = "battery" if f.event == "battery_brownout" else f"motor{int(f.event_motor) + 1}"
        installed = int(f.flight_idx) - int(getattr(f, _age_col(comp)))
        d = truth[(truth.airframe_id == f.airframe_id) & (truth.component == comp)]
        d = d[d.flight_idx.between(installed, f.flight_idx)]
        rows.append(
            {
                "airframe_id": f.airframe_id,
                "flight_id": f.flight_id,
                "component": comp,
                "failure_flight": int(f.flight_idx),
                "installed": installed,
                "defect_start": float(d.flight_idx.min()) if len(d) else np.nan,
            }
        )
    cols = ["airframe_id", "flight_id", "component", "failure_flight", "installed", "defect_start"]
    return pd.DataFrame(rows, columns=cols)


@dataclass
class CostModel:
    """Illustrative costs in USD. The README shows how the ranking of policies
    moves as the cost of a failure changes."""

    unplanned_failure: float = 15_000  # airframe damage, lost payload, incident review, missed SLA
    planned_motor: float = 450  # motor + labour + half-day downtime
    planned_battery: float = 700  # pack + disposal

    def part(self, component: str) -> float:
        return self.planned_battery if component == "battery" else self.planned_motor


def score_removals(
    removals: pd.DataFrame, flights: pd.DataFrame, cost: CostModel, open_loop: dict | None = None
) -> dict:
    """Replay part removals against what actually happened.

    `removals` has one row per decision: airframe_id, component and
    flight_idx, the last sortie flown on the old part (the swap happens after
    it lands). Every removal is charged at that part's price. A removal
    prevents the part's wear-out failure if it comes after the part was
    installed and before the failure flight, whether or not the defect had
    started yet: the new part starts from age zero, and with a wear-out
    hazard it almost never fails inside a 40-sortie record.

    Decisions that come from telemetry or charger readings need one more rule.
    The replay is open loop: after a removal the data still show the old part,
    so a detector keeps flagging it. `open_loop` maps a component to how those
    repeats are handled: "cooldown" ignores flags for `COOLDOWN` sorties after
    a removal of a part that never fails (the new part's health indicator needs
    its reference window), "part" ignores them for as long as the old part
    stays in the data. Either way, flags on a part that was already removed
    and later fails in the data are ignored. Scheduled swaps do not look at
    the data and get no such treatment.
    """
    open_loop = open_loop or {}
    truth = defect_truth(flights)
    truth_key = set(zip(truth.airframe_id, truth.flight_idx, truth.component))
    eol = end_of_life_failures(flights)
    last_flight = flights.groupby("airframe_id").flight_idx.max()

    caught: dict[tuple, int] = {}
    kept = []
    for (af, comp), grp in removals.sort_values("flight_idx").groupby(
        ["airframe_id", "component"], sort=False
    ):
        mode = open_loop.get(comp)
        fails = eol[(eol.airframe_id == af) & (eol.component == comp)].sort_values("failure_flight")
        blocked_until = -(10**6)
        for k in grp.flight_idx.to_numpy():
            k = int(k)
            if mode is not None and k <= blocked_until:
                continue
            target = fails[(fails.failure_flight > k) & (fails.installed <= k)]
            true = (af, k, comp) in truth_key
            if len(target):
                f = target.iloc[0]
                caught.setdefault((af, comp, int(f.failure_flight)), k)
                until = int(f.failure_flight)
            else:
                later = fails[fails.failure_flight > k]
                part_end = int(later.failure_flight.iloc[0]) if len(later) else int(last_flight[af])
                until = part_end if (mode == "part" or true) else k + COOLDOWN - 1
            if mode is not None:
                blocked_until = until
            kept.append((af, comp, k, true, until))
    kept = pd.DataFrame(kept, columns=["airframe_id", "component", "flight_idx", "true", "replaced_until"])
    prevents = {(a, c, k) for (a, c, _), k in caught.items()}
    kept["prevents_failure"] = [
        (r.airframe_id, r.component, r.flight_idx) in prevents for r in kept.itertuples()
    ]

    outcomes = eol.copy()
    first = [caught.get((r.airframe_id, r.component, r.failure_flight)) for r in eol.itertuples()]
    outcomes["first_flag_flight"] = pd.array(first, dtype="Float64")
    outcomes["prevented"] = outcomes.first_flag_flight.notna().astype(bool)
    outcomes["lead_flights"] = outcomes.failure_flight - outcomes.first_flag_flight

    rows = []
    for af, grp in flights.groupby("airframe_id"):
        rem = kept[kept.airframe_id == af]
        out = outcomes[outcomes.airframe_id == af]
        c = sum(cost.part(x) for x in rem.component) + (~out.prevented).sum() * cost.unplanned_failure
        rows.append(
            {
                "airframe_id": af,
                "n_flights": len(grp),
                "failures": len(out),
                "prevented": int(out.prevented.sum()),
                "removals": len(rem),
                "defective_removals": int(rem["true"].sum()),
                "useless_removals": int((~rem["true"] & ~rem.prevents_failure).sum()),
                "cost": float(c),
            }
        )
    per_af = pd.DataFrame(rows)
    lead = outcomes.loc[outcomes.prevented, "lead_flights"].astype(float)
    return _totals(
        per_af,
        removals_total=int(per_af.removals.sum()),
        defective_removals=int(per_af.defective_removals.sum()),
        useless_removals=int(per_af.useless_removals.sum()),
        median_lead_flights=float(lead.median()) if len(lead) else np.nan,
        outcomes=outcomes,
        removals=kept,
    )


COOLDOWN = 6  # = the health indicator's reference window


def _totals(per_af: pd.DataFrame, **extra) -> dict:
    n = int(per_af.n_flights.sum())
    return {
        "failures_total": int(per_af.failures.sum()),
        "prevented": int(per_af.prevented.sum()),
        "cost_per_100_flights": float(100 * per_af.cost.sum() / n) if n else np.nan,
        **extra,
        "per_airframe": per_af,
    }


def model_removals(status: pd.DataFrame, components=COMPONENTS) -> pd.DataFrame:
    """Every flag from the health-indicator policy is a removal request."""
    flagged = status[(status.status != "ok") & status.component.isin(components)]
    return flagged[["airframe_id", "component", "flight_idx"]]


def score_policy(status: pd.DataFrame, flights: pd.DataFrame, cost: CostModel) -> dict:
    """Condition-based maintenance: remove whatever the health indicators flag."""
    return score_removals(model_removals(status), flights, cost, dict.fromkeys(COMPONENTS, "cooldown"))


def flown_on_removed_part(removals: pd.DataFrame, flights: pd.DataFrame) -> pd.Series:
    """Flight ids that, under the policy, would have flown with a new part instead.

    The replay is open loop, so these sorties still carry the old part's
    condition in the telemetry. Under the policy that part was already out.
    """
    out = set()
    for r in removals[removals["true"] | removals.prevents_failure].itertuples(index=False):
        m = (flights.airframe_id == r.airframe_id) & flights.flight_idx.between(
            r.flight_idx + 1, r.replaced_until
        )
        out |= set(flights.loc[m, "flight_id"])
    return pd.Series(sorted(out), dtype=object)


def score_run_to_failure(flights: pd.DataFrame, cost: CostModel) -> dict:
    empty = pd.DataFrame(columns=["airframe_id", "component", "flight_idx"])
    return score_removals(empty, flights, cost)


NEVER = 10**6


def scheduled_removals(flights: pd.DataFrame, interval: dict[str, int]) -> pd.DataFrame:
    """Swap each part when it reaches `interval[part kind]` sorties of age.

    Ages are tracked the way a maintenance system would: each part's age at
    the start of the record, plus one per sortie, back to zero when the policy
    swaps it or when it fails anyway.
    """
    eol = end_of_life_failures(flights)
    rows = []
    for af, grp in flights.sort_values("flight_idx").groupby("airframe_id"):
        first = grp.iloc[0]
        age = {c: int(first[_age_col(c)]) for c in COMPONENTS}
        last_swap = dict.fromkeys(COMPONENTS, -(10**6))
        fails = eol[eol.airframe_id == af]
        for f in grp.itertuples(index=False):
            k = int(f.flight_idx)
            for c in COMPONENTS:
                lim = interval["battery" if c == "battery" else "motor"]
                if age[c] >= lim:
                    rows.append((af, c, k - 1))
                    age[c], last_swap[c] = 0, k - 1
            for x in fails[fails.failure_flight == k].itertuples(index=False):
                if last_swap[x.component] < x.installed:  # not swapped in time: it fails, gets replaced
                    age[x.component] = -1
            for c in COMPONENTS:
                age[c] += 1
    return pd.DataFrame(rows, columns=["airframe_id", "component", "flight_idx"])


def charger_ir_removals(flights: pd.DataFrame, level_mohm: float) -> pd.DataFrame:
    """Retire a pack when the charger's pre-flight resistance reading passes a level."""
    hit = flights[flights.pack_ir_mohm >= level_mohm]
    return pd.DataFrame(
        {"airframe_id": hit.airframe_id, "component": "battery", "flight_idx": hit.flight_idx - 1}
    )


def score_fixed_interval(
    flights: pd.DataFrame, cost: CostModel, motor_interval: int, battery_interval: int
) -> dict:
    rem = scheduled_removals(flights, {"motor": motor_interval, "battery": battery_interval})
    return score_removals(rem, flights, cost)


def score_fixed_motors_ir_packs(flights, cost, motor_interval: int, ir_level: float) -> dict:
    rem = pd.concat(
        [
            scheduled_removals(flights, {"motor": motor_interval, "battery": NEVER}),
            charger_ir_removals(flights, ir_level),
        ],
        ignore_index=True,
    )
    return score_removals(rem, flights, cost, {"battery": "part"})


def score_model_motors_ir_packs(status, flights, cost, ir_level: float) -> dict:
    rem = pd.concat(
        [model_removals(status, MOTOR_COMPONENTS), charger_ir_removals(flights, ir_level)], ignore_index=True
    )
    return score_removals(
        rem, flights, cost, {**dict.fromkeys(MOTOR_COMPONENTS, "cooldown"), "battery": "part"}
    )


INTERVAL_GRID = (10, 15, 20, 25, 30, 40, 50, 60, 80, NEVER)


def best_fixed_interval(flights: pd.DataFrame, cost: CostModel, grid=INTERVAL_GRID):
    """Intervals with the lowest cost on `flights` (use the training airframes).

    Motor and pack costs add up separately, so each interval is chosen alone.
    """
    motor = min(grid, key=lambda m: score_fixed_interval(flights, cost, m, NEVER)["cost_per_100_flights"])
    battery = min(grid, key=lambda b: score_fixed_interval(flights, cost, NEVER, b)["cost_per_100_flights"])
    return motor, battery


def best_ir_level(flights: pd.DataFrame, cost: CostModel) -> float:
    """Charger resistance level (mOhm) with the lowest pack cost on `flights`."""
    grid = np.quantile(flights.pack_ir_mohm, np.linspace(0.5, 0.995, 40))
    return float(
        min(grid, key=lambda g: score_fixed_motors_ir_packs(flights, cost, NEVER, g)["cost_per_100_flights"])
    )
