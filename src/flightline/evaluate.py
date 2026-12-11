"""Leakage-safe, event-level evaluation for in-flight fault detection.

Three decisions that matter more than the choice of model:

1. Split by airframe, not by row or by flight. Rows from the same sortie are
   near-duplicates, and flights from the same airframe share its quirks. A
   random row split lets a model memorise the test vehicle.
       train airframes  -> fit models on their commissioning flights
       calib airframes  -> pick each detector's alarm threshold
       test airframes   -> every number in the README
2. Calibrate every detector to the same false-alarm budget (share of healthy
   sorties with any alarm), then compare detection. Comparing AUROCs at
   different operating points hides the cost that ops actually pays.
3. Score events, not points. One alarm that fires 20 s after a prop strike is
   a success even though thousands of later rows are "missed"; one alarm in a
   healthy flight is a false alarm no matter how short. Point-wise metrics
   (and point-adjusted F1) reward the wrong behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .sim.vehicle import DT

EVENT_COMPONENT = {
    "prop_damage": "propulsion",
    "motor_failure": "propulsion",
    "esc_desync": "propulsion",
    "gps_spoof": "gps",
    "gps_jam": "gps",
    "battery_brownout": "battery",
}


@dataclass
class Split:
    train: list[str]
    calib: list[str]
    test: list[str]


def split_airframes(airframes, seed: int = 0, frac_train: float = 0.5, frac_calib: float = 0.2) -> Split:
    ids = np.array(sorted(airframes))
    rng = np.random.default_rng(seed)
    ids = ids[rng.permutation(len(ids))]
    n_tr = round(frac_train * len(ids))
    n_ca = round(frac_calib * len(ids))
    return Split(list(ids[:n_tr]), list(ids[n_tr : n_tr + n_ca]), list(ids[n_tr + n_ca :]))


def training_rows(feat: pd.DataFrame, flights: pd.DataFrame, airframes: list[str], max_flight_idx: int = 12):
    """Commissioning data: early flights with no incident report.

    We drop flights with a reported incident (ops would know: a crash, a
    forced landing, a GPS-loss failsafe). We do *not* drop flights where a part
    was quietly degrading, because nobody knows that at the time. That
    contamination is deliberate: it is the realistic condition.
    """
    ok = flights[
        flights.airframe_id.isin(airframes)
        & (flights.flight_idx < max_flight_idx)
        & (flights.event == "none")
    ].flight_id
    return feat[feat.flight_id.isin(ok)]


def persistent_score(score: np.ndarray, flight_ids: pd.Series, persist_s: float = 2.0) -> np.ndarray:
    """Rolling minimum over the persistence window: alarm iff this > threshold."""
    k = max(round(persist_s / DT), 1)
    s = pd.Series(score, index=flight_ids.index)
    return (
        s.groupby(flight_ids.to_numpy(), sort=False)
        .transform(lambda x: x.rolling(k, min_periods=k).min())
        .to_numpy()
    )


def calibrate_threshold(pscore: np.ndarray, flight_ids: pd.Series, healthy_ids, target_fa: float) -> float:
    """Smallest threshold that keeps the share of healthy sorties with an alarm <= target_fa."""
    per_flight = pd.Series(pscore, index=flight_ids.index).groupby(flight_ids.to_numpy()).max()
    per_flight = per_flight[per_flight.index.isin(healthy_ids)].fillna(-np.inf)
    return float(np.quantile(per_flight, 1 - target_fa, method="higher"))


def evaluate_detections(
    pscore: np.ndarray,
    feat: pd.DataFrame,
    flights: pd.DataFrame,
    threshold: float,
    explain: pd.Series | None = None,
) -> pd.DataFrame:
    """Per-flight outcome table on the evaluation flights."""
    d = pd.DataFrame(
        {"flight_id": feat.flight_id.to_numpy(), "t": feat.t_s.to_numpy(), "alarm": pscore > threshold}
    )
    if explain is not None:
        d["component"] = explain.to_numpy()
    fl = flights.set_index("flight_id").loc[d.flight_id.unique()]
    rows = []
    for fid, grp in d.groupby("flight_id", sort=False):
        info = fl.loc[fid]
        onset = info.event_onset_s
        alarms = grp[grp.alarm]
        has_event = info.event != "none"
        pre = alarms[alarms.t < onset] if has_event else alarms
        post = alarms[alarms.t >= onset] if has_event else alarms.iloc[0:0]
        first = post.iloc[0] if len(post) else None
        rows.append(
            {
                "flight_id": fid,
                "airframe_id": info.airframe_id,
                "condition": info.condition,
                "event": info.event,
                "duration_h": grp.t.iloc[-1] / 3600,
                "false_alarm": bool(len(pre)) if has_event else bool(len(alarms)),
                "detected": first is not None,
                "alarm_t": first.t if first is not None else np.nan,
                "delay_s": (first.t - onset) if first is not None else np.nan,
                "lead_s": (info.failure_s - first.t)
                if first is not None and not np.isnan(info.failure_s)
                else np.nan,
                "failure_s": info.failure_s,
                "component_pred": (first.component if first is not None and explain is not None else None),
                "component_true": EVENT_COMPONENT.get(info.event),
            }
        )
    return pd.DataFrame(rows)


def summarise(out: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Headline numbers with bootstrap 95 % intervals (resampling flights)."""
    rng = np.random.default_rng(seed)
    healthy = out[out.condition == "healthy"]
    events = out[out.event != "none"]
    ev_fail = events[events.failure_s.notna()]

    def ci(values: np.ndarray):
        if len(values) == 0:
            return [np.nan, np.nan]
        boots = [rng.choice(values, len(values), replace=True).mean() for _ in range(n_boot)]
        return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]

    caught_before = ev_fail.detected & (ev_fail.alarm_t < ev_fail.failure_s)
    iso = events[events.detected & events.component_pred.notna()]
    iso_ok = (
        iso.apply(lambda r: _component_match(r.component_pred, r.component_true), axis=1) if len(iso) else []
    )

    res = {
        "healthy_flights": len(healthy),
        "healthy_false_alarm_rate": float(healthy.false_alarm.mean()),
        "healthy_false_alarm_ci": ci(healthy.false_alarm.to_numpy(float)),
        "false_alarms_per_100h": float(100 * healthy.false_alarm.sum() / healthy.duration_h.sum()),
        "events": len(events),
        "event_recall": float(events.detected.mean()),
        "event_recall_ci": ci(events.detected.to_numpy(float)),
        "median_delay_s": float(events.delay_s.median()),
        "failure_events": len(ev_fail),
        "caught_before_failure": float(caught_before.mean()) if len(ev_fail) else np.nan,
        "median_lead_s": float(ev_fail.loc[caught_before, "lead_s"].median())
        if caught_before.any()
        else np.nan,
        "isolation_accuracy": float(np.mean(iso_ok)) if len(iso) else np.nan,
        "degraded_flight_alarm_rate": float(out[out.condition == "degraded"].false_alarm.mean()),
        "by_event": {},
    }
    for ev, grp in events.groupby("event"):
        gf = grp[grp.failure_s.notna()]
        res["by_event"][ev] = {
            "n": len(grp),
            "recall": float(grp.detected.mean()),
            "median_delay_s": float(grp.delay_s.median()) if grp.detected.any() else np.nan,
            "caught_before_failure": float((gf.detected & (gf.alarm_t < gf.failure_s)).mean())
            if len(gf)
            else np.nan,
        }
    return res


def _component_match(pred: str, true: str) -> bool:
    if pred is None or true is None:
        return False
    if true == "propulsion":
        return pred == "propulsion" or pred.startswith("motor")
    return pred == true


def operating_curve(
    pscore: np.ndarray, feat: pd.DataFrame, flights: pd.DataFrame, n: int = 40
) -> pd.DataFrame:
    """Event recall vs healthy-sortie false-alarm rate as the threshold moves.

    Reporting only, never used to choose thresholds.
    """
    d = pd.DataFrame({"flight_id": feat.flight_id.to_numpy(), "t": feat.t_s.to_numpy(), "s": pscore})
    fl = flights.set_index("flight_id")
    d["onset"] = d.flight_id.map(fl.event_onset_s)
    d["event"] = d.flight_id.map(fl.event)
    d["condition"] = d.flight_id.map(fl.condition)
    healthy_max = d[d.condition == "healthy"].groupby("flight_id").s.max()
    ev = d[(d.event != "none") & (d.t >= d.onset)].groupby("flight_id").s.max()
    all_ev = flights[flights.flight_id.isin(d.flight_id.unique()) & (flights.event != "none")].flight_id
    ev = ev.reindex(all_ev).fillna(-np.inf)
    qs = np.unique(np.quantile(healthy_max.dropna(), np.linspace(0.5, 1.0, n)))
    rows = [
        {"threshold": q, "fa_rate": float((healthy_max > q).mean()), "recall": float((ev > q).mean())}
        for q in qs
    ]
    return pd.DataFrame(rows)
