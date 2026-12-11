"""Event-level evaluation for in-flight fault detection.

Conventions used for every number in the README:

* Split by airframe. Train airframes fit the models (early sorties only), calib
  airframes set each detector's alarm threshold, test airframes are scored.
* "Normal" sorties are the ones an operator would call normal from their own
  records: no incident logged, and not in the ten sorties before a logged hard
  failure on that airframe (a post-incident review would quarantine those).
  Thresholds are set on normal calib sorties. Simulator labels (`condition`,
  `event`) are used only to score.
* A detection counts only if the alarm comes after the event starts and before
  the aircraft is lost (`failure_s`). An alarm after the failure is reported
  separately and is not a detection.
* Motor failures and battery brownouts are end-of-life failures, not
  in-flight events: the part has been wearing for many sorties and the failure
  moment is the end of that, not the start. They belong to prognostics. Here
  they get their own line: did any alarm fire in the failure sortie before
  the failure?
* False alarms are counted on every sortie with no in-flight event, including
  sorties flown on a slowly degrading part, because that is what ops sees.
"""

from __future__ import annotations

from collections.abc import Callable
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
INFLIGHT_EVENTS = ["prop_damage", "esc_desync", "gps_spoof", "gps_jam"]
END_OF_LIFE = ["motor_failure", "battery_brownout"]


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


def normal_flights(flights: pd.DataFrame, airframes=None, lookback: int = 10) -> pd.Series:
    """Flight ids an operator would treat as normal, using only their own records.

    Excludes sorties with a logged incident (`failure_kind`) and the `lookback`
    sorties before one on the same airframe. Quiet degradation and unreported
    events stay in: nobody knows about them at the time.
    """
    f = flights if airframes is None else flights[flights.airframe_id.isin(airframes)]
    bad = f.failure_kind.notna().to_numpy().copy()
    fails = f[f.failure_kind.notna()][["airframe_id", "flight_idx"]]
    for af, k in fails.itertuples(index=False):
        bad |= ((f.airframe_id == af) & f.flight_idx.between(k - lookback, k)).to_numpy()
    return f.loc[~bad, "flight_id"]


def training_rows(feat: pd.DataFrame, flights: pd.DataFrame, airframes: list[str], max_flight_idx: int = 12):
    """Commissioning data: each train airframe's early sorties, minus logged incidents.

    Sorties where a part was quietly degrading, or a prop was nicked without
    anyone noticing, stay in. That contamination is the realistic condition.
    """
    ok = set(normal_flights(flights, airframes))
    early = flights[flights.flight_id.isin(ok) & (flights.flight_idx < max_flight_idx)].flight_id
    return feat[feat.flight_id.isin(set(early))]


def persistent_score(score: np.ndarray, flight_ids: pd.Series, persist_s: float = 2.0) -> np.ndarray:
    """Rolling minimum over the persistence window: alarm iff this > threshold."""
    k = max(round(persist_s / DT), 1)
    s = pd.Series(score, index=flight_ids.index)
    return (
        s.groupby(flight_ids.to_numpy(), sort=False)
        .transform(lambda x: x.rolling(k, min_periods=k).min())
        .to_numpy()
    )


def calibrate_threshold(pscore: np.ndarray, flight_ids: pd.Series, normal_ids, target_fa: float) -> float:
    """Smallest threshold that keeps the share of normal sorties with an alarm <= target_fa."""
    per_flight = pd.Series(pscore, index=flight_ids.index).groupby(flight_ids.to_numpy()).max()
    per_flight = per_flight[per_flight.index.isin(set(normal_ids))].fillna(-np.inf)
    return float(np.quantile(per_flight, 1 - target_fa, method="higher"))


def _motor_of(component) -> float:
    if isinstance(component, str) and component.startswith("motor "):
        return float(component.split()[1]) - 1  # 0-based, like event_motor
    return np.nan


def evaluate_detections(
    pscore: np.ndarray,
    feat: pd.DataFrame,
    flights: pd.DataFrame,
    threshold: float,
    explain: pd.Series | None = None,
) -> pd.DataFrame:
    """One row per evaluated sortie: what the alarm logic did and when."""
    d = pd.DataFrame(
        {"flight_id": feat.flight_id.to_numpy(), "t": feat.t_s.to_numpy(), "alarm": pscore > threshold}
    )
    if explain is not None:
        d["component"] = explain.to_numpy()
    fl = flights.set_index("flight_id").loc[d.flight_id.unique()]
    rows = []
    for fid, grp in d.groupby("flight_id", sort=False):
        info = fl.loc[fid]
        alarms = grp[grp.alarm]
        fail = info.failure_s
        end = fail if not np.isnan(fail) else np.inf
        inflight = info.event in INFLIGHT_EVENTS
        if inflight:
            onset = info.event_onset_s
        elif info.event in END_OF_LIFE:
            onset = 0.0
        else:
            onset = np.nan
        has_window = not np.isnan(onset)
        hit = alarms[(alarms.t >= onset) & (alarms.t < end)] if has_window else alarms.iloc[0:0]
        first = hit.iloc[0] if len(hit) else None
        comp = first.component if first is not None and explain is not None else None
        rows.append(
            {
                "flight_id": fid,
                "airframe_id": info.airframe_id,
                "condition": info.condition,
                "event": info.event,
                "inflight_event": inflight,
                "event_motor": info.get("event_motor", np.nan),
                "duration_h": grp.t.iloc[-1] / 3600,
                "any_alarm": bool(len(alarms)),
                "alarm_before_onset": bool((alarms.t < onset).any()) if has_window else False,
                "detected": first is not None,
                "alarm_after_failure_only": first is None and bool((alarms.t >= end).any()),
                "alarm_t": first.t if first is not None else np.nan,
                "delay_s": (first.t - onset) if first is not None and inflight else np.nan,
                "lead_s": (fail - first.t) if first is not None and not np.isnan(fail) else np.nan,
                "failure_s": fail,
                "component_pred": comp,
                "component_true": EVENT_COMPONENT.get(info.event),
                "motor_pred": _motor_of(comp),
            }
        )
    out = pd.DataFrame(rows)
    out["event_motor"] = pd.to_numeric(out.event_motor, errors="coerce")
    return out


def summarise(out: pd.DataFrame, prevalences=(0.005, 0.02)) -> dict:
    """Headline numbers from a per-sortie table (one seed or several pooled)."""
    normal = out[out.event == "none"]
    ev = out[out.inflight_event]
    ev_fail = ev[ev.failure_s.notna()]
    eol = out[out.event.isin(END_OF_LIFE)]

    iso = ev[ev.detected & ev.component_pred.notna()]
    iso_ok = [_component_match(p, t) for p, t in zip(iso.component_pred, iso.component_true)]
    mot = ev[ev.detected & ev.event_motor.notna() & ev.motor_pred.notna()]

    fa = float(normal.any_alarm.mean())
    recall = float(ev.detected.mean())
    res = {
        "normal_sorties": len(normal),
        "normal_alarm_rate": fa,
        "healthy_alarm_rate": float(normal[normal.condition == "healthy"].any_alarm.mean()),
        "degraded_alarm_rate": float(normal[normal.condition == "degraded"].any_alarm.mean()),
        "alarms_per_100h": float(100 * normal.any_alarm.sum() / normal.duration_h.sum()),
        "events": len(ev),
        "recall": recall,
        "failure_events": len(ev_fail),
        "recall_failure_events": float(ev_fail.detected.mean()) if len(ev_fail) else np.nan,
        "alarm_after_failure_only": int(ev.alarm_after_failure_only.sum()),
        "median_delay_s": float(ev.delay_s.median()),
        "median_lead_s": float(ev_fail.lead_s.median()) if ev_fail.detected.any() else np.nan,
        "subsystem_accuracy": float(np.mean(iso_ok)) if len(iso) else np.nan,
        "motor_accuracy": float((mot.motor_pred == mot.event_motor).mean()) if len(mot) else np.nan,
        "end_of_life_failures": len(eol),
        "end_of_life_warned": float(eol.detected.mean()) if len(eol) else np.nan,
        "end_of_life_median_lead_s": float(eol.lead_s.median()) if eol.detected.any() else np.nan,
        "precision_at_prevalence": {str(p): precision_at(recall, fa, p) for p in prevalences},
        "by_event": {},
    }
    for name, grp in ev.groupby("event"):
        res["by_event"][name] = {
            "n": len(grp),
            "recall": float(grp.detected.mean()),
            "median_delay_s": float(grp.delay_s.median()) if grp.detected.any() else np.nan,
        }
    return res


def precision_at(recall: float, false_alarm_rate: float, prevalence: float) -> float:
    """Share of alarmed sorties that really had an event, at a given event rate per sortie."""
    tp = recall * prevalence
    fp = false_alarm_rate * (1 - prevalence)
    return float(tp / (tp + fp)) if tp + fp > 0 else np.nan


def cluster_bootstrap(
    table: pd.DataFrame,
    stat: Callable[[pd.DataFrame], float],
    cluster=("seed", "airframe_id"),
    n_boot: int = 2000,
    seed: int = 0,
) -> list[float]:
    """95 % percentile interval, resampling whole airframes.

    Sorties from one airframe share its quirks and its worn parts, so they are
    not independent; resampling single sorties would give intervals that are
    too narrow.
    """
    table = table.reset_index(drop=True)
    groups = list(table.groupby(list(cluster), sort=False).indices.values())
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        v = stat(table.take(np.concatenate([groups[i] for i in pick])))
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return [np.nan, np.nan]
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


DETECTION_STATS = {
    "recall": lambda t: t[t.inflight_event].detected.mean(),
    "normal_alarm_rate": lambda t: t[t.event == "none"].any_alarm.mean(),
    "median_delay_s": lambda t: t[t.inflight_event].delay_s.median(),
}


def _component_match(pred: str, true: str) -> bool:
    if pred is None or true is None:
        return False
    if true == "propulsion":
        return pred == "propulsion" or pred.startswith("motor")
    return pred == true


def operating_curve(
    pscore: np.ndarray, feat: pd.DataFrame, flights: pd.DataFrame, n: int = 40
) -> pd.DataFrame:
    """In-flight event recall vs normal-sortie alarm rate as the threshold moves.

    Reporting only, never used to choose thresholds.
    """
    d = pd.DataFrame({"flight_id": feat.flight_id.to_numpy(), "t": feat.t_s.to_numpy(), "s": pscore})
    fl = flights.set_index("flight_id")
    d["onset"] = d.flight_id.map(fl.event_onset_s)
    d["end"] = d.flight_id.map(fl.failure_s).fillna(np.inf)
    d["event"] = d.flight_id.map(fl.event)
    normal_max = d[d.event == "none"].groupby("flight_id").s.max()
    inflight = d.event.isin(INFLIGHT_EVENTS)
    ev = d[inflight & (d.t >= d.onset) & (d.t < d.end)].groupby("flight_id").s.max()
    ev = ev.reindex(d[inflight].flight_id.unique()).fillna(-np.inf)
    qs = np.unique(np.quantile(normal_max.dropna(), np.linspace(0.5, 1.0, n)))
    rows = [
        {"threshold": q, "fa_rate": float((normal_max > q).mean()), "recall": float((ev > q).mean())}
        for q in qs
    ]
    return pd.DataFrame(rows)
