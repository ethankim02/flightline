"""Event-level evaluation for in-flight fault detection.

Conventions used for every number in the README:

* Split by airframe. Train airframes fit the models (early sorties only), calib
  airframes set each detector's alarm threshold, test airframes are scored.
* Thresholds are set on calibration sorties an operator would call normal
  from their own records: no incident logged, and not among the ten sorties
  before any logged incident on that airframe (a post-incident review would
  quarantine those), after an analyst has replayed the ten highest-scoring of
  them (`review_top_sorties`). Unlogged faults can still be in that set.
* False alarm rates are scored on test sorties that are normal by the same
  operator rule *and* have no in-flight event in the simulator's record
  (`normal_sorties`). `no_fault_alarm_rate` adds the sorties flown on a part
  that is about to fail. Simulator labels are used only to score.
* A detection counts only if the alarm comes after the event starts and before
  the aircraft is lost (`failure_s`). An alarm after the failure is reported
  separately and is not a detection.
* Motor failures and battery brownouts are end-of-life failures, not
  in-flight events: the part has been wearing for many sorties and the failure
  moment is the end of that, not the start. They belong to prognostics. Here
  they get their own line: did any alarm fire in the failure sortie before
  the failure?
* An alarm before the event starts is not a detection. It is reported as
  `alarm_before_onset_rate`, the share of event sorties where that happened.
* An end-of-life failure counts as warned only if the alarm came at least
  `MIN_WARNING_S` before the failure; a second's notice changes nothing.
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
MIN_WARNING_S = 10.0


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


def review_top_sorties(
    pscore: np.ndarray, flight_ids: pd.Series, normal_ids, flights: pd.DataFrame, k: int
) -> pd.Series:
    """Normal ids after an analyst replays the `k` highest-scoring "normal" sorties.

    The calibration set is what ops can call normal from its own records, so
    it holds faults nobody logged (a nicked prop, a GPS spoof that did no
    harm). Those are exactly the sorties that set the alarm level. Replaying
    the top few, the way a reliability engineer would before signing off a
    threshold, finds them; the sorties found to carry an in-flight event are
    dropped. Quiet part wear is not something a replay shows, so it stays.
    """
    normal = set(normal_ids)
    per_flight = pd.Series(pscore, index=flight_ids.index).groupby(flight_ids.to_numpy()).max()
    top = per_flight[per_flight.index.isin(normal)].sort_values(ascending=False).head(k).index
    events = set(flights.loc[flights.event != "none", "flight_id"])
    found = {f for f in top if f in events}
    return pd.Series([f for f in normal_ids if f not in found], dtype=object)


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
    normal_ids=None,
) -> pd.DataFrame:
    """One row per evaluated sortie: what the alarm logic did and when.

    `peak` and `peak_in_window` keep the sortie's highest persistent score
    (overall, and inside the detection window), so the same table can be
    re-scored at any other threshold. `ops_normal` marks the sorties in
    `normal_ids`, the set alarm rates are measured on.
    """
    d = pd.DataFrame(
        {
            "flight_id": feat.flight_id.to_numpy(),
            "t": feat.t_s.to_numpy(),
            "s": pscore,
            "alarm": pscore > threshold,
        }
    )
    normal_ids = set(normal_ids) if normal_ids is not None else None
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
        in_window = grp.s[(grp.t >= onset) & (grp.t < end)] if has_window else grp.s.iloc[0:0]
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
                "ops_normal": (fid in normal_ids) if normal_ids is not None else info.event == "none",
                "any_alarm": bool(len(alarms)),
                "peak": float(grp.s.max()),
                "peak_in_window": float(in_window.max()) if len(in_window) else np.nan,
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


def _condition_split(normal: pd.DataFrame, no_fault: pd.DataFrame, out: pd.DataFrame) -> dict:
    """Alarm rates on normal sorties by part condition, and on the fault-free rest.

    The rest are the sorties `normal_flights` sets aside because a logged
    incident follows within ten sorties on the same airframe. They are split
    by what follows: a part wearing out (motor failure, pack brownout), or
    another incident (a fault that ended a flight). A sortie that comes
    before both is counted with the part failures.
    """
    healthy = normal[normal.condition == "healthy"]
    worn = normal[normal.condition == "degraded"]
    rest = no_fault.drop(normal.index)
    before_part = _before(rest, out[out.event.isin(END_OF_LIFE)])
    res = {}
    for key, t in (
        ("normal_healthy", healthy),
        ("normal_worn", worn),
        ("before_part_failure", rest[before_part]),
        ("before_other_incident", rest[~before_part]),
    ):
        res[f"{key}_alarm_rate"] = float(t.any_alarm.mean()) if len(t) else np.nan
        res[f"{key}_sorties"] = len(t)
    return res


def _flight_idx(flight_id: pd.Series) -> pd.Series:
    """Sortie number on its airframe, from ids of the form FL-07-012."""
    return flight_id.str.rsplit("-", n=1).str[-1].astype(int) - 1


def _before(t: pd.DataFrame, failures: pd.DataFrame, lookback: int = 10) -> np.ndarray:
    """Rows of `t` flown within `lookback` sorties before one of `failures` on the same airframe."""
    keys = ["seed", "airframe_id"] if "seed" in t and "seed" in failures else ["airframe_id"]
    hit = np.zeros(len(t), bool)
    if not len(t) or not len(failures):
        return hit
    idx = _flight_idx(t.flight_id).to_numpy()
    tk = t[keys].astype(str).agg("|".join, axis=1).to_numpy()
    fk = failures[keys].astype(str).agg("|".join, axis=1).to_numpy()
    for key, k in zip(fk, _flight_idx(failures.flight_id).to_numpy()):
        hit |= (tk == key) & (idx >= k - lookback) & (idx < k)
    return hit


def summarise(out: pd.DataFrame, prevalences=(0.001, 0.005, 0.02)) -> dict:
    """Headline numbers from a per-sortie table (one seed or several pooled).

    `normal_alarm_rate` is measured on `normal_sorties` (see the module
    docstring). `no_fault_alarm_rate` counts every sortie without an in-flight
    event, including those flown on a part that is about to fail;
    `healthy_alarm_rate` only those where every part is healthy. The
    `normal_*` rates split `normal_sorties` by the state of their parts.
    """
    no_fault = out[out.event == "none"]
    normal = normal_sorties(out)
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
        "no_fault_alarm_rate": float(no_fault.any_alarm.mean()),
        "healthy_alarm_rate": float(no_fault[no_fault.condition == "healthy"].any_alarm.mean()),
        "degraded_alarm_rate": float(no_fault[no_fault.condition == "degraded"].any_alarm.mean()),
        # The same split restricted to normal sorties, plus the fault-free
        # sorties left out of them because an incident follows within 10.
        **_condition_split(normal, no_fault, out),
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
        "motor_isolation_n": len(mot),
        "alarm_before_onset_rate": float(ev.alarm_before_onset.mean()) if len(ev) else np.nan,
        "end_of_life": {},
        "precision_at_prevalence": {str(p): precision_at(recall, fa, p) for p in prevalences},
        "by_event": {},
    }
    for name, grp in ev.groupby("event"):
        res["by_event"][name] = {
            "n": len(grp),
            "n_failed": int(grp.failure_s.notna().sum()),
            "recall": float(grp.detected.mean()),
            "median_delay_s": float(grp.delay_s.median()) if grp.detected.any() else np.nan,
        }
    for name, grp in eol.groupby("event"):
        warned = grp.detected & (grp.lead_s >= MIN_WARNING_S)
        res["end_of_life"][name] = {
            "n": len(grp),
            "warned": int(warned.sum()),
            "alarmed_too_late": int((grp.detected & ~warned).sum()),
            "median_lead_s": float(grp.lead_s[warned].median()) if warned.any() else np.nan,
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


def normal_sorties(t: pd.DataFrame) -> pd.DataFrame:
    no_fault = t[t.event == "none"]
    return no_fault[no_fault.ops_normal] if "ops_normal" in t else no_fault


DETECTION_STATS = {
    "recall": lambda t: t[t.inflight_event].detected.mean(),
    "normal_alarm_rate": lambda t: normal_sorties(t).any_alarm.mean(),
    "median_delay_s": lambda t: t[t.inflight_event].delay_s.median(),
}


def _component_match(pred: str, true: str) -> bool:
    if pred is None or true is None:
        return False
    if true == "propulsion":
        return pred == "propulsion" or pred.startswith("motor")
    return pred == true


def recall_at_alarm_rate(t: pd.DataFrame, rate: float) -> float:
    """Best recall reachable while at most `rate` of normal sorties alarm.

    Built from the per-sortie peaks, so it is an achievable operating point
    (a step function), not an interpolation. Averaged over seeds. Reporting
    only: it moves the threshold on the test airframes.
    """
    groups = t.groupby("seed") if "seed" in t else [(None, t)]
    vals = []
    for _, g in groups:
        normal = np.sort(normal_sorties(g).peak.to_numpy())[::-1]
        ev = g[g.inflight_event].peak_in_window.fillna(-np.inf).to_numpy()
        if not len(normal) or not len(ev):
            continue
        k = int(np.floor(rate * len(normal) + 1e-9))  # alarms allowed on normal sorties
        thr = normal[k] if k < len(normal) else -np.inf
        vals.append(float((ev > thr).mean()))
    return float(np.mean(vals)) if vals else np.nan


def operating_curve(t: pd.DataFrame, rates=None) -> pd.DataFrame:
    """Achievable recall at each normal-sortie alarm rate, from a per-sortie table."""
    rates = np.round(np.linspace(0, 0.2, 201), 4) if rates is None else np.asarray(rates)
    return pd.DataFrame({"fa_rate": rates, "recall": [recall_at_alarm_rate(t, r) for r in rates]})
