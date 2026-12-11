"""Fleet-level simulation: many airframes flying many sorties while parts wear out.

Ground truth lives in the flights table, never in the telemetry columns, so a
detector cannot accidentally read the answer.

Fault model
-----------
Progressive (predictable, the predictive-maintenance problem):
  * motor bearing wear on one motor: grows over ~12-25 flights, ends in an
    in-flight motor failure once wear reaches 1.0
  * battery pack ageing: internal resistance climbs until the pack browns out
    under load (the failure flight emerges from the physics, it is not scripted)
Sudden (only detectable in flight, the anomaly-detection problem):
  * prop damage, GPS spoofing drift, GPS jamming, ESC desync
After a hard failure the airframe gets the part replaced and returns to service.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .vehicle import (
    N_MOTORS,
    Airframe,
    FlightConditions,
    HealthState,
    InFlightEvent,
    simulate_flight,
)

SUDDEN_RATES = {  # probability per flight
    "prop_damage": 0.020,
    "gps_spoof": 0.020,
    "gps_jam": 0.012,
    "esc_desync": 0.006,
}


@dataclass
class FleetConfig:
    n_airframes: int = 30
    flights_per_airframe: int = 40
    frac_motor_wear: float = 0.25
    frac_battery_ageing: float = 0.20
    seed: int = 7


def _degradation_plan(cfg: FleetConfig, rng: np.random.Generator) -> dict[str, dict]:
    ids = [f"FL-{i + 1:02d}" for i in range(cfg.n_airframes)]
    order = rng.permutation(len(ids))
    n_motor = round(cfg.frac_motor_wear * len(ids))
    n_batt = round(cfg.frac_battery_ageing * len(ids))
    plan: dict[str, dict] = {a: {} for a in ids}
    for k in order[:n_motor]:
        plan[ids[k]]["motor_wear"] = {
            "motor": int(rng.integers(N_MOTORS)),
            "start": int(rng.integers(5, 18)),
            "life": int(rng.integers(12, 24)),
        }
    for k in order[n_motor : n_motor + n_batt]:
        plan[ids[k]]["battery_ageing"] = {
            "start": int(rng.integers(3, 12)),
            "life": int(rng.integers(14, 26)),
        }
    return plan


def simulate_fleet(cfg: FleetConfig, out_dir: str | Path | None = None):
    """Simulate the fleet. Returns (telemetry, flights)."""
    rng = np.random.default_rng(cfg.seed)
    plan = _degradation_plan(cfg, rng)
    telemetry, flights = [], []

    for airframe_id, faults in plan.items():
        frame = Airframe.sample(airframe_id, rng)
        motor_plan = faults.get("motor_wear")
        batt_plan = faults.get("battery_ageing")
        motor_epoch = 0  # flight index when the current motor was installed
        pack_epoch = 0
        normal_cycles = 0

        for f in range(cfg.flights_per_airframe):
            cond = FlightConditions.sample(rng)
            health = HealthState()
            wear_motor = None
            if motor_plan and f >= motor_plan["start"]:
                frac = (f - motor_plan["start"]) / motor_plan["life"]
                wear_motor = motor_plan["motor"]
                health.motor_wear[wear_motor] = min(frac, 1.0) ** 1.6
            # Normal pack ageing for everyone, accelerated ageing for the plan.
            normal_cycles += 1
            r_mult = 1 + 0.004 * (f - pack_epoch)
            cap_mult = 1 - 0.0008 * (f - pack_epoch)
            batt_sev = 0.0
            if batt_plan and f >= batt_plan["start"]:
                batt_sev = (f - batt_plan["start"]) / batt_plan["life"]
                r_mult += 7.0 * batt_sev**1.5
                cap_mult -= 0.25 * batt_sev
            health.pack_r_mult = r_mult
            health.pack_capacity_mult = cap_mult

            events: list[InFlightEvent] = []
            if wear_motor is not None and health.motor_wear[wear_motor] >= 1.0:
                events.append(InFlightEvent("motor_failure", rng.uniform(120, 500), wear_motor))
            for kind, p in SUDDEN_RATES.items():
                if rng.random() < p:
                    onset = rng.uniform(90, 600)
                    if kind == "prop_damage":
                        events.append(
                            InFlightEvent(kind, onset, int(rng.integers(N_MOTORS)), rng.uniform(0.5, 1.2))
                        )
                    elif kind == "gps_spoof":
                        events.append(InFlightEvent(kind, onset, None, rng.uniform(0.025, 0.08)))
                    elif kind == "gps_jam":
                        events.append(InFlightEvent(kind, onset, None, rng.uniform(0.6, 1.0)))
                    else:
                        events.append(InFlightEvent(kind, onset, int(rng.integers(N_MOTORS))))
            events = events[:1]  # one in-flight event per sortie keeps labels unambiguous

            df, outcome = simulate_flight(frame, cond, health, events, rng)
            flight_id = f"{airframe_id}-{f + 1:03d}"
            df.insert(0, "flight_id", flight_id)
            df.insert(0, "airframe_id", airframe_id)
            telemetry.append(df)

            ev = events[0] if events else None
            # An event that starts after the log ended never happened.
            if ev is not None and ev.onset_s > outcome["duration_s"]:
                ev = None
            if ev is None and outcome["failure_kind"] == "battery_brownout":
                ev = InFlightEvent("battery_brownout", outcome["failure_s"])
            motor_sev = float(health.motor_wear.max())
            flights.append(
                {
                    "airframe_id": airframe_id,
                    "flight_id": flight_id,
                    "flight_idx": f,
                    **{f"cond_{k}": v for k, v in asdict(cond).items()},
                    "motor_wear": motor_sev,
                    "worn_motor": wear_motor if motor_sev > 0 else None,
                    "battery_severity": batt_sev,
                    "pack_r_mult": r_mult,
                    "event": ev.kind if ev else "none",
                    "event_onset_s": ev.onset_s if ev else np.nan,
                    "event_motor": ev.motor if ev else None,
                    "event_magnitude": ev.magnitude if ev else np.nan,
                    **outcome,
                }
            )

            # Maintenance after a hard failure: replace the failed part.
            if outcome["failure_kind"] == "battery_brownout":
                pack_epoch = f + 1
                batt_plan = None
            if outcome["failure_kind"] == "loss_of_control" and ev is not None and ev.kind == "motor_failure":
                motor_epoch = f + 1
                motor_plan = None

    telemetry = pd.concat(telemetry, ignore_index=True)
    flights = pd.DataFrame(flights)
    flights["condition"] = label_condition(flights)
    del motor_epoch, normal_cycles

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        float_cols = telemetry.select_dtypes("float64").columns
        telemetry[float_cols] = telemetry[float_cols].astype("float32")
        telemetry.to_parquet(out / "telemetry.parquet", index=False)
        flights.to_parquet(out / "flights.parquet", index=False)
    return telemetry, flights


def label_condition(flights: pd.DataFrame) -> pd.Series:
    """healthy / degraded / event, used only for evaluation and training-set hygiene."""
    cond = np.where(flights.event != "none", "event", "healthy")
    degraded = (flights.motor_wear > 0.10) | (flights.battery_severity > 0.15)
    cond = np.where((cond == "healthy") & degraded, "degraded", cond)
    cond = np.where(flights.failure_kind.notna() & (cond == "healthy"), "event", cond)
    return pd.Series(cond, index=flights.index)
