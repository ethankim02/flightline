"""Fleet-level simulation: many airframes flying many sorties while parts wear out.

Ground truth lives in the flights table, never in the telemetry columns, so a
detector cannot accidentally read the answer.

Fault model
-----------
Progressive (predictable, the predictive-maintenance problem):
  * motor bearing wear: each motor carries its own age in sorties, and the age
    at which its bearing starts to go is drawn from a wear-out (Weibull,
    shape 3) distribution, so an old motor is more likely to be the next one.
    Once started, wear grows over 12-23 sorties and ends in an in-flight
    motor failure.
  * battery pack ageing: every pack loses capacity and gains resistance with
    cycles; on top of that, a pack can start ageing fast at a cycle count
    drawn the same way. Resistance climbs until the pack browns out under
    load (the failure flight emerges from the physics, it is not scripted).
  Parts already in service when the record starts have a random age, and a
  part that fails is replaced with a new one (age 0, fresh draw).
Sudden (only detectable in flight, the anomaly-detection problem):
  * prop damage (a bad chip ends with the blade letting go), GPS spoofing
    drift, GPS jamming (a deep one loses the fix), ESC desync.

The rates are enriched so that a fleet of 30 airframes sees enough of each
fault to measure: 5.8 % of sorties are drawn with an in-flight event (about
4 % start before the sortie lands), against well under 0.1 % in a real
delivery fleet.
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

# Wear-out onset, in sorties of part age (Weibull shape, scale).
MOTOR_ONSET = (3.0, 95.0)
PACK_ONSET = (3.0, 85.0)
MAX_START_AGE = 40  # parts already in service have flown up to this many sorties


@dataclass
class FleetConfig:
    n_airframes: int = 30
    flights_per_airframe: int = 40
    seed: int = 7


def _onset_age(shape_scale: tuple[float, float], age_now: float, rng: np.random.Generator) -> float:
    """Age at which a defect starts, given the part has reached `age_now` without one."""
    k, lam = shape_scale
    return lam * ((age_now / lam) ** k - np.log(rng.random())) ** (1 / k)


@dataclass
class _Part:
    age: int
    onset: float
    life: int

    def severity(self) -> float:
        """0 before the defect starts, 1 at end of life."""
        return max(self.age - self.onset, 0.0) / self.life


def _new_motor(rng, age=0) -> _Part:
    return _Part(age, _onset_age(MOTOR_ONSET, age, rng), int(rng.integers(12, 24)))


def _new_pack(rng, age=0) -> _Part:
    return _Part(age, _onset_age(PACK_ONSET, age, rng), int(rng.integers(14, 26)))


def simulate_fleet(cfg: FleetConfig, out_dir: str | Path | None = None):
    """Simulate the fleet. Returns (telemetry, flights)."""
    rng = np.random.default_rng(cfg.seed)
    ids = [f"FL-{i + 1:02d}" for i in range(cfg.n_airframes)]
    telemetry, flights = [], []

    for airframe_id in ids:
        frame = Airframe.sample(airframe_id, rng)
        motors = [_new_motor(rng, int(rng.integers(MAX_START_AGE))) for _ in range(N_MOTORS)]
        pack = _new_pack(rng, int(rng.integers(MAX_START_AGE)))

        for f in range(cfg.flights_per_airframe):
            cond = FlightConditions.sample(rng)
            health = HealthState()
            sev = np.array([m.severity() for m in motors])
            health.motor_wear = np.minimum(sev, 1.0) ** 1.6
            # Normal ageing for every pack, plus fast ageing once its defect starts.
            batt_sev = pack.severity()
            health.pack_r_mult = 1 + 0.004 * pack.age + 7.0 * batt_sev**1.5
            health.pack_capacity_mult = 1 - 0.0008 * pack.age - 0.25 * batt_sev

            events: list[InFlightEvent] = []
            if (sev >= 1.0).any():
                events.append(InFlightEvent("motor_failure", rng.uniform(120, 500), int(np.argmax(sev))))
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
                        events.append(
                            InFlightEvent(kind, onset, int(rng.integers(N_MOTORS)), rng.uniform(60, 240))
                        )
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
            wear = health.motor_wear
            flights.append(
                {
                    "airframe_id": airframe_id,
                    "flight_id": flight_id,
                    "flight_idx": f,
                    **{f"cond_{k}": v for k, v in asdict(cond).items()},
                    "motor_wear": float(wear.max()),
                    "worn_motor": int(np.argmax(wear)) if wear.max() > 0 else None,
                    **{f"motor{j + 1}_wear": float(wear[j]) for j in range(N_MOTORS)},
                    **{f"motor{j + 1}_age": motors[j].age for j in range(N_MOTORS)},
                    "pack_age": pack.age,
                    # what the smart charger reports before the sortie (ops can see this)
                    "pack_ir_mohm": 1000 * frame.pack_r0_ohm * health.pack_r_mult * rng.lognormal(0, 0.03),
                    "battery_severity": batt_sev,
                    "pack_r_mult": health.pack_r_mult,
                    "event": ev.kind if ev else "none",
                    "event_onset_s": ev.onset_s if ev else np.nan,
                    "event_motor": ev.motor if ev else None,
                    "event_magnitude": ev.magnitude if ev else np.nan,
                    **outcome,
                }
            )

            # Every part flew one more sortie. After a hard failure the failed
            # part is replaced; any other repair work is left to the policies.
            for m in motors:
                m.age += 1
            pack.age += 1
            if outcome["failure_kind"] == "battery_brownout":
                pack = _new_pack(rng)
            if outcome["failure_kind"] == "loss_of_control" and ev is not None and ev.kind == "motor_failure":
                motors[ev.motor] = _new_motor(rng)

    telemetry = pd.concat(telemetry, ignore_index=True)
    flights = pd.DataFrame(flights)
    flights["condition"] = label_condition(flights)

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
