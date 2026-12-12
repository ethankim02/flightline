"""Physics-light quadrotor telemetry model.

This is not a flight dynamics simulator. It models the few relationships that
health monitoring depends on, so that faults leave the same kind of footprint
they leave in real PX4 / ArduPilot logs:

* thrust needed to hold altitude grows with total mass, tilt and climb rate
* rotor power follows momentum theory (P ~ T^1.5), plus parasitic drag power
* a worn motor needs a higher command for the same thrust, runs hotter and
  shakes the airframe at its rotation rate
* pack voltage = open-circuit voltage(SoC) - I*R - RC transient, so an aged
  pack with higher internal resistance sags harder under load
* GPS innovation test ratio = position disagreement / gate, the quantity the
  EKF uses to accept or reject a GPS measurement

Everything runs vectorised over one flight. The only sequential dependency
(current depends on voltage, voltage depends on charge drawn) is solved with
two fixed-point passes, which converge to <0.1 % for these parameter ranges.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

G = 9.81
RHO = 1.2
N_MOTORS = 4
CELLS = 6
DT = 0.5  # seconds between log rows (2 Hz)
# Per-sortie spread in the motor split (see simulate_flight).
SORTIE_CG_SD = 0.008  # share of total thrust, about 3 % of a motor's 0.25
SORTIE_EFF_SD = 0.025  # log efficiency

# Motor arm angles for an X-quad, used to project per-motor vibration onto x/y.
ARM_ANGLES = np.deg2rad([45, 135, 225, 315])


@dataclass
class Airframe:
    """Static, per-vehicle properties (manufacturing spread lives here)."""

    airframe_id: str
    empty_mass_kg: float = 6.2
    t_max_n: float = 48.0  # max thrust per motor at nominal voltage
    disk_area_m2: float = 0.165  # 18" prop
    figure_of_merit: float = 0.62
    cd_area_m2: float = 0.08
    motor_eff: np.ndarray = field(default_factory=lambda: np.ones(N_MOTORS))
    cg_offset: np.ndarray = field(default_factory=lambda: np.zeros(N_MOTORS))
    base_vibe: float = 4.0
    pack_capacity_ah: float = 16.0
    pack_r0_ohm: float = 0.022

    @classmethod
    def sample(cls, airframe_id: str, rng: np.random.Generator) -> Airframe:
        return cls(
            airframe_id=airframe_id,
            empty_mass_kg=rng.normal(6.2, 0.08),
            motor_eff=np.clip(rng.normal(1.0, 0.015, N_MOTORS), 0.95, 1.05),
            cg_offset=rng.normal(0, 0.015, N_MOTORS),
            base_vibe=rng.normal(4.0, 0.4),
            pack_capacity_ah=rng.normal(16.0, 0.2),
            pack_r0_ohm=rng.normal(0.022, 0.0015),
        )


@dataclass
class FlightConditions:
    """Per-flight operating context: what the ops team knows before take-off."""

    payload_kg: float
    route_km: float
    cruise_mps: float
    cruise_alt_m: float
    wind_mps: float
    wind_dir_rad: float
    ambient_c: float
    gust_sigma: float

    @classmethod
    def sample(cls, rng: np.random.Generator) -> FlightConditions:
        payload = float(rng.choice([0.0, rng.uniform(0.5, 2.5)], p=[0.15, 0.85]))
        # Dispatch rule: heavier parcels get shorter routes so a healthy pack
        # lands with >25 % reserve. Brownouts therefore mean something is wrong.
        return cls(
            payload_kg=payload,
            route_km=rng.uniform(1.5, 3.9 - 0.6 * payload),
            cruise_mps=rng.uniform(11, 15),
            cruise_alt_m=rng.uniform(50, 90),
            wind_mps=float(np.clip(rng.gamma(2.0, 1.6), 0, 10.0)),  # ops wind limit 10 m/s
            wind_dir_rad=rng.uniform(0, 2 * np.pi),
            ambient_c=rng.normal(22, 8),
            gust_sigma=rng.uniform(0.5, 2.0),
        )


@dataclass
class HealthState:
    """Component condition going into a flight (0 = new, 1 = end of life)."""

    motor_wear: np.ndarray = field(default_factory=lambda: np.zeros(N_MOTORS))
    pack_r_mult: float = 1.0  # internal resistance multiplier vs new
    pack_capacity_mult: float = 1.0


@dataclass
class InFlightEvent:
    """A fault that starts during the flight."""

    kind: str  # prop_damage | gps_spoof | gps_jam | esc_desync | motor_failure
    onset_s: float
    motor: int | None = None
    # prop_damage: fraction of a "bad" chip; gps_spoof: drift m/s; gps_jam: depth 0-1;
    # esc_desync: seconds of intermittent stalls before the ESC stops restarting
    magnitude: float = 1.0


def mission_profile(cond: FlightConditions, rng: np.random.Generator):
    """Return (phase labels, ground speed, vertical speed, heading) at DT spacing.

    Out-and-back delivery: climb, cruise out, descend, hover drop, climb,
    cruise back, descend and land.
    """
    climb_s = cond.cruise_alt_m / 3.0
    cruise_s = cond.route_km * 1000 / cond.cruise_mps
    drop_alt = 15.0
    descend_s = (cond.cruise_alt_m - drop_alt) / 2.5
    hover_s = rng.uniform(20, 45)
    land_s = cond.cruise_alt_m / 2.0
    segments = [
        ("climb", climb_s, 0.0, 3.0),
        ("cruise_out", cruise_s, cond.cruise_mps, 0.0),
        ("descend", descend_s, 0.0, -2.5),
        ("hover", hover_s, 0.0, 0.0),
        ("climb", descend_s, 0.0, 2.5),
        ("cruise_back", cruise_s, cond.cruise_mps, 0.0),
        ("land", land_s, 0.0, -2.0),
    ]
    heading = rng.uniform(0, 2 * np.pi)
    phases, gs, vz, hdg = [], [], [], []
    for name, dur, speed, climb in segments:
        n = max(round(dur / DT), 1)
        phases += [name] * n
        # smooth acceleration into/out of cruise over ~6 s
        ramp = np.ones(n)
        if speed > 0:
            k = min(12, n // 2)
            ramp[:k] = np.linspace(0.2, 1, k)
            ramp[-k:] = np.linspace(1, 0.2, k)
        gs.append(speed * ramp)
        vz.append(np.full(n, climb))
        h = heading if name != "cruise_back" else heading + np.pi
        hdg.append(np.full(n, h))
    return np.array(phases), np.concatenate(gs), np.concatenate(vz), np.concatenate(hdg)


def ocv_per_cell(soc: np.ndarray) -> np.ndarray:
    """LiPo open-circuit voltage curve with the usual knee below ~10 % SoC."""
    soc = np.clip(soc, 0.0, 1.0)
    return 3.30 + 0.75 * soc + 0.15 * (1 - np.exp(-20 * soc))


def _ou(n: int, sigma: float, tau_s: float, rng: np.random.Generator) -> np.ndarray:
    """Ornstein-Uhlenbeck noise (gusts, slow sensor wander)."""
    a = np.exp(-DT / tau_s)
    eps = rng.normal(0, sigma * np.sqrt(1 - a * a), n)
    out = np.empty(n)
    out[0] = rng.normal(0, sigma)
    for i in range(1, n):
        out[i] = a * out[i - 1] + eps[i]
    return out


def simulate_flight(
    frame: Airframe,
    cond: FlightConditions,
    health: HealthState,
    events: list[InFlightEvent],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict]:
    """Simulate one flight. Returns (telemetry, outcome).

    outcome holds what actually happened: whether the flight was cut short by a
    hard failure and when (failure_s), plus the minimum loaded cell voltage.
    """
    phase, gs, vz, hdg = mission_profile(cond, rng)
    n = len(phase)
    t = np.arange(n) * DT

    # --- air data -------------------------------------------------------------
    gust = _ou(n, cond.gust_sigma, 4.0, rng)
    wind_vec = cond.wind_mps * np.array([np.cos(cond.wind_dir_rad), np.sin(cond.wind_dir_rad)])
    v_ground = np.stack([gs * np.cos(hdg), gs * np.sin(hdg)], axis=1)
    v_air_vec = v_ground - wind_vec
    v_air = np.linalg.norm(v_air_vec, axis=1) + np.abs(gust)

    mass = frame.empty_mass_kg + cond.payload_kg
    drag = 0.5 * RHO * frame.cd_area_m2 * v_air**2
    az = np.gradient(vz, DT) + np.gradient(gs, DT) * 0.15  # crude manoeuvre load
    lift_needed = mass * (G + az)
    total_thrust = np.sqrt(lift_needed**2 + drag**2)
    tilt_deg = np.rad2deg(np.arctan2(drag, lift_needed))

    # Thrust split: airframe CG offset, where the payload and pack sat on this
    # sortie, plus control noise; desync / failures redistribute.
    # The per-sortie terms are sized from real flights: across healthy
    # CrazyPAD flights of one airframe the steady motor-command ratio moves by
    # 2-3 % (sd) from flight to flight (results/real/crazypad.json,
    # normal_within_airframe_sd). Without them the simulator gave 0.07 %.
    sortie_cg = rng.normal(0, SORTIE_CG_SD, N_MOTORS)
    share = 0.25 + frame.cg_offset[None, :] + sortie_cg[None, :] + rng.normal(0, 0.004, (n, N_MOTORS))
    share = share / share.sum(axis=1, keepdims=True)

    # Props come off for transport and go back on; each mount and blade nick is
    # a little different.
    sortie_eff = np.exp(rng.normal(0, SORTIE_EFF_SD, N_MOTORS))
    motor_eff = frame.motor_eff * sortie_eff * (1 - 0.20 * np.clip(health.motor_wear, 0, 1))
    eff = np.tile(motor_eff, (n, 1))
    vibe_extra = np.zeros((n, N_MOTORS))
    vibe_extra += 28.0 * np.clip(health.motor_wear, 0, 1) ** 1.3
    heat_extra = np.tile(25.0 * np.clip(health.motor_wear, 0, 1), (n, 1))

    gps_drift_m = np.zeros(n)
    jam = np.zeros(n)
    motor_dead = np.zeros((n, N_MOTORS), dtype=bool)
    stalled = np.zeros(n, dtype=bool)

    for ev in events:
        on = t >= ev.onset_s
        if ev.kind == "prop_damage":
            # chipped blade: lost efficiency + strong 1x-rev imbalance. A bad
            # chip (magnitude > 1) cracks further and the blade lets go.
            eff[on, ev.motor] *= 1 - 0.10 * ev.magnitude
            vibe_extra[on, ev.motor] += 22.0 * ev.magnitude
            if ev.magnitude > 1.0:
                release = ev.onset_s + rng.uniform(60, 300)
                growing = on & (t < release)
                vibe_extra[growing, ev.motor] += 15.0 * (t[growing] - ev.onset_s) / (release - ev.onset_s)
                motor_dead[t >= release, ev.motor] = True
        elif ev.kind == "motor_failure":
            motor_dead[on, ev.motor] = True
        elif ev.kind == "esc_desync":
            # Lost commutation: the ESC drops sync for a fraction of a second and
            # restarts, more and more often, until one stall does not recover.
            after = np.clip(t - ev.onset_s, 0, None)
            rate = np.where(on, 1 / 30 + after / (6 * ev.magnitude), 0.0)  # stalls per second
            starts = rng.random(n) < rate * DT
            stall = np.convolve(starts, np.ones(2), mode="full")[:n] > 0  # ~1 s each
            eff[stall, ev.motor] *= 0.35  # spins down, the controller pushes more current in
            vibe_extra[stall, ev.motor] += 12.0
            stalled |= stall
            motor_dead[t >= ev.onset_s + ev.magnitude, ev.motor] = True
        elif ev.kind == "gps_spoof":
            # slow walk-off: designed to stay under the gate for a while
            gps_drift_m += np.where(on, (t - ev.onset_s) * ev.magnitude, 0.0)
        elif ev.kind == "gps_jam":
            ramp = np.clip((t - ev.onset_s) / 40.0, 0, 1)
            jam = np.maximum(jam, ramp * ev.magnitude)

    any_dead = motor_dead.any(axis=1)
    # A quad cannot hold attitude on 3 motors; the remaining motors saturate.
    share = np.where(motor_dead, 0.0, share)
    share = share / share.sum(axis=1, keepdims=True)

    thrust_i = total_thrust[:, None] * share
    induced = thrust_i**1.5 / np.sqrt(2 * RHO * frame.disk_area_m2) / frame.figure_of_merit
    parasitic = (0.5 * RHO * frame.cd_area_m2 * v_air**3)[:, None] / N_MOTORS
    p_motor = (induced + parasitic) / np.clip(eff, 0.3, None) / 0.85  # 0.85 ESC+motor
    p_total = p_motor.sum(axis=1) + 25.0  # avionics

    # --- battery: two fixed-point passes ------------------------------------
    cap_ah = frame.pack_capacity_ah * health.pack_capacity_mult
    r_pack = frame.pack_r0_ohm * health.pack_r_mult * (1 + 0.012 * np.clip(20 - cond.ambient_c, 0, None))
    v = np.full(n, CELLS * 4.0)
    for _ in range(2):
        current = p_total / v
        ah = np.cumsum(current) * DT / 3600
        soc = 1.0 - ah / cap_ah
        # RC branch: first-order low-pass of current
        a = np.exp(-DT / 30.0)
        i_rc = np.empty(n)
        i_rc[0] = current[0] * (1 - a)
        for i in range(1, n):
            i_rc[i] = a * i_rc[i - 1] + (1 - a) * current[i]
        v = CELLS * ocv_per_cell(soc) - current * r_pack - i_rc * 0.6 * r_pack
    cell_v = v / CELLS

    # Motor command: thrust = Tmax * eff * (V/Vnom)^2 * u^2
    v_ratio = (v / (CELLS * 3.9))[:, None]
    u = np.sqrt(thrust_i / (frame.t_max_n * np.clip(eff, 0.3, None))) / v_ratio
    u = np.where(motor_dead, 0.0, u)
    saturated = u > 1.0
    u = np.clip(u + rng.normal(0, 0.006, u.shape), 0, 1)
    rpm = 7200 * u * np.sqrt(v_ratio)

    # --- vibration (PX4-style accel vibration metric, m/s^2) ---------------
    rpm_k = rpm / 1000
    common = frame.base_vibe + 0.35 * rpm_k.mean(axis=1) + 0.4 * np.abs(gust)
    per_motor = vibe_extra * (rpm_k / 5.0)
    vibe_x = common + np.abs(per_motor @ np.cos(ARM_ANGLES)) + 0.3 * per_motor.sum(axis=1)
    vibe_y = common + np.abs(per_motor @ np.sin(ARM_ANGLES)) + 0.3 * per_motor.sum(axis=1)
    vibe_z = 0.8 * common + 0.5 * per_motor.sum(axis=1)
    vibe = np.stack([vibe_x, vibe_y, vibe_z], axis=1)
    vibe *= rng.lognormal(0, 0.08, vibe.shape)

    # --- ESC temperature: first-order thermal model per motor ----------------
    i_motor = p_motor / v[:, None]
    target = cond.ambient_c + 1.1 * i_motor + heat_extra
    tau = 90.0
    a = np.exp(-DT / tau)
    esc_t = np.empty((n, N_MOTORS))
    esc_t[0] = cond.ambient_c + 3
    for i in range(1, n):
        esc_t[i] = a * esc_t[i - 1] + (1 - a) * target[i]
    esc_t += rng.normal(0, 0.4, esc_t.shape)

    # --- attitude tracking error --------------------------------------------
    imbalance = np.abs(per_motor).sum(axis=1)
    att_sigma = 0.6 + 0.12 * np.abs(gust) + 0.02 * imbalance + 0.25 * saturated.any(axis=1) + 2.5 * stalled
    roll_err = rng.normal(0, 1, n) * att_sigma
    pitch_err = rng.normal(0, 1, n) * att_sigma
    roll_err = np.where(any_dead, roll_err + np.cumsum(any_dead) * 2.5, roll_err)

    # --- GPS ----------------------------------------------------------------
    sats = np.clip(np.round(15 + _ou(n, 1.5, 60, rng) - 13 * jam), 0, 24)
    # Receiver's own jamming indicator (u-blox / PX4 SensorGps.jamming_indicator, 0-255).
    jam_ind = np.clip(35 + 170 * jam + rng.normal(0, 6, n), 0, 255)
    hdop = np.clip(0.6 + 5.5 / np.clip(sats, 3, None) + 2.5 * jam + rng.normal(0, 0.03, n), 0.5, 20)
    eph = 0.9 * hdop + rng.normal(0, 0.05, n)
    multipath = np.abs(_ou(n, 0.35, 8, rng))
    gate = 3.0 * np.sqrt(eph**2 + 0.5**2)
    innov_m = np.abs(multipath + gps_drift_m + rng.normal(0, 0.15, n)) + 1.5 * jam * np.abs(
        rng.normal(0, 1, n)
    )
    innov_ratio = innov_m / gate

    # --- outcome: when does a hard failure end the flight? --------------------
    failure_s = np.nan
    failure_kind = None
    brownout = (cell_v < 3.05) & (t > 30)
    if brownout.any():
        failure_s, failure_kind = float(t[np.argmax(brownout)]), "battery_brownout"
    if any_dead.any():
        f = float(t[np.argmax(any_dead)]) + 3.0  # a few seconds until loss of control
        if np.isnan(failure_s) or f < failure_s:
            failure_s, failure_kind = f, "loss_of_control"
    ekf_reject = innov_ratio > 1.0
    # sustained rejection (>5 s) = navigation failure / forced position-hold failsafe
    sustained = pd.Series(ekf_reject).rolling(int(5 / DT), min_periods=int(5 / DT)).sum().to_numpy() >= int(
        5 / DT
    )
    # A 3D fix needs at least four satellites; losing it for 5 s also ends in the failsafe.
    no_fix = pd.Series(sats < 4).rolling(int(5 / DT), min_periods=int(5 / DT)).sum().to_numpy() >= int(5 / DT)
    sustained |= no_fix
    if sustained.any() and (np.isnan(failure_s) or t[np.argmax(sustained)] < failure_s):
        failure_s, failure_kind = float(t[np.argmax(sustained)]), "nav_failure"

    df = pd.DataFrame(
        {
            "t_s": t,
            "phase": phase,
            "groundspeed_mps": gs + rng.normal(0, 0.1, n),
            "climb_mps": vz + rng.normal(0, 0.1, n),
            "airspeed_est_mps": v_air + rng.normal(0, 0.6, n),
            "tilt_deg": tilt_deg + rng.normal(0, 0.3, n),
            "battery_v": v + rng.normal(0, 0.03, n),
            "battery_a": current + rng.normal(0, 0.3, n),
            "roll_err_deg": roll_err,
            "pitch_err_deg": pitch_err,
            "vibe_x": vibe[:, 0],
            "vibe_y": vibe[:, 1],
            "vibe_z": vibe[:, 2],
            "gps_sats": sats,
            "gps_hdop": hdop,
            "gps_eph_m": eph,
            "gps_innov_ratio": innov_ratio,
            "gps_jamming": jam_ind,
        }
    )
    for j in range(N_MOTORS):
        df[f"motor{j + 1}_cmd"] = u[:, j]
        df[f"motor{j + 1}_rpm"] = rpm[:, j]
        df[f"esc{j + 1}_temp_c"] = esc_t[:, j]

    # The log ends shortly after a hard failure (crash, forced landing).
    if not np.isnan(failure_s):
        df = df[df.t_s <= failure_s + 5.0].reset_index(drop=True)

    outcome = {
        "failure_s": failure_s,
        "failure_kind": failure_kind,
        "min_cell_v": float(cell_v[: len(df)].min()),
        "duration_s": float(df.t_s.iloc[-1]),
        "energy_wh": float((p_total[: len(df)]).sum() * DT / 3600),
    }
    return df, outcome
