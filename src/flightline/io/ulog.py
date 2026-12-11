"""Load a real PX4 flight log (.ulg) into flightline's telemetry schema.

    from flightline.io.ulog import load_ulog
    tel = load_ulog("my_flight.ulg", airframe_id="FL-01", flight_id="FL-01-001")

PX4 topics used (all standard in PX4 v1.12+ logs):

    battery_status          voltage_v, current_a
    actuator_outputs        output[0..3]   (PWM, normalised with pwm_min/max)
    vehicle_local_position  vx, vy, vz
    vehicle_attitude_setpoint / vehicle_attitude  for attitude tracking error
    sensor_combined         accelerometer_m_s2[0..2]  -> vibration metric
    vehicle_gps_position    satellites_used, hdop, eph
    estimator_status / estimator_innovation_test_ratios  gps position test ratio
    esc_status              esc[i].esc_temperature  (if the ESCs report it)

Everything is resampled onto the simulator's 2 Hz grid. Channels a log does
not contain are filled with NaN and the detectors skip those channels. The
mapping is deliberately in one table (TOPIC_MAP) so ArduPilot DataFlash or
other formats can be added the same way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..sim.vehicle import DT

# target column -> (topic, field, transform)
TOPIC_MAP = {
    "battery_v": ("battery_status", "voltage_v", None),
    "battery_a": ("battery_status", "current_a", None),
    "gps_sats": ("vehicle_gps_position", "satellites_used", None),
    "gps_hdop": ("vehicle_gps_position", "hdop", None),
    "gps_eph_m": ("vehicle_gps_position", "eph", None),
    "gps_innov_ratio": ("estimator_status", "hpos_test_ratio", None),
    **{f"motor{j + 1}_cmd": ("actuator_outputs", f"output[{j}]", "pwm") for j in range(4)},
    **{f"esc{j + 1}_temp_c": ("esc_status", f"esc[{j}].esc_temperature", None) for j in range(4)},
}

PWM_MIN, PWM_MAX = 1000.0, 2000.0


def _vibration(accel: pd.DataFrame, window_s: float = 0.5) -> pd.DataFrame:
    """Vibration metric like ArduPilot VIBE: std of high-passed acceleration."""
    out = {}
    for axis, col in zip("xyz", ["accelerometer_m_s2[0]", "accelerometer_m_s2[1]", "accelerometer_m_s2[2]"]):
        if col not in accel:
            continue
        a = accel[col]
        hp = a - a.rolling("1s").mean()
        out[f"vibe_{axis}"] = hp.rolling(f"{window_s}s").std()
    return pd.DataFrame(out)


def topics_to_frame(topics: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge PX4 topic tables (indexed by time in seconds) onto a 2 Hz grid."""
    t_end = max(df.index.max() for df in topics.values() if len(df))
    t_start = min(df.index.min() for df in topics.values() if len(df))
    grid = np.arange(t_start, t_end, DT)
    out = pd.DataFrame({"t_s": grid - t_start})

    def resample(series: pd.Series) -> np.ndarray:
        s = series[~series.index.duplicated()].sort_index()
        return np.interp(grid, s.index.to_numpy(), s.to_numpy(dtype=float), left=np.nan, right=np.nan)

    for col, (topic, field, transform) in TOPIC_MAP.items():
        df = topics.get(topic)
        if df is None or field not in df:
            out[col] = np.nan
            continue
        v = resample(df[field])
        if transform == "pwm":
            v = np.clip((v - PWM_MIN) / (PWM_MAX - PWM_MIN), 0, 1)
        out[col] = v

    for j in range(4):
        out[f"motor{j + 1}_rpm"] = np.nan

    pos = topics.get("vehicle_local_position")
    if pos is not None and {"vx", "vy", "vz"} <= set(pos):
        out["groundspeed_mps"] = resample(np.hypot(pos.vx, pos.vy))
        out["climb_mps"] = resample(-pos.vz)
    else:
        out["groundspeed_mps"] = np.nan
        out["climb_mps"] = np.nan
    out["airspeed_est_mps"] = out["groundspeed_mps"]  # multirotors rarely log airspeed
    out["tilt_deg"] = np.nan

    att, sp = topics.get("vehicle_attitude"), topics.get("vehicle_attitude_setpoint")
    if (
        att is not None
        and sp is not None
        and {"roll", "pitch"} <= set(att)
        and {"roll_body", "pitch_body"} <= set(sp)
    ):
        out["roll_err_deg"] = np.rad2deg(resample(att.roll) - resample(sp.roll_body))
        out["pitch_err_deg"] = np.rad2deg(resample(att.pitch) - resample(sp.pitch_body))
    else:
        out["roll_err_deg"] = np.nan
        out["pitch_err_deg"] = np.nan

    acc = topics.get("sensor_combined")
    if acc is not None:
        acc = acc.copy()
        acc.index = pd.to_timedelta(acc.index, unit="s")
        vib = _vibration(acc)
        vib.index = vib.index.total_seconds()
        for c in ("vibe_x", "vibe_y", "vibe_z"):
            out[c] = resample(vib[c]) if c in vib else np.nan
    else:
        for c in ("vibe_x", "vibe_y", "vibe_z"):
            out[c] = np.nan

    out["phase"] = np.where(out.groundspeed_mps.fillna(0) > 3, "cruise_out", "hover")
    return out


def _quat_to_euler(q0, q1, q2, q3):
    roll = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1**2 + q2**2))
    pitch = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1))
    return roll, pitch


def load_ulog(path: str, airframe_id: str, flight_id: str) -> pd.DataFrame:
    """Read a .ulg file with pyulog and return a telemetry frame."""
    try:
        from pyulog import ULog
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install 'flightline[ulog]' to read PX4 logs") from e

    ulog = ULog(path)
    topics: dict[str, pd.DataFrame] = {}
    for d in ulog.data_list:
        if d.multi_id != 0 or d.name in topics:
            continue
        df = pd.DataFrame(d.data)
        df.index = df.pop("timestamp") / 1e6
        topics[d.name] = df
    att = topics.get("vehicle_attitude")
    if att is not None and "q[0]" in att:
        att["roll"], att["pitch"] = _quat_to_euler(att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"])
    # newer PX4 publishes the GPS test ratio on its own topic
    if "estimator_status" not in topics and "estimator_innovation_test_ratios" in topics:
        r = topics["estimator_innovation_test_ratios"]
        if "gps_hpos[0]" in r:
            topics["estimator_status"] = pd.DataFrame(
                {"hpos_test_ratio": np.hypot(r["gps_hpos[0]"], r["gps_hpos[1]"])}
            )
    tel = topics_to_frame(topics)
    tel.insert(0, "flight_id", flight_id)
    tel.insert(0, "airframe_id", airframe_id)
    return tel
