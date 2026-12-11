"""Load a real PX4 flight log (.ulg) into flightline's telemetry schema.

    from flightline.io.ulog import load_ulog
    tel = load_ulog("my_flight.ulg")                      # ids default to "unknown" / file name
    tel = load_ulog("my_flight.ulg", airframe_id="FL-01")  # same airframe across logs

PX4 topics used:

    battery_status          voltage_v, current_a
    actuator_motors         control[0..3], already 0..1 (PX4 v1.13+, preferred)
    actuator_outputs        output[0..3], PWM (1000-2000 us) or DShot (0-1999),
                            used when actuator_motors is missing
    vehicle_local_position  vx, vy, vz
    vehicle_attitude_setpoint / vehicle_attitude  for attitude tracking error
    sensor_combined         accelerometer_m_s2[0..2]  -> vibration metric
    vehicle_gps_position    satellites_used, hdop, eph (sensor_gps as fallback)
    estimator_status        pos_test_ratio (EKF2 horizontal position test ratio)
    estimator_innovation_test_ratios  gps_hpos[0..1], used when estimator_status
                            has no pos_test_ratio (newer firmware)
    esc_status              esc[i].esc_temperature  (if the ESCs report it)

Everything is resampled onto the simulator's 2 Hz grid. Channels a log does
not contain are filled with NaN.

What a real log does not have, and the detectors need from somewhere else:
  * flight phase: estimated here from ground speed only (moving / hovering);
    a mission plan or the navigator state would do better;
  * payload mass and ambient temperature: they come from the mission
    manifest and weather, not the log (`payload_kg`, `ambient_c` columns);
  * motor RPM: only with ESC telemetry.
The mapping lives in one table (TOPIC_MAP) so ArduPilot DataFlash or another
format can be added the same way.
"""

from __future__ import annotations

from pathlib import Path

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
    "gps_innov_ratio": ("estimator_status", "pos_test_ratio", None),
    **{f"motor{j + 1}_cmd": ("actuator_outputs", f"output[{j}]", "output") for j in range(4)},
    **{f"esc{j + 1}_temp_c": ("esc_status", f"esc[{j}].esc_temperature", None) for j in range(4)},
}

PWM_RANGE = (1000.0, 2000.0)
DSHOT_RANGE = (0.0, 1999.0)


def output_range(values: np.ndarray) -> tuple[float, float]:
    """Guess PWM vs DShot from the values seen while the motors are spinning.

    PWM outputs sit around 1000-2000 us; DShot outputs in PX4 are 0-1999 and
    commonly read a few hundred in hover. Disarmed samples (0 or the PWM
    disarmed value) are ignored.
    """
    v = values[np.isfinite(values) & (values > 0)]
    if len(v) and np.quantile(v, 0.05) >= 800:
        return PWM_RANGE
    return DSHOT_RANGE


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

    outputs = topics.get("actuator_outputs")
    lo, hi = PWM_RANGE
    if outputs is not None and "output[0]" in outputs:
        lo, hi = output_range(
            outputs[[f"output[{j}]" for j in range(4) if f"output[{j}]" in outputs]].to_numpy()
        )
    motors = topics.get("actuator_motors")
    for col, (topic, field, transform) in TOPIC_MAP.items():
        if transform == "output" and motors is not None:
            ctrl = field.replace("output", "control")
            if ctrl in motors:
                out[col] = np.clip(resample(motors[ctrl]), 0, 1)
                continue
        df = topics.get(topic)
        if df is None or field not in df:
            out[col] = np.nan
            continue
        v = resample(df[field])
        if transform == "output":
            v = np.clip((v - lo) / (hi - lo), 0, 1)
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


def load_ulog(path: str, airframe_id: str = "unknown", flight_id: str | None = None) -> pd.DataFrame:
    """Read a .ulg file with pyulog and return a telemetry frame.

    `flight_id` defaults to the file name. Pass the same `airframe_id` for logs
    from one vehicle so its baseline carries over between flights.
    """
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
    if "vehicle_gps_position" not in topics and "sensor_gps" in topics:
        topics["vehicle_gps_position"] = topics["sensor_gps"]
    add_gps_test_ratio(topics)
    tel = topics_to_frame(topics)
    tel.insert(0, "flight_id", flight_id or Path(path).stem)
    tel.insert(0, "airframe_id", airframe_id)
    return tel


def add_gps_test_ratio(topics: dict[str, pd.DataFrame]) -> None:
    """Newer firmware moved the GPS test ratios to their own topic, one per axis.

    EKF2 rejects the measurement if either horizontal axis fails its test, so
    the combined ratio is the larger of the two.
    """
    status = topics.get("estimator_status")
    if status is not None and "pos_test_ratio" in status:
        return
    r = topics.get("estimator_innovation_test_ratios")
    if r is not None and "gps_hpos[0]" in r:
        topics["estimator_status"] = pd.DataFrame(
            {"pos_test_ratio": np.maximum(r["gps_hpos[0]"], r["gps_hpos[1]"])}, index=r.index
        )
