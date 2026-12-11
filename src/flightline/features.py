"""Feature engineering for flight telemetry.

Rule for everything in this module: a feature at time t may only use rows at
or before t in the same flight. Rolling windows are trailing (pandas default)
and always grouped by flight so one sortie never leaks into the next. The
test suite checks this by corrupting the future and asserting the past does
not move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .sim.vehicle import DT, N_MOTORS, ocv_per_cell

MOTORS = range(1, N_MOTORS + 1)
NOMINAL_CAPACITY_AH = 16.0
PHASES = ["climb", "cruise_out", "descend", "hover", "cruise_back", "land"]

# Pre-flight information an operator has: mission manifest and weather.
MANIFEST_COLS = {"cond_payload_kg": "payload_kg", "cond_ambient_c": "ambient_c"}


def _trailing(g: pd.core.groupby.SeriesGroupBy, seconds: float, how: str) -> pd.Series:
    w = max(round(seconds / DT), 1)
    roll = g.rolling(w, min_periods=1)
    out = getattr(roll, how)()
    return out.reset_index(level=0, drop=True)


def maintenance_epochs(flights: pd.DataFrame) -> pd.Series:
    """Count of repairs before each flight, from the incident/maintenance log.

    A flight that ended in a hard failure (forced landing, loss of control) is
    always followed by a repair before the airframe flies again. Ops knows
    this without any model, so it is fair to use: after a repair the
    airframe's "normal" must be relearned.
    """
    f = flights.sort_values(["airframe_id", "flight_idx"])
    failed = f.failure_kind.notna().astype(int)
    epoch = failed.groupby(f.airframe_id).transform(lambda x: x.shift(1, fill_value=0).cumsum())
    return epoch.reindex(flights.index)


def build_features(tel: pd.DataFrame, flights: pd.DataFrame) -> pd.DataFrame:
    """Add context and derived channels. Returns a new frame, same row order."""
    df = tel.copy()
    flights = flights.assign(maint_epoch=maintenance_epochs(flights))
    manifest = flights[["flight_id", "flight_idx", "maint_epoch", *MANIFEST_COLS]].rename(
        columns=MANIFEST_COLS
    )
    df = df.merge(manifest, on="flight_id", how="left", validate="many_to_one")
    g = df.groupby("flight_id", sort=False)

    cmds = df[[f"motor{j}_cmd" for j in MOTORS]].to_numpy()
    escs = df[[f"esc{j}_temp_c" for j in MOTORS]].to_numpy()
    df["cmd_mean"] = cmds.mean(axis=1)
    df["esc_mean"] = escs.mean(axis=1)
    # Each motor relative to the other three, as a log ratio. Thrust ~ u^2, so
    # a CG offset or a slightly weaker motor changes u_j / u_others by a fixed
    # factor whatever the payload or wind: the ratio is load-invariant and a
    # per-airframe baseline removes it exactly. A difference would not be.
    log_cmd = np.log(np.clip(cmds, 0.02, None))
    rise = np.clip(escs - df[["ambient_c"]].to_numpy(), 0, None) + 5.0  # temperature rise above ambient
    log_rise = np.log(rise)
    for j in MOTORS:
        others = [k - 1 for k in MOTORS if k != j]
        df[f"cmd_diff{j}"] = log_cmd[:, j - 1] - log_cmd[:, others].mean(axis=1)
        df[f"esc_diff{j}"] = log_rise[:, j - 1] - log_rise[:, others].mean(axis=1)
    df["vibe_mag"] = np.sqrt(df.vibe_x**2 + df.vibe_y**2 + df.vibe_z**2)
    df["att_err_deg"] = np.hypot(df.roll_err_deg, df.pitch_err_deg)

    # What the flight controller itself would know: coulomb-counted charge used.
    df["ah_used"] = g["battery_a"].cumsum() * DT / 3600
    df["soc_fc"] = 1 - df.ah_used / NOMINAL_CAPACITY_AH
    df["power_w"] = df.battery_v * df.battery_a
    # Apparent internal resistance: (nominal OCV at the FC's SoC - measured V) / I.
    # Load-normalised, so a heavy sortie and a light one read the same on a healthy pack.
    df["r_apparent_mohm"] = (
        1000 * (6 * ocv_per_cell(df.soc_fc.to_numpy()) - df.battery_v) / df.battery_a.clip(lower=5)
    )
    df["t_in_flight_s"] = df.t_s

    g = df.groupby("flight_id", sort=False)
    df["current_mean_60s"] = _trailing(g["battery_a"], 60, "mean")
    df["airspeed_mean_10s"] = _trailing(g["airspeed_est_mps"], 10, "mean")
    for p in PHASES:
        df[f"phase_{p}"] = (df.phase == p).astype(np.int8)
    return df


# Channels summarised for the window-based detectors (Isolation Forest, AE).
WINDOW_CHANNELS = [
    "battery_v",
    "battery_a",
    "r_apparent_mohm",
    "vibe_x",
    "vibe_y",
    "vibe_z",
    "att_err_deg",
    "gps_hdop",
    "gps_sats",
    "gps_innov_ratio",
    "cmd_mean",
    *[f"cmd_diff{j}" for j in MOTORS],
    *[f"esc_diff{j}" for j in MOTORS],
]
WINDOW_CONTEXT = ["payload_kg", "ambient_c", "airspeed_mean_10s", "climb_mps", "soc_fc"]


def window_features(df: pd.DataFrame, seconds: float = 10.0) -> pd.DataFrame:
    """Trailing mean and std of each channel over `seconds`, plus context."""
    g = df.groupby("flight_id", sort=False)
    out = {}
    for c in WINDOW_CHANNELS:
        out[f"{c}__mean"] = _trailing(g[c], seconds, "mean")
        out[f"{c}__std"] = _trailing(g[c], seconds, "std").fillna(0.0)
    for c in WINDOW_CONTEXT:
        out[c] = df[c]
    return pd.DataFrame(out, index=df.index)
