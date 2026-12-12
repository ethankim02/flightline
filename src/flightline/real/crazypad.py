"""Real flights: damaged propellers on two Crazyflie 2.1 quadrotors (CrazyPAD).

CrazyPAD (Masalimov et al., Data 2024, doi:10.3390/data9060079, MIT licence)
is a set of short scripted flights (take off, fly 2 m, land, about 26 s at
100 Hz) on two airframes, E8 and E9, with normal propellers and with known
defects: propellers cut shorter by 0.5 to 4 mm per blade, tape stuck on a
blade, and extra mass taped near a motor or hung on a string.

The question asked of it here is the one the fleet pipeline relies on: does
the load-invariant motor command ratio (`cmd_diff` in features.py, the log of
one motor's command against the mean log command of the other three) pick
out a weak rotor on real hardware, without any labelled faults to train on?

Method, kept deliberately small because there are only 12 normal flights:

1. Per flight, take the steady part (above 0.4 m, |vz| < 0.1 m/s) and the
   median command ratio of each motor.
2. Per airframe, the reference is the mean of its normal flights. A normal
   flight is scored against the mean of the *other* normal flights of the
   same airframe (leave one out), so normal flights are never scored against
   themselves.
3. Deviations are divided by one spread per motor, the pooled within-airframe
   standard deviation of normal flights (leave one out as well).
4. A flight alarms when any motor is more than `Z_ALARM` spreads above its
   reference. The motor with the largest positive deviation is the suspect.
   The level is fixed in advance, not tuned on the defect flights.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..io.crazyflie import read_usdlog

MOTORS = (1, 2, 3, 4)
Z_ALARM = 4.0
STEADY_Z_M = 0.4
STEADY_VZ_MS = 0.1
# Uncut blade length implied by the folder names: 46.5 mm + 0.5 mm cut, etc.
BLADE_MM = 47.0


def parse_condition(name: str) -> dict:
    """Read the defect from a CrazyPAD folder name.

    Returns the defect family, the motors it was applied to and, for cuts,
    the millimetres removed from each motor's two blades. Folder names mix
    Latin and Cyrillic "mm" and come in a few shapes:

        normal_flight
        cut_propeller_M3_2mm_1.5mm_43.5mm   blades cut 2 and 1.5 mm, 43.5 mm left
        cut_propeller_M3_2mm                one number only: cut size given, split not
        cut_M2_1мм_0.5мм_45.5мм_M1_1мм_1мм_45мм
        tape_on_propeller_M1_M3, add_weight_W1_near_M3, weight_on_string_W2_near_M3
    """
    n = name.replace("мм", "mm")
    if n == "normal_flight":
        return {"family": "normal", "motors": (), "cut_mm": {}, "cut_exact": True}
    for fam, prefix in (
        ("tape", "tape_on_propeller"),
        ("added_mass", "add_weight"),
        ("string_mass", "weight_on_string"),
    ):
        if n.startswith(prefix):
            motors = tuple(int(m) for m in re.findall(r"M(\d)", n))
            return {"family": fam, "motors": motors, "cut_mm": {}, "cut_exact": True}
    if n.lower().startswith("cut"):
        cut: dict[int, float] = {}
        exact = True
        for motor, spec in re.findall(r"[Mm](\d)_([0-9._m]+?)(?=_[Mm]\d|$)", n):
            vals = [float(v) for v in re.findall(r"([0-9.]+)mm", spec)]
            if len(vals) == 3:  # two blade cuts and the remaining length
                cut[int(motor)] = vals[0] + vals[1]
            elif len(vals) == 2 and abs(vals[1] - (BLADE_MM - vals[0])) < 1e-6:
                cut[int(motor)] = vals[0]  # one blade cut, remaining length given
            elif len(vals) == 2:
                cut[int(motor)] = vals[0] + vals[1]
            else:
                cut[int(motor)] = vals[0]
                exact = False
        return {"family": "cut", "motors": tuple(sorted(cut)), "cut_mm": cut, "cut_exact": exact}
    raise ValueError(f"unknown CrazyPAD condition {name!r}")


def flight_features(log: pd.DataFrame) -> dict:
    """Steady-flight summary of one motor log."""
    steady = (log["stateEstimate.z"] > STEADY_Z_M) & (log["stateEstimate.vz"].abs() < STEADY_VZ_MS)
    cmd = log.loc[steady, [f"motor.m{j}" for j in MOTORS]].to_numpy(float)
    cmd = cmd[(cmd > 0).all(axis=1)]
    lc = np.log(cmd)
    out = {"n_steady": len(cmd), "duration_s": float(log["t_s"].iloc[-1])}
    for k, j in enumerate(MOTORS):
        others = [i for i in range(4) if i != k]
        out[f"cmd_diff{j}"] = float(np.median(lc[:, k] - lc[:, others].mean(axis=1)))
    out["log_cmd_mean"] = float(np.median(lc.mean(axis=1)))
    out["vbat_v"] = float(log.loc[steady, "pm.vbatMV"].median() / 1000)
    out["roll_sd_deg"] = float(log.loc[steady, "stateEstimate.roll"].std())
    out["acc_z_sd_g"] = float(log.loc[steady, "stateEstimate.az"].std())
    return out


def load_flights(data_dir: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """One row per motor log under `data_dir/motor_data`.

    Three files in motor_data hold controller variables instead of motor
    commands; they are skipped and returned in the second list.
    """
    root = Path(data_dir) / "motor_data"
    rows, skipped = [], []
    for f in sorted(root.glob("*/*")):
        log = read_usdlog(f)
        rel = f"{f.parent.name}/{f.name}"
        if "motor.m1" not in log:
            skipped.append(rel)
            continue
        c = parse_condition(f.parent.name)
        row = {
            "file": rel,
            "airframe": f.name[:2],
            "condition": f.parent.name.replace("мм", "mm"),
            "family": c["family"],
            "defect_motors": "".join(str(m) for m in c["motors"]),
            "cut_exact": c["cut_exact"],
        }
        for j in MOTORS:
            row[f"cut_mm_m{j}"] = c["cut_mm"].get(j, 0.0)
        row.update(flight_features(log))
        rows.append(row)
    return pd.DataFrame(rows), skipped


def score(flights: pd.DataFrame, z_alarm: float = Z_ALARM) -> pd.DataFrame:
    """Add per-motor deviations, z-scores, the alarm and the suspect motor."""
    df = flights.copy()
    cols = [f"cmd_diff{j}" for j in MOTORS]
    normal = df["family"].eq("normal")
    ref = np.zeros((len(df), 4))
    sd = np.zeros((len(df), 4))
    for i, row in enumerate(df.itertuples()):
        same = normal & df["airframe"].eq(row.airframe) & (df.index != df.index[i])
        ref[i] = df.loc[same, cols].mean().to_numpy()
        # pooled within-airframe spread of the normal flights, this one left out
        pool = normal & (df.index != df.index[i])
        resid = df.loc[pool, cols] - df.loc[pool].groupby("airframe")[cols].transform("mean")
        dof = pool.sum() - df.loc[pool, "airframe"].nunique()
        sd[i] = np.sqrt((resid**2).sum().to_numpy() / dof)
    dev = df[cols].to_numpy() - ref
    z = dev / sd
    for k, j in enumerate(MOTORS):
        df[f"dev{j}"] = dev[:, k]
        df[f"z{j}"] = z[:, k]
    df["z_max"] = z.max(axis=1)
    # Two-sided variant, added after seeing that two cut propellers push the
    # other motors' ratios down more than they push their own up.
    df["z_abs_max"] = np.abs(z).max(axis=1)
    df["suspect"] = np.array(MOTORS)[z.argmax(axis=1)]
    df["alarm"] = df["z_max"] > z_alarm
    return df


def cut_on(row) -> float:
    """Millimetres removed from the most-cut propeller of the flight."""
    return max(row[f"cut_mm_m{j}"] for j in MOTORS)


def summarise(scored: pd.DataFrame, z_alarm: float = Z_ALARM) -> dict:
    """Numbers for the README, from a scored per-flight table."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    out: dict = {"z_alarm": z_alarm, "flights": len(scored)}
    out["flights_by_airframe"] = scored.groupby("airframe").size().to_dict()
    normal = scored[scored["family"].eq("normal")]
    out["normal_flights"] = len(normal)
    out["normal_alarms"] = int(normal["alarm"].sum())
    out["normal_z_max_max"] = float(normal["z_max"].max())

    fam = {}
    for name, g in scored[~scored["family"].eq("normal")].groupby("family"):
        y = np.r_[np.zeros(len(normal)), np.ones(len(g))]
        s = np.r_[normal["z_max"], g["z_max"]]
        fam[name] = {
            "flights": len(g),
            "alarms": int(g["alarm"].sum()),
            "auc_vs_normal": float(roc_auc_score(y, s)),
        }
    out["by_family"] = fam
    out["two_sided"] = {
        "normal_alarms": int((normal["z_abs_max"] > z_alarm).sum()),
        "by_family": {
            name: {"flights": len(g), "alarms": int((g["z_abs_max"] > z_alarm).sum())}
            for name, g in scored[~scored["family"].eq("normal")].groupby("family")
        },
    }

    cuts = scored[scored["family"].eq("cut")].copy()
    cuts["cut_mm"] = cuts.apply(cut_on, axis=1)
    # Right motor named: for a single cut propeller the suspect must be it; for
    # two cut propellers the suspect must be one of them.
    cuts["named"] = [str(s) in m for s, m in zip(cuts["suspect"], cuts["defect_motors"])]
    alarmed = cuts[cuts["alarm"]]
    out["cut_alarms_named_right"] = int(alarmed["named"].sum())
    out["cut_alarmed"] = len(alarmed)

    by_mm = []
    for (af, motors), g in cuts.groupby(["airframe", "defect_motors"]):
        for mm, h in g.groupby(g["cut_mm"].round(1)):
            by_mm.append(
                {
                    "airframe": af,
                    "motors": motors,
                    "cut_mm": float(mm),
                    "flights": len(h),
                    "alarms": int(h["alarm"].sum()),
                    "alarms_two_sided": int((h["z_abs_max"] > z_alarm).sum()),
                }
            )
    out["cut_by_size"] = by_mm

    # Dose-response on single-propeller M3 cuts with both blade cuts given.
    m3 = cuts[cuts["defect_motors"].eq("3") & cuts["cut_exact"]]
    out["m3_dose"] = {
        af: {
            "flights": len(g),
            "spearman_rho": float(spearmanr(g["cut_mm_m3"], g["dev3"]).statistic),
            "slope_per_mm": float(np.polyfit(g["cut_mm_m3"], g["dev3"], 1)[0]),
        }
        for af, g in m3.groupby("airframe")
    }
    # Smallest cut that alarmed on every flight of that size, per airframe.
    out["smallest_cut_always_caught_mm"] = {}
    for af, g in m3.groupby("airframe"):
        full = g.groupby("cut_mm_m3")["alarm"].all()
        caught = full[full]
        out["smallest_cut_always_caught_mm"][af] = float(caught.index.min()) if len(caught) else None

    # What the attitude and vibration channels see, for contrast.
    out["contrast_auc_cut_vs_normal"] = {}
    y = np.r_[np.zeros(len(normal)), np.ones(len(cuts))]
    for col in ("roll_sd_deg", "acc_z_sd_g", "z_max"):
        s = np.r_[normal[col], cuts[col]]
        out["contrast_auc_cut_vs_normal"][col] = float(roc_auc_score(y, s))
    # Spread of the ratio between normal flights of one airframe.
    cols = [f"cmd_diff{j}" for j in MOTORS]
    within = normal[cols] - normal.groupby("airframe")[cols].transform("mean")
    out["normal_within_airframe_sd"] = {c: float(within[c].std(ddof=1)) for c in cols}
    return out
