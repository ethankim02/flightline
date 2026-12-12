"""Cut a small sample out of a pipeline run so the dashboard works right after cloning.

    python scripts/make_demo.py      # reads artifacts/seed_2001, writes demo/

Keeps a handful of held-out airframes that between them show each kind of
problem (a wearing motor, an ageing pack, GPS trouble, prop damage) plus one
that stays healthy, so the repo stays a few MB.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "seed_2001"
DST = ROOT / "demo"
N_AIRFRAMES = 5
ROUND = {
    "t_s": 1,
    **{f"motor{j}_cmd": 3 for j in range(1, 5)},
    "vibe_x": 2,
    "vibe_y": 2,
    "vibe_z": 2,
    "gps_innov_ratio": 3,
    "battery_v": 2,
    "nbm_score": 2,
    "limits_score": 2,
}
DEMO_COLS = ["airframe_id", "flight_id", "nbm_channel", *ROUND]


def pick_airframes(flights: pd.DataFrame, test_ids: list[str]) -> list[str]:
    f = flights[flights.airframe_id.isin(test_ids)]
    chosen: list[str] = []

    def take(mask):
        for af in f[mask].airframe_id.unique():
            if af not in chosen:
                chosen.append(af)
                return

    take(f.event == "motor_failure")
    take(f.battery_severity > 0)
    take(f.event == "gps_spoof")
    take(f.event == "prop_damage")
    per_af = f.groupby("airframe_id").agg(
        incidents=("event", lambda e: (e != "none").sum()),
        wear=("motor_wear", "max"),
        batt=("battery_severity", "max"),
    )
    quiet = per_af[(per_af.wear == 0) & (per_af.batt == 0)].sort_values("incidents")
    for af in quiet.index:
        if af not in chosen:
            chosen.append(af)
            break
    return chosen[:N_AIRFRAMES]


def main():
    import json

    flights = pd.read_parquet(SRC / "flights.parquet")
    test_ids = json.loads((SRC / "metrics.json").read_text())["split"]["test"]
    keep = pick_airframes(flights, test_ids)
    DST.mkdir(exist_ok=True)

    tel = pd.read_parquet(SRC / "dashboard_telemetry.parquet")
    tel = tel[tel.airframe_id.isin(keep)][DEMO_COLS].copy()
    # Rounded to what the plots can show; full-precision noise does not compress.
    for col, digits in ROUND.items():
        tel[col] = tel[col].round(digits).astype("float32")
    tel.to_parquet(DST / "dashboard_telemetry.parquet", index=False, compression="zstd", compression_level=19)
    flights[flights.airframe_id.isin(keep)].to_parquet(DST / "flights.parquet", index=False)
    st = pd.read_csv(SRC / "maintenance_status.csv")
    st[st.airframe_id.isin(keep)].to_csv(DST / "maintenance_status.csv", index=False)
    det = pd.read_csv(SRC / "detections.csv")
    det[det.flight_id.str.rsplit("-", n=1).str[0].isin(keep)].to_csv(DST / "detections.csv", index=False)
    shutil.copy(SRC / "operating_curves.csv", DST / "operating_curves.csv")
    shutil.copy(SRC / "thresholds.json", DST / "thresholds.json")
    size = sum(p.stat().st_size for p in DST.iterdir()) / 1e6
    print(f"demo/: airframes {', '.join(keep)} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
