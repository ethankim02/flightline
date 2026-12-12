"""Score the real CrazyPAD flights and write the results the README quotes.

    git clone https://github.com/AerialRoboticsUUST/CrazyPAD /path/to/crazypad
    git -C /path/to/crazypad checkout 5448265fa1bbb3ce983a73a9336cc6e887886360
    python scripts/crazypad.py --data /path/to/crazypad/data

Writes results/real/crazypad_flights.csv (one row per flight, the features
and scores; small enough to keep in the repo, so the tables and figure can be
rebuilt without the 200 MB of raw logs), results/real/crazypad.json and
reports/figures/crazypad_cuts.png. With --from-csv the raw logs are not read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from flightline.real.crazypad import Z_ALARM, load_flights, score, summarise

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "real"
FIG = ROOT / "reports" / "figures" / "crazypad_cuts.png"
SOURCE_COMMIT = "5448265fa1bbb3ce983a73a9336cc6e887886360"


def figure(scored: pd.DataFrame) -> None:
    m3 = scored[scored["defect_motors"].isin(["", "3"]) & scored["family"].isin(["normal", "cut"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (af, g) in zip(axes, m3.groupby("airframe")):
        exact = g["family"].eq("normal") | g["cut_exact"]
        ax.scatter(
            g.loc[exact, "cut_mm_m3"],
            g.loc[exact, "z3"],
            s=18,
            color="#2a6f97",
            label="cut size known per blade",
        )
        ax.scatter(
            g.loc[~exact, "cut_mm_m3"],
            g.loc[~exact, "z3"],
            s=18,
            facecolors="none",
            edgecolors="#2a6f97",
            label="one cut size given",
        )
        ax.axhline(Z_ALARM, color="#9b2226", lw=1, ls="--")
        ax.text(
            0.02,
            Z_ALARM + 0.4,
            f"alarm level ({Z_ALARM:g} spreads)",
            color="#9b2226",
            fontsize=8,
            transform=ax.get_yaxis_transform(),
        )
        ax.set_title(f"Airframe {af}", fontsize=10)
        ax.set_xlabel("propeller length removed on motor 3 (mm, both blades)")
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("motor 3 command ratio vs normal\n(normal-flight spreads)")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, 0.9))
    fig.suptitle("Real flights: a shorter propeller shows up as more command on its motor", fontsize=10)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data", type=Path, help="the data/ folder of a CrazyPAD checkout")
    g.add_argument("--from-csv", action="store_true", help="rescore the saved per-flight table")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.data:
        flights, skipped = load_flights(args.data)
    else:
        keep = [
            c
            for c in pd.read_csv(OUT / "crazypad_flights.csv", nrows=0).columns
            if not c.startswith(("dev", "z1", "z2", "z3", "z4", "z_", "suspect", "alarm"))
        ]
        flights = pd.read_csv(
            OUT / "crazypad_flights.csv", usecols=keep, dtype={"defect_motors": str}
        ).fillna({"defect_motors": ""})
        skipped = json.loads((OUT / "crazypad.json").read_text())["skipped_files"]
    scored = score(flights)
    summary = summarise(scored)
    summary["source"] = {
        "dataset": "CrazyPAD, Masalimov et al., Data 2024, doi:10.3390/data9060079",
        "repository": "https://github.com/AerialRoboticsUUST/CrazyPAD",
        "commit": SOURCE_COMMIT,
        "licence": "MIT",
    }
    summary["skipped_files"] = skipped
    scored.to_csv(OUT / "crazypad_flights.csv", index=False, float_format="%.5g")
    (OUT / "crazypad.json").write_text(json.dumps(summary, indent=2) + "\n")
    figure(scored)

    print(f"{summary['flights']} flights, {len(skipped)} skipped (controller logs in motor_data)")
    print(f"normal flights alarmed: {summary['normal_alarms']}/{summary['normal_flights']}")
    for k, v in summary["by_family"].items():
        print(f"  {k:12s} {v['alarms']}/{v['flights']} alarmed   AUC vs normal {v['auc_vs_normal']:.2f}")
    print(f"cut alarms naming a cut motor: {summary['cut_alarms_named_right']}/{summary['cut_alarmed']}")
    print("M3 dose-response:", summary["m3_dose"])
    print("smallest M3 cut caught on every flight:", summary["smallest_cut_always_caught_mm"])
    print("AUC cut vs normal:", summary["contrast_auc_cut_vs_normal"])


if __name__ == "__main__":
    main()
