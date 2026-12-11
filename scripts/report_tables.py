"""Print the README's result tables from results/metrics.json.

    python scripts/report_tables.py                # holdout fleets
    python scripts/report_tables.py --dev          # development fleets

The README tables are pasted from this output, so every number in them can be
traced back to a run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = [
    "Default limits, as shipped",
    "Default limits, rescaled",
    "Tuned limits",
    "Isolation Forest",
    "Autoencoder",
    "NBM + CUSUM",
]
RATES = ["0.005", "0.02", "0.05", "0.1"]


def pct(x, digits=0):
    return "n/a" if x is None or x != x else f"{100 * x:.{digits}f} %"


def ci(c, digits=0):
    return f"[{100 * c[0]:.{digits}f}, {100 * c[1]:.{digits}f}]"


def detection_table(det: dict) -> str:
    rows = [
        "| Detector | Faults caught | Normal sorties with an alarm | Median time to alarm | Worn parts warned before failing | Names the subsystem |",
        "|---|---|---|---|---|---|",
    ]
    for name in MAIN:
        d = det[name]
        eol = f"{pct(d['end_of_life_warned'])}, median {d['end_of_life_median_lead_s']:.0f} s ahead"
        sub = pct(d["subsystem_accuracy"])
        if d.get("motor_accuracy") == d.get("motor_accuracy") and d.get("motor_accuracy") is not None:
            sub += f", right motor {pct(d['motor_accuracy'])}"
        rows.append(
            f"| {name} | {pct(d['recall'])} {ci(d['recall_ci'])} | "
            f"{pct(d['normal_alarm_rate'], 1)} {ci(d['normal_alarm_rate_ci'], 1)} | "
            f"{d['median_delay_s']:.0f} s | {eol} | {sub} |"
        )
    return "\n".join(rows)


def equal_rate_table(det: dict) -> str:
    rows = [
        "| Faults caught when 0.5 / 2 / 5 / 10 % of normal sorties alarm | 0.5 % | 2 % | 5 % | 10 % |",
        "|---|---|---|---|---|",
    ]
    order = sorted(
        [n for n in MAIN if n != "Default limits, rescaled"],
        key=lambda n: -det[n]["recall_at_alarm_rate"]["0.02"]["recall"],
    )
    for name in order:
        r = det[name]["recall_at_alarm_rate"]
        label = "Default limits (either row)" if name.startswith("Default") else name
        cells = [pct(r[k]["recall"]) for k in RATES]
        cells[1] += f" {ci(r['0.02']['ci'])}"
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def by_event_table(det: dict) -> str:
    events = ["prop_damage", "esc_desync", "gps_spoof", "gps_jam"]
    names = ["Tuned limits", "Autoencoder", "NBM + CUSUM"]
    rows = ["| In-flight fault | n | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for ev in events:
        n = det[names[0]]["by_event"].get(ev, {}).get("n", 0)
        cells = [pct(det[x]["by_event"].get(ev, {}).get("recall")) for x in names]
        rows.append(f"| {ev.replace('_', ' ')} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def maintenance_table(p: dict) -> str:
    c, f, r = p["condition_based"], p["fixed_interval"], p["run_to_failure"]

    def cost(x):
        lo, hi = x["cost_per_100_flights_ci"]
        return f"${x['cost_per_100_flights'] / 1000:.1f}k [{lo / 1000:.1f}, {hi / 1000:.1f}]"

    return "\n".join(
        [
            "| Policy | Failures prevented | Parts swapped that would not have failed | Cost per 100 sorties |",
            "|---|---|---|---|",
            f"| Condition-based | {c['prevented']} / {c['failures_total']} | {c['false_removals']} | {cost(c)} |",
            f"| Best fixed interval | {f['prevented']} / {f['failures_total']} | {f['healthy_swaps']} of {f['swaps']} swaps | {cost(f)} |",
            f"| Run to failure | 0 / {r['failures_total']} | 0 | {cost(r)} |",
        ]
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args(argv)
    path = ROOT / ("results/dev/metrics.json" if args.dev else "results/metrics.json")
    agg = json.loads(path.read_text())["aggregate"]
    det = agg["detection"]
    print(f"seeds {agg['seeds']}\n")
    for t in (
        detection_table(det),
        equal_rate_table(det),
        by_event_table(det),
        maintenance_table(agg["prognostics"]),
    ):
        print(t, end="\n\n")
    c = agg["prognostics"]["condition_based"]
    print(
        f"motor lead {c['median_lead_flights_motor']} sorties, battery lead {c['median_lead_flights_battery']}; "
        f"saving vs fixed per 100 sorties {ci([x / 100000 for x in c['saving_vs_fixed_per_100_ci']])} ($k)"
    )
    for name in MAIN:
        d = det[name]
        print(
            f"{name}: strict tier recall {pct(d['recall_strict'])} at {pct(d['normal_alarm_rate_strict'], 1)}; "
            f"healthy-part rate {pct(d['healthy_alarm_rate'], 1)}, no-fault rate {pct(d['no_fault_alarm_rate'], 1)}, "
            f"degraded {pct(d['degraded_alarm_rate'])} (after maintenance {pct(d['degraded_alarm_rate_with_maintenance'])}); "
            f"alarms/100h {d['alarms_per_100h']:.0f}; worn part missed by both {d.get('end_of_life_missed_by_both')}"
        )


if __name__ == "__main__":
    main()
