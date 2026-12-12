"""The README's result tables, generated from the results files.

    python scripts/report_tables.py            # print every table
    python scripts/report_tables.py --write    # rewrite the tables inside README.md
    python scripts/report_tables.py --check    # exit 1 if README.md is out of date

Each table sits in README.md between `<!-- table:NAME -->` and `<!-- /table -->`.
The test suite runs --check, so a table in the README cannot drift from the
numbers in results/.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
MAIN = [
    "Fixed limits, as set",
    "Fixed limits, rescaled",
    "Tuned limits",
    "Isolation Forest",
    "Autoencoder",
    "NBM + CUSUM",
]
RATES = ["0.005", "0.02", "0.05", "0.1"]
POLICY_NAMES = {
    "condition_based": "Health indicators for motors and packs",
    "model_motors_ir_packs": "Health indicators for motors, charger reading for packs",
    "fixed_motors_ir_packs": "Motors by age, packs by charger reading",
    "fixed_interval": "Motors by age, packs by cycle count",
    "run_to_failure": "Run to failure",
}


def pct(x, digits=0):
    return "n/a" if x is None or x != x else f"{100 * x:.{digits}f} %"


def ci(c, digits=0):
    return f"[{100 * c[0]:.{digits}f}, {100 * c[1]:.{digits}f}]"


def k(x):
    return f"${x / 1000:.1f}k"


def load(name: str) -> dict:
    return json.loads((ROOT / name).read_text())


def detection_table(det: dict) -> str:
    rows = [
        "| Detector | Faults caught | Normal sorties with an alarm | Median time to alarm | Right motor named |",
        "|---|---|---|---|---|",
    ]
    for name in MAIN:
        d = det[name]
        motor = "n/a"
        if d.get("motor_isolation_n"):
            motor = f"{round(d['motor_accuracy'] * d['motor_isolation_n'])} of {d['motor_isolation_n']}"
        rows.append(
            f"| {name} | {pct(d['recall'])} {ci(d['recall_ci'])} | "
            f"{pct(d['normal_alarm_rate'], 1)} {ci(d['normal_alarm_rate_ci'], 1)} | "
            f"{d['median_delay_s']:.0f} s | {motor} |"
        )
    return "\n".join(rows)


def equal_rate_table(det: dict) -> str:
    rows = [
        "| Faults caught when this share of normal sorties alarms | 0.5 % | 2 % | 5 % | 10 % |",
        "|---|---|---|---|---|",
    ]
    order = sorted(
        [n for n in MAIN if n != "Fixed limits, rescaled"],
        key=lambda n: -det[n]["recall_at_alarm_rate"]["0.02"]["recall"],
    )
    for name in order:
        r = det[name]["recall_at_alarm_rate"]
        label = "Fixed limits (either row)" if name.startswith("Fixed") else name
        cells = [pct(r[x]["recall"]) for x in RATES]
        cells[1] += f" {ci(r['0.02']['ci'])}"
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def dev_vs_holdout_table(dev: dict, hold: dict) -> str:
    rows = [
        "| Detector | Caught at 2 % alarms, development | Caught at 2 % alarms, holdout |",
        "|---|---|---|",
    ]
    for name in MAIN:
        if name == "Fixed limits, rescaled":
            continue
        a = dev[name]["recall_at_alarm_rate"]["0.02"]["recall"]
        b = hold[name]["recall_at_alarm_rate"]["0.02"]["recall"]
        label = "Fixed limits (either row)" if name.startswith("Fixed") else name
        rows.append(f"| {label} | {pct(a)} | {pct(b)} |")
    return "\n".join(rows)


def by_event_table(det: dict) -> str:
    events = ["prop_damage", "esc_desync", "gps_spoof", "gps_jam"]
    names = ["Fixed limits, as set", "Tuned limits", "Autoencoder", "NBM + CUSUM"]
    head = ["Fixed limits", "Tuned limits", "Autoencoder", "NBM + CUSUM"]
    rows = [
        "| In-flight fault | Sorties (ended in a loss) | " + " | ".join(head) + " |",
        "|---|---|" + "---|" * len(names),
    ]
    for ev in events:
        e = det[names[0]]["by_event"].get(ev, {})
        cells = []
        for x in names:
            b = det[x]["by_event"].get(ev, {})
            cell = pct(b.get("recall"))
            if b.get("median_delay_s") == b.get("median_delay_s") and b.get("median_delay_s") is not None:
                cell += f", {b['median_delay_s']:.0f} s"
            cells.append(cell)
        rows.append(
            f"| {ev.replace('_', ' ')} | {e.get('n', 0)} ({e.get('n_failed', 0)}) | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(rows)


def end_of_life_table(det: dict) -> str:
    rows = [
        "| Detector | Motor failures warned | Pack brownouts warned |",
        "|---|---|---|",
    ]
    for name in MAIN:
        cells = []
        for ev in ("motor_failure", "battery_brownout"):
            e = det[name]["end_of_life"].get(ev)
            if not e:
                cells.append("n/a")
                continue
            cell = f"{e['warned']} of {e['n']}"
            if e["warned"]:
                cell += f", {e['median_lead_s']:.0f} s ahead"
            if e["alarmed_too_late"]:
                cell += f" ({e['alarmed_too_late']} more under 10 s)"
            cells.append(cell)
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def maintenance_table(p: dict) -> str:
    rows = [
        "| Policy | Motor failures prevented | Pack failures prevented | Parts removed (no use) | Cost per 100 sorties |",
        "|---|---|---|---|---|",
    ]
    for key, label in POLICY_NAMES.items():
        x = p[key]
        lo, hi = x["cost_per_100_flights_ci"]
        rows.append(
            f"| {label} | {x['prevented_motor'].replace('/', ' of ')} | "
            f"{x['prevented_battery'].replace('/', ' of ')} | {x['removals']} ({x['useless_removals']}) | "
            f"{k(x['cost_per_100_flights'])} [{lo / 1000:.1f}, {hi / 1000:.1f}] |"
        )
    return "\n".join(rows)


def precision_table(det: dict) -> str:
    rows = [
        "| Share of sorties with an in-flight fault | 0.1 % | 0.5 % | 2 % |",
        "|---|---|---|---|",
    ]
    for name in ("Fixed limits, as set", "Tuned limits", "Autoencoder", "NBM + CUSUM"):
        p = det[name]["precision_at_prevalence"]
        rows.append(f"| {name} | " + " | ".join(pct(p[x], 1) for x in ("0.001", "0.005", "0.02")) + " |")
    return "\n".join(rows)


def ablation_table(abl: dict) -> str:
    rows = [
        "| Variant (development fleets "
        + ", ".join(map(str, abl["seeds"]))
        + ") | Caught | Normal sorties with an alarm | Caught at 2 % alarms | Worn-part sorties with an alarm |",
        "|---|---|---|---|---|",
    ]
    for name, d in abl["detection"].items():
        rows.append(
            f"| {name} | {pct(d['recall'])} | {pct(d['normal_alarm_rate'], 1)} | "
            f"{pct(d['recall_at_2pct'])} | {pct(d['degraded_alarm_rate'])} |"
        )
    return "\n".join(rows)


def policy_ablation_table(abl: dict) -> str:
    rows = [
        "| Maintenance variant | Failures prevented | Parts removed (no use) | Cost per 100 sorties |",
        "|---|---|---|---|",
    ]
    for name, p in abl["prognostics"].items():
        rows.append(
            f"| {name} | {p['prevented']} of {p['failures']} | {p['removals']} ({p['useless_removals']}) | "
            f"{k(p['cost_per_100_flights'])} |"
        )
    return "\n".join(rows)


def tables() -> dict[str, str]:
    hold = load("results/metrics.json")["aggregate"]
    dev = load("results/dev/metrics.json")["aggregate"]
    out = {
        "detection": detection_table(hold["detection"]),
        "equal-rate": equal_rate_table(hold["detection"]),
        "dev-vs-holdout": dev_vs_holdout_table(dev["detection"], hold["detection"]),
        "by-event": by_event_table(hold["detection"]),
        "end-of-life": end_of_life_table(hold["detection"]),
        "precision": precision_table(hold["detection"]),
        "maintenance": maintenance_table(hold["prognostics"]),
    }
    abl_path = ROOT / "results/ablations.json"
    if abl_path.exists():
        abl = json.loads(abl_path.read_text())
        out["ablation-detection"] = ablation_table(abl)
        out["ablation-policy"] = policy_ablation_table(abl)
    return out


BLOCK = re.compile(r"(<!-- table:([\w-]+) -->\n)(.*?)(\n<!-- /table -->)", re.S)


def render(readme: str, tabs: dict[str, str]) -> str:
    def sub(m):
        name = m.group(2)
        if name not in tabs:
            raise KeyError(f"README has a block for unknown table {name!r}")
        return m.group(1) + tabs[name] + m.group(4)

    return BLOCK.sub(sub, readme)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    tabs = tables()
    if not (args.write or args.check):
        for name, t in tabs.items():
            print(f"<!-- table:{name} -->\n{t}\n<!-- /table -->\n")
        return 0
    old = README.read_text()
    new = render(old, tabs)
    if args.write:
        README.write_text(new)
        return 0
    if new != old:
        print("README.md tables differ from results/; run scripts/report_tables.py --write", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
