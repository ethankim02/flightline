"""The README's result tables, generated from the results files.

    python scripts/report_tables.py            # print every table
    python scripts/report_tables.py --write    # rewrite the tables in README.md and docs/
    python scripts/report_tables.py --check    # exit 1 if any of them is out of date

Each table sits in README.md (or a page under docs/) between `<!-- table:NAME -->` and `<!-- /table -->`,
and each number quoted in the prose between `<!--n:KEY-->` and `<!--/n-->`.
The test suite runs --check, so neither can drift from the numbers in results/.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
DOCS = [README, ROOT / "docs" / "how-it-works.md", ROOT / "docs" / "ablations.md"]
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
        "| Detector | Faults caught | Normal sorties with an alarm | Alarm rate, all parts healthy | "
        "Alarm rate, a part worn | Median time to alarm | Right motor named |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in MAIN:
        d = det[name]
        motor = "n/a"
        if d.get("motor_isolation_n"):
            motor = f"{round(d['motor_accuracy'] * d['motor_isolation_n'])} of {d['motor_isolation_n']}"
        rows.append(
            f"| {name} | {pct(d['recall'])} {ci(d['recall_ci'])} | "
            f"{pct(d['normal_alarm_rate'], 1)} {ci(d['normal_alarm_rate_ci'], 1)} | "
            f"{pct(d['normal_healthy_alarm_rate'], 1)} | {pct(d['normal_worn_alarm_rate'])} | "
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


def test_sorties(per_seed: list[dict], flights_per_airframe: int = 40) -> int:
    return sum(len(r["split"]["test"]) for r in per_seed) * flights_per_airframe


def by_event_table(det: dict, n_test: int) -> str:
    events = ["prop_damage", "esc_desync", "gps_spoof", "gps_jam"]
    names = ["Fixed limits, as set", "Tuned limits", "Autoencoder", "NBM + CUSUM"]
    head = ["Fixed limits", "Tuned limits", "Autoencoder", "NBM + CUSUM"]
    rows = [
        "| In-flight fault | Test sorties (share) | Fault ended the flight | " + " | ".join(head) + " |",
        "|---|---|---|" + "---|" * len(names),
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
            f"| {ev.replace('_', ' ')} | {e.get('n', 0)} ({pct(e.get('n', 0) / n_test, 1)}) | {e.get('n_failed', 0)} | "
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


FAMILY_NAMES = {
    "cut": "Propeller cut shorter",
    "added_mass": "Mass taped next to a motor",
    "string_mass": "Mass hung on a 63 cm string",
    "tape": "Tape stuck on a blade",
}


def real_table(r: dict) -> str:
    rows = [
        f"| Condition (CrazyPAD, real flights) | Flights | Alarmed at {r['z_alarm']:g} spreads | "
        "Separation from normal flights (AUC) |",
        "|---|---|---|---|",
        f"| Normal propellers | {r['normal_flights']} | {r['normal_alarms']} | |",
    ]
    for key, label in FAMILY_NAMES.items():
        f = r["by_family"][key]
        rows.append(f"| {label} | {f['flights']} | {f['alarms']} | {f['auc_vs_normal']:.2f} |")
    return "\n".join(rows)


def real_cut_table(r: dict) -> str:
    """Single cut propeller on motor 3: alarms by millimetres removed, per airframe."""
    by = [x for x in r["cut_by_size"] if x["motors"] == "3"]
    sizes = sorted({x["cut_mm"] for x in by})
    rows = [
        "| mm removed from motor 3's propeller | " + " | ".join(f"{s:g}" for s in sizes) + " |",
        "|---|" + "---|" * len(sizes),
    ]
    for af in sorted({x["airframe"] for x in by}):
        cell = {x["cut_mm"]: f"{x['alarms']}/{x['flights']}" for x in by if x["airframe"] == af}
        rows.append(f"| {af} | " + " | ".join(cell.get(s, "") for s in sizes) + " |")
    return "\n".join(rows)


def tables() -> dict[str, str]:
    metrics = load("results/metrics.json")
    hold = metrics["aggregate"]
    dev = load("results/dev/metrics.json")["aggregate"]
    out = {
        "detection": detection_table(hold["detection"]),
        "equal-rate": equal_rate_table(hold["detection"]),
        "dev-vs-holdout": dev_vs_holdout_table(dev["detection"], hold["detection"]),
        "by-event": by_event_table(hold["detection"], test_sorties(metrics["per_seed"])),
        "end-of-life": end_of_life_table(hold["detection"]),
        "precision": precision_table(hold["detection"]),
        "maintenance": maintenance_table(hold["prognostics"]),
    }
    real = load("results/real/crazypad.json")
    out["real"] = real_table(real)
    out["real-cuts"] = real_cut_table(real)
    abl_path = ROOT / "results/ablations.json"
    if abl_path.exists():
        abl = json.loads(abl_path.read_text())
        out["ablation-detection"] = ablation_table(abl)
        out["ablation-policy"] = policy_ablation_table(abl)
    return out


def numbers() -> dict[str, str]:
    """Every number the README prose quotes, keyed by the name used in the README."""
    real = load("results/real/crazypad.json")
    n: dict[str, str] = {}
    n["real.flights"] = str(real["flights"])
    n["real.normal"] = str(real["normal_flights"])
    n["real.normal_alarms"] = str(real["normal_alarms"])
    n["real.normal_zmax"] = f"{real['normal_z_max_max']:.1f}"
    cut = real["by_family"]["cut"]
    n["real.cut_flights"] = str(cut["flights"])
    n["real.cut_alarms"] = str(cut["alarms"])
    n["real.cut_auc"] = f"{cut['auc_vs_normal']:.2f}"
    n["real.named"] = f"{real['cut_alarms_named_right']} of {real['cut_alarmed']}"
    for af, d in real["m3_dose"].items():
        n[f"real.rho_{af}"] = f"{d['spearman_rho']:.2f}"
        n[f"real.slope_{af}"] = f"{100 * d['slope_per_mm']:.1f} %"
    for af, mm in real["smallest_cut_always_caught_mm"].items():
        n[f"real.smallest_{af}"] = "none" if mm is None else f"{mm:g} mm"
    for col, auc in real["contrast_auc_cut_vs_normal"].items():
        n[f"real.auc_{col}"] = f"{auc:.2f}"
    two = real["two_sided"]
    n["real.two_sided_normal_alarms"] = str(two["normal_alarms"])
    n["real.two_sided_cut_alarms"] = str(two["by_family"]["cut"]["alarms"])
    pair = [x for x in real["cut_by_size"] if x["motors"] == "12"]
    n["real.pair_flights"] = str(sum(x["flights"] for x in pair))
    n["real.pair_alarms"] = str(sum(x["alarms"] for x in pair))
    n["real.pair_alarms_two_sided"] = str(sum(x["alarms_two_sided"] for x in pair))
    sd = real["normal_within_airframe_sd"]
    n["real.sd_range"] = f"{100 * min(sd.values()):.1f} to {100 * max(sd.values()):.1f} %"

    hold = load("results/metrics.json")["aggregate"]
    dev = load("results/dev/metrics.json")["aggregate"]
    short = {
        "nbm": "NBM + CUSUM",
        "tuned": "Tuned limits",
        "rescaled": "Fixed limits, rescaled",
        "ae": "Autoencoder",
    }
    for key, name in short.items():
        d = hold["detection"][name]
        n[f"sim.{key}_eq2"] = pct(d["recall_at_alarm_rate"]["0.02"]["recall"])
        n[f"sim.{key}_eq2_dev"] = pct(dev["detection"][name]["recall_at_alarm_rate"]["0.02"]["recall"])
        n[f"sim.{key}_eq05"] = pct(d["recall_at_alarm_rate"]["0.005"]["recall"])
        n[f"sim.{key}_fa"] = pct(d["normal_alarm_rate"], 1)
        n[f"sim.{key}_desync"] = pct(d["by_event"]["esc_desync"]["recall"])
        n[f"sim.{key}_prec_0001"] = pct(d["precision_at_prevalence"]["0.001"], 1)
    nbm = hold["detection"]["NBM + CUSUM"]
    n["sim.events"] = str(nbm["events"])
    n["sim.nbm_motor"] = (
        f"{round(nbm['motor_accuracy'] * nbm['motor_isolation_n'])} of {nbm['motor_isolation_n']}"
    )
    n["sim.nbm_delay"] = f"{nbm['median_delay_s']:.0f} s"
    eol = nbm["end_of_life"]["motor_failure"]
    n["sim.nbm_eol_motor"] = f"{eol['warned']} of {eol['n']}"
    n["sim.nbm_eol_late"] = str(eol["alarmed_too_late"])
    tuned = hold["detection"]["Tuned limits"]
    for key, d in (("nbm", nbm), ("tuned", tuned)):
        n[f"sim.{key}_healthy"] = pct(d["normal_healthy_alarm_rate"], 1)
        n[f"sim.{key}_worn"] = pct(d["normal_worn_alarm_rate"])
        n[f"sim.{key}_pre_part"] = pct(d["before_part_failure_alarm_rate"])
        n[f"sim.{key}_pre_other"] = pct(d["before_other_incident_alarm_rate"])
        lo, hi = d["normal_worn_alarm_rate_ci"]
        n[f"sim.{key}_worn_ci"] = f"[{100 * lo:.0f}, {100 * hi:.0f}]"
    n["sim.pre_part_sorties"] = str(nbm["before_part_failure_sorties"])
    n["sim.pre_other_sorties"] = str(nbm["before_other_incident_sorties"])
    n["sim.worn_sorties"] = str(nbm["normal_worn_sorties"])
    n["sim.all_events_share"] = pct(nbm["events"] / test_sorties(load("results/metrics.json")["per_seed"]), 1)
    four = ["Fixed limits, rescaled", "Tuned limits", "Autoencoder", "NBM + CUSUM"]
    rates = {name: hold["detection"][name]["per_seed_normal_alarm_rate"] for name in four}
    worst = max(range(len(hold["seeds"])), key=lambda i: sum(r[i] for r in rates.values()))
    n["sim.worst_fleet"] = str(hold["seeds"][worst])
    lo, hi = min(r[worst] for r in rates.values()), max(r[worst] for r in rates.values())
    n["sim.worst_fleet_range"] = f"{100 * lo:.0f} to {100 * hi:.0f} %"
    others = [x for i, x in enumerate(rates["NBM + CUSUM"]) if i != worst]
    n["sim.nbm_over_budget_without_worst"] = f"{sum(x > 0.02 for x in others)} of {len(others)}"
    n["sim.tuned_recall_cal"] = pct(tuned["recall"])
    n["sim.tuned_eq5"] = pct(tuned["recall_at_alarm_rate"]["0.05"]["recall"])
    n["sim.nbm_motor_events"] = str(sum(nbm["by_event"][ev]["n"] for ev in ("prop_damage", "esc_desync")))
    over = [x > 0.02 for x in nbm["per_seed_normal_alarm_rate"]]
    n["sim.nbm_over_budget"] = f"{sum(over)} of {len(over)}"
    over_dev = [x > 0.02 for x in dev["detection"]["NBM + CUSUM"]["per_seed_normal_alarm_rate"]]
    n["sim.nbm_over_budget_dev"] = f"{sum(over_dev)} of {len(over_dev)}"
    n["sim.normal_per_fleet"] = str(round(nbm["normal_sorties"] / len(nbm["per_seed_normal_alarm_rate"])))
    n["sim.test_sorties"] = f"{test_sorties(load('results/metrics.json')['per_seed']):,}"

    def pts(x):
        return f"{100 * x:+.0f} points"

    def pts_ci(c):
        return f"[{100 * c[0]:+.0f}, {100 * c[1]:+.0f}]"

    for key, other in (("tuned", "Tuned limits"), ("ae", "Autoencoder")):
        for tag, rate in (("eq2", "0.02"), ("eq05", "0.005"), ("eq5", "0.05"), ("eq10", "0.1")):
            for src, agg in (("", hold), ("_dev", dev)):
                pr_ = agg["detection_paired"][f"NBM + CUSUM - {other}"][rate]
                n[f"sim.pair_{key}_{tag}{src}"] = f"{pts(pr_['difference'])} {pts_ci(pr_['ci'])}"
    for key, other in (("age", "fixed_motors_ir_packs"), ("rtf", "run_to_failure")):
        c = hold["prognostics_paired"][f"model_motors_ir_packs - {other}"]
        lo, hi = c["ci"]
        n[f"sim.cost_saving_{key}"] = f"{k(-c['difference_per_100'])} [{-hi / 1000:.1f}, {-lo / 1000:.1f}]"
    pr = hold["prognostics"]
    best, age, rtf = pr["model_motors_ir_packs"], pr["fixed_motors_ir_packs"], pr["run_to_failure"]
    n["sim.cost_best"] = k(best["cost_per_100_flights"])
    n["sim.cost_age"] = k(age["cost_per_100_flights"])
    n["sim.cost_rtf"] = k(rtf["cost_per_100_flights"])
    n["sim.removals_best"] = str(best["removals"])
    n["sim.removals_age"] = str(age["removals"])

    abl_path = ROOT / "results/ablations.json"
    if abl_path.exists():
        abl = json.loads(abl_path.read_text())
        det = abl["detection"]
        rows = {
            "full": "NBM + CUSUM (full)",
            "nolgb": "no LightGBM (constant expected value)",
            "nobase": "no airframe baseline",
            "flat": "flat baseline (median, no trend)",
            "combo": "tuned limits + NBM, max of the two",
            "noreview": "NBM + CUSUM, no replay review before calibration",
            "tuned": "tuned limits (as in the main table)",
            "tuned_noreview": "tuned limits, no replay review before calibration",
        }
        for key, name in rows.items():
            n[f"abl.{key}_eq2"] = pct(det[name]["recall_at_2pct"])
            n[f"abl.{key}_fa"] = pct(det[name]["normal_alarm_rate"], 1)
            n[f"abl.{key}_worn"] = pct(det[name]["degraded_alarm_rate"])
        pol = abl["prognostics"]
        n["abl.policy_full_cost"] = k(pol["full policy"]["cost_per_100_flights"])
        n["abl.policy_notrend_cost"] = k(pol["no trend (level crossing only)"]["cost_per_100_flights"])
        n["abl.policy_nocost_cost"] = k(pol["no cost tuning (99.5th pct level)"]["cost_per_100_flights"])
    return n


# A block may be empty in a fresh draft, so the newlines are not part of the match.
BLOCK = re.compile(r"(<!-- table:([\w-]+) -->)(.*?)(<!-- /table -->)", re.S)
NUM = re.compile(r"(<!--n:([\w.-]+)-->)(.*?)(<!--/n-->)")


def render(readme: str, tabs: dict[str, str], nums: dict[str, str] | None = None) -> str:
    def sub(m):
        name = m.group(2)
        if name not in tabs:
            raise KeyError(f"README has a block for unknown table {name!r}")
        return m.group(1) + "\n" + tabs[name] + "\n" + m.group(4)

    def sub_num(m):
        key = m.group(2)
        if key not in (nums or {}):
            raise KeyError(f"README quotes unknown number {key!r}")
        return m.group(1) + nums[key] + m.group(4)

    return NUM.sub(sub_num, BLOCK.sub(sub, readme))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    tabs = tables()
    quoted = numbers()
    if not (args.write or args.check):
        for name, t in tabs.items():
            print(f"<!-- table:{name} -->\n{t}\n<!-- /table -->\n")
        for key, v in quoted.items():
            print(f"{key}: {v}")
        return 0
    stale = []
    for path in DOCS:
        if not path.exists():
            continue
        old = path.read_text()
        new = render(old, tabs, quoted)
        if args.write:
            path.write_text(new)
        elif new != old:
            stale.append(path.relative_to(ROOT))
    for path in stale:
        print(f"{path} differs from results/; run scripts/report_tables.py --write", file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
