"""Regenerate the figures in reports/figures from pipeline outputs.

python scripts/make_figures.py            # after `python -m flightline.pipeline`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from flightline.prognostics import CostModel, score_fixed_interval, score_policy, score_run_to_failure

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "reports" / "figures"

# Fixed colour per detector, same in every figure.
COLOR = {
    "NBM + CUSUM": "#257de0",
    "Fixed limits": "#f47230",
    "Autoencoder": "#00b894",
    "Isolation Forest": "#f2a600",
}
ORDER = ["NBM + CUSUM", "Autoencoder", "Fixed limits", "Isolation Forest"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
EVENT_LABEL = {
    "prop_damage": "Prop damage",
    "motor_failure": "Motor failure",
    "esc_desync": "ESC desync",
    "gps_spoof": "GPS spoofing",
    "gps_jam": "GPS jamming",
    "battery_brownout": "Battery brownout",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def seeds() -> list[Path]:
    runs = [p for p in ART.glob("seed_*") if (p / "metrics.json").exists()]
    return sorted(runs, key=lambda p: int(p.name.split("_")[1]))


def dashboard_run() -> Path:
    """The run that saved per-sample telemetry (the first seed of the pipeline)."""
    return next(p for p in seeds() if (p / "dashboard_telemetry.parquet").exists())


def operating_curves():
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name in ORDER:
        grid = np.linspace(0, 0.2, 201)
        curves = []
        for s in seeds():
            c = pd.read_csv(s / "operating_curves.csv")
            c = c[c.detector == name].sort_values("fa_rate")
            # best recall achievable at or below each false-alarm rate
            curves.append([c.recall[c.fa_rate <= g].max() if (c.fa_rate <= g).any() else 0 for g in grid])
        ax.plot(grid * 100, np.mean(curves, axis=0) * 100, lw=2, color=COLOR[name], label=name)
    ax.axvline(2, color=INK2, lw=1, ls="--")
    ax.text(2.3, 50, "2 % budget", color=INK2, fontsize=9)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Healthy sorties with at least one false alarm (%)")
    ax.set_ylabel("Fault events detected (%)")
    ax.set_title("Detection vs. false alarms on unseen airframes (mean of 3 fleets)")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "operating_curves.png")
    plt.close(fig)


def delay_by_event(metrics: dict):
    det = metrics["aggregate"]["detection"]
    events = list(EVENT_LABEL)
    names = ["NBM + CUSUM", "Autoencoder", "Fixed limits"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    h = 0.26
    y = np.arange(len(events))
    for i, name in enumerate(names):
        vals, _hatches = [], []
        for ev in events:
            e = det[name]["by_event"].get(ev, {})
            d = e.get("median_delay_s", np.nan)
            vals.append(d if e.get("recall", 0) >= 0.5 else np.nan)
        vals = np.array(vals, dtype=float)
        ax.barh(y + (i - 1) * h, np.nan_to_num(vals), height=h - 0.04, color=COLOR[name], label=name)
        for yy, v in zip(y + (i - 1) * h, vals):
            label = "missed most" if np.isnan(v) else f"{v:.0f} s"
            ax.text(np.nan_to_num(v) + 0.6, yy, label, va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, [EVENT_LABEL[e] for e in events])
    ax.invert_yaxis()
    ax.set_xlabel("Median seconds from fault onset to alarm")
    ax.set_title("How fast each detector reacts, by fault type")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "delay_by_event.png")
    plt.close(fig)


def spoof_replay():
    s = dashboard_run()
    tel = pd.read_parquet(s / "dashboard_telemetry.parquet")
    flights = pd.read_parquet(s / "flights.parquet").set_index("flight_id")
    thr = json.loads((s / "thresholds.json").read_text())
    best = None
    for fid in tel.flight_id.unique():
        f = flights.loc[fid]
        if f.event != "gps_spoof":
            continue
        d = tel[tel.flight_id == fid]
        a = d.t_s[d.nbm_score > thr["nbm_threshold"]]
        b = d.t_s[d.limits_score > thr["limits_threshold"]]
        if len(a) and len(b):
            gain = b.iloc[0] - a.iloc[0]
            if best is None or gain > best[0]:
                best = (gain, fid)
    if best is None:
        return
    fid = best[1]
    d = tel[tel.flight_id == fid]
    f = flights.loc[fid]
    t_model = d.t_s[d.nbm_score > thr["nbm_threshold"]].iloc[0]
    t_limit = d.t_s[d.limits_score > thr["limits_threshold"]].iloc[0]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    ax = axes[0]
    ax.plot(d.t_s, d.gps_innov_ratio, color=INK, lw=1.5)
    ax.axhline(0.8, color=COLOR["Fixed limits"], lw=1, ls="--")
    ax.text(d.t_s.iloc[0] + 5, 0.84, "fixed limit (EKF test ratio 0.8)", color=INK2, fontsize=8)
    ax.set_ylabel("GPS innovation\ntest ratio")
    ax.set_title(f"GPS spoofing on {fid}: model alarm {t_limit - t_model:.0f} s before the fixed limit")
    ax = axes[1]
    ax.plot(d.t_s, d.nbm_score, color=COLOR["NBM + CUSUM"], lw=1.5)
    ax.axhline(thr["nbm_threshold"], color=COLOR["NBM + CUSUM"], lw=1, ls="--")
    ax.set_ylabel("NBM + CUSUM\nscore")
    ax.set_xlabel("Time since take-off (s)")
    for a in axes:
        a.axvline(f.event_onset_s, color=INK2, lw=1)
        a.axvline(t_model, color=COLOR["NBM + CUSUM"], lw=1.5)
        a.axvline(t_limit, color=COLOR["Fixed limits"], lw=1.5)
    top = axes[0].get_ylim()[1]
    axes[0].text(f.event_onset_s, top, " spoofing starts", color=INK2, fontsize=8, va="top")
    axes[1].text(t_model, axes[1].get_ylim()[1], " model alarm", color=INK, fontsize=8, va="top")
    axes[1].text(t_limit, axes[1].get_ylim()[1] * 0.75, " fixed-limit alarm", color=INK, fontsize=8, va="top")
    fig.savefig(OUT / "gps_spoof_replay.png")
    plt.close(fig)


def motor_health():
    s = dashboard_run()
    st = pd.read_csv(s / "maintenance_status.csv")
    out = pd.read_csv(s / "prognostics_outcomes.csv")
    m = out[out.component.str.startswith("motor") & out.prevented].sort_values(
        "lead_flights", ascending=False
    )
    flights = pd.read_parquet(s / "flights.parquet")
    m = m.assign(airframe_id=m.flight_id.str.rsplit("-", n=1).str[0])

    def clean(r):  # no repair in between, so one baseline covers the whole story
        f = flights[(flights.airframe_id == r.airframe_id) & flights.flight_idx.between(0, r.failure_flight - 1)]
        return f.failure_kind.isna().all()

    m = m[m.apply(clean, axis=1)]
    if m.empty:
        return
    row = m.iloc[0]
    af = row.airframe_id
    g = st[st.airframe_id == af]
    span = np.arange(g.flight_idx.min(), g.flight_idx.max() + 1)
    lvl = g[g.component == row.component].alert_level.iloc[0]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for comp, grp in g[g.component.str.startswith("motor")].groupby("component"):
        bad = comp == row.component
        # sorties without a health reading stay as gaps instead of straight lines
        grp = grp.set_index("flight_idx").reindex(span).reset_index(names="flight_idx")
        ax.plot(
            grp.flight_idx,
            grp.hi_smooth,
            lw=2 if bad else 1.2,
            color=COLOR["NBM + CUSUM"] if bad else "#b3b3b3",
            label=f"{comp.replace('motor', 'Motor ')} (worn)" if bad else None,
        )
    ax.plot([], [], color="#b3b3b3", lw=1.2, label="Other three motors")
    ax.axhline(lvl, color="#ec4647", lw=1, ls="--")
    ax.text(g.flight_idx.min(), lvl * 1.04, "alert level", color=INK2, fontsize=8)
    ax.axvline(row.first_flag_flight, color=INK2, lw=1)
    ax.text(row.first_flag_flight + 0.3, ax.get_ylim()[1] * 0.92, "work order raised", fontsize=8, color=INK2)
    ax.axvline(row.failure_flight, color=INK, lw=1.5)
    ax.text(row.failure_flight + 0.3, ax.get_ylim()[1] * 0.80, "would have failed", fontsize=8, color=INK)
    ax.set_xlabel("Sortie number")
    ax.set_ylabel("Motor health indicator")
    ax.set_title(f"{af}: worn motor flagged {int(row.lead_flights)} sorties before it would have failed")
    ax.legend(loc="upper right")
    fig.savefig(OUT / "motor_health.png")
    plt.close(fig)


def cost_sensitivity(metrics: dict):
    """Cost per 100 sorties as the price of an unplanned failure changes."""
    prices = [2_000, 5_000, 10_000, 15_000, 25_000, 50_000]
    rows = {"Condition-based (this project)": [], "Best fixed interval": [], "Run to failure": []}
    for res in metrics["per_seed"]:
        s = ART / f"seed_{res['seed']}"
        st = pd.read_csv(s / "maintenance_status.csv")
        flights = pd.read_parquet(s / "flights.parquet")
        test = flights[flights.airframe_id.isin(res["split"]["test"])]
        train = flights[flights.airframe_id.isin(res["split"]["train"])]
        for i, p in enumerate(prices):
            cm = CostModel(unplanned_failure=p)
            grid = [5, 8, 10, 12, 15, 20, 25, 30]
            n = min(grid, key=lambda k: score_fixed_interval(train, cm, k)["cost_per_100_flights"])
            vals = [
                score_policy(st, test, cm)["cost_per_100_flights"],
                score_fixed_interval(test, cm, n)["cost_per_100_flights"],
                score_run_to_failure(test, cm)["cost_per_100_flights"],
            ]
            for key, v in zip(rows, vals):
                if len(rows[key]) <= i:
                    rows[key].append([])
                rows[key][i].append(v)
    colors = [COLOR["NBM + CUSUM"], COLOR["Fixed limits"], "#8c8c8c"]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for (name, vals), c in zip(rows.items(), colors):
        ax.plot(
            np.array(prices) / 1000,
            [np.mean(v) / 1000 for v in vals],
            marker="o",
            ms=5,
            lw=2,
            color=c,
            label=name,
        )
    ax.axvline(15, color=INK2, lw=1, ls="--")
    ax.text(15.5, ax.get_ylim()[1] * 0.62, "default assumption", color=INK2, fontsize=8, va="top")
    ax.set_xlabel("Cost of one unplanned in-flight failure ($k)")
    ax.set_ylabel("Maintenance cost per 100 sorties ($k)")
    ax.set_title("Condition-based maintenance stays cheapest as the failure cost changes")
    ax.legend(loc="upper left")
    fig.savefig(OUT / "cost_sensitivity.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    operating_curves()
    delay_by_event(metrics)
    spoof_replay()
    motor_health()
    cost_sensitivity(metrics)
    print("figures written to", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
