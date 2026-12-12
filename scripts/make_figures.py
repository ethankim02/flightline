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

from flightline.evaluate import INFLIGHT_EVENTS
from flightline.pipeline import HOLDOUT_SEEDS
from flightline.prognostics import (
    CostModel,
    best_fixed_interval,
    best_ir_level,
    score_fixed_interval,
    score_fixed_motors_ir_packs,
    score_model_motors_ir_packs,
    score_policy,
    score_run_to_failure,
)

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "reports" / "figures"

# Fixed colour per detector, same in every figure.
COLOR = {
    "NBM + CUSUM": "#257de0",
    "Tuned limits": "#f47230",
    "Autoencoder": "#00b894",
    "Isolation Forest": "#f2a600",
    "Fixed limits, rescaled": "#8c8c8c",
    "Fixed limits, as set": "#bdbdbd",
}
ORDER = [
    "Tuned limits",
    "NBM + CUSUM",
    "Autoencoder",
    "Isolation Forest",
    "Fixed limits, rescaled",
]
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
    # Only the holdout seeds: a directory left over from an older run must not
    # end up in a figure.
    runs = [ART / f"seed_{s}" for s in HOLDOUT_SEEDS]
    return [p for p in runs if (p / "metrics.json").exists()]


def dashboard_run() -> Path:
    """The run that saved per-sample telemetry (the first seed of the pipeline)."""
    return next(p for p in seeds() if (p / "dashboard_telemetry.parquet").exists())


def operating_curves():
    """Recall when every detector's alarm level is set to give the same share of
    normal sorties with an alarm. Each seed's curve is a step function (one step
    per normal sortie), so the mean is drawn as steps too."""
    c = pd.concat([pd.read_csv(s / "operating_curves.csv") for s in seeds()])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name in ORDER:
        m = c[c.detector == name].groupby("fa_rate").recall.mean()
        ls = "--" if name.startswith("Default") else "-"
        # rescaling one shared level doesn't change the ranking, so the two
        # default-limit rows have the same curve
        label = "Fixed limits" if name.startswith("Fixed") else name
        ax.step(m.index * 100, m * 100, where="post", lw=2, ls=ls, color=COLOR[name], label=label)
    ax.axvline(2, color=INK2, lw=1, ls="--")
    ax.text(2.3, 30, "2 % budget", color=INK2, fontsize=9)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Normal sorties with at least one alarm (%)")
    ax.set_ylabel("In-flight faults caught before the aircraft is lost (%)")
    ax.set_title(f"Detection at equal alarm rates, unseen airframes (mean of {len(seeds())} fleets)")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "operating_curves.png")
    plt.close(fig)


def delay_by_event():
    """Every in-flight event, one dot each: how long until the alarm, or missed."""
    det = pd.concat([pd.read_csv(s / "detections.csv") for s in seeds()])
    det = det[det.inflight_event]
    names = ["NBM + CUSUM", "Tuned limits", "Autoencoder"]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    rng = np.random.default_rng(0)
    h = 0.26
    y = np.arange(len(INFLIGHT_EVENTS))
    missed_x = 900
    for i, name in enumerate(names):
        d = det[det.detector == name]
        for k, ev in enumerate(INFLIGHT_EVENTS):
            e = d[d.event == ev]
            yy = k + (i - 1) * h
            hit = e[e.detected].delay_s.clip(lower=0.5)
            jitter = rng.uniform(-0.07, 0.07, len(hit))
            ax.scatter(
                hit, yy + jitter, s=14, color=COLOR[name], alpha=0.7, lw=0, label=name if k == 0 else None
            )
            if len(hit):
                ax.plot([hit.median()] * 2, [yy - 0.11, yy + 0.11], color=INK, lw=2)
            n_miss = int((~e.detected).sum())
            if n_miss:
                ax.text(missed_x, yy, f"{n_miss} missed", va="center", fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.4, 2500)
    ax.set_yticks(y, [EVENT_LABEL[e] for e in INFLIGHT_EVENTS])
    ax.invert_yaxis()
    ax.set_xlabel(
        "Seconds from fault onset to alarm (log scale, alarms under 0.5 s drawn at 0.5); black tick = median"
    )
    ax.set_title("How fast each detector reacts, every in-flight fault on the test airframes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8, frameon=False)
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "delay_by_event.png")
    plt.close(fig)


def spoof_replay():
    s = dashboard_run()
    tel = pd.read_parquet(s / "dashboard_telemetry.parquet")
    flights = pd.read_parquet(s / "flights.parquet").set_index("flight_id")
    thr = json.loads((s / "thresholds.json").read_text())

    def first_alarm(d, col, level, f):
        end = f.failure_s if f.failure_s == f.failure_s else np.inf
        t = d.t_s[(d[col] > level) & (d.t_s >= f.event_onset_s) & (d.t_s < end)]
        return t.iloc[0] if len(t) else None

    # Every spoofing sortie either detector caught, ordered by how much earlier
    # the model was (a rule that never alarmed counts as last). Draw the middle
    # one, not the best one.
    cases = []
    for fid in tel.flight_id.unique():
        f = flights.loc[fid]
        if f.event != "gps_spoof":
            continue
        d = tel[tel.flight_id == fid]
        a = first_alarm(d, "nbm_score", thr["nbm_threshold"], f)
        b = first_alarm(d, "limits_score", thr["limits_threshold"], f)
        if a is None and b is None:
            continue
        gap = (np.inf if b is None else b) - (np.inf if a is None else a)
        cases.append((-np.inf if a is None else gap, fid))
    if not cases:
        return
    cases.sort()
    fid = cases[len(cases) // 2][1]
    d = tel[tel.flight_id == fid]
    f = flights.loc[fid]
    t_model = first_alarm(d, "nbm_score", thr["nbm_threshold"], f)
    t_limit = first_alarm(d, "limits_score", thr["limits_threshold"], f)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    ax = axes[0]
    ax.plot(d.t_s, d.gps_innov_ratio, color=INK, lw=1.5)
    level = thr["limits_gps_level"]
    ax.axhline(level, color=COLOR["Tuned limits"], lw=1, ls="--")
    ax.text(
        d.t_s.iloc[0] + 5,
        level * 0.95,
        f"tuned GPS rule (test ratio {level:.2f}, held 2 s)",
        color=INK2,
        fontsize=8,
        va="top",
    )
    ax.axhline(0.8, color=COLOR["Fixed limits, rescaled"], lw=1, ls=":")
    ax.text(d.t_s.iloc[0] + 5, 0.8 * 0.9, "PX4 warning level 0.8", color=INK2, fontsize=8, va="top")
    ax.set_ylabel("GPS innovation\ntest ratio")
    if t_model is None:
        what = "the rules alarmed, the model did not"
    elif t_limit is None:
        what = "the model alarmed, the rules did not"
    else:
        gain = t_limit - t_model
        what = f"model alarm {abs(gain):.0f} s {'before' if gain >= 0 else 'after'} the rules"
    pick = "only one" if len(cases) == 1 else f"middle of {len(cases)}"
    ax.set_title(f"GPS spoofing on {fid} ({pick} caught in this fleet): {what}", fontsize=10, pad=10)
    ax = axes[1]
    ax.plot(d.t_s, d.nbm_score, color=COLOR["NBM + CUSUM"], lw=1.5)
    ax.axhline(thr["nbm_threshold"], color=COLOR["NBM + CUSUM"], lw=1, ls="--")
    ax.set_ylabel("NBM + CUSUM\nscore")
    ax.set_xlabel("Time since take-off (s)")
    for a in axes:
        a.axvline(f.event_onset_s, color=INK2, lw=1)
        if t_model is not None:
            a.axvline(t_model, color=COLOR["NBM + CUSUM"], lw=1.5)
        if t_limit is not None:
            a.axvline(t_limit, color=COLOR["Tuned limits"], lw=1.5)
    top = axes[0].get_ylim()[1]
    axes[0].text(
        f.event_onset_s, top * 0.45, "spoofing starts ", color=INK2, fontsize=8, va="top", ha="right"
    )
    if t_model is not None:
        axes[1].text(t_model, axes[1].get_ylim()[1], " model alarm", color=INK, fontsize=8, va="top")
    if t_limit is not None:
        axes[1].text(t_limit, axes[1].get_ylim()[1] * 0.75, " rule alarm", color=INK, fontsize=8, va="top")
    fig.savefig(OUT / "gps_spoof_replay.png")
    plt.close(fig)


def _motor_health_case(s: Path):
    out = pd.read_csv(s / "prognostics_outcomes.csv")
    out = out[out.policy == "condition_based"]
    m = out[out.component.str.startswith("motor") & out.prevented].sort_values("lead_flights")
    flights = pd.read_parquet(s / "flights.parquet")

    def clean(r):  # no repair in between, so one baseline covers the whole story
        f = flights[
            (flights.airframe_id == r.airframe_id) & flights.flight_idx.between(0, r.failure_flight - 1)
        ]
        return f.failure_kind.isna().all()

    return m[m.apply(clean, axis=1)] if len(m) else m


def motor_health():
    # The first holdout fleet with a motor the policy pulled in time.
    for s in seeds():
        m = _motor_health_case(s)
        if not m.empty:
            break
    else:
        return
    st = pd.read_csv(s / "maintenance_status.csv")
    row = m.iloc[len(m) // 2]  # the median lead, not the best one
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
    ax.text(
        row.failure_flight - 0.3,
        ax.get_ylim()[1] * 0.50,
        "would have failed",
        fontsize=8,
        color=INK,
        ha="right",
    )
    ax.set_xlabel("Sortie index (0 = first sortie)")
    ax.set_ylabel("Motor health indicator")
    ax.set_title(
        f"{af}: worn motor flagged {int(row.lead_flights)} sorties before it would have failed (middle case in one fleet)"
    )
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(OUT / "motor_health.png")
    plt.close(fig)


def cost_sensitivity(metrics: dict):
    """Cost per 100 sorties as the price of an unplanned failure changes (all seeds pooled)."""
    prices = [2_000, 5_000, 10_000, 15_000, 25_000, 50_000]
    names = [
        "Health indicators, charger reading for packs",
        "Health indicators for both",
        "Motors by age, charger reading for packs",
        "Motors by age, packs by cycles",
        "Run to failure",
    ]
    totals = {n: np.zeros(len(prices)) for n in names}
    n_flights = 0
    for res in metrics["per_seed"]:
        s = ART / f"seed_{res['seed']}"
        st = pd.read_csv(s / "maintenance_status.csv")
        flights = pd.read_parquet(s / "flights.parquet")
        test = flights[flights.airframe_id.isin(res["split"]["test"])]
        train = flights[flights.airframe_id.isin(res["split"]["train"])]
        n_flights += len(test)
        for i, p in enumerate(prices):
            cm = CostModel(unplanned_failure=p)
            intervals = best_fixed_interval(train, cm)
            ir = best_ir_level(train, cm)
            runs = [
                score_model_motors_ir_packs(st, test, cm, ir),
                score_policy(st, test, cm),
                score_fixed_motors_ir_packs(test, cm, intervals[0], ir),
                score_fixed_interval(test, cm, *intervals),
                score_run_to_failure(test, cm),
            ]
            for n, r in zip(names, runs):
                totals[n][i] += r["per_airframe"].cost.sum()
    colors = [COLOR["NBM + CUSUM"], "#9cc3f0", COLOR["Tuned limits"], "#f7b48c", "#8c8c8c"]
    styles = ["-", "--", "-", "--", "-"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for (name, tot), c, ls in zip(totals.items(), colors, styles):
        ax.plot(
            np.array(prices) / 1000,
            100 * tot / n_flights / 1000,
            marker="o",
            ms=4,
            lw=2,
            ls=ls,
            color=c,
            label=name,
        )
    ax.axvline(15, color=INK2, lw=1, ls="--")
    ax.text(15.5, ax.get_ylim()[1] * 0.62, "default assumption", color=INK2, fontsize=8, va="top")
    ax.set_xlabel("Cost of one unplanned in-flight failure ($k)")
    ax.set_ylabel("Maintenance cost per 100 sorties ($k)")
    ax.set_title("Maintenance cost vs. the price of a failure (alert levels tuned at $15k)")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(OUT / "cost_sensitivity.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    operating_curves()
    delay_by_event()
    spoof_replay()
    motor_health()
    cost_sensitivity(metrics)
    print("figures written to", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
