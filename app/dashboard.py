"""flightline ops dashboard.

    streamlit run app/dashboard.py

Reads the outputs of `python -m flightline.pipeline` (artifacts/seed_1001/) or,
if those are missing, the small bundled sample in demo/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [ROOT / "artifacts" / "seed_1001", ROOT / "demo"]
COMPONENT_LABEL = {**{f"motor{j}": f"Motor {j}" for j in range(1, 5)}, "battery": "Battery pack"}
CHANNEL_COMPONENT = {
    **{f"cmd_diff{j}": f"Motor {j}" for j in range(1, 5)},
    **{f"esc_diff{j}": f"Motor {j}" for j in range(1, 5)},
    "vibe_x": "Propulsion (vibration)",
    "vibe_y": "Propulsion (vibration)",
    "vibe_z": "Propulsion (vibration)",
    "att_err_deg": "Flight control",
    "r_apparent_mohm": "Battery pack",
    "gps_innov_ratio": "GPS / navigation",
    "gps_hdop": "GPS / navigation",
    "gps_sats": "GPS / navigation",
}
STATUS_ORDER = {"ground": 0, "schedule": 1, "ok": 2}
STATUS_LABEL = {"ground": "GROUND", "schedule": "SCHEDULE", "ok": "OK"}

st.set_page_config(page_title="flightline", layout="wide")


@st.cache_data
def load(data_dir: str):
    d = Path(data_dir)
    tel = pd.read_parquet(d / "dashboard_telemetry.parquet")
    flights = pd.read_parquet(d / "flights.parquet")
    status = pd.read_csv(d / "maintenance_status.csv")
    thresholds = json.loads((d / "thresholds.json").read_text())
    det = pd.read_csv(d / "detections.csv")
    curves = pd.read_csv(d / "operating_curves.csv")
    return tel, flights, status, thresholds, det, curves


data_dir = next((p for p in CANDIDATES if (p / "dashboard_telemetry.parquet").exists()), None)
if data_dir is None:
    st.error("No data found. Run `make pipeline` (or `python -m flightline.pipeline`) first.")
    st.stop()
tel, flights, status, thresholds, det, curves = load(str(data_dir))
airframes = sorted(tel.airframe_id.unique())

st.title("flightline · fleet health")
st.caption(
    f"{len(airframes)} airframes held out from training · {tel.flight_id.nunique()} sorties · "
    f"data: `{data_dir.relative_to(ROOT)}` (simulated fleet, see README)"
)
show_truth = st.sidebar.toggle("Show ground truth (evaluation only)", value=False)
st.sidebar.markdown(
    "Ground truth is what the simulator injected. An operator would not see it; "
    "turn it on to check the alerts against what really happened."
)

tab_fleet, tab_orders, tab_replay, tab_models = st.tabs(
    ["Fleet status", "Maintenance work orders", "Flight replay", "Model comparison"]
)

# --------------------------------------------------------------------------------
with tab_fleet:
    latest = status.sort_values("flight_idx").groupby(["airframe_id", "component"]).tail(1)
    rows = []
    for af in airframes:
        lt = latest[latest.airframe_id == af]
        fl = flights[flights.airframe_id == af]
        worst = lt.sort_values("status", key=lambda s: s.map(STATUS_ORDER)).head(1)
        alarms = det[(det.detector == "NBM + CUSUM") & det.flight_id.isin(fl.flight_id)]
        rows.append(
            {
                "Airframe": af,
                "Sorties": len(fl),
                "Status": STATUS_LABEL[worst.status.iloc[0]] if len(worst) else "OK",
                "Watch item": COMPONENT_LABEL.get(worst.component.iloc[0], "")
                if len(worst) and worst.status.iloc[0] != "ok"
                else "",
                "Flights to alert level": (
                    "now"
                    if len(worst) and worst.status.iloc[0] == "ground"
                    else f"{worst.flights_to_alert.iloc[0]:.0f}"
                    if len(worst) and np.isfinite(worst.flights_to_alert.iloc[0])
                    else "–"
                ),
                "In-flight alarms": int(alarms.any_alarm.sum()),
                "Hard failures": int(fl.failure_kind.notna().sum()),
            }
        )
    table = pd.DataFrame(rows)
    c1, c2, c3 = st.columns(3)
    c1.metric("Grounded now", int((table.Status == "GROUND").sum()))
    c2.metric("Maintenance due soon", int((table.Status == "SCHEDULE").sum()))
    c3.metric("Flying normally", int((table.Status == "OK").sum()))
    st.dataframe(
        table.style.apply(
            lambda r: (
                [
                    "background-color: #fde2e1"
                    if r.Status == "GROUND"
                    else "background-color: #fff4d6"
                    if r.Status == "SCHEDULE"
                    else ""
                ]
                * len(r)
            ),
            axis=1,
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption("Status reflects each airframe's most recent sortie. Hard failures are from the incident log.")

    af = st.selectbox("Health trend for airframe", airframes, key="trend_af")
    s = status[status.airframe_id == af]
    fig = go.Figure()
    for comp, grp in s.groupby("component"):
        ratio = grp.hi_smooth / grp.alert_level
        fig.add_trace(go.Scatter(x=grp.flight_idx, y=ratio, mode="lines+markers", name=COMPONENT_LABEL[comp]))
    fig.add_hline(y=1.0, line_dash="dash", line_color="crimson", annotation_text="alert level")
    if show_truth:
        for _, f in flights[(flights.airframe_id == af) & flights.failure_kind.notna()].iterrows():
            fig.add_vline(x=f.flight_idx, line_color="black", annotation_text=f.event.replace("_", " "))
    fig.update_layout(
        height=360,
        yaxis_title="health indicator / alert level",
        xaxis_title="sortie #",
        margin={"t": 30, "b": 30},
    )
    st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------------
with tab_orders:
    flagged = status[status.status != "ok"].sort_values(["airframe_id", "component", "flight_idx"])
    # one work order per run of consecutive flags on the same part
    flagged["gap"] = flagged.groupby(["airframe_id", "component"]).flight_idx.diff().fillna(99) > 2
    orders = flagged[flagged.gap].copy()
    orders["Priority"] = orders.status.map(
        {"ground": "P1 · ground before next sortie", "schedule": "P2 · within 3 sorties"}
    )
    orders["Part"] = orders.component.map(COMPONENT_LABEL)
    orders["Action"] = np.where(
        orders.component == "battery",
        "Capacity/IR test; retire pack if internal resistance confirmed high",
        "Inspect bearing & prop, check motor current draw; replace motor",
    )
    orders["Evidence"] = orders.apply(
        lambda r: f"HI {r.hi_smooth:.2f} vs alert {r.alert_level:.2f}; trend {r.slope:+.3f}/sortie", axis=1
    )
    cols = ["airframe_id", "flight_id", "Part", "Priority", "Action", "Evidence"]
    if show_truth:
        fl = flights.set_index("flight_id")
        orders["Was a real defect?"] = orders.apply(
            lambda r: (
                "yes"
                if (
                    (r.component == "battery" and fl.loc[r.flight_id, "battery_severity"] > 0)
                    or (
                        r.component != "battery"
                        and fl.loc[r.flight_id, "motor_wear"] > 0
                        and pd.notna(fl.loc[r.flight_id, "worn_motor"])
                        and f"motor{int(fl.loc[r.flight_id, 'worn_motor']) + 1}" == r.component
                    )
                )
                else "no"
            ),
            axis=1,
        )
        cols.append("Was a real defect?")
    st.write(f"{len(orders)} work orders raised across {orders.airframe_id.nunique()} airframes.")
    st.dataframe(
        orders[cols].rename(columns={"airframe_id": "Airframe", "flight_id": "Raised after"}),
        hide_index=True,
        width="stretch",
    )

# --------------------------------------------------------------------------------
with tab_replay:
    c1, c2 = st.columns([1, 2])
    af = c1.selectbox("Airframe", airframes, key="replay_af")
    fl = flights[flights.airframe_id == af].copy()
    alarmed = set(det[(det.detector == "NBM + CUSUM") & det.any_alarm].flight_id)
    fl["label"] = fl.apply(
        lambda r: (
            r.flight_id
            + ("  ⚠ alarm" if r.flight_id in alarmed else "")
            + (f"  [{r.event}]" if show_truth and r.event != "none" else "")
        ),
        axis=1,
    )
    default = next((i for i, f in enumerate(fl.flight_id) if f in alarmed), 0)
    choice = c2.selectbox("Sortie", fl.label.tolist(), index=default)
    fid = fl[fl.label == choice].flight_id.iloc[0]
    d = tel[tel.flight_id == fid]
    info = flights.set_index("flight_id").loc[fid]

    thr = thresholds["nbm_threshold"]
    alarm_t = d.t_s[d.nbm_score > thr]
    lim_t = d.t_s[d.limits_score > thresholds["limits_threshold"]]
    m1, m2, m3 = st.columns(3)
    m1.metric("Model alarm", f"{alarm_t.iloc[0]:.0f} s" if len(alarm_t) else "none")
    m2.metric("Tuned-limit alarm", f"{lim_t.iloc[0]:.0f} s" if len(lim_t) else "none")
    if len(alarm_t):
        ch = d.nbm_channel[d.nbm_score > thr].iloc[0]
        m3.metric("Suspected component", CHANNEL_COMPONENT.get(ch, ch))
    else:
        m3.metric("Suspected component", "–")

    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=[
            "Anomaly score (NBM + CUSUM)",
            "Motor commands",
            "Vibration (m/s²)",
            "GPS innovation test ratio",
            "Battery voltage (V)",
        ],
    )
    fig.add_trace(go.Scatter(x=d.t_s, y=d.nbm_score, name="score", line_color="#444"), 1, 1)
    fig.add_hline(y=thr, line_dash="dash", line_color="crimson", row=1, col=1)
    for j in range(1, 5):
        fig.add_trace(go.Scatter(x=d.t_s, y=d[f"motor{j}_cmd"], name=f"motor {j}"), 2, 1)
    for a in "xyz":
        fig.add_trace(go.Scatter(x=d.t_s, y=d[f"vibe_{a}"], name=f"vibe {a}"), 3, 1)
    fig.add_trace(go.Scatter(x=d.t_s, y=d.gps_innov_ratio, name="innov ratio"), 4, 1)
    fig.add_hline(y=1.0, line_dash="dot", line_color="gray", row=4, col=1)
    fig.add_trace(go.Scatter(x=d.t_s, y=d.battery_v, name="battery V"), 5, 1)
    if len(alarm_t):
        fig.add_vline(x=alarm_t.iloc[0], line_color="crimson", annotation_text="model alarm")
    if len(lim_t):
        fig.add_vline(x=lim_t.iloc[0], line_color="orange", annotation_text="tuned limit")
    if show_truth and info.event != "none":
        fig.add_vline(
            x=info.event_onset_s, line_color="black", line_dash="dash", annotation_text=f"onset: {info.event}"
        )
        if pd.notna(info.failure_s):
            fig.add_vline(x=info.failure_s, line_color="black", annotation_text="failure")
    fig.update_layout(height=900, showlegend=False, margin={"t": 40, "b": 20})
    fig.update_xaxes(title_text="time since take-off (s)", row=5, col=1)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Payload {info.cond_payload_kg:.1f} kg · wind {info.cond_wind_mps:.1f} m/s · "
        f"ambient {info.cond_ambient_c:.0f} °C · duration {info.duration_s / 60:.1f} min"
    )

# --------------------------------------------------------------------------------
with tab_models:
    metrics_path = ROOT / "results" / "metrics.json"
    if metrics_path.exists():
        agg = json.loads(metrics_path.read_text())["aggregate"]["detection"]
        rows = [
            {
                "Detector": name,
                "In-flight faults caught": f"{m['recall']:.0%}",
                "Normal sorties with an alarm": f"{m['normal_alarm_rate']:.1%}",
                "Caught at 2 % alarms (equal rate)": f"{m['recall_at_alarm_rate']['0.02']['recall']:.0%}",
                "Worn-part sorties with an alarm": f"{m['degraded_alarm_rate']:.0%}",
                "Median delay (s)": f"{m['median_delay_s']:.0f}",
            }
            for name, m in agg.items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        n_fleets = len(json.loads(metrics_path.read_text())["aggregate"]["seeds"])
        st.caption(
            f"Test airframes of {n_fleets} simulated fleets pooled. Every detector's alarm level is set "
            "to a 2 % budget on separate calibration airframes. The equal-rate column instead moves "
            "each level on the test airframes until 2 % of normal sorties alarm, to compare ranking. "
            "A fault counts only if the alarm comes before the aircraft is lost."
        )
    fig = go.Figure()
    for name, grp in curves.groupby("detector"):
        fig.add_trace(go.Scatter(x=grp.fa_rate, y=grp.recall, mode="lines", line_shape="hv", name=name))
    fig.add_vline(x=0.02, line_dash="dash", annotation_text="2 % budget")
    fig.update_layout(
        height=420,
        xaxis_title="share of normal sorties with an alarm",
        yaxis_title="in-flight faults caught before loss",
        xaxis_range=[0, 0.2],
    )
    st.plotly_chart(fig, width="stretch")
