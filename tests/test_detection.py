import numpy as np
import pandas as pd

from flightline.detectors.base import alarm_episodes, alarm_mask
from flightline.detectors.nbm import cusum_by_flight
from flightline.detectors.threshold import ThresholdDetector
from flightline.evaluate import calibrate_threshold, evaluate_detections, persistent_score, summarise


def test_cusum_accumulates_small_shift_and_resets_per_flight():
    rng = np.random.default_rng(0)
    z = np.concatenate([rng.normal(0, 1, 200), rng.normal(1.0, 1, 200), rng.normal(0, 1, 50)])
    fid = np.array(["a"] * 400 + ["b"] * 50)
    s = cusum_by_flight(z, fid, k=0.5)
    assert s[150:200].max() < 10
    assert s[399] > 50  # a 1-sigma shift that no single sample would flag
    assert s[400] < 5  # new flight starts from zero


def test_persistence_debounces_single_spikes():
    fid = pd.Series(["a"] * 20)
    score = np.zeros(20)
    score[5] = 10  # one spike
    score[10:15] = 10  # sustained
    m = alarm_mask(score, fid, threshold=1.0, persist_s=2.0)
    assert not m[5:10].any()
    assert m[13] and m[14]
    ep = alarm_episodes(m, fid, pd.Series(np.arange(20) * 0.5))
    assert len(ep) == 1


def test_threshold_calibration_hits_budget():
    rng = np.random.default_rng(1)
    fids = np.repeat([f"f{i}" for i in range(200)], 50)
    score = rng.normal(0, 1, len(fids))
    fid = pd.Series(fids)
    thr = calibrate_threshold(score, fid, set(fids), target_fa=0.05)
    per_flight = pd.Series(score).groupby(fids).max()
    assert (per_flight > thr).mean() <= 0.05


def _toy(event_onset=100.0, failure=160.0):
    t = np.arange(0, 200, 0.5)
    feat = pd.DataFrame({"flight_id": ["ev"] * len(t) + ["ok"] * len(t), "t_s": np.concatenate([t, t])})
    flights = pd.DataFrame(
        {
            "flight_id": ["ev", "ok"],
            "airframe_id": ["A", "A"],
            "condition": ["event", "healthy"],
            "event": ["gps_spoof", "none"],
            "event_onset_s": [event_onset, np.nan],
            "failure_s": [failure, np.nan],
        }
    )
    return feat, flights


def test_event_metrics_delay_lead_and_early_alarms():
    feat, flights = _toy()
    p = np.zeros(len(feat))
    p[(feat.flight_id == "ev") & (feat.t_s >= 130)] = 5  # alarm 30 s after onset
    p[(feat.flight_id == "ev") & (feat.t_s.between(20, 22))] = 5  # alarm before onset = false alarm
    out = evaluate_detections(p, feat, flights, threshold=1.0)
    ev = out.set_index("flight_id").loc["ev"]
    assert ev.detected and ev.delay_s == 30 and ev.lead_s == 30
    assert ev.alarm_before_onset  # pre-onset alarm is not credited as detection
    s = summarise(out)
    assert s["recall"] == 1.0 and s["normal_alarm_rate"] == 0.0
    assert s["recall_failure_events"] == 1.0


def test_alarm_after_failure_is_not_a_detection():
    feat, flights = _toy(event_onset=100.0, failure=160.0)
    p = np.zeros(len(feat))
    p[(feat.flight_id == "ev") & (feat.t_s >= 165)] = 5  # only after the aircraft is lost
    out = evaluate_detections(p, feat, flights, threshold=1.0).set_index("flight_id")
    assert not out.loc["ev", "detected"] and out.loc["ev", "alarm_after_failure_only"]


def test_precision_at_low_prevalence_is_dominated_by_false_alarms():
    from flightline.evaluate import precision_at

    assert precision_at(1.0, 0.02, 0.5) > 0.95
    assert precision_at(1.0, 0.02, 0.005) < 0.25


def test_threshold_detector_flags_low_cell_voltage(small_features):
    feat, _ = small_features
    det = ThresholdDetector()
    f = feat.head(100).copy()
    f.loc[f.index[50:], "battery_v"] = 6 * 3.2
    sc = det.score(f)
    assert sc[60] > 1 and sc[10] < 1
    assert det.explain(f).iloc[60] == "battery"


def test_persistent_score_is_rolling_min():
    fid = pd.Series(["a"] * 6)
    s = persistent_score(np.array([0, 5, 5, 5, 5, 0.0]), fid, persist_s=1.5)
    assert np.isnan(s[0]) and s[3] == 5 and s[5] == 0


def test_recall_at_alarm_rate_is_an_achievable_step():
    from flightline.evaluate import recall_at_alarm_rate

    normal = pd.DataFrame(
        {
            "event": "none",
            "ops_normal": True,
            "inflight_event": False,
            "peak": np.arange(100.0),
            "peak_in_window": np.nan,
        }
    )
    events = pd.DataFrame(
        {
            "event": "gps_spoof",
            "ops_normal": True,
            "inflight_event": True,
            "peak": 0.0,
            "peak_in_window": [99.5, 97.5, 50.0, np.nan],
        }
    )
    t = pd.concat([normal, events], ignore_index=True)
    # 0 % alarms: level sits at the highest normal peak (99), only 99.5 clears it
    assert recall_at_alarm_rate(t, 0.0) == 0.25
    # 2 % = two normal sorties may alarm, level drops to 97: 99.5 and 97.5 clear it
    assert recall_at_alarm_rate(t, 0.02) == 0.5
    # sorties flown on worn parts are not normal sorties for this count
    worn = t.copy()
    worn.loc[[98, 99], "ops_normal"] = False
    assert recall_at_alarm_rate(worn, 0.0) == 0.5


def test_as_shipped_limits_skip_calibration(small_features):
    feat, _ = small_features
    det = ThresholdDetector(as_shipped=True)
    assert det.name == "Fixed limits, as set"
    det.calibrate(feat, set(feat.flight_id), budget=0.02)
    assert (det.scale_ == 1.0).all()
    tuned = ThresholdDetector(tuned=True).calibrate(feat, set(feat.flight_id), budget=0.02)
    assert not (tuned.scale_ == 1.0).all()


def test_within_flight_step_names_the_motor_that_moved():
    import numpy as np
    import pandas as pd

    from flightline.detectors.nbm import within_flight_cmd_step

    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"flight_id": "F1"}, index=range(n))
    for j in range(1, 5):
        # a per-sortie offset that the step has to ignore, plus noise
        df[f"cmd_diff{j}"] = 0.03 * (j - 2) + rng.normal(0, 0.005, n)
    df.loc[400:, "cmd_diff3"] += 0.04  # motor 3 gets weaker at row 400
    step = within_flight_cmd_step(df)
    assert step.iloc[:100].isna().all().all()
    assert step.iloc[450:].idxmax(axis=1).eq("cmd_diff3").all()


def test_paired_bootstrap_resamples_both_detectors_together():
    from flightline.evaluate import cluster_bootstrap

    rng = np.random.default_rng(1)
    rows = []
    for af in range(12):
        base = rng.uniform(0, 1)  # an airframe that is easy or hard for both
        rows += [
            {"seed": 1, "airframe_id": af, "detector": "a", "x": base + 0.1},
            {"seed": 1, "airframe_id": af, "detector": "b", "x": base},
        ]
    t = pd.DataFrame(rows)

    def diff(x):
        return x[x.detector == "a"].x.mean() - x[x.detector == "b"].x.mean()

    lo, hi = cluster_bootstrap(t, diff, n_boot=200)
    # Both rows of an airframe are drawn together, so the shared part cancels.
    assert abs(lo - 0.1) < 1e-9 and abs(hi - 0.1) < 1e-9


def test_condition_split_partitions_the_fault_free_sorties():
    from flightline.evaluate import _condition_split, normal_sorties

    t = pd.DataFrame(
        {
            "airframe_id": ["FL-01"] * 7 + ["FL-02"] * 2,
            "flight_id": [f"FL-01-{i:03d}" for i in range(1, 8)] + ["FL-02-001", "FL-02-002"],
            "event": ["none"] * 6 + ["motor_failure", "none", "gps_spoof"],
            "condition": [
                "healthy",
                "healthy",
                "degraded",
                "degraded",
                "healthy",
                "degraded",
                "event",
                "healthy",
                "event",
            ],
            "ops_normal": [True, True, True, False, False, False, False, False, False],
            "any_alarm": [False, True, True, True, False, False, True, True, True],
        }
    )
    no_fault = t[t.event == "none"]
    s = _condition_split(normal_sorties(t), no_fault, t)
    assert s["normal_healthy_sorties"] + s["normal_worn_sorties"] == len(normal_sorties(t)) == 3
    # FL-01's last three fault-free sorties precede its motor failure; FL-02's precedes a GPS loss.
    assert s["before_part_failure_sorties"] == 3 and s["before_other_incident_sorties"] == 1
    assert s["normal_healthy_alarm_rate"] == 0.5 and s["normal_worn_alarm_rate"] == 1.0
    assert abs(s["before_part_failure_alarm_rate"] - 1 / 3) < 1e-12
    assert s["before_other_incident_alarm_rate"] == 1.0
