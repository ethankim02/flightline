import numpy as np
import pandas as pd

from flightline.prognostics import (
    COMPONENTS,
    NEVER,
    CostModel,
    PrognosticsPolicy,
    score_fixed_interval,
    score_policy,
    score_run_to_failure,
)


def _hi(n=30, ramp_start=10, ramp=0.05, af="A"):
    idx = [f"{af}-{i:03d}" for i in range(n)]
    hi = pd.DataFrame({c: np.random.default_rng(0).normal(0, 0.01, n) for c in COMPONENTS}, index=idx)
    hi["motor2"] += np.clip(np.arange(n) - ramp_start, 0, None) * ramp
    hi["airframe_id"], hi["flight_idx"], hi["maint_epoch"] = af, np.arange(n), 0
    return hi


def _policy():
    pol = PrognosticsPolicy()
    pol.alert_level = {c: 0.5 for c in COMPONENTS}
    return pol


def test_trend_flags_before_level_is_crossed():
    st = _policy().run(_hi())
    m2 = st[st.component == "motor2"].set_index("flight_idx")
    first_flag = m2[m2.status != "ok"].index.min()
    first_cross = m2[m2.hi_smooth >= 0.5].index.min()
    assert first_flag < first_cross
    assert (st[st.component != "motor2"].status == "ok").all()


def test_status_is_causal():
    """Changing later flights must not change earlier decisions."""
    hi = _hi()
    hi2 = hi.copy()
    hi2.loc[hi2.flight_idx >= 20, "battery"] = 99
    a = _policy().run(hi).query("flight_idx < 20").reset_index(drop=True)
    b = _policy().run(hi2).query("flight_idx < 20").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def _flights():
    n = 30
    return pd.DataFrame(
        {
            "flight_id": [f"A-{i:03d}" for i in range(n)],
            "airframe_id": "A",
            "flight_idx": np.arange(n),
            "motor_wear": np.clip((np.arange(n) - 10) / 15, 0, 1),
            "worn_motor": 1.0,
            "battery_severity": 0.0,
            "event": ["none"] * 25 + ["motor_failure"] + ["none"] * 4,
            "event_motor": [None] * 25 + [1] + [None] * 4,
        }
    )


def test_policy_scoring_prevented_and_costs():
    fl = _flights()
    st = pd.DataFrame(
        {
            "flight_id": ["A-018"],
            "airframe_id": "A",
            "flight_idx": [18],
            "component": ["motor2"],
            "status": ["schedule"],
        }
    )
    cost = CostModel()
    r = score_policy(st, fl, cost)
    assert r["prevented"] == 1 and r["false_removals"] == 0 and r["median_lead_flights"] == 7
    assert r["cost_per_100_flights"] == 100 * cost.planned_motor / 30
    rtf = score_run_to_failure(fl, cost)
    assert rtf["cost_per_100_flights"] == 100 * cost.unplanned_failure / 30
    fixed = score_fixed_interval(fl, cost, 10, NEVER)
    assert fixed["prevented"] == 1  # swap at flight 20 lands inside the defect (11..25)
    assert score_fixed_interval(fl, cost, 30, NEVER)["prevented"] == 0


def test_flag_on_healthy_part_is_false_removal():
    fl = _flights()
    st = pd.DataFrame(
        {
            "flight_id": ["A-003"],
            "airframe_id": "A",
            "flight_idx": [3],
            "component": ["motor4"],
            "status": ["ground"],
        }
    )
    r = score_policy(st, fl, CostModel())
    assert r["false_removals"] == 1 and r["prevented"] == 0


def _flags(rows):
    return pd.DataFrame(
        [
            {
                "flight_id": f"A-{i:03d}",
                "airframe_id": "A",
                "flight_idx": i,
                "component": c,
                "status": "ground",
            }
            for i, c in rows
        ]
    )


def test_every_false_removal_is_charged_at_its_part_price():
    fl = _flights()
    cost = CostModel()
    # battery flag on a healthy pack, then motor4 flagged twice: inside and after the cooldown
    st = _flags([(1, "battery"), (2, "motor4"), (4, "motor4"), (9, "motor4")])
    r = score_policy(st, fl, cost, cooldown=6)
    assert r["false_removals"] == 3
    expected = cost.planned_battery + 2 * cost.planned_motor + cost.unplanned_failure
    assert r["cost_per_100_flights"] == 100 * expected / 30


def test_repeat_flags_on_a_removed_defect_are_not_new_removals():
    fl = _flights()
    r = score_policy(_flags([(15, "motor2"), (21, "motor2"), (24, "motor2")]), fl, CostModel())
    assert r["true_removals"] == 1 and r["false_removals"] == 0 and r["prevented"] == 1
