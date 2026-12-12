import numpy as np
import pandas as pd

from flightline.prognostics import (
    COMPONENTS,
    NEVER,
    CostModel,
    PrognosticsPolicy,
    charger_ir_removals,
    score_fixed_interval,
    score_policy,
    score_removals,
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


def _flights(n=30, start_age=20):
    """One airframe: motor 2 starts wearing at flight 11 and fails on flight 25."""
    wear = np.clip((np.arange(n) - 10) / 15, 0, 1)
    age = start_age + np.arange(n)
    age2 = np.where(np.arange(n) <= 25, age, np.arange(n) - 26)  # replaced after the failure
    return pd.DataFrame(
        {
            "flight_id": [f"A-{i:03d}" for i in range(n)],
            "airframe_id": "A",
            "flight_idx": np.arange(n),
            "motor_wear": np.where(np.arange(n) <= 25, wear, 0.0),
            "worn_motor": 1.0,
            "motor1_wear": 0.0,
            "motor2_wear": np.where(np.arange(n) <= 25, wear, 0.0),
            "motor3_wear": 0.0,
            "motor4_wear": 0.0,
            "motor1_age": age,
            "motor2_age": age2,
            "motor3_age": age,
            "motor4_age": age,
            "pack_age": age,
            "pack_ir_mohm": 25.0,
            "battery_severity": 0.0,
            "event": ["none"] * 25 + ["motor_failure"] + ["none"] * 4,
            "event_motor": [None] * 25 + [1] + [None] * 4,
        }
    )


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


def test_policy_scoring_prevented_and_costs():
    fl = _flights()
    cost = CostModel()
    r = score_policy(_flags([(18, "motor2")]), fl, cost)
    assert r["prevented"] == 1 and r["useless_removals"] == 0 and r["median_lead_flights"] == 7
    assert r["defective_removals"] == 1
    assert r["cost_per_100_flights"] == 100 * cost.planned_motor / 30
    rtf = score_run_to_failure(fl, cost)
    assert rtf["cost_per_100_flights"] == 100 * cost.unplanned_failure / 30


def test_flag_on_a_healthy_part_that_never_fails_is_useless():
    r = score_policy(_flags([(3, "motor4")]), _flights(), CostModel())
    assert r["useless_removals"] == 1 and r["prevented"] == 0


def test_early_removal_of_the_part_that_later_fails_prevents_it():
    """Swapping motor 2 before its defect starts still removes that motor."""
    r = score_policy(_flags([(5, "motor2")]), _flights(), CostModel())
    assert r["prevented"] == 1 and r["defective_removals"] == 0 and r["useless_removals"] == 0


def test_flag_after_the_failure_does_not_prevent_it():
    r = score_policy(_flags([(25, "motor2")]), _flights(), CostModel())
    assert r["prevented"] == 0


def test_every_useless_removal_is_charged_at_its_part_price():
    fl = _flights()
    cost = CostModel()
    # battery flag on a healthy pack, then motor4 flagged three times: two inside the cooldown
    st = _flags([(1, "battery"), (2, "motor4"), (4, "motor4"), (9, "motor4")])
    r = score_policy(st, fl, cost)
    assert r["useless_removals"] == 3
    expected = cost.planned_battery + 2 * cost.planned_motor + cost.unplanned_failure
    assert r["cost_per_100_flights"] == 100 * expected / 30


def test_repeat_flags_on_a_removed_part_are_not_new_removals():
    r = score_policy(_flags([(15, "motor2"), (21, "motor2"), (24, "motor2")]), _flights(), CostModel())
    assert r["removals_total"] == 1 and r["prevented"] == 1


def test_fixed_interval_swaps_by_part_age():
    fl = _flights(start_age=20)
    cost = CostModel()
    # interval 30: every motor reaches age 30 before flight 10, which is before motor 2 fails
    fixed = score_fixed_interval(fl, cost, 30, NEVER)
    assert fixed["prevented"] == 1 and fixed["removals_total"] == 4
    assert fixed["cost_per_100_flights"] == 100 * 4 * cost.planned_motor / 30
    # interval 60: nothing is due inside the record
    assert score_fixed_interval(fl, cost, 60, NEVER)["prevented"] == 0


def test_charger_ir_retires_a_high_resistance_pack():
    fl = _flights()
    fl.loc[fl.flight_idx >= 12, "pack_ir_mohm"] = 40.0
    rem = charger_ir_removals(fl, 35.0)
    r = score_removals(rem, fl, CostModel(), {"battery": "part"})
    # flagged before flight 12 and then ignored while the same pack stays in the data
    assert r["removals_total"] == 1 and rem.flight_idx.min() == 11
