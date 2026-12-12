import numpy as np
import pandas as pd

from flightline.sim import FleetConfig, simulate_fleet
from flightline.sim.vehicle import (
    Airframe,
    FlightConditions,
    HealthState,
    InFlightEvent,
    ocv_per_cell,
    simulate_flight,
)


def _flight(health=None, events=(), seed=0, payload=1.0):
    rng = np.random.default_rng(seed)
    frame = Airframe("T", motor_eff=np.ones(4), cg_offset=np.zeros(4))
    cond = FlightConditions(payload, 2.5, 13.0, 60.0, 3.0, 0.0, 20.0, 1.0)
    return simulate_flight(frame, cond, health or HealthState(), list(events), rng)


def test_deterministic_given_seed():
    a, _ = simulate_fleet(FleetConfig(n_airframes=2, flights_per_airframe=2, seed=1))
    b, _ = simulate_fleet(FleetConfig(n_airframes=2, flights_per_airframe=2, seed=1))
    pd.testing.assert_frame_equal(a, b)


def test_ground_truth_not_in_telemetry(small_fleet):
    tel, flights = small_fleet
    leaky = {"event", "condition", "motor_wear", "battery_severity", "failure_s", "worn_motor"}
    assert not leaky & set(tel.columns)
    assert set(tel.flight_id) == set(flights.flight_id)


def test_ocv_curve_is_monotonic_with_knee():
    soc = np.linspace(0, 1, 101)
    v = ocv_per_cell(soc)
    assert np.all(np.diff(v) > 0)
    assert abs(v[-1] - 4.2) < 0.01 and abs(v[0] - 3.3) < 0.01
    assert v[10] - v[0] > v[60] - v[50]  # steeper below 10 %


def test_heavier_payload_draws_more_current():
    light, _ = _flight(payload=0.0)
    heavy, _ = _flight(payload=2.5)
    assert heavy.battery_a.mean() > light.battery_a.mean() * 1.1


def test_worn_motor_needs_more_command_and_shakes():
    healthy, _ = _flight()
    worn, _ = _flight(HealthState(motor_wear=np.array([0, 0, 0.8, 0])))
    assert (
        worn.motor3_cmd.mean() - worn.motor1_cmd.mean()
        > healthy.motor3_cmd.mean() - healthy.motor1_cmd.mean() + 0.02
    )
    assert worn[["vibe_x", "vibe_y"]].mean().mean() > healthy[["vibe_x", "vibe_y"]].mean().mean() * 1.5
    assert worn.esc3_temp_c.mean() > worn.esc1_temp_c.mean() + 5


def test_aged_pack_sags_harder():
    _, new = _flight()
    _, old = _flight(HealthState(pack_r_mult=3.0))
    assert old["min_cell_v"] < new["min_cell_v"] - 0.1


def test_motor_failure_ends_flight_with_loss_of_control():
    df, out = _flight(events=[InFlightEvent("motor_failure", 200.0, 1)])
    assert out["failure_kind"] == "loss_of_control"
    assert 200 <= out["failure_s"] <= 210
    assert df.t_s.max() <= out["failure_s"] + 5.0


def test_gps_spoof_raises_innovation_until_rejection():
    df, out = _flight(events=[InFlightEvent("gps_spoof", 100.0, None, 0.08)])
    before = df[df.t_s < 100].gps_innov_ratio.mean()
    assert out["failure_kind"] == "nav_failure"
    assert df[df.t_s > out["failure_s"] - 5].gps_innov_ratio.mean() > 3 * before


def test_motor_split_varies_between_sorties_like_real_flights():
    # Real Crazyflie flights (results/real/crazypad.json) put the
    # flight-to-flight sd of the steady command ratio at 2.3-3.3 %.
    ratios = []
    for seed in range(30):
        tel, _ = _flight(seed=seed)
        steady = tel[tel.phase.isin(["cruise_out", "cruise_back", "hover"])]
        log_cmd = np.log(steady[[f"motor{j}_cmd" for j in range(1, 5)]].to_numpy())
        ratios.append(np.median(log_cmd[:, 0] - log_cmd[:, 1:].mean(axis=1)))
    assert 0.015 < np.std(ratios) < 0.04
