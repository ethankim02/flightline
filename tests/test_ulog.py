"""The PX4 loader is exercised on synthetic topic tables shaped like pyulog output."""

import numpy as np
import pandas as pd

from flightline.io.ulog import topics_to_frame


def _topics(duration=60.0):
    t = np.arange(0, duration, 0.1) + 1000.0
    n = len(t)
    rng = np.random.default_rng(0)
    return {
        "battery_status": pd.DataFrame({"voltage_v": 24 - t / 1000, "current_a": np.full(n, 40.0)}, index=t),
        "actuator_outputs": pd.DataFrame(
            {f"output[{j}]": np.full(n, 1500.0 + 10 * j) for j in range(4)}, index=t
        ),
        "vehicle_gps_position": pd.DataFrame(
            {"satellites_used": np.full(n, 14), "hdop": np.full(n, 0.9), "eph": np.full(n, 1.1)}, index=t
        ),
        "vehicle_local_position": pd.DataFrame(
            {"vx": np.full(n, 10.0), "vy": np.zeros(n), "vz": np.full(n, -1.0)}, index=t
        ),
        "sensor_combined": pd.DataFrame(
            {f"accelerometer_m_s2[{k}]": rng.normal(0, 3, n) for k in range(3)}, index=t
        ),
    }


def test_resampled_to_2hz_with_expected_columns():
    df = topics_to_frame(_topics())
    assert np.allclose(np.diff(df.t_s), 0.5)
    assert df.t_s.iloc[0] == 0
    for c in ["battery_v", "battery_a", "motor1_cmd", "gps_hdop", "vibe_x", "groundspeed_mps", "climb_mps"]:
        assert c in df and df[c].notna().mean() > 0.8, c


def test_pwm_normalised_and_climb_sign():
    df = topics_to_frame(_topics())
    assert abs(df.motor1_cmd.median() - 0.5) < 1e-6
    assert abs(df.motor4_cmd.median() - 0.53) < 1e-6
    assert df.climb_mps.median() > 0  # NED vz is negative when climbing


def test_missing_topics_become_nan_not_errors():
    topics = _topics()
    topics.pop("vehicle_gps_position")
    df = topics_to_frame(topics)
    assert df.gps_hdop.isna().all()
    assert df.esc1_temp_c.isna().all()


def test_dshot_outputs_are_detected_and_scaled():
    topics = _topics()
    topics["actuator_outputs"] = topics["actuator_outputs"] * 0 + 600.0  # DShot hover value
    df = topics_to_frame(topics)
    assert abs(df.motor1_cmd.median() - 600 / 1999) < 1e-6


def test_actuator_motors_preferred_over_outputs():
    topics = _topics()
    idx = topics["actuator_outputs"].index
    topics["actuator_motors"] = pd.DataFrame(
        {f"control[{j}]": np.full(len(idx), 0.42) for j in range(4)}, index=idx
    )
    df = topics_to_frame(topics)
    assert abs(df.motor2_cmd.median() - 0.42) < 1e-9


def test_gps_test_ratio_from_innovation_topic_takes_the_worse_axis():
    from flightline.io.ulog import add_gps_test_ratio

    topics = _topics()
    idx = topics["battery_status"].index
    topics["estimator_innovation_test_ratios"] = pd.DataFrame(
        {"gps_hpos[0]": np.full(len(idx), 0.3), "gps_hpos[1]": np.full(len(idx), 0.7)}, index=idx
    )
    add_gps_test_ratio(topics)
    df = topics_to_frame(topics)
    assert abs(df.gps_innov_ratio.median() - 0.7) < 1e-9
