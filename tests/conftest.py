import pytest

from flightline.features import build_features
from flightline.sim import FleetConfig, simulate_fleet


@pytest.fixture(scope="session")
def small_fleet():
    tel, flights = simulate_fleet(FleetConfig(n_airframes=6, flights_per_airframe=8, seed=3))
    return tel, flights


@pytest.fixture(scope="session")
def small_features(small_fleet):
    tel, flights = small_fleet
    return build_features(tel, flights), flights
