import pytest

from utils import computers


def test_riegel_same_distance_returns_same_speed():
    # 20 min for 5 km -> 15 km/h
    assert computers.riegel_equivalent_speed(20, 5, target_dist_km=5) == pytest.approx(
        15.0
    )


def test_riegel_longer_distance_is_slower():
    speed_5k = computers.riegel_equivalent_speed(40, 10, target_dist_km=5)
    speed_half = computers.riegel_equivalent_speed(40, 10, target_dist_km=21.0975)
    assert speed_5k > 15.0 > speed_half
