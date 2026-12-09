import numpy as np
import pandas as pd
import pytest

from utils import computers


def _trainingpeaks_rule(values, tc):
    """Reference: today = yesterday + (load - yesterday) / tc, starting from 0."""
    level, out = 0.0, []
    for x in values:
        level += (x - level) / tc
        out.append(level)
    return np.array(out)


@pytest.mark.parametrize("func, tc", [(computers.get_ctl, 42), (computers.get_atl, 7)])
def test_load_matches_trainingpeaks_update_rule(func, tc):
    load = pd.Series(np.random.default_rng(0).uniform(0, 120, 200))
    np.testing.assert_allclose(func(load), _trainingpeaks_rule(load, tc))


def test_constant_load_converges_to_that_load():
    load = pd.Series([50.0] * 400)
    assert computers.get_ctl(load)[-1] == pytest.approx(50.0, rel=1e-3)
    assert computers.get_atl(load)[-1] == pytest.approx(50.0, rel=1e-6)


def test_load_output_length_matches_input():
    load = pd.Series([10.0, 0.0, 30.0])
    assert len(computers.get_ctl(load)) == 3


def test_riegel_same_distance_returns_same_speed():
    # 20 min for 5 km -> 15 km/h
    assert computers.riegel_equivalent_speed(20, 5, target_dist_km=5) == pytest.approx(
        15.0
    )


def test_riegel_longer_distance_is_slower():
    speed_5k = computers.riegel_equivalent_speed(40, 10, target_dist_km=5)
    speed_half = computers.riegel_equivalent_speed(40, 10, target_dist_km=21.0975)
    assert speed_5k > 15.0 > speed_half
