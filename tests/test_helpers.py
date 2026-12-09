import pandas as pd
import pytest

from models.utils import helpers


def _runs(n_burn_in, n_after):
    ts = pd.date_range("2024-01-01", periods=n_burn_in + n_after, freq="D")
    return pd.DataFrame(
        {"timestamp": ts, "burn_in": [True] * n_burn_in + [False] * n_after}
    )


def test_first_cutoff_is_month_end_after_min_runs_past_burn_in():
    # burn-in Jan 1 - Mar 30 (90 days); the 50th later run is on May 18
    assert helpers.first_cutoff(_runs(90, 60), min_runs=50) == "2024-05-31"


def test_first_cutoff_raises_without_enough_runs():
    with pytest.raises(ValueError, match="after burn-in"):
        helpers.first_cutoff(_runs(90, 10), min_runs=50)
