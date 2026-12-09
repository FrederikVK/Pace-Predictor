import numpy as np
import pandas as pd
import pytest

# Importing the model module pulls in mlflow and scikit-learn (~15 s), too slow
# for the pre-commit hook. It's imported inside the fixture so that collecting
# this file stays cheap when slow tests are deselected. Fast again once CTL/ATL
# move to the data layer.
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def FeatureComputer():
    from models.ols_models.model_tp_metrics import FeatureComputer

    return FeatureComputer


def _runs(n_days=30, spike_day=20, spike_rtss=500.0):
    """One run per day, all identical except a huge rTSS on `spike_day`."""
    days = pd.date_range("2025-01-01 07:00", periods=n_days, freq="D")
    rtss = np.full(n_days, 50.0)
    rtss[spike_day] = spike_rtss
    return pd.DataFrame(
        {
            "activity_id": np.arange(n_days),
            "timestamp": days,
            "rTSS": rtss,
            "EF": 0.024,
            "distance_km": 10.0,
            "avg_heart_rate": 140.0,
        }
    )


def test_load_features_use_only_previous_days(FeatureComputer):
    """A run's own load must not leak into its features (the .shift(1))."""
    spike_day = 20
    with_spike = FeatureComputer().fit(None).transform(_runs(), drop_first_n=None)
    without_spike = (
        FeatureComputer().fit(None).transform(_runs(spike_rtss=50.0), drop_first_n=None)
    )

    cols = ["CTL", "FORM", "Volume"]
    # Same features up to and including the spike day itself ...
    pd.testing.assert_frame_equal(
        with_spike.loc[:spike_day, cols], without_spike.loc[:spike_day, cols]
    )
    # ... and the spike shows up from the next day on.
    assert (
        with_spike.loc[spike_day + 1, "CTL"] > without_spike.loc[spike_day + 1, "CTL"]
    )


def test_drop_first_n_drops_warmup_rows(FeatureComputer):
    feat = FeatureComputer().fit(None).transform(_runs(), drop_first_n=5)
    assert len(feat) == 30 - 5
    assert feat[["CTL", "FORM", "Volume"]].notna().all().all()
