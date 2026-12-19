import datetime as dt

import polars as pl

from data import schemas
from data.curate import streams

T0 = dt.datetime(2025, 1, 1, 7, 0, 0)


def _records(seconds, **cols):
    n = len(seconds)
    base = {
        "activity_id": [1] * n,
        "timestamp": [T0 + dt.timedelta(seconds=s) for s in seconds],
        "distance": [3.0 * s for s in seconds],
        "speed": [3.0] * n,
        "heart_rate": [140.0] * n,
        "cadence": [85.0] * n,
        "altitude": [20.0] * n,
        "lat": [None] * n,
        "lon": [None] * n,
    }
    base.update(cols)
    df = pl.DataFrame(base)
    return df.with_columns(
        [pl.col(c).cast(t) for c, t in schemas.RECORDS.items() if c in df.columns]
    )


def test_clean_records_nulls_bad_speed_and_altitude_and_doubles_cadence():
    rec = _records(
        [0, 1, 2, 3, 4],
        speed=[3.0, 30.0, 3.0, 3.0, 3.0],  # 108 km/h is GPS junk
        altitude=[20.0, 20.0, 1990.0, 60.0, 20.4],  # sustained glitch, then a jump
    )
    out = streams.clean_records(rec.lazy(), [1]).collect()
    assert out["speed"].to_list() == [3.0, None, 3.0, 3.0, 3.0]
    assert out["altitude"].to_list()[:4] == [20.0, 20.0, None, None]
    assert out["cadence"].to_list() == [170.0] * 5


def test_clean_records_keeps_only_running_ids():
    rec = pl.concat(
        [
            _records([0, 1]),
            _records([0, 1]).with_columns(activity_id=pl.lit(2, pl.Int64)),
        ]
    )
    out = streams.clean_records(rec.lazy(), [2]).collect()
    assert out["activity_id"].unique().to_list() == [2]


def test_resample_fills_1s_grid_but_not_across_pauses():
    # 0..10 s, then a 60 s pause, then 70..75 s, sampled every 5 s
    rec = _records([0, 5, 10, 70, 75]).with_columns(
        dem_altitude=pl.lit(None, pl.Float64)
    )
    out = streams.resample_1s(rec.lazy()).collect()
    assert out.height == 11 + 6  # no rows inside the pause
    assert out["segment"].unique().sort().to_list() == [0, 1]
    assert out.filter(pl.col("elapsed_s") == 3)["distance"].item() == 9.0
    assert out["elapsed_s"].max() == 75
