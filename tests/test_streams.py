import datetime as dt

import numpy as np
import polars as pl
import pytest

from data import schemas
from data.curate import runs, streams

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


def test_missing_gps_gives_null_not_nan_dem_altitude(monkeypatch):
    monkeypatch.setattr(streams.elevation, "has_dem", lambda: True)
    monkeypatch.setattr(
        streams.elevation,
        "sample_dem",
        lambda lat, lon: np.where(np.isfinite(lat.astype(float)), 12.0, np.nan),
    )
    df = pl.DataFrame(
        {
            "activity_id": [1] * 4,
            "distance": [0.0, 3.0, 6.0, 9.0],
            "altitude": [20.0] * 4,
            "lat": [55.0, None, 55.0, 55.0],
            "lon": [12.0, None, 12.0, 12.0],
        }
    )
    out = streams.add_dem_altitude(df)["dem_altitude"]
    assert out.to_list() == [12.0, None, 12.0, 12.0]


def test_dem_elevation_gain_counts_climbs_and_is_null_without_dem():
    n = 200
    hill = [10.0 + 20 * min(i, n - i) / (n / 2) for i in range(n)]
    ts = [dt.datetime(2026, 1, 1) + dt.timedelta(seconds=i) for i in range(n)]
    df = pl.concat(
        pl.DataFrame(
            {
                "activity_id": [i] * n,
                "timestamp": ts,
                "distance": [3.0 * k for k in range(n)],
                "dem_altitude": pl.Series(alt, dtype=pl.Float64),
            }
        )
        for i, alt in ((1, hill), (2, [None] * n))
    )
    gain = runs.dem_elevation_gain(df)["dem_elevation_gain"]
    assert gain[0] == pytest.approx(20, abs=2)
    assert gain[1] is None


def test_dem_altitude_is_kept_out_of_the_public_streams_file(tmp_path, monkeypatch):
    monkeypatch.setattr(streams.config, "STREAMS", tmp_path / "streams.parquet")
    monkeypatch.setattr(streams.config, "STREAMS_DEM", tmp_path / "dem.parquet")
    df = schemas.conform(
        _records(range(3)).with_columns(dem_altitude=pl.Series([1.0, None, 3.0])),
        schemas.STREAMS,
    )
    streams.write_streams(df)
    assert "dem_altitude" not in pl.read_parquet_schema(tmp_path / "streams.parquet")
    assert streams.read_streams().equals(df)
    (tmp_path / "dem.parquet").unlink()
    assert streams.read_streams()["dem_altitude"].is_null().all()
