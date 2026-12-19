import polars as pl
import pytest

from data import config, io


def test_race_csv_rejects_unknown_label(tmp_path, monkeypatch):
    path = tmp_path / "race_results.csv"
    path.write_text(
        "activity_id,label,race_distance_km,note\n1,exakt,10,typo\n", encoding="utf-8"
    )
    monkeypatch.setattr(config, "RACE_RESULTS_CSV", path)
    with pytest.raises(ValueError, match="unknown labels"):
        io.read_race_results_csv()


def test_csv_typo_in_number_raises_instead_of_null(tmp_path, monkeypatch):
    path = tmp_path / "threshold.csv"
    path.write_text(
        "date,threshold_kmh,note\n2025-01-01,15.2x,oops\n", encoding="utf-8"
    )
    monkeypatch.setattr(config, "THRESHOLD_CSV", path)
    with pytest.raises(pl.exceptions.PolarsError):
        io.read_threshold_csv()


def test_csv_comments_and_blanks(tmp_path, monkeypatch):
    path = tmp_path / "threshold.csv"
    path.write_text(
        "# estimated from Garmin predictions\ndate,threshold_kmh,note\n2025-01-01,15.2,\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "THRESHOLD_CSV", path)
    df = io.read_threshold_csv()
    assert df["threshold_kmh"].item() == 15.2
    assert df["note"].item() is None


def test_write_parquet_conforms_and_sorts(tmp_path):
    schema = pl.Schema({"a": pl.Int64, "b": pl.Float64})
    df = pl.DataFrame({"b": [2, 1], "a": [2, 1], "extra": ["x", "y"]})
    out = tmp_path / "t.parquet"
    io.write_parquet(df, out, schema, sort_by=["a"])
    back = pl.read_parquet(out)
    assert back.schema == schema
    assert back["a"].to_list() == [1, 2]
