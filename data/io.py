"""Reading and writing tables. All parquet goes through `write_parquet`."""

from pathlib import Path

import polars as pl

from data import config, schemas


def write_parquet(
    df: pl.DataFrame | pl.LazyFrame,
    path: Path,
    schema: pl.Schema | None = None,
    sort_by: list[str] | None = None,
) -> int:
    """Conform, sort and write a table with zstd compression. Returns the row count.

    Writes to a temporary file first and renames it, so a crash never leaves a
    half-written table behind.
    """
    if schema is not None:
        df = schemas.conform(df, schema)
    if sort_by:
        df = df.sort(sort_by)
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.write_parquet(tmp, compression="zstd", row_group_size=100_000)
    tmp.replace(path)
    return df.height


def scan_records() -> pl.LazyFrame:
    """All staged FIT records as one table (missing fields become null)."""
    files = sorted(config.STAGING_RECORDS_DIR.glob("*.parquet"))
    if not files:
        return pl.LazyFrame(schema=schemas.RECORDS)
    return pl.scan_parquet(files, missing_columns="insert", schema=schemas.RECORDS)


def _read_csv(path: Path, schema: pl.Schema) -> pl.DataFrame:
    if not path.exists():
        return pl.DataFrame(schema=schema)
    # Read everything as text, then parse with the declared types: a typo in a
    # hand-edited file raises instead of silently becoming null.
    raw = pl.read_csv(path, infer_schema=False, comment_prefix="#")
    missing = [c for c in schema.names() if c not in raw.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    exprs = []
    for col, dtype in schema.items():
        c = pl.col(col).str.strip_chars().replace("", None)
        if dtype == pl.Date:
            exprs.append(c.str.to_date("%Y-%m-%d", strict=True).alias(col))
        else:
            exprs.append(c.cast(dtype, strict=True).alias(col))
    return raw.select(exprs)


def read_race_results_csv() -> pl.DataFrame:
    df = _read_csv(config.RACE_RESULTS_CSV, schemas.RACE_RESULTS_CSV)
    bad = df.filter(~pl.col("label").is_in(schemas.RACE_LABELS))
    if bad.height:
        raise ValueError(f"race_results.csv: unknown labels {bad['label'].to_list()}")
    return df


def read_threshold_csv() -> pl.DataFrame:
    return _read_csv(config.THRESHOLD_CSV, schemas.THRESHOLD_CSV).sort("date")


def read_session_log_csv() -> pl.DataFrame:
    df = _read_csv(config.SESSION_LOG_CSV, schemas.SESSION_LOG_CSV)
    bad = df.filter(
        pl.col("outcome").is_not_null()
        & ~pl.col("outcome").is_in(schemas.SESSION_OUTCOMES)
    )
    if bad.height:
        raise ValueError(
            f"session_log.csv: unknown outcomes {bad['outcome'].to_list()}"
        )
    return df


def read_garmin_predictions_csv() -> pl.DataFrame:
    schema = pl.Schema(
        {k: v for k, v in schemas.GARMIN_PREDICTIONS.items() if k != "source"}
    )
    return _read_csv(config.GARMIN_PREDICTIONS_CSV, schema).with_columns(
        source=pl.lit("manual")
    )
