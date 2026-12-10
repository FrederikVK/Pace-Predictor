import datetime as dt

import numpy as np
import polars as pl


def _month_ends(start: dt.date, end: dt.date) -> list[dt.date]:
    """Month-ends from start to end (both included), plus `end` if not one."""
    months = (
        pl.date_range(start.replace(day=1), end, "1mo", eager=True)
        .dt.month_end()
        .to_list()
    )
    out = [m for m in months if start <= m <= end]
    if end not in out:
        out.append(end)
    return out


def find_month_end_label_ids(df, start="2024-02-28", end=None, date_col="timestamp"):
    """
    Find the label_id for each month-end run between start and end dates (include end date).

    Returns:
        dict: {label_id: month_end_date}
    """
    end = dt.date.today() if end is None else dt.date.fromisoformat(str(end))
    start = dt.date.fromisoformat(str(start))
    month_end_runs = {}
    for month_end in _month_ends(start, end):
        at = dt.datetime.combine(month_end, dt.time())
        # the run closest in time (first one on ties)
        closest = (pl.col(date_col) - at).abs().arg_min()
        label_id = df.select(pl.col("label_id").get(closest)).item()
        month_end_runs[label_id] = month_end
    return month_end_runs


LABEL_START_OFFSET = dt.timedelta(days=7 * 6 + 1)
MIN_TRAIN_RUNS = 50


def first_cutoff(df, min_runs=MIN_TRAIN_RUNS, date_col="timestamp") -> str:
    """Last day of the first month with at least `min_runs` runs after burn-in.

    Earlier month-ends would leave too few training rows once burn-in runs are
    dropped.
    """
    after = df.filter(~pl.col("burn_in"))[date_col].sort()
    if len(after) < min_runs:
        raise ValueError(f"only {len(after)} runs after burn-in, need {min_runs}")
    first = pl.select(pl.lit(after[min_runs - 1]).dt.month_end().dt.date()).item()
    return str(first)


def add_label_id_to_df(df, start_offset=LABEL_START_OFFSET):
    """label_id 0 for the first ~6 weeks, then 1, 2, ... per run in row order."""
    after = pl.col("timestamp") > pl.col("timestamp").min() + start_offset
    return df.with_columns(
        label_id=pl.when(after).then(after.cast(pl.Int64).cum_sum()).otherwise(0)
    )


def infer_optimal_avg_heart_rate(
    features: pl.DataFrame,
    distance_km: float,
) -> float | None:
    avg_heart_rate = features.filter(
        pl.col("distance_km").is_between(
            distance_km * 0.8, distance_km * 1.2, closed="none"
        )
    )["avg_heart_rate"].max()
    # None when no run of a similar distance exists yet
    return None if avg_heart_rate is None else round(avg_heart_rate, 0)


def infer_CTL(
    features: pl.DataFrame,
) -> float:
    # current CTL
    return features["CTL"][-1]


def infer_Volume(
    features: pl.DataFrame,
) -> float:
    # current Volume
    return features["Volume"][-1]


def infer_FORM(
    features: pl.DataFrame,
    mode: str,
) -> float:
    if mode == "optimal":
        return features["FORM"].max()
    elif mode == "current":
        return features["FORM"][-1]
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'optimal' or 'current'.")


def infer_EF_tl(
    features: pl.DataFrame,
) -> float:
    # current EF_TL
    return features["EF_tl"][-1]


def infer_VI(
    features: pl.DataFrame,
) -> float:
    # Theoretical optimal VI
    return 1.0


def convert_pred_to_float(pred: float | np.ndarray | pl.Series):
    if isinstance(pred, (np.ndarray, pl.Series)):
        return float(pred[0])
    return float(pred)
