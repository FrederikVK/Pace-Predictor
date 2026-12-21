"""Declared schema per table. `conform` enforces one before a table is written."""

import polars as pl

DT = pl.Datetime("us")  # all timestamps are naive UTC unless named *_local

ACTIVITIES = pl.Schema(
    {
        "activity_id": pl.Int64,
        "activity_name": pl.String,
        "activity_type": pl.String,
        "start_time_gmt": DT,
        "start_time_local": DT,
        "distance_m": pl.Float64,
        "duration_s": pl.Float64,
        "avg_speed": pl.Float64,  # m/s
        "max_speed": pl.Float64,
        "avg_hr": pl.Float64,
        "max_hr": pl.Float64,
        "elevation_gain": pl.Float64,
        "elevation_loss": pl.Float64,
        "hr_source": pl.String,  # external | wrist | none | unknown
        "hr_sensors": pl.String,  # e.g. "bluetooth_low_energy:heart_rate"
        "rpe": pl.Int8,  # 1-10, rated on the watch after the activity
        # Weather station observation nearest the start (runs only); null when missing
        "temp_c": pl.Float64,
        "apparent_temp_c": pl.Float64,  # Garmin's "feels like"
        "dew_point_c": pl.Float64,
        "humidity": pl.Float64,  # relative, %
        "wind_speed_kmh": pl.Float64,
        "wind_direction_deg": pl.Float64,  # where the wind comes from
        "source": pl.String,  # raw
    }
)

# FIT records, one file per activity. Only these fields are kept; FIT files carry
# more (e.g. Garmin-internal unknown_* fields), which stay in raw/.
RECORDS = pl.Schema(
    {
        "activity_id": pl.Int64,
        "timestamp": DT,
        "distance": pl.Float64,  # m, cumulative
        "speed": pl.Float64,  # m/s (enhanced_speed when present)
        "heart_rate": pl.Float64,
        "cadence": pl.Float64,  # FIT units: strides/min running (x2 = steps/min), rpm cycling
        "altitude": pl.Float64,  # m, barometric (enhanced_altitude when present)
        "lat": pl.Float64,  # degrees
        "lon": pl.Float64,
    }
)

RUNS = pl.Schema(
    {
        "activity_id": pl.Int64,  # no activity_name: Garmin names runs by town
        "activity_type": pl.String,
        "start_time_gmt": DT,
        "start_time_local": DT,
        "date": pl.Date,  # local date of the run
        "distance_km": pl.Float64,
        "duration_s": pl.Float64,
        "avg_speed_kmh": pl.Float64,
        "max_speed_kmh": pl.Float64,
        "avg_hr": pl.Float64,
        "max_hr": pl.Float64,
        "elevation_gain": pl.Float64,  # Garmin's summary value
        "elevation_loss": pl.Float64,
        "dem_elevation_gain": pl.Float64,  # climb from dem_altitude; null without DEM
        "hr_source": pl.String,
        "rpe": pl.Int8,  # 1-10, rated on the watch after the run
        # Weather station observation nearest the start (runs only); null when missing
        "temp_c": pl.Float64,
        "apparent_temp_c": pl.Float64,  # Garmin's "feels like"
        "dew_point_c": pl.Float64,
        "humidity": pl.Float64,  # relative, %
        "wind_speed_kmh": pl.Float64,
        "wind_direction_deg": pl.Float64,  # where the wind comes from
        "hr_cadence_lock": pl.Float64,  # share of running samples with |HR - cadence| <= 2
        "hr_missing_share": pl.Float64,
        "gps_spike_share": pl.Float64,
        "best_60s_kmh": pl.Float64,
        "is_running": pl.Boolean,
        "implausible_speed": pl.Boolean,
        "hr_missing": pl.Boolean,
        "hr_dropout": pl.Boolean,
        "session_id": pl.Int64,  # activity_id of the session's first run
        "session_part": pl.Int32,  # 1, 2, ... within the session
        "usable": pl.Boolean,
        "source": pl.String,
    }
)

# Running records at original resolution: committed to git, so no GPS positions.
STREAMS = pl.Schema(
    {
        "activity_id": pl.Int64,
        "timestamp": DT,
        "distance": pl.Float64,
        "speed": pl.Float64,
        "heart_rate": pl.Float64,
        "cadence": pl.Float64,
        "altitude": pl.Float64,
        "dem_altitude": pl.Float64,
    }
)

STREAMS_1S = pl.Schema(
    {
        "activity_id": pl.Int64,
        "segment": pl.UInt32,
        "timestamp": DT,
        "elapsed_s": pl.Int64,  # seconds since the activity's first sample
        "distance": pl.Float64,
        "speed": pl.Float64,  # raw, interpolated to 1 s
        "speed_30s": pl.Float64,  # 30 s rolling mean
        "heart_rate": pl.Float64,
        "heart_rate_30s": pl.Float64,
        "cadence": pl.Float64,
        "altitude": pl.Float64,
        "dem_altitude": pl.Float64,
        "grade": pl.Float64,  # from dem_altitude; null without DEM coverage
        "gap_factor": pl.Float64,  # Minetti energy-cost ratio; 1.0 when grade is null
    }
)

RUN_METRICS = pl.Schema(
    {
        "activity_id": pl.Int64,
        "timestamp": DT,  # start of the run (UTC)
        "date": pl.Date,
        "duration_seconds": pl.Int64,  # moving time on the 1 s grid
        "distance": pl.Float64,  # m, raw cumulative distance
        "distance_km": pl.Float64,
        "avg_speed": pl.Float64,  # m/s
        "avg_speed_km_pr_hour": pl.Float64,
        "avg_heart_rate": pl.Float64,
        "normalized_speed": pl.Float64,  # m/s, grade-adjusted where DEM exists
        "threshold_speed": pl.Float64,  # m/s, in effect on the run's date
        "IF": pl.Float64,
        "rTSS": pl.Float64,
        "EF": pl.Float64,
        "VI": pl.Float64,
        "hr_source": pl.String,
        "rpe": pl.Int8,
        "grade_adjusted": pl.Boolean,
        "session_id": pl.Int64,
        "role": pl.String,  # main | warmup | cooldown | recovery (within session)
        "load_today_before": pl.Float64,  # rTSS of earlier runs the same day
        # Training history as of the morning of the run (previous day's values)
        "CTL": pl.Float64,
        "ATL": pl.Float64,
        "FORM": pl.Float64,
        "Volume": pl.Float64,
        "EF_tl": pl.Float64,
        "CTL_all": pl.Float64,  # including hrTSS from other sports
        "ATL_all": pl.Float64,
        "burn_in": pl.Boolean,  # within the first 90 days: load history incomplete
    }
)

DAILY_LOAD = pl.Schema(
    {
        "date": pl.Date,
        "run_rtss": pl.Float64,
        "other_hrtss": pl.Float64,
        "run_km": pl.Float64,
        "CTL": pl.Float64,  # end of day, runs only
        "ATL": pl.Float64,
        "FORM": pl.Float64,  # CTL - ATL of the previous day (TrainingPeaks TSB)
        "CTL_all": pl.Float64,  # end of day, runs + other sports
        "ATL_all": pl.Float64,
        "FORM_all": pl.Float64,
        "Volume": pl.Float64,  # km/day over the last 31 days
        "EF_tl": pl.Float64,  # EWM of EF over run days, carried forward
        "burn_in": pl.Boolean,  # first 90 days: load history still incomplete
    }
)

BEST_EFFORTS = pl.Schema(
    {
        "activity_id": pl.Int64,
        "date": pl.Date,
        "duration_s": pl.Int64,
        "speed_kmh": pl.Float64,
        "heart_rate": pl.Float64,  # mean HR over the same window
        "start_offset_s": pl.Int64,
        "grade": pl.Float64,
        "hr_source": pl.String,
    }
)

STEADY_SEGMENTS = pl.Schema(
    {
        "activity_id": pl.Int64,
        "date": pl.Date,
        "start_offset_s": pl.Int64,
        "duration_s": pl.Int64,
        "speed_kmh": pl.Float64,
        "heart_rate": pl.Float64,
        "speed_cv": pl.Float64,
        "grade": pl.Float64,
        "hr_source": pl.String,
    }
)

RACE_RESULTS_CSV = pl.Schema(
    {
        "activity_id": pl.Int64,
        "label": pl.String,  # exact | lower_bound | exclude
        "race_distance_km": pl.Float64,
        "note": pl.String,
    }
)
RACE_LABELS = ("exact", "lower_bound", "exclude")

RACE_RESULTS = pl.Schema(
    {
        "activity_id": pl.Int64,
        "date": pl.Date,
        "label": pl.String,
        "race_distance_km": pl.Float64,
        "note": pl.String,
        "distance_km": pl.Float64,  # as recorded by the watch
        "duration_s": pl.Float64,
        "avg_speed_kmh": pl.Float64,
        "avg_hr": pl.Float64,
        "race_time_s": pl.Float64,  # pace scaled to the race distance
        "hr_source": pl.String,
    }
)

THRESHOLD_CSV = pl.Schema(
    {"date": pl.Date, "threshold_kmh": pl.Float64, "note": pl.String}
)

SESSION_LOG_CSV = pl.Schema(
    {
        "date": pl.Date,
        "activity_id": pl.Int64,
        "session": pl.String,  # prescribed session, e.g. "3x10min @ 15.8 km/h"
        "outcome": pl.String,  # held | at_limit | failed
        "hr_sensor": pl.String,  # external | wrist
        "note": pl.String,
    }
)
SESSION_OUTCOMES = ("held", "at_limit", "failed")

GARMIN_PREDICTIONS = pl.Schema(
    {
        "date": pl.Date,
        "time_5k_s": pl.Float64,
        "time_10k_s": pl.Float64,
        "time_half_s": pl.Float64,
        "time_full_s": pl.Float64,
        "source": pl.String,  # api | manual
    }
)

DAILY_WELLNESS = pl.Schema(
    {
        "date": pl.Date,  # the morning these values are known
        # Garmin's daily resting HR covers the whole day (incl. after a run), so
        # only the previous day's value is known on the morning of a run.
        "resting_hr_prev_day": pl.Float64,
        "resting_hr_7d_prev_day": pl.Float64,  # mean of valid days in the 7 days to the previous day
        "body_battery_wake": pl.Float64,  # at wake-up this morning
        "body_battery_lowest_prev_day": pl.Float64,
        "sleep_s": pl.Float64,  # night ending this morning
        "stress_avg_prev_day": pl.Float64,
        "steps_prev_day": pl.Float64,
        "vo2max": pl.Float64,  # Garmin's estimate: benchmark only, not a model input
    }
)


def conform(df: pl.DataFrame | pl.LazyFrame, schema: pl.Schema):
    """Select the schema's columns in order and cast to its dtypes.

    Raises if a column is missing, so a renamed or dropped column fails loudly
    instead of silently producing a table without it.
    """
    present = (
        df.collect_schema().names() if isinstance(df, pl.LazyFrame) else df.columns
    )
    missing = [c for c in schema.names() if c not in present]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return df.select([pl.col(c).cast(t) for c, t in schema.items()])
