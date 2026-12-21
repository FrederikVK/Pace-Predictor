"""Paths, credentials and constants for the data pipeline."""

import os
from pathlib import Path

from dotenv import load_dotenv

from utils import log_utils

load_dotenv(override=True)

# Logging
LOG_FILE = "logs/data.log"
logger = log_utils.get_logger(
    name="data_logger",
    logfile=LOG_FILE,
)

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# --- Layout (see plans/data-prep-polars.md) ---------------------------------
DB_DIR = Path("data/local_db")

RAW_DIR = DB_DIR / "raw"  # <activity_id>/ FIT + metadata JSON. Private
RAW_WELLNESS_DIR = RAW_DIR / "wellness"  # <endpoint>/<date>.json. Private

MANUAL_DIR = DB_DIR / "manual"  # hand-edited CSVs
RACE_RESULTS_CSV = MANUAL_DIR / "race_results.csv"
THRESHOLD_CSV = MANUAL_DIR / "threshold.csv"
SESSION_LOG_CSV = MANUAL_DIR / "session_log.csv"
GARMIN_PREDICTIONS_CSV = MANUAL_DIR / "garmin_predictions.csv"

STAGING_DIR = DB_DIR / "staging"  # parsed raw, all sports. Rebuildable
STAGING_ACTIVITIES = STAGING_DIR / "activities.parquet"
STAGING_RECORDS_DIR = STAGING_DIR / "records"  # <activity_id>.parquet
STAGING_WELLNESS_DIR = STAGING_DIR / "wellness"  # <endpoint>.parquet. Private

DEM_DIR = DB_DIR / "dem"  # elevation model GeoTIFFs. Local only

CURATED_DIR = DB_DIR / "curated"  # what models and the app read
RUNS = CURATED_DIR / "runs.parquet"
STREAMS = CURATED_DIR / "streams.parquet"  # original resolution, no GPS
# Exact terrain heights could be matched to a map to find the routes. Private
STREAMS_DEM = CURATED_DIR / "streams_dem.parquet"
STREAMS_1S = CURATED_DIR / "streams_1s.parquet"  # local only (large)
RUN_METRICS = CURATED_DIR / "run_metrics.parquet"
DAILY_LOAD = CURATED_DIR / "daily_load.parquet"
BEST_EFFORTS = CURATED_DIR / "best_efforts.parquet"
STEADY_SEGMENTS = CURATED_DIR / "steady_segments.parquet"
RACE_RESULTS = CURATED_DIR / "race_results.parquet"
DAILY_WELLNESS = CURATED_DIR / "daily_wellness.parquet"  # private
GARMIN_PREDICTIONS = CURATED_DIR / "garmin_predictions.parquet"

STATE_DIR = DB_DIR / "meta"
LAST_FETCH_FILE = STATE_DIR / "last_fetch.txt"
WELLNESS_FETCH_FILE = STATE_DIR / "wellness_fetch.json"


# --- Garmin ------------------------------------------------------------------
GARMIN_EMAIL = os.getenv("GARMIN_EMAIL")
GARMIN_PASSWORD = os.getenv("GARMIN_PASSWORD")
# Login tokens are reused between runs so Garmin isn't asked for a password
# login every time (it rate-limits by IP). Kept outside the repository.
GARMIN_TOKENSTORE = os.getenv(
    "GARMINTOKENS", str(Path("~/.garminconnect").expanduser())
)
REQUEST_PAUSE_S = 2.0  # pause between Garmin API requests
WELLNESS_START_DATE = "2023-12-01"
WELLNESS_REFETCH_DAYS = 3  # Garmin fills in sleep/HRV after the watch syncs

WEATHER_RETRY_DAYS = 3  # ask again for runs this recent when Garmin has no weather yet

# --- Activities ----------------------------------------------------------------
RUNNING_TYPES = ["running", "track_running"]

# --- Personal (physiological) defaults ----------------------------------------
# Threshold speed over time lives in manual/threshold.csv; this is only the
# fallback when that file is missing.
FTP = 15 / 3.6  # threshold speed, m/s
LTHR = 163  # lactate-threshold HR (bpm), estimate between 10k and half-marathon avg HR
# Wrist HR was switched off outside runs for long periods (most of Nov 2024 to
# May 2026). Garmin then reports a resting HR of 115-140 bpm taken from the runs.
# A day's HR-based wellness values count only when resting HR is in range and
# close to the day's lowest HR.
RESTING_HR_VALID_BPM = (30, 80)
RESTING_HR_MAX_ABOVE_MIN_BPM = 15
RESTING_HR_7D_MIN_DAYS = 3  # valid days needed for the 7-day average
RESTING_HR = 50  # fallback resting HR (bpm) for hrTSS when wellness data is missing

# --- Stream processing ---------------------------------------------------------
SEGMENT_GAP_S = 30  # a time gap longer than this splits an activity into segments
MAX_RUN_SPEED_KMH = 25.0  # samples faster than this are treated as GPS errors
SMOOTH_WINDOW = "30s"
BEST_EFFORT_DURATIONS_S = [60, 180, 360, 720, 1200, 2400, 3600]
STEADY_SEGMENT_S = 180
STEADY_SKIP_FIRST_S = 8 * 60  # HR lags at the start of a run
STEADY_MAX_SPEED_CV = 0.06

# --- Sessions ------------------------------------------------------------------
# Runs less than this apart (end of one to start of the next) are one session,
# e.g. warm-up, intervals and cool-down saved as separate activities.
SESSION_GAP_S = 30 * 60
# A run is a main part of its session if its IF is within SESSION_MAIN_IF_GAP of
# the reference: the most intense run with rTSS >= SESSION_MAIN_SHARE of the
# session's highest. Short hard reps count as main; warm-ups/cool-downs run
# ~0.1-0.2 IF below the main part.
SESSION_MAIN_SHARE = 0.5
SESSION_MAIN_IF_GAP = 0.10
