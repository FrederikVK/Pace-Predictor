# Base Imports
import datetime
import os
import subprocess
import sys

import polars as pl

# Third-party Imports
import streamlit as st

# Local Imports
from data import config
from utils import log_utils


def get_metrics() -> dict[str, int | datetime.date]:
    raw_activities = len(os.listdir(config.RAW_DIR)) if config.RAW_DIR.exists() else 0
    try:
        processed_acitvities = pl.read_parquet(config.STAGING_ACTIVITIES)[
            "activity_id"
        ].n_unique()
    except FileNotFoundError:
        processed_acitvities = 0

    try:
        df = pl.read_parquet(config.RUNS).filter("usable")
        run_activities = df["activity_id"].n_unique()
        first, last = df["start_time_local"].min(), df["start_time_local"].max()
    except FileNotFoundError:
        run_activities, first, last = 0, None, None

    return {
        "raw_activities": raw_activities,
        "processed_activities": processed_acitvities,
        "run_activities": run_activities,
        "first_run": first.date() if first else None,
        "last_run": last.date() if last else None,
    }


# Create two columns
col1, col2, col3 = st.columns([2, 0.01, 1])  # col2 is just a hack

with col1:
    # Initialize session state
    if "pipeline_ran" not in st.session_state:
        st.session_state.pipeline_ran = False
    if "process" not in st.session_state:
        st.session_state.process = None

    if st.button("Run Pipeline"):
        # Run pipeline as subprocess
        # sys.executable: the same (uv) environment that runs Streamlit
        with open(config.LOG_FILE, "a") as log_file:
            process = subprocess.Popen(
                [sys.executable, "-u", "-m", "data.main"],  # -u = unbuffered
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )

        log_utils.stream_log_until_done(process=process, log_file=config.LOG_FILE)

with col2:
    pass


with col3:
    st.markdown("### Data Summary")

    metrics = get_metrics()
    st.write(f"**Number of raw activities:** {metrics['raw_activities']}")
    st.write(f"**Number of staged activities:** {metrics['processed_activities']}")
    st.write(f"**Number of run activities:** {metrics['run_activities']}")
    st.write(f"**First run date:** {metrics['first_run']}")
    st.write(f"**Last run date:** {metrics['last_run']}")
