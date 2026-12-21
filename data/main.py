"""Data pipeline: fetch -> stage -> dem -> curate.

    uv run python -m data.main                  # everything (fetch needs .env)
    uv run python -m data.main --skip-fetch     # rebuild from what's on disk
    uv run python -m data.main --only curate    # just rebuild curated/
    uv run python -m data.main --only dem       # download missing elevation tiles
    uv run python -m data.main --backfill 2000-01-01 --max-downloads 200

Without raw/ or staging/ (e.g. a Codespace without Garmin credentials), the
curate step rebuilds everything downstream of the committed curated/streams.parquet.
"""

import argparse
import datetime as dt
import time

import polars as pl

from data import config, io, stage
from data.curate import efforts, labels, metrics, runs, streams, wellness

logger = config.logger


def curate() -> None:
    t0 = time.time()
    logger.info("***Curating...***")
    if config.STAGING_ACTIVITIES.exists():
        activities = pl.read_parquet(config.STAGING_ACTIVITIES)
        running_ids = runs.running_activities(activities)["activity_id"].to_list()
        s = streams.build_streams(io.scan_records(), running_ids)
        streams.write_streams(s)
    else:
        logger.info(
            "No staging/ found: using the committed curated/streams.parquet and runs.parquet"
        )
        activities = None
        s = streams.read_streams()

    s1 = streams.build_streams_1s(s)
    io.write_parquet(s1, config.STREAMS_1S, sort_by=["activity_id", "timestamp"])

    if activities is not None:
        run_table = runs.build_runs(activities, s, s1)
        io.write_parquet(run_table, config.RUNS)
    else:
        run_table = pl.read_parquet(config.RUNS)
        activities = run_table.select(
            "activity_id", "activity_type", "start_time_local", "duration_s", "avg_hr"
        )

    daily_wellness, garmin_preds = wellness.build()
    if daily_wellness.height:
        io.write_parquet(daily_wellness, config.DAILY_WELLNESS)
    io.write_parquet(garmin_preds, config.GARMIN_PREDICTIONS)

    run_metrics, daily_load = metrics.build(
        s1, run_table, activities, io.read_threshold_csv(), resting_hr=daily_wellness
    )
    io.write_parquet(run_metrics, config.RUN_METRICS)
    io.write_parquet(daily_load, config.DAILY_LOAD)
    io.write_parquet(efforts.best_efforts(s1, run_table), config.BEST_EFFORTS)
    io.write_parquet(efforts.steady_segments(s1, run_table), config.STEADY_SEGMENTS)
    io.write_parquet(
        labels.race_results(io.read_race_results_csv(), run_table), config.RACE_RESULTS
    )
    io.read_session_log_csv()  # validate the hand-edited file

    logger.info(
        f"Curated {run_table.filter('usable').height} usable runs of {run_table.height}, "
        f"{s1.height:,} 1 s samples, in {time.time() - t0:.0f}s"
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--skip-fetch",
        action="store_true",
        help="work offline: no Garmin, no elevation tiles",
    )
    p.add_argument(
        "--only", choices=["fetch", "stage", "dem", "curate"], help="run a single step"
    )
    p.add_argument(
        "--backfill",
        type=dt.date.fromisoformat,
        help="re-list activities since this date",
    )
    p.add_argument(
        "--max-downloads",
        type=int,
        help="stop the activity fetch after this many downloads",
    )
    p.add_argument(
        "--no-wellness", action="store_true", help="skip the daily wellness fetch"
    )
    p.add_argument(
        "--no-weather", action="store_true", help="skip the weather fetch for runs"
    )
    p.add_argument(
        "--max-weather",
        type=int,
        help="stop the weather fetch after this many requests",
    )
    args = p.parse_args(argv)

    steps = [args.only] if args.only else ["fetch", "stage", "dem", "curate"]
    if args.skip_fetch:
        steps = [s for s in steps if s not in ("fetch", "dem")]
    if "fetch" in steps:
        from data import fetch

        since = dt.datetime.combine(args.backfill, dt.time()) if args.backfill else None
        fetch.main(
            backfill_since=since,
            wellness=not args.no_wellness,
            max_downloads=args.max_downloads,
            weather=not args.no_weather,
            max_weather=args.max_weather,
        )
    if "stage" in steps:
        stage.main()
    if "dem" in steps:
        from data import dem

        dem.main()
    if "curate" in steps:
        curate()
    logger.info("------------------------------------------------\n")


if __name__ == "__main__":
    main()
