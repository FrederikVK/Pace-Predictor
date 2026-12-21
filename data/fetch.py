"""Fetch from Garmin Connect into data/local_db/raw/ (activities and daily wellness).

Garmin rate-limits by IP, so every request is throttled, logins reuse saved
tokens, work already on disk is skipped (a stopped run resumes where it left
off), and errors back off and then stop instead of hammering the API.
"""

import datetime as dt
import json
import random
import re
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

from data import config

logger = config.logger


class FetchStopped(RuntimeError):
    """Raised when Garmin keeps failing; state up to that point is saved."""


def _pause(seconds: float = config.REQUEST_PAUSE_S) -> None:
    time.sleep(seconds + random.random())


def with_backoff(
    fn: Callable, *args, attempts: int = 4, base_wait_s: float = 60, sleep=time.sleep
):
    """Call fn; on error wait base_wait_s * 2**k and retry, then raise FetchStopped."""
    for k in range(attempts):
        try:
            return fn(*args)
        except Exception as e:  # noqa: BLE001 - the client raises many error types
            if k == attempts - 1:
                raise FetchStopped(f"giving up after {attempts} attempts: {e!r}") from e
            wait = base_wait_s * 2**k
            logger.warning(f"Garmin request failed ({e!r}); retrying in {wait:.0f}s")
            sleep(wait)


def login():
    """Log in, reusing saved tokens. Returns a garminconnect.Garmin client."""
    from garminconnect import Garmin

    client = Garmin(config.GARMIN_EMAIL, config.GARMIN_PASSWORD)
    client.login(tokenstore=config.GARMIN_TOKENSTORE)
    return client


# --- Activities ----------------------------------------------------------------


def read_last_fetch() -> dt.datetime:
    if not config.LAST_FETCH_FILE.exists():
        return dt.datetime(2000, 1, 1)
    return dt.datetime.strptime(
        config.LAST_FETCH_FILE.read_text().strip(), config.DATE_FORMAT
    )


def write_last_fetch(ts: dt.datetime) -> None:
    config.LAST_FETCH_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.LAST_FETCH_FILE.write_text(ts.strftime(config.DATE_FORMAT) + "\n")


def _activity_dir(activity_id) -> Path:
    return config.RAW_DIR / str(activity_id)


def is_downloaded(activity_id) -> bool:
    d = _activity_dir(activity_id)
    return d.is_dir() and any(d.glob("*_metadata.json")) and any(d.glob("*.fit"))


def download_activity(client, activity: dict) -> None:
    """Download the original file (zip with the FIT), extract it, save metadata."""
    activity_id = activity["activityId"]
    data = client.download_activity(
        activity_id, dl_fmt=client.ActivityDownloadFormat.ORIGINAL
    )
    d = _activity_dir(activity_id)
    d.mkdir(parents=True, exist_ok=True)
    zip_path = d / f"{activity_id}_original.zip"
    zip_path.write_bytes(data)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(d)
    # metadata last: its presence marks the download as complete
    (d / f"{activity_id}_metadata.json").write_text(json.dumps(activity, indent=2))


def list_activities_since(
    client, since: dt.datetime, page_size: int = 100
) -> list[dict]:
    """All activities started after `since`, oldest first."""
    found, start = [], 0
    while True:
        _pause()
        batch = with_backoff(client.get_activities, start, page_size)
        if not batch:
            break
        new = [
            a
            for a in batch
            if dt.datetime.strptime(a["startTimeGMT"], config.DATE_FORMAT) > since
        ]
        found.extend(new)
        if len(new) < len(batch):
            break  # reached activities older than `since`
        start += page_size
    return sorted(found, key=lambda a: a["startTimeGMT"])


def fetch_activities(
    client, since: dt.datetime | None = None, max_downloads: int | None = None
) -> int:
    """Download new activities. `since` overrides last_fetch.txt (for a backfill).

    last_fetch.txt only moves forward, and only past activities that are on disk,
    so a stopped run never skips anything.
    """
    last = read_last_fetch()
    since = since or last
    logger.info(f"Listing activities since {since:%Y-%m-%d %H:%M}")
    activities = list_activities_since(client, since)
    logger.info(f"{len(activities)} activities to check")
    downloaded = 0
    for a in activities:
        if max_downloads is not None and downloaded >= max_downloads:
            logger.info(f"Stopping after {max_downloads} downloads (max_downloads)")
            break
        if not is_downloaded(a["activityId"]):
            _pause()
            with_backoff(download_activity, client, a)
            downloaded += 1
            if downloaded % 25 == 0:
                logger.info(f"Downloaded {downloaded} activities")
        started = dt.datetime.strptime(a["startTimeGMT"], config.DATE_FORMAT)
        if started > last:
            write_last_fetch(started)
            last = started
    logger.info(
        f"Downloaded {downloaded} new activities; last fetch is now {last:%Y-%m-%d %H:%M}"
    )
    return downloaded


# --- Weather -------------------------------------------------------------------
# Garmin attaches the hourly observation from a nearby weather station to each
# activity. It isn't in the FIT file or the metadata, so it costs one request per run.


def weather_path(activity_id) -> Path:
    return _activity_dir(activity_id) / f"{activity_id}_weather.json"


def get_weather(client, activity_id) -> dict:
    """The activity's weather, {} when Garmin has none (a 404 is not worth retrying)."""
    try:
        return client.get_activity_weather(str(activity_id)) or {}
    except Exception as e:
        if re.search(r"error \(?404\b", str(e), re.IGNORECASE):
            return {}
        raise


def weather_todo() -> list[tuple[int, dt.datetime]]:
    """Downloaded runs without a weather file, newest first: (activity_id, start)."""
    todo = []
    for path in config.RAW_DIR.glob("[0-9]*/*_metadata.json"):
        activity_id = int(path.parent.name)
        if weather_path(activity_id).exists():
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        if (meta.get("activityType") or {}).get("typeKey") in config.RUNNING_TYPES:
            start = dt.datetime.strptime(meta["startTimeGMT"], config.DATE_FORMAT)
            todo.append((activity_id, start))
    return sorted(todo, key=lambda t: t[1], reverse=True)


def fetch_weather(
    client, max_requests: int | None = None, now: dt.datetime | None = None
) -> int:
    """Fetch weather into raw/<activity_id>/<activity_id>_weather.json. Resumable.

    An empty answer is saved too, so it isn't asked for again, except for recent
    runs, where the weather may still arrive.
    """
    now = now or dt.datetime.now(dt.UTC).replace(tzinfo=None)
    todo = weather_todo()
    logger.info(f"Weather: {len(todo)} runs without weather")
    done = 0
    for activity_id, start in todo[:max_requests]:
        _pause()
        weather = with_backoff(get_weather, client, activity_id)
        done += 1
        if weather or now - start > dt.timedelta(days=config.WEATHER_RETRY_DAYS):
            weather_path(activity_id).write_text(json.dumps(weather, indent=2))
        if done % 100 == 0:
            logger.info(f"Weather: {done} requests")
    logger.info(f"Weather: made {done} requests")
    return done


# --- Wellness ------------------------------------------------------------------
# One call per day: get_stats has resting HR, body battery, sleep duration,
# stress and steps. The Forerunner 255 gives no HRV, sleep score or training
# readiness (empty responses), so those endpoints aren't fetched. VO2max changes
# slowly and is sampled weekly. Race predictions come as a daily list per range.

DAILY_ENDPOINTS: dict[str, Callable] = {
    "stats": lambda c, d: c.get_stats(d),
}
WEEKLY_ENDPOINTS: dict[str, Callable] = {
    "max_metrics": lambda c, d: c.get_max_metrics(d),
}
RACE_PREDICTION_CHUNK_DAYS = 31


def _wellness_path(endpoint: str, name: str) -> Path:
    return config.RAW_WELLNESS_DIR / endpoint / f"{name}.json"


def read_wellness_state() -> dict[str, str]:
    if config.WELLNESS_FETCH_FILE.exists():
        return json.loads(config.WELLNESS_FETCH_FILE.read_text())
    return {}


def write_wellness_state(state: dict[str, str]) -> None:
    config.WELLNESS_FETCH_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.WELLNESS_FETCH_FILE.write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n"
    )


def _save(endpoint: str, name: str, data) -> None:
    path = _wellness_path(endpoint, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _days(start: dt.date, end: dt.date):
    d = start
    while d <= end:
        yield d
        d += dt.timedelta(days=1)


def wellness_plan(
    state: dict[str, str], today: dt.date
) -> list[tuple[str, str, Callable]]:
    """Requests still needed: (endpoint, file name, call(client)).

    Each endpoint resumes from its last completed date minus WELLNESS_REFETCH_DAYS,
    because Garmin fills in sleep and HRV after the watch syncs.
    """
    first = dt.date.fromisoformat(config.WELLNESS_START_DATE)
    todo = []

    def resume_from(endpoint: str) -> dt.date:
        if endpoint not in state:
            return first
        return max(
            first,
            dt.date.fromisoformat(state[endpoint])
            - dt.timedelta(days=config.WELLNESS_REFETCH_DAYS),
        )

    for endpoint, fn in DAILY_ENDPOINTS.items():
        for d in _days(resume_from(endpoint), today):
            iso = d.isoformat()
            todo.append((endpoint, iso, lambda c, fn=fn, iso=iso: fn(c, iso)))
    for endpoint, fn in WEEKLY_ENDPOINTS.items():
        for d in _days(resume_from(endpoint), today):
            if (d - first).days % 7 == 0 or d == today:
                iso = d.isoformat()
                todo.append((endpoint, iso, lambda c, fn=fn, iso=iso: fn(c, iso)))
    start = resume_from("race_predictions")
    while start <= today:
        end = min(today, start + dt.timedelta(days=RACE_PREDICTION_CHUNK_DAYS - 1))
        a, b = start.isoformat(), end.isoformat()
        todo.append(
            (
                "race_predictions",
                a,
                lambda c, a=a, b=b: c.get_race_predictions(a, b, "daily"),
            )
        )
        start = end + dt.timedelta(days=1)
    return todo


def fetch_wellness(
    client, today: dt.date | None = None, max_requests: int | None = None
) -> int:
    """Fetch daily wellness into raw/wellness/<endpoint>/<date>.json. Resumable."""
    today = today or dt.date.today()
    state = read_wellness_state()
    todo = wellness_plan(state, today)
    logger.info(f"Wellness: {len(todo)} requests to make")
    done = 0
    for endpoint, name, call in todo:
        if max_requests is not None and done >= max_requests:
            logger.info(
                f"Stopping after {max_requests} wellness requests (max_requests)"
            )
            break
        _pause()
        data = with_backoff(call, client)
        _save(endpoint, name, data)
        # dates are processed in order per endpoint, so this is a safe resume point
        state[endpoint] = max(state.get(endpoint, name), name)
        write_wellness_state(state)
        done += 1
        if done % 100 == 0:
            logger.info(f"Wellness: {done}/{len(todo)} requests")
    logger.info(f"Wellness: made {done} requests")
    return done


def main(
    backfill_since: dt.datetime | None = None,
    wellness: bool = True,
    max_downloads: int | None = None,
    weather: bool = True,
    max_weather: int | None = None,
) -> None:
    if not (config.GARMIN_EMAIL and config.GARMIN_PASSWORD):
        logger.warning("Skipping Garmin fetch: no credentials in .env")
        return
    logger.info("***Fetching from Garmin Connect...***")
    client = login()
    try:
        fetch_activities(client, since=backfill_since, max_downloads=max_downloads)
        if wellness:
            fetch_wellness(client)
        if weather:
            fetch_weather(client, max_requests=max_weather)
    except FetchStopped as e:
        logger.error(f"Garmin fetch stopped early, progress saved: {e}")
