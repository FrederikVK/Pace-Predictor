"""Raw -> staging: parse FIT files and metadata JSON (all sports).

- staging/records/<activity_id>.parquet: FIT records, incl. GPS and barometric
  altitude. Parsing is the only expensive step, so it runs once per activity
  (skipped when the parquet is newer than the FIT file) and in parallel.
- staging/records/<activity_id>.json: sensors found in the FIT device_info, and
  the RPE rated on the watch after the activity.
- staging/activities.parquet: one row per activity, rebuilt every run.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

from data import config, io, schemas

logger = config.logger

SEMICIRCLE_TO_DEG = 180 / 2**31
MPH_TO_KMH = 1.609344

# FIT enums (Garmin FIT SDK profile)
LOCAL_WRIST_HR = 10  # local_device_type "whr": the watch's optical sensor
BLE_HEART_RATE = 1  # ble_device_type "heart_rate"
ANTPLUS_HEART_RATE = 120  # antplus_device_type "heart_rate"
# Session field "workout_rpe": RPE x 10 (10-100). Newer than fitparse's profile,
# so it is read by field number.
SESSION_WORKOUT_RPE = 193


def classify_hr_source(devices: list[dict], has_hr: bool) -> tuple[str, str]:
    """HR source from FIT device_info entries: (hr_source, sensor description).

    External (ANT+/Bluetooth) heart-rate sensors win over the watch's wrist
    sensor: when both are listed, the watch records the external one.
    """
    external, wrist = set(), False
    for d in devices:
        source = d.get("source_type")
        dtype = d.get("device_type")
        if source == "antplus" and dtype in ("heart_rate", ANTPLUS_HEART_RATE):
            external.add("antplus:heart_rate")
        elif source in ("bluetooth_low_energy", "bluetooth") and dtype in (
            "heart_rate",
            BLE_HEART_RATE,
        ):
            external.add(f"{source}:heart_rate")
        elif source == "local" and dtype in ("whr", LOCAL_WRIST_HR):
            wrist = True
    if not has_hr:
        return "none", ""
    if external:
        return "external", ",".join(sorted(external))
    if wrist:
        return "wrist", "local:wrist_hr"
    return "unknown", ""


def session_rpe(sessions) -> int | None:
    """RPE (1-10) from the first FIT session message, None when not rated."""
    for m in sessions:
        for f in m.fields:
            if f.def_num == SESSION_WORKOUT_RPE:
                raw = f.raw_value
                return (
                    round(raw / 10)
                    if isinstance(raw, int) and 10 <= raw <= 100
                    else None
                )
        return None
    return None


def parse_fit(
    fit_path: Path, activity_id: int
) -> tuple[pl.DataFrame, list[dict], int | None]:
    """FIT records as a RECORDS table, the device_info entries and the RPE."""
    from fitparse import FitFile

    fit = FitFile(str(fit_path))
    devices = [{f.name: f.value for f in m} for m in fit.get_messages("device_info")]
    rpe = session_rpe(fit.get_messages("session"))
    rows = []
    for m in fit.get_messages("record"):
        r = {f.name: f.value for f in m}
        lat, lon = r.get("position_lat"), r.get("position_long")
        cadence = r.get("cadence")
        if cadence is not None and r.get("fractional_cadence") is not None:
            cadence = cadence + r["fractional_cadence"]
        rows.append(
            {
                "timestamp": r.get("timestamp"),
                "distance": r.get("distance"),
                "speed": r.get("enhanced_speed", r.get("speed")),
                "heart_rate": r.get("heart_rate"),
                "cadence": cadence,  # FIT units: strides/min running, rpm cycling
                "altitude": r.get("enhanced_altitude", r.get("altitude")),
                "lat": lat * SEMICIRCLE_TO_DEG if lat is not None else None,
                "lon": lon * SEMICIRCLE_TO_DEG if lon is not None else None,
            }
        )
    schema = {k: v for k, v in schemas.RECORDS.items() if k != "activity_id"}
    df = (
        pl.DataFrame(rows, schema=schema, orient="row")
        if rows
        else pl.DataFrame(schema=schema)
    )
    df = df.with_columns(activity_id=pl.lit(activity_id, pl.Int64)).filter(
        pl.col("timestamp").is_not_null()
    )
    return schemas.conform(df, schemas.RECORDS), devices, rpe


def _stage_one(activity_dir: str) -> str | None:
    """Parse one activity's FIT (in a worker process). Returns an error or None."""
    d = Path(activity_dir)
    activity_id = int(d.name)
    fits = sorted(d.glob("*.fit"))
    if not fits:
        return f"{activity_id}: no FIT file"
    out = config.STAGING_RECORDS_DIR / f"{activity_id}.parquet"
    try:
        records, devices, rpe = parse_fit(fits[0], activity_id)
        has_hr = records["heart_rate"].is_not_null().any()
        hr_source, sensors = classify_hr_source(devices, bool(has_hr))
        io.write_parquet(records, out, sort_by=["timestamp"])
        out.with_suffix(".json").write_text(
            json.dumps({"hr_source": hr_source, "hr_sensors": sensors, "rpe": rpe})
        )
    except Exception as e:  # noqa: BLE001 - one bad file must not stop the rest
        return f"{activity_id}: {e!r}"
    return None


def _needs_staging(activity_dir: Path) -> bool:
    out = config.STAGING_RECORDS_DIR / f"{activity_dir.name}.parquet"
    fits = list(activity_dir.glob("*.fit"))
    if not fits:
        return False
    sidecar = out.with_suffix(".json")
    if not out.exists() or not sidecar.exists():
        return True
    if "rpe" not in json.loads(sidecar.read_text()):  # staged before RPE was read
        return True
    return out.stat().st_mtime < max(f.stat().st_mtime for f in fits)


def raw_activity_dirs() -> list[Path]:
    if not config.RAW_DIR.exists():
        return []
    return sorted(
        p for p in config.RAW_DIR.iterdir() if p.is_dir() and p.name.isdigit()
    )


def stage_records(workers: int | None = None) -> int:
    todo = [d for d in raw_activity_dirs() if _needs_staging(d)]
    if not todo:
        logger.info("Staging: no new FIT files")
        return 0
    logger.info(f"Staging: parsing {len(todo)} FIT files")
    config.STAGING_RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    errors = []
    if workers == 1 or len(todo) < 4:
        errors = [e for e in map(_stage_one, map(str, todo)) if e]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            errors = [e for e in pool.map(_stage_one, map(str, todo), chunksize=8) if e]
    for e in errors:
        logger.error(f"Staging failed: {e}")
    return len(todo) - len(errors)


def weather_row(weather: dict) -> dict:
    """Weather columns in metric units. Garmin sends Fahrenheit and mph."""

    def celsius(key: str) -> float | None:
        f = weather.get(key)
        return None if f is None else round((f - 32) * 5 / 9, 1)

    wind = weather.get("windSpeed")
    return {
        "temp_c": celsius("temp"),
        "apparent_temp_c": celsius("apparentTemp"),
        "dew_point_c": celsius("dewPoint"),
        "humidity": weather.get("relativeHumidity"),
        "wind_speed_kmh": None if wind is None else round(wind * MPH_TO_KMH, 1),
        "wind_direction_deg": weather.get("windDirection"),
    }


def _metadata_row(meta: dict, hr: dict, weather: dict) -> dict:
    return {
        "activity_id": meta["activityId"],
        "activity_name": meta.get("activityName"),
        "activity_type": (meta.get("activityType") or {}).get("typeKey"),
        "start_time_gmt": meta.get("startTimeGMT"),
        "start_time_local": meta.get("startTimeLocal"),
        "distance_m": meta.get("distance"),
        "duration_s": meta.get("duration"),
        "avg_speed": meta.get("averageSpeed"),
        "max_speed": meta.get("maxSpeed"),
        "avg_hr": meta.get("averageHR"),
        "max_hr": meta.get("maxHR"),
        "elevation_gain": meta.get("elevationGain"),
        "elevation_loss": meta.get("elevationLoss"),
        "hr_source": hr.get("hr_source", "unknown"),
        "hr_sensors": hr.get("hr_sensors", ""),
        "rpe": hr.get("rpe"),
        **weather_row(weather),
        "source": "raw",
    }


def _parse_times(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.col("start_time_gmt", "start_time_local").str.to_datetime(
            config.DATE_FORMAT, strict=False
        )
    )


def build_activities() -> pl.DataFrame:
    """activities.parquet from raw metadata JSON."""
    rows = []
    for d in raw_activity_dirs():
        metas = list(d.glob("*_metadata.json"))
        if not metas:
            continue
        meta = json.loads(metas[0].read_text(encoding="utf-8"))
        hr_file = config.STAGING_RECORDS_DIR / f"{d.name}.json"
        hr = json.loads(hr_file.read_text()) if hr_file.exists() else {}
        weather_file = d / f"{d.name}_weather.json"
        weather = json.loads(weather_file.read_text()) if weather_file.exists() else {}
        rows.append(_metadata_row(meta, hr, weather))
    string_schema = {
        k: (pl.String if v == schemas.DT else v) for k, v in schemas.ACTIVITIES.items()
    }
    activities = schemas.conform(
        _parse_times(pl.DataFrame(rows, schema=string_schema))
        if rows
        else pl.DataFrame(schema=schemas.ACTIVITIES),
        schemas.ACTIVITIES,
    )
    io.write_parquet(
        activities,
        config.STAGING_ACTIVITIES,
        schemas.ACTIVITIES,
        sort_by=["start_time_gmt"],
    )
    logger.info(f"Staging: {activities.height} activities from raw FIT files")
    return activities


def main() -> None:
    logger.info("***Staging raw data...***")
    stage_records()
    build_activities()
