"""Elevation from a local digital elevation model (DEM), and grade.

The watch's barometric altitude wanders 2-5 m over tens of seconds, so grade is
computed from a DEM looked up at each GPS position. Look-ups are local: GPS
tracks are never sent to an online service.

DEM files are GeoTIFFs in data/local_db/dem/ (any CRS), downloaded by data/dem.py.
Without coverage the functions return NaN and grade-adjustment is skipped.
"""

from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from data import config

# --- DEM sampling --------------------------------------------------------------


@cache
def _tiles(dem_dir: str) -> tuple:
    import rasterio

    tiles = []
    for path in sorted(Path(dem_dir).glob("*.tif")):
        with rasterio.open(path) as ds:
            tiles.append((str(path), ds.crs, tuple(ds.bounds)))
    return tuple(tiles)


def clear_tile_cache() -> None:
    """Forget the list of DEM files (call after adding files)."""
    _tiles.cache_clear()


def has_dem(dem_dir: Path = config.DEM_DIR) -> bool:
    return dem_dir.exists() and bool(_tiles(str(dem_dir)))


def sample_dem(
    lat: np.ndarray, lon: np.ndarray, dem_dir: Path = config.DEM_DIR
) -> np.ndarray:
    """DEM elevation at each (lat, lon) in degrees, bilinear. NaN outside coverage."""
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window

    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    out = np.full(lat.shape, np.nan)
    valid = np.isfinite(lat) & np.isfinite(lon)
    if not valid.any() or not dem_dir.exists():
        return out
    points = np.flatnonzero(valid)
    projected = {}  # positions in each CRS: projecting is slow, tiles share a CRS
    for path, crs, (left, bottom, right, top) in _tiles(str(dem_dir)):
        key = crs.to_string()
        if key not in projected:
            x, y = transform(
                "EPSG:4326", crs, lon[points].tolist(), lat[points].tolist()
            )
            projected[key] = np.asarray(x), np.asarray(y)
        px, py = projected[key]
        inside = (px >= left) & (px <= right) & (py >= bottom) & (py <= top)
        inside &= np.isnan(out[points])
        if not inside.any():
            continue
        xs, ys = px[inside], py[inside]
        with rasterio.open(path) as ds:
            inv = ~ds.transform
            # fractional pixel coordinates relative to pixel centres
            cols, rows = inv * (xs, ys)
            cols, rows = np.asarray(cols) - 0.5, np.asarray(rows) - 0.5
            c0 = max(int(np.floor(cols.min())), 0)
            r0 = max(int(np.floor(rows.min())), 0)
            c1 = min(int(np.floor(cols.max())) + 2, ds.width)
            r1 = min(int(np.floor(rows.max())) + 2, ds.height)
            grid = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(float)
            if ds.nodata is not None:
                grid[grid == ds.nodata] = np.nan
        values = _bilinear(grid, cols - c0, rows - r0)
        out[points[inside]] = values
    return out


def _bilinear(grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = grid.shape
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.clip(np.floor(x).astype(int), 0, max(w - 2, 0))
    y0 = np.clip(np.floor(y).astype(int), 0, max(h - 2, 0))
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    top = grid[y0, x0] * (1 - fx) + grid[y0, x1] * fx
    bottom = grid[y1, x0] * (1 - fx) + grid[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


# --- Profiles over distance ----------------------------------------------------


def _monotonic(distance: np.ndarray) -> np.ndarray:
    d = np.asarray(distance, float)
    return np.maximum.accumulate(np.where(np.isfinite(d), d, -np.inf)).clip(min=0)


def smooth_by_distance(
    distance: np.ndarray, altitude: np.ndarray, window_m: float = 40
) -> np.ndarray:
    """Centred moving average of altitude over `window_m` metres of distance."""
    d = _monotonic(distance)
    a = np.asarray(altitude, float)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return np.full_like(a, np.nan)
    a_filled = np.interp(d, d[ok], a[ok])
    csum = np.concatenate([[0.0], np.cumsum(a_filled)])
    lo = np.searchsorted(d, d - window_m / 2, side="left")
    hi = np.searchsorted(d, d + window_m / 2, side="right")
    return (csum[hi] - csum[lo]) / np.maximum(hi - lo, 1)


def grade_by_distance(
    distance: np.ndarray,
    altitude: np.ndarray,
    window_m: float = 40,
    max_abs: float = 0.3,
) -> np.ndarray:
    """Grade (rise/run) over a centred `window_m` window, clipped to +-max_abs."""
    d = _monotonic(distance)
    a = np.asarray(altitude, float)
    ok = np.isfinite(a)
    if ok.sum() < 2 or d[-1] - d[0] < window_m:
        return np.full_like(a, np.nan)
    up = np.interp(np.minimum(d + window_m / 2, d[-1]), d[ok], a[ok])
    down = np.interp(np.maximum(d - window_m / 2, d[0]), d[ok], a[ok])
    run = np.minimum(d + window_m / 2, d[-1]) - np.maximum(d - window_m / 2, d[0])
    g = np.where(run > window_m / 4, (up - down) / np.maximum(run, 1e-9), np.nan)
    return np.clip(g, -max_abs, max_abs)


def _rolling_median_by_distance(
    d: np.ndarray, a: np.ndarray, window_m: float
) -> np.ndarray:
    # Distance in whole mm, as the rolling window needs an integer index
    half = round(window_m * 1000 / 2)
    return (
        pl.DataFrame({"d": np.round(d * 1000).astype(np.int64), "a": a})
        .with_columns(pl.col("a").fill_nan(None))
        .set_sorted("d")
        .rolling("d", period=f"{2 * half}i", offset=f"-{half}i", closed="both")
        .agg(pl.col("a").median())["a"]
        .cast(pl.Float64)
        .to_numpy()
    )


def repair_artifacts(
    distance: np.ndarray,
    dem: np.ndarray,
    baro: np.ndarray | None = None,
    max_len_m: float = 50,
    min_dev_m: float = 3,
    baro_level_m: float = 1,
) -> np.ndarray:
    """Interpolate across short DEM dips/bumps the runner didn't experience.

    A terrain model removes bridges (false dip) and GPS drift near embankments
    adds false bumps. A stretch shorter than `max_len_m` that deviates more than
    `min_dev_m` from the surrounding level is repaired, but only where the
    (smoothed) barometric altitude stays level, if it is given.
    """
    d = _monotonic(distance)
    dem = np.asarray(dem, float).copy()
    if np.isfinite(dem).sum() < 3:
        return dem
    baseline = _rolling_median_by_distance(d, dem, 4 * max_len_m)
    suspect = np.abs(dem - baseline) > min_dev_m
    if baro is not None:
        b = np.asarray(baro, float)
        b_base = _rolling_median_by_distance(d, b, 4 * max_len_m)
        suspect &= ~(np.abs(b - b_base) > baro_level_m)  # baro level (or missing)
    # keep only short runs of suspect points
    repair = np.zeros_like(suspect)
    i, n = 0, len(suspect)
    while i < n:
        if suspect[i]:
            j = i
            while j + 1 < n and suspect[j + 1]:
                j += 1
            if d[j] - d[i] <= max_len_m:
                repair[i : j + 1] = True
            i = j + 1
        else:
            i += 1
    keep = ~repair & np.isfinite(dem)
    if repair.any() and keep.sum() >= 2:
        dem[repair] = np.interp(d[repair], d[keep], dem[keep])
    return dem


def hysteresis_gain(altitude: np.ndarray, threshold_m: float = 2.0) -> float:
    """Total climb, counting a rise only once it exceeds `threshold_m`."""
    a = np.asarray(altitude, float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return float("nan")
    ref, gain = a[0], 0.0
    for x in a[1:]:
        if x - ref >= threshold_m:
            gain += x - ref
            ref = x
        elif ref - x >= threshold_m:
            ref = x
    return gain


def minetti_gap_factor(grade: np.ndarray) -> np.ndarray:
    """Energy cost of running at `grade` relative to flat (Minetti et al. 2002).

    Multiply speed by this to get grade-adjusted (flat-equivalent) speed.
    Valid for grades of about -0.45..0.45; NaN grade gives 1.0 (no adjustment).
    """
    i = np.clip(np.nan_to_num(np.asarray(grade, float), nan=0.0), -0.45, 0.45)
    cost = 155.4 * i**5 - 30.4 * i**4 - 43.3 * i**3 + 46.3 * i**2 + 19.5 * i + 3.6
    return cost / 3.6
