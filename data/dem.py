"""Download the elevation model (DEM) covering the runs, for data/elevation.py.

Source: Mapterhorn (https://mapterhorn.com), open terrain tiles. In Denmark they
are made from DHM/Terræn, the national laser-scanned terrain model
(Klimadatastyrelsen, CC BY 4.0). Elsewhere: the best open national model, or
Copernicus GLO-30 (30 m) where there is none. No account is needed.

Only tile numbers are requested, in blocks of about 1.4 x 1.4 km (in Denmark);
GPS tracks never leave this machine. Blocks already on disk are not re-downloaded.
"""

import time
import urllib.error
import urllib.request
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from data import config, elevation, io
from data.curate import runs

logger = config.logger

TILE_URL = "https://tiles.mapterhorn.com/{z}/{x}/{y}.webp"
TILE_PX = 512
CELL_ZOOM = 14  # one GeoTIFF per tile at this zoom
MAX_ZOOM = 15  # 1.3 m pixels in Denmark; GPS error is 3-5 m
MIN_ZOOM = 12  # tiles exist worldwide up to this zoom
DOWNLOAD_THREADS = 4
MERCATOR_HALF = 20037508.342789244  # m, half the width of the EPSG:3857 world

Fetch = Callable[[int, int, int], bytes | None]


def fetch_tile(z: int, x: int, y: int, attempts: int = 3) -> bytes | None:
    """The tile as WebP bytes, or None where there is no tile at this zoom."""
    request = urllib.request.Request(
        TILE_URL.format(z=z, x=x, y=y), headers={"User-Agent": "dem-download/1.0"}
    )
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == attempts - 1 or (e.code < 500 and e.code != 429):
                raise
        except OSError:  # connection problems, timeouts
            if attempt == attempts - 1:
                raise
        time.sleep(2 * 2**attempt)
    return None


def decode_terrarium(webp: bytes) -> np.ndarray:
    """Elevation in metres from a Terrarium-encoded RGB tile."""
    from rasterio.io import MemoryFile

    with MemoryFile(webp) as mem, mem.open() as ds:
        r, g, b = ds.read([1, 2, 3]).astype("float32")
    return r * 256 + g + b / 256 - 32768


def cells_for(lat: np.ndarray, lon: np.ndarray) -> set[tuple[int, int]]:
    """The (x, y) CELL_ZOOM tiles containing the given positions (degrees)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) < 85)
    n = 2**CELL_ZOOM
    x = np.floor((lon[ok] + 180) / 360 * n).astype(int)
    y = np.floor((1 - np.arcsinh(np.tan(np.radians(lat[ok]))) / np.pi) / 2 * n)
    return set(zip(x.tolist(), y.astype(int).tolist(), strict=True))


def cell_grid(x: int, y: int, fetch: Fetch = fetch_tile) -> np.ndarray | None:
    """Elevation of one cell at the highest zoom that covers all of it."""
    for zoom in range(MAX_ZOOM, MIN_ZOOM - 1, -1):
        if zoom >= CELL_ZOOM:
            k = 2 ** (zoom - CELL_ZOOM)  # the cell is k x k tiles
            rows = []
            for j in range(k):
                tiles = []
                for i in range(k):
                    tile = fetch(zoom, x * k + i, y * k + j)
                    if tile is None:
                        break
                    tiles.append(decode_terrarium(tile))
                if len(tiles) < k:
                    break
                rows.append(np.hstack(tiles))
            if len(rows) == k:
                return np.vstack(rows)
        else:
            k = 2 ** (CELL_ZOOM - zoom)  # the cell is 1/k of the tile's width
            tile = fetch(zoom, x // k, y // k)
            if tile is not None:
                px = TILE_PX // k
                r, c = (y % k) * px, (x % k) * px
                return decode_terrarium(tile)[r : r + px, c : c + px]
    return None


def cell_path(x: int, y: int, dem_dir: Path) -> Path:
    return dem_dir / f"mapterhorn_{CELL_ZOOM}_{x}_{y}.tif"


def write_cell(x: int, y: int, grid: np.ndarray, dem_dir: Path) -> None:
    import rasterio
    from rasterio.transform import from_bounds

    size = 2 * MERCATOR_HALF / 2**CELL_ZOOM
    left, top = x * size - MERCATOR_HALF, MERCATOR_HALF - y * size
    h, w = grid.shape
    path = cell_path(x, y, dem_dir)
    # Written under another name first: an interrupted run leaves no broken tile
    tmp = path.with_suffix(".tmp")
    with rasterio.open(
        tmp,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float32",
        crs="EPSG:3857",
        transform=from_bounds(left, top - size, left + size, top, w, h),
        compress="deflate",
        predictor=3,
    ) as ds:
        ds.write(grid.astype("float32"), 1)
    tmp.replace(path)


def download_cells(
    cells: set[tuple[int, int]],
    dem_dir: Path = config.DEM_DIR,
    fetch: Fetch = fetch_tile,
) -> int:
    """Download the cells not yet on disk. Returns the number written.

    A cell that fails is logged and skipped; the next run tries it again.
    """
    todo = sorted(c for c in cells if not cell_path(*c, dem_dir).exists())
    if not todo:
        return 0
    dem_dir.mkdir(parents=True, exist_ok=True)

    def one(cell: tuple[int, int]) -> bool:
        try:
            grid = cell_grid(*cell, fetch=fetch)
        except OSError as e:  # includes URLError and HTTPError
            logger.warning(f"DEM: a tile failed ({type(e).__name__}: {e})")
            return False
        if grid is None:
            return False
        write_cell(*cell, grid, dem_dir)
        return True

    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        written = sum(pool.map(one, todo))
    elevation.clear_tile_cache()
    return written


def main() -> None:
    """Download the DEM for every staged run."""
    from rasterio.errors import NotGeoreferencedWarning

    # WebP tiles carry no position; write_cell adds it
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
    if not config.STAGING_ACTIVITIES.exists():
        logger.info("DEM: no staging/ found, nothing to download")
        return
    activities = pl.read_parquet(config.STAGING_ACTIVITIES)
    ids = runs.running_activities(activities)["activity_id"].to_list()
    positions = (
        io.scan_records()
        .filter(pl.col("activity_id").is_in(ids))
        .select("lat", "lon")
        .drop_nulls()
        .collect()
    )
    cells = cells_for(positions["lat"].to_numpy(), positions["lon"].to_numpy())
    written = download_cells(cells)
    have = sum(cell_path(*c, config.DEM_DIR).exists() for c in cells)
    logger.info(f"DEM: {written} new tiles, {have} of {len(cells)} needed on disk")
