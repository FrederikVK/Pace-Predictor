"""Downloading DEM tiles: tile choice, fallback zooms, resuming. No network."""

import numpy as np
import pytest

from data import dem, elevation

rasterio = pytest.importorskip("rasterio")


def encode(height: np.ndarray) -> bytes:
    """Terrarium-encode a square height grid as lossless WebP."""
    from rasterio.io import MemoryFile

    v = np.round((height + 32768) * 256).astype(np.int64)
    rgb = np.stack([v >> 16, (v >> 8) & 255, v & 255]).astype("uint8")
    h, w = height.shape
    with MemoryFile() as mem:
        with mem.open(
            driver="WEBP", height=h, width=w, count=3, dtype="uint8", LOSSLESS="YES"
        ) as ds:
            ds.write(rgb)
        return mem.read()


def flat(height: float) -> bytes:
    return encode(np.full((dem.TILE_PX, dem.TILE_PX), height))


def test_decode_terrarium_roundtrip():
    height = np.linspace(-5, 170, dem.TILE_PX**2).reshape(dem.TILE_PX, -1)
    np.testing.assert_allclose(
        dem.decode_terrarium(encode(height)), height, atol=1 / 256
    )


def test_cells_for_ignores_missing_positions():
    # Copenhagen city hall square
    cells = dem.cells_for([55.6759, np.nan, 55.6760], [12.5695, 12.0, np.nan])
    assert cells == {(8764, 5128)}


def test_downloaded_cell_is_sampled_at_the_right_place(tmp_path):
    lat, lon = np.array([55.6759]), np.array([12.5695])
    ((x, y),) = dem.cells_for(lat, lon)

    # Each zoom-15 tile has its own height, so a misplaced tile would show
    def fetch(z, tx, ty):
        return flat(10 + (tx - 2 * x) + 2 * (ty - 2 * y))

    assert dem.download_cells({(x, y)}, tmp_path, fetch) == 1
    n = 2**15
    fx = (lon[0] + 180) / 360 * n
    fy = (1 - np.arcsinh(np.tan(np.radians(lat[0]))) / np.pi) / 2 * n
    expected = 10 + (int(fx) - 2 * x) + 2 * (int(fy) - 2 * y)
    assert elevation.sample_dem(lat, lon, tmp_path)[0] == pytest.approx(expected)


def test_falls_back_to_the_matching_part_of_a_coarser_tile():
    x, y = 8765, 5129  # x % 4 == 1, y % 4 == 1 within the zoom-12 tile
    q = dem.TILE_PX // 4
    height = np.zeros((dem.TILE_PX, dem.TILE_PX))
    height[q : 2 * q, q : 2 * q] = 42

    def fetch(z, tx, ty):
        return encode(height) if (z, tx, ty) == (12, x // 4, y // 4) else None

    grid = dem.cell_grid(x, y, fetch)
    assert grid.shape == (q, q)
    assert (grid == 42).all()


def test_failed_cells_are_skipped_and_retried_and_existing_ones_kept(tmp_path):
    def offline(z, x, y):
        raise OSError("no network")

    cells = {(8764, 5128)}
    assert dem.download_cells(cells, tmp_path, offline) == 0
    assert dem.download_cells(cells, tmp_path, lambda z, x, y: flat(3)) == 1
    # On disk now, so nothing is requested
    assert dem.download_cells(cells, tmp_path, offline) == 0
