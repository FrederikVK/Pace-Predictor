import numpy as np
import pytest

from data import elevation


def test_minetti_factor_is_one_on_flat_and_higher_uphill():
    f = elevation.minetti_gap_factor(np.array([0.0, 0.05, -0.05, np.nan]))
    assert f[0] == pytest.approx(1.0)
    assert f[1] > 1.0 > f[2]
    assert f[3] == pytest.approx(1.0)


def test_hysteresis_ignores_noise_below_threshold():
    noise = 20 + np.tile([0.0, 1.5], 50)
    assert elevation.hysteresis_gain(noise, threshold_m=2.0) == 0.0
    climb = np.linspace(0, 30, 31)
    assert elevation.hysteresis_gain(climb, threshold_m=2.0) == pytest.approx(30, abs=2)


def test_repair_fills_short_bridge_dip_when_barometer_is_level():
    d = np.arange(0, 500, 5.0)
    dem = np.full(d.shape, 10.0)
    bridge = (d >= 200) & (d <= 230)
    dem[bridge] = 2.0  # the terrain model shows the river, not the bridge
    out = elevation.repair_artifacts(d, dem, baro=np.full(d.shape, 15.0))
    np.testing.assert_allclose(out, 10.0)


def test_repair_keeps_dip_the_barometer_also_saw():
    d = np.arange(0, 500, 5.0)
    dem = np.full(d.shape, 10.0)
    dip = (d >= 200) & (d <= 230)
    dem[dip] = 2.0
    baro = np.full(d.shape, 15.0)
    baro[dip] = 7.0  # a real underpass
    out = elevation.repair_artifacts(d, dem, baro=baro)
    assert out[dip].max() == pytest.approx(2.0)


def test_repair_keeps_long_real_valley():
    d = np.arange(0, 2000, 5.0)
    dem = np.full(d.shape, 10.0)
    dem[(d >= 500) & (d <= 1000)] = 2.0
    out = elevation.repair_artifacts(d, dem)
    np.testing.assert_allclose(out, dem)


def test_sample_dem_bilinear_on_synthetic_geotiff(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    # 0.001 deg pixels, elevation = column index * 10 m (a ramp eastwards)
    grid = np.tile(np.arange(10, dtype="float32") * 10, (10, 1))
    path = tmp_path / "tile.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(10.0, 56.0, 0.001, 0.001),
        nodata=-9999,
    ) as ds:
        ds.write(grid, 1)
    elevation._tiles.cache_clear()
    # centre of column 2 -> 20 m; halfway between columns 2 and 3 -> 25 m
    lat = np.array([55.9955, 55.9955, 50.0])
    lon = np.array([10.0025, 10.0030, 10.0])
    out = elevation.sample_dem(lat, lon, dem_dir=tmp_path)
    assert out[0] == pytest.approx(20.0, abs=1e-3)
    assert out[1] == pytest.approx(25.0, abs=1e-3)
    assert np.isnan(out[2])  # outside coverage
