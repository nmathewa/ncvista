"""6. Scripting and MetPy: derived fields give xarray's numbers."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from grids import era5_like
from ncvista import GenericViewer

HOME = (0.0, 360.0, -30.0, 30.0)


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    path = era5_like(tmp_path_factory.mktemp("script") / "era5.nc", n_times=8, freq="3h")
    gv = GenericViewer(path)
    yield gv, xr.open_dataset(path)
    gv.close()


def _whole(gv, expr, time=0, level=0):
    return gv._cropped(expr, time, level, HOME).sortby("latitude").values


def test_an_expression_is_xarrays(case):
    gv, ds = case
    want = (ds.t.isel(valid_time=1, pressure_level=0).astype("f8") - 273.15)
    np.testing.assert_allclose(_whole(gv, "t - 273.15", 1), want.sortby("latitude").values,
                               equal_nan=True)


def test_a_mean_over_time_at_one_hour_is_xarrays(case):
    gv, ds = case
    at6 = ds.sel(valid_time=ds.valid_time.dt.hour == 6).isel(pressure_level=0)
    want = np.hypot(at6.u.astype("f8"), at6.v.astype("f8")).mean("valid_time")
    np.testing.assert_allclose(_whole(gv, "hypot(u, v).sel(hour=6).mean('time')"),
                               want.sortby("latitude").values, rtol=1e-12)


def test_metpy_wind_speed_is_metpys(case):
    mpcalc = pytest.importorskip("metpy.calc")
    from metpy.units import units

    gv, ds = case
    u = ds.u.isel(valid_time=0, pressure_level=0).sortby("latitude").values
    v = ds.v.isel(valid_time=0, pressure_level=0).sortby("latitude").values
    want = mpcalc.wind_speed(u * units("m/s"), v * units("m/s")).magnitude
    np.testing.assert_allclose(_whole(gv, "mpcalc.wind_speed(u, v)"), want, rtol=1e-6)


def test_a_script_refuses_what_it_cannot_do(case):
    from ncvista._base import script

    gv, _ = case
    with pytest.raises(script.ScriptError):
        script.read("var = t.sel(hour=25).mean('time')", gv.describe())
