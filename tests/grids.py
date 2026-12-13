"""Small netCDF files for the tests, written the way real ones are."""

from __future__ import annotations

import threading
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import xarray as xr


def era5_like(path, n_times=4, freq="6h", calendar=None):
    """ERA5's layout: north first, longitude 0..360, `valid_time`, a level
    axis, and one missing cell."""
    lat = np.arange(30.0, -30.1, -5.0)
    lon = np.arange(0.0, 360.0, 10.0)
    lev = np.array([1000.0, 850.0, 500.0])
    rng = np.random.default_rng(0)
    shape = (n_times, lev.size, lat.size, lon.size)
    t = (270 + 30 * rng.random(shape)).astype("f4")
    t[:, :, 1, 2] = np.nan
    times = pd.date_range("2012-02-01", periods=n_times, freq=freq)
    ds = xr.Dataset(
        {"t": (("valid_time", "pressure_level", "latitude", "longitude"), t,
               {"units": "K", "long_name": "Temperature"}),
         "u": (("valid_time", "pressure_level", "latitude", "longitude"),
               rng.normal(0, 5, shape).astype("f4"), {"units": "m s-1"}),
         "v": (("valid_time", "pressure_level", "latitude", "longitude"),
               rng.normal(0, 5, shape).astype("f4"), {"units": "m s-1"})},
        coords={"valid_time": times,
                "pressure_level": ("pressure_level", lev, {"units": "hPa"}),
                "latitude": lat, "longitude": lon})
    encoding = {"valid_time": {"calendar": calendar}} if calendar else {}
    ds.to_netcdf(path, encoding=encoding)
    return path


def big(path, n_times=24):
    """A 0.25-degree global grid: what a modern reanalysis file is."""
    lat = np.linspace(90, -90, 721)
    lon = np.arange(0, 360, 0.25)
    data = np.random.default_rng(1).random((n_times, lat.size, lon.size), dtype="f4")
    xr.Dataset({"t2m": (("time", "lat", "lon"), data, {"units": "K"})},
               coords={"time": pd.date_range("2012-01-01", periods=n_times, freq="h"),
                       "lat": lat, "lon": lon}).to_netcdf(path)
    return path


class Served:
    """A viewer behind its HTTP server, on a free port, as an agent reaches it."""

    def __init__(self, viewer, token=None):
        from ncvista._base.viewer import PAGE, _handler, bind

        self.viewer = viewer
        self.server = bind(_handler(viewer, PAGE), 0, token=token)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def get(self, path, **query):
        url = f"{self.base}{path}?{urllib.parse.urlencode(query)}" if query \
            else self.base + path
        return urllib.request.urlopen(url, timeout=60)

    def close(self):
        self.server.shutdown()
        self.viewer.close()
