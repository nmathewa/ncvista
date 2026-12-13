"""6. netCDF support: what the viewer reads is what is in the file."""

from __future__ import annotations

import netCDF4
import numpy as np
import pytest

from grids import era5_like
from ncvista import GenericViewer


def test_a_value_is_the_files_value(tmp_path):
    """ERA5's layout (north first, 0..360 longitude) read at a cell."""
    path = era5_like(tmp_path / "era5.nc")
    gv = GenericViewer(path)
    try:
        got = gv.probe(120.0, 10.0, "t", 2, 1)
    finally:
        gv.close()
    with netCDF4.Dataset(path) as nc:
        lat, lon = list(nc["latitude"][:]), list(nc["longitude"][:])
        want = float(nc["t"][2, 1, lat.index(10.0), lon.index(120.0)])
    assert got["value"] == pytest.approx(want)


def test_a_missing_value_stays_missing(tmp_path):
    gv = GenericViewer(era5_like(tmp_path / "era5.nc"))
    try:
        assert np.isnan(gv.probe(20.0, 25.0, "t", 0, 0)["value"])
    finally:
        gv.close()


def test_several_files_are_one_time_axis(tmp_path):
    a = era5_like(tmp_path / "a.nc")
    b = tmp_path / "b.nc"
    import xarray as xr
    with xr.open_dataset(a) as ds:
        ds.assign_coords(valid_time=ds.valid_time + np.timedelta64(1, "D")).to_netcdf(b)
    gv = GenericViewer([str(a), str(b)])
    try:
        assert gv.steps == 8
    finally:
        gv.close()


def test_a_noleap_calendar_is_read(tmp_path):
    gv = GenericViewer(era5_like(tmp_path / "noleap.nc", calendar="noleap"))
    try:
        assert gv.labels[0].startswith("2012-02-01")
    finally:
        gv.close()


def test_a_zarr_store_opens(tmp_path):
    pytest.importorskip("zarr")
    import xarray as xr
    with xr.open_dataset(era5_like(tmp_path / "era5.nc")) as ds:
        ds.to_zarr(tmp_path / "era5.zarr")
    gv = GenericViewer(tmp_path / "era5.zarr")
    try:
        assert gv.steps == 4 and "t" in gv.ds
    finally:
        gv.close()


def test_a_rotated_pole_grid_is_refused_not_drawn_in_the_wrong_place(tmp_path):
    import xarray as xr

    path = tmp_path / "rotated.nc"
    rlat, rlon = np.arange(-10.0, 10.1, 2.0), np.arange(-15.0, 15.1, 2.0)
    xr.Dataset(
        {"pr": (("rlat", "rlon"), np.ones((rlat.size, rlon.size)),
                {"grid_mapping": "rotated_pole"}),
         "rotated_pole": ((), 0, {"grid_mapping_name": "rotated_latitude_longitude",
                                  "grid_north_pole_latitude": 39.25,
                                  "grid_north_pole_longitude": -162.0})},
        coords={"rlat": ("rlat", rlat, {"standard_name": "grid_latitude",
                                        "units": "degrees"}),
                "rlon": ("rlon", rlon, {"standard_name": "grid_longitude",
                                        "units": "degrees"})}).to_netcdf(path)
    gv = GenericViewer(path)
    try:
        assert gv.needs_setup and "rotated-pole" in gv.setup_problem
        with pytest.raises(ValueError, match="rotated-pole"):
            gv.configure({"y": "rlat", "x": "rlon"})
    finally:
        gv.close()
