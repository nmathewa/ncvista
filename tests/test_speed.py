"""3. Speed: the reason to use vista over ncview. Budgets are generous, so
they catch a regression of several times, not noise."""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from grids import big
from ncvista import GenericViewer

HOME = (0.0, 360.0, -90.0, 90.0)


@pytest.fixture(scope="module")
def quarter_degree(tmp_path_factory):
    path = big(tmp_path_factory.mktemp("speed") / "global.nc")
    gv = GenericViewer(path)
    yield gv
    gv.close()


def test_import_is_quick():
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-c", "import ncvista"], check=True)
    assert time.perf_counter() - t0 < 5.0


def test_first_frame_of_a_quarter_degree_global_grid(quarter_degree):
    t0 = time.perf_counter()
    png = quarter_degree.frame("t2m", 0, 0, HOME, "viridis", None, None)[0]
    took = time.perf_counter() - t0
    assert png[:4] == b"\x89PNG" and took < 1.0, f"{took:.2f} s"


def test_stepping_through_time_is_fast(quarter_degree):
    quarter_degree.frame("t2m", 1, 0, HOME, "viridis", None, None)
    t0 = time.perf_counter()
    for step in range(2, 8):
        quarter_degree.frame("t2m", step, 0, HOME, "viridis", None, None)
    per = (time.perf_counter() - t0) / 6
    assert per < 0.25, f"{per:.2f} s a frame"


def test_many_files_open_at_once(tmp_path):
    """Steps are counted in the background: a run of many files opens before
    they are all read."""
    from grids import era5_like

    for i in range(60):
        era5_like(tmp_path / f"f{i:03d}.nc", n_times=1)
    t0 = time.perf_counter()
    gv = GenericViewer(tmp_path, background_scan=True)
    took = time.perf_counter() - t0
    gv.close()
    assert took < 2.0, f"{took:.2f} s"


def _layered(opacity):
    import json

    return json.dumps({"figure": {}, "layers": [
        {"kind": "pcolormesh", "var": "t", "visible": True, "opacity": opacity,
         "level": "follow", "options": {}},
        {"kind": "contour", "var": "u", "visible": True, "opacity": 1,
         "level": "follow", "options": {}},
        {"kind": "coastlines", "visible": True, "opacity": 1, "level": "follow",
         "options": {}}]})


def _reads_for_a_layered_view(tmp_path, monkeypatch, opacities):
    """How many times the data is read to draw the layered view at each
    opacity in turn, after the first."""
    from grids import era5_like

    gv = GenericViewer(era5_like(tmp_path / "era5.nc"))
    reads = []
    real = gv._cropped
    monkeypatch.setattr(gv, "_cropped", lambda *a, **k: reads.append(a[0]) or real(*a, **k))
    try:
        gv.plot("t", 0, 0, "layers", list(gv.home), 600, 400, layers=_layered(opacities[0]))
        reads.clear()
        for op in opacities[1:]:
            gv.plot("t", 0, 0, "layers", list(gv.home), 600, 400, layers=_layered(op))
        return reads
    finally:
        gv.close()


def test_drawing_layers_reads_each_layers_data(tmp_path, monkeypatch):
    """Today: every layered view reads every layer again (the counter works)."""
    assert _reads_for_a_layered_view(tmp_path, monkeypatch, [1.0, 1.0])


@pytest.mark.xfail(strict=True, reason="planned: layers drawn as separate cached images "
                                       "combined in the browser, so opacity, visibility "
                                       "and order change without reading or drawing")
def test_changing_a_layers_opacity_reads_no_data(tmp_path, monkeypatch):
    assert _reads_for_a_layered_view(tmp_path, monkeypatch, [1.0, 0.7, 0.4]) == []


def test_a_series_reads_each_step_once_and_lets_frames_in_between(tmp_path, monkeypatch):
    """A long series reads only the steps asked for, the preview's steps are not
    read again, and the lock is let go every few steps: not one hold for the run."""
    import numpy as np
    import pandas as pd
    import xarray as xr

    n = 300                                    # past the preview's 200-step threshold
    data = np.random.default_rng(3).random((n, 9, 12)).astype("f4")
    path = tmp_path / "long.nc"
    xr.Dataset({"t": (("time", "lat", "lon"), data)},
               coords={"time": pd.date_range("2012-01-01", periods=n, freq="h"),
                       "lat": np.linspace(10, -10, 9), "lon": np.linspace(100, 140, 12)}
               ).to_netcdf(path, encoding={"t": {"chunksizes": (1, 9, 12)}})
    gv = GenericViewer(path)
    read: list = []
    real = gv._point_steps
    monkeypatch.setattr(gv, "_point_steps", lambda *a: read.append(list(a[-1])) or real(*a))
    try:
        got = gv.series_at_point(120.0, 0.0, "t", 0, blocking=True)
        i, j = gv._point(120.0, 0.0)
        want = data[:, 8 - i, j]               # latitude runs north to south in the file
        assert np.array_equal(np.array(got["values"], dtype="f4"), want)
        steps = [k for group in read for k in group]
        assert sorted(steps) == list(range(n)), "every step once, none twice"
        assert max(len(group) for group in read) <= 16, "the lock is let go every block"
    finally:
        gv.close()


def test_a_frame_with_no_size_has_the_extents_shape_and_a_picture_worth_of_pixels(
        tmp_path, monkeypatch):
    """No window to size it by (an agent, curl): the frame is the shape of its
    extent -- it covers the extent exactly, so another shape would squash it --
    at the grid's resolution, 512 to FRAME_DEFAULT_PX pixels on the longer side."""
    import struct

    import ncvista.viewer as viewer_module

    def size(png):
        return struct.unpack(">II", png[16:24])           # width, height from IHDR

    gv = GenericViewer(big(tmp_path / "global.nc", n_times=2))
    try:
        assert (gv.nx, gv.ny) == (1440, 721)
        assert size(gv.frame("t2m", 0, 0, HOME, "viridis", None, None)[0]) == (1440, 720)
        box = (100, 140, -5, 5)
        wide, high = size(gv.frame("t2m", 0, 0, box, "viridis", None, None)[0])
        assert abs(wide / high - 4.0) < 0.02 and 512 <= wide <= 2048     # 4 degrees to 1
        thin = (100, 101, -10, 10)
        across, down = size(gv.frame("t2m", 0, 0, thin, "viridis", None, None)[0])
        assert across >= 16 and down >= 512 and abs(across / down - 0.05) < 0.01
        monkeypatch.setattr(viewer_module, "FRAME_DEFAULT_PX", 700)      # the cap holds
        assert size(gv.frame("t2m", 0, 0, HOME, "viridis", None, None)[0])[0] == 700
        asked = gv.frame("t2m", 0, 0, HOME, "viridis", None, None, 500, 250)[0]
        assert size(asked) == (500, 250)                   # a size asked for is as asked
        assert gv.frame_size(nx=800, extent=(100, 140, -5, 5)) == (800, 200)   # one given
    finally:
        gv.close()


def test_the_page_sizes_its_frames_by_the_window_not_the_grid():
    from ncvista._base.viewer import PAGE

    assert "function frameSize()" in PAGE and "nx:fnx, ny:fny" in PAGE
    assert "const [nx, ny]=frameSize();" in PAGE          # the animation's frames too
