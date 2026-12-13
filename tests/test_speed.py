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
