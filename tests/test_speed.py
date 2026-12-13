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
