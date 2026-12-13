"""2 and 5. The viewer, driven over HTTP as the page -- or an LLM agent -- drives
it: every part answers in JSON or an image, and a mistake is a JSON error."""

from __future__ import annotations

import json
import urllib.error

import pytest

from grids import Served, era5_like
from ncvista import GenericViewer

HOME = "0,360,-30,30"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    s = Served(GenericViewer(era5_like(tmp_path_factory.mktemp("view") / "era5.nc")))
    yield s
    s.close()


def _json(r):
    return json.load(r)


def test_meta_describes_the_file_for_whoever_asks(served):
    meta = _json(served.get("/api/meta"))
    names = {v["name"] for v in meta["variables"]}
    assert {"t", "u", "v"} <= names
    assert meta["steps"] == 4 and len(meta["labels"]) == 4
    assert "map" in str(meta["kind_labels"])


def test_a_frame_is_an_image(served):
    r = served.get("/api/frame", var="t", time=0, level=0, extent=HOME, nx=300, ny=150)
    assert r.read()[:4] == b"\x89PNG"


def test_a_click_answers_with_the_value(served):
    out = _json(served.get("/api/probe", lon=120, lat=10, var="t", time=1, level=0))
    assert isinstance(out["value"], float)


def test_a_missing_value_is_null_not_nan(served):
    out = _json(served.get("/api/probe", lon=20, lat=25, var="t", time=0, level=0))
    assert out["value"] is None


def test_where_is_the_largest_value(served):
    out = _json(served.get("/api/extreme", var="t", time=0, level=0, extent=HOME,
                           what="max"))
    assert {"value", "lon", "lat"} <= set(out)


def test_a_script_sets_the_view(served):
    text = "var = hypot(u, v)\nlevel = 1\ncmap = magma"
    out = _json(served.get("/api/script", text=text))
    assert out["var"] == "hypot(u, v)" and out["level"] == 1 and out["cmap"] == "magma"


def test_a_bad_script_is_a_json_error_naming_the_problem(served):
    with pytest.raises(urllib.error.HTTPError) as err:
        served.get("/api/script", text="var = nope")
    assert err.value.code == 400 and "nope" in json.load(err.value)["error"]


def test_the_token_keeps_others_out(tmp_path):
    s = Served(GenericViewer(era5_like(tmp_path / "era5.nc")), token="secret")
    try:
        with pytest.raises(urllib.error.HTTPError) as err:
            s.get("/api/meta")
        assert err.value.code == 403
        assert s.get("/api/meta", token="secret").status == 200
    finally:
        s.close()


@pytest.mark.xfail(strict=True, reason="planned: a list of every route and its "
                                       "parameters, for an agent to read first")
def test_the_viewer_lists_its_own_routes(served):
    routes = _json(served.get("/api/routes"))
    assert "/api/frame" in routes


def test_a_box_with_no_data_is_refused_not_answered(served):
    """An agent trusts the number it gets: a box off the grid, or reversed,
    is an error, not the value at the grid's edge."""
    for extent, says in (("0,10,40,50", "no data in the box"),
                         ("120,100,-10,10", "is not a box")):
        with pytest.raises(urllib.error.HTTPError) as err:
            served.get("/api/extreme", var="t", time=0, level=0, extent=extent)
        assert err.value.code == 400 and says in json.load(err.value)["error"]


def test_the_largest_value_in_a_box_is_from_inside_the_box(served):
    """The crop is padded by a cell for drawing; the answer is not."""
    import xarray as xr

    out = json.load(served.get("/api/extreme", var="t", time=0, level=0,
                               extent="100,140,-10,10", what="max"))
    with xr.open_dataset(served.viewer.files[0]) as ds:
        box = ds.t.isel(valid_time=0, pressure_level=0).sel(
            longitude=slice(100, 140), latitude=slice(10, -10))
        assert out["value"] == pytest.approx(float(box.max()))
        assert out["cells"] == int(box.count())


def test_a_level_the_field_does_not_have_is_refused(served):
    with pytest.raises(urllib.error.HTTPError) as err:
        served.get("/api/probe", lon=120, lat=10, var="t", time=0, level=7)
    assert err.value.code == 400 and "level 7" in json.load(err.value)["error"]
