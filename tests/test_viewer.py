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


def test_the_viewer_lists_its_own_routes(served):
    doc = _json(served.get("/api/routes"))
    paths = {r["path"] for r in doc["routes"]}
    assert {"/api/frame", "/api/context", "/api/routes"} <= paths
    assert "cookie" in doc["auth"] and doc["errors"]


def test_every_route_the_server_answers_is_listed():
    """The list cannot drift: a path the server dispatches on but /api/routes
    leaves out fails here."""
    import re
    from pathlib import Path

    import ncvista._base.viewer as page
    from ncvista import agent

    source = Path(page.__file__).read_text()
    answered = set(re.findall(r'url\.path == "(/api/[\w/]+)"', source))
    answered -= {"/api/chat"}                       # the add-on's own
    listed = {r.path for r in agent.ROUTES}
    assert answered <= listed, sorted(answered - listed)
    assert {"/api/export/figure", "/api/export/gif", "/api/export/netcdf"} <= listed


def test_context_is_the_file_in_a_few_lines(served):
    text = served.get("/api/context").read().decode()
    assert "variables" in text and "t  " in text and "/api/routes" in text
    assert len(text) < 4000                         # about a thousand tokens
    facts = _json(served.get("/api/context", format="json"))
    assert facts["time"]["steps"] == 4 and "t" in {v["name"] for v in facts["variables"]}


def test_a_missing_parameter_says_which_and_what_the_route_takes(served):
    with pytest.raises(urllib.error.HTTPError) as err:
        served.get("/api/extreme", var="t", time=0)
    body = json.load(err.value)
    assert err.value.code == 400 and body["param"] == "extent"
    assert body["route"] == "/api/extreme" and "extent" in body["required"]
    with pytest.raises(urllib.error.HTTPError) as err:
        served.get("/api/frames")
    assert err.value.code == 404 and json.load(err.value)["see"] == "/api/routes"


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


def test_the_server_holds_a_view_an_agent_can_change_and_read(served):
    def view(text=""):
        return _json(served.get("/api/view", **({"text": text} if text else {})))

    assert _json(served.get("/api/view", reset=1))["view"] == {}
    got = view("var = t\ntime = 2\nregion = 100,140,-10,10\ncmap = RdBu_r\nreverse = true")
    assert got["view"]["time"] == 2 and got["shown"]["extent"] == [100, 140, -10, 10]
    assert got["shown"]["time"]["label"] and got["shown"]["colour"] == {"reverse": True}
    assert view()["view"] == got["view"]                      # held between requests
    # the numbers behind the picture are the box's own largest value
    top = _json(served.get("/api/extreme", var="t", time=2, level=0,
                           extent="100,140,-10,10", what="max"))
    assert got["range"]["max"] == top["value"]
    assert got["range"]["max_at"] == [top["lon"], top["lat"]]
    # and the URL it gives draws that view
    assert served.get(got["fetch"]["frame"]).read()[:4] == b"\x89PNG"
    assert view("region =\nreverse =")["view"] == {"var": "t", "time": 2, "cmap": "RdBu_r",
                                                   "colour": {}}


def test_a_view_change_that_cannot_be_made_is_refused_and_changes_nothing(served):
    _json(served.get("/api/view", reset=1))
    before = _json(served.get("/api/view", text="level = 0"))["view"]
    for text, says in (("level = 9", "level"), ("time = 99", "99"),
                       ("kind = bogus", "bogus")):
        with pytest.raises(urllib.error.HTTPError) as err:
            served.get("/api/view", text=text)
        assert err.value.code == 400 and says in json.load(err.value)["error"]
    assert _json(served.get("/api/view"))["view"] == before
    _json(served.get("/api/view", reset=1))


def test_routes_take_the_scripts_words(served):
    """region, point and a time label mean in a route what they mean in a
    script, and give the answer the plain parameters give."""
    meta = _json(served.get("/api/meta"))
    label = meta["labels"][2]
    plain = _json(served.get("/api/extreme", var="t", time=2, level=0,
                             extent="100,140,-10,10", what="max"))
    said = _json(served.get("/api/extreme", var="t", time=label, level=0,
                            region="100,140,-10,10", what="max"))
    assert said == plain
    at = _json(served.get("/api/probe", var="t", time=2, level=0, lon=120, lat=10))
    assert _json(served.get("/api/probe", var="t", time=label, level=0,
                            point="120,10")) == at
    with pytest.raises(urllib.error.HTTPError) as err:
        served.get("/api/probe", var="t", time="no such day", point="120,10")
    assert err.value.code == 400 and "no step is labelled" in json.load(err.value)["error"]
    # and a view with no range says why
    _json(served.get("/api/view", reset=1))
    view = _json(served.get("/api/view", text="kind = hist"))
    assert "hist" in view["range"]["unavailable"]
    _json(served.get("/api/view", reset=1))


def test_a_map_exports_as_the_files_own_cells(served, tmp_path):
    """Not pixels: the cells whose centres are in the box, with the file's values."""
    import xarray as xr

    out = tmp_path / "map.nc"
    out.write_bytes(served.get("/api/export/netcdf", var="t", time=2, level=1,
                               extent="100,140,-10,10").read())
    with xr.open_dataset(out) as got, xr.open_dataset(served.viewer.files[0]) as src:
        want = src.t.isel(valid_time=2, pressure_level=1).sel(
            longitude=slice(100, 140), latitude=slice(10, -10))
        have = got["t"]
        assert have.shape == want.shape and have.dims == want.dims
        assert (have.values == want.values).all()
        assert (have.longitude.values == want.longitude.values).all()
        assert have.attrs.get("units") == want.attrs.get("units")
    with pytest.raises(urllib.error.HTTPError) as err:
        served.get("/api/export/netcdf", var="t", extent="100,140,-10,10", kind="hist")
    assert err.value.code == 400


def test_the_numbers_for_a_box_are_xarrays_own_both_ways(served):
    import numpy as np
    import xarray as xr

    got = _json(served.get("/api/data", var="t", time=2, level=1,
                           extent="100,140,-10,10"))
    with xr.open_dataset(served.viewer.files[0]) as src:
        box = src.t.isel(valid_time=2, pressure_level=1).sel(
            longitude=slice(100, 140), latitude=slice(10, -10)).astype("f8")
        w = np.cos(np.deg2rad(box.latitude))
        assert got["cells"] == box.size and got["valid"] == int(box.count())
        assert got["mean"]["unweighted"] == pytest.approx(float(box.mean()))
        assert got["std"]["unweighted"] == pytest.approx(float(box.std()))
        assert got["mean"]["area_weighted"] == pytest.approx(float(box.weighted(w).mean()))
        assert got["std"]["area_weighted"] == pytest.approx(float(box.weighted(w).std()))
        assert got["min"] == float(box.min()) and got["max"] == float(box.max())
    assert got["mean"]["area_weighted"] != got["mean"]["unweighted"]    # so both are given


def test_a_plot_with_no_kind_is_the_variables_first_kind(served):
    for query in ({}, {"kind": "auto"}):
        r = served.get("/api/plot", var="t", time=0, level=0, extent=HOME, **query)
        assert r.read()[:4] == b"\x89PNG" and r.headers["X-Kind"] == "map"


def test_a_view_that_cannot_be_framed_is_still_readable(served):
    """A projection with no centre does not frame a small box: the view holds,
    says so in `fetch`, and can be read and put right -- not an error for good."""
    _json(served.get("/api/view", reset=1))
    got = _json(served.get("/api/view", text="region = 100,110,0,5\nproj = Orthographic\n"
                                              "plon = 280"))          # the far side
    assert got["view"]["proj"] == "Orthographic" and "unavailable" in got["fetch"]
    assert "proj" not in _json(served.get("/api/view", text="proj ="))["view"]
    _json(served.get("/api/view", reset=1))


def test_a_projection_with_no_centre_is_centred_on_the_data_as_the_page_does(served):
    """No plon/plat: the page's own home view, so a small box is framed -- not
    centred on 0,0, where it is off the map. `auto` names a projection too."""
    home = _json(served.get("/api/projview", proj="Orthographic"))
    for name in ("Orthographic", "auto"):
        got = _json(served.get("/api/view", text=f"region = 100,110,0,5\nproj = {name}"))
        assert "frame" in got["fetch"], got["fetch"]
        assert served.get(got["fetch"]["frame"]).read()[:4] == b"\x89PNG"
    bare = served.get("/api/frame", var="t", time=0, level=0, nx=100, ny=100,
                      proj="Orthographic", extent=",".join(str(v) for v in home["extent"]))
    assert bare.read()[:4] == b"\x89PNG"          # the page's own extent, centre implied
    _json(served.get("/api/view", reset=1))


def _png_size(data: bytes) -> tuple[int, int]:
    import struct

    return struct.unpack(">II", data[16:24])


def test_every_image_says_its_size_as_drawn(served):
    """X-Width and X-Height are the PNG's own size -- including when the request
    asked for more or less than the route allows and was brought within it."""
    calls = (("/api/frame", dict(var="t", time=0, level=0, extent=HOME, nx=300, ny=150)),
             ("/api/plot", dict(var="t", time=0, level=0, extent=HOME, kind="contourf",
                                w=50, h=9000)),               # beyond 200-4000 x 150-3000
             ("/api/overlay", dict(extent=HOME, nx=320, ny=160)),
             ("/api/export/figure", dict(var="t", time=0, level=0, extent=HOME)))
    sizes = {}
    for path, query in calls:
        r = served.get(path, **query)
        data = r.read()
        sizes[path] = (int(r.headers["X-Width"]), int(r.headers["X-Height"]))
        assert sizes[path] == _png_size(data), path
    assert sizes["/api/frame"] == (300, 150)
    assert sizes["/api/plot"] == (200, 3000)                   # told, not left to guess


def test_a_frame_covers_its_extent_exactly_north_at_the_top(served):
    """The documented geometry: pixel (px, py) is lon = west + (px+.5)/w*(east-west),
    lat = north - (py+.5)/h*(north-south); checked against the probe."""
    import io

    import numpy as np
    from PIL import Image

    west, east, south, north, w, h = 100.0, 140.0, -10.0, 10.0, 160, 80
    extent = f"{west},{east},{south},{north}"
    r = served.get("/api/frame", var="t", time=1, level=0, extent=extent, nx=w, ny=h,
                   cmap="gray")
    lo, hi = (float(v) for v in r.headers["X-Range"].split(","))
    grey = np.asarray(Image.open(io.BytesIO(r.read())).convert("L"), float)
    rng = np.random.default_rng(0)
    for _ in range(25):
        px, py = int(rng.integers(0, w)), int(rng.integers(0, h))
        lon = west + (px + 0.5) / w * (east - west)
        lat = north - (py + 0.5) / h * (north - south)
        value = _json(served.get("/api/probe", var="t", time=1, level=0, lon=lon, lat=lat))
        want = 255 * np.clip((value["value"] - lo) / (hi - lo), 0, 1)
        assert abs(grey[py, px] - want) < 2.0


def test_the_agent_is_told_where_each_axis_starts_and_how_many_points(served):
    facts = _json(served.get("/api/context", format="json"))["grid"]
    lon, lat = facts["lon"], facts["lat"]
    assert lon["count"] == facts["nx"] and lat["count"] == facts["ny"]
    assert lon["first"] == 0.0 and lon["last"] == 350.0 and lon["step"] == 10.0
    assert lat["first"] == 30.0 and lat["order"] == "decreasing" and lat["step"] < 0
    text = served.get("/api/context").read().decode()
    assert f"{lon['count']} points, index 0 = 0" in text and "decreasing" in text
    # and for the view: how many points it holds, agreeing with what is exported
    box = _json(served.get("/api/view", text="region = 100,140,-10,10"))["grid_in_view"]
    data = _json(served.get("/api/data", var="t", time=0, level=0, extent="100,140,-10,10"))
    assert (box["lat"]["count"], box["lon"]["count"]) == (
        data["shape"]["lat"], data["shape"]["lon"])
    assert box["lon"]["start"] == 100.0 and box["lon"]["end"] == 140.0
    _json(served.get("/api/view", reset=1))


def test_the_view_gives_the_size_of_the_image_its_url_draws(served):
    _json(served.get("/api/view", reset=1))
    for text in ("kind = map", "kind = contourf"):
        got = _json(served.get("/api/view", text=text))
        url = got["fetch"].get("frame") or got["fetch"]["plot"]
        r = served.get(url)
        told = (got["fetch"]["size"]["width"], got["fetch"]["size"]["height"])
        assert told == _png_size(r.read()) == (int(r.headers["X-Width"]),
                                               int(r.headers["X-Height"]))
    _json(served.get("/api/view", reset=1))
