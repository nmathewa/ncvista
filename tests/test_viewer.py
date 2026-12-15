"""2 and 5. The viewer, driven over HTTP as the page -- or an LLM agent -- drives
it: every part answers in JSON or an image, and a mistake is a JSON error."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse

import pandas as pd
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


def test_the_agent_is_given_the_palettes_by_use(served):
    meta = _json(served.get("/api/meta"))
    assert list(meta["palettes"])[:2] == ["Sequential", "Diverging"]
    assert meta["cmaps"][0] == "viridis" and meta["cmaps"] == [
        n for group in meta["palettes"].values() for n in group]   # best first, by group
    assert set(meta["palette_use"]) == set(meta["palettes"])
    text = served.get("/api/context").read().decode()
    assert "Diverging -- anomalies and differences" in text and "RdBu_r" in text
    facts = _json(served.get("/api/context", format="json"))["palettes"]
    assert facts["Rainbow"]["names"][0] == "turbo" and facts["Stepped"]["use"]
    with pytest.raises(urllib.error.HTTPError) as err:    # a wrong name is a guide
        served.get("/api/frame", var="t", time=0, level=0, extent=HOME, cmap="nope")
    said = json.load(err.value)["error"]
    assert err.value.code == 400 and "Diverging: RdBu_r" in said and "/api/meta" in said


def test_a_layer_is_drawn_alone_where_the_whole_figure_puts_it(served):
    """The page stacks a composite's layers itself: the frame and colorbars on
    one picture, each layer alone on another. Laid over the frame at the box it
    names, they come out as the whole figure."""
    import io

    import numpy as np
    from PIL import Image

    stack = {"figure": {}, "layers": [
        {"kind": "pcolormesh", "var": "t", "visible": True, "opacity": 1,
         "level": "follow", "options": {}},
        {"kind": "coastlines", "visible": True, "opacity": 1, "level": "follow",
         "options": {}},
        {"kind": "gridlines", "visible": True, "opacity": 1, "level": "follow",
         "options": {}}]}
    ask = dict(var="t", time=0, level=0, kind="layers", extent=HOME, w=600, h=400,
               layers=json.dumps(stack))

    def png(**more):
        r = served.get("/api/plot", **ask, **more)
        return Image.open(io.BytesIO(r.read())).convert("RGBA"), r.headers

    whole, _ = png()
    frame, head = png(part="chrome")
    pos = head["X-Axes-Pos"]
    assert len(pos.split(",")) == 4
    mine = Image.alpha_composite(Image.new("RGBA", frame.size, "white"), frame)
    for i in range(3):
        layer, _ = png(part=i, pos=pos)
        assert layer.getchannel("A").getextrema()[0] == 0, "transparent where bare"
        mine = Image.alpha_composite(mine, layer)
    off = np.abs(np.asarray(whole.convert("RGB"), int)
                 - np.asarray(mine.convert("RGB"), int)).sum(-1)
    assert (off > 30).mean() < 0.002, "the frame must not carry the gridlines too"


def test_another_file_can_be_opened_from_inside_the_root_only(tmp_path):
    """The page lists the folders under a root and swaps the open file; a path
    that leaves the root, or a file that is not data, is refused in JSON and the
    open file stays."""
    from ncvista.browse import Session

    (tmp_path / "runs").mkdir()
    first = era5_like(tmp_path / "runs" / "one.nc")
    era5_like(tmp_path / "two.nc", n_times=2)
    (tmp_path / "notes.txt").write_text("not data")
    outside = era5_like(tmp_path.parent / f"{tmp_path.name}_outside.nc")
    s = Served(Session(GenericViewer(first), tmp_path))

    def opening(path):                  # `get` takes `path` for itself
        return s.get("/api/open?" + urllib.parse.urlencode({"path": path}))

    try:
        top = _json(s.get("/api/files"))
        assert [e["name"] for e in top["entries"]] == ["runs", "two.nc"]     # no notes.txt
        assert top["parent"] is None and top["open"].endswith("one.nc")
        sub = _json(s.get("/api/files", dir="runs"))
        assert sub["parent"] == "" and sub["entries"][0]["path"] == "runs/one.nc"
        assert _json(s.get("/api/context", format="json"))["time"]["steps"] == 4

        for bad in (str(outside), "../" + outside.name, "notes.txt", "missing.nc"):
            with pytest.raises(urllib.error.HTTPError) as err:
                opening(bad)
            assert err.value.code == 400 and "error" in json.load(err.value)
        with pytest.raises(urllib.error.HTTPError):
            s.get("/api/files", dir="..")
        assert _json(s.get("/api/context", format="json"))["time"]["steps"] == 4

        done = _json(opening("two.nc"))
        assert done["opened"].endswith("two.nc")
        assert _json(s.get("/api/context", format="json"))["time"]["steps"] == 2
        assert s.get("/api/frame", var="t", time=1, level=0, extent=HOME,
                     nx=120, ny=60).read()[:4] == b"\x89PNG"
    finally:
        s.close()
        outside.unlink()


def test_a_field_drawn_twice_has_one_colorbar_unless_each_asks_for_its_own(served):
    """A fill under contours of the same field is one key. Naming `colorbar` on a
    layer gives it its own again, and `colorbar: false` takes it away."""
    import matplotlib.pyplot as plt

    from ncvista._base import layers as lay

    def layer(kind, **options):
        return {"kind": kind, "var": "t", "visible": True, "opacity": 1,
                "level": "follow", "options": options}

    def colourbars(*layers):
        gv = served.viewer
        fig = plt.figure(figsize=(5, 4), layout="constrained")
        try:
            stack = gv.layer_stack(json.dumps({"figure": {}, "layers": list(layers)}), "t")
            lay.draw(gv, fig, stack, 0, 0, list(gv.home))
            return len(fig.axes) - 1                 # the map is the other axes
        finally:
            plt.close(fig)

    assert colourbars(layer("pcolormesh"), layer("contourf")) == 1
    assert colourbars(layer("pcolormesh", colorbar=True),
                      layer("contourf", colorbar=True)) == 2
    assert colourbars(layer("pcolormesh"), layer("contourf", colorbar=False)) == 1
    assert colourbars(layer("pcolormesh", colorbar=False),
                      layer("contourf", colorbar=False)) == 0


def test_a_figure_is_always_exported_at_300_dpi(served):
    import struct

    for style, (w, h) in (("paper", (10, 6)), ("notebook", (9, 5))):
        png = served.viewer.figure("t", 0, 0, [0, 360, -30, 30], "viridis", None, None,
                                   style)
        assert struct.unpack(">II", png[16:24]) == (w * 300, h * 300), style


def _same_picture_from_python(served, tmp_path, **kind):
    """Run the Python file the export gives and compare its figure, pixel by pixel,
    with the figure export's own."""
    import io
    import subprocess
    import sys

    import numpy as np
    from PIL import Image

    from ncvista import pyexport

    gv = served.viewer
    text = pyexport.script(gv, "t", 1, 1, [0, 360, -30, 30], "viridis", None, None,
                           "notebook", **kind)
    assert "ncvista" not in text and "def " not in text, "a plain script, no ncvista"
    (tmp_path / "plot.py").write_text(text)
    run = subprocess.run([sys.executable, "-I", "plot.py"], cwd=tmp_path,
                         capture_output=True, text=True, env={"MPLBACKEND": "Agg"})
    assert run.returncode == 0, run.stderr[-800:]
    made = next(tmp_path.glob("*.png"))
    mine = np.asarray(Image.open(made).convert("RGB"), int)
    ref = np.asarray(Image.open(io.BytesIO(gv.figure(
        "t", 1, 1, [0, 360, -30, 30], "viridis", None, None, "notebook", **kind
    ))).convert("RGB"), int)
    assert mine.shape == ref.shape
    assert (np.abs(mine - ref).sum(-1) > 0).mean() < 0.0005
    made.unlink()


def test_the_python_export_draws_the_same_map(served, tmp_path):
    _same_picture_from_python(served, tmp_path, kind="map")


def test_the_python_export_draws_the_same_layers(served, tmp_path):
    def layer(kind, **options):
        return {"kind": kind, "visible": True, "opacity": 0.8, "level": "follow",
                "options": options, **({"var": "t"} if kind in ("pcolormesh", "contour")
                                       else {})}

    stack = {"figure": {"title": "mine"}, "layers": [
        layer("pcolormesh", cmap="ferret.rainbow", vmin=270.0, vmax=300.0),
        layer("contour", colors="black", labels=True),
        layer("coastlines"), layer("gridlines")]}
    _same_picture_from_python(served, tmp_path, kind="layers", layers=json.dumps(stack))


def test_the_python_export_says_what_it_cannot_write(served):
    for ask, word in ((dict(kind="series"), "series"),
                      (dict(kind="map", var="t - 273.15"), "expression")):
        with pytest.raises(urllib.error.HTTPError) as err:
            served.get("/api/export/python", **{"var": "t", "time": 0, "level": 0,
                                                 "extent": HOME, **ask})
        assert err.value.code == 400 and word in json.load(err.value)["error"]
    ok = served.get("/api/export/python", var="t", time=0, level=0, extent=HOME)
    assert "attachment" in ok.headers["Content-Disposition"]
    assert ok.headers["Content-Type"].startswith("text/x-python")


def test_the_python_export_takes_cmocean_palettes_from_cmocean(served, tmp_path):
    pytest.importorskip("cmocean")
    stack = {"figure": {}, "layers": [
        {"kind": "pcolormesh", "var": "t", "visible": True, "opacity": 1,
         "level": "follow", "options": {"cmap": "cmo.thermal", "reverse": True}},
        {"kind": "coastlines", "visible": True, "opacity": 1, "level": "follow",
         "options": {}}]}
    _same_picture_from_python(served, tmp_path, kind="layers", layers=json.dumps(stack))


def test_text_says_the_local_time_of_the_view_and_the_script_draws_it_too(served, tmp_path):
    """A text layer and the title fill in {local_time} (UTC plus lon/15 h at the
    view's middle); a wrong name or a step that is no date says what to write."""
    from ncvista._base import layers as lay

    gv = served.viewer
    box = (0.0, 360.0, -30.0, 30.0)
    when = pd.Timestamp(gv.labels[1])
    lon = 0.5 * (box[0] + box[1])
    lon = (lon + 180.0) % 360.0 - 180.0
    want = (when + pd.Timedelta(hours=lon / 15.0)).strftime("%H:%M")
    assert lay.fill_text("{local_time} local", gv, 1, box) == f"{want} local"
    assert lay.fill_text("{{ok}}", gv, 1, box) == "{ok}"
    with pytest.raises(ValueError, match="local_time"):
        lay.fill_text("{nope}", gv, 1, box)
    stack = {"figure": {"title": "{date} at {local_time}"}, "layers": [
        {"kind": "pcolormesh", "var": "t", "visible": True, "opacity": 1,
         "level": "follow", "options": {}},
        {"kind": "text", "visible": True, "opacity": 1, "level": "follow",
         "options": {"text": "{local_time} local time", "background": "white"}}]}
    _same_picture_from_python(served, tmp_path, kind="layers", layers=json.dumps(stack))


def test_a_script_writes_text_and_a_title_with_the_local_time(served):
    """What the chat model writes: `text(...)` is a layer, `figure(title=)` the title."""
    text = ('contourf(t.isel(time=1, level=1))\n'
            'text("{local_time} local time", x=0.5, y=0.9, background="white")\n'
            'figure(title="Local {local_time}")')
    out = _json(served.get("/api/script", text=text))
    stack = out["state"]["layers"] if "state" in out else out["layers"]
    stack = json.loads(stack) if isinstance(stack, str) else stack
    kinds = [x["kind"] for x in stack["layers"]]
    assert "text" in kinds and stack["figure"]["title"] == "Local {local_time}"
    words = next(x for x in stack["layers"] if x["kind"] == "text")["options"]
    assert words["text"] == "{local_time} local time" and words["x"] == 0.5
    # a layer's own attributes are the layer's, not stray options that draw nothing
    out = _json(served.get("/api/script", text=(
        "contourf(t.isel(time=1, level=1), alpha=0.4, level=0)\n"
        "contour(t.isel(time=1, level=1), visible=False)\n"
        'coastlines(opacity=0.5)')))
    first, second, third = out["layers"]["layers"][:3]
    assert (first["opacity"], first["level"], first["options"]) == (0.4, 0, {})
    assert second["visible"] is False and second["options"] == {}
    assert third["opacity"] == 0.5


def test_a_layer_of_an_average_over_time_is_refused_as_an_error_not_a_crash(served):
    """The chat wrote `contourf(t.mean('time') - 273.15)`: one step per layer, so
    the script says so (a 400 the model can act on) and a stack that holds one is a
    400 too, never a 500 that leaves the page on a failing stack."""
    with pytest.raises(urllib.error.HTTPError) as err:
        served.get("/api/script", text="contourf(t.mean('time') - 273.15)\n"
                                       "contour(t.mean('time') - 273.15)")
    assert err.value.code == 400 and "one time step" in json.load(err.value)["error"]
    stack = {"figure": {}, "layers": [{"kind": "contourf", "visible": True, "opacity": 1,
                                       "level": "follow", "options": {},
                                       "var": "t.mean('time') - 273.15"}]}
    with pytest.raises(urllib.error.HTTPError) as err:
        served.get("/api/plot", var="t", time=0, level=0, kind="layers", extent=HOME,
                   layers=json.dumps(stack))
    assert err.value.code == 400


def test_a_client_drives_the_open_page_through_the_session_routes(served):
    """No page: a 400 that says what to do. With one (here a thread that does what
    the page does: report, long-poll, apply, answer), a command comes back as the
    page's own result, and a request the checks refuse never reaches it."""
    import threading
    import time

    def error(**ask):
        with pytest.raises(urllib.error.HTTPError) as err:
            served.get("/api/ui/do", **ask)
        assert err.value.code == 400
        return json.load(err.value)["error"]

    assert _json(served.get("/api/ui"))["connected"] is False
    assert "/api/view" in error(script="cmap = magma")
    assert "exactly one" in error()
    assert "keys from" in error(action=json.dumps({"fly": 1}))

    seen = []

    def page():
        served.get("/api/ui/report", state=json.dumps({"var": "t", "legend": []}))
        for _ in range(2):
            cmd = _json(served.get("/api/ui/next", wait=5))
            seen.append(cmd)
            result = ({"ok": False, "error": "no such layer"} if "action" in cmd else
                      {"ok": True, "state": {"var": "t", "cmap": "magma"}})
            served.get("/api/ui/done", id=cmd["id"], result=json.dumps(result))

    thread = threading.Thread(target=page)
    thread.start()
    try:
        for _ in range(100):                       # until the page is polling
            if _json(served.get("/api/ui"))["connected"]:
                break
            time.sleep(0.05)
        got = _json(served.get("/api/ui/do", script="cmap = magma"))
        assert got["ok"] and got["state"]["cmap"] == "magma"
        assert seen[0]["script"] == "cmap = magma"
        assert "no such layer" in error(action=json.dumps({"select_layer": 9}))
        assert "nope" in error(layers=json.dumps(
            {"figure": {}, "layers": [{"kind": "contourf", "var": "nope"}]}))
        assert _json(served.get("/api/ui"))["state"]["var"] == "t"
    finally:
        thread.join(timeout=30)


def test_layer_routes_snapshot_and_screenshot_work_on_what_the_page_reported(served):
    """napari-style layer routes read the page's stack and send it a whole new one;
    a bad change is a 400 that says the working form and reaches no page. The
    snapshot is text with a `seq`, and the screenshot is drawn from the state."""
    import threading
    import time

    base = {"var": "t", "kind": "layers", "cmap": "viridis", "vmin": None, "vmax": None,
            "time": {"index": 0, "label": "x", "steps": 2}, "level": None, "grid": True,
            "projection": "lonlat", "view": {"region": [0, 360, -30, 30]},
            "size": {"w": 600, "h": 400}, "selected_layer": 0, "legend": [],
            "layers": {"figure": {}, "layers": [
                {"kind": "contourf", "var": "t"},       # as the page reports: no defaults
                {"kind": "coastlines"}]}}
    seen, stop = [], threading.Event()

    def page():
        served.get("/api/ui/report", state=json.dumps(base))
        while not stop.is_set():
            cmd = _json(served.get("/api/ui/next", wait=1))
            if cmd.get("layers"):
                seen.append(cmd["layers"])
                served.get("/api/ui/done", id=cmd["id"], result=json.dumps(
                    {"ok": True, "state": {**base, "layers": cmd["layers"]}}))

    def refused(path, **ask):
        with pytest.raises(urllib.error.HTTPError) as err:
            served.get(path, **ask)
        assert err.value.code == 400
        return json.load(err.value)["error"]

    thread = threading.Thread(target=page)
    thread.start()
    try:
        for _ in range(100):
            if _json(served.get("/api/ui"))["connected"]:
                break
            time.sleep(0.05)
        rows = _json(served.get("/api/ui/layers"))["layers"]
        assert [(r["index"], r["kind"]) for r in rows] == [
            (1, "coastlines"), (0, "contourf")]
        # options, opacity and var on a layer the page reported without them
        _json(served.get("/api/ui/layer/set", index=0,
                         options=json.dumps({"colorbar_label": "T (K)"})))
        assert seen[-1]["layers"][0]["options"] == {"colorbar_label": "T (K)"}
        _json(served.get("/api/ui/layer/set", index=0, var="u", opacity=0.9))
        assert seen[-1]["layers"][0]["var"] == "u"
        _json(served.get("/api/ui/layer/set", index=0, var="t", opacity=1))
        got = _json(served.get("/api/ui/layer/add", kind="text",
                               options=json.dumps({"text": "{local_time}"})))
        assert got["layers"][0]["kind"] == "text" and got["layers"][0]["index"] == 2
        _json(served.get("/api/ui/layer/set", index=0, opacity=0.4))
        assert seen[-1]["layers"][0]["opacity"] == 0.4
        _json(served.get("/api/ui/layer/reorder", index=2, to="bottom"))
        assert seen[-1]["layers"][0]["kind"] == "text"
        _json(served.get("/api/ui/layer/remove", index=0))
        assert [x["kind"] for x in seen[-1]["layers"]] == ["contourf", "coastlines"]
        # a mistake names the working form and the page is never asked
        count = len(seen)
        assert "levels" in refused("/api/ui/layer/set", index=0,
                                   options=json.dumps({"level": 2}))
        assert "0 to 1" in refused("/api/ui/layer/remove", index=7)
        assert "operation 2 (remove)" in refused("/api/ui/layers/batch", ops=json.dumps(
            [{"op": "set", "index": 0, "opacity": 0.1}, {"op": "remove", "index": 9}]))
        assert len(seen) == count
        text = served.get("/api/ui/snapshot").read().decode()
        assert text.startswith("ncvista page, seq ") and "layer[1]:" in text
        seq = int(text.split("seq ")[1].split(",")[0])
        assert "no change" in served.get("/api/ui/snapshot", since=seq).read().decode()
        _json(served.get("/api/ui/layer/set", index=0, visible="false"))
        changed = served.get("/api/ui/snapshot", since=seq).read().decode()
        assert "hidden" in changed and "var:" not in changed
        shot = served.get("/api/ui/screenshot")
        assert shot.read(4) == b"\x89PNG"
    finally:
        stop.set()
        thread.join(timeout=30)


def test_two_files_overlay_on_the_exact_time_and_a_missing_step_is_a_400(tmp_path):
    """A second file opened with add=1 draws as a layer (`file`, or `b.field` in a
    script) on its own grid, at the step with exactly the page's time."""
    import numpy as np
    import xarray as xr

    from ncvista.browse import Session

    def make(name, var, n, step, start, hours):
        lat, lon = np.linspace(30, -30, n), np.linspace(0, 350, 2 * n)
        data = np.random.default_rng(n).random((hours, n, 2 * n), dtype="f4")
        xr.Dataset({var: (("time", "lat", "lon"), data, {"units": "K"})},
                   coords={"time": pd.date_range(start, periods=hours, freq="1h"),
                           "lat": lat, "lon": lon}).to_netcdf(tmp_path / name)

    make("a.nc", "t2m", 13, 1, "2012-02-01 00:00", 3)
    make("b.nc", "tp", 7, 1, "2012-02-01 01:00", 2)          # no step at 00:00
    s = Served(Session(GenericViewer(str(tmp_path / "a.nc")), tmp_path))
    try:
        opened = _json(s.get("/api/open?" + urllib.parse.urlencode(
            {"path": "b.nc", "add": "1"})))
        assert opened["id"] == "data2" and opened["added"]
        rows = {d["id"]: d for d in _json(s.get("/api/datasets"))["datasets"]}
        assert set(rows) == {"data1", "data2"} and rows["data1"]["primary"] \
            and not rows["data2"]["primary"]
        assert rows["data2"]["grid"] == [7, 14] and rows["data2"]["steps"] == 2
        assert any(v["name"] == "tp" and v["spatial"] for v in rows["data2"]["variables"])
        # the file list marks what is open, for the page's switches
        marks = {e["name"]: e["id"] for e in _json(s.get("/api/files"))["entries"]}
        assert marks == {"a.nc": "data1", "b.nc": "data2"}
        assert _json(s.get("/api/files"))["primary"] == "data1"
        # a file with no lat/lon grid cannot be a layer: it is refused, and the open
        # files and /api/meta (which the page re-reads) stay whole
        xr.Dataset({"x": (("time",), np.arange(3.0))},
                   coords={"time": np.arange(3)}).to_netcdf(tmp_path / "flat.nc")
        with pytest.raises(urllib.error.HTTPError) as err:
            s.get("/api/open?" + urllib.parse.urlencode({"path": "flat.nc", "add": "1"}))
        refused = err.value.read().decode()
        assert err.value.code == 400 and "no regular lat/lon grid" in refused
        assert _json(s.get("/api/meta"))["labels"]

        def stack(**own):
            return json.dumps({"figure": {}, "layers": [
                {"kind": "contourf", "var": "t2m", "visible": True, "opacity": 1,
                 "level": "follow", "options": {}},
                {"kind": "pcolormesh", "var": "tp", "file": "data2", "visible": True,
                 "opacity": 0.5, "level": "follow", "options": {}, **own},
                {"kind": "coastlines", "visible": True, "opacity": 1, "level": "follow",
                 "options": {}}]})
        ask = dict(var="t2m", kind="layers", extent="0,360,-30,30", nx=400, ny=200,
                   level=0)
        png = s.get("/api/plot", layers=stack(), time=1, **ask).read()
        assert png[:4] == b"\x89PNG"
        with pytest.raises(urllib.error.HTTPError) as err:      # 00:00 is not in b
            s.get("/api/plot", layers=stack(), time=0, **ask)
        body = err.value.read().decode()
        assert err.value.code == 400 and "'data2'" in body and "01:00" in body
        # an export shows what the viewer shows: the layer with no step at 00:00 is
        # left out, silently, and the figure equals one without that layer
        exp = dict(var="t2m", kind="layers", extent="0,360,-30,30", level=0, time=0)
        fig = s.get("/api/export/figure", layers=stack(), **exp).read()
        assert fig == s.get("/api/export/figure", layers=stack(visible=False),
                            **exp).read()
        code = s.get("/api/export/python", layers=stack(), **exp).read().decode()
        assert "b.nc" not in code and "tp" not in code.replace("matplotlib", "")
        with pytest.raises(urllib.error.HTTPError) as err:
            s.get("/api/plot", layers=stack(file="zzz"), time=1, **ask)
        assert err.value.code == 400 and "open ids" in err.value.read().decode()

        out = _json(s.get("/api/script",
                          text="contourf(t2m)\ncontourf(data2.tp, alpha=0.5)"))
        layers = out["state"]["layers"] if "state" in out else out["layers"]
        layers = json.loads(layers) if isinstance(layers, str) else layers
        assert [(x.get("file"), x["var"]) for x in layers["layers"]
                if "var" in x] == [(None, "t2m"), ("data2", "tp")]
        with pytest.raises(urllib.error.HTTPError) as err:
            s.get("/api/script", text="contourf(t2m)\ncontourf(q.tp)")
        assert err.value.code == 400 and "open ids" in err.value.read().decode()

        # Ferret-style numbers, by open order: shown, and accepted where an id is
        assert [(d["num"], d["id"]) for d in _json(s.get("/api/datasets"))["datasets"]] \
            == [(1, "data1"), (2, "data2")]
        show = _json(s.get("/api/datasets"))["show"].splitlines()
        assert show[0].startswith("1  data1  a.nc  13x26  1 vars") and "primary" in show[0]
        assert show[1].startswith("2  data2  b.nc  7x14") and "2 steps" in show[1]
        assert "open files" in s.get("/api/context").read().decode()
        assert s.get("/api/plot", layers=stack(file="2"), time=1, **ask).read()[:4] \
            == b"\x89PNG"

        def both(text):
            return _json(s.get("/api/script", text=text))["layers"]["layers"]
        for spelling in ("contourf(tp[d=2])", "contourf(tp[d=data2])",
                         "contourf(data2.tp)"):
            assert [(x.get("file"), x["var"]) for x in both("contourf(t2m)\n" + spelling)
                    if "var" in x] == [(None, "t2m"), ("data2", "tp")]
        with pytest.raises(urllib.error.HTTPError) as err:
            s.get("/api/script", text="contourf(t2m)\ncontourf(tp[d=9])")
        assert "1 data1 (a.nc), 2 data2 (b.nc)" in err.value.read().decode()
        # a plot of its own is the page's file: a.t2m is t2m; another file is a layer
        assert _json(s.get("/api/script", text="hovmoller(data1.t2m)"))["var"] == "t2m"
        with pytest.raises(urllib.error.HTTPError) as err:
            s.get("/api/script", text="hovmoller(data2.tp)")
        assert "contourf(data2.tp)" in err.value.read().decode()
        # hovmoller(band=, lons=, steps=): the Hovmoeller form's fields, checked
        hov = _json(s.get("/api/script", text="hovmoller(t2m, band=(-10, 10), "
                          "lons=(100, 200), steps=(0, -1))"))["hov"]
        assert hov == {"band": [-10, 10], "lons": [100, 200], "steps": [0, 2]}
        with pytest.raises(urllib.error.HTTPError) as err:
            s.get("/api/script", text="hovmoller(t2m, steps=(0, 9))")
        assert "steps=(0, 2)" in err.value.read().decode()
        assert "M.chat!==undefined" in s.get("/").read().decode()
        # the chat panel's meta is there only with the add-on: without it the menu
        # lists every plot kind, with it only map and layers
        import importlib.util
        assert ("chat" in _json(s.get("/api/meta"))) == (
            importlib.util.find_spec("ncchat") is not None)

        assert _json(s.get("/api/datasets/close", id="data2"))["closed"] == "data2"
        assert {e["name"]: e["id"] for e in _json(s.get("/api/files"))["entries"]} == {
            "a.nc": "data1", "b.nc": None, "flat.nc": None}
        with pytest.raises(urllib.error.HTTPError):
            s.get("/api/datasets/close", id="data1")                # the page's own file
    finally:
        s.close()


def test_a_saved_variable_is_a_name_for_an_expression_everywhere(served, tmp_path):
    """Saved once, it gives the numbers its expression gives, in the list, at a
    point, over time, in a layer, in the Python file and in a multi-variable
    export; bad names say why; the file is never written."""
    import numpy as np
    import xarray as xr

    def save(name, expr):
        return _json(served.get("/api/vars/save", name=name, expr=expr))

    def series(**ask):
        import time

        for _ in range(200):                       # a job: 202 while it reads
            out = _json(served.get("/api/series", **ask))
            if "values" in out and out.get("state") != "running":
                return np.array([np.nan if x is None else x for x in out["values"]])
            time.sleep(0.05)
        raise AssertionError("the series did not finish")

    def refused(path, **ask):
        with pytest.raises(urllib.error.HTTPError) as err:
            served.get(path, **ask)
        assert err.value.code == 400
        return json.load(err.value)["error"]

    assert "already a variable" in refused("/api/vars/save", name="t", expr="u - v")
    assert refused("/api/vars/save", name="1x", expr="u - v")
    assert refused("/api/vars/save", name="bad", expr="nothere - u")
    save("t_anom", "t - t.mean('time')")
    save("t_c", "t - 273.15")
    try:
        names = [v["name"] for v in _json(served.get("/api/meta"))["variables"]]
        assert "t_anom" in names and "t_c" in names
        with xr.open_dataset(served.viewer.files[0]) as src:
            t = src.t.astype("float64")
            anom = t - t.mean("valid_time")
            want = anom.isel(pressure_level=1, latitude=3, longitude=12)
            point = dict(lon=120.0, lat=float(src.latitude[3]), level=1)
            got = series(var="t_anom", **point)
            assert np.allclose(got, want.values, equal_nan=True)
            cel = series(var="t - 273.15", **point)
            assert np.allclose(cel, (t - 273.15).isel(
                pressure_level=1, latitude=3, longitude=12).values)
            at = _json(served.get("/api/probe", var="t_anom", time=2, level=1, **{
                k: v for k, v in point.items() if k != "level"}))
            assert at["value"] == pytest.approx(float(want[2]), abs=1e-6)
            out = tmp_path / "multi.nc"
            out.write_bytes(served.get("/api/export/netcdf", vars="t,t_anom", steps="all",
                                       level=1, extent="100,140,-10,10").read())
            with xr.open_dataset(out) as nc:
                assert nc.sizes["valid_time"] == src.sizes["valid_time"]
                assert nc.t_anom.attrs["expression"] == "t - t.mean('time')"
                box = dict(longitude=slice(100, 140), latitude=slice(10, -10))
                assert np.allclose(nc.t_anom.values, anom.isel(pressure_level=1)
                                   .sel(**box).values, equal_nan=True, atol=1e-5)
                assert (nc.t.values == src.t.isel(pressure_level=1).sel(**box)
                        .values).all()
        stack = {"figure": {}, "layers": [{"kind": "contourf", "visible": True,
                                           "opacity": 1, "level": "follow",
                                           "options": {}, "var": "t_anom"}]}
        r = served.get("/api/plot", var="t", time=0, level=0, kind="layers",
                       extent=HOME, layers=json.dumps(stack))
        assert r.read()[:4] == b"\x89PNG"
        py = served.get("/api/export/python", var="t_anom", time=1, level=1,
                        extent="100,140,-10,10").read().decode()
        assert "ds['t']" in py and ".mean(dim='valid_time')" in py
    finally:
        for name in ("t_anom", "t_c"):
            served.get("/api/vars/delete", name=name)
    assert "t_anom" not in [v["name"] for v in _json(served.get("/api/meta"))["variables"]]
