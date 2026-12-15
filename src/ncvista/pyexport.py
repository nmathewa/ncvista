"""A Python script that draws the plot again, with xarray, matplotlib and cartopy only.

`script(viewer, ...)` takes what the figure export takes and writes the statements
that make the same matplotlib figure, top to bottom, no functions: the file is
opened, the step, level and box picked with one `isel`, and the same calls made with
the same numbers. Every decision ncvista makes while drawing -- which cells the box
holds, how the longitudes are shifted, the palette's colours, the levels an interval
gives, the projection, the coastline scale, the title -- is made here and written
out as a plain value, so the script needs nothing of ncvista. Only the imports the
script uses are written.

What it does not write is refused by name, in a ValueError the page shows as it is:
plot kinds that are not a map or layers, expressions of fields, vector layers, and
colour options beyond a palette and a range. The fast map in the page is a raster of
its own; the script draws the figure the figure export draws.
"""

from __future__ import annotations

import re

import numpy as np

from ._base import layers as _layers
from ._base import naturalearth, palettes
from ._base import netcdf as _netcdf
from ._base.layers import LAYER_KINDS, LOOKS, _levels_of, _option
from ._base.style import Style

FIELD_KINDS = ("pcolormesh", "contourf", "contour", "imshow")
FEATURE_KINDS = ("coastlines", "borders", "states", "land", "ocean", "lakes", "rivers")
_FIGURE_OPTIONS = {"projection", "central_longitude", "central_latitude",
                   "standard_parallels", "title", "subtitle", "footnote_left",
                   "footnote_right", "colorbar", "extent", "look", "colorbar_style"}
#: options of a field layer the script writes (anything else is refused, by name)
_FIELD_OPTIONS = {"cmap", "reverse", "vmin", "vmax", "robust", "center", "norm",
                  "linthresh", "gamma", "extend", "under_color", "over_color",
                  "missing_color", "colorbar", "colorbar_label", "colorbar_format",
                  "colorbar_ticks", "levels", "interval", "reference", "min_level",
                  "max_level", "hatches", "shading", "interpolation", "colors",
                  "linewidths", "linestyles", "negative_linestyles", "labels",
                  "label_fmt", "label_fontsize", "label_every", "mpl"}
_NATURAL = _layers._NATURAL_EARTH
_IMPORTS = {
    "plt": "import matplotlib.pyplot as plt",
    "np": "import numpy as np",
    "xr": "import xarray as xr",
    "ccrs": "import cartopy.crs as ccrs",
    "cfeature": "import cartopy.feature as cfeature",
    "cmocean": "import cmocean",
    "ListedColormap": "from matplotlib.colors import ListedColormap",
    "norms": "from matplotlib.colors import LogNorm, PowerNorm, SymLogNorm",
    "mticker": "import matplotlib.ticker as mticker",
    "Annotation": "from matplotlib.text import Annotation",
}


class _Code:
    """The statements of the script, and the imports they turned out to need."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.needs: set[str] = {"plt", "xr", "ccrs"}
        self._n: dict[str, int] = {}

    def add(self, *lines: str) -> None:
        self.lines.extend(lines)

    def use(self, *names: str) -> None:
        self.needs.update(names)

    def name(self, stem: str) -> str:
        """`da`, then `da2`, `da3` ...: the first of a kind has no number."""
        self._n[stem] = self._n.get(stem, 0) + 1
        return stem if self._n[stem] == 1 else f"{stem}{self._n[stem]}"

    def imports(self) -> list[str]:
        return [text for key, text in _IMPORTS.items() if key in self.needs]


def _lit(value) -> str:
    """A value written as Python, floats as the shortest text that reads back."""
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, list):
        return "[" + ", ".join(_lit(v) for v in value) + "]"
    if isinstance(value, tuple):
        tail = "," if len(value) == 1 else ""
        return "(" + ", ".join(_lit(v) for v in value) + tail + ")"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_lit(k)}: {_lit(v)}" for k, v in value.items()) + "}"
    return repr(value)


# ------------------------------------------------------------------ palettes

def _palette(code: _Code, name, reverse=False, under=None, over=None, bad=None) -> tuple:
    """(python for the colormap, the colormap) as `palettes.get` makes it: the
    palette by name -- matplotlib's, cmocean's, or its colours written out for
    Ferret's and GrADS' -- reversed first if asked, then given its extremes."""
    cm = palettes.get(name, reverse, under, over, bad)
    if name.startswith("cmo."):
        code.use("cmocean")
        expr = f"cmocean.cm.{name[4:]}"
    elif name.startswith(("ferret.", "grads.")):
        code.use("ListedColormap")
        base = palettes.get(name)
        colours = getattr(base, "colors", None)
        rgba = np.asarray(colours if colours is not None else base(np.arange(base.N)),
                          dtype=float)
        table = name.replace(".", "_")
        rows = ", ".join(_lit(tuple(float(v) for v in row)) for row in rgba)
        code.add(f"{table} = ListedColormap([{rows}], name={name!r})")
        expr = table
    else:
        expr = f"plt.get_cmap({name!r})"
    if reverse:
        expr += ".reversed()"
    extremes = [f"{k}={v!r}" for k, v in (("under", under), ("over", over), ("bad", bad))
                if v is not None]
    if extremes:
        expr += f".with_extremes({', '.join(extremes)})"
    return expr, cm


# ----------------------------------------------------------------- the data

class _Source:
    """Opens the file(s) a step lives in, once each, and writes the line that
    takes a field of one step cut to a box."""

    def __init__(self, viewer, code: _Code) -> None:
        self.v, self.code = viewer, code
        self._open: dict[str, str] = {}
        self._fields: dict[tuple, str] = {}

    def of(self, viewer) -> _Source:
        """The source for another open file, writing into the same script."""
        if viewer is self.v:
            return self
        others = self.__dict__.setdefault("_others", {})
        if id(viewer) not in others:
            others[id(viewer)] = _Source(viewer, self.code)
        return others[id(viewer)]

    def _dataset(self, path) -> str:
        key = str(path)
        if key not in self._open:
            var = self.code.name("ds")
            self._open[key] = var
            if _netcdf.is_zarr(path):
                self.code.add(f"{var} = xr.open_zarr({key!r}, decode_timedelta=False)")
            else:
                self.code.add(f'{var} = xr.open_dataset({key!r}, engine="netcdf4", '
                              "decode_timedelta=False)")
        return self._open[key]

    def _box(self, extent) -> tuple[dict, list | None]:
        """The `isel` that cuts the box ncvista cuts (a cell wider on each side,
        across the 0/360 seam when the box crosses it), and the longitudes a seam
        crossing gives."""
        from .viewer import _padded

        v = self.v
        lon_min, lon_max, lat_min, lat_max = extent
        lat_idx = _padded(v._lat_file, lat_min, lat_max)
        if lon_max - lon_min >= 360.0 or not v.cyclic:
            lon_idx = _padded(v._lon_file, lon_min, lon_max)
        else:
            lo = np.mod(lon_min - v.lon[0], 360.0) + v.lon[0]
            hi = lo + (lon_max - lon_min)
            wrapped = np.where(v._lon_file < lo, v._lon_file + 360.0, v._lon_file)
            lon_idx = np.nonzero((wrapped >= lo) & (wrapped <= hi))[0]
            if lon_idx.size < 2:
                lon_idx = _padded(wrapped, lo, hi)
        pick = {v.lat_dim: f"slice({int(lat_idx.min())}, {int(lat_idx.max()) + 1})"}
        if lon_idx.size == v._lon_file.size or np.all(np.diff(lon_idx) == 1):
            pick[v.lon_dim] = f"slice({int(lon_idx.min())}, {int(lon_idx.max()) + 1})"
            return pick, None
        seam = int(np.nonzero(np.diff(lon_idx) != 1)[0][0]) + 1
        order = np.concatenate([lon_idx[seam:], lon_idx[:seam]])
        vals = np.asarray(v._lon_file[order], dtype=float)
        vals[1:] += 360.0 * np.cumsum(np.diff(vals) < 0)
        pick[v.lon_dim] = _lit([int(i) for i in order])
        return pick, [float(x) for x in vals]

    def field(self, name: str, time: int, level: int, extent, central=None) -> str:
        """The variable holding `name` at the step and level, cut to `extent`, and
        -- with `central` -- its longitudes in the map's frame."""
        v = self.v
        if name in v._saved:
            return self._saved(name, time, level, extent, central)
        if name not in v.ds.data_vars:
            raise ValueError(f"{name!r} is an expression, which the Python export "
                             f"does not write yet; draw a field of the file")
        extent = tuple(float(e) for e in extent)
        key = (name, int(time), int(level), extent, central)
        if key in self._fields:
            return self._fields[key]
        path, local = v._steps[time]
        ds = self._dataset(path)
        da = v.ds[name]
        pick = {}
        if v.time_name in da.dims:
            pick[v.time_name] = str(int(local))
        for k, d in enumerate(v._stack_dims(da)):
            pick[d] = str(int(level if k == 0 else 0))
        box, seam = self._box(extent)
        pick.update(box)
        var = self.code.name("da")
        args = ", ".join(f"{d}={i}" for d, i in pick.items())
        self.code.add(f"{var} = {ds}[{name!r}].isel({args})")
        if seam is not None:
            self.code.add(f"{var} = {var}.assign_coords({v.lon_name}={_lit(seam)})")
        if central is not None:
            self._shift(var, name, time, level, extent, central)
        self._fields[key] = var
        return var

    def _saved(self, name, time, level, extent, central) -> str:
        """A saved variable: the lines that evaluate its expression from fields of
        the file, one `isel` each, a time reduction over every step of the file."""
        from ._base import derive as _derive

        v = self.v
        key = (name, int(time), int(level), tuple(float(e) for e in extent), central)
        if key in self._fields:
            return self._fields[key]
        plan = _derive.parse(v._saved[name], v._spatial_vars())
        if plan[0] not in ("field", "binary", "hypot"):
            raise ValueError(f"{name!r} = {v._saved[name]}: the Python export writes "
                             f"saved variables made of + - * /, hypot and time "
                             f"reductions, not {plan[0]!r}")
        if len({str(p) for p, _ in v._steps}) > 1 and _derive.terms(plan):
            raise ValueError(f"{name!r} reduces over time across several files, which "
                             f"the Python export does not write")
        parts = {}
        for part in plan[1:]:
            if isinstance(part, tuple):
                if part[3] or _derive.derived(part):
                    raise ValueError(f"{part[4]}: the Python export writes reductions "
                                     f"over every step of one field, with no picks")
                parts[part] = self._reduced(part[1], part[2], level, extent, central)
            elif isinstance(part, str) and part in v.ds.data_vars:
                parts[part] = self.field(part, time, level, extent, central)
        def text(part):
            if part in parts:
                return f"{parts[part]}.astype('float64')"
            return repr(part)
        if plan[0] == "field":
            expr = text(plan[1])
        elif plan[0] == "hypot":
            self.code.use("np")
            expr = f"np.hypot({text(plan[1])}, {text(plan[2])})"
        else:
            expr = f"{text(plan[2])} {plan[1]} {text(plan[3])}"
        var = self.code.name("da")
        self.code.add(f"# {name} = {v._saved[name]}", f"{var} = {expr}")
        self._fields[key] = var
        return var

    def _reduced(self, name, how, level, extent, central) -> str:
        v = self.v
        ds = self._dataset(v._steps[0][0])
        da = v.ds[name]
        pick = {d: str(int(level if k == 0 else 0))
                for k, d in enumerate(v._stack_dims(da))}
        box, seam = self._box(tuple(float(e) for e in extent))
        pick.update(box)
        var = self.code.name("da")
        args = ", ".join(f"{d}={i}" for d, i in pick.items())
        self.code.add(f"{var} = {ds}[{name!r}].isel({args}).astype('float64')"
                      f".{how}(dim={v.time_name!r})")
        if seam is not None:
            self.code.add(f"{var} = {var}.assign_coords({v.lon_name}={_lit(seam)})")
        if central is not None:
            self._shift(var, name, 0, level, extent, central)
        return var

    def _shift(self, var, name, time, level, extent, central) -> None:
        """The longitudes in the map's frame: `layers._in_frame`, written as the
        lines that change anything, and none when it changes nothing."""
        v = self.v
        true = v._cropped(name, time, level, extent)
        lon = np.asarray(true[v.lon_name].values, dtype=float)
        closes = (v.cyclic and lon.size == v.lon.size and lon.size > 1
                  and np.all(np.diff(lon) > 0))
        if closes:
            self.code.add(
                f"{var} = xr.concat([{var}, {var}.isel({v.lon_dim}=[0]).assign_coords("
                f"{v.lon_name}=[{float(lon[0]) + 360.0!r}])], dim={v.lon_dim!r})")
            lon = np.append(lon, lon[0] + 360.0)
        x = lon - central
        x -= 360.0 * np.round(0.5 * (x.min() + x.max()) / 360.0)
        if np.array_equal(x, lon):
            return
        self.code.use("np")
        self.code.add(f"lon = {var}.{v.lon_name}.values - {central!r}",
                      "lon -= 360.0 * np.round(0.5 * (lon.min() + lon.max()) / 360.0)",
                      f"{var} = {var}.assign_coords({v.lon_name}=lon)")


# -------------------------------------------------------------- the map frame

def _frame(box, central=0.0):
    if box[1] > 180.0:
        if central == 0.0:
            central = 0.5 * (box[0] + box[1])
        return central, (box[0] - central, box[1] - central, box[2], box[3])
    return central, tuple(box)


def _crs(central):
    return "ccrs.PlateCarree()" if central == 0.0 else \
        f"ccrs.PlateCarree(central_longitude={central!r})"


def _projection(fig_opts: dict, box):
    """(code for the map's projection, code for the data's, the box in its frame,
    the projection itself, its central longitude when it is PlateCarree)."""
    import cartopy.crs as ccrs

    name = fig_opts.get("projection") or "PlateCarree"
    clon, clat = fig_opts.get("central_longitude"), fig_opts.get("central_latitude")
    view_lon, view_lat = 0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3])
    if name == "PlateCarree":
        central, framed = _frame(box, clon if clon is not None else 0.0)
        return (_crs(central), _crs(central), framed,
                ccrs.PlateCarree(central_longitude=central), central)
    lon0 = clon if clon is not None else (((view_lon + 180.0) % 360.0) - 180.0)
    if name == "Orthographic":
        lat0 = clat if clat is not None else view_lat
        args = f"central_longitude={lon0!r}, central_latitude={lat0!r}"
    elif name == "LambertConformal":
        lat0 = clat if clat is not None else view_lat
        parallels = fig_opts.get("standard_parallels") or \
            ((-33.0, -45.0) if lat0 < 0 else (33.0, 45.0))
        args = (f"central_longitude={lon0!r}, central_latitude={lat0!r}, "
                f"standard_parallels={tuple(parallels)!r}")
    elif name in ("NorthPolarStereo", "SouthPolarStereo"):
        args = f"central_longitude={(clon if clon is not None else 0.0)!r}"
    else:
        args = f"central_longitude={lon0!r}"
    # the same call, run, so that the projection can be read back
    proj = eval(f"ccrs.{name}({args})", {"ccrs": ccrs})
    return f"ccrs.{name}({args})", "ccrs.PlateCarree()", None, proj, None


def _extent_lines(fig_opts, box, framed, src_code, proj, global_view) -> list[str]:
    """`layers._set_extent`, decided here and written as the one call it makes."""
    name = fig_opts.get("projection") or "PlateCarree"
    want_global = fig_opts.get("extent") == "global" or global_view
    if name in ("NorthPolarStereo", "SouthPolarStereo"):
        north = name == "NorthPolarStereo"
        edge = box[2] if north else box[3]
        edge = max(edge, 0.0) if north else min(edge, 0.0)
        if want_global or (north and edge <= 0.0) or (not north and edge >= 0.0):
            edge = 30.0 if north else -30.0
        lats = (edge, 90.0) if north else (-90.0, edge)
        return [f"ax.set_extent([-180, 180, {lats[0]!r}, {lats[1]!r}], "
                "crs=ccrs.PlateCarree())"]
    if name in ("Robinson", "Mollweide", "EqualEarth", "Orthographic"):
        if want_global or name == "Orthographic":
            return ["ax.set_global()"]
    if want_global and name == "PlateCarree":
        return ["ax.set_global()"]
    if framed is not None:
        return [f"ax.set_extent({_lit(tuple(framed))}, crs={src_code})"]
    lat0, lat1 = max(box[2], -89.9), min(box[3], 89.9)
    if name == "Mercator":
        lat0, lat1 = max(lat0, -80.0), min(lat1, 80.0)
    elif name == "LambertConformal":
        if float(proj.proj4_params.get("lat_1", 0.0)) >= 0:
            lat0 = max(lat0, -30.0)
        else:
            lat1 = min(lat1, 30.0)
    lon0, lon1 = box[0], box[1]
    if lon1 - lon0 >= 359.0:
        lon0, lon1 = -180.0, 180.0
    mid = 0.5 * (lon0 + lon1)
    return [f"ax.set_extent([{lon0 - mid!r}, {lon1 - mid!r}, {lat0!r}, {lat1!r}], "
            f"crs=ccrs.PlateCarree(central_longitude={mid!r}))"]


def _coast_scale(width: float) -> str:
    from ._base.viewer import coast_scale

    return coast_scale(width)


# ---------------------------------------------------------------- the figure

def _check_colour(colour) -> None:
    from .viewer import clean_colour

    if clean_colour(colour):
        raise ValueError("colour options (bands, levels, norm ...) are not written to "
                         "the Python file for a single field yet; put the field in a "
                         "layers plot and set them on its layer")


def script(viewer, var, time, level, extent, cmap, vmin, vmax, style="paper",
           kind="map", lon=None, lat=None, layers=None, colour=None, **_) -> str:
    """The script's text, or a ValueError saying what it cannot write."""
    del lon, lat
    st = Style.preset(style)
    extent = [float(e) for e in extent]
    code = _Code()
    src = _Source(viewer, code)
    if kind in ("map", *FIELD_KINDS):
        if kind == "map" and var not in viewer.ds.variables and var not in viewer._saved:
            raise ValueError(f"{var!r} is an expression, which the Python export does "
                             f"not write yet; draw a field of the file")
        if var not in viewer._spatial_vars() and var not in viewer._saved:
            raise ValueError(f"{var!r} is not a map field: the Python export writes maps")
        _check_colour(colour)
        _single(viewer, code, src, var, time, level, extent, cmap, vmin, vmax, kind, st)
    elif kind == "layers":
        _stack(viewer, code, src,
               _layers.drop_unmatched(viewer, viewer.layer_stack(layers, var), time),
               time, level, extent, st)
    else:
        raise ValueError(f"the Python export writes maps and layer stacks, not "
                         f"{kind!r} plots")
    out = re.sub(r"[^\w.-]+", "_", f"{var}_{viewer.labels[time]}") + ".png"
    code.add(f"fig.savefig({out!r}, dpi={st.dpi})")
    return "\n".join([f"# {var} at {viewer.labels[time]}, drawn again from "
                      f"{viewer.files[0].name}",
                      *code.imports(), "", *code.lines, ""])


# ------------------------------------------------------------- a single field

def _single(viewer, code, src, var, time, level, extent, cmap, vmin, vmax, kind, st):
    from . import viewer as _vmod

    true = viewer._cropped(var, time, level, extent)           # decisions are made on this
    method = kind if kind != "map" else (
        "imshow" if viewer._even(true) else "pcolormesh")
    lon_vals = np.asarray(true[viewer.lon_name].values, dtype=float)
    lat_vals = np.asarray(true[viewer.lat_name].values, dtype=float)
    box = (float(lon_vals.min()), float(lon_vals.max()),
           max(-90.0, float(lat_vals.min())), min(90.0, float(lat_vals.max())))
    central, framed = _frame(box)
    field = src.field(var, time, level, extent)
    if central != 0.0:                          # the data in the map's own frame
        code.add(f"{field} = {field}.assign_coords({viewer.lon_name}="
                 f"{field}.{viewer.lon_name} - {central!r})")
    expr, _ = _palette(code, cmap or "viridis")
    opts = [f"cmap={expr}"] + [f"{k}={v!r}" for k, v in (("vmin", vmin), ("vmax", vmax))
                               if v is not None]
    if method != "contour":
        label = (f"{var} = {viewer._saved[var]}" if var in viewer._saved
                 else _vmod._data.field_label(viewer.ds[var]))
        opts.append('cbar_kwargs={"orientation": "horizontal", "shrink": 0.8, '
                    f'"aspect": 45, "pad": 0.07, "label": {label!r}}}')
    code.add("",
             f"fig = plt.figure(figsize={st.figsize!r}, dpi={st.dpi}, "
             'layout="constrained")',
             f"ax = fig.add_subplot(projection={_crs(central)})",
             f"{field}.plot.{method}(ax=ax, x={viewer.lon_name!r}, y={viewer.lat_name!r}, "
             f"transform={_crs(central)}, {', '.join(opts)})")
    scale = naturalearth.pick("physical", "coastline", _coast_scale(box[1] - box[0]))
    if scale:
        code.add(f'ax.coastlines(resolution="{scale}", linewidth=0.6)')
    code.add("gl = ax.gridlines(draw_labels=True, linewidth=0.3, linestyle='--', "
             "alpha=0.5)",
             "gl.top_labels = gl.right_labels = False",
             "gl.geo_labels = False")
    cell = abs(viewer.lon[1] - viewer.lon[0]) if viewer.lon.size > 1 else 1.0
    if viewer.cyclic and box[1] - box[0] >= 359.0 - 2 * cell:
        code.add("ax.set_global()")
    else:
        code.add(f"ax.set_extent({_lit(tuple(framed))}, crs={_crs(central)})")
    code.add(f"ax.set_title({viewer._title(var, time, level)!r})")


# ----------------------------------------------------------------- layer stack

def _refuse(layer, what: str) -> ValueError:
    return ValueError(f"layer {layer['kind']!r}: {what} is not written to the Python "
                      f"file yet")


def _stack(viewer, code, src, stack, time, level, extent, st) -> None:
    fig_opts = stack["figure"]
    extra = sorted(set(fig_opts) - _FIGURE_OPTIONS)
    if extra:
        raise ValueError(f"figure options {extra} are not written to the Python file yet")
    look = LOOKS[fig_opts.get("look") or "matplotlib"]
    if look["colorbar_style"] != "matplotlib" or fig_opts.get("colorbar_style") not in (
            None, "matplotlib") or look["palette"]:
        raise ValueError("the grads and ferret looks are not written to the Python "
                         "file yet; use the matplotlib look")
    layers = [layer for layer in stack["layers"] if layer["visible"]]
    box = (float(extent[0]), float(extent[1]),
           max(-90.0, float(extent[2])), min(90.0, float(extent[3])))
    if fig_opts.get("projection") == "auto":
        fig_opts = _layers._resolve_auto(fig_opts, box)
    proj_code, src_code, framed, proj, central = _projection(fig_opts, box)
    plate = central is not None
    data_central = proj.proj4_params.get("lon_0", 0.0) if plate else 0.0
    whole = (fig_opts.get("projection") or "PlateCarree") in _layers._WHOLE_GRID \
        or fig_opts.get("extent") == "global"
    lo = float(viewer.lon.min())
    data_extent = (lo, lo + 360.0, -90.0, 90.0) if whole and viewer.cyclic else (
        viewer.home if whole else tuple(extent))

    code.add("",
             f"fig = plt.figure(figsize={st.figsize!r}, dpi={st.dpi}, "
             'layout="constrained")',
             f"ax = fig.add_subplot(projection={proj_code})")
    if any(layer["kind"] in FIELD_KINDS for layer in layers):
        code.add(f"data_crs = {_crs(data_central) if plate else 'ccrs.PlateCarree()'}")
    colorbars: list[dict] = []
    described: list[str] = []
    tagged, was_set = 0, False
    for index, layer in enumerate(layers):
        for entry in colorbars[tagged:]:
            entry["asked"] = was_set
        tagged = len(colorbars)
        was_set = "colorbar" in layer["options"]
        z, alpha = 10 + 10 * index, layer["opacity"]
        kind, spec = layer["kind"], LAYER_KINDS[layer["kind"]]
        opts = {name: _option(layer, name) for name in spec["options"]}
        more = layer["options"].get("mpl", {})
        lvl = _layers._level_of(layer, level)
        if spec["group"] == "field":
            if kind not in FIELD_KINDS:
                raise _refuse(layer, f"the {kind} kind")
            bad = sorted(set(layer["options"]) - _FIELD_OPTIONS)
            if bad:
                raise _refuse(layer, f"options {bad}")
            if opts.get("bands") or opts.get("highlight_every") or opts.get("zero_bold") \
                    or opts.get("highlight_color"):
                raise _refuse(layer, "bands and highlighted contours")
            code.add("")
            _field_layer(viewer, code, src, layer, opts, more, kind, time, level, lvl,
                         data_extent, data_central, z, alpha, colorbars, described)
        elif spec["group"] == "vector":
            raise _refuse(layer, "vector layers")
        elif kind == "gridlines":
            _gridlines(code, opts, z, alpha)
        elif kind == "text":
            _text(viewer, code, opts, time, box, z, alpha)
        elif kind in FEATURE_KINDS:
            _feature(code, opts, box, z, alpha, kind)
        else:
            raise _refuse(layer, f"the {kind} kind")
    for entry in colorbars[tagged:]:
        entry["asked"] = was_set
    unasked = [e for e in colorbars if not e["asked"]]
    colorbars = [e for e in colorbars if e["asked"] or e is unasked[-1]]
    cell = _layers._cell(viewer)
    global_view = viewer.cyclic and box[1] - box[0] >= 359.0 - 2 * cell
    code.add("", *_extent_lines(fig_opts, box, framed, src_code, proj, global_view))
    side = fig_opts.get("colorbar") or "bottom"
    for entry in reversed(colorbars):
        _colorbar(code, entry, side)
    fill = lambda t: _layers.fill_text(t, viewer, time, box)  # noqa: E731
    title = fig_opts.get("title")
    title = fill(title) if title else (
        viewer.labels[time] + (f"\n{' · '.join(reversed(described))}" if described else ""))
    if fig_opts.get("subtitle"):
        title = f"{title}\n{fill(fig_opts['subtitle'])}"
    code.add(f"fig.suptitle({title!r}, fontsize=10)")
    left, right = (fill(t) if t else None for t in (
        fig_opts.get("footnote_left"), fig_opts.get("footnote_right")))
    if left:
        code.add(f'anchor = fig.supxlabel({left!r}, x=0.01, ha="left", fontsize=7)')
        if right:
            code.use("Annotation")
            code.add(f"fig.add_artist(Annotation({right!r}, xy=(0.99, 0.5), "
                     'xycoords=("figure fraction", anchor), ha="right", va="center", '
                     "fontsize=7))")
    elif right:
        code.add(f'fig.supxlabel({right!r}, x=0.99, ha="right", fontsize=7)')


def _plot_args(common: list[str], kw: dict, more: dict) -> str:
    parts = [*common, *(f"{k}={v}" for k, v in kw.items())]
    if more:
        parts.append(f"**{_lit(more)}")
    return ", ".join(parts)


def _field_layer(viewer, code, src, layer, opts, more, kind, time, level, lvl,
                 data_extent, data_central, z, alpha, colorbars, described) -> None:
    mine, viewer = viewer, None
    own, own_time, own_level, _ = _layers._owner(mine, layer, time, level)
    if own is not mine:                      # a field of another open file
        lvl = _layers._level_of(layer, own_level)
        extent = _layers._extent_of(own, {}, data_extent, data_extent)
        src = src.of(own)
    else:
        extent, own_time = data_extent, time
    true = _layers.layer_data(mine, layer, time, level, data_extent if own is mine
                              else extent)
    viewer = own
    shifted_true = _layers._in_frame(viewer, true, data_central)
    field = src.field(layer["var"], own_time, lvl, extent, data_central)
    artist = code.name("artist")
    common = [f"ax=ax, x={viewer.lon_name!r}, y={viewer.lat_name!r}",
              "transform=data_crs", "add_colorbar=False", "add_labels=False"]
    if alpha != 1.0:
        common.append(f"alpha={alpha!r}")
    common.append(f"zorder={z!r}")
    if kind == "contour":
        kw = {"levels": _lit(_levels_of(shifted_true.values, opts)),
              "linewidths": _lit(opts["linewidths"]),
              "linestyles": _lit(opts["linestyles"]),
              "negative_linestyles": _lit(opts["negative_linestyles"])}
        for key in ("vmin", "vmax"):
            if opts[key] is not None:
                kw[key] = _lit(opts[key])
        coloured = bool(opts["cmap"])
        if coloured:
            kw["cmap"] = _palette(code, opts["cmap"])[0]
        else:
            kw["colors"] = _lit(opts["colors"])
        code.add(f"{artist} = {field}.plot.contour({_plot_args(common, kw, more)})")
        if opts["labels"]:
            code.add(f"ax.clabel({artist}, levels=list({artist}.levels), "
                     f"fmt={opts['label_fmt']!r}, fontsize={opts['label_fontsize']!r}, "
                     "inline=True)")
        if opts["colorbar"] and coloured:
            colorbars.append({"artist": artist, "extend": "neither", "filled": False,
                              "label": _layers._field_label(viewer, layer, true, lvl)})
    else:
        name = layer["options"].get("cmap") or "viridis"
        expr, _ = _palette(code, name, bool(opts.get("reverse")), opts.get("under_color"),
                           opts.get("over_color"), opts.get("missing_color"))
        cvar = code.name("cmap")
        code.add(f"{cvar} = {expr}")
        norm = _layers._norm(opts, opts["vmin"], opts["vmax"])
        kw = {"cmap": cvar}
        if opts["robust"]:
            kw["robust"] = "True"
        if opts["center"] is not None:
            kw["center"] = _lit(opts["center"])
        kw["extend"] = _lit(opts["extend"])
        if norm is not None:
            code.use("norms")
            vv = f"vmin={opts['vmin']!r}, vmax={opts['vmax']!r}"
            gamma, thresh = opts["gamma"] or 1.0, opts["linthresh"] or 1.0
            kw["norm"] = {"log": f"LogNorm({vv})",
                          "symlog": f"SymLogNorm(linthresh={thresh!r}, {vv})",
                          "power": f"PowerNorm(gamma={gamma!r}, {vv})"}[opts["norm"]]
        else:
            for key in ("vmin", "vmax"):
                if opts[key] is not None:
                    kw[key] = _lit(opts[key])
        if kind == "contourf":
            kw["levels"] = _lit(_levels_of(shifted_true.values, opts))
            if opts["hatches"]:
                kw["hatches"] = _lit(opts["hatches"])
        elif kind == "pcolormesh":
            kw["shading"] = _lit(opts["shading"])
        elif kind == "imshow":
            kw["interpolation"] = _lit(opts["interpolation"])
        code.add(f"{artist} = {field}.plot.{kind}({_plot_args(common, kw, more)})")
        if kind == "contourf":
            code.add(f"{artist}.set_cmap({artist}.get_cmap().with_extremes("
                     f"under={cvar}.get_under(), over={cvar}.get_over(), "
                     f"bad={cvar}.get_bad()))")
        if opts["colorbar"]:
            colorbars.append({"artist": artist, "extend": opts["extend"], "filled": True,
                              "label": _layers._field_label(viewer, layer, true, lvl),
                              "format": opts["colorbar_format"],
                              "ticks": opts["colorbar_ticks"]})
    tag = f"{layer['file']}:" if layer.get("file") and own is not mine else ""
    described.append(f"{LAYER_KINDS[kind]['label']} {tag}{layer['var']}"
                     + _layers._level_text(viewer, layer["var"], lvl))


def _gridlines(code, opts, z, alpha) -> None:
    code.add(f"gl = ax.gridlines(draw_labels={opts['labels']!r}, color={opts['color']!r}, "
             f"linewidth={opts['linewidth']!r}, linestyle={opts['linestyle']!r}, "
             f"alpha={alpha!r}, zorder={z!r})",
             f"gl.set_zorder({z!r})")
    if opts["dlon"]:
        code.use("np", "mticker")
        code.add("gl.xlocator = mticker.FixedLocator("
                 f"np.arange(-180, 180.1, {opts['dlon']!r}))")
    if opts["dlat"]:
        code.use("np", "mticker")
        code.add("gl.ylocator = mticker.FixedLocator("
                 f"np.arange(-90, 90.1, {opts['dlat']!r}))")
    if opts["labels"]:
        code.add("gl.top_labels = gl.right_labels = False", "gl.geo_labels = False")


def _text(viewer, code, opts, time, box, z, alpha) -> None:
    words = _layers.fill_text(opts["text"], viewer, time, box)
    extra = (f", bbox=dict(facecolor={opts['background']!r}, edgecolor='none', pad=3.0, "
             f"alpha={alpha!r})" if opts["background"] else "")
    code.add(f"ax.text({opts['x']!r}, {opts['y']!r}, {words!r}, transform=ax.transAxes, "
             f"ha={opts['ha']!r}, va={opts['va']!r}, fontsize={opts['fontsize']!r}, "
             f"color={opts['color']!r}, fontweight={opts['weight']!r}, alpha={alpha!r}, "
             f"zorder={z!r}{extra})")


def _feature(code, opts, box, z, alpha, kind) -> None:
    category, name = _NATURAL[kind]
    if opts["resolution"] == "auto":
        opts = {**opts, "resolution": _coast_scale(float(box[1] - box[0]))}
    scale = naturalearth.pick(category, name, opts["resolution"])
    if scale is None:
        code.add(f"# {kind}: not on disk when this was written, left out")
        return
    if kind == "coastlines":
        code.add(f'ax.coastlines(resolution="{scale}", color={opts["color"]!r}, '
                 f"linewidth={opts['linewidth']!r}, alpha={alpha!r}, zorder={z!r})")
        return
    if kind in ("land", "ocean"):
        style = dict(facecolor=opts["facecolor"], edgecolor="none")
    elif kind == "lakes":
        style = dict(facecolor=opts["facecolor"], edgecolor=opts["edgecolor"],
                     linewidth=0.3)
    elif kind in ("borders", "states"):
        style = dict(facecolor="none", edgecolor=opts["color"],
                     linewidth=opts["linewidth"], linestyle=opts["linestyle"])
    else:
        style = dict(facecolor="none", edgecolor=opts["color"],
                     linewidth=opts["linewidth"])
    code.use("cfeature")
    code.add(f'ax.add_feature(cfeature.NaturalEarthFeature("{category}", "{name}", '
             f'"{scale}"), alpha={alpha!r}, zorder={z!r}, '
             + ", ".join(f"{k}={v!r}" for k, v in style.items()) + ")")


def _colorbar(code, entry, side) -> None:
    horizontal = side == "bottom"
    kw = ["ax=ax", f'orientation="{"horizontal" if horizontal else "vertical"}"',
          f"label={entry['label']!r}",
          f"shrink={0.8 if horizontal else 0.9!r}",
          f"aspect={45 if horizontal else 30!r}",
          f"pad={0.06 if horizontal else 0.03!r}"]
    if entry.get("filled", True):
        kw.insert(3, f"extend={entry.get('extend', 'neither')!r}")
    code.add(f"cb = fig.colorbar({entry['artist']}, {', '.join(kw)})")
    ticks = entry.get("ticks")
    if isinstance(ticks, int):
        code.use("mticker")
        code.add(f"cb.locator = mticker.MaxNLocator({ticks})")
    elif isinstance(ticks, list):
        code.add(f"cb.set_ticks({_lit(ticks)})")
    if entry.get("format"):
        code.use("mticker")
        code.add(f"cb.formatter = mticker.FormatStrFormatter({entry['format']!r})")
    code.add("cb.update_ticks()")


__all__ = ["script"]
