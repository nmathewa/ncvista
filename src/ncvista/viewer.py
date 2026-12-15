"""Plain, self-describing netCDF files on one regular lat/lon grid.

`vista` is for output that already lives on a regular
lat/lon grid -- reanalysis, satellite products, anything CF-conventional --
as opposed to gmpas's MPAS path, which samples an *unstructured*
mesh onto pixels via a KD-tree (`viewer.ViewIndex`, ~200 ms per view box).

A regular grid needs none of that: every pixel's value is one index lookup
per axis, so a frame is a subset read plus a gather.

Like `gmpas view`, `vista` takes a file, a list, a glob or a directory, and
presents them as one time axis (`series.expand` decides the order). And
beside the fast map it draws what `xarray.DataArray.plot` would -- a line,
a filled contour, a histogram -- with real axes, for the variables and the
views a map raster cannot show.

`GenericViewer` implements the same public surface `viewer.Viewer` does
(`describe`, `frame`, `overlay`, `probe`, `figure`, `gif`, `netcdf`), plus
`plot`, which `viewer._handler()` serves only to a viewer that has one.
"""

from __future__ import annotations

import io
import math
import re
import sys
import threading
import time as _time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ._base import colour as _colour
from ._base import data as _data
from ._base import derive as _derive
from ._base import jobs as _jobs
from ._base import layers as _layers
from ._base import netcdf, palettes, timing
from ._base import projection as _projection
from ._base import variables as _variables
from ._base.axes import (  # noqa: F401  (recognised here, kept in core)
    _LAT_NAMES,
    _LAT_UNITS,
    _LON_NAMES,
    _LON_UNITS,
    _NOT_GEOGRAPHIC,
    _PRESSURE_UNITS,
    _VERTICAL_NAMES,
    _VERTICAL_STANDARD_NAMES,
    _evidence,
    _find_axis,
    _named_axis,
    _norm_units,
    _weak_axis,
)
from ._base.mesh import EARTH_RADIUS
from ._base.plot import hov_axis as _hov_axis_core
from ._base.raster import target_grid
from ._base.series import LRU_SIZE, expand, label_of
from ._base.viewer import FRAME_MAX_PX, _overlay, _png, _proj_key, _say_big_gif, data_range

#: the sphere a section's distances are measured on: the MPAS one, so a
#: path is as long here as on a run
_EARTH_KM = EARTH_RADIUS / 1000.0

def _pick_role(chosen, dims, where: str, role: str, detect=None):
    """Which dimension fills a role: the user's choice, or detection.

    `"none"` is a real answer and means the role is empty -- a file with no
    time axis is a normal thing, and so is one whose third dimension the user
    wants left alone rather than driving the slider.
    """
    if chosen in (None, ""):
        return next((d for d in sorted(dims) if detect(d)), None) if detect else None
    if chosen == "none":
        return None
    if chosen not in dims:
        raise ValueError(f"{chosen!r} is not a {role} dimension{where}; this file "
                         f"has {sorted(dims)}")
    return chosen


def _is_time(ds, dim: str) -> bool:
    """`data.is_time_coord` -- the MPAS reader's rule, so a file reads the same
    with and without --generic."""
    if dim not in ds.variables:                 # a bare dimension, no coordinate
        return _data.is_time_name(dim)
    var = ds[dim]
    return _data.is_time_coord(dim, var.attrs, var.dtype, var.encoding)


def _nc_is_time(nc, dim: str) -> bool:
    """`_is_time` for a raw netCDF4 dataset, which the scan reads undecoded."""
    if dim not in nc.variables:
        return _data.is_time_name(dim)
    var = nc.variables[dim]
    return _data.is_time_coord(dim, {k: var.getncattr(k) for k in var.ncattrs()})


def _is_vertical(ds, dim: str) -> bool:
    if dim not in ds.variables:
        return dim.lower() in _VERTICAL_NAMES
    var = ds[dim]
    return (str(var.attrs.get("positive", "")).lower() in ("up", "down")
            or str(var.attrs.get("axis", "")).upper() == "Z"
            or str(var.attrs.get("_CoordinateAxisType", "")).lower()
            in ("pressure", "height", "geopotentialheight")
            or str(var.attrs.get("standard_name", "")).lower() in _VERTICAL_STANDARD_NAMES
            or _norm_units(var) in _PRESSURE_UNITS
            or dim.lower() in _VERTICAL_NAMES)


#: how the map is drawn, and the xarray.DataArray.plot kinds beside it
KIND_LABELS = {
    "map": "map (fast raster)",
    "auto": "auto (as xarray)",
    "pcolormesh": "pcolormesh",
    "contourf": "filled contour",
    "contour": "contour",
    "imshow": "imshow",
    "line": "line",
    "step": "step",
    "hist": "histogram",
    "series": "line: time series at point",
    "hovmoller": "Hovmöller (time × lon)",
    "profile": "line: profile at point",
    "section": "vertical section along a path",
    "layers": "layers (composite)",
}
_GRID_KINDS = ("pcolormesh", "contourf", "contour", "imshow")

#: What each plot kind actually uses, so the page can show, hide or disable a
#: control from one table instead of each control deciding for itself. Written
#: here rather than in the page because the answers come from what `plot`,
#: `frame`, `gif` and `netcdf` below really do with each kind.
#:
#: colour  the colormap picker and colour range
#: options the fast map's colour options (bands, extremes): its encoder only
#: pan     pan, zoom, reset view and the graticule: a map on a geographic axis
#: frames  cached palette frames, which is what the top bar's play button plays
#: probe   the clicked point, which the plot is taken at
#: gif     an animated export
#: data    netCDF export
#: data is False almost everywhere here: `netcdf` below exports the Hovmöller
#: only, where the numbers behind the picture are not in the input files
_KIND_MAP = {"colour": True, "options": True, "pan": True, "frames": True,
             "probe": True, "gif": True, "data": False}
_KIND_FIGURE = {**_KIND_MAP, "pan": False, "frames": False}
_KIND_LINE = {**_KIND_FIGURE, "colour": False, "options": False}
KIND_CAPS = {
    "map": _KIND_MAP,
    "auto": _KIND_FIGURE,
    **{k: _KIND_FIGURE for k in _GRID_KINDS},
    "line": _KIND_LINE,
    "step": _KIND_LINE,
    "hist": {**_KIND_LINE, "probe": False},
    "series": _KIND_LINE,
    "profile": _KIND_LINE,
    # its own panel drives it: colour comes from the picker and the range, and
    # the band options the encoder applies are not part of a matplotlib figure
    "hovmoller": {**_KIND_FIGURE, "options": False, "probe": False, "gif": False,
                  "data": True},
    # the same entry as the MPAS page's section (viewer.KIND_CAPS): its own
    # panel sets the path, and the numbers drawn export as netCDF
    "section": {**_KIND_FIGURE, "options": False, "probe": False, "gif": False,
                "data": True},
    # every layer carries its own colours, so the shared picker means nothing
    "layers": {**_KIND_FIGURE, "colour": False, "options": False, "probe": False},
}

#: a non-map variable is read whole to plot it; past this it is refused
PLOT_READ_BYTES = 256 * 1024 * 1024

#: a field reduced over time that reads more than this is asked about first,
#: and then read as a job with progress (`reduce_progress`): all 2,073 steps
#: of a 2-degree grid is 130 MB and runs at once; a year of hourly
#: 0.25-degree fields is 36 GB, minutes of reading, and the user decides
REDUCE_ASK_BYTES = 1 << 30
#: how many reduced fields are kept (each is one float64 grid)
REDUCED_KEPT = 8
#: saved variables one file may hold
SAVED_LIMIT = 50
#: the most one block of an export holds in memory (netcdf_variables writes the
#: rest to disk as it goes)
EXPORT_CHUNK_BYTES = 32 << 20
#: the reduced fields kept are also capped in bytes: one 0.1-degree grid is 290 MB
REDUCED_KEPT_BYTES = 512 << 20
#: words a saved variable may not be named: the expression grammar's, the script
#: language's and the names a script reads a file by
_RESERVED_NAMES = frozenset({
    "hypot", "diff", "slice", "mean", "max", "min", "sum", "std", "median", "sel",
    "isel", "np", "ds", "xr", "metpy", "mpcalc", "numpy", "math", "time", "month",
    "year", "season", "hour", "true", "false", "none", *_derive.METPY})

#: the longer side of a frame asked for with no size, in pixels: a client with
#: no window (an agent, `curl`) is not sent the grid's own 5040 x 2521 at 0.1
#: degrees -- 4.4 MB -- and a grid under this is drawn at its own size
FRAME_DEFAULT_PX = 2048

#: how many steps a point series draws before it has read them all
SERIES_PREVIEW = 100

#: the fast map's colour options and their checking live in `ncvista._base.colour`,
#: the one place both viewers get their colours from; these names stay because
#: the page handler duck-types on `clean_colour` and callers import them
COLOUR_OPTIONS = _colour.OPTIONS
clean_colour = _colour.clean

#: a figure-per-frame GIF renders each step through matplotlib (~0.3 s each)
GIF_FIGURE_FRAMES = 1000

#: one Hovmöller read (a chunk of steps of one file) decodes at most this much
HOV_READ_BYTES = 64 * 1024 * 1024

#: how a Hovmöller is drawn; "auto" picks by size, see GenericViewer._hov_method
HOV_METHODS = ("auto", "contourf", "pcolormesh", "contour")

#: Drawing limits, from rendering a year of hourly 0.25-degree columns (8760 x
#: 1440 = 12.6M cells). A smooth field: imshow 2.9 s / 0.8 GB, filled contour
#: 4.1 s / 0.3 GB, pcolormesh 11.9 s / 1.2 GB. A noisy one -- what hourly
#: precipitation is -- filled contour 28.7 s / 2.1 GB, contour lines 24.4 s /
#: 1.3 GB, imshow 4.8 s. At 2.9M noisy cells filled contour is 4.8 s / 0.5 GB.
#: So "auto" contours only small results and draws the rest with imshow, and an
#: explicit contour or pcolormesh past HOV_RENDER_CELLS is refused, not left to
#: tie up a login node for half a minute. Display only: the values are the same.
HOV_CONTOUR_CELLS = 1_000_000
HOV_RENDER_CELLS = 3_000_000


#: kept as a name: `hovmoller` raises it when a job is superseded, and it is
#: what `jobs.Jobs` catches to end a cancelled read quietly
HovmollerCancelled = _jobs.Cancelled


def _line_kwargs(line: dict | None) -> dict:
    """A line plot's style as matplotlib names it: color, linewidth, linestyle, label."""
    line = line or {}
    return {k: line[k] for k in ("color", "linewidth", "linestyle", "label")
            if line.get(k) not in (None, "")}


def _hov_columns(lon_file: np.ndarray, cyclic: bool, lon0: float, lon1: float):
    """Which columns a longitude range covers, as contiguous file slices.

    Returns (pieces, x). `pieces` are (file_slice, reversed) in ascending-x
    order -- one slice, or two when the range wraps the 0/360 seam, because a
    contiguous read is far cheaper than the integer-sequence read an unsorted
    index list falls back to. `x` is the longitude of every selected column,
    strictly increasing and unwrapped past the seam, so a range from 330 to
    30 reads as 330..390 rather than folding back on itself.

    No interpolation: the columns are the grid's own. On a grid that repeats
    its seam column (0 and 360), a full turn drops the duplicate.
    """
    n = lon_file.size
    descending = n > 1 and lon_file[0] > lon_file[-1]
    asc = lon_file[::-1] if descending else lon_file
    asc = np.asarray(asc, dtype=np.float64)

    def piece(k0: int, k1: int):                       # ascending indices, inclusive
        if descending:
            return slice(n - 1 - k1, n - k0), True
        return slice(k0, k1 + 1), False

    if lon1 <= lon0:
        raise ValueError(f"longitude range {lon0:g}..{lon1:g} must increase")
    if n == 1:
        return [piece(0, 0)], asc.copy()
    step = float(np.median(np.diff(asc)))
    usable = n - 1 if cyclic and asc[-1] - asc[0] >= 360.0 - 0.5 * step else n

    if not cyclic:
        k = np.nonzero((asc >= lon0) & (asc <= lon1))[0]
        if not k.size:
            raise ValueError(f"no grid column between longitude {lon0:g} and {lon1:g}")
        return [piece(int(k[0]), int(k[-1]))], asc[k[0]:k[-1] + 1].copy()

    if lon1 - lon0 >= 360.0 - 0.5 * step:              # the whole circle
        shift = 360.0 * np.floor((lon0 - asc[0]) / 360.0)
        return [piece(0, usable - 1)], asc[:usable] + shift

    lo = asc[0] + np.mod(lon0 - asc[0], 360.0)          # lon0 in the grid's own turn
    hi = lo + (lon1 - lon0)
    shift = lon0 - lo                                   # a multiple of 360
    first = np.nonzero((asc[:usable] >= lo) & (asc[:usable] <= hi))[0]
    second = np.nonzero(asc[:usable] + 360.0 <= hi)[0]
    pieces, xs = [], []
    if first.size:
        pieces.append(piece(int(first[0]), int(first[-1])))
        xs.append(asc[first[0]:first[-1] + 1])
    if second.size:
        pieces.append(piece(int(second[0]), int(second[-1])))
        xs.append(asc[second[0]:second[-1] + 1] + 360.0)
    if not pieces:
        raise ValueError(f"no grid column between longitude {lon0:g} and {lon1:g}")
    return pieces, np.concatenate(xs) + shift


def _fmt_times(values, units: str = "") -> list[str]:
    """Labels for one file's time coordinate, as the slider should print them."""
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.datetime64):
        secs = values.astype("datetime64[s]")
        unit = "m" if np.all(secs.astype(np.int64) % 60 == 0) else "s"
        return [np.datetime_as_string(v, unit=unit).replace("T", " ") for v in secs]
    if values.dtype == object:                                   # cftime
        return [v.strftime("%Y-%m-%d %H:%M") if hasattr(v, "strftime") else str(v)
                for v in values]
    if units:
        return [f"{v} {units}" for v in values]
    return [str(v) for v in values]


def _nearest_along(coords: np.ndarray, targets: np.ndarray, cyclic: bool):
    """(index, inside) of the nearest `coords` entry for every target.

    `coords` ascending. A target further than half a cell beyond either end is
    outside the grid -- it must draw as nothing, not as the edge row smeared
    outwards. On a `cyclic` longitude axis nothing is outside: 370 is 10.
    """
    n = coords.size
    if n == 1:
        return np.zeros(targets.size, int), np.ones(targets.size, bool)
    if cyclic:
        lo = coords[0]
        t = lo + np.mod(targets - lo, 360.0)
        ext = np.append(coords, lo + 360.0)          # the seam, as one more cell
        idx = np.clip(np.searchsorted(ext, t), 1, n)
        left, right = ext[idx - 1], ext[idx]
        near = np.where(t - left <= right - t, idx - 1, idx) % n
        return near, np.ones(targets.size, bool)
    idx = np.clip(np.searchsorted(coords, targets), 1, n - 1)
    left, right = coords[idx - 1], coords[idx]
    near = np.where(targets - left <= right - targets, idx - 1, idx)
    half_lo, half_hi = (coords[1] - coords[0]) / 2, (coords[-1] - coords[-2]) / 2
    inside = (targets >= coords[0] - half_lo) & (targets <= coords[-1] + half_hi)
    return near, inside


def _rotated_grid(ds, lat_name: str, lon_name: str) -> str:
    """What makes these axes rotated or projected coordinates, or "" when they
    are geographic. Read from the CF attributes: the axes' standard names, and
    the grid_mapping a field on them names."""
    names = {str(ds[n].attrs.get("standard_name", "")) for n in (lat_name, lon_name)
             if n in ds.variables}
    if names & {"grid_latitude", "grid_longitude"}:
        return "rotated-pole coordinates (standard_name grid_latitude/grid_longitude)"
    if names & {"projection_x_coordinate", "projection_y_coordinate"}:
        return "projected coordinates (standard_name projection_x/y_coordinate)"
    for da in ds.data_vars.values():
        mapping = da.attrs.get("grid_mapping")
        if not mapping or mapping not in ds.variables:
            continue
        if {lat_name, lon_name} <= set(map(str, da.dims)) or \
                {ds[lat_name].dims[0], ds[lon_name].dims[0]} <= set(map(str, da.dims)):
            kind = str(ds[mapping].attrs.get("grid_mapping_name", ""))
            if kind and kind != "latitude_longitude":
                return f"coordinates of a {kind} grid (grid_mapping {mapping!r})"
    return ""


def _padded(coords: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Indices of `coords` inside [lo, hi], widened by one cell on each side.

    `coords` in file order, ascending or not. A box between two cells takes
    the cells around its centre.
    """
    inside = np.nonzero((coords >= lo) & (coords <= hi))[0]
    if inside.size == 0:
        inside = np.array([int(np.argmin(np.abs(coords - 0.5 * (lo + hi))))])
    first = max(int(inside.min()) - 1, 0)
    last = min(int(inside.max()) + 1, coords.size - 1)
    return np.arange(first, last + 1)


def _overlap_note(files, labels_of) -> str:
    """Files whose times repeat or run backwards, said once on stderr.

    The files are laid end to end in name order. Files that hold different
    fields for the same times (ERA5 split by variable) or that overlap (a
    re-download beside the original) then give every date twice and steps that
    go back in time, which reads as a strange run rather than as two files.
    Nothing is dropped: which file is the right one is the user's call.
    """
    same, back = {}, []
    prev = None
    for f in files:
        got = labels_of.get(f)
        if not got:
            continue
        same.setdefault(tuple(got), []).append(f.name)
        if prev is not None and got[0] <= prev[1]:
            back.append(f"  {f.name} starts at {got[0]}, "
                        f"before {prev[0]} ends at {prev[1]}")
        prev = (f.name, got[-1])
    lines = []
    for names in same.values():
        if len(names) > 1:
            lines.append("  the same times in " + ", ".join(names))
    shown = {n for v in same.values() if len(v) > 1 for n in v}
    lines += [b for b in back if b.split()[0] not in shown]
    if not lines:
        return ""
    return ("ncvista: these files repeat each other's times, so the time axis holds "
            "every date more than once:\n" + "\n".join(lines) +
            "\n  nothing is merged or dropped: open only the files of one series, "
            "e.g. a glob of one variable's files")


class GenericViewer:
    """Same public surface as `viewer.Viewer`, backed by plain netCDF files on
    one regular grid instead of an MPAS mesh + Series.

    Also stands in as its own `series`: the handler reads `series.labels`,
    `series.scanning` and `len(series)`, and here the time axis *is* the
    viewer's -- there is no separate object for it to belong to.
    """

    def __init__(self, paths, background_scan: bool = False,
                 strict: bool = False):
        """Open the files; work out the grid if the file says clearly enough.

        When it does not, the viewer is still constructed -- in a
        **needs-setup** state, holding the dataset and the reason, drawing
        nothing until `configure()` is told which dimensions are which. That
        is deliberate: the page can then come up and ask, where before the
        process exited on the command line and the user was left guessing at
        a file they could not see. `strict=True` restores the old behaviour
        for callers with nobody to ask -- `vista plot`, the library, tests.
        """
        import xarray as xr  # noqa: F401  (the dependency, stated where it is used)

        self.files = expand(paths)
        self._open: OrderedDict[Path, object] = OrderedDict()
        # process-wide and reentrant: see netcdf.LOCK. A dashboard's other
        # sources, and this viewer's own background scan, enter HDF5 too.
        self._lock = netcdf.LOCK
        # `configure` rebuilds the grid under a live server: the background
        # scan and any in-flight frame are reading these attributes.
        self._setup_lock = threading.Lock()
        self._stop_scan = threading.Event()
        self._scan_thread: threading.Thread | None = None

        with self._lock:
            self.ds = self._open_first()
        self.path = self.files[0]

        self.series = self
        self.scanning = False
        self.setup_problem: str | None = None
        self._background_scan = background_scan
        palettes.register()           # cmo.*, ferret.*, grads.* for this viewer's picker
        # pixel -> grid cell for projected views: the inverse projection is
        # 60-500 ms a view, the gather that follows a few ms
        self._proj_index: OrderedDict = OrderedDict()
        #: fields reduced over time, whole grids, by (term, level, steps in the run)
        self._reduced_fields: OrderedDict = OrderedDict()
        # Hovmöller results and the jobs reading them; see hovmoller_progress
        self._hov_jobs = _jobs.Jobs(name="ncvista-hovmoller")
        # big reductions over time, run once they are confirmed (reduce_progress)
        self._reduce_jobs = _jobs.Jobs(name="ncvista-reduce")
        #: saved variables: a name for an expression of the file's fields, for the
        #: session only (never written to the file); see `save_variable`
        self._saved: dict[str, str] = {}

        try:
            self._build_grid()
        except ValueError as exc:
            if strict:
                raise
            self._unconfigured(str(exc))

    @property
    def needs_setup(self) -> bool:
        """Whether the grid is unknown, so nothing may be drawn yet."""
        return self.setup_problem is not None

    def _doubts(self, dims) -> list[str]:
        """Everything about this reading that was a guess, in plain words.

        Not errors -- the file loaded and the map will draw. These are the
        places where drawing it anyway has been wrong before, so the page
        says what it assumed instead of presenting a guess as a reading.
        """
        out = [d for d in (_weak_axis(self.ds, "lat"), _weak_axis(self.ds, "lon")) if d]
        # in the order the slider will actually take them -- `_stack_dims`
        # follows the variable's own dim order, not the alphabet, so naming
        # the wrong one here would be its own small lie
        spatial = self._spatial_vars()
        stack = self._stack_dims(self.ds[spatial[0]]) if spatial else sorted(dims)
        # A dimension with no coordinate variable is how a netCDF *record*
        # axis looks: nobody gave it values. One with a coordinate -- `sigma`,
        # `band` in nanometres -- was described on purpose and is a physical
        # axis. Both are unclassified, but only the bare one has actually been
        # mistaken for a level here, so only it is worth a remark.
        bare = [d for d in stack
                if d not in self._vertical and d not in self.ds.variables]
        if self.time_name is None and bare:
            out.append(
                f"time: no time axis was recognised, and {bare[0]!r} has no "
                f"coordinate values of its own -- which is what a record axis "
                f"looks like. It is driving the level slider and this file is "
                f"being called static. If {bare[0]!r} is time, say so")
        if len(stack) > 1:
            # whatever the reason, data behind a pinned axis cannot be reached
            out.append(
                f"level: {stack[0]!r} drives the level slider, so "
                f"{', '.join(repr(d) for d in stack[1:])} "
                f"{'is' if len(stack) == 2 else 'are'} pinned at 0 and the rest "
                f"of that axis cannot be reached from the map")
        return out

    def setup(self) -> dict:
        """What the page needs to ask which dimension is which.

        Always present, so the panel can also be opened to *correct* a
        confident reading -- the dangerous case is not the file that fails,
        it is the one that draws a plausible wrong map.
        """
        dims = sorted({str(d) for da in self.ds.data_vars.values() for d in da.dims})
        axes = sorted(str(n) for n, v in self.ds.variables.items()
                      if v.ndim == 1 and np.issubdtype(v.dtype, np.number))
        pick = {"type": "choice", "default": ""}
        return {
            "needed": bool(self.needs_setup),
            "problem": self.setup_problem,
            "doubts": list(getattr(self, "setup_doubts", [])),
            "dims": dims,
            "current": {"x": self.lon_name, "y": self.lat_name,
                        "time": self.time_name or "none",
                        "level": next(iter(sorted(self._vertical)), "none")},
            "options": {
                "y": {**pick, "choices": axes,
                      "help": "the 1D coordinate holding latitude"},
                "x": {**pick, "choices": axes,
                      "help": "the 1D coordinate holding longitude"},
                "time": {**pick, "choices": ["none", *dims],
                         "help": "the dimension to step through in time"},
                "level": {**pick, "choices": ["none", *dims],
                          "help": "the dimension the level slider drives"},
            },
        }

    def _unconfigured(self, problem: str) -> None:
        """Hold the dataset without a grid, and remember why."""
        self.setup_problem = problem
        self.setup_doubts = []
        self.lat_name = self.lon_name = self.lat_dim = self.lon_dim = ""
        self.time_name = None
        self._vertical = set()
        self.lat = self.lon = np.zeros(0)
        self._lat_file = self._lon_file = np.zeros(0)
        self._lat_flip = self._lon_flip = False
        self.cyclic = False
        self.nx = self.ny = 0
        self.home = (-180.0, 180.0, -90.0, 90.0)
        self._counts, self._labels_of = {}, {}
        self._steps, self.labels = [], []

    def _build_grid(self, mapping: dict | None = None) -> None:
        """Work out the grid, from the file or from what the user chose.

        Everything downstream -- the raster, the time axis, the level slider
        -- is derived here, so this is also what `configure` re-runs when a
        mapping is corrected.
        """
        # Pointed at a glob of three thousand files, a message about "the lat
        # coordinate" leaves the user no way to tell which one was files[0].
        where = f" in {self.path.name}"
        chosen = mapping or {}
        if not chosen:
            # say what the file is, rather than that it has no latitude
            grid = {str(v.attrs.get("standard_name", "")): str(n)
                    for n, v in self.ds.variables.items()}
            if "grid_latitude" in grid and "grid_longitude" in grid:
                try:
                    _find_axis(self.ds, "lat", where)
                except ValueError:
                    raise ValueError(
                        f"{self.path.name} is on a rotated-pole grid "
                        f"({grid['grid_latitude']!r}, {grid['grid_longitude']!r}): its "
                        f"coordinates are not geographic latitude and longitude, so "
                        f"it cannot be drawn on a map yet. Regrid it to a regular "
                        f"lat/lon grid first (for example `cdo remapbil,r360x180 in.nc "
                        f"out.nc`).") from None
        if chosen.get("y"):
            self.lat_name, self.lat_dim = _named_axis(self.ds, chosen["y"], "lat", where)
        else:
            self.lat_name, self.lat_dim = _find_axis(self.ds, "lat", where)
        if chosen.get("x"):
            self.lon_name, self.lon_dim = _named_axis(self.ds, chosen["x"], "lon", where)
        else:
            self.lon_name, self.lon_dim = _find_axis(self.ds, "lon", where)
        rotated = _rotated_grid(self.ds, self.lat_name, self.lon_name)
        if rotated:
            raise ValueError(
                f"{self.lat_name!r} and {self.lon_name!r}{where} are {rotated}, not "
                f"geographic latitude and longitude: on a map they would be drawn in "
                f"the wrong place. Regrid the file to a regular lat/lon grid first "
                f"(for example `cdo remapbil,r360x180 in.nc out.nc`)."
            )
        if self.lat_dim == self.lon_dim:
            raise ValueError(
                f"{self.lat_name!r} and {self.lon_name!r} share the dimension "
                f"{self.lat_dim!r}{where}: that is a list of points (a station file "
                f"or an unstructured mesh), not a grid. The lat/lon reader needs lat "
                f"and lon on separate axes."
            )
        dims = {str(d) for da in self.ds.data_vars.values() for d in da.dims}
        dims -= {self.lat_dim, self.lon_dim}
        self.time_name = _pick_role(chosen.get("time"), dims, where, "time",
                                    lambda d: _is_time(self.ds, d))
        if chosen.get("level"):
            self._vertical = {_pick_role(chosen["level"], dims, where, "level")}
        else:
            self._vertical = {d for d in dims if _is_vertical(self.ds, d)}
        self._vertical -= {self.time_name}

        lat = np.asarray(self.ds[self.lat_name].values, dtype=np.float64)
        lon = np.asarray(self.ds[self.lon_name].values, dtype=np.float64)
        self._lat_file, self._lon_file = lat, lon
        # canonical ascending order; file order is recovered at read time
        self._lat_flip = lat.size > 1 and lat[0] > lat[-1]
        self._lon_flip = lon.size > 1 and lon[0] > lon[-1]
        self.lat = lat[::-1] if self._lat_flip else lat
        self.lon = lon[::-1] if self._lon_flip else lon
        step = float(np.median(np.diff(self.lon))) if self.lon.size > 1 else 360.0
        # covers the whole circle (with or without a repeated seam column)
        self.cyclic = self.lon.size > 1 and (self.lon[-1] - self.lon[0] + step
                                             >= 360.0 - 0.5 * step)

        # The browser sizes its box off nx/ny and asks for frames at that
        # density; frames are then sampled onto exactly the pixels asked for,
        # so the box and the data agree whatever the grid's spacing.
        self.nx = self.lon.size
        self.ny = self.lat.size
        self.home = (float(self.lon.min()), float(self.lon.max()),
                     float(self.lat.min()), float(self.lat.max()))

        self._counts = {self.files[0]: self._count(self.ds)}
        self._labels_of = {self.files[0]: self._labels_in(self.ds)}
        self._steps, self.labels = self._axis()
        self.setup_problem = None
        self.setup_doubts = [] if chosen else self._doubts(dims)

        if self._background_scan and len(self.files) > 1:
            self.scanning = True
            self._stop_scan.clear()
            self._scan_thread = threading.Thread(target=self._scan, daemon=True)
            self._scan_thread.start()
        elif len(self.files) > 1:
            # `configure` stopped the old scan by setting this; left set, the
            # new scan returns at once and every file but the first counts
            # as one step
            self._stop_scan.clear()
            self._scan()

    def stop_scan(self, timeout: float = 30.0) -> None:
        """Stop the background step count and wait for it to let go.

        The scan reads `lat_name`, `time_name` and the file list as it goes,
        so anything that rebuilds those has to wait for it -- and so does
        anything about to write netCDF beside a live viewer.
        """
        self._stop_scan.set()
        thread, self._scan_thread = self._scan_thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        self.scanning = False

    def configure(self, mapping: dict) -> None:
        """Adopt a dimension mapping chosen by the user, and rebuild.

        Also the way a *wrong* detection is corrected, so it has to work on a
        viewer that is already drawing: the scan is stopped, the grid rebuilt,
        and every cached frame thrown away, because each one was sampled
        against the axes this is replacing.

        On a bad mapping the old grid is left exactly as it was -- a rejected
        form must not leave the viewer less usable than before it was opened.
        """
        with self._setup_lock:
            self.stop_scan()
            keep = {k: getattr(self, k) for k in
                    ("lat_name", "lon_name", "lat_dim", "lon_dim", "time_name",
                     "_vertical", "lat", "lon", "_lat_file", "_lon_file",
                     "_lat_flip", "_lon_flip", "cyclic", "nx", "ny", "home",
                     "_counts", "_labels_of", "_steps", "labels",
                     "setup_problem")}
            try:
                self._build_grid(mapping)
            except Exception:
                for k, v in keep.items():
                    setattr(self, k, v)
                raise
            self._hov_jobs.stop(timeout=5.0)
            self._reduce_jobs.stop(timeout=5.0)
            self._reduced_fields.clear()     # built on the old axes
            with self._lock:                 # frames were cut against old axes
                for ds in self._open.values():
                    ds.close()
                self._open.clear()

    # -- files and the time axis ----------------------------------------

    def _open_first(self):
        """The first file that opens, reporting (not hiding) any that do not.

        Caller must hold `self._lock`. The same policy as `Series._open_first`,
        for the same reason: a half-written newest file must not end the run.
        """
        problems = []
        while self.files:
            try:
                ds = self._dataset(self.files[0], check=False)
            except Exception as exc:
                problems.append(f"  {self.files.pop(0).name}: {exc}")
                continue
            if problems:
                print(f"ncvista: skipped {len(problems)} unreadable file(s):\n"
                      + "\n".join(problems), file=sys.stderr)
            return ds
        raise OSError("no readable file among those matched:\n" + "\n".join(problems))

    def _dataset(self, path: Path, check: bool = True):
        """Caller must hold `self._lock`. Every file but the first is checked
        against the first one's grid before any of it is used: two files that
        merely share variable names would otherwise draw one on the other's
        coordinates without complaint."""

        if path in self._open:
            self._open.move_to_end(path)
            return self._open[path]
        ds = netcdf.open_any(path, decode_timedelta=False)
        if check:
            problem = self._grid_problem(ds.sizes, ds[self.lat_name].values
                                         if self.lat_name in ds.variables else None,
                                         ds[self.lon_name].values
                                         if self.lon_name in ds.variables else None)
            tname = self.time_name
            if not problem:
                tname, problem = self._time_in(
                    {str(d) for da in ds.data_vars.values()
                     if {self.lat_dim, self.lon_dim} <= set(da.dims) for d in da.dims},
                    lambda d: _is_time(ds, d), ds.variables)
            if problem:
                ds.close()
                raise ValueError(f"{path.name}: {problem}")
            if tname != self.time_name:
                ds = ds.rename({tname: self.time_name})
        self._open[path] = ds
        while len(self._open) > LRU_SIZE:
            _, old = self._open.popitem(last=False)
            old.close()
        return ds

    def _time_in(self, dims, is_time, names=()) -> tuple[str | None, str]:
        """This file's time dimension, and a problem if it has none.

        Resolved per file, not taken from the first: across the ERA5/CDS
        changeover one glob holds files stepping along `time` and files
        stepping along `valid_time`, and a file read by the first one's name
        was counted as a single step -- its other steps silently gone. A
        file with no recognisable time axis, or more than one candidate, is
        reported rather than guessed at.

        `dims` are the dimensions of the file's gridded variables only: a
        `time` that nothing on the grid steps along is not this file's time
        axis. `names` are all its variables, to catch a rename that would
        collide.
        """
        if self.time_name is None or self.time_name in dims:
            return self.time_name, ""
        found = [d for d in sorted(dims)
                 if d not in (self.lat_dim, self.lon_dim) and is_time(d)]
        if len(found) == 1:
            if self.time_name in names:
                return None, (f"steps along {found[0]!r}, but also has a variable "
                              f"named {self.time_name!r}")
            return found[0], ""
        if not found:
            return None, (f"no time dimension, where {self.path.name} steps "
                          f"along {self.time_name!r}")
        return None, (f"no {self.time_name!r} dimension, and more than one "
                      f"that could be time: {found}")

    def _grid_problem(self, sizes, lat, lon) -> str:
        if lat is None or lon is None:
            return f"no {self.lat_name}/{self.lon_name} coordinate, unlike {self.path.name}"
        if (sizes.get(self.lat_dim) != self._lat_file.size
                or sizes.get(self.lon_dim) != self._lon_file.size):
            return (f"grid is {sizes.get(self.lat_dim)}x{sizes.get(self.lon_dim)}, "
                    f"but {self.path.name} is {self._lat_file.size}x{self._lon_file.size}")
        if not (np.allclose(np.asarray(lat, float), self._lat_file, atol=1e-4)
                and np.allclose(np.asarray(lon, float), self._lon_file, atol=1e-4)):
            return f"same shape as {self.path.name}, but different coordinates"
        return ""

    def _count(self, ds) -> int:
        return int(ds.sizes[self.time_name]) if self.time_name in ds.sizes else 1

    def _labels_in(self, ds) -> list[str] | None:
        """Real time labels for one open file; None to fall back to its name."""
        if self.time_name is None or self.time_name not in ds.sizes:
            return None
        if self.time_name not in ds.variables:
            return None
        var = ds[self.time_name]
        return _fmt_times(var.values, str(var.attrs.get("units", ""))
                          if not np.issubdtype(var.dtype, np.datetime64) else "")

    def _axis(self):
        steps, labels = [], []
        for path in self.files:
            n = self._counts.get(path, 1)
            known = self._labels_of.get(path)
            base = label_of(path)
            for i in range(n):
                steps.append((path, i))
                if known and i < len(known):
                    labels.append(known[i])
                elif self.time_name and self.time_name not in self.ds.variables \
                        and len(self.files) == 1:
                    labels.append(f"step {i}")
                else:
                    labels.append(base if n == 1 else f"{base} +{i}")
        return steps, labels

    def _scan(self) -> None:
        """Count steps, read time labels and check the grid of every file.

        netCDF4 directly, like `Series._scan`: a dimension length and one 1D
        coordinate need none of xarray's decoding. The lock is taken per file
        so a frame request waits for one file's read, not the whole scan. A
        file on a different grid is dropped from the axis and named on stderr.
        """
        import cftime
        import netCDF4

        counts, labels, dropped = dict(self._counts), dict(self._labels_of), []
        for path in self.files:
            if self._stop_scan.is_set():
                return              # reconfigured or closing: this axis is stale
            if path in counts:
                continue
            if netcdf.is_zarr(path):
                problem = self._scan_zarr(path, counts, labels)
                if problem:
                    dropped.append(f"  {path.name}: {problem}")
                continue
            try:
                with self._lock, netCDF4.Dataset(path) as nc:
                    nc.set_auto_mask(False)
                    sizes = {k: len(v) for k, v in nc.dimensions.items()}
                    problem = self._grid_problem(
                        sizes,
                        nc[self.lat_name][:] if self.lat_name in nc.variables else None,
                        nc[self.lon_name][:] if self.lon_name in nc.variables else None)
                    if problem:
                        dropped.append(f"  {path.name}: {problem}")
                        continue
                    tname, problem = self._time_in(
                        {d for v in nc.variables.values()
                         if {self.lat_dim, self.lon_dim} <= set(v.dimensions)
                         for d in v.dimensions},
                        lambda d: _nc_is_time(nc, d), nc.variables)
                    if problem:
                        dropped.append(f"  {path.name}: {problem}")
                        continue
                    counts[path] = sizes[tname] if tname else 1
                    if tname in nc.variables:
                        tv = nc[tname]
                        units = getattr(tv, "units", "")
                        if " since " in units:
                            dates = cftime.num2date(tv[:], units,
                                                    getattr(tv, "calendar", "standard"))
                            labels[path] = _fmt_times(np.asarray(dates, dtype=object))
                        else:
                            labels[path] = _fmt_times(tv[:], units)
            except Exception as exc:
                dropped.append(f"  {path.name}: {exc}")
        if dropped:
            print(f"ncvista: left {len(dropped)} file(s) out of the time axis:\n"
                  + "\n".join(dropped), file=sys.stderr)
            keep = set(counts)
            self.files = [f for f in self.files if f in keep]
        self._counts, self._labels_of = counts, labels
        self._steps, self.labels = self._axis()
        note = _overlap_note(self.files, labels)
        if note:
            print(note, file=sys.stderr)
        self.scanning = False

    def _scan_zarr(self, path, counts: dict, labels: dict) -> str:
        """`_scan` for a Zarr store, read through xarray with times left
        undecoded, as the netCDF scan reads them: its step count and labels
        into `counts` and `labels`, or the problem that keeps it out."""
        import cftime

        try:
            with netcdf.open_any(path, decode_times=False) as ds:
                problem = self._grid_problem(
                    dict(ds.sizes),
                    ds[self.lat_name].values if self.lat_name in ds.variables else None,
                    ds[self.lon_name].values if self.lon_name in ds.variables else None)
                if problem:
                    return problem
                tname, problem = self._time_in(
                    {str(d) for da in ds.data_vars.values()
                     if {self.lat_dim, self.lon_dim} <= set(da.dims) for d in da.dims},
                    lambda d: _is_time(ds, d), ds.variables)
                if problem:
                    return problem
                counts[path] = int(ds.sizes[tname]) if tname else 1
                if tname in ds.variables:
                    tv = ds[tname]
                    units = str(tv.attrs.get("units", ""))
                    values = np.asarray(tv.values)
                    if " since " in units:
                        dates = cftime.num2date(values, units,
                                                tv.attrs.get("calendar", "standard"))
                        labels[path] = _fmt_times(np.asarray(dates, dtype=object))
                    else:
                        labels[path] = _fmt_times(values, units)
        except Exception as exc:
            return str(exc)
        return ""

    def __len__(self) -> int:
        return len(self._steps)

    @property
    def steps(self) -> int:
        """How many timesteps, across every file -- a count, as it always was."""
        return len(self._steps)

    @property
    def title(self) -> str:
        first = self.files[0].name
        return first if len(self.files) == 1 else f"{first}  +{len(self.files) - 1} more"

    def stop_jobs(self, timeout: float = 30.0) -> None:
        """Cancel every Hovmöller job and wait for it to let go of its files.

        A job reads on its own thread; left running past its viewer -- a
        server shutting down, a test finishing -- it keeps entering HDF5 while
        whatever runs next may be writing a file without the lock.
        """
        self._hov_jobs.stop(timeout)
        self._reduce_jobs.stop(timeout)

    def close(self) -> None:
        self.stop_jobs()
        self.stop_scan()
        with self._lock:
            for ds in self._open.values():
                ds.close()
            self._open.clear()

    def _read(self, var: str, step: int):
        """One step of `var`, lazy. Caller must hold `self._lock`."""
        if not -len(self._steps) <= step < len(self._steps):
            raise IndexError(f"time={step} out of range ({len(self._steps)} steps)")
        path, local = self._steps[step]
        ds = self._dataset(path, check=path != self.files[0])
        if var not in ds:
            raise KeyError(f"{var!r} not in {path.name}")
        da = ds[var]
        if self.time_name in da.dims:
            da = da.isel({self.time_name: local})
        return da

    # -- variables -------------------------------------------------------

    def _spatial_vars(self) -> list[str]:
        return [name for name, da in self.ds.data_vars.items()
                if self.lat_dim in da.dims and self.lon_dim in da.dims]

    # -- saved variables: a name for an expression ------------------------------

    def saved_variables(self) -> dict:
        """The saved variables: name -> the expression each stands for."""
        return dict(self._saved)

    def _is_expression(self, var) -> bool:
        """Whether `var` is a saved variable or an expression of map fields."""
        try:
            _derive.parse(self._expand(var), self._spatial_vars())
        except KeyError:
            return False
        return True

    def _expand(self, var):
        """The expression a saved variable stands for; anything else as it is. A
        saved name is used whole: every read below works on the expression, so a
        saved variable gives exactly the numbers the same expression gives."""
        return self._saved.get(var, var) if isinstance(var, str) else var

    def save_variable(self, name: str, expr: str) -> dict:
        """Keep `expr` under `name` for this session, as a variable of the page: in
        the variable list, in layers and scripts, in the exports. Held in memory
        only -- the file is never written. Saving a name again replaces it.

        An expression of the file's own fields (the derive box's forms), a field
        reduced over time included: that reduction is built once, on first use,
        and kept (`_reduced`), so stepping through time is as quick as for a
        variable of the file. A saved variable is used whole, not inside another
        expression: write the full expression to combine it. Raises ValueError."""
        name, expr = str(name or "").strip(), str(expr or "").strip()
        if not re.fullmatch(r"[A-Za-z_]\w{0,63}", name):
            raise ValueError(f"name={name!r}: a saved variable's name is a letter or _ "
                             f"then letters, digits or _ (at most 64), so a script can "
                             f"write it")
        if name.lower() in {str(n).lower() for n in self.ds.variables}:
            raise ValueError(f"{name!r} is already a variable of this file; choose "
                             f"another name")
        if name.lower() in _RESERVED_NAMES or re.fullmatch(r"data\d+", name.lower()):
            raise ValueError(f"{name!r} is a word the expressions and scripts use; "
                             f"choose another name")
        if not expr:
            raise ValueError("expr is needed: an expression of the file's fields, "
                             "e.g. sst - sst.mean('time')")
        if name not in self._saved and len(self._saved) >= SAVED_LIMIT:
            raise ValueError(f"at most {SAVED_LIMIT} saved variables; delete one first")
        for word in re.findall(r"[A-Za-z_]\w*", expr):
            if word in self._saved or word == name:
                raise ValueError(f"{word!r} is a saved variable, and a saved variable is "
                                 f"used whole, not inside another: write the full "
                                 f"expression ({self._saved.get(word, expr)})")
        try:
            plan = _derive.parse(expr, self._spatial_vars())
        except KeyError as exc:
            raise ValueError(f"{expr}: {exc.args[0]}") from None
        if not self.scanning:
            for term in _derive.terms(plan):
                try:
                    _derive.steps_for(term[3], self.labels)
                except KeyError as exc:
                    raise ValueError(f"{term[4]}: {exc.args[0]}") from None
        self._check_level(expr, 0)
        self._saved[name] = expr
        return self._saved_row(name, expr)

    def delete_variable(self, name: str) -> dict:
        """Forget a saved variable. Raises ValueError for one that is not."""
        name = str(name or "").strip()
        if name not in self._saved:
            have = ", ".join(self._saved) or "none"
            raise ValueError(f"{name!r} is not a saved variable (saved: {have})")
        del self._saved[name]
        return {"deleted": name, "saved": dict(self._saved)}

    def _saved_row(self, name: str, expr: str) -> dict:
        """A saved variable as `describe` lists a variable. Its levels are those of
        the fields it uses: the file's level axis when they share one, none when
        they do not agree (the same rule as the derive box)."""
        plan = _derive.parse(expr, self._spatial_vars())
        names = self._spatial_vars()
        used = list(dict.fromkeys(
            n for n in (_derive.resolve(w, names)
                        for w in re.findall(r"[A-Za-z_]\w*", expr)) if n))
        owners = [(n, self._stack_dims(self.ds[n])) for n in used]
        owners = [(n, stack) for n, stack in owners if stack]
        levels, dim, extra, pinned = 1, "", {}, []
        if owners:
            first, stack = owners[0]
            size = int(self.ds[first].sizes[stack[0]])
            if all(s[0] == stack[0] and int(self.ds[n].sizes[s[0]]) == size
                   for n, s in owners):
                levels, dim, pinned = size, stack[0], stack[1:]
                extra = self._level_values(dim)
        return {"name": name, "label": f"{name} = {expr}", "units": "",
                "units_source": "", "static": False, "levels": levels, **extra,
                "dim": dim, "pinned": pinned, "spatial": True,
                "kinds": self.kinds(name),
                # a saved variable: the page marks it and offers to delete it
                "saved": True, "derived": expr,
                "reduces": bool(_derive.terms(plan))}

    def _level_values(self, dim: str) -> dict:
        """The level axis's own values, when the file gives it a numeric
        coordinate: what lets a level be asked for as 850 rather than as 5."""
        coord = self.ds.variables.get(dim)
        if coord is None or coord.ndim != 1 or coord.size > 200 \
                or not np.issubdtype(coord.dtype, np.number):
            return {}
        values = [float(v) for v in np.asarray(coord.values, dtype=float)]
        if not all(np.isfinite(values)):
            return {}
        return {"level_values": values, "level_units": str(coord.attrs.get("units", ""))}

    def _about(self, level: int):
        """What a MetPy calculation needs to know (derive.evaluate's `about`):
        a field's units -- the file's, else the models' tables by its GRIB
        code -- and the level axis's value and units at `level`."""
        def about(what):
            if isinstance(what, tuple):
                dim = what[1]
                listed = self._level_values(dim) if dim in self.ds.dims else {}
                if not listed or not 0 <= level < len(listed["level_values"]):
                    raise KeyError(f"{dim!r} is not a level axis with values in this "
                                   f"file, so it cannot be the pressure")
                return listed["level_values"][level], listed["level_units"]
            attrs = _variables.filled(what, dict(self.ds[what].attrs))
            return str(attrs.get("units", ""))
        return about

    def _expr_units(self, expr: str) -> str:
        """The units of an expression of fields when they are certain, else "".

        A field, its step difference, and a sum or difference of fields that
        share their units (a field less its time mean, `sst - sst.mean('time')`)
        keep them. A number on either side (`sst - 273.15` is no longer kelvin),
        a product or a quotient, and a MetPy result say nothing.
        """
        try:
            plan = _derive.parse(self._expand(expr), self._spatial_vars())
        except (KeyError, ValueError):
            return ""
        about = self._about(0)

        def units(part):
            if isinstance(part, str):
                return str(about(part))
            if isinstance(part, tuple) and part and part[0] == "reduced" \
                    and isinstance(part[1], str) and part[2] != "sum":
                return str(about(part[1]))
            return None                          # a number, or something derived
        form = plan[0]
        if form in ("field", "diff"):
            return units(plan[1]) or ""
        if form == "hypot":
            a, b = units(plan[1]), units(plan[2])
        elif form == "binary" and plan[1] in "+-":
            a, b = units(plan[2]), units(plan[3])
        else:
            return ""
        return a if a and a == b else ""

    def _stack_dims(self, da) -> list[str]:
        """Every axis of `da` that is not lat, lon or time, vertical first.

        The browser has one level slider. A vertical axis is what it is for,
        so one is put first when the file marks it; anything else -- an
        ensemble member, a band -- follows and is held at 0.
        """
        rest = [str(d) for d in da.dims
                if d not in (self.lat_dim, self.lon_dim, self.time_name)]
        return sorted(rest, key=lambda d: d not in self._vertical)

    def _check_level(self, var: str, level: int) -> None:
        """Refuse a level that the field asked for does not have. An
        expression has the levels of its deepest field: `t - t2m` at level 3
        is t's level 3 against t2m, which has none and is read as it is."""
        shown, var = var, self._expand(var)
        names = [var] if var in self.ds.data_vars else \
            [n for n in re.findall(r"[A-Za-z_]\w*", var) if n in self.ds.data_vars]
        most = 1
        for name in names:
            stack = self._stack_dims(self.ds[name])
            if stack:
                most = max(most, int(self.ds[name].sizes[stack[0]]))
        if not -most <= int(level) < most:
            have = "has no levels" if most == 1 else f"has levels 0 to {most - 1}"
            raise ValueError(f"level {level} is outside {shown!r}: it {have}")

    def _check_box(self, extent) -> tuple[float, float, float, float]:
        """`extent` as (west, east, south, north), refused when it is not one
        or when it holds none of this file's grid -- so an answer about a box
        is about data in that box."""
        try:
            west, east, south, north = (float(v) for v in extent)
        except (TypeError, ValueError):
            raise ValueError("extent is four numbers: west, east, south, north") from None
        if not all(np.isfinite([west, east, south, north])):
            raise ValueError("extent is four finite numbers: west, east, south, north")
        if not (west < east and south < north):
            raise ValueError(f"extent {west:g},{east:g},{south:g},{north:g} is not a box: "
                             f"it is west, east, south, north, with west < east and "
                             f"south < north")
        lon0, lon1, lat0, lat1 = self.home
        dlat = abs(float(self.lat[1] - self.lat[0])) / 2 if self.lat.size > 1 else 0.0
        dlon = abs(float(self.lon[1] - self.lon[0])) / 2 if self.lon.size > 1 else 0.0
        on_lat = south <= lat1 + dlat and north >= lat0 - dlat
        # a grid that does not wrap is cut in its own longitudes, so the box
        # is too: -170 on a 0..360 regional grid is not 190
        on_lon = self.cyclic or (east >= lon0 - dlon and west <= lon1 + dlon)
        if not (on_lat and on_lon):
            raise ValueError(f"no data in the box {west:g},{east:g},{south:g},{north:g}: "
                             f"this file covers longitude {lon0:g} to {lon1:g} and "
                             f"latitude {lat0:g} to {lat1:g}")
        return west, east, south, north

    def _pick_levels(self, da, level: int):
        """Index the stacking axes away: the slider's by `level`, the rest at 0."""
        picks = {d: (level if k == 0 else 0) for k, d in enumerate(self._stack_dims(da))}
        for dim, idx in picks.items():
            n = da.sizes[dim]
            if not -n <= idx < n:
                raise IndexError(f"{dim}={idx} out of range for {da.name!r} (size {n})")
        return da.isel(picks) if picks else da

    def kinds(self, name: str) -> list[str]:
        """What `plot` can draw for this variable, first entry the default."""
        if name in self._saved or name not in self.ds.variables:
            # an expression of map fields, saved or typed: the map, its value at a
            # point through the steps (the series), and layers
            _derive.parse(self._expand(name), self._spatial_vars())
            return ["map", *(["series"] if len(self._steps) > 1 else []), "layers"]
        da = self.ds[name]
        if self.lat_dim in da.dims and self.lon_dim in da.dims:
            out = ["map", *_GRID_KINDS, "hist"]
            if (self.time_name in da.dims or len(self.files) > 1) and len(self._steps) > 1:
                out.append("series")
                out.append("hovmoller")
            if self._stack_dims(da):
                out.append("profile")
                out.append("section")
            out.append("layers")
            return out
        nd = da.ndim
        if nd == 0:
            return ["auto"]
        if nd == 1:
            return ["auto", "line", "step", "hist"]
        if nd == 2:
            return ["auto", *_GRID_KINDS, "line", "hist"]
        return ["auto", "hist"]

    def describe(self) -> dict:
        variables = []
        for name, da in self.ds.data_vars.items():
            spatial = self.lat_dim in da.dims and self.lon_dim in da.dims
            stack = self._stack_dims(da)
            attrs = _variables.filled(str(name), dict(da.attrs))
            variables.append({
                "name": name,
                # a long name or units the file leaves out, by its GRIB code
                "label": _data.field_label(da, attrs),
                "units": str(attrs.get("units", "")),
                "units_source": attrs.get("units_source", ""),
                "static": not (self.time_name and self.time_name in da.dims)
                          and len(self.files) == 1,
                # the slider drives the first stacking axis, the rest are
                # held at 0 -- the same contract as viewer.Viewer.describe
                "levels": int(da.sizes[stack[0]]) if spatial and stack else 1,
                **(self._level_values(stack[0]) if spatial and stack else {}),
                "dim": stack[0] if spatial and stack else "",
                "pinned": stack[1:] if spatial else [],
                "spatial": spatial,
                "kinds": self.kinds(name),
            })
        variables.sort(key=lambda v: (not v["spatial"], v["static"], v["name"]))
        for name, expr in self._saved.items():       # after the file's own, marked
            try:
                variables.append(self._saved_row(name, expr))
            except (KeyError, ValueError):           # its fields went with a remap
                continue
        return {
            "file": self.title,
            "mesh": self.path.name,        # not read by the frontend; kept for the contract
            "cells": int(self.nx * self.ny),
            "regional": not self.cyclic,
            "coverage": 100.0,
            "files": len(self.files),
            "steps": len(self._steps),
            "labels": self.labels,
            # what the file calls its axes: `.sel(valid_time=...)`, and a
            # place as `.sel(latitude=..., longitude=..., method="nearest")`
            "time_dim": self.time_name or "",
            # (only an axis with its own coordinate can be picked by value)
            "lat_dim": self.lat_dim if self.lat_name == self.lat_dim else "",
            "lon_dim": self.lon_dim if self.lon_name == self.lon_dim else "",
            "scanning": self.scanning,
            "axes": {"lon": self._axis_info(self._lon_file, self.lon_name),
                     "lat": self._axis_info(self._lat_file, self.lat_name)},
            "home": list(self.home),
            "nx": self.nx,
            "ny": self.ny,
            **_colour.description(),
            # the page's projection select; see `frame(proj=...)`
            "projections": list(_projection.PAGE_CHOICES),
            "kind_labels": KIND_LABELS,
            "kind_caps": KIND_CAPS,
            "layer_schema": _layers.schema(),
            # a layer may be an expression of fields: `_cropped` evaluates one
            "layer_expressions": True,
            # and a field may be reduced over time (`_reduced`), a derived
            # one too: hypot(u10, v10).mean('time')
            "time_statistics": True,
            "reduce_expressions": True,
            "setup": self.setup(),
            "variables": variables,
            **self._datasets_meta(),
        }

    def _datasets_meta(self) -> dict:
        """Which files are open beside this one, for a script's `b.t2m` and the page's
        file selector; nothing when one file is open (the page is then as it was)."""
        if len(self.peers) < 2:
            return {}
        info = {}
        for ident, other in self.peers.items():
            info[ident] = {"num": other.num, "file": Path(str(other.path)).name,
                           "spatial": other._spatial_vars(),
                           "levels": other._level_counts(),
                           "steps": len(other._steps), "labels": list(other.labels),
                           "first": other.labels[0] if other.labels else "",
                           "last": other.labels[-1] if other.labels else ""}
        return {"datasets": list(self.peers), "dataset_info": info,
                "ident": self.ident, "dataset_num": self.num,
                "dataset_rows": self.dataset_rows()}

    def dataset_rows(self) -> list[dict]:
        """One compact row per open file (SHOW DATA): number, id, file name, grid,
        variable count, first and last time label, steps, and whether it is the
        file on the page."""
        rows = []
        for ident, other in (self.peers or {self.ident or "": self}).items():
            labels = list(other.labels)
            rows.append({"num": other.num, "id": ident,
                         "file": Path(str(other.path)).name,
                         "grid": [int(other.ny), int(other.nx)],
                         "variables": len(other.ds.data_vars),
                         "first": labels[0] if labels else "",
                         "last": labels[-1] if labels else "",
                         "steps": len(other._steps),
                         "primary": other is self})
        return rows

    # -- map frames ------------------------------------------------------

    def _term_cost(self, term: tuple) -> tuple[int, int]:
        """(steps, bytes) a term reads: every step it picks, the whole grid
        at the file's own precision."""
        steps = _derive.steps_for(term[3], self.labels)
        names = _derive.fields(term[1]) if _derive.derived(term) else [term[1]]
        item = sum(np.dtype(self.ds[n].dtype).itemsize for n in names)
        return len(steps), len(steps) * self.lat.size * self.lon.size * item

    def reduce_cost(self, var: str, level: int) -> dict:
        """What drawing `var` would read for its fields reduced over time that
        are not built yet: {"steps", "bytes", "done"}."""
        var = self._expand(var)
        try:
            plan = _derive.parse(var, self._spatial_vars())
        except KeyError:
            return {"steps": 0, "bytes": 0, "done": True}
        steps = size = 0
        for term in _derive.terms(plan):
            if (term[4], int(level), len(self._steps)) in self._reduced_fields:
                continue
            n, b = self._term_cost(term)
            steps, size = steps + n, size + b
        return {"steps": steps, "bytes": size, "done": steps == 0}

    def reduce_progress(self, var: str, level: int, go: bool = False) -> dict:
        """Where building `var`'s reductions over time stands: "done", "ask"
        (bigger than REDUCE_ASK_BYTES and not confirmed, with what it would
        read), or "running" with [steps read, steps]. `go` confirms and
        starts it as a job; polling it never blocks."""
        if self.scanning:
            raise ValueError("this run's time axis is still being read; ask again "
                             "in a moment")
        var = self._expand(var)
        try:
            cost = self.reduce_cost(var, level)
        except KeyError as exc:
            raise ValueError(str(exc.args[0])) from None
        if cost["done"]:
            return {"state": "done"}
        if cost["bytes"] >= REDUCE_ASK_BYTES and not go:
            return {"state": "ask", "steps": cost["steps"], "bytes": cost["bytes"]}
        terms = _derive.terms(_derive.parse(var, self._spatial_vars()))

        def work(progress, cancel, publish=None):
            done = 0
            for term in terms:
                n = self._term_cost(term)[0]
                self._reduced(term, level, progress=lambda i, d=done: progress(d + i),
                              cancel=cancel, confirmed=True)
                done += n
            return True

        return self._reduce_jobs.progress(("reduce", var, int(level), len(self._steps)),
                                          cost["steps"], work)

    def reduce_cancel(self, var: str, level: int) -> bool:
        """Stop building `var`'s reductions: the user moved on."""
        var = self._expand(var)
        return self._reduce_jobs.cancel(("reduce", var, int(level), len(self._steps)))

    def _reduced(self, term: tuple, level: int, progress=None, cancel=None,
                 confirmed: bool = False):
        """A field reduced over time (`derive.reduced`): the whole grid in the
        file's own order, float64, with the file's coordinates and no time
        axis. Read one step at a time, so it costs two grids of memory however
        many steps it covers; built once for a term and level, and kept.

        One bigger than REDUCE_ASK_BYTES is built only `confirmed`, as the job
        `reduce_progress` starts, which passes `progress(steps read)` and a
        `cancel` event checked between steps."""
        _, name, how, picks, text = term
        if self.scanning:
            raise ValueError("this run's time axis is still being read; ask again "
                             "in a moment")
        try:
            steps = _derive.steps_for(picks, self.labels)
        except KeyError as exc:
            raise ValueError(f"{text}: {exc.args[0]}") from None
        key = (text, int(level), len(self._steps))
        got = self._reduced_fields.get(key)
        if got is not None:
            self._reduced_fields.move_to_end(key)
            return got

        def field(var, step):
            with self._lock:
                da = self._pick_levels(self._read(var, step), level)
                return da.transpose(self.lat_dim, self.lon_dim).load()

        def one(step):
            if not _derive.derived(term):
                return field(name, step)
            # a derived field is computed at each step, then reduced, in
            # float64 as `_cropped` computes one
            read = []

            def operand(var, s):
                read.append(field(var, s))
                return np.asarray(read[-1].values, dtype=np.float64)
            values = _derive.evaluate(name, step, operand, about=self._about(level))
            return read[0].copy(data=values)

        if not confirmed:
            n, size = self._term_cost(term)
            if size >= REDUCE_ASK_BYTES:
                raise ValueError(f"{text} reads {n:,} steps, about {size / 2**30:.1f} "
                                 f"GB: it runs once it is confirmed")
        first = one(steps[0])

        def each():
            for i, s in enumerate(steps):
                if cancel is not None and cancel.is_set():
                    raise _jobs.Cancelled()
                yield np.asarray((first if i == 0 else one(s)).values, dtype=np.float64)
                if progress is not None:
                    progress(i + 1)
        values = _derive.accumulate(how, each())
        got = first.drop_vars([c for c in first.coords if c not in first.dims]) \
                   .astype(np.float64).copy(data=values)
        got.name = text                      # its units are the field's own
        if _derive.derived(term):
            got.attrs = {}                     # ... or, derived, not an operand's
        self._reduced_fields[key] = got
        # a count and a byte cap: one 0.1-degree grid is 290 MB, eight are not kept
        while len(self._reduced_fields) > REDUCED_KEPT or (
                len(self._reduced_fields) > 1 and sum(
                    f.nbytes for f in self._reduced_fields.values()) > REDUCED_KEPT_BYTES):
            self._reduced_fields.popitem(last=False)
        return got

    def _gather(self, var, step, level, rows, cols) -> np.ndarray:
        """Values at ascending-order (rows x cols) grid indices.

        Reads only the bounding window of what is asked for, in the file's
        own order, then gathers -- a zoomed view of a global grid does not
        read the globe.
        """
        var = self._saved.get(var, var)
        frow = (self.lat.size - 1 - rows) if self._lat_flip else rows
        fcol = (self.lon.size - 1 - cols) if self._lon_flip else cols
        if var not in self.ds.data_vars:
            plan = _derive.parse(var, self._spatial_vars())
            return _derive.evaluate(
                plan, step, lambda name, s: self._gather(name, s, level, rows, cols),
                lambda term: self._reduced(term, level).values[np.ix_(frow, fcol)],
                self._about(level))
        r0, r1 = int(frow.min()), int(frow.max()) + 1
        c0, c1 = int(fcol.min()), int(fcol.max()) + 1
        with self._lock:
            da = self._pick_levels(self._read(var, step), level)
            window = da.isel({self.lat_dim: slice(r0, r1), self.lon_dim: slice(c0, c1)})
            arr = np.asarray(window.transpose(self.lat_dim, self.lon_dim).values,
                             dtype=np.float64)
        return arr[np.ix_(frow - r0, fcol - c0)]

    def _gather_points(self, var, step, level, rows, cols) -> np.ndarray:
        """Values at paired ascending-order (row, col) indices: `_gather` for
        a projected view, whose pixels are not a lat x lon product."""
        var = self._saved.get(var, var)
        frow = (self.lat.size - 1 - rows) if self._lat_flip else rows
        fcol = (self.lon.size - 1 - cols) if self._lon_flip else cols
        if var not in self.ds.data_vars:
            plan = _derive.parse(var, self._spatial_vars())
            return _derive.evaluate(
                plan, step,
                lambda name, s: self._gather_points(name, s, level, rows, cols),
                lambda term: self._reduced(term, level).values[frow, fcol],
                self._about(level))
        r0, r1 = int(frow.min()), int(frow.max()) + 1
        c0, c1 = int(fcol.min()), int(fcol.max()) + 1
        with self._lock:
            da = self._pick_levels(self._read(var, step), level)
            window = da.isel({self.lat_dim: slice(r0, r1), self.lon_dim: slice(c0, c1)})
            arr = np.asarray(window.transpose(self.lat_dim, self.lon_dim).values,
                             dtype=np.float64)
        return arr[frow - r0, fcol - c0]

    def _projected_index(self, extent, nx, ny, proj):
        """(rows, cols, on_grid) for every pixel of a projected view: the grid
        cell each pixel centre falls in, by the same nearest-along-each-axis
        rule as the lon/lat raster. Pixels off the map or beyond a regional
        grid are off the grid."""
        key = (tuple(float(v) for v in extent), nx, ny, _proj_key(proj))
        got = self._proj_index.get(key)
        if got is not None:
            self._proj_index.move_to_end(key)
            return got
        lon, lat, on = _projection.projected_lonlat(
            _projection.make_crs(*proj), extent, nx, ny)
        lon, lat = np.where(on, lon, 0.0), np.where(on, lat, 0.0)
        cols, col_in = _nearest_along(self.lon, self._lon_as_filed(lon), self.cyclic)
        rows, row_in = _nearest_along(self.lat, lat, False)
        got = (rows, cols, (on & row_in & col_in).reshape(ny, nx))
        self._proj_index[key] = got
        while len(self._proj_index) > 8:
            self._proj_index.popitem(last=False)
        return got

    def _raster_projected(self, var, step, level, extent, nx, ny, proj):
        """`_raster_masked` for a projected view; row 0 is the bottom row."""
        rows, cols, on_grid = self._projected_index(extent, nx, ny, proj)
        img = np.full((ny, nx), np.nan)
        flat = on_grid.ravel()
        if flat.any():
            img.ravel()[flat] = self._gather_points(var, step, level,
                                                    rows[flat], cols[flat])
        return img, on_grid

    @staticmethod
    def clean_colour(colour) -> dict:
        """The fast map's colour options, checked (see `clean_colour`)."""
        return clean_colour(colour)

    def _raster(self, var, step, level, extent, nx, ny) -> np.ndarray:
        return self._raster_masked(var, step, level, extent, nx, ny)[0]

    def _raster_masked(self, var, step, level, extent, nx, ny):
        """`_raster`, and which pixels fall on the grid at all -- so a colour for
        missing cells paints NaN data but never the area beyond a regional grid."""
        """The field sampled onto exactly the (ny, nx) pixels of `extent`.

        Row 0 is the southernmost row, as `_png` expects. Pixels beyond a
        regional grid are NaN, so they draw transparent. Earlier this returned
        the grid's own cells inside the box instead, and the browser stretched
        that over the whole box it had asked for -- which is 1.4x the window,
        so at the default global view the data sat ~30 degrees off the
        coastlines and every map started out wrong.
        """
        lon_t, lat_t = target_grid(tuple(extent), nx, ny)
        cols, col_in = _nearest_along(self.lon, lon_t, self.cyclic)
        rows, row_in = _nearest_along(self.lat, lat_t, False)
        img = np.full((ny, nx), np.nan)
        on_grid = row_in[:, None] & col_in[None, :]
        if not (row_in.any() and col_in.any()):
            return img, on_grid
        vals = self._gather(var, step, level, rows[row_in], cols[col_in])
        img[np.ix_(row_in, col_in)] = vals
        return img, on_grid

    def _slice(self, var: str, time: int, level: int, extent) -> np.ndarray:
        """The grid's own cells inside `extent`, ascending, at native resolution."""
        lon_min, lon_max, lat_min, lat_max = extent
        j = np.nonzero((self.lon >= lon_min) & (self.lon <= lon_max))[0]
        i = np.nonzero((self.lat >= lat_min) & (self.lat <= lat_max))[0]
        if not (i.size and j.size):
            return np.full((1, 1), np.nan)
        return self._gather(var, time, level, i, j)

    def frame(self, var, time, level, extent, cmap, vmin, vmax,
              nx=None, ny=None, compress=1, colour=None, meta=None, proj=None):
        """A map frame. With no `colour` options this is `viewer._png`, byte for
        byte; with them, `palettes.encode`, and `meta["colorbar"]` describes
        the bar the page should draw beside it. With `proj`, (name, params)
        from `ncvista._base.projection`, `extent` is in that projection's units."""
        var = self._expand(var)
        nx, ny = self.frame_size(nx, ny, extent, proj)
        if vmin is not None and vmax is not None and vmin > vmax:
            raise ValueError(f"vmin ({vmin:g}) is above vmax ({vmax:g})")
        if var in self.ds.variables and var not in self._spatial_vars():
            # no colour range for a plain plot; 0..1 is an unused placeholder
            return self.plot(var, time, level, "auto", extent, nx, ny), 0.0, 1.0
        if var not in self.ds.variables:
            # a derive-box expression; one it cannot read says which forms it can
            _derive.parse(var, self._spatial_vars())
        self._check_level(var, level)

        if proj is not None:
            img, on_grid = self._raster_projected(var, time, level, extent, nx, ny, proj)
            if not clean_colour(colour):
                lo, hi = self._range(img, vmin, vmax)
                if meta is not None:
                    meta["data_range"] = data_range(img)
                return _png(img, cmap, lo, hi, compress), lo, hi
        elif not clean_colour(colour):
            # the plain path does not need the mask, so it does not build one
            img = self._raster(var, time, level, extent, nx, ny)
            lo, hi = self._range(img, vmin, vmax)
            if meta is not None:
                meta["data_range"] = data_range(img)
            return _png(img, cmap, lo, hi, compress), lo, hi

        else:
            img, on_grid = self._raster_masked(var, time, level, extent, nx, ny)
        lo, hi = _colour.centred(*self._range(img, vmin, vmax), colour, vmin, vmax)
        if meta is not None:
            meta["data_range"] = data_range(img)
        return _colour.frame_png(img, cmap, lo, hi, compress, colour,
                                 outside=~on_grid, meta=meta), lo, hi

    @staticmethod
    def _axis_info(values, name: str) -> dict:
        """One grid axis as the file holds it, index 0 first: where it starts and
        ends, how many points, the step between them (signed, along the file's
        order) and whether the points are evenly spaced."""
        v = np.asarray(values, dtype=np.float64)
        info = {"name": name, "count": int(v.size),
                "first": float(v[0]) if v.size else None,
                "last": float(v[-1]) if v.size else None,
                "step": None, "order": "single", "regular": True}
        if v.size > 1:
            d = np.diff(v)
            step = float(np.median(d))
            info.update(step=step, order="increasing" if step > 0 else "decreasing",
                        regular=bool(np.all(np.abs(d - step) <= 1e-3 * abs(step))))
        return info

    def box_cells(self, extent) -> dict:
        """The grid cells whose centres are in `extent` -- the ones `extreme`,
        `stats` and the netCDF export count -- as how many along each axis and
        where they start and end: lon from west to east, lat from south to north."""
        west, east, south, north = self._check_box(extent)
        lon, lat = np.asarray(self.lon, float), np.asarray(self.lat, float)
        east_of = np.mod(lon - west, 360.0) if self.cyclic else lon - west
        in_lon = (east_of >= 0) & (east_of <= east - west)
        in_lat = (lat >= south) & (lat <= north)

        def axis(values, mask, mid, key):
            if not mask.any():          # a box inside one cell: the nearest, as the export
                away = np.abs(values - mid)
                mask = away == away.min()
            picked = values[mask]
            if key == "lon" and self.cyclic:
                picked = np.sort(np.mod(picked - west, 360.0) + west)
            step = float(np.median(np.diff(picked))) if picked.size > 1 else None
            return {"count": int(picked.size), "start": float(picked[0]),
                    "end": float(picked[-1]), "step": step}

        return {"lon": axis(lon, in_lon, 0.5 * (west + east), "lon"),
                "lat": axis(lat, in_lat, 0.5 * (south + north), "lat")}

    def frame_size(self, nx=None, ny=None, extent=None, proj=None) -> tuple[int, int]:
        """The pixel size a map frame of `extent` is drawn at.

        As asked when both are; one asked for gives the other from the extent's
        shape. With neither, the shape is the extent's own -- a frame covers its
        extent exactly, so a size of another shape would squash it -- in degrees
        (the lon/lat map is plain), or in the projection's units with `proj`.
        The resolution is the grid's own -- a cell is at least a pixel -- raised
        to at least 512 pixels on the longer side so a small region is a picture,
        and held to FRAME_DEFAULT_PX. Always within 16 to FRAME_MAX_PX a side, as
        a request is (`viewer._px`), so what a client is told and what it is drawn
        at cannot differ. Without an extent: the grid's own shape.
        """
        if extent is None:
            shrink = min(1.0, FRAME_DEFAULT_PX / max(self.nx, self.ny))
            wide = nx or max(1, round(self.nx * shrink))
            high = ny or max(1, round(self.ny * shrink))
        else:
            west, east, south, north = (float(v) for v in extent)
            span_x, span_y = east - west, north - south
            aspect = span_x / span_y if span_x > 0 and span_y > 0 else 1.0
            if nx and ny:
                wide, high = nx, ny
            elif nx or ny:
                wide, high = (nx, nx / aspect) if nx else (ny * aspect, ny)
            else:
                long = 1024.0 if proj is not None else self._native_long(span_x, span_y)
                wide, high = (long, long / aspect) if aspect >= 1 else (long * aspect, long)
        return (int(np.clip(round(wide), 16, FRAME_MAX_PX)),
                int(np.clip(round(high), 16, FRAME_MAX_PX)))

    def _native_long(self, span_x: float, span_y: float) -> float:
        """Pixels along the longer side of a box of this many degrees at the
        grid's finest step, a cell at least a pixel: at least 512, at most
        FRAME_DEFAULT_PX."""
        steps = [abs(float(np.median(np.diff(axis))))
                 for axis in (self.lon, self.lat) if axis.size > 1]
        step = min(steps) if steps else 1.0
        around = span_x >= 360.0 - 0.5 * step          # the whole circle: no extra cell
        native = max(span_x, span_y) / step + (0 if around else 1)
        return min(native * max(1, math.ceil(512 / native)), FRAME_DEFAULT_PX)

    @staticmethod
    def plot_size(width, height) -> tuple[int, int]:
        """The pixel size `plot` draws at: as asked, within 200-4000 by 150-3000."""
        return int(np.clip(width, 200, 4000)), int(np.clip(height, 150, 3000))

    @staticmethod
    def _range(img, vmin, vmax) -> tuple[float, float]:
        if vmin is not None and vmax is not None:
            lo, hi = vmin, vmax
        else:
            finite = img[np.isfinite(img)]
            lo = vmin if vmin is not None else (
                float(np.percentile(finite, 2)) if finite.size else 0.0)
            hi = vmax if vmax is not None else (
                float(np.percentile(finite, 98)) if finite.size else 1.0)
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi

    #: /api/frame and /api/overlay accept `proj`; see viewer._proj_params
    supports_projection = True

    def overlay(self, extent, nx=None, ny=None, proj=None) -> bytes:
        crs = None if proj is None else _projection.make_crs(*proj)
        nx, ny = self.frame_size(nx, ny, extent, proj)    # the frame's own size by default
        return _overlay(extent, nx, ny, crs=crs)

    def projected_home(self, name: str, params: dict | None = None) -> dict:
        """The grid framed in a projection, as `viewer.Viewer.projected_home`;
        a grid around the whole circle counts as the full 360 degrees."""
        lon0, lon1, lat0, lat1 = self.home
        box = (lon0, lon0 + 360.0, lat0, lat1) if self.cyclic else self.home
        name, params, extent = _projection.home_view(
            name, params, box, _projection.box_coverage(box))
        return {"proj": name, "extent": list(extent),
                "plon": params.get("central_longitude"),
                "plat": params.get("central_latitude"),
                "psp": list(params["standard_parallels"])
                if "standard_parallels" in params else None}

    def unproject(self, proj, x: float, y: float, tol: float) -> dict:
        """Projected (x, y) back to lon/lat; `on` is False off the map."""
        lon, lat, on = _projection.unproject(_projection.make_crs(*proj), [x], [y], tol)
        return {"lon": float(lon[0]), "lat": float(lat[0]), "on": bool(on[0])}

    def _lon_as_filed(self, lon):
        """Longitudes moved by whole turns into the grid's own range: a region
        filed as 200..250 is asked about as -160..-110 by a projection, and by
        anyone who writes longitudes the other way round. A grid around the
        whole circle wraps in `_nearest_along` already."""
        lon = np.asarray(lon, dtype=np.float64)
        if self.cyclic:
            return lon
        mid = 0.5 * (float(self.lon[0]) + float(self.lon[-1]))
        return mid + np.mod(lon - mid + 180.0, 360.0) - 180.0

    def _point(self, lon: float, lat: float) -> tuple[int, int]:
        """Ascending (row, col) of the cell nearest a point, or an error off-grid."""
        cols, col_in = _nearest_along(self.lon, self._lon_as_filed([float(lon)]),
                                      self.cyclic)
        rows, row_in = _nearest_along(self.lat, np.array([float(lat)]), False)
        if not (row_in[0] and col_in[0]):
            raise ValueError(f"({lat:g}, {lon:g}) is outside the grid")
        return int(rows[0]), int(cols[0])

    def probe(self, lon, lat, var, time, level):
        self._check_level(var, level)
        try:
            i, j = self._point(lon, lat)
        except ValueError:
            return {"cell": -1, "lon": float(lon), "lat": float(lat), "value": float("nan")}
        value = float(self._gather(var, time, level, np.array([i]), np.array([j]))[0, 0])
        return {"cell": i * self.lon.size + j,
                "lon": round(float(self.lon[j]), 4),
                "lat": round(float(self.lat[i]), 4),
                "value": value}

    def extreme(self, var, time, level, extent, what="max") -> dict:
        """The largest (or smallest) value in `extent`, and where it is."""
        from ._base.viewer import _extreme

        if what not in ("max", "min"):
            raise ValueError(f"{what!r} is not max or min")
        self._check_level(var, level)
        west, east, south, north = extent = self._check_box(extent)
        da = self._cropped(var, time, level, extent).transpose(self.lat_dim, self.lon_dim)
        values = np.asarray(da.values, dtype=np.float64)
        lon, lat = np.meshgrid(np.asarray(da[self.lon_name].values, float),
                               np.asarray(da[self.lat_name].values, float))
        # the crop is padded by a cell for drawing; an answer is about the box:
        # the cells whose centres are in it, else (a box inside one cell) the
        # cell nearest its middle
        east_of = np.mod(lon - west, 360.0) if self.cyclic else lon - west
        inside = (east_of >= 0) & (east_of <= east - west) & (lat >= south) & (lat <= north)
        if not inside.any():
            mid = (lon - 0.5 * (west + east)) ** 2 + (lat - 0.5 * (south + north)) ** 2
            inside = mid == mid.min()
        return _extreme(values, np.isfinite(values) & inside, lon, lat, what)

    def _map_cells(self, var, time, level, extent):
        """One step's cells whose centres are in `extent`, with their own
        values and coordinates; the cell nearest the middle of a box inside one
        cell. Named for the variable (an expression gets a name netCDF takes)."""
        self._check_level(var, level)
        west, east, south, north = extent = self._check_box(extent)
        da = self._cropped(var, time, level, extent)
        lat = np.asarray(da[self.lat_name].values, float)
        lon = np.asarray(da[self.lon_name].values, float)
        east_of = np.mod(lon - west, 360.0) if self.cyclic else lon - west
        in_lon = (east_of >= 0) & (east_of <= east - west)
        in_lat = (lat >= south) & (lat <= north)
        if not in_lon.any():
            away = np.abs(lon - 0.5 * (west + east))
            in_lon = away == away.min()
        if not in_lat.any():
            away = np.abs(lat - 0.5 * (south + north))
            in_lat = away == away.min()
        da = da.isel({self.lat_dim: np.flatnonzero(in_lat),
                      self.lon_dim: np.flatnonzero(in_lon)})
        name = re.sub(r"\W+", "_", str(var)).strip("_") or "field"
        da = da.rename(name)
        if var not in self.ds.data_vars:
            da.attrs = {"long_name": str(var),
                        **({"expression": self._saved[var]} if var in self._saved else {})}
        return da

    def stats(self, var, time, level, extent) -> dict:
        """The count, mean, standard deviation and range of the cells whose
        centres are in `extent`, one step and level.

        The mean and standard deviation come twice, named for what they are:
        `area_weighted` (each cell by cos(latitude), the cell's share of the
        sphere on a regular grid) and `unweighted` (each cell alike, as
        xarray's .mean() gives). Both are population statistics (ddof 0) over
        the cells that hold a value; a cell with none is counted in `missing`.
        """
        da = self._map_cells(var, time, level, extent)
        da = da.transpose(self.lat_dim, self.lon_dim)
        values = np.asarray(da.values, dtype=np.float64)
        weights = np.broadcast_to(
            np.cos(np.radians(np.asarray(da[self.lat_name].values, float)))[:, None],
            values.shape)
        ok = np.isfinite(values)
        out: dict = {"var": str(var), "time": int(time), "level": int(level),
                     "extent": [float(v) for v in self._check_box(extent)],
                     "shape": {"lat": int(values.shape[0]), "lon": int(values.shape[1])},
                     "cells": int(values.size), "valid": int(ok.sum()),
                     "missing": int(values.size - ok.sum())}
        if not ok.any():
            return {**out, "mean": None, "std": None, "min": None, "max": None}
        x, w = values[ok], weights[ok]
        mean = float(x.mean())
        std = float(x.std())
        if w.sum() > 0:
            wmean = float((w * x).sum() / w.sum())
            wstd = float(np.sqrt((w * (x - wmean) ** 2).sum() / w.sum()))
        else:                           # a box that is only the pole's own row
            wmean = wstd = None
        return {**out,
                "mean": {"area_weighted": wmean, "unweighted": mean},
                "std": {"area_weighted": wstd, "unweighted": std},
                "min": float(x.min()), "max": float(x.max()),
                "note": "population statistics (ddof 0) over cells that hold a "
                        "value; area_weighted uses cos(latitude)"}

    def profile_at_point(self, lon, lat, var, time) -> dict:
        """The clicked grid point's column, in the shape the MPAS viewer answers
        with. The level coordinate is the file's own when it has one."""
        from ._base.viewer import profile_body

        if var not in self.ds.data_vars:
            if not self._is_expression(var):
                raise ValueError(f"{var!r} is not a map variable, so it has no profile "
                                 f"at a point")
            label = str(var)
            i, j = self._point(lon, lat)
            da = self._profile_expr(var, int(time), lon, lat)
        else:
            first = self.ds[var]
            if not (self.lat_dim in first.dims and self.lon_dim in first.dims):
                raise ValueError(f"{var!r} is not on the lat/lon grid, so it has no "
                                 f"profile at a point")
            label = _data.field_label(self.ds[var])
            i, j = self._point(lon, lat)
            da = self._profile_at(var, int(time), lon, lat)
        dim = str(da.dims[0])
        coord = self.ds[dim] if dim in self.ds.variables else None
        numeric = coord is not None and np.issubdtype(coord.dtype, np.number)
        levels = np.asarray(coord.values, dtype=np.float64) if numeric \
            else np.arange(da.sizes[dim], dtype=np.float64)
        down = numeric and dim in self._vertical and (
            str(coord.attrs.get("positive", "")).lower() == "down"
            or _norm_units(coord) in _PRESSURE_UNITS)
        prof = {"dim": dim,
                "axis": str(coord.attrs.get("long_name", dim)) if numeric
                else f"{dim} index",
                "axis_units": str(coord.attrs.get("units", "")) if numeric else "index",
                "down": down, "levels": levels,
                "values": np.asarray(da.values, dtype=np.float64)}
        point = {"cell": i * self.lon.size + j, "lon": round(float(self.lon[j]), 4),
                 "lat": round(float(self.lat[i]), 4)}
        return profile_body(point, label, self.labels[int(time)], prof)

    def series_at_point(self, lon, lat, var, level=0, blocking=False) -> dict:
        """The clicked grid point's value at every step, as the page wants it.

        The same shape the MPAS viewer answers with, through the same runner:
        a count while it reads, the numbers when it is done.
        """
        expr = self._expand(var)
        derived = expr not in self.ds.data_vars       # an expression, saved or typed
        if derived:
            try:
                _derive.parse(expr, self._spatial_vars())
            except KeyError as exc:
                raise ValueError(f"{var!r} is not a map variable, nor an expression of "
                                 f"them, so it has no series at a point: "
                                 f"{exc.args[0]}") from None
        elif var not in self._spatial_vars():
            raise ValueError(f"{var!r} is not a map variable, so it has no "
                             f"series at a point")
        i, j = self._point(lon, lat)              # raises off-grid, with the point
        key = ("series", expr, i, j, int(level))

        def work(progress, cancel, publish=None):
            # The step axis is provisional while the scan counts files, and a
            # series read against it would be the wrong length; wait, as the
            # MPAS side does.
            while self.scanning:
                if cancel is not None and cancel.is_set():
                    raise _jobs.Cancelled()
                _time.sleep(0.05)
            if derived:        # each field's own series, then the expression over them
                return self._expr_series(expr, lon, lat, int(level), progress, cancel)
            n = len(self._steps)
            # A strided pass first, for the same reason the MPAS side has one:
            # the shape is legible long before every file has been opened.
            first = None
            if publish is not None and n > 2 * SERIES_PREVIEW:
                stride = np.unique(np.linspace(0, n - 1, SERIES_PREVIEW).astype(int))
                first = self._series_values(var, lon, lat, int(level),
                                            steps=stride, cancel=cancel)
                publish(first)
            return self._series_values(var, lon, lat, int(level), progress=progress,
                                       cancel=cancel, known=first)

        total = len(self.files)
        found = (self._hov_jobs.result(key, total, work) if blocking
                 else self._hov_jobs.peek(key))
        if found is None:
            state = {"state": "running", **self._hov_jobs.progress(key, total, work)}
            partial = state.pop("partial", None)
            if partial is not None:
                state.update(preview=True, **self._series_body(i, j, var, partial))
            return state
        return {"state": "done", **self._series_body(i, j, var, found)}

    def _series_body(self, i: int, j: int, var: str, found) -> dict:
        """The series as the page wants it; a preview's gaps come through as
        null, which the chart draws as unread rather than as missing.

        Labels come from the viewer's own step axis, not from the values, so a
        preview and the full series describe the same moments.
        """
        values = np.asarray(found, dtype=float)
        labels = list(self.labels)
        if values.size != len(labels):
            raise ValueError("the time axis changed while the series was read; "
                             "ask again")
        return {"cell": i * self.lon.size + j,
                "lon": round(float(self.lon[j]), 4),
                "lat": round(float(self.lat[i]), 4),
                "label": _data.field_label(self.ds[var]) if var in self.ds.data_vars
                else str(var),
                "labels": labels,
                "values": [None if not np.isfinite(v) else float(v) for v in values]}

    # -- Hovmöller: time x longitude, averaged over a latitude band ---------

    def _hov_spec(self, var: str, level: int, band, lons=None, steps=None) -> dict:
        """Resolve a Hovmöller request to grid indices, or refuse it by name.

        Everything downstream -- the reads, the job key, the size estimate --
        works from these resolved indices, never from the floats asked for, so
        two bands that select the same rows are the same Hovmöller.
        """
        if self.scanning:
            raise ValueError(
                "the time axis is still being counted across the files; a "
                "Hovmöller over steps whose numbering is about to change would "
                "mix them up -- try again when the scan finishes"
            )
        if var not in self.ds.data_vars and self._is_expression(var):
            what = f" ({self._saved[var]})" if var in self._saved else ""
            raise ValueError(f"{var!r} is an expression{what}"
                             f"; a Hovmöller is of a variable of the file: take it of "
                             f"the underlying variable(s). A map, layers and the series "
                             f"at a point work for an expression")
        if var not in self._spatial_vars():
            raise ValueError(f"{var!r} is not on the map, so it has no Hovmöller")
        lat0, lat1 = (float(v) for v in band)
        if not lat1 >= lat0:
            raise ValueError(f"latitude band {lat0:g}..{lat1:g} must not decrease")
        rows = np.nonzero((self._lat_file >= lat0) & (self._lat_file <= lat1))[0]
        if not rows.size:
            raise ValueError(f"no grid row between latitude {lat0:g} and {lat1:g}")
        if lons is None:
            lons = (float(self.lon.min()), float(self.lon.min()) + 360.0) if self.cyclic \
                else (float(self.lon.min()), float(self.lon.max()))
        pieces, x = _hov_columns(self._lon_file, self.cyclic,
                                 float(lons[0]), float(lons[1]))

        n = len(self._steps)
        a, b = (0, n - 1) if steps is None else (int(steps[0]), int(steps[1]))
        if not 0 <= a <= b < n:
            raise ValueError(f"steps {a}..{b} are outside 0..{n - 1}")
        if b - a < 1:
            raise ValueError(
                f"a Hovmöller needs at least two time steps, and steps {a}..{b} "
                f"are {b - a + 1}" + (" (this run has one step: use the map)"
                                      if n < 2 else "; widen the step range"))
        snapshot = tuple(self._steps[a:b + 1])     # a plain list slice: atomic

        estimate = len(snapshot) * x.size * 8
        if estimate > self._hov_jobs.cache.budget:
            raise ValueError(
                f"{len(snapshot)} steps x {x.size} longitudes is "
                f"~{estimate / 2**20:.0f} MB, over the "
                f"{self._hov_jobs.cache.budget // 2**20} MB "
                f"a result may take; narrow the step or longitude range "
                f"(GMPAS_VIEW_CACHE_MB raises the limit)"
            )
        stack = self._stack_dims(self.ds[var])
        if stack and not 0 <= int(level) < int(self.ds[var].sizes[stack[0]]):
            raise ValueError(f"{stack[0]}={level} is out of range for {var!r}")
        r0, r1 = int(rows[0]), int(rows[-1])
        key = (var, int(level), r0, r1,
               tuple((sl.start, sl.stop, rev) for sl, rev in pieces),
               tuple((str(path), local) for path, local in snapshot))
        return {"var": var, "level": int(level), "rows": slice(r0, r1 + 1),
                "lat": np.asarray(self._lat_file[r0:r1 + 1], dtype=np.float64),
                "pieces": pieces, "x": x, "steps": snapshot, "first": a, "key": key}

    def _hov_chunk_steps(self, da, n_rows: int, n_cols: int) -> int:
        """How many steps one read may take.

        Bounded by what a read decodes, not only by the band it keeps: ERA5
        chunks a whole global field per step, so a 10-degree band still
        decompresses the globe. Values count as 8 bytes -- packed int16
        decodes to floating point.
        """
        per_step = n_rows * n_cols * 8
        chunks = da.encoding.get("chunksizes")
        if chunks and len(chunks) == da.ndim:
            sizes = dict(zip(da.dims, chunks, strict=False))
            touched = 8
            for dim, want in ((self.lat_dim, n_rows), (self.lon_dim, n_cols)):
                size = int(sizes.get(dim, want) or want)
                touched *= max(want, size)
            per_step = max(per_step, touched)
        return max(1, HOV_READ_BYTES // max(per_step, 1))

    def hovmoller(self, var: str, level: int = 0, band=(-15.0, 15.0), lons=None,
                  steps=None, progress=None, cancel=None):
        """`var` averaged over a latitude band, as (time, lon), across every file.

        The band mean weights each row by cos(latitude) -- the area a row's
        cells cover on the sphere -- and skips NaNs, renormalising the weights
        over the cells that are valid; a longitude with none is NaN. There is
        no interpolation: longitude is the grid's own columns, and the rows
        averaged are those whose centres lie inside the band, inclusive.

        Reads go file by file in chunks of steps, each open-and-read under the
        netCDF lock and reduced outside it, so frames keep being served while a
        long run is read. `progress(done, total)` is called after each chunk;
        `cancel`, an Event, stops the run at the next one.
        """
        import xarray as xr

        spec = self._hov_spec(var, level, band, lons, steps)
        total = len(spec["steps"])
        w = np.cos(np.deg2rad(spec["lat"]))[None, :, None]
        out = np.full((total, spec["x"].size), np.nan)
        times: list = []
        dated = self.time_name is not None

        # consecutive steps of one file read together
        runs: list[tuple[Path, list[int]]] = []
        for path, local in spec["steps"]:
            if runs and runs[-1][0] == path and runs[-1][1][-1] == local - 1:
                runs[-1][1].append(local)
            else:
                runs.append((path, [local]))

        done = 0
        with timing.step("generic.hovmoller", steps=total, files=len(runs),
                         cols=int(spec["x"].size)):
            for path, locals_ in runs:
                start = 0
                while start < len(locals_):
                    if cancel is not None and cancel.is_set():
                        raise HovmollerCancelled()
                    with self._lock:
                        ds = self._dataset(path, check=path != self.files[0])
                        if var not in ds:
                            raise KeyError(f"{var!r} not in {path.name}")
                        da = ds[var]
                        count = self._hov_chunk_steps(da, w.shape[1], spec["x"].size)
                        take = locals_[start:start + count]
                        has_time = self.time_name in da.dims
                        if has_time:
                            da = da.isel({self.time_name: slice(take[0], take[-1] + 1)})
                        da = self._pick_levels(da, spec["level"])
                        da = da.isel({self.lat_dim: spec["rows"]})
                        parts = []
                        for sl, rev in spec["pieces"]:
                            part = da.isel({self.lon_dim: sl})
                            order = ((self.time_name,) if has_time else ()) + \
                                (self.lat_dim, self.lon_dim)
                            arr = np.asarray(part.transpose(*order).values,
                                             dtype=np.float64)
                            parts.append(arr[..., ::-1] if rev else arr)
                        if dated:
                            tvar = ds.variables.get(self.time_name)
                            if has_time and tvar is not None and np.issubdtype(
                                    tvar.dtype, np.datetime64):
                                times.extend(tvar.values[take[0]:take[-1] + 1])
                            else:
                                dated = False
                    _time.sleep(0)                       # let a frame request in
                    block = np.concatenate(parts, axis=-1)
                    if not has_time:
                        block = block[None]
                    valid = np.isfinite(block)
                    num = np.where(valid, block * w, 0.0).sum(axis=1)
                    den = (valid * w).sum(axis=1)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        out[done:done + len(take)] = np.where(den > 0, num / den, np.nan)
                    done += len(take)
                    start += len(take)
                    if progress is not None:
                        progress(done, total)

        if dated and len(times) == total:
            tname, tvals = self.time_name, np.asarray(times)
        else:
            tname, tvals = "step", np.arange(spec["first"], spec["first"] + total)
        src = self.ds[var]
        lat = spec["lat"]
        return xr.DataArray(
            out, dims=(tname, "lon"), coords={tname: tvals, "lon": spec["x"]}, name=var,
            attrs={**{k: v for k, v in src.attrs.items()
                      if k in ("units", "long_name", "standard_name")},
                   "band": f"latitude {min(lat[0], lat[-1]):g} to {max(lat[0], lat[-1]):g} "
                           f"({lat.size} rows)",
                   "longitude_range": f"{spec['x'][0]:g} to {spec['x'][-1]:g}",
                   "weighting": "cos(latitude), NaN skipped",
                   "level": self._level_text(var, spec["level"]) or "none"})

    # -- Hovmöller jobs: long runs read in the background --------------------

    def hovmoller_progress(self, var: str, level: int, hov: dict | None, extent) -> dict:
        """Where a Hovmöller stands, starting it if nothing has: done, running or
        error. Never blocks; the page polls this through HTTP 202."""
        spec = self._hov_spec(var, level, *self._hov_args(hov, extent))
        key = spec["key"]
        return self._hov_jobs.progress(key, len(spec["steps"]),
                                       self._hov_work(var, level, hov, extent))

    def _hov_args(self, hov: dict | None, extent):
        hov = hov or {}
        band = hov.get("band") or (extent[2], extent[3])
        lons = hov.get("lons") or (extent[0], extent[1])
        return band, lons, hov.get("steps")

    def _hov_work(self, var, level, hov, extent):
        """The read itself, as the runner wants it: progress in, result out."""
        band, lons, steps = self._hov_args(hov, extent)

        def work(progress, cancel, publish=None):
            return self.hovmoller(var, level, band, lons, steps,
                                  progress=progress, cancel=cancel)
        return work

    def _hov_result(self, var: str, level: int, hov: dict | None, extent):
        """The Hovmöller, waiting for its job if one is reading it. For figures
        and exports, which must return the finished thing."""
        spec = self._hov_spec(var, level, *self._hov_args(hov, extent))
        return self._hov_jobs.result(spec["key"], len(spec["steps"]),
                                     self._hov_work(var, level, hov, extent))

    # -- plots, the way xarray.DataArray.plot draws them -----------------

    def _file_index(self, i: int, j: int) -> dict:
        fi = (self.lat.size - 1 - i) if self._lat_flip else i
        fj = (self.lon.size - 1 - j) if self._lon_flip else j
        return {self.lat_dim: fi, self.lon_dim: fj}

    def _series_at(self, var: str, lon: float, lat: float, level: int = 0,
                   progress=None, cancel=None):
        """`var` at one point, through every step of every file, as a DataArray.

        One read per file rather than per step, each under the lock only for
        that file, so a long series does not freeze the rest of the viewer.
        The read is a hyperslab at one grid point, so what grows here is the
        answer and nothing else.

        `progress(done, total)` is called per file and `cancel` is checked
        there, so this can run under `jobs.Jobs` for a long run.
        """
        import xarray as xr

        expr = self._expand(var)
        if expr not in self.ds.data_vars:           # an expression, saved or typed
            fields = _derive.fields(_derive.parse(expr, self._spatial_vars()))
            values = self._expr_series(expr, lon, lat, level, progress, cancel)
            base = self._series_at(fields[0], lon, lat, level) if fields else None
            units = self._expr_units(expr)
            if base is not None and base.size == values.size:
                out = base.copy(data=values).rename(str(var))
                out.attrs = {"units": units} if units else {}
                return out
            return xr.DataArray(values, dims=("step",), name=str(var),
                                coords={"step": np.arange(values.size)},
                                attrs={"units": units} if units else {})
        i, j = self._point(lon, lat)
        where = self._file_index(i, j)
        values, times = [], []
        for done, path in enumerate(self.files):
            if cancel is not None and cancel.is_set():
                raise _jobs.Cancelled()
            with self._lock:
                ds = self._dataset(path, check=path != self.files[0])
                if var not in ds:
                    raise KeyError(f"{var!r} not in {path.name}")
                da = self._pick_levels(ds[var], level).isel(where)
                values.append(np.atleast_1d(np.asarray(da.values, dtype=np.float64)))
                if self.time_name in da.dims and self.time_name in ds.variables:
                    times.append(np.atleast_1d(ds[self.time_name].values))
            if progress is not None:
                progress(done + 1, len(self.files))
            _time.sleep(0)                       # let a frame request in
        y = np.concatenate(values)
        dated = len(times) == len(self.files) and all(
            np.issubdtype(t.dtype, np.datetime64) for t in times)
        x = np.concatenate(times) if dated else np.arange(y.size)
        xname = self.time_name if dated else "step"
        return xr.DataArray(y, dims=(xname,), coords={xname: x}, name=var,
                            attrs=dict(self.ds[var].attrs))

    def _series_values(self, var: str, lon: float, lat: float, level: int = 0,
                       steps=None, progress=None, cancel=None, known=None) -> np.ndarray:
        """`var` at one point, as one value per step of the whole series.

        Aligned to `self._steps`, so a partial read says which steps it has by
        leaving the rest NaN rather than by being shorter. Only the steps asked
        for are read (`steps`; all when None), and not a file's whole series to
        pick from afterwards. `known` is an earlier partial answer: the steps it
        already holds are not read again. The lock is held for one block of
        steps at a time -- a block being whole chunks of the file's time axis --
        so a frame request waits for a block, not for the series.
        """
        i, j = self._point(lon, lat)
        where = self._file_index(i, j)
        out = np.full(len(self._steps), np.nan, dtype=np.float64) if known is None \
            else np.array(known, dtype=np.float64)
        plan: dict = {}
        for index in (range(len(self._steps)) if steps is None else steps):
            if known is not None and np.isfinite(known[int(index)]):
                continue
            path, local = self._steps[int(index)]
            plan.setdefault(path, []).append((int(index), int(local)))
        for done, (path, items) in enumerate(plan.items()):
            by_local: dict = {}
            for index, local in items:
                by_local.setdefault(local, []).append(index)
            wanted = np.array(sorted(by_local), dtype=np.int64)
            block = self._series_block(path, var)
            for group in np.split(wanted, np.flatnonzero(np.diff(wanted // block)) + 1):
                if cancel is not None and cancel.is_set():
                    raise _jobs.Cancelled()
                got, vals = self._point_steps(path, var, level, where, group)
                for local, value in zip(got, vals, strict=True):
                    for index in by_local[int(local)]:
                        out[index] = value
                _time.sleep(0)               # let a frame request in
            if progress is not None:
                progress(done + 1, len(plan))
        return out

    def _expr_series(self, expr: str, lon: float, lat: float, level: int = 0,
                     progress=None, cancel=None) -> np.ndarray:
        """An expression of fields at one point, one value per step, aligned to
        `self._steps` like `_series_values`. Each field is read at that cell only,
        for every step (the series' own fast read); the expression is then run once
        over those series by `derive.evaluate` -- the same arithmetic as the map,
        in float64 -- and a field reduced over time takes its cached value at the
        cell. Held: a few series of one number per step, nothing of the grid."""
        plan = _derive.parse(expr, self._spatial_vars())
        i, j = self._point(lon, lat)
        where = self._file_index(i, j)
        fields = _derive.fields(plan)
        series = {}
        for k, name in enumerate(fields):
            series[name] = self._series_values(
                name, lon, lat, int(level), cancel=cancel,
                progress=None if progress is None else
                (lambda d, t=None, k=k: progress(k * (t or 1) + d, len(fields) * (t or 1))))

        def read(name, _step):
            return series[name]

        def reduce(term):
            return np.asarray(self._reduced(term, int(level)).isel(where).values,
                              dtype=np.float64)
        if plan[0] == "diff":                       # this step minus the one before
            cur = series[plan[1]]
            out = np.full_like(cur, np.nan)
            out[1:] = cur[1:] - cur[:-1]
            return out
        out = _derive.evaluate(plan, 0, read, reduce, self._about(int(level)))
        return np.broadcast_to(np.asarray(out, dtype=np.float64),
                               (len(self._steps),)).copy()

    def _series_block(self, path, var: str) -> int:
        """How many steps of a file are read under one hold of the lock: whole
        chunks of its time axis (so none is decompressed twice), about sixteen
        steps -- 0.06 s on a file with one step to a chunk."""
        with self._lock:
            ds = self._dataset(path, check=path != self.files[0])
            if var not in ds or not self.time_name or self.time_name not in ds[var].dims:
                return 1 << 30
            enc = ds[var].encoding
            chunks = enc.get("chunksizes") or enc.get("chunks")
            at = ds[var].dims.index(self.time_name)
            if chunks and len(chunks) == ds[var].ndim and int(chunks[at]) > 0:
                return int(chunks[at]) * -(-16 // int(chunks[at]))
            return 64

    def _point_steps(self, path, var: str, level: int, where: dict, local):
        """(the steps of `path` that exist, their values at the point), reading
        only `local`, under the lock."""
        with self._lock:
            ds = self._dataset(path, check=path != self.files[0])
            if var not in ds:
                raise KeyError(f"{var!r} not in {path.name}")
            da = self._pick_levels(ds[var], level).isel(where)
            if self.time_name not in da.dims:        # no time axis: one value, step 0
                vals = np.atleast_1d(np.asarray(da.values, dtype=np.float64))
                keep = local[local < vals.size]
                return keep, vals[keep]
            keep = local[local < da.sizes[self.time_name]]
            if keep.size == 0:
                return keep, np.empty(0)
            pick = slice(int(keep[0]), int(keep[-1]) + 1) \
                if keep.size == keep[-1] - keep[0] + 1 else keep
            vals = np.asarray(da.isel({self.time_name: pick}).values, dtype=np.float64)
            return keep, np.atleast_1d(vals)

    def _profile_expr(self, var: str, time: int, lon: float, lat: float):
        """An expression's column down the levels at one point and step: each
        field's own column (`_profile_at`), the expression run over them. Not for a
        field reduced over time (that is built for one level at a time) or a MetPy
        calculation (it needs one level's pressure)."""
        expr = self._expand(var)
        plan = _derive.parse(expr, self._spatial_vars())
        if plan[0] == "metpy" or _derive.terms(plan):
            raise ValueError(f"{var!r}: a profile of an expression with a MetPy "
                             f"calculation or a reduction over time is not drawn; take "
                             f"the profile of the underlying variable(s), or of "
                             f"an expression of fields alone (a - b, q * 1000, hypot)")
        got: dict = {}

        def read(name, step):
            if (name, step) not in got:
                got[(name, step)] = self._profile_at(name, step, lon, lat)
            return np.asarray(got[(name, step)].values, dtype=np.float64)
        try:
            values = _derive.evaluate(plan, int(time), read)
        except ValueError:
            raise ValueError(f"{var!r}: its fields are not on one level axis, so "
                             f"there is no profile of the expression") from None
        first = next(iter(got.values()))
        out = first.copy(data=values).rename(str(var))
        out.attrs = {}
        return out

    def _profile_at(self, var: str, time: int, lon: float, lat: float):
        """`var` along its level axis at one point and step, as a DataArray."""
        i, j = self._point(lon, lat)
        with self._lock:
            da = self._read(var, time).isel(self._file_index(i, j))
            stack = self._stack_dims(da)
            if not stack:
                raise ValueError(f"{var!r} has no level axis to draw a profile along")
            da = da.isel({d: 0 for d in stack[1:]}).load()
        return da

    def section(self, var: str, time: int, extent, sec=None):
        """`var` on the grid columns a great-circle path crosses, as
        (level, distance) -- the shape `native.cross_section` gives an MPAS
        run, so one function draws both.

        The path is sampled at a sixteenth of the smallest grid spacing along
        it and each sample takes its nearest grid point, the rule the map
        itself draws by; consecutive samples at one point are one column,
        which ends halfway to the next column's first sample. Each row is one
        level of the file. Nothing is interpolated. Without `sec` the path
        runs west to east through the middle of the view.
        """
        import xarray as xr

        from ._base import native

        if var not in self.ds.data_vars:
            raise ValueError(f"{var!r} is a derived expression; take the section "
                             f"of the underlying variable(s) instead")
        first = self.ds[var]
        if not (self.lat_dim in first.dims and self.lon_dim in first.dims):
            raise ValueError(f"{var!r} is not on the lat/lon grid, so it has no section")
        stack = self._stack_dims(first)
        if not stack:
            raise ValueError(f"{var!r} has no level axis, so it has no section")
        if sec is None:
            mid = 0.5 * (float(extent[2]) + float(extent[3]))
            sec = ((float(extent[0]), mid), (float(extent[1]), mid))
        p0, p1 = sec
        _, _, omega = native._great_circle(p0, p1, 2)
        length = omega * _EARTH_KM
        if length <= 0:
            raise ValueError("the two section points are the same place")
        # the narrowest a grid cell gets along this path, in degrees of arc
        reach = min(89.0, max(abs(p0[1]), abs(p1[1])) + 1.0)
        dlat = float(np.min(np.abs(np.diff(self.lat)))) if self.lat.size > 1 else 1.0
        dlon = float(np.min(np.abs(np.diff(self.lon)))) if self.lon.size > 1 else 1.0
        step = min(dlat, dlon * math.cos(math.radians(reach))) / 16.0
        n = int(math.ceil(math.degrees(omega) / step)) + 1
        if n > native.SECTION_MAX_SAMPLES:
            raise ValueError(f"a {length:,.0f} km section on this grid needs {n:,} "
                             f"samples, over the {native.SECTION_MAX_SAMPLES:,} "
                             f"allowed; shorten the path")
        pts, ang, _ = native._great_circle(p0, p1, max(n, 2))
        lat_s = np.degrees(np.arcsin(np.clip(pts[:, 2], -1, 1)))
        lon_s = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
        rows, row_in = _nearest_along(self.lat, lat_s, False)
        cols, col_in = _nearest_along(
            self.lon, self.lon[0] + np.mod(lon_s - self.lon[0], 360.0), self.cyclic)
        ids = np.where(row_in & col_in, rows * self.lon.size + cols, -1)
        if not (ids >= 0).any():
            raise ValueError("the section path does not cross the grid")
        start = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        along = ang * _EARTH_KM
        edges = np.r_[0.0, 0.5 * (along[start[1:] - 1] + along[start[1:]]), length]
        x0, x1 = edges[:-1], edges[1:]
        cells = ids[start]
        on = cells >= 0
        r, c = rows[start], cols[start]

        levdim = stack[0]
        with self._lock:
            da = self._read(var, time).isel({d: 0 for d in stack[1:]})
            frow = (self.lat.size - 1 - r) if self._lat_flip else r
            fcol = (self.lon.size - 1 - c) if self._lon_flip else c
            r0, r1 = int(frow[on].min()), int(frow[on].max()) + 1
            c0, c1 = int(fcol[on].min()), int(fcol[on].max()) + 1
            window = da.isel({self.lat_dim: slice(r0, r1), self.lon_dim: slice(c0, c1)})
            arr = np.asarray(window.transpose(levdim, self.lat_dim, self.lon_dim).values,
                             dtype=np.float64)
        block = np.full((arr.shape[0], cells.size), np.nan)
        block[:, on] = arr[:, frow[on] - r0, fcol[on] - c0]

        coord = self.ds[levdim] if levdim in self.ds.variables else None
        numeric = coord is not None and np.issubdtype(coord.dtype, np.number)
        centres = np.asarray(coord.values, dtype=np.float64) if numeric \
            else np.arange(arr.shape[0], dtype=np.float64)
        down = bool(numeric and levdim in self._vertical and (
            str(coord.attrs.get("positive", "")).lower() == "down"
            or _norm_units(coord) in _PRESSURE_UNITS))
        bounds = native._bounds(centres)
        level_attrs = {"long_name": str(coord.attrs.get("long_name", levdim)),
                       "units": str(coord.attrs.get("units", ""))} if numeric \
            else {"long_name": f"{levdim} index", "units": "index"}
        mid = 0.5 * (x0 + x1)
        at = np.clip(np.searchsorted(along, mid), 0, along.size - 1)
        attrs = {k: v for k, v in first.attrs.items()
                 if k in ("units", "long_name", "standard_name")}
        return xr.DataArray(
            block, dims=("level", "distance"),
            coords={"level": ("level", centres, level_attrs),
                    "distance": ("distance", mid, {"units": "km"}),
                    "x0": ("distance", x0), "x1": ("distance", x1),
                    "cell": ("distance", cells),
                    "lon": ("distance", np.where(on, self.lon[c], lon_s[at])),
                    "lat": ("distance", np.where(on, self.lat[r], lat_s[at])),
                    "level_lo": ("level", bounds[:-1]),
                    "level_hi": ("level", bounds[1:])},
            name=var,
            attrs={**attrs,
                   "pressure_down": int(down),
                   "path": f"({p0[0]:g}, {p0[1]:g}) to ({p1[0]:g}, {p1[1]:g}), "
                           f"{length:,.0f} km great circle",
                   "method": "one column per grid point nearest the path, as wide "
                             "as the path stays nearest it; one row per file level; "
                             "nothing interpolated",
                   "time_step": int(time)})

    def _whole(self, var: str):
        """A non-map variable in full -- across every file if it runs in time."""
        import xarray as xr

        first = self.ds[var]
        across = self.time_name in first.dims and len(self.files) > 1
        n_bytes = first.nbytes * (len(self.files) if across else 1)
        if n_bytes > PLOT_READ_BYTES:
            raise ValueError(
                f"{var!r} is ~{n_bytes / 2**20:.0f} MB across the files; plotting "
                f"reads it whole, and the limit is {PLOT_READ_BYTES // 2**20} MB."
            )
        if not across:
            with self._lock:
                return first.load()
        parts = []
        for path in self.files:
            with self._lock:
                parts.append(self._dataset(path, check=path != self.files[0])[var].load())
        return xr.concat(parts, dim=self.time_name)

    def _cropped(self, var: str, time: int, level: int, extent):
        """One step on the map, cut to `extent` in file order, coordinates kept
        -- so xarray labels the axes and titles the scalar coordinates itself.

        An expression of fields is evaluated from its operands' crops in
        float64, as the fast map evaluates it (`_gather`), so a figure, a
        question and a click on the map give one number for one cell.
        """
        label, var = var, self._expand(var)       # a saved variable keeps its name
        if var in self.ds.data_vars:
            da = self._cropped_field(var, time, level, extent)
            return da if label == var else da.rename(label)
        plan = _derive.parse(var, self._spatial_vars())
        crops: list = []

        def read(name, step):
            da = self._cropped_field(name, step, level, extent).transpose(
                self.lat_dim, self.lon_dim)
            crops.append(da)
            return np.asarray(da.values, dtype=np.float64)

        def reduce(term):
            da = self._cropped_field(term[1], time, level, extent,
                                     whole=self._reduced(term, level))
            crops.append(da)
            return np.asarray(da.values, dtype=np.float64)

        values = _derive.evaluate(plan, time, read, reduce, self._about(level))
        out = crops[0].copy(data=values)
        out.name = label
        if plan[0] != "field":
            out.attrs = {}                     # the operand's units are not its own
        return out

    def _cropped_field(self, var: str, time: int, level: int, extent, whole=None):
        """`_cropped` for a variable of the file, or for `whole`: a field on the
        file's grid that is already in hand (one reduced over time)."""
        lon_min, lon_max, lat_min, lat_max = extent
        # One cell beyond each edge of the box, so a fill reaches the frame
        # instead of stopping at the last centre inside it -- and so a view
        # zoomed into a coarse grid still holds the 2x2 a contour needs, rather
        # than one cell or none.
        lat_idx = _padded(self._lat_file, lat_min, lat_max)
        if lon_max - lon_min >= 360.0 or not self.cyclic:
            lon_idx = _padded(self._lon_file, lon_min, lon_max)
        else:                                            # a box across the seam
            lo = np.mod(lon_min - self.lon[0], 360.0) + self.lon[0]
            hi = lo + (lon_max - lon_min)
            wrapped = np.where(self._lon_file < lo, self._lon_file + 360.0, self._lon_file)
            lon_idx = np.nonzero((wrapped >= lo) & (wrapped <= hi))[0]
            if lon_idx.size < 2:
                lon_idx = _padded(wrapped, lo, hi)
        if not (lat_idx.size and lon_idx.size):
            raise ValueError("the view box holds no grid cells; zoom out or reset the view")
        with self._lock:
            da = whole if whole is not None \
                else self._pick_levels(self._read(var, time), level)
            da = da.isel({self.lat_dim: slice(int(lat_idx.min()), int(lat_idx.max()) + 1)})
            if lon_idx.size == self._lon_file.size or np.all(np.diff(lon_idx) == 1):
                span = slice(int(lon_idx.min()), int(lon_idx.max()) + 1)
                da = da.isel({self.lon_dim: span})
            else:                                        # wraps: take both pieces
                seam = int(np.nonzero(np.diff(lon_idx) != 1)[0][0]) + 1
                order = np.concatenate([lon_idx[seam:], lon_idx[:seam]])
                da = da.isel({self.lon_dim: order})
                # 350, 358, 0, 2 -> 350, 358, 360, 362: pcolormesh and contour
                # need a monotonic axis, and the map frame follows it past 180
                vals = np.asarray(self._lon_file[order], dtype=float)
                vals[1:] += 360.0 * np.cumsum(np.diff(vals) < 0)
                da = da.assign_coords({self.lon_name: (self.lon_dim, vals)})
            return da.load()

    def _draw(self, fig, var, time, level, kind, extent, cmap, vmin, vmax, lon, lat,
              hov=None, layers=None, colour=None, sec=None, part=None, pos=None,
              line=None):
        """Put one plot on `fig`. Shared by the live plot, figures and GIF frames."""
        import matplotlib.pyplot as plt  # noqa: F401  (backend already chosen)

        if kind not in self.kinds(var):
            raise ValueError(f"{kind!r} is not a plot of {var!r}; one of {self.kinds(var)}")
        if kind == "layers":
            stack = self.layer_stack(layers, var)
            return _layers.draw(self, fig, stack, time, level, extent, part, pos)
        if kind == "hovmoller":
            return self._draw_hovmoller(fig, var, time, level, extent, cmap, vmin, vmax,
                                        hov)
        if kind == "section":
            from ._base import native

            da = self.section(var, time, extent, sec)
            ax = fig.add_subplot()
            artist = native.draw_section(ax, da, cmap=cmap or None, vmin=vmin, vmax=vmax)
            fig.colorbar(artist, ax=ax, shrink=0.9, label=_data.field_label(self.ds[var]))
            ax.set_title(f"{var} · {da.attrs['path']} · {self.labels[time]} · "
                         f"{int((da['cell'] >= 0).sum())} grid columns", fontsize=10)
            return ax

        spatial = var in self._spatial_vars()
        if spatial and kind in (*_GRID_KINDS, "map"):
            da = self._cropped(var, time, level, extent)
            # The fast map exports as imshow when the grid is evenly spaced --
            # the same cells pcolormesh would draw, ~25x faster at ERA5's
            # million cells -- and as pcolormesh when it is not, where imshow
            # would put every cell at an even spacing it does not have.
            method = kind if kind != "map" else (
                "imshow" if self._even(da) else "pcolormesh")
            opts = dict(cmap=cmap or None, vmin=vmin, vmax=vmax)
            colours = clean_colour(colour)
            if colours:
                # the fast map's colours, in a figure: the same range rule as
                # the map (_range) and the same colormap and norm (palettes.scale)
                lo, hi = _colour.centred(
                    *self._range(np.asarray(da.values, float), vmin, vmax),
                    colour, vmin, vmax)
                levels = None
                extend = palettes.extend_of(colours)
                if (colours.get("bands") or colours.get("levels")) \
                        and method in ("contour", "contourf"):
                    # contours band by their levels, not by a norm
                    text = colours.get("levels") or str(colours["bands"])
                    levels = list(palettes.level_edges(palettes.parse_levels(text), lo, hi))
                    colours = {**colours, "bands": None, "levels": None}
                cm, norm, _ = palettes.scale({**colours, "cmap": cmap or "viridis"}, lo, hi)
                opts = dict(cmap=cm, norm=norm, extend=extend)
                if levels is not None:
                    opts["levels"] = levels
            if method != "contour":
                # under the map, not beside it: a 2:1 map leaves a vertical
                # colorbar twice the map's height and the plot squeezed
                opts["cbar_kwargs"] = {"orientation": "horizontal", "shrink": 0.8,
                                       "aspect": 45, "pad": 0.07,
                                       "label": _data.field_label(da)}
            try:
                import cartopy.crs as ccrs
            except ImportError:                          # plain lat/lon axes
                ax = fig.add_subplot()
                getattr(da.plot, method)(ax=ax, x=self.lon_name, y=self.lat_name, **opts)
                ax.set_title(self._title(var, time, level))
                return ax
            from ._base.plot import _frame

            lon_vals = np.asarray(da[self.lon_name].values, dtype=float)
            lat_vals = np.asarray(da[self.lat_name].values, dtype=float)
            box = (float(lon_vals.min()), float(lon_vals.max()),
                   max(-90.0, float(lat_vals.min())), min(90.0, float(lat_vals.max())))
            # the same framing as the MPAS figures: a box past +180 is drawn
            # centred on itself rather than split down both edges of the map
            central, src, framed = _frame(box)
            ax = fig.add_subplot(projection=ccrs.PlateCarree(central_longitude=central))
            # Data expressed in the map's own frame. Handing cartopy degrees
            # east of Greenwich for a map centred elsewhere makes it reproject
            # every cell -- 10x slower for imshow and contourf on a global grid
            # -- to land them exactly where this shift puts them anyway.
            shifted = da.assign_coords({self.lon_name: da[self.lon_name] - central})
            getattr(shifted.plot, method)(ax=ax, x=self.lon_name, y=self.lat_name,
                                          transform=src, **opts)
            from ._base import naturalearth
            from ._base.viewer import coast_scale

            scale = naturalearth.pick("physical", "coastline", coast_scale(box[1] - box[0]))
            if scale:                    # offline with none on disk: no coast, said once
                ax.coastlines(resolution=scale, linewidth=0.6)
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, linestyle="--", alpha=0.5)
            gl.top_labels = gl.right_labels = False
            gl.geo_labels = False            # see plot._basemap: the y=inf title bug
            # An explicit extent, not autoscale: pcolormesh infers cell edges half
            # a cell past each pole, and a map boundary beyond +-90 is not a valid
            # polygon to cartopy's gridliner.
            cell = abs(self.lon[1] - self.lon[0]) if self.lon.size > 1 else 1.0
            if self.cyclic and box[1] - box[0] >= 359.0 - 2 * cell:
                ax.set_global()
            else:
                ax.set_extent(framed, crs=src)
            ax.set_title(self._title(var, time, level))
            return ax

        ax = fig.add_subplot()
        line = line or {}
        if spatial and kind == "hist":
            hkw = {k: line[k] for k in ("bins", "color") if k in line}
            self._cropped(var, time, level, extent).plot.hist(ax=ax, **hkw)
            ax.set_title(self._title(var, time, level))
        elif kind == "series":
            pt = (lon, lat) if lon is not None else self._centre(extent)
            self._draw_series(ax, self._series_at(var, *pt, level=level), line)
            level_text = self._level_text(var, level)
            ax.set_title(f"{var} at {pt[1]:.2f}°, {pt[0]:.2f}°"
                         + (f" · {level_text}" if level_text else ""))
        elif kind == "profile":
            pt = (lon, lat) if lon is not None else self._centre(extent)
            da = self._profile_at(var, time, *pt)
            dim = str(da.dims[0])
            down = (dim in self._vertical and dim in self.ds.variables and (
                str(self.ds[dim].attrs.get("positive", "")).lower() == "down"
                or _norm_units(self.ds[dim]) in _PRESSURE_UNITS))
            da.plot.line(ax=ax, y=dim, yincrease=not down, **_line_kwargs(line))
            if line.get("label"):
                ax.legend()
            ax.set_title(f"{var} at {pt[1]:.2f}°, {pt[0]:.2f}° · "
                         f"{self.labels[time]}")
        else:
            da = self._whole(var)
            if da.ndim == 0:
                ax.text(0.5, 0.5, f"{var} = {float(da.values):g}", ha="center",
                        va="center", fontsize=16, transform=ax.transAxes)
                ax.set_axis_off()
            elif kind == "auto":
                da.plot(ax=ax)
            else:
                opts = {"cmap": cmap or None, "vmin": vmin, "vmax": vmax} \
                    if kind in _GRID_KINDS else {}
                getattr(da.plot, kind)(ax=ax, **opts)
        return ax

    @staticmethod
    def _draw_series(ax, da, line: dict) -> None:
        """A point's series as a line. Where the point has no data at all (land,
        for a sea field) the plot keeps the series' own time axis and says so, not
        matplotlib's empty one; a single value, which a line cannot show, is a
        marker."""
        kw = _line_kwargs(line)
        values = np.asarray(da.values, dtype=float)
        finite = int(np.isfinite(values).sum())
        if finite == 1 or values.size == 1:
            kw.setdefault("marker", "o")
        da.plot.line(ax=ax, **kw)
        if kw.get("label"):
            ax.legend()
        if finite == 0:
            import matplotlib.dates as mdates

            x = np.asarray(da[da.dims[0]].values)
            if x.size:
                num = (mdates.date2num(x) if np.issubdtype(x.dtype, np.datetime64)
                       else x.astype(float))
                lo, hi = float(num[0]), float(num[-1])
                ax.set_xlim(lo - 0.5, hi + 0.5) if lo == hi else ax.set_xlim(lo, hi)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.text(0.5, 0.5, "no data at this point", ha="center", va="center",
                    transform=ax.transAxes, fontsize=14, color="0.35")

    def _hov_method(self, da, method: str) -> str:
        """The drawing a Hovmöller gets. "auto": filled contours while that is
        quick, then imshow on evenly spaced axes, else pcolormesh."""
        cells = int(da.size)
        auto = method in (None, "", "auto")
        if auto:
            if cells <= HOV_CONTOUR_CELLS:
                return "contourf"
            if self._hov_even(da):
                return "imshow"
            method = "pcolormesh"         # uneven time: imshow would misplace rows
        if method not in HOV_METHODS:
            raise ValueError(f"Hovmöller method {method!r} is not one of {HOV_METHODS}")
        if method != "imshow" and cells > HOV_RENDER_CELLS:
            hint = "narrow the step or longitude range" if auto else \
                "use auto, or narrow the step or longitude range"
            raise ValueError(
                f"{cells:,} cells is over the {HOV_RENDER_CELLS:,} a {method} Hovmöller "
                f"draws in reasonable time; {hint}"
            )
        return method

    @staticmethod
    def _hov_even(da) -> bool:
        for dim in da.dims:
            v = np.asarray(da[dim].values)
            v = v.astype("datetime64[s]").astype(np.int64) if np.issubdtype(
                v.dtype, np.datetime64) else v.astype(float)
            d = np.diff(v)
            if d.size and not np.allclose(d, d[0], rtol=1e-6):
                return False
        return True

    def _draw_hovmoller(self, fig, var, time, level, extent, cmap, vmin, vmax, hov):
        hov = hov or {}
        da = self._hov_result(var, level, hov, extent)
        method = self._hov_method(da, hov.get("method", "auto"))
        down = hov.get("ydir", "down") != "up"
        tdim = da.dims[0]
        ax = fig.add_subplot()
        opts = dict(ax=ax, x="lon", y=tdim, yincrease=not down)
        if method == "contour":
            da.plot.contour(cmap=cmap or None, vmin=vmin, vmax=vmax, **opts)
        else:
            kw = dict(cmap=cmap or None, vmin=vmin, vmax=vmax,
                      cbar_kwargs={"label": _data.field_label(self.ds[var]),
                                   "shrink": 0.9})
            if method == "imshow":
                # imshow on datetimes wants numbers; the extent carries the dates
                self._hov_imshow(ax, da, down, kw)
            else:
                getattr(da.plot, method)(**opts, **kw)
        level_text = self._level_text(var, level)
        parts = [var] + ([level_text] if level_text else []) + [
            f"mean {da.attrs['band'].split(' (')[0]}",
            f"lon {da.lon.values[0]:g}..{da.lon.values[-1]:g}"]
        ax.set_title(" · ".join(parts), fontsize=10)
        ax.set_xlabel("longitude [degrees east]")
        ax._gmpas_hov_time = (tdim, np.asarray(da[tdim].values))
        return ax

    def _hov_imshow(self, ax, da, down: bool, kw: dict):
        import matplotlib.dates as mdates

        tdim = da.dims[0]
        t = np.asarray(da[tdim].values)
        dated = np.issubdtype(t.dtype, np.datetime64)
        tnum = mdates.date2num(t) if dated else t.astype(float)
        lon = np.asarray(da.lon.values, float)
        half_t = 0.5 * (tnum[1] - tnum[0]) if tnum.size > 1 else 0.5
        half_x = 0.5 * (lon[1] - lon[0]) if lon.size > 1 else 0.5
        cbar = kw.pop("cbar_kwargs")
        im = ax.imshow(da.values, aspect="auto", interpolation="nearest",
                       origin="lower", cmap=kw["cmap"], vmin=kw["vmin"], vmax=kw["vmax"],
                       extent=(lon[0] - half_x, lon[-1] + half_x,
                               tnum[0] - half_t, tnum[-1] + half_t))
        if dated:
            ax.yaxis_date()
        if down:
            ax.invert_yaxis()
        ax.set_ylabel(tdim)
        ax.figure.colorbar(im, ax=ax, **cbar)

    #: the page's current-step marker, shared with the MPAS Hovmöller (core)
    _hov_axis = staticmethod(_hov_axis_core)

    def _title(self, var: str, time: int, level: int) -> str:
        """`t · 2024-01-01 06:00 · pressure_level 500 hPa`.

        xarray's own title lists every scalar coordinate and truncates the line
        -- `pressure_level = 1e+03...` -- which says less than this does.
        """
        parts = [var, self.labels[time]]
        level_text = self._level_text(var, level)
        if level_text:
            parts.append(level_text)
        return " · ".join(parts)

    def _level_text(self, var: str, level: int) -> str:
        """`pressure_level 500 hPa`, or "" for a variable with no level axis."""
        if var not in self.ds.variables:        # a saved variable: its operands' axis
            try:
                plan = _derive.parse(self._expand(var), self._spatial_vars())
                real = _derive.fields(plan) or [t[1] for t in _derive.terms(plan)
                                                if isinstance(t[1], str)]
            except (KeyError, ValueError):
                real = []
            if not real:
                return ""
            var = real[0]
        stack = self._stack_dims(self.ds[var])
        if not stack:
            return ""
        dim = stack[0]
        if dim in self.ds.variables and self.ds[dim].ndim == 1:
            coord = self.ds[dim]
            value = coord.values[level]
            units = coord.attrs.get("units", "")
            numeric = np.issubdtype(coord.dtype, np.number)
            shown = f"{value:g}" if numeric else str(value)
            return f"{dim} {shown} {units}".strip()
        return f"{dim} {level}"

    def _even(self, da) -> bool:
        """Whether both map axes of `da` are evenly spaced, as imshow assumes."""
        for name in (self.lon_name, self.lat_name):
            step = np.diff(np.asarray(da[name].values, dtype=float))
            if step.size and not np.allclose(step, step[0], rtol=1e-3, atol=1e-6):
                return False
        return True

    def layer_stack(self, stack, var: str) -> _layers.Stack:
        """A checked layer stack -- or, given none, the field over coastlines."""
        if isinstance(stack, _layers.Stack):
            return stack
        if stack is None or stack == "":
            stack = _layers.default_stack(var)
        names = self._spatial_vars()
        return _layers.clean(stack, names + sorted(self._saved), self._level_counts(),
                             self._deriver(names),
                             self._dataset_check if self.peers else None)

    def _deriver(self, names):
        def derived(name: str) -> bool:
            if name in self._saved:
                return True         # a saved reduction is built once, not per step
            if re.search(r"\.\s*(mean|max|min|sum|std|median)\s*\(", name):
                return False        # a reduction over time: one step per layer
            try:
                _derive.parse(name, names)
            except KeyError:
                return False
            return True
        return derived

    # -- several open files ---------------------------------------------

    #: id -> viewer of every file open beside this one (shared with the session
    #: that opened them); empty when one file is open
    peers: dict = {}
    ident: str = ""
    #: the number the session gave this file, by open order (0: no session)
    num: int = 0

    def dataset_id(self, ref) -> str:
        """The id of the open file `ref` names: its id, or its number (`2`, `d=2`).
        A ValueError lists what is open, by number, id and file."""
        text = str(ref).strip()
        if text and (text == self.ident or text in self.peers):
            return text
        number = re.fullmatch(r"(?:d\s*=\s*)?(\d+)", text)
        if number:
            for ident, other in (self.peers or {self.ident: self}).items():
                if other.num == int(number[1]):
                    return ident
        rows = self.dataset_rows()
        known = ", ".join(f"{r['num']} {r['id']} ({r['file']})" for r in rows)
        raise ValueError(f"no open file {text!r}: a file is named by its number or "
                         f"its id; open ids: {known}")

    def dataset(self, ident: str):
        """The viewer of the open file named `ident` (this one's own id included);
        its number names it too."""
        ident = self.dataset_id(ident)
        return self if ident == self.ident else self.peers[ident]

    def _dataset_check(self, ident: str):
        """(spatial variables, level counts, derive check) of another open file."""
        other = self.dataset(ident)
        names = other._spatial_vars()
        return names, other._level_counts(), other._deriver(names), other.ident

    def _level_counts(self) -> dict[str, int]:
        """Each map variable's level-axis length, for checking pinned levels."""
        counts = {}
        for name in self._spatial_vars():
            dims = self._stack_dims(self.ds[name])
            counts[name] = int(self.ds[name].sizes[dims[0]]) if dims else 1
        for name, expr in self._saved.items():
            try:
                counts[name] = self._saved_row(name, expr)["levels"]
            except (KeyError, ValueError):
                continue
        return counts

    def bind_preset(self, stack, mapping: dict | None = None) -> dict:
        """A saved layer preset fitted to this file -- see `layers.bind`."""
        mapped, _ = _layers.bind(stack, self._spatial_vars() + sorted(self._saved),
                                 self._level_counts(), mapping)
        return mapped

    def _centre(self, extent) -> tuple[float, float]:
        return (0.5 * (extent[0] + extent[1]), 0.5 * (extent[2] + extent[3]))

    def _render(self, var, time, level, kind, extent, figsize, dpi,
                cmap=None, vmin=None, vmax=None, lon=None, lat=None, hov=None,
                meta=None, layers=None, colour=None, sec=None,
                part=None, pos=None, line=None) -> bytes:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # a layer on its own is bare and transparent, on axes where the whole
        # figure's are (see `layers.draw`); the rest is drawn as usual
        alone = kind == "layers" and part is not None and part != "chrome"
        fig = plt.figure(figsize=figsize, dpi=dpi, layout=None if alone else "constrained")
        try:
            ax = self._draw(fig, var, time, level, kind, extent, cmap, vmin, vmax,
                            lon, lat, hov, layers, colour, sec, part, pos, line)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi, transparent=alone)
            if meta is not None and kind == "layers":
                meta["pos"] = [float(v) for v in ax.get_position().bounds]
            if meta is not None and kind == "hovmoller":
                meta.update(self._hov_axis(fig, ax))
            return buf.getvalue()
        finally:
            plt.close(fig)

    def plot(self, var, time, level, kind, extent, width=900, height=560,
             cmap=None, vmin=None, vmax=None, lon=None, lat=None, hov=None,
             meta=None, layers=None, colour=None, sec=None,
             part=None, pos=None, line=None) -> bytes:
        """The live plot pane: `kind` drawn at the browser's pixel size.

        `hov` holds a Hovmöller's band, longitudes, steps, method and time
        direction; `meta`, a dict, receives where its steps landed in the image
        so the page can mark the current one without asking again. `layers` is
        the composite's stack (JSON text or a dict) when `kind` is "layers";
        see `ncvista._base.layers`.
        """
        width, height = self.plot_size(width, height)
        return self._render(var, time, level, kind, extent,
                            (width / 100, height / 100), 100, cmap, vmin, vmax, lon, lat,
                            hov, meta, layers, colour, sec, part, pos, line)

    # -- export ------------------------------------------------------------

    def figure(self, var, time, level, extent, cmap, vmin, vmax, style="paper",
               kind="map", lon=None, lat=None, hov=None, layers=None,
               colour=None, sec=None, line=None) -> bytes:
        """A publication-shaped figure of what is on screen.

        Sized by the same `Style` presets as the MPAS path. The fast map
        exports as a pcolormesh on coastlines with labelled gridlines; every
        other kind exports as itself.
        """
        from ._base.style import Style

        if kind == "map":
            self._check_level(var, level)
        st = Style.preset(style)
        if kind == "map" and var not in self.ds.variables:
            # An expression of map fields has no figure of its own kind: it is
            # drawn as the one layer it is, over coastlines.
            options = {k: v for k, v in (("cmap", cmap), ("vmin", vmin), ("vmax", vmax))
                       if v not in (None, "")}
            kind, layers = "layers", {"figure": {}, "layers": [
                {"kind": "pcolormesh", "var": var, "options": options},
                {"kind": "coastlines"}, {"kind": "gridlines"}]}
        elif var not in self._spatial_vars() and kind == "map":
            kind = "auto"
        if kind == "layers":
            # a figure shows what the viewer shows: a layer from a file with no step
            # at this time is left out there, so it is left out here
            layers = _layers.drop_unmatched(self, self.layer_stack(layers, var), time)
        return self._render(var, time, level, kind, extent, st.figsize, st.dpi,
                            cmap, vmin, vmax, lon, lat, hov, None, layers, colour, sec,
                            line=line)

    def gif(self, var, level, extent, cmap, vmin, vmax, nx=None, ny=None, fps=8,
            kind="map", lon=None, lat=None, hov=None, layers=None,
            colour=None, sec=None, line=None) -> bytes:
        """Every timestep as one animated GIF, drawn the way the screen is.

        The fast map re-containers its own palette frames, as `Viewer.gif`
        does. A contour or a profile renders a figure per step instead, with
        its colour range (or its x limits) fixed from the whole run first, so
        the frames are comparable rather than each rescaled to itself.
        """
        from PIL import Image

        n = len(self._steps)
        spatial = var in self._spatial_vars()
        if kind not in self.kinds(var):
            raise ValueError(f"{kind!r} is not a plot of {var!r}; one of {self.kinds(var)}")
        if n < 2:
            raise ValueError("a GIF steps through time, and there is only one step")
        if not spatial or kind in ("series", "hist", "hovmoller"):
            raise ValueError(
                f"a GIF steps through time, and a {KIND_LABELS.get(kind, kind)} of "
                f"{var!r} is not drawn per step -- export a figure instead"
            )
        frames = []
        if kind == "map":
            nx, ny = nx or self.nx, ny or self.ny
            if vmin is None or vmax is None:
                # one range for every frame, centred like the map's if asked
                vmin, vmax = _colour.centred(
                    *self._range(self._raster(var, 0, level, extent, nx, ny), vmin, vmax),
                    colour, vmin, vmax)
            _say_big_gif(n, nx, ny)
            for step in range(n):
                png, _, _ = self.frame(var, step, level, extent, cmap, vmin, vmax,
                                       nx, ny, compress=1, colour=colour)
                frames.append(Image.open(io.BytesIO(png)).convert("P"))
            transparency = {"transparency": 255}
        else:
            if n > GIF_FIGURE_FRAMES:
                raise ValueError(
                    f"{n} steps would be {n} matplotlib figures (~{n * 0.3 / 60:.0f} "
                    f"min); a {KIND_LABELS[kind]} GIF is limited to "
                    f"{GIF_FIGURE_FRAMES}. Open fewer files, or use the map kind."
                )
            if kind == "profile":
                pt = (lon, lat) if lon is not None else self._centre(extent)
                prof = [self._profile_at(var, s, *pt) for s in range(n)]
                lo = min(float(np.nanmin(p.values)) for p in prof)
                hi = max(float(np.nanmax(p.values)) for p in prof)
            elif kind == "layers":
                layers = _layers.freeze_ranges(self, self.layer_stack(layers, var),
                                               level, extent)
            elif vmin is None or vmax is None:
                vmin, vmax = self._range(np.asarray(
                    self._cropped(var, 0, level, extent).values, float), vmin, vmax)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            from ._base.style import Style

            st = Style.preset("notebook")
            for step in range(n):
                fig = plt.figure(figsize=st.figsize, dpi=80, layout="constrained")
                try:
                    ax = self._draw(fig, var, step, level, kind, extent, cmap,
                                    vmin, vmax, lon, lat, hov, layers, colour)
                    if kind == "profile":
                        pad = 0.02 * (hi - lo or 1.0)
                        ax.set_xlim(lo - pad, hi + pad)
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png", dpi=80)
                finally:
                    plt.close(fig)
                frames.append(Image.open(io.BytesIO(buf.getvalue()))
                              .convert("RGB").convert("P", palette=Image.ADAPTIVE))
            transparency = {}

        buf = io.BytesIO()
        frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:],
                       duration=max(20, int(1000 / max(fps, 1))), loop=0,
                       disposal=2, **transparency)
        return buf.getvalue()

    def netcdf_variables(self, names, time, level, extent, steps=None,
                         folder=None) -> Path:
        """The numbers behind the map for several variables at once, written to a
        netCDF file whose path is returned (the caller serves it and deletes it).

        The grid's own cells whose centres are in `extent` (as `netcdf` gives
        them), for each of `names` -- fields of the file and saved variables --
        at step `time`, or at every step of `steps`: "all", or a range `a:b` of
        step numbers (end left out; negative counts from the end). The variables
        share the cells' latitude and longitude, and the time axis when there are
        steps; a saved variable carries its expression as an attribute.

        Written in blocks of steps along an unlimited time axis, each read and
        written under the netCDF lock, so memory is about one block
        (EXPORT_CHUNK_BYTES) however long the run, and what grows is the file, in
        `folder` (default NCVISTA_EXPORT_DIR, else the temporary folder, which
        TMPDIR sets). Refused when the file would not fit the free space there
        (or NCVISTA_EXPORT_MAX_GB, when set). Raises ValueError."""
        import os
        import shutil
        import tempfile

        import netCDF4

        names = [n.strip() for n in names if n and n.strip()]
        if not names:
            raise ValueError("vars is needed: names of fields or saved variables, "
                             "separated by commas")
        known = self._spatial_vars()
        picked = []
        for n in names:
            real = n if n in self._saved else _derive.resolve(n, known)
            if real is None:
                have = ", ".join([*known, *self._saved])
                raise ValueError(f"vars: {n!r} is not a map variable of this file or a "
                                 f"saved variable; one of {have}")
            if real not in picked:
                picked.append(real)
        every = len(self._steps)
        if steps in (None, ""):
            chosen = [int(time)]
        elif str(steps).lower() == "all":
            chosen = list(range(every))
        else:
            m = re.fullmatch(r"\s*(-?\d*)\s*:\s*(-?\d*)\s*", str(steps))
            if not m:
                raise ValueError(f"steps={steps!r}: `all`, or a range a:b of step "
                                 f"numbers (end left out; negative counts from the "
                                 f"end), e.g. 0:24")
            chosen = list(range(every))[slice(int(m[1]) if m[1] else None,
                                               int(m[2]) if m[2] else None)]
            if not chosen:
                raise ValueError(f"steps={steps!r} holds no step: this run has "
                                 f"{every} (0 to {every - 1})")
        for step in chosen:
            if not -every <= step < every:
                raise ValueError(f"time={step} out of range ({every} steps)")
        stacked = steps not in (None, "")
        self._check_box(extent)
        # the first step of each variable: its type, coordinates and attributes
        firsts = [self._map_cells(n, chosen[0], level, extent)
                  .transpose(self.lat_dim, self.lon_dim) for n in picked]
        ny, nx = firsts[0].shape
        itemsizes = [max(4, f.dtype.itemsize) for f in firsts]
        total = ny * nx * len(chosen) * sum(itemsizes)
        where = Path(folder or os.environ.get("NCVISTA_EXPORT_DIR")
                     or tempfile.gettempdir())
        where.mkdir(parents=True, exist_ok=True)
        room = shutil.disk_usage(where).free
        cap = float(os.environ.get("NCVISTA_EXPORT_MAX_GB") or 0) * 2**30
        if total > room * 0.9 or (cap and total > cap):
            limit = f"the free space in {where} ({room / 2**30:.1f} GB)" \
                if total > room * 0.9 else f"NCVISTA_EXPORT_MAX_GB ({cap / 2**30:.0f})"
            raise ValueError(
                f"this export is up to {total / 2**30:.1f} GB ({len(picked)} variable(s) "
                f"x {len(chosen)} step(s) x {ny * nx:,} cells; the file is compressed, "
                f"so usually less), over {limit}: pick fewer variables, a range of "
                f"steps (steps=a:b) or a smaller extent, or set NCVISTA_EXPORT_DIR to a "
                f"disk with room")
        per = max(1, EXPORT_CHUNK_BYTES // max(1, ny * nx * sum(itemsizes)))
        tname = self.time_name or "step"
        handle, tmp = tempfile.mkstemp(prefix="ncvista-export-", suffix=".nc", dir=where)
        os.close(handle)
        path = Path(tmp)
        try:
            with self._lock:
                nc = netCDF4.Dataset(path, "w", format="NETCDF4")
            try:
                self._export_header(nc, picked, firsts, stacked, tname, ny, nx,
                                    chosen, extent)
                for c0 in range(0, len(chosen), per):
                    ids = chosen[c0:c0 + per]
                    when = []
                    for k, name in enumerate(picked):
                        # one block of steps of one variable, filled step by step
                        block = np.empty((len(ids), ny, nx), dtype=firsts[k].dtype)
                        for i, step in enumerate(ids):
                            g = firsts[k] if (c0 == 0 and i == 0) else \
                                self._map_cells(name, step, level, extent) \
                                .transpose(self.lat_dim, self.lon_dim)
                            block[i] = g.values
                            if k == 0:
                                when.append(
                                    g.coords[self.time_name].values
                                    if self.time_name and self.time_name in g.coords
                                    else None)
                        with self._lock:
                            var = nc.variables[re.sub(r"\W+", "_", name).strip("_")
                                               or "field"]
                            if stacked:
                                var[c0:c0 + len(ids), :, :] = block
                            else:
                                var[:, :] = block[0]
                    if stacked:
                        with self._lock:
                            self._export_times(nc, tname, c0, ids, when)
                    del block
            finally:
                with self._lock:
                    nc.close()
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path

    def _export_header(self, nc, picked, firsts, stacked, tname, ny, nx, chosen,
                       extent) -> None:
        """The dimensions, coordinates and variables of an export, and its attributes."""
        with self._lock:
            nc.createDimension(self.lat_dim, ny)
            nc.createDimension(self.lon_dim, nx)
            if stacked:
                nc.createDimension(tname, None)
            first = firsts[0]
            for axis, dim in ((self.lat_name, self.lat_dim), (self.lon_name, self.lon_dim)):
                v = nc.createVariable(axis, "f8", (dim,))
                v[:] = np.asarray(first[axis].values, dtype=np.float64)
                v.setncatts({k: str(a) for k, a in first[axis].attrs.items()
                             if k not in ("_FillValue", "missing_value")})
            if stacked:
                numeric = False
                if self.time_name and self.time_name in first.coords:
                    numeric = np.issubdtype(
                        np.asarray(first.coords[self.time_name].values).dtype,
                        np.datetime64)
                tv = nc.createVariable(tname, "f8" if numeric else "i8", (tname,))
                if numeric:
                    t0 = np.asarray(first.coords[self.time_name].values)
                    tv.units = f"hours since {str(np.datetime_as_string(t0, unit='s'))}"
                    tv.calendar = "proleptic_gregorian"
                    tv.long_name = "time"
                else:
                    tv.long_name = "step number of the run"
            written = {self.lat_name, self.lon_name} | ({tname} if stacked else set())
            labels = []
            for k, name in enumerate(picked):
                f = firsts[k]
                label = re.sub(r"\W+", "_", name).strip("_") or "field"
                fill = np.nan if f.dtype.kind == "f" else None
                dims = (tname, self.lat_dim, self.lon_dim) if stacked \
                    else (self.lat_dim, self.lon_dim)
                var = nc.createVariable(
                    label, f.dtype if f.dtype.kind == "f" else "f8", dims, zlib=True,
                    complevel=1, fill_value=fill,
                    chunksizes=(1, ny, nx) if stacked else None)
                labels.append(label)
                # whole chunks are written once, so a cache only holds memory
                var.set_var_chunk_cache(size=1 << 20, nelems=521, preemption=0.75)
                attrs = {k2: v2 for k2, v2 in f.attrs.items()
                         if k2 not in ("_FillValue", "missing_value")}
                if name in self._saved:
                    attrs.update(expression=self._saved[name],
                                 history=f"ncvista saved variable {name} = "
                                         f"{self._saved[name]} (session only)")
                var.setncatts({k2: v2 if isinstance(v2, (int, float, str))
                               else str(v2) for k2, v2 in attrs.items()})
                # the scalar coordinates the step and level leave behind, once
                names_ = [c for c in f.coords if f.coords[c].ndim == 0 and c not in written]
                for c in names_:
                    if stacked and c == self.time_name:
                        continue
                    val = np.asarray(f.coords[c].values)
                    if np.issubdtype(val.dtype, np.datetime64):
                        sv = nc.createVariable(c, "f8", ())
                        sv.units = "hours since 1970-01-01 00:00:00"
                        sv[()] = (val - np.datetime64(0, "s")) / np.timedelta64(1, "h")
                    elif val.dtype.kind in "iuf":
                        sv = nc.createVariable(c, val.dtype, ())
                        sv[()] = val
                    else:
                        sv = nc.createVariable(c, str, ())
                        sv[()] = str(val)
                    sv.setncatts({k2: str(v2) for k2, v2 in f.coords[c].attrs.items()
                                  if k2 not in ("_FillValue", "missing_value")})
                    written.add(c)
            # the step and level each variable was cut at are coordinates, not data
            scalars = " ".join(sorted(c for c in written if c in nc.variables
                                      and nc.variables[c].ndim == 0))
            if scalars:
                for label in labels:
                    nc.variables[label].coordinates = scalars
            nc.source = ", ".join(f.name for f in self.files[:20]) + \
                (" ..." if len(self.files) > 20 else "")
            nc.history = f"ncvista netCDF export of {', '.join(picked)}"

    def _export_times(self, nc, tname, c0, ids, when) -> None:
        """The time coordinate of the steps just written (hours since the first, or
        the run's step numbers), caller holding the lock."""
        tv = nc.variables[tname]
        if tv.dtype.kind == "f":
            base = np.datetime64(tv.units.split("since", 1)[1].strip().replace(" ", "T"))
            vals = [(np.asarray(w, dtype="datetime64[ns]") - base) / np.timedelta64(1, "h")
                    for w in when]
            tv[c0:c0 + len(ids)] = np.asarray(vals, dtype=np.float64)
        else:
            tv[c0:c0 + len(ids)] = np.asarray(ids, dtype=np.int64)

    def netcdf(self, var, time, level, extent, nx=None, ny=None, kind=None,
               lon=None, lat=None, hov=None, layers=None, colour=None,
               sec=None) -> bytes:
        """The numbers behind a map, a Hovmöller or a section, as netCDF. A map
        is the grid's own cells (not resampled to pixels) whose centres are in
        `extent`, as `extreme` counts them; its step and level stay as scalar
        coordinates. Other kinds: not yet."""
        if kind in (None, "map"):
            kind, da = "map", self._map_cells(var, time, level, extent)
        elif kind not in ("hovmoller", "section"):
            raise NotImplementedError(
                "netCDF export is implemented for the map, the Hovmöller and the "
                "section")
        else:
            da = self.section(var, time, extent, sec) if kind == "section" \
                else self._hov_result(var, level, hov, extent)
        ds = da.to_dataset()
        ds.attrs.update(source=", ".join(f.name for f in self.files[:20]) +
                        (" ..." if len(self.files) > 20 else ""),
                        history=f"ncvista {kind} export")
        # writing netCDF4 bytes is HDF5 too, and a Hovmöller job may be reading
        # on another thread: the same process-wide lock every read takes
        with self._lock:
            return bytes(ds.to_netcdf())
