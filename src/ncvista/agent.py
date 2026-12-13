"""What a client that cannot see the page needs to drive ncvista: the routes
and their parameters, a short account of the open file, and errors that say
how to correct the request.

ncvista runs no model. This module only makes a client's first try right:

- `ROUTES` is the one list of routes (`/api/routes` serves it). A test fails
  if the server answers a path this list leaves out.
- `summary` / `context_text` describe the open file in about a thousand
  tokens (`/api/context`, `vista info --json`), from what `/api/meta` is
  built from, so the two cannot disagree.
- `error_body` is the error contract: every error is JSON with `error`, and
  a missing parameter also says which one, for which route, and what the
  route takes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

EXTENT = ("west,east,south,north in degrees, e.g. 146,148,-3,-1 "
          "(west < east, south < north); `home` in /api/meta is the whole file")


@dataclass(frozen=True)
class Route:
    path: str
    summary: str
    params: dict[str, str] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    returns: str = "JSON"


_PROJ = {
    "proj": "a name from `projections` in /api/meta; with it, `extent` is in the "
            "projection's own units",
    "plon": "the projection's central longitude",
    "plat": "the projection's central latitude",
    "psp": "LambertConformal standard parallels, lat1,lat2",
}
_VIEW = {
    "var": "a variable name, or an expression such as t2m - 273.15",
    "time": "step index, 0 is the first, as listed in `labels` (default 0)",
    "level": "level index, 0 is the first (default 0)",
    "extent": EXTENT,
    "cmap": "a palette name from `cmaps` in /api/meta (default viridis)",
    "vmin": "bottom of the colour range (default: the data's)",
    "vmax": "top of the colour range; must be above vmin",
    "colour": "JSON object of colour options: see `colour_options` in /api/meta",
}
_POINT = {"lon": "longitude in degrees", "lat": "latitude in degrees"}


def _p(base: dict, *names: str, **extra: str) -> dict[str, str]:
    return {**{n: base[n] for n in names}, **extra}


ROUTES: tuple[Route, ...] = (
    Route("/api/routes", "this list"),
    Route("/api/context", "the open file in about a thousand tokens: grid, steps, "
          "variables, palettes, script keys",
          {"format": "`json` for the same facts as data (default: plain text)"},
          returns="text/plain, or JSON with format=json"),
    Route("/api/meta", "everything the page knows about the file: variables with "
          "their levels, labels, palettes, projections, layer schema, script keys"),
    Route("/api/status", "whether the time axis is still being scanned, and its steps"),
    Route("/api/view", "the view the server holds, as data: change it with a script, "
          "read what it shows (step label, level value, extent), the smallest and "
          "largest value in it, and the URLs that draw it. One view per server, "
          "shared by every client",
          {"text": "a script of `key = value` lines (var, time, level, region, "
                   "cmap, vmin, vmax, kind, proj, ...); changes only what it names; "
                   "`key =` puts a setting back",
           "reset": "1 to return to the file's own view"}),
    Route("/api/frame", "one map step as a PNG covering `extent` exactly (see "
          "`images`); its size is in X-Width and X-Height, the data range in "
          "X-Range, X-Data-Range and X-Colorbar",
          {**_p(_VIEW, "var", "time", "level", "extent", "cmap", "vmin", "vmax",
                "colour"),
           "nx": "pixels across (default: the extent's own shape at the grid's "
                  "resolution, 512 to 2048 on the longer side)",
           "ny": "pixels down (one of nx, ny gives the other by the extent's shape)",
           "compress": "PNG compression 0-9 (default 1)", **_PROJ},
          ("var", "extent"), "image/png"),
    Route("/api/plot", "the same data drawn as a plot kind, with axes",
          {**_p(_VIEW, "var", "time", "level", "extent", "cmap", "vmin", "vmax",
                "colour"),
           "kind": "a plot kind from the variable's `kinds` in /api/meta (map, "
                   "contourf, hist, series, layers...). Missing or `auto` is the "
                   "variable's first kind; the one drawn is in the X-Kind header",
           "layers": "JSON list of layers for kind=layers: see `layer_schema`",
           **_POINT, "w": "pixels across (default 900, 200 to 4000)",
           "h": "pixels down (default 560, 150 to 3000)"},
          ("var", "extent"), "image/png"),
    Route("/api/overlay", "coastlines and map features as a transparent PNG for a frame",
          {"extent": EXTENT, "nx": "pixels across", "ny": "pixels down", **_PROJ},
          ("extent",), "image/png"),
    Route("/api/export/figure", "a publication figure of one step",
          {**_p(_VIEW, "var", "time", "level", "extent", "cmap", "vmin", "vmax",
                "colour"),
           "style": "figure style (default paper)", "kind": "plot kind",
           "layers": "JSON layers"},
          ("var", "extent"), "image/png"),
    Route("/api/export/gif", "every step as an animated GIF",
          {**_p(_VIEW, "var", "level", "extent", "cmap", "vmin", "vmax", "colour"),
           "fps": "frames per second (default 8)", "nx": "pixels across",
           "ny": "pixels down"},
          ("var", "extent"), "image/gif"),
    Route("/api/export/netcdf", "one step as a netCDF file: the grid's own cells "
          "inside the box (not pixels), or a Hovmöller or section with kind=",
          {**_p(_VIEW, "var", "time", "level", "extent", "colour"),
           "nx": "pixels across", "ny": "pixels down"},
          ("var", "extent"), "application/x-netcdf"),
    Route("/api/probe", "the value at one place and step",
          {**_POINT, **_p(_VIEW, "var", "time", "level")},
          ("lon", "lat", "var")),
    Route("/api/extreme", "where the largest or smallest value in a box is "
          "(cells whose centres are inside the box only)",
          {**_p(_VIEW, "var", "time", "level", "extent"),
           "what": "`max` or `min` (default max)"},
          ("var", "extent")),
    Route("/api/data", "the numbers for a box at one step and level: cell count, "
          "missing, min, max, and mean and standard deviation both area_weighted "
          "(cos latitude) and unweighted, named for what they are",
          {**_p(_VIEW, "var", "time", "level", "extent")}, ("var", "extent")),
    Route("/api/profile", "values down the levels at one place and step",
          {**_POINT, **_p(_VIEW, "var", "time")}, ("lon", "lat", "var")),
    Route("/api/series", "a variable over time at one place; long reads run as a job "
          "to poll",
          {**_POINT, **_p(_VIEW, "var", "level"),
           "warm": "1 to start reading without waiting",
           "stop": "1 to cancel the read"},
          ("lon", "lat", "var")),
    Route("/api/reduce", "a field reduced over time (mean, max...), as a job to poll",
          {**_p(_VIEW, "var", "level"), "go": "1 to start", "cancel": "1 to stop"},
          ("var",)),
    Route("/api/script", "a view written as `key = value` lines, checked: returns "
          "the state it sets, or an error saying what is wrong",
          {"text": "the script; keys are listed in `script` in /api/meta",
           "shown": "the field on screen, for an overlay written alone"}),
    Route("/api/dims", "tell ncvista which dimensions are x, y, time and level "
          "when it could not work them out",
          {"map": "JSON object {role: dimension}, roles in `setup.options`"}),
    Route("/api/layers/bind", "match a saved layer preset's fields to this file's",
          {"stack": "the preset's layers", "map": "JSON object {name: field}"}),
    Route("/api/projview", "the home box of a projection", {"proj": _PROJ["proj"]},
          ("proj",)),
    Route("/api/projbox", "a lon/lat region as the box that holds it in a projection",
          {"region": EXTENT, **_PROJ}, ("region", "proj")),
    Route("/api/unproject", "the cell under a projected x, y",
          {"x": "projected x", "y": "projected y", "tol": "tolerance (default 1)",
           **_PROJ}, ("x", "y", "proj")),
)

AUTH = ("Open the address the server printed, once, with ?token=... A server "
        "started with a token answers that first request with a cookie and a "
        "page that moves on by itself (HTTP 200, not a redirect): keep the "
        "cookie (curl -c jar -b jar; a requests.Session) and send it with every "
        "request. Without it every route is 403.")
ERRORS = ("Failures are JSON {\"error\": text}: 400 for a request that cannot be "
          "met (the text says why, and what is valid), 403 for no cookie, 404 for "
          "a path not in this list, 500 for a fault in ncvista. A missing "
          "parameter also gives \"param\", \"route\" and \"required\".")


VOCABULARY = ("the script's words work in every route: region= (a box, or a place "
              "name such as Manus) for extent=, point=lon,lat for lon= and lat=, "
              "and time= as a label such as 2011-11-30 05:00 for a step index")


def normalise(q: dict, meta: dict) -> dict:
    """`q` with the script's words turned into the route's own: `region` into
    `extent`, `point` into `lon` and `lat`, a time label into its step index.
    The script reads them, so a route and a script cannot disagree. Raises
    ScriptError, a ValueError, saying what is wrong with one."""
    from ._base import script

    out = dict(q)

    def read(key: str, value: str):
        return script.read(f"{key} = {value}", meta)[1].get(key)

    if q.get("region") and not q.get("extent"):
        out["extent"] = ",".join(f"{v:g}" for v in read("region", q["region"]))
    if q.get("point") and not (q.get("lon") or q.get("lat")):
        out["lon"], out["lat"] = (f"{v:g}" for v in read("point", q["point"]))
    if q.get("time"):
        try:
            int(q["time"])
        except ValueError:
            out["time"] = str(read("time", q["time"]))
    return out


def wants_normalising(q: dict) -> bool:
    if q.get("region") or q.get("point"):
        return True
    try:
        int(q.get("time", 0))
    except ValueError:
        return True
    return False


#: /api/plot's size when it is given none (pixels)
PLOT_W, PLOT_H = 900, 560

IMAGES = ("every image answer says its size in pixels in X-Width and X-Height, "
          "as the server drew it -- a size asked for beyond what a route allows "
          "is brought within it, so read the headers, not the request. A map "
          "frame covers its `extent` exactly: its left edge is west, its top is "
          "north, and pixel (px, py) is lon = west + (px + 0.5) / width * "
          "(east - west), lat = north - (py + 0.5) / height * (north - south)")


def image_size(body: bytes) -> tuple[int, int] | None:
    """(width, height) of a PNG or GIF from its header, or None."""
    if body[:8] == b"\x89PNG\r\n\x1a\n" and len(body) >= 24:
        return int.from_bytes(body[16:20], "big"), int.from_bytes(body[20:24], "big")
    if body[:6] in (b"GIF87a", b"GIF89a") and len(body) >= 10:
        return int.from_bytes(body[6:8], "little"), int.from_bytes(body[8:10], "little")
    return None


def size_headers(body: bytes) -> dict[str, str]:
    """X-Width and X-Height for an image body: see IMAGES."""
    size = image_size(body)
    return {} if size is None else {"X-Width": str(size[0]), "X-Height": str(size[1])}


def routes_doc() -> dict:
    return {
        "auth": AUTH, "errors": ERRORS, "vocabulary": VOCABULARY,
        "images": IMAGES,
        "start": "GET /api/context, then /api/routes; /api/view looks at and changes "
                 "what is shown; /api/meta has the full detail",
        "routes": [{"path": r.path, "summary": r.summary, "returns": r.returns,
                    "required": list(r.required), "params": r.params}
                   for r in ROUTES],
    }


def route_for(path: str) -> Route | None:
    for r in ROUTES:
        if r.path == path:
            return r
    return None


def error_body(exc: BaseException, path: str = "") -> tuple[int, dict]:
    """(status, body) for a request that failed: see ERRORS."""
    mistake = isinstance(exc, (ValueError, KeyError, IndexError, NotImplementedError))
    if isinstance(exc, KeyError) and exc.args and isinstance(exc.args[0], str):
        name, route = exc.args[0], route_for(path)
        body: dict = {"error": f"missing parameter {name!r}", "param": name}
        if route is not None:
            body["error"] += f" for {route.path}"
            body["route"] = route.path
            body["required"] = list(route.required)
            body["params"] = route.params
        return 400, body
    if isinstance(exc, IndexError):
        return 400, {"error": "a step or level outside what this file has"}
    if mistake:
        return 400, {"error": str(exc)}
    return 500, {"error": f"{type(exc).__name__}: {exc}"}


def unknown_path(path: str) -> dict:
    near = [r.path for r in ROUTES if path.rstrip("/").rsplit("/", 1)[-1]
            in r.path][:5]
    return {"error": f"no route {path!r}", "see": "/api/routes",
            **({"did_you_mean": near} if near else {})}


# -- the open file ----------------------------------------------------------

def _span(values: list) -> str:
    if not values:
        return ""
    return f"{values[0]:g}..{values[-1]:g}" if len(values) > 1 else f"{values[0]:g}"


def summary(desc: dict, script_keys: dict[str, str] | None = None) -> dict:
    """The open file as data, from a viewer's `describe()`."""
    variables = []
    for v in desc["variables"]:
        row = {"name": v["name"], "label": v["label"], "units": v["units"],
               "levels": v["levels"], "static": v["static"], "on_map": v["spatial"]}
        if v.get("level_values"):
            row["level_values"] = v["level_values"]
            row["level_units"] = v.get("level_units", "")
        variables.append(row)
    labels = desc["labels"]
    west, east, south, north = desc["home"]
    return {
        "file": desc["file"], "files": desc["files"],
        "grid": {"nx": desc["nx"], "ny": desc["ny"], "lon_dim": desc["lon_dim"],
                 "lat_dim": desc["lat_dim"],
                 "global": not desc["regional"],
                 # each axis as the file holds it, index 0 first
                 **({"lon": desc["axes"]["lon"], "lat": desc["axes"]["lat"]}
                    if desc.get("axes") else {})},
        "extent": {"west": west, "east": east, "south": south, "north": north},
        "time": {"dim": desc["time_dim"], "steps": desc["steps"],
                 "first": labels[0] if labels else None,
                 "last": labels[-1] if labels else None,
                 "scanning": desc["scanning"]},
        "variables": variables,
        "plot_kinds": list(desc["kind_caps"]),
        "projections": desc["projections"],
        "palettes": len(desc["cmaps"]),
        "script_keys": script_keys or {},
    }


def _axis_line(a: dict, key: str) -> str:
    """One axis: where index 0 is, where the last index is, the count between."""
    if a["count"] == 0:
        return f"{key}: empty"
    line = f"{a['name'] or key}: {a['count']} points, index 0 = {a['first']:g}"
    if a["count"] > 1:
        line += (f", index {a['count'] - 1} = {a['last']:g}, step {a['step']:g} "
                 f"({a['order']}{'' if a['regular'] else ', uneven'})")
    return line


def context_text(s: dict) -> str:
    g, e, t = s["grid"], s["extent"], s["time"]
    out = [f"# ncvista: {s['file']}",
           f"grid {g['nx']} x {g['ny']} ({g['lon_dim'] or 'lon'} x "
           f"{g['lat_dim'] or 'lat'}), {'global' if g['global'] else 'regional'}; "
           f"extent {e['west']:g},{e['east']:g},{e['south']:g},{e['north']:g} "
           f"(west,east,south,north)"]
    for key in ("lon", "lat"):
        if key in g:
            out.append("  " + _axis_line(g[key], key))
    if t["steps"] > 1 or t["first"]:
        out.append(f"time ({t['dim']}): {t['steps']} steps {t['first']} .. {t['last']}"
                   f"{' (still scanning)' if t['scanning'] else ''}; "
                   "routes take a step index (0 first, -1 last); "
                   "a script also takes a label")
    out.append("variables (name, units, levels):")
    for v in s["variables"]:
        if not v["on_map"]:
            continue
        lv = ""
        if v["levels"] > 1:
            lv = (f"{v['levels']} levels, index 0.."
                  f"{v['levels'] - 1}")
            if v.get("level_values"):
                lv += f" = {_span(v['level_values'])} {v.get('level_units', '')}".rstrip()
        out.append(f"  {v['name']}  {v['units'] or '-'}  {lv or 'single level'}"
                   f"{'  (no time axis)' if v['static'] else ''}")
    off = [v["name"] for v in s["variables"] if not v["on_map"]]
    if off:
        out.append(f"not on the grid: {', '.join(off[:12])}")
    out.append(f"plot kinds: {', '.join(s['plot_kinds'])}")
    out.append(f"projections: {', '.join(s['projections'])} (lon/lat map by default); "
               f"{s['palettes']} palettes, e.g. viridis, RdBu_r, cmo.thermal, "
               "ferret.default (all in /api/meta)")
    if s["script_keys"]:
        out.append("script keys, for GET /api/script?text=: "
                   + ", ".join(s["script_keys"]))
    out.append("a variable may be an expression: t2m - 273.15, hypot(u10, v10), "
               "x.mean('time')")
    out.append("routes also take the script's words: region= (box or place name), "
               "point=lon,lat, time= as a label")
    out.append("images: X-Width and X-Height give the pixel size drawn; a frame "
               "covers its extent exactly, north at the top (see /api/routes `images`)")
    out.append("how: GET /api/routes lists every route and its parameters; "
               "errors are JSON saying what to change")
    return "\n".join(out) + "\n"
