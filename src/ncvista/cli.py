"""The `vista` command: any netCDF or Zarr file on a lat/lon grid, in a browser.

    vista FILE...                 open the viewer (files, globs or a directory,
                                  read as one time axis)
    vista info FILE...            the grid, the steps and the fields
    vista plot FILE... VAR        one step to a PNG
    vista fetch-coastlines        fetch the map layers once, for offline use

`vista FILE` needs no gmpas. Installed beside gmpas, ncvista is also its
lat/lon add-on: `gmpas view FILE` reaches the same viewer.

ncview's options are accepted, so an ncview command line runs as it is
(`NCVIEW`): the ones with a browser meaning are applied, the ones that need a
viewer feature vista does not have yet are named as such, and the X11 window
options are noted as meaningless in a browser. None is silently ignored.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

#: the default port: gmpas uses 8765, so the two can run side by side
DEFAULT_PORT = 8766
COMMANDS = ("info", "plot", "fetch-coastlines")

#: ncview 2.1's options (`ncview -h`): name -> (how many values, what vista
#: does with it). "applied" options are read in `_ncview_view`.
NCVIEW = {
    "-nc": (1, "applied"),             # number of colours: the page's colour levels
    "-missvalrgb": (3, "applied"),     # R G B for missing values
    "-mtitle": (1, "applied"),         # the title
    "-w": (0, "applied"),              # the warranty, and
    "-c": (0, "applied"),              # the copying terms
    "-autoscale": (0, "not yet"),      # a colour range per frame
    "-minmax": (1, "not yet"),         # all|fast|med|slow: steps scanned for the range
    "-no_auto_overlay": (0, "not yet"),
    "-frames": (0, "not yet"),         # every frame to a PNG
    "-calendar": (1, "not yet"),
    "-no1d": (0, "browser"),           # 1-D fields are not offered as maps anyway
    "-repl": (0, "browser"), "-noautoflip": (0, "browser"), "-private": (0, "browser"),
    "-small": (0, "browser"), "-maxsize": (1, "browser"), "-shrink_mode": (0, "browser"),
    "-listsel_max": (1, "browser"), "-no_color_ndims": (0, "browser"),
    "-beep": (0, "browser"), "-pause_on_restart": (0, "browser"), "-extra": (0, "browser"),
    "-debug": (0, "browser"),
}
TERMS = ("ncvista comes with ABSOLUTELY NO WARRANTY and is free software under the "
         "MIT License: see the LICENSE file of github.com/nmathewa/ncvista.")


def _shown(paths) -> str:
    return paths[0] if len(paths) == 1 else f"{paths[0]} (+{len(paths) - 1} more)"


def _ncview_options(argv: list[str]) -> tuple[list[str], dict]:
    """ncview's options taken out of `argv`: (the rest, {option: values}).
    Raises SystemExit naming an option that is missing its values."""
    rest, given, i = [], {}, 0
    while i < len(argv):
        name = argv[i]
        if name in NCVIEW:
            n = NCVIEW[name][0]
            values = argv[i + 1:i + 1 + n]
            if len(values) != n:
                raise SystemExit(f"vista: {name} takes {n} value{'s' if n != 1 else ''}")
            given[name] = values
            i += 1 + n
            continue
        rest.append(name)
        i += 1
    return rest, given


def _ncview_startup(given: dict) -> str:
    """The startup script the applied ncview options describe, and a note on
    stderr for each one vista does not apply."""
    lines = []
    for name, values in given.items():
        how = NCVIEW[name][1]
        if how == "not yet":
            print(f"vista: {name} is not in vista yet; opening without it", file=sys.stderr)
        elif how == "browser":
            print(f"vista: {name} is an ncview window option, with no meaning in a "
                  f"browser", file=sys.stderr)
        elif name == "-nc":
            try:
                n = int(values[0])
            except ValueError:
                raise SystemExit("vista: -nc takes a number of colours") from None
            lines.append(f"levels = {n}")
        elif name == "-missvalrgb":
            try:
                rgb = [int(v) for v in values]
            except ValueError:
                rgb = []
            if len(rgb) != 3 or not all(0 <= v <= 255 for v in rgb):
                raise SystemExit("vista: -missvalrgb takes three integers, 0 to 255")
            lines.append("missing_color = #" + "".join(f"{v:02x}" for v in rgb))
    return "\n".join(lines)


def _root_for(given, first) -> Path:
    """The folder the page may open files from: `--root`, else where vista was
    started if the file is under it, else the file's own folder."""
    if given:
        root = Path(given).expanduser().resolve()
        if not root.is_dir():
            raise SystemExit(f"vista: --root {given!r} is not a folder")
        return root
    here = Path.cwd().resolve()
    first = Path(first).resolve()
    return here if here == first or here in first.parents else first.parent


def _view(args) -> int:
    """Serve the viewer for the files: the steps are counted in the
    background, so a long run starts at once."""
    from ._base import script
    from ._base.dashboard import Source, serve
    from ._base.viewer import PAGE, _handler
    from .browse import Session
    from .viewer import GenericViewer

    startup = _ncview_startup(args.ncview)
    if startup:
        script.set_startup(startup)

    gv = GenericViewer(args.path, background_scan=True)
    n_files = len(gv.files)
    if gv.needs_setup:
        # served anyway: the page can ask which dimension is which
        print(f"vista: {gv.setup_problem}\n"
              f"  starting anyway -- choose the dimensions in the browser.",
              file=sys.stderr)
        detail = f"{gv.title} · {n_files} file{'s' if n_files != 1 else ''} · " \
                 f"grid not worked out yet"
    else:
        counted = ("steps counted in the background" if gv.scanning
                   else f"{gv.steps} step{'s' if gv.steps != 1 else ''}")
        detail = (f"{gv.title} · {gv.nx}x{gv.ny} grid · {n_files} "
                  f"file{'s' if n_files != 1 else ''} · {counted}")
    session = Session(gv, _root_for(args.root, gv.path))
    source = Source("run", "data", detail, _handler(session, PAGE))
    serve([source], port=DEFAULT_PORT if args.port is None else args.port,
          host=args.host, open_browser=args.browser,
          strict_port=args.port is not None,   # the default wanders if busy
          banner=f"vista · {args.ncview.get('-mtitle', [gv.title])[0]}",
          token=not args.no_token)
    return 0


def _info_json(gv) -> int:
    """`vista info --json`: the file as data, or {"error": ...} and exit 1."""
    import json

    from . import agent
    from ._base import script

    if gv.needs_setup:
        print(json.dumps({"error": f"this file's grid has not been worked out: "
                                   f"{gv.setup_problem}"}))
        return 1
    print(json.dumps(agent.summary(gv.describe(), script.keys())))
    return 0


def _info(args) -> int:
    from .viewer import GenericViewer

    gv = GenericViewer(args.path)
    try:
        if args.json:
            return _info_json(gv)
        print(f"# {gv.title}")
        if gv.needs_setup:
            print(f"grid      : not worked out -- {gv.setup_problem}")
            return 1
        lo, hi, la, lb = gv.home
        print(f"grid      : {gv.ny} x {gv.nx} ({gv.lat_name}, {gv.lon_name}), "
              f"{'global' if gv.cyclic else 'regional'}")
        print(f"extent    : lon {lo:.2f} .. {hi:.2f}, lat {la:.2f} .. {lb:.2f}")
        n = len(gv.files)
        span = f" ({gv.labels[0]} .. {gv.labels[-1]})" if gv.labels else ""
        print(f"steps     : {gv.steps} across {n} file{'s' if n != 1 else ''}{span}")
        on_map = [r for r in gv.describe()["variables"] if r["spatial"]]
        print()
        print(f"## on the grid ({len(on_map)})")
        for r in on_map[:args.limit]:
            da = gv.ds[r["name"]]
            print(f"  {r['name']} {tuple(da.dims)}  {da.attrs.get('units', '')}".rstrip())
        if len(on_map) > args.limit:
            print(f"  ... and {len(on_map) - args.limit} more")
    finally:
        gv.close()
    return 0


def _plot_script(args) -> str:
    """The flags as script lines, then `--script` (a file, or the text itself),
    so that what a script says wins over a flag."""
    lines = [f"var = {args.var}"]
    for key, value in (("time", args.time), ("level", args.level), ("region", args.region),
                       ("kind", args.kind), ("cmap", args.cmap), ("vmin", args.vmin),
                       ("vmax", args.vmax)):
        if value not in (None, ""):
            lines.append(f"{key} = {value}")
    if args.script:
        given = Path(args.script)
        lines.append(given.read_text() if "\n" not in args.script and given.is_file()
                     else args.script)
    return "\n".join(lines)


def _plot(args) -> int:
    """One step, as the viewer's figure export draws it."""
    import json

    from ._base import script
    from .view import ViewState
    from .viewer import GenericViewer

    if args.vmin is not None and args.vmax is not None and args.vmin >= args.vmax:
        print(f"vista: --vmin ({args.vmin:g}) must be below --vmax ({args.vmax:g})",
              file=sys.stderr)
        return 1
    gv = GenericViewer(args.path, strict=True)
    try:
        if gv.needs_setup:
            print(f"vista: this file's grid has not been worked out: {gv.setup_problem}",
                  file=sys.stderr)
            return 1
        meta = gv.describe()
        view = ViewState()
        try:
            view.apply(_plot_script(args), meta)
        except script.ScriptError as exc:
            print(f"vista: {exc}", file=sys.stderr)
            return 1
        held, now = view.current(meta)
        if held.get("proj"):
            print(f"vista: proj = {held['proj']}: vista plot draws the lon/lat map; "
                  f"the browser draws other projections", file=sys.stderr)
            return 1
        point = held.get("point") or (None, None)
        png = gv.figure(
            now["var"], now["time"], now["level"], now["extent"],
            held.get("cmap") or "viridis", held.get("vmin"), held.get("vmax"),
            style=args.style, kind=now["kind"], lon=point[0], lat=point[1],
            layers=json.dumps(held["layers"]) if held.get("layers") else None,
            colour=json.dumps(held["colour"]) if held.get("colour") else None)
        shown = view.describe(gv, meta)
    finally:
        gv.close()
    out = Path(args.out)
    out.write_bytes(png)
    if args.json:
        from .agent import image_size

        width, height = image_size(png) or (None, None)
        print(json.dumps({"file": str(out), "size": {"width": width, "height": height,
                                                      "unit": "pixels"},
                          "view": shown["view"], "shown": shown["shown"],
                          "range": shown["range"]}))
    else:
        print(out)
    return 0


def _fetch_coastlines(args) -> int:
    """Fetch every map layer at every scale: on a machine with internet,
    before vista is used where there is none."""
    from ._base import naturalearth

    missing = naturalearth.fetch_all()
    if missing:
        print(f"vista: {missing} layer(s) could not be fetched", file=sys.stderr)
    return 1 if missing else 0


def _parser(command: str) -> argparse.ArgumentParser:
    if command == "info":
        p = argparse.ArgumentParser(prog="vista info",
                                    description="the grid, the steps and the fields")
        p.add_argument("path", nargs="+", metavar="PATH",
                       help="file, directory, or glob (quoted or not)")
        p.add_argument("--limit", type=int, default=40,
                       help="list at most this many fields (default 40)")
        p.add_argument("--json", action="store_true",
                       help="the same facts as JSON, as /api/context?format=json "
                            "answers (no --limit)")
        p.set_defaults(func=_info)
        return p
    if command == "fetch-coastlines":
        p = argparse.ArgumentParser(
            prog="vista fetch-coastlines",
            description="Fetch the coastlines and map features (Natural Earth) at every "
                        "scale, on a machine with internet, for use where there is none. "
                        "They go to cartopy's data folder; set CARTOPY_DATA_DIR to read "
                        "them from a copied folder instead.")
        p.set_defaults(func=_fetch_coastlines)
        return p
    if command == "plot":
        p = argparse.ArgumentParser(prog="vista plot", description="one step to a PNG")
        p.add_argument("path", nargs="+", metavar="PATH")
        p.add_argument("var", help="the field to plot, or an expression such as "
                                   "'t2m - 273.15'")
        p.add_argument("-o", "--out", default="plot.png", help="output path")
        p.add_argument("-t", "--time", default=None,
                       help="a step number (0 first, -1 last) or its label (default 0)")
        p.add_argument("-l", "--level", type=int, default=None,
                       help="a level number, 0 first (default 0)")
        p.add_argument("-r", "--region", default=None,
                       help="west,east,south,north in degrees, or a place name "
                            "(default: the whole file)")
        p.add_argument("-k", "--kind", default=None,
                       help="the plot: map (default), contourf, contour, pcolormesh, "
                            "hist, series, ...")
        p.add_argument("--cmap", default="")
        p.add_argument("--vmin", type=float, default=None)
        p.add_argument("--vmax", type=float, default=None)
        p.add_argument("--style", default="paper")
        p.add_argument("--script", default=None, metavar="TEXT_OR_FILE",
                       help="a view written as `key = value` lines, as in the browser's "
                            "script box; it wins over the flags above")
        p.add_argument("--json", action="store_true",
                       help="print what was drawn as JSON (the view, its resolved step "
                            "and level, the range of values) instead of the path")
        p.set_defaults(func=_plot)
        return p
    p = argparse.ArgumentParser(
        prog="vista", description="Any netCDF or Zarr file on a lat/lon grid, in a "
        "browser. Also: `vista info FILE`, `vista plot FILE VAR`. ncview's options "
        "are accepted too: -nc N, -missvalrgb R G B and -mtitle T are applied; the "
        "rest are named as not in vista yet, or as window options.",
        allow_abbrev=False)
    p.add_argument("path", nargs="+", metavar="PATH",
                   help="file, directory, or glob (quoted or not), read as one time axis")
    p.add_argument("-p", "--port", type=int, default=None,
                   help=f"port (default {DEFAULT_PORT}; the default wanders if busy, "
                        f"an explicit one fails instead)")
    p.add_argument("--host", default="127.0.0.1",
                   help="interface to bind. Use 0.0.0.0 on an HPC compute node so a "
                        "tunnel from the login node can reach it")
    p.add_argument("--browser", action="store_true",
                   help="also try to open a browser here (off by default)")
    p.add_argument("--root", default=None, metavar="DIR",
                   help="the folder the page may open files from (default: the folder "
                        "vista was started in, or the file's own if it is not under it)")
    p.add_argument("--no-token", action="store_true",
                   help="serve without the access token in the address")
    p.set_defaults(func=_view)
    return p


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] in (["--version"], ["-V"]):
        from . import __version__

        print(f"vista {__version__}")
        return 0
    command = argv[0] if argv and argv[0] in COMMANDS else ""
    given = {}
    if not command:
        argv, given = _ncview_options(argv)
        if "-w" in given or "-c" in given:
            print(TERMS)
            if not argv:
                return 0
    args = _parser(command).parse_args(argv[1:] if command else argv)
    args.ncview = given
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, ModuleNotFoundError) as exc:
        print(f"vista: {exc}", file=sys.stderr)
        return 1
    except (KeyError, IndexError, NotImplementedError) as exc:
        from .agent import error_body

        print(f"vista: {error_body(exc)[1]['error']}", file=sys.stderr)
        return 1
    except Exception as exc:                    # a fault: say so, without a traceback
        if os.environ.get("VISTA_DEBUG"):
            raise
        print(f"vista: {type(exc).__name__}: {exc} (VISTA_DEBUG=1 shows the traceback)",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
