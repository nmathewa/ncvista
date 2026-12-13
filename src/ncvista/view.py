"""The view a server holds: what is being shown, as data.

A client that drives ncvista over HTTP otherwise has to remember, between
requests, every setting it has made, and builds each URL itself. `/api/view`
keeps them: a change is written as a script (the same words as the script box
-- `var = t2m`, `time = 3`, `region = Manus`, `cmap = RdBu_r`) and applied to
the held view; the answer is the view, what it resolves to (the step's label,
the level's value, the extent), the range of values it shows (or why there is
none), and the URLs that draw it.

One view per server, shared by whoever asks. The browser page keeps its own
state and does not follow this one yet.
"""

from __future__ import annotations

import json
import math
import threading
from urllib.parse import urlencode

from ._base import script as _script
from .agent import PLOT_H, PLOT_W

#: what a script may unset with `key =`, back to the file's own default
_SCALARS = ("var", "time", "level", "kind", "cmap", "vmin", "vmax", "proj", "plon",
            "plat", "region", "box", "layers", "point")


class ViewState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: dict = {}

    def reset(self) -> None:
        with self._lock:
            self._held = {}

    # -- changing ------------------------------------------------------------

    def apply(self, text: str, meta: dict) -> list[str]:
        """Apply script `text` to the held view; returns the script's notes.
        Raises ScriptError (a ValueError) and changes nothing if it, or what
        it makes of the view, is not valid for this file."""
        with self._lock:
            shown = self._resolved(self._held, meta)["var"]
            _, got = _script.read(text, meta, shown)
            new = {**self._held}
            for key in _SCALARS:
                if key in got:
                    if got[key] is None or (key == "proj" and got[key] in ("", "lonlat")):
                        new.pop(key, None)
                        if key == "proj":                 # back to the lon/lat map
                            new.pop("plon", None)
                            new.pop("plat", None)
                    else:
                        new[key] = got[key]
            if "colour" in got:
                colour = {**new.get("colour", {})}
                for key, value in got["colour"].items():
                    if value is None:
                        colour.pop(key, None)
                    else:
                        colour[key] = value
                new["colour"] = colour
            if "region" in got and "box" not in got:
                new.pop("box", None)
            if "box" in got and "region" not in got:
                new.pop("region", None)
            self._check(new, meta, "var" in got, "level" in got, "kind" in got)
            self._held = new
            return list(got.get("notes", []))

    @staticmethod
    def _variable(name: str, meta: dict) -> dict | None:
        return next((v for v in meta["variables"] if v["name"] == name), None)

    def _check(self, new: dict, meta: dict, changed_var: bool, level_given: bool,
               kind_given: bool) -> None:
        var = self._resolved(new, meta)["var"]
        row = self._variable(var, meta)
        if row is None:
            return                      # an expression: its fields are checked when drawn
        if changed_var and not level_given and new.get("level", 0) > row["levels"] - 1:
            new["level"] = row["levels"] - 1      # the level follows the variable
        if changed_var and not kind_given and new.get("kind") not in (None, *row["kinds"]):
            new.pop("kind")                       # a plot this variable lacks: the map
        kind = new.get("kind")
        if kind and kind not in row["kinds"]:
            raise _script.ScriptError(
                f"kind: {var} has no {kind} plot; one of {', '.join(row['kinds'])}")
        level = new.get("level", 0)
        if not 0 <= level < row["levels"]:
            raise _script.ScriptError(
                f"level: {level} is outside {var}'s {row['levels']} level(s), "
                f"0 to {row['levels'] - 1}")
        steps = meta["steps"]
        time = new.get("time", 0)
        if steps and not -steps <= time < steps:
            raise _script.ScriptError(
                f"time: step {time} is outside the {steps} steps, 0 to {steps - 1}")

    # -- reading -------------------------------------------------------------

    def current(self, meta: dict) -> tuple[dict, dict]:
        """(what has been set, what the view resolves to): for a caller that
        draws it itself, as `vista plot` does."""
        with self._lock:
            held = {**self._held}
        return held, self._resolved(held, meta)

    @staticmethod
    def _resolved(held: dict, meta: dict) -> dict:
        first = next((v["name"] for v in meta["variables"] if v["spatial"]),
                     meta["variables"][0]["name"] if meta["variables"] else "")
        steps = max(meta["steps"], 1)
        time = held.get("time", 0)
        return {
            "var": held.get("var", first),
            "time": time % steps if steps else 0,
            "level": held.get("level", 0),
            "kind": held.get("kind", "map"),
            "extent": list(held.get("box") or held.get("region") or meta["home"]),
        }

    def describe(self, viewer, meta: dict) -> dict:
        """The view as data: see the module's docstring."""
        with self._lock:
            held = {**self._held}
        r = self._resolved(held, meta)
        row = self._variable(r["var"], meta) or {}
        level_value = None
        if row.get("level_values") and r["level"] < len(row["level_values"]):
            level_value = row["level_values"][r["level"]]
        proj = held.get("proj")
        out = {
            "view": {**held},
            "shown": {
                "var": r["var"], "label": row.get("label", r["var"]),
                "units": row.get("units", ""), "kind": r["kind"],
                "time": {"index": r["time"], "label": meta["labels"][r["time"]]
                         if meta["labels"] else None},
                "level": {"index": r["level"], "value": level_value,
                          "units": row.get("level_units", "")},
                "extent": r["extent"],
                "extent_units": "degrees" if not proj or proj in ("", "lonlat")
                                else f"{proj} projection units",
                "cmap": held.get("cmap", "viridis"),
                "colour": held.get("colour", {}),
            },
        }
        out["grid_in_view"] = self._cells(viewer, r, held)
        out["range"] = self._range(viewer, r, held)
        try:
            out["fetch"] = self._urls(viewer, r, held)
        except ValueError as exc:   # a projection that does not frame this box
            out["fetch"] = {"unavailable": str(exc)}
        return out

    @staticmethod
    def _cells(viewer, r: dict, held: dict) -> dict | None:
        """How many grid points the view holds along each axis, and where the
        first and last are, in degrees: lon from west to east, lat from south
        to north. None in a projection, whose extent is not in degrees."""
        if held.get("proj"):
            return None
        try:
            return viewer.box_cells(r["extent"])
        except ValueError as exc:
            return {"unavailable": str(exc)}

    @staticmethod
    def _range(viewer, r: dict, held: dict) -> dict | None:
        """The smallest and largest value in the view, with where: the numbers
        behind the picture. None, with the reason, when it cannot be read."""
        if held.get("proj"):
            return {"unavailable": "the view is in a projection; the range is read "
                                   "for the lon/lat map (`proj =` to go back)"}
        if r["kind"] in ("hist", "series", "profile", "hovmoller", "section", "layers"):
            return {"unavailable": f"a {r['kind']} plot is not one map of values; "
                                   "ask /api/extreme for the map's largest and smallest"}
        box = r["extent"]
        try:
            lo = viewer.extreme(r["var"], r["time"], r["level"], box, "min")
            hi = viewer.extreme(r["var"], r["time"], r["level"], box, "max")
        except (ValueError, KeyError, IndexError, NotImplementedError) as exc:
            return {"unavailable": str(exc)}
        def clean(v):
            return None if isinstance(v, float) and not math.isfinite(v) else v
        return {"min": clean(lo["value"]), "min_at": [lo["lon"], lo["lat"]],
                "max": clean(hi["value"]), "max_at": [hi["lon"], hi["lat"]],
                "cells": hi.get("cells")}

    @staticmethod
    def _urls(viewer, r: dict, held: dict) -> dict:
        """Requests that draw this view, ready to GET."""
        extent = r["extent"]
        proj = held.get("proj")
        centre: dict = {}
        if proj:
            from ._base.projection import make_crs, projected_extent
            from ._base.viewer import _proj_params

            q = {"proj": proj, **{k: str(held[k]) for k in ("plon", "plat") if k in held}}
            proj, params = _proj_params(q, viewer)  # `auto`, a missing centre: resolved
            centre = {k: params[p] for k, p in (("plon", "central_longitude"),
                                                ("plat", "central_latitude"))
                      if p in params}
            if params.get("standard_parallels"):
                centre["psp"] = ",".join(f"{v:g}" for v in params["standard_parallels"])
            if "box" not in held:
                extent = list(projected_extent(make_crs(proj, params), list(r["extent"])))
        base = {"var": r["var"], "time": r["time"], "level": r["level"],
                "extent": ",".join(f"{v:g}" for v in extent)}
        for key in ("cmap", "vmin", "vmax"):
            if key in held:
                base[key] = held[key]
        if held.get("colour"):
            base["colour"] = json.dumps(held["colour"], separators=(",", ":"))
        if proj:
            base["proj"] = proj
            base.update(centre)
        out = {}
        if r["kind"] == "map":
            width, height = viewer.frame_size(extent=extent, proj=proj or None)
            out["frame"] = "/api/frame?" + urlencode({**base, "nx": width, "ny": height})
            # the coastlines, to lay over it: same extent, same size, same projection
            over = {k: base[k] for k in ("extent", "proj", "plon", "plat", "psp")
                    if k in base}
            out["overlay"] = "/api/overlay?" + urlencode(
                {**over, "nx": width, "ny": height})
        else:
            width, height = viewer.plot_size(PLOT_W, PLOT_H)
            plot = {**base, "kind": r["kind"], "w": width, "h": height}
            if r["kind"] == "layers" and held.get("layers"):
                plot["layers"] = json.dumps(held["layers"], separators=(",", ":"))
            if held.get("point"):
                plot["lon"], plot["lat"] = held["point"]
            out["plot"] = "/api/plot?" + urlencode(plot)
        out["size"] = {"width": width, "height": height, "unit": "pixels"}
        out["export_figure"] = "/api/export/figure?" + urlencode(
            {**base, **({"kind": r["kind"]} if r["kind"] != "map" else {})})
        return out
