"""What a client does with the open page, as small checked steps.

`/api/ui` (see `uibridge`) reads the page and `/api/ui/do` sends it a whole
command. These are the finer routes on top of them, shaped like napari's layer
tools: list, add, remove, set, reorder, and a batch of those that is all or
nothing. Each one reads the stack the page reported, makes the change here,
checks the new stack the way the page's own draw would, and only then sends it
to the page as a `layers` command -- so a mistake is a 400 that says the
working form, and the page is never asked to draw something that cannot draw.

Also here: a text snapshot of the page (controls with their values and valid
choices) and the arguments for a screenshot drawn on the server from what the
page reported.
"""

from __future__ import annotations

import copy
import json

from ._base import layers as _layers
from ._base.layers import LAYER_KINDS
from .agent import dataset_lines

OPS = ("add", "remove", "set", "reorder")
#: the keys of a layer that are about the layer, not how it draws
_ATTRS = ("opacity", "visible", "level")


def _flag(value, name: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"{name} is true or false, not {value!r}")


def _index(value, stack: dict, name: str = "index") -> int:
    n = len(stack["layers"])
    try:
        i = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} is a layer's number, 0 to {n - 1} "
                         f"(0 is the bottom, drawn first), not {value!r}") from None
    if not 0 <= i < n:
        raise ValueError(f"{name} {i} is not a layer: 0 to {n - 1} "
                         f"(0 is the bottom, drawn first)" if n else
                         f"{name} {i}: there are no layers; add one first")
    return i


def stack_of(state: dict | None, var: str | None) -> tuple[dict, bool]:
    """(the page's layer stack as a copy, whether it is the page's own).

    A page that has not opened its layers has none yet: the stack it would
    start from is used, and the second value says so. Either way each layer has
    all its keys: the page reports only what is not the default.
    """
    state = state or {}
    stack = state.get("layers")
    own = isinstance(stack, dict) and isinstance(stack.get("layers"), list)
    if own:
        stack = copy.deepcopy(stack)
    else:
        if state.get("legend"):
            raise ValueError("the page's layers are too large for it to report: send "
                             "the whole stack with /api/ui/do?layers=")
        if not var:
            raise ValueError("the page has not reported a variable yet: read /api/ui")
        stack = _layers.default_stack(var)
    for layer in stack["layers"]:
        if isinstance(layer, dict):
            layer.setdefault("visible", True)
            layer.setdefault("opacity", 1)
            layer.setdefault("level", "follow")
            layer.setdefault("options", {})
    return stack, own


def title_of(layer: dict) -> str:
    spec = LAYER_KINDS.get(layer["kind"], {})
    where = f"{layer['file']}:" if layer.get("file") else ""
    what = f": {where}{layer['var']}" if layer.get("var") else (
        f": {where}{layer['u']} / {layer['v']}" if layer.get("u") else "")
    return spec.get("label", layer["kind"]) + what


def listing(stack: dict) -> list[dict]:
    """The layers top first, each with the number the other routes take."""
    out = []
    for i in range(len(stack["layers"]) - 1, -1, -1):
        layer = stack["layers"][i]
        row = {"index": i, "kind": layer["kind"], "title": title_of(layer),
               "visible": layer.get("visible", True) is not False,
               "opacity": layer.get("opacity", 1), "level": layer.get("level", "follow"),
               "options": layer.get("options") or {}}
        for key in ("var", "u", "v", "file"):
            if layer.get(key):
                row[key] = layer[key]
        out.append(row)
    return out


def _options(value, what: str) -> dict:
    if value in (None, ""):
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{what}: options is a JSON object, {exc}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{what}: options is a JSON object {{name: value}}; the names "
                         f"are in `layer_schema` in /api/meta")
    return value


def _attribute(layer: dict, key: str, value) -> None:
    if key == "opacity":
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"opacity is a number from 0 (clear) to 1 (solid), "
                             f"not {value!r}") from None
        layer["opacity"] = min(1.0, max(0.0, number))
    elif key == "visible":
        layer["visible"] = _flag(value, "visible")
    elif key == "level":
        if str(value) == "follow":
            layer["level"] = "follow"
        else:
            try:
                layer["level"] = int(value)
            except (TypeError, ValueError):
                raise ValueError(f"level is a level number, or follow for the "
                                 f"level the page is at, not {value!r}") from None


def apply(stack: dict, op: str, args: dict, var: str | None) -> None:
    """One change to `stack`, in place. `args` are the route's parameters, as
    text or already parsed. Raises ValueError saying what to write."""
    layers = stack["layers"]
    if op == "add":
        kind = args.get("kind")
        if kind not in LAYER_KINDS:
            raise ValueError(f"kind {kind!r} is not a layer kind; one of "
                             f"{', '.join(LAYER_KINDS)}")
        spec = LAYER_KINDS[kind]
        layer = {"kind": kind, "visible": True, "opacity": 1, "level": "follow",
                 "options": _options(args.get("options"), kind)}
        for need in spec["needs"]:
            value = args.get(need) or (var if need == "var" else None)
            if not value:
                raise ValueError(f"a {kind} layer needs {' and '.join(spec['needs'])}: "
                                 f"name the field{'s' if len(spec['needs']) > 1 else ''}")
            layer[need] = value
        if args.get("file"):
            layer["file"] = args["file"]
        for key in _ATTRS:
            if args.get(key) not in (None, ""):
                _attribute(layer, key, args[key])
        where = args.get("position", "top")
        at = len(layers) if where in (None, "", "top") else 0 if where == "bottom" else None
        if at is None:
            try:
                at = int(where)
            except (TypeError, ValueError):
                raise ValueError("position is a number 0 to "
                                 f"{len(layers)}, top or bottom") from None
            if not 0 <= at <= len(layers):
                raise ValueError(f"position {at}: 0 to {len(layers)} "
                                 f"(0 is the bottom), or top")
        layers.insert(at, layer)
    elif op == "remove":
        layers.pop(_index(args.get("index"), stack))
    elif op == "set":
        layer = layers[_index(args.get("index"), stack)]
        for name, value in _options(args.get("options"), "set").items():
            if value is None:
                layer["options"].pop(name, None)
            else:
                layer["options"][name] = value
        for key in _ATTRS:
            if args.get(key) not in (None, ""):
                _attribute(layer, key, args[key])
        if args.get("file"):
            layer["file"] = args["file"]
        for key in ("var", "u", "v"):
            if args.get(key):
                if key not in layer:
                    raise ValueError(f"a {layer['kind']} layer has no {key}")
                layer[key] = args[key]
    elif op == "reorder":
        layer = layers.pop(_index(args.get("index"), stack))
        where = args.get("to")
        to = len(layers) if where == "top" else 0 if where == "bottom" else None
        if to is None:
            try:
                to = int(where)
            except (TypeError, ValueError):
                raise ValueError("to is the layer's new number, 0 to "
                                 f"{len(layers)}, top or bottom") from None
            if not 0 <= to <= len(layers):
                raise ValueError(f"to {to}: 0 to {len(layers)} (0 is the bottom), "
                                 f"top or bottom")
        layers.insert(to, layer)
    else:
        raise ValueError(f"{op!r} is not an operation; one of {', '.join(OPS)}")


def batch(stack: dict, ops, var: str | None) -> dict:
    """`ops` -- a list of {op, ...arguments} -- applied in order to a copy of
    `stack`; the first that cannot be applied is named and nothing is returned."""
    if isinstance(ops, str):
        try:
            ops = json.loads(ops)
        except json.JSONDecodeError as exc:
            raise ValueError(f"ops is a JSON list of operations: {exc}") from None
    if not isinstance(ops, list) or not ops or not all(isinstance(o, dict) for o in ops):
        raise ValueError('ops is a JSON list like [{"op": "set", "index": 0, '
                         '"opacity": 0.5}, {"op": "remove", "index": 2}]')
    new = copy.deepcopy(stack)
    for n, given in enumerate(ops, 1):
        args = dict(given)
        op = args.pop("op", None)
        try:
            apply(new, op, args, var)
        except ValueError as exc:
            raise ValueError(f"operation {n} ({op}): {exc}") from None
    return new


# ---------------------------------------------------------------- the snapshot

_NAMES = 24


def _names(items: list[str]) -> str:
    return ", ".join(items[:_NAMES]) + (f", +{len(items) - _NAMES} more"
                                        if len(items) > _NAMES else "")


def _options_text(options: dict, limit: int = 6) -> str:
    pairs = [f"{k}={json.dumps(v) if not isinstance(v, str) else v}"
             for k, v in options.items()]
    return ", ".join(pairs[:limit]) + (f", +{len(pairs) - limit}" if len(pairs) > limit
                                       else "")


def snapshot_lines(state: dict, meta: dict) -> dict[str, str]:
    """What the page shows as `name -> text`, one control or fact each: its value
    and, where the page has them, the valid choices."""
    rows: dict[str, str] = {}
    variables = [v for v in meta.get("variables", []) if v.get("spatial")]
    rows["file"] = str(state.get("file"))
    if meta.get("dataset_rows"):                 # several files: SHOW DATA, one line each
        for line in dataset_lines(meta["dataset_rows"]).splitlines():
            number, ident, *_ = line.split()
            rows[f"dataset[{number}]"] = line.split(None, 1)[1]
    rows["var"] = f"{state.get('var')}  | fields: {_names([v['name'] for v in variables])}"
    time = state.get("time") or {}
    rows["time"] = (f"{time.get('index')} of 0..{(time.get('steps') or 1) - 1}: "
                    f"{time.get('label')}  | -1 is the last, or a label")
    level = state.get("level")
    if level and (level.get("of") or 1) > 1:
        rows["level"] = (f"{level.get('index')} of 0..{level['of'] - 1} "
                         f"({level.get('dim')} = {level.get('value')})")
    row = next((v for v in variables if v["name"] == state.get("var")), {})
    shown = [k for k in row.get("kinds", []) if k in ("map", "layers")] or ["map", "layers"]
    if state.get("kind") not in shown:
        shown.append(state.get("kind"))
    rows["plot"] = f"{state.get('kind')}  | {', '.join(shown)}"
    hov = state.get("hov")
    if hov:
        band, lons, steps = hov["band"], hov["lons"], hov["steps"]
        rows["hovmoller"] = (
            f"band {band[0]:g}..{band[1]:g} lat, lons {lons[0]:g}..{lons[1]:g}, "
            f"steps {steps[0]:g}..{steps[1]:g} of 0..{(hov.get('of') or 1) - 1}, "
            f"{'computed' if hov.get('computed') else 'not computed'}"
            "  | set with a script: hovmoller(t2m, band=(-15, 15), "
            "lons=(120, 180), steps=(0, 100))")
    rows["palette"] = (f"{state.get('cmap')}  | "
                       f"{len(meta.get('cmaps', []))} names in /api/meta")
    vmin, vmax = state.get("vmin"), state.get("vmax")
    rows["range"] = (f"{vmin if vmin is not None else 'auto'} to "
                     f"{vmax if vmax is not None else 'auto'}"
                     + (f"; the data shows {state['range'][0]:.6g} to "
                        f"{state['range'][1]:.6g}" if state.get("range") else ""))
    colour = {k: v for k, v in (state.get("colour") or {}).items() if v not in (None, "")}
    if colour:
        rows["colour"] = _options_text(colour, 12)
    projection = state.get("projection")
    rows["projection"] = (projection if isinstance(projection, str) else
                          f"{projection.get('proj')} (centre {projection.get('plon')}, "
                          f"{projection.get('plat')})") + \
        f"  | {_names([p for p in meta.get('projections', []) if p != 'auto'])}"
    view = state.get("view") or {}
    box = view.get("region") or view.get("box")
    rows["view"] = (("region" if view.get("region") else "box") +
                    f" {', '.join(f'{x:g}' for x in box)}") if box else "none"
    rows["grid"] = "on" if state.get("grid") else "off"
    rows["playing"] = "yes" if state.get("playing") else "no"
    stack = state.get("layers")
    if isinstance(stack, dict) and isinstance(stack.get("layers"), list):
        chosen = state.get("selected_layer")
        for layer in listing(stack):
            flags = ("" if layer["visible"] else " hidden") + (
                f" opacity {layer['opacity']:g}" if layer["opacity"] != 1 else "") + (
                f" level {layer['level']}" if layer["level"] != "follow" else "")
            more = _options_text(layer["options"])
            rows[f"layer[{layer['index']}]"] = (
                layer["title"] + flags + (f" | {more}" if more else "")
                + (" | selected" if layer["index"] == chosen else ""))
        figure = {k: v for k, v in (stack.get("figure") or {}).items()
                  if v not in (None, "")}
        if figure:
            rows["figure"] = _options_text(figure, 12)
    elif state.get("legend"):
        for entry in state["legend"]:
            rows[f"layer[{entry['index']}]"] = (
                entry["title"] + ("" if entry["visible"] else " hidden"))
    bar = state.get("colorbar")
    if bar:
        text = json.dumps(bar, separators=(",", ":"))
        rows["colourbar"] = text if len(text) <= 240 else text[:237] + "..."
    if state.get("data_range"):
        lo, hi = state["data_range"]
        rows["data"] = f"{lo:.6g} to {hi:.6g} in the frame"
    for key, name in (("message", "message"), ("script_hint", "script error"),
                      ("layers_hint", "layers error")):
        if state.get(key):
            rows[name] = str(state[key])
    if state.get("busy"):
        rows["busy"] = "drawing"
    return rows


def snapshot_text(state: dict | None, meta: dict, seq: int, connected: bool,
                  before: dict | None = None, since: int | None = None) -> str:
    """The text of `/api/ui/snapshot`: every control, or only what changed."""
    head = f"ncvista page, seq {seq}, {'connected' if connected else 'NOT connected'}"
    if not state:
        return head + "\nno page has reported yet: open the address the server printed\n"
    rows = snapshot_lines(state, meta)
    if since is None:
        return "\n".join([head, *(f"{k}: {v}" for k, v in rows.items())]) + "\n"
    if before is None:
        return "\n".join([head, f"(seq {since} is no longer remembered: everything)",
                          *(f"{k}: {v}" for k, v in rows.items())]) + "\n"
    old = snapshot_lines(before, meta)
    changed = [f"{k}: {v}" for k, v in rows.items() if old.get(k) != v]
    gone = [f"{k}: (gone)" for k in old if k not in rows]
    if not changed and not gone:
        return f"{head}\nno change since seq {since}\n"
    return "\n".join([head, f"changed since seq {since}:", *changed, *gone]) + "\n"


# ------------------------------------------------------------------ screenshot

def screenshot_query(state: dict | None, home, size: tuple[int, int] | None = None
                     ) -> tuple[dict, str]:
    """(the /api/plot query that draws what the page shows, a note or "").

    A layers view is drawn exactly as the page asks for it. A map view is drawn as
    the plot kind `map` -- with axes and a colour bar, from the same field, range
    and view -- not as the page's fast raster, which only the browser composes.
    """
    if not state or not state.get("var"):
        raise ValueError("no page has reported a view yet: open the address the "
                         "server printed, then read /api/ui")
    notes = []
    view = state.get("view") or {}
    region = view.get("region")
    if not region:
        region = list(home)
        notes.append("the page is in a projection, whose box is not in degrees: "
                     "the whole file is drawn")
    dims = state.get("size") or {}
    w, h = size or (dims.get("w", 900), dims.get("h", 560))
    q = {"var": state["var"], "time": int((state.get("time") or {}).get("index", 0)),
         "level": int((state.get("level") or {}).get("index", 0) or 0),
         "kind": state.get("kind") or "map", "extent": ",".join(f"{x:g}" for x in region),
         "cmap": state.get("cmap") or "viridis", "w": int(w), "h": int(h)}
    for key in ("vmin", "vmax"):
        if state.get(key) not in (None, ""):
            q[key] = str(state[key])
    colour = {k: v for k, v in (state.get("colour") or {}).items() if v not in (None, "")}
    if colour:
        q["colour"] = json.dumps(colour)
    if q["kind"] == "layers":
        stack = state.get("layers")
        if not isinstance(stack, dict):
            raise ValueError("the page's layers are too large for it to report: "
                             "draw the stack yourself with /api/plot?kind=layers")
        q["layers"] = json.dumps(stack)
    return q, "; ".join(notes)
