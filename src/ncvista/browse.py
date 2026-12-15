"""Opening another file from the page: a folder listing and a swap of the viewer.

`Session` stands where the viewer stands in the handler and hands every
attribute to the file open now, so the handler needs no change to follow a
swap. It also answers `/api/files` (the folders and files under a root) and
`/api/open` (make one of them the open file).

Nothing outside the root is listed or opened: every path is resolved, links
included, and refused unless it lies inside. The root is a safeguard for a
shared login node, where the access token is all that stands between another
user and whatever the account can read.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

from . import agent
from ._base import netcdf

#: what the listing offers as a file; a Zarr store is a folder with Zarr's metadata
SUFFIXES = (".nc", ".nc4", ".cdf", ".netcdf", ".h5", ".hdf5")
#: the most entries one folder's listing returns
LIST_LIMIT = 500

_OWN = frozenset({"_root", "_current", "_swap", "_sets", "_primary", "_next"})
#: what a file's id may be: also how a script spells it (`b.t2m`)
_ID = re.compile(r"^[A-Za-z_]\w{0,31}$")


class Session:
    def __init__(self, viewer, root) -> None:
        self._current = viewer
        self._root = Path(root).resolve()
        self._swap = threading.Lock()
        #: every file open, by id: the primary (what the page shows) and any added
        self._sets: dict = {}
        self._primary = ""
        #: the number the next file gets: by open order, never given twice
        self._next = 1
        self._register(viewer, None)

    # the file open now: every other attribute, read or written, is its own
    def __getattr__(self, name):
        return getattr(self.__dict__["_current"], name)

    def __setattr__(self, name, value):
        if name in _OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._current, name, value)

    browse = True               # what the handler looks for: this server can open files

    def _register(self, viewer, given, primary: bool = True) -> str:
        """Give `viewer` an id (`given`, else its file's name) not already taken."""
        if given is not None and not _ID.match(given):
            raise ValueError(f"as={given!r}: an id is a letter or _ then letters, "
                             f"digits or _ (at most 32), so a script can write "
                             f"{given}.field")
        taken = set(self._sets) - ({self._primary} if primary else set())
        if given is not None and given in taken:
            raise ValueError(f"as={given!r} is already an open file; close it or "
                             f"choose another id")
        # the file on the page keeps its number when another file replaces it, so
        # it stays data1; an added file takes the next number, never given twice
        old = self._sets.get(self._primary) if primary else None
        if old is not None and getattr(old, "num", None):
            num = old.num
        else:
            num, self._next = self._next, self._next + 1
        base = given or f"data{num}"
        ident, n = base, 1
        while ident in taken:
            n += 1
            ident = f"{base}_{n}"
        viewer.ident, viewer.peers, viewer.num = ident, self._sets, num
        if primary:
            self._sets.pop(self._primary, None)
            self._primary = ident
        self._sets[ident] = viewer
        return ident

    def datasets(self) -> dict:
        """The files open: id, path, fields, steps, grid -- what a layer's `file` names."""
        rows = []
        for ident, v in self._sets.items():
            names = v._spatial_vars()
            labels = list(v.labels)
            rows.append({
                "num": v.num, "id": ident, "path": str(v.path),
                "primary": ident == self._primary,
                "variables": [{"name": str(n), "spatial": n in names,
                               "units": str(da.attrs.get("units", ""))}
                              for n, da in v.ds.data_vars.items()],
                "steps": len(v._steps), "first": labels[0] if labels else "",
                "last": labels[-1] if labels else "", "grid": [int(v.ny), int(v.nx)]})
        return {"primary": self._primary, "datasets": rows,
                "show": agent.dataset_lines(self._current.dataset_rows()),
                # the page's saved variables: a change made by a client shows there
                "saved": self._current.saved_variables()}

    def close_dataset(self, ident: str) -> dict:
        if ident == self._primary:
            raise ValueError(f"{ident!r} is the file on the page; open another file "
                             f"to replace it (open without add)")
        other = self._sets.get(ident)
        if other is None:
            ident = self._current.dataset_id(ident)
            other = self._sets[ident]
            if ident == self._primary:
                raise ValueError(f"{ident!r} is the file on the page; open another "
                                 f"file to replace it (open without add)")
        del self._sets[ident]
        try:
            other.close()
        except Exception:
            pass
        return {"closed": ident, "open": sorted(self._sets)}

    def _inside(self, given: str) -> Path:
        """`given` (relative to the root, or absolute) resolved, if it is under the root."""
        path = Path(given or ".")
        path = (path if path.is_absolute() else self._root / path).resolve()
        if path != self._root and self._root not in path.parents:
            raise ValueError(f"{given!r} is outside the folder this server may open "
                             f"({self._root}); restart vista with --root to change it")
        return path

    def _rel(self, path: Path) -> str:
        rel = path.relative_to(self._root).as_posix()
        return "" if rel == "." else rel

    def list_files(self, folder: str = "") -> dict:
        """The folders and the netCDF files and Zarr stores in `folder`."""
        path = self._inside(folder)
        if not path.is_dir():
            raise ValueError(f"{folder!r} is not a folder")
        entries = []
        held = {}                                  # open files by where they are
        for ident, v in self._sets.items():
            try:
                held[Path(str(v.path)).resolve()] = ident
            except OSError:
                pass
        try:
            children = sorted(path.iterdir(),
                              key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as exc:
            raise ValueError(f"cannot list {folder or '.'}: {exc.strerror}") from None
        for child in children:
            if child.name.startswith("."):
                continue
            try:
                inside = child.resolve()
                if inside != self._root and self._root not in inside.parents:
                    continue                      # a link out of the root is not offered
                if child.is_dir():
                    kind = "zarr" if netcdf.is_zarr(child) else "folder"
                elif child.suffix.lower() in SUFFIXES:
                    kind = "file"
                else:
                    continue
                size = None if kind != "file" else child.stat().st_size
            except OSError:
                continue
            entries.append({"name": child.name, "kind": kind, "size": size,
                            "path": self._rel(child), "id": held.get(inside)})
            if len(entries) >= LIST_LIMIT:
                break
        here = self._rel(path)
        return {"root": str(self._root), "folder": here,
                "parent": None if not here else self._rel(path.parent),
                "open": str(self._current.path), "primary": self._primary,
                "entries": entries,
                "truncated": len(entries) >= LIST_LIMIT}

    def open_file(self, given: str, ident: str | None = None, add: bool = False) -> dict:
        """Make `given` the open file. The old one is closed only once the new one is
        open, so a file that will not open leaves the page as it was. With `add`,
        it is opened beside the file on the page, to be named by a layer's `file`;
        `ident` is the id it is known by (else its file name)."""
        path = self._inside(given)
        is_file = path.is_file() and path.suffix.lower() in SUFFIXES
        if not (netcdf.is_zarr(path) or is_file):
            raise ValueError(f"{given!r} is not a netCDF file or Zarr store")
        from .viewer import GenericViewer

        if ident is not None and not _ID.match(ident):
            raise ValueError(f"as={ident!r}: an id is a letter or _ then letters, "
                             f"digits or _ (at most 32), so a script can write "
                             f"{ident}.field")
        fresh = GenericViewer(str(path), background_scan=True)
        if add:
            if getattr(fresh, "needs_setup", False):
                # a file with no lat/lon grid cannot be a layer; added, it would have
                # no steps or fields and every page read of the open files would fail
                why = (fresh.describe().get("setup") or {}).get("problem", "")
                fresh.close()
                raise ValueError(f"{path.name} cannot be added as a layer: it has no "
                                 f"regular lat/lon grid the viewer can read. {why}".strip())
            with self._swap:
                try:
                    new_id = self._register(fresh, ident, primary=False)
                except ValueError:
                    fresh.close()
                    raise
            return {"opened": str(path), "id": new_id, "added": True,
                    "title": fresh.title, "open": sorted(self._sets)}
        with self._swap:
            old = self._current
            try:
                new_id = self._register(fresh, ident)
            except ValueError:
                fresh.close()
                raise
            self._current = fresh
        try:
            old.close()
        except Exception:
            pass                                  # the old file's cleanup is not the news
        return {"opened": str(path), "id": new_id, "title": fresh.title,
                "needs_setup": bool(getattr(fresh, "needs_setup", False))}
