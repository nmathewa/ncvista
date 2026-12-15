# Code that began in gmpas

ncvista started as gmpas's lat/lon add-on. To stand alone it carries copies of the core gmpas modules it used, in `src/ncvista/_base/`.

- **Copied from:** gmpas (github.com/nmathewa/gmpas-lib), commit `e614181` (gmpas 0.11.1), on 2026-12-13.
- **Modules:** `_reader`, `axes`, `cache`, `colour`, `dashboard`, `data`, `derive`, `jobs`, `layers`, `mesh`, `native`, `netcdf`, `paths`, `places`, `plot`, `projection`, `raster`, `script`, `series`, `style`, `timing`, `transcript`, `variables`, `viewer`.
- **Data:** `palettes/` (including the Ferret palettes' `NOTICE.txt`), `places.json`, `variables.json`.
- **Changed from the copies:**
  - `_addons` is ncvista's own, offering only the chat panel.
  - `netcdf.py`: the Zarr message names the zarr package, not a gmpas add-on.
  - `series.py`: `python -m ncvista` counts as safe for worker processes, as `python -m gmpas` does.

These copies are a starting point, not a mirror. ncvista's viewer is developed here from now on. Nothing is synced from gmpas automatically, and a fix made in one does not reach the other by itself. Some of the copied code is for MPAS meshes (`mesh`, `native`, `cache`, `_reader`, the MPAS `Viewer` class in `viewer.py`), and comes along only because `viewer.py` holds the page and server too. It is to be trimmed.
