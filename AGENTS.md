# AGENTS.md

Guidance for AI agents working in this repository.

## What this is

ncvista is a browser viewer for netCDF files and Zarr stores on regular lat/lon grids (ERA5, CMIP, satellite products). Run it with `vista FILE`. It is meant to replace ncview, and its aims are speed, HPC use (headless, token, ssh tunnel lines, offline) and being easy for LLM agents to drive.

- ncvista runs no model and calls none. The chat panel is a separate private add-on (`ncchat`). Agent-facing work here means making a client's job easy: generated context per open file, checked actions with errors that say how to fix the request, and state readable as data.
- It began as gmpas's lat/lon add-on and still works as one when installed beside gmpas (`GenericViewer`, `CORE_API = 1`). Since 0.12.0 it needs no gmpas.
- **Do not modify gmpas from this repo.** See `GMPAS_ORIGIN.md` for what was copied and when.

## Layout

| path | what |
|---|---|
| `src/ncvista/cli.py` | the `vista` command: `info`, `plot`, `fetch-coastlines`, and ncview's options (`NCVIEW` table) |
| `src/ncvista/viewer.py` | `GenericViewer`: regular-grid reads, time series across files, line/contour/histogram plots |
| `src/ncvista/_base/` | modules copied from gmpas 0.11.1 so ncvista stands alone (private; import from `ncvista`, not `ncvista._base`, outside the package) |
| `src/ncvista/_base/viewer.py` | the whole browser page (HTML, CSS, JS) as a string, plus the server and the MPAS `Viewer`. About 5.7k lines |
| `src/ncvista/_base/naturalearth.py` | map layers that never fail a plot: use the file on disk, else a short fetch, else leave the layer out and say so once |
| `src/ncvista/_base/_addons.py` | ncvista's own add-on hook; offers only the chat panel |
| `tests/` | pytest suite, one file per goal (see below) |

MPAS-only code (`mesh`, `native`, `cache`, `_reader`, the MPAS `Viewer`) is dead weight for a lat/lon package and is to be trimmed. Don't build new features on it.

## Commands

```bash
pip install -e ".[test]"            # add ".[dev]" for ruff
MPLBACKEND=Agg pytest -q            # the suite
ruff check src tests                # CI pins ruff 0.16.10
```

CI runs Python 3.10 and 3.13 against gmpas absent, from PyPI and from `main`. Lint runs on the no-gmpas 3.13 job. Keep the code working without gmpas installed.

Style: ruff, line length 92, rules `E F I UP B NPY`. `_base/viewer.py` is exempt from E501. `RuntimeWarning` is an error in tests, so a silent nan or overflow fails the suite.

## Tests

Keep the suite small: about 40 tests, one file per goal.

- `test_cli.py`: the ncview replacement
- `test_viewer.py`: the HTTP API as an agent drives it
- `test_speed.py`: time budgets of about 5–20× the measured times
- `test_install.py`: HPC and offline behaviour
- `test_netcdf.py`: file handling
- `test_scripting.py`: the script box and MetPy

`tests/grids.py` writes test files and serves a viewer. `tests/conftest.py` is a copy of gmpas's; only its autouse fixtures are used. Planned features are strict `xfail` tests (`-autoscale`, `-frames`, `/api/routes`); turn each one on when the feature lands.

## Working rules

- **Numerics:** do not change numerics, precision or rendered values without the maintainer's sign-off, even when the output is bit-identical. This includes the copied `derive`, `colour` and `raster` code.
- **Commits and GitHub:** don't commit, push, tag, release, or open PRs or issues unless asked. The maintainer writes commit messages. Show the text of a PR, issue or release note before it is created.
- **Scratch space:** the root disk may be full. Put temporary files and test output on the data disk, not in `/tmp` or the home directory.
- **Processes:** kill by PID, never `pkill -f`. Don't touch other running viewers (ports 8765 and 8951–8957 belong to the maintainer; ncvista defaults to 8766).
- **Writing:** user-facing text, issues and PRs are short bullets with no second person. README and docs prose is the maintainer's; supply commands and code.
- **Ambiguity:** ask a quick question rather than guess.
- **Data:** sample and test data is read-only. Never write into data directories.
