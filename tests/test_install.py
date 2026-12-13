"""4. Installable on HPC: pip alone, headless, no gmpas, behind a tunnel."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib import metadata

from grids import era5_like


def _run(code, **env):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, **env})


def test_ncvista_needs_no_gmpas():
    requires = metadata.requires("ncvista") or []
    assert not any(r.split()[0].startswith("gmpas") for r in requires)
    out = _run("import sys, ncvista, ncvista.cli, ncvista._base.viewer\n"
               "print(sorted(m for m in sys.modules if m.split('.')[0] == 'gmpas'))")
    assert out.returncode == 0 and out.stdout.strip() == "[]", out.stderr


def test_the_vista_command_is_installed():
    scripts = {e.name: e.value for e in metadata.entry_points(group="console_scripts")}
    assert scripts.get("vista") == "ncvista.cli:main"


def test_a_figure_is_drawn_with_no_display(tmp_path):
    """A compute node has no X server and no MPLBACKEND set."""
    nc = era5_like(tmp_path / "era5.nc")
    out = _run(f"from ncvista import cli\n"
               f"raise SystemExit(cli.main(['plot', {str(nc)!r}, 't', '-o', "
               f"{str(tmp_path / 't.png')!r}]))", DISPLAY="", MPLBACKEND="")
    assert out.returncode == 0, out.stderr[-2000:]
    assert (tmp_path / "t.png").read_bytes()[:4] == b"\x89PNG"


def test_a_compute_node_is_told_how_to_tunnel():
    from ncvista._base.viewer import reach_lines

    said = "\n".join(reach_lines("0.0.0.0", 8766, "tok"))
    assert "ssh -N -L 8766" in said and "?token=tok" in said



def test_with_no_internet_a_plot_is_drawn_without_coastlines(tmp_path, monkeypatch, capsys):
    """An offline node: the layer cannot be fetched, so the figure is drawn
    without it and that is said once -- never a failed plot or a long hang."""
    from ncvista import cli
    from ncvista._base import naturalearth

    monkeypatch.setattr(naturalearth, "on_disk", lambda *a: False)
    monkeypatch.setattr(naturalearth, "_fetch", lambda *a: "offline")
    monkeypatch.setattr(naturalearth, "_failed", {})
    monkeypatch.setattr(naturalearth, "_warned", False)
    assert naturalearth.pick("physical", "coastline", "10m") is None
    nc = era5_like(tmp_path / "era5.nc")
    out = tmp_path / "t.png"
    assert cli.main(["plot", str(nc), "t", "-o", str(out)]) == 0
    assert out.read_bytes()[:4] == b"\x89PNG"
    said = capsys.readouterr().err
    assert said.count("not available here (offline)") == 1


def test_info_fails_on_a_file_it_cannot_read_as_a_grid(tmp_path):
    import numpy as np
    import xarray as xr

    from ncvista import cli

    path = tmp_path / "station.nc"
    xr.Dataset({"temp": (("time",), np.arange(3.0))}).to_netcdf(path)
    assert cli.main(["info", str(path)]) == 1
