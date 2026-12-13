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

