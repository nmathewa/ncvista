"""1. A replacement for ncview: `vista FILE`, and ncview's own options."""

from __future__ import annotations

import pytest

from grids import era5_like
from ncvista import cli


@pytest.fixture(scope="module")
def nc(tmp_path_factory):
    return era5_like(tmp_path_factory.mktemp("cli") / "era5.nc")


def test_version(capsys):
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("vista ")


def test_info_names_the_grid_steps_and_fields(nc, capsys):
    assert cli.main(["info", str(nc)]) == 0
    out = capsys.readouterr().out
    assert "13 x 36 (latitude, longitude), global" in out
    assert "steps     : 4" in out and "t " in out


def test_info_json_is_the_context_as_data(nc, capsys):
    import json

    assert cli.main(["info", "--json", str(nc)]) == 0
    facts = json.loads(capsys.readouterr().out)
    assert facts["grid"]["nx"] == 36 and facts["time"]["steps"] == 4
    assert {"t", "u", "v"} <= {v["name"] for v in facts["variables"]}


def test_plot_writes_a_png(nc, tmp_path):
    out = tmp_path / "t.png"
    assert cli.main(["plot", str(nc), "t", "-o", str(out)]) == 0
    assert out.read_bytes()[:4] == b"\x89PNG"


def test_a_missing_file_is_a_message_not_a_traceback(tmp_path, capsys):
    assert cli.main(["info", str(tmp_path / "nope.nc")]) == 1
    assert "Traceback" not in capsys.readouterr().err


def test_ncview_options_that_have_a_meaning_here_are_applied():
    argv = ["-nc", "12", "f.nc", "-missvalrgb", "255", "0", "128"]
    rest, given = cli._ncview_options(argv)
    assert rest == ["f.nc"]
    assert cli._ncview_startup(given).splitlines() == ["levels = 12",
                                                       "missing_color = #ff0080"]


def test_every_ncview_option_is_accepted_and_none_is_silently_dropped(capsys):
    """An ncview command line runs as it is: each option is applied, or vista
    says why not."""
    argv = []
    for name, (n, _) in cli.NCVIEW.items():
        if name not in ("-w", "-c"):
            argv += [name] + ["1"] * n
    rest, given = cli._ncview_options(argv + ["f.nc"])
    assert rest == ["f.nc"] and len(given) == len(cli.NCVIEW) - 2
    cli._ncview_startup({k: v for k, v in given.items() if k not in ("-nc", "-missvalrgb")})
    said = capsys.readouterr().err
    for name, (_, how) in cli.NCVIEW.items():
        if how in ("not yet", "browser"):
            assert name in said


def test_an_ncview_option_without_its_values_is_said():
    with pytest.raises(SystemExit, match="-missvalrgb takes 3 values"):
        cli._ncview_options(["f.nc", "-missvalrgb", "1", "2"])


def test_warranty_and_copying(capsys):
    assert cli.main(["-w"]) == 0 and "NO WARRANTY" in capsys.readouterr().out


@pytest.mark.xfail(strict=True, reason="planned: ncview's -autoscale, a range per frame")
def test_autoscale_is_applied():
    assert cli.NCVIEW["-autoscale"][1] == "applied"


@pytest.mark.xfail(strict=True, reason="planned: ncview's -frames, every step to a PNG")
def test_frames_is_applied():
    assert cli.NCVIEW["-frames"][1] == "applied"


def test_plot_takes_the_scripts_words_and_says_what_it_drew(nc, tmp_path, capsys):
    import json

    out = tmp_path / "t.png"
    args = ["-t", "-1", "-l", "1", "-r", "100,140,-10,10", "-k", "contourf", "-o", str(out)]
    assert cli.main(["plot", str(nc), "t", *args, "--json"]) == 0
    said = json.loads(capsys.readouterr().out)
    assert out.read_bytes()[:4] == b"\x89PNG" and said["file"] == str(out)
    shown = said["shown"]
    assert shown["time"]["index"] == 3 and shown["level"]["index"] == 1
    assert shown["extent"] == [100, 140, -10, 10] and shown["kind"] == "contourf"
    assert cli.main(["plot", str(nc), "t * 2", "-o", str(out)]) == 0     # an expression
    assert out.read_bytes()[:4] == b"\x89PNG"


def test_plot_that_cannot_be_drawn_is_a_line_not_a_traceback(nc, tmp_path, capsys):
    for args, says in ((["-t", "9999"], "step 9999"), (["-l", "9"], "level"),
                       (["--script", "kind = bogus"], "bogus"),
                       (["--script", "proj = Orthographic"], "lon/lat")):
        assert cli.main(["plot", str(nc), "t", "-o", str(tmp_path / "x.png"), *args]) == 1
        err = capsys.readouterr().err
        assert err.startswith("vista: ") and says in err and "Traceback" not in err
    assert cli.main(["plot", str(nc), "nope", "-o", str(tmp_path / "x.png")]) == 1
    assert "not a variable" in capsys.readouterr().err
