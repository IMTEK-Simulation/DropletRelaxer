"""Bad input: generated (fuzzed) configurations and broken run files.

A scenario or override, however wrong, must either load or raise ConfigError
(exit status 2 in the CLI, with a message); a run file that is missing,
not HDF5, truncated, foreign or newer than the reader must raise RunFileError
(also exit status 2), never a traceback from h5py."""
import dataclasses

import h5py
import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

from DropletRelaxer import cli  # noqa: E402
from DropletRelaxer.config import Config, ConfigError, dumps, loads  # noqa: E402
from DropletRelaxer.io.reader import RunFile, RunFileError  # noqa: E402
from DropletRelaxer.io.schema import FORMAT_VERSION  # noqa: E402

FUZZ = settings(derandomize=True, deadline=None, max_examples=300)


def _keys():
    cfg = Config()
    out = []
    for g in dataclasses.fields(cfg):
        group = getattr(cfg, g.name)
        if dataclasses.is_dataclass(group):
            out += [f"{g.name}.{f.name}" for f in dataclasses.fields(group)]
    from DropletRelaxer.config import DefectConfig
    out += [f"defects.0.{f.name}" for f in dataclasses.fields(DefectConfig)]
    return out


KEYS = _keys()
LITERALS = ["0", "1", "-1", "7", "2.5", "-0.0", "1e400", "nan", "inf", "-inf", "true", "false",
            '"disc"', '"stripe"', '"wave"', '"strip"', '"local"', '"global"', '"polar"', '""', '"x"',
            "[]", "[1, 2]", "[0.0, 0.0, 125.0]", '[1, "a", 3]', "[[1]]", "{a = 1}", "{}",
            "", "=", "[", '"unterminated', "1 2", "2026-12-07"]
keys = st.one_of(st.sampled_from(KEYS), st.sampled_from(["solver", "mesh", "defects", "defects.0",
                                                         "defects.x.radius", "solver.nope", "nope.key",
                                                         "solver.contact_angle_deg.x", ""]))


def _loads_or_config_error(text, overrides=()):
    try:
        cfg, _ = loads(text, list(overrides))
    except ConfigError:
        return None
    assert loads(dumps(cfg))[0] == cfg                  # what loads accepts, dumps writes back
    return cfg


@FUZZ
@given(st.lists(st.tuples(keys, st.sampled_from(LITERALS)), min_size=1, max_size=4))
def test_fuzzed_overrides_load_or_raise_config_error(pairs):
    _loads_or_config_error("", [f"{k}={v}" for k, v in pairs])


@FUZZ
@given(st.lists(st.tuples(st.sampled_from(KEYS), st.sampled_from(LITERALS)), min_size=1, max_size=6),
       st.booleans())
def test_fuzzed_scenario_files_load_or_raise_config_error(pairs, as_defect_array):
    lines = []
    for key, value in pairs:
        group, name = key.rsplit(".", 1)
        if group == "defects.0":
            lines.append("[[defects]]" if as_defect_array else "[defects]")
        else:
            lines.append(f"[{group}]")
        lines.append(f"{name} = {value}")
    _loads_or_config_error("\n".join(lines) + "\n")


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e400"])
def test_non_finite_numbers_are_refused(value):
    with pytest.raises(ConfigError, match="finite"):
        loads("", [f"solver.contact_angle_deg={value}"])
    with pytest.raises(ConfigError, match="finite"):
        loads(f"[[defects]]\ncenter_xy = [0.0, {value}]\n")


@pytest.mark.parametrize("override", ["solver", "defects.radius=1", "defects.0.radius=-1", "solver.n_iterations=2.5",
                                      "obstacle.center_end=[1, 2]", "mesh=1", "solver.contact_angle_deg.x=1"])
def test_known_bad_overrides(override):
    with pytest.raises(ConfigError):
        loads("", [override])


def test_known_bad_tables():
    for text in ("solver = 1\n", "[solver]\nn_iterations = true\n", "[obstacle]\ncenter_end = [1, 2]\n",
                 "[[defects]]\nshape = 'blob'\n", "[mesh]\ngeometry = 'strip'\nstrip_width = 0.0\n",
                 "[mesh]\ngeometry = 'strip'\nremesh_split_mode = 'global'\n"):
        with pytest.raises(ConfigError):
            loads(text)


# -- broken run files ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def good_run(tmp_path_factory):
    from DropletRelaxer.driver import Driver
    from DropletRelaxer.io.writer import H5Writer
    from test_driver import short_cfg
    path = str(tmp_path_factory.mktemp("runs") / "good.vtkhdf")
    Driver(short_cfg(n_iterations=100), sinks=[H5Writer(path)]).run()
    return path


def _broken(kind, good, tmp_path):
    path = str(tmp_path / f"{kind}.vtkhdf")
    if kind == "missing":
        return path
    if kind == "text":
        open(path, "w").write("not a run file\n")
    elif kind == "empty":
        open(path, "wb").close()
    elif kind in ("truncated", "tail"):
        data = open(good, "rb").read()
        open(path, "wb").write(data[:len(data) // 2] if kind == "truncated" else data[:-100])
    elif kind == "foreign":
        with h5py.File(path, "w") as f:
            f.create_group("VTKHDF")
    elif kind == "newer":
        open(path, "wb").write(open(good, "rb").read())
        with h5py.File(path, "r+") as f:
            f["DropletRelaxer"].attrs["format_version"] = np.int64(FORMAT_VERSION + 1)
    return path


BROKEN = {"missing": "no such file", "text": "not a readable HDF5 file", "empty": "not a readable HDF5 file",
          "truncated": "not a readable HDF5 file", "tail": "not a readable HDF5 file",
          "foreign": "not a DropletRelaxer run file", "newer": f"format {FORMAT_VERSION + 1}"}


@pytest.mark.parametrize("kind", list(BROKEN))
def test_broken_run_files_are_refused_with_a_message(kind, good_run, tmp_path, capsys):
    path = _broken(kind, good_run, tmp_path)
    with pytest.raises(RunFileError, match=BROKEN[kind]):
        RunFile(path)
    if kind not in ("truncated", "tail"):                 # SWMR accepts a short file (see RunFileError)
        with pytest.raises(OSError):                      # what the follow-mode polls catch
            RunFile(path, follow=True)
    for command in ("info", "restart"):
        assert cli.main([command, path]) == 2
        err = capsys.readouterr().err
        assert err.startswith(f"droplet-relax: {path}") and "Traceback" not in err


def test_the_current_and_older_formats_are_read(good_run, tmp_path):
    with RunFile(good_run) as rf:
        assert rf.status == "finished"
    older = _broken("newer", good_run, tmp_path)
    with h5py.File(older, "r+") as f:
        f["DropletRelaxer"].attrs["format_version"] = np.int64(FORMAT_VERSION - 1)
    with RunFile(older) as rf:
        assert len(rf) > 0
