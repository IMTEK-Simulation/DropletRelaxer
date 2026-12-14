"""The viewer's logic without rendering: geometry helpers of the scene, the
chart axis, the viewer config, the frame series and its CSV table, the display
hints. Nothing here opens a window or renders a frame, so these tests also run
where off-screen OpenGL is unavailable."""
import csv
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "test"))

from DropletRelaxer.config import Config, ConfigError  # noqa: E402
from DropletViewer import cli as vcli  # noqa: E402
from DropletViewer.charts import ITERATION_LABEL, X_LABEL, chart_axis  # noqa: E402
from DropletViewer.config import ViewerConfig, from_table, scaled  # noqa: E402
from DropletViewer.history import Series, series_from_file  # noqa: E402
from DropletViewer.scene import (_clip_polygon, _clip_segment, strip_closure_chains,  # noqa: E402
                                 strip_closure_meshes, substrate_extent, tris_to_pyvista_faces,
                                 update_obstacle_mesh)
from DropletViewer.video import FRAME_KEYS, write_frame_table  # noqa: E402

EXTENT = (-1.0, 3.0, -2.0, 2.0)


def _area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


# -- scene geometry -------------------------------------------------------------------

def test_faces_for_pyvista():
    tris = np.array([[0, 1, 2], [2, 1, 3]])
    assert tris_to_pyvista_faces(tris).tolist() == [3, 0, 1, 2, 3, 2, 1, 3]


@pytest.mark.parametrize("square, area", [
    ([[0, 0], [1, 0], [1, 1], [0, 1]], 1.0),            # inside: unchanged
    ([[2, 1], [5, 1], [5, 4], [2, 4]], 1.0),            # corner overlaps [2, 3] x [1, 2]
    ([[-5, -5], [5, -5], [5, 5], [-5, 5]], 16.0),       # covers the rectangle: the rectangle
    ([[10, 10], [11, 10], [11, 11], [10, 11]], 0.0),    # outside: nothing
])
def test_clip_polygon_to_the_rectangle(square, area):
    pts = np.column_stack([np.array(square, float), np.full(4, 0.5)])
    out = _clip_polygon(pts, EXTENT)
    if area == 0.0:
        assert len(out) == 0
        return
    assert _area(out) == pytest.approx(area) and np.all(out[:, 2] == 0.5)
    x0, x1, y0, y1 = EXTENT
    assert np.all((out[:, 0] >= x0 - 1e-12) & (out[:, 0] <= x1 + 1e-12))
    assert np.all((out[:, 1] >= y0 - 1e-12) & (out[:, 1] <= y1 + 1e-12))


def test_clip_segment_to_the_rectangle():
    a, b = np.array([-5.0, 0.0, 0.0]), np.array([5.0, 0.0, 0.0])
    assert np.allclose(_clip_segment(a, b, EXTENT), [[-1, 0, 0], [3, 0, 0]])
    inside = _clip_segment(np.array([0.0, 0, 0]), np.array([1.0, 1, 0]), EXTENT)
    assert np.allclose(inside, [[0, 0, 0], [1, 1, 0]])
    assert _clip_segment(np.array([-5.0, 5, 0]), np.array([5.0, 5, 0]), EXTENT) is None   # parallel, outside
    assert _clip_segment(np.array([4.0, -5, 0]), np.array([6.0, 5, 0]), EXTENT) is None   # crosses no side
    diag = _clip_segment(np.array([-3.0, -4, 0]), np.array([5.0, 4, 0]), EXTENT)          # enters and leaves
    assert np.allclose(diag, [[-1, -2, 0], [3, 2, 0]])


def _run(xs, obstacle=True, start=(0.0, 0, 125.0), end=(50.0, 0, 125.0)):
    cfg = Config()
    cfg.obstacle.enabled = obstacle
    cfg.obstacle.center_start, cfg.obstacle.center_end = start, end
    verts = np.column_stack([xs, np.zeros(len(xs)), np.zeros(len(xs))])
    return SimpleNamespace(verts=verts, boundary_idx=np.arange(len(xs)), config=cfg)


def test_substrate_extent_covers_the_obstacle_path():
    vcfg = ViewerConfig(substrate_size=100.0)
    run = _run([-40.0, 40.0])                                  # start width 80 -> margin 60
    assert substrate_extent(run, vcfg) == (-100.0, 150.0, -50.0, 50.0)
    left = _run([-40.0, 40.0], start=(0.0, 0, 125.0), end=(-30.0, 0, 125.0))
    assert substrate_extent(left, vcfg)[:2] == (-130.0, 100.0)
    still = _run([-40.0, 40.0], obstacle=False)
    assert substrate_extent(still, vcfg)[:2] == (-100.0, 100.0)
    small = _run([-1.0, 1.0], obstacle=False)                  # at least the substrate square
    assert substrate_extent(small, vcfg) == (-50.0, 50.0, -50.0, 50.0)
    assert substrate_extent(run, vcfg, strip=(100.0, 0.5))[2:] == (-50.0, 150.0)


def test_strip_closure_follows_the_seams():
    from DropletRelaxer.strip import make_strip_start_mesh
    from test_strip import strip_cfg
    v, t, b, p = make_strip_start_mesh(strip_cfg().mesh)
    W = 100.0
    chains = strip_closure_chains(v, t, W)
    assert len(chains) == 2
    for c, y in zip(chains, (0.0, W)):
        assert np.all(v[c, 1] == y) and v[c[0], 2] == 0.0 and v[c[-1], 2] == 0.0
        assert len(set(c.tolist())) == len(c)                  # a simple chain
    assert len(chains[0]) == len(chains[1]) == len(p.masters)
    base, caps = strip_closure_meshes(v, b, chains)
    assert base.n_cells == len(b) - 2 and caps.n_cells == sum(len(c) - 2 for c in chains)
    assert base.area == pytest.approx(_area(v[b, :2]), rel=1e-12)
    _, caps_none = strip_closure_meshes(v, b, [])
    assert caps_none.faces.size == 0                            # points only, no polygons
    assert strip_closure_chains(v, t, 37.0)[1:] == []         # no seam on y = 37: only y = 0 is found


def test_update_obstacle_mesh_translates_the_cached_points():
    sphere = pv.Sphere(radius=1.0)
    base = sphere.points.copy()
    update_obstacle_mesh(sphere, np.array([1.0, 2.0, 3.0]), base)
    assert np.allclose(sphere.points, base + [1, 2, 3])
    update_obstacle_mesh(sphere, None, base)                   # no centre: unchanged
    assert np.allclose(sphere.points, base + [1, 2, 3])
    update_obstacle_mesh(None, np.zeros(3), base)              # no obstacle: no error


# -- charts and configuration -------------------------------------------------------------

def test_chart_axis():
    cfg = Config()
    cfg.obstacle.center_start, cfg.obstacle.center_end = (0.0, 0, 125.0), (50.0, 0, 125.0)
    assert chart_axis(cfg, 1000) == ((-1.5, 51.5), X_LABEL)
    cfg.obstacle.center_end = (0.0, 0, 125.0)
    assert chart_axis(cfg, 1000) == ((-1.0, 1.0), X_LABEL)
    cfg.quasi.enabled = False
    assert chart_axis(cfg, 1000) == ((0.0, 1000.0), ITERATION_LABEL)
    assert chart_axis(cfg, 0) == ((0.0, 1.0), ITERATION_LABEL)


def test_viewer_config_scaling_and_overrides():
    v = ViewerConfig(substrate_size=100.0, curvature_clim=(0.0, 4.0))
    assert scaled(v, 1.0) is v
    s = scaled(v, 2.0)
    assert s.substrate_size == 200.0 and s.curvature_clim == (0.0, 2.0)
    assert scaled(ViewerConfig(curvature_clim=None), 2.0).curvature_clim is None
    c = from_table({"strip_images": 1.0}, ["strip_closure=false"])
    assert c.strip_images == 1.0 and c.strip_closure is False
    assert from_table(None) == ViewerConfig()
    with pytest.raises(ConfigError, match="unknown key"):
        from_table({"no_such_key": 1})


# -- frame series and table ------------------------------------------------------------------

def _frames():
    from DropletRelaxer.driver import Driver
    from test_driver import Recorder
    cfg = Config()
    cfg.roughness.enabled = False
    cfg.solver.n_iterations = 3000
    cfg.obstacle.center_end = (2.0, 0.0, 125.0)
    cfg.quasi.step = 1.0
    rec = Recorder()
    Driver(cfg, sinks=[rec]).run()
    return rec.frames


def test_series_from_frames_and_file_agree_and_feed_the_csv(tmp_path):
    from DropletRelaxer.driver import Driver
    from DropletRelaxer.io.reader import RunFile
    from DropletRelaxer.io.writer import H5Writer
    from test_driver import short_cfg
    cfg = short_cfg(n_iterations=200)
    path = str(tmp_path / "r.vtkhdf")
    from test_driver import Recorder
    rec = Recorder()
    Driver(cfg, sinks=[rec, H5Writer(path)]).run()
    live = Series.empty()
    for f in rec.frames:
        live.append(f)
    assert len(live) == len(rec.frames)
    with RunFile(path) as rf:
        stored = series_from_file(rf)
    a, b = live.arrays(), stored.arrays()
    for k in Series.KEYS:
        assert np.array_equal(a[k], b[k], equal_nan=k in ("sphere_center",)), k
    assert a["force"].shape == (len(live), 3) and np.all(np.isnan(a["sphere_center"]))   # no sphere here

    frames = _frames()
    s = Series.empty()
    for f in frames:
        s.append(f)
    out = tmp_path / "frames.csv"
    write_frame_table(str(out), s)
    rows = list(csv.DictReader(out.open()))
    assert list(rows[0]) == FRAME_KEYS and len(rows) == len(frames)
    for row, f in zip(rows, frames):
        assert float(row["x"]) == f.sphere_center[0] and int(row["iteration"]) == f.iteration
        assert int(row["converged"]) == int(f.converged) and float(row["Fx"]) == f.force[0]


# -- command line hints ---------------------------------------------------------------------------

def test_display_hints(monkeypatch, capsys):
    monkeypatch.setattr(vcli.sys, "platform", "linux")
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_SESSION_TYPE", "CONDA_PREFIX", "LD_LIBRARY_PATH",
              "LIBGL_ALWAYS_SOFTWARE", "GALLIUM_DRIVER"):
        monkeypatch.delenv(k, raising=False)
    vcli._display_hints(False)
    assert "DISPLAY is not set" in capsys.readouterr().err
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("CONDA_PREFIX", "/opt/conda")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/conda/lib")
    vcli._display_hints(True)
    out = capsys.readouterr()
    assert "software OpenGL" in out.out and os.environ["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert "Wayland session" in out.err and "Conda environment" in out.err
    monkeypatch.setattr(vcli.sys, "platform", "darwin")
    monkeypatch.delenv("DISPLAY")
    vcli._display_hints(False)
    assert capsys.readouterr().err == ""                     # no Linux hints elsewhere


def test_a_broken_run_file_exits_with_status_2(tmp_path, capsys):
    bad = tmp_path / "bad.vtkhdf"
    bad.write_text("not a run file\n")
    for path in (str(bad), str(tmp_path / "missing.vtkhdf")):
        assert vcli.main([path]) == 2
        err = capsys.readouterr().err
        assert err.startswith(f"droplet-view: {path}") and "Traceback" not in err


def test_the_wave_colouring_resolves_a_lattice_scale_wave():
    # the fcc (111) pattern (wavelength 0.935) on the MD cell: at least 8 grid
    # cells per wavelength, else the drawing shows a moire instead of hexagons;
    # a long wave keeps the former 400 cells along the longer side
    from DropletViewer.scene import wave_grid_cells
    extent = (-105.0, 105.0, 0.0, 50.509395)
    nx, ny = wave_grid_cells(extent, [0.935359])
    assert 210.0 / nx <= 0.935359 / 8 and 50.509395 / ny <= 0.935359 / 8
    assert wave_grid_cells((-50.0, 50.0, -30.0, 30.0), [20.0]) == (400, 240)
    nx, ny = wave_grid_cells((-1e4, 1e4, -1e4, 1e4), [0.5])          # capped
    assert (nx + 1) * (ny + 1) < 2.1e6


def test_the_substrate_overlays_stay_below_a_fine_contact_line():
    # the coloured planes sit above z = 0; on a mesh refined at the contact line
    # (edges 0.29) a step of 1e-3 * substrate_size (0.15 on the MD cell) would hide
    # the lowest row of the liquid
    from DropletViewer.scene import overlay_z_unit
    ring = np.arange(4)
    fine = SimpleNamespace(verts=np.array([[0, 0, 0], [0.29, 0, 0], [0.29, 0.29, 0], [0, 0.29, 0.0]]),
                           boundary_idx=ring)
    assert overlay_z_unit(fine, 150.0) == pytest.approx(0.02 * 0.29)
    coarse = SimpleNamespace(verts=fine.verts * 100.0, boundary_idx=ring)
    assert overlay_z_unit(coarse, 150.0) == pytest.approx(0.15)                 # unchanged for coarse meshes


# -- parameter overview ------------------------------------------------------------------

def test_the_parameter_overview_lists_setup_pattern_extras_and_work():
    from DropletRelaxer.config import DefectConfig
    from DropletRelaxer.driver import Driver
    import dataclasses
    from DropletViewer import fonts as u
    from DropletViewer.params import format_columns, parameter_sections
    from test_driver import Recorder
    from test_strip import driver_cfg

    cfg = driver_cfg(angle=90.0)
    cfg.obstacle.enabled = True
    cfg.obstacle.radius = 30.0
    cfg.obstacle.center_start, cfg.obstacle.center_end = (0.0, 0.0, 70.0), (2.0, 0.0, 70.0)
    cfg.quasi.step = 0.5
    cfg.quasi.tol_balance = 1e-5
    cfg.defects = [DefectConfig(shape="wave", angle_deg=90.0, wavelength=5.0, contact_angle_deg=87.0)]
    cfg.output.every = 77                                  # not shown elsewhere: an extra
    rec = Recorder(stop_at=1)
    Driver(cfg, sinks=[rec]).run()
    series = Series(x=[0.0, 0.5, 1.0], iteration=[100, 2100, 5100], step_iters=[100, 2000, 3000],
                    converged=[True, True, False], energy=[1.0] * 3, volume=[1.0] * 3,
                    force=[np.zeros(3)] * 3, sphere_center=[np.zeros(3)] * 3)
    frame = dataclasses.replace(rec.frames[0], index=0, x=0.5)
    sec = dict(parameter_sections(rec.run, series, {"evaluations": 5100, "iteration": 5100, "elapsed": 10.2,
                                                     "kernels": "numba"}, frame))
    run_rows = dict(sec["Running data"])
    assert run_rows["frame"] == "1 of 3" and run_rows[f"tip x-coordinate {u.X_TIP} ({u.LENGTH})"] == "0.5"
    assert run_rows[f"volume V ({u.VOLUME})"].startswith(f"{frame.volume:.7g} (target")
    assert f"centre of mass COM ({u.LENGTH})" in run_rows
    assert dict(sec["Setup"])["geometry"].startswith("periodic strip")
    assert dict(sec["Cylinder"])[f"radius R ({u.LENGTH})"] == "30"
    q = dict(sec["Quasi-static stepping"])
    assert q[f"step {u.DX_TIP} ({u.LENGTH})"] == "0.5 (4 steps)"
    assert q[f"tol. force balance ({u.FORCE})"].startswith(f"1e-05 × {u.F_SCALE} = ")
    assert dict(sec["Substrate"])[f"[0] wave {u.LAMBDA} ({u.LENGTH}), dir. ({u.ANGLE})"] == f"5, 90, {u.DELTA} +0.05234"
    assert dict(sec["Other non-default settings"])["output.every"] == "77"
    work = dict(sec["Solver work"])
    assert work["frames"] == "3 (1 not converged)" and work["iterations, first relaxation (-)"] == "100"
    assert work["iterations per step (-)"] == "mean 2500, median 2500, max 3000"
    assert work["time per iteration (ms)"] == "2.00" and work["kernels"] == "numba"
    cols = format_columns(parameter_sections(rec.run, series), n_columns=2)
    assert len(cols) == 2 and "RUNNING DATA" in cols[0] and "SOLVER WORK" in cols[1]
    assert f"{u.THETA}_c" in "".join(cols) and "$" not in "".join(cols)     # plain text without MathText
    n0, n1 = (len(c.splitlines()) for c in cols)
    assert abs(n0 - n1) < 12                                 # roughly balanced


def test_the_energy_axis_spans_at_least_the_start_value_plus_minus_a_tenth():
    from DropletViewer.charts import energy_range
    assert energy_range([2765.2849, 2765.2835, 2765.2852]) == [2765.2849 - 0.1, 2765.2849 + 0.1]
    lo, hi = energy_range([100.0, 99.0, 100.05])
    assert lo == pytest.approx(99.0 - 0.055) and hi == pytest.approx(100.1)   # widened only below
    from DropletViewer.charts import energy_ticks
    assert energy_ticks(2765.1849, 2765.3849) == [2765.2, 2765.3]
    assert energy_ticks(0.0, 3.0) == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    assert energy_ticks(90.0, 400.0) == [100.0, 200.0, 300.0, 400.0]


def test_the_two_charts_are_laid_out_symmetrically():
    from DropletViewer.charts import chart_rects
    (b0, p0), (b1, p1) = chart_rects((1400, 900))
    assert b0[0] == pytest.approx(1400 - (b1[0] + b1[2]))                 # same distance to the edges
    assert 0.5 * (b0[0] + b0[2] + b1[0]) == pytest.approx(700.0)           # the gap in the middle
    assert b0[2:] == b1[2:] and p0[2:] == p1[2:]                           # same sizes
    assert p0[0] - b0[0] == p1[0] - b1[0] and p0[1] - b0[1] == p1[1] - b1[1]   # same paddings
