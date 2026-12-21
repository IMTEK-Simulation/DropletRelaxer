"""The substrate map (substrate_map.py): grid of roughness + defects, written
next to every run file and readable as roughness.mode = "file"."""

import math

import numpy as np
import pytest

from DropletRelaxer import _fast
from DropletRelaxer import config as C
from DropletRelaxer.config import ConfigError
from DropletRelaxer.defects import defects_energy_and_grad, indicator
from DropletRelaxer.driver import Driver
from DropletRelaxer.io.reader import RunFile
from DropletRelaxer.io.writer import H5Writer
from DropletRelaxer.roughness import make_roughness_field
from DropletRelaxer.substrate_map import MapField, build_map, map_path, read_map, write_map

W = 50.0


def _cfg(geometry="strip", defects=(), theta=90.0, **rough):
    cfg = C.Config()
    cfg.mesh.geometry, cfg.mesh.strip_width = geometry, W
    cfg.solver.contact_angle_deg = theta
    cfg.roughness = C.RoughnessConfig(**{"enabled": False, "box_size": 200.0, **rough})
    cfg.defects = [C.DefectConfig(**d) for d in defects]
    return cfg


def _field(cfg, edge=2.0):
    strip = cfg.mesh.geometry == "strip"
    return make_roughness_field(cfg.roughness, edge, math.cos(math.radians(cfg.solver.contact_angle_deg)),
                                period_y=W if strip else None)


def _reference_bilinear(path, x, y):
    """What another program does: only the text file and the formulas of the
    format description (scalar code, no use of the package). (value, d/dx, d/dy)"""
    keys, vals, reading = {}, [], False
    for line in open(path):
        words = line.split("#")[0].split()
        if reading:
            vals += [float(w) for w in words]
        elif words == ["values"]:
            reading = True
        elif words:
            keys[words[0]] = words[1:]
    nx, ny = map(int, keys["grid"])
    x0, y0 = map(float, keys["origin"])
    dx, dy = map(float, keys["spacing"])
    assert len(vals) == nx * ny
    out = []
    for xx, yy in zip(x, y):
        u, v = (xx - x0) / dx, (yy - y0) / dy
        i, j = min(int(u), nx - 2), min(int(v), ny - 2)
        t, w = u - i, v - j
        k00, k10, k01, k11 = (vals[(j + b) * nx + i + a] for b in (0, 1) for a in (0, 1))
        out.append(((1 - w) * ((1 - t) * k00 + t * k10) + w * ((1 - t) * k01 + t * k11),
                    ((1 - w) * (k10 - k00) + w * (k11 - k01)) / dx,
                    ((1 - t) * (k01 - k00) + t * (k11 - k10)) / dy))
    return np.array(out).T


STRIPE = dict(shape="stripe", center_xy=(20.0, 0.0), radius=3.0, contact_angle_deg=120.0)
WAVE = dict(shape="wave", center_xy=(0.0, 0.0), angle_deg=60.0, wavelength=12.5, contact_angle_deg=80.0)
DISC = dict(shape="disc", center_xy=(10.0, -5.0), radius=8.0, contact_angle_deg=110.0, transition_fraction=0.5)


@pytest.mark.parametrize("geometry", ["strip", "droplet"])
@pytest.mark.parametrize("mode", ["chemical", "topography"])
def test_a_random_field_is_stored_without_loss(tmp_path, rng, geometry, mode):
    cfg = _cfg(geometry, enabled=True, mode=mode, theta=70.0)
    f = _field(cfg)
    path = tmp_path / "a.substrate.dat"
    write_map(path, build_map(cfg, f), "a comment")
    m = read_map(path)
    assert np.array_equal(m.values, f._d)
    assert (m.x0, m.y0, m.dx, m.dy, m.kappa0) == (f.x0, f.y0, f.dx, f.dx, f.kappa0)
    assert m.periodic == (True, True) and m.error == 0.0
    g = MapField(C.RoughnessConfig(mode="file", file=str(path)), m)
    x, y = f.x0 + f.L * rng.random(1000), f.y0 + f.Ly * rng.random(1000)
    assert np.array_equal(g.delta_kappa(x, y), f.delta_kappa(x, y))
    ref, gx, gy = _reference_bilinear(path, x, y)
    np.testing.assert_allclose(ref, f.delta_kappa(x, y), rtol=0, atol=1e-14)
    # the documented gradient is the derivative of the interpolant
    h = 1e-6
    keep = (np.abs((x - f.x0) / f.dx % 1 - 0.5) < 0.49) & (np.abs((y - f.y0) / f.dx % 1 - 0.5) < 0.49)
    fd = (f.delta_kappa(x + h, y) - f.delta_kappa(x - h, y)) / (2 * h)
    np.testing.assert_allclose(gx[keep], fd[keep], atol=1e-7)
    fd = (f.delta_kappa(x, y + h) - f.delta_kappa(x, y - h)) / (2 * h)
    np.testing.assert_allclose(gy[keep], fd[keep], atol=1e-7)


@pytest.mark.parametrize("geometry,defects", [("strip", [STRIPE]), ("strip", [WAVE, STRIPE]),
                                              ("droplet", [DISC]),
                                              ("droplet", [dict(STRIPE, angle_deg=30.0, transition_fraction=1.0)])])
@pytest.mark.parametrize("rough", [False, True])
def test_defects_are_sampled_finely_and_added_to_the_roughness(rng, geometry, defects, rough):
    cfg = _cfg(geometry, defects, enabled=rough)
    cfg.output.substrate_max_nodes = 4_000_000
    f = _field(cfg) if rough else None
    m = build_map(cfg, f)
    g = MapField(cfg.roughness, m)
    x, y = g.x0 + g.L * rng.random(20000), g.y0 + g.Ly * rng.random(20000)
    want = f.delta_kappa(x, y) if rough else 0.0
    for d in cfg.defects:
        want = want + math.cos(math.radians(d.contact_angle_deg)) * indicator(d, x, y)
    amp = max(abs(math.cos(math.radians(d.contact_angle_deg))) for d in cfg.defects)
    assert np.abs(g.delta_kappa(x, y) - want).max() < 1.5 * m.error + 1e-12
    assert m.error < 0.01 * amp
    if geometry == "strip":
        assert m.periodic[1] and g.Ly == pytest.approx(W, rel=1e-14)


def test_a_stripe_along_y_needs_one_cell_in_y_and_a_homogeneous_wall_one_cell():
    assert build_map(_cfg(defects=[STRIPE])).values.shape[0] == 2
    m = build_map(_cfg())
    assert m.values.shape == (2, 2) and not m.values.any()


def test_the_node_limit_is_kept_and_a_coarse_map_is_reported():
    cfg = _cfg(defects=[dict(WAVE, wavelength=W / 54, angle_deg=0.0), dict(WAVE, wavelength=W / 54, angle_deg=90.0)])
    cfg.output.substrate_max_nodes = 40_000
    with pytest.warns(UserWarning, match="resolved only coarsely"):
        m = build_map(cfg)
    assert 20_000 < m.values.size <= 40_000


@pytest.mark.parametrize("backend", ["native", "fast"])
def test_energy_and_gradient_of_the_map_equal_those_of_the_defect(backend):
    """Rectangular cells: the contact-line integral over the map converges to
    the analytic one of the defects, and the gradient is its derivative."""
    if backend == "fast" and not _fast.numba_available():
        pytest.skip("needs numba")
    cfg = _cfg("droplet", [dict(STRIPE, center_xy=(12.0, 0.0), transition_fraction=1.0)])
    g = MapField(cfg.roughness, build_map(cfg))
    assert g.dx != g.dy
    a = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    P = np.column_stack([15 * np.cos(a) + 1.0, 14 * np.sin(a), 0 * a])
    loop = np.arange(80)
    with _fast.kernel_mode(native=backend == "native"):
        E, grad = g.energy_and_grad(P, loop, 0.88)
        E0, grad0 = defects_energy_and_grad(P, loop, cfg.defects, 0.88, g.kappa0)
        assert E == pytest.approx(E0, rel=2e-3)
        np.testing.assert_allclose(grad, grad0, atol=5e-3 * np.abs(grad0).max())
        for v, c in ((3, 0), (5, 1), (70, 0)):
            h, Q = 1e-5, P.copy()
            Q[v, c] += h
            up = g.energy_and_grad(Q, loop, 0.88)[0]
            Q[v, c] -= 2 * h
            assert (up - g.energy_and_grad(Q, loop, 0.88)[0]) / (2 * h) == pytest.approx(grad[v, c], abs=1e-6)


def _run_cfg(**rough):
    cfg = _cfg(**rough)
    cfg.mesh.strip_n_across, cfg.mesh.target_volume, cfg.mesh.remesh_enabled = 16, 1e5, False
    cfg.obstacle.enabled = False
    cfg.solver.n_iterations, cfg.output.every, cfg.output.checkpoint_every = 60, 20, 30
    return cfg


def _frames(path):
    with RunFile(path) as rf:
        return [f.verts.copy() for f in rf.frames()], [f.energy for f in rf.frames()]


def test_every_run_writes_its_map_and_a_run_from_it_is_bit_identical(tmp_path):
    a, b = str(tmp_path / "a.vtkhdf"), str(tmp_path / "b.vtkhdf")
    Driver(_run_cfg(enabled=True), sinks=[H5Writer(a)]).run()
    cfg = _run_cfg(enabled=True, mode="file", file=map_path(a))
    Driver(cfg, sinks=[H5Writer(b)]).run()
    (va, ea), (vb, eb) = _frames(a), _frames(b)
    assert len(va) >= 3
    assert ea == eb and all(np.array_equal(p, q) for p, q in zip(va, vb))
    assert np.array_equal(read_map(map_path(a)).values, read_map(map_path(b)).values)
    assert read_map(map_path(b)).roughness == "chemical"      # still says what it contains


def test_restart_and_replay_use_the_copy_next_to_the_run_file(tmp_path):
    src, full, part = tmp_path / "s.dat", str(tmp_path / "full.vtkhdf"), str(tmp_path / "part.vtkhdf")
    c0 = _run_cfg(enabled=True)
    write_map(src, build_map(c0, _field(c0)))
    Driver(_run_cfg(enabled=True, mode="file", file=str(src)), sinks=[H5Writer(full)]).run()
    cfg = _run_cfg(enabled=True, mode="file", file=str(src))
    cfg.solver.n_iterations = 30
    cfg.output.substrate_max_nodes = 0                         # a run from a file keeps its copy anyway
    Driver(cfg, sinks=[H5Writer(part)]).run()
    src.unlink()
    with RunFile(part) as rf:
        cfg2, _ = rf.config(["solver.n_iterations=60"])
        ck = rf.checkpoint()
        assert rf.run_info().roughness_field.describe().startswith("mode            : file")
    Driver(cfg2, sinks=[H5Writer(part, append=True)], restart=ck).run()
    assert np.array_equal(_frames(full)[0][-1], _frames(part)[0][-1])


def test_homogeneous_run_writes_a_map_and_zero_nodes_switches_it_off(tmp_path):
    a, b = str(tmp_path / "a.vtkhdf"), str(tmp_path / "b.vtkhdf")
    cfg = _run_cfg()
    cfg.solver.n_iterations = 1
    Driver(cfg, sinks=[H5Writer(a)]).run()
    assert not read_map(map_path(a)).values.any()
    cfg.output.substrate_max_nodes = 0
    Driver(cfg, sinks=[H5Writer(b)]).run()
    assert not (tmp_path / "b.substrate.dat").exists()


def test_wrong_maps_and_settings_are_refused(tmp_path):
    good = tmp_path / "g.dat"
    cfg = _cfg(enabled=True)
    write_map(good, build_map(cfg, _field(cfg)))
    text = good.read_text()

    def load(path=good, geometry="strip", theta=90.0, period=W):
        r = C.RoughnessConfig(mode="file", file=str(path))
        return make_roughness_field(r, 1.0, math.cos(math.radians(theta)),
                                    period_y=period if geometry == "strip" else None)
    load()
    for kw, match in ((dict(theta=80.0), "contact_angle_deg"), (dict(geometry="droplet"), "geometry"),
                      (dict(period=51.0), "strip_width"), (dict(path=tmp_path / "none"), "cannot be read")):
        with pytest.raises(ConfigError, match=match):
            load(**kw)
    bad = tmp_path / "b.dat"
    for new, match in ((text[:len(text) // 2].rsplit("\n", 1)[0], "values instead of"),
                       (text.replace("format 1", "format 9"), "format 9"), (text.replace("grid", "gird"), "grid"),
                       (text.split("values")[0], "values")):
        bad.write_text(new)
        with pytest.raises(ConfigError, match=match):
            load(bad)
    with pytest.raises(ConfigError, match="roughness.file"):
        C.loads('[roughness]\nmode = "file"\n')
    with pytest.raises(ConfigError, match="defects"):
        C.loads('[roughness]\nmode = "file"\nfile = "x"\n[[defects]]\nradius = 3.0\n')
