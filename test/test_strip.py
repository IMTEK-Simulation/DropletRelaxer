"""Periodic strip geometry (strip.py, MeshConfig.geometry = "strip"): start
mesh, seam pairs (the DOF map), z-flux volume and centre of mass, config
checks."""
import numpy as np
import pytest

from DropletRelaxer.config import Config, ConfigError, loads
from DropletRelaxer.energy import (center_of_mass, center_of_mass_zflux, cross3, volume_and_grad,
                                   volume_zflux_and_grad)
from DropletRelaxer.mesh import make_start_mesh, resolve_volume_scale
from DropletRelaxer.strip import Periodicity, make_strip, make_strip_start_mesh, wetted_half_width
from DropletRelaxer.substrate import base_triangle_mask
from numhelpers import fd_gradient, rel_err


def strip_cfg(**mesh):
    cfg = Config()
    cfg.mesh.geometry = "strip"
    cfg.mesh.remesh_enabled = False
    cfg.obstacle.enabled = False
    cfg.roughness.enabled = False
    for k, v in mesh.items():
        setattr(cfg.mesh, k, v)
    return cfg


def wobbly(verts, periodic, amp=0.3, seed=0):
    """Start mesh with random interior displacements, kept periodic."""
    rng = np.random.default_rng(seed)
    v = verts + amp * rng.standard_normal(verts.shape)
    return periodic.sync(v)


# -- start mesh ------------------------------------------------------------------

def test_strip_mesh_structure():
    v, t, b, periodic = make_strip_start_mesh(strip_cfg().mesh)
    m, s = periodic.masters, periodic.slaves
    # seam pairs: masters on y = 0, slaves on y = W, same x and z
    assert np.all(v[m, 1] == 0.0) and np.all(v[s, 1] == 100.0)
    assert np.array_equal(v[m][:, [0, 2]], v[s][:, [0, 2]])
    # triangles point up, there is no base, the contact lines are on z = 0
    n = cross3(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    assert np.all(n[:, 2] > 0) and not base_triangle_mask(v, t, b).any()
    assert np.all(v[b, 2] == 0.0)
    # every edge is shared by two triangles except the contact lines and the seams
    e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    codes, counts = np.unique(e[:, 0] * len(v) + e[:, 1], return_counts=True)
    assert set(counts) == {1, 2}
    border = codes[counts == 1]
    on_line = np.isin(border // len(v), b) & np.isin(border % len(v), b)
    on_seam = (np.isin(border // len(v), m) & np.isin(border % len(v), m)) | \
              (np.isin(border // len(v), s) & np.isin(border % len(v), s))
    assert np.all(on_line ^ on_seam)
    # ring: B (x > 0) with y rising, then A (x < 0) with y falling: counter-clockwise
    half = len(b) // 2
    assert np.all(v[b[:half], 0] > 0) and np.all(np.diff(v[b[:half], 1]) > 0)
    assert np.all(v[b[half:], 0] < 0) and np.all(np.diff(v[b[half:], 1]) < 0)
    assert set(b[[0, half - 1, half, -1]]) <= set(m) | set(s)


def test_strip_start_mesh_has_the_target_volume_and_width():
    cfg = strip_cfg(strip_width=60.0, target_volume=50000.0)
    v, t, b, periodic = make_strip_start_mesh(cfg.mesh)
    assert volume_zflux_and_grad(v, t)[0] == pytest.approx(50000.0, rel=1e-12)
    assert periodic.width == 60.0 and v[:, 1].max() == 60.0
    s = resolve_volume_scale(cfg.mesh)
    assert wetted_half_width(v, b, periodic) == pytest.approx(s * cfg.mesh.radius, rel=1e-12)
    # without a target volume nothing is rescaled
    cfg.mesh.target_volume = 0.0
    v, t, b, periodic = make_strip_start_mesh(cfg.mesh)
    assert resolve_volume_scale(cfg.mesh) == 1.0 and v[:, 0].max() == cfg.mesh.radius


def test_strip_rows_follow_the_cell_width():
    # at a fixed cross-section (no rescaling) the rows grow with the width
    _, t_narrow, _, _ = make_strip_start_mesh(strip_cfg(strip_width=4.0, target_volume=0.0).mesh)
    _, t_wide, _, _ = make_strip_start_mesh(strip_cfg(strip_width=16.0, target_volume=0.0).mesh)
    assert 3.5 < len(t_wide) / len(t_narrow) < 4.5
    v, t, b, m, s = make_strip(4, 4)            # smallest mesh
    assert len(m) == len(s) == 5 and len(b) == 10


# -- DOF map -------------------------------------------------------------------

def test_periodicity_fold_project_sync():
    p = Periodicity([0, 1], [4, 5], 2.0)
    g = np.arange(18, dtype=float).reshape(6, 3)
    p.fold(g)
    assert np.array_equal(g[0], [12, 14, 16]) and np.array_equal(g[1], [18, 20, 22]) and not g[4:].any()
    d = np.ones((6, 3))
    p.project(d)
    assert np.array_equal(d[:2, 1], [0, 0]) and not d[4:].any() and np.all(d[2:4] == 1)
    v = np.ones((6, 3))
    p.sync(v)
    assert np.array_equal(v[4], [1, 2, 1]) and v[0, 1] == 0.0
    assert np.array_equal(p.fold_index(np.array([[0, 4, 3], [5, 2, 1]])), [[0, 0, 3], [1, 2, 1]])
    with pytest.raises(ValueError):
        Periodicity([0, 0], [4, 5], 1.0)


# -- volume and centre of mass ---------------------------------------------------

def test_zflux_volume_equals_the_closed_mesh_volume_for_a_droplet():
    v, t, b = make_start_mesh(Config().mesh)
    assert volume_zflux_and_grad(v, t)[0] == pytest.approx(volume_and_grad(v, t)[0], rel=1e-12)
    assert np.allclose(center_of_mass_zflux(v, t), center_of_mass(v, t), rtol=1e-10, atol=1e-9)


def test_zflux_volume_gradient():
    v, t, b, periodic = make_strip_start_mesh(strip_cfg(target_volume=0.0, strip_width=3.0).mesh)
    v = wobbly(v, periodic, 0.05)
    _, g = volume_zflux_and_grad(v, t)
    fd = fd_gradient(lambda x: volume_zflux_and_grad(x, t)[0], v)
    assert rel_err(g, fd) < 1e-8


def test_cell_volume_of_a_periodic_modulation():
    # A y-periodic modulation of the height with zero mean leaves the cell
    # volume unchanged (the cut planes contribute nothing).
    v, t, b, periodic = make_strip_start_mesh(strip_cfg(target_volume=0.0, strip_width=3.0).mesh)
    V0 = volume_zflux_and_grad(v, t)[0]
    u = v.copy()
    u[:, 2] *= 1.0 + 0.2 * np.sin(2 * np.pi * u[:, 1] / 3.0)       # y-dependent, periodic profile
    V1 = volume_zflux_and_grad(u, t)[0]
    assert V1 == pytest.approx(V0, rel=1e-12)                       # sin integrates to zero over the period
    com = center_of_mass_zflux(v, t)
    assert abs(com[0]) < 1e-4 and com[1] == pytest.approx(1.5, rel=1e-4) and com[2] > 0


# -- configuration ---------------------------------------------------------------

def test_strip_rejects_features_it_does_not_support_yet():
    assert loads('[mesh]\ngeometry = "strip"\n')[0].mesh.remesh_enabled          # remeshed like the droplet
    with pytest.raises(ConfigError, match="remesh_split_mode = 'local' only"):
        loads('[mesh]\ngeometry = "strip"\nremesh_split_mode = "global"\n')
    text = '[mesh]\ngeometry = "strip"\nremesh_enabled = false\n[roughness]\nenabled = false\n'
    cfg = loads('[mesh]\ngeometry = "strip"\nremesh_enabled = false\n')[0]
    assert cfg.obstacle.enabled and cfg.roughness.enabled     # a cylinder there; roughness periodic in y
    with pytest.raises(ConfigError, match="mesh.geometry = 'cube'"):
        loads('[mesh]\ngeometry = "cube"\n')
    with pytest.raises(ConfigError, match="strip_width > 0"):
        loads(text.replace("remesh_enabled = false", "remesh_enabled = false\nstrip_width = 0.0"))


# -- solver: DOF map -----------------------------------------------------------

def _strip_problem(native=True, angle=70.0):
    from DropletRelaxer.config import SolverConfig
    from DropletRelaxer.problem import DropletProblem
    v, t, b, p = make_strip_start_mesh(strip_cfg(target_volume=0.0, strip_width=3.0).mesh)
    v = wobbly(v, p, 0.03, seed=1)
    v[b, 2] = 0.0
    sc = SolverConfig(contact_angle_deg=angle, volume_penalty=3.0)
    V0 = 1.1 * volume_zflux_and_grad(v, t)[0]
    return v, t, b, p, DropletProblem(v, t, b, sc, None, V_target=V0, native=native, periodic=p)


def test_strip_gradient_is_the_derivative_of_the_periodic_energy(backend):
    # Moving a master moves its slave: the folded gradient is the derivative of
    # the energy along every remaining degree of freedom (the masters' x and z,
    # all coordinates of the interior, x and y on the contact lines).
    v, t, b, p, problem = _strip_problem(native=backend == "native")
    ev = problem.evaluate(v.copy(), None, 1)
    assert set(ev.energies) == {"surface", "volume_penalty", "wall", "substrate", "line_spring"}

    def E(x):
        return problem.evaluate(p.sync(x.reshape(v.shape).copy()), None, 1).E

    free = np.ones(v.shape, bool)
    free[b, 2] = False
    free[p.masters, 1] = False
    free[p.slaves] = False
    idx = np.flatnonzero(free.ravel())[::7]
    fd = fd_gradient(E, v, idx=idx).ravel()[idx]
    assert rel_err(ev.gE.ravel()[idx], fd) < 1e-6
    assert not ev.gE[p.slaves].any() and not ev.gE[p.masters, 1].any()


def test_strip_relaxation_keeps_the_seam_and_matches_across_backends():
    from DropletRelaxer import _fast
    from DropletRelaxer.config import SolverConfig
    from DropletRelaxer.mesh import build_dof_mask
    from DropletRelaxer.solver import relax

    v, t, b, p = make_strip_start_mesh(strip_cfg(target_volume=0.0, strip_width=3.0).mesh)
    cfg = SolverConfig(n_iterations=60, contact_angle_deg=60.0, volume_penalty=3.0)
    runs = {}
    for native in (True, False):
        if not native and not _fast.numba_available():
            continue
        with _fast.kernel_mode(native=native):
            runs[native] = list(relax(v, t, b, build_dof_mask(len(v), b), cfg, periodic=p))
    for out in runs[True]:
        u = out[1]
        assert np.array_equal(u[p.slaves], u[p.masters] + p.shift) and not u[p.masters, 1].any()
        assert not u[b, 2].any()
    assert runs[True][-1][2] < runs[True][0][2]                  # the area decreased
    if False in runs:
        for x, y in zip(runs[True], runs[False]):
            assert np.array_equal(x[1], y[1]) and x[2] == y[2] and x[3] == y[3]


# -- driver, run file, restart ---------------------------------------------------

def driver_cfg(angle=60.0, n_iterations=400, **mesh):
    cfg = strip_cfg(**mesh)
    cfg.solver.contact_angle_deg = angle
    cfg.solver.n_iterations = n_iterations
    cfg.output.every = 100
    cfg.output.checkpoint_every = 100
    return cfg


def test_driver_runs_the_strip_and_restarts_bit_identically(tmp_path):
    from DropletRelaxer.driver import Driver
    from DropletRelaxer.io.reader import RunFile
    from DropletRelaxer.io.writer import H5Writer
    from test_driver import Recorder
    from test_io import Kill, assert_frames_equal

    cfg = driver_cfg(strip_n_across=12)
    rec = Recorder()
    full = Driver(cfg, sinks=[rec]).run()
    assert rec.status.reason == "finished"
    assert full["iteration"] == 400 and full["remeshes"] == 0 and full["evaluations"] == 400
    f = rec.frames[-1]
    assert f.curvature.shape == (len(f.verts),) and np.all(np.isfinite(f.curvature))

    path = str(tmp_path / "strip.vtkhdf")
    writer = H5Writer(path)
    with pytest.raises(KeyboardInterrupt):
        Driver(cfg, sinks=[writer, Kill(250)]).run()
    writer.f.close()
    with RunFile(path) as rf:
        ck = rf.checkpoint()
        cfg_file, _ = rf.config()
        assert ck["iteration"] == 200 and cfg_file.mesh.geometry == "strip"
    res = Driver(cfg_file, sinks=[H5Writer(path, append=True)], restart=ck).run()
    assert np.array_equal(res["verts"], full["verts"]) and res["energy"] == full["energy"]
    with RunFile(path) as rf:
        assert rf.status == "finished" and len(rf) == len(rec.frames)
        for a, b in zip(rec.frames, rf.frames()):
            assert_frames_equal(a, b)


def test_driver_refuses_an_unsupported_strip_config():
    from DropletRelaxer.driver import Driver
    cfg = driver_cfg()
    cfg.mesh.remesh_enabled = True
    cfg.mesh.remesh_split_mode = "global"
    with pytest.raises(ConfigError, match="remesh_split_mode"):
        Driver(cfg).run()


def ridge(theta_deg, area):
    """Circular-arc cross-section of `area` with contact angle theta:
    (radius of curvature R, half width a, height h)."""
    th = np.radians(theta_deg)
    R = np.sqrt(area / (th - np.sin(th) * np.cos(th)))
    return R, R * np.sin(th), R * (1 - np.cos(th))


@pytest.mark.slow
@pytest.mark.parametrize("angle", [45.0, 90.0, 120.0])
def test_strip_relaxes_to_the_circular_arc(angle):
    # Equilibrium of a ridge with free contact lines: a cross-section of
    # constant curvature (a circular arc) meeting the substrate at the Young
    # angle, the same at every y. Half width, height and curvature against the
    # arc of the same cross-section area (the cell volume / W). The errors are
    # discretization errors: they drop by 4x when strip_n_across is doubled.
    from DropletRelaxer.driver import Driver
    from test_driver import Recorder

    rec = Recorder()
    res = Driver(driver_cfg(angle, n_iterations=6000), sinks=[rec]).run()
    f = rec.frames[-1]
    v, b = f.verts, f.boundary_idx
    R, a, h = ridge(angle, res["volume"] / 100.0)
    assert res["contact_radius"] == pytest.approx(a, rel=1.2e-2)
    assert v[:, 2].max() == pytest.approx(h, rel=5e-3)
    # straight: the contact lines and the crest do not vary along y
    half = len(b) // 2
    assert np.ptp(v[b[:half], 0]) < 1e-2 * a and np.ptp(v[b[half:], 0]) < 1e-2 * a
    # mean curvature 1/(2R) everywhere on the free surface, seam included
    inner = np.setdiff1d(np.arange(len(v)), b)
    assert np.median(f.curvature[inner]) == pytest.approx(1 / (2 * R), rel=5e-3)
    assert np.max(np.abs(f.curvature[inner] * 2 * R - 1)) < 0.1
    assert res["volume"] == pytest.approx(130000.0, rel=0.02)


# -- mirror symmetry (MeshConfig.strip_symmetric) ------------------------------------------

def _mirror_map(v):
    from scipy.spatial import cKDTree
    d, idx = cKDTree(v).query(v * [-1.0, 1.0, 1.0])
    assert d.max() < 1e-12 * np.abs(v).max()
    return idx


@pytest.mark.parametrize("n_across, ny", [(12, 8), (16, 10), (33, 20)])
def test_the_symmetric_strip_mesh_is_its_own_mirror_image(n_across, ny):
    meshes = {sym: make_strip(n_across, ny, symmetric=sym) for sym in (False, True)}
    for sym, (v, t, b, m, s) in meshes.items():
        idx = _mirror_map(v)
        T = {tuple(sorted(r)) for r in t.tolist()}
        unmatched = len(T - {tuple(sorted(idx[list(r)])) for r in t.tolist()})
        assert unmatched == (0 if sym else 2 * ny)        # the earlier mesh: two per pair of rows
        n = cross3(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        assert np.all(n[:, 2] > 0)                       # still oriented outward
    (va, ta, ba, ma, sa), (vb, tb, bb, mb, sb) = meshes[False], meshes[True]
    assert np.array_equal(va, vb) and len(ta) == len(tb)  # same vertices, other diagonals at u = +1
    assert np.array_equal(ba, bb) and np.array_equal(ma, mb) and np.array_equal(sa, sb)
    assert Config().mesh.strip_symmetric is True


def test_a_cylinder_over_a_smooth_ridge_feels_no_sideways_force():
    # a symmetric setup must give a symmetric result: with the symmetric mesh the
    # sideways force vanishes to rounding; the earlier, handed mesh shows a
    # spurious constant one
    from DropletRelaxer.driver import Driver
    from test_driver import Recorder
    out = {}
    for sym in (True, False):
        cfg = strip_cfg(strip_symmetric=sym, strip_width=50.0, target_volume=100000.0, strip_n_across=16)
        cfg.obstacle.enabled = True
        cfg.obstacle.radius = 100.0
        cfg.obstacle.center_start = cfg.obstacle.center_end = (0.0, 0.0, 125.0)
        cfg.solver.n_iterations = 20000
        rec = Recorder()
        Driver(cfg, sinks=[rec]).run()
        f = rec.frames[-1]
        assert f.converged
        out[sym] = f
    f = out[True]
    x = f.verts[f.boundary_idx, 0]
    assert abs(f.force[0]) < 1e-9 * abs(f.force[2])
    assert x.min() == pytest.approx(-x.max(), rel=1e-12)
    assert abs(out[False].force[0]) > 2e-5 * abs(out[False].force[2])   # measured 9.6e-5


@pytest.mark.slow
def test_the_force_balance_test_stops_a_step_only_when_the_liquid_has_followed():
    # a cylinder moved over a smooth ridge: the sideways force must vanish. The
    # default tests stop while the liquid still creeps after it; with
    # quasi.tol_balance the recorded force is within the requested bound
    from DropletRelaxer.driver import Driver
    from test_driver import Recorder
    fx = {}
    for tol in (0.0, 2.5e-6):
        cfg = strip_cfg(strip_width=50.0, target_volume=100000.0, strip_n_across=8)
        cfg.obstacle.enabled = True
        cfg.obstacle.radius = 100.0
        cfg.obstacle.center_start, cfg.obstacle.center_end = (0.0, 0.0, 125.0), (0.5, 0.0, 125.0)
        cfg.quasi.step = 0.5
        cfg.quasi.tol_balance = tol
        cfg.quasi.max_iter_per_step = 100000
        cfg.solver.n_iterations = 10 ** 7
        rec = Recorder()
        Driver(cfg, sinks=[rec]).run()
        f = rec.frames[-1]
        assert f.x == 0.5 and f.converged
        fx[tol] = abs(f.force[0])
    bound = 2.5e-6 * cfg.solver.gamma_lv * 100000.0 ** (1 / 3)
    assert fx[2.5e-6] < bound < fx[0.0]


def test_equal_halves_of_the_contact_zone_are_both_wetted():
    # two mirror-image bands of the ridge within the snap distance of a cylinder
    # above it: the "largest component" is a tie and both halves are kept
    from DropletRelaxer.mesh import unique_edges
    from DropletRelaxer.wetting import compute_wetted_set_cylinder
    v, t, b, p = make_strip_start_mesh(strip_cfg(strip_n_across=24).mesh)
    xs = np.abs(v[:, 0])
    x0 = np.sort(np.unique(np.round(xs, 9)))[len(np.unique(np.round(xs, 9))) // 2]
    k = np.argmin(np.abs(xs - x0))
    center = np.array([0.0, 0.0, 3.0 * np.abs(v).max()])
    radius = float(np.hypot(v[k, 0], v[k, 2] - center[2]))       # passes through the band |x| = x0
    wet = compute_wetted_set_cylinder(v, t, center, radius, 0.25 * np.ptp(v[:, 0]) / 24, unique_edges(t), p)
    idx = _mirror_map(v)
    assert wet.any() and np.array_equal(wet, wet[idx])
    assert (v[wet, 0] < 0).any() and (v[wet, 0] > 0).any()


# -- fine contact lines (MeshConfig.strip_line_len) ----------------------------------------

def test_the_start_mesh_is_refined_towards_the_contact_lines():
    from DropletRelaxer.energy import volume_zflux_and_grad
    base = strip_cfg(strip_n_across=12, target_volume=2000.0, strip_width=20.0)
    v0, t0, b0, p0 = make_strip_start_mesh(base.mesh)
    coarse = np.median(np.linalg.norm(v0[b0] - v0[np.roll(b0, -1)], axis=1))
    fine = strip_cfg(strip_n_across=12, target_volume=2000.0, strip_width=20.0,
                     strip_line_len=coarse / 5, strip_line_band=0.5)
    v, t, b, p = make_strip_start_mesh(fine.mesh)
    # the contact lines: edges of at most strip_line_len (two halvings: coarse / 4)
    ring = np.linalg.norm(v[b] - v[np.roll(b, -1)], axis=1)
    line = ring[ring < 0.5 * fine.mesh.strip_width]                   # without the two seam segments
    assert line.max() <= coarse / 5 * (1 + 1e-9) and len(b) > 3 * len(b0)
    # far from the lines nothing changes: the top of the ridge keeps its edges
    E = np.sort(np.c_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]].reshape(-1, 2), axis=1)
    L = np.linalg.norm(v[E[:, 0]] - v[E[:, 1]], axis=1)
    top = (np.abs(v[E[:, 0], 0]) < 0.3 * v[b, 0].max()) & (np.abs(v[E[:, 1], 0]) < 0.3 * v[b, 0].max())
    assert L[top].min() > 0.5 * coarse
    # conforming, oriented, periodic, same volume, still a valid strip
    _, cnt = np.unique(E, axis=0, return_counts=True)
    assert cnt.max() == 2
    n = cross3(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    assert np.all(n[:, 2] > -1e-12 * np.abs(n).max())
    assert np.allclose(v[p.slaves], v[p.masters] + [0.0, 20.0, 0.0], atol=1e-12)
    q = Periodicity.from_mesh(v, t, b, 20.0)
    assert np.array_equal(np.sort(q.masters), np.sort(p.masters))
    assert volume_zflux_and_grad(v, t)[0] == pytest.approx(2000.0, rel=1e-12)
    assert np.all(v[b, 2] == 0.0)


def test_the_refined_start_mesh_is_smooth():
    # the vertices added by bisection are lifted onto the start profile: the
    # refined zone is not flat (no zero curvature, which the viewer drew
    # black until the first relaxation had bent it), the volume is kept
    from DropletRelaxer.energy import mean_curvature, volume_zflux_and_grad
    cfg = strip_cfg(strip_n_across=12, target_volume=2000.0, strip_width=20.0)
    v0, t0, b0, _ = make_strip_start_mesh(cfg.mesh)
    coarse = np.median(np.linalg.norm(v0[b0] - v0[np.roll(b0, -1)], axis=1))
    cfg.mesh.strip_line_len, cfg.mesh.strip_line_band = coarse / 5, 0.5
    v, t, b, p = make_strip_start_mesh(cfg.mesh)
    half = v[b, 0].max()
    shape = 1.0 - (v[:, 0] / half) ** 2
    c = v[:, 2].max() / shape.max()
    assert np.allclose(v[:, 2], c * shape, rtol=0, atol=1e-12 * c)       # one parabola through all vertices
    assert volume_zflux_and_grad(v, t)[0] == pytest.approx(2000.0, rel=1e-12)
    # curvature of the profile, |H| = |z''| / (2 (1 + z'^2)^(3/2)); the discrete
    # estimate on the graded mesh is within 0.57 .. 1.57 of it (flat: 0)
    slope = -2.0 * c * v[:, 0] / half ** 2
    exact = c / half ** 2 / (1.0 + slope ** 2) ** 1.5
    ratio = mean_curvature(v, t, b, p) / exact
    assert 0.4 < ratio.min() and ratio.max() < 2.0


def test_fine_contact_lines_need_remeshing_off():
    with pytest.raises(ConfigError, match="needs mesh.remesh_enabled = false"):
        loads('[mesh]\ngeometry = "strip"\nstrip_line_len = 0.5\n[roughness]\nenabled = false\n')
    with pytest.raises(ConfigError, match="strip_line_len must be >= 0"):
        loads('[mesh]\ngeometry = "strip"\nremesh_enabled = false\nstrip_line_band = 0.0\n'
              '[roughness]\nenabled = false\n')
    cfg, _ = loads('[mesh]\ngeometry = "strip"\nremesh_enabled = false\nstrip_line_len = 0.5\n'
                   '[roughness]\nenabled = false\n')
    assert cfg.mesh.strip_line_len == 0.5


def test_a_ridge_with_fine_contact_lines_relaxes_and_restarts_bit_identically(tmp_path):
    from DropletRelaxer.driver import Driver
    from DropletRelaxer.io.reader import RunFile
    from DropletRelaxer.io.writer import H5Writer
    from test_io import Kill

    cfg = driver_cfg(angle=70.0, strip_n_across=10, strip_line_len=1.5, strip_line_band=1.0)
    full = Driver(cfg).run()
    assert full["remeshes"] == 0 and len(full["verts"]) > 300 and np.isfinite(full["energy"])
    path = str(tmp_path / "fine.vtkhdf")
    writer = H5Writer(path)
    with pytest.raises(KeyboardInterrupt):
        Driver(cfg, sinks=[writer, Kill(250)]).run()
    writer.f.close()
    with RunFile(path) as rf:
        ck = rf.checkpoint()
        cfg_file, _ = rf.config()
    assert cfg_file.mesh.strip_line_len == 1.5
    res = Driver(cfg_file, restart=ck).run()
    assert np.array_equal(res["verts"], full["verts"]) and res["energy"] == full["energy"]
