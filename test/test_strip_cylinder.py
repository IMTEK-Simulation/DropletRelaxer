"""The cylinder obstacle of the periodic strip (obstacle.py, wetting.py,
DropletProblem with a Periodicity and an obstacle): contact penalty, wetted
area on the cylinder, periodic wetted set, the periodic mesh devices,
energy/gradient/force consistency, driver runs and (slow) the force against
the derivative of the equilibrium energy."""
import numpy as np
import pytest

from DropletRelaxer.config import Config
from DropletRelaxer.obstacle import cylinder_contact_energy_and_grad, cylinder_offset
from DropletRelaxer.strip import Periodicity, make_strip, make_strip_start_mesh
from DropletRelaxer.wetting import (compute_wetted_set_cylinder, cylinder_wetted_area_and_grad,
                                    cylinder_wetting_energy_and_grad, unique_edges, wetted_boundary_edges)
from numhelpers import fd_gradient, rel_err


def band_on_cylinder(alpha=0.9, R=2.0, W=3.0, c=(0.3, 7.0, 5.0), n_across=12, ny=8):
    """A strip mesh wrapped onto the lower part of a cylinder: phi in
    [-alpha, alpha] (measured from the bottom), y in [0, W]."""
    v, t, b, m, s = make_strip(n_across, ny)
    p = Periodicity(m, s, W)
    phi = alpha * v[:, 0]
    c = np.asarray(c, dtype=float)
    cyl = np.column_stack([c[0] + R * np.sin(phi), v[:, 1] * W, c[2] - R * np.cos(phi)])
    return p.sync(cyl), t, b, p, c, R


# -- geometry ------------------------------------------------------------------

def test_cylinder_contact_penalty(rng):
    c, R = np.array([0.5, 3.0, 1.0]), 1.2
    v = c + rng.uniform(-2, 2, (60, 3))
    E, g = cylinder_contact_energy_and_grad(v, c, R, 3.0, 0.7, 0.4)
    assert not g[:, 1].any()                               # nothing along the axis
    fd = fd_gradient(lambda x: cylinder_contact_energy_and_grad(x, c, R, 3.0, 0.7, 0.4)[0], v)
    assert rel_err(g, fd) < 1e-6
    far = np.linalg.norm(cylinder_offset(v, c), axis=1) > R + 0.4
    assert not g[far].any()
    # the distance ignores y
    assert np.allclose(cylinder_offset(v + [0, 5.0, 0], c), cylinder_offset(v, c))


def test_wetted_area_of_a_band_is_exact():
    v, t, b, p, c, R = band_on_cylinder()
    wet = compute_wetted_set_cylinder(v, t, c, R, 1e-9, unique_edges(t), p)
    assert wet.all()
    edges = wetted_boundary_edges(wet, t)
    A, _ = cylinder_wetted_area_and_grad(v, edges, c, R)
    assert A == pytest.approx(R * 2 * 0.9 * 3.0, rel=1e-12)


def test_wetted_area_gradient(rng):
    v, t, b, p, c, R = band_on_cylinder()
    edges = wetted_boundary_edges(np.ones(len(v), bool), t)
    v = p.sync(v + 0.02 * rng.standard_normal(v.shape))
    ref = np.array([0.0, 0.0, -1.0])
    _, g = cylinder_wetted_area_and_grad(v, edges, c, R, ref=ref)
    fd = fd_gradient(lambda x: cylinder_wetted_area_and_grad(x, edges, c, R, ref=ref)[0], v)
    assert rel_err(g, fd) < 1e-7
    # the reference direction only places the branch cut: same area for another one
    A1 = cylinder_wetted_area_and_grad(v, edges, c, R, ref=ref)[0]
    A2 = cylinder_wetted_area_and_grad(v, edges, c, R, ref=np.array([0.6, 0.0, -0.8]))[0]
    assert A1 == pytest.approx(A2, rel=1e-12)
    # wetting energy: E = -kappa A; the force on the cylinder is -dE/dc = sum of the vertex gradients
    E, gW = cylinder_wetting_energy_and_grad(v, edges, c, R, 0.5)
    for k in (0, 2):
        h = 1e-6
        cp, cm = c.copy(), c.copy()
        cp[k] += h
        cm[k] -= h
        dEdc = (cylinder_wetting_energy_and_grad(v, edges, cp, R, 0.5)[0]
                - cylinder_wetting_energy_and_grad(v, edges, cm, R, 0.5)[0]) / (2 * h)
        assert gW[:, k].sum() == pytest.approx(-dEdc, rel=1e-6)


def test_wetted_set_is_connected_across_the_seam():
    # A patch around the seam: in the cell it falls into two pieces (near y = 0
    # and near y = W); on the periodic surface it is one.
    v, t, b, p, c, R = band_on_cylinder(ny=12)
    near_seam = (v[:, 1] < 0.8) | (v[:, 1] > 2.2)
    v[~near_seam] = c + 1.5 * (v[~near_seam] - c) * [1, 0, 1] + v[~near_seam] * [0, 1, 0]   # lifted off
    wet = compute_wetted_set_cylinder(v, t, c, R, 1e-6, unique_edges(t), p)
    assert np.array_equal(wet, near_seam)
    edges = wetted_boundary_edges(wet, t)
    A, _ = cylinder_wetted_area_and_grad(v, edges, c, R)
    # the two pieces together: the band between the rows nearest to y = 0.8 and 2.2
    y = np.unique(v[:, 1])
    width = y[y < 0.8].max() + (3.0 - y[y > 2.2].min())
    assert A == pytest.approx(R * 2 * 0.9 * width, rel=1e-12)


def test_periodic_neighbour_offsets_see_across_the_seam():
    # On a ridge that does not vary with y, a seam vertex has the same
    # neighbourhood as the vertex of another even row at the same place.
    v, t, b, p = make_strip_start_mesh(_strip_cfg().mesh)
    off, cnt = p.neighbour_offsets(v, unique_edges(t))
    row = len(p.masters) + len(p.masters) + 1          # row 0 and row 1 (one more vertex)
    for k in range(len(p.masters)):
        m, other = p.masters[k], row + k                 # vertex k of row 2
        assert cnt[m] == cnt[other]
        assert np.allclose(off[m], off[other], atol=1e-9)
        assert np.array_equal(off[p.slaves[k]], off[m])


# -- solver ----------------------------------------------------------------------

def _strip_cfg(**obstacle):
    cfg = Config()
    cfg.mesh.geometry = "strip"
    cfg.mesh.remesh_enabled = False
    cfg.roughness.enabled = False
    cfg.quasi.enabled = False
    cfg.obstacle.radius = 20.0
    cfg.obstacle.center_start = cfg.obstacle.center_end = (0.0, 0.0, 40.0)
    cfg.obstacle.wetting_contact_angle_deg = 60.0
    for k, val in obstacle.items():
        setattr(cfg.obstacle, k, val)
    return cfg


def _relaxed(n=1500, **obstacle):
    """A strip ridge with the cylinder dipped in, after n iterations."""
    from DropletRelaxer.config import apply_volume_scale
    from DropletRelaxer.mesh import build_dof_mask, resolve_volume_scale
    from DropletRelaxer.solver import relax
    cfg = _strip_cfg(**obstacle)
    cfg = apply_volume_scale(cfg, resolve_volume_scale(cfg.mesh))
    cfg.solver.n_iterations = n
    v, t, b, p = make_strip_start_mesh(cfg.mesh)
    out = list(relax(v, t, b, build_dof_mask(len(v), b), cfg.solver, cfg.obstacle,
                     V_target=cfg.mesh.target_volume, periodic=p))
    return cfg, out[-1][1], t, b, p


def test_cylinder_wets_a_band_and_holds_it():
    from DropletRelaxer.problem import DropletProblem
    cfg, v, t, b, p = _relaxed()
    c = np.array(cfg.obstacle.center_start)
    pr = DropletProblem(v, t, b, cfg.solver, cfg.obstacle, V_target=cfg.mesh.target_volume, native=True, periodic=p)
    ev = pr.evaluate(v.copy(), c, 1)
    assert ev.wet is not None and {"wetting", "sphere", "line_spring"} <= set(ev.energies)
    # a band across the whole cell: wetted masters and slaves, wetted area ~ R * angle * W
    assert ev.wet[p.masters].any() and np.array_equal(ev.wet[p.masters], ev.wet[p.slaves])
    gap = np.linalg.norm(cylinder_offset(v[ev.wet], c), axis=1) - cfg.obstacle.radius
    assert np.abs(gap).max() < 1e-9                               # held on the cylinder
    assert ev.F_sphere[1] == 0.0 and ev.F_sphere[2] < 0           # pulled into the liquid
    # the gradient is the derivative of E along the free directions (dry vertices)
    free = ~ev.wet & (np.arange(len(v)) < p.slaves.min())
    free[b] = False
    idx = np.flatnonzero(np.repeat(free, 3).reshape(-1, 3)[:, [0, 2]].ravel())

    def E(x):
        flat = v.copy()
        flat[:, [0, 2]] = x.reshape(-1, 2)
        return pr.evaluate(p.sync(flat), c, 1).E
    xz = v[:, [0, 2]].ravel()
    near = np.linalg.norm(cylinder_offset(v, c), axis=1) - cfg.obstacle.radius > 3 * cfg.obstacle.wetting_snap_distance
    idx = idx[np.repeat(near, 2)[idx]][::5]
    fd = fd_gradient(E, xz, h=1e-5, idx=idx).ravel()[idx]
    assert rel_err(ev.gE[:, [0, 2]].ravel()[idx], fd) < 1e-4      # near equilibrium: small entries, FD noise


def test_force_on_the_cylinder_without_wetting_is_minus_dE_dc():
    # Collision and adhesion only: the force is the derivative of the energy
    # with respect to the cylinder position at fixed vertices.
    from DropletRelaxer.problem import DropletProblem
    cfg, v, t, b, p = _relaxed(300, wetting_enabled=False, adhesion_strength=0.5, capture_radius=2.0)
    c = np.array(cfg.obstacle.center_start)
    pr = DropletProblem(v, t, b, cfg.solver, cfg.obstacle, V_target=cfg.mesh.target_volume, native=True, periodic=p)
    F = pr.evaluate(v.copy(), c, 1).F_sphere
    assert abs(F[2]) > 0
    for k in (0, 2):
        h = 1e-4
        cp, cm = c.copy(), c.copy()
        cp[k] += h
        cm[k] -= h
        dEdc = (pr.evaluate(v.copy(), cp, 1).E - pr.evaluate(v.copy(), cm, 1).E) / (2 * h)
        assert F[k] == pytest.approx(-dEdc, rel=1e-5, abs=1e-6 * abs(F[2]))


def test_driver_drags_the_ridge_and_restarts_bit_identically(tmp_path):
    from DropletRelaxer import _fast
    from DropletRelaxer.driver import Driver
    from DropletRelaxer.io.reader import RunFile
    from DropletRelaxer.io.writer import H5Writer
    from test_driver import Recorder
    from test_io import Kill

    cfg = _strip_cfg(center_end=(3.0, 0.0, 40.0))
    cfg.mesh.strip_n_across = 12
    cfg.solver.n_iterations = 600
    cfg.output.every = 100
    cfg.output.checkpoint_every = 200
    runs = {}
    for native in (True, False):
        if not native and not _fast.numba_available():
            continue
        with _fast.kernel_mode(native=native):
            rec = Recorder()
            runs[native] = (Driver(cfg, sinks=[rec]).run(), rec)
    full, rec = runs[True]
    assert rec.status.reason == "finished"
    f = rec.frames[-1]
    assert f.wetted_loop is not None and len(f.wetted_loop) % 2 == 0        # directed edges
    assert f.sphere_center[0] == pytest.approx(3.0) and f.force[1] == 0.0
    assert f.com[0] > 0.5                                                   # the ridge follows
    if False in runs:                                                       # both backends: same bits
        assert np.array_equal(runs[False][0]["verts"], full["verts"])

    path = str(tmp_path / "cyl.vtkhdf")
    writer = H5Writer(path)
    with pytest.raises(KeyboardInterrupt):
        Driver(cfg, sinks=[writer, Kill(450)]).run()
    writer.f.close()
    with RunFile(path) as rf:
        ck = rf.checkpoint()
        cfg_file, _ = rf.config()
    res = Driver(cfg_file, sinks=[H5Writer(path, append=True)], restart=ck).run()
    assert np.array_equal(res["verts"], full["verts"]) and res["energy"] == full["energy"]


@pytest.mark.slow
def test_cylinder_force_equals_minus_energy_derivative():
    # Fz measured by force balance against central differences of the
    # equilibrium energy at z0 +- 1 (warm start). Measured: 1.3 % at 60 deg.
    from DropletRelaxer.analysis import surface_free_energy
    from DropletRelaxer.config import apply_volume_scale
    from DropletRelaxer.mesh import build_dof_mask, resolve_volume_scale
    from DropletRelaxer.solver import relax

    cfg = _strip_cfg()
    cfg = apply_volume_scale(cfg, resolve_volume_scale(cfg.mesh))
    v, t, b, p = make_strip_start_mesh(cfg.mesh)
    mask = build_dof_mask(len(v), b)

    def stage(x, z, n):
        cfg.obstacle.center_start = cfg.obstacle.center_end = (0.0, 0.0, z)
        cfg.solver.n_iterations = n
        diag, forces = {}, []
        for it, x1, A, V, c, wl in relax(x, t, b, mask, cfg.solver, cfg.obstacle, V_target=cfg.mesh.target_volume,
                                         diag=diag, periodic=p):
            if it > n - 300:
                forces.append(diag["force"].copy())
        forces = np.array(forces)
        return x1, surface_free_energy(cfg, x1, t, b, A, c, wl), forces.mean(axis=0), np.ptp(forces, axis=0).max()

    x = stage(v, 42.0, 8000)[0]
    res = {}
    for dz in (1.0, 0.0, -1.0):
        x, E, F, drift = stage(x, 40.0 + dz, 10000)
        res[dz] = (E, F)
        assert drift < 2e-3 * abs(F[2])
    dEdz = (res[1.0][0] - res[-1.0][0]) / 2.0
    F = res[0.0][1]
    assert F[2] == pytest.approx(-dEdz, rel=0.03)
    assert abs(F[0]) < 2e-3 * abs(F[2]) and F[1] == 0.0          # symmetric: no lateral force


def test_no_wetted_loop_without_contact_or_frames():
    # analysis helpers: an obstacle far from the liquid has no wetted loop (strip and
    # droplet), and an empty frame table prints nothing
    from DropletRelaxer.analysis import format_frame_table, wetted_loop_indices
    from DropletRelaxer.config import Config
    from DropletRelaxer.mesh import make_start_mesh
    from DropletRelaxer.strip import make_strip_start_mesh

    assert format_frame_table([]) == ""
    cfg = _strip_cfg()
    v, t, b, p = make_strip_start_mesh(cfg.mesh)
    assert wetted_loop_indices(cfg, v, t, np.array([0.0, 0.0, 1e4]), p) is None
    drop = Config()
    v, t, b = make_start_mesh(drop.mesh)
    assert wetted_loop_indices(drop, v, t, np.array([0.0, 0.0, 1e4])) is None
    assert wetted_loop_indices(drop, v, t, None) is None
