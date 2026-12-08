"""Metamorphic tests: relations between the results of two runs whose inputs are
related by a symmetry of the physics, where the exact result of either run is
not known. Remeshing is off in these runs, because a last-bit difference can
flip a remesh trigger and change the path.

The polar start mesh (mesh_type = "polar") is symmetric under a rotation by
180 degrees about z, points AND triangulation, so a rotated setup gives the
rotated result along the whole path, to rounding. The disk mesh's points are
symmetric under rotations by 60 degrees, but its triangulation is not: there
the path depends on the orientation, and only the equilibria agree, to the
discretization error.
"""
import numpy as np
import pytest

from DropletRelaxer.config import Config, DefectConfig
from DropletRelaxer.driver import Driver
from test_driver import Recorder


def _cfg(n=400, angle=110.0):
    cfg = Config()
    cfg.obstacle.enabled = False
    cfg.roughness.enabled = False
    cfg.quasi.enabled = False
    cfg.mesh.remesh_enabled = False
    cfg.solver.contact_angle_deg = angle
    cfg.solver.n_iterations = n
    cfg.output.every = 50
    return cfg


def _run(cfg):
    rec = Recorder()
    res = Driver(cfg, sinks=[rec]).run()
    return res, rec.frames


def _series(frames, key):
    return np.array([np.asarray(getattr(f, key), dtype=float) for f in frames])


@pytest.mark.parametrize("shape", ["disc", "stripe", "wave"])
def test_a_defect_with_the_substrate_angle_changes_nothing(shape):
    plain = _cfg()
    neutral = _cfg()
    neutral.defects = [DefectConfig(shape, center_xy=(20.0, 5.0), radius=10.0, angle_deg=30.0, wavelength=15.0,
                                    contact_angle_deg=plain.solver.contact_angle_deg)]
    _, a = _run(plain)
    _, b = _run(neutral)
    assert len(a) == len(b)
    for key in ("energy", "area", "volume"):
        assert np.allclose(_series(a, key), _series(b, key), rtol=1e-12, atol=0), key
    assert np.allclose(a[-1].verts, b[-1].verts, rtol=0, atol=1e-10)


R180 = np.diag([-1.0, -1.0, 1.0])


def _polar(n=400):
    cfg = _cfg(n)
    cfg.mesh.mesh_type = "polar"
    return cfg


def _symmetry_map(cfg, M):
    """Index k -> index of the start-mesh vertex at M @ v_k (the mesh's symmetry)."""
    import copy

    from scipy.spatial import cKDTree

    from DropletRelaxer.config import apply_volume_scale
    from DropletRelaxer.mesh import make_start_mesh, resolve_volume_scale
    c = copy.deepcopy(cfg)
    apply_volume_scale(c, resolve_volume_scale(c.mesh))
    v = make_start_mesh(c.mesh)[0]
    d, idx = cKDTree(v).query(v @ M.T)
    assert d.max() < 1e-9 * np.abs(v).max() and len(set(idx.tolist())) == len(v)
    return idx


def test_a_stripe_turned_by_180_degrees_gives_the_turned_drop():
    runs = []
    for c in ((6.0, 4.0), (-6.0, -4.0)):
        cfg = _polar()
        cfg.defects = [DefectConfig("stripe", center_xy=c, radius=8.0, angle_deg=25.0,
                                    contact_angle_deg=70.0, transition_fraction=0.5)]
        runs.append(_run(cfg)[1])
    a, b = runs
    for key in ("energy", "area", "volume"):
        assert np.allclose(_series(a, key), _series(b, key), rtol=1e-9), key
    idx = _symmetry_map(_polar(), R180)
    size = np.abs(a[-1].verts).max()
    for fa, fb in zip(a, b):
        assert np.allclose(fb.verts[idx], fa.verts @ R180.T, rtol=0, atol=1e-8 * size)


def test_a_sphere_step_turned_by_180_degrees_turns_the_force():
    # compared at quasi-static equilibria: along the path of a moving sphere the
    # step amplifies rounding differences by ~3 per iteration while the sphere
    # first presses in (iterations ~60-100 at 0.1 per iteration), so the two
    # runs part at 1e-5 there and meet again later; at equilibrium they agree
    runs = []
    for x_end in (2.0, -2.0):
        cfg = _polar(n=6000)
        cfg.obstacle.enabled = True
        cfg.quasi.enabled = True
        cfg.quasi.step = 2.0
        cfg.obstacle.center_start = (0.0, 0.0, 135.0)             # the polar cone is taller than the disk
        cfg.obstacle.center_end = (x_end, 0.0, 135.0)
        runs.append(_run(cfg)[1])
    a, b = runs
    assert len(a) == len(b) == 2 and all(f.converged for f in a + b)
    assert np.allclose(_series(a, "energy"), _series(b, "energy"), rtol=1e-9)
    Fa, Fb = _series(a, "force"), _series(b, "force")
    scale = np.abs(Fa).max()
    assert abs(Fa[-1, 0]) > 1e-3 * scale                          # the step does push sideways
    assert np.allclose(Fa @ R180.T, Fb, rtol=0, atol=1e-6 * scale)


def test_a_stripe_turned_by_60_degrees_on_the_disk_mesh_has_the_same_equilibrium():
    energies = []
    for angle in (10.0, 70.0):
        cfg = _cfg(n=1500)
        cfg.defects = [DefectConfig("stripe", center_xy=(0.0, 0.0), radius=8.0, angle_deg=angle,
                                    contact_angle_deg=70.0, transition_fraction=0.5)]
        energies.append(_run(cfg)[1][-1].energy)
    assert energies[0] == pytest.approx(energies[1], rel=1e-5)        # measured 1.6e-6


def test_eight_times_the_volume_gives_four_times_the_energy():
    small, large = _cfg(), _cfg()
    small.mesh.target_volume = 20000.0
    large.mesh.target_volume = 160000.0
    _, a = _run(small)
    _, b = _run(large)
    assert np.allclose(_series(b, "energy"), 4.0 * _series(a, "energy"), rtol=1e-8)
    assert np.allclose(_series(b, "volume"), 8.0 * _series(a, "volume"), rtol=1e-8)
    assert np.allclose(b[-1].verts, 2.0 * a[-1].verts, rtol=0, atol=1e-8 * np.abs(b[-1].verts).max())
