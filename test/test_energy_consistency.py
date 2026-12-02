"""The gradient the solver actually steps along is the derivative of the
reported energy (analysis.surface_free_energy) plus the penalty terms.

The solver gradient is read off one plain gradient step of relax(): with
the Sobolev smoothing switched off (sobolev_alpha = 0, so M = I), no trust
region and no tangential smoothing, the step is exactly learning_rate * gE.
It is compared with central finite differences of

    E_total = surface_free_energy + volume_penalty * (V - V0)^2
              + substrate penetration penalty

along random directions of the free degrees of freedom (contact line in x/y
only; the base interior of the closed mesh is placed by the ring). A line
search (planned L-BFGS) relies on exactly this consistency."""
import numpy as np
import pytest

from DropletRelaxer.analysis import surface_free_energy
from DropletRelaxer.config import DefectConfig
from DropletRelaxer.energy import area_and_grad, substrate_penetration_energy_and_grad, volume_and_grad
from DropletRelaxer.solver import relax
from DropletRelaxer.substrate import BaseEmbedder, base_triangle_mask
from runhelpers import scaled_setup, static_cfg


def _setup(closed, angle, defect=None):
    cfg = static_cfg(angle)
    cfg.mesh.base_mesh_enabled = closed
    cfg.solver.sobolev_alpha = 0.0
    cfg.solver.max_step_fraction = 0.0
    cfg.solver.tangential_smoothing_every = 0
    cfg.solver.learning_rate = 1e-3
    v, t, b, mask, V0 = scaled_setup(cfg)
    r0 = float(np.hypot(v[b, 0], v[b, 1]).mean())
    if defect == "disc":                        # the disc edge crosses the contact line
        cfg.defects = [DefectConfig(shape="disc", center_xy=(r0, 0.0), radius=0.4 * r0, contact_angle_deg=60.0)]
    elif defect == "stripe":                    # an oblique stripe across the contact line
        cfg.defects = [DefectConfig(shape="stripe", center_xy=(0.8 * r0, 0.0), radius=0.3 * r0, angle_deg=75.0,
                                    contact_angle_deg=150.0)]
    return cfg, v, t, b, mask, V0


def _solver_gradient(cfg, v, t, b, mask, V_target):
    out = list(relax(v.copy(), t, b, mask, cfg.solver, None, stop_iter=1, V_target=V_target,
                     defects=cfg.defects))
    assert [o[0] for o in out] == [0, 1]
    return (out[0][1] - out[1][1]) / cfg.solver.learning_rate


def _total_energy(cfg, x, t, b, lv, V_target):
    A_lv = float(area_and_grad(x, t)[2][lv].sum())
    V = volume_and_grad(x, t)[0]
    E = surface_free_energy(cfg, x, t, b, A_lv)
    E += cfg.solver.volume_penalty * (V - V_target) ** 2
    E += substrate_penetration_energy_and_grad(x, cfg.solver.substrate_stiffness)[0]
    return E


@pytest.mark.parametrize("closed", [True, False], ids=["closed-mesh", "open-mesh"])
@pytest.mark.parametrize("angle", [60.0, 120.0])
@pytest.mark.parametrize("defect", [None, "disc", "stripe"], ids=["homogeneous", "disc", "stripe"])
def test_solver_gradient_is_the_derivative_of_the_total_energy(closed, angle, defect, rng):
    cfg, v, t, b, mask, V0 = _setup(closed, angle, defect)
    V_target = 1.03 * V0                        # a non-zero volume penalty
    base_tri = base_triangle_mask(v, t, b)
    assert base_tri.any() == closed
    lv = ~base_tri
    if closed:
        BaseEmbedder(t, b, base_tri, len(v)).apply(v)    # the state relax() starts from

    g = _solver_gradient(cfg, v, t, b, mask, V_target)

    free = np.ones_like(v, dtype=bool)
    free[b, 2] = False                          # contact line stays on the substrate
    if closed:
        base_int = np.setdiff1d(np.unique(t[base_tri]), b)
        free[base_int] = False                  # placed by the ring, no own degrees of freedom
    # the defects' Gauss quadrature makes their gradient exact only to ~1e-4 at
    # the default node count (test_wetting_anomaly.py)
    rel = 1e-4 if defect else 1e-5
    for _ in range(3):
        d = np.where(free, rng.standard_normal(v.shape), 0.0)
        d /= np.linalg.norm(d)
        h = 1e-4 * float(np.abs(v).max())
        fd = (_total_energy(cfg, v + h * d, t, b, lv, V_target)
              - _total_energy(cfg, v - h * d, t, b, lv, V_target)) / (2 * h)
        assert np.sum(g * d) == pytest.approx(fd, rel=rel, abs=1e-6 * np.abs(g).max())


def test_reported_energy_depends_on_the_contact_angle_for_the_open_mesh():
    # Direct form of the bug the test above found: without a base mesh the
    # Young term was missing from surface_free_energy, so the reported energy
    # of the same shape did not depend on the wall contact angle.
    energies = {}
    for closed in (True, False):
        for angle in (60.0, 120.0):
            cfg, v, t, b, _, _ = _setup(closed, angle)
            lv = ~base_triangle_mask(v, t, b)
            energies[closed, angle] = surface_free_energy(cfg, v, t, b, float(area_and_grad(v, t)[2][lv].sum()))
    for angle in (60.0, 120.0):
        assert energies[False, angle] == pytest.approx(energies[True, angle], rel=1e-12)
    assert energies[False, 60.0] < energies[False, 120.0]


# -- DropletProblem.evaluate: E and gE from one place --------------------------------


def _problem(cfg, v, t, b, V_target, roughness=None):
    from DropletRelaxer import _fast
    from DropletRelaxer.problem import DropletProblem
    return DropletProblem(v, t, b, cfg.solver, cfg.obstacle, V_target, defects=cfg.defects,
                          roughness=roughness, native=_fast.use_native_kernels())


def _sphere_state(wetting, n_iter=300):
    """A scaled drop after a few hundred iterations with the sphere pushed
    into its top (with or without wetting), so that the contact terms are
    active."""
    cfg = static_cfg(120.0, sphere=True, n_iter=n_iter)
    cfg.obstacle.wetting_enabled = wetting
    cfg.obstacle.wetting_contact_angle_deg = 60.0
    v, t, b, mask, V0 = scaled_setup(cfg)
    zc = float(v[:, 2].max()) + cfg.obstacle.radius - 3.0        # sphere bottom 3 below the apex
    cfg.obstacle.center_start = cfg.obstacle.center_end = (0.0, 0.0, zc)
    out = list(relax(v.copy(), t, b, mask, cfg.solver, cfg.obstacle, V_target=V0))
    return cfg, out[-1], t, b, V0


@pytest.mark.parametrize("case", ["closed", "open", "disc", "stripe", "roughness", "wetting-sphere"])
def test_evaluate_energy_matches_the_reported_energy(backend, case):
    from DropletRelaxer.roughness import make_roughness_field
    roughness = None
    if case == "wetting-sphere":
        cfg, (_, v, A, _, c, loop), t, b, V0 = _sphere_state(wetting=True)
        assert loop is not None                          # really in wetting contact
    else:
        cfg, v, t, b, _, V0 = _setup(case != "open", 120.0, defect=case if case in ("disc", "stripe") else None)
        c = None
        if case == "roughness":
            ring = v[b, :2]
            edge = float(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).mean())
            cfg.roughness.enabled = True
            roughness = make_roughness_field(cfg.roughness, edge, float(np.cos(np.radians(120.0))))
    ev = _problem(cfg, v, t, b, V0, roughness).evaluate(v, c, 1)
    loop = ev.wetted_loop
    reported = surface_free_energy(cfg, v, t, b, ev.A, c, loop, roughness)
    assert ev.E_surface == pytest.approx(reported, rel=1e-12)
    expected_terms = {"surface", "volume_penalty", "substrate"} | {
        "open": {"wall"}, "disc": {"defects"}, "stripe": {"defects"}, "roughness": {"roughness"},
        "wetting-sphere": {"sphere", "wetting"}}.get(case, set())
    assert set(ev.energies) == expected_terms


@pytest.mark.parametrize("closed", [True, False], ids=["closed-mesh", "open-mesh"])
def test_evaluate_gradient_is_the_derivative_of_E_with_sphere_contact(backend, closed, rng):
    # Sphere pressed into the drop (no wetting: the collision penalty is
    # active) and part of the surface pushed below the substrate (penetration
    # penalty active): E and gE of evaluate() must agree along every free
    # direction.
    cfg = static_cfg(120.0, sphere=True)
    cfg.obstacle.wetting_enabled = False
    v, t, b, _, V0 = scaled_setup(cfg)
    c = np.array([0.0, 0.0, float(v[:, 2].max()) + cfg.obstacle.radius - 3.0])   # apex 3 inside the sphere
    if not closed:
        from DropletRelaxer.substrate import strip_base
        v, t, b = strip_base(v, t, b)
    v = v.copy()
    inner = np.setdiff1d(np.arange(len(v)), b)
    low = inner[np.argsort(v[inner, 2])[:5]]
    v[low, 2] = -0.05                                    # a few vertices below z = 0
    problem = _problem(cfg, v, t, b, 1.02 * V0)
    ev = problem.evaluate(v, np.asarray(c), 1)
    assert ev.energies["sphere"] > 0 and ev.energies["substrate"] > 0
    free = np.ones_like(v, dtype=bool)
    free[b, 2] = False
    if closed:
        free[problem.base_int] = False
    h = 1e-5 * float(np.abs(v).max())
    for _ in range(3):
        d = np.where(free, rng.standard_normal(v.shape), 0.0)
        d /= np.linalg.norm(d)
        fd = (problem.evaluate(v + h * d, c, 1).E - problem.evaluate(v - h * d, c, 1).E) / (2 * h)
        assert np.sum(ev.gE * d) == pytest.approx(fd, rel=1e-5, abs=1e-7 * np.abs(ev.gE).max())
