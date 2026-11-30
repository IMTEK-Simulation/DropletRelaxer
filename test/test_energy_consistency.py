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
from DropletRelaxer.energy import area_and_grad, substrate_penetration_energy_and_grad, volume_and_grad
from DropletRelaxer.solver import relax
from DropletRelaxer.substrate import BaseEmbedder, base_triangle_mask
from runhelpers import scaled_setup, static_cfg


def _setup(closed, angle, anomaly):
    cfg = static_cfg(angle)
    cfg.mesh.base_mesh_enabled = closed
    cfg.solver.sobolev_alpha = 0.0
    cfg.solver.max_step_fraction = 0.0
    cfg.solver.tangential_smoothing_every = 0
    cfg.solver.learning_rate = 1e-3
    v, t, b, mask, V0 = scaled_setup(cfg)
    if anomaly:
        r0 = float(np.hypot(v[b, 0], v[b, 1]).mean())
        cfg.anomaly.enabled = True
        cfg.anomaly.center_xy = (r0, 0.0)       # the disc edge crosses the contact line
        cfg.anomaly.radius = 0.4 * r0
        cfg.anomaly.contact_angle_deg = 60.0
    return cfg, v, t, b, mask, V0


def _solver_gradient(cfg, v, t, b, mask, V_target):
    out = list(relax(v.copy(), t, b, mask, cfg.solver, None, stop_iter=1, V_target=V_target,
                     anomaly_cfg=cfg.anomaly))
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
@pytest.mark.parametrize("anomaly", [False, True], ids=["homogeneous", "anomaly"])
def test_solver_gradient_is_the_derivative_of_the_total_energy(closed, angle, anomaly, rng):
    cfg, v, t, b, mask, V0 = _setup(closed, angle, anomaly)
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
    # the anomaly's Gauss quadrature makes its gradient exact only to ~1e-4 at
    # the default node count (test_wetting_anomaly.py)
    rel = 1e-4 if anomaly else 1e-5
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
            cfg, v, t, b, _, _ = _setup(closed, angle, anomaly=False)
            lv = ~base_triangle_mask(v, t, b)
            energies[closed, angle] = surface_free_energy(cfg, v, t, b, float(area_and_grad(v, t)[2][lv].sum()))
    for angle in (60.0, 120.0):
        assert energies[False, angle] == pytest.approx(energies[True, angle], rel=1e-12)
    assert energies[False, 60.0] < energies[False, 120.0]
