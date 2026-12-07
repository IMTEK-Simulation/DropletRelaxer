"""SLOW: order of convergence of the discretization.

A sessile drop on a homogeneous wall, relaxed on fixed meshes of increasing
resolution (no remeshing), is compared with the exact minimizer at the same
volume: the spherical cap with the Young angle, whose surface free energy is
E = 2 pi R^2 (1 - cos theta) - cos theta pi a^2. The penalty-free surface
energy of the mesh (liquid/vapor area minus cos theta times the shoelace base
area) exceeds it by a relative error that falls like h^2 (h the mean edge
length), as for any polyhedral approximation of a smooth surface.

Measured (6000 iterations, converged in the iteration count): orders 2.00
(60 deg), 2.06 (90 deg), 2.06 (120 deg) over n_rings 8 .. 22, finest error
1.8e-4 .. 4.2e-4. n_rings = 6 is left out: at 60 deg such a coarse, flat
mesh (188 vertices) settles in a stationary state 7 % above the cap.
"""
import numpy as np
import pytest

from runhelpers import cap_prediction, run_solver, scaled_setup, static_cfg
from DropletRelaxer.energy import area_and_grad
from DropletRelaxer.mesh import mean_edge_length
from DropletRelaxer.substrate import base_triangle_mask

pytestmark = pytest.mark.slow

RINGS = (8, 11, 16, 22)


def surface_energy(v, t, b, theta_deg):
    """Liquid/vapor area minus cos(theta) times the wetted (shoelace) area."""
    m = base_triangle_mask(v, t, b)
    xy = v[b, :2]
    wetted = abs(0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
    return area_and_grad(v, t[~m])[0] - np.cos(np.radians(theta_deg)) * wetted


def cap_energy(V, theta_deg):
    R, a, _, _ = cap_prediction(V, theta_deg)
    c = np.cos(np.radians(theta_deg))
    return 2 * np.pi * R ** 2 * (1 - c) - c * np.pi * a ** 2


def test_cap_energy_is_the_minimum_over_caps():
    # the reference itself: among spherical caps of volume V on the wall the
    # surface free energy is smallest at the Young angle
    V, theta = 1.0e5, 75.0
    c = np.cos(np.radians(theta))

    def energy_at(angle):
        R, a, _, _ = cap_prediction(V, angle)
        return 2 * np.pi * R ** 2 * (1 - np.cos(np.radians(angle))) - c * np.pi * a ** 2
    angles = np.linspace(40.0, 110.0, 141)
    assert angles[np.argmin([energy_at(x) for x in angles])] == pytest.approx(theta)
    assert energy_at(theta) == pytest.approx(cap_energy(V, theta), rel=1e-14)


@pytest.mark.parametrize("theta", [60.0, 90.0, 120.0], ids=lambda a: f"{a:g}deg")
def test_surface_energy_converges_with_second_order(theta):
    hs, errs = [], []
    for n_rings in RINGS:
        cfg = static_cfg(theta, False, 6000)
        cfg.mesh.n_rings = n_rings
        v, t, b, mask, V0 = scaled_setup(cfg)
        (_, w, _, V, _, _), _ = run_solver(cfg, v, t, b, mask, V0, 6000)
        hs.append(mean_edge_length(w, t))
        errs.append(surface_energy(w, t, b, theta) / cap_energy(V, theta) - 1.0)
    errs = np.array(errs)
    assert np.all(errs > 0)                              # the cap is the minimum
    assert np.all(np.diff(errs) < 0)                     # and it is approached monotonically
    order = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    assert 1.8 < order < 2.3, (order, hs, errs)
    assert errs[-1] < 5e-4
