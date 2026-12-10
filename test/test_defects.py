"""Chemical defects on the substrate (defects.py, [[defects]]): the stripe
integral and its gradient, the configuration, and defects on the periodic
strip. The disc (the former anomaly) is tested in test_wetting_anomaly.py."""
import numpy as np
import pytest

from DropletRelaxer.config import Config, ConfigError, DefectConfig, dumps, loads
from DropletRelaxer.defects import indicator, s_profile, stripe_integral_and_grad, wave_integral_and_grad
from numhelpers import fd_gradient, rel_err


def _polygon(n=60, seed=1):
    rng = np.random.default_rng(seed)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = 8 + 1.5 * np.sin(3 * ang) + 0.3 * rng.standard_normal(n)
    return np.column_stack([rad * np.cos(ang), rad * np.sin(ang), np.zeros(n)])


def _inside(poly, X, Y):
    """Even-odd point-in-polygon test (ray along +x), vectorized over the grid."""
    inside = np.zeros(X.shape, dtype=bool)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for a, b, c, d in zip(x0, y0, x1, y1):
        crosses = (b > Y) != (d > Y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = a + (Y - b) * (c - a) / (d - b)
        inside ^= crosses & (X < xc)
    return inside


def test_stripe_through_a_rectangle_is_exact():
    rect = np.array([[-10, 0, 0], [10, 0, 0], [10, 7, 0], [-10, 7, 0]], float)
    for ring in (np.arange(4), np.arange(4)[::-1]):                        # either orientation
        I, _ = stripe_integral_and_grad(rect, ring, (1.0, 2.0), 90.0, 3.0, 0.2)
        assert I == pytest.approx(7 * 2 * 3.0, rel=1e-13)                 # length x full width


@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0])
def test_stripe_integral_against_brute_force(angle):
    poly = _polygon()
    I, _ = stripe_integral_and_grad(poly, np.arange(len(poly)), (1.0, -2.0), angle, 2.5, 0.4)
    xs = np.linspace(-11, 11, 1201)
    X, Y = np.meshgrid(xs, xs)
    inside = _inside(poly, X, Y)
    phi = np.radians(angle)
    dist = -(X - 1.0) * np.sin(phi) + (Y + 2.0) * np.cos(phi)
    brute = (s_profile(np.abs(dist), 2.5, 0.4) * inside).sum() * (xs[1] - xs[0]) ** 2
    assert I == pytest.approx(brute, rel=2e-4)


def test_stripe_gradient():
    poly = _polygon()
    ring = np.arange(len(poly))

    def f(x):
        return stripe_integral_and_grad(x, ring, (1.0, -2.0), 30.0, 2.5, 0.4, n_gauss=64)[0]
    _, g = stripe_integral_and_grad(poly, ring, (1.0, -2.0), 30.0, 2.5, 0.4, n_gauss=64)
    assert rel_err(g, fd_gradient(f, poly)) < 1e-7
    assert not g[:, 2].any()


# -- wave --------------------------------------------------------------------------

def test_wave_through_a_rectangle_is_exact():
    # crest lines along y through x = 1: Integral cos(k (x - 1)) over [-10, 10] x [0, 7]
    rect = np.array([[-10, 0, 0], [10, 0, 0], [10, 7, 0], [-10, 7, 0]], float)
    k = 2 * np.pi / 6.0
    exact = 7 * (np.sin(k * 9.0) - np.sin(k * -11.0)) / k
    for ring in (np.arange(4), np.arange(4)[::-1]):
        I, _ = wave_integral_and_grad(rect, ring, (1.0, 2.0), 90.0, 6.0)
        assert I == pytest.approx(exact, rel=1e-13)


@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0])
def test_wave_integral_against_brute_force(angle):
    poly = _polygon()
    I, _ = wave_integral_and_grad(poly, np.arange(len(poly)), (1.0, -2.0), angle, 5.0)
    xs = np.linspace(-11, 11, 1201)
    X, Y = np.meshgrid(xs, xs)
    wave = DefectConfig("wave", center_xy=(1.0, -2.0), angle_deg=angle, wavelength=5.0)
    brute = (indicator(wave, X, Y) * _inside(poly, X, Y)).sum() * (xs[1] - xs[0]) ** 2
    assert I == pytest.approx(brute, abs=2e-4 * np.abs(indicator(wave, X, Y) * _inside(poly, X, Y)).sum()
                              * (xs[1] - xs[0]) ** 2)


@pytest.mark.parametrize("wavelength", [3.0, 25.0])
def test_wave_gradient(wavelength):
    poly = _polygon()
    ring = np.arange(len(poly))

    def f(x):
        return wave_integral_and_grad(x, ring, (1.0, -2.0), 30.0, wavelength)[0]
    _, g = wave_integral_and_grad(poly, ring, (1.0, -2.0), 30.0, wavelength)
    assert rel_err(g, fd_gradient(f, poly)) < 1e-7
    assert not g[:, 2].any()


def test_indicator_matches_the_shapes():
    disc = DefectConfig("disc", center_xy=(1.0, 2.0), radius=3.0)
    stripe = DefectConfig("stripe", center_xy=(1.0, 2.0), radius=3.0, angle_deg=90.0)
    wave = DefectConfig("wave", center_xy=(1.0, 2.0), angle_deg=90.0, wavelength=8.0)
    assert indicator(disc, 1.0, 2.0) == 1.0 and indicator(disc, 10.0, 2.0) == 0.0
    assert indicator(stripe, 1.0, 50.0) == 1.0 and indicator(stripe, 10.0, 50.0) == 0.0
    assert indicator(wave, 1.0, 50.0) == pytest.approx(1.0) and indicator(wave, 5.0, 0.0) == pytest.approx(-1.0)
    assert indicator(wave, 3.0, 0.0) == pytest.approx(0.0, abs=1e-15)


# -- configuration ---------------------------------------------------------------

def test_defects_are_a_list_of_tables():
    text = ('[[defects]]\nshape = "stripe"\nradius = 5.0\ncontact_angle_deg = 60.0\n'
            '[[defects]]\ncenter_xy = [1.0, 2.0]\n')
    cfg, _ = loads(text, ["defects.1.radius=3"])
    assert [d.shape for d in cfg.defects] == ["stripe", "disc"] and cfg.defects[1].radius == 3.0
    assert loads(dumps(cfg))[0] == cfg                                   # written back as [[defects]]
    assert loads(dumps(Config()))[0].defects == []
    assert loads("", ['defects=[{shape="stripe", radius=2.0}]'])[0].defects == [DefectConfig("stripe", radius=2.0)]
    with pytest.raises(ConfigError, match="no entry '2'"):
        loads(text, ["defects.2.radius=3"])
    with pytest.raises(ConfigError, match=r"defects\[0\]\.shape = 'ring'"):
        loads('[[defects]]\nshape = "ring"\n')
    with pytest.raises(ConfigError, match=r"unknown key 'defects\[0\]\.raduis'"):
        loads('[[defects]]\nraduis = 1.0\n')
    with pytest.raises(ConfigError, match="must be a list of tables"):
        loads('[defects]\nshape = "disc"\n')
    with pytest.raises(ConfigError, match="unknown table"):
        loads('[anomaly]\nenabled = true\n')                             # the former [anomaly] is gone


def test_strip_accepts_only_defects_that_repeat_with_the_cell():
    base = '[mesh]\ngeometry = "strip"\nremesh_enabled = false\nstrip_width = 100.0\n[roughness]\nenabled = false\n'
    assert len(loads(base + '[[defects]]\nshape = "stripe"\nangle_deg = 90.0\n')[0].defects) == 1
    assert len(loads(base + '[[defects]]\nshape = "wave"\nangle_deg = 90.0\nwavelength = 7.3\n')[0].defects) == 1
    # oblique waves: W = 100 must hold a whole number of periods along y, wavelength / |cos(angle)|
    for ok in ('angle_deg = 0.0\nwavelength = 5.0\n', 'angle_deg = 60.0\nwavelength = 5.0\n',
               'angle_deg = 120.0\nwavelength = 2.5\n'):
        assert len(loads(base + '[[defects]]\nshape = "wave"\n' + ok)[0].defects) == 1
    for bad in ('shape = "disc"\n', 'shape = "stripe"\nangle_deg = 80.0\n'):
        with pytest.raises(ConfigError, match="only stripes along y"):
            loads(base + "[[defects]]\n" + bad)
    for bad in ('angle_deg = 60.0\nwavelength = 4.7\n', 'angle_deg = 0.0\nwavelength = 300.0\n'):
        with pytest.raises(ConfigError, match="must repeat with the cell"):
            loads(base + '[[defects]]\nshape = "wave"\n' + bad)


def test_wave_config_is_checked():
    with pytest.raises(ConfigError, match="wavelength must be > 0"):
        loads('[[defects]]\nshape = "wave"\nwavelength = 0.0\n')
    # 150 deg crests on a 60 deg wall would need cos(theta) = 1.87 between them
    with pytest.raises(ConfigError, match="outside"):
        loads('[solver]\ncontact_angle_deg = 60.0\n[[defects]]\nshape = "wave"\ncontact_angle_deg = 150.0\n')
    loads('[solver]\ncontact_angle_deg = 90.0\n[[defects]]\nshape = "wave"\ncontact_angle_deg = 120.0\n')


# -- on the periodic strip ---------------------------------------------------------

def test_stripe_on_the_strip_integrates_over_the_wetted_cell():
    # Ridge from x = -a to a over the cell 0 <= y <= W; a stripe along y
    # inside it: the polygon integral (incl. the seam segments of the ring)
    # is W times the stripe's full width.
    from test_strip import strip_cfg
    from DropletRelaxer.strip import make_strip_start_mesh
    v, t, b, p = make_strip_start_mesh(strip_cfg().mesh)
    I, g = stripe_integral_and_grad(v, b, (3.0, 0.0), 90.0, 6.0, 0.2)
    assert I == pytest.approx(100.0 * 12.0, rel=1e-12)
    # the contact lines are far from the stripe's edges: no first-order change
    # across them; only the seam segments (inside the stripe) pull the corners
    # in y, which is no degree of freedom (masters on y = 0, slaves follow)
    assert not g[:, 0].any() and set(np.flatnonzero(g[:, 1])) <= set(p.masters) | set(p.slaves)
    # a stripe under one contact line: only that line's vertices feel it
    I, g = stripe_integral_and_grad(v, b, (v[b[0], 0], 0.0), 90.0, 4.0, 0.2)
    half = len(b) // 2
    assert np.abs(g[b[:half], 0]).min() > 0 and not g[b[half:], 0].any()


def test_strip_gradient_with_a_stripe_defect(backend):
    from test_strip import _strip_problem, wobbly  # noqa: F401  (shared setup)
    from DropletRelaxer.config import SolverConfig
    from DropletRelaxer.energy import volume_zflux_and_grad
    from DropletRelaxer.problem import DropletProblem
    from DropletRelaxer.strip import make_strip_start_mesh
    from test_strip import strip_cfg
    v, t, b, p = make_strip_start_mesh(strip_cfg(target_volume=0.0, strip_width=3.0).mesh)
    v = wobbly(v, p, 0.03, seed=2)
    v[b, 2] = 0.0
    stripe = DefectConfig("stripe", center_xy=(float(v[b[0], 0]) - 0.05, 0.0), radius=0.15, angle_deg=90.0,
                          contact_angle_deg=30.0, transition_fraction=0.5)
    pr = DropletProblem(v, t, b, SolverConfig(contact_angle_deg=70.0, volume_penalty=3.0), None,
                        V_target=1.1 * volume_zflux_and_grad(v, t)[0], defects=[stripe],
                        native=backend == "native", periodic=p)
    ev = pr.evaluate(v.copy(), None, 1)
    assert "defects" in ev.energies and ev.energies["defects"] != 0.0

    def E(x):
        return pr.evaluate(p.sync(x.reshape(v.shape).copy()), None, 1).E
    idx = np.flatnonzero(np.column_stack([np.isin(np.arange(len(v)), b[1:len(b) // 2 - 1])] * 2
                                         + [np.zeros(len(v), bool)]).ravel())
    fd = fd_gradient(E, v, idx=idx).ravel()[idx]
    assert rel_err(ev.gE.ravel()[idx], fd) < 1e-4                     # quadrature-limited, as for the disc


def test_wave_on_the_strip_integrates_over_the_wetted_cell():
    # Ridge from x = -a to a over the cell: the polygon integral of a wave along y
    # is W Integral_{-a}^{a} cos(k (x - c)) dx (the seam segments carry no flux)
    from test_strip import strip_cfg
    from DropletRelaxer.strip import make_strip_start_mesh
    v, t, b, p = make_strip_start_mesh(strip_cfg().mesh)
    xa, xb = v[b, 0].min(), v[b, 0].max()
    k = 2 * np.pi / 7.0
    I, g = wave_integral_and_grad(v, b, (3.0, 0.0), 90.0, 7.0)
    assert I == pytest.approx(100.0 * (np.sin(k * (xb - 3.0)) - np.sin(k * (xa - 3.0))) / k, rel=1e-10)
    assert np.abs(g[b, 0]).max() > 0


def test_strip_gradient_with_a_wave_defect(backend):
    from test_strip import wobbly
    from DropletRelaxer.config import SolverConfig
    from DropletRelaxer.energy import volume_zflux_and_grad
    from DropletRelaxer.problem import DropletProblem
    from DropletRelaxer.strip import make_strip_start_mesh
    from test_strip import strip_cfg
    v, t, b, p = make_strip_start_mesh(strip_cfg(target_volume=0.0, strip_width=3.0).mesh)
    v = wobbly(v, p, 0.03, seed=2)
    v[b, 2] = 0.0
    wave = DefectConfig("wave", center_xy=(0.1, 0.0), angle_deg=90.0, contact_angle_deg=110.0, wavelength=0.7)
    pr = DropletProblem(v, t, b, SolverConfig(contact_angle_deg=90.0, volume_penalty=3.0), None,
                        V_target=1.1 * volume_zflux_and_grad(v, t)[0], defects=[wave],
                        native=backend == "native", periodic=p)
    ev = pr.evaluate(v.copy(), None, 1)
    assert ev.energies["defects"] != 0.0

    def E(x):
        return pr.evaluate(p.sync(x.reshape(v.shape).copy()), None, 1).E
    idx = np.flatnonzero(np.column_stack([np.isin(np.arange(len(v)), b[1:len(b) // 2 - 1])] * 2
                                         + [np.zeros(len(v), bool)]).ravel())
    fd = fd_gradient(E, v, idx=idx).ravel()[idx]
    assert rel_err(ev.gE.ravel()[idx], fd) < 1e-6


@pytest.mark.parametrize("angle", [0.0, 60.0, 120.0])
def test_strip_gradient_with_an_oblique_periodic_wave(backend, angle):
    # a wave that repeats with the cell, at an angle: its flux through the two
    # seam segments of the contact-line polygon cancels, so the energy is that of
    # the periodic surface, and its gradient (seam vertices included) is exact
    from test_strip import strip_cfg, wobbly
    from DropletRelaxer.config import SolverConfig
    from DropletRelaxer.energy import volume_zflux_and_grad
    from DropletRelaxer.problem import DropletProblem
    from DropletRelaxer.strip import make_strip_start_mesh
    W = 3.0
    lam = W * abs(np.cos(np.radians(angle))) / 2                       # two periods along y per cell
    v, t, b, p = make_strip_start_mesh(strip_cfg(target_volume=0.0, strip_width=W).mesh)
    v = wobbly(v, p, 0.03, seed=3)
    v[b, 2] = 0.0
    wave = DefectConfig("wave", center_xy=(0.1, 0.2), angle_deg=angle, contact_angle_deg=110.0, wavelength=lam)
    pr = DropletProblem(v, t, b, SolverConfig(contact_angle_deg=90.0, volume_penalty=3.0), None,
                        V_target=1.1 * volume_zflux_and_grad(v, t)[0], defects=[wave],
                        native=backend == "native", periodic=p)
    ev = pr.evaluate(v.copy(), None, 1)
    assert ev.energies["defects"] != 0.0

    def E(x):
        return pr.evaluate(p.sync(x.reshape(v.shape).copy()), None, 1).E
    ring = np.setdiff1d(b, p.slaves)                                  # incl. the masters at the line ends
    idx = np.flatnonzero(np.column_stack([np.isin(np.arange(len(v)), ring)] * 2
                                         + [np.zeros(len(v), bool)]).ravel())
    fd = fd_gradient(E, v, idx=idx).ravel()[idx]
    assert rel_err(ev.gE.ravel()[idx], fd) < 1e-6


def test_a_hexagonal_wave_pattern_is_the_same_in_every_cell():
    # three waves at 0, 60, 120 deg through a common point: the energy of the cell
    # does not depend on which period of the pattern the cell is cut from
    from test_strip import strip_cfg, wobbly
    from DropletRelaxer.defects import defects_energy_and_grad
    from DropletRelaxer.strip import make_strip_start_mesh
    W, lam = 6.0, 1.5
    v, t, b, p = make_strip_start_mesh(strip_cfg(strip_width=W).mesh)
    v = wobbly(v, p, 0.05, seed=4)
    v[b, 2] = 0.0

    def hexagon(c):
        return [DefectConfig("wave", center_xy=c, angle_deg=a, contact_angle_deg=95.0, wavelength=lam)
                for a in (0.0, 60.0, 120.0)]
    E0, g0 = defects_energy_and_grad(v, b, hexagon((0.3, 0.0)), 0.88, 0.0)
    E1, g1 = defects_energy_and_grad(v, b, hexagon((0.3, -W)), 0.88, 0.0)       # one cell further down
    E2, _ = defects_energy_and_grad(v, b, hexagon((0.3 + 0.7, 0.0)), 0.88, 0.0)
    assert E1 == pytest.approx(E0, rel=1e-10) and np.allclose(g1, g0, atol=1e-10 * np.abs(g0).max())
    assert abs(E2 - E0) > 1e-3 * abs(E0)                                         # a shift in x does change it


@pytest.mark.slow
def test_ridge_moves_over_a_hydrophilic_stripe():
    # A 90 deg ridge next to a 30 deg stripe along y: the ridge moves over it
    # until the stripe is wetted completely (the energy is then flat in the
    # position). Then the contact line sits just beyond the stripe's outer
    # edge, the cross section is the 90 deg arc again, and the defect term is
    # exactly -gamma cos(30) W (2 r).
    from DropletRelaxer.config import apply_volume_scale
    from DropletRelaxer.mesh import build_dof_mask, resolve_volume_scale
    from DropletRelaxer.problem import DropletProblem
    from DropletRelaxer.solver import relax
    from DropletRelaxer.strip import make_strip_start_mesh
    from test_strip import ridge, strip_cfg

    cfg = strip_cfg()
    cfg.solver.contact_angle_deg = 90.0
    cfg.solver.n_iterations = 6000
    cfg.defects = [DefectConfig("stripe", center_xy=(35.0, 0.0), radius=8.0, angle_deg=90.0, contact_angle_deg=30.0)]
    cfg = apply_volume_scale(cfg, resolve_volume_scale(cfg.mesh))
    v, t, b, p = make_strip_start_mesh(cfg.mesh)
    *_, (i, x, A, V, _, _) = relax(v, t, b, build_dof_mask(len(v), b), cfg.solver, None,
                                   V_target=cfg.mesh.target_volume, defects=cfg.defects, periodic=p)
    half = len(b) // 2
    xA, xB = x[b[half:], 0].mean(), x[b[:half], 0].mean()
    assert 43.0 < xB < 44.0 and xA < 27.0                     # the stripe (27 .. 43) lies inside
    _, a, _ = ridge(90.0, V / 100.0)
    assert (xB - xA) / 2 == pytest.approx(a, rel=5e-3)
    ev = DropletProblem(x, t, b, cfg.solver, None, V_target=cfg.mesh.target_volume, defects=cfg.defects,
                        native=True, periodic=p).evaluate(x.copy(), None, 1)
    exact = -cfg.solver.gamma_lv * np.cos(np.radians(30.0)) * 100.0 * 16.0
    # the contact line rests in the outermost part of the transition (42.6 .. 43.4,
    # where the energy flattens; the indicator is still ~5e-3 there), whose share
    # of the integral is ~1e-6 and depends on the mesh
    assert ev.energies["defects"] == pytest.approx(exact, rel=1e-5)
