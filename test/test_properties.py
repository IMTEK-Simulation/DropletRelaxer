"""Property-based tests (hypothesis): invariants that must hold for ANY input of
a kind, checked on many generated ones -- rigid motions and scaling of the
geometry, orientation and translation of the defect integrals, the indicator
profiles, the periodic DOF map of the strip, and the configuration round trip.

The examples are derandomized (the same ones on every run and machine), so a
failure is reproducible and the tests stay deterministic like the rest of the
suite. A failing example is printed by hypothesis in its shrunk, minimal form.
"""
import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

from DropletRelaxer.config import Config, DefectConfig, dumps, loads  # noqa: E402
from DropletRelaxer.defects import (_stripe_F, disc_integral_and_grad, indicator, s_profile,  # noqa: E402
                                    stripe_integral_and_grad, wave_integral_and_grad)
from DropletRelaxer.energy import area_and_grad, volume_and_grad  # noqa: E402
from DropletRelaxer.mesh import make_disk_cone  # noqa: E402
from DropletRelaxer.substrate import add_base_mesh  # noqa: E402
from numhelpers import fd_gradient, rel_err  # noqa: E402

DET = settings(derandomize=True, deadline=None, max_examples=60)
FEW = settings(derandomize=True, deadline=None, max_examples=15)

finite = dict(allow_nan=False, allow_infinity=False)
angles = st.floats(-np.pi, np.pi, **finite)
coords = st.floats(-50.0, 50.0, **finite)


def _rotation(a, b, c):
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rx = np.array([[1, 0, 0], [0, cc, -sc], [0, sc, cc]])
    return rz @ ry @ rx


_CLOSED = add_base_mesh(*make_disk_cone(4, 1.3, 0.9))


@st.composite
def star_polygons(draw, n_min=5, n_max=40):
    """A simple (star-shaped) polygon in the plane z = 0 around (cx, cy)."""
    n = draw(st.integers(n_min, n_max))
    radii = np.array(draw(st.lists(st.floats(2.0, 12.0, **finite), min_size=n, max_size=n)))
    phase = draw(st.floats(0.0, 2 * np.pi, **finite))
    cx, cy = draw(coords), draw(coords)
    t = phase + np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + radii * np.cos(t), cy + radii * np.sin(t), np.zeros(n)])


def _shoelace(p):
    return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])


# -- geometry -------------------------------------------------------------------------

@DET
@given(angles, angles, angles, coords, coords, coords)
def test_area_and_volume_are_invariant_under_rigid_motions(a, b, c, tx, ty, tz):
    v, t, _ = _CLOSED
    w = v @ _rotation(a, b, c).T + np.array([tx, ty, tz])
    A0, V0 = area_and_grad(v, t)[0], volume_and_grad(v, t)[0]
    assert area_and_grad(w, t)[0] == pytest.approx(A0, rel=1e-10)
    assert volume_and_grad(w, t)[0] == pytest.approx(V0, rel=1e-9, abs=1e-9)


@DET
@given(st.floats(0.01, 100.0, **finite))
def test_area_and_volume_scale_with_the_square_and_the_cube(s):
    v, t, _ = _CLOSED
    assert area_and_grad(s * v, t)[0] == pytest.approx(s ** 2 * area_and_grad(v, t)[0], rel=1e-12)
    assert volume_and_grad(s * v, t)[0] == pytest.approx(s ** 3 * volume_and_grad(v, t)[0], rel=1e-12)


@DET
@given(angles, angles, angles)
def test_area_gradient_rotates_with_the_mesh(a, b, c):
    v, t, _ = _CLOSED
    R = _rotation(a, b, c)
    g = area_and_grad(v, t)[1]
    assert np.allclose(area_and_grad(v @ R.T, t)[1], g @ R.T, atol=1e-12)


# -- defects --------------------------------------------------------------------------------

def _defect_integral(shape, poly, ring, p, angle, r, frac, lam):
    if shape == "disc":
        return disc_integral_and_grad(poly, ring, p, r, frac)
    if shape == "stripe":
        return stripe_integral_and_grad(poly, ring, p, angle, r, frac)
    return wave_integral_and_grad(poly, ring, p, angle, lam)


shapes = st.sampled_from(["disc", "stripe", "wave"])
defect_params = st.tuples(coords.map(lambda x: x / 5), coords.map(lambda x: x / 5), st.floats(0, 180, **finite),
                          st.floats(1.0, 8.0, **finite), st.floats(0.05, 1.0, **finite), st.floats(3.0, 30.0, **finite))


@DET
@given(shapes, star_polygons(), defect_params)
def test_defect_integrals_do_not_depend_on_the_ring_orientation_or_start(shape, poly, prm):
    px, py, angle, r, frac, lam = prm
    n = len(poly)
    ring = np.arange(n)
    I, g = _defect_integral(shape, poly, ring, (px, py), angle, r, frac, lam)
    for other in (ring[::-1], np.roll(ring, 3)):
        I2, g2 = _defect_integral(shape, poly, other, (px, py), angle, r, frac, lam)
        assert I2 == pytest.approx(I, rel=1e-10, abs=1e-10)
        assert np.allclose(g2, g, rtol=1e-9, atol=1e-10)


@DET
@given(shapes, star_polygons(), defect_params, coords, coords)
def test_defect_integrals_move_with_the_defect(shape, poly, prm, dx, dy):
    px, py, angle, r, frac, lam = prm
    ring = np.arange(len(poly))
    I, _ = _defect_integral(shape, poly, ring, (px, py), angle, r, frac, lam)
    moved = poly + np.array([dx, dy, 0.0])
    I2, _ = _defect_integral(shape, moved, ring, (px + dx, py + dy), angle, r, frac, lam)
    assert I2 == pytest.approx(I, rel=1e-7, abs=1e-7 * max(1.0, abs(_shoelace(poly))))


@DET
@given(shapes, star_polygons(), defect_params)
def test_defect_integrals_are_bounded_by_the_wetted_area(shape, poly, prm):
    # disc and stripe: 0 <= s <= 1, so 0 <= I <= area; wave: |s| <= 1, so |I| <= area
    px, py, angle, r, frac, lam = prm
    I, _ = _defect_integral(shape, poly, np.arange(len(poly)), (px, py), angle, r, frac, lam)
    A = abs(_shoelace(poly))
    tol = 1e-9 * A
    if shape == "wave":
        assert abs(I) <= A + tol
    else:
        assert -tol <= I <= A + tol


@DET
@given(star_polygons(), defect_params, st.integers(-3, 3))
def test_the_wave_repeats_with_its_wavelength(poly, prm, k):
    px, py, angle, _, _, lam = prm
    ring = np.arange(len(poly))
    phi = np.radians(angle)
    m = np.array([-np.sin(phi), np.cos(phi)])                  # across the crest lines
    I, g = wave_integral_and_grad(poly, ring, (px, py), angle, lam)
    I2, g2 = wave_integral_and_grad(poly, ring, (px + k * lam * m[0], py + k * lam * m[1]), angle, lam)
    A = abs(_shoelace(poly))
    assert I2 == pytest.approx(I, abs=1e-9 * max(A, 1.0))
    assert np.allclose(g2, g, atol=1e-8)


@FEW
@given(st.sampled_from(["stripe", "wave"]), star_polygons(n_min=6, n_max=14), defect_params)
def test_defect_gradients_match_finite_differences(shape, poly, prm):
    # the stripe's transition is integrated by Gauss quadrature along each edge, so
    # its gradient is exact only up to quadrature error: keep the transition wide
    px, py, angle, r, frac, lam = prm
    frac = max(frac, 0.3)
    ring = np.arange(len(poly))
    kw = dict(n_gauss=96) if shape == "stripe" else {}

    def f(x):
        if shape == "stripe":
            return stripe_integral_and_grad(x, ring, (px, py), angle, r, frac, **kw)[0]
        return wave_integral_and_grad(x, ring, (px, py), angle, lam)[0]
    g = (stripe_integral_and_grad(poly, ring, (px, py), angle, r, frac, **kw)[1] if shape == "stripe"
         else wave_integral_and_grad(poly, ring, (px, py), angle, lam)[1])
    fd = fd_gradient(f, poly)
    if np.abs(fd).max() < 1e-8:                                 # the defect misses the polygon
        assert np.abs(g).max() < 1e-8
    else:
        assert rel_err(g, fd) < 1e-5


@DET
@given(st.floats(0.5, 20.0, **finite), st.floats(0.01, 2.0, **finite),
       st.lists(st.floats(0.0, 40.0, **finite), min_size=2, max_size=30))
def test_the_indicator_profile_is_a_monotone_step_and_F_its_primitive(r, frac, rhos):
    rho = np.sort(np.array(rhos))
    s = s_profile(rho, r, frac)
    assert np.all((s >= 0.0) & (s <= 1.0)) and np.all(np.diff(s) <= 1e-15)
    assert s_profile(0.0, r, frac) == 1.0 and s_profile(10 * r + 10, r, frac) == 0.0
    d = np.linspace(-3 * r, 3 * r, 7)
    assert np.allclose(_stripe_F(-d, r, frac), -_stripe_F(d, r, frac))            # odd
    h = 1e-6 * r
    dF = (_stripe_F(d + h, r, frac) - _stripe_F(d - h, r, frac)) / (2 * h)
    assert np.allclose(dF, s_profile(np.abs(d), r, frac), atol=1e-5)               # F' = s


@DET
@given(st.sampled_from(["disc", "stripe", "wave"]), coords, coords, st.floats(0, 180, **finite),
       st.floats(1.0, 20.0, **finite), st.lists(coords, min_size=1, max_size=20))
def test_indicator_range(shape, cx, cy, angle, length, xs):
    d = DefectConfig(shape, center_xy=(cx, cy), radius=length, angle_deg=angle, wavelength=length)
    x = np.array(xs)
    s = indicator(d, x, x[::-1])
    lo = -1.0 if shape == "wave" else 0.0
    assert np.all((s >= lo - 1e-15) & (s <= 1.0 + 1e-15))
    assert indicator(d, cx, cy) == pytest.approx(1.0)                              # 1 on the centre (line)


# -- periodic strip ------------------------------------------------------------------------------

_STRIP = None


def _strip():
    global _STRIP
    if _STRIP is None:
        from DropletRelaxer.strip import make_strip_start_mesh
        from test_strip import strip_cfg
        _STRIP = make_strip_start_mesh(strip_cfg(strip_n_across=6).mesh)
    return _STRIP


@DET
@given(st.integers(0, 2 ** 31 - 1))
def test_periodic_dof_map(seed):
    v, t, b, p = _strip()
    rng = np.random.default_rng(seed)
    x = v + rng.normal(scale=0.5, size=v.shape)
    y = p.sync(x.copy())
    assert np.array_equal(p.sync(y.copy()), y)                               # idempotent
    assert np.all(y[p.masters, 1] == 0.0) and np.array_equal(y[p.slaves], y[p.masters] + p.shift)
    g = rng.normal(size=v.shape)
    total = g.sum(axis=0)
    f = p.fold(g.copy())
    assert np.allclose(f.sum(axis=0), total) and not f[p.slaves].any()       # folding moves, never loses
    d = p.project(rng.normal(size=v.shape))
    assert not d[p.slaves].any() and not d[p.masters, 1].any()
    assert np.array_equal(p.fold_index(p.slaves), p.masters)


@FEW
@given(st.integers(0, 2 ** 31 - 1))
def test_seam_pairs_survive_a_renumbering(seed):
    from DropletRelaxer.strip import Periodicity
    v, t, b, p = _strip()
    perm = np.random.default_rng(seed).permutation(len(v))          # new index of each old vertex
    inv = np.argsort(perm)
    q = Periodicity.from_mesh(v[inv], perm[t], perm[b], p.width)
    old = {(int(m), int(s)) for m, s in zip(p.masters, p.slaves)}
    new = {(int(inv[m]), int(inv[s])) for m, s in zip(q.masters, q.slaves)}
    assert new == old and np.all(np.diff(q.masters) > 0)                # sorted by master index


# -- configuration ----------------------------------------------------------------------------------

@st.composite
def configs(draw):
    cfg = Config()
    cfg.solver.contact_angle_deg = draw(st.floats(1.0, 179.0, **finite))
    cfg.solver.n_iterations = draw(st.integers(1, 10 ** 7))
    cfg.solver.learning_rate = draw(st.floats(1e-6, 10.0, **finite))
    cfg.mesh.geometry = draw(st.sampled_from(["droplet", "strip"]))
    cfg.obstacle.enabled = draw(st.booleans())
    cfg.obstacle.center_end = (draw(coords), 0.0, draw(st.floats(50.0, 200.0, **finite)))
    cfg.roughness.seed = draw(st.integers(0, 2 ** 31 - 1))
    cfg.mesh.target_volume = draw(st.one_of(st.just(0.0), st.floats(1.0, 1e7, **finite)))   # 0: no rescaling
    n = draw(st.integers(0, 3))
    shape = "stripe" if cfg.mesh.geometry == "strip" else None
    cfg.defects = [DefectConfig(shape or draw(st.sampled_from(["disc", "stripe"])),
                                center_xy=(draw(coords), draw(coords)), radius=draw(st.floats(0.5, 30.0, **finite)),
                                angle_deg=90.0, contact_angle_deg=draw(st.floats(1.0, 179.0, **finite)))
                   for _ in range(n)]
    return cfg


@DET
@given(configs())
def test_config_survives_dumps_and_loads(cfg):
    again, _ = loads(dumps(cfg))
    assert again == cfg
    assert loads(dumps(cfg, docs=False))[0] == cfg
