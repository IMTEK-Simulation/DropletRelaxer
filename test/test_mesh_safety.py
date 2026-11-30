"""Safety branches of the mesh operations that only fire on bad geometry:
edge collapse refusing non-manifold or flipping collapses
(mesh.collapse_short_edges), and the wetted-patch boundary loop refusing
anything but one clean, unambiguous loop (wetting.wetted_boundary_loop).
Both kernel backends."""
from collections import Counter

import numpy as np
import pytest

from DropletRelaxer.mesh import collapse_short_edges, make_disk_cone, make_hemisphere, mean_edge_length
from DropletRelaxer.wetting import wetted_boundary_loop


# -- edge collapse -------------------------------------------------------------------


def _distorted_cone(rng, n_rings=7, jitter=0.15):
    """Disk cone (a height field: every normal points up) with the interior
    vertices shifted sideways by up to `jitter` edge lengths, so that many
    naive midpoint collapses would fold triangles over."""
    v, t, b = make_disk_cone(n_rings, 1.0, 0.8)
    h = mean_edge_length(v, t)
    inner = np.setdiff1d(np.arange(len(v)), b)
    v = v.copy()
    v[inner, :2] += jitter * h * rng.uniform(-1.0, 1.0, (len(inner), 2))
    return v, t, b, h


def _normals(v, t):
    return np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])


def _check_valid_disk(v, t, b):
    # orientable 2-manifold with boundary: every directed edge at most once,
    # every undirected edge in one (boundary) or two (interior) triangles
    directed = Counter(map(tuple, np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).tolist()))
    assert max(directed.values()) == 1
    undirected = Counter(tuple(sorted(e)) for e in directed)
    assert set(undirected.values()) <= {1, 2}
    ring_edges = {tuple(sorted(e)) for e in zip(b, np.roll(b, -1))}
    assert {e for e, k in undirected.items() if k == 1} == ring_edges
    # a disk: Euler characteristic 1; no degenerate or flipped triangles
    assert len(np.unique(t)) - len(undirected) + len(t) == 1
    assert (t[:, 0] != t[:, 1]).all() and (t[:, 1] != t[:, 2]).all() and (t[:, 0] != t[:, 2]).all()
    assert (_normals(v, t)[:, 2] > 0).all()


def test_aggressive_collapse_never_breaks_or_folds_the_mesh(backend, rng):
    v, t, b, h = _distorted_cone(rng)
    assert (_normals(v, t)[:, 2] > 0).all()
    v2, t2, b2 = v, t, b
    for _ in range(4):                       # repeated passes: frozen vertices get their turn
        v2, t2, b2 = collapse_short_edges(v2, t2, b2, min_len=2.0 * h)
        _check_valid_disk(v2, t2, b2)
    assert len(t2) < 0.7 * len(t)            # it did collapse a lot (ring edges are never collapsed) ...
    assert np.array_equal(v2[b2], v[b])      # ... and never touched the contact line


def _planar(points, tris, ring):
    v = np.column_stack([np.asarray(points, dtype=float), np.zeros(len(points))])
    t = np.asarray(tris, dtype=np.int64)
    assert (_normals(v, t)[:, 2] > 0).all()          # a valid, counter-clockwise start mesh
    return v, t, np.asarray(ring, dtype=np.int64)


def _fold_fan(u_x):
    """Polygon with the two interior vertices a = 0, b = 1 (edge a-b of length
    0.1, the only collapse candidate: every other edge touches the ring). The
    triangle (a, u, w) is a sliver whose edge u-w crosses the x axis at about
    `u_x`: if that is left of the midpoint of a-b (x = 0.05), moving a there
    turns the sliver over."""
    a, b, z, r1, r2, u, w, r3, r4 = range(9)
    pts = [(0.0, 0.0), (0.1, 0.0), (0.05, -0.6), (0.8, -0.5), (0.8, 0.6), (u_x, 0.4), (u_x - 0.01, 1.2),
           (-0.8, 0.6), (-0.8, -0.5)]
    tris = [(b, z, r1), (b, r1, r2), (b, r2, u), (a, b, u), (b, a, z),
            (a, u, w), (a, w, r3), (a, r3, r4), (a, r4, z)]
    return _planar(pts, tris, [z, r1, r2, u, w, r3, r4])


def test_collapse_refuses_to_fold_a_triangle(backend):
    v, t, b = _fold_fan(u_x=0.03)
    v2, t2, b2 = collapse_short_edges(v, t, b, min_len=0.2)
    assert np.array_equal(t2, t) and np.array_equal(v2, v)   # refused: nothing changed


def test_collapse_without_fold_goes_through(backend):
    v, t, b = _fold_fan(u_x=0.08)
    v2, t2, b2 = collapse_short_edges(v, t, b, min_len=0.2)
    assert len(t2) == len(t) - 2 and len(v2) == len(v) - 1
    _check_valid_disk(v2, t2, b2)


def _pinched_triangle():
    """Interior triangle cycle a-b-c around a vertex d (faces abd, bcd, cad),
    inside an outer ring p0, p1, p2. a and b have the common neighbour c
    besides the apexes d and p1 of their edge, so collapsing a-b would glue
    the surface into a non-manifold shape (link condition)."""
    ang = np.radians([90.0, 210.0, 330.0])
    a, b, c = (np.column_stack([np.cos(ang), np.sin(ang)]))
    p = 3.0 * np.column_stack([np.cos(ang - np.radians(60.0)), np.sin(ang - np.radians(60.0))])
    d = (0.0, 0.0)
    # indices: a=0, b=1, c=2, d=3, p0=4 (30 deg), p1=5 (150 deg), p2=6 (270 deg)
    pts = [a, b, c, d, p[0], p[1], p[2]]
    tris = [(3, 0, 1), (3, 1, 2), (3, 2, 0), (0, 5, 1), (1, 6, 2), (2, 4, 0), (0, 4, 5), (1, 5, 6), (2, 6, 4)]
    return _planar(pts, tris, [4, 5, 6])


def test_collapse_respects_the_link_condition(backend):
    v, t, b = _pinched_triangle()
    # Protect the centre d so that only a-b, b-c, c-a are candidates: all three fail the link condition.
    v2, t2, _ = collapse_short_edges(v, t, b, min_len=2.0, protect_center=v[3], protect_radius=0.5)
    assert np.array_equal(t2, t) and np.array_equal(v2, v)
    # Without the protection the edges to d (shorter, link condition fine) do collapse.
    v3, t3, b3 = collapse_short_edges(v, t, b, min_len=2.0)
    assert len(t3) == len(t) - 2
    _check_valid_disk(v3, t3, b3)


# -- wetted-patch boundary loop -------------------------------------------------------


def _disk(n_rings=4):
    """Flat disk mesh (z = 0) and a sphere centre below it, so that every loop
    has a well-defined outside."""
    v, t, b = make_disk_cone(n_rings, 1.0, 0.0)
    return v, t, b, np.array([0.0, 0.0, -1.0])


def _ring_of(v, k, n_rings=4):
    """Vertex indices of concentric ring k (k = 0: centre) of make_disk_cone."""
    r = np.hypot(v[:, 0], v[:, 1])
    return np.nonzero(np.isclose(r, k / n_rings, atol=1e-9))[0]


def test_loop_of_a_central_patch(backend):
    v, t, b, c = _disk()
    wet = np.zeros(len(v), dtype=bool)
    wet[np.concatenate([_ring_of(v, k) for k in range(3)])] = True
    loop = wetted_boundary_loop(wet, t, v, c)
    assert loop is not None and set(loop.tolist()) == set(_ring_of(v, 2).tolist())
    # counter-clockwise seen from outside the sphere (from above here)
    p = v[loop, :2]
    assert 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) > 0


def test_no_loop_without_a_wetted_triangle(backend):
    v, t, b, c = _disk()
    wet = np.zeros(len(v), dtype=bool)
    wet[_ring_of(v, 2)[::2]] = True                  # scattered vertices: no triangle fully wetted
    assert wetted_boundary_loop(wet, t, v, c) is None


def test_no_loop_for_an_annulus(backend):
    # two boundary loops (inner and outer edge of the annulus)
    v, t, b, c = _disk()
    wet = np.zeros(len(v), dtype=bool)
    wet[np.concatenate([_ring_of(v, 1), _ring_of(v, 2), _ring_of(v, 3)])] = True
    assert wetted_boundary_loop(wet, t, v, c) is None


def test_no_loop_for_a_pinch_point(backend):
    # two wetted triangles that only share the centre vertex: the boundary
    # passes the centre twice
    v, t, b, c = _disk()
    fan = t[(t == 0).any(axis=1)]
    first, opposite = fan[0], fan[len(fan) // 2]
    assert len(set(first) & set(opposite)) == 1
    wet = np.zeros(len(v), dtype=bool)
    wet[np.concatenate([first, opposite])] = True
    assert ((wet[t].all(axis=1)).sum()) == 2
    assert wetted_boundary_loop(wet, t, v, c) is None


@pytest.mark.parametrize("theta_deg, has_loop", [(60.0, True), (85.0, False), (90.0, False), (95.0, False),
                                                 (120.0, True)])
def test_loop_near_the_sphere_equator_is_dropped(backend, theta_deg, has_loop):
    # Documents a deliberate limitation (wetting._orient_wetted_loop): a loop
    # whose mean direction from the centre almost vanishes -- a patch edge near
    # the sphere's equator, |cos(theta)| < 0.2 -- has no well-defined inside, so
    # no loop is returned and the wetting energy is skipped for that iteration.
    n_phi, n_theta = 24, 12
    th = np.radians(theta_deg) * np.arange(n_theta + 1) / n_theta
    pts = [(0.0, 0.0, 1.0)] + [(np.sin(x) * np.cos(p), np.sin(x) * np.sin(p), np.cos(x))
                               for x in th[1:] for p in 2 * np.pi * np.arange(n_phi) / n_phi]
    v = np.array(pts)
    _, t, _ = make_hemisphere(n_theta, n_phi, 1.0)           # same connectivity
    wet = np.ones(len(v), dtype=bool)                       # the whole cap is wetted
    loop = wetted_boundary_loop(wet, t, v, np.zeros(3))
    assert (loop is not None) == has_loop
