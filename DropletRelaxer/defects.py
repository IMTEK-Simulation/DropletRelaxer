"""Chemical defects on the substrate (DefectConfig, [[defects]] tables).

The wall energy of the flat substrate is  E_wall = -gamma_lv * cos(theta_w(x, y)) * A_sl
(Young), i.e. an integral over the wetted region of the local wettability
cos(theta_w).  With a homogeneous substrate (angle theta_0, kappa_0 = cos theta_0)
this term is carried by the weight of the base triangles / the shoelace area
(see problem.py).  A defect with another contact angle theta_d
(kappa_d = cos theta_d) adds only the DIFFERENCE:

    E_d = -gamma_lv * (kappa_d - kappa_0) * Integral_{wetted region} s(x, y) dA,

with a smooth indicator s of the defect's shape (1 inside, 0 outside, a
quintic "smootherstep" (C2) across a transition zone of total width 2h =
transition_fraction * radius around its edge). Several defects add up.

The integral over the wetted region is evaluated EXACTLY for the polygon of
the contact line (no base mesh needed) as a boundary flux (divergence
theorem): with a field P whose divergence is s,

    Integral s dA = sum over contact-line edges of  Integral P . n dl

(Gauss-Legendre quadrature along each edge). Each shape supplies s and P:

  disc   (centre p, radius r)  P = S(rho)/rho^2 (x - p) with rho = |x - p| and
         S(rho) = Integral_0^rho s(r') r' dr' (closed-form polynomial)
  stripe (centre line through p with unit normal m, half width r)
         P = F(d) m with d = (x - p) . m and F(d) = Integral_0^d s(t) dt

The gradient with respect to a contact-line vertex is the exact shape
derivative of the polygon integral, Integral_edges s(x) n phi_a(x) dl, with
phi_a the linear hat function of the vertex along the adjacent edges (same
quadrature, so energy and force belong together). The term only depends on
the contact-line vertices (in-plane), not on the obstacle, so it adds no
force on it.

  wave   (crest lines through p with unit normal m, wavelength lam)
         s = cos(k d) with k = 2 pi / lam, so s runs from 1 (on the crest
         lines, angle theta_d) to -1 (half way between, angle
         arccos(2 kappa_0 - kappa_d)): a continuous up and down of the
         wettability over the whole substrate.  P = sin(k d) / k m, whose
         flux through a straight edge is closed form.

On the periodic strip the contact-line polygon is closed by two segments
along the seams (strip.py). For a stripe or a wave along y the field P points along x,
so nothing flows through them. An oblique wave whose field repeats with the
cell (config: W a whole number of periods along y) has a flux through them,
but the two segments are translates of each other by W, run in opposite
directions, and see the same field, so their fluxes (and their gradients,
after folding the slaves onto the masters) cancel. Either way the polygon
integral is the integral over the wetted part of the cell.
"""

from functools import lru_cache

import numpy as np
from numpy.polynomial import Polynomial as _P

from . import _fast


@lru_cache(maxsize=8)
def _gauss01(n):
    """Gauss-Legendre nodes and weights on [0, 1] (cached: leggauss is slow
    next to one quadrature over the contact line)."""
    xg, wg = np.polynomial.legendre.leggauss(n)
    tg, wg = 0.5 * (xg + 1.0), 0.5 * wg
    tg.flags.writeable = wg.flags.writeable = False
    return tg, wg


@lru_cache(maxsize=64)
def _profile(r, frac):
    """(rho0, h, S_poly) of the smooth disc indicator: transition from
    rho0 = r - h to r + h, h = frac * r / 2 (clamped to <= r)."""
    h = min(0.5 * frac * r, r)
    h = max(h, 1e-9 * max(r, 1e-12))
    rho0 = r - h
    u = _P([0.0, 1.0])
    q = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5      # smootherstep: q(0)=0, q(1)=1
    integrand = (1 - q) * (rho0 + 2 * h * u) * (2 * h)
    return rho0, h, rho0 ** 2 / 2 + integrand.integ()


def s_profile(rho, r, frac):
    """The smooth indicator s(rho) (1 inside, 0 outside)."""
    rho0, h, _ = _profile(r, frac)
    u = np.clip((rho - rho0) / (2 * h), 0.0, 1.0)
    return 1.0 - (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)


def _S(rho, r, frac):
    rho0, h, Sp = _profile(r, frac)
    u = np.clip((rho - rho0) / (2 * h), 0.0, 1.0)
    return np.where(rho <= rho0, 0.5 * rho ** 2, Sp(u))


def disc_integral_and_grad(verts, ring, center_xy, r, frac, n_gauss=None):
    """I = Integral over the polygon of the contact line (xy projection of
    `verts[ring]`, cyclic order) of the smooth disc indicator, and its
    gradient (n_verts x 3, only the xy components of ring vertices)."""
    if verts.dtype == np.float64 and not _fast.use_native_kernels():
        return _fast.disc_integral_fast(verts, ring, center_xy, r, frac, n_gauss)
    idx = np.asarray(ring, dtype=int)
    a = verts[idx, :2]
    b = np.roll(a, -1, axis=0)
    d = b - a
    L = np.linalg.norm(d, axis=1)
    t = d / np.maximum(L, 1e-300)[:, None]
    shoe = 0.5 * np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1])
    sg = 1.0 if shoe >= 0 else -1.0                     # ring orientation
    nrm = sg * np.column_stack([t[:, 1], -t[:, 0]])     # outward normal per edge
    _, h, _ = _profile(r, frac)
    if n_gauss is None:
        n_gauss = int(np.clip(16 * np.ceil(L.max() / (h / 1.5) / 16.0), 16, 96))  # steps of 16: no jitter
    tg, wg = _gauss01(n_gauss)                          # nodes on [0, 1]
    p = a[:, None, :] + tg[None, :, None] * d[:, None, :]          # (E, G, 2)
    rel = p - np.asarray(center_xy, dtype=float)
    rho = np.linalg.norm(rel, axis=2)
    # flux density P . n  with  P = S(rho)/rho^2 * rel
    fac = np.where(rho > 1e-12, _S(rho, r, frac) / np.maximum(rho, 1e-12) ** 2, 0.5)
    Pn = fac * np.sum(rel * nrm[:, None, :], axis=2)               # (E, G)
    w = wg[None, :] * L[:, None]
    I = float(np.sum(Pn * w))

    s = s_profile(rho, r, frac)                                    # (E, G)
    # hat functions: vertex a (start of edge) 1 - t, vertex b (end) t
    start_c = np.sum((s * (1 - tg)[None, :] * w)[:, :, None] * nrm[:, None, :], axis=1)  # (E, 2)
    end_c = np.sum((s * tg[None, :] * w)[:, :, None] * nrm[:, None, :], axis=1)
    grad = np.zeros_like(verts)
    np.add.at(grad[:, :2], idx, start_c)
    np.add.at(grad[:, :2], np.roll(idx, -1), end_c)
    return I, grad


def _stripe_F(d, r, frac):
    """F(d) = Integral_0^d s(t) dt for the stripe indicator s(|t|) with the
    disc's radial profile (half width r): F is odd, F(d) = d inside, r beyond
    the transition."""
    rho0, h, _ = _profile(r, frac)
    a = np.abs(d)
    v = np.clip((a - rho0) / (2 * h), 0.0, 1.0)
    G = np.where(a <= rho0, a, rho0 + 2 * h * (v - 2.5 * v ** 4 + 3 * v ** 5 - v ** 6))
    return np.sign(d) * G


def stripe_integral_and_grad(verts, ring, point_xy, angle_deg, r, frac, n_gauss=None):
    """Like disc_integral_and_grad for a stripe of half width r whose centre
    line passes through point_xy in the direction angle_deg (degrees from the
    x-axis): I = Integral over the contact-line polygon of the smooth stripe
    indicator, and its gradient."""
    idx = np.asarray(ring, dtype=int)
    a = verts[idx, :2]
    b = np.roll(a, -1, axis=0)
    d = b - a
    L = np.linalg.norm(d, axis=1)
    t = d / np.maximum(L, 1e-300)[:, None]
    shoe = 0.5 * np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1])
    sg = 1.0 if shoe >= 0 else -1.0                     # ring orientation
    nrm = sg * np.column_stack([t[:, 1], -t[:, 0]])     # outward normal per edge
    phi = np.radians(angle_deg)
    m = np.array([-np.sin(phi), np.cos(phi)])          # unit normal of the centre line
    _, h, _ = _profile(r, frac)
    if n_gauss is None:
        # Edges whose normal is perpendicular to m carry no flux (P . n = 0);
        # on the periodic strip these are the long seam segments of the ring,
        # which must not set the number of nodes for all edges.
        crossing = np.abs(nrm @ m) > 1e-9
        L_res = L[crossing].max() if crossing.any() else L.max()
        n_gauss = int(np.clip(16 * np.ceil(L_res / (h / 1.5) / 16.0), 16, 96))
    tg, wg = _gauss01(n_gauss)
    p = a[:, None, :] + tg[None, :, None] * d[:, None, :]          # (E, G, 2)
    dist = (p - np.asarray(point_xy, dtype=float)) @ m             # signed distance from the centre line
    w = wg[None, :] * L[:, None]
    I = float(np.sum(_stripe_F(dist, r, frac) * (nrm @ m)[:, None] * w))

    s = s_profile(np.abs(dist), r, frac)
    start_c = np.sum((s * (1 - tg)[None, :] * w)[:, :, None] * nrm[:, None, :], axis=1)
    end_c = np.sum((s * tg[None, :] * w)[:, :, None] * nrm[:, None, :], axis=1)
    grad = np.zeros_like(verts)
    np.add.at(grad[:, :2], idx, start_c)
    np.add.at(grad[:, :2], np.roll(idx, -1), end_c)
    return I, grad


def wave_integral_and_grad(verts, ring, point_xy, angle_deg, wavelength, n_gauss=None):
    """Like stripe_integral_and_grad for the wave s = cos(k d), k = 2 pi /
    wavelength, d the signed distance from the crest line through point_xy
    in the direction angle_deg. The integral is exact (closed form per edge:
    d is linear along an edge); the gradient Integral s n phi_a dl uses
    Gauss-Legendre nodes, at least 16 per wavelength of the longest edge
    that crosses the crest lines (exact to round-off for a cosine)."""
    idx = np.asarray(ring, dtype=int)
    a = verts[idx, :2]
    b = np.roll(a, -1, axis=0)
    d = b - a
    L = np.linalg.norm(d, axis=1)
    t = d / np.maximum(L, 1e-300)[:, None]
    shoe = 0.5 * np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1])
    sg = 1.0 if shoe >= 0 else -1.0                     # ring orientation
    nrm = sg * np.column_stack([t[:, 1], -t[:, 0]])     # outward normal per edge
    phi = np.radians(angle_deg)
    m = np.array([-np.sin(phi), np.cos(phi)])          # unit normal of the crest lines
    k = 2.0 * np.pi / wavelength
    p0 = np.asarray(point_xy, dtype=float)
    da, db = (a - p0) @ m, (b - p0) @ m                 # signed distances of the edge ends
    # Integral_0^1 sin(k d(t)) / k dt = sin(k dmid) sinc(k (db - da) / 2) / k  (np.sinc(x) = sin(pi x)/(pi x))
    mean_F = np.sin(0.5 * k * (da + db)) * np.sinc(0.5 * k * (db - da) / np.pi) / k
    I = float(np.sum(mean_F * (nrm @ m) * L))

    if n_gauss is None:
        crossing = np.abs(nrm @ m) > 1e-9               # edges along the crests carry no flux
        span = np.abs(db - da)[crossing].max() if crossing.any() else 0.0
        n_gauss = int(np.clip(16 * np.ceil(span / wavelength), 16, 96))
    tg, wg = _gauss01(n_gauss)
    dist = da[:, None] + tg[None, :] * (db - da)[:, None]          # (E, G)
    w = wg[None, :] * L[:, None]
    s = np.cos(k * dist)
    start_c = np.sum((s * (1 - tg)[None, :] * w)[:, :, None] * nrm[:, None, :], axis=1)
    end_c = np.sum((s * tg[None, :] * w)[:, :, None] * nrm[:, None, :], axis=1)
    grad = np.zeros_like(verts)
    np.add.at(grad[:, :2], idx, start_c)
    np.add.at(grad[:, :2], np.roll(idx, -1), end_c)
    return I, grad


def indicator(defect, x, y):
    """The indicator s of one DefectConfig at points (x, y): in [0, 1] for a
    disc or stripe, in [-1, 1] for a wave. The local wettability is
    kappa = kappa_0 + (cos(theta_d) - kappa_0) * s (summed over defects)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    cx, cy = defect.center_xy
    if defect.shape == "disc":
        return s_profile(np.hypot(x - cx, y - cy), defect.radius, defect.transition_fraction)
    phi = np.radians(defect.angle_deg)
    dist = -(x - cx) * np.sin(phi) + (y - cy) * np.cos(phi)
    if defect.shape == "stripe":
        return s_profile(np.abs(dist), defect.radius, defect.transition_fraction)
    if defect.shape == "wave":
        return np.cos(2.0 * np.pi / defect.wavelength * dist)
    raise ValueError(f"unknown defect shape {defect.shape!r}")


def defect_integral_and_grad(verts, ring, defect):
    """Integral over the contact-line polygon of the indicator of one
    DefectConfig, and its gradient."""
    if defect.shape == "disc":
        return disc_integral_and_grad(verts, ring, defect.center_xy, defect.radius, defect.transition_fraction)
    if defect.shape == "stripe":
        return stripe_integral_and_grad(verts, ring, defect.center_xy, defect.angle_deg, defect.radius,
                                        defect.transition_fraction)
    if defect.shape == "wave":
        return wave_integral_and_grad(verts, ring, defect.center_xy, defect.angle_deg, defect.wavelength)
    raise ValueError(f"unknown defect shape {defect.shape!r}")


def defects_energy_and_grad(verts, ring, defects, gamma, kappa0):
    """(E, grad) of all defects (see module docstring), or (0.0, None) when
    there is none with a contrast to the wall angle."""
    E, grad = 0.0, None
    for defect in defects:
        dk = np.cos(np.radians(defect.contact_angle_deg)) - kappa0
        if abs(dk) < 1e-12:
            continue
        I, g = defect_integral_and_grad(verts, ring, defect)
        E_d, g_d = -gamma * dk * I, -gamma * dk * g
        if grad is None:
            E, grad = E_d, g_d
        else:
            E, grad = E + E_d, grad + g_d
    return E, grad
