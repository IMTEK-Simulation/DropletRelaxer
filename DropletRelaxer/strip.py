"""Periodic strip geometry (MeshConfig.geometry = "strip"): a liquid ridge on
the substrate, periodic in y with period W = MeshConfig.strip_width.

The mesh covers one period cell 0 <= y <= W. It is an open surface with four
boundary pieces: the two contact lines A (x < 0) and B (x > 0) on the
substrate, and the two seams y = 0 and y = W where the cell is cut. The seam
vertices come in pairs: every vertex on y = 0 (a *master*) has a copy on
y = W (its *slave*) at master + (0, W, 0). Only the masters are degrees of
freedom (the "DOF map", `Periodicity`):

  - the energy gradient of a slave is added to its master (`fold`), because
    moving a master moves its slave with it;
  - after every change of the positions the slaves are put back to
    master + (0, W, 0) (`sync`);
  - the masters stay on the plane y = 0 (their y is not a degree of
    freedom), so the cut is a plane. This only fixes where the cell is cut,
    not the shape of the surface (like the contact line, which slides in the
    substrate plane).

The contact-line "ring" (boundary_idx) is the closed polygon B (y from 0 to W),
then A (y from W to 0), counter-clockwise seen from +z; its two closing
segments run along the seams, so the shoelace formula gives the exact wetted
area of the cell. The volume of the cell is the z-flux integral
(energy.volume_zflux_and_grad): the substrate (z = 0) and the vertical cut
planes contribute nothing to it.
"""

import numpy as np

from .energy import volume_zflux_and_grad


class Periodicity:
    """The seam pairs of a strip mesh and the period W (see module docstring).

    masters, slaves: vertex indices of equal length, slaves[k] is the copy of
    masters[k] at + (0, W, 0)."""

    def __init__(self, masters, slaves, width):
        self.masters = np.ascontiguousarray(masters, dtype=np.int64)
        self.slaves = np.ascontiguousarray(slaves, dtype=np.int64)
        if len(self.masters) != len(self.slaves) or len(np.unique(self.masters)) != len(self.masters):
            raise ValueError("seam pairs must be one-to-one")
        self.width = float(width)
        self.shift = np.array([0.0, self.width, 0.0])

    def fold(self, g):
        """In place: the gradient of each slave added to its master, slaves 0."""
        g[self.masters] += g[self.slaves]
        g[self.slaves] = 0.0
        return g

    def project(self, d):
        """In place: remove the components that are no degrees of freedom
        (the masters' y, everything of the slaves) from a search direction."""
        d[self.masters, 1] = 0.0
        d[self.slaves] = 0.0
        return d

    def sync(self, verts):
        """In place: masters on y = 0, slaves at master + (0, W, 0)."""
        verts[self.masters, 1] = 0.0
        verts[self.slaves] = verts[self.masters] + self.shift
        return verts

    def merge_seam(self, verts):
        """In place, after an operation that moved masters and slaves
        independently (tangential smoothing sees the neighbours of one side
        only): each pair is put to the mean of the two moved copies."""
        m = 0.5 * (verts[self.masters] + (verts[self.slaves] - self.shift))
        verts[self.masters] = m
        return self.sync(verts)

    def fold_index(self, idx):
        """`idx` (any shape) with every slave index replaced by its master."""
        idx = np.asarray(idx)
        n = int(max(idx.max(initial=-1), self.slaves.max(initial=-1), self.masters.max(initial=-1))) + 1
        to = np.arange(n, dtype=idx.dtype if idx.dtype.kind == "i" else np.int64)
        to[self.slaves] = self.masters
        return to[idx]

    def volume_and_grad(self, verts, tris):
        """Volume of the period cell and its gradient (not folded)."""
        return volume_zflux_and_grad(verts, tris)


def _rows(n_across, ny):
    """Parameter u in [-1, 1] of the vertices of each row k = 0..ny: even rows
    n_across + 1 points, odd rows shifted by half a column (plus both ends),
    so that the triangles are close to equilateral."""
    du = 2.0 / n_across
    even = -1.0 + du * np.arange(n_across + 1)
    odd = np.r_[-1.0, -1.0 + du * (np.arange(n_across) + 0.5), 1.0]
    even[-1] = 1.0
    return [even if k % 2 == 0 else odd for k in range(ny + 1)]


def _n_rows(n_across, width_nat):
    """Even number of rows (>= 4) for a cell of natural width `width_nat`
    (half width of the ridge = 1): row spacing close to sqrt(3)/2 columns."""
    dy = (2.0 / n_across) * np.sqrt(3.0) / 2.0
    return max(4, 2 * int(round(width_nat / dy / 2.0)))


def make_strip(n_across, ny, half_width=1.0, height=0.8):
    """Ridge on a unit cell 0 <= y <= 1 (scaled later): rows of vertices along
    y, x = half_width * u, z = height * (1 - u^2), contact lines at
    u = -1 (A) and u = +1 (B). Returns (verts, tris, boundary_idx, masters,
    slaves); the triangles are oriented with the normal pointing up/outward."""
    rows = _rows(n_across, ny)
    start = np.cumsum([0] + [len(r) for r in rows])
    pts = []
    for k, u in enumerate(rows):
        pts.append(np.column_stack([half_width * u, np.full(len(u), k / ny), height * (1.0 - u * u)]))
    verts = np.vstack(pts)

    tris = []
    for k in range(ny):
        lo, hi = rows[k], rows[k + 1]
        s_lo, s_hi = start[k], start[k + 1]
        i = j = 0
        while i < len(lo) - 1 or j < len(hi) - 1:
            if j == len(hi) - 1 or (i < len(lo) - 1 and lo[i + 1] <= hi[j + 1]):
                tris.append((s_lo + i, s_lo + i + 1, s_hi + j))
                i += 1
            else:
                tris.append((s_lo + i, s_hi + j + 1, s_hi + j))
                j += 1
    tris = np.array(tris, dtype=np.int64)

    first, last = start[:-1], start[1:] - 1                       # A and B vertex of every row
    boundary_idx = np.r_[last, first[::-1]].astype(np.int64)      # B up, A down: counter-clockwise
    masters = np.arange(start[0], start[1], dtype=np.int64)
    slaves = np.arange(start[ny], start[ny + 1], dtype=np.int64)
    return verts, tris, boundary_idx, masters, slaves


def _layout(mesh_cfg):
    """(n_rows, scale s, natural unit-cell mesh) for MeshConfig: the ridge is
    built at half width `radius` and height `start_height` on a unit cell,
    then x and z are scaled by s and y by strip_width, with s chosen so that
    the cell volume equals target_volume (s = 1 without a target)."""
    R, h, W = mesh_cfg.radius, mesh_cfg.start_height, mesh_cfg.strip_width
    target = getattr(mesh_cfg, "target_volume", 0.0) or 0.0
    # rows from the continuous estimate of s (cross-section 4/3 R h)
    s0 = np.sqrt(target / (W * 4.0 / 3.0 * R * h)) if target else 1.0
    ny = _n_rows(mesh_cfg.strip_n_across, W / s0 / R)
    mesh = make_strip(mesh_cfg.strip_n_across, ny, R, h)
    if not target:
        return ny, 1.0, mesh
    # the discrete cell volume is linear in the y stretch: V = s^2 * W * V(unit cell)
    v_unit = volume_zflux_and_grad(mesh[0], mesh[1])[0]
    return ny, float(np.sqrt(target / (W * v_unit))), mesh


def strip_scale(mesh_cfg):
    """The length factor s applied to x and z of the strip (see _layout);
    plays the role of mesh.resolve_volume_scale for the strip."""
    return _layout(mesh_cfg)[1]


def make_strip_start_mesh(mesh_cfg):
    """(verts, tris, boundary_idx, Periodicity) of the start ridge in final
    units: cell width exactly strip_width, volume target_volume (if set)."""
    _, s, (verts, tris, boundary_idx, masters, slaves) = _layout(mesh_cfg)
    verts = verts * np.array([s, mesh_cfg.strip_width, s])
    periodic = Periodicity(masters, slaves, mesh_cfg.strip_width)
    periodic.sync(verts)
    return verts, tris, boundary_idx, periodic


def wetted_half_width(verts, boundary_idx, periodic):
    """Mean half width of the wetted strip: wetted area / (2 W)."""
    b = np.asarray(boundary_idx)
    x, y = verts[b, 0], verts[b, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return float(area / (2.0 * periodic.width))
