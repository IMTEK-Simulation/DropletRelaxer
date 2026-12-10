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

from .energy import scatter_add_rows, volume_zflux_and_grad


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
        self._edge_cache = None    # (edges array, n_verts, split) of neighbour_offsets

    @classmethod
    def from_mesh(cls, verts, tris, boundary_idx, width):
        """The seam pairs of a strip mesh, read off the mesh itself: the seam
        vertices are the ends of the open boundary edges that are no contact-
        line edges; masters lie exactly on y = 0, slaves exactly on y = W,
        and a pair has bit-identical x and z (`sync`). Sorted by master
        index (the start mesh's order), so a mesh that has not been remeshed
        gives exactly its original pairs. Used after a remesh and on restart."""
        tris = np.asarray(tris)
        e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        uniq, count = np.unique(e, axis=0, return_counts=True)
        open_edges = uniq[count == 1]
        b = np.asarray(boundary_idx)
        ring = {(int(min(p, q)), int(max(p, q))) for p, q in zip(b, np.roll(b, -1))}
        seam = np.array([ed for ed in open_edges.tolist() if tuple(ed) not in ring], dtype=np.int64).reshape(-1, 2)
        sv = np.unique(seam)
        masters = sv[verts[sv, 1] == 0.0]
        slaves = sv[verts[sv, 1] == width]
        if len(masters) + len(slaves) != len(sv):
            raise ValueError("strip mesh: a seam vertex lies neither on y = 0 nor on y = W")
        by_xz = {(float(verts[s, 0]), float(verts[s, 2])): int(s) for s in slaves}
        try:
            partner = np.array([by_xz[(float(verts[m, 0]), float(verts[m, 2]))] for m in masters], dtype=np.int64)
        except KeyError:
            raise ValueError("strip mesh: a seam vertex on y = 0 has no copy on y = W") from None
        if len(partner) != len(slaves):
            raise ValueError("strip mesh: the seams have different numbers of vertices")
        return cls(masters, partner, width)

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

    def neighbour_offsets(self, verts, edges, weights=None):
        """Per vertex: (sum over its neighbours b of w_b (v_b - v), number of
        neighbours) on the PERIODIC surface. `edges` are the mesh's undirected
        edges; each edge vector v_b - v_a is the right local offset even across
        the cell (no wrap-around in the cell), so the sums of a master and its
        slave together are the master's sums on the periodic surface. Edges
        along the y = W seam duplicate those along y = 0 and are skipped.
        `weights` (per vertex, optional) weight each neighbour. Slaves get
        their master's values."""
        cached = self._edge_cache
        if cached is not None and cached[0] is edges and cached[1] == len(verts):
            a, b, ab = cached[2]
        else:                      # once per mesh: the solver passes the same edges array every iteration
            is_slave = np.zeros(len(verts), dtype=bool)
            is_slave[self.slaves] = True
            e = edges[~(is_slave[edges[:, 0]] & is_slave[edges[:, 1]])]
            a, b = e[:, 0], e[:, 1]
            # scatter_add_rows over [a, b]: the same sums in the same order as
            # np.add.at at a, then at b (bit-identical), much faster
            ab = np.r_[a, b]
            self._edge_cache = (edges, len(verts), (a, b, ab))
        d = verts[b] - verts[a]
        wa = np.ones(len(a)) if weights is None else weights[a]
        wb = np.ones(len(a)) if weights is None else weights[b]
        off = scatter_add_rows(len(verts), ab, np.vstack([wb[:, None] * d, -wa[:, None] * d]))
        cnt = np.bincount(ab, weights=np.r_[wb, wa], minlength=len(verts))
        for arr in (off, cnt):
            arr[self.masters] += arr[self.slaves]
            arr[self.slaves] = arr[self.masters]
        return off, cnt

    def vertex_normals(self, verts, tris):
        """Area-weighted vertex normals with the fans of each seam pair joined."""
        p0, p1, p2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        vn = scatter_add_rows(len(verts), tris.T.ravel(), np.tile(fn, (3, 1)))   # = np.add.at per corner
        vn[self.masters] += vn[self.slaves]
        vn[self.slaves] = vn[self.masters]
        return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)

    def tangential_smooth_step(self, verts, tris, edges, fixed, strength, normals=None):
        """mesh.tangential_smooth_step on the periodic surface: each free
        vertex moves by `strength` times the offset to its neighbours' centroid
        with the normal part removed; seam vertices see both sides of the
        cut, and the masters stay on y = 0. `normals` (optional) replaces the
        mesh normals (e.g. by the obstacle's on vertices held on it)."""
        off, cnt = self.neighbour_offsets(verts, edges)
        off /= np.maximum(cnt, 1.0)[:, None]
        vn = self.vertex_normals(verts, tris) if normals is None else normals
        off -= np.sum(off * vn, axis=1, keepdims=True) * vn
        off[fixed] = 0.0
        self.project(off)
        out = verts + strength * off
        return self.sync(out)

    def seam_edge_mask(self, edges):
        """True for edges that run along a seam (both ends masters, or both
        slaves): they close the pieces of a boundary within the cell but are
        no contact line."""
        m = np.zeros(int(max(edges.max(initial=-1), self.slaves.max(initial=-1), self.masters.max(initial=-1))) + 1,
                     dtype=bool)
        s = m.copy()
        m[self.masters] = True
        s[self.slaves] = True
        return (m[edges[:, 0]] & m[edges[:, 1]]) | (s[edges[:, 0]] & s[edges[:, 1]])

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


def make_strip(n_across, ny, half_width=1.0, height=0.8, symmetric=False):
    """Ridge on a unit cell 0 <= y <= 1 (scaled later): rows of vertices along
    y, x = half_width * u, z = height * (1 - u^2), contact lines at
    u = -1 (A) and u = +1 (B). Returns (verts, tris, boundary_idx, masters,
    slaves); the triangles are oriented with the normal pointing up/outward.

    The vertices are mirror symmetric about u = 0; neighbouring rows are
    zipped into triangles from left to right. Where the next points of both
    rows coincide (only at u = +1) the zip must pick one of two diagonals:
    `symmetric` = False always advances the lower row, which makes the mesh
    handed (the right end of every other row pair is not the mirror image
    of its left end, MeshConfig.strip_symmetric); True advances the row
    whose current point lies further left, the mirror image of the left end,
    so the triangulation is mirror symmetric about u = 0."""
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
            if symmetric and i < len(lo) - 1 and j < len(hi) - 1 and lo[i + 1] == hi[j + 1]:
                advance_lo = lo[i] < hi[j]
            else:
                advance_lo = j == len(hi) - 1 or (i < len(lo) - 1 and lo[i + 1] <= hi[j + 1])
            if advance_lo:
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
    mesh = make_strip(mesh_cfg.strip_n_across, ny, R, h, symmetric=getattr(mesh_cfg, "strip_symmetric", False))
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
    fine = getattr(mesh_cfg, "strip_line_len", 0.0)
    if fine > 0:
        volume = volume_zflux_and_grad(verts, tris)[0]
        verts, tris, boundary_idx, periodic = refine_at_contact_lines(
            verts, tris, boundary_idx, periodic, fine, mesh_cfg.strip_line_band)
        verts = onto_start_profile(verts, tris, boundary_idx, s * mesh_cfg.radius, s * mesh_cfg.start_height, volume)
    return verts, tris, boundary_idx, periodic


def onto_start_profile(verts, tris, boundary_idx, half_width, height, volume):
    """Copy of `verts` with every vertex lifted onto the start profile
    z = height * (1 - (x / half_width)^2), then z scaled so that the cell
    volume is `volume` again. Bisection puts the new vertices on the edge
    midpoints, i.e. on the flat coarse triangles: without this the refined
    zone starts piecewise flat (zero curvature, a kink at every coarse
    edge), which the first relaxation has to smooth out first. The vertices
    of the coarse mesh are on the profile already; seam pairs share x and z
    and stay pairs; the contact lines (x = +-half_width) stay on z = 0."""
    v = verts.copy()
    v[:, 2] = height * (1.0 - (v[:, 0] / half_width) ** 2)
    v[boundary_idx, 2] = 0.0                                   # exactly, not up to rounding
    v[:, 2] *= volume / volume_zflux_and_grad(v, tris)[0]    # the z-flux volume is linear in z
    return v


def refine_at_contact_lines(verts, tris, boundary_idx, periodic, fine_len, band):
    """Refine a strip mesh towards its two contact lines (MeshConfig.
    strip_line_len): edge length fine_len within `band` of each line
    (distance in x and z from the straight line at its mean x), and 2, 4, ...
    times fine_len, each step 4 of its edge lengths further out, up to the
    edge length of the mesh. Longest-edge bisection (strip_remesh.refine):
    conforming, seam splits paired, volume unchanged (midpoints of straight
    edges). The B line is refined first, then A; the result is not exactly
    mirror symmetric. Returns (verts, tris, boundary_idx, Periodicity)."""
    from .strip_remesh import refine
    b = np.asarray(boundary_idx)
    ring_len = np.linalg.norm(verts[b] - verts[np.roll(b, -1)], axis=1)
    coarse = float(np.median(ring_len))
    levels = []
    h = float(fine_len)
    while h < 0.75 * coarse:
        levels.append(h)
        h *= 2.0
    huge = 1e30
    for h in reversed(levels):                     # coarse to fine: each step grades the next
        radius = band + (4.0 * h if h > fine_len else 0.0)
        for side in (1.0, -1.0):                   # B (x > 0), then A
            x = verts[boundary_idx, 0]
            x_line = float(np.mean(x[np.sign(x) == side]))
            verts, tris, boundary_idx, periodic = refine(
                verts, tris, boundary_idx, periodic, huge, (x_line, 0.0, 0.0), radius, h,
                max_new_vertices=10_000_000)
    return verts, tris, boundary_idx, periodic


def wetted_half_width(verts, boundary_idx, periodic):
    """Mean half width of the wetted strip: wetted area / (2 W)."""
    b = np.asarray(boundary_idx)
    x, y = verts[b, 0], verts[b, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return float(area / (2.0 * periodic.width))
