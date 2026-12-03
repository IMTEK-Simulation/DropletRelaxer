"""Remeshing of the periodic strip (MeshConfig.geometry = "strip").

The droplet's remeshing (mesh.py: Rivara refinement, edge collapse,
tangential smoothing) works on the period cell unchanged, with three
additions that keep the cell periodic:

  - Seam edges are boundary edges of the cell mesh, so Rivara may bisect an
    edge on one seam (y = 0 or y = W) without its twin on the other. After
    the refinement every seam vertex without a partner gets one: its twin
    edge on the other seam is bisected at the same point (`pair_seams`).
    All seam vertices between two old pairs lie on the straight old edge,
    so they are matched by their position along it.
  - Collapses never touch a seam vertex (like the contact line): the seams
    only ever gain vertices, in pairs.
  - Smoothing uses the periodic neighbourhoods (strip.Periodicity), so the
    seam vertices see both sides of the cut.

The fine zone around the obstacle is the distance from the cylinder's axis
(x and z), not from a point. After every remesh the seam pairs are read off
the mesh (strip.Periodicity.from_mesh), the same way as on a restart.
"""

import numpy as np

from .mesh import collapse_short_edges, refine_rivara
from .strip import Periodicity
from .wetting import unique_edges

_XZ = np.array([1.0, 0.0, 1.0])


def _axis_distance(points, center):
    return np.linalg.norm((np.asarray(points) - np.asarray(center, dtype=float)) * _XZ, axis=-1)


def long_edges_near_axis(verts, tris, center, radius, max_len):
    """Like mesh.long_edges_near, the zone measured from the cylinder axis."""
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    a, b = verts[e[:, 0]], verts[e[:, 1]]
    near = _axis_distance(0.5 * (a + b), center) < radius
    return bool(np.any(np.linalg.norm(a - b, axis=1)[near] > max_len))


def short_edges_near_axis(verts, tris, center, radius, min_len, keep=None):
    """Like mesh.short_edges_near, the zone measured from the cylinder axis.
    `keep` (bool per vertex, optional): vertices `collapse` never removes
    (contact lines, seams); edges between two of them are ignored, since
    a collapse could not remove them anyway and the trigger would fire for
    nothing again and again."""
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    if keep is not None:
        e = e[~(keep[e[:, 0]] & keep[e[:, 1]])]
    a, b = verts[e[:, 0]], verts[e[:, 1]]
    near = _axis_distance(0.5 * (a + b), center) < radius
    return bool(np.any(np.linalg.norm(a - b, axis=1)[near] < min_len))


def _seam_chain(tris, on_side, start):
    """The seam vertices of one side in order along the seam, from `start`
    (open edges with both ends on that side form one path)."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    uniq, count = np.unique(e, axis=0, return_counts=True)
    edges = uniq[(count == 1) & on_side[uniq[:, 0]] & on_side[uniq[:, 1]]]
    nbr = {}
    for a, b in edges.tolist():
        nbr.setdefault(a, []).append(b)
        nbr.setdefault(b, []).append(a)
    chain, prev = [int(start)], None
    while True:
        nxt = [v for v in nbr.get(chain[-1], []) if v != prev]
        if not nxt:
            return chain
        prev = chain[-1]
        chain.append(nxt[0])


def _split_edge(tris, u, v, w):
    """Replace the triangle with edge (u, v) by two triangles through the new
    vertex w on that edge (orientation kept)."""
    hit = np.flatnonzero(np.isin(tris, (u, v)).sum(axis=1) == 2)
    if len(hit) != 1:
        raise ValueError(f"strip remesh: seam edge ({u}, {v}) is not a boundary edge")
    t = [int(x) for x in tris[hit[0]]]
    k = next(k for k in range(3) if {t[k], t[(k + 1) % 3]} == {u, v})
    v0, v1, v2 = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
    tris[hit[0]] = (v0, w, v2)
    return np.vstack([tris, [(w, v1, v2)]])


def pair_seams(verts, tris, old):
    """After a refinement of a strip mesh whose seams were paired by `old`
    (strip.Periodicity, old vertex indices unchanged): give every new seam
    vertex a partner on the other seam by bisecting the twin edge there.
    Returns (verts, tris); the slaves are synced to their masters."""
    verts, tris = np.array(verts, dtype=float), np.array(tris, dtype=np.int64)
    W, shift = old.width, old.shift
    partner = dict(zip(old.masters.tolist(), old.slaves.tolist()))
    on0, onW = verts[:, 1] == 0.0, verts[:, 1] == W
    start = int(old.masters[0])
    chain0 = _seam_chain(tris, on0, start)
    chainW = _seam_chain(tris, onW, partner[start])
    old_m = [v for v in chain0 if v in partner]
    if [partner[v] for v in old_m] != [v for v in chainW if v in set(old.slaves.tolist())]:
        raise ValueError("strip remesh: the seams are no longer in the same order")
    pos0 = {v: k for k, v in enumerate(chain0)}
    posW = {v: k for k, v in enumerate(chainW)}
    new_pts = []
    for a, b in zip(old_m[:-1], old_m[1:]):
        seg0 = chain0[pos0[a]:pos0[b] + 1]
        segW = chainW[posW[partner[a]]:posW[partner[b]] + 1]
        d = (verts[b] - verts[a]) * _XZ
        dd = float(d @ d)

        def t_of(v, origin):
            return float(((verts[v] - verts[origin]) * _XZ) @ d) / dd

        keys0 = {(float(verts[v, 0]), float(verts[v, 2])): v for v in seg0[1:-1]}
        keysW = {(float(verts[v, 0]), float(verts[v, 2])): v for v in segW[1:-1]}
        for key, v in keys0.items():
            if key not in keysW:
                new_pts.append((segW, t_of(v, a), verts[v] + shift, partner[a]))
        for key, v in keysW.items():
            if key not in keys0:
                new_pts.append((seg0, t_of(v, partner[a]), verts[v] - shift, a))
    verts = list(verts)
    for seg, t, p, origin in new_pts:
        # the neighbours on that side between which the point lies (the
        # segment list grows as points are inserted)
        d = (verts[seg[-1]] - verts[origin]) * _XZ
        ts = [float(((verts[v] - verts[origin]) * _XZ) @ d) / float(d @ d) for v in seg]
        k = int(np.searchsorted(ts, t))
        u, v = seg[k - 1], seg[k]
        w = len(verts)
        verts.append(np.array(p, dtype=float))
        tris = _split_edge(tris, u, v, w)
        seg.insert(k, w)
    verts = np.array(verts)
    return verts, tris


def refine(verts, tris, boundary_idx, periodic, max_len, center, fine_radius, fine_len, obstacle_radius=None):
    """Local (Rivara) refinement of a strip mesh: target `max_len`, and
    `fine_len` within `fine_radius` of the cylinder axis through `center`
    (None: no fine zone). New vertices that end up inside the cylinder
    (midpoints of chords of the wetted patch) are put onto its surface.
    Returns (verts, tris, boundary_idx, Periodicity)."""
    n_old = len(verts)
    verts, tris, boundary_idx = refine_rivara(
        verts, tris, boundary_idx, max_len, fine_center=center, fine_radius=fine_radius,
        fine_len=fine_len, fine_axis_y=True)
    verts, tris = pair_seams(verts, tris, periodic)
    if center is not None and obstacle_radius is not None:
        c = np.asarray(center, dtype=float)
        off = (verts[n_old:] - c) * _XZ
        r = np.linalg.norm(off, axis=1)
        inside = (r < obstacle_radius) & (r > 0)
        idx = n_old + np.flatnonzero(inside)
        verts[idx] += off[inside] * (obstacle_radius / r[inside] - 1.0)[:, None]
    new = Periodicity.from_mesh(verts, tris, boundary_idx, periodic.width)
    new.sync(verts)
    return verts, tris, boundary_idx, new


def collapse(verts, tris, boundary_idx, periodic, min_len, center=None, zone_radius=0.0, zone_min_len=None):
    """mesh.collapse_short_edges on a strip mesh: edges shorter than
    `min_len` outside the zone within `zone_radius` of the cylinder axis
    through `center`, and shorter than `zone_min_len` inside it (None: the
    zone is left alone). The contact lines and both seams are never touched.
    Returns (verts, tris, boundary_idx, Periodicity)."""
    ring = np.asarray(boundary_idx, dtype=np.int64)
    n_ring = len(ring)
    seam = np.r_[periodic.masters, periodic.slaves]
    if center is None:
        zone = np.zeros(len(verts), dtype=bool)
    else:
        zone = _axis_distance(verts, center) < zone_radius
    passes = []
    if min_len > 0:
        passes.append((min_len, zone))
    if center is not None and zone_min_len is not None:
        passes.append((zone_min_len, ~zone))
    for length, frozen in passes:
        keep = np.r_[ring, seam, np.flatnonzero(frozen)].astype(np.int64)
        verts, tris, keep = collapse_short_edges(verts, tris, keep, length)
        ring, seam = keep[:n_ring], keep[n_ring:n_ring + len(seam)]
        zone = np.zeros(len(verts), dtype=bool) if center is None else _axis_distance(verts, center) < zone_radius
    new = Periodicity.from_mesh(verts, tris, ring, periodic.width)
    return verts, tris, ring, new


def smooth(verts, tris, boundary_idx, periodic, strength=0.3):
    """One pass of tangential smoothing on the periodic surface (the
    contact lines stay)."""
    fixed = np.zeros(len(verts), dtype=bool)
    fixed[np.asarray(boundary_idx, dtype=np.int64)] = True
    return periodic.tangential_smooth_step(np.array(verts, dtype=float), tris, unique_edges(tris), fixed, strength)
