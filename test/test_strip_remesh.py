"""Remeshing of the periodic strip (strip_remesh.py): seam pairs read off the
mesh, paired seam splits, collapses that keep the seams, and driver runs
with remeshes (restart included)."""
import numpy as np
import pytest

from DropletRelaxer import _fast
from DropletRelaxer import strip_remesh
from DropletRelaxer.energy import area_and_grad, volume_zflux_and_grad
from DropletRelaxer.strip import Periodicity, make_strip_start_mesh
from test_strip import strip_cfg, wobbly


def start(**mesh):
    cfg = strip_cfg(**mesh)
    return make_strip_start_mesh(cfg.mesh)


def assert_periodic_mesh(verts, tris, boundary_idx, p):
    """Slaves exactly at master + (0, W, 0); with the seams glued (slave ->
    master) every edge lies in two triangles except the contact lines."""
    assert np.all(verts[p.masters, 1] == 0.0)
    assert np.array_equal(verts[p.slaves], verts[p.masters] + p.shift)
    glued = p.fold_index(tris)
    e = np.sort(np.concatenate([glued[:, [0, 1]], glued[:, [1, 2]], glued[:, [2, 0]]]), axis=1)
    uniq, count = np.unique(e, axis=0, return_counts=True)
    assert count.max() == 2
    b = p.fold_index(np.asarray(boundary_idx))
    ring = {tuple(sorted(x)) for x in zip(b.tolist(), np.roll(b, -1).tolist()) if x[0] != x[1]}
    assert {tuple(x) for x in uniq[count == 1].tolist()} <= ring
    # glued, both seam-closing segments of the ring become the same pair (A_0, B_0), which is no edge
    assert len(uniq[count == 1]) == len(ring) - 1
    assert np.all(verts[boundary_idx, 2] == 0.0)


def test_seam_pairs_are_read_off_the_mesh():
    v, t, b, p = start()
    q = Periodicity.from_mesh(v, t, b, p.width)
    assert np.array_equal(q.masters, p.masters) and np.array_equal(q.slaves, p.slaves)
    v2 = v.copy()
    v2[p.slaves[3], 0] += 1e-12
    with pytest.raises(ValueError, match="no copy"):
        Periodicity.from_mesh(v2, t, b, p.width)


def test_a_split_on_one_seam_is_mirrored_on_the_other():
    v, t, b, p = start()
    m0, m1 = p.slaves[2], p.slaves[3]             # split on y = W: the new master gets the highest index
    w = len(v)
    v = np.vstack([v, 0.5 * (v[m0] + v[m1])])
    t = strip_remesh._split_edge(t.copy(), m0, m1, w)      # one seam only
    with pytest.raises(ValueError):
        Periodicity.from_mesh(v, t, b, p.width)
    V0 = volume_zflux_and_grad(v, t)[0]
    v2, t2 = strip_remesh.pair_seams(v, t, p)
    q = Periodicity.from_mesh(v2, t2, b, p.width)
    # the new master has a higher index than every slave: the index helpers must cope
    assert q.masters.max() > q.slaves.max()
    seam = np.array([[q.masters[0], q.masters[1]], [q.slaves[0], q.slaves[1]], [q.masters[0], q.slaves[1]]])
    assert q.seam_edge_mask(seam).tolist() == [True, True, False]
    assert np.array_equal(q.fold_index(q.slaves), q.masters)
    assert len(q.masters) == len(p.masters) + 1 and len(v2) == len(v) + 1
    assert_periodic_mesh(v2, t2, b, q)
    assert volume_zflux_and_grad(v2, t2)[0] == pytest.approx(V0, rel=1e-13)


def test_refinement_keeps_the_strip_periodic_and_the_shape():
    v, t, b, p = start()
    v = wobbly(v, p)
    v[b, 2] = 0.0                                   # the contact lines on the substrate
    A0, V0 = area_and_grad(v, t)[0], volume_zflux_and_grad(v, t)[0]
    L = np.linalg.norm(v[t[:, 1]] - v[t[:, 0]], axis=1).mean()
    hw = np.abs(v[:, 0]).max()
    c = (0.3 * hw, 0.0, 0.2 * hw)
    # a fine zone around an axis off the middle: an uneven refinement
    v2, t2, b2, q = strip_remesh.refine(v, t, b, p, 1.5 * L, c, 0.8 * hw, 0.4 * L)
    assert len(t2) > 2 * len(t) and len(q.masters) > len(p.masters) and len(b2) > len(b)
    assert_periodic_mesh(v2, t2, b2, q)
    assert area_and_grad(v2, t2)[0] == pytest.approx(A0, rel=1e-12)
    assert volume_zflux_and_grad(v2, t2)[0] == pytest.approx(V0, rel=1e-12)
    # collapse back: the contact lines stay as they are, the seams lose pairs (both sides together)
    v3, t3, b3, r = strip_remesh.collapse(v2, t2, b2, q, 0.9 * L)
    assert len(t3) < len(t2)
    assert_periodic_mesh(v3, t3, b3, r)
    assert len(r.masters) < len(q.masters) and np.array_equal(v3[b3], v2[b2])
    # inside the zone only below zone_min_len
    v4, t4, b4, r4 = strip_remesh.collapse(v2, t2, b2, q, 0.9 * L, center=c, zone_radius=0.8 * hw)
    assert len(t3) < len(t4) < len(t2)
    s = strip_remesh.smooth(v3, t3, b3, r)
    assert_periodic_mesh(s, t3, b3, r)
    assert np.array_equal(s[b3], v3[b3])


def test_new_vertices_inside_the_cylinder_are_put_onto_it():
    v, t, b, p = start()
    hw, top = np.abs(v[:, 0]).max(), v[:, 2].max()
    c, R = np.array([0.0, 0.0, top + 0.4 * hw]), 0.6 * hw          # cuts through the top of the ridge
    L = np.linalg.norm(v[t[:, 1]] - v[t[:, 0]], axis=1).mean()
    v2, t2, b2, q = strip_remesh.refine(v, t, b, p, 0.5 * L, c, 2.0 * hw, 0.5 * L, obstacle_radius=R)
    r = np.linalg.norm((v2 - c)[:, [0, 2]], axis=1)
    new = np.arange(len(v), len(v2))
    assert np.all(r[new] >= R * (1 - 1e-12))
    assert_periodic_mesh(v2, t2, b2, q)


def test_driver_remeshes_the_strip_under_the_dragged_cylinder_and_restarts(tmp_path):
    from DropletRelaxer.driver import Driver
    from DropletRelaxer.io.reader import RunFile
    from DropletRelaxer.io.writer import H5Writer
    from test_driver import Recorder
    from test_io import Kill
    from test_strip_cylinder import _strip_cfg

    cfg = _strip_cfg(center_end=(6.0, 0.0, 40.0))
    cfg.mesh.strip_n_across = 12
    cfg.mesh.remesh_enabled = True
    cfg.mesh.remesh_check_every = 50
    cfg.solver.n_iterations = 900
    cfg.output.every = 100
    cfg.output.checkpoint_every = 25          # remesh checks (every 50) end a relax() before a checkpoint there
    rec = Recorder()
    full = Driver(cfg, sinks=[rec]).run()
    assert rec.status.reason == "finished" and full["remeshes"] >= 1
    remeshes = [e for e in rec.events if e.kind == "remesh"]
    assert remeshes and all(e.data["n_verts_after"] != e.data["n_verts_before"] for e in remeshes)
    f = rec.frames[-1]
    p = Periodicity.from_mesh(f.verts, f.tris, f.boundary_idx, 100.0)
    assert_periodic_mesh(f.verts, f.tris, f.boundary_idx, p)
    assert f.wetted_loop is not None and np.all(np.isfinite(f.verts))

    path = str(tmp_path / "rem.vtkhdf")
    writer = H5Writer(path)
    with pytest.raises(KeyboardInterrupt):
        Driver(cfg, sinks=[writer, Kill(750)]).run()
    writer.f.close()
    with RunFile(path) as rf:
        ck = rf.checkpoint()
        cfg_file, _ = rf.config()
    assert len(ck["verts"]) != len(rec.frames[0].verts)          # the checkpoint mesh is a remeshed one
    res = Driver(cfg_file, sinks=[H5Writer(path, append=True)], restart=ck).run()
    assert np.array_equal(res["verts"], full["verts"]) and res["energy"] == full["energy"]


def test_a_remesh_after_the_last_iteration_leaves_the_final_frame_intact():
    """The iteration limit falls on a remesh: the final frame still shows the
    mesh before it and must be evaluated with that mesh's seam pairs."""
    from DropletRelaxer.driver import Driver
    from DropletRelaxer.energy import mean_curvature
    from test_driver import Recorder
    from test_strip_cylinder import _strip_cfg

    class CkRecorder(Recorder):
        def checkpoint(self, state):
            self.last_checkpoint = state

    def run(n, restart=None):
        cfg = _strip_cfg(center_end=(6.0, 0.0, 40.0))
        cfg.quasi.enabled, cfg.quasi.step = True, 3.0       # frames only at converged steps, not at remeshes
        cfg.mesh.strip_n_across, cfg.mesh.remesh_enabled, cfg.mesh.remesh_check_every = 12, True, 50
        cfg.solver.n_iterations = n
        rec = CkRecorder()
        return Driver(cfg, sinks=[rec], restart=restart).run(), rec

    def pairs(verts, tris, boundary_idx):
        return Periodicity.from_mesh(verts, tris, boundary_idx, 100.0)

    full, rec = run(400)
    ends = [e.iteration for e in rec.events if e.kind == "remesh" and 50 < e.iteration < 400][:2]
    assert ends
    changed = 0
    for n in ends:
        res, rec = run(n)
        f, ck = rec.frames[-1], rec.last_checkpoint
        assert rec.status.reason == "finished" and f.iteration == n
        old, new = pairs(f.verts, f.tris, f.boundary_idx), pairs(ck["verts"], ck["tris"], ck["boundary_idx"])
        changed += not np.array_equal(old.slaves, new.slaves)     # the restart point is the new mesh
        assert np.array_equal(f.curvature, mean_curvature(f.verts, f.tris, f.boundary_idx, old), equal_nan=True)
        cont, _ = run(400, restart=ck)
        assert np.array_equal(cont["verts"], full["verts"]) and cont["energy"] == full["energy"]
    assert changed


def test_seam_collapse_merges_pairs_and_pulls_in_near_vertices():
    v, t, b, p = start()
    L = np.linalg.norm(v[t[:, 1]] - v[t[:, 0]], axis=1).mean()
    v2, t2, b2, q = strip_remesh.refine(v, t, b, p, 0.5 * L, None, 0.0, None)
    n_pairs = len(q.masters)
    # an interior vertex next to the seam: moved to within 1e-3 L of a seam vertex
    seam = np.zeros(len(v2), dtype=bool)
    seam[np.r_[q.masters, q.slaves]] = True
    ring = np.zeros(len(v2), dtype=bool)
    ring[b2] = True
    e = np.sort(np.concatenate([t2[:, [0, 1]], t2[:, [1, 2]], t2[:, [2, 0]]]), axis=1)
    e = e[seam[e[:, 0]] ^ seam[e[:, 1]]]
    e = e[~(ring[e[:, 0]] | ring[e[:, 1]])]
    found = False
    for x, y in e[:40]:
        # some interior vertices cannot be merged into the seam (it would flatten a triangle
        # with two other seam vertices); take the first one that can
        s, w = (x, y) if seam[x] else (y, x)
        vv = v2.copy()
        vv[w] = vv[s] + 1e-3 * (vv[w] - vv[s])
        v3, t3, b3, r = strip_remesh.collapse_seam(vv, t2, b2, q, 0.6 * L)
        if not np.any(np.all(v3 == vv[w], axis=1)):
            found = True
            break
    assert found
    assert_periodic_mesh(v3, t3, b3, r)
    assert len(r.masters) < n_pairs                          # seam edges merged, on both seams
    assert np.array_equal(v3[b3], v2[b2])                    # contact lines untouched
    V2, V3 = volume_zflux_and_grad(v2, t2)[0], volume_zflux_and_grad(v3, t3)[0]
    assert V3 == pytest.approx(V2, rel=2e-2)


def test_driver_strip_collapse_branches():
    # Driver._remesh_strip on its own: a collapse that finds nothing switches further
    # collapse checks off, a contact collapse that finds nothing reports no remesh and
    # blocks the trigger for a while, a collapse on a refined mesh removes triangles.
    from DropletRelaxer.config import apply_volume_scale
    from DropletRelaxer.driver import Driver
    from DropletRelaxer.mesh import resolve_volume_scale
    from test_driver import Recorder
    from test_strip_cylinder import _strip_cfg

    cfg = _strip_cfg()
    cfg.mesh.remesh_enabled = True
    cfg.mesh.remesh_min_edge_ratio = 0.05
    cfg = apply_volume_scale(cfg, resolve_volume_scale(cfg.mesh))
    v, t, b, p = make_strip_start_mesh(cfg.mesh)
    L0 = float(np.linalg.norm(v[t[:, 1]] - v[t[:, 0]], axis=1).mean())
    rec = Recorder()
    d = Driver(cfg, sinks=[rec])
    d.cfg, d.periodic = cfg, p
    center = np.array(cfg.obstacle.center_start)

    v1, t1, b1, kind = d._remesh_strip("collapse", v, t, b, center, L0, it=100)
    assert kind == "collapse" and len(t1) == len(t) and d.collapse_exhausted
    assert any("no safe collapses found" in e.message for e in rec.events)

    v2, t2, b2, kind = d._remesh_strip("contact_collapse", v, t, b, center, L0, it=200)
    assert kind is None and len(t2) == len(t)
    assert d.cc_block_until == 200 + 10 * cfg.mesh.remesh_check_every

    vr, tr, br, pr = strip_remesh.refine(v, t, b, p, 0.4 * L0, None, 0.0, None)
    d.periodic, d.collapse_exhausted = pr, False
    cfg.mesh.remesh_min_edge_ratio = 0.6
    v3, t3, b3, kind = d._remesh_strip("collapse", vr, tr, br, center, L0, it=300)
    assert kind == "collapse" and len(t3) < len(tr) and not d.collapse_exhausted
    assert_periodic_mesh(v3, t3, b3, d.periodic)
    assert any("strip collapse at iteration 300" in e.message for e in rec.events)


@pytest.mark.skipif(not _fast.numba_available(), reason="requires Numba")
def test_strip_collapse_in_and_outside_the_zone_is_the_same_on_both_backends():
    # Regression: the second pass (inside the cylinder zone) froze vertices from a
    # mask built for the mesh BEFORE the first pass had renumbered it: an
    # IndexError on the NumPy kernels, an unchecked out-of-range access on Numba.
    from DropletRelaxer.config import apply_volume_scale
    from DropletRelaxer.mesh import resolve_volume_scale
    from test_strip_cylinder import _strip_cfg
    cfg = _strip_cfg()
    cfg = apply_volume_scale(cfg, resolve_volume_scale(cfg.mesh))
    v, t, b, p = make_strip_start_mesh(cfg.mesh)
    L0 = float(np.linalg.norm(v[t[:, 1]] - v[t[:, 0]], axis=1).mean())
    v, t, b, p = strip_remesh.refine(v, t, b, p, 0.4 * L0, None, 0.0, None)
    c = np.array(cfg.obstacle.center_start)
    out = []
    for native in (True, False):
        with _fast.kernel_mode(native=native):
            out.append(strip_remesh.collapse(v.copy(), t.copy(), b.copy(), p, 0.6 * L0, center=c,
                                             zone_radius=2.5 * cfg.obstacle.radius, zone_min_len=0.3 * L0))
    (va, ta, ba, pa), (vb, tb, bb, pb) = out
    assert len(ta) < len(t)
    assert np.array_equal(ta, tb) and np.array_equal(ba, bb) and np.array_equal(va, vb)
    assert np.array_equal(pa.masters, pb.masters) and np.array_equal(pa.slaves, pb.slaves)
    assert_periodic_mesh(va, ta, ba, pa)
