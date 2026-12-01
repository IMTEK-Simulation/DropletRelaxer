"""The discrete minimization problem of one relaxation segment (one mesh
topology): which triangles and vertices exist, what is free, which energy
terms are active, and the fixed data derived from that.

`solver.relax()` builds one `DropletProblem` per call (that is, per topology
epoch: a remesh starts a new relax() call) and steps the vertex positions;
everything here depends only on the topology and the configuration, never on
the current positions (apart from the start mesh used to tell the substrate
base from the dome).
"""

import numpy as np
import scipy.sparse as sp

from . import _fast
from .energy import volume_and_grad
from .substrate import BaseEmbedder, base_triangle_mask
from .wetting import unique_edges


class DropletProblem:
    """Topology-dependent setup of a relaxation segment.

    Attributes used by the solver loop (all fixed for the segment):
      native          NumPy/SciPy kernels (True) or the Numba backend
      n_verts, tris, boundary_idx, V0 (target volume)
      base_tri, has_base, dome_tris, lv_mask (liquid/vapor triangles)
      edges, e0, e1   unique edges of the dome
      adj, deg, adj_bin   neighbour averaging operator of the dome
      fixed_ring, base_vert, base_int, fixed_static (vertex masks), embedder
      tri_w0          per-triangle energy weights (gamma_lv on the dome, the
                      Young term -gamma_lv*cos(theta) on the base)
      gamma, kappa, use_obstacle, use_wetting, kappa_sphere
      fast            Numba adapters (RelaxKernels) or None
    """

    def __init__(self, verts0, tris, boundary_idx, solver_cfg, obstacle_cfg=None, V_target=None, *,
                 native, topology=None):
        self.native = native
        self.solver_cfg, self.obstacle_cfg = solver_cfg, obstacle_cfg
        self.tris, self.boundary_idx = tris, boundary_idx
        n_verts = self.n_verts = verts0.shape[0]
        self.V0 = V_target if V_target is not None else volume_and_grad(verts0, tris)[0]

        # Closed mesh (see substrate.py): the flat base on the substrate is
        # part of `tris`, but it has no dynamics of its own -- its interior
        # vertices are re-embedded from the contact-line ring every
        # iteration -- so everything that defines the DOME's dynamics
        # (Sobolev smoothing, trust region, smoothing, wetted-patch
        # bookkeeping) is built from the dome triangles only, exactly as for
        # the open mesh.
        if native:
            topology = None
        if topology is None:
            base_tri = base_triangle_mask(verts0, tris, boundary_idx)
            has_base = bool(base_tri.any())
            dome_tris = tris[~base_tri] if has_base else tris
        else:
            if topology.tris is not tris or topology.boundary_idx is not boundary_idx or topology.n_verts != n_verts:
                raise ValueError("solver topology belongs to a different mesh")
            base_tri, dome_tris = topology.base_tri, topology.dome_tris
            has_base = bool(base_tri.any())
        self.base_tri, self.has_base, self.dome_tris = base_tri, has_base, dome_tris
        self.gamma = gamma = getattr(solver_cfg, "gamma_lv", 1.0)

        if native or topology is None:
            edges = unique_edges(dome_tris)
        else:
            edges = topology.dome_edges
        self.edges = edges
        self.e0, self.e1 = e0, e1 = edges[:, 0], edges[:, 1]

        self.kappa = kappa = np.cos(np.radians(solver_cfg.contact_angle_deg))
        self.use_obstacle = obstacle_cfg is not None and obstacle_cfg.enabled
        self.use_wetting = self.use_obstacle and getattr(obstacle_cfg, "wetting_enabled", False)
        self.kappa_sphere = (np.cos(np.radians(obstacle_cfg.wetting_contact_angle_deg))
                             if self.use_wetting else 0.0)

        # Neighbor averaging operator (used to keep the interior of a wetted
        # patch, which has no surface energy of its own, from degenerating).
        adj = sp.coo_matrix((np.ones(2 * len(edges)),
                             (np.r_[e0, e1], np.r_[e1, e0])), shape=(n_verts, n_verts)).tocsr()
        self.adj = adj
        self.deg = np.asarray(adj.sum(axis=1)).ravel()
        self.adj_bin = (adj > 0).astype(float)
        if native:
            # Fixed mesh topology for the whole relax() call -> precompute, once,
            # the grouping of edges by endpoint so the trust region's "shortest
            # incident edge per vertex" is a single reduceat instead of two
            # (slow) np.minimum.at scatter calls every iteration.
            ends = np.concatenate([e0, e1])
            eid = np.concatenate([np.arange(len(e0)), np.arange(len(e0))])
            order = np.argsort(ends, kind="stable")
            ends_sorted, self.eid_sorted = ends[order], eid[order]
            self.starts = np.flatnonzero(np.r_[True, ends_sorted[1:] != ends_sorted[:-1]])
            self.verts_with_edges = ends_sorted[self.starts]
        fixed_ring = np.zeros(n_verts, dtype=bool)
        fixed_ring[np.asarray(boundary_idx, dtype=int)] = True
        self.fixed_ring = fixed_ring

        # Per-triangle interface energy weights: the free liquid/vapor dome
        # carries gamma_lv; the wetted substrate base carries the Young term
        # -gamma_lv*cos(theta) (E = gamma_lv*A_lv - cos(theta)*gamma_lv*A_sl).
        # Without a base mesh that Young term comes from the shoelace
        # formula on the ring instead (mathematically the same energy).
        self.tri_w0 = np.where(base_tri, -gamma * kappa, gamma)
        self.lv_mask = ~base_tri  # triangles that belong to the liquid/vapor surface
        self.embedder = self.base_vert = self.base_int = None
        if has_base:
            embedder = BaseEmbedder(tris, boundary_idx, base_tri, n_verts) if topology is None else topology.embedder
            self.embedder = embedder
            base_vert = np.zeros(n_verts, dtype=bool)
            base_vert[np.unique(tris[base_tri])] = True  # base interior + ring
            base_int = np.zeros(n_verts, dtype=bool)
            base_int[embedder.interior] = True
            self.base_vert, self.base_int = base_vert, base_int
            self.fixed_static = fixed_ring | base_int
        else:
            self.fixed_static = fixed_ring

        # Only the inner numerical operations differ; both modes use the same loop.
        self.fast = None
        if not native:
            self.fast = _fast.RelaxKernels(tris, edges, adj, self.deg, boundary_idx,
                                           self.embedder.interior if has_base else (),
                                           solver_cfg.learning_rate, getattr(solver_cfg, "max_step_fraction", 0.0))
