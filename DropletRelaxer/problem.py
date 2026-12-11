"""The discrete minimization problem of one relaxation segment (one mesh
topology): which triangles and vertices exist, what is free, which energy
terms are active, and the fixed data derived from that.

`solver.relax()` builds one `DropletProblem` per call (that is, per topology
epoch: a remesh starts a new relax() call) and steps the vertex positions;
everything here depends only on the topology and the configuration, never on
the current positions (apart from the start mesh used to tell the substrate
base from the dome).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import _fast
from .defects import defects_energy_and_grad
from .energy import (
    area_and_grad, volume_and_grad, substrate_wall_energy_and_grad, substrate_penetration_energy_and_grad,
)
from .mesh import tangential_smooth_step
from .obstacle import cylinder_contact_energy_and_grad, cylinder_offset, sphere_contact_energy_and_grad
from .roughness import RoughnessField
from .substrate import BaseEmbedder, base_triangle_mask
from .wetting import (
    unique_edges, compute_wetted_set, compute_wetted_set_cylinder, cylinder_wetting_energy_and_grad,
    sphere_wetting_energy_and_grad, wetted_boundary_edges, wetted_boundary_loop,
)


@dataclass
class Evaluation:
    """What DropletProblem.evaluate() computed for one state."""

    gE: np.ndarray                 # (N, 3) energy gradient, constrained directions projected out
    A: float                       # liquid/vapor area (wetted sphere facets excluded)
    V: float                       # enclosed volume
    terms: dict                    # max |gradient| per energy term (for SolverDiverged messages)
    F_sphere: np.ndarray           # (3,) force of the liquid on the sphere
    wet: Optional[np.ndarray]      # vertices on the sphere (bool mask) or None without contact
    wetted_loop: Optional[np.ndarray]  # contact loop on the sphere (vertex indices) or None
    tri_w: Optional[np.ndarray]    # per-triangle factor (0 on the wetted patch) or None
    energies: dict                 # value of every active energy term (see `E`), in assembly order
    wet_normals: Optional[np.ndarray] = None   # cylinder: outward unit normals of the wetted vertices
    wet_interior: Optional[np.ndarray] = None  # cylinder: wetted vertices without a dry neighbour

    @property
    def E(self):
        """Total energy whose gradient is `gE` (before the projections):
        the surface free energy (`E_surface`) plus the volume, substrate and
        sphere-contact penalties. On wetted vertices the sphere-contact
        gradient is dropped (they are held on the sphere) while its energy
        is kept; that term does not vary to first order along the sphere,
        so E and gE agree along every direction the constraints allow."""
        return float(sum(self.energies.values()))

    @property
    def E_surface(self):
        """Physical surface free energy only (no penalties, and on the strip
        not the line spring, a mesh device): the value
        analysis.surface_free_energy reports, up to rounding."""
        return float(sum(v for k, v in self.energies.items()
                         if k in ("surface", "wall", "defects", "roughness", "wetting")))


# Periodic strip: stiffness of the spring in y between neighbouring
# contact-line vertices, in units of gamma_lv (see DropletProblem.evaluate).
LINE_SPRING = 0.2


class SolverDiverged(RuntimeError):
    """Raised when the relaxation produced non-finite or absurdly large
    coordinates. Carries the iteration and the size of each force term
    at that point, so the cause is visible instead of the droplet just
    silently vanishing from the view (NaN/inf coordinates render as
    nothing)."""

    def __init__(self, iteration, reason, terms):
        self.iteration, self.reason, self.terms = iteration, reason, terms
        detail = ", ".join(f"{k}={v:.3g}" for k, v in terms.items())
        super().__init__(f"relaxation diverged at iteration {iteration}: {reason} "
                         f"[max force per term: {detail}]")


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
      periodic        strip.Periodicity (the DOF map of the periodic strip) or
                      None (droplet: every vertex is its own degree of freedom)
      lap_tris, lap_edges   the dome's triangles/edges with the seam folded
                      (slave -> master), for the Sobolev Laplacian
      cylinder        the obstacle is a cylinder along y (on the strip) instead
                      of a sphere; its wetted_loop is then a flat array of
                      directed contact-line edges (wetting.py)
      own             strip: mask of the vertices that are not seam copies
                      (per-vertex penalties count each surface point once);
                      None for the droplet
    """

    def __init__(self, verts0, tris, boundary_idx, solver_cfg, obstacle_cfg=None, V_target=None, *,
                 defects=(), roughness=None, native, topology=None, periodic=None):
        self.native = native
        self.periodic = periodic
        # volume: origin-based for the droplet, z-flux for the periodic cell (strip.py)
        self._volume = volume_and_grad if periodic is None else periodic.volume_and_grad
        self.n_evaluations = 0     # calls of evaluate() (energy + gradient), for the work counters
        self.solver_cfg, self.obstacle_cfg = solver_cfg, obstacle_cfg
        self.defects, self.roughness = list(defects or ()), roughness
        self.tris, self.boundary_idx = tris, boundary_idx
        # Accumulation assumes one contribution per contact-line vertex.
        self._accum_roughness = (not native and periodic is None and type(roughness) is RoughnessField
                                 and len(np.unique(boundary_idx)) == len(boundary_idx))
        n_verts = self.n_verts = verts0.shape[0]
        self.V0 = V_target if V_target is not None else self._volume(verts0, tris)[0]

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
        if periodic is None:
            self.lap_tris, self.lap_edges = dome_tris, edges
        else:
            # Across the seam a master's neighbours are those of its slave:
            # the Laplacian of the periodic surface couples them directly.
            self.lap_tris = periodic.fold_index(dome_tris)
            self.lap_edges = unique_edges(self.lap_tris)

        self.kappa = kappa = np.cos(np.radians(solver_cfg.contact_angle_deg))
        self.use_obstacle = obstacle_cfg is not None and obstacle_cfg.enabled
        self.use_wetting = self.use_obstacle and getattr(obstacle_cfg, "wetting_enabled", False)
        self.kappa_sphere = (np.cos(np.radians(obstacle_cfg.wetting_contact_angle_deg))
                             if self.use_wetting else 0.0)
        self.cylinder = self.use_obstacle and periodic is not None
        self.own = None
        if periodic is not None:
            self.own = np.ones(n_verts, dtype=bool)
            self.own[periodic.slaves] = False
            # the two substrate contact lines as directed edges (B, then A, see strip.py)
            ring = np.asarray(boundary_idx, dtype=np.int64)
            half = len(ring) // 2
            self.ring_edges = np.vstack([np.column_stack([line[:-1], line[1:]]) for line in (ring[:half], ring[half:])])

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

    def evaluate(self, verts, sphere_center, i):
        """Energy gradient of the state `verts` with the sphere at
        `sphere_center` (None without an obstacle), for iteration `i` (only
        used in SolverDiverged messages).

        Determines the wetted patch on the sphere, checks that it does not
        wrap around the sphere, assembles the gradient of every active energy
        term (in a fixed order: the runs are bit-for-bit reproducible),
        computes the force of the liquid on the sphere, and projects out the
        constrained directions (radial on wetted vertices, z on the contact
        line and the base). Raises SolverDiverged for a wrapping patch or a
        volume far off the target."""
        self.n_evaluations += 1
        solver_cfg, obstacle_cfg = self.solver_cfg, self.obstacle_cfg
        defects, roughness = self.defects, self.roughness
        tris, boundary_idx, fast = self.tris, self.boundary_idx, self.fast
        has_base, base_tri, base_vert = self.has_base, self.base_tri, self.base_vert
        tri_w0, lv_mask, edges, V0 = self.tri_w0, self.lv_mask, self.edges, self.V0
        gamma, kappa, kappa_sphere = self.gamma, self.kappa, self.kappa_sphere
        use_obstacle, use_wetting = self.use_obstacle, self.use_wetting
        wet = None
        wetted_loop = None
        tri_w = None
        wet_normals = None
        wet_interior = None

        if use_wetting and self.cylinder:
            wet = compute_wetted_set_cylinder(verts, tris, sphere_center, obstacle_cfg.radius,
                                              obstacle_cfg.wetting_snap_distance, edges, self.periodic)
            if wet.sum() >= obstacle_cfg.wetting_min_patch_vertices:
                bnd = wetted_boundary_edges(wet, tris)
                if bnd is not None:
                    tri_w = np.where(wet[tris].all(axis=1), 0.0, 1.0)
                    wetted_loop = bnd.ravel()
            if tri_w is None:
                # no patch (too few vertices or no whole triangle): nothing is
                # held on the cylinder, as for the sphere below. Keeping such a
                # set would treat a lone vertex as wetted, and on a symmetric
                # mesh the largest-component choice between equal candidates
                # picks one side (the lower label) and breaks the symmetry.
                wet = None
        elif use_wetting:
            wet = compute_wetted_set(verts, tris, sphere_center, obstacle_cfg.radius,
                                     obstacle_cfg.wetting_snap_distance, edges)
            if fast is not None:
                tri_w, wetted_loop = fast.wetted_patch(
                    verts, wet, sphere_center, obstacle_cfg.wetting_min_patch_vertices
                )
            elif wet.sum() >= obstacle_cfg.wetting_min_patch_vertices:
                inside = wet[tris].all(axis=1)
                if inside.any():
                    tri_w = np.where(inside, 0.0, 1.0)
                    wetted_loop = wetted_boundary_loop(wet, tris, verts, sphere_center)
            if tri_w is None:
                wet = None
            else:
                # Wrapping check: how far around the sphere does the
                # wetted patch reach? A genuine contact patch is a cap
                # (angular half-width well below 90 deg); vertices on
                # the far side of the sphere mean the surface has
                # closed around it.
                u = cylinder_offset(verts[wet], sphere_center) if self.cylinder else verts[wet] - sphere_center
                u /= np.linalg.norm(u, axis=1, keepdims=True)
                cdir = u.mean(axis=0)
                cn = np.linalg.norm(cdir)
                half_width = 180.0 if cn < 1e-9 else np.degrees(np.arccos(np.clip((u @ (cdir / cn)).min(), -1, 1)))
                if half_width > 115.0:
                    raise SolverDiverged(
                        i, f"the surface is wrapping around the sphere (contact patch spans "
                           f"{2 * half_width:.0f} deg). A single-sheet mesh cannot represent a sphere "
                           f"that has entered the liquid -- let the sphere touch the surface instead "
                           f"of passing through it", {"wetted_vertices": float(wet.sum())})

        w = tri_w0 if tri_w is None else tri_w0 * tri_w
        E_area, gA, tri_area = area_and_grad(verts, tris, w, base_tri if has_base else None)
        # `A` = geometric liquid/vapor area (dome, wetted sphere patch
        # excluded); the energy is gamma_lv * A (+ the wetting terms).
        if fast is not None:
            A = fast.liquid_vapor_area(tri_area, lv_mask, tri_w)
        else:
            A = float(np.sum(tri_area * (lv_mask if tri_w is None else lv_mask * tri_w)))
        V, gV = self._volume(verts, tris)
        terms = {"area": np.abs(gA).max()}
        energies = {"surface": float(E_area), "volume_penalty": solver_cfg.volume_penalty * (V - V0) ** 2}

        gE = gA + 2 * solver_cfg.volume_penalty * (V - V0) * gV
        terms["volume"] = np.abs(gV).max() * 2 * solver_cfg.volume_penalty * abs(V - V0)
        if not (0.5 * V0 < V < 1.5 * V0):
            raise SolverDiverged(
                i, f"volume {V:.3g} left the valid range around the target {V0:.3g} "
                   f"(the surface has folded or torn; the volume penalty would explode next)", terms)

        if abs(kappa) > 1e-12 and not has_base:
            # Wall energy at the flat substrate -- pulls the (already
            # free-sliding) contact line toward the target contact
            # angle instead of the neutral (90 deg) default. (With a base
            # mesh this term is carried by the base triangles' weight.)
            E_wall, gW = substrate_wall_energy_and_grad(verts, boundary_idx, kappa)
            gE = gE + gamma * gW
            energies["wall"] = gamma * E_wall

        if defects:
            # Chemical defects: extra Young term (kappa_d - kappa) on the
            # contact-line vertices only (defects.py); independent of the
            # obstacle, so no contribution to the force on it.
            E_def, gDef = defects_energy_and_grad(verts, boundary_idx, defects, gamma, kappa)
            if gDef is not None:
                gE = gE + gDef
                energies["defects"] = E_def
                terms["defects"] = np.abs(gDef).max()

        if roughness is not None:
            # Random roughness / chemical disorder (roughness.py): extra Young
            # term delta_kappa(x, y) on the wetted substrate area, evaluated as
            # an exact contact-line flux; acts on the contact-line vertices only
            # and is independent of the sphere (no force on the sphere).
            if self._accum_roughness:
                E_ro, max_grad = roughness._accumulate_energy_and_grad(verts, boundary_idx, gamma, gE)
            else:
                E_ro, gRo = roughness.energy_and_grad(verts, boundary_idx, gamma)
                gE = gE + gRo
                max_grad = np.abs(gRo).max()
            energies["roughness"] = E_ro
            terms["roughness"] = max_grad

        if solver_cfg.substrate_stiffness > 0:
            E_pen, gP = self._per_vertex(substrate_penetration_energy_and_grad, verts, solver_cfg.substrate_stiffness)
            gE = gE + gP
            energies["substrate"] = E_pen
            terms["substrate"] = np.abs(gP).max()

        F_sphere = np.zeros(3)  # force of the liquid on the sphere (diag["force"])
        if use_obstacle:
            E_sph, gS = self._per_vertex(
                cylinder_contact_energy_and_grad if self.cylinder else sphere_contact_energy_and_grad,
                verts, sphere_center, obstacle_cfg.radius,
                obstacle_cfg.collision_stiffness, obstacle_cfg.adhesion_strength,
                obstacle_cfg.capture_radius,
            )
            if wet is not None:
                gS[wet] = 0.0  # wetted vertices are held ON the sphere by projection below
            gE = gE + gS
            terms["sphere"] = np.abs(gS).max()
            energies["sphere"] = E_sph
            # Force on the sphere (virtual work, F = -dE/dc): the collision
            # penalty depends on (v - c), so F = +sum_i gS_i (Newton pair of
            # the push-out force -gS_i on the vertices).
            F_sphere += gS.sum(axis=0)

        if wetted_loop is not None:
            if abs(kappa_sphere) > 1e-12:
                if self.cylinder:
                    E_wet, gWet = cylinder_wetting_energy_and_grad(
                        verts, wetted_loop.reshape(-1, 2), sphere_center, obstacle_cfg.radius, kappa_sphere)
                else:
                    E_wet, gWet = sphere_wetting_energy_and_grad(
                        verts, wetted_loop, sphere_center, obstacle_cfg.radius, kappa_sphere)
                gE = gE + gamma * gWet
                terms["wetting"] = np.abs(gWet).max()
                energies["wetting"] = gamma * E_wet
                # The Young term depends on the directions (v_i - c) only, so
                # dE/dc = -sum_i dE/dv_i: F = +gamma * sum_i gWet_i (for the
                # cylinder only x and z: its position along y does not matter).
                if self.cylinder:
                    F_wet = gamma * gWet.sum(axis=0)
                    F_wet[1] = 0.0
                    F_sphere += F_wet
                else:
                    F_sphere += gamma * gWet.sum(axis=0)
            else:
                # theta_Y = 90 deg -> kappa = cos(theta_Y) = 0: the wetting
                # energy E = -kappa*R^2*Omega and its gradient vanish
                # identically, so skip the (expensive, finite-difference)
                # evaluation. The loop itself is still needed for the
                # contact-line display and stays computed above.
                terms["wetting"] = 0.0

        if wet is not None:
            # The radial part of the force on a wetted vertex is the
            # sphere's reaction force (the constraint); only the
            # tangential part moves it. Removing it here keeps the
            # Sobolev smoothing from spreading it onto free neighbors.
            if fast is None or self.cylinder:
                d = cylinder_offset(verts[wet], sphere_center) if self.cylinder else verts[wet] - sphere_center
                nrm = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
                if self.cylinder:
                    wet_normals = nrm
                    n_dry = self.periodic.neighbour_offsets(verts, edges, (~wet).astype(float))[1]
                    wet_interior = wet & (n_dry < 0.5)
                rad = np.sum(gE[wet] * nrm, axis=1, keepdims=True) * nrm
                # Force on the sphere: the radial part of the energy gradient on a
                # wetted vertex is carried by the sphere (constraint reaction on
                # the vertex = +rad, so the liquid pushes on the sphere with
                # -rad). It contains the pressure on the wetted patch and the
                # radial pull of the free surface at the contact line.
                F_sphere -= rad.sum(axis=0)
                gE[wet] -= rad
            else:
                _fast.project_wetted_gradient(verts, gE, wet, sphere_center, F_sphere)

        if self.periodic is not None:
            # DOF map: a slave moves with its master, so its gradient acts on
            # the master; the masters stay on the cut plane y = 0.
            # The contact lines run along y. Moving their vertices along the
            # line only redistributes them (no physics), and nothing else holds
            # their spacing: left alone they creep apart or together. A weak
            # spring in y between neighbouring line vertices (a mesh device,
            # not part of the reported energy) keeps them evenly spaced; being
            # part of the gradient, it is balanced within each step and the
            # state can settle completely.
            line_edges = self._line_edges(wetted_loop)
            a, b = line_edges[:, 0], line_edges[:, 1]
            k_line = LINE_SPRING * gamma
            dy = verts[a, 1] - verts[b, 1]
            np.add.at(gE[:, 1], a, k_line * dy)
            np.add.at(gE[:, 1], b, -k_line * dy)
            energies["line_spring"] = 0.5 * k_line * float(np.sum(dy * dy))
            self.periodic.fold(gE)
            self.periodic.project(gE)
        gE[boundary_idx, 2] = 0.0  # contact line stays on the substrate
        if has_base:
            gE[base_vert, 2] = 0.0  # ... and so does the whole base (wall constraint)

        return Evaluation(gE=gE, A=A, V=V, terms=terms, F_sphere=F_sphere, wet=wet, wetted_loop=wetted_loop,
                          tri_w=tri_w, energies=energies, wet_normals=wet_normals, wet_interior=wet_interior)

    def constrain_direction(self, d, ev):
        """In place, for a search direction derived from ev.gE (e.g. after
        the preconditioner, which spreads components into constrained
        directions): on the strip, remove what is no degree of freedom, the
        radial part on vertices held on the cylinder, and everything on the
        interior of the wetted patch, which is placed by its contact line
        (smoothing and snapping in post_step), like the base interior by the
        ring. A step that post_step undoes every iteration would otherwise
        keep the largest move from ever falling below quasi.tol_step."""
        if self.periodic is not None:
            if ev.wet_normals is not None:
                n = ev.wet_normals
                d[ev.wet] -= np.sum(d[ev.wet] * n, axis=1, keepdims=True) * n
                d[ev.wet_interior] = 0.0
            self.periodic.project(d)
        return d

    def _line_edges(self, wetted_loop):
        """Strip: the edges of the contact lines that run from seam to seam:
        the two on the substrate and, with a wetted patch, those on the
        cylinder (without the seam edges of the patch). A closed contact
        line on the cylinder (a patch that does not span the cell) is left
        out: a spring in y would contract it."""
        if not (self.cylinder and wetted_loop is not None):
            return self.ring_edges
        e = np.asarray(wetted_loop).reshape(-1, 2)
        e = e[~self.periodic.seam_edge_mask(e)]
        if len(e):
            n = self.n_verts
            graph = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
            _, labels = connected_components(graph, directed=False)
            seam = np.r_[self.periodic.masters, self.periodic.slaves]
            e = e[np.isin(labels[e[:, 0]], labels[seam][np.isin(seam, e)])]
        return np.vstack([self.ring_edges, e])

    def _per_vertex(self, term, verts, *args):
        """(E, grad) of a per-vertex penalty `term(verts, *args)`. On the strip
        only the vertices that are not seam copies count (the copy of a seam
        point is the same point of the periodic surface)."""
        if self.own is None:
            return term(verts, *args)
        E, g_own = term(verts[self.own], *args)
        g = np.zeros_like(verts)
        g[self.own] = g_own
        return E, g

    def post_step(self, verts, i, ev, sphere_center):
        """Everything after a solver step that is not the step itself:
        periodic tangential mesh smoothing, re-embedding the base interior
        from the moved contact line, regularizing the wetted patch and
        putting its vertices back onto the sphere, and the divergence checks
        (raises SolverDiverged). `ev` is the Evaluation the step was taken
        from (its wetted set), `i` the iteration.

        Returns (verts, moved): `moved` is True when vertices were moved by
        something other than the step (smoothing, wetted-patch
        regularization or snapping) -- a method that remembers previous
        steps (L-BFGS) must then forget them. Re-embedding the base does not
        count: the base interior has no degrees of freedom of its own."""
        solver_cfg, obstacle_cfg = self.solver_cfg, self.obstacle_cfg
        tris, fast, has_base, embedder = self.tris, self.fast, self.has_base, self.embedder
        adj, deg, adj_bin, fixed_static = self.adj, self.deg, self.adj_bin, self.fixed_static
        smooth_every = getattr(solver_cfg, "tangential_smoothing_every", 0)
        smooth_strength = getattr(solver_cfg, "tangential_smoothing_strength", 0.3)
        wet, terms = ev.wet, ev.terms
        periodic = self.periodic
        moved = False
        if periodic is not None:
            periodic.sync(verts)  # slaves follow their (stepped) masters

        if smooth_every > 0 and i % smooth_every == 0:
            # Mesh regularization: the area flow only defines the
            # NORMAL motion; its tangential part is a discretization
            # artifact that crowds vertices together (at the droplet's
            # apex, dozens end up within 1e-3 of each other), which
            # shrinks the trust-region cap there and stalls the
            # relaxation. Periodic tangential-only averaging keeps the
            # triangles evenly sized at negligible cost.
            fixed = fixed_static | wet if wet is not None else fixed_static
            if periodic is None:
                verts = tangential_smooth_step(verts, tris, adj_bin, deg, fixed, smooth_strength)
            else:
                # Periodic strip: smoothing on the periodic surface (seam pairs
                # see both sides). The contact lines keep their place (their
                # spacing is held by the line spring in evaluate); vertices held
                # on the cylinder move tangentially to it.
                normals = periodic.vertex_normals(verts, self.dome_tris)
                fixed = fixed_static.copy()
                if self.cylinder and wet is not None:
                    d = cylinder_offset(verts[wet], sphere_center)
                    normals[wet] = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
                    n_dry = periodic.neighbour_offsets(verts, self.edges, (~wet).astype(float))[1]
                    fixed |= wet & (n_dry > 0.5)     # its contact line (spaced by the line spring)
                verts = periodic.tangential_smooth_step(verts, self.dome_tris, self.edges, fixed, smooth_strength,
                                                        normals=normals)
            moved = True

        if has_base:
            embedder.apply(verts)  # base interior follows the (moved) contact-line ring

        if wet is not None:
            moved = True
            # The interior of the wetted patch has no surface energy, so
            # nothing keeps its triangles regular while the contact line
            # slides: relax them toward their neighbors' centroid (a
            # mesh-quality step, not physics), then put every wetted
            # vertex exactly onto the sphere.
            if self.cylinder:
                # the same on the periodic surface (neighbours across the seam included)
                off, cnt = periodic.neighbour_offsets(verts, self.edges)
                interior = ev.wet_interior.copy()
                interior[periodic.slaves] = False
                if interior.any():
                    step = 0.5 * off / np.maximum(cnt, 1.0)[:, None]
                    periodic.project(step)
                    verts[interior] += step[interior]
                d = cylinder_offset(verts[wet], sphere_center)
                verts[wet] += obstacle_cfg.radius * d / np.maximum(
                    np.linalg.norm(d, axis=1, keepdims=True), 1e-12) - d
                periodic.sync(verts)
            elif fast is None:
                interior = wet & (np.asarray(adj @ wet.astype(float)) >= deg - 0.5)
                if interior.any():
                    centroid = (adj @ verts) / np.maximum(deg, 1)[:, None]
                    verts[interior] = 0.5 * verts[interior] + 0.5 * centroid[interior]
                d = verts[wet] - sphere_center
                verts[wet] = sphere_center + obstacle_cfg.radius * d / np.maximum(
                    np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            else:
                fast.smooth_and_snap(verts, wet, sphere_center, obstacle_cfg.radius)

        if fast is None:
            if not np.all(np.isfinite(verts)):
                raise SolverDiverged(i, "non-finite coordinates", terms)
            if np.abs(verts).max() > 1e3:
                raise SolverDiverged(i, f"coordinates exploded (|x|max={np.abs(verts).max():.3g})", terms)

        else:
            finite, max_coord = _fast.numba_kernels().check_verts_bounds_kernel(verts)
            if not finite or max_coord > 1e3:
                if not finite:
                    raise SolverDiverged(i, "non-finite coordinates", terms)
                raise SolverDiverged(i, f"coordinates exploded (|x|max={max_coord:.3g})", terms)

        return verts, moved
