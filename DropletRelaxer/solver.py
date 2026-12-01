"""
Sobolev-preconditioned gradient descent for area minimization at fixed
volume (penalty formulation).

The solver is implemented as a generator: `relax()` yields the current
state after each iteration, so main.py can either visualize it live or
simply run it through to the end.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import _fast
from .energy import area_and_grad, build_laplacian, row_norm
from .mesh import tangential_smooth_step
from .problem import DropletProblem, SolverDiverged  # noqa: F401 (SolverDiverged re-exported)
from .obstacle import sphere_center_at


def relax(verts0, tris, boundary_idx, mask, solver_cfg, obstacle_cfg=None,
          start_iter=0, stop_iter=None, V_target=None, diag=None, anomaly_cfg=None, roughness=None, quasi=None,
          *, _topology=None):
    """Generator: yields (iteration, verts, area, volume, sphere_center,
    wetted_loop) for iterations start_iter+1 .. stop_iter (stop_iter
    defaults to solver_cfg.n_iterations, i.e. run to the end).
    `area` is the liquid/vapor surface area (facets wetting the sphere
    excluded). sphere_center is None whenever obstacle_cfg is None or
    disabled; wetted_loop is the current three-phase contact loop on the
    sphere (array of vertex indices, see wetting.py) or None when
    there is no contact. Also stops early if the gradient norm falls
    below grad_tol. Raises SolverDiverged instead of ever yielding
    non-finite coordinates.

    start_iter/stop_iter let main.py run the relaxation in segments
    (needed for remeshing, which changes the vertex and triangle arrays
    mid-run and therefore needs a fresh call to this generator)
    without resetting the overall schedule: the sphere's motion and the
    volume target are still evaluated against the FULL
    solver_cfg.n_iterations / the ORIGINAL starting volume -- pass
    V_target explicitly whenever start_iter > 0.

    `quasi` (optional quasistatic.QuasiStatic): event-driven sphere motion. The
    sphere stands at quasi.center() until the liquid has relaxed (quasi.observe
    reports "converged"; the iteration that converged is yielded with
    quasi.converged_now = True, the following iteration moves the sphere on) --
    instead of the position being a function of the iteration number. The
    generator returns when the path end has been converged (quasi.finished).

    `diag` (optional dict): after every iteration `diag["force"]` holds the
    force the liquid exerts on the sphere (3-vector, same units as the energy
    gradient), see the "force on the sphere" comment in the loop."""

    if verts0.dtype != np.float64 and not _fast.use_native_kernels():
        # Keep NumPy promotion rules, including the out-of-place position update.
        yield from _fast.native_iterations(relax(
            verts0, tris, boundary_idx, mask, solver_cfg, obstacle_cfg, start_iter, stop_iter,
            V_target, diag, anomaly_cfg, roughness, quasi,
        ))
        return

    native = _fast.use_native_kernels()
    problem = DropletProblem(verts0, tris, boundary_idx, solver_cfg, obstacle_cfg, V_target,
                             anomaly_cfg=anomaly_cfg, roughness=roughness, native=native, topology=_topology)
    n_verts, V0 = problem.n_verts, problem.V0
    stop_iter = solver_cfg.n_iterations if stop_iter is None else stop_iter
    has_base, dome_tris = problem.has_base, problem.dome_tris
    use_obstacle = problem.use_obstacle
    edges, e0, e1 = problem.edges, problem.e0, problem.e1
    adj, deg, adj_bin = problem.adj, problem.deg, problem.adj_bin
    lv_mask = problem.lv_mask
    embedder, base_int = problem.embedder, problem.base_int
    fixed_static, fast = problem.fixed_static, problem.fast
    if native:
        _eid_sorted, _starts, _verts_with_edges = problem.eid_sorted, problem.starts, problem.verts_with_edges

    if native:
        L = build_laplacian(n_verts, dome_tris)
    else:
        L = _fast.laplacian_fast(n_verts, edges)
    M = (sp.identity(n_verts, format="csr") + solver_cfg.sobolev_alpha * L).tocsc()
    solve = spla.factorized(M)

    n_iters = max(solver_cfg.n_iterations, 1)
    max_step_frac = getattr(solver_cfg, "max_step_fraction", 0.0)
    smooth_every = getattr(solver_cfg, "tangential_smoothing_every", 0)
    smooth_strength = getattr(solver_cfg, "tangential_smoothing_strength", 0.3)

    verts = verts0.copy()
    if has_base:
        embedder.apply(verts)
    if start_iter == 0:
        sphere_center = sphere_center_at(obstacle_cfg, 0.0) if use_obstacle else None
        A_start = area_and_grad(verts, tris)[2][lv_mask].sum()
        yield 0, verts.copy(), float(A_start), V0, sphere_center, None

    for i in range(start_iter + 1, stop_iter + 1):
        sphere_center = None

        if quasi is not None and quasi.converged_now:
            quasi.advance(verts)          # previous iteration was a recorded frame
            if quasi.finished:
                return
        if use_obstacle:
            sphere_center = (quasi.center() if quasi is not None
                             else sphere_center_at(obstacle_cfg, i / n_iters))

        ev = problem.evaluate(verts, sphere_center, i)
        gE, A, V, terms, F_sphere = ev.gE, ev.A, ev.V, ev.terms, ev.F_sphere
        wet, wetted_loop = ev.wet, ev.wetted_loop

        if diag is not None:
            diag["force"] = F_sphere.copy()

        if np.linalg.norm(gE[mask]) < solver_cfg.grad_tol:
            if quasi is None:
                yield i, verts.copy(), A, V, sphere_center, wetted_loop
                return
            # quasi-static: the raw gradient has vanished, this step is converged
            quasi.observe(verts, F_sphere, 0.0, True, A, sphere_center, wetted_loop)
            yield i, verts.copy(), A, V, sphere_center, wetted_loop
            continue

        # Sobolev smoothing: (I + alpha*L)^-1 * gradient, componentwise
        g_smooth = solve(np.ascontiguousarray(gE))  # one call for all 3 columns

        if fast is None:
            g_smooth[boundary_idx, 2] = 0.0
            if has_base:
                g_smooth[base_int] = 0.0  # base interior is placed by the ring, not by forces

            step = solver_cfg.learning_rate * g_smooth
            if max_step_frac > 0:
                # Trust region: cap each vertex's move at a fraction of its
                # own shortest incident edge (see SolverConfig.max_step_fraction).
                el = row_norm(verts[e0] - verts[e1])
                shortest = np.full(n_verts, np.inf)
                shortest[_verts_with_edges] = np.minimum.reduceat(el[_eid_sorted], _starts)
                floor = 0.25 * np.median(el)  # a degenerate edge must not freeze its vertex
                cap = max_step_frac * np.maximum(shortest, floor)
                size = row_norm(step)
                step *= np.minimum(1.0, cap / np.maximum(size, 1e-300))[:, None]
            step_max = float(row_norm(step).max())

            verts = verts - step
            verts[boundary_idx, 2] = 0.0  # correct numerical drift

        else:
            step_max = fast.take_step(verts, g_smooth)

        if smooth_every > 0 and i % smooth_every == 0:
            # Mesh regularization: the area flow only defines the
            # NORMAL motion; its tangential part is a discretization
            # artifact that crowds vertices together (at the droplet's
            # apex, dozens end up within 1e-3 of each other), which
            # shrinks the trust-region cap there and stalls the
            # relaxation. Periodic tangential-only averaging keeps the
            # triangles evenly sized at negligible cost.
            fixed = fixed_static | wet if wet is not None else fixed_static
            verts = tangential_smooth_step(verts, tris, adj_bin, deg, fixed, smooth_strength)

        if has_base:
            embedder.apply(verts)  # base interior follows the (moved) contact-line ring

        if wet is not None:
            # The interior of the wetted patch has no surface energy, so
            # nothing keeps its triangles regular while the contact line
            # slides: relax them toward their neighbors' centroid (a
            # mesh-quality step, not physics), then put every wetted
            # vertex exactly onto the sphere.
            if fast is None:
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

        if quasi is not None:
            status = quasi.observe(verts, F_sphere, step_max, False, A, sphere_center, wetted_loop)
            if status == "rollback":
                # step did not converge: back to the last converged state, smaller step
                verts = quasi.rollback()
                continue

        yield i, verts.copy(), A, V, sphere_center, wetted_loop
