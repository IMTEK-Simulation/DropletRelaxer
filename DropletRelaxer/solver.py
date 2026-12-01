"""
Sobolev-preconditioned gradient descent for area minimization at fixed
volume (penalty formulation).

The solver is implemented as a generator: `relax()` yields the current
state after each iteration, so main.py can either visualize it live or
simply run it through to the end.
"""

import numpy as np

from . import _fast
from .energy import area_and_grad
from .preconditioner import SobolevPreconditioner
from .steppers import GradientDescent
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

    problem = DropletProblem(verts0, tris, boundary_idx, solver_cfg, obstacle_cfg, V_target,
                             anomaly_cfg=anomaly_cfg, roughness=roughness, native=_fast.use_native_kernels(),
                             topology=_topology)
    V0 = problem.V0
    stop_iter = solver_cfg.n_iterations if stop_iter is None else stop_iter
    has_base, use_obstacle = problem.has_base, problem.use_obstacle
    lv_mask, embedder = problem.lv_mask, problem.embedder

    precond = SobolevPreconditioner(problem, solver_cfg.sobolev_alpha)
    stepper = GradientDescent(problem, precond, solver_cfg.learning_rate,
                              getattr(solver_cfg, "max_step_fraction", 0.0))

    n_iters = max(solver_cfg.n_iterations, 1)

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
        gE, A, V, F_sphere, wetted_loop = ev.gE, ev.A, ev.V, ev.F_sphere, ev.wetted_loop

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

        verts, step_max = stepper.step(verts, ev)

        verts, _ = problem.post_step(verts, i, ev, sphere_center)

        if quasi is not None:
            status = quasi.observe(verts, F_sphere, step_max, False, A, sphere_center, wetted_loop)
            if status == "rollback":
                # step did not converge: back to the last converged state, smaller step
                verts = quasi.rollback()
                continue

        yield i, verts.copy(), A, V, sphere_center, wetted_loop
