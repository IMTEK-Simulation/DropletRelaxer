"""
The relaxation loop: minimizes the surface free energy at fixed volume
(penalty formulation) by stepping the vertex positions.

The pieces are separate:
  problem.DropletProblem   energy, gradient, constraints and mesh maintenance
                           of one topology (evaluate, post_step)
  preconditioner.py        gradient -> search direction (Sobolev)
  steppers.py              search direction -> new positions (gradient descent)
  relax() (here)           the loop: sphere position, evaluate, convergence,
                           step, post_step, quasi-static bookkeeping

`relax()` is a generator that yields the state after each iteration, so the
driver can record, display or stop it at any iteration.
"""

import numpy as np

from . import _fast
from .energy import area_and_grad
from .obstacle import sphere_center_at
from .config import CHOICES, ConfigError
from .preconditioner import IdentityPreconditioner, SobolevPreconditioner
from .problem import DropletProblem, SolverDiverged  # noqa: F401 (SolverDiverged re-exported)
from .steppers import GradientDescent


def make_preconditioner(problem, solver_cfg):
    """The preconditioner configured in `solver_cfg.preconditioner`
    (allowed values: config.CHOICES)."""
    name = getattr(solver_cfg, "preconditioner", "sobolev")
    if name == "sobolev":
        return SobolevPreconditioner(problem, solver_cfg.sobolev_alpha)
    if name == "none":
        return IdentityPreconditioner(problem)
    raise ConfigError(f"solver.preconditioner = {name!r}: choose one of {CHOICES['solver', 'preconditioner']}")


def make_stepper(problem, solver_cfg):
    """The step rule configured in `solver_cfg.method` for `problem`
    (allowed values: config.CHOICES)."""
    name = getattr(solver_cfg, "method", "gd")
    if name != "gd":
        raise ConfigError(f"solver.method = {name!r}: choose one of {CHOICES['solver', 'method']}")
    precond = make_preconditioner(problem, solver_cfg)
    return GradientDescent(problem, precond, solver_cfg.learning_rate,
                           getattr(solver_cfg, "max_step_fraction", 0.0))


def relax(verts0, tris, boundary_idx, mask, solver_cfg, obstacle_cfg=None,
          start_iter=0, stop_iter=None, V_target=None, diag=None, defects=(), roughness=None, quasi=None,
          *, periodic=None, _topology=None):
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

    start_iter/stop_iter let the driver run the relaxation in segments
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

    `periodic` (optional strip.Periodicity): the seam pairs of the periodic
    strip (MeshConfig.geometry = "strip"); None for the droplet.

    `diag` (optional dict): after every iteration `diag["force"]` holds the
    force the liquid exerts on the sphere (3-vector, same units as the energy
    gradient), see the "force on the sphere" comment in the loop. The work
    counters diag["evaluations"] (energy + gradient evaluations) and
    diag["precond_solves"] (sparse preconditioner solves) are increased by
    what this call does, so a dict kept across relax() calls holds the totals
    of the run."""

    if verts0.dtype != np.float64 and not _fast.use_native_kernels():
        # Keep NumPy promotion rules, including the out-of-place position update.
        yield from _fast.native_iterations(relax(
            verts0, tris, boundary_idx, mask, solver_cfg, obstacle_cfg, start_iter, stop_iter,
            V_target, diag, defects, roughness, quasi, periodic=periodic,
        ))
        return

    problem = DropletProblem(verts0, tris, boundary_idx, solver_cfg, obstacle_cfg, V_target,
                             defects=defects, roughness=roughness, native=_fast.use_native_kernels(),
                             topology=_topology, periodic=periodic)
    stepper = make_stepper(problem, solver_cfg)
    stop_iter = solver_cfg.n_iterations if stop_iter is None else stop_iter
    n_iters = max(solver_cfg.n_iterations, 1)
    work0 = (0, 0) if diag is None else (diag.get("evaluations", 0), diag.get("precond_solves", 0))

    def count_work():
        if diag is not None:
            diag["evaluations"] = work0[0] + problem.n_evaluations
            diag["precond_solves"] = work0[1] + stepper.precond.n_solves

    verts = verts0.copy()
    if periodic is not None:
        periodic.sync(verts)
    if problem.has_base:
        problem.embedder.apply(verts)
    if start_iter == 0:
        sphere_center = sphere_center_at(obstacle_cfg, 0.0) if problem.use_obstacle else None
        A_start = area_and_grad(verts, tris)[2][problem.lv_mask].sum()
        yield 0, verts.copy(), float(A_start), problem.V0, sphere_center, None

    for i in range(start_iter + 1, stop_iter + 1):
        # -- where the sphere stands in this iteration
        if quasi is not None and quasi.converged_now:
            quasi.advance(verts)          # previous iteration was a recorded frame
            if quasi.finished:
                return
            stepper.reset()               # the sphere moves on: a new minimization problem
        sphere_center = None
        if problem.use_obstacle:
            sphere_center = (quasi.center() if quasi is not None
                             else sphere_center_at(obstacle_cfg, i / n_iters))

        # -- energy gradient of the current state
        ev = problem.evaluate(verts, sphere_center, i)
        count_work()
        if diag is not None:
            diag["force"] = ev.F_sphere.copy()
        state = (ev.A, ev.V, sphere_center, ev.wetted_loop)

        # -- converged?
        if np.linalg.norm(ev.gE[mask]) < solver_cfg.grad_tol:
            if quasi is None:
                yield (i, verts.copy(), *state)
                return
            # quasi-static: the raw gradient has vanished, this step is converged
            quasi.observe(verts, ev.F_sphere, 0.0, True, ev.A, sphere_center, ev.wetted_loop)
            yield (i, verts.copy(), *state)
            continue

        # -- step, then constraints and mesh maintenance
        verts, step_max = stepper.step(verts, ev)
        count_work()
        verts, moved = problem.post_step(verts, i, ev, sphere_center)
        if moved:
            stepper.reset()

        if quasi is not None:
            # net force on the liquid parallel to the substrate: the sum of the
            # (projected, on the strip folded) gradient over all vertices, of
            # the state before the step. Not z: the gradient keeps parts that
            # constraints hold (contact line and base on z = 0, the interior of
            # a wetted patch placed by smoothing), so its z sum does not vanish
            # at equilibrium
            status = quasi.observe(verts, ev.F_sphere, step_max, False, ev.A, sphere_center, ev.wetted_loop,
                                   imbalance=lambda: ev.gE[:, :2].sum(axis=0))
            if status == "rollback":
                # step did not converge: back to the last converged state, smaller step
                verts = quasi.rollback()
                stepper.reset()
                continue

        yield (i, verts.copy(), *state)
