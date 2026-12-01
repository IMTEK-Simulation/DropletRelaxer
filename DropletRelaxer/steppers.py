"""Step rules: how the solver turns an energy gradient into new vertex
positions.

A stepper gets the state and its `problem.Evaluation` and returns the moved
vertices. Everything else -- the energy and its gradient
(`DropletProblem.evaluate`), the constraints and mesh maintenance after the
step (`DropletProblem.post_step`), the sphere motion and the stopping rules --
is shared by all step rules (`solver.relax`).

Interface (`Stepper`):
  step(verts, ev)        -> (verts, step_max): new positions (the array may be
                            updated in place) and the largest vertex move
  reset()                   forget everything remembered from previous steps;
                            called when the state was changed by something
                            else (mesh maintenance, sphere moved on, rollback)
  get_state()/set_state()   what a checkpoint must hold so that a restart
                            continues bit for bit (a dict of plain values)
"""

import numpy as np

from .energy import row_norm


class Stepper:
    """Base class: a stateless step rule."""

    name = "stepper"

    def step(self, verts, ev):
        raise NotImplementedError

    def reset(self):
        pass

    def get_state(self):
        return {}

    def set_state(self, state):
        if state:
            raise ValueError(f"{self.name}: unexpected stepper state {state!r}")


class GradientDescent(Stepper):
    """Preconditioned gradient descent with a fixed step length and a
    per-vertex trust region:

        x <- x - eta * P^-1 gE,   each vertex's move capped at
        max_step_fraction * (its shortest incident edge, at least a quarter
        of the median edge length).

    P is the preconditioner (`preconditioner.py`). The contact line moves
    in the substrate plane only and the base interior is placed by the
    ring, so those components of the direction are zeroed; the contact
    line's z is reset to 0 after the update against numerical drift."""

    name = "gd"

    def __init__(self, problem, precond, learning_rate, max_step_fraction=0.0):
        self.problem, self.precond = problem, precond
        self.learning_rate = learning_rate
        self.max_step_fraction = max_step_fraction

    def step(self, verts, ev):
        problem = self.problem
        boundary_idx, fast = problem.boundary_idx, problem.fast
        max_step_frac = self.max_step_fraction

        # Sobolev smoothing: (I + alpha*L)^-1 * gradient, componentwise
        g_smooth = self.precond.apply(ev.gE)
        if problem.periodic is not None:
            problem.constrain_direction(g_smooth, ev)   # the smoothing spreads into constrained directions

        if fast is None:
            g_smooth[boundary_idx, 2] = 0.0
            if problem.has_base:
                g_smooth[problem.base_int] = 0.0  # base interior is placed by the ring, not by forces

            step = self.learning_rate * g_smooth
            if max_step_frac > 0:
                # Trust region: cap each vertex's move at a fraction of its
                # own shortest incident edge (see SolverConfig.max_step_fraction).
                el = row_norm(verts[problem.e0] - verts[problem.e1])
                shortest = np.full(problem.n_verts, np.inf)
                shortest[problem.verts_with_edges] = np.minimum.reduceat(el[problem.eid_sorted], problem.starts)
                floor = 0.25 * np.median(el)  # a degenerate edge must not freeze its vertex
                cap = max_step_frac * np.maximum(shortest, floor)
                size = row_norm(step)
                step *= np.minimum(1.0, cap / np.maximum(size, 1e-300))[:, None]
            step_max = float(row_norm(step).max())

            verts = verts - step
            verts[boundary_idx, 2] = 0.0  # correct numerical drift

        else:
            step_max = fast.take_step(verts, g_smooth, self.learning_rate, max_step_frac)
        return verts, step_max
