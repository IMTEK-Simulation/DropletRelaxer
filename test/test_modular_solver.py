"""The pieces of the modular solver (solver.py): the Stepper interface, the
`moved` signal of DropletProblem.post_step, the preconditioner choice, the
validation of solver.method / solver.preconditioner (config.CHOICES) and the
work counters. That the refactored gradient descent reproduces the old
trajectories bit for bit is checked by tools/characterize.py and the
reference runs."""
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from DropletRelaxer.config import CHOICES, Config, ConfigError, ObstacleConfig, SolverConfig, loads
from DropletRelaxer.mesh import build_dof_mask, make_disk_cone
from DropletRelaxer.problem import DropletProblem
from DropletRelaxer.solver import make_stepper, relax
from DropletRelaxer.steppers import GradientDescent, Stepper


def _cone(n_rings=3):
    v, t, b = make_disk_cone(n_rings, 1.0, 0.8)
    return v, t, b, build_dof_mask(len(v), b)


def _problem(solver_cfg, obstacle_cfg=None, native=True):
    v, t, b, _ = _cone()
    return v, DropletProblem(v, t, b, solver_cfg, obstacle_cfg, native=native)


# -- Stepper interface ---------------------------------------------------------

def test_stateless_stepper_contract():
    s = Stepper()
    assert s.get_state() == {}
    s.set_state({})                      # what a checkpoint of a stateless stepper holds
    s.reset()
    with pytest.raises(ValueError, match="unexpected stepper state"):
        s.set_state({"history": [1.0]})  # e.g. a checkpoint of another method
    with pytest.raises(NotImplementedError):
        s.step(None, None)


def test_make_stepper_builds_gradient_descent(backend):
    v, problem = _problem(SolverConfig(), native=backend == "native")
    stepper = make_stepper(problem, SolverConfig(learning_rate=0.1, max_step_fraction=0.2))
    assert isinstance(stepper, GradientDescent) and stepper.name == "gd"
    assert (stepper.learning_rate, stepper.max_step_fraction) == (0.1, 0.2)
    assert stepper.get_state() == {}


def test_gradient_descent_step_reports_its_largest_move(backend):
    # step_max is the largest vertex displacement of the step; the contact
    # line stays in the substrate plane.
    v, problem = _problem(SolverConfig(), native=backend == "native")
    stepper = make_stepper(problem, SolverConfig(max_step_fraction=0.2))
    ev = problem.evaluate(v.copy(), None, 1)
    new, step_max = stepper.step(v.copy(), ev)
    assert step_max > 0
    assert step_max == pytest.approx(np.linalg.norm(new - v, axis=1).max(), rel=1e-12)
    assert np.all(new[problem.boundary_idx, 2] == 0.0)


# -- post_step: moved signal ---------------------------------------------------

def _no_contact():
    return SimpleNamespace(wet=None, terms={})


def test_post_step_reports_no_move_on_a_plain_iteration(backend):
    v, problem = _problem(SolverConfig(tangential_smoothing_every=10), native=backend == "native")
    out, moved = problem.post_step(v.copy(), 7, _no_contact(), None)
    assert not moved and np.array_equal(out, v)


def test_post_step_reports_tangential_smoothing(backend):
    v, problem = _problem(SolverConfig(tangential_smoothing_every=10), native=backend == "native")
    out, moved = problem.post_step(v.copy(), 20, _no_contact(), None)
    assert moved and not np.array_equal(out, v)


def test_post_step_reports_a_wetted_patch(backend):
    # Vertices on the sphere are regularized and snapped back onto it every
    # iteration, so a step taken with a wetted patch is always followed by a move.
    v, problem = _problem(SolverConfig(tangential_smoothing_every=0), ObstacleConfig(radius=0.3),
                          native=backend == "native")
    apex = int(np.argmax(v[:, 2]))
    wet = np.zeros(len(v), bool)
    wet[apex] = True
    center = v[apex] + np.array([0.0, 0.0, 0.5])        # apex 0.5 below the centre, radius 0.3
    out, moved = problem.post_step(v.copy(), 7, SimpleNamespace(wet=wet, terms={}), center)
    assert moved
    assert np.linalg.norm(out[apex] - center) == pytest.approx(0.3, rel=1e-12)


# -- preconditioner choice -----------------------------------------------------

def test_no_preconditioner_equals_sobolev_with_zero_alpha(backend):
    # (I + 0 L)^-1 g = g: the factorized identity must not change a bit.
    v, t, b, mask = _cone()

    def run(**kw):
        cfg = SolverConfig(n_iterations=40, learning_rate=0.02, **kw)
        return list(relax(v.copy(), t, b, mask, cfg))

    a, c = run(preconditioner="sobolev", sobolev_alpha=0.0), run(preconditioner="none")
    assert len(a) == len(c) == 41
    for x, y in zip(a, c):
        assert np.array_equal(x[1], y[1]) and x[2] == y[2] and x[3] == y[3]


@pytest.mark.slow
def test_no_preconditioner_reaches_the_same_equilibrium():
    # Without Sobolev smoothing the stable learning rate is smaller, but the
    # minimum is the same: the spherical cap of the volume and contact angle.
    from runhelpers import cap_prediction, scaled_setup, static_cfg

    def final(preconditioner, lr):
        cfg = static_cfg(90.0, n_iter=3000)
        cfg.solver.preconditioner, cfg.solver.learning_rate = preconditioner, lr
        v, t, b, mask, V0 = scaled_setup(cfg)
        last = list(relax(v.copy(), t, b, mask, cfg.solver, None, V_target=V0))[-1]
        verts = last[1]
        return np.linalg.norm(verts[b, :2], axis=1).mean(), verts[:, 2].max(), last[2], last[3]

    a_s, h_s, A_s, V_s = final("sobolev", 0.25)
    a_n, h_n, A_n, V_n = final("none", 0.05)
    _, a0, h0, _ = cap_prediction(V_n, 90.0)
    assert a_n == pytest.approx(a0, rel=5e-3) and h_n == pytest.approx(h0, rel=5e-3)
    assert a_n == pytest.approx(a_s, rel=2e-3) and h_n == pytest.approx(h_s, rel=2e-3)
    assert A_n == pytest.approx(A_s, rel=1e-4) and V_n == pytest.approx(V_s, rel=1e-4)


# -- solver.method / solver.preconditioner validation --------------------------

def test_choices_have_defaults_among_them():
    cfg = Config()
    for (group, name), allowed in CHOICES.items():
        assert getattr(getattr(cfg, group), name) in allowed


@pytest.mark.parametrize("key, value", [("method", "lbfgs"), ("preconditioner", "jacobi")])
def test_unknown_choice_is_a_config_error_at_load_time(key, value):
    with pytest.raises(ConfigError, match=rf"solver\.{key} = '{value}': choose one of"):
        loads(f'[solver]\n{key} = "{value}"\n')
    with pytest.raises(ConfigError, match=rf"solver\.{key}"):
        loads("", [f'solver.{key}="{value}"'])


def test_make_stepper_rejects_unknown_choices():
    # Configs built in code bypass the loader; the factory refuses them too.
    v, problem = _problem(SolverConfig())
    with pytest.raises(ConfigError, match="solver.method"):
        make_stepper(problem, SolverConfig(method="newton"))
    with pytest.raises(ConfigError, match="solver.preconditioner"):
        make_stepper(problem, SolverConfig(preconditioner="jacobi"))


def test_cli_rejects_unknown_choice_before_writing_a_file(tmp_path):
    out = tmp_path / "run.vtkhdf"
    for cmd in (["run", "-o", str(out)], ["show-config"]):
        r = subprocess.run([sys.executable, "-m", "DropletRelaxer.cli", *cmd, "--set", 'solver.preconditioner="x"'],
                           capture_output=True, text=True, cwd=tmp_path)
        assert r.returncode == 2 and "solver.preconditioner" in r.stderr, cmd
    assert not out.exists()


# -- work counters -------------------------------------------------------------

@pytest.mark.parametrize("preconditioner, solves", [("sobolev", 1), ("none", 0)])
def test_relax_counts_its_work(preconditioner, solves):
    # Gradient descent: one evaluation and one preconditioner solve per
    # iteration; the counters of a dict kept across relax() calls add up.
    v, t, b, mask = _cone()
    cfg = SolverConfig(n_iterations=30, learning_rate=0.02, preconditioner=preconditioner)
    diag = {}
    out = list(relax(v.copy(), t, b, mask, cfg, stop_iter=10, diag=diag))
    assert diag["evaluations"] == 10 and diag["precond_solves"] == 10 * solves
    list(relax(out[-1][1], t, b, mask, cfg, start_iter=10, diag=diag))
    assert diag["evaluations"] == 30 and diag["precond_solves"] == 30 * solves


def test_relax_counts_the_converged_evaluation():
    # The evaluation that meets grad_tol counts, but no step (no solve) follows.
    v, t, b, mask = _cone()
    diag = {}
    list(relax(v, t, b, mask, SolverConfig(n_iterations=100, grad_tol=1e30), diag=diag))
    assert diag["evaluations"] == 1 and diag["precond_solves"] == 0


def test_driver_reports_the_work_of_the_whole_run():
    # Counted across remeshes (several relax() calls): one evaluation and one
    # solve per iteration of gradient descent.
    from DropletRelaxer.driver import Driver
    from test_driver import short_cfg

    res = Driver(short_cfg()).run()
    assert res["remeshes"] > 0
    assert res["evaluations"] == res["precond_solves"] == res["iteration"] == 430
