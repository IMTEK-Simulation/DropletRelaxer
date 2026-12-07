"""How relax() and the driver end a relaxation other than by the iteration
budget: convergence of the gradient (solver.grad_tol) and the adaptive
quasi-static rollback (solver.py, quasistatic.py)."""
import numpy as np
import pytest

from DropletRelaxer.config import SolverConfig
from DropletRelaxer.mesh import build_dof_mask, make_disk_cone
from DropletRelaxer.solver import relax


def _cone(n_rings=3):
    v, t, b = make_disk_cone(n_rings, 1.0, 0.8)
    return v, t, b, build_dof_mask(len(v), b)


def test_grad_tol_ends_relax_with_the_converged_state():
    # With a tolerance above any gradient the first iteration is already
    # converged: relax() yields that state unchanged and returns, long before
    # the iteration budget.
    v, t, b, mask = _cone()
    out = list(relax(v, t, b, mask, SolverConfig(n_iterations=100, grad_tol=1e30)))
    assert [o[0] for o in out] == [0, 1]
    assert np.array_equal(out[1][1], v)


def test_grad_tol_stops_a_real_relaxation_early():
    # Scaled sessile drop (the setup of the driver): with grad_tol = 0.1 the
    # gradient criterion ends the run after a few hundred of 6000 iterations,
    # and a tighter tolerance needs more iterations.
    from runhelpers import scaled_setup, static_cfg

    def last_iteration(tol):
        cfg = static_cfg(90.0, n_iter=6000)
        cfg.solver.grad_tol = tol
        v, t, b, mask, V0 = scaled_setup(cfg)
        out = list(relax(v.copy(), t, b, mask, cfg.solver, None, V_target=V0))
        assert abs(out[-1][3] - V0) / V0 < 0.05   # penalty formulation: a few % volume deficit
        return out[-1][0]

    loose, tight = last_iteration(1.0), last_iteration(0.1)
    assert 0 < loose < tight < 6000


def test_driver_ends_the_run_when_the_gradient_has_converged():
    from DropletRelaxer import driver as D
    from test_driver import Recorder, short_cfg

    cfg = short_cfg(n_iterations=200)
    cfg.mesh.remesh_enabled = False
    cfg.solver.grad_tol = 1e30
    calls = []
    orig = D.relax

    def counting(*a, **k):
        calls.append(k.get("start_iter"))
        return orig(*a, **k)

    rec = Recorder()
    D.relax = counting
    try:
        res = D.Driver(cfg, sinks=[rec]).run()
    finally:
        D.relax = orig
    assert len(calls) == 1
    assert res["iteration"] == 1 and rec.status.reason == "finished"


def test_adaptive_rollback_restores_the_last_converged_state():
    import DropletRelaxer.analysis as M
    from DropletRelaxer.quasistatic import QuasiStatic
    from runhelpers import scaled_setup, static_cfg

    cfg = static_cfg(90.0, sphere=True)
    cfg.obstacle.center_start = (0.0, 0.0, 125.0)
    cfg.obstacle.center_end = (2.0, 0.0, 125.0)
    q_ = cfg.quasi
    q_.adaptive, q_.step, q_.min_step_factor = True, 1.0, 0.25
    q_.min_iter_per_step, q_.check_every, q_.max_iter_per_step = 10, 10, 20
    q_.tol_energy = q_.tol_force = q_.tol_step = 0.0          # never converges: every step times out
    verts, tris, b, mask, V0 = scaled_setup(cfg)
    q = QuasiStatic(cfg.quasi, cfg.obstacle, cfg.solver.gamma_lv, V0)
    q.energy_fn = lambda v, A, c, w: M.surface_free_energy(cfg, v, tris, b, A, c, w)

    restored = []
    orig_rollback = q.rollback

    def recording_rollback():
        saved = q.ckpt[1].copy()
        out = orig_rollback()
        restored.append((saved, out.copy(), q.delta))
        return out

    q.rollback = recording_rollback
    yielded, frames = [], []
    for i, v, A, V, c, w in relax(verts.copy(), tris, b, mask, cfg.solver, cfg.obstacle, start_iter=0,
                                  stop_iter=200, V_target=V0, diag={}, quasi=q):
        yielded.append((i, v))
        if q.converged_now:
            frames.append((i, v))

    assert q.rollbacks >= 1 and restored
    saved, out, delta = restored[0]
    assert np.array_equal(saved, out)              # back to the state of the last recorded frame
    assert np.array_equal(out, frames[0][1])
    assert delta == pytest.approx(0.5)             # step halved
    # the iteration that triggered the rollback is not yielded; the next one starts from `out`
    its = [i for i, _ in yielded]
    assert len(its) < its[-1] + 1


def test_grad_tol_ends_every_quasi_static_step():
    # Quasi-static: a vanishing gradient converges the current step at once (no
    # energy/force/move history needed); the sphere then moves on, and the run
    # records one frame per step, each after a single iteration.
    from DropletRelaxer.driver import Driver
    from test_driver import Recorder

    from DropletRelaxer.config import Config
    cfg = Config()
    cfg.roughness.enabled = False
    cfg.solver.grad_tol = 1e30
    cfg.solver.n_iterations = 1000
    cfg.obstacle.center_start = (0.0, 0.0, 125.0)
    cfg.obstacle.center_end = (3.0, 0.0, 125.0)
    cfg.quasi.step = 1.0
    rec = Recorder()
    out = Driver(cfg, sinks=[rec]).run()
    assert rec.status.reason == "finished"
    assert [round(f.sphere_center[0], 9) for f in rec.frames] == [0.0, 1.0, 2.0, 3.0]
    assert all(f.step_iters == 1 and f.converged for f in rec.frames)
    assert out["quasi_frames"] == 4 and out["iteration"] == 4
