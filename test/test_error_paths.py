"""Error paths of the solver: every reason for `SolverDiverged` is triggered on
purpose, on both kernel backends, and the exception carries the iteration, a
plain-language reason and the per-term force sizes (solver.py)."""
import numpy as np
import pytest

from DropletRelaxer.config import ObstacleConfig, SolverConfig
from DropletRelaxer.energy import volume_and_grad
from DropletRelaxer.mesh import build_dof_mask, make_disk_cone, make_hemisphere
from DropletRelaxer.solver import SolverDiverged, relax


def _cone(n_rings=4):
    v, t, b = make_disk_cone(n_rings, 1.0, 0.8)
    return v, t, b, build_dof_mask(len(v), b)


def _run(verts, tris, ring, mask, solver_cfg, obstacle_cfg=None, V_target=None):
    """Drives relax() and returns (yielded iterations, the SolverDiverged raised)."""
    seen = []
    with pytest.raises(SolverDiverged) as info:
        for out in relax(verts, tris, ring, mask, solver_cfg, obstacle_cfg, V_target=V_target):
            seen.append(out[0])
    return seen, info.value


def test_volume_out_of_range(backend):
    v, t, b, mask = _cone()
    V = volume_and_grad(v, t)[0]
    seen, err = _run(v, t, b, mask, SolverConfig(n_iterations=5), V_target=3.0 * V)
    assert seen == [0]                     # the start state is yielded, then iteration 1 fails
    assert err.iteration == 1
    assert "volume" in err.reason and "valid range" in err.reason
    assert {"area", "volume"} <= set(err.terms)
    assert all(np.isfinite(x) for x in err.terms.values())
    assert "iteration 1" in str(err)


def test_coordinates_explode(backend):
    v, t, b, mask = _cone()
    cfg = SolverConfig(n_iterations=5, learning_rate=1e9, max_step_fraction=0.0)
    seen, err = _run(v, t, b, mask, cfg)
    assert seen == [0]
    assert err.iteration == 1
    assert err.reason.startswith("coordinates exploded")


def test_non_finite_coordinates(backend):
    # An infinite step makes coordinates inf/nan while the volume of the
    # previous state is still fine, so the non-finite check (not the volume
    # check) is what stops the run.
    v, t, b, mask = _cone()
    cfg = SolverConfig(n_iterations=5, learning_rate=float("inf"), max_step_fraction=0.0)
    with np.errstate(invalid="ignore", over="ignore"):
        seen, err = _run(v, t, b, mask, cfg)
    assert seen == [0]
    assert err.iteration == 1
    assert err.reason == "non-finite coordinates"


def _overwrapping_cap(theta_max_deg=140.0, theta_wet_deg=125.0, n_theta=14, n_phi=24):
    """Open spherical cap around a unit sphere centred at `center`, reaching
    theta_max past the equator and cut off by the substrate z = 0. Vertices up
    to theta_wet lie exactly on the sphere (wetted); the rest sit 10 % outside."""
    v, t, b = make_hemisphere(n_theta, n_phi, 1.0)
    theta = np.arccos(np.clip(v[:, 2], -1.0, 1.0)) * (theta_max_deg / 90.0)
    phi = np.arctan2(v[:, 1], v[:, 0])
    r = np.where(np.degrees(theta) <= theta_wet_deg + 1e-9, 1.0, 1.1)
    z0 = -np.cos(np.radians(theta_max_deg))
    v = np.column_stack([r * np.sin(theta) * np.cos(phi), r * np.sin(theta) * np.sin(phi), r * np.cos(theta)])
    v[b] = np.column_stack([np.sin(theta[b]) * np.cos(phi[b]), np.sin(theta[b]) * np.sin(phi[b]),
                            np.cos(theta[b])])  # ring exactly at z = 0 after the shift
    v[:, 2] += z0
    v[b, 2] = 0.0
    return v, t, b, build_dof_mask(len(v), b), np.array([0.0, 0.0, z0])


def test_surface_wrapping_around_the_sphere(backend):
    v, t, b, mask, center = _overwrapping_cap()
    obstacle = ObstacleConfig(enabled=True, radius=1.0, center_start=tuple(center), center_end=tuple(center),
                              wetting_enabled=True, wetting_snap_distance=1e-3)
    seen, err = _run(v, t, b, mask, SolverConfig(n_iterations=5), obstacle)
    assert seen == [0]
    assert err.iteration == 1
    assert "wrapping around the sphere" in err.reason
    assert err.terms["wetted_vertices"] > obstacle.wetting_min_patch_vertices


def test_moderate_wetted_cap_does_not_count_as_wrapping(backend):
    # Counterpart of the test above: a patch reaching only ~63 deg (< 115 deg)
    # must not raise. (Not closer to 90 deg: a loop near the sphere's equator
    # is deliberately dropped as ambiguous, wetting._orient_wetted_loop.)
    v, t, b, mask, center = _overwrapping_cap(theta_max_deg=110.0, theta_wet_deg=70.0)
    obstacle = ObstacleConfig(enabled=True, radius=1.0, center_start=tuple(center), center_end=tuple(center),
                              wetting_enabled=True, wetting_snap_distance=1e-3)
    out = list(relax(v, t, b, mask, SolverConfig(n_iterations=1), obstacle))
    assert [o[0] for o in out] == [0, 1]
    assert out[1][5] is not None   # a wetted contact loop exists


# -- the driver around a divergence --------------------------------------------------


def _diverging_cfg():
    from test_driver import short_cfg
    cfg = short_cfg(n_iterations=50)
    cfg.mesh.remesh_enabled = False
    cfg.solver.learning_rate = 1e9        # the first step throws the mesh far away
    cfg.solver.max_step_fraction = 0.0
    cfg.output.checkpoint_every = 10
    return cfg


def test_driver_keeps_the_last_valid_state_on_divergence(tmp_path, backend):
    from DropletRelaxer.driver import Driver
    from DropletRelaxer.io.reader import RunFile
    from DropletRelaxer.io.writer import H5Writer
    from test_driver import Recorder

    path = tmp_path / "run.vtkhdf"
    rec = Recorder()
    res = Driver(_diverging_cfg(), sinks=[rec, H5Writer(str(path))]).run()

    # the run ends cleanly with the start state (iteration 0) as the last valid one
    assert rec.status.reason == "diverged" and rec.status.iteration == 0
    assert res["iteration"] == 0 and np.isfinite(res["verts"]).all() and np.isfinite(res["energy"])
    diverged = [e for e in rec.events if e.kind == "diverged"]
    assert len(diverged) == 1 and diverged[0].iteration == 1
    assert "coordinates exploded" in diverged[0].message
    assert rec.frames[-1].iteration == 0 and np.isfinite(rec.frames[-1].verts).all()

    # ... and the run file says so, with a usable restart point
    with RunFile(str(path)) as rf:
        assert rf.status == "diverged"
        assert [e["kind"] for e in rf.events()] == ["diverged"]
        assert all(np.isfinite(f.verts).all() for f in rf.frames())
        ck = rf.checkpoint()
        assert ck["iteration"] == 0 and np.isfinite(ck["verts"]).all()


def test_cli_reports_divergence_in_run_file_and_exit_status(tmp_path):
    from DropletRelaxer import cli
    from DropletRelaxer.config import dumps
    from DropletRelaxer.io.reader import RunFile

    scen, out = tmp_path / "s.toml", tmp_path / "run.vtkhdf"
    scen.write_text(dumps(_diverging_cfg()))
    assert cli.main(["run", str(scen), "-o", str(out), "--quiet"]) == cli.EXIT_DIVERGED == 3
    with RunFile(str(out)) as rf:
        assert rf.status == "diverged"
    # a restart from the last valid state diverges again: same exit status
    assert cli.main(["restart", str(out), "--quiet"]) == 3
    # ... while a sound run exits with 0
    good = _diverging_cfg()
    good.solver.learning_rate, good.solver.max_step_fraction = 0.25, 0.3
    scen.write_text(dumps(good))
    assert cli.main(["run", str(scen), "-o", str(tmp_path / "ok.vtkhdf"), "--quiet"]) == 0
