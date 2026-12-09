"""Run file: round trip, VTKHDF bookkeeping, restart, CLI."""
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

from DropletRelaxer.driver import Driver
from DropletRelaxer.io import NullSink
from DropletRelaxer.io.reader import RunFile
from DropletRelaxer.io.writer import H5Writer
from DropletRelaxer.config import ConfigError, dumps, loads
from test_driver import Recorder, short_cfg


def assert_frames_equal(a, b):
    for name in ("index", "iteration", "x", "epoch", "energy", "area", "volume", "gap", "step_iters", "converged"):
        va, vb = getattr(a, name), getattr(b, name)
        assert va == vb or (np.isnan(va) and np.isnan(vb)), name
    for name in ("verts", "tris", "boundary_idx", "force", "com", "com_offset_xy", "curvature"):
        assert np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True), name
    for name in ("wetted_loop", "sphere_center"):
        va, vb = getattr(a, name), getattr(b, name)
        assert (va is None and vb is None) or np.array_equal(va, vb), name


def cfg_with_checkpoints():
    cfg = short_cfg()
    cfg.output.checkpoint_every = 100
    return cfg


def test_round_trip(tmp_path):
    path = tmp_path / "run.vtkhdf"
    rec = Recorder()
    Driver(cfg_with_checkpoints(), sinks=[rec, H5Writer(str(path), viewer_table={"colormap": "viridis"})]).run()
    with RunFile(str(path)) as rf:
        assert len(rf) == len(rec.frames) and rf.status == "finished"
        for a, b in zip(rec.frames, rf.frames()):
            assert_frames_equal(a, b)
        s = rf.series()
        assert np.array_equal(s["energy"], [f.energy for f in rec.frames])
        assert s["force"].shape == (len(rec.frames), 3)
        assert rf.viewer_table() == {"colormap": "viridis"}
        cfg, _ = rf.config()
        assert cfg == cfg_with_checkpoints()           # the config as given, not the scaled one
        info = rf.run_info()
        assert info.mesh_scale == rec.run.mesh_scale and info.config == rec.run.config
        ev = rf.events()
        assert [e["kind"] for e in ev] == ["remesh"] * len([e for e in rec.events if e.kind == "remesh"])
        assert rf.checkpoint()["iteration"] == 430
        assert "frames" in rf.describe()
    # VTKHDF bookkeeping: per-step offsets are consistent with the counts
    with h5py.File(path) as f:
        st, v = f["VTKHDF/Steps"], f["VTKHDF"]
        n = st.attrs["NSteps"]
        assert np.array_equal(st["PointOffsets"][:], np.r_[0, np.cumsum(v["NumberOfPoints"][:])[:-1]])
        cells = v["Polygons/NumberOfCells"][:]
        assert np.array_equal(st["CellOffsets"][:, 2], np.r_[0, np.cumsum(cells)[:-1]])
        assert v["Polygons/Offsets"].shape[0] == cells.sum() + n
        assert v["FieldData/sphere_center"].shape == (n, 3)


class Kill(NullSink):
    """Aborts the run like a wall-time kill (no final frame or checkpoint)."""

    def __init__(self, at):
        self.at = at

    def tick(self, i, progress, eta):
        if i >= self.at:
            raise KeyboardInterrupt


def test_restart_after_kill_reproduces_uninterrupted_run(tmp_path):
    rec_full = Recorder()
    full = Driver(cfg_with_checkpoints(), sinks=[rec_full]).run()

    path = str(tmp_path / "run.vtkhdf")
    writer = H5Writer(path)
    with pytest.raises(KeyboardInterrupt):
        Driver(cfg_with_checkpoints(), sinks=[writer, Kill(370)]).run()
    writer.f.close()                              # what the OS does to a killed process
    with RunFile(path) as rf:
        assert rf.status == "running"
        ck = rf.checkpoint()
        cfg, table = rf.config()
        assert ck["iteration"] == 200 and len(rf) > ck["scalars"]["n_frames"]   # frames past the checkpoint
    res = Driver(cfg, sinks=[H5Writer(path, append=True)], restart=ck).run()
    assert np.array_equal(res["verts"], full["verts"]) and res["energy"] == full["energy"]
    assert res["remeshes"] == full["remeshes"]
    # the work counters continue from the checkpoint
    assert (res["evaluations"], res["precond_solves"]) == (full["evaluations"], full["precond_solves"]) == (430, 430)
    with RunFile(path) as rf:
        assert rf.status == "finished" and len(rf) == len(rec_full.frames)
        for a, b in zip(rec_full.frames, rf.frames()):
            assert_frames_equal(a, b)
        assert [e["iteration"] for e in rf.events()] == [e.iteration for e in rec_full.events if e.kind == "remesh"]


def test_restart_with_more_iterations_continues(tmp_path):
    path = str(tmp_path / "run.vtkhdf")
    Driver(cfg_with_checkpoints(), sinks=[H5Writer(path)]).run()
    longer = cfg_with_checkpoints()
    longer.solver.n_iterations = 600
    full = Driver(longer).run()
    with RunFile(path) as rf:
        cfg, _ = rf.config(["solver.n_iterations=600"])
        ck = rf.checkpoint()
        with pytest.raises(ConfigError, match="cannot change at a restart"):
            rf.config(["solver.contact_angle_deg=30"])
    res = Driver(cfg, sinks=[H5Writer(path, append=True)], restart=ck).run()
    # The sphere-free schedule does not depend on n_iterations, so the
    # continued run equals one that was given 600 iterations from the start.
    assert np.array_equal(res["verts"], full["verts"])


def test_quasistatic_state_round_trip():
    from types import SimpleNamespace

    from DropletRelaxer.quasistatic import QuasiStatic
    q = SimpleNamespace(step=0.1, min_step_factor=0.125, adaptive=True, min_iter_per_step=1, max_iter_per_step=5,
                        check_every=1, tol_energy=1e-6, tol_force=1e-6, tol_step=1e-6, tol_balance=0.0)
    o = SimpleNamespace(center_start=(0.0, 0.0, 1.0), center_end=(1.0, 0.0, 1.0))
    a = QuasiStatic(q, o, 1.0, 1.0)
    a.energy_fn = lambda *args: 1.0
    v = np.zeros((4, 3))
    a.observe(v, np.ones(3), 0.0, True, 1.0, None, None)
    a.advance(v + 1.0)
    a.observe(v, np.ones(3) * 2, 0.5, False, 1.0, None, None)
    import json
    state, ck = a.get_state()
    state = json.loads(json.dumps(state))
    b = QuasiStatic(q, o, 1.0, 1.0)
    b.set_state(state, ck)
    for k in QuasiStatic._STATE:
        assert getattr(a, k) == getattr(b, k), k
    assert np.array_equal(a.prev_F, b.prev_F) and a.ckpt[0] == b.ckpt[0] and np.array_equal(a.ckpt[1], b.ckpt[1])


def test_cli_run_info_restart(tmp_path):
    scen = tmp_path / "s.toml"
    cfg = short_cfg()
    cfg.solver.n_iterations = 200
    scen.write_text(dumps(cfg))
    out = str(tmp_path / "s.vtkhdf")
    cli = [sys.executable, "-m", "DropletRelaxer.cli"]
    subprocess.run(cli + ["run", str(scen), "-o", out, "-q"], check=True, capture_output=True)
    again = subprocess.run(cli + ["run", str(scen), "-o", out, "-q"], capture_output=True, text=True)
    assert again.returncode != 0 and "exists" in again.stderr
    info = subprocess.run(cli + ["info", out], check=True, capture_output=True, text=True).stdout
    assert "status: finished" in info and "checkpoint at iteration 200" in info
    subprocess.run(cli + ["restart", out, "-q", "--set", "solver.n_iterations=300"], check=True, capture_output=True)
    with RunFile(out) as rf:
        assert rf.series()["iteration"][-1] == 300
        assert loads(rf.config_text())[0].solver.n_iterations == 200    # the stored scenario is unchanged
    assert os.path.getsize(out) > 0


def test_follow_reads_a_file_while_it_is_written(tmp_path):
    """SWMR: a reader sees complete frames appear while another process writes."""
    import time
    scen = tmp_path / "s.toml"
    cfg = short_cfg()
    cfg.solver.n_iterations = 3000
    cfg.output.every = 50
    scen.write_text(dumps(cfg))
    out = tmp_path / "s.vtkhdf"
    proc = subprocess.Popen([sys.executable, "-m", "DropletRelaxer.cli", "run", str(scen), "-o", str(out), "-q"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    seen, rf, t0 = [], None, time.time()
    try:
        while time.time() - t0 < 120:
            if rf is None:
                try:
                    rf = RunFile(str(out), follow=True)
                except (OSError, KeyError):
                    time.sleep(0.05)
                    continue
            rf.refresh()
            n = len(rf)
            if n:
                f = rf.frame(n - 1)                   # the newest complete frame is fully readable
                assert len(f.curvature) == len(f.verts)
            if not seen or n != seen[-1]:
                seen.append(n)
            if rf.status != "running":
                break
            time.sleep(0.02)
    finally:
        proc.wait(timeout=120)
        if rf is not None:
            rf.close()
    assert proc.returncode == 0, proc.stderr.read()
    with RunFile(str(out)) as final:
        assert seen[-1] == len(final) and final.status == "finished"
    assert len(seen) > 2                              # watched the frame count grow


# -- reader edge cases ------------------------------------------------------------------

def _written(tmp_path, cfg=None, name="r.vtkhdf"):
    cfg = cfg if cfg is not None else short_cfg(n_iterations=200)
    path = str(tmp_path / name)
    d = Driver(cfg, sinks=[H5Writer(path)])
    d.run()
    return path, d


def test_frame_indexing_and_the_lazy_frame_sequence(tmp_path):
    path, _ = _written(tmp_path)
    with RunFile(path) as rf:
        n = len(rf)
        assert n >= 3
        assert_frames_equal(rf.frame(-1), rf.frame(n - 1))
        assert_frames_equal(rf.frame(-n), rf.frame(0))
        for k in (n, -n - 1):
            with pytest.raises(IndexError, match="out of range"):
                rf.frame(k)
        seq = rf.frames()
        assert len(seq) == n and [f.index for f in seq] == list(range(n))   # iteration stops at IndexError
        assert seq[1].iteration == rf.frame(1).iteration


def test_a_file_without_a_valid_checkpoint(tmp_path):
    path, _ = _written(tmp_path)
    with h5py.File(path, "r+") as f:
        f["DropletRelaxer/checkpoint"].attrs["current"] = -1
    with RunFile(path) as rf:
        assert rf.checkpoint() is None
        assert rf.describe().endswith("  no checkpoint")


def test_run_info_rebuilds_the_roughness_field_of_the_run(tmp_path):
    cfg = short_cfg(n_iterations=100)
    cfg.roughness.enabled = True
    path, d = _written(tmp_path, cfg)
    with RunFile(path) as rf:
        field = rf.run_info().roughness_field
        assert rf.run_info() is rf.run_info()                              # cached
    assert field is not None
    x = np.linspace(-60, 60, 37)
    X, Y = np.meshgrid(x, x)
    assert np.array_equal(field.delta_kappa(X, Y), d.roughness_field.delta_kappa(X, Y))
    path2, _ = _written(tmp_path, short_cfg(n_iterations=100), "plain.vtkhdf")
    with RunFile(path2) as rf:
        assert rf.run_info().roughness_field is None


def test_schema_markdown_table_lists_every_array():
    from DropletRelaxer.io import schema
    rows = schema.markdown_table().splitlines()
    assert rows[0].startswith("| Name | Location") and len(rows) == 2 + len(schema.ARRAYS)
    for a, row in zip(schema.ARRAYS, rows[2:]):
        assert row.startswith(f"| `{a.name}` |") and a.description in row
    assert "/VTKHDF/PointData" in schema.markdown_table() and "/DropletRelaxer/frames" in schema.markdown_table()


def test_ctrl_c_writes_a_checkpoint_and_the_restart_equals_the_uninterrupted_run(tmp_path):
    """End to end through the CLI: SIGINT (Ctrl-C) to a running `droplet-relax run`
    finishes the current iteration, writes a checkpoint and exits cleanly;
    `droplet-relax restart` then completes the run bit for bit like a run that
    was never interrupted."""
    import signal
    import time
    scen = tmp_path / "s.toml"
    cfg = short_cfg()
    cfg.solver.n_iterations = 3000
    cfg.output.every = 50
    scen.write_text(dumps(cfg))
    out = str(tmp_path / "s.vtkhdf")
    cli = [sys.executable, "-m", "DropletRelaxer.cli"]
    proc = subprocess.Popen(cli + ["run", str(scen), "-o", out, "-q"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    rf, t0 = None, time.time()
    try:
        while time.time() - t0 < 120:                 # past both remeshes (300, 360), then interrupt
            if rf is None:
                try:
                    rf = RunFile(out, follow=True)
                except (OSError, KeyError):
                    time.sleep(0.05)
                    continue
            rf.refresh()
            if len(rf) >= 10 or rf.status != "running":
                break
            time.sleep(0.02)
        assert rf is not None and rf.status == "running", "the run ended before it could be interrupted"
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
        if rf is not None:
            rf.close()
    assert proc.returncode == 0, err
    assert "SIGINT: finishing the current iteration and writing the checkpoint" in err
    with RunFile(out) as rf:
        assert rf.status == "stopped"
        stopped_at = rf.checkpoint()["iteration"]
        assert 360 < stopped_at < 3000 and rf.series()["iteration"][-1] == stopped_at

    done = subprocess.run(cli + ["restart", out, "-q"], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    rec = Recorder()
    full = Driver(cfg, sinks=[rec]).run()
    with RunFile(out) as rf:
        assert rf.status == "finished"
        last = rf.frame(-1)
        assert last.iteration == 3000 and np.array_equal(last.verts, full["verts"])
        assert last.energy == full["energy"]
        # The stop wrote one frame more than the uninterrupted run (at the stop
        # iteration), so later frames sit one position further in the file:
        # compare by iteration, not by frame number.
        from dataclasses import replace
        by_iteration = {f.iteration: f for f in rec.frames}
        extra = [f.iteration for f in rf.frames() if f.iteration not in by_iteration]
        assert extra == ([] if stopped_at in by_iteration else [stopped_at])
        assert len(rf) == len(rec.frames) + len(extra)
        for f in rf.frames():
            if f.iteration in by_iteration:
                ref = by_iteration[f.iteration]
                assert_frames_equal(ref, replace(f, index=ref.index))


def test_a_strip_run_file_from_before_strip_symmetric_keeps_the_handed_mesh(tmp_path):
    # run files written before MeshConfig.strip_symmetric existed have no such key:
    # they are read with the earlier mesh, so a restart rebuilds what the run used
    from test_strip import strip_cfg
    cfg = strip_cfg(strip_symmetric=False)
    cfg.solver.n_iterations = 50
    path = str(tmp_path / "old.vtkhdf")
    Driver(cfg, sinks=[H5Writer(path)]).run()
    with h5py.File(path, "r+") as f:
        d = f["DropletRelaxer/config_toml"]
        text = d[()].decode() if isinstance(d[()], bytes) else d[()]
        old = "\n".join(line for line in text.splitlines() if not line.startswith("strip_symmetric")) + "\n"
        assert old != text
        del f["DropletRelaxer/config_toml"]
        f["DropletRelaxer/config_toml"] = old
    with RunFile(path) as rf:
        assert rf.config()[0].mesh.strip_symmetric is False
    current = strip_cfg()                               # a file written now stores the key
    current.solver.n_iterations = 50
    new = str(tmp_path / "new.vtkhdf")
    Driver(current, sinks=[H5Writer(new)]).run()
    with RunFile(new) as rf:
        assert rf.config()[0].mesh.strip_symmetric is True
