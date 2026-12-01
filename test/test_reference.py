"""Regression guard: the reference scenarios of tools/reference_run.py must
reproduce the recorded final state (test/reference/*.json).

Two levels, because the runs are bit-for-bit deterministic only on one
machine: SuperLU/BLAS results can differ in the last bits across CPUs and
library versions, and such a difference can flip a discrete decision later in
the run (when a remesh fires, in which iteration a quasi-static step counts as
converged). The run then takes a different number of iterations to the same
physical end state.

- Default (any machine): the physical end state -- energy, area, volume,
  contact radius, force on the sphere, number of quasi-static steps -- within
  tolerances well below the physics (the quasi-static convergence criteria
  are ~1e-5); iteration and remesh counts only as a coarse sanity check.
- DROPLET_REFERENCE_HASH=1 (the machine that recorded the reference, or one
  where bit identity has been verified): exact counts, scalars to 1e-10 and
  the SHA-256 of the final mesh, and the two kernel backends bit for bit over
  the whole moving-sphere run."""
import functools
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import reference_run  # noqa: E402

pytestmark = pytest.mark.slow

STRICT = os.environ.get("DROPLET_REFERENCE_HASH") == "1"

# portable tolerances (relative): observed across machines so far <= 1e-4
PORTABLE_RTOL = {"energy": 1e-4, "area": 1e-4, "volume": 1e-4, "contact_radius": 1e-3}
PORTABLE_FORCE_RTOL = 1e-3          # relative to the largest force component
PORTABLE_COUNT_RTOL = 0.25          # iterations and remeshes: coarse sanity check only


@functools.cache
def reference_result(name):
    """The scenario's result on this machine (computed once per session)."""
    return reference_run.run(name)


@pytest.mark.parametrize("name", sorted(reference_run.SCENARIOS))
def test_reference_run(name):
    with open(os.path.join(reference_run.REFERENCE_DIR, f"{name}.json")) as f:
        ref = json.load(f)
    out = reference_result(name)
    assert out["quasi_frames"] == ref["quasi_frames"]
    if STRICT:
        for key in ("iteration", "remeshes", "n_verts", "n_tris"):
            assert out[key] == ref[key], key
        for key in ("energy", "area", "volume", "contact_radius"):
            np.testing.assert_allclose(out[key], ref[key], rtol=1e-10, err_msg=key)
        if ref["force"] is not None:
            np.testing.assert_allclose(out["force"], ref["force"], rtol=1e-8, atol=1e-10, err_msg="force")
        assert out["sha256"] == ref["sha256"]
        return
    for key in ("iteration", "remeshes"):
        assert abs(out[key] - ref[key]) <= PORTABLE_COUNT_RTOL * ref[key], key
    for key, rtol in PORTABLE_RTOL.items():
        np.testing.assert_allclose(out[key], ref[key], rtol=rtol, err_msg=key)
    if ref["force"] is not None:
        f_ref = np.asarray(ref["force"])
        np.testing.assert_allclose(out["force"], f_ref, rtol=0,
                                   atol=PORTABLE_FORCE_RTOL * np.abs(f_ref).max(), err_msg="force")


def test_moving_sphere_backends_agree(monkeypatch):
    """Both kernel backends on this build (not against a stored hash), for the
    quasi-static moving-sphere reference scenario.

    Default: the same physical result -- every recorded quasi-static frame at
    the same sphere position with energy, area, volume and force within the
    portable tolerances, the same number of steps, and the final state. With
    DROPLET_REFERENCE_HASH=1 additionally bit for bit (every frame, remesh event
    and the final state). The kernel parity tests check each kernel bit for bit
    everywhere; over a whole run a single last-bit difference can flip a remesh
    decision and change the path, which was observed on a CI runner (56 vs 64
    remeshes after 14500 iterations) but not reproduced locally with the same
    NumPy/SciPy/Numba versions, Python 3.13 and several emulated CPU feature
    sets."""
    from DropletRelaxer import _fast
    from DropletRelaxer.config import Config
    from DropletRelaxer.driver import Driver
    from kernel_parity_helpers import assert_bits
    from test_driver import Recorder

    if not _fast.numba_available():
        pytest.skip("requires Numba")

    def run(native):
        monkeypatch.setattr(_fast, "_native_requested", native)
        cfg = Config()
        reference_run.SCENARIOS["sphere"](cfg)
        rec = Recorder()
        result = Driver(cfg, sinks=[rec]).run()
        assert rec.status.reason == "finished"
        assert result["quasi_frames"] > 1
        assert any(frame.wetted_loop is not None and np.any(frame.force) for frame in rec.frames)
        end = rec.run.config.obstacle.center_end
        assert not np.array_equal(rec.frames[0].sphere_center, end)
        np.testing.assert_allclose(rec.frames[-1].sphere_center, end, rtol=0, atol=1e-12)
        remeshes = [event for event in rec.events if event.kind == "remesh"]
        assert len(remeshes) == result["remeshes"] > 0
        return rec.frames, remeshes, result

    def compare(actual, expected, label):
        assert actual.keys() == expected.keys()
        for key, value in actual.items():
            want = expected[key]
            try:
                if value is None or want is None:
                    assert value is want
                else:
                    assert_bits(value, want)
            except AssertionError as err:
                raise AssertionError(f"{label}: {key} differs ({err})") from err

    def close(actual, expected, label):
        for key, rtol in PORTABLE_RTOL.items():
            if key in expected:
                np.testing.assert_allclose(actual[key], expected[key], rtol=rtol, err_msg=f"{label}: {key}")
        f_ref = np.asarray(expected["force"], dtype=float)
        np.testing.assert_allclose(actual["force"], f_ref, rtol=0, atol=PORTABLE_FORCE_RTOL * np.abs(f_ref).max(),
                                   err_msg=f"{label}: force")

    native_frames, native_events, native_final = run(native=True)
    fast_frames, fast_events, fast_final = run(native=False)

    # the same physical result (any machine)
    assert len(fast_frames) == len(native_frames)
    assert fast_final["quasi_frames"] == native_final["quasi_frames"]
    assert abs(fast_final["remeshes"] - native_final["remeshes"]) <= PORTABLE_COUNT_RTOL * native_final["remeshes"]
    for fast, native in zip(fast_frames, native_frames):
        label = f"frame {native.index}"
        assert_bits(fast.sphere_center, native.sphere_center)    # the same quasi-static step
        close(vars(fast), vars(native), label)
    close(fast_final, native_final, "final state")

    if STRICT:
        for fast, native in zip(fast_frames, native_frames, strict=True):
            compare(vars(fast), vars(native), f"frame {native.index} at iteration {native.iteration}")
        for fast, native in zip(fast_events, native_events, strict=True):
            assert (fast.iteration, fast.message) == (native.iteration, native.message)
            compare(fast.data, native.data, f"remesh at iteration {native.iteration}")
        compare(fast_final, native_final, "final state")


def test_quasistatic_restart_is_bit_identical(tmp_path):
    """The sphere scenario killed mid-run and restarted from its last
    checkpoint ends in exactly the state of the uninterrupted run on this
    machine (quasi-static controller state, remesh bookkeeping and mesh all
    restored)."""
    from DropletRelaxer.config import Config
    from DropletRelaxer.driver import Driver
    from DropletRelaxer.io import NullSink
    from DropletRelaxer.io.reader import RunFile
    from DropletRelaxer.io.writer import H5Writer

    full = reference_result("sphere")
    kill_at = int(0.8 * full["iteration"])

    class Kill(NullSink):
        def tick(self, i, progress, eta):
            if i >= kill_at:
                raise KeyboardInterrupt

    cfg = Config()
    reference_run.SCENARIOS["sphere"](cfg)
    cfg.output.checkpoint_every = 1000
    path = str(tmp_path / "sphere.vtkhdf")
    writer = H5Writer(path)
    with pytest.raises(KeyboardInterrupt):
        Driver(cfg, sinks=[writer, Kill()]).run()
    writer.f.close()
    with RunFile(path) as rf:
        ck = rf.checkpoint()
        cfg2, _ = rf.config()
    assert 0 < ck["iteration"] < kill_at
    res = Driver(cfg2, sinks=[H5Writer(path, append=True)], restart=ck).run()
    assert res["iteration"] == full["iteration"] and res["quasi_frames"] == full["quasi_frames"]
    assert res["energy"] == full["energy"]
    assert res["force"] == full["force"]
    import hashlib
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(res["verts"], dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(res["tris"], dtype=np.int64).tobytes())
    assert h.hexdigest() == full["sha256"]
