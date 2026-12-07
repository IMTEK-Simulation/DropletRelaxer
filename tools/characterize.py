"""Local bit-identity guard for refactors: records a hash of every iteration of
a few short scenarios and checks a later version of the code against it.

    python tools/characterize.py --record     # before the refactor (writes .characterization/)
    python tools/characterize.py --check      # after every refactor commit
    python tools/characterize.py --check sphere_wetting quasi_rollback   # only some scenarios

The reference runs (test/test_reference.py) compare final states only and are
bit-identical only on the machine that recorded them. This tool complements
them for a refactor that must not change the numerics: it runs each scenario
on BOTH kernel backends with a frame at every iteration and hashes the state
the solver produced (vertices, triangles, contact line, wetted loop, sphere
centre, energy, area, volume, force), so --check names the first iteration
and quantity that differs. The recording is machine-specific and therefore
not committed (.characterization/ is in .gitignore): record and check on the
same machine and with the same library versions.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

from DropletRelaxer import _fast
from DropletRelaxer.config import Config, DefectConfig
from DropletRelaxer.driver import Driver
from DropletRelaxer.io import NullSink

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, ".characterization")

FIELDS = ("iteration", "epoch", "verts", "tris", "boundary_idx", "wetted_loop", "sphere_center",
          "energy", "area", "volume", "force")


def _sessile(cfg, angle=120.0):
    cfg.obstacle.enabled = False
    cfg.roughness.enabled = False
    cfg.quasi.enabled = False
    cfg.solver.contact_angle_deg = angle
    cfg.solver.n_iterations = 1500
    cfg.mesh.remesh_split_mode = "global"           # both remesh kinds early
    cfg.mesh.remesh_trigger_ratio = 1.3
    cfg.mesh.remesh_min_edge_ratio = 0.6


def _open_mesh(cfg):
    _sessile(cfg, angle=60.0)
    cfg.mesh.base_mesh_enabled = False


def _anomaly(cfg):
    _sessile(cfg)
    # a disc defect whose edge crosses the contact line (radius ~29); recorded
    # as the former [anomaly] with the same values
    cfg.defects = [DefectConfig(shape="disc", center_xy=(35.0, 0.0), radius=15.0, contact_angle_deg=60.0)]


def _roughness(cfg):
    _sessile(cfg, angle=100.0)
    cfg.roughness.enabled = True
    cfg.roughness.mode = "chemical"


def _sphere_wetting(cfg):
    # moving sphere in contact with wetting, local remeshing, no quasi-statics
    cfg.roughness.enabled = False
    cfg.quasi.enabled = False
    cfg.obstacle.wetting_contact_angle_deg = 60.0
    cfg.obstacle.center_end = (20.0, 0.0, 125.0)
    cfg.solver.n_iterations = 1500


def _quasi_rollback(cfg):
    # adaptive quasi-static stepping whose steps time out, so it rolls back
    cfg.roughness.enabled = False
    cfg.obstacle.center_end = (1.0, 0.0, 125.0)
    cfg.solver.n_iterations = 2500
    cfg.quasi.adaptive = True
    cfg.quasi.step = 0.5
    cfg.quasi.min_step_factor = 0.25
    cfg.quasi.max_iter_per_step = 300
    cfg.quasi.min_iter_per_step = 100
    cfg.quasi.tol_energy = cfg.quasi.tol_force = cfg.quasi.tol_step = 1e-12
    cfg.mesh.remesh_enabled = False                 # a remesh drops the rollback state


def _defects(cfg):
    # a stripe and a wave under the contact line of a sessile drop
    _sessile(cfg, angle=90.0)
    cfg.defects = [DefectConfig(shape="stripe", center_xy=(25.0, 0.0), angle_deg=60.0, radius=4.0,
                                contact_angle_deg=110.0, transition_fraction=0.5),
                   DefectConfig(shape="wave", center_xy=(0.0, 3.0), angle_deg=20.0, wavelength=17.0,
                                contact_angle_deg=105.0)]


def _strip(cfg):
    # periodic strip: a cylinder dragged through the ridge with remeshing, over a
    # periodic chemical roughness, a stripe and a wave along y
    cfg.mesh.geometry = "strip"
    cfg.mesh.remesh_enabled = True
    cfg.mesh.remesh_check_every = 50
    cfg.quasi.enabled = False
    cfg.solver.contact_angle_deg = 90.0
    cfg.solver.n_iterations = 1500
    cfg.roughness.enabled = True
    cfg.roughness.mode = "chemical"
    cfg.obstacle.radius = 20.0
    cfg.obstacle.center_start = (0.0, 0.0, 40.0)
    cfg.obstacle.center_end = (8.0, 0.0, 40.0)
    cfg.obstacle.wetting_contact_angle_deg = 60.0
    cfg.defects = [DefectConfig(shape="stripe", center_xy=(30.0, 0.0), angle_deg=90.0, radius=3.0,
                                contact_angle_deg=110.0, transition_fraction=0.5),
                   DefectConfig(shape="wave", center_xy=(0.0, 0.0), angle_deg=90.0, wavelength=19.0,
                                contact_angle_deg=100.0)]


SCENARIOS = {"sessile": _sessile, "open_mesh": _open_mesh, "anomaly": _anomaly, "roughness": _roughness,
             "sphere_wetting": _sphere_wetting, "quasi_rollback": _quasi_rollback, "defects": _defects,
             "strip": _strip}
BACKENDS = ("native", "numba")


def _digest(value):
    h = hashlib.sha256()
    if value is None:
        h.update(b"None")
    else:
        a = np.asarray(value)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


class _Hasher(NullSink):
    def __init__(self):
        self.frames = []

    def frame(self, f):
        self.frames.append({"it": int(f.iteration), **{k: _digest(getattr(f, k)) for k in FIELDS}})


def run(name, backend):
    """{"frames": [per-frame digests], "summary": {...}} of one scenario."""
    cfg = Config()
    SCENARIOS[name](cfg)
    cfg.output.every = 1                             # a frame at every iteration
    cfg.output.checkpoint_every = 0
    sink = _Hasher()
    with _fast.kernel_mode(native=backend == "native"):
        res = Driver(cfg, sinks=[sink]).run()
    summary = {"iteration": res["iteration"], "remeshes": res["remeshes"], "frames": len(sink.frames),
               "energy": repr(res["energy"]), "quasi_frames": res["quasi_frames"]}
    return {"frames": sink.frames, "summary": summary}


def _path(name, backend):
    return os.path.join(OUT_DIR, f"{name}-{backend}.json")


def _environment():
    import scipy
    env = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__}
    if _fast.numba_available():
        import numba
        env["numba"] = numba.__version__
    return env


def record(names):
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in names:
        for backend in BACKENDS:
            if backend == "numba" and not _fast.numba_available():
                print(f"{name} [{backend}]: skipped (Numba not available)")
                continue
            t = time.perf_counter()
            out = run(name, backend)
            out["environment"] = _environment()
            with open(_path(name, backend), "w") as f:
                json.dump(out, f)
            print(f"{name} [{backend}]: recorded {len(out['frames'])} frames "
                  f"({time.perf_counter() - t:.1f} s) {out['summary']}")
    return 0


def check(names):
    failed = 0
    for name in names:
        for backend in BACKENDS:
            path = _path(name, backend)
            if not os.path.exists(path):
                print(f"{name} [{backend}]: no recording ({path}); run --record first")
                failed += 1
                continue
            with open(path) as f:
                ref = json.load(f)
            if ref.get("environment") != _environment():
                print(f"{name} [{backend}]: WARNING recorded with {ref.get('environment')}, "
                      f"now {_environment()}")
            out = run(name, backend)
            msg = None
            for k, (a, b) in enumerate(zip(out["frames"], ref["frames"])):
                diff = [key for key in ("it", *FIELDS) if a[key] != b[key]]
                if diff:
                    msg = f"first difference at frame {k} (iteration {b['it']}): {', '.join(diff)}"
                    break
            if msg is None and len(out["frames"]) != len(ref["frames"]):
                msg = f"{len(out['frames'])} frames instead of {len(ref['frames'])}"
            if msg is None and out["summary"] != ref["summary"]:
                msg = f"summary differs: {out['summary']} vs {ref['summary']}"
            print(f"{name} [{backend}]: " + ("OK, bit-identical" if msg is None else "DIFFERS -- " + msg))
            failed += msg is not None
    return 1 if failed else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true", help="record the current code's trajectories")
    mode.add_argument("--check", action="store_true", help="compare the current code with the recording")
    p.add_argument("scenarios", nargs="*", metavar="SCENARIO",
                   help=f"subset of {', '.join(SCENARIOS)} (default: all)")
    args = p.parse_args(argv)
    unknown = sorted(set(args.scenarios) - set(SCENARIOS))
    if unknown:
        p.error(f"unknown scenario(s) {', '.join(unknown)}; choose from {', '.join(SCENARIOS)}")
    names = args.scenarios or list(SCENARIOS)
    return record(names) if args.record else check(names)


if __name__ == "__main__":
    sys.exit(main())
