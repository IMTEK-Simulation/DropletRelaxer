# DropletRelaxer

A small Surface-Evolver-style simulator. A triangle mesh of a liquid droplet on
a flat substrate is relaxed to minimal surface free energy at fixed volume
(Sobolev-preconditioned gradient descent), optionally with

- a rigid sphere pressed into the droplet and moved along a path in
  quasi-static steps, with wetting of the sphere (capillary bridge) and the
  force of the liquid on the sphere,
- chemical defects (discs, stripes) or random roughness / chemical disorder on
  the substrate,
- adaptive remeshing (Rivara refinement, edge collapse) as the shape changes.

The **solver** (`DropletRelaxer`) is headless and depends only on NumPy, SciPy
and h5py, so it runs on a cluster. It writes one HDF5 file per run in the
VTKHDF layout, which ParaView opens directly. The **viewer**
(`DropletViewer`, PyVista) replays run files, follows runs in progress, renders
videos, or runs the solver in-process with a live window.

## Installation

Python ≥ 3.12.

```bash
git clone https://github.com/IMTEK-Simulation/DropletRelaxer.git
cd DropletRelaxer
python3 -m venv --clear venv && source venv/bin/activate
pip install -e .            # solver (NumPy/SciPy)
pip install -e viewer       # viewer (desktop only)
```

Optional: `pip install -e ".[fast]"` installs Numba CPU acceleration. The solver
uses it automatically if a working Numba ≥ 0.63 is installed; otherwise it uses
NumPy/SciPy. The first accelerated run compiles the kernels; later runs reuse
Numba's cache. To force NumPy/SciPy, pass `--native-kernels` to `droplet-relax run`
or `droplet-relax restart`, or set `DROPLET_NATIVE_KERNELS=1` (also works in live mode).

With Anaconda/Miniconda, run `conda deactivate` before creating the venv (or
use `/usr/bin/python3 -m venv --clear venv`): a venv built on Conda's Python can make
`droplet-view` crash on startup with `Could not find a decent config`. See
*Troubleshooting* in the documentation.

`--clear` empties an existing `venv/` first. Without it, re-creating a venv
that was built on a different Python (e.g. Conda's) keeps the old interpreter
link, and `python3 -m venv` fails with `Command '[...] -m ensurepip --upgrade
--default-pip' returned non-zero exit status 1`.

## Quick start

```bash
droplet-view live examples/default.toml                    # solver + live window
droplet-relax run examples/sessile.toml -o sessile.vtkhdf  # headless
droplet-view sessile.vtkhdf                                # replay with history slider, Play, Save (video)
droplet-view sessile.vtkhdf --video sessile.mp4            # video without a window
droplet-relax show-config                                  # every parameter, documented
```

Scenarios are TOML files that set only what differs from the defaults; any
value can be overridden with `--set section.key=value`, which makes parameter
sweeps on a cluster a job array (`examples/slurm_contact_angle_sweep.sh`).
`droplet-relax restart run.vtkhdf` continues a run from its checkpoint,
bit-identically to an uninterrupted run.

## Documentation

The documentation is a Quarto book in `docs/`: the mathematical background
(theory, discretization, numerics), the implementation, a comparison with the
Surface Evolver, usage, the configuration reference, the run-file format,
troubleshooting and the design log. The CI builds it as a PDF on every push
(artifact `DropletRelaxer-docs` of the *Documentation* workflow; attached to
releases). To build it locally:

```bash
pip install -e ".[docs]" -e viewer
quarto render docs --to pdf      # docs/_book/DropletRelaxer.pdf
```

## Tests

```bash
pip install -e ".[test]" -e "viewer[test]"
pytest              # fast tests (seconds)
pytest -m slow      # real relaxations, reference runs (minutes)
```

To run the headless suite with the optional backend and the slow moving-sphere
parity test:

```bash
pip install -e ".[test,fast]"
python -m pytest test
python -m pytest test/test_reference.py::test_moving_sphere_backends_agree
```

The parity tests compare both backends on the same dependency build rather
than relying on a stored hash. The kernel tests are always bit for bit; the
full quasi-static comparison requires the same physical result, and bit
identity only with `DROPLET_REFERENCE_HASH=1` (over a whole run one last-bit
difference can flip a remesh decision on some machines). CI runs the shorter
parity tests in its Numba job and the full quasi-static comparison in the slow
job (nightly, on demand, or with the `slow` pull-request label).

## Repository layout

```
DropletRelaxer/    solver package (driver, energies, mesh, solver, config, io, cli)
viewer/            DropletViewer distribution (scene, live window, history slider, video, cli)
examples/          scenario TOML files, SLURM job-array template
docs/              Quarto book
test/              solver tests (viewer tests in viewer/test/)
tools/             reference_run.py: records the reference runs of test/test_reference.py;
                   characterize.py: local per-iteration bit-identity check for refactors
```

## License

MIT, see [LICENSE](LICENSE).
