# Changelog

## v0.1.0 (not yet released)

Restructuring into a headless solver and a separate viewer (see
`RESTRUCTURING_PLAN.md`). Numerics unchanged: the reference runs reproduce
bit-identically.

- Two distributions: `DropletRelaxer` (solver: numpy, scipy, h5py) and
  `DropletViewer` (PyVista viewer), Python >= 3.12.
- Scenarios as TOML files with strict checking and `--set` overrides; every
  parameter documented in its docstring (`droplet-relax show-config`).
- `droplet-relax run|restart|info|show-config`; clean stop on SIGTERM/Ctrl-C
  with a checkpoint; bit-identical restarts.
- Run file: HDF5 in the VTKHDF layout (opens in ParaView), written in SWMR
  mode so `droplet-view --follow` can watch a running job.
- `droplet-view run.vtkhdf [--follow | --video out.mp4]` and `droplet-view live
  scenario.toml` (solver in-process with the live window, Stop button).
- The Save button records the replay video; the `.npy` export is gone (all
  data is in the run file).
- Documentation as a Quarto book with generated parameter and file-format
  references, built to PDF in CI.
- `run.sh`, `run_tests.sh`, `main.py`, `requirements.txt` and the selftest are
  removed; tests run with plain `pytest`. VTK is no longer capped below 9.5.
- Fix: with `mesh.base_mesh_enabled = false` the reported surface free energy
  (frames, run summary, quasi-static `tol_energy` check) lacked the Young wall
  term, so it did not depend on the contact angle. The solver's gradient was
  always correct.
- Fix: a run without quasi-static stepping whose gradient fell below
  `solver.grad_tol` did not end; the driver restarted the solver (and rebuilt
  its sparse factorization) once per remaining iteration until
  `solver.n_iterations`. It now ends with status `finished` and logs the
  convergence.
- Fix: a run on the periodic strip crashed at its end (IndexError), or gave a
  wrong curvature in the final frame, when the last iteration triggered a
  remesh: the final frame was evaluated with the seam pairs of the new mesh.
- `droplet-relax run` and `restart` exit with status 3 when the relaxation
  diverged (was 0), so job scripts and SLURM can detect it.
- The solver is split into exchangeable pieces: `problem.DropletProblem`
  (energy, gradient and force; mesh maintenance after a step),
  `preconditioner.py` and `steppers.py`; `solver.relax` is the loop around
  them. Results are bit-identical to before.
- New settings `solver.method` (`"gd"`, the only method so far) and
  `solver.preconditioner` (`"sobolev"` as before, or `"none"`). Settings with
  a fixed set of values are checked when the scenario is loaded; a wrong value
  ends `droplet-relax` with status 2 before a run file is created.
- The driver counts energy/gradient evaluations and preconditioner solves
  over the whole run (also across restarts): in the result of `Driver.run`,
  the final log and the checkpoints, for comparing solver methods by work.
- Periodic strip ("2D"): `mesh.geometry = "strip"` relaxes a liquid ridge
  that is periodic in y with period `mesh.strip_width` (one cell is meshed;
  seam vertex pairs as DOF map, z-flux volume, volume penalty per cell
  length). Run file, restart and viewer work as for the droplet; the viewer
  draws periodic images (`viewer.strip_images`). Not yet combinable with
  remeshing, the anomaly or roughness. `examples/strip.toml`.
- On the strip the obstacle is a cylinder along y spanning the cell, moved
  along the obstacle path (linear or quasi-static): collision, wetting with
  an exact Young term on the cylinder (analytic gradient), force on the
  cylinder. Contact-line vertices on the strip are kept evenly spaced by a
  weak spring along y; smoothing works across the seam.
  `examples/strip_cylinder.toml`.
- Chemical defects: any number of `[[defects]]` tables, each a disc or a
  stripe (band of given half width and direction, e.g. a missing row of
  particles) with its own contact angle and smooth edge; their Young terms
  add up, evaluated exactly as contact-line fluxes with analytic gradients
  (`defects.py`). Stripes along y also work on the periodic strip.
  **Breaking:** the table `[anomaly]` is gone; a former anomaly is a
  `[[defects]]` entry with `shape = "disc"` and the same values (results are
  bit-identical). Old scenario and run files with `[anomaly]` are not read.
  `examples/defect_disc.toml` (was `anomaly.toml`).
  `examples/strip_defect.toml`: a cylinder drags a ridge across a
  hydrophobic stripe (stick, slide at the pinning force
  gamma_lv (cos theta_0 - cos theta_d) W, slip).
- Roughness on the periodic strip: the random field is generated periodic
  in y with the cell width (`box_size` is then its extent in x).
- `examples/checks/`: four scenarios to check a setup by eye, a cylinder
  (2D, periodic strip) or sphere (3D) dragging the liquid across random
  chemical roughness or across five hydrophobic line defects (saw-tooth Fx
  at the pinning force).
- Viewer: on the periodic strip the copies are cut to half a cell on each
  side (`strip_images = 0.5`, fractions allowed) and the liquid is closed
  for display by a grey base and cross sections at the cell boundaries
  (`strip_closure`); the substrate drawing grows in x to cover the obstacle
  path with a margin (strip and droplet).
- Remeshing on the periodic strip (`strip_remesh.py`): local refinement and
  collapse as for the droplet, the zone measured from the cylinder axis,
  seam edges split and collapsed in pairs, contact lines never collapsed; the
  seam pairs are read off the mesh (restarts from remeshed checkpoints are
  bit-identical). Keeps the wetted patch of a dragged cylinder resolved.
  `remesh_enabled` is no longer refused on the strip (local split mode only).
  The 2D checks in `examples/checks/` now remesh (coarser lengths than the
  droplet's default).
- Faster defect quadrature: Gauss nodes and profile polynomials are cached
  (several stripes: about 4x per iteration; results unchanged).
- Wave defect (`[[defects]] shape = "wave"`, `wavelength`): the wettability
  goes smoothly up and down over the whole substrate (cos(theta) a cosine
  across parallel crest lines; e.g. 60 to 120 deg on a 90 deg wall), exact
  closed-form flux per contact-line edge; on the strip along y. The viewer
  colours the substrate by its local Young angle.
  `examples/checks/2d_cylinder_wave.toml`, `3d_sphere_wave.toml`.
- A contact line that folds over itself (the base mesh cannot be rebuilt
  after a remesh) now ends the run like a divergence (status "diverged",
  event, last frame and checkpoint kept) instead of with a traceback.
- A run file that is missing, not HDF5, truncated, not a DropletRelaxer file
  or written in a newer format raises `io.reader.RunFileError` (an
  `OSError`); `droplet-relax info|restart` and `droplet-view` print one line
  and exit with status 2 instead of a traceback. Newer format versions were
  read silently before.
- Configuration values must be finite: `nan`, `inf` (also `1e400`) are
  refused at load time instead of failing later in the run.
- Tests: property-based (hypothesis, now in the `[test]` extras), metamorphic
  symmetry tests, convergence order against the spherical cap, config fuzzing,
  broken run files, Ctrl-C through the CLI, viewer logic without rendering;
  `tools/characterize.py` also covers defects and the periodic strip.
- Fix: the strip collapse (`strip_remesh.collapse`) froze the vertices of its
  second pass (inside the cylinder zone) from a mask built before the first
  pass had renumbered the mesh -- the wrong vertices, and indices past the
  end (IndexError on the NumPy kernels, an unchecked access on Numba).
- Viewer: on the periodic strip only the computed cell is drawn by default
  (`viewer.strip_images = 0`, was 0.5).
- `examples/md/`: scenarios for the comparison with MD on the strip
  (W = 50 sigma, 100000 sigma^3, gamma_lv = 0.88, cylinder R = 100 at
  z = 125): a smooth substrate and an fcc (111) substrate as a wave of
  wavelength 0.54 sigma with an amplitude scan.
- Periodic strip: the start mesh is mirror symmetric about the ridge centre
  (`mesh.strip_symmetric = true`, new default; `false` gives the earlier
  mesh, and run files from before are read with it). The earlier mesh was
  handed, which gave a constant spurious sideways force on a cylinder over
  a smooth ridge. Strip runs change at the discretization level.
- Fix (cylinder wetting): a set of wetted vertices too small to form a
  patch is no longer treated as wetted (as for the sphere), and when two
  components of the contact zone have the same largest size both are kept
  instead of the one with the lower label. Both broke the mirror symmetry
  (Fx = -0.02 instead of 0 for a cylinder over a smooth ridge) and slowed
  the relaxation down: the cylinder over the MD-size ridge now settles in
  1800 instead of 14800 iterations.
- Periodic strip: waves at any angle are allowed if they repeat with the
  cell (W a whole number of periods along y), e.g. three waves at 0, 60
  and 120 deg for the triangular lattice of an fcc (111) layer.
  `examples/md/strip_fcc.toml` now uses that hexagonal pattern; the single
  y-averaged wave moved to `examples/md/strip_fcc_rows.toml`.
- Viewer: the wave colouring of the substrate is sampled with at least 8
  points per shortest wavelength (at most ~2 million points). A lattice-scale
  wave (fcc (111), 0.94 sigma) was drawn every 0.5 sigma and showed a moire
  pattern instead of the hexagons.
- Periodic strip: `mesh.strip_line_len` / `strip_line_band` refine the
  start mesh towards the two contact lines (Rivara bisection, graded in
  steps of 2), so the lines can follow a lattice-scale pattern without a
  fine mesh everywhere. Needs `remesh_enabled = false`.
- Viewer: an "Overlays" button in the lower right corner hides the charts,
  readouts, progress bar, slider and the other buttons (and shows them
  again), leaving the geometry and the colour bars for clean snapshots.
- Viewer: a "Parameters" button next to it lays an overview of the run over
  the whole window (setup, mesh, cylinder/sphere, quasi-static tolerances,
  solver, substrate pattern, other non-default settings, solver work). The
  two right-hand buttons mirror Play/Save and follow a resized window. The
  panel starts with the running data of the frame shown (W, F_cap, volume,
  centre of mass and its offset to the obstacle, ...), which replace the
  readouts at the lower left.
- Viewer: labels in Lennard-Jones units, "description symbol (unit)": W (eps),
  F_cap (eps/sigma), x_tip (sigma) in the charts; the two colour bars have the
  same size and height, a heading above (Convergence; Roughness or
  Wettability) and the quantity below (|H| (1/sigma); theta (deg)), both
  centred on the bar. One text style everywhere (DejaVu Sans from
  matplotlib, for the Greek letters), subscripts as MathText. The cell
  width of the strip is L_y in the panel (W is the energy).
- Viewer: every button in its own colour, shown only while it can be used
  (filled when on, pale when off, grey when inactive, e.g. Overlays under
  the parameter panel). The history slider sits a little higher, its title
  at the size of the other titles; tick labels of the wave colour bar get
  enough decimals to differ.
- Viewer: the history slider follows a drag frame by frame and its knob
  snaps to the nearest computed point; the force legend reads F_x, F_y, F_z
  with subscripts.
- Viewer: the energy axis spans at least W(start) -+ 0.1 eps, with ticks at
  multiples of 0.1 (or 0.2, 0.5, 1, ...) labelled with one decimal, so a
  nearly flat path no longer shows ticks of the same rounded value.
- Viewer: both charts in boxes of equal size, the same distance from the
  window edges, the gap in the middle and the same paddings around the plot
  areas. The force legend moved out of the plot into a second line of the y
  title (coloured dashes before F_z, F_y, F_x), so it no longer covers the
  curves.
- Quasi-static stepping: `quasi.tol_balance` (default 0 = off) also requires
  the net force on the liquid along the substrate (x, y sums of the projected
  energy gradient over all vertices) to be small before a step counts as converged. The old tests
  (changes of energy and force, largest move) passed while the liquid was
  still creeping after the cylinder: on the MD strip they recorded a sideways
  force of -0.02 (uniform mesh) and -0.2 (fine contact lines) on a smooth
  substrate, where it is 0.
- Viewer: the substrate overlays (grid, roughness / wave colouring, defect
  patches) are offset from z = 0 by at most 2 % of the contact-line edge
  length. With a 0.27 sigma offset on the MD cell, the coloured plane hid
  the lowest row of a finely meshed contact line, and the liquid looked as
  if it reached below the substrate.
- Log: wave defects are listed as waves (they were printed as stripes),
  with a note when the contact-line edges are longer than a quarter of the
  wave's period along the line.
- Substrate map: next to every run file, `<run>.substrate.dat` holds the
  complete wettability field delta_kappa(x, y) (roughness and defects) on a
  grid, as text, to be interpolated bilinearly. It is meant as input for other
  programs (a wall-potential fix in LAMMPS) and can be read back with
  `roughness.mode = "file"`, `roughness.file = "..."`. Random fields are stored
  without loss; `output.substrate_max_nodes` limits the grid for defects.
