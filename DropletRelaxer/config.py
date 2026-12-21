"""
Configuration of a run.

Every parameter lives in one of the dataclasses below, one per TOML table
([mesh], [solver], [obstacle], [output], [roughness], [quasi]), plus a list
of chemical defects on the substrate ([[defects]], one table per defect).
A scenario is a TOML file that sets only what differs from these defaults;
`load()` reads it (strictly: unknown keys and wrong types are errors),
`dumps()` writes a complete one. The string below each field documents it.
`droplet-relax show-config` prints all fields with their documentation.

An optional [viewer] table in the same file is left to DropletViewer.
"""

import ast
import copy
import difflib
import inspect
import json
import math
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from typing import List, Optional, Tuple, Union, get_args, get_origin


@dataclass
class MeshConfig:
    """Geometry of the initial mesh (a cone as a non-optimal starting
    shape). The boundary ring starts at z=0, but note that only its
    height is pinned -- the contact line is otherwise free to slide
    in x/y during relaxation (see SolverConfig.contact_angle_deg)."""

    geometry: str = "droplet"
    """"droplet": a 3D droplet with a closed contact line on the substrate
    (everything below that is not marked "strip"). "strip": a liquid ridge,
    periodic in y with period strip_width (the "2D" setup, strip.py): one
    period cell is meshed, the contact lines are two lines along y. The
    start ridge has half width `radius` and height `start_height` before
    the rescaling to `target_volume` (the volume of ONE cell); it is always
    open (no base mesh, base_mesh_enabled is ignored). The obstacle is then
    a cylinder along y spanning the cell (see ObstacleConfig), and the
    roughness field is periodic in y with the cell (RoughnessConfig.box_size
    is then its extent in x). Remeshing works as for the droplet, with
    remesh_split_mode = "local" only (strip_remesh.py). Defects must be
    stripes along y (DefectConfig)."""

    strip_width: float = 100.0
    """geometry = "strip": period W of the cell in y, in the final length
    units (not rescaled by target_volume)."""

    strip_n_across: int = 16
    """geometry = "strip": number of mesh columns across the ridge, from one
    contact line to the other. The number of rows along y follows from it
    (near-equilateral triangles, an even number >= 4). Below about 12 the
    default learning_rate is too large for the volume penalty (as for a
    droplet with very few rings) and the relaxation diverges."""

    strip_symmetric: bool = True
    """geometry = "strip": start mesh mirror symmetric about the ridge centre
    (x -> -x maps vertices and triangles onto themselves), so a symmetric
    setup (smooth substrate, cylinder over the ridge centre) gives a
    symmetric result: Fx = 0 to rounding. False: the earlier mesh, which
    differs from its mirror image in two triangles per pair of rows at the
    contact line on +x; its handedness shows as a constant spurious force on
    the obstacle (Fx = +0.011 on a smooth substrate at gamma_lv = 0.88,
    W = 50, strip_n_across = 32) and a 0.1 % offset of the contact lines.
    Only the START mesh is symmetric: remeshing (refinement, collapses) does
    not keep the symmetry, so set mesh.remesh_enabled = false where the
    symmetry matters (short paths). The volume scale of the start mesh
    depends on its triangulation, so a strip run from before this switch is
    reproduced with false (run files without this key are read with false,
    so their restarts continue them unchanged)."""

    strip_line_len: float = 0.0
    """geometry = "strip": target edge length at the two contact lines, in
    the units of strip_width (0 = off: the uniform start mesh). The start
    mesh is refined by longest-edge bisection in a band of half width
    strip_line_band around each line (distance in x and z from the line),
    coarsening in steps of 2 away from it, so the lines can follow a
    pattern on the substrate that is finer than the rest of the mesh needs
    (a lattice-scale wave: a few vertices per wavelength). The vertices
    move with the liquid, so the fine zone travels with the lines. Needs
    mesh.remesh_enabled = false (remeshing would coarsen it again)."""

    strip_line_band: float = 2.0
    """geometry = "strip", strip_line_len > 0: half width of the band of
    edge length strip_line_len around each contact line (distance in x and
    z, units of strip_width). Each coarser step (2, 4, ... times
    strip_line_len) reaches 4 of its edge lengths further."""

    mesh_type: str = "disk"
    """"disk": quasi-uniform concentric-ring mesh, valence 6 everywhere
    (recommended; see mesh.py:make_disk_cone). "polar": the original
    latitude/longitude grid (n_theta x n_phi), whose tip is a fan of
    n_phi skinny triangles -- vertices pile up there under the area
    flow and the sphere obstacle meets exactly that weak spot."""

    base_mesh_enabled: bool = True
    """True: the fluid is enclosed by a CLOSED mesh -- besides the free
    liquid/vapor surface (the "dome") there is a flat triangle mesh on
    the substrate (z = 0) filling the wetted base, sharing the contact-
    line ring with the dome (see substrate.py). Its vertices lie on the
    wall constraint z = 0 and follow the ring automatically (harmonic
    embedding), and its area is the liquid/solid area A_sl used in the
    Young energy  E = gamma_lv*A_lv - cos(theta)*gamma_lv*A_sl.  False:
    the old open dome with the wall energy from the shoelace formula
    (mathematically the same energy, no base mesh)."""

    n_rings: int = 11
    """
    "disk" mesh: number of rings between tip and boundary (the
    boundary ring gets 6*n_rings vertices; total 6*n_rings^2 triangles)."""

    n_theta: int = 14
    """Number of "latitude rings" between the tip and the boundary.
    Higher = finer mesh radially, but more compute cost (~quadratic)."""

    n_phi: int = 28
    """Number of points per ring (azimuthal resolution).
    Higher = rounder shape, but more compute cost."""

    radius: float = 1.0
    """Radius of the fixed contact line (= cone/droplet base)."""

    start_height: float = 0.8
    """Height of the cone tip at the start. Larger = more strongly
    deformed (further from the optimum) starting state, takes
    longer to converge.

    Lowered further from 1.1 (itself halved from the original 2.2)
    so the droplet starts out completely clear of the sphere obstacle
    at its held start position, rather than just touching it. Note
    that `target_volume` rescales the mesh to hit an exact volume, so
    this doesn't simply scale the tip height proportionally -- a
    shorter cone at the same base radius has less natural volume, so
    resolve_volume_scale picks a LARGER scale factor to compensate.
    At the default physical scale (see target_volume), start_height
    =0.8 gives a scale factor s=53.81 (vs. s=48.39 at the old 1.1),
    so a scaled tip height of 0.8*53.81 =~ 43.0 -- BELOW the sphere's
    static resting bottom at its held start position
    (center_start[2] - radius = 150 - 100 = 50, see ObstacleConfig),
    unlike the old 1.1 (scaled tip ~53.2, just past that same 50).
    So with this value there is no contact at all yet during
    ObstacleConfig.hold_atStart (the sphere held motionless at
    center_start for the first share of the run): the droplet gets
    to equilibrate completely undisturbed before the sphere starts
    moving toward center_mid=(0,0,120) (bottom at 20, well past the
    droplet), where real contact begins."""

    target_volume: float = 130000.0
    """Overall PHYSICAL SIZE of the droplet, as its exact starting
    volume -- an alternative to hand-tuning `radius`/`start_height`.
    When set, the mesh built from radius/start_height above (which
    still controls its SHAPE/aspect ratio) is uniformly rescaled so
    its volume equals this value exactly (mesh.py:resolve_volume_scale
    computes the one length-scale factor `s` this takes; make_start_mesh
    applies it). 0 uses the mesh at its natural size
    (radius/start_height as given, no rescaling).

    IMPORTANT: rescaling length by `s` does NOT leave the solver's
    other ABSOLUTE-valued (not ratio-based) constants dynamically
    equivalent on their own -- ObstacleConfig.wetting_snap_distance/
    capture_radius, SolverConfig.volume_penalty (and the viewer's
    substrate_size) are all expressed in the SAME physical length units
    as this volume/radius/the obstacle's position, not as fractions of
    the mesh. config.apply_volume_scale rescales them automatically by the
    right power of `s` (length^1 for the first two, length^-4 for
    volume_penalty -- see its docstring) whenever target_volume differs
    from the mesh's natural size, so a run at any physical scale (e.g.
    micrometers: droplet volume 130000, sphere radius 100) behaves the
    same as the tuned default (both in stability and in how many
    iterations/remeshes it takes) without hand-retuning those by hand.
    ObstacleConfig.collision_stiffness/adhesion_strength/
    SolverConfig.substrate_stiffness need NOT be rescaled (their
    gradients are already scale-invariant -- also explained there), and
    everything under "remesh_*" is already expressed as a RATIO of the
    mesh's own edge length, so it auto-scales with no change needed."""

    remesh_enabled: bool = True
    """Whenever the mesh has stretched too much (its longest edge
    exceeds remesh_trigger_ratio times the ORIGINAL mean edge
    length -- typically because the sphere obstacle dragged part of
    the surface with it), it is uniformly refined: every triangle
    split into 4 (see mesh.py:subdivide_mesh). This is GLOBAL
    refinement -- the whole mesh gets denser, not just the
    distorted region -- so triangle count can grow quickly; see
    remesh_max_count. Set to False to go back to a fixed mesh."""

    remesh_check_every: int = 60
    """How often (in iterations) to check the distortion metric above
    and possibly trigger a remesh."""

    remesh_trigger_ratio: float = 1.8
    """Remesh once the longest edge in the mesh exceeds this many times
    the ORIGINAL mesh's mean edge length."""

    remesh_max_count: int = 2
    """Hard cap on how many times the mesh may be refined (split) in one
    run. Each refinement quadruples the triangle count (1-to-4
    split), so even 2 refinements already means 16x the original
    triangle count (and a per-iteration cost increased by roughly the
    same factor, since the solver's cost scales with mesh size) --
    raise this only if you also have the compute budget for it. 3
    refinements (64x) turns a default ~3s run into more like a minute
    or two."""

    remesh_split_mode: str = "local"
    """How a split is carried out once the trigger above fires:
      "local"  = Rivara longest-edge bisection (mesh.py:refine_rivara):
                 only the too-long triangles (plus the few neighbors
                 needed to stay conforming) are bisected, everything
                 else is left alone. Far cheaper in triangle count and
                 solver time than "global", and it can refine
                 specifically around the sphere (see below).
      "global" = the old uniform 1-to-4 split of every triangle
                 (mesh.py:subdivide_mesh), capped by remesh_max_count."""

    remesh_local_target_ratio: float = 1.0
    """Local mode: bisect until no edge is longer than this multiple of
    the ORIGINAL mean edge length (away from the sphere)."""

    remesh_contact_len_ratio: float = 0.7
    """Local mode: within ~2 sphere radii of the sphere's current
    position, refine down to this multiple of the original mean edge
    length instead -- extra resolution exactly where the contact
    patch and the contact line are. Refinement there also triggers
    proactively (as soon as the sphere gets near a coarse region),
    not only after the surface has already been stretched."""

    remesh_max_triangles: int = 60000
    """Local mode: stop refining once the mesh has this many triangles
    (safety cap against runaway growth)."""

    remesh_min_edge_ratio: float = 0.35
    """The complement of remesh_trigger_ratio: edges shorter than this
    fraction of the ORIGINAL mean edge length are candidates for
    collapsing (mesh.py:collapse_short_edges). This is what keeps
    splitting from being a one-way ratchet: a region that no longer
    needs the extra resolution a global split gave it (e.g. once the
    sphere obstacle has moved on) gets thinned back out again,
    concentrating resolution where it's actually still needed. Set to
    0 to disable collapsing (split-only, the original behavior)."""

    remesh_min_edge_fraction: float = 0.30
    """A collapse pass only TRIGGERS once at least this fraction of all
    edges are shorter than remesh_min_edge_ratio -- not the instant a
    single short edge appears. This mesh's cone/hemisphere is an
    "umbrella" triangulation (a fan converging on one apex vertex),
    which always has a handful of naturally short "spoke" edges near
    the tip; triggering off the single shortest edge would fire
    immediately and permanently on that alone (collapse_short_edges
    usually can't remove those particular edges anyway -- the apex is
    a high-valence vertex, so its neighbors tend to fail the
    manifold-safety check). This fraction-based trigger only fires
    once a genuinely large chunk of the mesh has gotten small (e.g.
    after a split pass over-refined a region that has since relaxed).
    A collapse pass also only ever runs after at least one split has
    happened -- there's nothing to prune back on the original mesh."""


@dataclass
class SolverConfig:
    """Optimization method: Sobolev-preconditioned gradient descent
    (see the method comparison) minimizes area at fixed volume
    (penalty formulation)."""

    method: str = "gd"
    """Step rule (solver.make_stepper, steppers.py). "gd": gradient
    descent along the preconditioned gradient with the fixed step
    `learning_rate` and the per-vertex trust region `max_step_fraction`.
    (The only method so far; the setting exists so that others can be
    added and compared.)"""

    preconditioner: str = "sobolev"
    """How the energy gradient is turned into a search direction
    (preconditioner.py). "sobolev": (I + sobolev_alpha L)^-1 gradient
    with L the graph Laplacian of the dome, factorized once per mesh
    topology. "none": the plain gradient (no factorization; gives the
    same result as "sobolev" with sobolev_alpha = 0, but needs a much
    smaller learning_rate than the default, and convergence slows down
    with mesh refinement)."""

    learning_rate: float = 0.25
    """Step size per iteration. Too large -> the mesh can "overshoot"
    or degenerate; too small -> slow convergence."""

    sobolev_alpha: float = 3.0
    """Strength of the Laplacian smoothing of the gradient (Sobolev
    preconditioning, preconditioner = "sobolev"; ignored for "none").
    0 = plain (unpreconditioned) gradient descent. Larger = smoother but
    still global motions; see the method comparison for the effect on
    convergence speed."""

    volume_penalty: float = 50.0
    """Weight k in E(x) = Area(x) + k * (Volume(x) - V0)^2.
    Larger = stronger penalty on volume deviation (more accurate
    volume conservation), but too large a value can make the
    optimization numerically unstable. Rescaled with the mesh, and for the
    periodic strip per cell length (config.apply_volume_scale)."""

    n_iterations: int = 1000000
    """Maximum total number of iterations (safety limit). In quasi-static mode
    (QuasiStaticConfig) the run ends when the sphere has reached center_end;
    n_iterations only stops a run that does not get there. In the old
    iteration-driven mode (quasi.enabled = False) it is the run length."""

    grad_tol: float = 1e-6
    """Stopping criterion: stop once the gradient norm falls below this
    value (in practice rarely reached, see the method comparison --
    the process is usually bounded by n_iterations instead)."""

    gamma_lv: float = 0.88
    """Liquid/vapor surface tension gamma_lv (energy per area, in the
    model's own units). All interface energies scale with it: the
    free surface carries gamma_lv*A_lv, the wetted substrate base
    -gamma_lv*cos(theta)*A_sl, the wetted sphere patch
    -gamma_lv*cos(theta_sphere)*A_patch. The equilibrium SHAPE does not
    depend on it (only ratios enter), but the numerical penalty terms
    (volume_penalty, collision_stiffness, substrate_stiffness) keep
    their absolute values, so a smaller gamma_lv makes them relatively
    stronger. The plotted "Surface free energy" is the total
    E = gamma_lv*A_lv - cos(theta)*gamma_lv*A_sl - cos(theta_s)*gamma_lv*A_patch
    (main.py:surface_free_energy); the capillary force follows from it."""

    contact_angle_deg: float = 90.0
    """Target (Young's) equilibrium contact angle between the droplet
    and the flat substrate, in degrees. The contact line is always
    free to slide in x/y (only its height z=0 is fixed); this angle
    controls where it settles:
      90  = neutral wetting -- no wall energy at all (kappa=0), the
            contact line is governed purely by the area/volume terms.
      <90 = more wetting -- the droplet is pulled to spread out
            (larger contact radius).
      >90 = less wetting -- the droplet beads up and pulls the
            contact line inward (smaller contact radius).
    See energy.py:substrate_wall_energy_and_grad for the derivation
    (Young's equation via a line-integral "wall energy")."""

    substrate_stiffness: float = 80.0
    """Penalty weight keeping the whole surface from dipping below the
    substrate z=0 (not just the contact line, which is constrained
    separately). Only matters when something pushes part of the mesh
    down hard enough to fold it under the table -- e.g. the sphere
    obstacle. See energy.py:substrate_penetration_energy_and_grad.
    Keep this roughly the same order of magnitude as volume_penalty
    and ObstacleConfig.collision_stiffness -- much larger values can
    make the different penalty terms fight each other and destabilize
    the (explicit) gradient step."""

    max_step_fraction: float = 0.3
    """Trust region for the explicit step: no vertex may move further in
    ONE iteration than this fraction of its own shortest incident
    edge (excess is scaled down, direction kept). Penalty terms
    (collision, adhesion, volume, wetting) produce forces that do not
    shrink with the mesh size, while triangle edges do -- so on a
    refined mesh a single step could otherwise carry a vertex several
    edge lengths, flip triangles, and blow the whole mesh up (the
    "droplet vanishes / overflow warnings" failure). On a healthy,
    well-resolved run this cap is never reached, so it costs nothing.
    0 disables it (not recommended)."""

    tangential_smoothing_every: int = 10
    """Every this many iterations, move each free vertex part of the way
    (tangential_smoothing_strength) toward its neighbors' centroid,
    tangentially only. 0 = off. See tangential_smoothing_strength."""
    tangential_smoothing_strength: float = 0.3
    """Fraction of the way toward the neighbors' centroid (0.3 = 30 %),
    tangentially only (mesh.py:
    tangential_smooth_step). Area minimization only determines the
    NORMAL motion of the surface; the tangential part of the discrete
    flow is a numerical artifact that piles vertices up (without this,
    ~57 vertices end up within 1e-3 of the apex), which starves the
    trust region there and makes the apex relax very slowly. 0 = off."""


@dataclass
class ObstacleConfig:
    """A movable rigid sphere the droplet can be dragged/deformed
    around (see obstacle.py). This is a geometric collision + adhesion
    obstacle with an exact Young-angle wetting term (wetting.py).
    Droplet and sphere never separate topologically (no pinch-off).

    On the periodic strip (MeshConfig.geometry = "strip") the obstacle is a
    CYLINDER instead: its axis runs along y through (x, z) of the centre and
    spans the whole cell (the y of the centre does not matter), `radius` is
    its radius, and it moves along the same path in the x-z plane. The
    settings below apply to it in the same way."""

    enabled: bool = True
    """False disables the obstacle entirely (no sphere drawn, no extra
    energy term -- behaves exactly like before this feature existed)."""

    radius: float = 100.0
    """Sphere radius. Together with MeshConfig.target_volume, the default
    scenario is now a physically-scaled example (e.g. micrometers: a
    100 um bead pressed into a ~130000 um^3 droplet) rather than the
    earlier dimensionless (radius ~1) toy scale -- see the long
    comment on MeshConfig.target_volume for how the driver keeps the
    solver's OTHER absolute-valued constants consistent at this scale."""

    center_start: Tuple[float, float, float] = (0.0, 0.0, 125.0)
    """Start of the sphere path (see center_end)."""
    center_end: Tuple[float, float, float] = (50.0, 0.0, 125.0)
    """Straight sphere path from center_start to center_end (physical units,
    NOT rescaled with the mesh). With QuasiStaticConfig.enabled (default) the
    sphere moves in steps along this line and only moves on once the liquid
    bridge has relaxed (see QuasiStaticConfig); the plots then use the tip
    x-coordinate (sphere centre x) as their x-axis. Start == end: one
    equilibrium at a fixed position. With quasi-static mode off the sphere
    moves linearly over solver.n_iterations iterations instead.
    Pick positions that touch the droplet's SURFACE (a single-sheet surface
    mesh cannot represent a sphere that enters the liquid; with wetting that
    ends in the "wrapping around the sphere" stop from solver.py). With
    radius 100 the sphere's bottom point is at center[2] - radius = 25 for
    the default z = 125, i.e. it dips into the ~40-tall droplet."""

    collision_stiffness: float = 80.0
    """How hard vertices are pushed back out once the sphere overlaps
    them (quadratic penalty, same style as SolverConfig.volume_penalty
    -- keep it roughly the same order of magnitude as that and
    SolverConfig.substrate_stiffness). Too small -> the mesh visibly
    sinks into the sphere; too large -> the different penalty terms
    fight each other (SolverConfig.max_step_fraction keeps this from
    blowing up, but it then converges slowly)."""

    adhesion_strength: float = 0.0
    """How strongly nearby surface points are pulled onto the sphere
    once within capture_radius. This is a numerical "capture" aid
    that gets the surface into contact; with wetting_enabled the
    actual contact physics (energy, angle) is handled by the wetted
    patch below, and adhesion only acts on the not-yet-wetted rest.
    DEFAULT 0 (off). Adhesion is a per-vertex point force that does
    not shrink with the mesh size, while the surface-tension force per
    vertex scales with the triangle area (~h^2); on the fine mesh
    after a remesh, adhesion was measured at 10-18x the surface-
    tension force on the two rows next to the contact line. It drags
    a whole band of the sheet onto the sphere (92-94 % of all vertices
    ended up "wetted"), distorts the rows next to the contact line and
    thereby falsifies the contact angle at the sphere. With 0 the
    contact still forms (collision + snap-distance capture, see
    wetting_snap_distance); the wetted share was 20-47 % instead.
    If you switch it on, keep it small (a value of 3.0 used to end in
    the "wrapping" stop)."""

    capture_radius: float = 0.25
    """Distance from the sphere surface within which adhesion acts."""

    wetting_enabled: bool = True
    """True: the part of the surface in contact with the sphere becomes
    a genuine wetted patch (wetting.py). Its facets are treated as
    liquid/SOLID interface -- they are held on the sphere and carry
    no liquid/vapor surface energy (weight 0 in the area term), just
    like the flat substrate's wetted base is not part of the surface
    at all. The patch's boundary loop is the explicit three-phase
    contact line and gets the Young's-equation energy
    -cos(theta_Y) * (wetted area on the sphere). Patch membership is
    recomputed from the current geometry every iteration (no memory /
    hysteresis -- see wetting.py). False = collision + adhesion only."""

    wetting_snap_distance: float = 0.01
    """A vertex is in contact ("wetted") when it is within this distance
    of the sphere surface, on either side. Wetted vertices are then
    projected exactly onto the sphere. NOTE: like the other absolute
    lengths, main.py multiplies it by the mesh scale (x53.8 for the
    default volume), so 0.01 means ~0.54 in the working units.
    IMPORTANT: keep the scaled value well below the dome edge length
    (here ~2-3.5): with the former default 0.06 (-> 3.2, i.e. MORE than
    one edge) the first row of dome vertices next to the contact line was
    re-captured onto the sphere in every iteration, which pinned the line:
    for theta_sphere = 120 deg the static angle stayed at ~100 deg instead
    of 120 and the line could hardly recede (hysteresis). With 0.01 the
    static angle is 119-120 deg. Too small -> contact struggles to
    establish and can flicker (0.003 also works in the tests)."""

    wetting_contact_angle_deg: float = 90.0
    """Target (Young's) contact angle for the sphere, same convention as
    SolverConfig.contact_angle_deg for the substrate: 90 = neutral (no
    wetting energy, kappa_sphere=0), <90 = wetting (the patch is
    rewarded for growing), >90 = non-wetting (rewarded for
    shrinking). Independent from the substrate's contact angle since
    a real system can have different surface chemistry on the two
    materials."""

    wetting_min_patch_vertices: int = 6
    """Ignore contact (treat as not wetted) unless at least this many
    vertices are wetted: a loop from a handful of vertices is too
    coarse a discretization of a contact line."""


@dataclass
class OutputConfig:
    """What the driver hands to its sinks (HDF5 file, live window, console)."""

    every: int = 200
    """Only for the iteration-driven mode (QuasiStaticConfig.enabled = False or
    no sphere): record a frame every how many iterations (plus one at every
    remesh). In quasi-static mode a frame is recorded exactly when a sphere
    step has converged, independent of this value. (Was VisConfig.render_every.)"""

    checkpoint_every: int = 5000
    """Overwrite the restart checkpoint in the output file every this many
    iterations (and at the end of the run). 0 = only at the end."""

    substrate_max_nodes: int = 1_000_000
    """Next to every run file, `<run>.substrate.dat` holds the wettability of the
    substrate (roughness and defects) on a grid, see substrate_map.py: input for
    other programs and for roughness.mode = "file". This is the largest number
    of grid nodes (about 24 bytes each) used to resolve the defects; a random
    field is always written on its own grid, which can be larger. 0 = do not
    write the file (it is always written with roughness.mode = "file")."""


@dataclass
class DefectConfig:
    """One chemical defect on the substrate (defects.py): inside it the wall
    has another Young contact angle than elsewhere
    (SolverConfig.contact_angle_deg), with a smooth transition at its edge.
    A scenario lists any number of them as [[defects]] tables; they add up
    (where two overlap, both changes of cos(theta) apply). Lengths are in the
    same physical units as the obstacle positions, NOT rescaled with the
    mesh. On the periodic strip only what repeats with the cell is allowed:
    stripes along y (angle_deg = 90) and waves whose period along y,
    wavelength / |cos(angle_deg)|, goes a whole number of times into
    MeshConfig.strip_width (any wave along y does). Several waves at 0, 60
    and 120 deg with a common crest point make a hexagonal pattern."""

    shape: str = "disc"
    """"disc": a circular spot (centre center_xy, radius `radius`).
    "stripe": an infinitely long band of half width `radius` whose centre
    line passes through center_xy in the direction angle_deg -- e.g. a
    missing row of particles.
    "wave": the whole substrate, the wettability going smoothly up and down
    across parallel crest lines (cos(theta) varies as a cosine with period
    `wavelength`): contact_angle_deg on the crest lines (through center_xy,
    direction angle_deg), arccos(2 cos(theta_0) - cos(theta_d)) half way
    between them (theta_0 = SolverConfig.contact_angle_deg; 120 on a 90 wall
    gives 60 to 120). radius and transition_fraction are not used."""

    center_xy: Tuple[float, float] = (80.0, 0.0)
    """Centre of the disc, or a point on the stripe's centre line (x, y)."""

    radius: float = 20.0
    """Radius of the disc, or HALF width of the stripe (to the centre of the
    transition zone)."""

    angle_deg: float = 90.0
    """Stripe and wave: direction of the centre (crest) line, measured from
    the x-axis (90 = along y)."""

    contact_angle_deg: float = 120.0
    """Young contact angle on the defect: < 90 = more hydrophilic (the liquid
    is drawn onto it), > 90 = more hydrophobic (the liquid avoids it).
    Wave: the angle on the crest lines."""

    transition_fraction: float = 0.1
    """Total width of the smooth transition zone as a fraction of `radius`
    (0.1 -> from 0.95 to 1.05 times radius from the centre (line); quintic
    smoothstep, C2). It should not be much smaller than the contact-line edge
    length (printed at the start of a run), otherwise the contact line cannot
    resolve it."""

    wavelength: float = 25.0
    """Wave only: period of the wettability across the crest lines (a
    length, like radius). Should span several contact-line edges."""


@dataclass
class RoughnessConfig:
    """Random substrate roughness / chemical disorder (see roughness.py and the
    README section "Random substrate roughness"). Adds a quenched random
    wettability field delta_kappa(x, y) to the wall energy
    E = -gamma_lv * Int_wetted delta_kappa dA (contact-line vertices only).
    Lengths are in the same physical units as the sphere positions and the
    defects (NOT rescaled with the mesh)."""
    enabled: bool = True
    """Master switch."""
    mode: str = "chemical"
    """
    "topography": Gaussian height field h(x, y); local Wenzel factor
      r = sqrt(1 + |grad h|^2), kappa_eff = clip(r * cos(theta_Y), -1, 1).
      NO effect at theta_Y = 90 deg (SolverConfig.contact_angle_deg).
    "chemical":   kappa = cos(theta_Y) + delta_kappa, Gaussian delta_kappa.
    "file":       delta_kappa from the substrate map `file`. It is the complete
      substrate (roughness and defects), so [[defects]] must be empty; the
      amplitude and spectrum settings below are not used."""
    file: Optional[str] = None
    """mode = "file": the substrate map to read (substrate_map.py), e.g. the
    `<run>.substrate.dat` of another run; relative to the working directory. The
    contact angle, the geometry and, on the strip, strip_width must match."""
    seed: int = 0
    """Random seed (fixed -> reproducible realisation; vary it for statistics)."""

    # --- amplitude --------------------------------------------------------
    rms_slope: float = 0.3
    """topography: rms of |grad h| (dimensionless). Keep <~ 0.5."""
    rms_height: Optional[float] = None
    """topography: rms height (a length); if not None it overrides rms_slope."""
    rms_kappa: float = 0.2
    """chemical: rms of delta_kappa. Keep <~ (1 - |cos theta_Y|) / 3, otherwise
    kappa is clipped to [-1, 1] (the printed summary reports the fraction)."""

    # --- spectrum / geometry ----------------------------------------------
    box_size: float = 400.0
    """Side L of the field box, centred on the origin (periodic when generated).
    The contact line must stay inside [-L/2, L/2]^2 (warning otherwise). On
    the periodic strip L is the extent in x only (rounded up to whole grid
    cells); in y the field spans the cell and is periodic with it."""
    q_cutoff: Optional[float] = None
    """Explicit upper wavenumber q_c; None -> from the initial contact-line edge
    length l: q_c = 2 pi / (wavelengths_per_edge * l)."""
    wavelengths_per_edge: float = 4.0
    """lambda_c = wavelengths_per_edge * l. 4 keeps even the squared slope below
    the Nyquist limit of the contact line; >= 2 is the hard limit."""
    points_per_wavelength: int = 8
    """Grid points per lambda_c of the field grid."""
    max_grid: int = 4096
    """Upper limit of the grid size (N x N)."""
    normalize_sample: bool = True
    """True: this realisation has exactly the requested rms; False: the rms is
    only correct on average over seeds."""


@dataclass
class QuasiStaticConfig:
    """Event-driven (quasi-static) sphere motion, see quasistatic.py: the sphere
    stands still until the liquid bridge has relaxed, a frame (energy, force,
    shape) is recorded, then it advances by `step` and the relaxation continues
    from the relaxed state (warm start). Needs ObstacleConfig.enabled; the sphere
    path is ObstacleConfig.center_start -> center_end. The plots/slider use the
    tip x-coordinate (sphere centre x). Lengths in physical units."""
    enabled: bool = True
    """False: the old iteration-driven motion (sphere position = iteration /
    n_iterations, frames every OutputConfig.every iterations)."""

    step: float = 0.1
    """Path length per sphere step. Should be clearly smaller than the shortest
    wavelength of the substrate field (RoughnessConfig: lambda_c = 4 * contact
    line edge length, ~20 here) and than the transition width of the defects."""

    adaptive: bool = False
    """False: fixed step; a step that does not converge within max_iter_per_step
    is accepted anyway and marked "not converged" (the frame is recorded).
    True: such a step is rolled back to the last converged state and retried
    with half the step (down to step * min_step_factor); after a step that
    converged quickly (< max_iter_per_step / 3 iterations) the step doubles
    again (up to `step`). Resolves metastable jumps finer, but the frames are
    then unevenly spaced in x."""

    min_step_factor: float = 0.125
    """adaptive only: smallest step = step * min_step_factor."""

    min_iter_per_step: int = 200
    """A step is never declared converged before this many iterations."""

    max_iter_per_step: int = 20000
    """Iteration budget of one step (see `adaptive` for what happens beyond it)."""

    check_every: int = 100
    """Convergence is tested every this many iterations of a step by comparing
    with the state of the previous test."""

    tol_energy: float = 2e-6
    """|E - E_prev| / (gamma_lv * V0^(2/3)) below this ..."""
    tol_force: float = 1e-5
    """... and max |F - F_prev| / (gamma_lv * V0^(1/3)) over the force components ..."""
    tol_step: float = 1e-4
    """... and the largest vertex move of one iteration within the last window,
    relative to V0^(1/3), all below their tolerance => converged. (E_prev,
    F_prev: values at the previous test.) The scales make the tolerances
    independent of the physical size of the droplet."""
    tol_balance: float = 0.0
    """If > 0, a step also needs the liquid in force balance along the
    substrate: |(x, y) components of the energy gradient (constraints projected
    out), summed over all vertices| / (gamma_lv * V0^(1/3)) below this. That sum
    is the net force by which the liquid is still out of balance along the
    substrate; on a homogeneous substrate it is the error of the recorded
    sideways force on the sphere/cylinder. (z is not tested: the gradient keeps
    parts that constraints hold, its z sum does not vanish at equilibrium.) 0 switches the test off. The three
    tolerances above only test that little changes any more; on a fine mesh the
    liquid creeps so slowly that they pass long before it has arrived (a ridge
    on a smooth substrate then shows a spurious pinning force)."""


@dataclass
class Config:
    """A complete scenario: one TOML table per group."""

    mesh: MeshConfig = field(default_factory=MeshConfig)
    """Start mesh and remeshing."""
    solver: SolverConfig = field(default_factory=SolverConfig)
    """Relaxation: energy, gradient descent, iteration budget."""
    obstacle: ObstacleConfig = field(default_factory=ObstacleConfig)
    """The rigid sphere: path, contact, wetting."""
    output: OutputConfig = field(default_factory=OutputConfig)
    """Frame and checkpoint cadence."""
    roughness: RoughnessConfig = field(default_factory=RoughnessConfig)
    """Random substrate roughness / chemical disorder."""
    quasi: QuasiStaticConfig = field(default_factory=QuasiStaticConfig)
    """Quasi-static (event-driven) sphere stepping."""
    defects: List[DefectConfig] = field(default_factory=list)
    """Chemical defects on the substrate ([[defects]] tables, any number)."""


def group_class(f):
    """The dataclass of a Config field `f`: its type, or the element type of a
    list group such as `defects`."""
    return get_args(f.type)[0] if get_origin(f.type) is list else f.type


def apply_volume_scale(cfg, mesh_scale):
    """Copy of `cfg` with every value that is expressed in absolute physical
    units rescaled by the length factor `mesh_scale` (see
    MeshConfig.target_volume and mesh.resolve_volume_scale), so a run behaves
    the same (same stability, roughly the same iteration and remesh counts) at
    whatever physical scale target_volume asks for.

    volume_penalty gets s^-4: its gradient contribution scales as length^5,
    one power of length short of the area gradient's length^1 -- see solver.py's
    gE -- so a length^-4 coefficient keeps that term the same size relative to
    the others. collision_stiffness/adhesion_strength/substrate_stiffness are
    NOT touched: their gradient (2*k*gap*n_hat) is already length^1, matching
    the area gradient with a dimensionless k.

    Display values (substrate size, curvature colour limits) belong to the
    viewer, which applies the same factor itself (RunInfo.mesh_scale).

    Periodic strip (mesh.geometry = "strip"): `mesh_scale` scales the cross
    section only, the cell width is strip_width. The penalty then acts per
    cell length: volume_penalty is further divided by the cell width in
    units of the start half width, strip_width / (mesh_scale * radius).
    Without that the volume mode would stiffen in proportion to the width
    (the cell volume and the number of vertices both grow with it), and a
    wide cell would oscillate at the default learning_rate; with it the
    relative volume deficit at equilibrium does not depend on the width."""
    cfg = copy.deepcopy(cfg)
    if mesh_scale != 1.0:
        cfg.solver.volume_penalty /= mesh_scale ** 4
        cfg.obstacle.wetting_snap_distance *= mesh_scale
        cfg.obstacle.capture_radius *= mesh_scale
    if cfg.mesh.geometry == "strip":
        cfg.solver.volume_penalty /= cfg.mesh.strip_width / (mesh_scale * cfg.mesh.radius)
    return cfg


class ConfigError(ValueError):
    """A configuration file or override that does not match the dataclasses."""


def _suggest(name, candidates):
    close = difflib.get_close_matches(name, list(candidates), n=1)
    return f" (did you mean '{close[0]}'?)" if close else ""


def _coerce(value, tp, where):
    """`value` (as parsed from TOML) checked against the annotation `tp`."""
    origin, args = get_origin(tp), get_args(tp)
    if origin is Union:
        if value is None and type(None) in args:
            return None
        inner = [a for a in args if a is not type(None)]
        return _coerce(value, inner[0], where)
    if tp is bool:
        if isinstance(value, bool):
            return value
    elif tp is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif tp is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(value):
                raise ConfigError(f"{where}: expected a finite number, got {value!r}")
            return float(value)
    elif tp is str:
        if isinstance(value, str):
            return value
    elif tp is tuple or origin is tuple:
        if isinstance(value, (list, tuple)):
            if args and args[-1] is not Ellipsis:
                if len(value) != len(args):
                    raise ConfigError(f"{where}: expected {len(args)} values, got {len(value)}")
                return tuple(_coerce(v, a, f"{where}[{k}]") for k, (v, a) in enumerate(zip(value, args)))
            if any(isinstance(v, float) and not math.isfinite(v) for v in value):
                raise ConfigError(f"{where}: expected finite numbers, got {list(value)!r}")
            return tuple(float(v) if isinstance(v, int) and not isinstance(v, bool) else v for v in value)
    else:
        return value
    name = getattr(tp, "__name__", str(tp))
    raise ConfigError(f"{where}: expected {name}, got {value!r}")


def dataclass_from_dict(obj, values, where):
    """Sets the fields of the dataclass instance `obj` from the dict `values`
    (in place, strictly checked); returns `obj`."""
    known = {f.name: f for f in fields(obj)}
    for key, value in values.items():
        if key not in known:
            raise ConfigError(f"unknown key '{where}.{key}'{_suggest(key, known)}")
        f = known[key]
        if is_dataclass(f.type):
            if not isinstance(value, dict):
                raise ConfigError(f"'{where}.{key}' must be a table")
            dataclass_from_dict(getattr(obj, key), value, f"{where}.{key}")
        else:
            setattr(obj, key, _coerce(value, f.type, f"{where}.{key}"))
    return obj


def parse_override(text):
    """'section.key=value' -> (['section', 'key'], value). `value` is parsed
    as a TOML value (number, boolean, array, quoted string); anything that is
    not valid TOML is taken as a plain string."""
    path, sep, raw = text.partition("=")
    if not sep or not path.strip():
        raise ConfigError(f"override '{text}' is not of the form section.key=value")
    try:
        value = tomllib.loads(f"v = {raw.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw.strip()
    return [p.strip() for p in path.split(".")], value


def apply_overrides(table, overrides):
    """Applies 'section.key=value' strings to the nested dict `table` (in place)."""
    for text in overrides:
        keys, value = parse_override(text)
        d = table
        for k in keys[:-1]:
            if isinstance(d, list):              # defects.0.radius = ...: an entry of a list of tables
                if not (k.isdigit() and int(k) < len(d)):
                    raise ConfigError(f"override '{text}': no entry '{k}' (there are {len(d)})")
                d = d[int(k)]
                continue
            d = d.setdefault(k, {})
            if not isinstance(d, (dict, list)):
                raise ConfigError(f"override '{text}': '{k}' is not a table")
        if isinstance(d, list):
            raise ConfigError(f"override '{text}': give an entry number, e.g. '{'.'.join(keys)}.0.key=value'")
        d[keys[-1]] = value
    return table


VIEWER_TABLE = "viewer"


def from_table(table):
    """Config from a parsed TOML dict (the [viewer] table is ignored here)."""
    cfg = Config()
    groups = {f.name: f for f in fields(Config)}
    for name, values in table.items():
        if name == VIEWER_TABLE:
            continue
        if name not in groups:
            raise ConfigError(f"unknown table [{name}]{_suggest(name, set(groups) | {VIEWER_TABLE})}")
        cls = group_class(groups[name])
        if cls is not groups[name].type:          # a list group: [[name]] tables
            if not (isinstance(values, list) and all(isinstance(v, dict) for v in values)):
                raise ConfigError(f"'{name}' must be a list of tables ([[{name}]])")
            setattr(cfg, name, [dataclass_from_dict(cls(), v, f"{name}[{k}]") for k, v in enumerate(values)])
            continue
        if not isinstance(values, dict):
            raise ConfigError(f"'{name}' must be a table ([{name}])")
        dataclass_from_dict(getattr(cfg, name), values, name)
    check_choices(cfg)
    return cfg


# String fields with a fixed set of values, checked when a scenario is loaded.
CHOICES = {
    ("mesh", "geometry"): ("droplet", "strip"),
    ("solver", "method"): ("gd",),
    ("solver", "preconditioner"): ("sobolev", "none"),
}


DEFECT_SHAPES = ("disc", "stripe", "wave")

# Features that cannot (yet) be combined with the periodic strip.
STRIP_UNSUPPORTED = ()


def check_choices(cfg):
    """ConfigError unless every field in CHOICES has one of its allowed values
    and the chosen geometry supports every enabled feature."""
    for (group, name), allowed in CHOICES.items():
        value = getattr(getattr(cfg, group), name)
        if value not in allowed:
            raise ConfigError(f"{group}.{name} = {value!r}: choose one of {', '.join(map(repr, allowed))}")
    if not cfg.quasi.tol_balance >= 0:
        raise ConfigError("quasi.tol_balance must be >= 0 (0 switches the force-balance test off)")
    if cfg.mesh.geometry == "strip":
        on = [f"{g}.{n}" for g, n in STRIP_UNSUPPORTED if getattr(getattr(cfg, g), n)]
        if on:
            raise ConfigError(f"mesh.geometry = 'strip' does not support {', '.join(on)} yet: "
                              f"set {' and '.join(on)} = false")
        if cfg.mesh.remesh_enabled and cfg.mesh.remesh_split_mode != "local":
            raise ConfigError("mesh.geometry = 'strip' remeshes with mesh.remesh_split_mode = 'local' only")
        if not (cfg.mesh.strip_width > 0 and cfg.mesh.strip_n_across >= 2):
            raise ConfigError("mesh.geometry = 'strip' needs strip_width > 0 and strip_n_across >= 2")
        if cfg.mesh.strip_line_len < 0 or cfg.mesh.strip_line_band <= 0:
            raise ConfigError("mesh.strip_line_len must be >= 0 and mesh.strip_line_band > 0")
        if cfg.mesh.strip_line_len > 0 and cfg.mesh.remesh_enabled:
            raise ConfigError("mesh.strip_line_len > 0 (fine contact lines) needs mesh.remesh_enabled = false: "
                              "remeshing would coarsen the fine zone again")
    if cfg.roughness.enabled and cfg.roughness.mode == "file":
        if not cfg.roughness.file:
            raise ConfigError("roughness.mode = 'file' needs roughness.file, the substrate map to read")
        if cfg.defects:
            raise ConfigError("roughness.mode = 'file': the substrate map is the complete substrate and may "
                              "already contain the defects; remove the [[defects]] tables")
    for k, d in enumerate(cfg.defects):
        if d.shape not in DEFECT_SHAPES:
            raise ConfigError(f"defects[{k}].shape = {d.shape!r}: choose one of "
                              f"{', '.join(map(repr, DEFECT_SHAPES))}")
        if not (d.radius > 0 and d.transition_fraction > 0):
            raise ConfigError(f"defects[{k}]: radius and transition_fraction must be > 0")
        if d.shape == "wave":
            if not d.wavelength > 0:
                raise ConfigError(f"defects[{k}]: wavelength must be > 0")
            k0, kd = math.cos(math.radians(cfg.solver.contact_angle_deg)), math.cos(math.radians(d.contact_angle_deg))
            if abs(2 * k0 - kd) > 1 + 1e-12:
                raise ConfigError(f"defects[{k}]: a wave from {d.contact_angle_deg} deg on a "
                                  f"{cfg.solver.contact_angle_deg} deg wall would need cos(theta) = "
                                  f"{2 * k0 - kd:.3f} half way between the crests (outside [-1, 1])")
        if cfg.mesh.geometry == "strip":
            along_y = d.angle_deg % 180.0 == 90.0
            if d.shape == "wave" and not along_y:
                # the wave repeats with the cell if W fits a whole number of its periods in y
                period_y = d.wavelength / abs(math.cos(math.radians(d.angle_deg)))
                n = cfg.mesh.strip_width / period_y
                if abs(n - round(n)) > 1e-6 * max(1.0, n) or round(n) < 1:
                    m = max(1, round(n))
                    raise ConfigError(f"defects[{k}]: an oblique wave on the periodic strip must repeat with the "
                                      f"cell: its period along y, wavelength / |cos(angle_deg)| = {period_y:.6g}, "
                                      f"goes {n:.6g} times into strip_width = {cfg.mesh.strip_width:g} "
                                      f"(a whole number is needed, e.g. strip_width = {m * period_y:.9g})")
            elif not (d.shape in ("stripe", "wave") and along_y):
                raise ConfigError(f"defects[{k}]: on the periodic strip only stripes along y (angle_deg = 90) "
                                  f"and waves that repeat with the cell are allowed")


def loads(text, overrides=()):
    """(Config, table) from TOML text plus overrides; `table` is the parsed
    dict after the overrides, incl. a [viewer] table if any."""
    try:
        table = tomllib.loads(text)
    except tomllib.TOMLDecodeError as err:
        raise ConfigError(f"invalid TOML: {err}") from None
    apply_overrides(table, overrides)
    return from_table(table), table


def load(path, overrides=()):
    """(Config, table) from a TOML file plus overrides (see loads)."""
    with open(path, "rb") as f:
        text = f.read().decode()
    return loads(text, overrides)


def _toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        r = repr(v)
        return {"inf": "inf", "-inf": "-inf", "nan": "nan"}.get(r, r)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise ConfigError(f"cannot write {v!r} to TOML")


def field_docs(cls):
    """{field name: docstring} of a dataclass (the string literal directly
    below each field), read from the source."""
    tree = ast.parse(inspect.getsource(cls))
    body = tree.body[0].body
    docs = {}
    for node, nxt in zip(body, body[1:] + [None]):
        if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and isinstance(nxt, ast.Expr)
                and isinstance(nxt.value, ast.Constant) and isinstance(nxt.value.value, str)):
            docs[node.target.id] = inspect.cleandoc(nxt.value.value)
    return docs


def to_table(cfg):
    """Nested dict of all set (non-None) values of a Config or group (a list
    group becomes a list of dicts)."""
    out = {}
    for f in fields(cfg):
        v = getattr(cfg, f.name)
        if is_dataclass(v):
            out[f.name] = to_table(v)
        elif isinstance(v, list) and all(is_dataclass(x) for x in v):
            out[f.name] = [to_table(x) for x in v]
        elif v is not None:
            out[f.name] = list(v) if isinstance(v, tuple) else v
    return out


def dumps_table(table, docs=None):
    """TOML text of a two-level dict {table: {key: value}}; `docs` maps table
    name -> {key: docstring} to write as comments above each key."""
    lines = []

    def block(header, name, values):
        lines.append(header)
        for key, v in values.items():
            doc = (docs or {}).get(name, {}).get(key)
            if doc:
                lines.extend("# " + d if d else "#" for d in doc.split("\n"))
            lines.append(f"{key} = {_toml_value(v)}")
            if doc:
                lines.append("")
        lines.append("")

    for name, values in table.items():
        if isinstance(values, list):             # a list of tables: [[name]] blocks (none for an empty list)
            for v in values:
                block(f"[[{name}]]", name, v)
        else:
            block(f"[{name}]", name, values)
    return "\n".join(lines).rstrip() + "\n"


def dumps(cfg, viewer=None, docs=False):
    """Complete TOML text of `cfg` (every field, so the file does not depend on
    the defaults of the code version that reads it), plus the [viewer] table
    `viewer` (a dict) if given. With `docs`, every key is preceded by its
    documentation as comments."""
    table = to_table(cfg)
    doc = {f.name: field_docs(group_class(f)) for f in fields(cfg)} if docs else None
    if viewer:
        table[VIEWER_TABLE] = viewer
    return dumps_table(table, doc)
