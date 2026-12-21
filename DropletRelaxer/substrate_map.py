"""The substrate's wettability on a grid, as a text file next to every run file.

The complete heterogeneity of the wall that a run used -- the random roughness
(roughness.py) plus all defects (defects.py) -- is one scalar field

    delta_kappa(x, y) = cos(theta(x, y)) - cos(theta_0),

theta_0 = SolverConfig.contact_angle_deg.  `<run>.substrate.dat` holds its
values at the NODES of a rectangular grid; between the nodes the field is
BILINEAR.  Two programs that read the file and interpolate bilinearly work on
exactly the same field: DropletRelaxer itself (`roughness.mode = "file"`) and,
for instance, a wall-potential fix in LAMMPS.

File format (text; `#` starts a comment, blank lines are ignored)

    format 1
    geometry strip            droplet | strip (periodic in y)
    gamma_lv 0.88             as used in the run (delta_kappa does not depend on it)
    kappa0 0.0                cos(theta_0)
    grid NX NY                number of NODES in x and y (both ends included)
    origin X0 Y0              position of the first node
    spacing DX DY             node distances (DX and DY may differ)
    periodic PX PY            1: the last node repeats the first one
    roughness chemical        none | chemical | topography | file
    defects 0                 number of defects contained in the field
    error 0                   largest interpolation error found (see below)
    values
    ...                       NX * NY numbers, x fastest, any line breaks

Lengths are those of the scenario (obstacle positions, defects), i.e. sigma in
an LJ scenario; nothing has to be rescaled.  All numbers have 17 significant
digits, so reading them back gives the same doubles.

In cell (i, j) with t = (x - x_i) / DX and w = (y - y_j) / DY

    dk     = (1-w) [(1-t) k00 + t k10] + w [(1-t) k01 + t k11]
    d/dx   = [(1-w) (k10 - k00) + w (k11 - k01)] / DX
    d/dy   = [(1-t) (k01 - k00) + t (k11 - k10)] / DY

(k10: the neighbour in x).  The gradient is the derivative of the
interpolant, so a force built from it conserves the energy; it jumps from cell
to cell, the energy does not.

Grid.  A random field already lives on a grid and is stored as it is, without
loss.  Defects are analytic and get sampled: CELLS_PER_WAVE cells per
wavelength, CELLS_PER_STEP per transition zone, separately in x and y (a
stripe along y needs a single cell in y).  On a roughness grid the cells are
divided by whole numbers, which leaves the bilinear roughness unchanged.
`output.substrate_max_nodes` limits the size; the error that remains is
measured in the cell centres and written to the file.
"""

import copy
import math
import os
import warnings

import numpy as np

from . import __version__
from .config import ConfigError
from .defects import indicator
from .roughness import RoughnessField

FORMAT = 1
SUFFIX = ".substrate.dat"
CELLS_PER_WAVE = 32
CELLS_PER_STEP = 16
WARN_ERROR = 0.02       # relative to the strongest defect


def map_path(run_path):
    """The substrate file that belongs to a run file."""
    return os.path.splitext(str(run_path))[0] + SUFFIX


def substrate_comment(cfg, run_path):
    """Where the field comes from, for the comment lines of the file."""
    lines = [f"written by DropletRelaxer {__version__} for {os.path.basename(str(run_path))}"]
    r = cfg.roughness
    if r.enabled:
        lines.append(f"roughness: file {r.file}" if r.mode == "file" else
                     f"roughness: {r.mode}, seed {r.seed}, "
                     + (f"rms_kappa {r.rms_kappa:g}" if r.mode == "chemical" else
                        f"rms_slope {r.rms_slope:g}" if r.rms_height is None else f"rms_height {r.rms_height:g}")
                     + f", q_cutoff {r.q_cutoff or 'from the mesh'}")
    for d in cfg.defects:
        size = f"wavelength {d.wavelength:g}" if d.shape == "wave" else \
            f"radius {d.radius:g}, transition_fraction {d.transition_fraction:g}"
        lines.append(f"defect: {d.shape} at {tuple(d.center_xy)}, angle_deg {d.angle_deg:g}, {size}, "
                     f"contact_angle_deg {d.contact_angle_deg:.9g}")
    return "\n".join(lines)


class SubstrateMap:
    """Node values `values[j, i]` of delta_kappa at (x0 + i dx, y0 + j dy)."""

    def __init__(self, values, x0, y0, dx, dy, kappa0, gamma_lv=1.0, geometry="droplet",
                 roughness="none", defects=0, error=0.0):
        self.values = np.asarray(values, dtype=np.float64)
        self.x0, self.y0, self.dx, self.dy = float(x0), float(y0), float(dx), float(dy)
        self.kappa0, self.gamma_lv = float(kappa0), float(gamma_lv)
        self.geometry, self.roughness, self.defects, self.error = geometry, roughness, int(defects), float(error)

    @property
    def periodic(self):
        """(x, y): does the last node repeat the first one?"""
        v = self.values
        tol = 1e-12
        return (bool(np.abs(v[:, -1] - v[:, 0]).max() <= tol), bool(np.abs(v[-1] - v[0]).max() <= tol))


def _cell_sizes(defects):
    """Largest cells (dx, dy) that resolve every defect."""
    dx = dy = math.inf
    for d in defects:
        if d.shape == "wave":
            h = d.wavelength / CELLS_PER_WAVE
        else:
            h = d.radius * min(d.transition_fraction, 2.0) / CELLS_PER_STEP
        if d.shape == "disc":
            dx, dy = min(dx, h), min(dy, h)
            continue
        sx, sy = abs(math.sin(math.radians(d.angle_deg))), abs(math.cos(math.radians(d.angle_deg)))
        if sx > 1e-9:
            dx = min(dx, h / sx)
        if sy > 1e-9:
            dy = min(dy, h / sy)
    return dx, dy


def _defect_kappa(defects, kappa0, x, y):
    """Sum over the defects at the grid x[i], y[j]: array [j, i]."""
    out = np.zeros((len(y), len(x)))
    for d in defects:
        out += (math.cos(math.radians(d.contact_angle_deg)) - kappa0) * indicator(d, x[None, :], y[:, None])
    return out


def _refine(nodes, m, axis):
    """Linear interpolation of node values onto m times finer cells along `axis`."""
    if m == 1:
        return nodes
    a = np.moveaxis(nodes, axis, 0)
    t = np.arange(m).reshape((m,) + (1,) * (a.ndim - 1)) / m
    fine = (a[:-1, None] * (1.0 - t) + a[1:, None] * t).reshape((-1,) + a.shape[1:])
    return np.moveaxis(np.concatenate([fine, a[-1:]]), 0, axis)


def build_map(cfg, field=None, max_nodes=None):
    """The SubstrateMap of a run: `cfg` its (effective) configuration, `field`
    its RoughnessField or None."""
    max_nodes = cfg.output.substrate_max_nodes if max_nodes is None else max_nodes
    if isinstance(field, MapField):             # read from a file: pass it on unchanged
        smap = copy.copy(field.map)
        smap.gamma_lv = float(cfg.solver.gamma_lv)
        return smap
    kappa0 = math.cos(math.radians(cfg.solver.contact_angle_deg))
    strip = cfg.mesh.geometry == "strip"
    defects = list(cfg.defects)
    if field is not None:
        nodes, x0, y0 = field._d, field.x0, field.y0
        base_dx, base_dy, nx, ny = field.dx, field.dy, field.N, field.Ny
    else:
        Lx = float(cfg.roughness.box_size)
        x0, y0, Ly = -0.5 * Lx, (0.0 if strip else -0.5 * Lx), (cfg.mesh.strip_width if strip else Lx)
        nodes, base_dx, base_dy, nx, ny = np.zeros((2, 2)), Lx, Ly, 1, 1
    want_dx, want_dy = _cell_sizes(defects)
    m, n = (max(1, math.ceil(b / w - 1e-9)) for b, w in ((base_dx, want_dx), (base_dy, want_dy)))
    size = (nx * m + 1) * (ny * n + 1)
    if size > max_nodes:                        # coarser again, but never coarser than the roughness grid
        shrink = math.sqrt(size / max_nodes)
        if m < shrink:
            m, n = 1, max(1, min(n, int((max_nodes / (nx + 1) - 1) / ny)))
        elif n < shrink:
            m, n = max(1, min(m, int((max_nodes / (ny + 1) - 1) / nx))), 1
        else:
            m, n = max(1, int(m / shrink)), max(1, int(n / shrink))
    dx, dy = base_dx / m, base_dy / n
    values = _refine(_refine(nodes, m, 1), n, 0)
    error = 0.0
    if defects:
        x, y = x0 + dx * np.arange(nx * m + 1), y0 + dy * np.arange(ny * n + 1)
        extra = _defect_kappa(defects, kappa0, x, y)
        if strip:
            extra[-1] = extra[0]                # the same up to rounding
        mid = 0.25 * (extra[:-1, :-1] + extra[1:, :-1] + extra[:-1, 1:] + extra[1:, 1:])
        error = float(np.abs(mid - _defect_kappa(defects, kappa0, x[:-1] + 0.5 * dx, y[:-1] + 0.5 * dy)).max())
        amp = max(abs(math.cos(math.radians(d.contact_angle_deg)) - kappa0) for d in defects)
        if error > WARN_ERROR * amp:
            warnings.warn(f"substrate map: the defects are resolved only coarsely (interpolation error "
                          f"{error:.2g} = {error / amp:.0%} of the strongest defect); raise "
                          f"output.substrate_max_nodes (now {max_nodes}) or reduce roughness.box_size")
        values = values + extra
    return SubstrateMap(values, x0, y0, dx, dy, kappa0, cfg.solver.gamma_lv, cfg.mesh.geometry,
                        cfg.roughness.mode if field is not None else "none", len(defects), error)


def write_map(path, smap, comment=""):
    """Writes the file (format: module docstring); complete or not at all."""
    ny, nx = smap.values.shape
    px, py = smap.periodic
    k = smap.kappa0 + smap.values
    head = ["# DropletRelaxer substrate map: delta_kappa(x, y) = cos(theta(x, y)) - kappa0",
            "# at the nodes x = X0 + i DX, y = Y0 + j DY (x fastest); bilinear in between",
            *(f"# {line}" for line in comment.splitlines()),
            f"# cos(theta) from {k.min():.6g} to {k.max():.6g}",
            f"format {FORMAT}", f"geometry {smap.geometry}", f"gamma_lv {smap.gamma_lv:.17g}",
            f"kappa0 {smap.kappa0:.17g}", f"grid {nx} {ny}", f"origin {smap.x0:.17g} {smap.y0:.17g}",
            f"spacing {smap.dx:.17g} {smap.dy:.17g}", f"periodic {int(px)} {int(py)}",
            f"roughness {smap.roughness}", f"defects {smap.defects}", f"error {smap.error:.3g}", "values"]
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(head) + "\n")
        flat, per_line = smap.values.ravel(), 5
        block = 10000 * per_line
        for a in range(0, len(flat), block):
            part = flat[a:a + block].tolist()
            f.write("\n".join(" ".join(["%.17g" % v for v in part[i:i + per_line]])
                              for i in range(0, len(part), per_line)) + "\n")
    os.replace(tmp, path)


def read_map(path):
    """The SubstrateMap in a file; ConfigError if it is not a valid one."""
    try:
        with open(path) as f:
            text = f.read()
    except (OSError, UnicodeDecodeError) as err:
        raise ConfigError(f"substrate map {path}: cannot be read ({err})") from None
    keys, lines = {}, iter(text.splitlines())
    try:
        for line in lines:
            words = line.split("#")[0].split()
            if words == ["values"]:
                break
            if words:
                keys[words[0]] = words[1:]
        else:
            raise ValueError("no line `values`")
        if int(keys["format"][0]) != FORMAT:
            raise ValueError(f"format {keys['format'][0]}, this version reads format {FORMAT}")
        nx, ny = map(int, keys["grid"])
        dx, dy = map(float, keys["spacing"])
        values = np.array(" ".join(line.split("#")[0] for line in lines).split(), dtype=np.float64)
        if nx < 2 or ny < 2 or not (dx > 0 and dy > 0 and math.isfinite(dx * dy)):
            raise ValueError("needs at least 2 x 2 nodes and positive spacings")
        if values.size != nx * ny:
            raise ValueError(f"{values.size} values instead of {nx} x {ny}")
        if not np.isfinite(values).all():
            raise ValueError("values that are not finite")
        return SubstrateMap(values.reshape(ny, nx), *map(float, keys["origin"]), dx, dy,
                            float(keys["kappa0"][0]), float(keys.get("gamma_lv", ["1"])[0]), keys["geometry"][0],
                            keys.get("roughness", ["none"])[0], int(keys.get("defects", ["0"])[0]),
                            float(keys.get("error", ["0"])[0]))
    except KeyError as err:
        raise ConfigError(f"substrate map {path}: no line `{err.args[0]}`") from None
    except (ValueError, IndexError, TypeError) as err:
        raise ConfigError(f"substrate map {path}: {err}") from None


class MapField(RoughnessField):
    """The field of a SubstrateMap: energy and gradient as for the random
    field, with rectangular cells."""

    def __init__(self, cfg, smap):
        self.cfg, self.map, self.kappa0 = cfg, smap, smap.kappa0
        self.q_L = self.q_c = None
        self.Ny, self.N = (s - 1 for s in smap.values.shape)
        self.dx, self.dy, self.x0, self.y0 = smap.dx, smap.dy, smap.x0, smap.y0
        self.L, self.Ly = self.N * self.dx, self.Ny * self.dy
        self.period_y = self.Ly if smap.geometry == "strip" else None
        self.h = smap.values[:-1, :-1]
        raw = self.kappa0 + smap.values
        self.kappa_eff = np.clip(raw, -1.0, 1.0)[:-1, :-1]
        self.info = {"rms_primary": float(self.h.std()), "clipped": 0.0}
        self._set_nodes(smap.values)

    def display_grid(self):
        """kappa_eff on square cells, at most about 512 along the longer side."""
        d = max(self.L, self.Ly) / 512
        x, y = np.arange(0.5 * d, self.L, d) + self.x0, np.arange(0.5 * d, self.Ly, d) + self.y0
        X, Y = np.meshgrid(x, y)
        return np.clip(self.kappa0 + self.delta_kappa(X, Y), -1.0, 1.0), float(x[0]), float(y[0]), d

    def check_resolution(self, verts, loop, skip_longest=0):
        P = verts[np.asarray(loop), :2]
        l = np.sort(np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1))
        l = l[:-skip_longest] if skip_longest else l
        return f"contact-line edge length: mean {l.mean():.4g}, max {l.max():.4g}"

    def describe(self):
        k = self.kappa0 + self.map.values
        return "\n".join([
            f"mode            : file ({self.cfg.file})",
            f"contains        : roughness {self.map.roughness}, {self.map.defects} defect(s)",
            f"box / grid      : {self.L:g} x {self.Ly:g} / {self.N} x {self.Ny} cells "
            f"(dx = {self.dx:.4g}, dy = {self.dy:.4g})",
            f"cos(theta)      : {k.min():.4g} to {k.max():.4g} (homogeneous wall {self.kappa0:.4g})"])


def load_field(cfg, kappa0, period_y=None):
    """The MapField of `roughness.file`, checked against the scenario."""
    smap = read_map(cfg.file)
    where = f"substrate map {cfg.file}"
    geometry = "droplet" if period_y is None else "strip"
    if smap.geometry != geometry:
        raise ConfigError(f"{where} was made for mesh.geometry = {smap.geometry!r}, not {geometry!r}")
    if abs(smap.kappa0 - kappa0) > 1e-9:
        raise ConfigError(f"{where} belongs to solver.contact_angle_deg = "
                          f"{math.degrees(math.acos(np.clip(smap.kappa0, -1, 1))):.9g}, the scenario has "
                          f"{math.degrees(math.acos(kappa0)):.9g}")
    if period_y is not None:
        width = (smap.values.shape[0] - 1) * smap.dy
        if abs(width - period_y) > 1e-9 * period_y or abs(smap.y0) > 1e-9 * period_y or not smap.periodic[1]:
            raise ConfigError(f"{where} must span one period in y, from 0 to mesh.strip_width = {period_y:.9g} "
                              f"(it spans {smap.y0:.9g} to {smap.y0 + width:.9g})")
    return MapField(cfg, smap)
