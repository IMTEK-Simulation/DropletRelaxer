"""Parameter overview of a run for the viewer's parameter panel: the relevant
settings, the substrate pattern, every other setting that differs from its
default, and the work of the solver so far. Pure functions without VTK (the
panel itself is scene.ParameterPanel)."""

import dataclasses
import math
import os

import numpy as np

from DropletRelaxer.config import Config

from . import fonts as u

MAX_VALUE = 48          # characters of a value before it is cut


def _fmt(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (tuple, list)):
        return "(" + ", ".join(_fmt(x) for x in v) + ")"
    return str(v)


def _line_edges(run):
    """Edge lengths along the substrate contact line(s) of the start mesh
    (on the strip without the two seam segments of the ring)."""
    v, b = np.asarray(run.verts), np.asarray(run.boundary_idx)
    e = np.linalg.norm(v[b] - v[np.roll(b, -1)], axis=1)
    if run.config.mesh.geometry == "strip":
        e = e[e < 0.5 * run.config.mesh.strip_width]
    return e


def _u(description, symbol, unit):
    """Row label 'description symbol (unit)' (symbol may be empty)."""
    return f"{description} {symbol} ({unit})" if symbol else f"{description} ({unit})"


def _vec(v, fmt="{:+.4g}"):
    return "(" + ", ".join(fmt.format(float(x)) for x in v) + ")"


def running_data(run, frame, series=None):
    """The state of the frame shown: position, energy, force, volume, centre
    of mass and its offset to the obstacle."""
    if frame is None:
        return [("frame", "none yet")]
    f = frame
    quasi = run.quasi_static and run.config.obstacle.enabled
    rows = [("frame", f"{f.index + 1}" + (f" of {len(series)}" if series is not None and len(series) else "")),
            (_u("iteration", "n", u.NONE), f"{f.iteration}")]
    if quasi:
        rows.append((_u("tip x-coordinate", u.X_TIP, u.LENGTH), f"{f.x:.6g}"))
        if f.step_iters >= 0:
            rows.append((_u("iterations of this step", "", u.NONE),
                         f"{f.step_iters}" + ("" if f.converged else "  NOT CONVERGED")))
    rows.append((_u("surface free energy", "W", u.ENERGY), f"{f.energy:.8g}"))
    if f.sphere_center is not None:
        rows.append((_u("capillary force", u.F_CAP, u.FORCE), _vec(f.force)))
    dev = f.volume - run.V0
    rows.append((_u("volume", "V", u.VOLUME),
                 f"{f.volume:.7g} (target {run.V0:.7g}, {100.0 * dev / run.V0:+.3f} %)"))
    rows.append((_u("liquid/vapour area", "A", u.AREA), f"{f.area:.7g}"))
    rows.append((_u("centre of mass", "COM", u.LENGTH), _vec(f.com, "{:.4f}")))
    if f.sphere_center is not None:
        d = np.asarray(f.com_offset_xy, dtype=float)
        rows.append((_u("COM offset to obstacle", "d", u.LENGTH),
                     f"{np.hypot(*d):.4g} (dx {d[0]:+.3g}, dy {d[1]:+.3g})"))
        if np.isfinite(f.gap):
            rows.append((_u("gap obstacle-substrate", "h", u.LENGTH), f"{f.gap:.5g}"))
    return rows


def parameter_sections(run, series=None, work=None, frame=None):
    """[(title, [(label, value), ...]), ...] for the run `run`
    (io.frame.RunInfo), first the running data of `frame` (the Frame shown).
    `series`: history.Series of the frames so far (for the solver work);
    `work`: optional dict with any of "evaluations", "iteration", "elapsed"
    (seconds) and "kernels" (live window, run file checkpoint). Every value
    carries its unit in the label (Lennard-Jones units, fonts.py)."""
    cfg = run.config
    given_cfg = getattr(run, "config_unscaled", None) or cfg
    m, s, o, q = cfg.mesh, cfg.solver, cfg.obstacle, cfg.quasi
    strip = m.geometry == "strip"
    shown = set()

    def take(group, *names):
        shown.update(f"{group}.{n}" for n in names)

    sections = [("Running data", running_data(run, frame, series))]

    setup = [("geometry", "periodic strip (2D ridge)" if strip else "droplet")]
    if strip:
        setup.append((_u("cell width", u.L_Y, u.LENGTH), _fmt(m.strip_width)))
    setup += [(_u("volume" + (" per cell" if strip else ""), u.V_0, u.VOLUME), f"{run.V0:.6g}"),
              (_u("surface tension", u.GAMMA_LV, u.TENSION), _fmt(s.gamma_lv)),
              (_u("Young contact angle", u.THETA_Y, u.ANGLE), f"{s.contact_angle_deg:g}")]
    if run.mesh_scale != 1.0:
        setup.append((_u("mesh length scale", "", u.NONE), f"{run.mesh_scale:.6g}"))
    take("mesh", "geometry", "strip_width", "target_volume")
    take("solver", "gamma_lv", "contact_angle_deg")
    sections.append(("Setup", setup))

    edges = _line_edges(run)
    mesh = [("start mesh", f"{len(run.verts)} vertices, {len(run.tris)} triangles")]
    if len(edges):
        mesh.append((_u("contact-line edges", "", u.LENGTH), f"median {np.median(edges):.3g}, min {edges.min():.3g}"))
    if strip:
        mesh.append((_u("vertices across", "", u.NONE), _fmt(m.strip_n_across)))
        if m.strip_line_len > 0:
            mesh.append((_u("refined lines: edges", "", u.LENGTH),
                         f"<= {m.strip_line_len:g} within {m.strip_line_band:g}"))
        mesh.append(("mirror symmetric", _fmt(m.strip_symmetric)))
        take("mesh", "strip_n_across", "strip_line_len", "strip_line_band", "strip_symmetric")
    mesh.append(("remeshing", _fmt(m.remesh_enabled)))
    take("mesh", "remesh_enabled")
    sections.append(("Mesh", mesh))

    if o.enabled:
        ob = [("body", "cylinder, axis along y" if strip else "sphere"),
              (_u("radius", "R", u.LENGTH), _fmt(o.radius)),
              (_u("path of the centre", "", u.LENGTH), f"{_fmt(o.center_start)} {u.ARROW} {_fmt(o.center_end)}"),
              (_u("wetting angle", u.THETA_C, u.ANGLE),
               f"{o.wetting_contact_angle_deg:g}" if o.wetting_enabled else "off")]
        take("obstacle", "enabled", "radius", "center_start", "center_end", "wetting_enabled",
             "wetting_contact_angle_deg")
        sections.append(("Cylinder" if strip else "Sphere", ob))
        if run.quasi_static:
            from DropletRelaxer.obstacle import path_length
            n = int(math.ceil(path_length(o) / q.step - 1e-9)) if q.step > 0 else 0
            L = run.V0 ** (1.0 / 3.0)
            e_scale, f_scale = s.gamma_lv * L * L, s.gamma_lv * L
            qs = [(_u("step", u.DX_TIP, u.LENGTH), f"{q.step:g} ({n} steps{', adaptive' if q.adaptive else ''})"),
                  (_u("tol. energy change", "", u.ENERGY),
                   f"{q.tol_energy:g} × {u.E_SCALE} = {q.tol_energy * e_scale:.3g}"),
                  (_u("tol. force change", "", u.FORCE),
                   f"{q.tol_force:g} × {u.F_SCALE} = {q.tol_force * f_scale:.3g}"),
                  (_u("tol. vertex move", "", u.LENGTH), f"{q.tol_step:g} × {u.L_SCALE} = {q.tol_step * L:.3g}"),
                  (_u("tol. force balance", "", u.FORCE),
                   f"{q.tol_balance:g} × {u.F_SCALE} = {q.tol_balance * f_scale:.3g}" if q.tol_balance > 0
                   else "off"),
                  (_u("iterations per step", "", u.NONE), f"{q.min_iter_per_step} .. {q.max_iter_per_step}")]
            take("quasi", "enabled", "step", "adaptive", "tol_energy", "tol_force", "tol_step", "tol_balance",
                 "min_iter_per_step", "max_iter_per_step")
            sections.append(("Quasi-static stepping", qs))

    given = given_cfg.solver          # as in the scenario; the penalty also as rescaled for the run
    sol = [("method", f"{given.method}, preconditioner {given.preconditioner}"),
           (_u("learning rate", u.ETA, f"{u.SIGMA}²/{u.EPS}"), _fmt(given.learning_rate)),
           (_u("Sobolev weight", u.ALPHA, u.NONE), _fmt(given.sobolev_alpha)),
           (_u("volume penalty", "k", f"{u.EPS}/{u.SIGMA}{u.POW6}"),
            f"{s.volume_penalty:.4g}" + (f" (scenario {_fmt(given.volume_penalty)})"
                                         if s.volume_penalty != given.volume_penalty else "")),
           (_u("iteration limit", "", u.NONE), _fmt(given.n_iterations))]
    take("solver", "method", "preconditioner", "learning_rate", "sobolev_alpha", "volume_penalty", "n_iterations")
    sections.append(("Solver", sol))

    sub = []
    k0 = math.cos(math.radians(s.contact_angle_deg))
    for k, d in enumerate(cfg.defects):
        dk = math.cos(math.radians(d.contact_angle_deg)) - k0
        if d.shape == "wave":
            sub.append((f"[{k}] wave {u.LAMBDA} ({u.LENGTH}), dir. ({u.ANGLE})",
                        f"{d.wavelength:g}, {d.angle_deg:g}, {u.DELTA} {dk:+.4g}"))
        else:
            sub.append((f"[{k}] {d.shape} r ({u.LENGTH}), {u.THETA} ({u.ANGLE})",
                        f"{d.radius:g} at {_fmt(d.center_xy)}, {d.contact_angle_deg:g}"))
    r = cfg.roughness
    if r.enabled and r.mode == "file":
        sub.append(("substrate map", os.path.basename(r.file or "")))
    elif r.enabled:
        sub.append((_u("roughness, rms", f"{u.DELTA}{u.KAPPA}", u.NONE),
                    f"{r.rms_kappa:g} ({r.mode}, rms slope {r.rms_slope:g}, seed {r.seed})"))
    take("roughness", "enabled", "mode", "file", "rms_kappa", "rms_slope", "seed")
    sections.append(("Substrate", sub or [("pattern", "none (homogeneous)")]))

    other = non_default(given_cfg, shown)
    if other:
        sections.append(("Other non-default settings", other))
    sections.append(("Solver work", solver_work(run, series, work)))
    return sections


def _unit_of(name):
    """Unit of a config field guessed from its name, or None (unknown)."""
    if name.endswith("_deg"):
        return u.ANGLE
    if any(k in name for k in ("radius", "distance", "height", "width", "_len", "center", "box_size")):
        return u.LENGTH
    return None


def non_default(cfg, skip=()):
    """(group.name, value) of every field of `cfg` (Config) that differs from
    the default, except the `skip` names and the [[defects]] list."""
    ref = Config()
    out = []
    for f in dataclasses.fields(cfg):
        if f.name == "defects":
            continue
        group, default = getattr(cfg, f.name), getattr(ref, f.name)
        for g in dataclasses.fields(group):
            key = f"{f.name}.{g.name}"
            value = getattr(group, g.name)
            if key not in skip and value != getattr(default, g.name):
                unit = _unit_of(g.name)
                out.append((f"{key} ({unit})" if unit else key, _fmt(value)))
    return out


def solver_work(run, series=None, work=None):
    """Iterations per frame/step and, when known, evaluations and time."""
    work = work or {}
    rows = []
    n = 0 if series is None else len(series)
    if n:
        a = series.arrays()
        its, conv = a["step_iters"], a["converged"].astype(bool)
        rows.append(("frames", f"{n}" + (f" ({int((~conv).sum())} not converged)" if (~conv).any() else
                                         " (all converged)")))
        if run.quasi_static and (its >= 0).all():
            rows.append((_u("iterations, first relaxation", "", u.NONE), f"{int(its[0])}"))
            if n > 1:
                rest = its[1:]
                rows.append((_u("iterations per step", "", u.NONE),
                             f"mean {rest.mean():.0f}, median {np.median(rest):.0f}, max {int(rest.max())}"))
        rows.append((_u("iteration of the last frame", "", u.NONE), f"{int(a['iteration'][-1])}"))
    else:
        rows.append(("frames", "none yet"))
    it = work.get("iteration")
    if work.get("evaluations") and it:
        rows.append((_u("evaluations", "", u.NONE),
                     f"{work['evaluations']} ({work['evaluations'] / it:.2f} per iteration)"))
    if work.get("elapsed") and it:
        rows.append((_u("time of this process", "", "s"), f"{work['elapsed']:.0f}"))
        rows.append((_u("time per iteration", "", "ms"), f"{1000 * work['elapsed'] / it:.2f}"))
    if work.get("kernels"):
        rows.append(("kernels", work["kernels"]))
    return rows


def layout_columns(sections, n_columns=2):
    """The sections split into `n_columns` columns of about equal length
    (between sections): per column a list of rows (kind, label, value),
    kind "title" (section title, label only), "row" or "gap" (empty line)."""
    blocks = []
    for title, rows in sections:
        b = [("title", title.upper(), "")]
        for label, value in rows:
            value = str(value)
            if len(u.plain(value)) > MAX_VALUE:
                value = value[:MAX_VALUE - 3] + "..."
            b.append(("row", label, value))
        blocks.append(b + [("gap", "", "")])
    target = sum(len(b) for b in blocks) / n_columns
    cols, cur = [], []
    for b in blocks:
        # a new column once this one would get further from the target than it is
        if cur and len(cols) < n_columns - 1 and abs(len(cur) + len(b) - target) > abs(len(cur) - target):
            cols.append(cur)
            cur = []
        cur.extend(b)
    cols.append(cur)
    for c in cols:
        while c and c[-1][0] == "gap":
            c.pop()
    return cols


def format_columns(sections, n_columns=2, label_width=33):
    """layout_columns as plain text, one string per column (MathText markup
    removed), e.g. for a terminal or a test."""
    out = []
    for col in layout_columns(sections, n_columns):
        lines = []
        for kind, label, value in col:
            label, value = u.plain(label), u.plain(value)
            lines.append(label if kind == "title" else f"  {label:<{label_width}} {value}" if kind == "row" else "")
        out.append("\n".join(lines))
    return out
