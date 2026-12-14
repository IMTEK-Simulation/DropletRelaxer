"""Parameter overview of a run for the viewer's parameter panel: the relevant
settings, the substrate pattern, every other setting that differs from its
default, and the work of the solver so far. Pure functions without VTK (the
panel itself is scene.ParameterPanel)."""

import dataclasses
import math

import numpy as np

from DropletRelaxer.config import Config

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


def parameter_sections(run, series=None, work=None):
    """[(title, [(label, value), ...]), ...] for the run `run`
    (io.frame.RunInfo). `series`: history.Series of the frames so far (for
    the solver work); `work`: optional dict with any of "evaluations",
    "iteration", "elapsed" (seconds) and "kernels" (live window, run file
    checkpoint)."""
    cfg = run.config
    m, s, o, q = cfg.mesh, cfg.solver, cfg.obstacle, cfg.quasi
    strip = m.geometry == "strip"
    shown = set()

    def take(group, *names):
        shown.update(f"{group}.{n}" for n in names)

    setup = [("geometry", "periodic strip (2D ridge)" if strip else "droplet")]
    if strip:
        setup.append(("cell width W", _fmt(m.strip_width)))
    setup += [("volume V0", f"{run.V0:.6g}" + (" per cell" if strip else "")),
              ("gamma_lv", _fmt(s.gamma_lv)),
              ("contact angle", f"{s.contact_angle_deg:g} deg")]
    take("mesh", "geometry", "strip_width", "target_volume")
    take("solver", "gamma_lv", "contact_angle_deg")

    edges = _line_edges(run)
    mesh = [("start mesh", f"{len(run.verts)} vertices, {len(run.tris)} triangles")]
    if len(edges):
        mesh.append(("contact-line edges", f"median {np.median(edges):.3g}, min {edges.min():.3g}"))
    if strip:
        mesh.append(("strip_n_across", _fmt(m.strip_n_across)))
        if m.strip_line_len > 0:
            mesh.append(("refined lines", f"edges <= {m.strip_line_len:g} within {m.strip_line_band:g}"))
        mesh.append(("mirror symmetric", _fmt(m.strip_symmetric)))
        take("mesh", "strip_n_across", "strip_line_len", "strip_line_band", "strip_symmetric")
    mesh.append(("remeshing", _fmt(m.remesh_enabled)))
    take("mesh", "remesh_enabled")
    sections = [("Setup", setup), ("Mesh", mesh)]

    if o.enabled:
        ob = [("body", "cylinder, axis along y" if strip else "sphere"),
              ("radius", _fmt(o.radius)),
              ("path", f"{_fmt(o.center_start)} -> {_fmt(o.center_end)}"),
              ("wetting", f"{o.wetting_contact_angle_deg:g} deg" if o.wetting_enabled else "off")]
        take("obstacle", "enabled", "radius", "center_start", "center_end", "wetting_enabled",
             "wetting_contact_angle_deg")
        sections.append(("Cylinder" if strip else "Sphere", ob))
        if run.quasi_static:
            from DropletRelaxer.obstacle import path_length
            n = int(math.ceil(path_length(o) / q.step - 1e-9)) if q.step > 0 else 0
            f_scale = s.gamma_lv * run.V0 ** (1.0 / 3.0)
            qs = [("step", f"{q.step:g} ({n} steps{', adaptive' if q.adaptive else ''})"),
                  ("tolerances", f"E {q.tol_energy:g}, F {q.tol_force:g}, move {q.tol_step:g}"),
                  ("force balance", f"{q.tol_balance:g} (= {q.tol_balance * f_scale:.3g} absolute)"
                   if q.tol_balance > 0 else "off"),
                  ("iterations per step", f"{q.min_iter_per_step} .. {q.max_iter_per_step}")]
            take("quasi", "enabled", "step", "adaptive", "tol_energy", "tol_force", "tol_step", "tol_balance",
                 "min_iter_per_step", "max_iter_per_step")
            sections.append(("Quasi-static stepping", qs))

    given = (getattr(run, "config_unscaled", None) or cfg).solver     # as in the scenario, not rescaled
    sol = [("method", f"{given.method}, preconditioner {given.preconditioner}"),
           ("learning rate", _fmt(given.learning_rate)),
           ("Sobolev alpha", _fmt(given.sobolev_alpha)),
           ("volume penalty", _fmt(given.volume_penalty)),
           ("iteration limit", _fmt(given.n_iterations))]
    take("solver", "method", "preconditioner", "learning_rate", "sobolev_alpha", "volume_penalty", "n_iterations")
    sections.append(("Solver", sol))

    sub = []
    k0 = math.cos(math.radians(s.contact_angle_deg))
    for k, d in enumerate(cfg.defects):
        dk = math.cos(math.radians(d.contact_angle_deg)) - k0
        if d.shape == "wave":
            sub.append((f"[{k}] wave", f"lambda {d.wavelength:g}, {d.angle_deg:g} deg, delta {dk:+.4g}"))
        else:
            sub.append((f"[{k}] {d.shape}", f"r {d.radius:g} at {_fmt(d.center_xy)}, {d.contact_angle_deg:g} deg"))
    r = cfg.roughness
    if r.enabled:
        sub.append(("roughness", f"{r.mode}, rms kappa {r.rms_kappa:g}, rms slope {r.rms_slope:g}, seed {r.seed}"))
    take("roughness", "enabled", "mode", "rms_kappa", "rms_slope", "seed")
    sections.append(("Substrate", sub or [("pattern", "none (homogeneous)")]))

    other = non_default(getattr(run, "config_unscaled", None) or cfg, shown)
    if other:
        sections.append(("Other non-default settings", other))
    sections.append(("Solver work", solver_work(run, series, work)))
    return sections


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
                out.append((key, _fmt(value)))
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
            rows.append(("first relaxation", f"{int(its[0])} iterations"))
            if n > 1:
                rest = its[1:]
                rows.append(("per step", f"mean {rest.mean():.0f}, median {np.median(rest):.0f}, "
                                         f"max {int(rest.max())}"))
        rows.append(("last frame", f"iteration {int(a['iteration'][-1])}"))
    else:
        rows.append(("frames", "none yet"))
    it = work.get("iteration")
    if work.get("evaluations") and it:
        rows.append(("evaluations", f"{work['evaluations']} ({work['evaluations'] / it:.2f} per iteration)"))
    if work.get("elapsed") and it:
        rows.append(("time", f"{work['elapsed']:.0f} s, {1000 * work['elapsed'] / it:.2f} ms per iteration"))
    if work.get("kernels"):
        rows.append(("kernels", work["kernels"]))
    return rows


def format_columns(sections, n_columns=2, label_width=20):
    """The sections as `n_columns` strings of lines, split between sections
    so that the columns are about equally long."""
    blocks = []
    for title, rows in sections:
        lines = [title.upper()]
        for label, value in rows:
            value = str(value)
            if len(value) > MAX_VALUE:
                value = value[:MAX_VALUE - 3] + "..."
            lines.append(f"  {label:<{label_width}} {value}")
        blocks.append(lines + [""])
    target = sum(len(b) for b in blocks) / n_columns
    cols, cur = [], []
    for b in blocks:
        # a new column once this one would get further from the target than it is
        if cur and len(cols) < n_columns - 1 and abs(len(cur) + len(b) - target) > abs(len(cur) - target):
            cols.append(cur)
            cur = []
        cur.extend(b)
    cols.append(cur)
    return ["\n".join(c).rstrip() for c in cols]
